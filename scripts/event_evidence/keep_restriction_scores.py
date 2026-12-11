#!/usr/bin/env python
"""Keep the stored restriction scores where the remade decode frames changed only
their event labels: a new run folder whose records name the new frames.

One use: the rebuild of December 2026. Each epoch is read as the runner
(``score_nonlocal_restriction.py``) reads it now, from the current data root, and
its stored scores are kept only when everything the scoring reads is unchanged.
What the scoring reads (``nonlocal_restriction_epoch.run_epoch``), and its check:

- the decode frame's time axis, ``head_position_x``/``_y``, ``linear_position``
  and ``head_speed``, and the epoch's identity, which selects its SWRs: equal to
  the old frame's, whose SHA-256 must be the stored record's;
- the SWR source (``in_swr``, the training and missing bins, the bins'
  categories): its files' digests, its name in the settings (which names the
  artifact run), ``in_swr`` and ``category`` at every bin, the missing bins'
  number and each fold's number of training bins;
- the trials: the folds made now equal the stored ``block`` at every bin, with the
  same segments, groups and margin. The trials' digest may differ: trials before
  the time axis are read now and do not enter the folds;
- the detector: its digest;
- the spikes and their waveform features, from the database, of which the stored
  run kept no digest: the decoder's encoding model refit on the ones loaded now has
  the saved one's training spikes (features and positions) exactly, and
  ``MUA_zscore``, made from every spike time, is equal in the two frames. The
  features of the spikes inside SWRs and artifacts have no stored copy to compare;
- the settings, but for ``fit_source`` (the stored run's scores come from a stored
  fit; each kept record says so), and the version of ``non_local_detector``.

A kept epoch's tables are copied and its record is the stored one, the scoring
code's ``provenance`` included, with the new ``epoch_inputs``, the facts of the new
labels and trials (``n_in_swr_label``, ``n_immobile_in_swr_label``,
``trial_bin_share``) and ``kept_scores``. An epoch that fails a check is recorded as
failed, named at the end, and the run exits non-zero. An epoch with an ``ok``
record in ``--rerun-dir`` (the normal runner's, on a GPU) is taken from there once
that record is of the current inputs and settings. The manifest is gathered by the
runner's own function; a second call makes only the epochs not yet ``ok``::

    python scripts/event_evidence/keep_restriction_scores.py --stored-dir <old run> \\
        --old-decode-dir <old frames> --output-dir <new folder> --jobs 4
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import shutil
import time as clock
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.event_definition import swr_source
from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    read_verified_dot,
)
from continuum_swr_replay.analysis.event_evidence import epoch_folds
from continuum_swr_replay.analysis.event_evidence import nonlocal_restriction as nr
from continuum_swr_replay.analysis.event_evidence import restriction_contrasts as rc
from continuum_swr_replay.analysis.event_evidence.nonlocal_restriction_epoch import (
    current_epoch_inputs,
    run_header,
    stored_record,
)
from continuum_swr_replay.analysis.event_evidence.per_event_run import (
    EpochInputs,
    configure_logging,
    epoch_inputs,
    gather,
    run_input,
    select_epochs,
)
from continuum_swr_replay.analysis.event_evidence.state_evidence.terms import (
    refit_encoding,
)
from continuum_swr_replay.analysis.regression.folds import N_FOLDS
from continuum_swr_replay.data_loaders.epoch_register import files_by_epoch
from continuum_swr_replay.decoding.files import decode_paths
from continuum_swr_replay.decoding.results import ENCODING_KEY
from continuum_swr_replay.intervals import interval_mask
from continuum_swr_replay.paths import (
    NONLOCAL_RESTRICTION_BINS_NAME,
    NONLOCAL_RESTRICTION_NAME,
    processed_data_dir,
)
from continuum_swr_replay.runs.batch import peak_rss_gib
from continuum_swr_replay.runs.epoch_records import (
    epochs_to_run,
    read_record,
    same_run,
    write_record,
)
from continuum_swr_replay.runs.io import output_path, sha256_file
from continuum_swr_replay.runs.per_epoch_run import attempt, exit_if_failed
from continuum_swr_replay.runs.provenance import produced_by
from continuum_swr_replay.runs.threads import pool_context
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS_DAY

PRODUCED_BY = produced_by(__file__)
POSITION_COLUMNS = ["head_position_x", "head_position_y"]
FRAME_COLUMNS = (
    *POSITION_COLUMNS,
    "linear_position",
    "head_speed",
    *SESSION_COLUMNS_DAY,
    "MUA_zscore",
)
"""The frame's columns compared: those the scoring reads, and ``MUA_zscore``."""


def frame_differences(old: pd.DataFrame, new: pd.DataFrame) -> list[str]:
    """The index and the :data:`FRAME_COLUMNS` that are not exactly equal (values,
    dtype, NaN in the same places)."""
    if old.index.dtype != new.index.dtype or not old.index.equals(new.index):
        return ["the frame's index"]
    return [f"the frame's {c}" for c in FRAME_COLUMNS if not old[c].equals(new[c])]


def spikes_differ(epoch: EpochInputs) -> bool:
    """Whether the decoder's encoding model, refit on the spikes loaded now, has
    other training spikes than the saved one."""
    loaded, saved = epoch.loaded, epoch.detector.encoding_model_[ENCODING_KEY]
    refit = refit_encoding(
        epoch.detector,
        epoch.time,
        epoch.frame[POSITION_COLUMNS].to_numpy(dtype=float),
        loaded["spike_times"],
        loaded["marks"],
        loaded["is_training"],
    )
    return any(
        len(saved[key]) != len(refit[key])
        or not all(map(np.array_equal, saved[key], refit[key]))
        for key in ("encoding_spike_waveform_features", "encoding_positions")
    )


def copy_tables(epoch_id: str, source: Path, output: Path) -> None:
    """Copy the epoch's two tables, each checked by its digest."""
    for name in (NONLOCAL_RESTRICTION_BINS_NAME, NONLOCAL_RESTRICTION_NAME):
        old, new = (output_path(epoch_id, d, name) for d in (source, output))
        shutil.copyfile(old, new)
        if sha256_file(old) != sha256_file(new):
            raise ValueError(f"the copy {new} is not {old}")


def keep_scores(
    epoch_id: str,
    epoch: EpochInputs,
    inputs: dict,
    fold_design: tuple[np.ndarray, int, dict],
    stored_dir: Path,
    old_decode_dir: Path,
    header: dict,
) -> dict:
    """The kept epoch's record, once every check of the module's docstring
    passes; ``ValueError`` naming what differs otherwise."""
    folds, margin_bins, counts = fold_design
    stored = read_record(stored_dir, epoch_id, NONLOCAL_RESTRICTION_NAME) or {}
    old = stored.get("epoch_inputs", {})
    # the frame and the trials are compared by what the scoring takes from them
    by_content = {k: old[k] for k in ("data_over_time", "trials") if k in old}
    stored, _, bins = stored_record(
        stored_dir,
        epoch_id,
        inputs | by_content,
        epoch.time,
        folds,
        counts,
        margin_bins,
    )
    bins_path = output_path(epoch_id, stored_dir, NONLOCAL_RESTRICTION_BINS_NAME)
    if not np.array_equal(bins["time"], epoch.time):
        raise ValueError("the stored per-bin table is not on the frame's time axis")
    old_frame = read_verified_dot(
        decode_paths(epoch_id, old_decode_dir).data_over_time,
        old["data_over_time"]["sha256"],
    )
    differ = frame_differences(old_frame, epoch.frame)
    del old_frame
    in_swr = interval_mask(epoch.time, swr_source.epoch_source(epoch_id).events)
    in_label = epoch.frame[swr_source.SWR_LABEL_COLUMN].to_numpy() > 0
    if (in_label & ~in_swr).any():  # as run_epoch refuses it
        differ.append("SWR labels outside every SWR of the source")
    categories = np.asarray(nr.bin_categories(epoch.frame, in_swr)).astype(str)
    immobile = np.isin(categories, [rc.IMMOBILE_IN_SWR, rc.IMMOBILE_OUTSIDE_SWR])
    stored_category = pd.read_parquet(bins_path, columns=["category"])["category"]
    for what, now, then in (
        ("folds", folds, bins["block"]),
        ("in_swr", in_swr, bins["in_swr"]),
        ("category", categories, stored_category.astype(str)),
    ):
        if n := int(np.sum(now != then.to_numpy())):
            differ.append(f"{what} at {n} bins")
    masks = epoch_folds.fold_training_masks(
        epoch.loaded["is_training"], folds, N_FOLDS, margin_bins
    )
    version = "non_local_detector_version"
    settings = {k: v for k, v in stored["settings"].items() if k != "fit_source"}
    now_then = {
        "n_segments": (counts["n_segments"], stored["n_segments"]),
        "n_groups": (counts["n_groups"], stored["n_groups"]),
        "n_missing": (int(epoch.loaded["is_missing"].sum()), stored["n_missing"]),
        "n_training_bins": (
            [int(mask.sum()) for mask in masks],
            [fold["n_training_bins"] for fold in stored["folds"]],
        ),
        "bins_table_bytes": (bins_path.stat().st_size, stored["bins_table_bytes"]),
        version: (header["provenance"][version], stored["provenance"][version]),
        **{
            f"setting {key}": (header["settings"].get(key), settings.get(key))
            for key in sorted(header["settings"].keys() | settings.keys())
        },
    }
    differ += [f"{k}: {b} stored, {a} now" for k, (a, b) in now_then.items() if a != b]
    if not differ and spikes_differ(epoch):
        differ.append("the spikes the decoder's encoding is fit on")
    if differ:
        raise ValueError(f"the stored scores are not kept: {'; '.join(differ)}")
    return {
        **stored,
        **counts,
        "n_in_swr_label": int(in_label.sum()),
        "n_immobile_in_swr_label": int((immobile & in_label).sum()),
        "epoch_inputs": inputs,
        "kept_scores": {
            "scores": "not recomputed",
            "date": datetime.date.today().isoformat(),
            "stored_run": run_input(stored_dir),
            "epoch_inputs": old,
            "inputs": stored["inputs"],
            "fit_source": stored["settings"].get("fit_source"),
            "checked_equal": [
                *(f"frame {column}" for column in ("index", *FRAME_COLUMNS)),
                "block",
                "in_swr",
                "category",
                *sorted(inputs.keys() - by_content.keys()),
                "training spikes",
                "margin_bins",
                *now_then,
            ],
            "provenance": header["provenance"],
        },
    }


def make_epoch(
    epoch_id: str,
    data_dir: Path,
    stored_dir: Path,
    old_decode_dir: Path,
    rerun_dir: Path | None,
    output: Path,
    header: dict,
) -> dict:
    """The epoch's record, its tables copied into ``output``: the rerun's when it
    is ``ok`` there, else the stored scores' (:func:`keep_scores`)."""
    started = clock.time()
    epoch = epoch_inputs(epoch_id, data_dir, trials=True)
    trials = epoch.loaded["trials"]
    design = folds, margin_bins, counts = epoch_folds.epoch_folds(epoch.time, trials)
    inputs = current_epoch_inputs(epoch_id, epoch.paths, trials)
    if ok_in_rerun(rerun_dir, epoch_id):
        source = rerun_dir
        record, _, _ = stored_record(
            rerun_dir, epoch_id, inputs, epoch.time, folds, counts, margin_bins
        )
        if not same_run(record, header):
            raise ValueError("the rerun's record is of other settings or inputs")
        record["taken_from_rerun"] = str(rerun_dir)
    else:
        source = stored_dir
        record = keep_scores(
            epoch_id, epoch, inputs, design, stored_dir, old_decode_dir, header
        )
    copy_tables(epoch_id, source, output)
    made = {"seconds": round(clock.time() - started, 1), "peak_rss_gib": peak_rss_gib()}
    return record | {"made_by": {"script": PRODUCED_BY, **made}}


def ok_in_rerun(rerun_dir: Path | None, epoch_id: str) -> bool:
    """Whether the rerun folder has an ``ok`` record of the epoch."""
    record = rerun_dir and read_record(rerun_dir, epoch_id, NONLOCAL_RESTRICTION_NAME)
    return bool(record) and record["status"] == "ok"


def require_own_folder(output: Path) -> None:
    """Exit unless ``output`` is new, empty, or holds only this script's records."""
    paths = files_by_epoch(output, f"*_{NONLOCAL_RESTRICTION_NAME}.json").values()
    own = ["made_by" in json.loads(path.read_text()) for path in paths]
    if output.exists() and any(output.iterdir()) and not (own and all(own)):
        raise SystemExit(f"{output} is not empty and not this script's: nothing done")


def main(argv: list[str] | None = None) -> None:
    configure_logging()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("--stored-dir", "--old-decode-dir", "--output-dir"):
        parser.add_argument(name, type=Path, required=True)
    parser.add_argument("--rerun-dir", type=Path, default=None)
    parser.add_argument("--epochs", nargs="+", help="default every analyzed epoch")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args(argv)
    output, name = args.output_dir, NONLOCAL_RESTRICTION_NAME
    require_own_folder(output)
    output.mkdir(parents=True, exist_ok=True)
    header = run_header(PRODUCED_BY)
    epochs = select_epochs(args.epochs, None, 1)
    missing = set(epochs_to_run(output, name, epochs, header, overwrite=False))
    todo = [e for e in epochs if e in missing or ok_in_rerun(args.rerun_dir, e)]
    make = partial(
        make_epoch,
        data_dir=processed_data_dir(),
        stored_dir=args.stored_dir,
        old_decode_dir=args.old_decode_dir,
        rerun_dir=args.rerun_dir,
        output=output,
        header=header,
    )
    failed = {}
    with ProcessPoolExecutor(
        args.jobs,
        mp_context=pool_context(),
        initializer=configure_logging,
        max_tasks_per_child=1,
    ) as pool:
        for epoch_id, (record, failure) in zip(
            todo, pool.map(partial(attempt, make), todo), strict=True
        ):
            if failure is not None:
                failed[epoch_id] = failure
                record = failure | {"made_by": {"script": PRODUCED_BY}}
            # the record's provenance is that of the code that made its scores
            provenance = record.get("provenance", header["provenance"])
            write_record(
                output, epoch_id, name, {**header, "provenance": provenance}, record
            )
            logging.info(f"{epoch_id}: {record.get('error', record['made_by'])}")
    gather(output, name, header)
    exit_if_failed(failed)


if __name__ == "__main__":
    main()
