"""One epoch of the non-local restriction run: the scores, the sums and the record.

:func:`run_epoch` is the restriction runner's epoch
(``scripts/event_evidence/score_nonlocal_restriction.py``, whose docstring lists
the steps, the files and the run from a stored fit): it reads the epoch's
inputs (``per_event_run.epoch_inputs``), makes the folds of whole trials
(``epoch_folds``), checks a stored run's record of the epoch when scoring from
a stored fit (:func:`stored_record`), checks that every bin the decode frame
labels as an SWR lies in an SWR of the source, scores the epoch
(``nonlocal_restriction.fold_fit_scores``), splices in the stored scores of the
models not scored again, writes the per-bin and the summed tables and returns
the epoch's record. The runner drives the loop over the epochs and gathers the
manifest.

It calls :mod:`.nonlocal_restriction`, and so loads JAX; the names that need no
JAX stay in :mod:`.restriction_contrasts`.
"""

from __future__ import annotations

import logging
import time as clock
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.event_definition import swr_source
from continuum_swr_replay.analysis.event_evidence import epoch_folds
from continuum_swr_replay.analysis.event_evidence import nonlocal_restriction as nr
from continuum_swr_replay.analysis.event_evidence import restriction_contrasts as rc
from continuum_swr_replay.analysis.event_evidence.per_event_run import (
    epoch_inputs,
    file_input,
    run_input,
    trials_input,
)
from continuum_swr_replay.analysis.regression.folds import N_FOLDS
from continuum_swr_replay.decoding.identifiers import parse_epoch_identifier
from continuum_swr_replay.intervals import interval_mask
from continuum_swr_replay.parameters import DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC
from continuum_swr_replay.paths import (
    NONLOCAL_RESTRICTION_BINS_NAME,
    NONLOCAL_RESTRICTION_NAME,
    repository_root,
)
from continuum_swr_replay.runs.epoch_records import read_record
from continuum_swr_replay.runs.io import json_ready, output_path
from continuum_swr_replay.runs.provenance import provenance_record
from continuum_swr_replay.tables.io import write_table

__all__ = [
    "SPARSE_SAMPLING_S",
    "STORED_BIN_COLUMNS",
    "current_epoch_inputs",
    "fit_settings",
    "run_epoch",
    "run_header",
    "stored_record",
]

SPARSE_SAMPLING_S = 10.0
"""The record's second sampling share: immobile bins whose fold's encoding had
at most this many seconds of training data at the animal's place."""


STORED_BIN_COLUMNS = ["time", "block", "in_swr", *rc.SCORE_COLUMNS]
"""The stored per-bin table's columns a run from a stored fit reads."""


def fit_settings() -> dict:
    """The header's settings of the fit: its name and the EM settings of every
    fold's fit (``nonlocal_restriction.em_settings``)."""
    return {
        "fit": rc.FIT,
        "em": nr.em_settings(),
    }


def run_header(
    produced_by: str,
    models: Sequence[str] = rc.ALL_MODELS,
    stored_dir: Path | None = None,
) -> dict:
    """A restriction run's header: the settings, inputs and provenance each
    record and the manifest keep. ``produced_by`` is the script; ``stored_dir``
    the run of ``--from-stored-fit``."""
    return {
        "produced_by": produced_by,
        "provenance": provenance_record(repository_root()),
        "settings": {
            "n_folds": N_FOLDS,
            **fit_settings(),
            **epoch_folds.fold_settings(),
            "sparse_sampling_s": SPARSE_SAMPLING_S,
            "immobility_threshold_cm_per_s": DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC,
            "swr_source": swr_source.swr_source_name(),
            "models": list(models),
            **({} if stored_dir is None else {"fit_source": "stored"}),
            "filter_identity_tolerance": nr.FILTER_IDENTITY_TOLERANCE,
            "causal_mass_tolerance": nr.CAUSAL_MASS_TOLERANCE,
            "predicted_mass_tolerance": nr.PREDICTED_MASS_TOLERANCE,
            "continuous_block_tolerance": nr.CONTINUOUS_BLOCK_TOLERANCE,
        },
        # every input is the epoch's own (its decode, detector and SWR files):
        # each record holds their digests under "epoch_inputs"; a run from a
        # stored fit also names the stored run (its folder and manifest digest)
        "inputs": {} if stored_dir is None else {"stored_fit": run_input(stored_dir)},
    }


def current_epoch_inputs(epoch_id: str, paths, trials: pd.DataFrame) -> dict:
    """The epoch's inputs as a record keeps them (``epoch_inputs``)."""
    return {
        "data_over_time": file_input(paths.data_over_time),
        "detector": file_input(paths.detector),
        "trials": trials_input(trials),
        **{
            f"swr_{name}": entry
            for name, entry in swr_source.swr_source_files(epoch_id).items()
        },
    }


def stored_record(
    stored_dir: Path,
    epoch_id: str,
    inputs: dict,
    time: np.ndarray,
    folds: np.ndarray,
    fold_counts: dict,
    margin_bins: int,
) -> tuple[dict, str, pd.DataFrame]:
    """The stored run's record of the epoch, checked to be ``ok`` and of the
    same inputs, how its folds were checked, and its per-bin table.

    Each input's SHA-256 must be the stored record's, and its margin in bins.
    The folds are checked by the trials' digest when the stored record holds
    one (``"digest"``). A record without one is checked on the folds
    themselves (``"block_column"``): the folds made now must be the stored
    per-bin table's ``block`` at every bin of the same time axis, and the
    folds' ``n_segments`` and ``n_groups`` the stored record's, as
    ``scripts/checks/check_stored_folds_reproduce.py`` compares them.

    Parameters
    ----------
    stored_dir : Path
    epoch_id : str
    inputs : dict
        The epoch's inputs now (:func:`current_epoch_inputs`).
    time : ndarray, shape (n_time,)
    folds : ndarray of int, shape (n_time,)
        The folds made now (``tetrode_holdout.epoch_folds``).
    fold_counts : dict
        ``epoch_folds``' counts (``n_segments``, ``n_groups``, ...).
    margin_bins : int

    Returns
    -------
    record : dict
    check : str
        ``"digest"`` or ``"block_column"``.
    bins : pd.DataFrame
        The stored per-bin table's :data:`STORED_BIN_COLUMNS`, read once.

    Raises
    ------
    ValueError
        Naming what differs.
    """
    record = read_record(stored_dir, epoch_id, NONLOCAL_RESTRICTION_NAME)
    if record is None or record.get("status") != "ok":
        raise ValueError(f"the stored run {stored_dir} has no ok record of {epoch_id}")
    stored = record.get("epoch_inputs", {})
    check = "digest" if "trials" in stored else "block_column"
    compared = inputs.keys() | stored.keys()
    if check == "block_column":
        compared -= {"trials"}
    differ = sorted(
        key
        for key in compared
        if {k: v for k, v in inputs.get(key, {}).items() if k != "path"}
        != {k: v for k, v in stored.get(key, {}).items() if k != "path"}
    )
    for key, value in (
        ("margin_bins", margin_bins),
        *(
            (key, fold_counts[key])
            for key in ("n_segments", "n_groups")
            if check == "block_column"
        ),
    ):
        if record.get(key) != value:
            differ.append(key)
    if differ:
        raise ValueError(
            f"the stored record of {epoch_id} was made from other inputs: {differ}"
        )
    bins = pd.read_parquet(
        output_path(epoch_id, stored_dir, NONLOCAL_RESTRICTION_BINS_NAME),
        columns=STORED_BIN_COLUMNS,
    )
    if check == "block_column":
        if len(bins) != len(time) or not np.array_equal(
            bins["time"].to_numpy(dtype=float), time
        ):
            raise ValueError(
                f"the stored per-bin table of {epoch_id} is not on the decode's "
                "time axis"
            )
        moved = np.flatnonzero(bins["block"].to_numpy() != np.asarray(folds))
        if moved.size:
            raise ValueError(
                f"the folds made now differ from the stored run's in "
                f"{moved.size} bins of {epoch_id} (first at bin {int(moved[0])}): "
                "the trials are not the stored run's"
            )
    return record, check, bins


def run_epoch(
    epoch_id: str,
    data_dir: Path,
    output: Path,
    models: tuple[str, ...],
    stored_dir: Path | None = None,
) -> dict:
    """Score one epoch under ``models``, write its two tables and return its
    record.

    With ``stored_dir``, each fold's fit is rebuilt from that run's record of
    the epoch (no EM); the record compares the scores with the stored run's."""
    started = clock.time()
    log = logging.getLogger(epoch_id).info
    epoch = epoch_inputs(epoch_id, data_dir, trials=True)
    frame = epoch.frame
    folds, margin_bins, fold_counts = epoch_folds.epoch_folds(
        epoch.time, epoch.loaded["trials"]
    )
    inputs = current_epoch_inputs(epoch_id, epoch.paths, epoch.loaded["trials"])
    stored, folds_check, stored_bins = (
        (None, None, None)
        if stored_dir is None
        else stored_record(
            stored_dir, epoch_id, inputs, epoch.time, folds, fold_counts, margin_bins
        )
    )
    source_events = swr_source.epoch_source(epoch_id).events
    in_swr = interval_mask(epoch.time, source_events)
    in_label = frame[swr_source.SWR_LABEL_COLUMN].to_numpy() > 0
    if (in_label & ~in_swr).any():
        raise ValueError(
            f"{int((in_label & ~in_swr).sum())} bins the frame labels as an SWR "
            "are outside every SWR of the source"
        )
    categories = nr.bin_categories(frame, in_swr)
    # what the epoch needs of the decode frame, copied, so that the frame is
    # not held through the scoring
    head_position = frame[["head_position_x", "head_position_y"]].to_numpy(
        dtype=float, copy=True
    )
    linear_position = frame["linear_position"].to_numpy(dtype=float, copy=True)
    without_speed = ~np.isfinite(frame["head_speed"].to_numpy())
    n_bins = len(frame)
    time, loaded, detector = epoch.time, epoch.loaded, epoch.detector
    del epoch, frame

    from_stored = {} if stored is None else {"fit": nr.stored_fold_fit(stored["folds"])}
    scores, record = nr.fold_fit_scores(
        detector,
        time,
        head_position,
        loaded["spike_times"],
        loaded["marks"],
        loaded["is_training"],
        loaded["is_missing"],
        in_swr,
        folds=folds,
        margin_bins=margin_bins,
        linear_position=linear_position,
        models=models,
        log=log,
        **from_stored,
    )
    failures = nr.fold_check_failures(record, models)
    copied: list[str] = []
    if stored is not None:
        for fold, difference in zip(
            record["folds"],
            nr.stored_score_differences(scores, stored_bins, models),
            strict=True,
        ):
            compared = {
                k: v for k, v in difference.items() if k not in ("fold", "n_bins")
            }
            fold["stored_score_difference"] = compared
            fold["stored_score_difference_max"] = max(compared.values(), default=0.0)
        # a model of the three not scored again is the stored run's
        copied = [c for c in rc.SCORE_COLUMNS if c not in scores.columns]
        for column in copied:
            scores[column] = stored_bins[column].to_numpy()
        order = [*rc.score_columns(rc.table_models(scores.columns))]
        rest = [c for c in scores.columns if c not in order and c != "time"]
        scores = scores[["time", *order, *rest]]
        del stored_bins
    bins_path = write_table(
        scores.assign(category=categories),
        output_path(epoch_id, output, NONLOCAL_RESTRICTION_BINS_NAME),
    )
    sums = rc.restriction_sums(scores, np.asarray(categories))
    share = rc.share_outside_swr(sums)
    animal = parse_epoch_identifier(epoch_id).animal
    write_table(
        sums.reset_index().assign(epoch_id=epoch_id, animal=animal),
        output_path(epoch_id, output, NONLOCAL_RESTRICTION_NAME),
    )

    labels = np.asarray(categories)
    analyzed = labels != "excluded"
    immobile = np.isin(labels, [rc.IMMOBILE_IN_SWR, rc.IMMOBILE_OUTSIDE_SWR])
    sampling = scores["place_sampling_s"].to_numpy()[immobile]
    fold_share = np.bincount(scores["block"], minlength=N_FOLDS) / len(scores)
    return json_ready(
        {
            "status": "failed_check" if failures else "ok",
            **({"error": "; ".join(failures)} if failures else {}),
            **record,
            **share,
            "fit": rc.FIT,
            "models": list(models),
            **(
                {}
                if stored is None
                else {
                    "stored_folds_check": folds_check,
                    "copied_from_stored": copied,
                    "stored_score_difference_max": max(
                        f["stored_score_difference_max"] for f in record["folds"]
                    ),
                }
            ),
            "fold_design": epoch_folds.TRIAL_DESIGN,
            "margin_bins": margin_bins,
            **fold_counts,
            "fold_share_min": float(fold_share.min()),
            "fold_share_max": float(fold_share.max()),
            "immobile_share_place_sampling_0s": float(np.mean(sampling == 0)),
            "immobile_share_place_sampling_le_10s": float(
                np.mean(sampling <= SPARSE_SAMPLING_S)
            ),
            "n_immobile_without_place": int(np.isnan(sampling).sum()),
            "n_bins": n_bins,
            "n_bins_by_category": {
                c: int(n) for c, n in pd.Series(categories).value_counts().items()
            },
            "n_analyzed_without_speed": int((analyzed & without_speed).sum()),
            "n_swr_source_events": len(source_events),
            "n_in_swr_label": int(in_label.sum()),
            "n_immobile_in_swr_label": int((immobile & in_label).sum()),
            "bins_table_bytes": bins_path.stat().st_size,
            "epoch_inputs": inputs,
            "seconds": round(clock.time() - started, 1),
        }
    )
