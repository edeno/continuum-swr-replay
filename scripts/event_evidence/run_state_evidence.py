#!/usr/bin/env python
"""Held-out spike evidence for each decoder state, on every canonical HPC decode.

Does each state capture what it claims, judged by spikes that did not choose
the location? The method, its evidence columns and its caveats are in
``continuum_swr_replay.analysis.event_evidence.state_evidence``; this runner feeds
it one epoch at a time and summarizes the pooled result.

Per epoch (a dask CPU worker each):

1. **Decode.** ``{epoch}_results.nc`` must carry the ``decode_masks`` of the
   configured SWR source's runs (``saved_decode_masks``): a decode made before
   R11 is refused before anything is loaded. ``{epoch}_80_data_over_time.pkl``,
   read through the SWR source (``analyzed_time.with_swr_source``), gives the time
   axis, head position and speed, linear position and the four state
   probabilities; its own non-local event labels, as the decoder wrote them
   (before the analyzed-time rule), give the event bins the running-only
   encodings leave out. ``{epoch}_detector.pkl`` gives the fitted encoding
   model and ``no_spike_rate``. The probabilities must be finite and sum to 1.
2. **Windows.** Each state's confident bouts and their matched windows, and the
   calibration windows (``build_windows``), seeded by ``(SEED, epoch_id)``. A
   bin in excluded time (``analyzed_time.excluded_intervals``: the artifact mask
   widened by 0.3 s) is in no regime, so every window lies wholly outside it:
   the decode set the mask's bins missing (their stored log-likelihood is 0),
   and their spikes are an artifact's.
3. **Marks** and the decode's masks, through the project's loader
   (``load_data``; read-only Spyglass) and ``decode_masks.hpc_decode_masks``,
   as the decoder built them: the training bins leave out the Kay inventory's
   events and the artifact mask, and the mask's bins are missing. Its time axis
   must be the decode's, and refitting the encoding model on it with those
   training bins must reproduce the stored one exactly, so the marks are the
   decode's.
4. **Encodings** (``state_evidence.running_only_masks``): running-only refits (head speed
   >= 4 cm/s), on every running bin and on each fold of alternating 30 s
   blocks (``time_folds``), leaving out running bins within two bins of a
   decoded non-local event bin (one the analyzed-time rule drops included) and
   the decode's missing bins; no event bin may be in the library's padded
   training span of any of them (``training_spike_bins``).
   The canonical encoding is the decode's own.
5. **Per-tetrode terms** for the spikes in the scored bins, one encoding at a
   time. Checked twice: summed over all tetrodes the canonical terms reproduce
   the stored ``results.nc`` log-likelihood on 2000 sampled bins, and every
   encoding's terms reproduce the library's own likelihood
   (``event_likelihood``) on a 200-bin block. Real place bins whose stored
   occupancy is above 0 and below ``UNDERFLOW_OCCUPANCY_FLOOR`` (float32
   subnormals where the animal never went; a GPU decode keeps them, the CPU
   flushes them) are left out of both comparisons and of every encoding's MAP_S
   choice (``subnormal_occupancy_bin_mask``). A bin with an occupancy of exactly
   0 is not: both devices read ``occupancy > 0`` as False and agree there. The
   left-out bins are listed in the validation record (``underflowed_bins``: the
   floor, the count, the bins), and a window whose choice would have been one is
   scored on the remaining bins and marked (``*_mapS_left_out_runs``,
   ``*_mapSr_left_out_runs``) and counted (``windows.left_out_selection``). With
   none, the outputs are unchanged.
6. **Evidence** under every encoding (``window_evidence``), 10 seeded tetrode
   half-partitions x 2 directions. The primary, ``runcv_``, takes each window
   from the fold model without its center bin (``held_out_evidence``), so a
   window's own spikes are not in the model that scores it.

It writes ``per_epoch/{epoch}_windows.parquet`` (one row per window; columns
``runcv_*`` for the primary, time-held-out running-only encoding, ``run_*`` for
the running-only encoding fit on every running bin and ``can_*`` for the
canonical one; ``cv_fold`` and ``cv_insample_share``) and
``per_epoch/{epoch}_validation.json``. An epoch whose decode files are
missing is recorded as skipped with that reason; one that fails a check, or
any step, as failed with its error, and the rest run. Each epoch's record
holds the code's commit and dirty flag and every decode file's path, size and
``mtime_ns``. A rerun reuses an epoch only when all of them match, the run
settings match and neither tree has uncommitted changes (``reuse_reason``);
otherwise, or with ``--overwrite``, it recomputes it and logs why.

Without ``--epochs`` the epochs are every ``*_HPC`` epoch with a canonical
decode file in ``--decode-dir`` (``canonical_epochs``); coverage against the
canonical epoch list is the audit's job, not this script's.

Then, over every epoch written: ``bout_stats.csv``, ``calibration_stats.csv``,
``trend_stats.csv``, ``rate_calibration.csv`` and ``silence_stats.csv``
(``summarize_state_evidence``), three figures (bouts against matched windows,
calibration curves, coordinated silence), ``manifest.json`` (settings,
provenance and every epoch's record) and a ``README.md`` with the caveats.
``--window-level-stats`` adds the window-level columns (``*_window_level``),
which treat windows as independent and serve only to compare with the
prototype; they take most of a summary's time (about an hour for every epoch).

It writes nothing outside ``--output-dir``. Per-epoch logs go to its ``logs/``.

``--summary-only`` runs no epoch: it re-makes the pooled outputs of
``--output-dir`` from its stored per-epoch windows (the summary code may have
changed since they were written) and adds a dated note to its README.

Usage:
    python scripts/event_evidence/run_state_evidence.py --n-workers 16
    python scripts/event_evidence/run_state_evidence.py --epochs chimi20200225_02_r1_HPC \\
        --decode-dir Processed-Data/_staging_redecode_20261004 \\
        --output-dir /tmp/state_evidence --n-workers 1 --window-level-stats
"""

import os

# a CPU job: it must never take a GPU from the decodes. Set here, before any
# JAX import, whatever the environment said; run_epoch checks it again
# (require_cpu), in every worker.
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import functools
import json
import resource
import sys
import time as clock
import traceback
from collections.abc import Callable, Iterator
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.event_evidence.state_evidence import (
    CV_BLOCK_S,
    ENCODING_HELD_OUT,
    EVENT_MARGIN_BINS,
    HALVES_SEED,
    UNDERFLOW_OCCUPANCY_FLOOR,
    code_version,
    summarize_state_evidence,
)
from continuum_swr_replay.analysis.event_evidence.state_evidence.epoch import (
    SEED,
    decode_files,
    epoch_table,
)
from continuum_swr_replay.analysis.event_evidence.state_evidence.terms import (
    load_marks_and_training_mask,
)
from continuum_swr_replay.data_loaders.epoch_register import (
    analyzed_epoch_ids,
)
from continuum_swr_replay.parameters import DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC
from continuum_swr_replay.paths import (
    STATE_EVIDENCE_DIR,
    processed_data_dir,
    repository_root,
)
from continuum_swr_replay.runs.batch import (
    raise_open_file_limit,
    run_epoch_logged,
)
from continuum_swr_replay.runs.batch import (
    run_epochs as batch_run_epochs,
)
from continuum_swr_replay.runs.io import (
    json_ready,
    requested_analyzed,
    write_json,
)
from continuum_swr_replay.runs.provenance import (
    produced_by,
    provenance_record,
)
from continuum_swr_replay.tables.io import (
    read_table,
    write_atomically,
    write_table,
)
from continuum_swr_replay.visualization.state_evidence_panels import (
    figure_bouts,
    figure_calibration,
    figure_silence,
)

PRODUCED_BY = produced_by(__file__)

CAVEATS = [
    "Encodings, by column prefix: "
    + "; ".join(f"{prefix}_ {text}" for prefix, text in ENCODING_HELD_OUT.items())
    + f". Running bins within {EVENT_MARGIN_BINS} bins of a non-local event bin "
    "are left out of every running-only fit, so the library's padding of each "
    "training run (one bin either side, with its float rounding) takes in no "
    "event spike.",
    "Only the remote location is held out by the tetrode split: S alone chooses "
    "MAP_S. The bouts and "
    "probability bins come from the all-tetrode decode, so C's spikes helped make "
    "every state label.",
    "Run-averaged Local and No-Spike values (loc_*, ns_*) equal half the "
    "all-tetrode, in-sample values: no half chooses the animal's position, and "
    "each tetrode scores in exactly half of the 20 runs.",
    "With few spikes, S's silence term pulls MAP_S toward low-rate bins, so "
    "MAP_S's distance from the animal (mapS_dist_cm) is not a Local test.",
    "Real place bins whose stored occupancy is above 0 and below "
    f"{UNDERFLOW_OCCUPANCY_FLOOR:g} (float32 subnormals where the animal never "
    "went; a GPU decode keeps them and a CPU rebuild flushes them to zero, D1) "
    "are left out of the stored-likelihood check and are no choice of MAP_S or "
    "of the best remote bin. A bin with an occupancy of exactly 0 is not: both "
    "devices agree there, and a silent window may still choose it. A window "
    "that would have chosen a left-out bin is scored on the remaining bins, and "
    "marked and counted in the epoch's validation record (underflowed_bins, "
    "windows.left_out_selection). D1's scan of the 242 analyzed epochs found one "
    "with such bins, chimi20200221_08_r4.",
    "Each epoch enters as one value (epoch_summary): its median over windows "
    "for the log-likelihood ratios (loc_*, nl_*, nlr_*, ns_logratio), which are "
    "heavy-tailed (three spike bursts in one pilot chimi epoch score -1641, "
    "-1407 and -1016 nats), and its mean for expected counts, counts, shares "
    "and distances (ns_expected, ns_count, silent shares, MAP_S distances), "
    "which are bounded. The other_ columns repeat the inference over the other "
    "summary. These rules were set on the five pilot epochs, before the full "
    "run.",
    "Inference is at the animal level, each animal's summary being the mean of "
    "its epochs' values: animal_estimate (the mean over animals, each weighted "
    "equally) with its 95 % interval animal_ci_lo / animal_ci_hi from the nested "
    "bootstrap (animals, then epochs within each): the estimate +/- t(0.975, A - 1) "
    "sqrt(A / (A - 1)) times the replicates' SD, because the replicates' "
    "percentiles under-cover with few animals (Saravanan, Berman & Sober 2020); "
    "and the two-sided t-test p_animal_t (A - 1 degrees of freedom, so 4 with "
    "five animals), with k of A animals and k of N epochs. Secondary: "
    "epoch_estimate (each epoch weighted equally) with its interval from the same "
    "replicates by the same rule, and p_epoch_signflip, a sign-flip test over "
    "epochs that ignores the animals.",
    "A calibration verdict (rises, top_positive) reads the animal-level interval. "
    "It needs at least 10 windows in the top and in the bottom probability bins, "
    "pooled over epochs, else it reads 'too few windows' ('too few animals' when "
    "fewer than two animals give the interval); an epoch's slope needs two bins "
    "of 10 or more of its windows.",
    "Columns ending _window_level (only with --window-level-stats) treat "
    "windows as independent: they ignore the nesting, are not for inference, "
    "and are kept only to compare with the prototype.",
]


def caveats(records: dict[str, dict]) -> list[str]:
    """:data:`CAVEATS`, and the No-Spike one at the decoders' own rate.

    The rate and the bin come from the scored epochs' records
    (``decode.no_spike_rate``, ``decode.bin_s``), each distinct pair listed.
    """
    pairs = sorted(
        {
            (
                float(f"{r['decode']['no_spike_rate']:.6g}"),
                round(r["decode"]["bin_s"], 9),
            )
            for r in records.values()
            if r.get("status") == "ok"
        }
    )
    if not pairs:
        return [*CAVEATS, "No epoch was scored, so no No-Spike rate was read."]
    costs = "; ".join(
        f"{-np.log(rate * bin_s):.1f} nats (log({rate:g} Hz x {bin_s * 1e3:g} ms))"
        for rate, bin_s in pairs
    )
    no_spike = (
        f"One spike costs {costs} under No-Spike, at the decoders' own "
        "no_spike_rate, so a confident No-Spike label forces both halves silent; "
        "only the size of E_C (ns_expected) is informative in No-Spike bouts. The "
        "coordinated-silence test over random windows is the only held-out "
        "No-Spike test."
    )
    return [*CAVEATS, no_spike]


# --- inputs ----------------------------------------------------------------------------
def require_cpu() -> None:
    """Refuse to compute unless JAX is held to the CPU.

    Raises
    ------
    RuntimeError
        ``JAX_PLATFORMS`` is not "cpu" or ``CUDA_VISIBLE_DEVICES`` is not
        empty (the module sets both on import), or JAX's default backend is
        not the CPU.
    """
    if (
        os.environ.get("JAX_PLATFORMS") != "cpu"
        or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
    ):
        raise RuntimeError(
            "this runner computes on the CPU only: JAX_PLATFORMS must be 'cpu' and "
            "CUDA_VISIBLE_DEVICES empty"
        )
    import jax

    if jax.default_backend() != "cpu":
        raise RuntimeError(f"JAX's default backend is {jax.default_backend()!r}")


def decode_file_stats(epoch_id: str, decode_dir: Path) -> dict[str, dict]:
    """Each present decode file's path, size and ``mtime_ns``, by file name."""
    stats = {}
    for name, path in decode_files(epoch_id, decode_dir).items():
        if path.exists():
            info = path.stat()
            stats[name] = {
                "path": str(path.resolve()),
                "size": info.st_size,
                "mtime_ns": info.st_mtime_ns,
            }
    return stats


def reuse_reason(
    previous: dict | None,
    *,
    settings: dict,
    code: dict,
    decode_stats: dict,
    windows_written: bool,
) -> str | None:
    """Why an epoch written before must be recomputed, or None to reuse it.

    It is reused only when its record is "ok" with its windows table present,
    and its run settings, code commit and decode files (path, size and
    ``mtime_ns``) all match this run's, with no uncommitted changes in either
    tree (then the commit does not identify the code).
    """
    if previous is None:
        return "not written before"
    if previous.get("status") != "ok" or not windows_written:
        return "no complete earlier output"
    if previous.get("settings") != settings:
        return "the run settings differ"
    earlier = previous.get("code") or {}
    if earlier.get("commit") != code["commit"]:
        return f"code commit {str(earlier.get('commit'))[:9]} -> {code['commit'][:9]}"
    if code["dirty"] or earlier.get("dirty", True):
        return "uncommitted changes, so the commit does not identify the code"
    if previous.get("decode_files") != decode_stats:
        return "a decode file's path, size or mtime_ns differs"
    return None


def canonical_epochs(decode_dir: Path) -> list[str]:
    """Every analyzed HPC epoch with any canonical decode file in ``decode_dir``.

    The epoch register's analyzed epochs (``analyzed_epoch_ids``), never a
    glob, so a pending epoch's decode there is not read. An epoch missing one of
    its files is still listed, so that the run records why it skips it.
    """
    return [
        epoch_id
        for epoch_id in analyzed_epoch_ids()
        if any(path.exists() for path in decode_files(epoch_id, decode_dir).values())
    ]


# --- one epoch -----------------------------------------------------------------------------
def output_paths(epoch_id: str, output_dir: Path) -> dict[str, Path]:
    return {
        "windows": output_dir / "per_epoch" / f"{epoch_id}_windows.parquet",
        "validation": output_dir / "per_epoch" / f"{epoch_id}_validation.json",
    }


def run_settings() -> dict:
    """What every epoch of a run shares; a rerun reuses an epoch only on a match."""
    return {
        "seed": SEED,
        "halves_seed": HALVES_SEED,
        "n_partitions": 10,
        # frozen: recorded in run manifests and compared on resume; do not
        # rename (``swr_source.excluded_intervals`` is now
        # ``analyzed_time.excluded_intervals``).
        "regimes": "immobile head_speed < 4 cm/s, running > 10 cm/s; none in "
        "excluded time (swr_source.excluded_intervals)",
        "bouts": "P(state) > 0.8, >= 5 bins, <= 1500 per state x regime, "
        "scored on a seeded <= 50-bin sub-window",
        "calibration": "2000 random 10-bin windows per regime",
        "partners": "20 per window from its pool; Local partners >= 20 cm away",
        "left_out_bins": "real place bins whose stored occupancy is above 0 and "
        f"below {UNDERFLOW_OCCUPANCY_FLOOR:g} (float32 subnormals: a CPU rebuild "
        "flushes them): no stored-likelihood or library comparison, and no MAP_S "
        "or remote-bin choice, of any encoding",
        "encodings": {
            "runcv": f"running-only (head_speed >= {DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC} "
            f"cm/s) refit on each fold of alternating {CV_BLOCK_S:g} s blocks; a "
            "window is scored by the fold without its center bin",
            "run": "running-only refit on every running bin",
            "can": "the decode's own (hpc_decode_masks' no_ripple training bins)",
            "running_only_leaves_out": f"running bins within {EVENT_MARGIN_BINS} "
            "bins of a decoded non-local event bin (the decoder's own labels, "
            "before the analyzed-time rule), and the decode's missing bins",
        },
    }


def run_epoch(
    epoch_id: str,
    *,
    decode_dir: Path,
    output_dir: Path,
    code: dict | None = None,
    load_inputs: Callable[[str], dict] = load_marks_and_training_mask,
    log: Callable[[str], None] = print,
) -> dict:
    """Compute and write one epoch; return its record (strict JSON types).

    ``status`` is ``"skipped"`` with ``reason`` when a decode file is missing,
    ``"failed"`` with ``error`` and ``traceback`` when any step or check fails
    (its outputs are then removed), else ``"ok"`` with the validation record.
    Every record holds ``code`` (the commit and dirty flag; default this
    work tree's) and ``decode_files`` (``decode_file_stats``, taken before the
    files are read).
    """
    require_cpu()
    if code is None:
        code = code_version(provenance_record(repository_root()))
    stamp = {"code": code, "decode_files": decode_file_stats(epoch_id, decode_dir)}
    paths = output_paths(epoch_id, output_dir)
    missing = [name for name, path in decode_files(epoch_id, decode_dir).items()
               if not path.exists()]  # fmt: skip
    if missing:
        for path in paths.values():
            path.unlink(missing_ok=True)
        return {
            "status": "skipped",
            "reason": f"no {', '.join(missing)} in {decode_dir}",
            **stamp,
        }
    started = clock.perf_counter()
    before = resource.getrusage(resource.RUSAGE_SELF)
    try:
        table, checks = epoch_table(epoch_id, decode_dir, load_inputs, log)
        write_table(table, paths["windows"])
        record = {"status": "ok", "settings": run_settings(), **stamp, **checks}
    except Exception as error:  # recorded; the run goes on
        for path in paths.values():
            path.unlink(missing_ok=True)
        record = {
            "status": "failed",
            "error": repr(error),
            "traceback": traceback.format_exc(),
            **stamp,
        }
    usage = resource.getrusage(resource.RUSAGE_SELF)
    record["wall_clock_s"] = clock.perf_counter() - started
    record["cpu_s"] = (usage.ru_utime - before.ru_utime) + (
        usage.ru_stime - before.ru_stime
    )
    # the worker's peak resident set over its life so far, so an epoch it ran
    # before counts too (ru_maxrss is in KiB on Linux)
    record["worker_peak_rss_gib"] = usage.ru_maxrss / 2**20
    ready: dict = json_ready(record)
    if ready["status"] == "ok":
        write_json(paths["validation"], ready, indent=1, default=str)
    return ready


def _run_epoch_logged(epoch_id: str, kwargs: dict, log_dir: Path) -> dict:
    """One dask task: ``run_epoch``, logged to ``logs/{epoch_id}.log``.

    When the epoch ends, pass or fail, the NWB files ``load_data`` opened through
    Spyglass are closed (``release_nwb_files``): ``run_epochs``'s workers run one
    task at a time (``threads_per_worker=1``), so no other epoch reads them.
    """

    def describe(record: dict) -> str:
        if record["status"] == "failed":
            return record["error"]
        return f"{epoch_id}: {record['status']}"

    return run_epoch_logged(
        lambda logger: run_epoch(epoch_id, log=logger.info, **kwargs),
        log_name=f"{epoch_id}_state_evidence",
        log_path=log_dir / f"{epoch_id}.log",
        start=f"{epoch_id}: start",
        describe=describe,
        log_provenance=False,
    )


def run_epochs(
    epochs: list[str], kwargs: dict, n_workers: int
) -> Iterator[tuple[str, dict]]:
    """Each epoch on its own dask CPU worker; yield records as they finish.

    No epochs make no cluster (``runs.batch.run_epochs``)."""
    from dask.distributed import LocalCluster

    log_dir = kwargs["output_dir"] / "logs"
    cluster_factory = functools.partial(
        LocalCluster,
        n_workers=n_workers,
        processes=True,
        threads_per_worker=1,
        dashboard_address=":0",  # any free port: 8787 is often taken here
    )
    yield from batch_run_epochs(
        {epoch_id: (epoch_id, kwargs, log_dir) for epoch_id in epochs},
        _run_epoch_logged,
        cluster_factory,
    )


# --- summary --------------------------------------------------------------------------
def write_csv(table: pd.DataFrame, path: Path) -> None:
    """Write ``table`` as CSV through a temporary file."""

    def write(temporary: Path) -> None:
        table.to_csv(temporary, index=False)

    write_atomically(path, write)


def readme(
    records: dict[str, dict],
    settings: dict,
    provenance: dict,
    discovery: dict,
    recomputed: dict[str, str],
) -> str:
    """The output folder's README: what was run, coverage and the caveats."""
    status = pd.Series({k: r["status"] for k, r in records.items()}, dtype=object)
    reused = sorted(set(records) - set(recomputed))
    lines = [
        "# Held-out spike evidence per decoder state",
        "",
        f"Produced by `{PRODUCED_BY}` at commit {provenance['commit']}"
        f"{' (uncommitted changes)' if provenance['dirty'] else ''}. Method and "
        "column definitions: `continuum_swr_replay.analysis.event_evidence.state_evidence`.",
        "",
        f"Epochs: {discovery['rule']}; {discovery['n_epochs']} listed"
        + (f", {discovery['n_with_all_files']} with all three decode files"
           if "n_with_all_files" in discovery else "")
        + f". {discovery['coverage']}",
        "",
        "Status: " + ", ".join(
            f"{k} {v}" for k, v in status.value_counts().sort_index().items()
        ) + f". Computed in this run: {len(recomputed)}; reused from an earlier "
        f"run with the same commit, settings and decode files: {len(reused)}"
        + (f" ({', '.join(reused)})" if reused else "") + ".",
        "",
    ]  # fmt: skip
    not_ok = {k: r for k, r in records.items() if r["status"] != "ok"}
    if not_ok:
        lines += ["| epoch | status | reason |", "|---|---|---|"]
        lines += [
            f"| {k} | {r['status']} | {r.get('reason') or r.get('error')} |"
            for k, r in sorted(not_ok.items())
        ]
        lines.append("")
    lines += ["## Settings", "", "```json", json.dumps(settings, indent=1), "```", ""]
    lines += ["## Caveats (properties of the method, not defects)", ""]
    lines += [f"- {c}" for c in caveats(records)]
    lines += [
        "",
        "## Files",
        "",
        "- `per_epoch/{epoch}_windows.parquet`, `per_epoch/{epoch}_validation.json`",
        "- `bout_stats.csv`, `calibration_stats.csv`, `trend_stats.csv`, "
        "`rate_calibration.csv`, `silence_stats.csv`",
        "- `fig_bouts_vs_matched.png`, `fig_calibration.png`, "
        "`fig_coordinated_silence.png`",
        "- `manifest.json`: settings, provenance and every epoch's record",
        "- `logs/{epoch}.log`",
        "",
    ]
    return "\n".join(lines)


def summarize(
    output_dir: Path, epochs: list[str], *, window_level: bool = False
) -> None:
    """Pool every written epoch: the summary CSVs and the three figures.

    ``window_level`` adds the window-level columns to the CSVs.
    """
    frames = [
        read_table(output_paths(epoch_id, output_dir)["windows"]) for epoch_id in epochs
    ]
    if not frames:
        print("no epoch written; no summary", flush=True)
        return
    windows = pd.concat(frames, ignore_index=True)
    started = clock.perf_counter()
    summary = summarize_state_evidence(windows, window_level=window_level)
    print(f"summary of {len(epochs)} epochs in {clock.perf_counter() - started:.0f} s")
    for name, file_name in [
        ("bouts", "bout_stats.csv"),
        ("calibration", "calibration_stats.csv"),
        ("trends", "trend_stats.csv"),
        ("rate_calibration", "rate_calibration.csv"),
        ("silence", "silence_stats.csv"),
    ]:
        write_csv(summary[name], output_dir / file_name)
    figure_bouts(windows, summary["bouts"], output_dir / "fig_bouts_vs_matched.png")
    figure_calibration(summary["calibration"], output_dir / "fig_calibration.png")
    figure_silence(summary["silence"], output_dir / "fig_coordinated_silence.png")
    primary = summary["bouts"][summary["bouts"].primary]
    shown = ["state", "regime", "metric", "n", "n_epochs", "epoch_summary",
             "animal_estimate", "animal_ci_lo", "animal_ci_hi", "p_animal_t",
             "animals_pos", "epochs_pos", "diff_animal_estimate", "diff_animal_ci_lo",
             "diff_animal_ci_hi", "diff_p_animal_t", "diff_animals_pos"]  # fmt: skip
    print(primary[shown].to_string(index=False), flush=True)


def build_parser() -> argparse.ArgumentParser:
    """The command-line arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--epochs",
        nargs="+",
        help="HPC epoch ids, such as chimi20200225_02_r1_HPC (default: every "
        "canonical HPC decode in --decode-dir).",
    )
    parser.add_argument(
        "--decode-dir",
        type=Path,
        default=processed_data_dir(),
        help="Where the decodes are read from (default: Processed-Data).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=processed_data_dir()
        / f"_refresh_{date.today():%Y%m%d}"
        / STATE_EVIDENCE_DIR,
        help="The only place written to (default: "
        "Processed-Data/_refresh_<today>/state_evidence).",
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=8,
        help="Dask CPU worker processes, one epoch each at a time (default 8).",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Recompute epochs already written."
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Run no epoch: re-make the pooled outputs (the summary CSVs and the "
        "three figures) of --output-dir from its stored per-epoch windows, over "
        "the epochs its manifest.json marks ok and with that manifest's "
        "window-level setting, and add a dated note to its README.md. Decodes "
        "nothing; manifest.json and the per-epoch files are not changed.",
    )
    parser.add_argument(
        "--window-level-stats",
        action="store_true",
        help="Also compute the window-level columns (*_window_level), which treat "
        "windows as independent; for comparison with the prototype only, not for "
        "inference. Adds about an hour to a summary of every epoch.",
    )
    return parser


def resummarize(output_dir: Path) -> None:
    """Re-make ``output_dir``'s pooled outputs from its stored per-epoch windows
    (``--summary-only``): :func:`summarize` over the epochs its manifest marks
    ok, with the manifest's window-level setting, then a dated note at the end
    of its README. Decodes nothing and writes nothing else."""
    manifest = json.loads((output_dir / "manifest.json").read_text())
    ok = sorted(k for k, r in manifest["epochs"].items() if r["status"] == "ok")
    window_level = bool(manifest.get("window_level_stats", False))
    written = [
        output_dir / name
        for name in (
            "bout_stats.csv", "calibration_stats.csv", "trend_stats.csv",
            "rate_calibration.csv", "silence_stats.csv", "fig_bouts_vs_matched.png",
            "fig_calibration.png", "fig_coordinated_silence.png", "README.md",
        )
    ]  # fmt: skip
    print("writes:", *(str(path.resolve()) for path in written), sep="\n  ")
    summarize(output_dir, ok, window_level=window_level)
    provenance = provenance_record(repository_root())
    note = (
        f"\n{date.today():%Y-%m-%d}: the summary CSVs and the three figures were "
        f"rewritten at commit {provenance['commit']}"
        f"{' (uncommitted changes)' if provenance['dirty'] else ''} from the stored "
        f"per-epoch windows of the {len(ok)} ok epochs (`run_state_evidence.py "
        "--summary-only`; no epoch recomputed). An animal's value is the median of "
        "its epochs' values for the log-likelihood ratios and their calibration "
        "slopes and the mean for counts, shares and distances "
        "(`state_evidence.summary.animal_step`); every interval is "
        "`state_evidence.summary.nested_intervals`' (the nested bootstrap of the "
        "animals and their epochs, every drawn copy apart, each replicate with the "
        "same estimator). The caveat above that calls an animal's summary the mean "
        "of its epochs' values describes the earlier rule.\n"
    )
    readme = output_dir / "README.md"
    readme.write_text(readme.read_text() + note)


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.summary_only:
        resummarize(args.output_dir.resolve())
        return
    if args.epochs:
        # a requested epoch the register does not analyze is refused first
        requested_analyzed(args.epochs)
    decode_dir, output_dir = args.decode_dir.resolve(), args.output_dir.resolve()
    if output_dir == decode_dir:
        parser.error("--output-dir must not be the decode folder itself")
    # before the workers start: they inherit this limit
    old_soft, new_soft = raise_open_file_limit()
    print(f"open-file soft limit {old_soft} -> {new_soft}", flush=True)
    epochs = args.epochs or canonical_epochs(decode_dir)
    if not epochs:
        sys.exit(f"No analyzed epoch's HPC decode in {decode_dir}.")
    discovery: dict[str, Any] = {
        "rule": (
            "the epochs given with --epochs"
            if args.epochs
            else "every epoch the epoch register analyzes with a canonical HPC "
            f"decode file in {decode_dir}"
        ),
        "n_epochs": len(epochs),
        "coverage": "Coverage against the canonical epoch list is the audit's "
        "job; this script does not check it.",
    }
    if not args.epochs:
        discovery["n_with_all_files"] = sum(
            all(path.exists() for path in decode_files(e, decode_dir).values())
            for e in epochs
        )

    provenance = provenance_record(repository_root())
    code = code_version(provenance)
    settings = run_settings()
    output_dir.mkdir(parents=True, exist_ok=True)
    records: dict[str, dict] = {}
    recomputed: dict[str, str] = {}
    to_run = []
    for epoch_id in epochs:
        paths = output_paths(epoch_id, output_dir)
        previous = (
            json.loads(paths["validation"].read_text())
            if paths["validation"].exists()
            else None
        )
        reason = (
            "--overwrite"
            if args.overwrite
            else reuse_reason(
                previous,
                settings=settings,
                code=code,
                decode_stats=decode_file_stats(epoch_id, decode_dir),
                windows_written=paths["windows"].exists(),
            )
        )
        if reason is None and previous is not None:
            records[epoch_id] = previous
            print(f"{epoch_id}: reused (same commit, settings and decode files)")
        else:
            recomputed[epoch_id] = str(reason)
            to_run.append(epoch_id)
            print(f"{epoch_id}: to compute ({reason})", flush=True)

    def write_manifest() -> None:
        write_json(
            output_dir / "manifest.json",
            {
                "produced_by": PRODUCED_BY,
                "provenance": provenance,
                "settings": settings,
                "window_level_stats": args.window_level_stats,
                "decode_dir": str(decode_dir),
                "discovery": discovery,
                "reused": sorted(set(records) - set(recomputed)),
                "recomputed": dict(sorted(recomputed.items())),
                "epochs": {k: records[k] for k in sorted(records)},
            },
            indent=1,
            default=str,
        )

    print(
        f"{len(to_run)} of {len(epochs)} epochs to run on {args.n_workers} workers; "
        f"logs in {output_dir / 'logs'}",
        flush=True,
    )
    kwargs = {"decode_dir": decode_dir, "output_dir": output_dir, "code": code}
    for number, (epoch_id, record) in enumerate(
        run_epochs(to_run, kwargs, args.n_workers), start=1
    ):
        records[epoch_id] = record
        detail = (
            record.get("reason")
            or record.get("error")
            or (
                f"{record['wall_clock_s']:.0f} s, peak RSS {record['worker_peak_rss_gib']:.1f} GiB"
            )
        )
        print(
            f"[{number}/{len(to_run)}] {epoch_id}: {record['status']} ({detail})",
            flush=True,
        )
        write_manifest()
    write_manifest()
    ok = [k for k in sorted(records) if records[k]["status"] == "ok"]
    summarize(output_dir, ok, window_level=args.window_level_stats)
    (output_dir / "README.md").write_text(
        readme(records, settings, provenance, discovery, recomputed)
    )
    # a record that is not ok (failed, or skipped for a missing decode file)
    failed = [k for k, r in records.items() if r["status"] != "ok"]
    if failed:
        sys.exit(f"{len(failed)} epochs failed: {', '.join(sorted(failed))}")


if __name__ == "__main__":
    main()
