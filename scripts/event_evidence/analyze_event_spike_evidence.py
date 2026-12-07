"""Spike-evidence reality analysis for non-SWR non-local events.

Tests whether non-local decoding events that do not overlap a sharp-wave
ripple (SWR) are *real* — driven by spikes that genuinely represent a remote
location — rather than decoding artifacts produced by the prior when spikes
are sparse or non-spatial.

The key idea: the decoder reports ``posterior = likelihood x prior``. Artifacts
produce a confident *posterior* via the *prior* while the *likelihood* (the
spike evidence) stays uninformative. So we read the **prior-excluded
clusterless spike likelihood** over track positions for each event and ask
whether it supports the decoded position over the animal's own position,
above a matched non-event immobility baseline.

The likelihood is the decode's own: the ``log_likelihood`` the HPC decode
stores in ``results.nc`` beside the posterior (``--likelihood stored``, the
default). Its Non-Local Continuous columns at the interior bins are the
non-local likelihood (the Fragmented columns are the same). Row ``k`` holds the
spikes in ``[t_k, t_{k+1})``, so an event of bins ``s..e`` spans
``[t_s, t_{e+1})`` and its spikes are counted over that span.
``--likelihood rebuild`` instead recomputes it on the CPU from the saved
encoding model and the event's marks (``state_evidence.event_likelihood``);
that rebuild bins spikes on the window's own axis, so its last row holds no
spike, and it is kept as the reference the stored path was checked against
(rows ``s..e`` of the stored likelihood equal the rebuild over ``s..e+1`` to
float32 rounding).

This script is the driver: the arguments, the loop over epochs and the files.
Each epoch's events are sampled and scored by
``analysis.event_evidence.spike_evidence_epoch.analyze_session``; the per-event
metrics are computed by ``analysis.event_evidence.spike_evidence`` (which also
builds the event groups and quiet windows; all bin lookups use native
track-graph distance):

- ``dll_animal`` = mean_t [ logL_t(MAP_t) - logL_t(animal_t) ]: does the spike
  likelihood favor the decoded position over the animal's? Real > 0.
- ``dll_per_spike`` = sum_t(logL(MAP) - logL(animal)) / n_spikes: per-spike
  fidelity (real-but-small vs uninformative spikes).
- ``n_spikes`` / ``n_tetrodes``: population engagement (rules out a spike vacuum).
- ``dist_to_gpi_peak``: track distance from the event MAP to the
  ground-process-intensity peak, vs a random-position reference (content
  specificity).

The matched non-event immobility baseline is the null (its dll_animal and
dll_per_spike sit at ~0).

A real place bin whose stored occupancy is above 0 and below
``UNDERFLOW_OCCUPANCY_FLOOR`` (float32 subnormals where the animal never went; a
GPU decode keeps them, the CPU flushes them to zero;
``subnormal_occupancy_bin_mask``) has a CPU likelihood that is not the decode's,
up to 20 nats per spike off (D1). The stored likelihood is the decode's, so it
scores every event; ``event_spike_evidence_left_out.csv`` counts per epoch the
events (and baseline windows) with a scored bin whose MAP is in a flagged bin
(``n_events_map_in_flagged_bins``). Only the rebuild leaves them out
(``n_events_left_out``).

Outputs, under ``--output-dir`` (default ``logs/event_spike_evidence_diagnostics/``
under the checkout; the batch's are below):

- ``event_spike_evidence_metrics.parquet`` (``SPIKE_EVIDENCE_METRICS``): one row
  per scored event or quiet window of every epoch analyzed; the events summary
  reads it (``event_statistics.spike_evidence_statistics``, also printed here).
- ``event_spike_evidence_left_out.csv``: per epoch, the place bins of
  subnormal occupancy and the events counted or left out for them.
- with ``--make-figures``, three diagnostic PNGs per epoch
  (``visualization.spike_evidence_figures.render_session_figures``).

The batch (``--jobs N``) is the run the events summary and
``measure_ripple_class_structure.py`` read. It scores each selected epoch
(``--all``: the epoch register's analyzed epochs with a decode,
:func:`find_sessions`) in its own process, a fresh interpreter of this script
for that one epoch, ``N`` at once. Each process runs on the CPU with two threads
(``JAX_PLATFORMS=cpu`` and ``runs.threads.BLAS_THREAD_VARIABLES`` set to 2,
:func:`epoch_environment`), and its output goes to
``logs/event_spike_evidence/<epoch>.log`` under the checkout. Its tables go to
``event_spike_evidence/<epoch>/`` under the processed-data root
(``paths.event_spike_evidence_dir``; ``--output-dir`` is refused). An epoch is
written under ``.partial/<epoch>/`` there first and moved into place when its
metrics file is complete, so a stopped run never leaves half an epoch where the
readers look. An epoch whose metrics file is in place is skipped: a stopped run
is resumed by running it again, and an epoch is redone by deleting its folder
(and its record); a folder without its metrics file fails the epoch. One line
per epoch is printed (``<epoch> ok <s>s``, ``skip`` or ``FAILED``), then
``EVENT_SPIKE_EVIDENCE_DONE``; when an epoch failed, the others still run and
the run exits with an error naming it.

The batch scores every event: ``--n-sample`` is ``BATCH_N_SAMPLE`` unless given,
more than any epoch's events in a group, so sampling leaves no event out. The
events summary reads the events that start inside a well visit, matched to the
event table by epoch and start, and a sample would leave some of them unscored.
The single-epoch default (``N_SAMPLE_PER_GROUP``) is for a quick look.

Each epoch the batch scores or fails gets a record,
``<epoch>_event_spike_evidence.json`` beside the epoch folders, with the run's
settings and the code's provenance (``runs.epoch_records.write_record``), and the
run's ``manifest.json`` is gathered from the records at the end
(``runs.epoch_records.gather_manifest``). Both sit at the top of the folder,
where the readers' pattern (``*/event_spike_evidence_metrics.parquet``) does
not look. A run whose settings differ from those of a record in the folder is
refused before any epoch runs.

Usage
-----
    # one session
    uv run python scripts/event_evidence/analyze_event_spike_evidence.py \
        --epoch-identifier chimi20200213_02_r1_HPC --make-figures

    # all HPC sessions for an animal (metrics only, aggregated)
    uv run python scripts/event_evidence/analyze_event_spike_evidence.py --animal chimi

    # the run the events summary reads: every epoch, 8 at once, in tmux
    tmux new -s event_spike_evidence 'uv run --frozen python \
        scripts/event_evidence/analyze_event_spike_evidence.py --all --jobs 8'
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from continuum_swr_replay.analysis.event_definition.immobility import (
    EventDefinitionError,
)
from continuum_swr_replay.analysis.event_evidence.spike_evidence import (
    SPIKE_EVIDENCE_METRICS,
)
from continuum_swr_replay.analysis.event_evidence.spike_evidence_epoch import (
    analyze_session,
)
from continuum_swr_replay.analysis.event_properties import (
    event_statistics,
)
from continuum_swr_replay.data_loaders.epoch_register import (
    analyzed_decode_files,
)
from continuum_swr_replay.decoding.files import (
    DETECTOR_SUFFIX,
    decode_paths,
    epoch_identifier_of,
)
from continuum_swr_replay.decoding.identifiers import (
    parse_epoch_identifier,
)
from continuum_swr_replay.paths import (
    event_spike_evidence_dir,
    processed_data_dir,
    repository_root,
)
from continuum_swr_replay.runs.batch import not_ok
from continuum_swr_replay.runs.epoch_records import (
    gather_manifest,
    read_record,
    same_run,
    write_record,
)
from continuum_swr_replay.runs.io import requested_analyzed, sha256_file
from continuum_swr_replay.runs.per_epoch_run import exit_if_failed
from continuum_swr_replay.runs.provenance import produced_by, provenance_record
from continuum_swr_replay.runs.threads import BLAS_THREAD_VARIABLES
from continuum_swr_replay.tables.io import write_atomically
from continuum_swr_replay.visualization.spike_evidence_figures import (
    render_session_figures,
)

# --- Parameters ---------------------------------------------------------------
N_SAMPLE_PER_GROUP = 30
BATCH_N_SAMPLE = 1_000_000
"""The batch's ``--n-sample``: more than any epoch's events, so every event is
scored."""
EPOCH_THREADS = 2
"""The threads of each epoch's process in the batch: one epoch is a serial CPU
job."""
RECORD_NAME = "event_spike_evidence"
"""The batch's records, ``<epoch>_event_spike_evidence.json``."""
PARTIAL = ".partial"
PRODUCED_BY = produced_by(__file__)

CACHE_DIR = Path("logs") / "reality_marks_cache"
"""The default ``--cache-dir``, under the checkout (:func:`default_cache_dir`)."""
OUTPUT_DIR = Path("logs") / "event_spike_evidence_diagnostics"
"""The default ``--output-dir`` of a run without ``--jobs``, under the checkout
(:func:`default_output_dir`): its metrics, left-out counts and diagnostic
figures."""


def default_cache_dir() -> Path:
    """:data:`CACHE_DIR` under the checkout (``paths.repository_root``, read
    when called)."""
    return repository_root() / CACHE_DIR


def default_output_dir() -> Path:
    """:data:`OUTPUT_DIR` under the checkout (``paths.repository_root``, read
    when called)."""
    return repository_root() / OUTPUT_DIR


# --- Session / epoch helpers --------------------------------------------------
def find_sessions(animal: str | None) -> list[str]:
    """Return analyzed HPC epoch identifiers with detector + results + data_over_time.

    The epoch register's analyzed epochs (``analyzed_decode_files``), never a
    glob, so a pending epoch's decode in the folder is not read.
    """
    out = []
    for det in analyzed_decode_files(processed_data_dir(), DETECTOR_SUFFIX):
        epoch_id = epoch_identifier_of(det, DETECTOR_SUFFIX)
        if animal is not None and parse_epoch_identifier(epoch_id).animal != animal:
            continue
        paths = decode_paths(epoch_id, processed_data_dir())
        if paths.results.exists() and paths.data_over_time.exists():
            out.append(epoch_id)
    return out


# --- Batch: one process per epoch ---------------------------------------------
def epoch_environment() -> dict[str, str]:
    """An epoch process's environment: this one's, on the CPU, with
    ``EPOCH_THREADS`` BLAS and OpenMP threads."""
    return {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        **{name: str(EPOCH_THREADS) for name in BLAS_THREAD_VARIABLES},
    }


def epoch_log_path(epoch_id: str) -> Path:
    """Where an epoch process's output goes: ``logs/event_spike_evidence/`` under
    the checkout."""
    return repository_root() / "logs" / "event_spike_evidence" / f"{epoch_id}.log"


def batch_settings(args: argparse.Namespace) -> dict:
    """The settings each epoch of the batch is scored with: the batch's
    ``--n-sample`` (``BATCH_N_SAMPLE`` unless given), ``--likelihood`` and
    ``--make-figures``."""
    return {
        "n_sample": BATCH_N_SAMPLE if args.n_sample is None else args.n_sample,
        "likelihood": args.likelihood,
        "make_figures": args.make_figures,
    }


def epoch_arguments(
    epoch_id: str, args: argparse.Namespace, output_dir: Path
) -> list[str]:
    """This script's arguments for one epoch of the batch, written to
    ``output_dir``."""
    settings = batch_settings(args)
    arguments = [
        "--epoch-identifiers",
        epoch_id,
        "--n-sample",
        str(settings["n_sample"]),
        "--likelihood",
        settings["likelihood"],
        "--output-dir",
        str(output_dir),
        "--cache-dir",
        str(args.cache_dir),
    ]
    if settings["make_figures"]:
        arguments.append("--make-figures")
    return arguments


def run_epoch_process(arguments: Sequence[str], log_path: Path) -> int:
    """Run this script for one epoch in a fresh interpreter, its output to
    ``log_path``; return its exit status."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        return subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), *arguments],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=epoch_environment(),
            cwd=repository_root(),
            check=False,
        ).returncode


def score_epoch(
    epoch_id: str, args: argparse.Namespace, output_dir: Path
) -> tuple[str, dict | None]:
    """Score one epoch of the batch into ``output_dir / epoch_id``.

    Returns
    -------
    line : str
        The epoch's printed line: ``ok <s>s``, ``skip`` or ``FAILED``.
    record : dict or None
        Its record; None when it was skipped.
    """
    done = output_dir / epoch_id
    if (done / SPIKE_EVIDENCE_METRICS).is_file():
        return f"{epoch_id} skip", None
    if done.exists():
        error = f"{done} exists without {SPIKE_EVIDENCE_METRICS}; delete it"
        return f"{epoch_id} FAILED: {error}", {"status": "failed", "error": error}
    partial = output_dir / PARTIAL / epoch_id
    if partial.exists():
        shutil.rmtree(partial)
    log_path = epoch_log_path(epoch_id)
    started = time.monotonic()
    status = run_epoch_process(epoch_arguments(epoch_id, args, partial), log_path)
    seconds = round(time.monotonic() - started)
    record = {"seconds": seconds, "log": str(log_path.relative_to(repository_root()))}
    # the epoch is done only when its process exited 0 and wrote its metrics
    if status == 0 and (partial / SPIKE_EVIDENCE_METRICS).is_file():
        partial.rename(done)
        metrics_sha256 = sha256_file(done / SPIKE_EVIDENCE_METRICS)
        return f"{epoch_id} ok {seconds}s", {
            "status": "ok",
            "metrics_sha256": metrics_sha256,
            **record,
        }
    error = f"exit status {status}" if status else "no metrics file written"
    return f"{epoch_id} FAILED {seconds}s", {
        "status": "failed",
        "error": error,
        **record,
    }


def run_batch(epochs: Sequence[str], args: argparse.Namespace) -> None:
    """Score ``epochs``, ``args.jobs`` at once, one process each, into
    ``event_spike_evidence/<epoch>/`` (the module docstring); write each
    epoch's record and gather the manifest; exit with an error if an epoch
    failed."""
    if not epochs:
        raise SystemExit("no analyzed epoch with a decode under the data root")
    output_dir = event_spike_evidence_dir()
    header = {
        "produced_by": PRODUCED_BY,
        "provenance": provenance_record(repository_root()),
        "settings": batch_settings(args),
        "inputs": {},
    }
    other = [
        epoch_id
        for epoch_id in epochs
        if (record := read_record(output_dir, epoch_id, RECORD_NAME)) is not None
        and not same_run(record, header)
    ]
    if other:
        raise SystemExit(
            f"{len(other)} epochs in {output_dir} were scored with other settings "
            f"than {header['settings']}: {other[:3]}. Run with their settings, or "
            "delete their folders and records."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(epochs)} epochs, {args.jobs} at once, into {output_dir}", flush=True)
    failed = {}
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {
            pool.submit(score_epoch, epoch_id, args, output_dir): epoch_id
            for epoch_id in epochs
        }
        for future in as_completed(futures):
            epoch_id = futures[future]
            line, record = future.result()
            print(line, flush=True)
            if record is None:
                continue
            write_record(output_dir, epoch_id, RECORD_NAME, header, record)
            if not_ok(record):
                failed[epoch_id] = record
    gather_manifest(output_dir, RECORD_NAME, header)
    if failed:
        print(
            "EVENT_SPIKE_EVIDENCE_FAILED: see the FAILED lines and "
            "logs/event_spike_evidence/",
            file=sys.stderr,
        )
        exit_if_failed(failed)
    partial = output_dir / PARTIAL
    if partial.is_dir() and not any(partial.iterdir()):
        partial.rmdir()
    print("EVENT_SPIKE_EVIDENCE_DONE", flush=True)


# --- CLI ----------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--epoch-identifier", help="single session, e.g. chimi20200213_02_r1_HPC"
    )
    g.add_argument("--animal", help="run all HPC sessions for this animal")
    g.add_argument("--epoch-identifiers", help="comma-separated list of sessions")
    g.add_argument("--all", action="store_true", help="run every HPC session")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help=f"the marks cache; default {CACHE_DIR} under the checkout",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=f"default {OUTPUT_DIR} under the checkout; not with --jobs",
    )
    parser.add_argument(
        "--n-sample",
        type=int,
        default=None,
        help=f"events sampled per group; default {N_SAMPLE_PER_GROUP}, "
        f"with --jobs {BATCH_N_SAMPLE} (every event)",
    )
    parser.add_argument(
        "--likelihood",
        choices=("stored", "rebuild"),
        default="stored",
        help="the decode's stored log_likelihood (default) or a CPU rebuild",
    )
    parser.add_argument(
        "--make-figures", action="store_true", help="render per-session figures"
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=None,
        help="the batch: each epoch in its own process, this many at once, into "
        "event_spike_evidence/<epoch>/ under the data root (module docstring)",
    )
    args = parser.parse_args(argv)
    if args.cache_dir is None:
        args.cache_dir = default_cache_dir()
    if args.jobs is not None:
        if args.jobs < 1:
            parser.error("--jobs must be at least 1")
        if args.output_dir is not None:
            parser.error(
                "--jobs writes to event_spike_evidence/ under the data root; "
                "drop --output-dir"
            )

    if args.epoch_identifier or args.epoch_identifiers:
        sessions = (
            [args.epoch_identifier]
            if args.epoch_identifier
            else [s.strip() for s in args.epoch_identifiers.split(",")]
        )
        # a requested epoch the register does not analyze is refused first
        requested_analyzed(sessions)
    elif args.all:
        sessions = find_sessions(None)
    else:
        sessions = find_sessions(args.animal)
    if args.jobs is not None:
        run_batch(sessions, args)
        return
    output_dir = default_output_dir() if args.output_dir is None else args.output_dir
    n_sample = N_SAMPLE_PER_GROUP if args.n_sample is None else args.n_sample
    print(f"Analyzing {len(sessions)} session(s)")

    all_metrics = []
    left_out_rows = []
    failed: dict[str, str] = {}
    for epoch_id in sessions:
        try:
            metrics_df, context = analyze_session(
                epoch_id, args.cache_dir, n_sample, likelihood=args.likelihood
            )
        except EventDefinitionError:
            # A malformed saved event cohort invalidates the multi-session
            # comparison. Abort instead of writing a selectively incomplete
            # QA result.
            raise
        except Exception as exc:  # log and continue; the run exits with it at the end
            print(f"  {epoch_id}: FAILED ({type(exc).__name__}: {exc})")
            failed[epoch_id] = f"{type(exc).__name__}: {exc}"
            continue
        all_metrics.append(metrics_df)
        left_out = context["left_out"]
        left_out_rows.append(
            {
                "epoch_id": epoch_id,
                "floor": left_out["floor"],
                "n_underflowed_bins": len(left_out["bins"]),
                "n_events": left_out["n_events"],
                "n_events_left_out": left_out["n_events_left_out"],
                "n_events_map_in_flagged_bins": left_out[
                    "n_events_map_in_flagged_bins"
                ],
            }
        )
        if left_out["n_events_left_out"]:
            print(
                f"    {epoch_id}: {left_out['n_events_left_out']} of "
                f"{left_out['n_events']} events left out (MAP in the "
                f"{len(left_out['bins'])} real bins with 0 < occupancy < "
                f"{left_out['floor']:g})"
            )
        med = metrics_df.groupby("group")["dll_per_spike"].median()
        print(
            f"  {epoch_id}: per-spike dLL by group -> "
            + ", ".join(f"{k}={v:.2f}" for k, v in med.items())
        )
        if args.make_figures:
            render_session_figures(metrics_df, context, output_dir)

    if not all_metrics:
        print("No sessions analyzed.")
        exit_if_failed(failed)
        return
    metrics = pd.concat(all_metrics, ignore_index=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_atomically(
        output_dir / SPIKE_EVIDENCE_METRICS, lambda path: metrics.to_parquet(path)
    )
    pd.DataFrame(left_out_rows).to_csv(
        output_dir / "event_spike_evidence_left_out.csv", index=False
    )
    print(
        f"\nWrote metrics ({len(metrics)} events) and left-out counts to {output_dir}"
    )
    if "baseline" not in set(metrics["group"]):
        exit_if_failed(failed)
        return
    # the statistics the events summary reports from these metrics; they refuse
    # a run in which an epoch has no quiet window to compare with
    statistics = event_statistics.spike_evidence_statistics(metrics, "baseline")
    print(
        "\nEach group against the matched quiet windows: animal-first medians, and the "
        "epochs and animals whose median dLL/spike is above their own baseline's "
        "(event_statistics.spike_evidence_statistics):"
    )
    print(
        statistics.assign(
            n_animals_scored=metrics.groupby("group")["animal"].nunique()
        ).to_string()
    )
    exit_if_failed(failed)


if __name__ == "__main__":
    main()
