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

Outputs, under ``--output-dir``:

- ``event_spike_evidence_metrics.parquet`` (``SPIKE_EVIDENCE_METRICS``): one row
  per scored event or quiet window of every epoch analyzed; the events summary
  reads it (``event_statistics.spike_evidence_statistics``, also printed here).
- ``event_spike_evidence_left_out.csv``: per epoch, the place bins of
  subnormal occupancy and the events counted or left out for them.
- with ``--make-figures``, three diagnostic PNGs per epoch
  (``visualization.spike_evidence_figures.render_session_figures``).

Usage
-----
    # one session
    uv run python scripts/event_evidence/analyze_event_spike_evidence.py \
        --epoch-identifier chimi20200213_02_r1_HPC --make-figures

    # all HPC sessions for an animal (metrics only, aggregated)
    uv run python scripts/event_evidence/analyze_event_spike_evidence.py --animal chimi
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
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
from continuum_swr_replay.paths import processed_data_dir
from continuum_swr_replay.runs.io import requested_analyzed
from continuum_swr_replay.runs.per_epoch_run import exit_if_failed
from continuum_swr_replay.tables.io import write_atomically
from continuum_swr_replay.visualization.spike_evidence_figures import (
    render_session_figures,
)

# --- Parameters ---------------------------------------------------------------
N_SAMPLE_PER_GROUP = 30

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_DIR = _REPO_ROOT / "logs" / "reality_marks_cache"
DEFAULT_OUTPUT_DIR = _REPO_ROOT / "paper" / "figures" / "reality"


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
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--n-sample", type=int, default=N_SAMPLE_PER_GROUP)
    parser.add_argument(
        "--likelihood",
        choices=("stored", "rebuild"),
        default="stored",
        help="the decode's stored log_likelihood (default) or a CPU rebuild",
    )
    parser.add_argument(
        "--make-figures", action="store_true", help="render per-session figures"
    )
    args = parser.parse_args(argv)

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
    print(f"Analyzing {len(sessions)} session(s)")

    all_metrics = []
    left_out_rows = []
    failed: dict[str, str] = {}
    for epoch_id in sessions:
        try:
            metrics_df, context = analyze_session(
                epoch_id, args.cache_dir, args.n_sample, likelihood=args.likelihood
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
            render_session_figures(metrics_df, context, args.output_dir)

    if not all_metrics:
        print("No sessions analyzed.")
        exit_if_failed(failed)
        return
    metrics = pd.concat(all_metrics, ignore_index=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_atomically(
        args.output_dir / SPIKE_EVIDENCE_METRICS, lambda path: metrics.to_parquet(path)
    )
    pd.DataFrame(left_out_rows).to_csv(
        args.output_dir / "event_spike_evidence_left_out.csv", index=False
    )
    print(
        f"\nWrote metrics ({len(metrics)} events) and left-out counts to "
        f"{args.output_dir}"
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
