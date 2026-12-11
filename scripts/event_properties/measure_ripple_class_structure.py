"""One class or two: do SWR-coupled and non-SWR non-local events differ by kind or by degree of ripple power?

Two tests over the immobile non-local events of the canonical event table that
start inside a well visit (``cohort_selection.select_analyzed_events``; the
``measure`` stage measures every event, the ``analyze`` stage reads the
selected ones) (``analysis.event_properties.class_or_continuum`` holds the
method):

1. **One mode or two.** Per animal and pooled, the distribution of event ripple
   power (the event's peak and mean of the z-scored Kay consensus, and the Kay
   detector's own criterion around the event), with Hartigan's dip test,
   Sarle's coefficient (descriptive) and the KDE's modes, against the Kay
   threshold. Calibrated first on simulated unimodal samples matched to each
   animal's mean, SD and skew, and on two-class mixtures at the observed
   separation of the labels.
2. **A step at the threshold.** Per animal and property: ``y ~ s(power)``
   against ``y ~ s(power) + label``, with and without a smooth of log
   duration, by held-out squared error (5 folds grouped by epoch) and by the
   label term with an epoch-clustered 95 % interval. With the event's peak or
   mean power (label ``is_swr``, rows in the common support), and as a sharp
   discontinuity design on the detector's criterion (label ``criterion >= 2``,
   rows within ``--window`` z of the threshold). Calibrated on simulated data:
   a planted step or none, and one continuum labeled by the Kay rule on a
   simulated ripple trace.

Stage ``measure`` reads each epoch's decode frame through the SWR source (its
sha256 must be the one the event features run recorded) and writes, per event,
the event's peak and mean ripple power and the Kay criterion, and whether its
rows hold an SWR label (``criterion/<epoch>.parquet``). Stage ``analyze``
writes the tables, figures and ``manifest.json`` to
``Processed-Data/ripple_class_structure/``.

Usage::

    uv run python scripts/event_properties/measure_ripple_class_structure.py measure \\
        --n-workers 8 [--epochs chimi20200212_02_r1_HPC]
    uv run python scripts/event_properties/measure_ripple_class_structure.py analyze
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

from continuum_swr_replay import pinned_runs
from continuum_swr_replay.analysis.constants import REMOTE_CM
from continuum_swr_replay.analysis.detector_comparison import (
    inventory_run,
)
from continuum_swr_replay.analysis.detector_comparison.features import (
    grid_rows,
)
from continuum_swr_replay.analysis.detector_comparison.schema import (
    native_event_keys,
)
from continuum_swr_replay.analysis.event_definition import analyzed_time
from continuum_swr_replay.analysis.event_definition.analysis_rules import analysis_rules
from continuum_swr_replay.analysis.event_definition.analyzed_time import read_swr_table
from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    count_visit_context,
    select_analyzed_events,
)
from continuum_swr_replay.analysis.event_definition.swr_source import (
    event_epoch_ids,
)
from continuum_swr_replay.analysis.event_evidence.spike_evidence import (
    SPIKE_EVIDENCE_METRICS,
)
from continuum_swr_replay.analysis.event_properties import (
    class_or_continuum as cc,
)
from continuum_swr_replay.paths import (
    RIPPLE_CLASS_STRUCTURE_DIR,
    event_features_root,
    event_spike_evidence_dir,
    processed_data_dir,
    replay_content_dir,
    table_path,
)
from continuum_swr_replay.runs.io import (
    files_sha256,
    ok_table_paths,
    remove_unanalyzed_epoch_files,
    sha256_file,
    write_json,
)
from continuum_swr_replay.runs.per_epoch_run import (
    attempt,
    epochs_to_measure,
    exit_if_failed,
    write_measured,
)
from continuum_swr_replay.runs.provenance import (
    described_commit,
    produced_by,
)
from continuum_swr_replay.tables.io import write_parquet_atomically
from continuum_swr_replay.visualization import class_structure_panels as panels


def out_dir() -> Path:
    return processed_data_dir() / RIPPLE_CLASS_STRUCTURE_DIR


# --- stage measure -------------------------------------------------------------


def measure_epoch(job: tuple[str, str, pd.DataFrame]) -> pd.DataFrame:
    """One epoch's events: peak, mean and criterion of the ripple power, and
    whether their rows hold an SWR label of the frame."""
    identifier, expected_sha256, events = job
    dot = analyzed_time.read_verified_dot_with_swr_source(
        inventory_run.decode_path(identifier), expected_sha256
    )
    first, n_rows = grid_rows(dot.index.to_numpy(dtype=np.float64), events)
    try:
        power = cc.event_ripple_power(
            dot["SWR_zscore"].to_numpy(dtype=np.float64),
            dot["SWR_event"].to_numpy() > 0,
            first,
            n_rows,
        )
    except ValueError as error:
        raise ValueError(f"{identifier}: {error}") from error
    return pd.DataFrame(
        {
            "event_id": events.event_id.to_numpy(),
            "epoch_id": identifier,
            "decode_sha256": expected_sha256,
            "first_row": first,
            "n_rows": n_rows,
            **power,
        }
    )


def run_measure(args: argparse.Namespace) -> None:
    event_table = table_path("event_table", replay_content_dir())
    events = read_swr_table(event_table)
    events = events.assign(epoch_id=event_epoch_ids(events))
    by_epoch = dict(tuple(events.groupby("epoch_id")))
    jobs = [
        (
            identifier,
            decode_sha256,
            by_epoch[identifier][["event_id", "event_start_s", "event_end_s"]],
        )
        for identifier, decode_sha256 in epochs_to_measure(
            events["epoch_id"], str(event_table), args.epochs
        )
    ]
    folder = out_dir() / "criterion"
    folder.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.n_workers) as pool:
        failed = write_measured(
            jobs,
            pool.map(partial(attempt, measure_epoch), jobs),
            write_parquet_atomically,
            folder,
            lambda table: f"{len(table)} events",
        )
    if not args.epochs and not failed:
        remove_unanalyzed_epoch_files(folder, "*.parquet")
    exit_if_failed(failed)


# --- stage analyze: inputs -------------------------------------------------------


def load_events() -> tuple[pd.DataFrame, dict[str, Any]]:
    """The canonical events that start inside a well visit, with their ripple
    power, spike counts and spike evidence.

    The spike counts are read from the features tables of the epochs the event
    features run's manifest marks ``ok`` (``runs.io.ok_table_paths``)."""
    event_table = table_path("event_table", replay_content_dir())
    table = read_swr_table(event_table)
    events = select_analyzed_events(table)
    n_events = len(events)
    if not events.whole_event_speed_eligible.all():
        raise ValueError(
            "the event table holds events that are not whole-event immobile"
        )

    criterion_paths = sorted((out_dir() / "criterion").glob("*.parquet"))
    criterion = pd.concat(map(pd.read_parquet, criterion_paths), ignore_index=True)
    run = event_features_root() / pinned_runs.STATE_SPACE_FEATURES_RUN
    feature_paths = ok_table_paths(run, "features")
    features = pd.concat(
        (
            pd.read_parquet(
                p,
                columns=["event_key", "ripple_z_max", "ripple_z_mean", "n_spikes"],
                filters=[("detector", "==", "state_space")],
            )
            for p in feature_paths
        ),
        ignore_index=True,
    )
    features["event_id"] = native_event_keys(features.event_key).astype("uint64")
    events = events.merge(
        features[["event_id", "ripple_z_max", "ripple_z_mean", "n_spikes"]].rename(
            columns={
                "ripple_z_max": "features_z_max",
                "ripple_z_mean": "features_z_mean",
            }
        ),
        on="event_id",
        how="left",
        validate="1:1",
    ).merge(criterion, on="event_id", how="left", validate="1:1")
    if events[["features_z_max", "ripple_z_criterion"]].isna().any().any():
        raise ValueError("an event has no features-run or criterion row")
    checks = {
        "visit_context_counts": {
            label: int(n) for label, n in count_visit_context(table)["n"].items()
        },
        "n_events": n_events,
        "peak_differs_from_features_run": int(
            (np.abs(events.ripple_z_max - events.features_z_max) > 1e-9).sum()
        ),
        "mean_differs_from_features_run": int(
            (np.abs(events.ripple_z_mean - events.features_z_mean) > 1e-9).sum()
        ),
        "mean_differs_from_event_table": int(
            (np.abs(events.ripple_z_mean - events.ripple_power_z) > 1e-9).sum()
        ),
        "rows_hold_swr_disagrees_with_is_swr": int(
            (events.rows_hold_swr != events.is_swr).sum()
        ),
    }

    metric_paths = sorted(
        event_spike_evidence_dir().glob(f"*/{SPIKE_EVIDENCE_METRICS}")
    )
    metrics = pd.concat(map(pd.read_parquet, metric_paths), ignore_index=True)
    metrics = metrics[metrics.group != "baseline"]
    events = events.merge(
        metrics[
            ["epoch_id", "start_time", "end_time", "dll_per_spike", "group"]
        ].rename(columns={"start_time": "event_start_s", "end_time": "event_end_s"}),
        on=["epoch_id", "event_start_s", "event_end_s"],
        how="left",
        validate="1:1",
    )
    scored = events.group.notna()
    if (
        events.loc[scored, "is_swr"]
        != events.loc[scored, "group"].str.startswith("SWR")
    ).any():
        raise ValueError("a spike-evidence group disagrees with is_swr")
    checks["events_with_spike_evidence"] = int(scored.sum())
    events["remote"] = events.mean_abs_ahead_behind_cm > REMOTE_CM
    checks["remote_events_without_spike_evidence"] = int(
        (events.remote & events.dll_per_spike.isna()).sum()
    )
    inputs = {
        "event_table": {"path": str(event_table), "sha256": sha256_file(event_table)},
        "event_features_run": {
            "run": pinned_runs.STATE_SPACE_FEATURES_RUN,
            "n_files": len(feature_paths),
            "sha256": files_sha256(feature_paths),
        },
        "criterion": {
            "n_files": len(criterion_paths),
            "sha256": files_sha256(criterion_paths),
            "decode_sha256": dict(
                sorted(criterion.groupby("epoch_id").decode_sha256.first().items())
            ),
        },
        "spike_evidence": {
            "path": str(event_spike_evidence_dir()),
            "n_files": len(metric_paths),
            "sha256": files_sha256(metric_paths),
        },
    }
    return events, {"checks": checks, "inputs": inputs}


def read_spot_check_windows(
    spots: pd.DataFrame,
) -> dict[tuple[str, str], tuple[pd.Series, pd.DataFrame]]:
    """For each animal and case of ``cc.SPOT_CHECK_TRACE_CASES``, the first
    spot-check event and its decode frame from 0.15 s before it to 0.15 s
    after, which ``class_structure_panels.plot_spot_checks`` draws."""
    cases = cc.SPOT_CHECK_TRACE_CASES
    animals = sorted(spots.animal.unique())
    windows = {}
    for animal in animals:
        mine = spots[(spots.animal == animal) & spots.case.isin(cases)]
        for case in cases:
            rows = mine[mine.case == case]
            if rows.empty:
                continue
            event = rows.iloc[0]
            dot = analyzed_time.read_dot_with_swr_source(
                inventory_run.decode_path(event.epoch_id)
            )
            window = dot.loc[event.event_start_s - 0.15 : event.event_end_s + 0.15]
            windows[animal, case] = (event, window.copy())
    return windows


# --- stage analyze --------------------------------------------------------------------


def run_analyze(args: argparse.Namespace) -> None:
    folder = out_dir()
    figures = folder / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    events, record = load_events()
    print(json.dumps(record["checks"], indent=1), flush=True)

    labels = cc.label_agreement(events)
    labels.to_csv(folder / "labels.csv", index=False)
    print(labels.to_string(), flush=True)

    distribution = cc.distribution_table(events)
    distribution.to_csv(folder / "distribution.csv", index=False)
    print(distribution.to_string(), flush=True)
    panels.plot_distributions(
        events, distribution, figures / "ripple_power_distributions.png"
    )
    dist_sim = cc.distribution_simulation(distribution, args.n_dip_reps)
    dist_sim.to_csv(folder / "distribution_simulation.csv", index=False)
    print(
        dist_sim.assign(rejects=dist_sim.dip_p < 0.05)
        .groupby(["scenario", "separation_factor", "power"], dropna=False)
        .rejects.mean()
        .unstack()
        .to_string(),
        flush=True,
    )

    windows = (args.window, *args.sensitivity_windows)
    steps = cc.step_table(events, windows, (args.n_knots, *args.sensitivity_knots))
    steps.to_csv(folder / "step_fits.csv", index=False)
    main = steps[
        (steps.n_knots == args.n_knots)
        & ((steps.power != "criterion") | (steps.window_z == args.window))
    ]
    print(
        main.groupby(["property", "power", "covariate"])
        .agg(
            animals_step=("has_step", "sum"),
            share_median=("step_share", "median"),
            gain_median=("heldout_gain", "median"),
            rows=("rows_fraction", "median"),
        )
        .to_string(),
        flush=True,
    )
    for word in cc.STEP_PROPERTIES:
        panels.plot_property(events, word, args.window, figures / f"step_{word}.png")

    step_sim = cc.step_simulation(args.n_step_reps, args.window, args.n_knots)
    step_sim.to_csv(folder / "step_simulation.csv", index=False)
    print(
        step_sim.groupby(["scenario", "planted_step", "power", "covariate"])
        .agg(
            has_step=("has_step", "mean"),
            covers=("covers_planted", "mean"),
            step=("step", "median"),
            share=("step_share", "median"),
        )
        .to_string(),
        flush=True,
    )

    spots = cc.spot_check_events(events)
    spots.to_csv(folder / "spot_checks.csv", index=False)
    panels.plot_spot_checks(
        spots, read_spot_check_windows(spots), figures / "spot_checks.png"
    )

    manifest = {
        "produced_by": produced_by(__file__),
        "commit": described_commit(),
        "rules": analysis_rules(),
        "inputs": record["inputs"],
        "checks": record["checks"],
        "settings": {
            "kay_threshold_z": cc.KAY_ZSCORE_THRESHOLD,
            "grid_minimum_samples": cc.GRID_MINIMUM_SAMPLES,
            "common_support_tail": 0.025,
            "criterion_window_z": args.window,
            "sensitivity_windows_z": list(args.sensitivity_windows),
            "n_knots": args.n_knots,
            "sensitivity_knots": list(args.sensitivity_knots),
            "covariate_knots": 6,
            "n_folds": 5,
            "fold_groups": "epoch",
            "ci": "95 %, clustered by epoch",
            "has_step": "the 95 % interval of the label term excludes 0 and the "
            "label lowers the held-out squared error",
            "remote_cm": REMOTE_CM,
            "n_dip_reps": args.n_dip_reps,
            "n_step_reps": args.n_step_reps,
            "seed": cc.SEED,
            "properties": {
                w: p[0] + f" ({p[2]} events)" for w, p in cc.STEP_PROPERTIES.items()
            },
        },
    }
    write_json(folder / "manifest.json", manifest, indent=1, final_newline=True)
    print(f"wrote {folder}")


def main(argv: Sequence[str] | None = None) -> None:
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="stage", required=True)
    measure = sub.add_parser("measure")
    measure.add_argument("--n-workers", type=int, default=1)
    measure.add_argument("--epochs", nargs="*")
    analyze = sub.add_parser("analyze")
    analyze.add_argument("--window", type=float, default=1.5)
    analyze.add_argument(
        "--sensitivity-windows", type=float, nargs="*", default=[1.0, 2.5]
    )
    analyze.add_argument("--n-knots", type=int, default=8)
    analyze.add_argument("--sensitivity-knots", type=int, nargs="*", default=[5, 12])
    analyze.add_argument("--n-dip-reps", type=int, default=200)
    analyze.add_argument("--n-step-reps", type=int, default=100)
    args = parser.parse_args(argv)
    if args.stage == "measure":
        run_measure(args)
    else:
        run_analyze(args)


if __name__ == "__main__":
    main()
