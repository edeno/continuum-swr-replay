"""Measure each event's start distance and the theta-like share of duration-matched quiet rest.

For every immobile non-local event of the canonical event table that starts
inside a well visit (``cohort_selection.select_analyzed_events``), from its
epoch's decode frame (read through the SWR source; the decode's sha256 must be
the one the event features run recorded) and environment: the start distance
(track-graph distance from the animal to the event's first decoded position)
and the share of ``--n-windows`` duration-matched windows of quiet rest whose
theta is theta-like; quiet rest is the rest inside a well visit (the epoch's
port experiences, read from the session cache:
``behavior.covariates.visit_intervals.well_visit_times``). The measures are
``analysis/event_properties/start_and_rest_theta.py``'s; this script selects the
epochs, reads the frames and writes the tables.

One table per epoch, ``Processed-Data/event_start_rest_theta/<epoch>.parquet``,
and a ``manifest.json`` (with the session-cache entries the visits were read
from, ``session_cache.session_cache_record``).

Usage::

    uv run python scripts/event_properties/measure_event_start_and_rest_theta.py \\
        --n-workers 12 [--epochs chimi20200212_02_r1_HPC]
"""

from __future__ import annotations

import argparse
import zlib
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

from continuum_swr_replay import pinned_runs, session_cache
from continuum_swr_replay.analysis.behavior.covariates.visit_intervals import (
    well_visit_times,
)
from continuum_swr_replay.analysis.event_definition import analyzed_time
from continuum_swr_replay.analysis.event_definition.analysis_exclusions import (
    active_epoch_exclusions,
)
from continuum_swr_replay.analysis.event_definition.analysis_rules import analysis_rules
from continuum_swr_replay.analysis.event_definition.analyzed_time import read_swr_table
from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    count_visit_context,
    select_analyzed_events,
)
from continuum_swr_replay.analysis.event_definition.swr_source import event_epoch_ids
from continuum_swr_replay.analysis.event_definition.well_visits import (
    in_analyzed_visit_time,
)
from continuum_swr_replay.analysis.event_properties.start_and_rest_theta import (
    start_and_rest_theta,
)
from continuum_swr_replay.decoding.files import decode_paths
from continuum_swr_replay.paths import (
    EVENT_START_REST_THETA_DIR,
    processed_data_dir,
    replay_content_dir,
    table_path,
)
from continuum_swr_replay.runs.io import (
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
from continuum_swr_replay.runs.provenance import described_commit, produced_by
from continuum_swr_replay.session_cache import (
    session_cache_record,
)
from continuum_swr_replay.tables.io import write_parquet_atomically

SEED = 20261028


def measure_epoch(job: tuple[str, str, pd.DataFrame, int]) -> pd.DataFrame:
    """One epoch's events: start distance and duration-matched rest theta.

    The decode frame is read through the SWR source, refused unless its
    sha256 is ``expected_sha256``; the measures are
    ``start_and_rest_theta.start_and_rest_theta``'s, with the epoch and the
    decode's hash beside each event.
    """
    identifier, expected_sha256, events, n_windows = job
    paths = decode_paths(identifier, processed_data_dir())
    dot = analyzed_time.read_verified_dot_with_swr_source(
        paths.data_over_time, expected_sha256
    )
    env = pd.read_pickle(paths.environment)
    in_visit = in_analyzed_visit_time(
        dot.index.to_numpy(),
        *well_visit_times(identifier, visit_end=session_cache.VISIT_END),
        exclusions=active_epoch_exclusions(identifier),
    )
    rng = np.random.default_rng([SEED, zlib.crc32(identifier.encode())])
    try:
        table = start_and_rest_theta(dot, env, events, in_visit, n_windows, rng)
    except ValueError as error:
        raise ValueError(f"{identifier}: {error}") from error
    table.insert(1, "epoch_id", identifier)
    table.insert(2, "decode_sha256", expected_sha256)
    return table


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-workers", type=int, default=1)
    parser.add_argument("--n-windows", type=int, default=10)
    parser.add_argument("--epochs", nargs="*")
    args = parser.parse_args(argv)
    event_table = table_path("event_table", replay_content_dir())
    table = read_swr_table(
        event_table,
        columns=[
            "event_id",
            "animal",
            "session_date",
            "epoch",
            "non_local_event",
            "visit_context",
            "time_since_visit_start_s",
        ],
    )
    events = select_analyzed_events(table)
    events["epoch_id"] = event_epoch_ids(events)
    by_epoch = dict(tuple(events.groupby("epoch_id")))
    jobs = [
        (identifier, decode_sha256, by_epoch[identifier], args.n_windows)
        for identifier, decode_sha256 in epochs_to_measure(
            events["epoch_id"], str(event_table), args.epochs
        )
    ]
    folder = processed_data_dir() / EVENT_START_REST_THETA_DIR
    folder.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.n_workers) as pool:
        failed = write_measured(
            jobs,
            pool.map(partial(attempt, measure_epoch), jobs),
            write_parquet_atomically,
            folder,
            lambda measured: f"{len(measured)} events",
        )
    identifiers = [identifier for identifier, *_ in jobs if identifier not in failed]
    if not args.epochs:
        if not failed:
            remove_unanalyzed_epoch_files(folder, "*.parquet")
        write_json(
            folder / "manifest.json",
            {
                "produced_by": produced_by(__file__),
                "commit": described_commit(),
                "event_features_run": pinned_runs.STATE_SPACE_FEATURES_RUN,
                "event_table": {
                    "path": str(event_table),
                    "sha256": sha256_file(event_table),
                },
                "rules": analysis_rules(visits_of=identifiers),
                "session_cache": session_cache_record(identifiers),
                "visit_context_counts": {
                    label: int(n)
                    for label, n in count_visit_context(table)["n"].items()
                },
                "n_epochs": len(identifiers),
                "epochs": identifiers,
                **({"failed": failed} if failed else {}),
                "n_windows": args.n_windows,
                "seed": SEED,
                "start_distance": "track-graph distance (env.distance_between_nodes_) "
                "from the animal's linear position to the MAP at the event's first "
                "bin with a finite MAP, both on their nearest real place bins",
                "rest": "head_speed at or below 4 cm/s, in no non-local, SWR or MUA event, "
                "inside a well visit (first poke-in to final poke-out), outside "
                "excluded time; windows of the event's number of bins, "
                "uniform over every such window of the epoch",
                "theta_like": "window mean of theta_power_zscore at or above the "
                "epoch's median running theta (above 4 cm/s)",
            },
            indent=1,
            final_newline=True,
        )
    exit_if_failed(failed)


if __name__ == "__main__":
    main()
