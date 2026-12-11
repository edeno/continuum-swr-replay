"""Count the non-local events, and those with no SWR, at other settings of the event rule.

A sensitivity check of the canonical events (question 2a.5): how the count of
immobile non-local events that start inside a well visit, and the share of
them with no SWR, change with the non-local probability threshold, the minimum
run length and the SWR threshold, one at a time
(``analysis.event_properties.rule_sweep``). The events are detected again from
each decode's stored non-local probability by the rule itself, held to the
analyzed-time rule and labeled by SWR overlap as the canonical table labels
them; the SWR threshold is swept through each event's Kay criterion on the
decode grid (the module says why and how faithful that is). The paper's events
are not changed: at the rule's own settings every epoch's counts must equal
the canonical event table's, or nothing is written.

For the ``ok`` epochs of an event features run, from the same decodes (each
decode's sha256 must be the one the run recorded), with each epoch's well
visits from the session cache. One row per epoch, setting and value, written
to ``Processed-Data/event_rule_sweep/counts.parquet`` (or ``--output-dir``)
with a ``manifest.json`` beside it.

Usage::

    uv run python scripts/event_properties/sweep_event_rule.py \\
        --event-features-run e2331f976fd1 --n-workers 16
    uv run python scripts/event_properties/sweep_event_rule.py \\
        --event-features-run e2331f976fd1 --epochs chimi20200212_02_r1_HPC \\
        --output-dir /tmp/check
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import pandas as pd

from continuum_swr_replay import session_cache
from continuum_swr_replay.analysis.behavior.covariates.visit_intervals import (
    well_visit_times,
)
from continuum_swr_replay.analysis.detector_comparison import inventory_run
from continuum_swr_replay.analysis.event_definition.analysis_exclusions import (
    active_epoch_exclusions,
)
from continuum_swr_replay.analysis.event_definition.analysis_rules import analysis_rules
from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    read_swr_table,
    read_verified_dot,
)
from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    select_analyzed_events,
)
from continuum_swr_replay.analysis.event_properties.rule_sweep import (
    RULE,
    SETTINGS,
    check_rule_counts,
    epoch_sweep_counts,
)
from continuum_swr_replay.paths import (
    EVENT_RULE_SWEEP_DIR,
    event_features_root,
    processed_data_dir,
    replay_content_dir,
    table_path,
)
from continuum_swr_replay.runs.io import (
    analyzed_decodes,
    sha256_file,
    write_json,
)
from continuum_swr_replay.runs.per_epoch_run import (
    attempt,
    exit_if_failed,
    sort_attempts,
)
from continuum_swr_replay.runs.provenance import described_commit, produced_by
from continuum_swr_replay.session_cache import (
    session_cache_record,
)
from continuum_swr_replay.tables.io import write_parquet_atomically


def _epoch(job: tuple[str, str]) -> pd.DataFrame:
    """One epoch's counts at every setting, from the decode the run recorded."""
    identifier, expected_sha256 = job
    raw = read_verified_dot(inventory_run.decode_path(identifier), expected_sha256)
    animal, day, epoch = (raw[c].iloc[0] for c in ("animal", "day", "epoch"))
    counts = epoch_sweep_counts(
        raw,
        *well_visit_times(identifier, visit_end=session_cache.VISIT_END),
        exclusions=active_epoch_exclusions(identifier),
    )
    counts.insert(0, "epoch", str(epoch))
    counts.insert(0, "session_date", int(day))
    counts.insert(0, "animal", str(animal))
    counts.insert(0, "epoch_id", identifier)
    return counts


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--event-features-run", required=True)
    parser.add_argument("--n-workers", type=int, default=1)
    parser.add_argument(
        "--epochs", nargs="+", help="only these epochs (a smoke test; default: all)"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=f"default: Processed-Data/{EVENT_RULE_SWEEP_DIR}",
    )
    args = parser.parse_args(argv)
    jobs = analyzed_decodes(
        event_features_root() / args.event_features_run, args.epochs
    )
    event_table = table_path("event_table", replay_content_dir())
    events = select_analyzed_events(read_swr_table(event_table))
    with ProcessPoolExecutor(max_workers=args.n_workers) as pool:
        attempts = list(pool.map(partial(attempt, _epoch), jobs))
    measured, failed = sort_attempts([identifier for identifier, _ in jobs], attempts)
    table = pd.concat([counts for _, counts in measured], ignore_index=True)
    identifiers = [identifier for identifier, _ in measured]
    check_rule_counts(table, events)
    out_dir = args.output_dir or processed_data_dir() / EVENT_RULE_SWEEP_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    write_parquet_atomically(table, out_dir / "counts.parquet")
    write_json(
        out_dir / "manifest.json",
        {
            "produced_by": produced_by(__file__),
            "commit": described_commit(),
            "event_features_run": args.event_features_run,
            "rules": analysis_rules(visits_of=identifiers),
            "session_cache": session_cache_record(identifiers),
            "inputs": {
                "event_table": {
                    "path": str(event_table),
                    "sha256": sha256_file(event_table),
                }
            },
            "n_epochs": len(identifiers),
            "epochs": identifiers,
            "settings": {name: list(values) for name, values in SETTINGS.items()},
            "rule": RULE,
            "checks": {"rule_counts_equal_event_table": True},
            **({"failed": failed} if failed else {}),
        },
        indent=1,
        final_newline=True,
    )
    print(f"wrote {len(identifiers)} epochs to {out_dir / 'counts.parquet'}")
    exit_if_failed(failed)


if __name__ == "__main__":
    main()
