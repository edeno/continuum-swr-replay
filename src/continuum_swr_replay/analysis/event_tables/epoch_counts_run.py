"""The skeleton the per-epoch counts runners share.

``measure_nonlocal_by_signal.py``, ``measure_state_by_signal.py``
(``scripts/event_properties/``) and ``scripts/decoding/measure_nonlocal_probability.py`` each count every analyzed
epoch of the epoch register, which the event features run must mark ``ok``
(``runs.io.analyzed_decodes``), from its decode (each decode's sha256 must be
the one the run recorded), over the time inside the well visits read from the
session cache (``behavior.covariates.visit_intervals.well_visit_times``), and write one
``counts.parquet`` with a ``manifest.json`` beside it; an epoch that fails is
recorded in the manifest's ``failed``, the others are written, and the run
exits with an error (``runs.per_epoch_run``). :func:`run` does that;
each script gives its own measurement of one epoch, its output folder and the
manifest keys that say what it counted. ``measure_trigger_windows.py`` writes
its windows the same way (``windows.parquet``), its measurement given the
epoch's well visits.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import pandas as pd

from continuum_swr_replay import session_cache
from continuum_swr_replay.analysis.behavior.covariates.visit_intervals import (
    well_visit_times,
)
from continuum_swr_replay.analysis.detector_comparison import inventory_run
from continuum_swr_replay.analysis.event_definition import analyzed_time
from continuum_swr_replay.analysis.event_definition.analysis_exclusions import (
    active_epoch_exclusions,
)
from continuum_swr_replay.analysis.event_definition.analysis_rules import analysis_rules
from continuum_swr_replay.analysis.event_definition.well_visits import (
    in_analyzed_visit_time,
)
from continuum_swr_replay.parameters import DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC
from continuum_swr_replay.paths import event_features_root, processed_data_dir
from continuum_swr_replay.runs.io import analyzed_decodes, write_json
from continuum_swr_replay.runs.per_epoch_run import (
    attempt,
    exit_if_failed,
    sort_attempts,
)
from continuum_swr_replay.runs.provenance import described_commit
from continuum_swr_replay.session_cache import (
    session_cache_record,
)
from continuum_swr_replay.tables.io import write_parquet_atomically

Measure = Callable[..., tuple[pd.DataFrame, dict]]
"""One epoch's measurement: given its decode frame and whether each bin is
inside a well visit (and, for a runner that asks, the visits' arrival and
departure times), its rows and its manifest record."""

BINS = (
    f"head_speed below {DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC:g} cm/s, inside a "
    "well visit (first poke-in to final poke-out), outside excluded time"
)
"""The manifest's ``bins``: the time every counts run counts."""


def _epoch(
    job: tuple[str, str], measure: Measure, with_visits: bool = False
) -> tuple[pd.DataFrame, dict]:
    """One epoch's counts, after its ``epoch_id``, ``animal``,
    ``session_date``, ``epoch`` and ``decode_sha256``, and its record."""
    identifier, expected_sha256 = job
    dot = analyzed_time.read_verified_dot_with_swr_source(
        inventory_run.decode_path(identifier), expected_sha256
    )
    animal, day, epoch = (dot[c].iloc[0] for c in ("animal", "day", "epoch"))
    visits = well_visit_times(identifier, visit_end=session_cache.VISIT_END)
    in_visit = in_analyzed_visit_time(
        dot.index.to_numpy(),
        *visits,
        exclusions=active_epoch_exclusions(identifier),
    )
    counts, record = (
        measure(dot, in_visit, visits) if with_visits else measure(dot, in_visit)
    )
    counts.insert(0, "decode_sha256", expected_sha256)
    counts.insert(0, "epoch", str(epoch))
    counts.insert(0, "session_date", int(day))
    counts.insert(0, "animal", str(animal))
    counts.insert(0, "epoch_id", identifier)
    return counts, record


def run(
    argv: Sequence[str] | None,
    *,
    description: str,
    produced_by: str,
    output_name: str,
    measure: Measure,
    counted: Mapping[str, object],
    output_file: str = "counts.parquet",
    with_visits: bool = False,
) -> None:
    """Parse the runner's arguments, count every epoch and write the counts and
    the manifest.

    Parameters
    ----------
    argv : sequence of str or None
        The command line (None: ``sys.argv``).
    description : str
        The runner's one-line description.
    produced_by : str
        The runner's ``runs.provenance.produced_by``.
    output_name : str
        The output folder's name under ``Processed-Data`` (``--output-dir``
        replaces it).
    measure : Measure
        One epoch's measurement (a module-level function, sent to the worker
        processes).
    counted : mapping
        The manifest's keys after ``bins``, in order: what the counts are by.
    output_file : str, optional
        The table's file name in the output folder.
    with_visits : bool, optional
        Give ``measure`` the epoch's well visits (arrival and departure times)
        as its third argument.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--event-features-run", required=True)
    parser.add_argument("--n-workers", type=int, default=1)
    parser.add_argument(
        "--epochs", nargs="+", help="only these epochs (a smoke test; default: all)"
    )
    parser.add_argument(
        "--output-dir", type=Path, help=f"default: Processed-Data/{output_name}"
    )
    args = parser.parse_args(argv)
    jobs = analyzed_decodes(
        event_features_root() / args.event_features_run, args.epochs
    )
    one_epoch = partial(_epoch, measure=measure, with_visits=with_visits)
    with ProcessPoolExecutor(max_workers=args.n_workers) as pool:
        attempts = list(pool.map(partial(attempt, one_epoch), jobs))
    counted_jobs, failed = sort_attempts(
        [identifier for identifier, _ in jobs], attempts
    )
    tables, records = zip(*(result for _, result in counted_jobs), strict=True)
    identifiers = [identifier for identifier, _ in counted_jobs]
    out_dir = args.output_dir or processed_data_dir() / output_name
    out_dir.mkdir(parents=True, exist_ok=True)
    table = pd.concat(tables, ignore_index=True)
    write_parquet_atomically(table, out_dir / output_file)
    write_json(
        out_dir / "manifest.json",
        {
            "produced_by": produced_by,
            "commit": described_commit(),
            "event_features_run": args.event_features_run,
            "rules": analysis_rules(visits_of=identifiers),
            "session_cache": session_cache_record(identifiers),
            "n_epochs": len(tables),
            "bins": BINS,
            **counted,
            "epochs": dict(zip(identifiers, records, strict=True)),
            **({"failed": failed} if failed else {}),
        },
        indent=1,
        final_newline=True,
    )
    print(f"wrote {len(tables)} epochs to {out_dir / output_file}")
    exit_if_failed(failed)
