#!/usr/bin/env python
"""Fit the models of the content series, and store the fits.

The series is ``content_series.MODELS`` and its length-adjusted variants
(``content_series.LENGTH_ADJUSTED``). The run folder, the plan, the pieces,
their claims and status, the code state, the manifest and the launcher are the
rate series runner's (``scripts/replay_models/rate/_rate_series_run.py``, the
family ``content``); this script makes the content rows and the fits, and
``read_content_series.py`` the readings.

Commands:

- ``plan``: write the run's ``run.json`` as the rate series' plan does (the
  response, the animals and their sessions that the epoch register analyzes,
  the kinds ``swr`` and ``no_swr``, the models, the units, the settings, the
  input tables' hashes, the code), with ``family`` "content". The planned
  sessions are the register's analyzed epochs (read from the register, no
  database), whether or not the event-arm table has a row of them; those
  without a row are listed in the plan's ``source`` (:data:`WITHOUT_TABLE_ROWS`).
  The run folder
  is ``<data root>/replay_content/models_content_series/<run id>__response-<...>``
  (``paths.content_series_root``).
- ``cohort``: per animal, each session's rows of each kind
  (``content_series.content_rows``: the event-arm table's rows of the events
  that start inside a well visit, the rate series' visit covariates of the
  session joined on the event's visit, the cached port experiences), with
  ``len`` read against the median log duration over every planned session's
  events (``content_series.reference_log_duration``: of the cohort's events
  before the events the rate design does not count are left out, below). With a simulated
  response the shares of each kind are drawn on these rows
  (``content_series_simulation.draw_response``, the scenario and seed of the
  response), and the planted truth of every reading, at each unit of the
  run, is computed on the rows that are fitted (after the leave-out below),
  with the draw's context (its baselines, day deviations and curve centers,
  of every event drawn), and stored for both kinds in one table
  (``truth/<animal>.parquet``, ``content_series_simulation.truth_table``). Then, from both kinds' shares
  of each session (drawn ones in a simulated run: every kind is drawn, the
  planned or not), the previous event's columns of ``joint:prev``
  (``content_series.with_previous_events``). Last, the events whose start
  the rate design does not count are left out (by the rate design's own list
  for the session and kind, ``visit_rate.not_at_risk_starts``, so that the
  two families analyze the same events) and counted per session, by reason
  (``content_series.leave_out_not_at_risk``; stored under
  ``events_not_at_risk_left_out``); they stay earlier events of their visits
  for the previous event's columns. Stored as
  ``cohorts/<animal>__<kind>.pkl``: a dict with ``cohort`` (session key ->
  rows), ``counts``, ``reference_log_duration`` and
  ``sessions_without_events`` (the animal's planned sessions with no event of
  the kind, those with no row of the event-arm table among them; not an
  error), the last also, with its count, in the provenance.
- ``fit``: the runner's shared stage (``_rate_series_run.fit_piece``): per
  animal, kind and model, the fit at each unit of the run, the animal first:
  a day's fit holds the curves' penalties of the animal fit of the same run
  (``content_series.fit_content_series`` with ``animal_fit``,
  ``_rate_series_run.content_fit``). Stored as
  ``fits/<animal>__<kind>__<model>__<unit>.pkl`` (the ``ContentSeriesFit``
  whole after ``series_io``'s header, ``_rate_series_run.save_content_fit``)
  and its records as JSON lines beside it.
- ``manifest``, ``clear-claims``: as the rate series runner's.

The real response is refused unless ``--allow-real-response`` is given too.

Usage (from the repository root, with the data root set)::

    python scripts/replay_models/content/fit_content_series.py plan \\
        --run-id try1 --response simulated:every_effect:1 --animals chimi \\
        --models C1 C4
    python scripts/replay_models/content/fit_content_series.py cohort --run-dir <run>
    python scripts/replay_models/content/fit_content_series.py fit --run-dir <run>
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from continuum_swr_replay.analysis.replay_models.content import (  # noqa: E402
    content_series as cs,
)
from continuum_swr_replay.analysis.replay_models.content import (  # noqa: E402
    content_series_simulation as sim,
)
from continuum_swr_replay.analysis.replay_models.rate import (  # noqa: E402
    visit_rate as vr,
)
from continuum_swr_replay.analysis.replay_models.visit_covariates import (  # noqa: E402
    visit_covariates,
)
from scripts.replay_models.rate import _rate_series_run as rs  # noqa: E402

FAMILY = "content"
#: The stages this script runs.
STAGES = ("cohort", "fit")
#: The key, in the tables' ``source`` (and so in the plan's), of the
#: register's analyzed epochs that have no row of the event-arm table.
WITHOUT_TABLE_ROWS = f"{rs.WITHOUT_ROWS}event_arm_rows"


@dataclass
class ContentTables:
    """The content rows' inputs, by session.

    Attributes
    ----------
    event_arms : dict of (animal, session_date, epoch) to DataFrame
        Each session's rows of the event-arm table.
    experiences_of : callable
        Session key -> its port experiences (the session cache).
    visits_of : callable
        Session key -> the rate series' visit covariates of the session
        (``visit_covariates.visit_covariates``).
    not_at_risk_of : callable
        (session key, kind) -> the event starts of the kind that the rate
        design does not count, with the design's reason
        (``visit_rate.not_at_risk_starts``; :func:`session_not_at_risk`).
    inputs : dict of str to Path
        The table files read (hashed into the plan).
    rate_source : dict
        What else the rows were read from (the rate series' tables' record).
    """

    event_arms: dict
    experiences_of: Callable
    visits_of: Callable
    not_at_risk_of: Callable
    inputs: dict
    rate_source: dict = field(default_factory=dict)

    def session_keys(self) -> list[tuple]:
        """The register's analyzed epochs and the table's sessions (the plan
        keeps those the register analyzes)."""
        return sorted(set(self.event_arms) | set(rs.register_analyzed_keys()))

    @property
    def source(self) -> dict:
        """The record the plan keeps and the stages check: the rate series'
        tables' and the register's analyzed epochs with no row of the
        event-arm table (:data:`WITHOUT_TABLE_ROWS`, names and count)."""
        return {
            **self.rate_source,
            WITHOUT_TABLE_ROWS: rs.analyzed_without_rows(self.event_arms),
        }


def session_visits(tables: rs.Tables, key: tuple) -> pd.DataFrame:
    """A session's visit covariates: those of the rate series' in-visit bins
    with no event counted (every analyzed visit, whatever the kind)."""
    stops, events, experiences, excluded = tables.session(key)
    bins = vr.cohort_rows(
        stops, events.iloc[:0], experiences, kind="SWR", excluded_intervals=excluded
    ).rows
    return visit_covariates(bins, experiences, tables.qvals)


def session_not_at_risk(tables: rs.Tables, key: tuple, kind: str) -> pd.DataFrame:
    """A session's event starts of ``kind`` that the rate design does not
    count (``visit_rate.not_at_risk_starts`` on the rate series' tables of the
    session, as its cohort step reads them)."""
    stops, events, experiences, excluded = tables.session(key)
    return vr.not_at_risk_starts(
        stops, events, experiences, kind=kind, excluded_intervals=excluded
    )


def load_tables() -> ContentTables:
    """The event-arm table, the rate series' tables (for the visits) and the
    session cache's port experiences under the data root (no database)."""
    from continuum_swr_replay.analysis.event_definition.analyzed_time import (
        read_swr_table,
    )
    from continuum_swr_replay.paths import table_path
    from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

    rate = rs.load_tables()
    path = table_path("event_arm_table")
    table = read_swr_table(path)
    for column in SESSION_COLUMNS:
        table[column] = table[column].astype(str)
    return ContentTables(
        event_arms=dict(tuple(table.groupby(list(SESSION_COLUMNS), sort=True))),
        experiences_of=rate.experiences_of,
        visits_of=partial(session_visits, rate),
        not_at_risk_of=partial(session_not_at_risk, rate),
        inputs={**rate.inputs, "event_arm_table": path},
        rate_source=rate.source,
    )


#: This process's tables (read once).
_TABLES: list = []


def _tables() -> ContentTables:
    if not _TABLES:
        _TABLES.append(load_tables())
    return _TABLES[0]


def make_plan(argv: Sequence[str]) -> Path:
    """Write a content series run's plan; returns the run folder."""
    return rs.make_plan(argv, FAMILY, load_tables)


def cohort_piece(plan: rs.Plan, piece: rs.Piece, run_dir: Path) -> list[Path]:
    """One animal's rows of every kind of the run (module docstring)."""
    tables = _tables()
    rs.check_inputs(plan, tables)
    planned = [k for keys in plan.sessions.values() for k in map(tuple, keys)]
    present = [k for k in planned if k in tables.event_arms]
    reference = cs.reference_log_duration(
        pd.concat([tables.event_arms[k] for k in present], ignore_index=True)
    )
    keys = [k for k in plan.session_keys(piece.animal) if k in tables.event_arms]
    cohort = cs.content_rows(
        pd.concat([tables.event_arms[k] for k in keys], ignore_index=True),
        {k: tables.experiences_of(k) for k in keys},
        pd.concat([tables.visits_of(k) for k in keys], ignore_index=True),
        reference_log_duration=reference,
    )
    response = plan.parsed_response
    outputs, truths = [], []
    by_kind, contexts = {}, {}
    # every kind is drawn (each from its own random streams, so a kind's
    # draw does not depend on which kinds are planned): the previous event's
    # columns read both kinds' fitted shares
    for kind in (rs.KINDS[k] for k in rs.RATE_KINDS):
        rows = cohort.kind_rows(kind)
        if response.simulated and rows:
            # the draw's context, of every event (the truth reads it below)
            contexts[kind] = sim.animal_context(rows, seed=response.seed)
            rows = sim.draw_response(
                rows,
                response.scenario,
                seed=response.seed,
                reference_log_duration=reference,
            )
        by_kind[kind] = rows
    # every event is an earlier event of its visit, those left out below too
    by_kind = cs.with_previous_events(by_kind)
    for kind in plan.kinds:
        without = [
            "/".join(k)
            for k in plan.session_keys(piece.animal)
            if k not in by_kind[rs.KINDS[kind]]
        ]
        rows, left_out = cs.leave_out_not_at_risk(
            by_kind[rs.KINDS[kind]],
            {
                k: tables.not_at_risk_of(k, rs.KINDS[kind])
                for k in by_kind[rs.KINDS[kind]]
            },
        )
        if rs.KINDS[kind] in contexts and rows:
            # the truth of the fitted rows, with the draw's context
            truths.append(
                sim.truth_table(
                    rows,
                    response.scenario,
                    seed=response.seed,
                    settings=plan.visit_settings(plan.fit_bys[0]),
                    fit_bys=plan.fit_bys,
                    context=contexts[rs.KINDS[kind]],
                )
            )
        path = rs.cohort_path(run_dir, piece.animal, kind)
        rs.write_pickle(
            path,
            {
                "cohort": rows,
                "counts": cohort.counts,
                "reference_log_duration": reference,
                cs.NOT_AT_RISK_LEFT_OUT: left_out,
                "sessions_without_events": without,
            },
        )
        rs.provenance(
            plan,
            piece,
            path,
            {
                "n_sessions": len(rows),
                "n_rows": int(sum(len(r) for r in rows.values())),
                "reference_log_duration": reference,
                cs.NOT_AT_RISK_LEFT_OUT: int(
                    sum(c["events"] for c in left_out.values())
                ),
                "sessions_without_events": without,
                "n_sessions_without_events": len(without),
            },
        )
        outputs.append(path)
    if truths:
        path = rs.truth_path(run_dir, piece.animal)
        rs.write_parquet(
            path,
            pd.concat(truths, ignore_index=True).assign(
                scenario=response.scenario, seed=response.seed
            ),
            plan=plan,
        )
        rs.provenance(plan, piece, path)
        outputs.append(path)
    return outputs


def main(argv: Sequence[str] | None = None) -> None:
    rs.stage_main(
        argv,
        FAMILY,
        STAGES,
        {
            "cohort": lambda plan, piece, run_dir, args: cohort_piece(
                plan, piece, run_dir
            )
        },
        description=__doc__.splitlines()[0],
        make_plan=make_plan,
    )


if __name__ == "__main__":
    main()
