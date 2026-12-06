#!/usr/bin/env python
"""Fit the models of the content series, and store the fits.

The series is ``content_series.MODELS`` and its length-adjusted variants
(``content_series.LENGTH_ADJUSTED``). The run folder, the plan, the pieces,
their claims and status, the code state, the manifest and the launcher are the
series' runner's (``analysis/replay_models/series_runner.py``, the family
``content`` of ``analysis/replay_models/content/content_series_family.py``,
where its stages are); this script runs the content rows and the fits, and
``read_content_series.py`` the readings.

Commands:

- ``plan``: write the run's ``run.json`` as the rate series' plan does (the
  response, the animals and their sessions that the epoch register analyzes,
  the kinds ``swr`` and ``no_swr``, the models, the units, the settings, the
  input tables' hashes, the code), with ``family`` "content". The planned
  sessions are the register's analyzed epochs (read from the register, no
  database), whether or not the event-arm table has a row of them; those
  without a row are listed in the plan's ``source`` (``visit_tables.WITHOUT_EVENT_ARM_ROWS``).
  The run folder
  is ``<data root>/replay_content/models_content_series/<run id>__response-<...>``
  (``paths.content_series_root``).
- ``cohort``: per animal, each session's rows of each kind
  (``content_cohort.content_rows``: the event-arm table's rows of the events
  that start inside a well visit, the rate series' visit covariates of the
  session joined on the event's visit, the cached port experiences), with
  ``len`` read against the median log duration over every planned session's
  events (``content_cohort.reference_log_duration``: of the cohort's events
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
  for the session and kind, ``visit_cohort.not_at_risk_starts``, so that the
  two families analyze the same events) and counted per session, by reason
  (``content_cohort.leave_out_not_at_risk``; stored under
  ``events_not_at_risk_left_out``); they stay earlier events of their visits
  for the previous event's columns. Stored as
  ``cohorts/<animal>__<kind>.pkl``: a dict with ``cohort`` (session key ->
  rows), ``counts``, ``reference_log_duration`` and
  ``sessions_without_events`` (the animal's planned sessions with no event of
  the kind, those with no row of the event-arm table among them; not an
  error), the last also, with its count, in the provenance.
- ``fit``: the runner's shared stage (``series_runner.fit_piece``): per
  animal, kind and model, the fit at each unit of the run, the animal first:
  a day's fit holds the curves' penalties of the animal fit of the same run
  (``content_series.fit_content_series`` with ``animal_fit``,
  ``content_series_family.content_fit``). Stored as
  ``fits/<animal>__<kind>__<model>__<unit>.pkl`` (the ``ContentSeriesFit``
  whole after ``series_io``'s header, ``content_series_family.save_content_fit``)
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
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from continuum_swr_replay.analysis.replay_models import families  # noqa: E402, F401
from continuum_swr_replay.analysis.replay_models import (  # noqa: E402
    series_runner as rs,
)
from continuum_swr_replay.analysis.replay_models.content import (  # noqa: E402
    content_series_family as content,
)

#: The stages this script runs.
STAGES = ("cohort", "fit")


def main(argv: Sequence[str] | None = None) -> None:
    rs.stage_main(
        argv,
        content.FAMILY,
        STAGES,
        {
            "cohort": lambda plan, piece, run_dir, args: content.cohort_piece(
                plan, piece, run_dir
            )
        },
        description=__doc__.splitlines()[0],
        make_plan=content.make_plan,
    )


if __name__ == "__main__":
    main()
