#!/usr/bin/env python
"""Fit the models of the content series, and store the fits.

The series is ``content.models.MODELS`` and its variants
(``content.models.ALL_MODELS``; the content series by place, the lead's
decisions of 2026-12-11). The run folder, the plan, the pieces,
their claims and status, the code state, the manifest and the launcher are the
series' runner's (``analysis/replay_models/series_runner.py``, the family
``content`` of ``analysis/replay_models/content/family.py``,
where its stages are); this script runs the content rows and the fits, and
``read_content_series.py`` the readings. The fits are per animal (the default
since the lead's decision of 2026-12-11); a fit by day is run only with
``--fit-by animal day``, days to be shrunk toward the animal once the models
are settled.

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
  ``len`` read against the median log duration over the events of every epoch
  the register analyzes, planned or not
  (``visit_tables.register_reference_log_duration``: before the events the
  rate design does not count are left out, below). With a simulated
  response the shares of each kind are drawn on these rows
  (``content.simulation.draw_response``, the scenario and seed of the
  response), and the planted truth of every reading, at each unit of the
  run, is computed on the rows that are fitted (after the leave-out below),
  with the draw's context (its baselines, day deviations and curve centers,
  of every event drawn), and stored for both kinds in one table
  (``truth/<animal>.parquet``, ``content.simulation.truth_table``). Then, from both kinds' shares
  of each session (drawn ones in a simulated run: every kind is drawn, the
  planned or not), the previous event's columns of ``joint:prev``
  (``content.design.with_previous_events``). Last, the events whose start
  the rate design does not count are left out (by the rate design's own list
  for the session and kind, ``visit_cohort.not_at_risk_starts``, so that the
  two families analyze the same events) and counted per session, by reason
  (``content_cohort.leave_out_not_at_risk``; stored under
  ``events_not_at_risk_left_out``); they stay earlier events of their visits
  for the previous event's columns. Stored without pickles
  (``content.family.save_content_cohort``) as
  ``cohorts/<animal>__<kind>.cohort.json`` with ``.rows.parquet``; read back
  as a dict with ``cohort`` (session key -> rows), ``counts``,
  ``reference_log_duration``, ``events_not_at_risk_left_out`` and
  ``sessions_without_events`` (the animal's planned sessions with no event of
  the kind, those with no row of the event-arm table among them; not an
  error), the last also, with its count, in the provenance.
- ``fit``: the runner's shared stage (``series_runner.fit_piece``): per
  animal, kind and model, the fit at each unit of the run, the animal first:
  a day's fit (with ``--fit-by animal day``) holds the curves' penalties of the
  animal fit of the same run
  (``content.fit.fit_content_series`` with ``animal_fit``,
  ``content.family.content_fit``). Stored without pickles as
  ``fits/<animal>__<kind>__<model>__<unit>.fit.json`` with
  ``.units.parquet``, ``.records.jsonl`` and ``.arrays.nc``
  (``content.family.save_content_fit``, ``series_io.save_fit``); each unit's
  design is built again from the cohort and its terms checked when the fit is read
  (``content.family.load_content_fit``).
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

from collections.abc import Sequence

from continuum_swr_replay.analysis.replay_models import families  # noqa: F401
from continuum_swr_replay.analysis.replay_models import (
    series_runner as rs,
)
from continuum_swr_replay.analysis.replay_models.content import (
    family as content,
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
