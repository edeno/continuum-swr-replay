#!/usr/bin/env python
"""Fit the models of the visit rate series, and store the fits.

The series is ``visit_rate.MODELS`` (``docs/rate_series.md``); the kind given
an event is ``event_kind_model.KIND_MODELS``. This script plans a run, makes
each animal's cohort rows once (every kind), and fits each animal, kind and
model at each unit of the fit; the readings are made from the stored fits by
``read_rate_series.py``, the held-out comparison and the checks by
``assess_rate_series.py``. ``launch_rate_series.py`` runs the stages in tmux
with many workers.

Commands:

- ``plan``: write the run's ``run.json`` (the response, the animals and their
  sessions: the tables' sessions that the epoch register analyzes, the others
  listed by their register reason in ``not_analyzed``; the kinds, the models,
  the units, the settings, the input tables' hashes, the code: its commit and whether the tree is dirty; a plan of the
  real response refuses a dirty tree). The run folder is ``<data root>/replay_content/models_rate_series/
  <run id>__response-<real | simulated-<scenario>-<seed>>``
  (``paths.rate_series_root``).
- ``cohort``: per animal, each session's cohort rows of SWR and of No SWR
  (``visit_cohort.cohort_rows`` with ``qvals_table``) and the kind model's rows
  from them (``series_io.kind_cohort_from``); with a simulated response the
  rows are made from events drawn on the real visits
  (``simulated_response.simulated_cohort``) and the planted truth is stored.
  Also each bin's room to its limit and the events' durations (the event
  rule's drop, ``event_rule_drop``). Stored as
  ``cohorts/<animal>__<kind>.pkl``: a dict with ``cohort`` (session key ->
  ``CohortRows``), ``rooms`` and ``durations``.
- ``fit``: the runner's shared stage (``series_runner.fit_piece``): per
  animal, kind and model, the fit at each unit of the run, the animal first:
  a day's fit holds the penalties of the animal fit of the same run
  (``rate_series_family.rate_fit``: ``visit_rate.fit_visit_rate`` with
  ``animal_fit``). A worker keeps one design cache for the animal it fits
  (``visit_rate.PreparedCohort``, both rate kinds,
  ``rate_series_family.design_cohort``): the pieces of one animal that it takes
  one after another compute each design column once, with the same numbers.
  One worker per animal shares the most. Stored as
  ``fits/<animal>__<kind>__<model>__<unit>.pkl`` (``series_io.save_fit``:
  the ``VisitRateFit`` whole, with its designs) and its records as JSON lines
  beside it. ``--collinearity skip`` (synthetic responses only) leaves the
  records' collinearity out (each term's entry says it was not computed); the
  piece status (``options``) and the provenance say so.
- ``manifest``: what ran (``manifest.json``).
- ``clear-claims``: remove a stage's claims (only when none of its workers
  runs).

THE RESPONSE (``--response``): ``simulated:<scenario>:<seed>`` fits events drawn forward in time
on the real visits from a planted scenario (``simulated_response``; the
cohort step rebuilds the rows from the drawn events, and the cohort stage
also writes the planted truth, ``truth/<animal>.parquet``:
``rate_series_family.simulated_cohort_piece``); ``real`` fits the real event starts and is refused unless
``--allow-real-response`` is given too (at ``plan`` and at every stage). The
choice is in the folder's name, in ``run.json`` and in every output's
``.provenance.json`` (``response``, ``response_is_real``).

Each output has a ``.provenance.json`` sidecar; each piece writes its status
(``pieces/<stage>/<piece>.json``: ok or failed with the error, its time, the
process's peak memory, the device). A finished piece is skipped unless
``--overwrite``.

Usage (from the repository root, with the data root set)::

    python scripts/replay_models/rate/fit_rate_series.py plan \\
        --run-id try1 --response simulated:nothing_planted:1 --animals chimi \\
        --kinds swr --models B6 joint
    python scripts/replay_models/rate/fit_rate_series.py cohort \\
        --run-dir <run folder>
    python scripts/replay_models/rate/fit_rate_series.py fit \\
        --run-dir <run folder> --device cpu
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
from continuum_swr_replay.analysis.replay_models import (  # noqa: E402
    visit_tables as vt,
)
from continuum_swr_replay.analysis.replay_models.rate import (  # noqa: E402
    rate_series_family as rate,
)

#: The stages this script runs.
STAGES = ("cohort", "fit")


def make_plan(argv: Sequence[str]) -> Path:
    """Write a rate series run's plan (``series_runner.make_plan`` on
    ``visit_tables.load_tables``); returns the run folder."""
    return rs.make_plan(argv, "rate", vt.load_tables)


def main(argv: Sequence[str] | None = None) -> None:
    rs.stage_main(
        argv,
        "rate",
        STAGES,
        {
            "cohort": lambda plan, piece, run_dir, args: rate.cohort_piece(
                plan, piece, run_dir
            )
        },
        description=__doc__.splitlines()[0],
        make_plan=make_plan,
    )


if __name__ == "__main__":
    main()
