#!/usr/bin/env python
"""Assess the stored fits of a rate series run: the held-out comparison and
the goodness-of-fit checks.

Commands (each runs the pieces of one stage, as ``fit_rate_series.py``):

- ``heldout``: per animal, rate kind, unit of the fit and fold, the held-out
  log likelihood of each model in each unit and session of the fold
  (``series_comparison.heldout_fold_scores`` on
  ``rate_series_comparison.RATE``), with the settings ``--n-folds`` (default
  5), ``--block-visits`` (default 5 visits, the lead's decision; ``none`` for
  one part of each session per fold) and ``--penalties`` (``reml``, default,
  the lead's decision C13, or ``held``). The models are ``--models``
  (default: every model a gain reads,
  ``rate_series_comparison.compared_models``: the series and the joint
  model's drop-one models). Under ``reml`` a fold's fit reads no full-data
  fit (its penalties are chosen on its training rows alone). Under ``held``
  each model's full-data animal fit, whose penalties the folds hold, is the
  run's stored fit where there is one, else the fit of a piece of its own
  per animal and kind (the drop-one models: ``heldout/<settings>/full_fits/``),
  which the fold pieces of that animal and kind wait for. The scores are
  ``heldout/<settings>/<piece>.parquet``; ``<settings>`` names the folds, the
  block and the penalties, and a run can hold several.
- ``heldout_summary``: the scores of every fold piece, refused when every
  training fit of a model was refused in an animal; the gains of
  ``COMPARISONS`` in each unit (``heldout_gains``), over the animals
  (``gain_summary``) and their spread over days (``day_spread``):
  ``heldout/<settings>/summary/``.
  The two held-out stages are the runner's, shared with the content series
  (``series_runner.heldout_piece``, ``heldout_summary_piece``, on
  ``series_comparison``).
- ``checks``: per animal, rate kind, model and unit, the time-rescaling test,
  the residual tables and the influence of each well visit
  (``series_checks.series_checks``) of the stored fit on the stored cohort
  rows: ``checks/<piece>/{time_rescaling,residuals,visit_influence}.parquet``.
- ``checks_summary``: every piece's checks in one table each:
  ``checks/summary/``.

Each piece reads only source pieces (the cohort, the stored fits) that are
ok, finished before it started and unchanged
(``series_pieces.require_source``); each summary reads every planned
piece of its stage and refuses when one is not ok, unless
``--allow-partial`` (its tables then say ``partial``). Every table carries
``response`` and ``run_id``.

The held-out comparison at a piece reads the sessions of one animal: the
folds' rotation starts at each session's place among the animal's sessions
(``series_comparison.session_folds``), not among the cohort's.

Usage::

    python scripts/replay_models/rate/assess_rate_series.py heldout \\
        --run-dir <run folder> --block-visits 5 --penalties held
    python scripts/replay_models/rate/assess_rate_series.py heldout_summary \\
        --run-dir <run folder>
    python scripts/replay_models/rate/assess_rate_series.py checks --run-dir <run folder>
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

STAGES = ("heldout", "heldout_summary", "checks", "checks_summary")


def main(argv: Sequence[str] | None = None) -> None:
    rs.stage_main(argv, "rate", STAGES, description=__doc__.splitlines()[0])


if __name__ == "__main__":
    main()
