#!/usr/bin/env python
"""Assess the stored fits of a content series run: the held-out comparison and
the goodness-of-fit checks.

Commands (each runs the pieces of one stage, as ``fit_content_series.py``):

- ``heldout``: per animal, kind, unit of the fit and fold, the held-out log
  likelihood of each model in each unit and session of the fold
  (``series_comparison.heldout_fold_scores`` on
  ``content_series_comparison.CONTENT``: each held-out event's log
  likelihood of its shares under the training fit), with the settings
  ``--n-folds`` (default 5), ``--block-visits`` (default 5 visits; ``none``
  for one part of each session per fold), ``--penalties`` (``reml``,
  default, or ``held``) and ``--models`` (default: every model a gain reads,
  ``content_series_comparison.compared_models``). Under ``reml`` a fold's fit
  reads no full-data fit (its penalties are chosen on its training rows
  alone). Under ``held`` each model's full-data animal fit, whose penalties
  the folds hold, is the run's stored fit where there is one, else the fit
  of a piece of its own per animal and kind (the drop-one and the group's
  models: ``heldout/<settings>/full_fits/``), which the fold pieces of that
  animal and kind wait for. The scores are
  ``heldout/<settings>/<piece>.parquet``.
- ``heldout_summary``: the scores of every fold piece, the gains of
  ``content_series_comparison.COMPARISONS`` in each unit, over the animals
  and their spread over days: ``heldout/<settings>/summary/``. The two held-out stages are the runner's,
  shared with the rate series (``series_runner.heldout_piece``,
  ``heldout_summary_piece``, on ``series_comparison``).

- ``checks``: per animal, kind, model and unit of the fit, the checks of the
  stored fit on the stored cohort rows of the kind
  (``content_series_checks.content_checks``):
  ``checks/<piece>/<table>.parquet``, one per table of
  ``content_series_checks.CHECK_TABLES`` (the runner's shared stage,
  ``series_runner.checks_piece``)
  (``units``: each unit's fit and its calibration summary; ``cells``: observed
  against predicted share by covariate cell; ``calibration``; ``dispersion``;
  ``event_dependence``; ``arm_pairs``, ``arm_classes``; ``visit_influence``:
  each well visit's one-step leave-one-out influence on the fit, shared with
  the rate series). The models checked are
  the plan's among the family's (``series_runner.FAMILIES``: the base C6
  and the joint model).
- ``checks_summary``: every piece's checks in one table each:
  ``checks/summary/`` (``series_runner.summarize_checks``).

Each piece reads only source pieces (the cohort, the stored fits) that are
ok, finished before it started and unchanged
(``series_pieces.require_source``); each summary reads every planned
piece of its stage and refuses when one is not ok, unless
``--allow-partial`` (its tables then say ``partial``). Every table carries
``response`` and ``run_id``.

Usage::

    python scripts/replay_models/content/assess_content_series.py heldout \\
        --run-dir <run> --block-visits 5 --penalties held
    python scripts/replay_models/content/assess_content_series.py heldout_summary \\
        --run-dir <run>
    python scripts/replay_models/content/assess_content_series.py checks --run-dir <run>
    python scripts/replay_models/content/assess_content_series.py checks_summary \\
        --run-dir <run>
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

FAMILY = "content"
STAGES = ("heldout", "heldout_summary", "checks", "checks_summary")


def main(argv: Sequence[str] | None = None) -> None:
    rs.stage_main(argv, FAMILY, STAGES, description=__doc__.splitlines()[0])


if __name__ == "__main__":
    main()
