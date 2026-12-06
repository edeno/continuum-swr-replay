#!/usr/bin/env python
"""Assess the stored fits of an mPFC series run: the held-out comparison and
the goodness-of-fit checks.

Commands (each runs the pieces of one stage, as ``fit_mpfc_series.py``;
the stages are in ``analysis/replay_models/mpfc/mpfc_series_stages.py``):

- ``heldout``: per recording day, the held-out log likelihood of each
  compared model, cell, epoch and fold
  (``mpfc_series_comparison.heldout_scores`` on the day's stored rows and
  counts), with the settings ``--n-folds`` (default 5), ``--block-visits``
  (default 5 visits; ``none`` for one part of each epoch per fold),
  ``--penalties`` (``reml``, the shared default, or ``held``) and ``--models`` (default:
  every model a gain of ``mpfc_series_comparison.COMPARISONS`` reads). Under
  ``reml`` each fold chooses its penalties on its training rows with the
  plan's choice and search, and takes nothing from a full-day fit: no stored
  fit is read. Under ``held`` each model's full-day fit, whose penalties a
  fold holds, is the run's stored fit where the plan fits the model (its fit
  piece must be ok and unchanged), else fitted here on the day (the drop-one
  models, a model the plan leaves out; started from its parent's fit when
  that is among them; listed in the provenance as ``fitted_here``). The
  folds' rotation starts at 0 on every day. Written to
  ``heldout/<settings>/<piece>.parquet``. As each model's fold fit and score
  finish, one line goes to the log (``mpfc_series_comparison.progress_line``:
  the day, the fold, the model and its place, the seconds of the fit and of
  the score, the cells fitted and not converged), and the same records are
  in the piece's provenance (``model_seconds``). ``--fold-starts`` (this
  script's own option): ``cold`` (the default), each fold's REML search
  starts at each cell's mgcv starting values; ``parent``, from the fit of the
  model's parent in the same fold (``heldout_scores(fold_starts=...)``). The
  settings tag does not hold it: the scores and the provenance record it, and
  the summary refuses fold pieces made with another start than its own
  ``--fold-starts``. The shared launcher does not pass it.
- ``heldout_summary``: from every ``heldout`` piece, the gains of the
  comparisons whose two models were scored, per cell (``heldout_gains``),
  per day (``day_gains``), per animal (``animal_gains``, pooled over its
  cells of every day) and over the animals (``gain_summary``, the plain t
  interval over the animals), each on the default scale (nats per held-out
  spike):
  ``heldout/<settings>/summary/``.
- ``checks``: per day and checked model (the family's ``check_models``: the
  base B6, Q-kinds and the joint model on both bases, those the plan fits),
  ``mpfc_series_checks.day_checks`` of the stored fit on the day it was
  fitted on. The stored fit has no shared design matrix: it is built again
  from the cohort piece's day (``mpfc_series.build_day_design``) and refused
  unless its column names are the stored fit's. Written to
  ``checks/<piece>/<table>.parquet``: ``cells``, ``residuals``,
  ``calibration``, ``autocorrelation``, ``by_epoch`` and the per-cell
  reductions ``check_values`` and ``residual_curves``.
- ``checks_summary``: every piece's tables in one table each, and
  ``check_values__by_day`` (the share of a day's cells outside each band,
  ``cell_values_by_day``), ``check_values__over_animals``,
  ``residual_curves__by_day`` (the mean relative residual over a day's
  cells, ``cell_curves_by_day``) and ``residual_curves__over_animals``:
  ``checks/summary/``.

Each piece reads only source pieces that are ok, finished before it started
and unchanged; each summary reads every planned piece of its stage and
refuses when one is not ok, unless ``--allow-partial``.

Usage::

    python scripts/replay_models/mpfc/assess_mpfc_series.py heldout --run-dir <run> \\
        --block-visits 5 --penalties reml
    python scripts/replay_models/mpfc/assess_mpfc_series.py heldout_summary --run-dir <run>
    python scripts/replay_models/mpfc/assess_mpfc_series.py checks --run-dir <run>
    python scripts/replay_models/mpfc/assess_mpfc_series.py checks_summary --run-dir <run>
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from continuum_swr_replay.analysis.replay_models import (  # noqa: E402
    series_runner as rs,
)

# isort: off
# every family registered, in the order rate, content, mpfc (FAMILIES keeps
# the order of registration, which series_runner.read_plan's message lists)
from continuum_swr_replay.analysis.replay_models import families  # noqa: E402, F401
from continuum_swr_replay.analysis.replay_models.mpfc import (  # noqa: E402
    mpfc_series_stages as stages,
)

# isort: on
from continuum_swr_replay.analysis.replay_models.mpfc import (  # noqa: E402
    mpfc_series_comparison as cmp,
)

STAGES = ("heldout", "heldout_summary", "checks", "checks_summary")


def main(argv: Sequence[str] | None = None) -> None:
    """The stage command (``series_runner.stage_main``), with this
    script's own option ``--fold-starts`` (``cold``, the default, or
    ``parent``) taken off the command line first; a call for help prints
    this option before the stage command's help, which does not know it."""
    own = argparse.ArgumentParser(
        add_help=False,
        usage="%(prog)s [--fold-starts {cold,parent}] <the stage command, below>",
    )
    own.add_argument(
        "--fold-starts",
        choices=cmp.FOLD_STARTS,
        default="cold",
        help="heldout and heldout_summary: where a fold's penalty search "
        "starts, cold (the default) or from the parent model's fold fit",
    )
    known, rest = own.parse_known_args(sys.argv[1:] if argv is None else list(argv))
    if {"-h", "--help"} & set(rest):
        own.print_help()
        print()
    stages.FOLD_STARTS["value"] = known.fold_starts
    rs.stage_main(
        rest, stages.FAMILY, STAGES, stages.WORK, description=__doc__.splitlines()[0]
    )


if __name__ == "__main__":
    main()
