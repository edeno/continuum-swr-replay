#!/usr/bin/env python
"""Assess the stored fits of a rate series run: the held-out comparison and
the goodness-of-fit checks.

Commands (each runs the pieces of one stage, as ``fit_rate_series.py``):

- ``heldout``: per animal, rate kind and unit of the fit, the held-out log
  likelihood of each model in each unit, session and fold
  (``rate_series_comparison.heldout_scores``), with the settings
  ``--n-folds`` (default 5), ``--block-visits`` (default 5 visits, the lead's
  decision; ``none`` for one part of each session per fold) and
  ``--penalties`` (``held``, default, or ``reml``). The models are
  ``--models`` (default: every model a gain reads,
  ``rate_series_comparison.compared_models``: the series and the joint
  model's drop-one models). Each model's full-data animal fit is the run's
  stored fit where there is one, else fitted here (the drop-one models). The
  scores are ``heldout/<settings>/<piece>.parquet``; ``<settings>`` names the
  folds, the block and the penalties, and a run can hold several.
- ``heldout_summary``: the gains of ``COMPARISONS`` in each unit
  (``heldout_gains``), over the animals (``gain_summary``) and their spread
  over days (``day_spread``): ``heldout/<settings>/summary/``.
  The two held-out stages are the runner's, shared with the content series
  (``_rate_series_run.heldout_piece``, ``heldout_summary_piece``, on
  ``series_comparison``).
- ``checks``: per animal, rate kind, model and unit, the time-rescaling test
  and the residual tables (``series_checks.series_checks``) of the stored fit
  on the stored cohort rows: ``checks/<piece>/{time_rescaling,residuals}.parquet``.
- ``checks_summary``: every piece's checks in one table each:
  ``checks/summary/``.

Each piece reads only source pieces (the cohort, the stored fits) that are
ok, finished before it started and unchanged
(``_rate_series_run.require_source``); each summary reads every planned
piece of its stage and refuses when one is not ok, unless
``--allow-partial`` (its tables then say ``partial``). Every table carries
``response`` and ``run_id``.

The held-out comparison at a piece reads the sessions of one animal: the
folds' rotation starts at each session's place among the animal's sessions
(``rate_series_comparison.session_folds``), not among the cohort's.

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

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from continuum_swr_replay.analysis.replay_models.rate import (  # noqa: E402
    rate_series_comparison as rsc,
)
from continuum_swr_replay.analysis.replay_models.rate import series_io  # noqa: E402
from continuum_swr_replay.analysis.replay_models.rate.series_checks import (  # noqa: E402
    series_checks,
)
from scripts.replay_models.rate import _rate_series_run as rs  # noqa: E402

STAGES = ("heldout", "heldout_summary", "checks", "checks_summary")

#: Every model a gain reads, by name.
COMPARED = {spec.name: spec for spec in rsc.compared_models()}


def heldout_settings(args) -> tuple:
    """The held-out settings, the models and their tag of a rate run
    (``_rate_series_run.heldout_settings``)."""
    return rs.heldout_settings(args, "rate")


def checks_piece(plan, piece, run_dir: Path, args) -> list[Path]:
    fit_file = rs.fit_path(run_dir, piece.animal, piece.kind, piece.model, piece.fit_by)
    cohort_file = rs.cohort_path(run_dir, piece.animal, piece.kind)
    rs.require_source(
        run_dir, rs.Piece("fit", piece.animal, piece.kind, piece.model), fit_file
    )
    rs.require_source(run_dir, rs.Piece("cohort", piece.animal), cohort_file)
    fit = series_io.load_fit(fit_file)
    cohort = pd.read_pickle(cohort_file)["cohort"]
    checks = series_checks(fit, cohort)
    outputs = []
    for name in ("time_rescaling", "residuals"):
        path = Path(run_dir) / "checks" / piece.name / f"{name}.parquet"
        rs.write_parquet(path, getattr(checks, name), plan)
        rs.provenance(plan, piece, path)
        outputs.append(path)
    return outputs


def checks_summary_piece(plan, piece, run_dir: Path, args) -> list[Path]:
    return rs.summarize_checks(
        plan, piece, run_dir, args, ("time_rescaling", "residuals")
    )


WORK = {
    "heldout": rs.heldout_piece,
    "heldout_summary": rs.heldout_summary_piece,
    "checks": checks_piece,
    "checks_summary": checks_summary_piece,
}


def main(argv: Sequence[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else list(argv)
    parser = rs.stage_parser(__doc__.splitlines()[0], STAGES)
    rs.add_heldout_arguments(parser)
    args = parser.parse_args(argv)
    tag = (
        rs.heldout_settings(args, "rate")[2] if args.stage.startswith("heldout") else ""
    )
    rs.start_stage(args, "rate")
    counts = rs.run_stage(
        args.run_dir,
        args.stage,
        lambda plan, piece: WORK[args.stage](plan, piece, args.run_dir, args),
        only=args.piece,
        overwrite=args.overwrite,
        overwrite_before=args.overwrite_before,
        tag=tag,
    )
    rs.exit_on_failure(counts)


if __name__ == "__main__":
    main()
