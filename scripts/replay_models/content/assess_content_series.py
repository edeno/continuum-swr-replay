#!/usr/bin/env python
"""Assess the stored fits of a content series run: the goodness-of-fit checks.

Commands (each runs the pieces of one stage, as ``fit_content_series.py``):

- ``checks``: per animal, kind, model and unit of the fit, the checks of the
  stored fit on the stored cohort rows of the kind
  (``content_series_checks.content_checks``):
  ``checks/<piece>/<table>.parquet``, one per table of :data:`TABLES`
  (``units``: each unit's fit and its calibration summary; ``cells``: observed
  against predicted share by covariate cell; ``calibration``; ``dispersion``;
  ``event_dependence``; ``arm_pairs``, ``arm_classes``). The models checked are
  the plan's among the family's (``_rate_series_run.FAMILIES``: the base C6
  and the joint model).
- ``checks_summary``: every piece's checks in one table each:
  ``checks/summary/`` (``_rate_series_run.summarize_checks``).

The held-out comparison is not built yet. Each piece reads only source pieces
(the cohort, the stored fit) that are ok, finished before it started and
unchanged (``_rate_series_run.require_source``); the summary reads every
planned ``checks`` piece and refuses when one is not ok, unless
``--allow-partial`` (its tables then say ``partial``). Every table carries
``response`` and ``run_id``.

Usage::

    python scripts/replay_models/content/assess_content_series.py checks --run-dir <run>
    python scripts/replay_models/content/assess_content_series.py checks_summary \\
        --run-dir <run>
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from continuum_swr_replay.analysis.replay_models.content import (  # noqa: E402
    content_series_checks as cc,
)
from scripts.replay_models.rate import _rate_series_run as rs  # noqa: E402

FAMILY = "content"
STAGES = ("checks", "checks_summary")
#: The tables of one piece's checks.
TABLES = cc.CHECK_TABLES


def checks_piece(plan: rs.Plan, piece: rs.Piece, run_dir: Path, args) -> list[Path]:
    fit_file = rs.fit_path(run_dir, piece.animal, piece.kind, piece.model, piece.fit_by)
    cohort_file = rs.cohort_path(run_dir, piece.animal, piece.kind)
    rs.require_source(
        run_dir, rs.Piece("fit", piece.animal, piece.kind, piece.model), fit_file
    )
    rs.require_source(run_dir, rs.Piece("cohort", piece.animal), cohort_file)
    fit = pd.read_pickle(fit_file)
    cohort = pd.read_pickle(cohort_file)["cohort"]
    checks = cc.content_checks(fit, cohort)
    outputs = []
    for name in TABLES:
        path = Path(run_dir) / "checks" / piece.name / f"{name}.parquet"
        rs.write_parquet(path, getattr(checks, name), plan)
        rs.provenance(plan, piece, path)
        outputs.append(path)
    return outputs


def checks_summary_piece(
    plan: rs.Plan, piece: rs.Piece, run_dir: Path, args
) -> list[Path]:
    return rs.summarize_checks(plan, piece, run_dir, args, TABLES)


WORK = {"checks": checks_piece, "checks_summary": checks_summary_piece}


def main(argv: Sequence[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else list(argv)
    args = rs.stage_parser(__doc__.splitlines()[0], STAGES).parse_args(argv)
    rs.start_stage(args, FAMILY)
    counts = rs.run_stage(
        args.run_dir,
        args.stage,
        lambda plan, piece: WORK[args.stage](plan, piece, args.run_dir, args),
        only=args.piece,
        overwrite=args.overwrite,
        overwrite_before=args.overwrite_before,
    )
    rs.exit_on_failure(counts)


if __name__ == "__main__":
    main()
