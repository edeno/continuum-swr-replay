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
from continuum_swr_replay.analysis.replay_models.rate import (  # noqa: E402
    visit_rate as vr,
)
from continuum_swr_replay.analysis.replay_models.rate.series_checks import (  # noqa: E402
    series_checks,
)
from scripts.replay_models.rate import _rate_series_run as rs  # noqa: E402

STAGES = ("heldout", "heldout_summary", "checks", "checks_summary")

#: Every model a gain reads, by name.
COMPARED = {spec.name: spec for spec in rsc.compared_models()}


def heldout_settings(args) -> tuple[rsc.HeldoutSettings, list[str], str]:
    """The held-out settings, the models, and the tag that names them."""
    settings = rsc.HeldoutSettings(
        n_folds=args.n_folds, block_visits=args.block_visits, penalties=args.penalties
    )
    models = list(args.models or COMPARED)
    unknown = sorted(set(models) - set(COMPARED))
    if unknown:
        raise SystemExit(f"models that no gain reads: {unknown}")
    tag = rs.heldout_tag(
        settings.n_folds, settings.block_visits, settings.penalties, args.models
    )
    return settings, models, tag


def full_fits(
    plan: rs.Plan, run_dir: Path, piece: rs.Piece, cohort: dict, models: Sequence[str]
) -> dict[str, vr.VisitRateFit]:
    """Each model's full-data animal fit: the run's stored fit for a model of
    the plan (its fit piece must be ok and unchanged, ``require_source``),
    else fitted here on the same rows and settings (the drop-one models)."""
    out = {}
    for name in models:
        path = rs.fit_path(run_dir, piece.animal, piece.kind, name, "animal")
        if name in plan.models and "animal" in plan.fit_bys:
            source = rs.Piece("fit", piece.animal, piece.kind, name)
            rs.require_source(run_dir, source, path)
            out[name] = series_io.load_fit(path)
        else:
            out[name] = vr.fit_visit_rate(
                cohort,
                model=COMPARED[name],
                kind=rs.KINDS[piece.kind],
                settings=plan.visit_settings("animal"),
                table_sha256=rs.input_hashes(plan),
            )
    return out


def heldout_piece(plan, piece, run_dir: Path, args) -> list[Path]:
    settings, models, tag = heldout_settings(args)
    path = rs.cohort_path(run_dir, piece.animal, piece.kind)
    rs.require_source(run_dir, rs.Piece("cohort", piece.animal), path)
    cohort = pd.read_pickle(path)["cohort"]
    scores = rsc.heldout_scores(
        cohort,
        models=[COMPARED[m] for m in models],
        kind=rs.KINDS[piece.kind],
        settings=plan.visit_settings(piece.fit_by),
        heldout=settings,
        full_fits=full_fits(plan, run_dir, piece, cohort, models),
    )
    path = Path(run_dir) / "heldout" / tag / f"{piece.name}.parquet"
    rs.write_parquet(path, scores, plan)
    rs.provenance(plan, piece, path, {"heldout": settings.record(), "models": models})
    return [path]


def heldout_summary_piece(plan, piece, run_dir: Path, args) -> list[Path]:
    settings, models, tag = heldout_settings(args)
    folder = Path(run_dir) / "heldout" / tag
    read, complete = rs.completeness(
        run_dir, plan, ("heldout",), args.allow_partial, tag
    )
    scores = pd.concat(
        [
            rs.without_labels(pd.read_parquet(folder / f"{p.name}.parquet"))
            for p in read
        ],
        ignore_index=True,
    )
    present = set(scores["model"])
    comparisons = [c for c in rsc.COMPARISONS if {c.model, c.against} <= present]
    gains = rsc.heldout_gains(scores, comparisons)
    tables = {
        "scores": scores,
        "gains": gains,
        "gain_summary": rsc.gain_summary(gains, n_draws=plan.n_draws, seed=plan.seed),
    }
    day = gains[gains["fit_by"] == "day"]
    if len(day):
        tables["day_spread"] = rsc.day_spread(day)
    outputs = []
    for name, table in tables.items():
        path = folder / "summary" / f"{name}.parquet"
        rs.write_parquet(path, table.assign(**complete["columns"]), plan)
        rs.provenance(
            plan,
            piece,
            path,
            {
                "heldout": settings.record(),
                "models": models,
                "partial": complete["columns"]["partial"],
                "pieces_not_read": complete["pieces_not_read"],
            },
        )
        outputs.append(path)
    return outputs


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
    folder = Path(run_dir) / "checks"
    read, complete = rs.completeness(run_dir, plan, ("checks",), args.allow_partial)
    outputs = []
    for name in ("time_rescaling", "residuals"):
        parts = [
            rs.without_labels(pd.read_parquet(folder / p.name / f"{name}.parquet"))
            for p in read
        ]
        parts = [p for p in parts if len(p)] or parts
        path = folder / "summary" / f"{name}.parquet"
        table = pd.concat(parts, ignore_index=True).assign(**complete["columns"])
        rs.write_parquet(path, table, plan)
        rs.provenance(
            plan,
            piece,
            path,
            {
                "partial": complete["columns"]["partial"],
                "pieces_not_read": complete["pieces_not_read"],
            },
        )
        outputs.append(path)
    return outputs


WORK = {
    "heldout": heldout_piece,
    "heldout_summary": heldout_summary_piece,
    "checks": checks_piece,
    "checks_summary": checks_summary_piece,
}


def main(argv: Sequence[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else list(argv)
    parser = rs.stage_parser(__doc__.splitlines()[0], STAGES)
    rs.add_heldout_arguments(parser)
    args = parser.parse_args(argv)
    tag = heldout_settings(args)[2] if args.stage.startswith("heldout") else ""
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
