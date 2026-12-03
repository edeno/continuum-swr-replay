#!/usr/bin/env python
"""Assess the stored fits of an mPFC series run: the held-out comparison and
the goodness-of-fit checks.

Commands (each runs the pieces of one stage, as ``fit_mpfc_series.py``):

- ``heldout``: per recording day, the held-out log likelihood of each
  compared model, cell, epoch and fold
  (``mpfc_series_comparison.heldout_scores`` on the day's stored rows and
  counts), with the settings ``--n-folds`` (default 5), ``--block-visits``
  (default 5 visits; ``none`` for one part of each epoch per fold),
  ``--penalties`` (``reml``, this series' default, or ``held``) and ``--models`` (default:
  every model a gain of ``mpfc_series_comparison.COMPARISONS`` reads). Under
  ``reml`` each fold chooses its penalties on its training rows with the
  plan's choice and search, and takes nothing from a full-day fit: no stored
  fit is read. Under ``held`` each model's full-day fit, whose penalties a
  fold holds, is the run's stored fit where the plan fits the model (its fit
  piece must be ok and unchanged), else fitted here on the day (the drop-one
  models, a model the plan leaves out; started from its parent's fit when
  that is among them; listed in the provenance as ``fitted_here``). The
  folds' rotation starts at 0 on every day. Written to
  ``heldout/<settings>/<piece>.parquet``.
- ``heldout_summary``: from every ``heldout`` piece, the gains of the
  comparisons whose two models were scored, per cell (``heldout_gains``),
  per day (``day_gains``) and over the days and animals (``gain_summary``),
  each on the default scale (nats per held-out spike):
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
import dataclasses
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from continuum_swr_replay.analysis.replay_models.mpfc import (  # noqa: E402
    mpfc_series as ms,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (  # noqa: E402
    mpfc_series_checks as chk,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (  # noqa: E402
    mpfc_series_comparison as cmp,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (  # noqa: E402
    mpfc_series_io as mio,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (  # noqa: E402
    mpfc_series_statistics as mss,
)
from scripts.replay_models.mpfc import _mpfc_run as mrun  # noqa: E402
from scripts.replay_models.rate import _rate_series_run as rs  # noqa: E402

FAMILY = mrun.NAME
STAGES = ("heldout", "heldout_summary", "checks", "checks_summary")
#: The tables of one checks piece: ``day_checks``' and the two reductions.
CHECK_TABLES: tuple[str, ...] = (
    *chk.DayChecks._fields,
    "check_values",
    "residual_curves",
)


def _cohort(run_dir: Path, piece: rs.Piece) -> Path:
    path = mrun.cohort_path(run_dir, piece.animal, piece.fit_by)
    rs.require_source(
        run_dir, rs.Piece("cohort", piece.animal, fit_by=piece.fit_by), path
    )
    return path


def _stored_fit(run_dir: Path, animal: str, date: str, model: str) -> ms.DayFit:
    path = mrun.fit_path(run_dir, animal, date, model)
    rs.require_source(run_dir, rs.Piece("fit", animal, model=model, fit_by=date), path)
    return mio.load_day_fit(path)


# --- The held-out comparison ------------------------------------------------------------


def heldout_piece(plan: rs.Plan, piece: rs.Piece, run_dir: Path, args) -> list[Path]:
    """One day's held-out scores (module docstring)."""
    settings, models, tag = rs.heldout_settings(args, FAMILY)
    cohort = _cohort(run_dir, piece)
    day = pd.read_pickle(cohort)["day"]
    specs = [s for s in cmp.compared_models() if s.name in set(models)]
    full_fits, fitted_here = {}, []
    # a fold's REML fit takes nothing from the full-day fit: only held
    # penalties read it
    for spec in specs if settings.penalties == "held" else []:
        if spec.name in plan.models:
            full_fits[spec.name] = _stored_fit(
                run_dir, piece.animal, piece.fit_by, spec.name
            )
        else:
            full_fits[spec.name] = ms.fit_day(
                spec,
                mrun.prepared_day(cohort),
                parent=full_fits.get(spec.parent),
                **mrun.fit_settings(plan),
            )
            fitted_here.append(spec.name)
    scores = cmp.heldout_scores(
        day,
        specs,
        heldout=settings,
        full_fits=full_fits or None,
        fit_settings=mrun.fit_settings(plan),
    )
    path = Path(run_dir) / "heldout" / tag / f"{piece.name}.parquet"
    rs.write_parquet(path, scores, plan)
    mrun.provenance(
        plan,
        piece,
        path,
        {
            "heldout": settings.record(),
            "models": [s.name for s in specs],
            "fitted_here": fitted_here,
            "fold_offset": 0,
            "cohort": str(cohort),
        },
    )
    return [path]


def heldout_tables(scores: pd.DataFrame, *, n_draws: int, seed: int) -> dict:
    """The gains of every comparison whose two models were scored, per cell,
    per day and over the days and animals."""
    present = set(scores["model"])
    comparisons = [c for c in cmp.COMPARISONS if {c.model, c.against} <= present]
    gains = cmp.heldout_gains(scores, comparisons)
    return {
        "scores": scores,
        "gains": gains,
        "day_gains": cmp.day_gains(gains),
        "gain_summary": cmp.gain_summary(gains, n_draws=n_draws, seed=seed),
    }


def heldout_summary_piece(
    plan: rs.Plan, piece: rs.Piece, run_dir: Path, args
) -> list[Path]:
    """The run's held-out gains (module docstring)."""
    settings, models, tag = rs.heldout_settings(args, FAMILY)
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
    outputs = []
    for name, table in heldout_tables(
        scores, n_draws=plan.n_draws, seed=plan.seed
    ).items():
        path = folder / "summary" / f"{name}.parquet"
        rs.write_parquet(path, table.assign(**complete["columns"]), plan)
        mrun.provenance(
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


# --- The checks ------------------------------------------------------------------------


def with_design(fit: ms.DayFit, prepared: ms.PreparedDay) -> ms.DayFit:
    """A stored fit with its shared design matrix built again on its day.

    Raises
    ------
    ValueError
        If the design built again does not have the stored fit's columns.
    """
    design = ms.build_day_design(fit.model, prepared)
    if design.coef_names != fit.design.coef_names:
        raise ValueError(
            f"the design of {fit.model.name} built again on {'/'.join(fit.day)} has "
            "other columns than the stored fit's"
        )
    return dataclasses.replace(fit, design=dataclasses.replace(fit.design, X=design.X))


def check_tables(fit: ms.DayFit, prepared: ms.PreparedDay, *, seed: int) -> dict:
    """Every table of one checks piece (:data:`CHECK_TABLES`)."""
    checks = chk.day_checks(with_design(fit, prepared), prepared, seed=seed)
    return {
        **checks._asdict(),
        "check_values": chk.check_values(checks),
        "residual_curves": chk.residual_curves(checks),
    }


def checks_piece(plan: rs.Plan, piece: rs.Piece, run_dir: Path, args) -> list[Path]:
    """One day's and model's checks (module docstring)."""
    cohort = _cohort(run_dir, piece)
    fit = _stored_fit(run_dir, piece.animal, piece.fit_by, piece.model)
    tables = check_tables(fit, mrun.prepared_day(cohort), seed=plan.seed)
    outputs = []
    for name, table in tables.items():
        path = Path(run_dir) / "checks" / piece.name / f"{name}.parquet"
        rs.write_parquet(path, table, plan)
        mrun.provenance(plan, piece, path, {"cohort": str(cohort)})
        outputs.append(path)
    return outputs


def checks_summary_tables(
    tables: dict[str, pd.DataFrame], *, n_draws: int, seed: int
) -> dict[str, pd.DataFrame]:
    """The checks of every piece in one table each, and their reductions over
    cells, days and animals (module docstring)."""
    out = dict(tables)
    values = mss.cell_values_by_day(tables["check_values"])
    curves = mss.cell_curves_by_day(tables["residual_curves"])
    out |= {
        "check_values__by_day": values,
        "check_values__over_animals": mss.values_over_animals(
            values, n_draws=n_draws, seed=seed
        ),
        "residual_curves__by_day": curves,
        "residual_curves__over_animals": mss.curves_over_animals(
            curves, n_draws=n_draws, seed=seed
        ),
    }
    return out


def checks_summary_piece(
    plan: rs.Plan, piece: rs.Piece, run_dir: Path, args
) -> list[Path]:
    """The run's checks (module docstring)."""
    read, complete = rs.completeness(run_dir, plan, ("checks",), args.allow_partial)
    folder = Path(run_dir) / "checks"
    tables = {}
    for name in CHECK_TABLES:
        parts = [
            rs.without_labels(pd.read_parquet(folder / p.name / f"{name}.parquet"))
            for p in read
        ]
        tables[name] = pd.concat(
            [p for p in parts if len(p)] or parts, ignore_index=True
        )
    outputs = []
    made = checks_summary_tables(tables, n_draws=plan.n_draws, seed=plan.seed)
    for name, table in made.items():
        path = folder / "summary" / f"{name}.parquet"
        rs.write_parquet(path, table.assign(**complete["columns"]), plan)
        mrun.provenance(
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


def stage_parser() -> argparse.ArgumentParser:
    """The stages' options: the shared held-out settings, with this series'
    default for the folds' penalties (``mpfc_series_comparison.HELDOUT``)."""
    parser = rs.stage_parser(__doc__.splitlines()[0], STAGES)
    rs.add_heldout_arguments(parser)
    parser.set_defaults(penalties=cmp.HELDOUT.penalties)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else list(argv)
    args = stage_parser().parse_args(argv)
    tag = (
        rs.heldout_settings(args, FAMILY)[2] if args.stage.startswith("heldout") else ""
    )
    rs.start_stage(args, FAMILY)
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
