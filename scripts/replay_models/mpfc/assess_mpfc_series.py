#!/usr/bin/env python
"""Assess the stored fits of an mPFC series run: the held-out comparison and
the goodness-of-fit checks.

Commands (each runs the pieces of one stage, as ``fit_mpfc_series.py``):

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
import collections
import dataclasses
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from continuum_swr_replay.analysis.replay_models import (  # noqa: E402
    series_runner as rs,
)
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
from continuum_swr_replay.runs import series_pieces as sp  # noqa: E402
from scripts.replay_models import _series_families  # noqa: E402, F401
from scripts.replay_models.mpfc import _mpfc_run as mrun  # noqa: E402

FAMILY = mrun.NAME
#: Where each fold's REML search starts (``--fold-starts``, read by
#: :func:`main`; ``mpfc_series_comparison.FOLD_STARTS``).
FOLD_STARTS = {"value": "cold"}
STAGES = ("heldout", "heldout_summary", "checks", "checks_summary")
#: The tables of one checks piece: ``day_checks``' and the two reductions.
CHECK_TABLES: tuple[str, ...] = (
    *chk.DayChecks._fields,
    "check_values",
    "residual_curves",
)


def _cohort(run_dir: Path, piece: sp.Piece) -> Path:
    path = mrun.cohort_path(run_dir, piece.animal, piece.fit_by)
    sp.require_source(
        run_dir, sp.Piece("cohort", piece.animal, fit_by=piece.fit_by), path
    )
    return path


def _stored_fit(run_dir: Path, animal: str, date: str, model: str) -> ms.DayFit:
    path = mrun.fit_path(run_dir, animal, date, model)
    sp.require_source(run_dir, sp.Piece("fit", animal, model=model, fit_by=date), path)
    return mio.load_day_fit(path)


# --- The held-out comparison ------------------------------------------------------------


def _full_fit(
    plan: rs.Plan, run_dir: Path, piece: sp.Piece, model: str, tag: str
) -> ms.DayFit:
    """A compared model's full-day fit of a piece's day: the run's stored fit
    where the plan fits the model (its fit piece), else the fit of its
    full-fit piece of the stage; either must be ok and unchanged."""
    if model in plan.models:
        return _stored_fit(run_dir, piece.animal, piece.fit_by, model)
    source = sp.Piece("heldout", piece.animal, model=model, fit_by=piece.fit_by)
    path = mrun.heldout_full_fit_path(run_dir, tag, source)
    sp.require_source(run_dir, source, path, tag=tag)
    fit = pd.read_pickle(path)
    if not isinstance(fit, ms.DayFit) or fit.model.name != model:
        raise ValueError(f"{path} is not a stored day fit of {model}")
    return fit


def heldout_full_fit_piece(
    plan: rs.Plan, piece: sp.Piece, run_dir: Path, args
) -> list[Path]:
    """A full-fit piece of the ``heldout`` stage: a compared model's full-day
    fit that the plan does not hold (module docstring)."""
    settings, models, tag = rs.heldout_settings(args, FAMILY)
    cohort = _cohort(run_dir, piece)
    parent_name = mrun.heldout_full_parent(plan, piece.model, tag)
    parent = (
        None
        if parent_name is None
        else _full_fit(plan, run_dir, piece, parent_name, tag)
    )
    clock = time.perf_counter()
    fit = ms.fit_day(
        cmp.model_named(piece.model),
        mrun.prepared_day(cohort),
        parent=parent,
        **mrun.fit_settings(plan),
    )
    seconds = time.perf_counter() - clock
    path = mrun.heldout_full_fit_path(run_dir, tag, piece)
    # a drop-one model is not in mpfc_series.ALL_MODELS, which
    # mpfc_series_io.load_day_fit reads: the fit is pickled whole but its
    # shared design matrix
    sp.write_pickle(path, mio.stored_fit(fit))
    rs.provenance(
        plan,
        piece,
        path,
        {
            "heldout": settings.record(),
            "parent": parent_name,
            "fit_seconds": seconds,
            "statuses": dict(collections.Counter(fit.status)),
            "cohort": str(cohort),
        },
    )
    return [path]


def heldout_piece(plan: rs.Plan, piece: sp.Piece, run_dir: Path, args) -> list[Path]:
    """A ``heldout`` piece: a full-fit piece (a model), or one day's and
    fold's held-out scores (module docstring)."""
    if piece.fold is None:
        return heldout_full_fit_piece(plan, piece, run_dir, args)
    settings, models, tag = rs.heldout_settings(args, FAMILY)
    cohort = _cohort(run_dir, piece)
    day = mrun.cohort_file(cohort)["day"]
    specs = [s for s in cmp.compared_models() if s.name in set(models)]
    # a fold's REML fit takes nothing from the full-day fit: only held
    # penalties read it
    full_fits = (
        None
        if settings.penalties == "reml"
        else {s.name: _full_fit(plan, run_dir, piece, s.name, tag) for s in specs}
    )
    progress = []

    def report(record: dict) -> None:
        progress.append(record)
        print(cmp.progress_line(record), flush=True)

    scores = cmp.heldout_scores(
        day,
        specs,
        heldout=settings,
        full_fits=full_fits,
        fit_settings=mrun.fit_settings(plan),
        folds=[piece.fold],
        progress=report,
        fold_starts=FOLD_STARTS["value"],
    )
    path = Path(run_dir) / "heldout" / tag / f"{piece.name}.parquet"
    rs.write_parquet(path, scores, plan)
    rs.provenance(
        plan,
        piece,
        path,
        {
            "heldout": settings.record(),
            "models": [s.name for s in specs],
            "fold": piece.fold,
            "fold_offset": 0,
            "fitted_here": mrun.heldout_full_models(plan, tag),
            "cohort": str(cohort),
            "fold_starts": FOLD_STARTS["value"],
            "model_seconds": progress,
        },
    )
    return [path]


def heldout_tables(scores: pd.DataFrame, *, n_draws: int, seed: int) -> dict:
    """The gains of every comparison whose two models were scored, per cell,
    per day, per animal and over the animals."""
    present = set(scores["model"])
    comparisons = [c for c in cmp.COMPARISONS if {c.model, c.against} <= present]
    gains = cmp.heldout_gains(scores, comparisons)
    return {
        "scores": scores,
        "gains": gains,
        "day_gains": cmp.day_gains(gains),
        "animal_gains": cmp.animal_gains(gains),
        "gain_summary": cmp.gain_summary(gains, n_draws=n_draws, seed=seed),
    }


def heldout_days_read(
    run_dir: Path, plan: rs.Plan, read: Sequence[sp.Piece], tag: str
) -> tuple[pd.DataFrame, dict]:
    """The scores of each day of the ``heldout`` stage that enters the
    summary whole, and the days left out with why: a day enters with every
    one of its fold pieces read (``read``, from ``completeness``) or not at
    all.

    Returns
    -------
    scores : pd.DataFrame
        The days' fold pieces' scores, in the order of the pieces (a day's
        folds in fold order).
    left_out : dict
        Day piece name (``<animal>__<date>``) -> ``{"missing_fold_pieces":
        [...]}``.

    Raises
    ------
    RuntimeError
        If no day has every fold piece read, naming the settings folder.
    """
    folder = Path(run_dir) / "heldout" / tag
    by_day: dict[sp.Piece, list[sp.Piece]] = {}
    for p in rs.pieces(plan, "heldout", tag):
        if p.fold is not None:
            by_day.setdefault(dataclasses.replace(p, fold=None), []).append(p)
    parts, left_out = [], {}
    for day, folds in by_day.items():
        missing = [p.name for p in folds if p not in read]
        if missing:
            left_out[day.name] = {"missing_fold_pieces": missing}
            continue
        parts += [
            sp.without_labels(pd.read_parquet(folder / f"{p.name}.parquet"))
            for p in folds
        ]
    if not parts:
        raise RuntimeError(
            "no day of the heldout stage has every fold piece read (settings "
            f"folder {folder}): {left_out}"
        )
    # a fold with no held-out row has an empty table
    return pd.concat([p for p in parts if len(p)] or parts, ignore_index=True), left_out


def heldout_summary_piece(
    plan: rs.Plan, piece: sp.Piece, run_dir: Path, args
) -> list[Path]:
    """The run's held-out gains (module docstring)."""
    settings, models, tag = rs.heldout_settings(args, FAMILY)
    folder = Path(run_dir) / "heldout" / tag
    read, complete = rs.completeness(
        run_dir, plan, ("heldout",), args.allow_partial, tag
    )
    scores, left_out = heldout_days_read(run_dir, plan, read, tag)
    found = sorted(set(scores["fold_starts"]))
    if found != [FOLD_STARTS["value"]]:
        raise ValueError(
            f"the fold pieces of {folder} were made with fold starts {found}, not "
            f"{FOLD_STARTS['value']!r} (--fold-starts): run the heldout stage again "
            "with --overwrite and the same --fold-starts"
        )
    if left_out:
        kept = set(scores["animal"])
        animals = complete["columns"]["animals_read"].split(",")
        complete["columns"] |= {
            "partial": True,
            "animals_read": ",".join(a for a in animals if a in kept),
        }
    outputs = []
    for name, table in heldout_tables(
        scores, n_draws=plan.n_draws, seed=plan.seed
    ).items():
        path = folder / "summary" / f"{name}.parquet"
        rs.write_parquet(path, table.assign(**complete["columns"]), plan)
        rs.provenance(
            plan,
            piece,
            path,
            {
                "heldout": settings.record(),
                "fold_starts": FOLD_STARTS["value"],
                "models": models,
                "partial": complete["columns"]["partial"],
                "pieces_not_read": complete["pieces_not_read"],
                "days_left_out": left_out,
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


def checks_piece(plan: rs.Plan, piece: sp.Piece, run_dir: Path, args) -> list[Path]:
    """One day's and model's checks (module docstring)."""
    cohort = _cohort(run_dir, piece)
    fit = _stored_fit(run_dir, piece.animal, piece.fit_by, piece.model)
    tables = check_tables(fit, mrun.prepared_day(cohort), seed=plan.seed)
    outputs = []
    for name, table in tables.items():
        path = Path(run_dir) / "checks" / piece.name / f"{name}.parquet"
        rs.write_parquet(path, table, plan)
        rs.provenance(plan, piece, path, {"cohort": str(cohort)})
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
    plan: rs.Plan, piece: sp.Piece, run_dir: Path, args
) -> list[Path]:
    """The run's checks (module docstring)."""
    read, complete = rs.completeness(run_dir, plan, ("checks",), args.allow_partial)
    folder = Path(run_dir) / "checks"
    tables = {}
    for name in CHECK_TABLES:
        parts = [
            sp.without_labels(pd.read_parquet(folder / p.name / f"{name}.parquet"))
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
    """The stage command (``series_runner.stage_main``), with this
    script's own option ``--fold-starts`` (``cold``, the default, or
    ``parent``) taken off the command line first."""
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--fold-starts", choices=cmp.FOLD_STARTS, default="cold")
    known, rest = own.parse_known_args(sys.argv[1:] if argv is None else list(argv))
    FOLD_STARTS["value"] = known.fold_starts
    rs.stage_main(rest, FAMILY, STAGES, WORK, description=__doc__.splitlines()[0])


if __name__ == "__main__":
    main()
