"""The mPFC series' stages that read and assess a run's stored fits, which
its scripts ``read_mpfc_series.py`` and ``assess_mpfc_series.py``
(``scripts/replay_models/mpfc/``) run on the shared runner's pieces
(``series_runner``, the family ``mpfc`` of ``family``):

- ``plain`` (:func:`plain_piece`), ``read`` (:func:`read_piece`) and
  ``summarize`` (:func:`summarize_piece`; with a firing-rate setting, its own
  folder and status, :func:`rate_tag`, :func:`summary_folder`);
- ``heldout`` (:func:`heldout_piece`, :func:`heldout_full_fit_piece`) and
  ``heldout_summary`` (:func:`heldout_summary_piece`), whose folds' REML
  search starts as :data:`FOLD_STARTS` says (``assess_mpfc_series.py``'s
  ``--fold-starts``);
- ``checks`` (:func:`checks_piece`) and ``checks_summary``
  (:func:`checks_summary_piece`), with :data:`WORK`, the assessing stages'
  piece functions.

The scripts' docstrings say what each stage stores.
"""

from __future__ import annotations

import collections
import dataclasses
import math
import time
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from continuum_swr_replay.runs import series_pieces as sp

from .. import series_io as sio
from .. import series_runner as rs
from . import checks as chk
from . import comparison as cmp
from . import design as mpfc_design
from . import fit as mpfc_fit
from . import io as mio
from . import models as mpfc_models
from . import plain_responses as pr
from . import rows as mr
from . import summaries as mss
from .family import (
    NAME,
    NOT_RECORDED,
    TRUTH_PARTS,
    checks_dir,
    cohort_file,
    cohort_path,
    fit_path,
    fit_settings,
    heldout_full_fit_path,
    heldout_full_models,
    heldout_full_parent,
    prepared_day,
    truth_path,
)

FAMILY = NAME
#: The prefix of a summary's settings tag (:func:`rate_tag`).
_RATE_TAG = "min_rate_"
#: Where each fold's REML search starts (``--fold-starts``, set by
#: ``assess_mpfc_series.py``'s ``main``; ``comparison.FOLD_STARTS``).
FOLD_STARTS = {"value": "cold"}


# --- The observed responses -----------------------------------------------------------

#: The tables of one ``plain`` piece (:func:`plain_tables`).
PLAIN_TABLES: tuple[str, ...] = ("rates", "differences", "windows", "window_counts")


def plain_tables(day, *, seed: int) -> dict[str, pd.DataFrame]:
    """A day's observed responses (``plain_responses``), by table name:
    ``windows`` (one matched control window per event of every set, clear of
    every event, kernel window and dropped event; ``matched_windows`` with
    ``seed``: each event's window, or why it has none), ``window_counts``
    (per set, the events with and without a window by reason, with the day),
    ``rates`` (``peri_event_rates``: every unit's rate at each lag on the
    event side and the control side) and ``differences``
    (``plain_differences``: the event rate less the control rate and their
    log ratio, with bands from the counts)."""
    windows = pr.matched_windows(day, seed=seed)
    rates = pr.peri_event_rates(day, windows)
    animal, date = mr.day_of(day.rows)
    return {
        "rates": rates,
        "differences": pr.plain_differences(rates),
        "windows": windows.windows,
        "window_counts": pd.concat(
            [
                pd.DataFrame(
                    {"animal": [animal] * len(windows.counts), "session_date": date}
                ),
                windows.counts,
            ],
            axis=1,
        ),
    }


def plain_piece(plan: rs.Plan, piece: sp.Piece, run_dir: Path, args) -> list[Path]:
    """One day's observed responses (:func:`plain_tables`, the run's seed),
    from its stored cohort file (``plain/<piece>/<table>.parquet``)."""
    cohort = _cohort(run_dir, piece)
    day = cohort_file(cohort)["day"]
    folder = Path(run_dir) / "plain" / piece.name
    record = {
        "cohort": str(cohort),
        "seed": plan.seed,
        "n_dropped_windows": NOT_RECORDED
        if day.dropped_windows is None
        else int(len(day.dropped_windows)),
    }
    outputs = []
    for name, table in plain_tables(day, seed=plan.seed).items():
        out = folder / f"{name}.parquet"
        rs.write_parquet(out, table, plan)
        rs.provenance(plan, piece, out, record)
        outputs.append(out)
    return outputs


def read_piece(plan: rs.Plan, piece: sp.Piece, run_dir: Path, args) -> list[Path]:
    """One day's and model's readings (module docstring)."""
    path = fit_path(run_dir, piece.animal, piece.fit_by, piece.model)
    sp.require_source(
        run_dir,
        sp.Piece("fit", piece.animal, model=piece.model, fit_by=piece.fit_by),
        path,
    )
    prepared = prepared_day(_cohort(run_dir, piece))
    fit = mio.load_day_fit(path, prepared)
    folder = Path(run_dir) / "readings" / piece.name
    outputs = []
    tables = mio.reading_tables(
        fit, seed=plan.seed, peak_draws=plan.settings["peak_draws"], prepared=prepared
    )
    for name, table in tables.items():
        out = folder / f"{name}.parquet"
        rs.write_parquet(out, table, plan)
        rs.provenance(plan, piece, out, {"fit": str(path)})
        outputs.append(out)
    return outputs


def truth_of(run_dir: Path, read: Sequence[sp.Piece]) -> dict[str, pd.DataFrame]:
    """The planted truth of the days of the pieces read, by part, from each
    day's cohort piece (which must be ok and unchanged)."""
    parts: dict[str, list] = {part: [] for part in TRUTH_PARTS}
    for animal, date in sorted({(p.animal, p.fit_by) for p in read}):
        status = sp.require_source(run_dir, sp.Piece("cohort", animal, fit_by=date))
        recorded = {e["path"] for e in status["outputs"]}
        for part in TRUTH_PARTS:
            path = truth_path(run_dir, animal, date, part)
            if str(path) not in recorded:
                raise sp.SourceNotReady(f"{path} is not an output of its cohort piece")
            sp.require_source(run_dir, sp.Piece("cohort", animal, fit_by=date), path)
            parts[part].append(sp.without_labels(pd.read_parquet(path)))
    return {
        part: pd.concat(frames, ignore_index=True) for part, frames in parts.items()
    }


def truth_tables(made: dict, truth: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """A simulated run's readings joined to their truth (module docstring)."""
    out = {"truth__cells": mio.cell_truth(made, truth["readings"])}
    days = {
        n: made[n]
        for n in (
            "kernel_curves__by_day",
            "kernel_difference_curves__by_day",
            "responding_share__by_day",
        )
        if n in made
    }
    if days:
        out["truth__population"] = mio.population_truth(days, truth["population"])
    if "responding_cells" in made:
        out["truth__responses"] = mio.response_truth(
            made["responding_cells"], made.get("peak_times"), truth["cells"]
        )
    return out


def cell_counts(cells: pd.DataFrame) -> pd.DataFrame:
    """The cells by model, day and status."""
    keys = ["model", "animal", "session_date", "status"]
    return cells.groupby(keys, sort=True).size().rename("n_cells").reset_index()


def cell_rates_of(run_dir: Path, read: Sequence[sp.Piece]) -> pd.DataFrame:
    """Each unit's firing rate over its day's rows
    (``io.day_cell_rates``) for the days of the pieces read, from
    each day's cohort file (its cohort piece must be ok and unchanged)."""
    return pd.concat(
        [
            mio.day_cell_rates(cohort_file(_cohort(run_dir, p))["day"])
            for p in {sp.Piece("cohort", p.animal, fit_by=p.fit_by): p for p in read}
        ],
        ignore_index=True,
    )


def rate_tag(min_rate_hz: float) -> str:
    """The settings tag of a summary made with a firing-rate setting:
    ``min_rate_<value>hz``, the value as Python writes a float (``0.5``,
    ``1e-05``), so that the tag reads back to it (:func:`rate_of_tag`) and is
    a safe folder name (digits, ``.``, ``e``, ``+``, ``-``).

    Raises
    ------
    ValueError
        If the value is not finite or below zero.
    """
    value = float(min_rate_hz)
    if not (math.isfinite(value) and value >= 0):
        raise ValueError(f"a firing-rate setting is finite and not below 0: {value}")
    return f"{_RATE_TAG}{value!r}hz"


def rate_of_tag(tag: str) -> float | None:
    """The firing-rate setting of a summary's tag (:func:`rate_tag`); None
    for the default summary (no tag)."""
    if not tag:
        return None
    return float(tag.removeprefix(_RATE_TAG).removesuffix("hz"))


def summary_folder(run_dir: Path, tag: str = "") -> Path:
    """Where a summary goes: ``summaries/`` by default (the folder the
    reported values and Figure 7 read), ``summaries__<tag>/`` for a summary
    made with a firing-rate setting (:func:`rate_tag`), whose piece has its
    own status (``pieces/summarize__<tag>/``)."""
    return Path(run_dir) / ("summaries" if not tag else f"summaries__{tag}")


def plain_summary(
    run_dir: Path, plan: rs.Plan, args, min_rate_hz: float | None
) -> tuple[dict, dict, dict | None]:
    """The ``plain`` stage's tables over units, days and animals
    (``io.plain_summary_tables``), the errors by name, and their
    completeness (``series_runner.completeness`` of the stage); nothing when
    no ``plain`` piece is ok (the stage was not run). With a firing-rate
    setting, over the units at or above it."""
    found, _ = rs.planned_sources(run_dir, plan, ("plain",))
    if not found:
        return {}, {}, None
    read, complete = rs.completeness(run_dir, plan, ("plain",), args.allow_partial)
    tables = rs.gathered(run_dir, read)
    differences = tables["differences"]
    if min_rate_hz is not None:
        kept, _ = mio.units_at_rate(
            {"differences": differences}, cell_rates_of(run_dir, read), min_rate_hz
        )
        differences = kept["differences"]
    try:
        made = mio.plain_summary_tables(
            differences, tables["window_counts"], n_draws=plan.n_draws, seed=plan.seed
        )
    except Exception as error:  # listed with the others
        return {}, {"plain": f"{type(error).__name__}: {error}"}, complete
    return made, {}, complete


def summarize_piece(
    plan: rs.Plan, piece: sp.Piece, run_dir: Path, args, tag: str = ""
) -> list[Path]:
    """The run's summaries (module docstring), in :func:`summary_folder`, with
    the ``plain`` stage's when it ran (:func:`plain_summary`); with a
    firing-rate setting (the tag, :func:`rate_tag`), over the units at or
    above it, the units left out counted per day
    (``io.UNITS_BELOW_RATE``) and the setting and those counts in
    each table's provenance."""
    read, complete = rs.completeness(run_dir, plan, ("read",), args.allow_partial)
    min_rate_hz = rate_of_tag(tag)
    made, errors = mio.summary_tables(
        rs.gathered(run_dir, read),
        n_draws=plan.n_draws,
        seed=plan.seed,
        min_rate_hz=min_rate_hz,
        cell_rates=None if min_rate_hz is None else cell_rates_of(run_dir, read),
    )
    if "cells" in made:
        made["cell_counts"] = cell_counts(made["cells"])
    response = plan.parsed_response
    if response.simulated:
        try:
            made.update(truth_tables(made, truth_of(run_dir, read)))
        except Exception as error:  # listed with the others
            errors["truth"] = f"{type(error).__name__}: {error}"
    columns = dict(complete["columns"])
    if response.simulated:
        columns |= {"scenario": response.scenario, "seed": response.seed}
    folder = summary_folder(run_dir, tag)
    extra = None
    if min_rate_hz is not None and mio.UNITS_BELOW_RATE in made:
        below = made[mio.UNITS_BELOW_RATE]
        extra = {
            "min_rate_hz": min_rate_hz,
            "units_below_rate": {
                f"{a}__{d}": int(n)
                for a, d, n in below[
                    ["animal", "session_date", "n_units_left_out"]
                ].itertuples(index=False)
            },
        }
    plain, plain_errors, plain_complete = plain_summary(
        run_dir, plan, args, min_rate_hz
    )
    errors |= plain_errors
    outputs = []
    if plain:
        plain_columns = dict(plain_complete["columns"])
        if response.simulated:
            plain_columns |= {"scenario": response.scenario, "seed": response.seed}
        outputs = rs.write_summaries(
            plan,
            piece,
            folder,
            plain,
            None,
            {**plain_complete, "columns": plain_columns},
            extra,
        )
    return outputs + rs.write_summaries(
        plan, piece, folder, made, errors, {**complete, "columns": columns}, extra
    )


#: The tables of one checks piece: ``day_checks``' and the two reductions.
CHECK_TABLES: tuple[str, ...] = (
    *chk.DayChecks._fields,
    "check_values",
    "residual_curves",
)


def _cohort(run_dir: Path, piece: sp.Piece) -> Path:
    path = cohort_path(run_dir, piece.animal, piece.fit_by)
    sp.require_source(
        run_dir, sp.Piece("cohort", piece.animal, fit_by=piece.fit_by), path
    )
    return path


def _checked_fit(
    run_dir: Path,
    animal: str,
    date: str,
    model: str,
    prepared: mpfc_design.PreparedDay,
) -> mpfc_fit.DayFit:
    """A stored fit of the ``fit`` stage, fully checked on its day
    (``io.load_checked_day_fit``): the stages that use its design's matrix
    read it so."""
    path = fit_path(run_dir, animal, date, model)
    sp.require_source(run_dir, sp.Piece("fit", animal, model=model, fit_by=date), path)
    return mio.load_checked_day_fit(path, prepared)


# --- The held-out comparison ------------------------------------------------------------


def _full_fit(
    plan: rs.Plan, run_dir: Path, piece: sp.Piece, model: str, tag: str
) -> mpfc_fit.DayFit:
    """A compared model's full-day fit of a piece's day, fully checked on
    the day (``io.load_checked_day_fit``): the run's stored fit where the
    plan fits the model (its fit piece), else the fit of its full-fit piece
    of the stage; either must be ok and unchanged."""
    prepared = prepared_day(_cohort(run_dir, piece))
    if model in plan.models:
        return _checked_fit(run_dir, piece.animal, piece.fit_by, model, prepared)
    source = sp.Piece("heldout", piece.animal, model=model, fit_by=piece.fit_by)
    path = heldout_full_fit_path(run_dir, tag, source)
    sp.require_source(run_dir, source, path, tag=tag)
    fit = mio.load_checked_day_fit(path, prepared)
    if fit.model.name != model:
        raise ValueError(f"{path} is not a stored day fit of {model}")
    return fit


def heldout_full_fit_piece(
    plan: rs.Plan, piece: sp.Piece, run_dir: Path, args
) -> list[Path]:
    """A full-fit piece of the ``heldout`` stage: a compared model's full-day
    fit that the plan does not hold (module docstring)."""
    settings, models, tag = rs.heldout_settings(args, FAMILY)
    cohort = _cohort(run_dir, piece)
    parent_name = heldout_full_parent(plan, piece.model, tag)
    parent = (
        None
        if parent_name is None
        else _full_fit(plan, run_dir, piece, parent_name, tag)
    )
    prepared = prepared_day(cohort)
    sio.require_current_rules(prepared, cohort, plan.settings)
    clock = time.perf_counter()
    fit = mpfc_fit.fit_day(
        mpfc_models.model_of(piece.model),
        prepared,
        parent=parent,
        **fit_settings(plan),
    )
    seconds = time.perf_counter() - clock
    path = heldout_full_fit_path(run_dir, tag, piece)
    # the model is read back by its name (models.model_of)
    mio.save_day_fit(fit, path, prepared)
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
    stored = cohort_file(cohort)
    # a run is held out only under its own rules (the shared stage's rule)
    sio.require_current_rules(prepared_day(cohort), cohort, plan.settings)
    day = stored["day"]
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
        # the cohort's stored settings, as its fits were made with
        settings=stored["settings"],
        heldout=settings,
        full_fits=full_fits,
        fit_settings=fit_settings(plan),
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
            "fitted_here": heldout_full_models(plan, tag),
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


def check_tables(
    fit: mpfc_fit.DayFit, prepared: mpfc_design.PreparedDay, *, seed: int
) -> dict:
    """Every table of one checks piece (:data:`CHECK_TABLES`), of a fit read
    with its design's matrix (``io.load_checked_day_fit``)."""
    checks = chk.day_checks(fit, prepared, seed=seed)
    return {
        **checks._asdict(),
        "check_values": chk.check_values(checks),
        "residual_curves": chk.residual_curves(checks),
    }


def checks_piece(plan: rs.Plan, piece: sp.Piece, run_dir: Path, args) -> list[Path]:
    """One day's and model's checks (module docstring)."""
    cohort = _cohort(run_dir, piece)
    prepared = prepared_day(cohort)
    fit = _checked_fit(run_dir, piece.animal, piece.fit_by, piece.model, prepared)
    tables = check_tables(fit, prepared, seed=plan.seed)
    outputs = []
    for name, table in tables.items():
        folder = checks_dir(run_dir, piece.animal, piece.fit_by, piece.model)
        path = folder / f"{name}.parquet"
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
            sp.without_labels(
                pd.read_parquet(
                    checks_dir(run_dir, p.animal, p.fit_by, p.model) / f"{name}.parquet"
                )
            )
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
