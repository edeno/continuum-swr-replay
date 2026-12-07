"""What the mPFC series' runner stores and reads: the cells a run fits, the
stored day fits, the reading tables of one fit, the summaries of a run, and the
readings joined to their planted truth, and the held-out summary of a
cross-validation run.

The runner's scripts (``scripts/replay_models/mpfc/``) call these; nothing
here reads a file it was not given, or a database.

**The cells of a run** (:func:`choose_cells`, :func:`given_cells`). A run fits
every cell of a day unless the plan names fewer: ``n`` cells spread over the
cells' firing rates (each cell's spikes on the day's rows per second of rows,
from the day's real counts, so that every response of one day and seed fits
the same cells), chosen by ordering the cells by that rate (ties by id),
cutting the order into ``n`` runs of near-equal length and drawing one cell of
each run with the plan's seed and the day; or the ids the plan gives. A drawn
response's counts of a cell do not depend on which other cells are drawn
(``simulation``: the streams are the cell's), so a run of fewer
cells draws each of its cells as a run of the whole day does.

**A stored fit** (:func:`stored_fit`, :func:`save_day_fit`,
:func:`load_day_fit`) is the ``fit.DayFit`` whole but the shared design
matrix (the day's rows times the shared columns), which no reading reads: the
coefficients and covariance of each cell, the statuses, the penalties with
``at_boundary`` and ``in_null_space``, the cells not fitted and why, the
silent epochs, the design's column names by term, its penalty blocks and the
terms left out. The records (``DayFit.records``) go beside it as JSON lines
without the covariance (``vcov`` empty), which is in the fit's file.
"""

from __future__ import annotations

import dataclasses
import json
import pickle
import re
import zlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.record import PenaltySet
from continuum_swr_replay.runs import stored_objects
from continuum_swr_replay.runs.io import json_ready
from continuum_swr_replay.tables.io import write_atomically

from . import fit as mpfc_fit
from . import models as mpfc_models
from . import readings as mpfc_readings
from . import rows as mr
from . import summaries as mss

__all__ = [
    "CURVE_TABLES",
    "CellChoice",
    "FIT_FORMAT",
    "HELDOUT_BASE",
    "HELDOUT_TABLES",
    "KERNEL_TABLES",
    "READING_OF",
    "UNITS_BELOW_RATE",
    "cell_rates_hz",
    "cell_table",
    "cell_truth",
    "choose_cells",
    "day_cell_rates",
    "design_table",
    "given_cells",
    "heldout_comparison",
    "heldout_summary",
    "load_day_fit",
    "penalty_table",
    "plain_summary_tables",
    "population_truth",
    "reading_tables",
    "responding_cells_of",
    "response_truth",
    "save_day_fit",
    "stored_fit",
    "subset_cells",
    "summary_tables",
    "units_at_rate",
]

#: The format of a stored day fit (:func:`save_day_fit`): each cell's own log
#: penalties (``DayFit.rho`` of shape ``(n_cells, n_blocks)``), its search and
#: the terms out of its fit (``DayFit.cell_terms_left_out``); a curve whose
#: penalty has a null space (a clock curve, the own history) with its
#: coefficients in the eigenbasis of its penalty and two blocks, its
#: penalized directions and its null space with the weak prior
#: (``DayDesign.rotations``).
FIT_FORMAT = "mpfc_day_fit_4"

#: The per-cell curve tables of a fit (:func:`reading_tables`).
CURVE_TABLES: tuple[str, ...] = (
    "kernel_curves",
    "kernel_difference_curves",
    "own_history_curves",
    "clock_curves",
)

#: Each per-cell reading table and its ``reading`` in the truth
#: (``simulation.truth_table``).
READING_OF: dict[str, str] = {
    "kernel_curves": "kernel",
    "kernel_difference_curves": "kernel_difference",
    "own_history_curves": "own_history",
    "clock_curves": "clock",
    "simple_values": "simple",
}

#: The kernel tables whose cells' responses are called (:func:`responding_cells_of`).
KERNEL_TABLES: tuple[str, ...] = ("kernel_curves", "kernel_difference_curves")


def responding_cells_of(
    tables: Mapping[str, pd.DataFrame], names: Sequence[str] = KERNEL_TABLES
) -> pd.DataFrame:
    """``summaries.responding_cells`` of each table ``names`` of ``tables``, in
    one table (the summary's ``responding_cells``, :func:`summary_tables`;
    Figure 7's response calls)."""
    return pd.concat(
        [mss.responding_cells(tables[n]) for n in names], ignore_index=True
    )


# --- The cells of a run ------------------------------------------------------------


@dataclass(frozen=True)
class CellChoice:
    """The cells a run fits on one day.

    Attributes
    ----------
    cell_ids : np.ndarray of int
        ``rows.CELL``, ascending.
    record : dict
        How they were chosen (JSON-ready): ``rule``, the day's cells, and for a
        choice spread over the rates its seed, each run's rates and the chosen
        cells' rates.
    """

    cell_ids: np.ndarray
    record: dict


def cell_rates_hz(day: mr.DayRows) -> np.ndarray:
    """Each cell's spikes on the day's rows per second of rows, shape
    ``(n_cells,)``, in the order of ``day.cells``."""
    seconds = float((day.rows["bin_end_s"] - day.rows["bin_start_s"]).sum())
    return np.asarray(day.counts).sum(axis=0, dtype=np.int64) / seconds


def day_cell_rates(day: mr.DayRows) -> pd.DataFrame:
    """Each cell's firing rate over the day's rows (:func:`cell_rates_hz`):
    ``animal``, ``session_date``, ``cell_id``, ``rate_hz``, in the order of
    ``day.cells``."""
    animal, date = mr.day_of(day.rows)
    return pd.DataFrame(
        {
            "animal": animal,
            "session_date": date,
            mr.CELL: day.cells[mr.CELL].to_numpy(dtype=np.int64),
            "rate_hz": cell_rates_hz(day),
        }
    )


def choose_cells(day: mr.DayRows, n: int, *, seed: int) -> CellChoice:
    """``n`` cells of a day spread over their firing rates.

    The cells are ordered by :func:`cell_rates_hz` (ties by id), the order is
    cut into ``n`` runs of near-equal length (``numpy.array_split``), and one
    cell of each run is drawn by ``numpy.random.default_rng((seed, day))``,
    ``day`` a CRC-32 of ``animal/session_date``; every cell when ``n`` is not
    below the day's cells.

    Parameters
    ----------
    day : rows.DayRows
        With the real counts.
    n : int
        At least 1.
    seed : int

    Returns
    -------
    CellChoice

    Raises
    ------
    ValueError
        If ``n`` is below 1.
    """
    if n < 1:
        raise ValueError(f"the cells per day must be at least 1: {n}")
    key = mr.day_of(day.rows)
    ids = day.cells[mr.CELL].to_numpy(dtype=np.int64)
    rates = cell_rates_hz(day)
    order = np.lexsort((ids, rates))
    runs = np.array_split(order, min(n, ids.size))
    rng = np.random.default_rng([int(seed), zlib.crc32("/".join(key).encode())])
    chosen = np.sort([ids[rng.choice(run)] for run in runs])
    record = {
        "rule": (
            "every cell"
            if n >= ids.size
            else "one cell drawn from each of n runs of near-equal length of the "
            "cells ordered by their rate on the rows"
        ),
        "n_per_day": int(n),
        "seed": int(seed),
        "n_cells_day": int(ids.size),
        "cell_ids": chosen.tolist(),
        "rates_hz": {int(c): float(r) for c, r in zip(ids, rates, strict=True)},
        "runs_hz": [[float(rates[r].min()), float(rates[r].max())] for r in runs],
    }
    return CellChoice(chosen, json_ready(record))


def given_cells(day: mr.DayRows, cell_ids: Iterable[int]) -> CellChoice:
    """The cells a plan names for a day.

    Raises
    ------
    ValueError
        If an id is not a cell of the day.
    """
    ids = day.cells[mr.CELL].to_numpy(dtype=np.int64)
    wanted = np.unique(np.asarray(list(cell_ids), dtype=np.int64))
    unknown = sorted(set(wanted.tolist()) - set(ids.tolist()))
    if unknown:
        raise ValueError(f"cells not of {'/'.join(mr.day_of(day.rows))}: {unknown}")
    record = {
        "rule": "the cells the plan names",
        "n_cells_day": int(ids.size),
        "cell_ids": wanted.tolist(),
        "rates_hz": {
            int(c): float(r)
            for c, r in zip(ids, cell_rates_hz(day), strict=True)
            if c in set(wanted.tolist())
        },
    }
    return CellChoice(wanted, json_ready(record))


def subset_cells(day: mr.DayRows, cell_ids: Sequence[int]) -> mr.DayRows:
    """The day with only the given cells (their rows of ``cells`` and columns
    of ``counts`` and ``lead_in_counts``, in the day's order); rows, lead-in
    bins and events unchanged."""
    ids = day.cells[mr.CELL].to_numpy(dtype=np.int64)
    keep = np.flatnonzero(np.isin(ids, np.asarray(cell_ids, dtype=np.int64)))
    return dataclasses.replace(
        day,
        cells=day.cells.iloc[keep].reset_index(drop=True),
        counts=np.asarray(day.counts)[:, keep],
        lead_in_counts=np.asarray(day.lead_in_counts)[:, keep],
    )


# --- A stored fit ------------------------------------------------------------------


def stored_fit(fit: mpfc_fit.DayFit) -> mpfc_fit.DayFit:
    """The fit without its shared design matrix (``design.X`` with no row; the
    readings never read it)."""
    design = dataclasses.replace(
        fit.design, X=np.empty((0, fit.design.n_shared), dtype=fit.design.X.dtype)
    )
    return dataclasses.replace(fit, design=design)


def save_day_fit(fit: mpfc_fit.DayFit, path: Path) -> Path:
    """Store a day fit (:func:`stored_fit`) with a header, and its records as
    JSON lines beside it without the covariance; returns the records' file,
    ``<path stem>.records.jsonl``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {
        "format": FIT_FORMAT,
        "model": fit.model.name,
        "model_terms": list(fit.model.terms),
        "day": list(fit.day),
    }
    body = pickle.dumps(header, protocol=pickle.HIGHEST_PROTOCOL) + pickle.dumps(
        stored_fit(fit), protocol=pickle.HIGHEST_PROTOCOL
    )
    write_atomically(path, lambda temporary: Path(temporary).write_bytes(body))
    records = path.with_name(f"{path.stem}.records.jsonl")
    lines = "".join(
        json.dumps(
            json_ready({**dataclasses.asdict(record), "vcov": []}), allow_nan=False
        )
        + "\n"
        for record in fit.records()
    )
    write_atomically(records, lambda temporary: Path(temporary).write_text(lines))
    return records


def load_day_fit(path: Path) -> mpfc_fit.DayFit:
    """A fit stored by :func:`save_day_fit`.

    Raises
    ------
    ValueError
        If the file is not a stored fit of :data:`FIT_FORMAT`, or its model's
        terms are not the model's in the code now.
    """
    with open(path, "rb") as handle:
        header = stored_objects.load(handle)
        if not (isinstance(header, dict) and header.get("format") == FIT_FORMAT):
            raise ValueError(f"{path} is not a stored day fit of format {FIT_FORMAT}")
        now = list(mpfc_models.model_of(header["model"]).terms)
        if header["model_terms"] != now:
            raise ValueError(
                f"{path}: the terms of {header['model']} differ from the table now; "
                "read it with the code of its commit (its provenance), or fit it again"
            )
        fit = stored_objects.load(handle)
    if not isinstance(fit, mpfc_fit.DayFit):
        raise ValueError(f"{path} is not a stored day fit")
    return fit


# --- The reading tables of one fit ----------------------------------------------------


def cell_table(fit: mpfc_fit.DayFit) -> pd.DataFrame:
    """One row per cell of a fit: its status and reason, spikes, the fit's
    rows and visits, the Newton search, whether it was in the penalties'
    choice (and the grid), its silent epochs and edf (JSON), and its
    penalties' search (``DaySearch``: the choice, the search and its finish,
    where it started, and for the cell whether it converged and why not, its
    steps and evaluations, its interleaved stop and iterations)."""
    in_choice = set(fit.in_choice.tolist())
    grid = set(fit.grid_cells.tolist())
    rows = []
    for b, cell in enumerate(fit.cell_ids.tolist()):
        searched = fit.search.record(b)
        rows.append(
            {
                **mpfc_readings.fit_key(fit),
                mr.CELL: int(cell),
                "status": fit.status[b],
                "why_no_value": fit.why_no_value(b),
                "n_spikes": int(fit.n_spikes[b]),
                "n_rows": int(fit.n_rows),
                "n_visits": int(fit.n_visits),
                "n_iter": int(fit.n_iter[b]),
                "newton_decrement": float(fit.newton_decrement[b]),
                "in_choice": b in in_choice,
                "in_grid": b in grid,
                "silent_epochs": json.dumps(fit.silent_epochs.get(int(cell), {})),
                "edf": json.dumps(
                    json_ready({k: float(v[b]) for k, v in fit.edf.items()})
                ),
                **{f"search_{k}": v for k, v in searched.items()},
            }
        )
    return pd.DataFrame(rows)


def penalty_table(fit: mpfc_fit.DayFit) -> pd.DataFrame:
    """One row per cell and penalty block of a fit: the block's term, how it
    was set, the cell's log penalty, ``at_boundary`` and ``in_null_space``
    (False for a block not chosen by REML), the cell's edf of the block's
    term (a curve with a null space has two rows, its penalized directions
    chosen by REML and its null space with the weak prior, ``"fixed"``, each
    with the term's edf over both), the choice (``per_response`` or ``pooled``) and where the search
    started; ``why_no_value`` for a cell not fitted (its log penalty NaN) or a
    block whose term is out of the cell's fit (``DayFit.cell_terms_left_out``)."""
    d = fit.design
    rows = []
    for b, cell in enumerate(fit.cell_ids.tolist()):
        for j, name in enumerate(d.block_names):
            reml = fit.penalty_set[j] == PenaltySet.REML
            rows.append(
                {
                    **mpfc_readings.fit_key(fit),
                    mr.CELL: int(cell),
                    "block": name,
                    "term": d.block_terms[j],
                    "penalty_set": fit.penalty_set[j],
                    "log_penalty": float(fit.rho[b, j]),
                    "at_boundary": bool(fit.at_boundary[b, j]),
                    "in_null_space": bool(fit.in_null_space[b, j]),
                    "edf": float(fit.edf[d.block_terms[j]][b]),
                    "choice": fit.search.choice if reml else "",
                    "search": fit.search.start if reml else "",
                    "why_no_value": fit.why_no_value(b)
                    or fit.why_term_no_value(b, (d.block_terms[j],)),
                }
            )
    return pd.DataFrame(rows)


def design_table(fit: mpfc_fit.DayFit) -> pd.DataFrame:
    """One row per term of the model: its columns' names (JSON) and their
    count (none for a term whose every piece is left out of the day's
    design), ``left_out`` (the term's reason when a piece of it is left out
    of the day's design, empty otherwise), and, the same on each row, the
    terms left out (``terms_left_out``, JSON, by term key: the vocabulary of
    the records and the held-out scores) and the pieces left out
    (``pieces_left_out``, JSON, by design name).

    The rule (the rate and content series'): a term with a piece left out
    (one well's column, a kernel) is left out as a term, the fit having only
    a part of it, though the columns of its other pieces are in the design
    (``in_design``)."""
    d = fit.design
    left = json.dumps(json_ready(dict(d.terms_left_out)))
    pieces = json.dumps(json_ready(dict(d.left_out)))
    rows = []
    for key in fit.model.terms:
        columns = d.term_columns.get(key)
        names = [d.coef_names[j] for j in columns] if columns is not None else []
        rows.append(
            {
                **mpfc_readings.fit_key(fit),
                "term": key,
                "in_design": columns is not None,
                "n_columns": len(names),
                "columns": json.dumps(names),
                "left_out": d.terms_left_out.get(key, ""),
                "terms_left_out": left,
                "pieces_left_out": pieces,
            }
        )
    return pd.DataFrame(rows)


def reading_tables(
    fit: mpfc_fit.DayFit, *, seed: int, peak_draws: int = mss.PEAK_DRAWS
) -> dict[str, pd.DataFrame]:
    """Every reading of one fit, by table name: ``cells``
    (:func:`cell_table`), ``penalties`` (:func:`penalty_table`), ``design``
    (:func:`design_table`), and those the model has of
    ``readings.kernel_curves``, ``kernel_difference_curves`` (SWR less No
    SWR, for a model with both), ``own_history_curves``, ``clock_curves``,
    ``simple_values`` and ``summaries.peak_times``; each with
    ``why_no_value``.

    Parameters
    ----------
    fit : DayFit
    seed : int
        The bands' and the peaks' draws.
    peak_draws : int
        The draws behind each peak's interval.
    """
    out = {
        "cells": cell_table(fit),
        "penalties": penalty_table(fit),
        "design": design_table(fit),
    }
    terms = set(fit.model.terms)
    pieces = [p for key in terms for p in mpfc_models.TERMS[key].build(fit.settings)]
    if any(isinstance(p, mpfc_models.KernelTerm) for p in pieces):
        out["kernel_curves"] = mpfc_readings.kernel_curves(fit, seed=seed)
        out["peak_times"] = mss.peak_times(fit, n_draws=peak_draws, seed=seed)
    if {mpfc_models.kernel_key("E_swr"), mpfc_models.kernel_key("E_noswr")} <= terms:
        out["kernel_difference_curves"] = mpfc_readings.kernel_difference_curves(
            fit, seed=seed
        )
    if mpfc_models.OWN_KEY in terms:
        out["own_history_curves"] = mpfc_readings.own_history_curves(fit, seed=seed)
    clocks = mpfc_readings.clock_curves(fit, seed=seed)
    if len(clocks):
        out["clock_curves"] = clocks
    values = mpfc_readings.simple_values(fit)
    if len(values):
        out["simple_values"] = values
    return out


# --- The summaries of a run -------------------------------------------------------------


def _safe(text: str) -> str:
    """The text with every character but an ASCII letter, digit, ``.``,
    ``_`` and ``-`` replaced by ``_`` (the run scripts' file-name rule)."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", text)


#: The table of a summary made with a firing-rate setting
#: (:func:`summary_tables`' ``min_rate_hz``): per day, the units left out.
UNITS_BELOW_RATE = "units_below_rate"


def units_at_rate(
    tables: Mapping[str, pd.DataFrame], cell_rates: pd.DataFrame, min_rate_hz: float
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """The reading tables over the units whose rate over the day's rows is at
    or above ``min_rate_hz``, and per day the units left out.

    Parameters
    ----------
    tables : mapping of str to pd.DataFrame
        The reading tables; a table without ``cell_id`` (the design) is kept
        whole.
    cell_rates : pd.DataFrame
        :func:`day_cell_rates` of the days read.
    min_rate_hz : float

    Returns
    -------
    kept : dict of str to pd.DataFrame
    below : pd.DataFrame
        One row per day of the tables: ``animal``, ``session_date``,
        ``min_rate_hz``, ``n_units`` (the day's units read), ``n_units_kept``,
        ``n_units_left_out`` and ``left_out_cell_ids`` (JSON).

    Raises
    ------
    ValueError
        If a unit read has no rate.
    """
    keys = ["animal", "session_date", mr.CELL]
    text = dict.fromkeys(keys[:2], str)
    rates = cell_rates.astype(text).set_index(keys)["rate_hz"]
    read = pd.concat(
        [t[keys].astype(text) for t in tables.values() if mr.CELL in t],
        ignore_index=True,
    ).drop_duplicates()
    index = pd.MultiIndex.from_frame(read)
    missing = ~index.isin(rates.index)
    if missing.any():
        raise ValueError(
            f"no rate for {int(missing.sum())} units read, among them "
            f"{list(index[missing][:3])}"
        )
    keep = set(index[(rates.reindex(index) >= min_rate_hz).to_numpy()])
    kept = {}
    for name, table in tables.items():
        if mr.CELL not in table:
            kept[name] = table
            continue
        own = pd.MultiIndex.from_frame(table[keys].astype(text))
        kept[name] = table[own.isin(keep)].reset_index(drop=True)
    rows = []
    for (animal, date), units in read.groupby(["animal", "session_date"], sort=True):
        ids = sorted(units[mr.CELL].astype(int).tolist())
        left = [c for c in ids if (animal, date, c) not in keep]
        rows.append(
            {
                "animal": animal,
                "session_date": date,
                "min_rate_hz": float(min_rate_hz),
                "n_units": len(ids),
                "n_units_kept": len(ids) - len(left),
                "n_units_left_out": len(left),
                "left_out_cell_ids": json.dumps(left),
            }
        )
    return kept, pd.DataFrame(rows)


def summary_tables(
    tables: Mapping[str, pd.DataFrame],
    *,
    n_draws: int,
    seed: int,
    min_rate_hz: float | None = None,
    cell_rates: pd.DataFrame | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """The readings of a run over cells, days and animals, and the errors by
    name (a summary that fails is listed; the others are made).

    With ``min_rate_hz`` (default None: every unit), every table, the
    per-unit tables as well as their reductions, is over the units whose
    firing rate over the day's rows (``cell_rates``) is at or above it
    (:func:`units_at_rate`), and :data:`UNITS_BELOW_RATE` counts per day the
    units left out.

    From the reading tables of every fit read (:func:`reading_tables`,
    concatenated by name):

    - every table as it is;
    - for each curve table of :data:`CURVE_TABLES`: ``<name>__by_day``, the
      mean over the day's cells and the SD over them with its noise floor
      (``cell_curves_by_day``, ``cell_sd_by_day``), ``<name>__over_animals``
      (``curves_over_animals``) and ``<name>__spread_over_days``
      (``spread_of_days``);
    - ``responding_cells`` of the kernel curves and the kernel differences,
      ``responding_share__by_day``, ``__over_animals`` and
      ``__spread_over_days``;
    - ``peak_times__by_day`` (``peak_times_by_day`` with the kernels'
      responding cells), ``__over_animals`` and ``__spread_over_days``;
    - ``simple_values__by_day`` (``cell_values_by_day``), ``__over_animals``
      and ``__spread_over_days``;
    - ``penalty_states__by_day`` (``penalty_states_by_day``: per REML block,
      the share and count of cells at the flat state and the quartiles of
      the cells' log penalties), ``__over_animals`` and
      ``__spread_over_days``;
    - for each model of ``models.MODELS`` with a variant among the
      tables' models, each ``__by_day`` and ``__over_animals`` table beside
      its variants (``beside_variants``):
      ``beside_variants/<table>__<model>``.

    Parameters
    ----------
    tables : mapping of str to pd.DataFrame
    n_draws, seed : int
        The bootstrap over the animals.
    min_rate_hz : float, optional
        The firing rate (Hz) a unit needs to be summarized; None for every
        unit.
    cell_rates : pd.DataFrame, optional
        :func:`day_cell_rates` of the days read; needed with ``min_rate_hz``.

    Returns
    -------
    made : dict of str to pd.DataFrame
    errors : dict of str to str

    Raises
    ------
    ValueError
        With ``min_rate_hz`` and no ``cell_rates``, or a unit read without a
        rate.
    """
    below = None
    if min_rate_hz is not None:
        if cell_rates is None:
            raise ValueError(
                "a firing-rate setting needs the cells' rates (cell_rates)"
            )
        tables, below = units_at_rate(tables, cell_rates, min_rate_hz)
    out: dict[str, pd.DataFrame] = dict(tables)
    errors: dict[str, str] = {}
    draws = {"n_draws": n_draws, "seed": seed}

    def attempt(name: str, make: Callable[[], pd.DataFrame]) -> None:
        try:
            out[name] = make()
        except Exception as error:  # listed; the other summaries are made
            errors[name] = f"{type(error).__name__}: {error}"

    def reduce(name: str, by_day: Callable[[], pd.DataFrame], over) -> None:
        attempt(f"{name}__by_day", by_day)
        if f"{name}__by_day" in out:
            day = out[f"{name}__by_day"]
            attempt(f"{name}__over_animals", lambda: over(day, **draws))
            attempt(f"{name}__spread_over_days", lambda: mss.spread_of_days(day))

    def present(name: str) -> bool:
        return name in tables and len(tables[name]) > 0

    for name in CURVE_TABLES:
        if present(name):
            curves = tables[name]
            reduce(
                name,
                lambda c=curves: pd.concat(
                    [mss.cell_curves_by_day(c), mss.cell_sd_by_day(c)],
                    ignore_index=True,
                ),
                mss.curves_over_animals,
            )
    kernels = [n for n in KERNEL_TABLES if present(n)]
    if kernels:
        attempt("responding_cells", lambda: responding_cells_of(tables, kernels))
    if "responding_cells" in out:
        responding = out["responding_cells"]
        reduce(
            "responding_share",
            lambda: mss.responding_share_by_day(responding),
            mss.values_over_animals,
        )
    if present("peak_times") and present("kernel_curves"):
        reduce(
            "peak_times",
            lambda: mss.peak_times_by_day(
                tables["peak_times"], mss.responding_cells(tables["kernel_curves"])
            ),
            mss.values_over_animals,
        )
    if present("penalties"):
        reduce(
            "penalty_states",
            lambda: mss.penalty_states_by_day(tables["penalties"]),
            mss.values_over_animals,
        )
    if present("simple_values"):
        reduce(
            "simple_values",
            lambda: mss.cell_values_by_day(tables["simple_values"]),
            mss.values_over_animals,
        )
    models = set().union(*(set(t["model"]) for t in tables.values() if "model" in t))
    for model in mpfc_models.MODELS:
        if model not in models or not any(
            v in models for v in mpfc_models.VARIANTS if v.startswith(f"{model} on ")
        ):
            continue
        for name in [n for n in out if n.endswith(("__by_day", "__over_animals"))]:
            table = out[name]
            if "model" not in table or not set(table["model"]) & {model}:
                continue
            if not any(m.startswith(f"{model} on ") for m in set(table["model"])):
                continue
            attempt(
                f"beside_variants/{name}__{_safe(model)}",
                lambda t=table, m=model: mss.beside_variants(t, m),
            )
    if below is not None:
        out[UNITS_BELOW_RATE] = below
    return out, errors


def plain_summary_tables(
    differences: pd.DataFrame,
    window_counts: pd.DataFrame,
    *,
    n_draws: int,
    seed: int,
) -> dict[str, pd.DataFrame]:
    """The observed responses of a run (the ``plain`` stage's tables) over
    units, days and animals.

    The per-unit curves are ``plain_responses.plain_curves`` of the
    differences, the difference in Hz and the log ratio, each term one set,
    reward state and events choice; they are reduced as the fitted curves are
    (:func:`summary_tables`): ``plain_curves__by_day`` (the mean and the SD
    over the day's units, ``cell_curves_by_day``, ``cell_sd_by_day``),
    ``plain_curves__over_animals`` (``curves_over_animals``) and
    ``plain_curves__spread_over_days`` (``spread_of_days``); with
    ``plain_window_counts``, the days' matched-window counts as they are.

    Parameters
    ----------
    differences : pd.DataFrame
        ``plain_responses.plain_differences`` of the days.
    window_counts : pd.DataFrame
        ``plain_responses.MatchedWindows.counts`` of the days, with the day.
    n_draws, seed : int
        The bootstrap over the animals.
    """
    from . import plain_responses as pr

    curves = pd.concat(
        [pr.plain_curves(differences, v) for v in ("difference_hz", "log_ratio")],
        ignore_index=True,
    )
    by_day = pd.concat(
        [mss.cell_curves_by_day(curves), mss.cell_sd_by_day(curves)],
        ignore_index=True,
    )
    return {
        "plain_window_counts": window_counts,
        "plain_curves__by_day": by_day,
        "plain_curves__over_animals": mss.curves_over_animals(
            by_day, n_draws=n_draws, seed=seed
        ),
        "plain_curves__spread_over_days": mss.spread_of_days(by_day),
    }


# --- The readings joined to their truth ------------------------------------------------

#: The columns of a per-cell reading kept beside its truth.
_ESTIMATE_COLUMNS = (
    "estimate",
    "se",
    "low",
    "high",
    "pointwise_low",
    "pointwise_high",
    "why_no_value",
)
_TRUTH_KEYS = ["animal", "session_date", "model", mr.CELL, "reading", "term", "_point"]


def _point_key(points: pd.Series) -> pd.Series:
    """A point as a join key: rounded to 1e-9, NaN as ``"none"``."""
    values = points.to_numpy(dtype=float)
    return pd.Series(
        np.where(np.isfinite(values), np.round(values, 9).astype(str), "none"),
        index=points.index,
    )


def _strict(merged: pd.DataFrame, what: str) -> pd.DataFrame:
    missing = merged["_merge"] == "left_only"
    if missing.any():
        first = merged.loc[missing].iloc[0]
        raise ValueError(
            f"{int(missing.sum())} {what} have no row in the truth (the first: "
            f"model {first['model']}, term {first['term']})"
        )
    return merged.drop(columns="_merge")


def cell_truth(tables: Mapping[str, pd.DataFrame], truth: pd.DataFrame) -> pd.DataFrame:
    """Every per-cell reading beside its planted truth.

    Parameters
    ----------
    tables : mapping of str to pd.DataFrame
        The per-cell reading tables (:data:`READING_OF`), of any days and
        models.
    truth : pd.DataFrame
        ``simulation.truth_table(...).readings`` of the same days
        and models.

    Returns
    -------
    pd.DataFrame
        One row per cell, model, reading, term and point: the day, ``cell_id``,
        ``model``, ``reading``, ``term``, ``point`` (the lag, the clock's point,
        or NaN for a simple value), the reading's estimate, standard error,
        bands and ``why_no_value``, and the truth's ``truth``,
        ``why_no_truth``, ``specified``, ``missing_terms``, ``scenario``,
        ``seed`` and ``truth_of``.

    Raises
    ------
    ValueError
        If a reading has no row in the truth, or one has two.
    """
    parts = []
    for name, reading in READING_OF.items():
        table = tables.get(name)
        if table is None or not len(table):
            continue
        if reading == "simple":
            frame = table.assign(term=table["estimand_id"], point=np.nan)
        else:
            point = "lag_s" if "lag_s" in table else "point"
            frame = table.assign(point=table[point])
        frame = frame.assign(reading=reading)
        kept = [c for c in _ESTIMATE_COLUMNS if c in frame]
        parts.append(
            frame[
                ["animal", "session_date", mr.CELL, "model", "reading", "term", "point"]
                + kept
            ]
        )
    if not parts:
        return pd.DataFrame()
    readings = pd.concat(parts, ignore_index=True)
    readings["session_date"] = readings["session_date"].astype(str)
    readings["_point"] = _point_key(readings["point"])
    truth = truth.assign(
        session_date=truth["session_date"].astype(str),
        _point=_point_key(truth["point"]),
    ).drop(columns=["point"])
    merged = readings.merge(
        truth, on=_TRUTH_KEYS, how="left", validate="many_to_one", indicator=True
    )
    return _strict(merged, "per-cell readings").drop(columns="_point")


#: A day reading and the statistic of the truth's population table it reads.
_STATISTIC_OF = {"cell_mean": "mean", "cell_sd": "sd"}


def population_truth(
    by_day: Mapping[str, pd.DataFrame], population: pd.DataFrame
) -> pd.DataFrame:
    """The day readings of the kernels beside the truth over the day's cells.

    Parameters
    ----------
    by_day : mapping of str to pd.DataFrame
        ``kernel_curves__by_day`` and ``kernel_difference_curves__by_day``
        (their ``cell_mean`` and ``cell_sd`` rows) and
        ``responding_share__by_day`` (its ``share_responding`` rows), of
        :func:`summary_tables`.
    population : pd.DataFrame
        ``simulation.truth_table(...).population`` of the same
        days and models.

    Returns
    -------
    pd.DataFrame
        One row per day, model, term, statistic (``mean``, ``sd``,
        ``share_responding``) and point (the lag; NaN for the share): the
        day's estimate with its cell counts and ``why_no_value``, and the
        truth (``truth``, the truth's ``n_cells``, ``reading``, ``scenario``,
        ``seed``). The truth is over the day's fitted cells, the estimate over
        those with a value.

    Raises
    ------
    ValueError
        If a day reading has no row in the truth.
    """
    parts = []
    for name in ("kernel_curves__by_day", "kernel_difference_curves__by_day"):
        table = by_day.get(name)
        if table is None or not len(table):
            continue
        table = table[table["reading"].isin(_STATISTIC_OF)]
        parts.append(
            table.assign(
                statistic=table["reading"].map(_STATISTIC_OF), point=table["lag_s"]
            ).drop(columns=["reading", "lag_s"])
        )
    share = by_day.get("responding_share__by_day")
    if share is not None and len(share):
        share = share[share["estimand_id"] == "share_responding"]
        parts.append(share.assign(statistic="share_responding", point=np.nan))
    if not parts:
        return pd.DataFrame()
    days = pd.concat(parts, ignore_index=True)
    keep = [
        "animal",
        "session_date",
        "model",
        "term",
        "statistic",
        "point",
        "estimate",
        "n_cells",
        "n_cells_without_value",
        "why_no_value",
    ]
    days = days[[c for c in keep if c in days]].rename(
        columns={"n_cells": "n_cells_with_value"}
    )
    days["session_date"] = days["session_date"].astype(str)
    days["_point"] = _point_key(days["point"])
    truth = population.assign(
        session_date=population["session_date"].astype(str),
        _point=_point_key(population["point"]),
    ).drop(columns=["point"])
    merged = days.merge(
        truth,
        on=["animal", "session_date", "model", "term", "statistic", "_point"],
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    return _strict(merged, "day readings").drop(columns="_point")


def response_truth(
    responding: pd.DataFrame, peaks: pd.DataFrame | None, cells: pd.DataFrame
) -> pd.DataFrame:
    """Each cell's response class and peak beside whether it truly responds
    and its true peak.

    Parameters
    ----------
    responding : pd.DataFrame
        ``summaries.responding_cells`` (kernels and kernel
        differences).
    peaks : pd.DataFrame or None
        ``summaries.peak_times`` (kernels only).
    cells : pd.DataFrame
        ``simulation.truth_table(...).cells``.

    Returns
    -------
    pd.DataFrame
        One row per cell, model and curve: ``call`` and its
        ``why_no_value``, the estimated peak (``peak_lag_s``, ``peak_sign``,
        ``peak_lag_low``, ``peak_lag_high``; NaN for a kernel difference),
        and the truth's ``responds``, ``true_peak_lag_s``, ``true_peak_sign``,
        ``true_peak_value`` and ``why_no_truth``.

    Raises
    ------
    ValueError
        If a cell's curve has no row in the truth.
    """
    keys = ["animal", "session_date", "model", "term", mr.CELL]
    left = responding[[*keys, "call", "why_no_value"]].assign(
        session_date=lambda t: t["session_date"].astype(str)
    )
    if peaks is not None and len(peaks):
        found = peaks[
            [*keys, "peak_lag_s", "peak_sign", "peak_lag_low", "peak_lag_high"]
        ].assign(session_date=lambda t: t["session_date"].astype(str))
        left = left.merge(found, on=keys, how="left", validate="one_to_one")
    truth = cells.rename(
        columns={
            "peak_lag_s": "true_peak_lag_s",
            "peak_sign": "true_peak_sign",
            "peak_truth": "true_peak_value",
        }
    ).assign(session_date=lambda t: t["session_date"].astype(str))
    merged = left.merge(
        truth, on=keys, how="left", validate="one_to_one", indicator=True
    )
    return _strict(merged, "cells' curves")


# --- The held-out summary of a cross-validation run -------------------------------------

#: The held-out summary's tables (``assess_mpfc_series.py heldout_summary``, in
#: ``<run>/heldout/<settings>/summary/``), and the base its comparisons are
#: read on (the full base).
HELDOUT_TABLES = ("gain_summary", "animal_gains")
HELDOUT_BASE = "B6"


def heldout_summary(settings_dir: Path) -> dict[str, pd.DataFrame]:
    """The held-out summary of one settings folder of a cross-validation run
    (``<run>/heldout/<settings>``): its tables (:data:`HELDOUT_TABLES`), by
    name, as stored (the caller checks they are whole).

    Raises
    ------
    ValueError
        If the summary has no ``animal_gains``: it was made before the
        summary at the animal unit (2026-12-04).
    FileNotFoundError
        If it has no ``gain_summary``.
    """
    folder = Path(settings_dir) / "summary"
    if not (folder / "animal_gains.parquet").exists():
        raise ValueError(
            f"The held-out summary {folder} has no animal_gains: it was made "
            "before the summary at the animal unit (2026-12-04). Rebuild it "
            "with assess_mpfc_series.py heldout_summary --overwrite."
        )
    return {
        name: pd.read_parquet(folder / f"{name}.parquet") for name in HELDOUT_TABLES
    }


def heldout_comparison(
    tables: Mapping[str, pd.DataFrame], model: str, against: str
) -> tuple[pd.DataFrame, pd.Series]:
    """One comparison of a held-out summary (:func:`heldout_summary`) on the
    full base (:data:`HELDOUT_BASE`): its summary row over the animals and
    each animal's gain per held-out spike (its units' summed gain over their
    summed held-out spikes, every day), the values that row's mean is over.

    Returns
    -------
    row : pd.DataFrame
        ``gain_summary``'s one row of ``model`` against ``against``.
    gains : pd.Series of float
        ``animal_gains``' ``gain_per_spike`` of the comparison, by animal.

    Raises
    ------
    ValueError
        If the summary has not one row of the comparison, or its value is not
        the gain per held-out spike.
    """
    summary, animals = tables["gain_summary"], tables["animal_gains"]
    row = summary[
        (summary["model"] == model)
        & (summary["against"] == against)
        & (summary["base"] == HELDOUT_BASE)
    ]
    if len(row) != 1:
        raise ValueError(
            f"{len(row)} held-out summary rows of {model} against {against} on "
            f"the base {HELDOUT_BASE}; expected one."
        )
    if row["value"].iloc[0] != "gain_per_spike":
        raise ValueError(
            f"The held-out gain of {model} against {against} is "
            f"{row['value'].iloc[0]}, not the gain per held-out spike."
        )
    mine = animals[
        (animals["model"] == model)
        & (animals["against"] == against)
        & (animals["base"] == HELDOUT_BASE)
    ]
    return row, mine.set_index("animal")["gain_per_spike"].astype(float)
