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

**A stored fit** (:func:`save_day_fit`, :func:`load_day_fit`,
:func:`load_checked_day_fit`) holds no pickle
(``docs/design/2026-12-06-stored-fits-without-pickles.md``): a JSON header
``<stem>.fit.json`` (the format, the family and the digest of its table of
models, the kind, the model's entry, the day, the settings (every field,
``series_io.settings_entry``), its cohort's record of the rules
(``rules``), the cells and each part's sha256) and three parts beside it: ``units.parquet`` (one row per
cell: its status and reason texts, whether it is in the choice and on the
grid, its silent epochs as JSON), ``arrays.nc`` (``beta(cell, column)``,
``covariance(cell, column, column_2)`` in float64, the per-cell and
per-block arrays, the design's transforms and the column sums) and
``search.json`` (the search's scalars, the penalty blocks, the design's names,
columns, bases and the pieces and terms left out, and the fit's other
fields). The design is not stored: a reader builds it again on the day's
cohort with the stored transforms (``design.build_day_design``) and checks it,
at a read against the names and bases, fully (the support, the pieces left
out, the kernels' counts and the column sums) where the matrix is used (the
checks and held-out stages, the verify step). A shared column's sum is over
the day's rows, which every cell's fit shares; a cell's own-history columns'
sums are over the rows of its fit, the day's rows less its silent epochs
(:func:`own_column_sums`). A fit of the store of pickles is refused
(:func:`refuse_pickle`).
"""

from __future__ import annotations

import dataclasses
import json
import re
import zlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import xarray as xr

from continuum_swr_replay.analysis.event_definition.analysis_rules import RULES
from continuum_swr_replay.analysis.regression.record import PenaltySet
from continuum_swr_replay.analysis.regression.sessions import column_sums_of
from continuum_swr_replay.analysis.regression.stored_design import (
    EXACT_KINDS,
    FLOAT_RTOL,
    RebuiltDesignMismatch,
    first_key_difference,
    standardization_equal,
)
from continuum_swr_replay.runs.io import json_ready
from continuum_swr_replay.runs.series_pieces import (
    COHORT_HEADER,
    FIT_HEADER,
    part_path,
)
from continuum_swr_replay.runs.stored_pieces import (
    ADVICE,
    check_part,
    dumps_standard_json,
    loads_standard_json,
    part_entry,
    read_netcdf,
    read_stored_header,
    write_netcdf,
    write_text_atomically,
)
from continuum_swr_replay.tables.io import read_table, write_table

from .. import series_form as sf
from .. import series_io as sio
from ..series_comparison import Comparison
from ..series_run_reader import COMPLETENESS
from . import comparison as cmp
from . import design as mpfc_design
from . import fit as mpfc_fit
from . import models as mpfc_models
from . import readings as mpfc_readings
from . import rows as mr
from . import summaries as mss

__all__ = [
    "CURVE_TABLES",
    "CellChoice",
    "FIT_FORMAT",
    "FIT_PARTS",
    "StoredDayFit",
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
    "heldout_region",
    "heldout_summary",
    "heldout_summary_from_scores",
    "load_checked_day_fit",
    "load_day_fit",
    "own_column_sums",
    "read_day_fit",
    "refuse_pickle",
    "penalty_table",
    "plain_summary_tables",
    "population_truth",
    "reading_tables",
    "responding_cells_of",
    "response_truth",
    "save_day_fit",
    "subset_cells",
    "summary_tables",
    "units_at_rate",
]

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

#: The family a stored fit's header names (``family.NAME``).
FAMILY_NAME = "mpfc"

#: The format of a stored day fit (:func:`save_day_fit`): a JSON header
#: ``<stem>.fit.json`` and its parts (:data:`FIT_PARTS`), no pickle; a fit of
#: another format is refused.
FIT_FORMAT = "mpfc_day_fit_6"

#: The parts of a stored fit, each ``<stem>.<part>`` beside its header.
FIT_PARTS: tuple[str, ...] = ("units.parquet", "arrays.nc", "search.json")

#: The bytes of one chunk of cells' own columns when their sums are computed
#: (:func:`own_column_sums`).
_OWN_CHUNK_BYTES = 2**29


def fit_family() -> sio.FitFamily:
    """The family a stored day fit's header names, with the digest of the
    series' table of models now (``series_io.models_digest`` of
    ``models.ALL_MODELS``)."""
    return sio.FitFamily(
        FAMILY_NAME, sio.models_digest(FAMILY_NAME, mpfc_models.ALL_MODELS)
    )


def refuse_pickle(path: Path, what: str) -> None:
    """Refuse a fit or cohort of the store of pickles: ``path`` a ``.pkl``
    file, or a header that is missing beside a ``.pkl`` of the same stem.

    Raises
    ------
    ValueError
        With the advice to read it with the code of its commit.
    """
    path = Path(path)
    old = path
    if path.suffix != ".pkl":
        for end in (FIT_HEADER, COHORT_HEADER):
            if path.name.endswith(end):
                old = path.with_name(path.name.removesuffix(end) + ".pkl")
        if path.exists() or not old.exists():
            return
    raise ValueError(
        f"{old} is a {what} of the store of pickles, which this code does not "
        f"read (docs/design/2026-12-06-stored-fits-without-pickles.md); "
        + (
            ADVICE
            if what == "fit"
            else "read it with the code of its commit (its "
            "provenance), or run the cohort stage again"
        )
    )


def _own_epoch_sums(
    prepared: mpfc_design.PreparedDay, constraint: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """Each cell's own-history columns' sums and sums of absolute values over
    the rows of each epoch of the day, shape ``(B, n_epochs, q)`` each, with
    the own constraint ``constraint`` (``PreparedDay.own_history``). They
    depend on the day and the constraint, not on the model, so they are made
    once per prepared day and constraint (``PreparedDay.own_sums``), a chunk
    of cells at a time."""
    own = prepared.own_history(constraint)
    key = (
        None
        if own is prepared.own_history()
        else np.asarray(constraint, dtype=float).tobytes()
    )
    if key not in prepared.own_sums:
        B, E, q = prepared.counts.shape[1], len(prepared.sessions), own.q
        sums, sums_abs = np.zeros((B, E, q)), np.zeros((B, E, q))
        epochs = [np.flatnonzero(prepared.session_index == e) for e in range(E)]
        chunk = max(1, _OWN_CHUNK_BYTES // max(1, len(prepared.rows) * q * 8))
        for start in range(0, B, chunk):
            cells = np.arange(start, min(B, start + chunk))
            columns = np.asarray(own(cells))
            for e, rows in enumerate(epochs):
                block = columns[:, rows]
                sums[cells, e] = block.sum(axis=1)
                sums_abs[cells, e] = np.abs(block).sum(axis=1)
        prepared.own_sums[key] = (sums, sums_abs)
    return prepared.own_sums[key]


def own_column_sums(
    fit: mpfc_fit.DayFit, prepared: mpfc_design.PreparedDay
) -> tuple[np.ndarray, np.ndarray]:
    """Each cell's own-history columns' sums and sums of absolute values over
    the rows of its fit (``checks.cell_rows``: the day's rows less its silent
    epochs), shape ``(B, q)`` each; the columns of the fit's design's own
    constraint. Each is the sum of the cell's epochs' sums
    (:func:`_own_epoch_sums`, made once per day) over the epochs of its fit."""
    d = fit.design
    B, q = fit.cell_ids.size, d.n_own
    if not q:
        return np.zeros((B, q)), np.zeros((B, q))
    by_epoch, by_epoch_abs = _own_epoch_sums(prepared, d.own_constraint)
    if by_epoch.shape[0] != B:
        raise ValueError(
            f"the fit has {B} cells and the day {by_epoch.shape[0]}: not the fit's day"
        )
    names = ["/".join(s) for s in prepared.sessions]
    in_fit = np.ones((B, len(names)))
    for b, cell in enumerate(fit.cell_ids.tolist()):
        for name in fit.silent_epochs.get(int(cell), {}):
            in_fit[b, names.index(name)] = 0.0
    return (
        np.einsum("be,beq->bq", in_fit, by_epoch),
        np.einsum("be,beq->bq", in_fit, by_epoch_abs),
    )


def _shared_sums(design: mpfc_design.DayDesign) -> tuple[np.ndarray, np.ndarray]:
    """The shared columns' sums and sums of absolute values over the day's
    rows (``regression.sessions.column_sums_of``), shape ``(p,)`` each."""
    sums = column_sums_of(list(design.coef_names[: design.n_shared]), design.X)
    return (
        np.array([v["sum"] for v in sums.values()], dtype=np.float64),
        np.array([v["sum_abs"] for v in sums.values()], dtype=np.float64),
    )


def _ascending(positions: np.ndarray, what: str) -> np.ndarray:
    if np.any(np.diff(positions) <= 0):
        raise ValueError(
            f"{what} are not ascending cell positions: the store keeps a flag"
        )
    return positions


def save_day_fit(
    fit: mpfc_fit.DayFit, path: Path, prepared: mpfc_design.PreparedDay
) -> Path:
    """Store a day fit in open formats (module docstring): the header
    ``path`` (``<stem>.fit.json``), ``units.parquet``, ``arrays.nc`` and
    ``search.json`` beside it.

    Stored: every field of the fit but its design, and of the design what a
    reader builds it again with and checks it against: its transforms
    (``design.design_transforms``), names, columns, penalty blocks, the terms
    and pieces left out, the support and kernel counts, and the column sums
    the full check compares (:func:`load_checked_day_fit`): each shared
    column's over the day's rows, each cell's own columns' over the rows of
    its fit (:func:`own_column_sums`).

    Parameters
    ----------
    fit : DayFit
        As ``fit.fit_day`` made it, its design with its matrix.
    path : Path
        The header file (``family.fit_path``); its folder is made.
    prepared : PreparedDay
        The day the fit was made on.

    Returns
    -------
    Path
        ``path``.

    Raises
    ------
    ValueError
        If ``path`` is not a fit's header, the fit is not of ``prepared``,
        or its design has a kernel or the own history without its constraint.
    """
    path = Path(path)
    if not path.name.endswith(FIT_HEADER):
        raise ValueError(f"{path}: a fit's header ends in {FIT_HEADER}")
    d = fit.design
    if fit.day != prepared.day or d.X.shape[0] != len(prepared.rows):
        raise ValueError(
            f"{path}: the fit is of {fit.day} on {d.X.shape[0]} rows; the day "
            f"given is {prepared.day} with {len(prepared.rows)} rows"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    transforms = mpfc_design.design_transforms(d)
    ids = fit.cell_ids.tolist()
    B = len(ids)
    units = pd.DataFrame(
        {
            mr.CELL: np.asarray(fit.cell_ids, dtype=np.int64),
            "status": list(fit.status),
            "why_not_fitted": [fit.why_not_fitted.get(c, "") for c in ids],
            "set_aside": [fit.set_aside.get(c, "") for c in ids],
            "search_reason": list(fit.search.reason),
            "interleaved_stop": list(fit.search.interleaved_stop),
            "in_choice": np.isin(
                np.arange(B), _ascending(fit.in_choice, "the cells in the choice")
            ),
            "grid_cells": np.isin(
                np.arange(B), _ascending(fit.grid_cells, "the grid's cells")
            ),
            "silent_epochs": [
                dumps_standard_json(fit.silent_epochs.get(c, {})) for c in ids
            ],
        }
    )
    edf_terms = list(fit.edf)
    shared_sum, shared_sum_abs = _shared_sums(d)
    variables: dict[str, tuple] = {
        "cell_id": (("cell",), np.asarray(fit.cell_ids, dtype=np.int64)),
        "coef_name": (("column",), np.array(d.coef_names, dtype=object)),
        "beta": (("cell", "column"), np.asarray(fit.beta, dtype=np.float64)),
        "covariance": (
            ("cell", "column", "column_2"),
            np.asarray(fit.covariance, dtype=np.float64),
        ),
        "rho": (("cell", "block"), np.asarray(fit.rho, dtype=np.float64)),
        "at_boundary": (("cell", "block"), np.asarray(fit.at_boundary, dtype=bool)),
        "in_null_space": (
            ("cell", "block"),
            np.asarray(fit.in_null_space, dtype=bool),
        ),
        "edf": (
            ("cell", "edf_term"),
            np.stack([np.asarray(fit.edf[t], dtype=np.float64) for t in edf_terms], 1)
            if edf_terms
            else np.zeros((B, 0)),
        ),
        "n_iter": (("cell",), np.asarray(fit.n_iter)),
        "newton_decrement": (("cell",), np.asarray(fit.newton_decrement)),
        "n_spikes": (("cell",), np.asarray(fit.n_spikes)),
        "converged": (("cell",), np.asarray(fit.search.converged, dtype=bool)),
        "n_steps": (("cell",), np.asarray(fit.search.n_steps)),
        "n_evaluations": (("cell",), np.asarray(fit.search.n_evaluations)),
        "n_iterations": (("cell",), np.asarray(fit.search.n_iterations)),
        "shared_sum": (("shared_column",), shared_sum),
        "shared_sum_abs": (("shared_column",), shared_sum_abs),
    }
    if d.n_own:
        own_sum, own_sum_abs = own_column_sums(fit, prepared)
        Z, eigenvalues = transforms.own
        variables |= {
            "own_sum": (("cell", "own_column"), own_sum),
            "own_sum_abs": (("cell", "own_column"), own_sum_abs),
            "own_constraint": (("own_row", "own_column"), np.asarray(Z, np.float64)),
            "own_eigenvalues": (("own_column",), np.asarray(eigenvalues, np.float64)),
        }
    if transforms.kernel is not None:
        variables["kernel_constraint"] = (
            ("kernel_row", "kernel_column"),
            np.asarray(transforms.kernel, dtype=np.float64),
        )
    curves = list(transforms.curves)
    if curves:
        width = max(V.shape[0] for V, _ in transforms.curves.values())
        rotation = np.full((len(curves), width, width), np.nan)
        values = np.full((len(curves), width), np.nan)
        for i, name in enumerate(curves):
            V, eigenvalues = transforms.curves[name]
            q = V.shape[0]
            rotation[i, :q, :q], values[i, :q] = V, eigenvalues
        variables |= {
            "curve_rotation": (("curve", "curve_row", "curve_column"), rotation),
            "curve_eigenvalues": (("curve", "curve_row"), values),
        }
    search = {
        "search": {
            "choice": fit.search.choice,
            "method": fit.search.method,
            "finish": bool(fit.search.finish),
            "start": fit.search.start,
            "n_rounds": int(fit.search.n_rounds),
        },
        "blocks": [
            {
                "name": name,
                "term": term,
                "columns": block.columns.tolist(),
                "held": bool(held),
                "log_penalty": float(rho),
                "penalty_set": penalty_set,
            }
            for name, term, block, held, rho, penalty_set in zip(
                d.block_names,
                d.block_terms,
                d.blocks,
                d.held,
                d.log_penalties,
                fit.penalty_set,
                strict=True,
            )
        ],
        "n_own": int(d.n_own),
        "term_columns": {k: v.tolist() for k, v in d.term_columns.items()},
        "curves": [
            {
                "name": name,
                "q": int(transforms.curves[name][0].shape[0]),
                "columns": d.rotations[name][0].tolist(),
            }
            for name in curves
        ],
        "base_basis": transforms.base,
        "standardization": d.pooled.standardization_record(),
        "left_out": dict(d.left_out),
        "support": dict(d.support),
        "kernel_counts": dict(d.kernel_counts),
        "terms_left_out": dict(d.terms_left_out),
        "edf_terms": edf_terms,
        "cell_terms_left_out": {
            str(c): dict(v) for c, v in fit.cell_terms_left_out.items()
        },
        "rows_dropped": dict(fit.rows_dropped),
        "sessions": [list(s) for s in fit.sessions],
        "n_rows": int(fit.n_rows),
        "n_visits": int(fit.n_visits),
        "collinearity": fit.collinearity,
    }
    files = {part: part_path(path, part) for part in FIT_PARTS}
    write_table(units, files["units.parquet"])
    # floats compressed, a 3-D variable one cell at a time: the covariance
    write_netcdf(files["arrays.nc"], xr.Dataset(variables))
    write_text_atomically(
        files["search.json"], dumps_standard_json(search, indent=1) + "\n"
    )
    family = fit_family()
    header = {
        "format": FIT_FORMAT,
        "family": family.name,
        "family_digest": family.digest,
        "kind": mpfc_models.KIND,
        "model": sio.model_entry(fit.model),
        "day": list(fit.day),
        "settings": sio.settings_entry(fit.settings),
        # the rules the fit's rows were made under: its cohort's
        RULES: sio.cohort_rules(prepared, fit.settings),
        "n_units": B,
        "parts": {part: part_entry(file) for part, file in files.items()},
    }
    sio.check_rules_selection(header, path)
    write_text_atomically(path, dumps_standard_json(header, indent=1) + "\n")
    return path


class StoredDayFit(NamedTuple):
    """A stored day fit as :func:`read_day_fit` reads it, its design not
    built again.

    Attributes
    ----------
    path : Path
        Its header file.
    header : dict
    search : dict
        ``search.json``.
    units : pd.DataFrame
        ``units.parquet``.
    arrays : xr.Dataset
        ``arrays.nc``.
    """

    path: Path
    header: dict
    search: dict
    units: pd.DataFrame
    arrays: xr.Dataset


def read_day_fit(path: Path) -> StoredDayFit:
    """A stored day fit's parts, each checked by its sha256, the design not
    built (:func:`load_day_fit` builds it).

    Raises
    ------
    ValueError
        If the fit is of the store of pickles, not of :data:`FIT_FORMAT` or of
        the series, its header has no record of the rules or one whose
        selection disagrees with its settings
        (``series_io.check_rules_selection``), the series' table of models has
        changed since (its digest differs), a part is missing or has changed,
        or the parts hold another number of cells than the header.
    """
    path = Path(path)
    refuse_pickle(path, "fit")
    header = read_stored_header(path, FIT_FORMAT, "mPFC day fit")
    sio.check_rules_selection(header, path)
    family = fit_family()
    if header.get("family") != family.name:
        raise ValueError(
            f"{path}: a fit of the family {header.get('family')!r}, not {family.name!r}"
        )
    if header.get("family_digest") != family.digest:
        raise ValueError(
            f"{path}: the mPFC series' table of models is defined otherwise in the "
            f"code now (its digest differs); {ADVICE}"
        )
    parts = header["parts"]
    units = read_table(check_part(path, parts["units.parquet"]))
    units.attrs = {}
    arrays = read_netcdf(check_part(path, parts["arrays.nc"]))
    search = loads_standard_json(check_part(path, parts["search.json"]).read_text())
    if not (len(units) == arrays.sizes["cell"] == header["n_units"]):
        raise ValueError(
            f"{path}: its parts hold {len(units)} and {arrays.sizes['cell']} cells, "
            f"the header {header['n_units']}"
        )
    return StoredDayFit(path, header, search, units, arrays)


def _stored_transforms(stored: StoredDayFit) -> mpfc_design.DayTransforms:
    a, s = stored.arrays, stored.search
    curves = {}
    for i, curve in enumerate(s["curves"]):
        q = curve["q"]
        curves[curve["name"]] = (
            a["curve_rotation"].values[i, :q, :q].copy(),
            a["curve_eigenvalues"].values[i, :q].copy(),
        )
    return mpfc_design.DayTransforms(
        base=s["base_basis"],
        kernel=a["kernel_constraint"].values if "kernel_constraint" in a else None,
        curves=curves,
        own=(a["own_constraint"].values, a["own_eigenvalues"].values)
        if "own_constraint" in a
        else None,
    )


def _few(values: np.ndarray) -> str:
    """The first values of an array, for a message."""
    head = ", ".join(str(v) for v in values[:5].tolist())
    return f"[{head}{', ...' if values.size > 5 else ''}] ({values.size})"


def _mismatch(path: Path, what: str) -> RebuiltDesignMismatch:
    return RebuiltDesignMismatch(
        f"{path}: the design rebuilt from the cohort rows is not the stored fit's: "
        f"{what}; {ADVICE}"
    )


def _read_level(
    stored: StoredDayFit,
    prepared: mpfc_design.PreparedDay,
    model: mpfc_models.MpfcModel,
    settings: sf.VisitRateSettings,
) -> mpfc_design.DayDesign:
    """The day's design built again with the stored transforms, and the
    comparisons that need no sum over the rows: the day, its epochs and rows,
    the settings, the names, columns and blocks, the curves' columns, the
    shared terms' bases (exactly) and standardizations
    (``stored_design.standardization_equal``)."""
    path, s, h = stored.path, stored.search, stored.header
    for what, a, b in (
        ("the day", list(h["day"]), list(prepared.day)),
        ("the epochs", s["sessions"], [list(k) for k in prepared.sessions]),
        ("the rows", s["n_rows"], len(prepared.rows)),
        ("the rows dropped", s["rows_dropped"], dict(prepared.rows_dropped)),
        ("the settings", settings, prepared.settings),
    ):
        if a != b:
            raise _mismatch(path, f"{what}: stored {a!r}, the cohort's {b!r}")
    try:
        design = mpfc_design.build_day_design(
            model, prepared, transforms=_stored_transforms(stored)
        )
    except ValueError as error:
        raise _mismatch(path, f"a stored transform is refused ({error})") from error
    names = [str(n) for n in stored.arrays["coef_name"].values]
    blocks = [
        {k: b[k] for k in ("name", "term", "columns", "held", "log_penalty")}
        for b in s["blocks"]
    ]
    rebuilt_blocks = [
        {
            "name": name,
            "term": term,
            "columns": block.columns.tolist(),
            "held": bool(held),
            "log_penalty": float(rho),
        }
        for name, term, block, held, rho in zip(
            design.block_names,
            design.block_terms,
            design.blocks,
            design.held,
            design.log_penalties,
            strict=True,
        )
    ]
    for what, a, b in (
        ("the coefficient names", names, list(design.coef_names)),
        ("n_own", s["n_own"], design.n_own),
        (
            "the term columns",
            s["term_columns"],
            {k: v.tolist() for k, v in design.term_columns.items()},
        ),
        ("the penalty blocks", blocks, rebuilt_blocks),
        (
            "the curves' columns",
            {c["name"]: c["columns"] for c in s["curves"]},
            {k: v[0].tolist() for k, v in design.rotations.items()},
        ),
    ):
        if a != b:
            difference = (
                first_key_difference(a, b)
                if isinstance(a, dict)
                else f"stored {a!r}, rebuilt {b!r}"
            )
            raise _mismatch(path, f"{what} {difference}")
    for what, difference in (
        ("basis", first_key_difference(s["base_basis"], design.pooled.basis_record())),
        (
            "standardization",
            first_key_difference(
                s["standardization"],
                design.pooled.standardization_record(),
                standardization_equal,
            ),
        ),
    ):
        if difference is not None:
            raise _mismatch(path, f"{what} {difference}")
    return design


def _sums_difference(
    names: Sequence[str],
    stored: np.ndarray,
    stored_abs: np.ndarray,
    rebuilt: np.ndarray,
    exact: Iterable[str] = (),
) -> str | None:
    """The first column whose sum differs by the rule (module docstring of
    ``regression.stored_design``, step 3): exactly for a column of
    ``exact`` or one whose stored ``sum_abs`` is 0, else within ``FLOAT_RTOL``
    times the stored ``sum_abs``."""
    exact = set(exact)
    for j, name in enumerate(names):
        a, b, scale = float(stored[j]), float(rebuilt[j]), float(stored_abs[j])
        same = a == b if name in exact else abs(a - b) <= FLOAT_RTOL * scale
        if not same:
            return f"column sum {name!r}: stored {a!r}, rebuilt {b!r}"
    return None


def _full_check(
    stored: StoredDayFit,
    design: mpfc_design.DayDesign,
    fit: mpfc_fit.DayFit,
    prepared: mpfc_design.PreparedDay,
) -> None:
    """The comparisons on the rows (module docstring): the pieces left out,
    the support, the kernels' counts, the terms left out (exactly), the shared
    columns' sums over the day's rows (the 0/1 columns exactly) and each
    cell's own columns' sums over the rows of its fit."""
    path, s, a = stored.path, stored.search, stored.arrays
    for name in ("left_out", "support", "kernel_counts", "terms_left_out"):
        difference = first_key_difference(s[name], dict(getattr(design, name)))
        if difference is not None:
            raise _mismatch(path, f"{name} {difference}")
    kinds = {
        name: term.kind
        for name, term in zip(
            design.base.coef_names, design.base.column_terms, strict=True
        )
    }
    names = list(design.coef_names[: design.n_shared])
    sums, sums_abs = _shared_sums(design)
    difference = _sums_difference(
        names,
        a["shared_sum"].values,
        a["shared_sum_abs"].values,
        sums,
        exact=[n for n in names if kinds.get(n) in EXACT_KINDS],
    )
    if difference is not None:
        raise _mismatch(path, difference)
    if design.n_own:
        own, _ = own_column_sums(fit, prepared)
        own_names = list(design.coef_names[design.n_shared :])
        for b, cell in enumerate(fit.cell_ids.tolist()):
            difference = _sums_difference(
                [f"cell {cell}: {n}" for n in own_names],
                a["own_sum"].values[b],
                a["own_sum_abs"].values[b],
                own[b],
            )
            if difference is not None:
                raise _mismatch(path, difference)


def _load(path: Path, prepared: mpfc_design.PreparedDay, full: bool) -> mpfc_fit.DayFit:
    stored = read_day_fit(path)
    h, s, u, a = stored.header, stored.search, stored.units, stored.arrays
    sio.require_fit_rules(h, path, prepared)
    model = sio.model_from_entry(mpfc_models.MpfcModel, h["model"])
    try:
        now = mpfc_models.model_of(model.name)
    except ValueError as error:
        raise ValueError(
            f"{path}: {model.name} is not a model of the series now; {ADVICE}"
        ) from error
    if tuple(now.terms) != tuple(model.terms):
        raise ValueError(
            f"{path}: the terms of {model.name} differ from the table now; {ADVICE}"
        )
    settings = sio.settings_from_entry(h["settings"])
    ids = a["cell_id"].values.astype(np.int64)
    day_ids = prepared.cells[mr.CELL].to_numpy(dtype=np.int64)
    if not np.array_equal(ids, day_ids):
        raise _mismatch(
            path,
            f"the fit's cells {_few(ids)} are not the cohort's {_few(day_ids)}, "
            "in that order",
        )
    design = _read_level(stored, prepared, model, settings)
    found = s["search"]
    search = mpfc_fit.DaySearch(
        choice=found["choice"],
        method=found["method"],
        finish=bool(found["finish"]),
        start=found["start"],
        converged=a["converged"].values.astype(bool),
        reason=tuple(str(r) for r in u["search_reason"]),
        n_steps=a["n_steps"].values,
        n_evaluations=a["n_evaluations"].values,
        n_rounds=int(found["n_rounds"]),
        interleaved_stop=tuple(str(r) for r in u["interleaved_stop"]),
        n_iterations=a["n_iterations"].values,
    )

    def by_cell(column: str) -> dict[int, str]:
        return {
            int(c): str(v) for c, v in zip(ids.tolist(), u[column], strict=True) if v
        }

    silent = {}
    for c, text in zip(ids.tolist(), u["silent_epochs"], strict=True):
        epochs = loads_standard_json(text)
        if epochs:
            silent[int(c)] = {str(k): int(v) for k, v in epochs.items()}
    edf = a["edf"].values
    fit = mpfc_fit.DayFit(
        model=model,
        day=(str(h["day"][0]), str(h["day"][1])),
        cell_ids=ids,
        design=design,
        beta=a["beta"].values,
        covariance=a["covariance"].values,
        status=tuple(str(x) for x in u["status"]),
        edf={t: edf[:, i].copy() for i, t in enumerate(s["edf_terms"])},
        n_iter=a["n_iter"].values,
        newton_decrement=a["newton_decrement"].values,
        rho=a["rho"].values,
        at_boundary=a["at_boundary"].values.astype(bool),
        in_null_space=a["in_null_space"].values.astype(bool),
        penalty_set=tuple(b["penalty_set"] for b in s["blocks"]),
        search=search,
        in_choice=np.flatnonzero(u["in_choice"].to_numpy(dtype=bool)),
        grid_cells=np.flatnonzero(u["grid_cells"].to_numpy(dtype=bool)),
        set_aside=by_cell("set_aside"),
        why_not_fitted=by_cell("why_not_fitted"),
        silent_epochs=silent,
        cell_terms_left_out={
            int(c): dict(v) for c, v in s["cell_terms_left_out"].items()
        },
        settings=settings,
        rows_dropped=dict(s["rows_dropped"]),
        sessions=[tuple(k) for k in s["sessions"]],
        n_rows=int(s["n_rows"]),
        n_visits=int(s["n_visits"]),
        n_spikes=a["n_spikes"].values,
        collinearity=s["collinearity"],
    )
    if full:
        _full_check(stored, design, fit, prepared)
    return fit


def load_day_fit(path: Path, prepared: mpfc_design.PreparedDay) -> mpfc_fit.DayFit:
    """A stored day fit as a read takes it: its design built again on the
    day (``prepared``, the fit's cohort made ready) with the stored
    transforms (``design.build_day_design``) and the fit's stored settings
    (every field as stored, ``series_io.settings_from_entry``; never the
    code's defaults), and checked against the stored names and bases (the
    day, its epochs, rows and settings (the cohort's), the
    coefficient names, the term and block columns, the blocks' penalties
    and held flags, the curves' columns, the shared terms' bases and
    standardizations). The support, the pieces left out and the column sums
    are compared by :func:`load_checked_day_fit` only.

    Raises
    ------
    ValueError
        As :func:`read_day_fit`; or the model is not of the series now, its
        terms differ from the table now, or the fit's record of the rules is
        not the cohort's (``prepared.rules``, ``series_io.cohort_rules``).
    RebuiltDesignMismatch
        If the design built again is not the fit's (a ``ValueError``).
    """
    return _load(path, prepared, full=False)


def load_checked_day_fit(
    path: Path, prepared: mpfc_design.PreparedDay, memo: dict | None = None
) -> mpfc_fit.DayFit:
    """A stored day fit fully checked: :func:`load_day_fit`, then the pieces
    left out, the support, the kernels' counts and the terms left out
    (exactly), each shared column's sum over the day's rows and each cell's
    own columns' sums over the rows of its fit (the 0/1 columns exactly,
    the others within ``FLOAT_RTOL`` times their sum of absolute values): what
    the checks and held-out stages and the verify step read with.

    ``memo`` is not used: a day's fit reads no other fit, so there is none to
    keep. It is here because every family's reader of a checked fit takes it
    (``series_io.load_fit``, ``series_runner.verify_fits``).

    Raises
    ------
    ValueError, RebuiltDesignMismatch
        As :func:`load_day_fit`, and at the first comparison on the rows that
        differs.
    """
    return _load(path, prepared, full=True)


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
    the records and the held-out scores), the pieces left out
    (``pieces_left_out``, JSON, by design name) and, for a model with place
    kernels, the content on the arms whose kernel is left out
    (``place_share_left_out``, JSON, by event set:
    ``design.place_shares_left_out``; ``{}`` for every other model).

    The rule (the rate and content series'): a term with a piece left out
    (one well's column, a kernel) is left out as a term, the fit having only
    a part of it, though the columns of its other pieces are in the design
    (``in_design``)."""
    d = fit.design
    left = json.dumps(json_ready(dict(d.terms_left_out)))
    pieces = json.dumps(json_ready(dict(d.left_out)))
    place = json.dumps(json_ready(mpfc_design.place_shares_left_out(d)))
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
                "place_share_left_out": place,
            }
        )
    return pd.DataFrame(rows)


def reading_tables(
    fit: mpfc_fit.DayFit,
    *,
    seed: int,
    peak_draws: int = mss.PEAK_DRAWS,
    prepared: mpfc_design.PreparedDay | None = None,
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
    prepared : design.PreparedDay, optional
        The fit's day: the clock curves then carry the day's rows by point
        and state (``readings.clock_row_counts``), from which the summaries
        read the days with data at or past each point.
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
    clocks = mpfc_readings.clock_curves(fit, seed=seed, prepared=prepared)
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
        ``summaries.peak_times`` (kernels and place curves, no kernel
        difference).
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


def heldout_summary_from_scores(
    settings_dir: Path, comparisons: Sequence[Comparison]
) -> dict[str, pd.DataFrame]:
    """The tables of a held-out summary (:data:`HELDOUT_TABLES`) for
    comparisons its stage did not make (``comparison.COMPARISONS_FROM_SCORES``),
    from the stage's stored scores (``summary/scores.parquet``, every scored
    model's held-out log likelihood per unit and fold) by the functions the
    stage's own summary is made by: ``comparison.heldout_gains``,
    ``animal_gains`` and ``gain_summary``, with the stored summary's
    ``n_draws`` and ``seed``. No model is fitted.

    Returns
    -------
    dict of str to pd.DataFrame
        ``gain_summary`` and ``animal_gains`` of ``comparisons`` only, with
        the scores' completeness columns (``series_run_reader.COMPLETENESS``)
        as every table of the stage carries them.

    Raises
    ------
    ValueError
        If the stored summary has not one ``n_draws`` and ``seed``, the
        scores not one value of a completeness column, or
        ``comparison.heldout_gains`` refuses a comparison (a model without
        scores, terms that are not nested).
    """
    folder = Path(settings_dir) / "summary"
    models = sorted({m for c in comparisons for m in (c.model, c.against)})
    scores = pd.read_parquet(
        folder / "scores.parquet", filters=[("model", "in", models)]
    )
    stored = pd.read_parquet(
        folder / "gain_summary.parquet", columns=["n_draws", "seed"]
    ).drop_duplicates()
    if len(stored) != 1:
        raise ValueError(
            f"The held-out summary {folder} has {len(stored)} pairs of n_draws "
            "and seed; expected one."
        )
    whole = {}
    for column in COMPLETENESS:
        values = scores[column].unique()
        if len(values) != 1:
            raise ValueError(
                f"The held-out scores {folder / 'scores.parquet'} have "
                f"{len(values)} values of {column!r}; expected one."
            )
        whole[column] = values[0]
    gains = cmp.heldout_gains(scores, comparisons)
    return {
        "gain_summary": cmp.gain_summary(
            gains,
            n_draws=int(stored["n_draws"].iloc[0]),
            seed=int(stored["seed"].iloc[0]),
        ).assign(**whole),
        "animal_gains": cmp.animal_gains(gains).assign(**whole),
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
    return row, _animal_gains(animals, model, against, "gain_per_spike")


def _animal_gains(
    animals: pd.DataFrame, model: str, against: str, column: str
) -> pd.Series:
    """``animal_gains``' ``column`` of one comparison on the full base, by
    animal."""
    mine = animals[
        (animals["model"] == model)
        & (animals["against"] == against)
        & (animals["base"] == HELDOUT_BASE)
    ]
    return mine.set_index("animal")[column].astype(float)


def heldout_region(
    tables: Mapping[str, pd.DataFrame], model: str, against: str, region: str
) -> tuple[pd.Series, pd.Series]:
    """One comparison of a held-out summary on the full base
    (:func:`heldout_comparison`), over one region of the held-out rows
    (``comparison.REGIONS``: the event window, ``comparison.event_window``,
    or the rows outside it).

    Returns
    -------
    row : pd.Series
        The comparison's row of ``gain_summary`` with the region's summary of
        the animals' gains per held-out spike there under the whole gain's
        names: ``estimate``, ``low``, ``high``, ``n_animals_positive`` and
        ``n_animals`` (the animals with a gain in the region).
    gains : pd.Series of float
        ``animal_gains``' gain per held-out spike in the region, by animal.
    """
    rows, _ = heldout_comparison(tables, model, against)
    stem = f"gain_per_spike{region}"
    row = rows.iloc[0].copy()
    for name, column in (
        ("estimate", "estimate"),
        ("low", "low"),
        ("high", "high"),
        ("n_animals_positive", "n_animals_positive"),
        ("n_animals", "n_units"),
    ):
        row[name] = row[f"{stem}_{column}"]
    return row, _animal_gains(tables["animal_gains"], model, against, stem)
