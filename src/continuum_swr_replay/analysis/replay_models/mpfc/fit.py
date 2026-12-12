"""The mPFC series' fit of a recording day and model.

The fit is ``regression.response_search.select_response_penalties``
(:func:`fit_day`): each cell chooses its own log penalty for every curve by
its own REML and has its own coefficients (the project lead's decision of
2026-12-02: a kernel is held at zero at both ends, so its penalty pulls the
whole kernel to zero, and a choice pooled over the day's cells is set by the
cells with no response). The choice pooled over the day's cells is kept as
an option (``choice="pooled"``). The design is ``design``'s; what is read
from a fit is in ``readings``.

**Choices of the author that change what a model is** (not settled by the
lead; each is a setting a later decision can change): a cell with no spike
on the rows is not fitted, and is kept with the status ``"no finite
maximum"`` and the reason :data:`NO_SPIKE`; a cell whose own-history columns
are zero on every row (no spike in a bin within 150 ms before a row) is not
fitted in a model with the own history, and is kept with the status
``"design not identified"``.

A cell silent in one epoch of the day (the project lead's decision): its
epoch's baseline would run to minus infinity, and in that limit the epoch's
rows add nothing to its other coefficients, so the cell's fit is the fit
without that epoch's rows and baseline (``responses.Inactive``), for that
cell only; its rate there is recorded as zero with the epoch's rows
(:attr:`DayFit.silent_epochs`), and the baseline is NaN
(:data:`SILENT_EPOCH`). The design is shared: no row is dropped for the
other cells.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from continuum_swr_replay.analysis.regression import newton
from continuum_swr_replay.analysis.regression.interleaved import InterleavedControl
from continuum_swr_replay.analysis.regression.likelihoods import Poisson
from continuum_swr_replay.analysis.regression.per_response import fit_each_response
from continuum_swr_replay.analysis.regression.record import FitRecord, PenaltySet
from continuum_swr_replay.analysis.regression.response_search import (
    select_response_penalties,
)
from continuum_swr_replay.analysis.regression.response_start import (
    INITIAL_START,
    INTERLEAVED_SEARCH,
    NESTED_SEARCH,
    PER_RESPONSE_CHOICE,
    POOLED_CHOICE,
)
from continuum_swr_replay.analysis.regression.responses import (
    Inactive,
    KeptChunks,
    fit_responses,
)
from continuum_swr_replay.analysis.regression.support import Removed
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

from .. import series_form as sf
from . import rows as mr
from .design import COLLINEARITY_RULE, DayDesign, PreparedDay, build_day_design
from .models import KIND, SESSION_KEY, TERMS, KernelTerm, MpfcModel, PlaceTerm

__all__ = [
    "DayFit",
    "GRID_SUBSET",
    "NO_SPIKE",
    "SILENT_EPOCH",
    "baseline_columns",
    "fit_day",
]

# --- The fit of a day and model --------------------------------------------------------


#: The cells a day's grid of log penalties is evaluated on, spread over their
#: spike counts, before the search over every cell (``fit_day`` with the pooled
#: choice and the grid).
GRID_SUBSET = 16

#: ``fit_day(choice=PER_CELL)``, the default: each cell chooses its own log
#: penalties by its own REML (``response_start.PER_RESPONSE_CHOICE``).
PER_CELL = PER_RESPONSE_CHOICE
#: ``fit_day(choice=POOLED)``: one log penalty per block for the day, by REML
#: pooled over its cells (``response_start.POOLED_CHOICE``).
POOLED = POOLED_CHOICE

#: The status of a cell not given to the fitter: its own columns are zero on
#: every row (``newton.NOT_IDENTIFIED``).
OWN_ZERO = "own-history columns zero on every row"
#: Why a cell with no spike on any row of the day is not given to the fitter
#: (status ``newton.NO_FINITE_MAXIMUM``: every baseline would run away).
NO_SPIKE = "no spike on the rows"
#: The status of a cell whose own smoothness search did not converge
#: (``per_response.PerResponseFit.converged`` False with a converged Newton
#: fit at the log penalties the search stopped at): its fit is not kept, and
#: its coefficients, covariance and edf are NaN (its log penalties are where
#: the search stopped, for the record). A Newton failure keeps the Newton
#: status.
SEARCH_NOT_CONVERGED = "smoothness search not converged"
#: Why a cell's baseline of an epoch is NaN: the cell has no spike on the
#: epoch's rows, which are left out of its fit with that baseline (the exact
#: limit of its fit as that baseline runs to minus infinity).
SILENT_EPOCH = "no spike in the epoch: its rows and baseline left out of the fit"
#: Why a kernel of the day's design is out of one cell's fit: its columns are
#: zero on every row of that cell's fit (the rows of the epochs in which the
#: cell fires), so no row of the cell carries it.
KERNEL_ZERO_ON_CELL_ROWS = (
    "its columns are zero on every row of the cell's fit (no event of the set, "
    "or no event with a centered weight other than zero, reaches a row of the "
    "epochs in which the cell fires)"
)


def _silent_epochs(prepared: PreparedDay) -> np.ndarray:
    """True where a cell has no spike on an epoch's rows, shape
    ``(n_cells, n_epochs)``."""
    n_epochs = len(prepared.sessions)
    spikes = np.zeros((prepared.counts.shape[1], n_epochs))
    for e in range(n_epochs):
        rows = prepared.session_index == e
        spikes[:, e] = prepared.counts[rows].sum(axis=0, dtype=np.int64)
    return spikes == 0


def baseline_columns(design: DayDesign, prepared: PreparedDay) -> dict[int, int]:
    """Each epoch's place in ``prepared.sessions`` -> its baseline column in
    ``design`` (built on ``prepared``).

    Raises
    ------
    ValueError
        If a baseline column is not one epoch's.
    """
    out = {}
    for j in design.term_columns[SESSION_KEY].tolist():
        epochs = np.unique(prepared.session_index[design.X[:, j] != 0.0])
        if epochs.size != 1:
            raise ValueError(f"baseline column {j} is not one epoch's")
        out[int(epochs[0])] = j
    return out


def _inactive_epochs(
    design: DayDesign, prepared: PreparedDay, silent: np.ndarray
) -> Inactive | None:
    """The rows and baseline of each epoch in which a cell is silent, left out
    of that cell's fit (``responses.Inactive``); None when no cell is silent
    in an epoch. ``silent`` has shape ``(n_fitted, n_epochs)``."""
    if not silent.any():
        return None
    columns = np.zeros((silent.shape[0], design.n_shared), dtype=bool)
    for e, j in baseline_columns(design, prepared).items():
        columns[:, j] = silent[:, e]
    return Inactive(
        row_group=prepared.session_index.astype(np.int64), rows=silent, columns=columns
    )


def _kernels_without_data(
    design: DayDesign, prepared: PreparedDay, silent: np.ndarray
) -> dict[int, list[str]]:
    """Each cell (position) -> the kernels and place-difference terms of the
    design (term keys) whose
    columns are zero on every row of the epochs in which the cell fires; a
    cell with none is not a key. ``silent`` has shape ``(n_cells,
    n_epochs)``."""
    keys = [
        key
        for key in design.model.terms
        if key in design.term_columns
        and any(
            isinstance(p, KernelTerm | PlaceTerm)
            for p in TERMS[key].build(prepared.settings)
        )
    ]
    if not keys:
        return {}
    # whether each kernel has a column other than zero on each epoch's rows
    carried = np.array(
        [
            [np.any(design.X[s][:, design.term_columns[key]] != 0.0) for key in keys]
            for s in prepared.slices.values()
        ],
        dtype=bool,
    )
    has = ((~silent).astype(int) @ carried.astype(int)) > 0
    return {
        int(b): [keys[k] for k in np.flatnonzero(~has[b])]
        for b in np.flatnonzero(~has.all(axis=1))
    }


@dataclass(frozen=True)
class DaySearch:
    """How a day fit's log penalties were found, per cell.

    Attributes
    ----------
    choice : str
        :data:`PER_CELL` (each cell its own, by its own REML) or
        :data:`POOLED` (one per block for the day, by REML pooled over the
        cells): the setting of ``fit_day``.
    method : str
        ``"nested"`` or ``"interleaved"`` (``responses``' searches); ``"none"``
        when every free block was given.
    finish : bool
        With ``"interleaved"``: whether the exact search ran from the
        iteration's answer (False: the interleaved answer alone).
    start : str
        Where the search started: ``"initial start"`` (mgcv's starting values,
        per cell for :data:`PER_CELL`), ``"parent start"``, ``"warm start"``
        (the settings' ``start_log_penalties``), ``"grid"``, ``"grid on a
        subset"`` (pooled only), or ``"none"``.
    converged : np.ndarray of bool, shape (B,)
        Per cell, True when its search ended at a stationary point (pooled:
        the day's search, for every cell in the choice); False for a cell not
        in a search.
    reason : tuple of str, length B
        Why a cell's search did not converge, or why the cell was in none
        (``""`` otherwise).
    n_steps : np.ndarray of int, shape (B,)
        Accepted Newton steps of the cell's search (pooled: the day's).
    n_evaluations : np.ndarray of int, shape (B,)
        The cell's exact evaluations (:data:`PER_CELL`); -1 under
        :data:`POOLED`, which does not count them per cell.
    n_rounds : int
        Batched evaluations of the search until the last cell ended
        (:data:`PER_CELL`); the pooled search's steps under :data:`POOLED`.
    interleaved_stop : tuple of str, length B
        How each cell's interleaved iteration stopped (pooled: the day's);
        ``""`` without one.
    n_iterations : np.ndarray of int, shape (B,)
        Its iterations (0 without one).
    """

    choice: str
    method: str
    finish: bool
    start: str
    converged: np.ndarray
    reason: tuple[str, ...]
    n_steps: np.ndarray
    n_evaluations: np.ndarray
    n_rounds: int
    interleaved_stop: tuple[str, ...]
    n_iterations: np.ndarray

    def record(self, b: int) -> dict:
        """Cell position ``b``'s search, JSON-ready."""
        return {
            "choice": self.choice,
            "method": self.method,
            "finish": bool(self.finish),
            "start": self.start,
            "converged": bool(self.converged[b]),
            "reason": self.reason[b],
            "n_steps": int(self.n_steps[b]),
            "n_evaluations": int(self.n_evaluations[b]),
            "interleaved_stop": self.interleaved_stop[b],
            "n_iterations": int(self.n_iterations[b]),
        }


@dataclass(frozen=True)
class DayFit:
    """One model's fit on one recording day: one fit per cell.

    Attributes
    ----------
    model : MpfcModel
    day : tuple of str
        ``(animal, session_date)``.
    cell_ids : np.ndarray of int, shape (B,)
        ``rows.CELL`` of each cell, in the order of the day's cells.
    design : DayDesign
    beta : np.ndarray, shape (B, P)
        NaN for a cell not fitted.
    covariance : np.ndarray, shape (B, P, P)
        ``(H + S)^-1``; NaN for a fit that is not kept.
    status : tuple of str, length B
        ``newton`` statuses; ``"design not identified"`` for a cell not given
        to the fitter (:attr:`why_not_fitted`); :data:`SEARCH_NOT_CONVERGED`
        for a cell whose own smoothness search did not converge (its reason
        in ``search.reason``).
    edf : dict of str to np.ndarray, shape (B,)
        Term key -> each cell's effective degrees of freedom (a penalized
        term's, summed over its blocks: a curve's penalized directions and
        its null space; ``session`` the baselines in the cell's fit, a silent
        epoch's not counted; NaN for a fit not kept).
    n_iter : np.ndarray of int, shape (B,)
    newton_decrement : np.ndarray, shape (B,)
    rho : np.ndarray, shape (B, n_blocks)
        Each cell's log penalties (by block, :attr:`DayDesign.block_names`):
        its own REML choice under :data:`PER_CELL` (NaN for a cell not given
        to the fitter), the day's pooled choice repeated on every row under
        :data:`POOLED`, the given values for held blocks. A cell's bands are
        conditional on its row.
    at_boundary : np.ndarray of bool, shape (B, n_blocks)
        A log penalty chosen by REML within ``AT_BOUNDARY_MARGIN`` of a bound.
    in_null_space : np.ndarray of bool, shape (B, n_blocks)
        A curve chosen by REML shrunk to its penalty's null space in that
        cell: the edf of its REML block within ``NULL_SPACE_EDF_TOL`` of 0,
        its penalized directions shrunk away. A kernel (held at zero at both
        ends, no null space) is then flat at zero; a clock curve or the own
        history is left with its straight line, which has the weak prior
        (its own block, never flagged). The score is flat there, so the log
        penalty's value says nothing more; a flat kernel's narrow band is
        not evidence of no response. Under :data:`POOLED`, the day's state
        (in every cell of the choice) repeated on every row.
    penalty_set : tuple of str, length n_blocks
        How each was set (``record.PenaltySet``): ``"reml"``, ``"fixed"`` (a
        weak prior: ``rew``, a well's level, a curve's null space),
        ``"held_log_penalties"`` (given).
    search : DaySearch
        The choice, the search, where it started and how it ended per cell.
    in_choice : np.ndarray of int
        The cells (positions) with a search of their own (:data:`PER_CELL`),
        or whose REML scores chose the penalties (:data:`POOLED`).
    grid_cells : np.ndarray of int
        The cells (positions) the grid was evaluated on; empty without a
        grid.
    set_aside : dict of int to str
        Cell id -> why it was not in the choice or not fitted.
    why_not_fitted : dict of int to str
        Cell id -> why it was not given to the fitter.
    silent_epochs : dict of int to dict of str to int
        Cell id -> each epoch (``animal/date/epoch``) in which the cell has
        no spike on the rows -> the epoch's rows: the cell's rate there is
        zero, and the epoch's rows and baseline are left out of its fit
        (its baseline coefficient is NaN, :data:`SILENT_EPOCH`).
    cell_terms_left_out : dict of int to dict of str to str
        Cell id -> each term of the day's design (term key) that is out of
        that cell's fit -> why: a kernel whose columns are zero on every row
        of the cell's fit (:data:`KERNEL_ZERO_ON_CELL_ROWS`). The fitter keeps
        the columns (a penalized column may not be inactive); with no row
        to carry them they are held at zero by their penalty alone and the
        cell's other coefficients, their covariance and log penalties are
        those of the fit without them. Their coefficients, covariance rows
        and columns, edf and log penalty are NaN for that cell, and every
        reading of the term for that cell has ``term left out``.
    settings : VisitRateSettings
    rows_dropped : dict of str to int
        The day's rows left out (:attr:`PreparedDay.rows_dropped`).
    sessions : list of tuple
        The epochs fitted, in the order of their rows.
    n_rows, n_visits : int
    n_spikes : np.ndarray of int, shape (B,)
        Each cell's spikes on the rows.
    collinearity : dict or None
        The day's design's collinearity (:func:`design_collinearity`), which
        every cell's record holds; None when it was not measured (the fit
        stage's ``--collinearity skip``, a fit made without it, a fit stored
        before it was recorded): the records' ``collinearity`` is then empty.
    """

    model: MpfcModel
    day: tuple[str, str]
    cell_ids: np.ndarray
    design: DayDesign
    beta: np.ndarray
    covariance: np.ndarray
    status: tuple[str, ...]
    edf: dict[str, np.ndarray]
    n_iter: np.ndarray
    newton_decrement: np.ndarray
    rho: np.ndarray
    at_boundary: np.ndarray
    in_null_space: np.ndarray
    penalty_set: tuple[str, ...]
    search: DaySearch
    in_choice: np.ndarray
    grid_cells: np.ndarray
    set_aside: dict[int, str]
    why_not_fitted: dict[int, str]
    silent_epochs: dict[int, dict[str, int]]
    cell_terms_left_out: dict[int, dict[str, str]]
    settings: sf.VisitRateSettings
    rows_dropped: dict[str, int]
    sessions: list[tuple]
    n_rows: int
    n_visits: int
    n_spikes: np.ndarray
    collinearity: dict | None = None

    @property
    def kept(self) -> np.ndarray:
        """True for a cell whose fit converged, shape ``(B,)``."""
        return np.array([s == newton.CONVERGED for s in self.status])

    def why_term_no_value(self, b: int, keys: Sequence[str]) -> str:
        """The ``why_no_value`` entry of a reading of cell position ``b`` that
        reads the terms ``keys`` (term keys): ``term left out`` for the first
        of them out of the cell's fit (:attr:`cell_terms_left_out`), else
        empty."""
        own = self.cell_terms_left_out.get(int(self.cell_ids[b]), {})
        for key in keys:
            if key in own:
                return sf.no_value(sf.TERM_LEFT_OUT, f"{key}: {own[key]}")
        return ""

    def why_no_value(self, b: int) -> str:
        """The ``why_no_value`` entry of cell position ``b`` (empty for a kept
        fit)."""
        if self.status[b] == newton.CONVERGED:
            return ""
        return sf.no_value(sf.FIT_NOT_KEPT, self.why_not_kept(b))

    def why_not_kept(self, b: int) -> str:
        """Why cell position ``b``'s fit is not kept: its status and its
        cause (``"<status>; <cause>"``), the cause the reason it was not
        fitted, else why it was set aside, else, for a smoothness search that
        did not converge, the search's reason; the status alone without a
        cause."""
        cell = int(self.cell_ids[b])
        cause = (
            self.why_not_fitted.get(cell)
            or self.set_aside.get(cell)
            or (self.search.reason[b] if self.status[b] == SEARCH_NOT_CONVERGED else "")
        )
        return self.status[b] + (f"; {cause}" if cause else "")

    def penalties_of(self, b: int) -> dict[str, dict]:
        """Cell position ``b``'s penalty entries by block name, in the shared
        record's vocabulary."""
        chosen_by = (
            "REML of the cell alone"
            if self.search.choice == PER_CELL
            else "REML pooled over the day's cells"
        )
        out = {}
        for j, name in enumerate(self.design.block_names):
            entry = {"set": self.penalty_set[j], "log_penalty": float(self.rho[b, j])}
            if self.penalty_set[j] == PenaltySet.REML:
                entry |= {
                    "at_boundary": bool(self.at_boundary[b, j]),
                    "in_null_space": bool(self.in_null_space[b, j]),
                    "search": self.search.start,
                    "chosen_by": chosen_by,
                }
            out[name] = entry
        return out

    def records(self) -> list[FitRecord]:
        """One ``FitRecord`` per cell, in the shared record's vocabulary
        (``kind`` :data:`KIND`, the cell's id and its search in
        ``model_settings``): ``model_settings["terms_left_out"]`` holds the
        terms (term keys) left out of the day's design or out of the cell's
        fit, a term with a piece left out among them; ``left_out`` the pieces
        left out of the day's design (design names); ``collinearity`` the
        day's (:attr:`collinearity`'s ``terms``, the same in every cell's
        record; empty when not measured), with its ``pairs`` and
        :data:`COLLINEARITY_RULE` in ``model_settings``."""
        d = self.design
        left = {name: Removed.SUPPORT for name, reason in d.left_out.items() if reason}
        measured = self.collinearity or {}
        noted = (
            {
                "collinearity_rule": COLLINEARITY_RULE,
                "collinearity_pairs": dict(measured["pairs"]),
            }
            if measured
            else {}
        )
        out = []
        for b, cell in enumerate(self.cell_ids.tolist()):
            out.append(
                FitRecord(
                    model=self.model.name,
                    kind=KIND,
                    animal=self.day[0],
                    session_date=self.day[1],
                    epoch="",
                    likelihood="poisson",
                    n_rows=self.n_rows,
                    n_units=self.n_visits,
                    n_events=float(self.n_spikes[b]),
                    cohort_counts={"rows_dropped": dict(self.rows_dropped)},
                    coef_names=list(d.coef_names),
                    coef=self.beta[b].tolist(),
                    vcov=self.covariance[b].tolist(),
                    log_penalty=self.penalties_of(b),
                    edf={k: float(v[b]) for k, v in self.edf.items()},
                    status=self.status[b],
                    newton_decrement=float(self.newton_decrement[b]),
                    n_iter=int(self.n_iter[b]),
                    left_out=dict(left),
                    left_out_round={},
                    support=dict(d.support),
                    collinearity=dict(measured.get("terms", {})),
                    basis={},
                    standardization=d.pooled.standardization_record(),
                    table_sha256={},
                    no_fit="",
                    fit_by="day",
                    sessions=[
                        dict(zip(SESSION_COLUMNS, key, strict=True))
                        for key in self.sessions
                    ],
                    model_settings={
                        "cell_id": cell,
                        "layer": self.model.layer,
                        "terms": list(self.model.terms),
                        # by term key (``series_form.term_left_out``): a
                        # term with a piece left out is left out; the pieces
                        # are in ``left_out`` by design name
                        "terms_left_out": dict(d.terms_left_out)
                        | dict(self.cell_terms_left_out.get(cell, {})),
                        "why_not_fitted": self.why_not_fitted.get(cell, ""),
                        "silent_epochs": dict(self.silent_epochs.get(cell, {})),
                        "search": self.search.record(b),
                        **noted,
                    },
                )
            )
        return out


def _per_cell_values(
    given: Mapping[str, float | np.ndarray], n_cells: int
) -> dict[str, np.ndarray]:
    """Each given block's log penalty as one value per cell, shape
    ``(n_cells,)``.

    Raises
    ------
    ValueError
        If a value is neither one number nor one per cell.
    """
    out = {}
    for name, value in given.items():
        v = np.asarray(value, dtype=float)
        if v.ndim == 0:
            v = np.full(n_cells, float(v))
        if v.shape != (n_cells,):
            raise ValueError(
                f"log penalty of {name!r} of shape {v.shape}: one number, or one "
                f"per cell of the day ({n_cells})"
            )
        out[name] = v
    return out


def _parent_rows(parent: DayFit, design: DayDesign, cell_ids: np.ndarray) -> np.ndarray:
    """Each cell's log penalties of the parent's REML blocks that the design
    shares (by block name), NaN elsewhere, shape ``(B, n_blocks)``; the cells
    matched by id."""
    out = np.full((cell_ids.size, len(design.blocks)), np.nan)
    row_of = {int(c): i for i, c in enumerate(parent.cell_ids.tolist())}
    for j, name in enumerate(design.block_names):
        if name not in parent.design.block_names:
            continue
        k = parent.design.block_names.index(name)
        if parent.penalty_set[k] != PenaltySet.REML:
            continue
        for b, cell in enumerate(cell_ids.tolist()):
            if cell in row_of:
                out[b, j] = parent.rho[row_of[cell], k]
    return out


def fit_day(
    model: str | MpfcModel,
    prepared: PreparedDay,
    *,
    log_penalties: Mapping[str, float | np.ndarray] | None = None,
    parent: DayFit | None = None,
    choice: str = PER_CELL,
    search: str = INTERLEAVED_SEARCH,
    finish: bool = False,
    control: InterleavedControl | None = None,
    grid_subset: int | None = GRID_SUBSET,
    first_start: str = INITIAL_START,
    response_chunk: int | None = None,
    row_chunk: int | None = None,
    keep: KeptChunks | None = None,
) -> DayFit:
    """Fit one model to every cell of a day.

    The free blocks' log penalties (the curves, the kernels, the own history)
    are chosen by REML: by each cell for itself (``choice=PER_CELL``, the
    default; ``response_search.select_response_penalties(choice="per_response")``),
    or pooled over the day's cells (``choice=POOLED``), the weak priors
    held. With every free block given (``log_penalties``, or the settings'
    ``held_log_penalties``), the cells are fitted there, for a fold or a
    rerun: at one vector for every cell (``responses.fit_responses``) or at
    each cell's own (``per_response.fit_each_response``).

    Where the search starts, :data:`PER_CELL`: from the settings'
    ``start_log_penalties`` (``"warm start"``); else from ``parent``, the
    parent model's fit of the same day: each cell from its own log penalties
    there for the blocks the two share (``"parent start"``); else at mgcv's
    starting values (``"initial start"``); a block with no value from either
    starts at that cell's mgcv starting value. :data:`POOLED`: from the
    settings' start, else the parent's (the day's one vector), the other free
    blocks at their design start; else mgcv's starting values pooled over the
    cells (``first_start="initial"``) or the grid on ``grid_subset`` cells
    (``first_start="grid"``). A cell whose own columns are zero on every row
    is not given to the fitter (a model with the own history): it is kept
    with the status ``"design not identified"`` and its reason.

    Parameters
    ----------
    model : str or MpfcModel
    prepared : PreparedDay
    log_penalties : mapping of str to float or np.ndarray, optional
        Block name (:attr:`DayDesign.block_names`) -> a log penalty held
        there, one number for every cell or one per cell of the day (shape
        ``(n_cells,)``, the order of the day's cells); merged over the
        settings' ``held_log_penalties``. Per-cell values for some blocks
        with other blocks free are refused (the fitter holds a block at one
        value).
    parent : DayFit, optional
        The fit of this model's parent on the same day (the table's parent
        order is the order of a day's fits), with the same ``choice``.
    choice : {"per_response", "pooled"}
        :data:`PER_CELL` or :data:`POOLED`.
    search : {"nested", "interleaved"}
        As ``response_search.select_response_penalties``. The default is the
        interleaved iteration alone, the search of mgcv's ``bam`` (the
        project lead's decision M18); the exact search after it (``finish``)
        and the nested search, mgcv's ``gam``, are one setting away. The
        interleaved search needs a start: under :data:`POOLED`,
        without a warm or parent start, it starts at mgcv's starting values
        whatever ``first_start`` says.
    finish : bool
        With ``search="interleaved"``: False (the default) takes the
        interleaved answer alone; True runs the exact search from it.
    control : InterleavedControl, optional
        The interleaved iteration's settings.
    grid_subset : int or None
        :data:`POOLED` with the grid: the cells the grid is evaluated on;
        None: every cell. Not read under :data:`PER_CELL`.
    first_start : {"grid", "initial"}
        :data:`POOLED` without a parent or a warm start: mgcv's starting
        values pooled over the cells (``"initial"``) or the grid. Not read
        under :data:`PER_CELL`, which starts each cell at its own mgcv
        starting values.
    response_chunk, row_chunk : int, optional
        As ``responses.fit_responses``.
    keep : KeptChunks, optional
        As ``responses.fit_responses``.

    Returns
    -------
    DayFit

    Raises
    ------
    ValueError
        For a block given that the design lacks, a held value of the wrong
        shape or not allowed, per-cell held values beside free blocks or
        under :data:`POOLED`, a parent of another day or choice, an unknown
        ``choice``, ``search`` or ``first_start``; and as the fitter.
    """
    if choice not in (PER_CELL, POOLED):
        raise ValueError(f"choice must be {PER_CELL!r} or {POOLED!r}, not {choice!r}")
    if search not in (NESTED_SEARCH, INTERLEAVED_SEARCH):
        raise ValueError(
            f"search must be {NESTED_SEARCH!r} or {INTERLEAVED_SEARCH!r}, not {search!r}"
        )
    if first_start not in ("grid", INITIAL_START):
        raise ValueError(f"first_start must be 'grid' or {INITIAL_START!r}")
    design = build_day_design(model, prepared)
    settings = prepared.settings
    cell_ids = prepared.cells[mr.CELL].to_numpy(dtype=np.int64)
    B, P, m = len(cell_ids), design.n_columns, len(design.blocks)
    given = dict(settings.held_log_penalties or {}) | dict(log_penalties or {})
    unknown = sorted(set(given) - set(design.block_names))
    if unknown:
        raise ValueError(f"log penalties of blocks not in the design: {unknown}")
    given_rows = _per_cell_values(given, B)
    if parent is not None:
        if parent.day != prepared.day:
            raise ValueError(f"the parent's fit is of {parent.day}, not {prepared.day}")
        if parent.search.choice != choice:
            raise ValueError(
                f"the parent's fit chose by {parent.search.choice!r}, this fit by "
                f"{choice!r}"
            )
    start_given = dict(settings.start_log_penalties or {})
    held = design.held.copy()
    penalty_set = [PenaltySet.FIXED if h else PenaltySet.REML for h in held]
    rho0 = np.tile(design.log_penalties, (B, 1))
    for j, name in enumerate(design.block_names):
        if name in given_rows:
            rho0[:, j], held[j] = given_rows[name], True
            penalty_set[j] = PenaltySet.HELD
    why_not_fitted: dict[int, str] = {}
    status = [newton.NOT_IDENTIFIED] * B
    silent = _silent_epochs(prepared)
    no_spike = silent.all(axis=1)
    for b in np.flatnonzero(no_spike):
        why_not_fitted[int(cell_ids[b])] = NO_SPIKE
        status[b] = newton.NO_FINITE_MAXIMUM
    fitted = np.flatnonzero(~no_spike)
    own = prepared.own_history(design.own_constraint) if design.n_own else None
    if own is not None:
        zero = own.zero_on_every_row() & ~no_spike
        for b in np.flatnonzero(zero):
            why_not_fitted[int(cell_ids[b])] = OWN_ZERO
        fitted = np.flatnonzero(~zero & ~no_spike)
    silent_epochs = {
        int(cell_ids[b]): {
            "/".join(prepared.sessions[e]): int(np.sum(prepared.session_index == e))
            for e in np.flatnonzero(silent[b])
        }
        for b in fitted.tolist()
        if silent[b].any()
    }
    inactive = _inactive_epochs(design, prepared, silent[fitted])
    beta = np.full((B, P), np.nan)
    covariance = np.full((B, P, P), np.nan)
    n_iter = np.zeros(B, dtype=int)
    decrement = np.full(B, np.nan)
    edf_blocks = np.full((B, m), np.nan)
    Y = prepared.counts.T
    own_block = None
    if own is not None:

        def own_block(indices: np.ndarray) -> np.ndarray:
            return own(fitted[indices])

    rho = np.full((B, m), np.nan)
    at_boundary = np.zeros((B, m), dtype=bool)
    in_null_space = np.zeros((B, m), dtype=bool)
    in_choice = np.zeros(0, dtype=int)
    grid_cells = np.zeros(0, dtype=int)
    set_aside: dict[int, str] = {}
    day_search = DaySearch(
        choice=choice,
        method="none",
        finish=True,
        start="none",
        converged=np.zeros(B, dtype=bool),
        reason=tuple(why_not_fitted.get(int(c), "") for c in cell_ids.tolist()),
        n_steps=np.zeros(B, dtype=int),
        n_evaluations=np.zeros(B, dtype=int),
        n_rounds=0,
        interleaved_stop=("",) * B,
        n_iterations=np.zeros(B, dtype=int),
    )
    common = {
        "own_block": own_block,
        "n_own": design.n_own,
        "response_chunk": response_chunk,
        "row_chunk": row_chunk,
        "keep": keep,
        "inactive": inactive,
    }
    if fitted.size:
        not_converged = np.zeros(fitted.size, dtype=bool)
        Y_fit = Y[fitted]
        lik = Poisson()
        rows_fit = rho0[fitted]
        per_cell_held = [
            j for j in np.flatnonzero(held) if np.ptp(rows_fit[:, j]) > 0.0
        ]
        if per_cell_held and not held.all():
            raise ValueError(
                "per-cell held log penalties of "
                f"{[design.block_names[j] for j in per_cell_held]} beside free "
                "blocks: give every free block, or one value per block"
            )
        if held.all():
            if per_cell_held:
                fits = fit_each_response(
                    lik,
                    design.X,
                    Y_fit,
                    prepared.offset,
                    design.blocks,
                    rows_fit,
                    **common,
                )
            else:
                fits = fit_responses(
                    lik,
                    design.X,
                    Y_fit,
                    prepared.offset,
                    design.blocks,
                    rows_fit[0],
                    **common,
                )
            in_choice = fitted.copy()
            rho[fitted] = rows_fit
        else:
            held_map = {j: float(rows_fit[0, j]) for j in np.flatnonzero(held)}
            if choice == PER_CELL:
                start, label = _per_cell_start(
                    design, held, start_given, parent, cell_ids[fitted]
                )
                found = select_response_penalties(
                    lik,
                    design.X,
                    Y_fit,
                    prepared.offset,
                    design.blocks,
                    held=held_map or None,
                    start=start,
                    search=search,
                    finish=finish,
                    control=control,
                    choice=PER_RESPONSE_CHOICE,
                    **common,
                )
                fits = found.responses
                rho[fitted] = found.rho
                at_boundary[fitted] = np.asarray(found.at_boundary, dtype=bool) & ~held
                in_null_space[fitted] = found.in_null_space & ~held
                in_choice = fitted[found.in_choice]
                day_search = _per_cell_search(
                    day_search, found, fitted, label, search, finish
                )
                # a cell whose own search did not converge is not read as an
                # estimate (a set-aside cell has no search and keeps its
                # Newton status)
                not_converged = ~np.asarray(found.converged, dtype=bool)
                not_converged[found.set_aside] = False
                for i, why in zip(
                    found.set_aside.tolist(), found.set_aside_reasons, strict=True
                ):
                    set_aside[int(cell_ids[fitted[i]])] = f"{why}: no search"
            else:
                found, label = _pooled_fit(
                    lik,
                    design,
                    prepared,
                    Y_fit,
                    rows_fit[0],
                    held=held,
                    held_map=held_map,
                    start_given=start_given,
                    parent=parent,
                    grid_subset=grid_subset,
                    first_start=first_start,
                    search=search,
                    finish=finish,
                    control=control,
                    common=common,
                )
                fits = found.responses
                rho[:] = found.rho
                at_boundary[:] = np.asarray(found.at_boundary, dtype=bool) & ~held
                in_null_space[:] = found.in_null_space & ~held
                grid_cells = fitted[found.grid_responses]
                in_choice = fitted[found.in_choice]
                day_search = _pooled_search(
                    day_search, found, fitted, label, search, finish
                )
                for i, why in zip(
                    found.set_aside.tolist(), found.set_aside_reasons, strict=True
                ):
                    set_aside[int(cell_ids[fitted[i]])] = (
                        f"{why}: left out of the choice"
                    )
        for i, b in enumerate(fitted.tolist()):
            fit = fits.fits[i]
            beta[b] = fit.beta
            status[b] = fit.status
            n_iter[b] = fit.n_iter
            decrement[b] = fit.newton_decrement
            if fit.converged and not not_converged[i]:
                covariance[b] = fits.covariance[i]
                edf_blocks[b] = fits.edf[i]
            else:
                beta[b] = np.nan
                if fit.converged:
                    status[b] = SEARCH_NOT_CONVERGED
            if fit.status == newton.NO_FINITE_MAXIMUM and fit.running_away.size:
                running = ", ".join(design.coef_names[j] for j in fit.running_away)
                cell = int(cell_ids[b])
                set_aside[cell] = "; ".join(
                    filter(None, (set_aside.get(cell), f"running away: {running}"))
                )
    if held.all() and choice == POOLED:
        rho[:] = rho0  # the given values, on every row as the pooled choice's
    # a kernel with no row of a cell's fit in its reach: out of that cell's
    # fit (its columns stay in the fitter's design, held at zero by their
    # penalty alone, which leaves the cell's other coefficients as they are
    # without them; the fitter refuses an inactive penalized column)
    cell_terms_left_out: dict[int, dict[str, str]] = {}
    without = _kernels_without_data(design, prepared, silent)
    for b in fitted.tolist():
        for key in without.get(b, []):
            cell_terms_left_out.setdefault(int(cell_ids[b]), {})[key] = (
                KERNEL_ZERO_ON_CELL_ROWS
            )
            cols = design.term_columns[key]
            beta[b, cols] = np.nan
            covariance[b][cols, :] = np.nan
            covariance[b][:, cols] = np.nan
            for j in np.flatnonzero(np.array(design.block_terms) == key):
                edf_blocks[b, j] = rho[b, j] = np.nan
                at_boundary[b, j] = in_null_space[b, j] = False
    edf: dict[str, np.ndarray] = {}
    for j, key in enumerate(design.block_terms):
        edf[key] = edf.get(key, np.zeros(B)) + edf_blocks[:, j]
    # the baselines in each cell's fit: a silent epoch's is not (every kept
    # epoch has its baseline in the design)
    n_session = design.term_columns[SESSION_KEY].size - silent.sum(axis=1)
    kept = np.array([s == newton.CONVERGED for s in status])
    edf[SESSION_KEY] = np.where(kept, n_session, np.nan)
    return DayFit(
        model=design.model,
        day=prepared.day,
        cell_ids=cell_ids,
        design=design,
        beta=beta,
        covariance=covariance,
        status=tuple(str(s) for s in status),
        edf=edf,
        n_iter=n_iter,
        newton_decrement=decrement,
        rho=rho,
        at_boundary=at_boundary,
        in_null_space=in_null_space,
        penalty_set=tuple(str(s) for s in penalty_set),
        search=day_search,
        in_choice=in_choice,
        grid_cells=grid_cells,
        set_aside=set_aside,
        why_not_fitted=why_not_fitted,
        silent_epochs=silent_epochs,
        cell_terms_left_out=cell_terms_left_out,
        settings=settings,
        rows_dropped=dict(prepared.rows_dropped),
        sessions=list(prepared.sessions),
        n_rows=len(prepared.rows),
        n_visits=int(prepared.unit.max() + 1) if prepared.unit.size else 0,
        n_spikes=prepared.counts.sum(axis=0, dtype=np.int64),
    )


def _per_cell_start(
    design: DayDesign,
    held: np.ndarray,
    start_given: Mapping[str, float],
    parent: DayFit | None,
    cell_ids: np.ndarray,
) -> tuple[np.ndarray | str, str]:
    """The per-cell search's start (``"initial"``, or one row per fitted cell
    with NaN where that cell's mgcv starting value is taken) and its label."""
    if start_given:
        start = np.full((cell_ids.size, len(design.blocks)), np.nan)
        for j, name in enumerate(design.block_names):
            if name in start_given and not held[j]:
                start[:, j] = float(start_given[name])
        return start, "warm start"
    if parent is not None:
        start = _parent_rows(parent, design, cell_ids)
        start[:, held] = np.nan
        return start, "parent start"
    return INITIAL_START, "initial start"


def _per_cell_search(
    none: DaySearch,
    found,
    fitted: np.ndarray,
    label: str,
    search: str,
    finish: bool,
) -> DaySearch:
    """The day's search from a ``per_response.PerResponseFit`` of the cells
    ``fitted``; the other cells keep their entries of ``none``."""
    converged = none.converged.copy()
    converged[fitted] = found.converged
    reason = list(none.reason)
    for i, b in enumerate(fitted.tolist()):
        reason[b] = found.reason[i] or ""
    n_steps, n_evaluations = none.n_steps.copy(), none.n_evaluations.copy()
    n_steps[fitted] = found.n_steps
    n_evaluations[fitted] = found.n_evaluations
    stop, n_iterations = list(none.interleaved_stop), none.n_iterations.copy()
    if found.interleaved is not None:
        for i, b in enumerate(fitted.tolist()):
            stop[b] = found.interleaved.stop[i]
        n_iterations[fitted] = found.interleaved.n_iterations
    return dataclasses.replace(
        none,
        method=search,
        finish=bool(finish) if search == INTERLEAVED_SEARCH else True,
        start=label,
        converged=converged,
        reason=tuple(reason),
        n_steps=n_steps,
        n_evaluations=n_evaluations,
        n_rounds=int(found.n_rounds),
        interleaved_stop=tuple(stop),
        n_iterations=n_iterations,
    )


def _pooled_fit(
    lik: Poisson,
    design: DayDesign,
    prepared: PreparedDay,
    Y_fit: np.ndarray,
    rho0: np.ndarray,
    *,
    held: np.ndarray,
    held_map: dict[int, float],
    start_given: Mapping[str, float],
    parent: DayFit | None,
    grid_subset: int | None,
    first_start: str,
    search: str,
    finish: bool,
    control: InterleavedControl | None,
    common: dict,
):
    """The pooled choice (``response_search.select_response_penalties``) and the
    label of its start: the settings' start (``"warm start"``), else the
    parent's day value of each free block it has (``"parent start"``), each
    other block at ``rho0``; without either, mgcv's starting values pooled
    over the cells, or the grid."""
    given, label = dict(start_given), "warm start"
    if not given and parent is not None:
        given = {
            name: float(np.nanmax(parent.rho[:, j]))
            for j, name in enumerate(parent.design.block_names)
            if parent.penalty_set[j] == PenaltySet.REML
            and np.isfinite(parent.rho[:, j]).any()
        }
        label = "parent start"
    free = [
        j for j, name in enumerate(design.block_names) if name in given and not held[j]
    ]
    start: np.ndarray | str | None = None
    if start_given or free:
        start = rho0.copy()
        for j in free:
            start[j] = float(given[design.block_names[j]])
    elif first_start == INITIAL_START or search == INTERLEAVED_SEARCH:
        start, label = INITIAL_START, "initial start"
    found = select_response_penalties(
        lik,
        design.X,
        Y_fit,
        prepared.offset,
        design.blocks,
        held=held_map or None,
        start=start,
        grid_subset=grid_subset,
        search=search,
        finish=finish,
        control=control,
        **common,
    )
    if start is None:
        label = "grid"
        if found.grid_responses.size < found.in_choice.size:
            label = "grid on a subset"
    return found, label


def _pooled_search(
    none: DaySearch,
    found,
    fitted: np.ndarray,
    label: str,
    search: str,
    finish: bool,
) -> DaySearch:
    """The day's search from a ``responses.PooledResponseFit``: the day's
    search on every cell of the choice; the other cells keep their entries
    of ``none``."""
    kept = fitted[found.in_choice]
    converged, n_steps = none.converged.copy(), none.n_steps.copy()
    converged[kept] = True
    n_steps[kept] = int(found.n_outer_steps)
    stop, n_iterations = list(none.interleaved_stop), none.n_iterations.copy()
    if found.interleaved is not None:
        for b in kept.tolist():
            stop[b] = found.interleaved.stop
        n_iterations[kept] = int(found.interleaved.n_iterations)
    return dataclasses.replace(
        none,
        method=search,
        finish=bool(finish) if search == INTERLEAVED_SEARCH else True,
        start=label,
        converged=converged,
        n_steps=n_steps,
        n_evaluations=np.full_like(none.n_evaluations, -1),
        n_rounds=int(found.n_outer_steps),
        interleaved_stop=tuple(stop),
        n_iterations=n_iterations,
    )
