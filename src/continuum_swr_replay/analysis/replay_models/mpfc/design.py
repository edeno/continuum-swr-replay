"""The mPFC series' design of a recording day and model.

A day is made ready once (:func:`prepare_day`) and its design built for each
model (:func:`build_day_design`). Hundreds of cells share one design: the
shared columns (the epochs' baselines, the visit's curves and levels, the
event kernels, :func:`kernel_columns`) are built once for a day and model;
each cell has a block of its own, its own spike history
(:class:`OwnHistory`), made for a chunk of cells at a time. The terms and
the table of models are in ``models``.

**The support rule** reads the design only, with the visits as the units
(``regression.support``, ``MIN_UNITS``): an epoch whose baseline copy fails
loses its rows in every model of the day (:func:`prepare_day`); a simple term
or curve that fails is left out of the day's design; a kernel passes when
``MIN_UNITS`` visits have a row in reach of one of its events and as many a
row out of reach (a weighted kernel: a row where the summed centered weights
are below zero and one where they are above). An arm of a place-difference
term (``models.PlaceTerm``) passes by the unweighted rule on the rows its
share reaches (a row with a summed share above zero and one with none); an
arm that fails is left out of the term, which is built over the arms that
remain (recorded in :attr:`DayDesign.kernel_counts`, ``in_term``), and the
term is left out with fewer than two. A term left out is recorded
with its reason and has no reading. No spike count is read by the rule, and
no cell is left out for few spikes. A kernel whose columns are zero on every
row of one cell's fit (its events reach only epochs in which the cell is
silent) is out of that cell's fit only (``fit.DayFit.cell_terms_left_out``).

**Choices of the author that change what a model is** (not settled by the
lead; each is a setting a later decision can change; the choices of the fit
are in ``fit``):

- the lag of a kernel is measured from the event's start to the row's
  center (the clocks of a row are at its center too), not to its left edge;
- an event's kernel reaches every row of its epoch within the half-width,
  rows of another visit among them, not only the rows of its own visit;
- a weighted kernel's centering is over the day's events of the set that
  reach a kept row (not per epoch), and its weight is not divided by an SD;
- an event of ``E_swr@lfp`` with no matched ripple start is left out of that
  kernel (counted), not placed at its own start.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.event_definition.analysis_rules import (
    analysis_rules,
)
from continuum_swr_replay.analysis.regression.collinearity import concurvity, vif
from continuum_swr_replay.analysis.regression.design import (
    Design,
    DesignCache,
    build_design,
)
from continuum_swr_replay.analysis.regression.reml import PenaltyBlock
from continuum_swr_replay.analysis.regression.runtime import float64_kernel, in_float64
from continuum_swr_replay.analysis.regression.support import (
    MIN_UNITS,
    Removed,
    Support,
    binary_support,
    design_support,
)
from continuum_swr_replay.analysis.regression.terms import (
    INTERCEPT,
    term_name,
)
from continuum_swr_replay.columns import require_columns
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

from .. import series_form as sf
from . import rows as mr
from .models import (
    KERNEL_HALF_WIDTH_S,
    NULL_SPACE_SUFFIX,
    OWN_AXIS_CONSTANT_S,
    OWN_KEY,
    OWN_MAX_LAG_S,
    SESSION_KEY,
    SHARE_WEIGHTS,
    START_LOG_PENALTY,
    STEP_TOLERANCE,
    TERMS,
    WEIGHTS,
    WELL_COLUMNS,
    KernelTerm,
    MpfcModel,
    OwnHistoryTerm,
    PlaceTerm,
    check_orthonormal,
    check_zero_at,
    checked_eigenbasis,
    checked_transform,
    default_settings,
    kernel_basis,
    kernel_key,
    model_of,
    own_basis,
    penalty_eigenbasis,
    place_contrast,
    place_key,
)

__all__ = [
    "COLLINEARITY_RULE",
    "DayDesign",
    "DayTransforms",
    "KernelColumns",
    "OwnHistory",
    "PreparedDay",
    "RowsAt",
    "build_day_design",
    "centered_weights",
    "design_at",
    "design_collinearity",
    "design_transforms",
    "epoch_slices",
    "kernel_columns",
    "kernel_pairs",
    "share_columns",
    "place_arms",
    "place_columns",
    "place_shares_left_out",
    "prepare_day",
]

# --- A day made ready ---------------------------------------------------------------


@dataclass(frozen=True)
class KernelColumns:
    """A kernel's columns on a day's rows (:func:`kernel_columns`).

    Attributes
    ----------
    values : np.ndarray, shape (n_rows, n_coef)
        Row ``j``'s columns: the sum over the set's events within the
        half-width of ``w_e B(lag) Z`` (``w_e`` 1, the centered weight, or an
        arm's share for an arm of a place-difference term).
    reach : np.ndarray, shape (n_rows,)
        The sum of ``w_e`` over those events (their number, unweighted).
    counts : dict
        ``n_events`` (the set's events of the day), ``n_without_start`` and
        ``n_without_weight`` (left out of this kernel), ``n_used``,
        ``n_reaching_a_row``, ``n_pairs`` (row, event pairs), for a weighted
        kernel ``weight_mean`` (the centering constant), and for an arm's
        share columns (:func:`share_columns`) ``share_sum``: the summed share
        over the events that reach a row.
    """

    values: np.ndarray
    reach: np.ndarray
    counts: dict


def epoch_slices(rows: pd.DataFrame) -> dict[tuple, slice]:
    """Each epoch's rows, which lie together in time order.

    Raises
    ------
    ValueError
        If an epoch's rows do not lie together or are not in time order.
    """
    sessions, codes = mr.epoch_codes(rows)
    if not codes.size:
        return {}
    same = codes[1:] == codes[:-1]
    starts = np.r_[0, np.flatnonzero(~same) + 1]
    if starts.size != len(sessions):
        seen: set[int] = set()
        for c in codes[starts].tolist():
            if c in seen:
                key = sessions[c]
                raise ValueError(f"the rows of {'/'.join(key)} do not lie together")
            seen.add(c)
    time = rows["bin_start_s"].to_numpy(dtype=float)
    if np.any((np.diff(time) <= 0) & same):
        raise ValueError("an epoch's rows are not in time order")
    stops = np.r_[starts[1:], codes.size]
    return {
        sessions[c]: slice(int(a), int(b))
        for c, a, b in zip(codes[starts].tolist(), starts, stops, strict=True)
    }


def kernel_pairs(
    rows: pd.DataFrame,
    events: pd.DataFrame,
    starts: np.ndarray,
    *,
    slices: Mapping[tuple, slice] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The (row, event) pairs within a kernel's reach: the rows of the event's
    epoch whose center lies strictly within :data:`KERNEL_HALF_WIDTH_S` of
    the event's start. The one rule of which rows an event reaches, read by
    the model's design (:func:`kernel_columns`), the simulation's planted
    truth, the observed rates and the folds' boundary counts.

    Parameters
    ----------
    rows : pd.DataFrame
        The session columns, ``bin_start_s`` and ``bin_end_s``; each epoch's
        rows together, in time order.
    events : pd.DataFrame
        The session columns (each event's epoch).
    starts : np.ndarray, shape (n_events,)
        Each event's start (s); an event with no finite start reaches no
        row.
    slices : mapping of tuple to slice, optional
        Each epoch's rows (``epoch_slices`` of ``rows``), when the caller
        has them; made from ``rows`` when None.

    Returns
    -------
    row, event : np.ndarray of int, shape (n_pairs,)
        In the order of the epochs' rows, then of the events, then of the
        rows.
    lag : np.ndarray, shape (n_pairs,)
        The row's center less the event's start (s).

    Raises
    ------
    ValueError
        If an epoch's rows do not lie together or are not in time order.
    """
    slices = epoch_slices(rows) if slices is None else slices
    center = mr.row_centers(rows)
    starts = np.asarray(starts, dtype=float)
    epoch = mr.event_epochs(events, list(slices))
    h = KERNEL_HALF_WIDTH_S
    row_parts, event_parts = [], []
    for k, s in enumerate(slices.values()):
        es = np.flatnonzero((epoch == k) & np.isfinite(starts))
        t = center[s]
        lo = s.start + np.searchsorted(t, starts[es] - h, side="right")
        hi = s.start + np.searchsorted(t, starts[es] + h, side="left")
        width = hi - lo
        within = np.arange(width.sum()) - np.repeat(np.cumsum(width) - width, width)
        row_parts.append(np.repeat(lo, width) + within)
        event_parts.append(np.repeat(es, width))
    if not row_parts:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, np.zeros(0)
    row = np.concatenate(row_parts).astype(np.int64)
    event = np.concatenate(event_parts).astype(np.int64)
    return row, event, center[row] - starts[event]


def centered_weights(
    events: pd.DataFrame,
    term: KernelTerm,
    weight_mean: float | None = None,
    *,
    rows: pd.DataFrame | None = None,
    slices: Mapping[tuple, slice] | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Each event's ``w_e`` in a kernel: the one rule of a weighted kernel's
    centering, read by the model (:func:`kernel_columns`), the simulation's
    planted truth and the folds' training fits.

    An event is in the kernel when its start (``term.start_column``) is
    finite and, for a weighted kernel, its weight too. Unweighted, ``w_e`` is
    1. Weighted, ``w_e`` is the weight less the centering constant: the mean
    of the weight over the events in the kernel that reach at least one of
    ``rows`` (:func:`kernel_pairs`: the events the kernel's columns on those
    rows are built from), or ``weight_mean``; every ``w_e`` is 0 when the
    weights in the kernel are all equal, when no event is in it, or when the
    constant is not finite.

    Parameters
    ----------
    events : pd.DataFrame
        The set's events: the session columns, the term's start column and,
        for a weighted kernel, its weight.
    term : KernelTerm
    weight_mean : float, optional
        The centering constant, given.
    rows : pd.DataFrame, optional
        The rows the kernel is built on (``kernel_pairs``' columns); needed
        for a weighted kernel without ``weight_mean``.
    slices : mapping of tuple to slice, optional
        Each epoch's rows of ``rows``, when the caller has them.

    Returns
    -------
    weight : np.ndarray, shape (n_events,)
        ``w_e``; 0 for an event not in the kernel.
    use : np.ndarray of bool, shape (n_events,)
        The events in the kernel.
    mean : float
        The centering constant (NaN unweighted, and with no event to take a
        mean over).

    Raises
    ------
    ValueError
        For a weighted kernel with neither ``weight_mean`` nor ``rows``.
    """
    start = events[term.start_column].to_numpy(dtype=float)
    use = np.isfinite(start)
    if term.weight is None:
        return np.where(use, 1.0, 0.0), use, np.nan
    m = pd.to_numeric(events[term.weight], errors="coerce").to_numpy(dtype=float)
    use &= np.isfinite(m)
    if weight_mean is not None:
        mean = float(weight_mean)
    elif rows is None:
        raise ValueError(
            f"the centering of {term.name} needs the rows it is built on, or its "
            "constant"
        )
    else:
        _, event, _ = kernel_pairs(
            rows, events, np.where(use, start, np.nan), slices=slices
        )
        over = np.zeros(len(events), dtype=bool)
        over[event] = True
        mean = float(np.mean(m[over])) if over.any() else np.nan
    if not use.any() or np.ptp(m[use]) == 0 or not np.isfinite(mean):
        return np.zeros(len(events)), use, mean
    return np.where(use, m - mean, 0.0), use, mean


def kernel_columns(
    rows: pd.DataFrame,
    events: pd.DataFrame,
    term: KernelTerm,
    weight_mean: float | None = None,
    *,
    slices: Mapping[tuple, slice] | None = None,
    constraint: np.ndarray | None = None,
) -> KernelColumns:
    """A kernel's columns on the rows, built from the (row, event) pairs
    within the half-width: no array of rows by events by basis functions.

    Parameters
    ----------
    rows : pd.DataFrame
        The day's rows (``rows.DayRows.rows``): the session columns,
        ``bin_start_s`` and ``bin_end_s``; each epoch's rows together, in time
        order.
    events : pd.DataFrame
        The set's events of the day: the session columns, the term's start
        column and, for a weighted kernel, its weight.
    term : KernelTerm
    weight_mean : float, optional
        A weighted kernel's centering constant, given (the constant of the
        rows a fit was made on, applied unchanged to other rows); None: the
        mean of the weight over the events with a start and a weight that
        reach at least one of ``rows`` (:func:`centered_weights`). Not read
        for an unweighted kernel.
    slices : mapping of tuple to slice, optional
        Each epoch's rows, when the caller has them (:func:`kernel_pairs`).
    constraint : np.ndarray, optional
        A stored kernel constraint (``models.kernel_basis``), taken in place
        of the one computed.

    Returns
    -------
    KernelColumns
    """
    require_columns(rows, [*SESSION_COLUMNS, "bin_start_s", "bin_end_s"], "the rows")
    needed = [*SESSION_COLUMNS, term.start_column]
    if term.weight is not None:
        needed.append(term.weight)
    require_columns(events, needed, f"the events of {term.event_set}")
    start = events[term.start_column].to_numpy(dtype=float)
    weight, use, mean = centered_weights(
        events, term, weight_mean, rows=rows, slices=slices
    )
    extra = {} if term.weight is None else {"weight_mean": mean}
    return _weighted_columns(
        rows, events, start, weight, use, extra, slices, constraint
    )[0]


def _weighted_columns(
    rows: pd.DataFrame,
    events: pd.DataFrame,
    start: np.ndarray,
    weight: np.ndarray,
    use: np.ndarray,
    extra: dict,
    slices: Mapping[tuple, slice] | None,
    constraint: np.ndarray | None,
) -> tuple:
    """The columns of a kernel whose events ``use`` carry the weights
    ``weight`` (:func:`kernel_columns`, :func:`share_columns`), with the
    counts and ``extra`` among them (after ``n_without_weight``); also the
    events that reach a row."""
    basis, Z, _ = kernel_basis(constraint)
    n = len(rows)
    has_start = np.isfinite(start)
    counts: dict = {
        "n_events": int(len(events)),
        "n_without_start": int((~has_start).sum()),
        "n_without_weight": int((has_start & ~use).sum()),
        **extra,
    }
    counts["n_used"] = int(use.sum())
    row, event, lag = kernel_pairs(
        rows, events, np.where(use, start, np.nan), slices=slices
    )
    values = np.asarray(basis.sparse_design(lag) @ Z) * weight[event][:, None]
    out = np.column_stack(
        [np.bincount(row, weights=values[:, b], minlength=n) for b in range(Z.shape[1])]
    )
    reach = np.bincount(row, weights=weight[event], minlength=n)
    reaching = np.unique(event)
    counts["n_reaching_a_row"] = int(reaching.size)
    counts["n_pairs"] = int(row.size)
    return KernelColumns(out, reach, counts), reaching


def share_columns(
    rows: pd.DataFrame,
    events: pd.DataFrame,
    term: PlaceTerm,
    weight: str,
    *,
    slices: Mapping[tuple, slice] | None = None,
    constraint: np.ndarray | None = None,
) -> KernelColumns:
    """One arm's columns of a place-difference term: a kernel's columns on
    the rows with each event weighted by its share on the arm, not centered
    (an event with no start or no share is left out). Its counts carry
    ``share_sum``, the summed share over the events that reach a row.

    Parameters
    ----------
    rows, events : pd.DataFrame
        As :func:`kernel_columns`; the events carry ``weight``.
    term : PlaceTerm
    weight : str
        One of ``models.SHARE_WEIGHTS``.
    slices, constraint
        As :func:`kernel_columns`.

    Returns
    -------
    KernelColumns
    """
    require_columns(rows, [*SESSION_COLUMNS, "bin_start_s", "bin_end_s"], "the rows")
    require_columns(
        events,
        [*SESSION_COLUMNS, term.start_column, weight],
        f"the events of {term.event_set}",
    )
    start = events[term.start_column].to_numpy(dtype=float)
    share = pd.to_numeric(events[weight], errors="coerce").to_numpy(dtype=float)
    use = np.isfinite(start) & np.isfinite(share)
    w = np.where(use, share, 0.0)
    kc, reaching = _weighted_columns(
        rows, events, start, w, use, {}, slices, constraint
    )
    kc.counts["share_sum"] = float(w[reaching].sum())
    return kc


class OwnHistory:
    """Each cell's own-history columns on a day's rows, made on the device
    for a chunk of cells at a time (the ``own_block`` of ``responses``).

    The history support of an epoch is its rows and its lead-in bins
    (``rows.lead_in_bins``), laid out in time order, the epochs in the
    order of the rows. A run is a stretch of support bins of consecutive bins
    of one epoch. Row ``j`` (at support position ``p``) of cell ``b``'s block
    is ``sum_k y_b[p - k] G[k]`` over the lags ``k`` = 1 to ``K`` bins (``K``
    bins of length ``step`` span :data:`OWN_MAX_LAG_S`) with position ``p -
    k`` in ``p``'s run: the cell's spikes in the ``K`` bins of the epoch's
    time axis before the row, whatever those bins are (rows of the same piece
    or of another, or lead-in bins), and never a bin before the epoch's first
    (where the run starts). ``G[k]`` is the own basis at ``log(k step + c)``
    times its constraint. The support must hold, for every row at bin ``t``,
    the bins ``max(0, t - K)`` to ``t - 1``.

    The columns of a row do not depend on which other rows are rows: a row
    that is not among them is a lead-in bin with its counts
    (``rows.keep_rows``), so the rows of a fold read the day's spikes
    (:meth:`columns` at any rows).

    Parameters
    ----------
    rows : pd.DataFrame
        The rows (session columns, ``bin``, ``bin_start_s``, ``bin_end_s``,
        ``well_visit_id``), each epoch's together in time order.
    counts : np.ndarray, shape (n_rows, n_cells)
        The spike counts on the rows.
    lead_in : pd.DataFrame
        The lead-in bins (``rows.LEAD_IN_COLUMNS``), any order; none a
        row.
    lead_in_counts : np.ndarray, shape (n_lead_in, n_cells)
        The spike counts on the lead-in bins.

    Attributes
    ----------
    step : float
        The rows' median length (s).
    n_lags : int
        ``K``.
    row_position, lead_in_position : np.ndarray of int, shape (n_rows,), (n_lead_in,)
        Each row's and lead-in bin's position in the support.
    reach : np.ndarray of int32, shape (n_support,)
        Each support position's distance from its run's first position: lag
        ``k`` is read at position ``p`` when ``k <= reach[p]``.
    piece : np.ndarray of int, shape (n_rows,)
        Each row's piece among the rows (a run of rows of consecutive bins of
        one epoch and visit), for the readers of the rows' residuals.

    Raises
    ------
    ValueError
        If the rows' or the lead-in bins' lengths differ from the rows'
        median by more than 1 %, a lead-in bin is a row or listed twice, or a
        row's ``K`` bins before it (from the epoch's first bin) are not all in
        the support.
    """

    def __init__(
        self,
        rows: pd.DataFrame,
        counts: np.ndarray,
        lead_in: pd.DataFrame,
        lead_in_counts: np.ndarray,
    ) -> None:
        require_columns(
            rows,
            [*SESSION_COLUMNS, "bin", "bin_start_s", "bin_end_s", sf.UNIT],
            "the rows",
        )
        require_columns(lead_in, list(mr.LEAD_IN_COLUMNS), "the lead-in")
        counts = np.asarray(counts)
        lead_in_counts = np.asarray(lead_in_counts)
        if counts.ndim != 2 or counts.shape[0] != len(rows):
            raise ValueError(f"counts of shape {counts.shape} for {len(rows)} rows")
        if lead_in_counts.shape != (len(lead_in), counts.shape[1]):
            raise ValueError(
                f"lead-in counts of shape {lead_in_counts.shape} for "
                f"{len(lead_in)} bins and {counts.shape[1]} cells"
            )
        self.counts = counts
        self.lead_in_counts = lead_in_counts
        self.n_rows = len(rows)
        length = (rows["bin_end_s"] - rows["bin_start_s"]).to_numpy(dtype=float)
        step = float(np.median(length)) if length.size else 0.002
        lead_length = (lead_in["bin_end_s"] - lead_in["bin_start_s"]).to_numpy(
            dtype=float
        )
        for what, lengths in (("rows", length), ("lead-in bins", lead_length)):
            if np.any(np.abs(lengths - step) > STEP_TOLERANCE * step):
                raise ValueError(
                    f"the {what} are not of the rows' length: the lags need one step"
                )
        self.step = step
        self.n_lags = int(np.floor(OWN_MAX_LAG_S / step + 1e-9))
        basis, Z, _ = own_basis()
        self.G = _own_filter(basis, Z, self.n_lags, step)
        self.q = Z.shape[1]
        # the support in time order: by epoch (in the order of the rows) and bin
        keys = pd.concat(
            [rows[list(SESSION_COLUMNS)], lead_in[list(SESSION_COLUMNS)]],
            ignore_index=True,
        )
        _, epoch = mr.epoch_codes(keys)
        bins = np.r_[
            rows["bin"].to_numpy(dtype=np.int64),
            lead_in["bin"].to_numpy(dtype=np.int64),
        ]
        order = np.lexsort((bins, epoch))
        epoch_s, bins_s = epoch[order], bins[order]
        same = (epoch_s[1:] == epoch_s[:-1]) & (bins_s[1:] == bins_s[:-1])
        if same.any():
            raise ValueError("a bin of the support is listed twice (a row or lead-in)")
        position = np.empty(order.size, dtype=np.int64)
        position[order] = np.arange(order.size)
        self.row_position = position[: self.n_rows]
        self.lead_in_position = position[self.n_rows :]
        self.n_support = int(order.size)
        new_run = np.ones(order.size, dtype=bool)
        new_run[1:] = (epoch_s[1:] != epoch_s[:-1]) | (bins_s[1:] != bins_s[:-1] + 1)
        index = np.arange(order.size)
        run_start = np.maximum.accumulate(np.where(new_run, index, 0))
        self.reach = (index - run_start).astype(np.int32)
        row_bins = bins[: self.n_rows]
        short = self.reach[self.row_position] < np.minimum(self.n_lags, row_bins)
        if short.any():
            j = int(np.flatnonzero(short)[0])
            raise ValueError(
                f"{int(short.sum())} rows lack some of the {self.n_lags} bins before "
                f"them in the history support (the first: bin {int(row_bins[j])} of "
                f"{'/'.join(map(str, keys.iloc[j]))}): the day's lead-in is missing"
            )
        # the pieces of the rows: a new piece where the epoch, the visit or
        # the bin's succession breaks
        visit = rows[sf.UNIT].to_numpy(dtype=np.int64)
        row_epoch = epoch[: self.n_rows]
        new = np.ones(self.n_rows, dtype=bool)
        new[1:] = (
            (row_epoch[1:] != row_epoch[:-1])
            | (visit[1:] != visit[:-1])
            | (row_bins[1:] != row_bins[:-1] + 1)
        )
        self.piece = np.cumsum(new) - 1
        self._zero: np.ndarray | None = None

    def with_constraint(self, constraint: np.ndarray) -> OwnHistory:
        """The same history with a stored own constraint (``models.own_basis``'s
        ``Z``, ``DayTransforms.own``) taken in place of the one computed: a
        copy whose ``G`` is the own basis times it.

        Raises
        ------
        ValueError
            If ``constraint`` is not of the constraint's shape, is not
            orthonormal, or is not zero at the largest lag.
        """
        basis, Z, _ = own_basis()
        what = OwnHistoryTerm().name
        Z = checked_transform(constraint, Z.shape, what)
        check_orthonormal(Z, what)
        check_zero_at(basis.design(np.array([basis.hi])) @ Z, what, "the largest lag")
        out = copy.copy(self)
        out.G = _own_filter(basis, Z, self.n_lags, self.step)
        return out

    def _read(self) -> np.ndarray:
        """True at a support position that some row's history reads, shape
        ``(n_support,)``: a later row of its run within ``K`` positions."""
        rows = np.sort(self.row_position)
        index = np.arange(self.n_support)
        after = np.searchsorted(rows, index, side="right")
        has = after < rows.size
        nxt = rows[np.minimum(after, rows.size - 1)] if rows.size else index
        gap = nxt - index
        return has & (gap <= self.n_lags) & (gap <= self.reach[nxt])

    def zero_on_every_row(self) -> np.ndarray:
        """True for a cell whose own columns are zero on every row: no spike
        in a support bin some row's history reads, shape ``(n_cells,)``
        (computed once)."""
        if self._zero is None:
            read = self._read()
            fires = (self.counts[read[self.row_position]] > 0).any(axis=0) | (
                self.lead_in_counts[read[self.lead_in_position]] > 0
            ).any(axis=0)
            self._zero = ~fires
            self._zero.flags.writeable = False
        return self._zero

    def support_counts(self, indices: np.ndarray) -> np.ndarray:
        """The cells' counts on the support in time order, shape ``(k,
        n_support)``, in the counts' integer type (cells ``indices``)."""
        indices = np.asarray(indices, dtype=int)
        dtype = np.result_type(self.counts.dtype, self.lead_in_counts.dtype)
        y = np.empty((indices.size, self.n_support), dtype=dtype)
        y[:, self.row_position] = self.counts[:, indices].T
        y[:, self.lead_in_position] = self.lead_in_counts[:, indices].T
        if not np.issubdtype(y.dtype, np.integer):
            y = y.astype(float)
        return y

    def columns(self, cell: int, at: np.ndarray | None = None) -> np.ndarray:
        """One cell's own columns on the host, shape ``(n_at, q)``: the
        device's block of that cell (:meth:`__call__`) at the rows ``at``
        (positions among the rows; every row when None), brought back."""
        return np.asarray(self(np.array([cell]), at)[0])

    @in_float64
    def __call__(self, indices: np.ndarray, at: np.ndarray | None = None) -> jax.Array:
        """The own columns of the cells ``indices`` (int, shape ``(k,)``) at
        the rows ``at`` (positions among the rows, shape ``(n_at,)``; every
        row when None), made on the device, shape ``(k, n_at, q)``, float64
        (:func:`_own_history_block`). Only the cells' counts on the support
        (``(k, n_support)``, in their integer type), the support's reach
        (``(n_support,)``, int32) and the rows' positions (``(n_at,)``, int32)
        are uploaded; the block is computed at those rows only."""
        position = (
            self.row_position
            if at is None
            else self.row_position[np.asarray(at, dtype=np.int64)]
        )
        return _own_history_block(
            self.support_counts(indices),
            self.reach,
            position.astype(np.int32),
            self.G,
        )


def _own_filter(basis, Z: np.ndarray, n_lags: int, step: float) -> np.ndarray:
    """The own basis at lags 1 to ``n_lags`` rows of ``step`` times its
    constraint ``Z``, shape ``(n_lags, q)``."""
    lags = np.arange(1, n_lags + 1) * step
    return basis.design(np.log(lags + OWN_AXIS_CONSTANT_S)) @ Z


@float64_kernel
def _own_history_block(
    counts: jax.Array, reach: jax.Array, rows: jax.Array, G: jax.Array
) -> jax.Array:
    """The own-history columns of ``k`` cells at some positions of the
    history support, a causal filter over the support's runs.

    Row ``j`` (at position ``p = rows[j]``) of cell ``b`` is ``sum_k counts[b,
    p - k] G[k - 1]`` over the lags ``k`` = 1 to ``K`` with ``k <= reach[p]``:
    the runs are stretches of consecutive bins, so position ``p - k`` is the
    bin ``k`` bins before ``p``'s exactly when ``k`` is at most ``reach[p]``.
    A lag beyond that adds an exact zero, so no spike reaches across a gap in
    the support or an epoch's start. The lags are added from ``K`` down to 1,
    the order of the sources' bins.

    The filter is written over the whole support (the ``K`` terms one sum of
    elementwise products of shifted counts) and gathered at ``rows`` in the
    same program; XLA fuses the filter into the gather, so only the rows'
    values are computed and no ``(k, n_support, q)`` array is made. The arrays
    made are the counts preceded by ``K`` zeros in their own type, shape ``(k,
    n_support + K)``, and the output. XLA's CPU compiler, measured (2026-12-03,
    4 cells, 120,000 support bins, 100,000 rows): 0.48 MB of temporaries for a
    28.8 MB output (``test_the_own_blocks_program_holds_no_array_larger_than_its_output``);
    the same filter written as 75 gathers of the rows kept a second
    output-sized buffer (30.4 MB). The GPU compiler's fusion is not measured.

    Parameters
    ----------
    counts : jax.Array, shape (k, n_support)
        The cells' counts on the support in time order (integer or float64).
    reach : jax.Array, shape (n_support,)
        Each position's distance from its run's first position, int.
    rows : jax.Array, shape (n_rows,)
        The positions of the rows wanted, int.
    G : jax.Array, shape (K, q)
        The own basis at lags 1 to ``K`` bins times its constraint.

    Returns
    -------
    jax.Array, shape (k, n_rows, q)
    """
    K = G.shape[0]
    n = counts.shape[1]
    padded = jnp.pad(counts, ((0, 0), (K, 0)))
    out = jnp.zeros((*counts.shape, G.shape[1]))
    for lag in range(K, 0, -1):
        y = padded[:, K - lag : K - lag + n].astype(jnp.float64)
        earlier = jnp.where(reach >= lag, y, 0.0)
        out = out + earlier[:, :, None] * G[lag - 1]
    return jnp.take(out, rows, axis=1)


def _with_columns(rows: pd.DataFrame, settings: sf.VisitRateSettings) -> pd.DataFrame:
    """The rows with the clocks on the log axis, each well's 0/1 column and
    the offset's row length."""
    out = rows.reset_index(drop=True).copy()
    for clock, column in sf.LOG_CLOCK.items():
        out[column] = settings.axis(out[clock].to_numpy(dtype=float))
    well = out[sf.WELL].to_numpy(dtype=float)
    for w, column in WELL_COLUMNS.items():
        out[column] = (well == w).astype(float)
    return out


def _sessions(rows: pd.DataFrame) -> tuple[list[tuple], np.ndarray, dict]:
    """The epochs of the rows in the order of their rows, each row's place
    among them, shape ``(n_rows,)``, and each epoch's rows
    (:func:`epoch_slices`)."""
    slices = epoch_slices(rows)
    session = np.repeat(
        np.arange(len(slices)), [s.stop - s.start for s in slices.values()]
    )
    return list(slices), session, slices


def _visit_units(rows: pd.DataFrame) -> np.ndarray:
    """Each row's visit as integer codes from 0 (a visit of one epoch)."""
    frame = rows[[*SESSION_COLUMNS, sf.UNIT]].astype(str)
    return pd.factorize(pd.MultiIndex.from_frame(frame))[0].astype(np.int64)


@dataclass
class PreparedDay:
    """What every model of one recording day shares (:func:`prepare_day`).

    Attributes
    ----------
    day : tuple of str
        ``(animal, session_date)``.
    rows : pd.DataFrame
        The day's rows kept (the epochs whose baseline passes the support
        rule), with the log clocks and the wells' columns.
    counts : np.ndarray, shape (n_rows, n_cells)
    cells : pd.DataFrame
        ``rows.day_cells``.
    events : dict of str to pd.DataFrame
    sessions : list of tuple
        The epochs kept, in the order of their rows.
    session_index : np.ndarray of int, shape (n_rows,)
    slices : dict of tuple to slice
        Each epoch's rows.
    unit : np.ndarray of int, shape (n_rows,)
        Each row's visit, codes from 0.
    offset : np.ndarray, shape (n_rows,)
        ``log`` of each row's length (s).
    rows_dropped : dict of str to int
        A baseline copy that failed the support rule -> its epoch's rows.
    settings : VisitRateSettings
    lead_in : pd.DataFrame
        The lead-in bins of the epochs kept (``rows.DayRows.lead_in``).
    lead_in_counts : np.ndarray, shape (n_lead_in, n_cells)
    rules : dict
        The record of the rules the day was made under
        (``analysis_rules.analysis_rules``): its stored cohort's, or the
        code's when the day was made in this process (:func:`prepare_day`).
        No default, so that no day passes a check of its rules by lacking
        them. A stored fit read with the day must have the same.
    cache : DesignCache
        The shared terms' pieces, reused by every model of the day.
    kernels : dict of KernelTerm to KernelColumns
        Each kernel's columns, built once for the day (and each arm's columns
        of a place-difference term, by ``(PlaceTerm, weight)``).
    own : OwnHistory or None
        Made when a model first needs it.
    own_sums : dict
        Each cell's own-history columns' sums by epoch, made when a stored
        fit first needs them (``io.own_column_sums``), by own constraint.
    """

    day: tuple[str, str]
    rows: pd.DataFrame
    counts: np.ndarray
    cells: pd.DataFrame
    events: dict[str, pd.DataFrame]
    sessions: list[tuple]
    session_index: np.ndarray
    slices: dict[tuple, slice]
    unit: np.ndarray
    offset: np.ndarray
    rows_dropped: dict[str, int]
    settings: sf.VisitRateSettings
    lead_in: pd.DataFrame
    lead_in_counts: np.ndarray
    rules: dict
    cache: DesignCache = field(default_factory=DesignCache)
    kernels: dict = field(default_factory=dict)
    own: OwnHistory | None = None
    own_sums: dict = field(default_factory=dict)

    def kernel(
        self, term: KernelTerm, constraint: np.ndarray | None = None
    ) -> KernelColumns:
        """A kernel's columns on the kept rows, built once (a weighted
        kernel centered over the events that reach a kept row); with a stored
        kernel constraint, built with it (:func:`kernel_columns`); one equal
        to the one computed shares the columns built without it."""
        if constraint is not None and not np.array_equal(constraint, kernel_basis()[1]):
            key = (term, np.asarray(constraint, dtype=float).tobytes())
            if key not in self.kernels:
                self.kernels[key] = kernel_columns(
                    self.rows,
                    self.events[term.event_set],
                    term,
                    slices=self.slices,
                    constraint=constraint,
                )
            return self.kernels[key]
        if term not in self.kernels:
            self.kernels[term] = kernel_columns(
                self.rows, self.events[term.event_set], term, slices=self.slices
            )
        return self.kernels[term]

    def share_kernel(
        self, term: PlaceTerm, weight: str, constraint: np.ndarray | None = None
    ) -> KernelColumns:
        """One arm's columns of a place-difference term on the kept rows
        (:func:`share_columns`), built once (keyed as :meth:`kernel`)."""
        key: tuple = (term, weight)
        if constraint is not None and not np.array_equal(constraint, kernel_basis()[1]):
            key += (np.asarray(constraint, dtype=float).tobytes(),)
        if key not in self.kernels:
            self.kernels[key] = share_columns(
                self.rows,
                self.events[term.event_set],
                term,
                weight,
                slices=self.slices,
                constraint=constraint,
            )
        return self.kernels[key]

    def own_history(self, constraint: np.ndarray | None = None) -> OwnHistory:
        """The cells' own history on the kept rows, read from their counts on
        the rows and the lead-in bins, made once; with a stored own
        constraint (``DayDesign.own_constraint``), that history with it
        (:meth:`OwnHistory.with_constraint`); one equal to the computed
        constraint, or None (a design made before the constraint was
        recorded), gives the day's own history itself."""
        if self.own is None:
            self.own = OwnHistory(
                self.rows, self.counts, self.lead_in, self.lead_in_counts
            )
        if constraint is None or np.array_equal(constraint, own_basis()[1]):
            return self.own
        return self.own.with_constraint(constraint)


def _base_design(
    terms: Sequence[object],
    rows: pd.DataFrame,
    sessions: Sequence[tuple],
    cache: DesignCache,
    stored_basis: Mapping[str, Mapping] | None = None,
) -> tuple[Design, Design]:
    """The shared regression terms' design on the rows (each epoch's
    baseline copied) and the design of the pooled rows it copies. With
    ``stored_basis`` (a stored design's ``pooled.basis_record()``) the curves'
    constraints are taken from it, not computed
    (``regression.design.build_design``)."""
    pooled = build_design(
        list(terms),
        rows,
        intercept=True,
        baseline=(INTERCEPT,),
        cache=cache,
        stored_basis=stored_basis,
    )
    return pooled.for_sessions(list(sessions)), pooled


def prepare_day(
    day: mr.DayRows,
    settings: sf.VisitRateSettings | None = None,
    rules: dict | None = None,
) -> PreparedDay:
    """A recording day made ready for its models.

    The epochs' baselines (one intercept copy per epoch) are judged by the
    support rule on the design (``support.design_support``, the visits as the
    units): an epoch whose copy fails has too few visits, and its rows and
    lead-in bins leave every model of the day, counted.

    Parameters
    ----------
    day : rows.DayRows
    settings : VisitRateSettings, optional
        :func:`default_settings` when None; held resolved
        (``VisitRateSettings.resolved``: the analysis exclusions as the list
        of reasons, as a stored fit holds them).
    rules : dict, optional
        The stored cohort's record of the rules (:attr:`PreparedDay.rules`);
        None for a day made in this process: the code's now, of
        ``settings``.

    Returns
    -------
    PreparedDay

    Raises
    ------
    ValueError
        If no row is left.
    """
    settings = (default_settings() if settings is None else settings).resolved()
    rows = _with_columns(day.rows, settings)
    counts = np.asarray(day.counts)
    if counts.shape[0] != len(rows):
        raise ValueError(f"counts of shape {counts.shape} for {len(rows)} rows")
    key = mr.day_of(rows)
    sessions, session, slices = _sessions(rows)
    unit = _visit_units(rows)
    design, _ = _base_design([], rows, sessions, DesignCache())
    built = design.build(rows, session=session)
    support = design_support(design, built.X, built.level_rows, unit)
    drop = np.zeros(len(rows), dtype=bool)
    rows_dropped = {}
    for name, entry in support.items():
        if not entry.passes:
            term = design.by_name[name]
            where = built.level_rows[term.level]
            rows_dropped[name] = int(where.sum())
            drop |= where
    if drop.all():
        raise ValueError(f"no row of {'/'.join(key)} is left after the support rule")
    lead_in = day.lead_in.reset_index(drop=True)
    lead_in_counts = np.asarray(day.lead_in_counts)
    if lead_in_counts.shape != (len(lead_in), counts.shape[1]):
        raise ValueError(
            f"lead-in counts of shape {lead_in_counts.shape} for {len(lead_in)} "
            f"bins and {counts.shape[1]} cells"
        )
    if drop.any():
        rows = rows.loc[~drop].reset_index(drop=True)
        counts = counts[~drop]
        sessions, session, slices = _sessions(rows)
        unit = _visit_units(rows)
        kept = mr.event_epochs(lead_in, sessions) >= 0
        lead_in = lead_in.loc[kept].reset_index(drop=True)
        lead_in_counts = lead_in_counts[kept]
    offset = np.log((rows["bin_end_s"] - rows["bin_start_s"]).to_numpy(dtype=float))
    return PreparedDay(
        day=key,
        rows=rows,
        counts=counts,
        cells=day.cells,
        events=day.events,
        sessions=sessions,
        session_index=session,
        slices=slices,
        unit=unit,
        offset=offset,
        rows_dropped=rows_dropped,
        settings=settings,
        lead_in=lead_in,
        lead_in_counts=lead_in_counts,
        rules=analysis_rules(settings) if rules is None else dict(rules),
    )


# --- The design of a day and model ---------------------------------------------------


@dataclass(frozen=True)
class DayTransforms:
    """The transforms that fix the basis of a day design's coefficients, as a
    fit stores them and a reader gives them back to :func:`build_day_design`
    (:func:`design_transforms`).

    Each is computed by a complete QR or an eigen-decomposition, which give
    one basis of a space among many (another LAPACK build or thread count can
    give another); coefficients are in the basis of the fit, so a design
    built again takes these rather than computing them. The three are of
    different kinds, so each has its own field: the kernel constraint is one
    for every kernel of the day, the curves' rotations are one per curve, the
    own history's constraint is each cell's own columns'.

    The fourth is the shared fitter's: the sum-to-zero constraint of each
    clock curve (``regression.pspline.sum_to_zero_constraint``, from the
    day's rows). A curve's rotation fixes the basis only together with it
    (the columns are ``B Z V``), so it is carried here in the shared
    fitter's own form and given back to ``regression.design.build_design``.

    Attributes
    ----------
    kernel : np.ndarray or None, shape (n_basis, n_basis - 2)
        ``models.kernel_basis``'s ``Z``; None for a design with no kernel.
    curves : mapping of str to (np.ndarray, np.ndarray)
        Each curve of :attr:`DayDesign.rotations` (design name) -> ``V``,
        shape ``(q, q)``, and its penalty's eigenvalues, shape ``(q,)``, the
        null space's zero (``models.penalty_eigenbasis``): the penalty in the
        curve's columns is their diagonal.
    own : tuple of np.ndarray or None
        ``models.own_basis``'s ``Z`` and its penalty's eigenvalues, shapes
        ``(OWN_N_BASIS, OWN_N_BASIS - 1)`` and ``(OWN_N_BASIS - 1,)``; None
        for a design without the own history.
    base : mapping of str to mapping
        ``DayDesign.pooled.basis_record()``: each curve of the shared terms
        (design name) -> its basis, whose ``"constraint"`` the shared fitter
        reads (``build_design``'s ``stored_basis``). Empty for a design with
        no curve.
    """

    base: Mapping[str, Mapping] = field(default_factory=dict)
    kernel: np.ndarray | None = None
    curves: Mapping[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    own: tuple[np.ndarray, np.ndarray] | None = None


@dataclass(frozen=True)
class DayDesign:
    """One model's design on one day (:func:`build_day_design`).

    Attributes
    ----------
    model : MpfcModel
    X : np.ndarray, shape (n_rows, p)
        The shared columns: the epochs' baselines, the base terms, the kernels.
        A curve whose penalty has a null space (a clock curve) has its
        columns in the eigenbasis of its penalty (:attr:`rotations`).
    coef_names : tuple of str, length P
        The shared columns' names, then the own columns' (``h(own_spikes).b``).
        A curve's coefficient ``b`` of a curve in :attr:`rotations`, and of
        the own history (:func:`own_basis`), is its coordinate ``b`` in the
        eigenbasis of its penalty, the null space's first.
    n_own : int
        ``q``, the own columns (0 without the own history).
    term_columns : dict of str to np.ndarray
        Term key -> its columns among the ``P`` (``session`` its baselines).
    blocks : tuple of PenaltyBlock
        Over the ``P`` columns, no two on one column: the base's (each weak
        penalty's), each kernel's; for a curve whose penalty has a null space
        (a clock curve, the own history) two, on its coordinates in the
        eigenbasis of its penalty: its penalized directions (the penalty's
        nonzero eigenvalues on the diagonal, chosen by REML) and its null
        space (the identity, held at ``settings.weak_log_penalty``: the weak
        prior).
    block_names : tuple of str
        Each block's design name (a curve, a simple coefficient, a kernel); a
        curve's null space is the curve's name and
        :data:`NULL_SPACE_SUFFIX`.
    block_terms : tuple of str
        Each block's term key.
    log_penalties : np.ndarray, shape (n_blocks,)
        The design's value: a weak prior's, a curve's start.
    held : np.ndarray of bool, shape (n_blocks,)
        The blocks held at their value (the weak priors).
    left_out : dict of str to str
        A term (or a simple coefficient) left out of the day's design -> why.
    support : dict of str to dict
        The support entries of the simple terms, curves and kernels.
    kernel_counts : dict of str to dict
        Each kernel's counts (:class:`KernelColumns`) and the visits with a
        row in its reach (``n_visits_in_reach``); for each arm of a
        place-difference term (``PlaceTerm.arm_name``) its share columns'
        counts (``share_sum`` among them) and ``in_term``, whether the arm
        passed the support rule and is in the term (:func:`place_arms`).
    base : Design
        The shared regression terms' design with the epochs' copies.
    pooled : Design
        The design of the pooled rows it copies.
    terms_left_out : dict of str to str
        Each term key of the model with a piece in :attr:`left_out` -> the
        first such piece and its reason (``"<name>: <reason>"``), in the
        model's term order: a term with only a part of its pieces is not in
        the fit.
    rotations : dict of str to tuple of np.ndarray
        Each shared curve with its columns in the eigenbasis of its penalty
        (design name) -> its columns among the ``p`` and ``V``
        (:func:`penalty_eigenbasis`, shape ``(q, q)``): its columns are the
        base design's times ``V``. The own history's rotation is in its
        constraint (:func:`own_basis`).
    kernel_constraint : np.ndarray or None
        The kernels' constraint the design was built with
        (``models.kernel_basis``'s ``Z``); None without a kernel, and in a
        design stored before it was recorded.
    own_constraint : np.ndarray or None
        The own history's constraint the design was built with
        (``models.own_basis``'s ``Z``; each cell's own columns are
        ``PreparedDay.own_history(own_constraint)``'s); None without the own
        history, and in a design stored before it was recorded.
    """

    model: MpfcModel
    X: np.ndarray
    coef_names: tuple[str, ...]
    n_own: int
    term_columns: dict[str, np.ndarray]
    blocks: tuple[PenaltyBlock, ...]
    block_names: tuple[str, ...]
    block_terms: tuple[str, ...]
    log_penalties: np.ndarray
    held: np.ndarray
    left_out: dict[str, str]
    support: dict[str, dict]
    kernel_counts: dict[str, dict]
    base: Design
    pooled: Design
    terms_left_out: dict[str, str] = field(default_factory=dict)
    rotations: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    kernel_constraint: np.ndarray | None = None
    own_constraint: np.ndarray | None = None

    @property
    def n_shared(self) -> int:
        """``p``, the shared columns."""
        return self.X.shape[1]

    @property
    def n_columns(self) -> int:
        """``P = p + q``."""
        return self.X.shape[1] + self.n_own


def place_columns(arms: Sequence[np.ndarray]) -> np.ndarray:
    """A place-difference term's columns from the share columns of the arms
    in it (each ``(n_rows, K)``, in the order of ``models.SHARE_WEIGHTS``):
    ``[X_1 ... X_m] (C kron I_K)``, ``C`` = ``models.place_contrast(m)``, so
    the coefficients are ``gamma`` (``m - 1`` blocks of ``K``) and arm ``i``'s
    difference curve has the coefficients ``sum_j C[i, j] gamma_j``.

    Returns
    -------
    np.ndarray, shape (n_rows, (m - 1) K)
    """
    C = place_contrast(len(arms))
    return np.concatenate(
        [sum(C[i, j] * arms[i] for i in range(len(arms))) for j in range(C.shape[1])],
        axis=1,
    )


def place_arms(design: DayDesign, term: PlaceTerm) -> tuple[str, ...]:
    """The arms (``models.SHARE_WEIGHTS``) in a place-difference term of the
    design, in their order: those that passed the support rule
    (``kernel_counts[...]["in_term"]``); empty when the term is left out of
    the design."""
    if place_key(term.event_set) not in design.term_columns:
        return ()
    return tuple(
        w
        for w in SHARE_WEIGHTS
        if design.kernel_counts.get(term.arm_name(w), {}).get("in_term", False)
    )


def _kernel_support(reach: np.ndarray, unit: np.ndarray, weighted: bool) -> Support:
    """A kernel's support, by visits: unweighted, the visits with a row in
    reach and those with a row out of it; weighted, those with a row of
    summed centered weights below zero and those above."""
    if not weighted:
        return binary_support((reach != 0).astype(float), unit)
    n_low = int(np.unique(unit[reach < 0]).size)
    n_high = int(np.unique(unit[reach > 0]).size)
    passes = min(n_low, n_high) >= MIN_UNITS
    return Support(n_low, n_high, "" if passes else Removed.SUPPORT)


def build_day_design(
    model: str | MpfcModel,
    prepared: PreparedDay,
    transforms: DayTransforms | None = None,
) -> DayDesign:
    """A model's design on a day made ready (:func:`prepare_day`).

    The shared regression terms are built on the day's rows with each
    epoch's baseline copied (``regression.design.build_design``, ``Design.for_sessions``,
    with the day's ``DesignCache``); the kernels' columns come from the
    day's cache too (:meth:`PreparedDay.kernel`). The support rule reads the
    design: a simple term, a curve or a kernel that fails is left out of the
    day's design and recorded (:attr:`DayDesign.left_out`).

    Parameters
    ----------
    model : str or MpfcModel
    prepared : PreparedDay
    transforms : DayTransforms, optional
        Stored transforms (:func:`design_transforms` of the design a fit was
        made with): the kernel constraint, each curve's rotation and the own
        constraint are taken from it, not computed, so the design's columns
        are in the basis of the stored coefficients. It must hold exactly the
        transforms the design needs. None: each is computed.

    Returns
    -------
    DayDesign

    Raises
    ------
    ValueError
        If a transform given is of the wrong shape, does not belong to its
        piece (``models.checked_eigenbasis``, ``check_orthonormal``,
        ``check_zero_at``), is of a piece the design does not have, or one the
        design needs is not given; the message names the piece.
    """
    spec = model_of(model)
    settings = prepared.settings
    pieces_by_key = {key: TERMS[key].build(settings) for key in spec.terms}
    regression_terms = [
        p
        for key in spec.terms
        for p in pieces_by_key[key]
        if not isinstance(p, KernelTerm | OwnHistoryTerm | PlaceTerm)
    ]
    base, pooled = _base_design(
        regression_terms,
        prepared.rows,
        prepared.sessions,
        prepared.cache,
        None if transforms is None else transforms.base,
    )
    built = base.build(
        prepared.rows, session=prepared.session_index, cache=prepared.cache
    )
    if built.missing.any():
        raise ValueError(
            f"{int(built.missing.sum())} rows with a missing value the base reads"
        )
    support = design_support(base, built.X, built.level_rows, prepared.unit)
    key_of_name: dict[str, str] = {}
    for key, pieces in pieces_by_key.items():
        for p in pieces:
            if isinstance(p, KernelTerm | OwnHistoryTerm | PlaceTerm):
                key_of_name[p.name] = key
            elif getattr(p, "by", None) is not None:
                for level in p.levels:
                    key_of_name[term_name(p, level)] = key
            else:
                key_of_name[term_name(p)] = key
    left_out: dict[str, str] = {}
    keep: list[int] = []
    support_record: dict[str, dict] = {}
    for term in base.terms:
        entry = support.get(term.name)
        if entry is not None:
            support_record[term.name] = entry.record()
        if entry is not None and not entry.passes:
            left_out[term.name] = f"{entry.reason}"
            continue
        keep += term.columns.tolist()
    keep_array = np.array(keep, dtype=int)
    new_of_old = {old: new for new, old in enumerate(keep)}
    columns = [built.X[:, keep_array]]
    coef_names = [base.coef_names[j] for j in keep]
    term_columns: dict[str, list[int]] = {}
    for term in base.terms:
        if term.name in left_out:
            continue
        key = (
            SESSION_KEY
            if base.is_baseline_copy(term) or term.kind == "intercept"
            else (key_of_name[term.name])
        )
        term_columns.setdefault(key, []).extend(new_of_old[j] for j in term.columns)
    blocks: list[PenaltyBlock] = []
    names: list[str] = []
    block_keys: list[str] = []
    rho: list[float] = []
    held: list[bool] = []
    rotations: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def add(cols: np.ndarray, S: np.ndarray, name: str, key: str, start: float):
        """A curve's blocks: one chosen by REML when its penalty is full
        rank; else its penalized directions (REML) and its null space (the
        weak prior, held), with ``S`` diagonal, the null space first."""
        n_null = int(np.sum(np.diag(S) == 0.0))
        if n_null:
            blocks.append(PenaltyBlock(cols[:n_null], np.eye(n_null)))
            names.append(name + NULL_SPACE_SUFFIX)
            block_keys.append(key)
            rho.append(settings.weak_log_penalty)
            held.append(True)
        blocks.append(PenaltyBlock(cols[n_null:], S[n_null:, n_null:]))
        names.append(name)
        block_keys.append(key)
        rho.append(start)
        held.append(False)

    curves_used: set[str] = set()
    for term in base.terms:
        if term.block is None or term.name in left_out:
            continue
        block = base.blocks[term.block]
        cols = np.array([new_of_old[j] for j in term.columns])
        if term.kind in ("smooth", "lag"):
            if transforms is not None and term.name in transforms.curves:
                q = block.S.shape[0]
                V_given, eigenvalues_given = transforms.curves[term.name]
                V = checked_transform(V_given, (q, q), term.name)
                eigenvalues = checked_transform(eigenvalues_given, (q,), term.name)
                n_null = checked_eigenbasis(V, eigenvalues, block.S, term.name)
                curves_used.add(term.name)
            else:
                V, eigenvalues, n_null = penalty_eigenbasis(block.S)
                if transforms is not None and n_null:
                    raise ValueError(
                        f"the stored transforms have no rotation of {term.name}"
                    )
            S = block.S
            if n_null:
                rotations[term.name] = (cols, V)
                S = np.diag(eigenvalues)
            add(cols, S, term.name, key_of_name[term.name], START_LOG_PENALTY)
            continue
        blocks.append(PenaltyBlock(cols, block.S))
        names.append(term.name)
        block_keys.append(key_of_name[term.name])
        rho.append(float(base.log_penalties[term.block]))
        held.append(True)
    if transforms is not None:
        unknown = sorted(set(transforms.curves) - curves_used)
        if unknown:
            raise ValueError(
                f"stored rotations of curves the design does not have: {unknown}"
            )
    start = len(keep)
    kernel_counts: dict[str, dict] = {}
    kernel_given = None if transforms is None else transforms.kernel
    _, Z_kernel, S_kernel = kernel_basis(kernel_given)
    kernel_used = False
    own = False
    for key in spec.terms:
        for p in pieces_by_key[key]:
            if isinstance(p, OwnHistoryTerm):
                own = True
            if isinstance(p, PlaceTerm):
                arms: list[np.ndarray] = []
                for w in SHARE_WEIGHTS:
                    kc = prepared.share_kernel(p, w, kernel_given)
                    entry = _kernel_support(kc.reach, prepared.unit, False)
                    support_record[p.arm_name(w)] = entry.record()
                    kernel_counts[p.arm_name(w)] = {
                        **kc.counts,
                        "n_visits_in_reach": int(
                            np.unique(prepared.unit[kc.reach != 0]).size
                        ),
                        "in_term": bool(entry.passes),
                    }
                    if entry.passes:
                        arms.append(kc.values)
                if len(arms) < 2:
                    left_out[p.name] = (
                        f"{len(arms)} arm(s) pass the support rule, the term needs 2"
                    )
                    continue
                if transforms is not None and kernel_given is None:
                    raise ValueError(
                        f"the stored transforms have no kernel constraint, which "
                        f"{p.name} needs"
                    )
                kernel_used = True
                values = place_columns(arms)
                K = S_kernel.shape[0]
                cols = np.arange(start, start + values.shape[1])
                columns.append(values)
                coef_names += [
                    f"{p.name}.{j}.{b}" for j in range(len(arms) - 1) for b in range(K)
                ]
                term_columns[key] = cols.tolist()
                blocks.append(
                    PenaltyBlock(cols, np.kron(np.eye(len(arms) - 1), S_kernel))
                )
                names.append(p.name)
                block_keys.append(key)
                rho.append(START_LOG_PENALTY)
                held.append(False)
                start += values.shape[1]
                continue
            if not isinstance(p, KernelTerm):
                continue
            kc = prepared.kernel(p, kernel_given)
            entry = _kernel_support(kc.reach, prepared.unit, p.weight is not None)
            support_record[p.name] = entry.record()
            kernel_counts[p.name] = {
                **kc.counts,
                "n_visits_in_reach": int(np.unique(prepared.unit[kc.reach != 0]).size),
            }
            if not entry.passes:
                left_out[p.name] = f"{entry.reason}"
                continue
            if transforms is not None and kernel_given is None:
                raise ValueError(
                    f"the stored transforms have no kernel constraint, which {p.name} "
                    "needs"
                )
            kernel_used = True
            q = kc.values.shape[1]
            cols = np.arange(start, start + q)
            columns.append(kc.values)
            coef_names += [f"{p.name}.{b}" for b in range(q)]
            term_columns[key] = cols.tolist()
            blocks.append(PenaltyBlock(cols, S_kernel))
            names.append(p.name)
            block_keys.append(key)
            rho.append(START_LOG_PENALTY)
            held.append(False)
            start += q
    if kernel_given is not None and not kernel_used:
        raise ValueError(
            "a stored kernel constraint is given, but the design has no kernel"
        )
    own_name = OwnHistoryTerm().name
    own_given = None if transforms is None else transforms.own
    if own_given is not None and not own:
        raise ValueError(
            f"a stored constraint of {own_name} is given, but the model has no "
            "own history"
        )
    if own and transforms is not None and own_given is None:
        raise ValueError(f"the stored transforms have no constraint of {own_name}")
    n_own = 0
    Z_own = None
    if own:
        _, Z_own, S_own = own_basis(own_given)
        n_own = S_own.shape[0]
        cols = np.arange(start, start + n_own)
        coef_names += [f"{OwnHistoryTerm().name}.{b}" for b in range(n_own)]
        term_columns[OWN_KEY] = cols.tolist()
        add(cols, S_own, OwnHistoryTerm().name, OWN_KEY, START_LOG_PENALTY)
    by_key: dict[str, str] = {}
    for name, reason in left_out.items():
        by_key.setdefault(key_of_name.get(name, SESSION_KEY), f"{name}: {reason}")
    X = np.concatenate(columns, axis=1)
    for cols, V in rotations.values():
        X[:, cols] = X[:, cols] @ V
    return DayDesign(
        model=spec,
        X=X,
        coef_names=tuple(coef_names),
        n_own=n_own,
        term_columns={k: np.asarray(v, dtype=int) for k, v in term_columns.items()},
        blocks=tuple(blocks),
        block_names=tuple(names),
        block_terms=tuple(block_keys),
        log_penalties=np.asarray(rho, dtype=float),
        held=np.asarray(held, dtype=bool),
        left_out=left_out,
        support=support_record,
        kernel_counts=kernel_counts,
        base=base,
        pooled=pooled,
        terms_left_out={k: by_key[k] for k in spec.terms if k in by_key},
        rotations=rotations,
        kernel_constraint=Z_kernel if kernel_used else None,
        own_constraint=Z_own,
    )


def place_shares_left_out(design: DayDesign) -> dict[str, dict]:
    """Per kind of a model with a place-difference term, the content on the
    arms left out of the term by the support rule: those arms take the kind's
    kernel ``g`` (no difference of their own).

    Parameters
    ----------
    design : DayDesign

    Returns
    -------
    dict
        Each event set with a place-difference term (``E_swr``, ``E_noswr``)
        -> ``arms_left_out`` (the share weights not in the term; all nine
        when the term is left out), ``share_left_out`` (their summed share
        over the events that reach a row, ``KernelColumns.counts["share_sum"]``),
        ``share_total`` (the same over the nine arms: the number of those
        events, the nine shares of an event summing to 1),
        ``fraction_left_out`` (the first over the second; NaN with no share)
        and ``term_left_out`` (the term's reason when it is left out, else
        ``""``). Empty for a model without one.
    """
    out: dict[str, dict] = {}
    for key in design.model.terms:
        for p in TERMS[key].build(default_settings()):
            if not isinstance(p, PlaceTerm):
                continue
            kept = set(place_arms(design, p))
            entry = {
                "arms_left_out": [],
                "share_left_out": 0.0,
                "share_total": 0.0,
                "term_left_out": design.left_out.get(p.name, ""),
            }
            for w in SHARE_WEIGHTS:
                share = float(design.kernel_counts[p.arm_name(w)]["share_sum"])
                entry["share_total"] += share
                if w not in kept:
                    entry["arms_left_out"].append(w)
                    entry["share_left_out"] += share
            total = entry["share_total"]
            entry["fraction_left_out"] = (
                entry["share_left_out"] / total if total > 0 else np.nan
            )
            out[p.event_set] = entry
    return out


def design_transforms(design: DayDesign) -> DayTransforms:
    """The transforms a day design was built with, in the form
    :func:`build_day_design` takes them (what a fit stores): its kernel
    constraint, each curve's rotation of :attr:`DayDesign.rotations` with its
    penalty's eigenvalues (read from the curve's blocks: zero on its null
    space's block, the diagonal of its penalized block), its own constraint
    with its penalty's eigenvalues.

    Raises
    ------
    ValueError
        If the design has a kernel or the own history and no constraint of it
        recorded (a design stored before it was recorded).
    """
    by_name = dict(zip(design.block_names, design.blocks, strict=True))

    def eigenvalues(name: str, q: int) -> np.ndarray:
        null = by_name.get(name + NULL_SPACE_SUFFIX)
        n_null = 0 if null is None else null.columns.size
        out = np.concatenate([np.zeros(n_null), np.diag(by_name[name].S)])
        if out.shape != (q,):
            raise ValueError(f"the blocks of {name} do not cover its {q} columns")
        return out

    curves = {
        name: (V, eigenvalues(name, V.shape[0]))
        for name, (_, V) in design.rotations.items()
    }
    has_kernel = any(
        isinstance(p, KernelTerm | PlaceTerm)
        for key in design.term_columns
        if key in TERMS
        for p in TERMS[key].build(default_settings())
    )
    if has_kernel and design.kernel_constraint is None:
        raise ValueError(
            "the design has kernels and no kernel constraint recorded (a design "
            "stored before it was recorded)"
        )
    own = None
    if design.n_own:
        name = OwnHistoryTerm().name
        if design.own_constraint is None:
            raise ValueError(
                f"the design has {name} and no constraint of it recorded (a design "
                "stored before it was recorded)"
            )
        own = (design.own_constraint, eigenvalues(name, design.n_own))
    return DayTransforms(
        base=design.pooled.basis_record(),
        kernel=design.kernel_constraint if has_kernel else None,
        curves=curves,
        own=own,
    )


#: How :func:`design_collinearity` measures, as each record of a measured fit
#: says (``model_settings["collinearity_rule"]``).
COLLINEARITY_RULE = (
    "the day's shared design at unit weights (mgcv's concurvity), once per day "
    "and model: each epoch's baseline projected out first; the own history, "
    "each cell's own columns, not measured; 'observed', which reads a cell's "
    "coefficients, not computed"
)


#: The rows of a day's design taken at once by :func:`design_collinearity`.
_COLLINEARITY_CHUNK = 65536


def design_collinearity(design: DayDesign) -> dict[str, dict]:
    """How well the other terms of a day's design explain each term, once for
    the day and model (the cells share the design).

    The measures are ``regression.collinearity.concurvity``'s on the shared
    columns at unit weights (mgcv's ``concurvity(fit, full = TRUE)``, which
    reads the unweighted model matrix), each epoch's baseline projected out
    first. They depend on the design only through ``X' X``, so they are
    computed from the ``R`` of a QR of the day's rows taken a chunk of rows at
    a time (``p`` rows, ``R' R = X' X``) rather than from a copy of the rows.
    The record of the rate and content series weights the
    design by each unit's fitted information; here one measure serves every
    cell of the day.

    Parameters
    ----------
    design : DayDesign
        With its shared design matrix (a stored fit's has none).

    Returns
    -------
    dict
        ``"terms"``: term key -> ``{"r2", "vif"}`` for a term of one column,
        else ``{"observed", "worst", "estimate"}`` with ``observed`` NaN (it
        reads a cell's coefficients); a term that does not vary beyond the
        baselines has NaN and ``"not_measured"``
        (``regression.collinearity.term_collinearity``'s form). Every shared
        term but the baselines; not the own history.
        ``"pairs"``: each weighted kernel's key -> the unweighted kernel of
        its set and each other weighted kernel of its set in the design ->
        ``{"worst", "estimate"}``, how much that one term alone explains it
        after the baselines.

    Raises
    ------
    ValueError
        If the design has no row.
    """
    X = design.X
    if X.shape[0] == 0:
        raise ValueError("the design has no row (a stored fit): build it again")
    root = np.zeros((0, X.shape[1]))
    size = np.zeros(X.shape[1])
    for start in range(0, X.shape[0], _COLLINEARITY_CHUNK):
        part = np.asarray(X[start : start + _COLLINEARITY_CHUNK], dtype=np.float64)
        size += np.einsum("ij,ij->j", part, part)
        root = np.linalg.qr(np.vstack([root, part]), mode="r")  # root' root = X' X
    baselines = [int(c) for c in design.term_columns[SESSION_KEY]]
    terms = {
        key: np.asarray(cols, dtype=int)
        for key, cols in design.term_columns.items()
        if key not in (SESSION_KEY, OWN_KEY)
    }

    def measure(names: Sequence[str]) -> dict[str, dict[str, float]]:
        columns = [*baselines, *(int(c) for n in names for c in terms[n])]
        place = {c: k for k, c in enumerate(columns)}
        return concurvity(
            root[:, columns],
            {n: np.array([place[int(c)] for c in terms[n]]) for n in names},
            np.zeros(len(columns)),
            intercept=list(range(len(baselines))),
            size=size[columns],
        )

    out: dict[str, dict] = {}
    for name, m in measure(list(terms)).items():
        if terms[name].size == 1:
            entry = {"r2": m["estimate"], "vif": vif(m["estimate"])}
        else:
            entry = {"observed": np.nan, "worst": m["worst"], "estimate": m["estimate"]}
        if "not_measured" in m:
            entry["not_measured"] = m["not_measured"]
        out[name] = entry
    pairs: dict[str, dict] = {}
    for weight in WEIGHTS:
        for event_set in mr.EVENT_SETS:
            key = kernel_key(event_set, weight)
            if key not in terms:
                continue
            others = [kernel_key(event_set)] + [
                kernel_key(event_set, w) for w in WEIGHTS if w != weight
            ]
            pairs[key] = {}
            for other in others:
                if other in terms:
                    m = measure([key, other])[key]
                    pairs[key][other] = {k: m[k] for k in ("worst", "estimate")}
    return {"terms": out, "pairs": pairs}


class RowsAt:
    """What the designs of every model at the same rows of a day share
    (:func:`design_at`): the rows with the log clocks and the wells' columns,
    each row's epoch among the day's, each epoch's rows, the base terms'
    pieces (a ``DesignCache``) and each kernel's columns. Made once for the
    held-out rows of a fold and read by every model's design there.

    Parameters
    ----------
    prepared : PreparedDay
        The day the designs are built on.
    rows : pd.DataFrame
        Rows of the day (``rows.DayRows.rows``' columns) of epochs of
        ``prepared.sessions``, each epoch's rows together in time order and
        the epochs in that order.

    Raises
    ------
    ValueError
        If a row's epoch is not one of ``prepared.sessions``.
    """

    def __init__(self, prepared: PreparedDay, rows: pd.DataFrame) -> None:
        self.rows = _with_columns(rows, prepared.settings)
        sessions, codes = mr.epoch_codes(self.rows)
        place = mr.event_epochs(
            pd.DataFrame(sessions, columns=list(SESSION_COLUMNS)), prepared.sessions
        )
        self.session = place[codes] if codes.size else codes
        if (self.session < 0).any():
            raise ValueError("a row's epoch is not one of the design's")
        self.cache = DesignCache()
        self.kernels: dict[tuple, np.ndarray] = {}
        self._slices: dict[tuple, slice] | None = None

    def share_kernel(
        self,
        prepared: PreparedDay,
        term: PlaceTerm,
        weight: str,
        constraint: np.ndarray | None = None,
    ) -> np.ndarray:
        """One arm's share columns of a place-difference term at the rows
        (:func:`share_columns`), built once."""
        key: tuple = (term, weight)
        if constraint is not None:
            key += (np.asarray(constraint, dtype=float).tobytes(),)
        if key not in self.kernels:
            if self._slices is None:
                self._slices = epoch_slices(self.rows)
            self.kernels[key] = share_columns(
                self.rows,
                prepared.events[term.event_set],
                term,
                weight,
                slices=self._slices,
                constraint=constraint,
            ).values
        return self.kernels[key]

    def kernel(
        self,
        prepared: PreparedDay,
        term: KernelTerm,
        weight_mean: float | None,
        constraint: np.ndarray | None = None,
    ) -> np.ndarray:
        """A kernel's columns at the rows on ``prepared.events``, at the
        centering constant ``weight_mean`` (:func:`kernel_columns`), with the
        kernel constraint ``constraint`` (computed when None), built once."""
        key: tuple = (term, weight_mean)
        if constraint is not None:
            key += (np.asarray(constraint, dtype=float).tobytes(),)
        if key not in self.kernels:
            if self._slices is None:
                self._slices = epoch_slices(self.rows)
            self.kernels[key] = kernel_columns(
                self.rows,
                prepared.events[term.event_set],
                term,
                weight_mean,
                slices=self._slices,
                constraint=constraint,
            ).values
        return self.kernels[key]


def design_at(
    design: DayDesign, prepared: PreparedDay, rows: pd.DataFrame | RowsAt
) -> np.ndarray:
    """A day design's shared columns at other rows of the day, with the
    constants of the rows the design was built on.

    The base terms are built by the design's own ``Design`` (its curves'
    centering and constraints, a slope's scale: those of
    ``prepared.rows``; a curve in the eigenbasis of its penalty rotated as
    the design's, :attr:`DayDesign.rotations`), each row's baseline the copy
    of its epoch; a kernel
    is built on ``prepared.events`` at its centering constant of the design
    (``kernel_counts[...]["weight_mean"]``, :func:`kernel_columns`), a
    place-difference term over the design's arms (:func:`place_arms`). The own
    history is each cell's and is not among them (:class:`OwnHistory` on
    the rows). The kernels are built with the design's kernel constraint
    (:attr:`DayDesign.kernel_constraint`; computed when None).

    Parameters
    ----------
    design : DayDesign
        Built on ``prepared`` (:func:`build_day_design`).
    prepared : PreparedDay
    rows : pd.DataFrame or RowsAt
        Rows of the day (as :class:`RowsAt` reads them), or what
        :class:`RowsAt` made of them for the designs of several models.

    Returns
    -------
    np.ndarray, shape (n_rows, design.n_shared)
        On the order of ``design.coef_names``' shared columns.

    Raises
    ------
    ValueError
        If a row's epoch is not one of ``prepared.sessions``, or a row lacks
        a value the base reads.
    """
    at = rows if isinstance(rows, RowsAt) else RowsAt(prepared, rows)
    built = design.base.build(at.rows, session=at.session, cache=at.cache)
    if built.missing.any():
        raise ValueError(
            f"{int(built.missing.sum())} rows with a missing value the base reads"
        )
    index = {name: j for j, name in enumerate(design.base.coef_names)}
    columns = [None] * design.n_shared
    for j, name in enumerate(design.coef_names[: design.n_shared]):
        if name in index:
            columns[j] = built.X[:, index[name]]
    settings = prepared.settings
    for key in design.model.terms:
        for piece in TERMS[key].build(settings):
            if isinstance(piece, PlaceTerm) and key in design.term_columns:
                values = place_columns(
                    [
                        at.share_kernel(prepared, piece, w, design.kernel_constraint)
                        for w in place_arms(design, piece)
                    ]
                )
                for k, j in enumerate(design.term_columns[key].tolist()):
                    columns[j] = values[:, k]
                continue
            if not isinstance(piece, KernelTerm) or key not in design.term_columns:
                continue
            mean = design.kernel_counts[piece.name].get("weight_mean")
            values = at.kernel(
                prepared,
                piece,
                None if piece.weight is None else mean,
                design.kernel_constraint,
            )
            for k, j in enumerate(design.term_columns[key].tolist()):
                columns[j] = values[:, k]
    if any(c is None for c in columns):
        raise ValueError("a shared column of the design is not built at the rows")
    if not columns:
        return np.zeros((len(at.rows), 0))
    out = np.column_stack(columns)
    for cols, V in design.rotations.values():
        out[:, cols] = out[:, cols] @ V
    return out
