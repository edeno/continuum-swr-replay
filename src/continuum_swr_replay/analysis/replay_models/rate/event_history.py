"""The event-history terms of the visit rate series (``B5``, ``B6``).

A bin's history is the past events of its visit
(``visit_design.past_events_in_visit``): the analyzed events that start
inside the bin's visit and ended at or before the bin's first at-risk
instant (``risk_start_s``: its left edge, or the end of the dead time after
an event ongoing there), at most :data:`MAX_LAG_S` before it. The lag of a past event is the
time from its end to that instant: the lag from the event's end is the lead's
decision (the time since the event ended); reading it at the bin's first
at-risk instant is the author's. The rule uses only the past: at the bin's first at-risk instant every
past event has ended and its kind is known. The history of a bin of the kind modeled is two lists
of lags: those of the past events of the same kind (:data:`SAME_KIND_LAGS`)
and those of the other kind (:data:`OTHER_KIND_LAGS`), joined to the bins by
:func:`history_columns` in the cohort step.

Each history term is a curve ``f`` over the log axis ``log(lag + c)``
(``c`` the setting ``history_axis_constant_s``,
:data:`HISTORY_AXIS_CONSTANT_S`), a cubic P-spline with knots even on that
axis from :data:`MIN_LAG_S` to :data:`MAX_LAG_S`, and the term of a bin is
the sum of
``f`` over the bin's past events of that kind (``terms.SmoothSum``). A bin
with no past event within :data:`MAX_LAG_S` has 0. So ``f`` at a lag is the
log rate ratio of a bin with one past event of the kind at that lag against a
bin with no past event of the kind within :data:`MAX_LAG_S` (the other terms
equal), and two past events add their two values. No lag is shorter than
:data:`MIN_LAG_S`, the dead time after an event's end
(``parameters.NON_LOCAL_DEAD_TIME_S``, one decode sample, 2 ms) that cannot
give a recorded start: the at-risk time after an event starts there, so the curve
covers no lag that cannot occur. The bin in which the dead time after an
event ends has that event at :data:`MIN_LAG_S`. What
remains of the bin grid: the history is fixed over a bin's at-risk time, so a
kernel that changes within 15 ms is averaged over the at-risk time of a bin
(the lag inside a bin is resolved to the bin); and in the rare bin whose
at-risk time is in two pieces (an event starts and ends inside it) the event
in the middle is history only for the bins after it. The curve has no sum-to-zero constraint: its level is
identified against the bins with no past event. It is held at zero at
:data:`MAX_LAG_S` (``f(MAX_LAG_S) = 0``, the author's reading of the lead's
"an event that ended more than 5 s before has no effect in the model"), so
the model has no step at :data:`MAX_LAG_S`. Its second-order difference
penalty then leaves one direction unpenalized, the straight line on the log
axis through zero at :data:`MAX_LAG_S`; where the data are thin the curve
follows that line from the lags where the data are. The cost: an effect that
truly lasts to :data:`MAX_LAG_S` is pulled to zero there.

History crosses excluded time inside a visit: an event before an excluded
gap is history for the bins after it. An event dropped by the event rule or
by the excluded-time rule is in neither the history nor the exposure.

The counts along the lag axis (:func:`history_counts`) say where the curve
rests on data: for each cell of :func:`history_cells` the (bin, past event)
pairs, the bins and their at-risk seconds, the visits and the past events
that contribute, and the bins by their number of past events (0, 1, 2, 3 or
more), so that a reader sees how much of the curve rests on bursts.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import pyarrow as pa

from continuum_swr_replay.analysis.behavior.design_constants import RATE_BIN_S
from continuum_swr_replay.analysis.regression.terms import SmoothSum
from continuum_swr_replay.parameters import NON_LOCAL_DEAD_TIME_S

from ..visit_design import EVENT_KINDS, past_events_in_visit

__all__ = [
    "HISTORY_AXIS_CONSTANT_S",
    "HISTORY_AXIS_CONSTANT_SENSITIVITY_S",
    "HISTORY_GRID_POINTS",
    "HISTORY_N_BASIS",
    "LOG_COLUMNS",
    "LOG_OTHER_KIND",
    "LOG_SAME_KIND",
    "MAX_LAG_S",
    "MIN_LAG_S",
    "OTHER_KIND_LAGS",
    "PAST_EVENT_CLASSES",
    "SAME_END_S",
    "SAME_KIND_LAGS",
    "first_of_each_end",
    "flat",
    "history_cells",
    "history_columns",
    "history_counts",
    "history_smooth",
    "lag_lists",
    "on_axis",
    "past_event_ends",
    "with_empty_history",
]

#: DECIDED (lead, 2026-11-29, 18:39: "ok", to lags up to 5 s): the longest lag
#: from a past event's end (s); an event that ended longer ago has no effect.
MAX_LAG_S = 5.0

#: The shortest lag from a past event's end (s): the dead time after an
#: event's end (2 ms), which cannot give a recorded start, so that the at-risk
#: time after an event starts there (``parameters.NON_LOCAL_DEAD_TIME_S``). The
#: lower end of the history curves' lag axis.
MIN_LAG_S = NON_LOCAL_DEAD_TIME_S

#: The constant ``c`` of the lag axis ``log(lag + c)`` (s): one bin (the
#: author's number), with the sensitivity pair beside it.
HISTORY_AXIS_CONSTANT_S = RATE_BIN_S
HISTORY_AXIS_CONSTANT_SENSITIVITY_S: tuple[float, float] = (0.0075, 0.03)

#: The number of basis functions of each history curve over ``[log(MIN_LAG_S
#: + c), log(MAX_LAG_S + c)]`` before the constraint at MAX_LAG_S (one fewer
#: coefficient after it; the author's number).
HISTORY_N_BASIS = 20

#: The number of cells of the lag axis's grid (:func:`history_cells`).
HISTORY_GRID_POINTS = 30

#: The lags (s) of each bin's past events of the kind modeled and of the
#: other kind, from each event's end (lists, :func:`lag_lists`).
SAME_KIND_LAGS = "history_lags_same_kind_s"
OTHER_KIND_LAGS = "history_lags_other_kind_s"
#: The same lags on the log axis (:func:`on_axis`), the columns the terms read.
LOG_SAME_KIND = "log_history_lags_same_kind"
LOG_OTHER_KIND = "log_history_lags_other_kind"
LOG_COLUMNS: dict[str, str] = {
    SAME_KIND_LAGS: LOG_SAME_KIND,
    OTHER_KIND_LAGS: LOG_OTHER_KIND,
}

#: The classes of a bin's number of past events of a kind within MAX_LAG_S:
#: the last holds three or more.
PAST_EVENT_CLASSES: tuple[str, ...] = ("0", "1", "2", "3_or_more")

_LIST_TYPE = pa.list_(pa.float64())

#: Seconds within which two estimates of one event's end are one event (an
#: event's end is read back as a bin's first at-risk instant, ``risk_start_s``,
#: less its lag; distinct events end at least a few milliseconds apart).
SAME_END_S = 1e-4

#: Seconds below which two times are one (``visit_design``'s tolerance).
_TOLERANCE_S = 1e-5


def lag_lists(values: np.ndarray, lengths: np.ndarray, index=None) -> pd.Series:
    """A column of lists of floats: row ``i`` holds the next ``lengths[i]``
    of ``values``.

    Parameters
    ----------
    values : np.ndarray, shape (n_values,)
    lengths : np.ndarray of int, shape (n_rows,)
        Summing to ``n_values``.
    index : pandas index, optional
        The column's index.

    Returns
    -------
    pd.Series
        ``pyarrow`` lists of floats (``terms.SmoothSum`` reads them).
    """
    lengths = np.asarray(lengths, dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)
    if offsets[-1] != len(values):
        raise ValueError("the lengths must sum to the number of values")
    lists = pa.ListArray.from_arrays(
        pa.array(offsets), pa.array(np.asarray(values, dtype=float))
    )
    return pd.Series(pd.arrays.ArrowExtensionArray(lists), index=index)


def flat(column: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """A column of lists as its values and each row's number of values.

    Returns
    -------
    values : np.ndarray, shape (n_values,)
        The lists' values, row after row.
    lengths : np.ndarray of int, shape (n_rows,)

    Raises
    ------
    ValueError
        If a row's list is missing.
    """
    lists = pa.array(column.array)
    if isinstance(lists, pa.ChunkedArray):
        lists = lists.combine_chunks()
    if lists.null_count:
        raise ValueError(f"{column.name}: a missing list of lags")
    lengths = lists.value_lengths().to_numpy(zero_copy_only=False).astype(np.int64)
    return lists.flatten().to_numpy(zero_copy_only=False).astype(float), lengths


def on_axis(column: pd.Series, c: float) -> pd.Series:
    """A column of lists of lags (s) on the log axis ``log(lag + c)``."""
    values, lengths = flat(column)
    return lag_lists(np.log(values + c), lengths, index=column.index)


def with_empty_history(frame: pd.DataFrame) -> pd.DataFrame:
    """``frame`` with each history column it has (lags or their log) set to
    empty lists: rows with no past event (a probe of another curve)."""
    for column in (*LOG_COLUMNS, *LOG_COLUMNS.values()):
        if column in frame:
            frame[column] = lag_lists(
                np.empty(0), np.zeros(len(frame), int), index=frame.index
            )
    return frame


def history_columns(
    bins: pd.DataFrame, events: pd.DataFrame, kind: str
) -> pd.DataFrame:
    """Each bin's lags (s) from the ends of its past events of the kind and
    of the other kind (``visit_design.past_events_in_visit`` with
    :data:`MAX_LAG_S`), most recent last.

    Parameters
    ----------
    bins : pd.DataFrame
        One session's in-visit bins of the cohort step (a unique index).
    events : pd.DataFrame
        The session's events, as ``visit_timebins`` takes them.
    kind : {"SWR", "No SWR"}
        The kind modeled: its past events are :data:`SAME_KIND_LAGS`.

    Returns
    -------
    pd.DataFrame
        :data:`SAME_KIND_LAGS` and :data:`OTHER_KIND_LAGS`, on the index of
        ``bins``. A lag outside ``[MIN_LAG_S, MAX_LAG_S]`` by at most the
        past-event rule's tolerance (1e-5 s) is cut to that range, the
        curve's.

    Raises
    ------
    ValueError
        If ``kind`` is unknown, or a lag is shorter than :data:`MIN_LAG_S` by
        more than 1e-5 s (the bins' ``risk_start_s`` is not of the dead-time
        rule of ``visit_design.visit_timebins``).
    """
    if kind not in EVENT_KINDS:
        raise ValueError(f"kind must be one of {sorted(EVENT_KINDS)}: {kind!r}")
    past = past_events_in_visit(bins, events, max_lag_s=MAX_LAG_S)
    position = pd.Index(bins.index).get_indexer(past["bin_index"])
    same = past["is_swr"].to_numpy(dtype=bool) == EVENT_KINDS[kind]
    lag = past["lag_from_end_s"].to_numpy(dtype=float)
    if np.any(lag < MIN_LAG_S - _TOLERANCE_S):
        raise ValueError(
            f"a past event's lag ({lag.min():.6f} s) is shorter than the dead "
            f"time ({MIN_LAG_S} s): the bins' risk_start_s is not that of "
            "visit_design.visit_timebins"
        )
    # the 1e-5 s tolerance of the past-event rule, cut to the curve's range
    lag = np.clip(lag, MIN_LAG_S, MAX_LAG_S)
    out = pd.DataFrame(index=bins.index)
    for column, mine in ((SAME_KIND_LAGS, same), (OTHER_KIND_LAGS, ~same)):
        # pairs are in bin then event-end order: each bin's lags lie together
        lengths = np.bincount(position[mine], minlength=len(bins))
        out[column] = lag_lists(lag[mine], lengths, index=bins.index)
    return out


def history_smooth(column: str, c: float, start_log_penalty: float) -> SmoothSum:
    """A history curve: a P-spline over ``log(lag + c)`` from
    :data:`MIN_LAG_S` to :data:`MAX_LAG_S`, held at zero at :data:`MAX_LAG_S`, summed over each
    bin's past events (``column``, one of :data:`LOG_COLUMNS`' values), at the
    start log penalty."""
    hi = float(np.log(MAX_LAG_S + c))
    return SmoothSum(
        column,
        float(np.log(MIN_LAG_S + c)),
        hi,
        HISTORY_N_BASIS,
        start_log_penalty,
        zero_at=hi,
    )


def history_cells(c: float) -> tuple[np.ndarray, np.ndarray]:
    """The lag axis's grid and cells (s): :data:`HISTORY_GRID_POINTS` cells
    even on ``log(lag + c)`` from :data:`MIN_LAG_S` to :data:`MAX_LAG_S`,
    each point the cell's middle on that axis.

    Returns
    -------
    points : np.ndarray, shape (n_points,)
        Where the curves are given (s); none at :data:`MIN_LAG_S`.
    edges : np.ndarray, shape (n_points + 1,)
        The cells' edges (s): cell ``j`` is ``[edges[j], edges[j + 1])``, the
        last closed (it holds the lags up to ``MAX_LAG_S`` and the 1e-5 s
        tolerance of the past-event rule).
    """
    on = np.linspace(
        np.log(MIN_LAG_S + c), np.log(MAX_LAG_S + c), HISTORY_GRID_POINTS + 1
    )
    edges = np.exp(on) - c
    edges[0], edges[-1] = MIN_LAG_S, MAX_LAG_S
    points = np.exp((on[:-1] + on[1:]) / 2) - c
    return points, edges


def past_event_ends(rows: pd.DataFrame, column: str) -> tuple[np.ndarray, np.ndarray]:
    """Each (row, past event) pair of a lag column: the row's place and the
    past event's end, read back as the row's first at-risk instant
    (``risk_start_s``) less the lag.

    Parameters
    ----------
    rows : pd.DataFrame
        Bins with ``risk_start_s`` and ``column``.
    column : str
        :data:`SAME_KIND_LAGS` or :data:`OTHER_KIND_LAGS`.

    Returns
    -------
    row : np.ndarray of int, shape (n_pairs,)
    end : np.ndarray, shape (n_pairs,)
        Seconds.
    """
    lags, lengths = flat(rows[column])
    row = np.repeat(np.arange(len(rows)), lengths)
    return row, rows["risk_start_s"].to_numpy(dtype=float)[row] - lags


def first_of_each_end(group: np.ndarray, end: np.ndarray) -> np.ndarray:
    """True for one pair of each distinct past event in each group: the one
    rule by which the ends of :func:`past_event_ends` seen from several bins
    are one event. In a group (a visit, a cell), ends sorted in time that
    follow each other within :data:`SAME_END_S` are one event (an end read
    from different bins differs by rounding only; distinct events end at
    least a few milliseconds apart).

    Parameters
    ----------
    group : np.ndarray of int, shape (n_pairs,)
    end : np.ndarray, shape (n_pairs,)

    Returns
    -------
    np.ndarray of bool, shape (n_pairs,)
    """
    out = np.zeros(group.size, dtype=bool)
    if not group.size:
        return out
    order = np.lexsort((end, group))
    g, v = group[order], end[order]
    new = np.ones(g.size, dtype=bool)
    new[1:] = (g[1:] != g[:-1]) | (np.diff(v) > SAME_END_S)
    out[order[new]] = True
    return out


def history_counts(
    sessions: Sequence[pd.DataFrame],
    column: str,
    c: float,
    *,
    unit: str = "well_visit_id",
    exposure: str = "exposure",
) -> dict:
    """The data counts along one history curve's lag axis in one unit of the
    fit. No response is read and nothing is judged.

    For each cell of :func:`history_cells`: ``pairs``, the (bin, past event)
    pairs whose lag is in the cell; ``bins`` and ``at_risk_s``, the bins with
    a past event in the cell and their at-risk seconds (a bin once per cell);
    ``visits`` and ``past_events``, the visits and the past events that give
    those pairs (each session apart). And the bins of the unit by their
    number of past events of the kind within ``MAX_LAG_S``
    (:data:`PAST_EVENT_CLASSES`), with their at-risk seconds.

    Parameters
    ----------
    sessions : sequence of pd.DataFrame
        The rows of each session in the unit's fit, with ``risk_start_s``,
        ``column`` (lists of lags, s), ``unit`` and ``exposure``.
    column : str
        :data:`SAME_KIND_LAGS` or :data:`OTHER_KIND_LAGS`.
    c : float
        The lag axis's constant (s).
    unit : str
        The column of each row's visit (the visits are counted in each
        session apart).
    exposure : str
        The column of each row's at-risk seconds.

    Returns
    -------
    dict
        JSON-ready: ``grid`` and ``edges`` (s); ``pairs``, ``bins``,
        ``at_risk_s``, ``visits`` and ``past_events``, each ``{"all": [...]}``
        with one entry per cell; ``bins_by_past_events`` and
        ``at_risk_s_by_past_events``, each class -> a count.
    """
    points, edges = history_cells(c)
    n = points.size
    out = {
        m: np.zeros(n, dtype=float if m == "at_risk_s" else int)
        for m in ("pairs", "bins", "at_risk_s", "visits", "past_events")
    }
    by_class = np.zeros(len(PAST_EVENT_CLASSES), dtype=int)
    at_risk_by_class = np.zeros(len(PAST_EVENT_CLASSES))
    for rows in sessions:
        if rows.empty:
            continue
        lags, lengths = flat(rows[column])
        weight = rows[exposure].to_numpy(dtype=float)
        k = np.minimum(lengths, len(PAST_EVENT_CLASSES) - 1)
        by_class += np.bincount(k, minlength=len(PAST_EVENT_CLASSES))
        at_risk_by_class += np.bincount(
            k, weights=weight, minlength=len(PAST_EVENT_CLASSES)
        )
        if not lags.size:
            continue
        row, end = past_event_ends(rows, column)
        cell = np.clip(np.searchsorted(edges, lags, side="right") - 1, 0, n - 1)
        out["pairs"] += np.bincount(cell, minlength=n)
        # each (cell, bin) once
        key = np.unique(cell * len(rows) + row)
        cell_bin, bin_of = key // len(rows), key % len(rows)
        out["bins"] += np.bincount(cell_bin, minlength=n)
        out["at_risk_s"] += np.bincount(cell_bin, weights=weight[bin_of], minlength=n)
        visit = pd.factorize(rows[unit].to_numpy()[row])[0]
        visits = np.unique(cell * (visit.max() + 1) + visit)
        out["visits"] += np.bincount(visits // (visit.max() + 1), minlength=n)
        out["past_events"] += np.bincount(
            cell[first_of_each_end(cell, end)], minlength=n
        )
    return {
        "grid": points.tolist(),
        "edges": edges.tolist(),
        **{m: {"all": values.tolist()} for m, values in out.items()},
        "bins_by_past_events": dict(
            zip(PAST_EVENT_CLASSES, by_class.tolist(), strict=True)
        ),
        "at_risk_s_by_past_events": dict(
            zip(PAST_EVENT_CLASSES, at_risk_by_class.tolist(), strict=True)
        ),
    }
