"""Interval algebra: the one home of the project's interval primitives.

Times are seconds. An interval is ``[start, end]``. Two families live here,
with the array and DataFrame signatures their callers use, beside the overlap
predicates, the runs of a boolean mask (:func:`contiguous_true_runs`) and the
blocks of windows built from them (:func:`window_blocks`), a time
grid's sample step (:func:`sample_step`), the number of samples a minimum
duration needs on it (:func:`minimum_run_samples`), the step that is a gap in
it (:func:`max_step_s`), and spike binning.

**Interval sets** (:func:`normalize`, :func:`union`, :func:`intersect`,
:func:`subtract`, :func:`total_duration`, :func:`contains`) work on arrays of
shape ``(n, 2)``. Every function that returns intervals returns a normalized
set: sorted by start, disjoint, with overlapping or touching intervals joined
into one, and with any interval of no duration, or with a missing or inverted
bound, dropped. A shared endpoint therefore intersects in nothing, which is
what a positive-duration overlap rule needs: a single sample observes no time.
Dropping an inverted or non-finite bound is right for the outputs of interval
arithmetic, where an empty intersection appears as an inverted pair; for an
input a caller means to be well formed, ``normalize(..., strict=True)`` raises
instead.

**Closed intervals** (:func:`merge_intervals`, :func:`interval_mask`,
:func:`subtract_intervals`, :func:`masked_seconds`, :func:`pad_intervals`,
:func:`overlaps_intervals`, :func:`covered_seconds`) take intervals as a
``start_time`` / ``end_time`` DataFrame (or start and end arrays), closed: a
time on an endpoint is inside, and intervals that touch merge. This is the
convention of the artifact mask and of excluded time
(``analysis/event_definition/artifact_masks.py``, ``event_definition.eligibility``). They
refuse an interval with a NaN bound or with ``start > end`` (``ValueError``,
naming the rows): such an interval has no closed reading, and merging one
would silently hide its neighbors.

**Overlap conventions.** "Overlap" means four different things in the
project. Each has its own name, so the choice is visible at each caller:

=============  ==============================================  ========  ===========================
convention     predicate                                       touching  zero-length interval
=============  ==============================================  ========  ===========================
closed         :func:`overlaps_intervals`                      overlaps  overlaps any interval it
                                                                         shares a time with
open ``<``     :func:`overlaps_open`                           no        overlaps strictly inside
strict         :func:`strict_overlap_matrix`;                  no        overlaps nothing
               the interval sets, through :func:`normalize`
dropped-event  ``event_definition.eligibility.overlaps_dropped_events``  no        a zero-length dropped
                                                                         interval is ignored; a
                                                                         zero-length event strictly
                                                                         inside a dropped one
                                                                         overlaps it
=============  ==============================================  ========  ===========================

Strict overlap is event-level ``is_swr``: both intervals finite with positive
duration, and ``other_end > start`` and ``other_start < end``. The open test is
the same comparison without the duration check; it agrees with strict overlap
on intervals of positive duration. Membership of a time point is closed
(:func:`interval_mask`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

__all__ = [
    "contains",
    "contiguous_true_runs",
    "minimum_duration_on_grid",
    "minimum_run_samples",
    "covered_seconds",
    "decoder_time_bin",
    "get_spikecount_per_time_bin",
    "as_frame",
    "GAP_STEP_RATIO",
    "max_step_s",
    "interval_mask",
    "intersect",
    "masked_seconds",
    "merge_intervals",
    "normalize",
    "overlaps_intervals",
    "overlaps_open",
    "pad_intervals",
    "positive_duration_interval_mask",
    "strict_containment_matrix",
    "strict_overlap_matrix",
    "subtract",
    "subtract_intervals",
    "total_duration",
    "union",
    "window_blocks",
]

# ---------------------------------------------------------------------------
# Interval sets: arrays of shape (n, 2), normalized.
# ---------------------------------------------------------------------------


def _pairs(intervals: NDArray) -> NDArray:
    array = np.asarray(intervals, dtype=np.float64)
    if array.size == 0:
        return np.empty((0, 2))
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(
            f"Intervals must be (start, end) pairs; got shape {array.shape}."
        )
    return array


def normalize(intervals: NDArray, *, strict: bool = False) -> NDArray:
    """Sort, join overlapping or touching intervals, and drop empty ones.

    Parameters
    ----------
    intervals : ndarray, shape (n, 2)
    strict : bool, default False
        Raise on an inverted or non-finite bound instead of dropping it, for
        an input that is supposed to be well formed.

    Returns
    -------
    normalized : ndarray, shape (m, 2)

    """
    array = _pairs(intervals)
    if strict and array.size:
        finite = np.isfinite(array).all(axis=1)
        if not finite.all() or (array[finite, 1] < array[finite, 0]).any():
            raise ValueError("An interval has a non-finite or inverted bound.")
    array = array[np.isfinite(array).all(axis=1) & (array[:, 1] > array[:, 0])]
    if array.size == 0:
        return np.empty((0, 2))
    array = array[np.argsort(array[:, 0], kind="stable")]
    # a new interval starts wherever a start lies beyond every earlier end
    reach = np.maximum.accumulate(array[:, 1])
    begins = np.r_[True, array[1:, 0] > reach[:-1]]
    starts = array[begins, 0]
    ends = np.maximum.reduceat(array[:, 1], np.flatnonzero(begins))
    return np.column_stack([starts, ends])


def union(*sets: NDArray) -> NDArray:
    """Every time covered by any of the sets."""
    if not sets:
        return np.empty((0, 2))
    return normalize(np.vstack([_pairs(each) for each in sets]))


def intersect(a: NDArray, b: NDArray) -> NDArray:
    """Every time covered by both sets."""
    a, b = normalize(a), normalize(b)
    if a.size == 0 or b.size == 0:
        return np.empty((0, 2))
    starts = np.maximum(a[:, None, 0], b[None, :, 0])
    ends = np.minimum(a[:, None, 1], b[None, :, 1])
    return normalize(np.column_stack([starts.ravel(), ends.ravel()]))


def subtract(a: NDArray, b: NDArray) -> NDArray:
    """Every time covered by ``a`` and not by ``b``."""
    a, b = normalize(a), normalize(b)
    if a.size == 0 or b.size == 0:
        return a
    # the complement of b, bounded by a's own span so no bound is infinite
    low, high = a[0, 0], a[-1, 1]
    gaps = np.column_stack([np.r_[low, b[:, 1]], np.r_[b[:, 0], high]])
    return intersect(a, gaps)


def total_duration(intervals: NDArray) -> float:
    """Seconds covered, overlap counted once."""
    normalized = normalize(intervals)
    return float((normalized[:, 1] - normalized[:, 0]).sum())


def contains(intervals: NDArray, starts: NDArray, ends: NDArray) -> NDArray:
    """Whether each ``[start, end]`` lies wholly inside the set.

    Parameters
    ----------
    intervals : ndarray, shape (n, 2)
    starts, ends : ndarray, shape (n_events,)

    Returns
    -------
    within : ndarray of bool, shape (n_events,)

    """
    normalized = normalize(intervals)
    starts = np.asarray(starts, dtype=np.float64)
    ends = np.asarray(ends, dtype=np.float64)
    if starts.shape != ends.shape:
        raise ValueError("starts and ends must be the same shape.")
    if (ends < starts).any():
        raise ValueError("An event has end < start; nothing contains it.")
    if normalized.size == 0:
        return np.zeros(starts.shape, dtype=bool)
    index = np.searchsorted(normalized[:, 0], starts, side="right") - 1
    found = index >= 0
    safe = np.clip(index, 0, None)
    within: NDArray = (
        found & (normalized[safe, 0] <= starts) & (ends <= normalized[safe, 1])
    )
    return within


# ---------------------------------------------------------------------------
# Closed intervals: start_time / end_time frames.
# ---------------------------------------------------------------------------


def _require_bounds(
    starts: NDArray[np.float64], ends: NDArray[np.float64], what: str
) -> None:
    """Raise unless every interval has two non-NaN bounds and ``start <= end``.

    Parameters
    ----------
    starts, ends : ndarray, shape (n,)
    what : str
        The function and argument, for the message.

    Raises
    ------
    ValueError
        Naming the offending rows (the first five, and how many in all).
    """
    bad = np.isnan(starts) | np.isnan(ends) | (starts > ends)
    if bad.any():
        rows = np.flatnonzero(bad)
        shown = ", ".join(f"{i}: [{starts[i]!r}, {ends[i]!r}]" for i in rows[:5])
        more = f", and {rows.size - 5} more" if rows.size > 5 else ""
        raise ValueError(
            f"{what}: {rows.size} interval(s) with a NaN bound or start > end "
            f"(row: [start, end]) {shown}{more}"
        )


def merge_intervals(
    starts: NDArray[np.float64], ends: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Merge closed intervals that overlap or touch, in time order.

    Parameters
    ----------
    starts, ends : ndarray, shape (n_intervals,)
        Seconds; ``ends >= starts``.

    Returns
    -------
    ndarray, shape (n_merged, 2)
        Disjoint ``[start, end]`` rows, sorted, with a gap between each.

    Raises
    ------
    ValueError
        If a bound is NaN or a start is after its end.
    """
    starts = np.asarray(starts, dtype=np.float64)
    ends = np.asarray(ends, dtype=np.float64)
    _require_bounds(starts, ends, "merge_intervals")
    if starts.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    order = np.argsort(starts, kind="stable")
    starts, ends = starts[order], ends[order]
    reach = np.maximum.accumulate(ends)
    # closed: a start on the running end touches it, so it merges
    first = np.flatnonzero(np.r_[True, starts[1:] > reach[:-1]])
    return np.column_stack([starts[first], np.maximum.reduceat(ends, first)])


def as_frame(intervals: NDArray[np.float64]) -> pd.DataFrame:
    """An ``(n, 2)`` interval array as a ``start_time`` / ``end_time`` frame.

    Parameters
    ----------
    intervals : NDArray, shape (n_intervals, 2)
        Start and end of each interval, in seconds.

    Returns
    -------
    pd.DataFrame
        Columns ``start_time`` and ``end_time`` (float64, seconds), in the
        array's order.
    """
    return pd.DataFrame(
        {
            "start_time": intervals[:, 0].astype(np.float64),
            "end_time": intervals[:, 1].astype(np.float64),
        }
    )


def interval_mask(
    time: NDArray[np.float64] | pd.Index, intervals: pd.DataFrame
) -> NDArray[np.bool_]:
    """True at each time inside any interval, endpoints included.

    Parameters
    ----------
    time : array-like, shape (n_time,)
        Seconds, in any order.
    intervals : pd.DataFrame
        ``start_time`` and ``end_time`` (seconds), closed; any order, and they
        may overlap.

    Returns
    -------
    ndarray of bool, shape (n_time,)

    Raises
    ------
    ValueError
        If an interval bound is NaN or a start is after its end.
    """
    values = np.asarray(time, dtype=np.float64)
    starts = intervals["start_time"].to_numpy(dtype=np.float64)
    _require_bounds(
        starts, intervals["end_time"].to_numpy(dtype=np.float64), "interval_mask"
    )
    if starts.size == 0:
        return np.zeros(values.shape, dtype=bool)
    order = np.argsort(starts, kind="stable")
    starts = starts[order]
    reach = np.maximum.accumulate(
        intervals["end_time"].to_numpy(dtype=np.float64)[order]
    )
    # the last interval starting at or before each time; inside one iff the
    # furthest end among intervals starting by then reaches the time
    last = np.searchsorted(starts, values, side="right") - 1
    mask: NDArray[np.bool_] = (last >= 0) & (values <= reach[np.maximum(last, 0)])
    return mask


def subtract_intervals(
    stretches: NDArray[np.float64], intervals: pd.DataFrame
) -> NDArray[np.float64]:
    """Closed stretches less closed intervals, as closed stretches.

    A piece's bounds next to a removed interval are the floats just outside
    it (``np.nextafter``), so a time lies in the result exactly when it lies in
    a stretch and in no interval, endpoints included.

    Parameters
    ----------
    stretches : ndarray, shape (n_stretches, 2)
        ``[start, end]`` rows, seconds, closed.
    intervals : pd.DataFrame
        ``start_time`` and ``end_time`` (seconds), closed.

    Returns
    -------
    ndarray, shape (n_pieces, 2)
        The remaining pieces, stretch by stretch, in time order within each.

    Raises
    ------
    ValueError
        If a stretch or interval bound is NaN or a start is after its end.
    """
    stretches = np.asarray(stretches, dtype=np.float64).reshape(-1, 2)
    _require_bounds(stretches[:, 0], stretches[:, 1], "subtract_intervals stretches")
    removed = merge_intervals(
        intervals["start_time"].to_numpy(dtype=np.float64),
        intervals["end_time"].to_numpy(dtype=np.float64),
    )
    if removed.size == 0:
        return stretches.copy()
    before = np.nextafter(removed[:, 0], -np.inf)
    after = np.nextafter(removed[:, 1], np.inf)
    pieces = []
    for start, end in stretches:
        hit = (removed[:, 0] <= end) & (removed[:, 1] >= start)
        lows = np.r_[start, after[hit]]
        highs = np.r_[before[hit], end]
        keep = lows <= highs
        pieces.append(np.column_stack([lows[keep], highs[keep]]))
    return np.concatenate(pieces).reshape(-1, 2)


def masked_seconds(intervals: pd.DataFrame) -> float:
    """Total length of `intervals` in seconds, overlaps counted once.

    Raises ``ValueError`` on a NaN bound or a start after its end
    (:func:`merge_intervals`).
    """
    merged = merge_intervals(
        intervals["start_time"].to_numpy(dtype=np.float64),
        intervals["end_time"].to_numpy(dtype=np.float64),
    )
    return float(np.sum(merged[:, 1] - merged[:, 0]))


def pad_intervals(intervals: pd.DataFrame, distance_s: float) -> pd.DataFrame:
    """The intervals widened by one distance on each side, merged.

    Excluded time is the artifact mask widened here by
    ``event_definition.eligibility.ARTIFACT_REACH_S``; the PFC fit widens excluded time
    by its peri-event basis's half-width.

    Parameters
    ----------
    intervals : pd.DataFrame
        ``start_time`` and ``end_time`` (seconds), closed; any order.
    distance_s : float
        Seconds added before each start and after each end.

    Returns
    -------
    pd.DataFrame
        Columns ``start_time`` and ``end_time`` (float64, seconds), closed,
        disjoint and in time order.

    Raises
    ------
    ValueError
        If the distance is negative or not finite, or an interval bound is NaN
        or a start is after its end.
    """
    if not (np.isfinite(distance_s) and distance_s >= 0):
        raise ValueError(f"a padding distance must be finite and >= 0: {distance_s}")
    starts = intervals["start_time"].to_numpy(dtype=np.float64) - distance_s
    ends = intervals["end_time"].to_numpy(dtype=np.float64) + distance_s
    return as_frame(merge_intervals(starts, ends))


def overlaps_intervals(
    starts: NDArray[np.float64], ends: NDArray[np.float64], intervals: pd.DataFrame
) -> NDArray[np.bool_]:
    """True for each closed ``[start, end]`` sharing any time with an interval.

    Both sides are closed, so a stretch that only touches an interval at one
    instant overlaps it.

    Parameters
    ----------
    starts, ends : ndarray, shape (n,)
        Seconds; ``ends >= starts``.
    intervals : pd.DataFrame
        ``start_time`` and ``end_time`` (seconds), closed; any order.

    Returns
    -------
    ndarray of bool, shape (n,)

    Raises
    ------
    ValueError
        If a bound (of a stretch or an interval) is NaN or a start is after
        its end.
    """
    starts = np.asarray(starts, dtype=np.float64)
    ends = np.asarray(ends, dtype=np.float64)
    _require_bounds(starts, ends, "overlaps_intervals stretches")
    merged = merge_intervals(
        intervals["start_time"].to_numpy(dtype=np.float64),
        intervals["end_time"].to_numpy(dtype=np.float64),
    )
    if merged.size == 0:
        return np.zeros(starts.shape, dtype=bool)
    # the last merged interval starting at or before each end; the merged
    # intervals are disjoint and sorted, so an earlier one ends earlier still
    last = np.searchsorted(merged[:, 0], ends, side="right") - 1
    overlaps: NDArray[np.bool_] = (last >= 0) & (
        merged[np.maximum(last, 0), 1] >= starts
    )
    return overlaps


def covered_seconds(
    starts: NDArray[np.float64], ends: NDArray[np.float64], intervals: pd.DataFrame
) -> NDArray[np.float64]:
    """Seconds of each ``[start, end]`` that the intervals cover.

    Overlapping intervals are counted once. Exactly 0.0 where no interval
    reaches a stretch, so ``span - covered_seconds(...)`` is the span itself
    when nothing is masked.

    Parameters
    ----------
    starts, ends : ndarray, shape (n,)
        Seconds; ``ends >= starts``.
    intervals : pd.DataFrame
        ``start_time`` and ``end_time`` (seconds), closed; any order.

    Returns
    -------
    ndarray of float64, shape (n,)

    Raises
    ------
    ValueError
        If a bound (of a stretch or an interval) is NaN or a start is after
        its end.
    """
    starts = np.asarray(starts, dtype=np.float64)
    ends = np.asarray(ends, dtype=np.float64)
    _require_bounds(starts, ends, "covered_seconds stretches")
    merged = merge_intervals(
        intervals["start_time"].to_numpy(dtype=np.float64),
        intervals["end_time"].to_numpy(dtype=np.float64),
    )
    if merged.size == 0:
        return np.zeros(starts.shape, dtype=np.float64)
    lengths = merged[:, 1] - merged[:, 0]
    before = np.concatenate([[0.0], np.cumsum(lengths)])

    def _covered_until(time: NDArray[np.float64]) -> NDArray[np.float64]:
        # masked seconds in (-inf, time]: every interval starting by then, the
        # last of them only up to `time`
        n_started = np.searchsorted(merged[:, 0], time, side="right")
        last = np.maximum(n_started - 1, 0)
        partial = np.clip(time - merged[last, 0], 0.0, lengths[last])
        until: NDArray[np.float64] = np.where(
            n_started > 0, before[last] + partial, 0.0
        )
        return until

    covered: NDArray[np.float64] = _covered_until(ends) - _covered_until(starts)
    return np.where(overlaps_intervals(starts, ends, intervals), covered, 0.0)


# ---------------------------------------------------------------------------
# The open overlap test, runs of a mask, spike binning.
# ---------------------------------------------------------------------------


def overlaps_open(
    start_times: NDArray, end_times: NDArray, starts: NDArray, ends: NDArray
) -> NDArray[np.bool_]:
    """Whether the open test holds, for each query, against any window:
    ``window_start < end_time`` and ``window_end > start_time``.

    Abutting a window exactly is not an overlap. There is no duration check,
    so a zero-length window, or a zero-length ``[start_time, end_time]``,
    strictly inside the other overlaps it (strict overlap would say it overlaps
    nothing; see the conventions table in this module's docstring). The PFC
    fit calls this its half-open test.

    Parameters
    ----------
    start_times, end_times : NDArray, shape (n_queries,)
        Query bounds in seconds.
    starts, ends : NDArray, shape (n_windows,)
        Ascending, non-overlapping window bounds (the columns of
        :func:`merge_intervals`). ``ends`` is then ascending too, so the only
        window that can reach past a query's start among those starting before
        its end is the last of them.

    Returns
    -------
    NDArray of bool, shape (n_queries,)
    """
    start_times = np.asarray(start_times, dtype=np.float64)
    end_times = np.asarray(end_times, dtype=np.float64)
    if len(starts) == 0:
        return np.zeros(start_times.shape, dtype=bool)
    n_starting_before = np.searchsorted(starts, end_times, side="left")
    last_end = np.asarray(ends)[np.maximum(n_starting_before - 1, 0)]
    overlaps: NDArray[np.bool_] = (n_starting_before > 0) & (last_end > start_times)
    return overlaps


def positive_duration_interval_mask(
    starts: np.ndarray,
    ends: np.ndarray,
) -> np.ndarray:
    """Return finite intervals with strictly positive duration."""
    starts = np.asarray(starts, dtype=float)
    ends = np.asarray(ends, dtype=float)
    return np.isfinite(starts) & np.isfinite(ends) & (ends > starts)


def strict_overlap_matrix(
    starts: np.ndarray,
    ends: np.ndarray,
    other_starts: np.ndarray,
    other_ends: np.ndarray,
) -> np.ndarray:
    """Pairwise strict positive-duration overlap between two interval sets.

    This is the one definition of "strict overlap": event-level ``is_swr``
    and every SWR-overlap consumer (``nonlocal_event_rule``'s
    ``get_overlap_times``, ``classify_swr_overlap``,
    ``classify_swr_overlap_geometry`` and ``event_strict_overlap_keys``, the
    classified event table's SWR matcher, the detector comparison's
    ``overlap_pairs``). The module docstring tabulates it beside the closed
    and open tests (:func:`overlaps_intervals`, :func:`overlaps_open`).

    Parameters
    ----------
    starts, ends : np.ndarray, shape (n_intervals,)
        Bounds of the primary intervals, in seconds.
    other_starts, other_ends : np.ndarray, shape (n_other,)
        Bounds of the intervals tested against, in seconds.

    Returns
    -------
    np.ndarray of bool, shape (n_intervals, n_other)
        ``True`` where both intervals are finite with strictly positive
        duration (:func:`positive_duration_interval_mask`) and they share
        positive duration: ``other_end > start`` and ``other_start < end``.
        Intervals that only touch at a boundary share zero duration and are
        ``False``; a zero-duration interval overlaps nothing.
    """
    starts = np.asarray(starts, dtype=float)
    ends = np.asarray(ends, dtype=float)
    other_starts = np.asarray(other_starts, dtype=float)
    other_ends = np.asarray(other_ends, dtype=float)
    return (
        positive_duration_interval_mask(starts, ends)[:, None]
        & positive_duration_interval_mask(other_starts, other_ends)[None, :]
        & (other_ends[None, :] > starts[:, None])
        & (other_starts[None, :] < ends[:, None])
    )


def strict_containment_matrix(
    starts: np.ndarray,
    ends: np.ndarray,
    other_starts: np.ndarray,
    other_ends: np.ndarray,
) -> np.ndarray:
    """Pairwise: the other interval strictly overlaps the primary one
    (:func:`strict_overlap_matrix`) and contains it, bounds equal allowed.

    The containment of the SWR-overlap classes: an event inside one SWR is
    ``swr_contained`` (``nonlocal_event_rule.classify_swr_overlap_geometry``),
    and that SWR is the one the classified event table pairs it with.

    Parameters
    ----------
    starts, ends : np.ndarray, shape (n_intervals,)
        Bounds of the primary intervals, in seconds.
    other_starts, other_ends : np.ndarray, shape (n_other,)
        Bounds of the intervals tested against, in seconds.

    Returns
    -------
    np.ndarray of bool, shape (n_intervals, n_other)
        ``True`` where the pair strictly overlaps, ``other_start <= start``
        and ``other_end >= end``.
    """
    starts = np.asarray(starts, dtype=float)
    ends = np.asarray(ends, dtype=float)
    other_starts = np.asarray(other_starts, dtype=float)
    other_ends = np.asarray(other_ends, dtype=float)
    return (
        strict_overlap_matrix(starts, ends, other_starts, other_ends)
        & (other_starts[None, :] <= starts[:, None])
        & (other_ends[None, :] >= ends[:, None])
    )


def contiguous_true_runs(mask: NDArray) -> NDArray:
    """Half-open ``[start, stop)`` sample bounds of each contiguous True run.

    Parameters
    ----------
    mask : NDArray of bool, shape (n_time,)

    Returns
    -------
    NDArray of int, shape (n_runs, 2)
        One row per run; ``mask[start:stop]`` is all True and is bounded by
        False (or by the array's ends) on both sides.
    """
    flat = np.asarray(mask, dtype=bool)
    if flat.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    padded = np.concatenate([[False], flat, [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return edges.reshape(-1, 2).astype(np.int64)


def window_blocks(
    statistic: NDArray[np.floating],
    *,
    core: float,
    extension: float,
    core_run: int,
    gap: int,
) -> NDArray[np.int64]:
    """Blocks of windows: a core run, extended, near blocks merged (the
    artifact detector's rule S, ``detection.artifacts.detect.s_cores``, and the
    noise rule N2, ``event_definition.noise_rules``).

    1. A core is a run of at least `core_run` windows with
       ``statistic >= core``.
    2. A block is the run of windows with ``statistic >= extension`` that holds
       a core.
    3. Blocks at most `gap` windows apart merge, the gap windows included.

    Parameters
    ----------
    statistic : ndarray, shape (n_windows,)
        NaN never fires.
    core, extension : float
        The core and extension levels (``extension <= core``).
    core_run : int
        Windows a core needs.
    gap : int
        Blocks with at most this many windows between them merge.

    Returns
    -------
    ndarray of int, shape (n_blocks, 2)
        Half-open ``[first, stop)`` window indices, in order.
    """
    values = np.asarray(statistic, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        above_core = values >= core
        above_extension = values >= extension
    runs = contiguous_true_runs(above_core)
    cores = runs[(runs[:, 1] - runs[:, 0]) >= core_run]
    if cores.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    in_core = np.zeros(values.size + 1, dtype=np.int64)
    np.add.at(in_core, cores[:, 0], 1)
    np.add.at(in_core, cores[:, 1], -1)
    cores_before = np.r_[0, np.cumsum(np.cumsum(in_core)[:-1] > 0)]
    extended = contiguous_true_runs(above_extension)
    holds_core = (cores_before[extended[:, 1]] - cores_before[extended[:, 0]]) > 0
    blocks = extended[holds_core]
    starts = np.flatnonzero(np.r_[True, (blocks[1:, 0] - blocks[:-1, 1]) > gap])
    merged = np.column_stack(
        [blocks[starts, 0], np.maximum.reduceat(blocks[:, 1], starts)]
    )
    return merged.astype(np.int64)


def sample_step(time: NDArray) -> float:
    """The sample step of a time grid: the median of its successive differences.

    Parameters
    ----------
    time : NDArray, shape (n_time,)
        Sample times in seconds, at least two.

    Returns
    -------
    float
        Seconds. The median, so a gap in the grid does not move it.
    """
    return float(np.median(np.diff(time)))


def minimum_run_samples(time: np.ndarray, minimum_duration: float) -> int:
    """How many consecutive samples a run needs to last ``minimum_duration``.

    The duration in samples of the median step, rounded half up. The median
    step is read from timestamps that a float64 resolves only to one spacing
    at the largest time (about 2.4e-7 s at a 1.6e9 s clock). So the count
    allows that error before it rounds: on the decode grid, whose median step
    reads 2.0000935 ms, 15 ms is 7.49965 samples and gives 8, as 7.5 samples
    do on an exact 2 ms grid. ``ripple_detection.core.minimum_sample_count``
    allows only 1e-6 samples and gives 7
    (``docs/known_issues/nonlocal_minimum_duration_rounding.md``). Every
    detector on the 2 ms grid counts with it: the non-local event rule
    (``nonlocal_event_rule.get_confident_times``) and the MUA detector
    (through :func:`minimum_duration_on_grid`).

    Parameters
    ----------
    time : np.ndarray, shape (n_time,)
        Sample times in seconds, increasing.
    minimum_duration : float
        Seconds.

    Returns
    -------
    int
        At least 1. Fewer than two samples give 1.

    Raises
    ------
    ValueError
        If the median step is not positive and finite.

    Examples
    --------
    >>> minimum_run_samples(1.6e9 + 0.002 * np.arange(100), 0.015)
    8
    >>> minimum_run_samples(0.005 * np.arange(100), 0.015)
    3
    """
    time = np.asarray(time, dtype=float)
    if time.size < 2:
        return 1
    step = float(np.median(np.diff(time)))
    if not np.isfinite(step) or step <= 0:
        raise ValueError(
            f"The median timestamp step is {step}, so no duration can be converted "
            "to a sample count. Check that time is increasing and in seconds."
        )
    samples = minimum_duration / step
    # the median step is off by up to one spacing of the clock's float64
    resolution = float(np.spacing(np.max(np.abs(time))))
    tolerance = samples * resolution / step + 1e-6
    return max(1, int(np.floor(samples + 0.5 + tolerance)))


def minimum_duration_on_grid(time: NDArray, minimum_duration: float) -> float:
    """The duration a ``ripple_detection`` detector is given so that it counts
    :func:`minimum_run_samples` samples.

    The package converts a minimum duration to samples with
    ``ripple_detection.core.minimum_sample_count`` (half up, with a 1e-6
    tolerance), which gives 7 for 15 ms on the 2 ms decode grid. Where the two
    counts differ, the detector is given ``n`` median steps, which the package
    converts to exactly ``n`` (half a sample from either rounding edge); where
    they agree, it is given `minimum_duration` itself. The package is not
    changed.

    Parameters
    ----------
    time : NDArray, shape (n_time,)
        The detector's time grid, seconds, increasing.
    minimum_duration : float
        Seconds.

    Returns
    -------
    float
        Seconds.
    """
    from ripple_detection.core import minimum_sample_count

    time = np.asarray(time, dtype=float)
    n_samples = minimum_run_samples(time, minimum_duration)
    if minimum_sample_count(time, minimum_duration) == n_samples:
        return float(minimum_duration)
    return n_samples * sample_step(time)


GAP_STEP_RATIO = 1.5
"""A timestamp step over this many sample steps is a gap (``ripple_detection``'s
rule)."""


def max_step_s(sample_step_s: float) -> float:
    """The longest timestamp step that is not a gap in a grid of this step.

    Parameters
    ----------
    sample_step_s : float
        The grid's sample step in seconds: :func:`sample_step`, the median of
        some steps, or a nominal step.

    Returns
    -------
    float
        ``GAP_STEP_RATIO * sample_step_s`` seconds. A step longer than this is
        a gap.
    """
    return GAP_STEP_RATIO * sample_step_s


def decoder_time_bin(spike_times: NDArray, time: NDArray) -> NDArray[np.intp]:
    """The decode bin of each spike, as the decoder assigns it.

    ``np.digitize(spike_times, time[1:-1])``, the rule of ``non_local_detector``
    (``likelihoods.common.get_spikecount_per_time_bin``,
    ``get_spike_time_bin_ind``). With ``n = time.size`` and ``time`` ascending,
    a spike at ``t`` goes to bin

    - ``0`` when ``t < time[1]``, so also every spike before ``time[0]``;
    - ``k`` when ``time[k] <= t < time[k + 1]``, for ``1 <= k <= n - 3``: a spike
      exactly on a bin time ``time[k]`` goes to bin ``k``, the bin that starts
      there;
    - ``n - 2`` when ``t >= time[n - 2]``, so also every spike after
      ``time[-1]`` and a NaN.

    Bin ``n - 1`` is never assigned. Nothing is dropped here: a caller that
    keeps only the spikes in ``[time[0], time[-1]]``, as the decoder does,
    selects them first.

    Parameters
    ----------
    spike_times : NDArray, shape (n_spikes,)
        Spike times in seconds.
    time : NDArray, shape (n_time,)
        The decode's time grid in seconds, ascending, at least two samples.

    Returns
    -------
    NDArray of intp, shape (n_spikes,)
        Each spike's bin, in ``0..n_time - 2``.
    """
    return np.digitize(spike_times, time[1:-1])


def get_spikecount_per_time_bin(spike_times: NDArray, time: NDArray) -> NDArray:
    """Bin spike times into time bins.

    Parameters
    ----------
    spike_times : NDArray, shape (n_spikes,)
        Spike times in seconds.
    time : NDArray, shape (n_time_bins,)
        Time bin starts (left edges) in seconds — i.e. each ``time[i]``
        is the start of bin ``i``, not its center. Matches the
        sample-bin-start convention used by the data loader's
        multiunit pipeline. Spike ``s`` is assigned to bin ``i`` where
        ``time[i] <= s < time[i+1]``; spikes at exactly ``time[-1]``
        fall in the last bin.

    Returns
    -------
    NDArray, shape (n_time_bins,)
        Spike counts per time bin.

    """
    spike_times = spike_times[
        np.logical_and(spike_times >= time[0], spike_times <= time[-1])
    ]
    # ``np.digitize(s, time[1:])`` produces indices ``0..N-1`` against
    # a ``minlength=N`` bincount, so all output bins are reachable.
    # The previous ``time[1:-1]`` form maxed out at index ``N-2``,
    # leaving the final bin unreachable: e.g. with
    # ``time=[0,1,2,3]``, spikes at 2.5 and 3.0 both landed in bin 2
    # and bin 3 stayed at zero.
    return np.bincount(
        np.digitize(spike_times, time[1:]),
        minlength=time.shape[0],
    )
