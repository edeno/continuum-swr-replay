"""Which times lie inside a well visit.

A well visit is one port experience: from the animal's first nose-poke in at a
reward well (``arrival_time``) to its final poke-out there (``departure_time``);
consecutive re-pokes at the same well are one visit. A time ``t`` is inside a
visit when ``arrival_time <= t < departure_time``, so the sample of the first
poke-in is inside and the sample of the final poke-out is outside.

This is the one statement of that rule. The per-sample ``occupancy_state`` of
the table builders (``behavior.covariates.context``) is made with it, and the
well-visit label of an event or a stop (``visit_context``) summarizes those
per-sample states; a quantity summed over time (seconds, SWRs, per-bin scores)
is restricted to the visits with :func:`in_well_visit` on its own time grid.
Immobility and excluded time are separate rules (``immobility``,
``analyzed_time``).

Inside a visit, a time is analyzed only up to the cap on the time since the
visit's first poke-in (``analysis.constants.VISIT_TIME_CAP_S``):
:func:`within_visit_time_cap` is the one statement of that rule. A time inside
an active analysis exclusion is not analyzed either
(``analysis_exclusions.ActiveExclusions``, a required keyword of every caller).

Two selections read these rules: :func:`in_analyzed_visit_time` for a sample (a
quantity summed over samples: seconds, time bins, per-bin scores, an SWR
counted by its first sample), and :func:`window_in_analyzed_visit_time` for a
window (an event, a period, a quiet window), which belongs to the visit time
in which it starts and leaves the analyses when any of its time touches an
active exclusion, as a table's row does (``analysis_exclusions.exclusion_labels``
and ``cohort_selection.select_analyzed_events``).
"""

from __future__ import annotations

import numpy as np

from continuum_swr_replay.analysis.constants import VISIT_TIME_CAP_S
from continuum_swr_replay.analysis.event_definition.analysis_exclusions import (
    NO_EXCLUSIONS,
    ActiveExclusions,
)

__all__ = [
    "analyzed_visit_index",
    "check_visit_time_cap",
    "in_analyzed_visit_time",
    "in_well_visit",
    "well_visit_index",
    "window_in_analyzed_visit_time",
    "within_visit_time_cap",
]


def well_visit_index(
    times: np.ndarray, arrival_times: np.ndarray, departure_times: np.ndarray
) -> np.ndarray:
    """The visit each time lies in.

    Parameters
    ----------
    times : np.ndarray, shape (n_times,)
        Times (s), in any order.
    arrival_times, departure_times : np.ndarray, shape (n_visits,)
        Each visit's first poke-in and final poke-out (s), in time order
        (``arrival_times`` ascending), as the port experiences give them.

    Returns
    -------
    np.ndarray of int, shape (n_times,)
        The position, in ``arrival_times``, of the last visit that began at or
        before the time, when the time is before that visit's final poke-out;
        -1 otherwise (before the first visit, or between two visits).

    Raises
    ------
    ValueError
        If the two visit arrays differ in length or ``arrival_times`` is not
        ascending.
    """
    times = np.asarray(times, dtype=float)
    arrivals = np.asarray(arrival_times, dtype=float)
    departures = np.asarray(departure_times, dtype=float)
    if arrivals.shape != departures.shape or arrivals.ndim != 1:
        raise ValueError(
            "arrival_times and departure_times must be one-dimensional and of "
            f"one length; got shapes {arrivals.shape} and {departures.shape}"
        )
    if (np.diff(arrivals) < 0).any():
        raise ValueError("arrival_times must be in ascending order")
    if arrivals.size == 0:
        return np.full(times.shape, -1, dtype=np.int64)
    last_begun = np.searchsorted(arrivals, times, side="right") - 1
    inside = (last_begun >= 0) & (times < departures[np.clip(last_begun, 0, None)])
    return np.where(inside, last_begun, -1).astype(np.int64)


def in_well_visit(
    times: np.ndarray, arrival_times: np.ndarray, departure_times: np.ndarray
) -> np.ndarray:
    """True where a time is inside a well visit (``arrival <= t < departure``),
    with NO cap on the time since arrival.

    Not the analyzed time (:func:`in_analyzed_visit_time`): only the code that
    labels the visits and checks the labels reads it; a repository test
    refuses every other caller.

    Parameters
    ----------
    times : np.ndarray, shape (n_times,)
        Times (s), for example a decode frame's index.
    arrival_times, departure_times : np.ndarray, shape (n_visits,)
        As :func:`well_visit_index`.

    Returns
    -------
    np.ndarray of bool, shape (n_times,)
    """
    return well_visit_index(times, arrival_times, departure_times) >= 0


def in_analyzed_visit_time(
    times: np.ndarray,
    arrival_times: np.ndarray,
    departure_times: np.ndarray,
    cap_s: float | None = VISIT_TIME_CAP_S,
    *,
    exclusions: ActiveExclusions,
) -> np.ndarray:
    """True where a time is analyzed visit time: inside a well visit
    (``arrival <= t < departure``), no later than the cap after that visit's
    first poke-in (:func:`within_visit_time_cap`), and in no active analysis
    exclusion. The one time mask of a quantity summed over the visits
    (seconds, time bins, SWRs by their first sample, per-bin scores).

    Parameters
    ----------
    times : np.ndarray, shape (n_times,)
        Times (s).
    arrival_times, departure_times : np.ndarray, shape (n_visits,)
        As :func:`well_visit_index`.
    cap_s : float or None
        The cap (s); None: no cap (a sensitivity check only).
    exclusions : ActiveExclusions
        The epoch's analysis exclusions and the active reasons
        (``analysis_exclusions.active_epoch_exclusions``), or
        ``analysis_exclusions.NO_EXCLUSIONS`` on purpose.

    Returns
    -------
    np.ndarray of bool, shape (n_times,)
    """
    return (
        analyzed_visit_index(
            times, arrival_times, departure_times, cap_s, exclusions=exclusions
        )
        >= 0
    )


def window_in_analyzed_visit_time(
    starts: np.ndarray,
    ends: np.ndarray,
    arrival_times: np.ndarray,
    departure_times: np.ndarray,
    cap_s: float | None = VISIT_TIME_CAP_S,
    *,
    exclusions: ActiveExclusions,
) -> np.ndarray:
    """True for each window the analyses read: its start is inside a well
    visit and no later than the cap after that visit's first poke-in (a window
    belongs to the time when it starts), and no time of the whole window
    ``[start, end]`` touches an active analysis exclusion (closed, the tables'
    labeling rule, ``analysis_exclusions.ActiveExclusions.window_mask``). The one
    selection of a window that is not a table's row: an event read from
    another table, a No-Spike period, a quiet window.

    Parameters
    ----------
    starts, ends : np.ndarray, shape (n_windows,)
        Each window's first and last time (s).
    arrival_times, departure_times : np.ndarray, shape (n_visits,)
        As :func:`well_visit_index`.
    cap_s : float or None
        The cap (s); None: no cap (a sensitivity check only).
    exclusions : ActiveExclusions
        As :func:`in_analyzed_visit_time`.

    Returns
    -------
    np.ndarray of bool, shape (n_windows,)

    Raises
    ------
    ValueError
        If `starts` and `ends` differ in shape, or a window ends before it
        starts.
    """
    starts = np.asarray(starts, dtype=float)
    ends = np.asarray(ends, dtype=float)
    if starts.shape != ends.shape or (ends < starts).any():
        raise ValueError("each window needs a start and an end no earlier than it")
    in_visit = in_analyzed_visit_time(
        starts, arrival_times, departure_times, cap_s, exclusions=NO_EXCLUSIONS
    )
    return in_visit & ~exclusions.window_mask(starts, ends)


def analyzed_visit_index(
    times: np.ndarray,
    arrival_times: np.ndarray,
    departure_times: np.ndarray,
    cap_s: float | None = VISIT_TIME_CAP_S,
    *,
    exclusions: ActiveExclusions,
) -> np.ndarray:
    """The visit each analyzed time lies in (:func:`well_visit_index`), -1
    where the time is not analyzed visit time (outside every visit, later
    than the cap after its visit's first poke-in, or in an active analysis
    exclusion; :func:`in_analyzed_visit_time`).

    Returns
    -------
    np.ndarray of int, shape (n_times,)
    """
    times = np.asarray(times, dtype=float)
    visit = well_visit_index(times, arrival_times, departure_times)
    visit = np.where(exclusions.mask(times), -1, visit).astype(np.int64)
    if cap_s is None:
        return visit
    inside = visit >= 0
    since = times[inside] - np.asarray(arrival_times, dtype=float)[visit[inside]]
    keep = np.zeros(visit.shape, dtype=bool)
    keep[inside] = within_visit_time_cap(since, cap_s)
    return np.where(keep, visit, -1).astype(np.int64)


def within_visit_time_cap(
    time_since_arrival_s: np.ndarray, cap_s: float | None = VISIT_TIME_CAP_S
) -> np.ndarray:
    """True where a time since a visit's first poke-in is analyzed: at most
    the cap (``t <= cap_s``; a time exactly at the cap is in, a time strictly
    later is out). The one rule of the cap
    (``analysis.constants.VISIT_TIME_CAP_S``, the lead's decision of
    2026-12-06).

    Parameters
    ----------
    time_since_arrival_s : np.ndarray, shape (n_times,)
        Each time's seconds since its visit's first poke-in (finite, >= 0).
    cap_s : float or None
        The cap (s, positive and finite); None: no cap (every time is
        analyzed).

    Returns
    -------
    np.ndarray of bool, shape (n_times,)

    Raises
    ------
    ValueError
        If ``cap_s`` is not None and not positive and finite, or a time is
        not finite or is negative (a time outside every visit has no time
        since arrival: select the visits first).
    """
    t = np.asarray(time_since_arrival_s, dtype=float)
    if not np.isfinite(t).all() or (t < 0).any():
        raise ValueError(
            "a time since arrival is missing, infinite or negative: the cap reads "
            "the times inside a visit"
        )
    check_visit_time_cap(cap_s)
    if cap_s is None:
        return np.ones(t.shape, dtype=bool)
    return t <= cap_s


def check_visit_time_cap(cap_s: float | None) -> None:
    """Refuse a cap that is not None and not positive and finite (s)."""
    if cap_s is not None and not (np.isfinite(cap_s) and cap_s > 0):
        raise ValueError(f"the visit time cap must be None or positive: {cap_s!r}")
