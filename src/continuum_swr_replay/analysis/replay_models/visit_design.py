"""The well-visit time-bin design of the event-rate models.

:func:`visit_timebins` cuts every immobility stop of one session into
``RATE_BIN_S`` bins and gives each bin what a rate model of one event kind
reads: its well-visit label, its visit and stretch, its at-risk seconds, the
event starts of the kind it holds, the three visit clocks and the reward
history known at its time. The visits are the session's port experiences.

**Where the bins lie.** A stop's analyzed time is its span
``[stop_start, stop_end]`` less excluded time
(``event_definition.analyzed_time.excluded_intervals``). That time is cut at
the well visits' boundaries (``event_definition.well_visits``: a time is inside
a visit from its first poke-in, included, to its final poke-out, not included),
so a stop that crosses the final poke-out gives bins up to it and a stop that
starts before the first poke-in gives bins from it. Bins are laid from the start
of each piece; the last bin of a piece is partial. A bin therefore lies wholly
inside or wholly outside a visit, and wholly outside excluded time.

**Labels.** A bin inside a visit is ``in_visit`` and carries the visit's
``well_visit_id``. A bin outside every visit carries its stop's
``visit_context``, except that the bins after the final poke-out of a stop that
starts inside a visit (``spans_visit_end``) are ``after_visit_at_well``: the
stop's own label names the time where the stop starts, and these bins are not
in the time the analyses read. So ``select_visit_context_uncapped(bins)`` keeps exactly
the bins inside the visits (no bin is ``spans_visit_end``), and with them
exactly the events of the default event set
(``analysis.constants.STARTS_IN_WELL_VISIT``): an event belongs to the time
when it starts, and an event starts inside a visit exactly when its start lies
in an in-visit bin. The rate and the content models analyze the same events.

**At-risk time.** A bin's ``exposure`` is its length less the time in which no
event start can be recorded: the time inside an event of either kind and the
dead time after its end, ``[event start, event end + dead time)`` (the dead
time is ``parameters.NON_LOCAL_DEAD_TIME_S``, one decode sample, 2 ms: the
sample after an event's last sample is below the threshold, and a start
recorded at a sample stands for a crossing in the sample interval before it,
so only the first 2 ms after the end cannot give a recorded start). A bin with
no at-risk time left is dropped. The two kinds share one risk set: an event of
a kind can start only while no event is ongoing and no dead time runs, so the
bins of the SWR and the No SWR designs are the same bins with the same
exposure. Events must be at least the minimum gap apart
(``parameters.NON_LOCAL_MIN_GAP_S``, two decode samples, 4 ms: the earliest
sample that can start the next event); a start closer to the end of the event
before it, by more than 1e-5 s, is refused: the event rule cannot give it. A
start exactly at the minimum gap is counted, with the 2 ms between the end of
the dead time and it as its at-risk time. An event start of the modeled kind
is counted in the bin that holds the at-risk time just before it (a bin is
``(left, right]`` for counting), so an event that starts on a bin edge is
counted in the bin that ends there. A start with no at-risk time just before
it (it starts, within 1e-5 s, where a piece of analyzed time begins or where
the dead time after an event of either kind ends, or at or before its bin's
first at-risk instant) is not counted and is reported in the bins' ``attrs``
(``n_starts_not_at_risk``, by reason; ``after_event`` is empty when the events
are at least the minimum gap apart and the minimum gap is longer than the dead
time). So a counted start lies after its bin's ``risk_start_s``, and no event
in its bin's history ends after it.

**Event history.** :func:`past_events_in_visit` gives, for each in-visit
bin, the past events of the bin's visit: the analyzed events of either kind
that start inside the same visit (the events the models analyze,
``cohort_selection.select_visit_context_uncapped``) and ended at or before the bin's
first at-risk instant (``risk_start_s``: the left edge, or the end of the
dead time after the chain of events ongoing there), within a longest lag, with
the lag from each event's end to that instant. A lag is therefore at least the
dead time. The input
of the history terms. History does not cross a visit boundary: an event of
another visit, or one that starts before the visit's first poke-in, is not a
past event of the bin.

**Timing.** The two clocks that count down (``time_until_visit_end_s``,
``time_until_stretch_end_s``) embed when the animal will next move or leave:
they are future-referencing (``covariate_timing.FUTURE_REFERENCING``), and a
model that uses them is descriptive
(``covariate_timing.assert_predictor_timing(..., descriptive=True)``).

**Reward history.** A bin's ``known_reward_outcome_lag_1..10`` are the
outcomes of the port experiences known at its left edge
(``behavior.covariates.history.lagged_trial_rewards``), most recent first: the
outcome of the visit a bin lies in is lag 1 from the first bin that starts at
or after that outcome became known, also in a stop that began before the
visit's first poke-in.

:func:`interval_coverage_by_bin` gives the seconds of each bin an interval
covers, which :func:`visit_timebins` uses.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    excluded_intervals_by_session,
)
from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    select_visit_context_uncapped,
)
from continuum_swr_replay.analysis.event_definition.well_visits import (
    check_visit_time_cap,
    well_visit_index,
)
from continuum_swr_replay.columns import require_columns
from continuum_swr_replay.intervals import intersect, subtract
from continuum_swr_replay.parameters import NON_LOCAL_DEAD_TIME_S, NON_LOCAL_MIN_GAP_S
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

from ..behavior.covariates.history import lagged_trial_rewards
from ..behavior.design_constants import REWARD_HISTORY_N_LAGS
from ..constants import IN_WELL_VISIT, STARTS_IN_WELL_VISIT
from ..event_tables.visit_context import visit_intervals
from .declared_tests import KINDS
from .series_form import RATE_BIN_S

__all__ = [
    "EVENT_KINDS",
    "HISTORY_ONLY",
    "KIND_GIVEN_AN_EVENT",
    "TIME_TOLERANCE_S",
    "VISIT_BIN_COLUMNS",
    "interval_coverage_by_bin",
    "past_events_in_visit",
    "visit_timebins",
]

#: The event kinds of the non-local event table, by their ``is_swr`` value.
EVENT_KINDS: dict[str, bool] = dict(zip(KINDS, (True, False), strict=True))

#: The ``kind`` of the rows and fits of the kind given an event
#: (``event_kind_model``): rows that are event starts, not bins.
KIND_GIVEN_AN_EVENT = "SWR given an event"


REWARD_LAG_COLUMNS: tuple[str, ...] = tuple(
    f"known_reward_outcome_lag_{j}" for j in range(1, REWARD_HISTORY_N_LAGS + 1)
)

#: The columns :func:`visit_timebins` returns, in order.
VISIT_BIN_COLUMNS: tuple[str, ...] = (
    *SESSION_COLUMNS,
    "stop_id",
    "visit_context",
    "well_visit_id",
    "visit_stretch_index",
    "bin_start_s",
    "bin_end_s",
    "exposure",
    "risk_start_s",
    "split_at_risk",
    "count",
    "time_since_visit_start_s",
    "time_until_visit_end_s",
    "time_until_stretch_end_s",
    *REWARD_LAG_COLUMNS,
)

#: Seconds below which two times are one (absolute session times carry about
#: 2e-7 s of rounding; a decode sample is 2 ms). Also the at-risk seconds below
#: which a bin is wholly inside an event. The design's time tolerance, for a
#: reader that matches its times too.
TIME_TOLERANCE_S = 1e-5

#: The label of the bins after the final poke-out of a stop that starts inside
#: a visit.
_AFTER_VISIT = "after_visit_at_well"

#: Why an event start has no at-risk time before it: it is at the start of a
#: piece of analyzed time (a stop's first sample, a first poke-in, a final
#: poke-out, the end of excluded time), or an event of either kind fills the
#: bin before it.
_NOT_AT_RISK_REASONS = (
    "stop_start",
    "poke_in",
    "poke_out",
    "excluded_end",
    "after_event",
)

_STOP_COLUMNS = (
    *SESSION_COLUMNS,
    "stop_id",
    "stop_start",
    "stop_end",
    "visit_context",
    "overlapping_visit_id",
    "visit_first_poke_in_s",
    "visit_last_poke_out_s",
    "visit_stretch_index",
)

_EVENT_COLUMNS = (
    "event_start_s",
    "event_end_s",
    "visit_context",
    "well_visit_id",
    "time_since_visit_start_s",
    "time_until_visit_end_s",
)


#: The optional column of the events that marks one that happened but is not
#: analyzed: it takes its time and is a past event of the later bins, and is
#: never counted (``visit_cohort._as_excluded_time`` sets it).
HISTORY_ONLY = "history_only"


def interval_coverage_by_bin(
    segment: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    horizon: np.ndarray,
    *,
    bin_s: float,
) -> pd.DataFrame:
    """Seconds of each bin of a segment that an interval covers.

    The bins of a segment are ``[j * bin_s, (j + 1) * bin_s)``, ``j = 0, 1,
    ...``, in seconds from the segment's origin, up to ``horizon``.

    Parameters
    ----------
    segment : np.ndarray, shape (n_intervals,)
        The segment each interval lies in (any hashable id).
    start, end : np.ndarray, shape (n_intervals,)
        Each interval's bounds, in seconds from its segment's origin. The part
        before 0 or past ``horizon`` is not counted.
    horizon : np.ndarray, shape (n_intervals,)
        The end of the interval's segment's bins (s from its origin).
    bin_s : float
        Bin width (s).

    Returns
    -------
    pd.DataFrame
        ``segment``, ``binj`` and ``covered_s``: one row per touched bin,
        overlapping intervals summed.
    """
    start = np.maximum(np.asarray(start, dtype=float), 0.0)
    end = np.minimum(np.asarray(end, dtype=float), np.asarray(horizon, dtype=float))
    keep = end > start
    start, end, segment = start[keep], end[keep], np.asarray(segment)[keep]
    first = np.floor(start / bin_s + 1e-9).astype(int)
    last = np.maximum(np.ceil(end / bin_s - 1e-9).astype(int) - 1, first)
    n_bins = last - first + 1
    rep = np.repeat(np.arange(len(start)), n_bins)
    binj = first[rep] + (
        np.arange(len(rep)) - np.repeat(np.cumsum(n_bins) - n_bins, n_bins)
    )
    piece = np.minimum(end[rep], (binj + 1) * bin_s) - np.maximum(
        start[rep], binj * bin_s
    )
    return (
        pd.DataFrame(
            {
                "segment": segment[rep],
                "binj": binj,
                "covered_s": np.clip(piece, 0.0, None),
            }
        )
        .groupby(["segment", "binj"], as_index=False)["covered_s"]
        .sum()
    )


def visit_timebins(
    stop_table: pd.DataFrame,
    events: pd.DataFrame,
    port_experiences: pd.DataFrame,
    *,
    kind: str | None,
    bin_s: float = RATE_BIN_S,
    excluded_intervals: pd.DataFrame | None = None,
    dead_time_s: float = NON_LOCAL_DEAD_TIME_S,
    min_gap_s: float = NON_LOCAL_MIN_GAP_S,
    visit_time_cap_s: float | None = None,
) -> pd.DataFrame:
    """The time bins of one session's stops, for the rate of one event kind.

    Parameters
    ----------
    stop_table : pd.DataFrame
        The stop table's rows of one session (unique ``stop_id``), with
        ``stop_start``, ``stop_end``, ``visit_context`` and the visit columns
        ``overlapping_visit_id``, ``visit_first_poke_in_s``,
        ``visit_last_poke_out_s`` and ``visit_stretch_index``
        (``event_tables.visit_context.stop_visit_columns``).
    events : pd.DataFrame
        The session's events (an event table: ``event_start_s``,
        ``event_end_s``, ``visit_context``, ``well_visit_id``,
        ``time_since_visit_start_s``, ``time_until_visit_end_s``, and
        ``is_swr`` when ``kind`` is given) and the session columns. Rows of
        other sessions are ignored; a non-empty frame must hold rows of this
        session (a session with no events passes an empty frame). Events of
        every kind reduce the at-risk time; only the kind's are counted; all of
        them are checked against the visits. An event True in the optional
        column :data:`HISTORY_ONLY` reduces the at-risk time and is never
        counted (nor listed as a start not at risk); it may lie in excluded time.
    port_experiences : pd.DataFrame
        The session's port experiences (one per visit, ``experience_id`` 0, 1,
        ... in time order), as the table builders take them
        (``session_cache.load_behavioral_context``): the visits and
        the reward outcomes.
    kind : {"SWR", "No SWR"} or None
        The events modeled, by ``is_swr`` (:data:`EVENT_KINDS`); None models
        every event.
    bin_s : float
        Bin width (s); default ``RATE_BIN_S``.
    excluded_intervals : pd.DataFrame, optional
        The session's excluded time: the session columns, ``start_time`` and
        ``end_time`` (absolute s). Rows of other sessions are ignored; a
        non-empty frame must hold rows of this session (a session with no
        excluded time passes an empty frame). None reads it from the SWR
        source (``analyzed_time.excluded_intervals_by_session``).
    dead_time_s : float
        The time after an event's end that cannot give a recorded start (s,
        finite, >= 0), left out of the at-risk time:
        ``parameters.NON_LOCAL_DEAD_TIME_S`` for the non-local events
        (default); an event source with another rule gives its own.
    min_gap_s : float
        The shortest gap from an event's end to the next start that the event
        rule can give (s, finite, >= 0): ``parameters.NON_LOCAL_MIN_GAP_S``
        for the non-local events (default). A closer start is refused.
    visit_time_cap_s : float or None
        The cap on the time since a visit's first poke-in (s;
        ``analysis.constants.VISIT_TIME_CAP_S``): the analyzed time inside a
        visit is cut at ``first poke-in + cap``, so that no bin lies across
        it (the bin before the cut ends there, partial, as at a poke-out). The
        bins after the cut are returned as every other in-visit bin; the
        cohort step leaves them out (``visit_cohort.cohort_rows``). An event
        that starts exactly at the cut is counted in the bin that ends there
        (a time at the cap is analyzed, ``well_visits.within_visit_time_cap``).
        None (default): no cut.

    Returns
    -------
    pd.DataFrame
        One row per bin with at-risk time, in time order; columns
        :data:`VISIT_BIN_COLUMNS`:

        - ``animal``, ``session_date``, ``epoch``, ``stop_id``: the bin's stop.
        - ``visit_context``: ``in_visit`` inside a visit; outside, the stop's
          label, or ``after_visit_at_well`` after the final poke-out of a stop
          that starts inside a visit.
        - ``well_visit_id`` (``Int64``): the visit the bin lies in; missing
          outside a visit.
        - ``visit_stretch_index`` (``Int64``): the stop's index among the
          stretches of the bin's visit (the stop table's); missing outside a
          visit, and for the bins of a stop in a visit that is not the stop's
          ``overlapping_visit_id`` (the earlier visit of a stop across two).
        - ``bin_start_s``, ``bin_end_s``: the bin's bounds (absolute s); the
          last bin of a piece of analyzed time ends with it.
        - ``exposure``: at-risk seconds, ``bin_end_s - bin_start_s`` less the
          time inside an event of either kind and the dead time after it
          (> 0).
        - ``risk_start_s``: the bin's first at-risk instant: its left edge, or,
          when an event of either kind or the dead time after it is ongoing
          there, the end of the dead time after the chain of events from the
          edge (each starting within 1e-5 s of the end of the dead time of
          the one before). The history of the bin is read at it; every other
          covariate at the left edge.
        - ``split_at_risk``: the bin's at-risk time is in two pieces: after
          its first at-risk instant an event starts, and at-risk time follows
          the end of the chain from it (with its dead time) inside the bin;
          ``attrs["n_bins_split_at_risk"]`` counts them. The bin is not split.
        - ``count``: the starts of the kind's events in the bin.
        - ``time_since_visit_start_s``, ``time_until_visit_end_s``,
          ``time_until_stretch_end_s``: at the bin's center ``c``,
          ``c - first poke-in``, ``final poke-out - c`` and ``min(stop_end,
          final poke-out) - c``; NaN outside a visit.
        - ``known_reward_outcome_lag_1..10``: the outcomes of the port
          experiences known at the bin's left edge, most recent first
          (``lagged_trial_rewards``; NaN where fewer are known); lag 1 is the
          last known outcome.

        ``attrs`` holds ``n_bins_not_at_risk`` (bins wholly inside events,
        dropped), ``n_starts_not_at_risk`` (event starts of the kind in those
        bins, not counted: an event that starts at the start of a piece of
        analyzed time, a stop's first sample, a first poke-in, a final poke-out
        or the end of excluded time, and fills the piece's first bin has no
        at-risk time before it, nor has one that starts right where the dead
        time after an event of either kind ends, the event and its dead time
        filling the bin before it;
        ``starts_not_at_risk_s`` lists their start times,
        ``starts_not_at_risk_reason`` each one's reason, and
        ``n_starts_not_at_risk_by_reason`` counts them by ``stop_start``,
        ``poke_in``, ``poke_out``, ``excluded_end`` and ``after_event``).

    Raises
    ------
    ValueError
        If ``stop_table`` holds no stop or more than one session, ``events``
        or ``excluded_intervals`` lacks the session columns or holds rows of
        other sessions only, ``kind`` is unknown, ``dead_time_s`` or
        ``min_gap_s`` is not finite and >= 0, an event starts less than
        ``min_gap_s`` after the
        end of the event before it (of one kind or of the two; also two events
        that overlap), an event of the kind starts
        outside every
        stop's analyzed time, or an event's label disagrees with its bin's
        (the event and stop tables place the visits differently), or a stop's
        or an event's visit times disagree with the port experiences.

    Notes
    -----
    In-visit exposure plus the time of all the events and of their dead times
    inside in-visit analyzed time equals the sum of the stop table's
    ``in_visit_immobile_s`` (up to the at-risk floor of 1e-5 s per dropped
    bin). A stop across two
    visits gives bins in both: those in the earlier visit carry its
    ``well_visit_id`` and no stretch index.
    """
    if kind is not None and kind not in EVENT_KINDS:
        raise ValueError(f"kind must be one of {sorted(EVENT_KINDS)} or None: {kind!r}")
    for name, value in (("dead_time_s", dead_time_s), ("min_gap_s", min_gap_s)):
        if not (np.isfinite(value) and value >= 0):
            raise ValueError(f"{name} must be finite and >= 0: {value!r}")
    require_columns(stop_table, list(_STOP_COLUMNS), "stop_table (visit bins)")
    require_columns(
        events,
        [*_EVENT_COLUMNS, *(["is_swr"] if kind is not None else [])],
        "events (visit bins)",
    )
    sessions = stop_table[list(SESSION_COLUMNS)].drop_duplicates()
    if len(sessions) > 1:
        raise ValueError(
            f"visit_timebins builds one session; stop_table holds {len(sessions)}"
        )
    if not len(sessions):
        raise ValueError("visit_timebins needs the stops of one session; got none")
    events = _of_session(events, sessions, "events (visit bins)")
    if excluded_intervals is None:
        excluded_intervals = excluded_intervals_by_session(stop_table)
    excluded = _of_session(
        excluded_intervals, sessions, "excluded_intervals (visit bins)"
    )[["start_time", "end_time"]].to_numpy(dtype=float)

    stops = stop_table.sort_values("stop_start", kind="stable").reset_index(drop=True)
    stop_start = stops["stop_start"].to_numpy(dtype=float)
    stop_end = stops["stop_end"].to_numpy(dtype=float)
    # each visit's id is its index (``experience_id`` runs 0, 1, ...)
    arrival, departure, _ = visit_intervals(port_experiences)
    visit_id = np.arange(arrival.size, dtype=np.int64)
    _check_visit_times(stops, events, arrival, departure)

    # The analyzed time of the stops, cut at the visit boundaries (and at the
    # cap on the time since each visit's first poke-in).
    check_visit_time_cap(visit_time_cap_s)
    analyzed = subtract(np.column_stack([stop_start, stop_end]), excluded)
    visits = np.column_stack([arrival, departure])
    cuts = _cap_cuts(arrival, departure, visit_time_cap_s)
    inside_visits = _split_at(intersect(analyzed, visits), cuts)
    pieces = np.vstack([inside_visits, subtract(analyzed, visits)])
    pieces = pieces[np.argsort(pieces[:, 0], kind="stable")]
    piece_start, piece_end = pieces[:, 0], pieces[:, 1]
    piece_stop = np.searchsorted(stop_start, piece_start, side="right") - 1
    piece_visit = well_visit_index((piece_start + piece_end) / 2, arrival, departure)

    # Bins laid from each piece's start; the last one ends with the piece.
    length = piece_end - piece_start
    n_bins = np.maximum(np.ceil((length - TIME_TOLERANCE_S) / bin_s), 1).astype(int)
    first_bin = np.cumsum(n_bins) - n_bins
    bin_piece = np.repeat(np.arange(len(pieces)), n_bins)
    binj = np.arange(len(bin_piece)) - first_bin[bin_piece]
    # Seconds from the piece's start, so the bins' lengths sum to the piece's.
    left = binj * bin_s
    right = np.where(binj == n_bins[bin_piece] - 1, length[bin_piece], left + bin_s)
    bin_start = piece_start[bin_piece] + left
    bin_end = piece_start[bin_piece] + right

    # The at-risk time: the bins less the time in which no start can be
    # recorded, each event of either kind and the dead time after its end.
    every = events.sort_values("event_start_s", kind="stable")
    every_start = every["event_start_s"].to_numpy(dtype=float)
    every_end = every["event_end_s"].to_numpy(dtype=float)
    gap = every_start[1:] - every_end[:-1]
    close = gap < min_gap_s - TIME_TOLERANCE_S
    if close.any():
        first = int(np.flatnonzero(close)[0]) + 1
        raise ValueError(
            f"{int(close.sum())} event(s) start less than the minimum gap "
            f"({min_gap_s} s) after the end of the event before them, or "
            "overlap it (of one kind or of the two; the first at "
            f"{every_start[first]:.6f} s, {gap[first - 1]:.6f} s after the end "
            "before it); the event rule cannot record such a start"
        )
    # Each event's blocked time, [start, end + dead time). Where the next
    # event starts before the end of the dead time (a minimum gap shorter
    # than the dead time), the blocked time ends at that start, so the
    # blocked times are disjoint.
    blocked_end = every_end + dead_time_s
    blocked_end[:-1] = np.minimum(blocked_end[:-1], every_start[1:])
    covered = _covered_by_bin(
        every_start,
        blocked_end,
        piece_start,
        piece_end,
        n_bins,
        first_bin,
        bin_s=bin_s,
    )
    exposure = (right - left) - covered
    # The first at-risk instant compares times with the 1e-5 s tolerance; at
    # epoch seconds (resolution 2.4e-7 s) ``t + 1e-5`` rounds, so the
    # comparisons are made on times from the session's first piece, as the
    # exposure is made on times from each piece's start: the two then agree.
    origin = piece_start[0] if piece_start.size else 0.0
    risk_start, split = _first_at_risk(
        every_start - origin, blocked_end - origin, bin_start - origin, bin_end - origin
    )
    risk_start = risk_start + origin

    kind_events = every if kind is None else every[every["is_swr"] == EVENT_KINDS[kind]]
    if HISTORY_ONLY in kind_events:
        kind_events = kind_events[~kind_events[HISTORY_ONLY].to_numpy(dtype=bool)]
    ev_start = kind_events["event_start_s"].to_numpy(dtype=float)

    # Each start in the bin that holds the at-risk time just before it.
    start_piece = np.searchsorted(piece_start, ev_start, side="right") - 1
    placed = (start_piece >= 0) & (ev_start < piece_end[np.clip(start_piece, 0, None)])
    if not placed.all():
        raise ValueError(
            f"{int((~placed).sum())} event(s) of the kind start outside every "
            "stop's analyzed time (first at "
            f"{ev_start[~placed][0]:.6f} s); the event and stop tables disagree"
        )
    # A start exactly at a cut of the cap (a time at the cap is analyzed) is
    # counted in the bin that ends at the cut, the last of the piece before it.
    before = np.clip(start_piece - 1, 0, None)
    at_cut = (
        (start_piece > 0)
        & (ev_start == piece_start[start_piece])
        & np.isin(ev_start, cuts)
        & (piece_end[before] == ev_start)
    )
    start_piece = np.where(at_cut, start_piece - 1, start_piece)
    offset = ev_start - piece_start[start_piece]
    start_binj = np.clip(
        np.ceil((offset - TIME_TOLERANCE_S) / bin_s).astype(int) - 1,
        0,
        n_bins[start_piece] - 1,
    )
    start_bin = first_bin[start_piece] + start_binj
    # A start is counted only with at-risk time just before it: it lies after
    # its bin's first at-risk instant, and after the end of the dead time of
    # the event before it (of either kind), each by more than 1e-5 s. So no
    # counted start is at or before its bin's ``risk_start_s``, and no event
    # in its bin's history ends after it.
    place = np.searchsorted(every_start, ev_start)
    previous_end = np.where(
        place > 0, every_end[np.clip(place - 1, 0, None)] + dead_time_s, -np.inf
    )
    # on times from the first piece, as the first at-risk instant
    lost = (
        ~(exposure > TIME_TOLERANCE_S)[start_bin]
        | (ev_start - origin <= (risk_start[start_bin] - origin) + TIME_TOLERANCE_S)
        | (ev_start - origin <= (previous_end - origin) + TIME_TOLERANCE_S)
    )
    count = np.bincount(start_bin[~lost], minlength=len(bin_start)).astype(float)

    in_visit_start = piece_visit[start_piece] >= 0
    labeled_in = kind_events["visit_context"].isin(STARTS_IN_WELL_VISIT).to_numpy()
    if np.any(in_visit_start != labeled_in):
        raise ValueError(
            f"{int((in_visit_start != labeled_in).sum())} event(s) of the kind "
            "have a visit_context that disagrees with whether their start lies "
            "inside a visit; the event and stop tables place the visits "
            "differently"
        )

    bin_stop = piece_stop[bin_piece]
    bin_visit = piece_visit[bin_piece]
    inside = bin_visit >= 0
    stop_label = stops["visit_context"].to_numpy(dtype=object)[bin_stop]
    label = np.where(
        inside,
        IN_WELL_VISIT,
        np.where(np.isin(stop_label, STARTS_IN_WELL_VISIT), _AFTER_VISIT, stop_label),
    )
    # The bin's visit; index -1 (outside every visit) reads the NaN pad.
    bin_arrival = np.append(arrival, np.nan)[bin_visit]
    bin_departure = np.append(departure, np.nan)[bin_visit]
    bin_visit_id = np.append(visit_id.astype(float), np.nan)[bin_visit]
    # The clocks at the bin's center, from differences of nearby times.
    center = (left + right) / 2
    origin = piece_start[bin_piece]
    since = (origin - bin_arrival) + center
    until = (bin_departure - origin) - center
    until_stretch = (np.minimum(stop_end[bin_stop], bin_departure) - origin) - center
    stop_visit = stops["overlapping_visit_id"].to_numpy(dtype=float, na_value=np.nan)
    own_visit = stop_visit[bin_stop] == bin_visit_id
    stretch = pd.array(
        stops["visit_stretch_index"].to_numpy(dtype=float, na_value=np.nan)[bin_stop],
        dtype="Int64",
    )
    stretch[~own_visit] = pd.NA

    # The outcomes known at each bin's left edge.
    lags = lagged_trial_rewards(bin_start, port_experiences, REWARD_HISTORY_N_LAGS)

    out = pd.DataFrame(
        {
            **{
                column: np.repeat(sessions[column].to_numpy(), len(bin_start))
                for column in SESSION_COLUMNS
            },
            "stop_id": stops["stop_id"].to_numpy()[bin_stop],
            "visit_context": label,
            "well_visit_id": pd.array(bin_visit_id, dtype="Int64"),
            "visit_stretch_index": stretch,
            "bin_start_s": bin_start,
            "bin_end_s": bin_end,
            "exposure": exposure,
            "risk_start_s": risk_start,
            "split_at_risk": split,
            "count": count,
            "time_since_visit_start_s": since,
            "time_until_visit_end_s": until,
            "time_until_stretch_end_s": until_stretch,
            **{column: lags[:, j] for j, column in enumerate(REWARD_LAG_COLUMNS)},
        }
    )
    at_risk = exposure > TIME_TOLERANCE_S
    out = out.loc[at_risk].reset_index(drop=True)
    out.attrs["n_bins_not_at_risk"] = int((~at_risk).sum())
    out.attrs["n_bins_split_at_risk"] = int(split[at_risk].sum())
    out.attrs["n_starts_not_at_risk"] = int(lost.sum())
    out.attrs["starts_not_at_risk_s"] = ev_start[lost].tolist()
    # Why: the start of the piece it starts at, or an event of either kind
    # whose time and dead time fill the bin before it.
    at_piece_start = offset < TIME_TOLERANCE_S
    reason = np.where(
        at_piece_start,
        _piece_start_reason(piece_start, stop_start[piece_stop], arrival, departure)[
            start_piece
        ],
        "after_event",
    )
    out.attrs["n_starts_not_at_risk_by_reason"] = {
        name: int((reason[lost] == name).sum()) for name in _NOT_AT_RISK_REASONS
    }
    out.attrs["starts_not_at_risk_reason"] = reason[lost].tolist()
    return out


def past_events_in_visit(
    bins: pd.DataFrame,
    events: pd.DataFrame,
    *,
    max_lag_s: float,
) -> pd.DataFrame:
    """The past events of each in-visit bin, of either kind, in the bin's visit.

    An event is a past event of a bin when it is an event of the bin's visit
    and it ended at or before the bin's first at-risk instant
    (``risk_start_s``, :func:`visit_timebins`: the left edge, or the end of
    the dead time after an event ongoing there), at most ``max_lag_s`` before
    it: ``0 <= risk_start_s - event_end_s <= max_lag_s``, each bound with a
    tolerance of 1e-5 s (an event that ends up to 1e-5 s after that instant,
    or up to 1e-5 s before the window, is kept; its ``lag_from_end_s`` is then 0 or up to
    ``max_lag_s + 1e-5``). The rule uses only the past: at the bin's first
    at-risk instant every past event has ended, and its kind is known at its
    end. An event of the visit is one of
    the events the models analyze that starts inside the visit
    (``cohort_selection.select_visit_context_uncapped`` with its default,
    ``analysis.constants.STARTS_IN_WELL_VISIT``) and carries the visit's
    ``well_visit_id``. So an event that starts before the visit's first
    poke-in (also in the same stop), or in another visit, is not a past event
    of the bin, and an event dropped by the analyzed-time rule
    (``analyzed_time.excluded_intervals``) is not in ``events``. An event
    ongoing at a bin's left edge whose dead time ends inside the bin is a
    past event of that bin at the lag of the dead time (its at-risk time
    starts there) and of the bins after it: with the bins of
    :func:`visit_timebins`, no lag is shorter than the dead time. An event
    that starts after the bin's first at-risk instant is not a past event of
    the bin, though it may end inside it (a bin whose
    at-risk time is in two pieces, ``split_at_risk``); it is a past event of
    the bins after it. A bin outside
    every visit has no past event. History crosses excluded time inside a
    visit: an event before an excluded gap is a past event of the bins after
    it. An event dropped by the event rule or the excluded-time rule is in
    neither the history nor (``visit_timebins``) the exposure.

    Parameters
    ----------
    bins : pd.DataFrame
        One session's bins (:func:`visit_timebins`, before or after a
        selection), with the session columns, ``well_visit_id`` and
        ``risk_start_s`` and a unique index.
    events : pd.DataFrame
        The session's events (rows of other sessions are ignored), with the
        session columns, ``event_start_s``, ``event_end_s``, ``is_swr``
        (boolean, no missing value), ``visit_context`` and
        ``well_visit_id``.
    max_lag_s : float
        The longest lag from an event's end to the bin's first at-risk instant
        (``risk_start_s``; s, finite, >= 0).

    Returns
    -------
    pd.DataFrame
        One row per (bin, past event), in bin then event-end order:
        ``bin_index`` (the bin's index label in ``bins``), ``is_swr``,
        ``event_start_s``, ``event_end_s`` and ``lag_from_end_s``
        (``risk_start_s - event_end_s``, >= 0).

    Raises
    ------
    ValueError
        If ``bins`` holds more than one session or its index is not unique,
        ``max_lag_s`` is not finite and >= 0, ``is_swr`` is not boolean or
        has a missing value, an event of a visit has no ``well_visit_id``, or
        an event is given twice (the same start, end and kind).
    """
    require_columns(
        bins,
        [*SESSION_COLUMNS, "well_visit_id", "risk_start_s"],
        "bins (past events)",
    )
    require_columns(
        events,
        [
            *SESSION_COLUMNS,
            "event_start_s",
            "event_end_s",
            "is_swr",
            "visit_context",
            "well_visit_id",
        ],
        "events (past events)",
    )
    if not bins.index.is_unique:
        raise ValueError("bins (past events) needs a unique index: bin_index names it")
    if not (np.isfinite(max_lag_s) and max_lag_s >= 0):
        raise ValueError(f"max_lag_s must be finite and >= 0: {max_lag_s!r}")
    is_swr = events["is_swr"]
    if (
        is_swr.isna().any()
        or pd.api.types.infer_dtype(is_swr, skipna=False) != "boolean"
    ):
        raise ValueError(
            "events (past events): is_swr must be boolean with no missing value"
        )
    sessions = bins[list(SESSION_COLUMNS)].drop_duplicates()
    if len(sessions) > 1:
        raise ValueError(f"bins (past events) of one session; got {len(sessions)}")
    if len(sessions):
        events = _of_session(events, sessions, "events (past events)")
    of_visits = select_visit_context_uncapped(events)
    twice = of_visits.duplicated(["event_start_s", "event_end_s", "is_swr"])
    if twice.any():
        raise ValueError(
            f"events (past events): {int(twice.sum())} event(s) given twice (the "
            "same start, end and kind)"
        )
    if of_visits["well_visit_id"].isna().any():
        raise ValueError(
            "events (past events): an event that starts inside a visit has no "
            "well_visit_id"
        )
    ordered = of_visits.sort_values("event_end_s", kind="stable")
    ev_start = ordered["event_start_s"].to_numpy(dtype=float)
    ev_end = ordered["event_end_s"].to_numpy(dtype=float)
    ev_visit = ordered["well_visit_id"].to_numpy(dtype=np.int64)
    bin_visit = bins["well_visit_id"].to_numpy(dtype=float, na_value=np.nan)
    bin_start = bins["risk_start_s"].to_numpy(dtype=float)

    # The candidate events of each bin by their end, then those of its visit.
    lo = np.searchsorted(ev_end, bin_start - max_lag_s - TIME_TOLERANCE_S, "left")
    hi = np.searchsorted(ev_end, bin_start + TIME_TOLERANCE_S, "right")
    n_pairs = np.where(np.isnan(bin_visit), 0, np.maximum(hi - lo, 0))
    pair_bin = np.repeat(np.arange(len(bin_start)), n_pairs)
    pair_event = lo[pair_bin] + (
        np.arange(len(pair_bin)) - np.repeat(np.cumsum(n_pairs) - n_pairs, n_pairs)
    )
    same = ev_visit[pair_event] == bin_visit[pair_bin]
    pair_bin, pair_event = pair_bin[same], pair_event[same]
    return pd.DataFrame(
        {
            "bin_index": bins.index.to_numpy()[pair_bin],
            "is_swr": ordered["is_swr"].to_numpy(dtype=bool)[pair_event],
            "event_start_s": ev_start[pair_event],
            "event_end_s": ev_end[pair_event],
            "lag_from_end_s": np.maximum(bin_start[pair_bin] - ev_end[pair_event], 0.0),
        }
    )


def _chain_end(
    ev_start: np.ndarray, ev_end: np.ndarray, t: np.ndarray, until: np.ndarray
) -> np.ndarray:
    """The first instant at or after each ``t`` that no blocked time covers:
    ``t``, or, while an event's blocked time is ongoing there (the event
    starts at or before the instant, within 1e-5 s, and its blocked time ends
    after it), the end of that blocked time; followed while the instant is
    before ``until`` (less 1e-5 s). ``ev_end`` is the end of each event's
    blocked time (its end plus the dead time); the blocked times are sorted
    by start and disjoint."""
    tol = TIME_TOLERANCE_S
    t = np.asarray(t, dtype=float).copy()
    if not ev_start.size:
        return t
    while True:
        j = np.searchsorted(ev_start, t + tol, side="right") - 1
        ongoing = (j >= 0) & (ev_end[np.clip(j, 0, None)] > t + tol)
        ongoing &= t < until - tol
        if not ongoing.any():
            return t
        t[ongoing] = ev_end[j[ongoing]]


def _first_at_risk(
    ev_start: np.ndarray,
    ev_end: np.ndarray,
    bin_start: np.ndarray,
    bin_end: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Each bin's first at-risk instant, and whether its at-risk time is in
    two pieces.

    The first at-risk instant is the bin's left edge, unless the blocked
    time of an event of either kind (the event and the dead time after it)
    is ongoing there (the event starts at or before the edge, within 1e-5 s,
    and its blocked time ends after it): then it is the end of the chain of
    blocked times from the edge, each starting within 1e-5 s of the end of
    the one before (``_chain_end``). A bin wholly inside blocked time gets
    its right edge (it has no at-risk time and is dropped). A bin's at-risk
    time is in two pieces when, after its first at-risk instant, an event
    starts (by more than 1e-5 s) and the chain from it ends more than 1e-5 s
    before the right edge, so that at-risk time follows it.

    Parameters
    ----------
    ev_start, ev_end : np.ndarray, shape (n_events,)
        Each event's blocked time, from its start to its end plus the dead
        time, of both kinds, sorted by start, disjoint.
    bin_start, bin_end : np.ndarray, shape (n_bins,)

    Returns
    -------
    risk_start : np.ndarray, shape (n_bins,)
    split : np.ndarray of bool, shape (n_bins,)
    """
    tol = TIME_TOLERANCE_S
    risk = np.minimum(_chain_end(ev_start, ev_end, bin_start, bin_end), bin_end)
    split = np.zeros(bin_start.size, dtype=bool)
    if ev_start.size:
        k = np.searchsorted(ev_start, risk + tol, side="right")
        has = k < ev_start.size
        kk = np.clip(k, 0, ev_start.size - 1)
        inside = has & (ev_start[kk] < bin_end - tol)
        after = _chain_end(
            ev_start, ev_end, np.where(inside, ev_start[kk], bin_end), bin_end
        )
        split = inside & (after < bin_end - tol)
    return risk, split


def _cap_cuts(
    arrival: np.ndarray, departure: np.ndarray, cap_s: float | None
) -> np.ndarray:
    """The cut of each visit that lasts longer than the cap: ``first poke-in
    + cap`` (absolute s), in visit order; none with no cap."""
    if cap_s is None:
        return np.empty(0)
    cut = arrival + cap_s
    return cut[cut < departure]


def _split_at(intervals: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    """Disjoint, sorted ``intervals`` (shape ``(n, 2)``) split at the
    ``cuts`` that lie strictly inside one, shape ``(n + n_inside, 2)``."""
    if not cuts.size or not len(intervals):
        return intervals
    k = np.clip(np.searchsorted(intervals[:, 0], cuts, side="right") - 1, 0, None)
    cuts = cuts[(cuts > intervals[k, 0]) & (cuts < intervals[k, 1])]
    starts = np.sort(np.concatenate([intervals[:, 0], cuts]))
    ends = np.sort(np.concatenate([cuts, intervals[:, 1]]))
    return np.column_stack([starts, ends])


def _piece_start_reason(
    piece_start: np.ndarray,
    piece_stop_start: np.ndarray,
    arrival: np.ndarray,
    departure: np.ndarray,
) -> np.ndarray:
    """What begins each piece of analyzed time, shape (n_pieces,).

    ``"stop_start"`` (its stop's first sample), ``"poke_in"``, ``"poke_out"``
    or, for the rest, ``"excluded_end"`` (a piece begins only at one of these).
    """

    def _at(times: np.ndarray) -> np.ndarray:
        if not times.size:
            return np.zeros(piece_start.shape, dtype=bool)
        return (np.abs(piece_start[:, None] - times[None, :]) < TIME_TOLERANCE_S).any(
            axis=1
        )

    reason = np.full(piece_start.shape, "excluded_end", dtype=object)
    reason[_at(departure)] = "poke_out"
    reason[_at(arrival)] = "poke_in"
    reason[np.abs(piece_start - piece_stop_start) < TIME_TOLERANCE_S] = "stop_start"
    return reason


def _of_session(frame: pd.DataFrame, sessions: pd.DataFrame, name: str) -> pd.DataFrame:
    """The rows of ``frame`` in the one session of ``sessions``.

    The session columns are compared as text, so an integer ``session_date``
    matches its string.

    Raises
    ------
    ValueError
        If ``frame`` lacks a session column, or is not empty but holds no row
        of the session (the frames name the session differently).
    """
    require_columns(frame, list(SESSION_COLUMNS), name)
    key = sessions.iloc[0]
    keep = np.logical_and.reduce(
        [
            frame[column].astype(str).to_numpy() == str(key[column])
            for column in SESSION_COLUMNS
        ]
    )
    if len(frame) and not keep.any():
        raise ValueError(
            f"{name} holds {len(frame)} row(s) and no row of the session "
            f"{tuple(str(key[column]) for column in SESSION_COLUMNS)}; pass an "
            "empty frame for a session with none"
        )
    return frame.loc[keep]


def _check_visit_times(
    stops: pd.DataFrame,
    events: pd.DataFrame,
    arrival: np.ndarray,
    departure: np.ndarray,
) -> None:
    """Raise unless the stops' and events' visits are the port experiences'.

    A stop's ``overlapping_visit_id`` must name a visit with its
    ``visit_first_poke_in_s`` and ``visit_last_poke_out_s``, and an event's
    ``well_visit_id`` a visit with the poke times its clocks give.
    """
    stop_visit = stops["overlapping_visit_id"].to_numpy(dtype=float, na_value=np.nan)
    event_visit = events["well_visit_id"].to_numpy(dtype=float, na_value=np.nan)
    start = events["event_start_s"].to_numpy(dtype=float)
    checks = {
        "stop": (
            stop_visit,
            stops["visit_first_poke_in_s"].to_numpy(dtype=float),
            stops["visit_last_poke_out_s"].to_numpy(dtype=float),
        ),
        "event": (
            event_visit,
            start - events["time_since_visit_start_s"].to_numpy(dtype=float),
            start + events["time_until_visit_end_s"].to_numpy(dtype=float),
        ),
    }
    for name, (visit, first_in, last_out) in checks.items():
        placed = ~np.isnan(visit)
        index = visit[placed].astype(np.int64)
        known = (index >= 0) & (index < len(arrival))
        bad = ~known
        bad[known] = (
            np.abs(first_in[placed][known] - arrival[index[known]]) > TIME_TOLERANCE_S
        ) | (
            np.abs(last_out[placed][known] - departure[index[known]]) > TIME_TOLERANCE_S
        )
        if bad.any():
            raise ValueError(
                f"{int(bad.sum())} {name}(s) name a visit whose poke times "
                "disagree with the port experiences; the tables and the port "
                "experiences are of different builds"
            )


def _covered_by_bin(
    ev_start: np.ndarray,
    ev_end: np.ndarray,
    piece_start: np.ndarray,
    piece_end: np.ndarray,
    n_bins: np.ndarray,
    first_bin: np.ndarray,
    *,
    bin_s: float,
) -> np.ndarray:
    """Seconds of each bin inside an interval (an event's blocked time),
    shape (n_bins_total,)."""
    # The pieces each event overlaps: those that end after it starts and start
    # before it ends (pieces are disjoint and in time order).
    lo = np.searchsorted(piece_end, ev_start, side="right")
    hi = np.searchsorted(piece_start, ev_end, side="left")
    n_pairs = np.maximum(hi - lo, 0)
    event = np.repeat(np.arange(len(ev_start)), n_pairs)
    piece = lo[event] + (
        np.arange(len(event)) - np.repeat(np.cumsum(n_pairs) - n_pairs, n_pairs)
    )
    cover = interval_coverage_by_bin(
        piece,
        ev_start[event] - piece_start[piece],
        ev_end[event] - piece_start[piece],
        piece_end[piece] - piece_start[piece],
        bin_s=bin_s,
    )
    segment = cover["segment"].to_numpy(dtype=np.int64)
    # The last bin of a piece runs to the piece's end, past a whole bin.
    binj = np.minimum(cover["binj"].to_numpy(), n_bins[segment] - 1)
    covered = np.zeros(int(n_bins.sum()))
    np.add.at(covered, first_bin[segment] + binj, cover["covered_s"].to_numpy())
    return covered
