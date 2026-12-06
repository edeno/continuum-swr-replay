"""The rows, the cells and the event sets of the mPFC series, for one recording day.

The mPFC series fits one Poisson model per medial-prefrontal cell per
recording day (one NWB file) to the cell's spike counts in the bins of the
day's epochs. This module gives what such a fit reads, and no model: the
cells, the rows with their covariates, the spike counts on the rows, and the
event sets the kernels are built on.

**Cells.** The cortical units of a day come from one spike sorting over the
whole day (``data_loaders.spikes.PFC_SORTING_RESTRICTION``), so a unit is one
cluster in every epoch of the day. A cell's id (:data:`CELL`) is its place in
the day's list of units (``data_loaders.spikes.get_pfc_units``), with the
unit's sort group and its unit id within the sort group beside it
(:func:`day_cells`). A cell with no spike in an epoch keeps its column there,
with zero counts.

**Rows.** One row per bin of an epoch's time axis (the decode's 2 ms axis; a
bin is ``[time[i], time[i + 1])``, the last one a step long) that is

- inside the time the rate series' bins cover: the in-visit time of the
  immobility stops (``visit_design.visit_timebins``: a stop's span less
  excluded time, cut at the visit boundaries, so a stop across the final
  poke-out gives rows up to it), read at the bin's left edge. The pieces are
  the rate design's own in-visit bins of the epoch with no event counted
  (``visit_cohort.cohort_rows`` with no events, which the caller builds for the
  visit table too); a 2 ms bin whose left edge lies in one of them is in
  the stop time. Head speed is not read again for a row: a sample still
  below the threshold outside every stop is not a row, and a sample of a stop
  above it is one (both counted);
- outside the reach of excluded time: no bin whose kernel window, its LEFT
  EDGE plus or minus ``half_width_s``, touches excluded time (the
  analyzed-time rule's intervals, closed). The reach is measured from the
  left edge, not from the bin's right edge.

Each row carries its epoch (the ``session`` of the models), its bin, the
visit's id and the rate series' visit covariates: the two clocks at the
bin's center (``time_since_visit_start_s``, ``time_until_visit_end_s``, as
``visit_design.visit_timebins`` makes them for its bins; a bin that starts
inside the visit and whose center lies past the final poke-out, by at most
half a bin, has 0 until leaving, not a negative time), the outcome columns
of ``series_form.outcome_columns`` (``rew``, the visit's outcome, the reward
history, the visit index and the well), and the rate series' visit table
(``visit_covariates.visit_covariates`` of the rate series' bins of the
epoch), joined on the visit by ``visit_covariates.attach_visit_covariates``.
A visit with no row in that table (no in-visit bin in the rate series' stops)
keeps its rows with those columns missing, counted. Every bin left out is
counted by its first reason (:data:`LEFT_OUT_REASONS`).

**The lead-in** (:func:`lead_in_bins`). A cell's own history at a row reads
the cell's spikes in the :func:`history_lags` bins of the epoch's time axis
before the row (75 bins of 2 ms, :data:`OWN_HISTORY_REACH_S`), whatever those
bins are: rows of the same piece or of another, or bins that are not rows
(the animal moving between two stops, the time before a visit), and never a
bin before the epoch's first. The history support of an epoch is its rows and,
for each piece (a run of rows of consecutive bins), the up to that many bins
before its first row that are not rows: the lead-in. The day stores each
cell's spikes on the lead-in bins (:attr:`DayRows.lead_in_counts`) beside its
spikes on the rows, counted by the same function (:func:`spike_counts`). No
lead-in bin lies in excluded time, and none is left out for it: a row's left
edge is more than ``half_width_s`` (250 ms) from excluded time, so the bins
that start within 150 ms before it are outside it (checked by
:func:`day_rows`).

**Event sets** (:data:`EVENT_SETS`), each one row per event with its start,
end and id:

- ``E_swr``, ``E_noswr`` and their union ``E_nonlocal``: the events of the
  content series' cohort (``content_cohort.content_rows``, whose selection is
  ``cohort_selection.select_visit_context``, after
  ``content_cohort.leave_out_not_at_risk`` with the rate design's own list,
  ``visit_cohort.not_at_risk_starts``), which are the rate series' events.
  Each carries the weights :data:`ARM_WEIGHTS`, the event's shares on four
  classes of arm of the content series (``content.plain_shares.arm_classes``,
  exactly Figure 5's classes; plan row M41, the lead, 2026-12-04 13:31 PST)
  and the recency of what it represents: ``cur`` the share on the arm of the
  current well (the row whose role is ``current``), ``prev`` the share on the
  arm of the previous well (the row whose role is ``previous``: there is a
  previous well and it is not the current well's; NaN for an event with no
  such row, so the event leaves the ``prev`` kernels only), ``trunk_cur`` the
  share on the trunk arm of the current patch (the class
  ``trunk_current_patch``: the row whose role is ``trunk`` on an arm of the
  current well's patch) and ``trunk_oth`` the summed share on the trunk arms
  of the two other patches (the class ``trunk_other_patches``). The reference
  class, with no weight, is the other leaf arms: those of the wells in the
  other patches (``leaf_other_patches``) with the current patch's other leaf
  arm when it is not the previous well's (``other_leaf_current_patch``). The
  four shares and the reference class's share sum to 1, so each share's
  kernel is the change in the response per unit of content moved from the
  reference class to its class. ``rec`` (plan row M41; its form is the
  author's proposal, agreed by the lead): over the event's rows where the content series' recency curve
  acts (``oth_visited`` 1, the visited other leaf arms, decision C11: not the
  current arm, not the previous well's, not an arm never visited in the
  session), the sum of the share times ``r - c``, ``r`` the content rows'
  recency (``log_trials_since_last_visit``, the log of the trials since the
  arm's well was last visited, clipped to 1 to 200, the column the content
  model reads) and ``c`` the day's center (:func:`recency_center`: the
  share-weighted mean of ``r`` over those rows of the day's events of both
  kinds, :attr:`DayRows.recency_center`); 0 for an event with no such arm.
  It acts within the reference class (the visited other leaf arms).
  It is the linear form "response change = sum over arms of share times
  (class level + slope times recency)", so an event with little content on
  those arms weighs little and no threshold is needed. Beside them ``rew`` (the rate series' ``rew`` at the event's start,
  ``series_form.outcome_columns``), as the content rows hold them
  (:func:`nonlocal_event_sets`). The caller builds the content rows with
  those functions; this package imports neither family.
- ``E_swr@lfp``: the events of ``E_swr`` (the same ids and rows), each with
  a second start, ``lfp_start_s``: the start of the SWR the classified table
  matched to it (``matched_swr_start``,
  ``event_definition.classified_table``: the containing SWR, or the earliest
  overlapping one). An event whose matched start is missing keeps NaN there,
  counted (:func:`swr_at_lfp_start`).
- ``E_lfp``: every SWR of the SWR source (the frame's speed- and
  artifact-gated ``SWR_event`` labels, ``analyzed_time.swr_intervals``) whose
  first sample is inside a well visit; ``E_lfp_only``: those that overlap no
  non-local event of the epoch and no window the analyzed-time rule dropped
  (:func:`swr_without_non_local`, :func:`artifact_dropped_events`)
  (:func:`lfp_event_sets`).
"""

from __future__ import annotations

import dataclasses
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from continuum_swr_replay.analysis.behavior.covariates.history import (
    prepare_port_experiences,
)
from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    select_visit_context,
)
from continuum_swr_replay.analysis.event_definition.eligibility import (
    EXCLUDED_TIME_REASONS,
    DropReason,
)
from continuum_swr_replay.analysis.event_definition.well_visits import (
    well_visit_index,
)
from continuum_swr_replay.columns import require_columns
from continuum_swr_replay.data_loaders.constants import TRACK_SEGMENT_TO_PATCH
from continuum_swr_replay.intervals import (
    interval_mask,
    merge_intervals,
    overlaps_open,
    pad_intervals,
)
from continuum_swr_replay.parameters import DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

from .. import declared_tests as dt
from .. import series_form as sf
from .. import visit_covariates as vc

__all__ = [
    "ARTIFACT_DROP_COLUMNS",
    "ARM_WEIGHTS",
    "CELL",
    "DayRows",
    "EVENT_SETS",
    "EpochInputs",
    "KERNEL_HALF_WIDTH_S",
    "LEAD_IN_COLUMNS",
    "LEFT_OUT_REASONS",
    "MATCHED_EVENT_SETS",
    "MATCHED_SETS",
    "OWN_HISTORY_REACH_S",
    "day_cells",
    "day_of",
    "day_rows",
    "dropped_reach",
    "epoch_codes",
    "epoch_rows",
    "event_epochs",
    "history_lags",
    "keep_rows",
    "lead_in_bins",
    "row_centers",
    "lfp_event_sets",
    "matched_event_sets",
    "nonlocal_event_sets",
    "artifact_dropped_events",
    "recency_center",
    "spike_counts",
    "swr_at_lfp_start",
    "swr_without_non_local",
    "with_matched_sets",
]

#: A cell's id: its place in the day's list of units.
CELL = "cell_id"

#: The kernel's half-width (s): a row's kernel window is its left edge plus
#: or minus this, and no row's window touches excluded time.
KERNEL_HALF_WIDTH_S = 0.25

#: The own history's reach (s): a row's own history reads the cell's spikes
#: in the bins that start up to this before the row's
#: (``models.OWN_MAX_LAG_S``).
OWN_HISTORY_REACH_S = 0.150

#: The columns of a lead-in bin (:attr:`DayRows.lead_in`).
LEAD_IN_COLUMNS: tuple[str, ...] = (*SESSION_COLUMNS, "bin", "bin_start_s", "bin_end_s")

#: Why a bin of an epoch is not a row, in the order the rules are applied: a
#: bin outside every visit (before the first poke-in, between two visits, at
#: or after the last final poke-out), then an in-visit bin outside the stops'
#: analyzed time, then a bin of that time whose kernel window touches
#: excluded time.
LEFT_OUT_REASONS: tuple[str, ...] = (
    "before_first_visit",
    "between_visits",
    "after_last_visit",
    "outside_stop",
    "kernel_reaches_excluded",
)

#: The event sets, by name.
EVENT_SETS: tuple[str, ...] = (
    "E_swr",
    "E_swr@lfp",
    "E_noswr",
    "E_nonlocal",
    "E_lfp",
    "E_lfp_only",
)

#: The matched-count sets (:func:`matched_event_sets`): each kind's set ->
#: its events drawn to match the ripple-only count, and the rest.
MATCHED_SETS: dict[str, tuple[str, str]] = {
    "E_swr": ("E_swr_matched", "E_swr_rest"),
    "E_noswr": ("E_noswr_matched", "E_noswr_rest"),
}

#: The matched-count sets, by name: not built by :func:`day_rows`, added to a
#: day by :func:`with_matched_sets` with the run's seed.
MATCHED_EVENT_SETS: tuple[str, ...] = tuple(n for p in MATCHED_SETS.values() for n in p)

#: The weights of a non-local event on the classes of arm (module docstring;
#: the content figures' classes, plan row M41): the current well's arm, the
#: previous well's arm, the current patch's trunk arm, the other patches'
#: trunk arms, and the share-weighted recency of the visited other leaf arms.
#: The other leaf arms are the reference class, with no weight. Plain labels:
#: "arm of the current well", "arm of the previous well", "trunk arm, same
#: patch", "trunk arms, other patches", "arms not visited recently".
ARM_WEIGHTS: tuple[str, ...] = ("cur", "prev", "trunk_cur", "trunk_oth", "rec")

#: The content rows' recency of the arm (``content_cohort.SINCE_VISIT``: the
#: log of the trials since the arm's well was last visited, clipped) and the
#: rows the content series' recency curve acts on
#: (``content_cohort.OTH_VISITED``: the other leaf arms visited before in the
#: session, decision C11).
_RECENCY = "log_trials_since_last_visit"
_RECENCY_ACTS = "oth_visited"

#: The non-local sets of each kind (``declared_tests.KINDS``).
_KIND_SETS = {dt.KINDS[0]: "E_swr", dt.KINDS[1]: "E_noswr"}

#: The content rows' columns read (``content_cohort.content_rows``): the
#: event, its kind, the arm, its role and share, the arm's recency and whether
#: the recency curve acts on it, the event's times, its visit and label, and
#: ``rew``.
_CONTENT_COLUMNS = (
    *SESSION_COLUMNS,
    "event_id",
    "kind",
    "candidate_arm",
    "role",
    "arm_fraction",
    _RECENCY,
    _RECENCY_ACTS,
    "event_start_s",
    "event_end_s",
    sf.UNIT,
    "visit_context",
    sf.REWARD,
)

#: The event-level columns of a non-local event set.
_EVENT_COLUMNS = (
    *SESSION_COLUMNS,
    "event_id",
    "kind",
    "event_start_s",
    "event_end_s",
    sf.UNIT,
    "visit_context",
)


# --- The rows of a day ---------------------------------------------------------------


def day_of(rows: pd.DataFrame) -> tuple[str, str]:
    """The recording day of the rows, ``(animal, session_date)``.

    Raises
    ------
    ValueError
        If the rows are of more than one day, or of none.
    """
    days = rows[["animal", "session_date"]].astype(str).drop_duplicates()
    if len(days) != 1:
        raise ValueError(f"the rows of one recording day, not {len(days)}")
    return tuple(days.iloc[0])


def row_centers(rows: pd.DataFrame) -> NDArray:
    """Each row's center (s), ``(bin_start_s + bin_end_s) / 2``, shape
    ``(n_rows,)``: the time a kernel's lag is measured to."""
    return (
        rows["bin_start_s"].to_numpy(dtype=float)
        + rows["bin_end_s"].to_numpy(dtype=float)
    ) / 2


def epoch_codes(rows: pd.DataFrame) -> tuple[list[tuple], NDArray]:
    """The epochs of the rows in the order they first appear, and each row's
    epoch as a code into them.

    Returns
    -------
    sessions : list of tuple of str
        ``(animal, session_date, epoch)``.
    codes : np.ndarray of int, shape (n_rows,)
    """
    # each column's codes, then the codes of their combination, both in the
    # order of first appearance (a MultiIndex's factorize is slow on many rows)
    key = np.zeros(len(rows), dtype=np.int64)
    levels = []
    for column in SESSION_COLUMNS:
        codes, uniques = pd.factorize(rows[column].astype(str))
        key = key * len(uniques) + codes
        levels.append(uniques)
    codes, combined = pd.factorize(key)
    sessions = []
    for value in combined.tolist():
        parts = []
        for uniques in reversed(levels):
            value, i = divmod(value, len(uniques))
            parts.append(str(uniques[i]))
        sessions.append(tuple(reversed(parts)))
    return sessions, codes.astype(np.int64)


def event_epochs(events: pd.DataFrame, sessions: list[tuple]) -> NDArray:
    """Each event's epoch as its place in ``sessions`` (-1 for an epoch not
    among them), shape ``(n_events,)``.

    Parameters
    ----------
    events : pd.DataFrame
        The session columns.
    sessions : list of tuple of str
        ``(animal, session_date, epoch)``, each once.
    """
    if not len(events) or not sessions:
        return np.full(len(events), -1, dtype=np.int64)
    keys = pd.MultiIndex.from_frame(events[list(SESSION_COLUMNS)].astype(str))
    places = pd.MultiIndex.from_tuples(sessions, names=keys.names)
    return places.get_indexer(keys).astype(np.int64)


# --- Cells ------------------------------------------------------------------------


def day_cells(units: pd.DataFrame) -> pd.DataFrame:
    """The day's cells, one per unit of the day's sorting, in its order.

    Parameters
    ----------
    units : pd.DataFrame
        One row per unit of the day, in the day's order
        (``data_loaders.spikes.get_pfc_units``): ``sort_group_id``,
        ``unit_id`` (within the sort group) and ``spike_times`` (an array of
        s per unit).

    Returns
    -------
    pd.DataFrame
        :data:`CELL` (0, 1, ...: the unit's place in the day's list),
        ``sort_group_id``, ``unit_id`` and ``n_spikes_day`` (the unit's spikes
        over the day).

    Raises
    ------
    ValueError
        If a column is missing or a (sort group, unit) pair is listed twice.
    """
    require_columns(units, ["sort_group_id", "unit_id", "spike_times"], "the units")
    if units.duplicated(["sort_group_id", "unit_id"]).any():
        raise ValueError("a (sort_group_id, unit_id) pair is listed twice")
    return pd.DataFrame(
        {
            CELL: np.arange(len(units), dtype=np.int64),
            "sort_group_id": units["sort_group_id"].to_numpy(),
            "unit_id": units["unit_id"].to_numpy(),
            "n_spikes_day": np.array(
                [np.size(s) for s in units["spike_times"]], dtype=np.int64
            ),
        }
    )


# --- The bins ---------------------------------------------------------------------


def _bin_edges(time: NDArray) -> NDArray:
    """The ``n_time + 1`` edges of the bins ``[time[i], time[i + 1])``, the last
    bin one median step long.

    Raises
    ------
    ValueError
        If the axis has fewer than two times or does not strictly increase.
    """
    time = np.asarray(time, dtype=float)
    if time.ndim != 1 or time.size < 2:
        raise ValueError("the time axis needs at least two times")
    step = np.diff(time)
    if not (step > 0).all():
        raise ValueError("the time axis must strictly increase")
    return np.append(time, time[-1] + np.median(step))


def spike_counts(
    spike_times: Sequence[NDArray], time: NDArray, bins: NDArray
) -> NDArray[np.unsignedinteger]:
    """Each cell's spikes in the given bins of an epoch's time axis.

    Parameters
    ----------
    spike_times : sequence of NDArray
        Each cell's spike times (s), in the day's order of the cells.
    time : NDArray, shape (n_time,)
        The epoch's bins' left edges (s), strictly increasing; a bin is
        ``[time[i], time[i + 1])``, the last one a median step long.
    bins : NDArray of int, shape (n_rows,)
        The bins wanted (positions in ``time``).

    Returns
    -------
    NDArray, shape (n_rows, n_cells)
        The counts, in the smallest unsigned dtype of 8, 16 or 32 bits that
        holds the largest one.
    """
    edges = _bin_edges(time)
    bins = np.asarray(bins, dtype=np.int64)
    n_time = edges.size - 1
    columns = []
    for spikes in spike_times:
        index = (
            np.searchsorted(edges, np.asarray(spikes, dtype=float), side="right") - 1
        )
        index = index[(index >= 0) & (index < n_time)]
        columns.append(np.bincount(index, minlength=n_time)[bins])
    counts = (
        np.column_stack(columns)
        if columns
        else np.zeros((bins.size, 0), dtype=np.int64)
    )
    largest = int(counts.max()) if counts.size else 0
    for dtype in (np.uint8, np.uint16, np.uint32):
        if largest <= np.iinfo(dtype).max:
            return counts.astype(dtype)
    raise ValueError(f"a bin holds {largest} spikes")


def history_lags(step: float) -> int:
    """The own history's lags in bins of ``step`` seconds: the bins that
    start within :data:`OWN_HISTORY_REACH_S` before a bin's start (75 at 2
    ms)."""
    return int(np.floor(OWN_HISTORY_REACH_S / step + 1e-9))


def lead_in_bins(bins: NDArray, n_lags: int) -> NDArray[np.int64]:
    """An epoch's lead-in: the bins before each piece of rows that its own
    history reads and that are not rows.

    Parameters
    ----------
    bins : NDArray of int, shape (n_rows,)
        The epoch's rows (positions on its time axis), increasing.
    n_lags : int
        The own history's lags in bins (:func:`history_lags`).

    Returns
    -------
    NDArray of int, shape (n_lead_in,)
        Increasing: for each piece (a run of consecutive ``bins``), the
        ``n_lags`` bins before its first, less those before bin 0 (the
        epoch's first bin) and those that are rows.
    """
    bins = np.asarray(bins, dtype=np.int64)
    if not bins.size or n_lags <= 0:
        return np.zeros(0, dtype=np.int64)
    if np.any(np.diff(bins) <= 0):
        raise ValueError("the rows' bins must increase")
    first = bins[np.r_[True, np.diff(bins) != 1]]
    span = (first[:, None] - np.arange(1, n_lags + 1)[None, :]).ravel()
    return np.setdiff1d(span[span >= 0], bins)


def epoch_rows(
    session: tuple[str, str, str],
    time: NDArray,
    head_speed: NDArray,
    port_experiences: pd.DataFrame,
    excluded_intervals: pd.DataFrame,
    visits: pd.DataFrame,
    visit_bins: pd.DataFrame,
    *,
    half_width_s: float = KERNEL_HALF_WIDTH_S,
    immobility_threshold: float = DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """One epoch's rows (module docstring) and the counts of the bins left out.

    Parameters
    ----------
    session : (animal, session_date, epoch)
    time : NDArray, shape (n_time,)
        The epoch's bins' left edges (s), strictly increasing.
    head_speed : NDArray, shape (n_time,)
        Head speed at each bin (cm/s); read only for the counts.
    port_experiences : pd.DataFrame
        The epoch's port experiences (the session cache's): the visits and
        their outcomes.
    excluded_intervals : pd.DataFrame
        The epoch's excluded time: ``start_time``, ``end_time`` (s, closed).
    visits : pd.DataFrame
        The rate series' visit table of the epoch
        (``visit_covariates.visit_covariates``); rows of other sessions are
        not read.
    visit_bins : pd.DataFrame
        The rate series' bins of the epoch with no event counted
        (``visit_cohort.cohort_rows(stops, no events, ...).rows``): ``bin_start_s``,
        ``bin_end_s``, ``well_visit_id`` and ``visit_context``; the in-visit
        ones (``select_visit_context``) are the stops' in-visit time.
    half_width_s : float
        The kernel's half-width (s), from the bin's left edge.
    immobility_threshold : float
        Speed (cm/s) below which a sample is still; for the counts only.

    Returns
    -------
    rows : pd.DataFrame
        One row per kept bin, in time order: the session columns, ``bin``
        (its position in ``time``), ``bin_start_s``, ``bin_end_s``,
        ``well_visit_id``, the two clocks, the columns of
        ``series_form.outcome_columns`` and ``visit_covariates.VISIT_COLUMNS``.
    left_out : dict
        ``n_bins``, ``n_rows``, each of :data:`LEFT_OUT_REASONS` (bins),
        ``rows_not_immobile`` (rows whose sample is not below the speed
        threshold), ``in_visit_immobile_outside_stop`` (in-visit samples below
        it outside every stop, not rows), and
        ``rows_without_visit_covariates`` and
        ``visits_without_visit_covariates`` (kept rows, and their visits, with
        no row in ``visits``).

    Raises
    ------
    ValueError
        If ``head_speed`` is not one value per bin, the time axis is not
        strictly increasing, or a stop bin's visit is not the visit of its
        samples.
    """
    time = np.asarray(time, dtype=float)
    speed = np.asarray(head_speed, dtype=float)
    if speed.shape != time.shape:
        raise ValueError(
            f"head_speed must be one value per bin: {speed.shape} for {time.shape}"
        )
    edges = _bin_edges(time)
    experiences = prepare_port_experiences(port_experiences)
    arrival = experiences["arrival_time"].to_numpy(dtype=float)
    departure = experiences["departure_time"].to_numpy(dtype=float)

    visit = well_visit_index(time, arrival, departure)
    inside = visit >= 0
    first = arrival[0] if arrival.size else np.inf
    last = departure[-1] if departure.size else -np.inf
    before = ~inside & (time < first)
    after = ~inside & ~before & (time >= last)
    between = ~inside & ~before & ~after
    immobile = speed < immobility_threshold
    # the stops' in-visit time: the rate design's in-visit bins, contiguous
    # within each piece of analyzed time
    pieces = select_visit_context(visit_bins).sort_values("bin_start_s", kind="stable")
    piece_start = pieces["bin_start_s"].to_numpy(dtype=float)
    piece_end = pieces["bin_end_s"].to_numpy(dtype=float)
    at = np.searchsorted(piece_start, time, side="right") - 1
    in_stop = (at >= 0) & (time < piece_end[np.clip(at, 0, None)])
    piece_visit = pieces[sf.UNIT].to_numpy(dtype=float, na_value=np.nan)
    if np.any(in_stop & ~inside) or np.any(
        piece_visit[at[in_stop & inside]] != visit[in_stop & inside]
    ):
        raise ValueError("a stop bin's visit is not the visit of its samples")
    in_stop &= inside
    reached = (
        interval_mask(time, pad_intervals(excluded_intervals, half_width_s))
        if len(excluded_intervals)
        else np.zeros(time.size, dtype=bool)
    )
    keep = in_stop & ~reached
    bins = np.flatnonzero(keep)

    v = visit[bins]
    start, end = time[bins], edges[bins + 1]
    half = (end - start) / 2
    rows = pd.DataFrame(
        {
            **{
                c: np.full(bins.size, s, dtype=object)
                for c, s in zip(SESSION_COLUMNS, session, strict=True)
            },
            "bin": bins.astype(np.int64),
            "bin_start_s": start,
            "bin_end_s": end,
            sf.UNIT: v.astype(np.int64),
            # the clocks at the bin's center, from differences of nearby times;
            # a bin whose left edge is inside the visit and whose center is
            # past the final poke-out (by at most half a bin) leaves at 0
            sf.ARRIVAL: (start - arrival[v]) + half,
            sf.LEAVING: np.maximum((departure[v] - start) - half, 0.0),
        }
    )
    rows = pd.concat([rows, sf.outcome_columns(rows, port_experiences)], axis=1)

    # the rate series' visit table, joined on the visit; a visit without a row
    # keeps its rows with the columns missing
    of_session = visits
    for column, value in zip(SESSION_COLUMNS, session, strict=True):
        of_session = of_session[of_session[column].astype(str) == str(value)]
    has = rows[sf.UNIT].isin(of_session[sf.UNIT].astype(np.int64)).to_numpy()
    for column in vc.VISIT_COLUMNS:
        rows[column] = None if column == "qvals_missing_reason" else np.nan
    if has.any():
        joined = vc.attach_visit_covariates(rows.loc[has], of_session)
        for column in vc.VISIT_COLUMNS:
            rows.loc[has, column] = joined[column].to_numpy()

    left_out = {
        "n_bins": int(time.size),
        "n_rows": int(bins.size),
        "before_first_visit": int(before.sum()),
        "between_visits": int(between.sum()),
        "after_last_visit": int(after.sum()),
        "outside_stop": int((inside & ~in_stop).sum()),
        "kernel_reaches_excluded": int((in_stop & reached).sum()),
        "rows_not_immobile": int((keep & ~immobile).sum()),
        "in_visit_immobile_outside_stop": int((inside & immobile & ~in_stop).sum()),
        "rows_without_visit_covariates": int((~has).sum()),
        "visits_without_visit_covariates": int(rows.loc[~has, sf.UNIT].nunique()),
    }
    return rows, left_out


# --- Event sets ---------------------------------------------------------------------


def _recency_rows(content_rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The rows the content series' recency curve acts on, and the recency.

    Raises
    ------
    ValueError
        If such a row has no finite recency.
    """
    acts = content_rows[_RECENCY_ACTS].to_numpy(dtype=float) == 1
    recency = content_rows[_RECENCY].to_numpy(dtype=float)
    if not np.isfinite(recency[acts]).all():
        raise ValueError(
            f"{int((~np.isfinite(recency[acts])).sum())} visited other leaf arm "
            "row(s) have no finite recency"
        )
    return acts, recency


def recency_center(content_rows: pd.DataFrame) -> float:
    """The center ``c`` of ``rec``: the share-weighted mean of the content
    series' recency over the rows its recency curve acts on (the visited other
    leaf arms, decision C11), over every event of the rows given (a day's, of
    both kinds); NaN with no such row or no share on them.

    Parameters
    ----------
    content_rows : pd.DataFrame
        Content rows as :func:`nonlocal_event_sets` takes them (``arm_fraction``,
        ``oth_visited``, ``log_trials_since_last_visit``).
    """
    require_columns(
        content_rows, ["arm_fraction", _RECENCY, _RECENCY_ACTS], "the content rows"
    )
    acts, recency = _recency_rows(content_rows)
    share = content_rows["arm_fraction"].to_numpy(dtype=float)[acts]
    total = float(share.sum())
    return float((share * recency[acts]).sum() / total) if total > 0 else np.nan


def nonlocal_event_sets(
    content_rows: pd.DataFrame, center: float | None = None
) -> dict[str, pd.DataFrame]:
    """``E_swr``, ``E_noswr`` and ``E_nonlocal`` with their weights, from the
    content series' rows.

    Parameters
    ----------
    content_rows : pd.DataFrame
        The content series' rows of both kinds (``content_cohort.content_rows``
        after ``content_cohort.leave_out_not_at_risk``, each kind's sessions
        concatenated): nine rows per event.
    center : float, optional
        ``rec``'s center ``c``; by default :func:`recency_center` of
        ``content_rows`` (:func:`day_rows` gives the day's).

    Returns
    -------
    dict of str to pd.DataFrame
        Each set one row per event, in session and start order: the session
        columns, ``event_id``, ``kind``, ``event_start_s``, ``event_end_s``,
        ``well_visit_id``, ``visit_context``, ``cur`` (the share on the
        event's ``current`` row), ``prev`` (on its ``previous`` row; NaN
        without one), ``trunk_cur`` (on its ``trunk`` row of the current
        well's patch), ``trunk_oth`` (summed over its ``trunk`` rows of the
        other patches),
        ``rec`` (summed over its rows where the recency curve acts, the share
        times the recency less ``c``; 0 with no such row) and ``rew`` (module
        docstring).

    Raises
    ------
    ValueError
        If a column is missing, a kind is not one of ``declared_tests.KINDS``,
        an event has no ``current`` row or more than one, or a row the
        recency curve acts on has no finite recency.
    """
    require_columns(content_rows, list(_CONTENT_COLUMNS), "the content rows")
    unknown = set(content_rows["kind"]) - set(_KIND_SETS)
    if unknown:
        raise ValueError(f"unknown kinds in the content rows: {sorted(unknown)}")
    acts, recency = _recency_rows(content_rows)
    center = recency_center(content_rows) if center is None else float(center)
    keys = [*SESSION_COLUMNS, "event_id"]
    events = content_rows.groupby(keys, sort=False)[
        [c for c in _EVENT_COLUMNS if c not in keys] + [sf.REWARD]
    ].first()
    current = content_rows[content_rows["role"] == "current"]
    n_current = current.groupby(keys, sort=False).size().reindex(events.index)
    if not (n_current == 1).all():
        raise ValueError(
            f"{int((n_current.fillna(0) != 1).sum())} event(s) have no current "
            "row or more than one"
        )
    current = current.set_index(keys)
    events["cur"] = current["arm_fraction"].reindex(events.index)
    previous = content_rows[content_rows["role"] == "previous"].set_index(keys)
    events["prev"] = previous["arm_fraction"].reindex(events.index)
    share = content_rows["arm_fraction"].to_numpy(dtype=float)
    on = pd.MultiIndex.from_frame(content_rows[keys])
    patch = content_rows["candidate_arm"].astype(int).map(TRACK_SEGMENT_TO_PATCH)
    current_patch = (
        current["candidate_arm"]
        .astype(int)
        .map(TRACK_SEGMENT_TO_PATCH)
        .reindex(on)
        .to_numpy()
    )
    trunk = (content_rows["role"] == "trunk").to_numpy()
    here = patch.to_numpy() == current_patch
    # the content figures' classes trunk_current_patch and trunk_other_patches
    for name, rows in (("trunk_cur", trunk & here), ("trunk_oth", trunk & ~here)):
        events[name] = (
            pd.Series(np.where(rows, share, 0.0), index=on)
            .groupby(level=keys, sort=False)
            .sum()
            .reindex(events.index, fill_value=0.0)
        )
    # 0 off the rows the recency curve acts on (not NaN times 0); an event with
    # none has rec 0
    product = np.zeros(len(content_rows))
    product[acts] = share[acts] * (recency[acts] - center)
    events["rec"] = (
        pd.Series(product, index=on)
        .groupby(level=keys, sort=False)
        .sum()
        .reindex(events.index, fill_value=0.0)
    )
    events = (
        events.reset_index()
        .rename(columns={sf.REWARD: "rew"})
        .sort_values([*SESSION_COLUMNS, "event_start_s"], kind="stable")
        .reset_index(drop=True)
    )
    columns = [*_EVENT_COLUMNS, *ARM_WEIGHTS, "rew"]
    events = events[columns]
    out = {
        name: events[events["kind"] == kind].reset_index(drop=True)
        for kind, name in _KIND_SETS.items()
    }
    out["E_nonlocal"] = events
    return out


#: The decode-frame cohorts whose dropped events the series counts and keeps
#: its control windows clear of: non-local events and SWRs.
ARTIFACT_DROP_COLUMNS = ("non_local_event", "SWR_event")


def artifact_dropped_events(drops: pd.DataFrame) -> pd.DataFrame:
    """The non-local events and SWRs the analyzed-time rule dropped.

    Parameters
    ----------
    drops : pandas.DataFrame
        ``analyzed_time.artifact_event_drops`` of the session's decode frame.

    Returns
    -------
    pandas.DataFrame
        ``start_time`` and ``end_time`` (seconds) of every non-local event or
        SWR dropped for excluded time (``artifact``, ``near_artifact``) or for
        overlapping such an event (``overlaps_dropped_event``), sorted by start.
    """
    reasons = {*EXCLUDED_TIME_REASONS, DropReason.OVERLAPS_DROPPED_EVENT.value}
    selected = drops["event_col"].isin(ARTIFACT_DROP_COLUMNS) & drops[
        "drop_reason"
    ].isin(reasons)
    return (
        drops.loc[selected, ["start_time", "end_time"]]
        .sort_values("start_time")
        .reset_index(drop=True)
    )


def dropped_reach(
    rows: pd.DataFrame,
    dropped_windows: pd.DataFrame,
    half_width_s: float = KERNEL_HALF_WIDTH_S,
) -> dict[str, dict]:
    """The dropped events whose kernel window covers rows, per epoch.

    A dropped event (:func:`artifact_dropped_events`) is in no event set, so a
    model treats the rows near it as free of events. Its kernel window is
    ``(start - half_width_s, max(end, start + half_width_s))``, open at both
    ends (the kernel's reach: a row is in it when its center lies strictly
    inside, ``design.kernel_pairs``), extended to the event's end.

    Parameters
    ----------
    rows : pd.DataFrame
        The day's rows: the session columns, ``bin_start_s``, ``bin_end_s``.
    dropped_windows : pd.DataFrame
        The session columns, ``start_time`` and ``end_time`` (s).
    half_width_s : float

    Returns
    -------
    dict
        ``"animal/session_date/epoch"`` of each epoch of the rows ->
        ``n_dropped`` (its dropped events), ``n_dropped_reaching_rows`` (those
        whose window covers at least one row), ``n_rows_in_reach`` (the rows
        inside at least one window, each counted once) and
        ``seconds_in_reach`` (their seconds).
    """
    sessions, codes = epoch_codes(rows)
    center = row_centers(rows)
    seconds = (rows["bin_end_s"] - rows["bin_start_s"]).to_numpy(dtype=float)
    epoch = event_epochs(dropped_windows, sessions)
    start = dropped_windows["start_time"].to_numpy(dtype=float)
    lo = start - half_width_s
    hi = np.maximum(
        dropped_windows["end_time"].to_numpy(dtype=float), start + half_width_s
    )
    out = {}
    for k, key in enumerate(sessions):
        mine = np.flatnonzero(codes == k)
        t = center[mine]
        order = np.argsort(t, kind="stable")
        events = epoch == k
        first = np.searchsorted(t[order], lo[events], side="right")
        last = np.searchsorted(t[order], hi[events], side="left")
        cover = np.zeros(t.size + 1, dtype=np.int64)
        np.add.at(cover, first, 1)
        np.add.at(cover, last, -1)
        inside = np.zeros(t.size, dtype=bool)
        inside[order] = np.cumsum(cover[:-1]) > 0
        out["/".join(key)] = {
            "n_dropped": int(events.sum()),
            "n_dropped_reaching_rows": int(np.sum(last > first)),
            "n_rows_in_reach": int(inside.sum()),
            "seconds_in_reach": float(seconds[mine[inside]].sum()),
        }
    return out


def swr_without_non_local(
    swr_intervals: pd.DataFrame,
    non_local_events: pd.DataFrame,
    unknown_windows: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """The SWRs that overlap no non-local event.

    Overlap is the open test (:func:`~continuum_swr_replay.intervals.overlaps_open`),
    which agrees with the strict positive-duration overlap that defines the
    canonical ``is_swr`` for intervals of positive duration. An SWR that
    overlaps no non-local event but does overlap a window the analyzed-time
    rule dropped has an unknown class -- the dropped window may have held a
    non-local event -- and is left out, and counted.

    Parameters
    ----------
    swr_intervals : pandas.DataFrame
        The SWRs: ``start_time``, ``end_time``, seconds.
    non_local_events : pandas.DataFrame
        Every canonical non-local event of the epoch, in a cohort or not:
        ``start_time``, ``end_time``.
    unknown_windows : pandas.DataFrame
        The windows the analyzed-time rule dropped (``start_time``,
        ``end_time``), from :func:`artifact_dropped_events`.

    Returns
    -------
    swr_no_non_local : pandas.DataFrame
        The SWRs of ``swr_intervals`` that overlap neither, in their order,
        with a fresh index.
    counts : dict
        ``n_swr_with_non_local``, ``n_swr_no_non_local`` and
        ``n_swr_no_non_local_unknown``; they sum to ``len(swr_intervals)``.
    """

    def windows(frame: pd.DataFrame) -> NDArray:
        return merge_intervals(
            frame["start_time"].to_numpy(dtype=float),
            frame["end_time"].to_numpy(dtype=float),
        )

    starts = swr_intervals["start_time"].to_numpy(dtype=float)
    ends = swr_intervals["end_time"].to_numpy(dtype=float)
    replay = windows(non_local_events)
    dropped = windows(unknown_windows)
    overlaps_replay = overlaps_open(starts, ends, replay[:, 0], replay[:, 1])
    unknown = ~overlaps_replay & overlaps_open(
        starts, ends, dropped[:, 0], dropped[:, 1]
    )
    keep = ~overlaps_replay & ~unknown
    return swr_intervals.loc[keep].reset_index(drop=True), {
        "n_swr_with_non_local": int(overlaps_replay.sum()),
        "n_swr_no_non_local": int(keep.sum()),
        "n_swr_no_non_local_unknown": int(unknown.sum()),
    }


def _hash(*parts: object) -> int:
    return zlib.crc32("/".join(str(p) for p in parts).encode())


def matched_event_sets(
    events: Mapping[str, pd.DataFrame], seed: int, day: tuple[str, str]
) -> dict[str, pd.DataFrame]:
    """The matched-count sets of a day (:data:`MATCHED_SETS`; the project
    lead's decision of 2026-12-03 16:40 PST: the share of cells that respond depends
    on how many events a kernel rests on, and the ripple-only events are few).

    In each epoch, ``m`` events of ``E_swr`` and ``m`` of ``E_noswr`` are drawn
    without replacement, ``m`` the epoch's ``E_lfp_only`` events (all of a
    kind's events when it has fewer than ``m``); the events not drawn are the
    kind's ``_rest`` set, so a model with both keeps a kernel for every
    event. The draw of an epoch and set is its own stream, keyed by the run's
    seed, the day, the epoch and the set, as the family's other draws are; no
    other set is read or changed but the three named.

    Parameters
    ----------
    events : mapping of str to pd.DataFrame
        The day's event sets (``DayRows.events``): ``E_swr``, ``E_noswr`` and
        ``E_lfp_only`` with the session columns and ``event_start_s``.
    seed : int
        The run's seed.
    day : tuple of str
        ``(animal, session_date)``.

    Returns
    -------
    dict of str to pd.DataFrame
        Each of :data:`MATCHED_EVENT_SETS`: rows of its kind's set, in its
        order.
    """
    epoch = SESSION_COLUMNS[-1]
    m = events["E_lfp_only"][epoch].astype(str).value_counts()
    out = {}
    for kind, (matched, rest) in MATCHED_SETS.items():
        frame = events[kind]
        drawn = np.zeros(len(frame), dtype=bool)
        epochs = frame[epoch].astype(str).to_numpy()
        for name in dict.fromkeys(epochs):
            at = np.flatnonzero(epochs == name)
            k = min(int(m.get(name, 0)), at.size)
            rng = np.random.default_rng(
                [int(seed), _hash(*day), _hash(name), _hash("matched", kind)]
            )
            drawn[rng.choice(at, size=k, replace=False)] = True
        out[matched] = frame[drawn].reset_index(drop=True)
        out[rest] = frame[~drawn].reset_index(drop=True)
    return out


def with_matched_sets(day: DayRows, seed: int) -> DayRows:
    """The day with :func:`matched_event_sets` added to its event sets (every
    other input unchanged); the cohort stage adds them with the run's seed."""
    animal, date = (str(v) for v in day.rows[list(SESSION_COLUMNS[:2])].iloc[0])
    sets = matched_event_sets(day.events, seed, (animal, date))
    return dataclasses.replace(day, events={**day.events, **sets})


def lfp_event_sets(
    swr_intervals: pd.DataFrame,
    non_local_events: pd.DataFrame,
    dropped_windows: pd.DataFrame,
    port_experiences: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], dict[str, int]]:
    """``E_lfp`` and ``E_lfp_only`` of one epoch.

    No SWR is left out for having no at-risk time before it: that rule is the
    exposure of the non-local event rate, not a rule of the SWR set.

    Parameters
    ----------
    swr_intervals : pd.DataFrame
        The epoch's SWRs of the SWR source, kept by the analyzed-time and the
        whole-event immobility rules (``analyzed_time.swr_intervals`` of the
        frame read through the source): ``SWR_event`` (the label),
        ``start_time``, ``end_time`` (s).
    non_local_events : pd.DataFrame
        Every non-local event of the epoch (the event table's, in a cohort or
        not): ``start_time``, ``end_time``.
    dropped_windows : pd.DataFrame
        The windows the analyzed-time rule dropped (``start_time``,
        ``end_time``; :func:`artifact_dropped_events`).
    port_experiences : pd.DataFrame
        The epoch's port experiences.

    Returns
    -------
    sets : dict of str to pd.DataFrame
        ``E_lfp`` (the SWRs whose first sample is inside a visit) and
        ``E_lfp_only`` (those of ``E_lfp`` that overlap no non-local event and
        no dropped window), each with ``event_id`` (the epoch's
        ``SWR_event`` label: unique within the epoch, not within the day, so
        an event of these sets is keyed by its session columns and
        ``event_id``, as the matched windows' draws are; nothing joins them on
        ``event_id`` alone), ``event_start_s``, ``event_end_s`` and
        ``well_visit_id``, in start order.
    counts : dict
        ``n_swr``, ``n_swr_start_outside_visit``, ``n_lfp`` and
        ``swr_without_non_local``'s ``n_swr_with_non_local``,
        ``n_swr_no_non_local`` and ``n_swr_no_non_local_unknown`` (of
        ``E_lfp``; an SWR that overlaps a dropped window and no non-local
        event is ``unknown``).
    """
    require_columns(
        swr_intervals, ["SWR_event", "start_time", "end_time"], "the SWR intervals"
    )
    experiences = prepare_port_experiences(port_experiences)
    swrs = swr_intervals.sort_values("start_time", kind="stable").reset_index(drop=True)
    visit = well_visit_index(
        swrs["start_time"].to_numpy(dtype=float),
        experiences["arrival_time"].to_numpy(dtype=float),
        experiences["departure_time"].to_numpy(dtype=float),
    )
    lfp = swrs.loc[visit >= 0].assign(**{sf.UNIT: visit[visit >= 0]})
    lfp = lfp.reset_index(drop=True)
    only, only_counts = swr_without_non_local(lfp, non_local_events, dropped_windows)

    def named(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.rename(
            columns={
                "SWR_event": "event_id",
                "start_time": "event_start_s",
                "end_time": "event_end_s",
            }
        )[["event_id", "event_start_s", "event_end_s", sf.UNIT]]

    counts = {
        "n_swr": int(len(swrs)),
        "n_swr_start_outside_visit": int((visit < 0).sum()),
        "n_lfp": int(len(lfp)),
        **only_counts,
    }
    return {"E_lfp": named(lfp), "E_lfp_only": named(only)}, counts


def swr_at_lfp_start(
    e_swr: pd.DataFrame,
    matched_swrs: pd.DataFrame,
    port_experiences: pd.DataFrame,
    time: NDArray,
    row_bins: NDArray,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """``E_swr@lfp``: the events of ``E_swr``, each with the start of its
    matched SWR.

    Parameters
    ----------
    e_swr : pd.DataFrame
        ``E_swr`` of one epoch (:func:`nonlocal_event_sets`).
    matched_swrs : pd.DataFrame
        The event table's rows of the epoch: ``event_id``,
        ``matched_swr_event``, ``matched_swr_start`` (s) and
        ``n_swrs_overlapping`` (the classified table's columns).
    port_experiences : pd.DataFrame
        The epoch's port experiences.
    time : NDArray, shape (n_time,)
        The epoch's time axis (s).
    row_bins : NDArray of int, shape (n_rows,)
        The epoch's rows (their positions in ``time``, :func:`epoch_rows`).

    Every event of ``e_swr`` is kept: it is selected by its non-local start.
    A ripple start outside the event's visit (before its first poke-in) or
    outside the rows is kept as it is, and counted.

    Returns
    -------
    at_lfp : pd.DataFrame
        ``e_swr``'s rows, in its order, with ``lfp_start_s`` (NaN where the
        matched start is missing), ``matched_swr_event`` and
        ``n_swrs_overlapping``, ``ripple_start_in_visit`` (in the event's own
        visit) and ``ripple_start_in_row`` (its 2 ms bin is a row); both
        missing where the start is.
    counts : dict
        ``n_events``, ``n_more_than_one_swr`` (events that overlap more than
        one SWR; the matched one is used), ``n_matched_start_missing``,
        ``n_ripple_start_outside_visit`` and ``n_ripple_start_not_in_row``
        (of the events with a start).

    Raises
    ------
    ValueError
        If an event of ``e_swr`` has no row in ``matched_swrs``, or two.
    """
    require_columns(
        matched_swrs,
        ["event_id", "matched_swr_event", "matched_swr_start", "n_swrs_overlapping"],
        "the matched SWRs",
    )
    table = matched_swrs[
        ["event_id", "matched_swr_event", "matched_swr_start", "n_swrs_overlapping"]
    ].astype({"event_id": np.uint64})
    if table["event_id"].duplicated().any():
        raise ValueError("an event has two rows in the matched SWRs")
    joined = e_swr.astype({"event_id": np.uint64}).merge(
        table, on="event_id", how="left", validate="one_to_one", indicator=True
    )
    if (joined["_merge"] != "both").any():
        raise ValueError(
            f"{int((joined['_merge'] != 'both').sum())} E_swr event(s) have no row "
            "in the matched SWRs"
        )
    out = joined.drop(columns="_merge").rename(
        columns={"matched_swr_start": "lfp_start_s"}
    )
    missing = out["lfp_start_s"].isna().to_numpy()
    lfp_start = out["lfp_start_s"].to_numpy(dtype=float)
    experiences = prepare_port_experiences(port_experiences)
    visit = well_visit_index(
        lfp_start,
        experiences["arrival_time"].to_numpy(dtype=float),
        experiences["departure_time"].to_numpy(dtype=float),
    )
    in_visit = visit == out[sf.UNIT].to_numpy(dtype=np.int64)
    edges = _bin_edges(time)
    at = np.searchsorted(edges, lfp_start, side="right") - 1
    in_row = np.isin(at, np.asarray(row_bins, dtype=np.int64))
    out["ripple_start_in_visit"] = pd.array(
        np.where(missing, None, in_visit), "boolean"
    )
    out["ripple_start_in_row"] = pd.array(np.where(missing, None, in_row), "boolean")
    counts = {
        "n_events": int(len(out)),
        "n_more_than_one_swr": int((out["n_swrs_overlapping"] > 1).sum()),
        "n_matched_start_missing": int(missing.sum()),
        "n_ripple_start_outside_visit": int((~missing & ~in_visit).sum()),
        "n_ripple_start_not_in_row": int((~missing & ~in_row).sum()),
    }
    return out, counts


# --- The day ------------------------------------------------------------------------


@dataclass(frozen=True)
class EpochInputs:
    """What the rows and event sets of one epoch are made from.

    Attributes
    ----------
    session : (animal, session_date, epoch)
    time, head_speed : NDArray, shape (n_time,)
        The epoch's time axis (s) and head speed (cm/s).
    port_experiences : pd.DataFrame
    excluded_intervals : pd.DataFrame
    visits, visit_bins : pd.DataFrame
        As :func:`epoch_rows` takes them.
    content_rows : pd.DataFrame
        The epoch's content rows of both kinds, as :func:`nonlocal_event_sets`
        takes them.
    swr_intervals, non_local_events, dropped_windows : pd.DataFrame
        As :func:`lfp_event_sets` takes them.
    matched_swrs : pd.DataFrame
        As :func:`swr_at_lfp_start` takes them.
    """

    session: tuple[str, str, str]
    time: NDArray
    head_speed: NDArray
    port_experiences: pd.DataFrame
    excluded_intervals: pd.DataFrame
    visits: pd.DataFrame
    visit_bins: pd.DataFrame
    content_rows: pd.DataFrame
    swr_intervals: pd.DataFrame
    non_local_events: pd.DataFrame
    dropped_windows: pd.DataFrame
    matched_swrs: pd.DataFrame


@dataclass(frozen=True)
class DayRows:
    """One recording day's rows, counts, cells and event sets.

    Attributes
    ----------
    cells : pd.DataFrame
        :func:`day_cells`; row ``j`` is column ``j`` of ``counts``.
    rows : pd.DataFrame
        Every epoch's rows (:func:`epoch_rows`), stacked in the order given.
    counts : NDArray, shape (n_rows, n_cells)
        Each cell's spikes on each row (:func:`spike_counts`).
    events : dict of str to pd.DataFrame
        Each of :data:`EVENT_SETS` over the day's epochs, with the session
        columns.
    lead_in : pd.DataFrame
        The bins of the own history's support that are not rows
        (:func:`lead_in_bins`; module docstring), one row per bin:
        :data:`LEAD_IN_COLUMNS`. No bin is both a row and a lead-in bin.
    lead_in_counts : NDArray, shape (n_lead_in, n_cells)
        Each cell's spikes on each lead-in bin (:func:`spike_counts`).
    left_out : dict
        Session key -> :func:`epoch_rows`' counts.
    event_counts : dict
        Session key -> the events of each set and :func:`lfp_event_sets`'
        counts.
    dropped_windows : pd.DataFrame or None
        The windows the analyzed-time rule dropped (:func:`artifact_dropped_events`)
        of every epoch: the session columns, ``start_time`` and ``end_time``.
        Those events are in no event set. None when not recorded (a day made
        by hand, or stored before the field).
    recency_center : float
        The center ``c`` of the non-local events' ``rec`` (:func:`recency_center`
        over the day's content rows of every epoch and both kinds), stored
        with the day so that every fit, fold and simulation reads the
        ``rec`` made with it; NaN when not made by :func:`day_rows`.
    """

    cells: pd.DataFrame
    rows: pd.DataFrame
    counts: NDArray
    events: dict[str, pd.DataFrame]
    lead_in: pd.DataFrame
    lead_in_counts: NDArray
    left_out: dict = field(default_factory=dict)
    event_counts: dict = field(default_factory=dict)
    dropped_windows: pd.DataFrame | None = None
    recency_center: float = np.nan


def keep_rows(day: DayRows, keep: NDArray) -> DayRows:
    """The day with only the rows ``keep``; the others become lead-in bins
    with their counts, so the own history of a kept row reads what it read on
    the whole day (``design.OwnHistory``).

    Parameters
    ----------
    day : DayRows
    keep : NDArray of bool, shape (n_rows,)

    Returns
    -------
    DayRows
        ``rows`` and ``counts`` of the kept rows, in their order; ``lead_in``
        the day's lead-in bins followed by the rows not kept.
    """
    keep = np.asarray(keep, dtype=bool)
    if keep.shape != (len(day.rows),):
        raise ValueError(f"keep of shape {keep.shape} for {len(day.rows)} rows")
    columns = list(LEAD_IN_COLUMNS)
    lead_in = pd.concat(
        [day.lead_in[columns], day.rows.loc[~keep, columns]], ignore_index=True
    )
    counts = np.asarray(day.counts)
    lead_in_counts = np.concatenate(
        [np.asarray(day.lead_in_counts), counts[~keep]], axis=0
    )
    return dataclasses.replace(
        day,
        rows=day.rows.loc[keep].reset_index(drop=True),
        counts=counts[keep],
        lead_in=lead_in,
        lead_in_counts=lead_in_counts,
    )


def day_rows(
    units: pd.DataFrame,
    epochs: Sequence[EpochInputs],
    *,
    half_width_s: float = KERNEL_HALF_WIDTH_S,
    immobility_threshold: float = DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC,
) -> DayRows:
    """A recording day's rows, spike counts and event sets.

    Parameters
    ----------
    units : pd.DataFrame
        The day's units, as :func:`day_cells` takes them.
    epochs : sequence of EpochInputs
        The day's analyzed epochs, in time order.
    half_width_s, immobility_threshold : float
        As :func:`epoch_rows` takes them.

    Returns
    -------
    DayRows
        With each cell's spikes on the rows and on the lead-in bins, which
        reach :func:`history_lags` bins of the rows' median length before each
        piece.

    Raises
    ------
    ValueError
        If an epoch is given twice or its content rows hold another session,
        or a lead-in bin lies within one bin of excluded time (the rows'
        margin from it rules that out).
    """
    cells = day_cells(units)
    spikes = list(units["spike_times"])
    sessions = [tuple(e.session) for e in epochs]
    if len(set(sessions)) != len(sessions):
        raise ValueError("an epoch is given twice")
    all_rows, left_out, event_counts = [], {}, {}
    sets: dict[str, list[pd.DataFrame]] = {name: [] for name in EVENT_SETS}
    # rec's center: once over the day's events of both kinds (covariates only)
    center = recency_center(pd.concat([e.content_rows for e in epochs]))
    for epoch in epochs:
        key = tuple(epoch.session)
        rows, left_out[key] = epoch_rows(
            key,
            epoch.time,
            epoch.head_speed,
            epoch.port_experiences,
            epoch.excluded_intervals,
            epoch.visits,
            epoch.visit_bins,
            half_width_s=half_width_s,
            immobility_threshold=immobility_threshold,
        )
        all_rows.append(rows)

        content = epoch.content_rows
        other = content[list(SESSION_COLUMNS)].astype(str).drop_duplicates()
        if len(other) and set(other.itertuples(index=False)) != {key}:
            raise ValueError(
                f"the content rows of {'/'.join(key)} hold another session"
            )
        nonlocal_sets = nonlocal_event_sets(content, center)
        nonlocal_sets["E_swr@lfp"], at_lfp_counts = swr_at_lfp_start(
            nonlocal_sets["E_swr"],
            epoch.matched_swrs,
            epoch.port_experiences,
            epoch.time,
            rows["bin"].to_numpy(),
        )
        lfp_sets, counts = lfp_event_sets(
            epoch.swr_intervals,
            epoch.non_local_events,
            epoch.dropped_windows,
            epoch.port_experiences,
        )
        session = dict(zip(SESSION_COLUMNS, key, strict=True))
        lfp_sets = {
            name: frame.assign(**session)[[*SESSION_COLUMNS, *frame.columns]]
            for name, frame in lfp_sets.items()
        }
        for name, frame in {**nonlocal_sets, **lfp_sets}.items():
            sets[name].append(frame)
        event_counts[key] = {
            **{f"n_{name}": int(len(frame)) for name, frame in nonlocal_sets.items()},
            **counts,
            **{f"E_swr@lfp_{k}": v for k, v in at_lfp_counts.items()},
            "n_E_lfp_only": int(len(lfp_sets["E_lfp_only"])),
        }
    # the own history's lags in bins of the day's rows' median length (the
    # lags of design.OwnHistory), then each epoch's lead-in, counted
    # with its rows in one pass over each cell's spikes
    lengths = np.concatenate(
        [(r["bin_end_s"] - r["bin_start_s"]).to_numpy(dtype=float) for r in all_rows]
    )
    n_lags = history_lags(float(np.median(lengths))) if lengths.size else 0
    all_counts, all_lead, all_lead_counts = [], [], []
    for epoch, rows in zip(epochs, all_rows, strict=True):
        bins = rows["bin"].to_numpy(dtype=np.int64)
        lead = lead_in_bins(bins, n_lags)
        edges = _bin_edges(epoch.time)
        start, end = edges[lead], edges[lead + 1]
        excluded = epoch.excluded_intervals
        if len(excluded) and lead.size:
            near = pad_intervals(excluded, float(np.median(np.diff(edges))))
            if interval_mask(start, near).any() or interval_mask(end, near).any():
                raise ValueError(
                    f"a lead-in bin of {'/'.join(epoch.session)} lies within one "
                    "bin of excluded time"
                )
        counts = spike_counts(spikes, epoch.time, np.r_[bins, lead])
        all_counts.append(counts[: bins.size])
        all_lead_counts.append(counts[bins.size :])
        all_lead.append(
            pd.DataFrame(
                {
                    **{
                        c: np.full(lead.size, s, dtype=object)
                        for c, s in zip(SESSION_COLUMNS, epoch.session, strict=True)
                    },
                    "bin": lead,
                    "bin_start_s": start,
                    "bin_end_s": end,
                }
            )
        )
    return DayRows(
        cells=cells,
        rows=pd.concat(all_rows, ignore_index=True),
        counts=np.vstack(all_counts),
        events={
            name: pd.concat(frames, ignore_index=True) for name, frames in sets.items()
        },
        lead_in=pd.concat(all_lead, ignore_index=True),
        lead_in_counts=np.vstack(all_lead_counts),
        left_out=left_out,
        event_counts=event_counts,
        dropped_windows=pd.DataFrame(
            [
                {**dict(zip(SESSION_COLUMNS, e.session, strict=True)), **w}
                for e in epochs
                for w in e.dropped_windows[["start_time", "end_time"]].to_dict(
                    "records"
                )
            ],
            columns=[*SESSION_COLUMNS, "start_time", "end_time"],
        ),
        recency_center=center,
    )
