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
  the stop time. Head speed is not read again for a row: a still sample
  (``immobility.is_still``) outside every stop is not a row, and a sample of
  a stop that is not still is one (both counted);
- no later than the cap on the time since the visit's first poke-in
  (``VisitRateSettings.visit_time_cap_s``, 60 s by default,
  ``analysis.constants.VISIT_TIME_CAP_S``): the one rule
  ``well_visits.within_visit_time_cap`` of the row's time since arrival (at
  the bin's center, the clock the row carries), as the rate series' cohort
  step caps its bins by their own (``visit_cohort.cohort_rows``). The stops'
  bins the rows are read from are not capped (``cohort_rows(...,
  visit_time_cap_s=None)``), so the visit table is the rate and content
  series' (made before the cap); a row after the cap is counted
  (``after_visit_time_cap``);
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
  content series' cohort (``content_cohort.content_rows`` after
  ``content_cohort.leave_out_not_at_risk`` with the rate design's own list,
  ``visit_cohort.not_at_risk_starts`` with the run's cap and analysis
  exclusions: the events after the cap and those carrying an active
  exclusion are on it), which are the rate series' events.
  Each carries the weights :data:`ARM_WEIGHTS`, the event's shares on the
  places of the content series (``content_cohort.PLACES``, each row's
  ``content_cohort.PLACE``: the arm's place relative to the animal; the lead,
  2026-12-12, "Follow content fully") and the recency of what it represents:
  ``current`` the share on the arm of the current well, ``near_well`` the
  share on the arm of the other well of the current patch, ``near_trunk`` the
  share on the current patch's trunk arm and ``far_trunk`` the summed share
  on the trunk arms of the two other patches. The reference place, with no
  weight, is ``far_well``: the arms of the four wells of the other patches
  (the previous well is not a place of its own: it is the near well after a
  stay, a far well after a patch switch). The four shares and the far wells'
  share sum to 1, so each share's kernel is the change in the response per
  unit of content moved from the far wells to its place. ``rec`` (plan row
  M44; its form is the author's proposal, agreed by the lead): over the
  event's rows where the content series' recency curve acts
  (``content_cohort.WELL_VISITED`` 1: the arms of the wells visited before
  the present visit in the session, whatever their place; the lead,
  2026-12-27, on the visited far wells only before), the sum of the share
  times ``r - c``, ``r`` the content rows' recency
  (``content_cohort.SINCE_VISIT``, the log of the trials since the arm's well
  was last visited, clipped to 1 to 200, the column the content model reads)
  and ``c`` the day's center for the arm's place (:func:`recency_centers`:
  the share-weighted mean of ``r`` over the place's rows of the day's events
  of both kinds, :attr:`DayRows.recency_centers`); 0 for an event with no
  such arm. With a center for each place, ``rec`` acts within the places and
  each share's kernel stays the difference between the places as they are
  represented, each at its own mean recency. It is the linear form "response change = sum over
  arms of share times (place level + slope times recency)", so an event with
  little content on those arms weighs little and no threshold is needed.
  Beside them ``rew`` (the rate series' ``rew`` at the event's start,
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
  first sample is inside a well visit and no later than the cap after its
  first poke-in (an event belongs to its start) and whose whole window, start
  to last sample, touches no active analysis exclusion (any overlap, as a
  non-local event is labeled): ``well_visits.window_in_analyzed_visit_time``;
  ``E_lfp_only``: those that overlap no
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
from continuum_swr_replay.analysis.constants import (
    STARTS_IN_WELL_VISIT,
    VISIT_TIME_CAP_S,
)
from continuum_swr_replay.analysis.event_definition.analysis_exclusions import (
    KEPT_IN_HISTORY_REASONS,
    NO_EXCLUSIONS,
    ActiveExclusions,
)
from continuum_swr_replay.analysis.event_definition.eligibility import (
    EXCLUDED_TIME_REASONS,
    DropReason,
)
from continuum_swr_replay.analysis.event_definition.immobility import is_still
from continuum_swr_replay.analysis.event_definition.well_visits import (
    analyzed_visit_index,
    well_visit_index,
    window_in_analyzed_visit_time,
    within_visit_time_cap,
)
from continuum_swr_replay.columns import require_columns
from continuum_swr_replay.data_loaders.constants import ALL_ARMS
from continuum_swr_replay.intervals import (
    interval_mask,
    merge_intervals,
    overlaps_open,
    pad_intervals,
)
from continuum_swr_replay.parameters import (
    DECODE_SAMPLE_S,
    DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC,
)
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

from .. import content_cohort as cc
from .. import declared_tests as dt
from .. import series_form as sf
from .. import visit_covariates as vc
from ..visit_cohort import (
    AFTER_VISIT_TIME_CAP,
    AWAY_FROM_WELL,
    IN_ANALYSIS_EXCLUSION,
)

__all__ = [
    "ARM_SHARES",
    "ARTIFACT_DROP_COLUMNS",
    "ARM_WEIGHTS",
    "CELL",
    "DayRows",
    "EVENT_SETS",
    "EpochInputs",
    "KERNEL_HALF_WIDTH_S",
    "LEAD_IN_COLUMNS",
    "LEFT_OUT_AS_DROPPED",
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
    "recency_centers",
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
#: analyzed time, then a bin of that time later than the cap on the time
#: since its visit's first poke-in, then a bin whose kernel window touches
#: excluded time.
LEFT_OUT_REASONS: tuple[str, ...] = (
    "before_first_visit",
    "between_visits",
    "after_last_visit",
    "outside_stop",
    "after_visit_time_cap",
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

#: The weights of a non-local event on the places of arm (module docstring;
#: the content series' places, ``content_cohort.EFFECT_PLACES``, each named
#: as there): the current well's arm (``current``), the other well of the
#: current patch (``near_well``), the current patch's trunk (``near_trunk``),
#: the other patches' trunks (``far_trunk``), and the share-weighted recency
#: of the visited wells (``rec``). The far wells
#: (``content_cohort.REFERENCE_PLACE``) are the reference, with no weight.
#: Plain labels: "the current arm", "the other well of the patch", "the
#: patch's trunk", "the other patches' trunks", "arms not visited recently".
ARM_WEIGHTS: tuple[str, ...] = (*cc.EFFECT_PLACES, "rec")

#: The event's share on each of the nine arms (``data_loaders.constants.ALL_ARMS``,
#: the six leaf arms then the three trunk arms): ``arm_<a>`` is the content
#: rows' ``arm_fraction`` on the row whose ``candidate_arm`` is ``a`` (the
#: outcome of the content models; the junction placeholder bins are left out
#: there), 0 for an arm with no row of the event. The nine shares of an event
#: sum to 1. The place models' weights (``models``, Q-place): NOT centered.
ARM_SHARES: tuple[str, ...] = tuple(f"arm_{a}" for a in ALL_ARMS)

#: The content rows' recency of the arm (``content_cohort.SINCE_VISIT``: the
#: log of the trials since the arm's well was last visited, clipped; set on
#: every leaf row) and the rows the content series' recency curve acts on
#: (``content_cohort.WELL_VISITED``: the arms of the wells visited before),
#: which mask it.
_RECENCY = cc.SINCE_VISIT
_RECENCY_ACTS = cc.WELL_VISITED

#: The non-local sets of each kind (``declared_tests.KINDS``).
_KIND_SETS = {dt.KINDS[0]: "E_swr", dt.KINDS[1]: "E_noswr"}

#: The content rows' columns read (``content_cohort.content_rows``): the
#: event, its kind, the arm, its place and share, the arm's recency and
#: whether the recency curve acts on it, the event's times, its visit and
#: label, and ``rew``.
_CONTENT_COLUMNS = (
    *SESSION_COLUMNS,
    "event_id",
    "kind",
    "candidate_arm",
    cc.PLACE,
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
    visit_time_cap_s: float | None = VISIT_TIME_CAP_S,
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
        their outcomes, prepared with each visit's end at the one setting
        (``visit_intervals.prepared_port_experiences(...,
        visit_end=session_cache.VISIT_END)``, as the caller reads them); a
        prepared frame keeps its end here.
    excluded_intervals : pd.DataFrame
        The epoch's excluded time: ``start_time``, ``end_time`` (s, closed).
    visits : pd.DataFrame
        The rate series' visit table of the epoch
        (``visit_covariates.visit_covariates``); rows of other sessions are
        not read.
    visit_bins : pd.DataFrame
        The rate series' bins of the epoch with no event counted and no cap
        (``visit_cohort.cohort_rows(stops, no events, ...,
        visit_time_cap_s=None).rows``, the bins its cohort step selects by
        their label): ``bin_start_s``, ``bin_end_s``, ``well_visit_id`` and
        ``visit_context``; the stops' in-visit time.
    half_width_s : float
        The kernel's half-width (s), from the bin's left edge.
    immobility_threshold : float
        Speed (cm/s) at or below which a sample is still
        (``immobility.is_still``; a sample without a finite speed is not
        still); for the counts only.
    visit_time_cap_s : float or None
        The cap on the time since a visit's first poke-in (s; the run's
        ``VisitRateSettings.visit_time_cap_s``); None: no cap.

    Returns
    -------
    rows : pd.DataFrame
        One row per kept bin, in time order: the session columns, ``bin``
        (its position in ``time``), ``bin_start_s``, ``bin_end_s``,
        ``well_visit_id``, the two clocks, the columns of
        ``series_form.outcome_columns`` and ``visit_covariates.VISIT_COLUMNS``.
    left_out : dict
        ``n_bins``, ``n_rows``, each of :data:`LEFT_OUT_REASONS` (bins),
        ``rows_not_immobile`` (rows whose sample is not still,
        ``immobility.is_still``), ``in_visit_immobile_outside_stop`` (in-visit
        still samples outside every stop, not rows), and
        ``rows_without_visit_covariates`` and
        ``visits_without_visit_covariates`` (kept rows, and their visits, with
        no row in ``visits``).

    Raises
    ------
    ValueError
        If ``head_speed`` is not one value per bin, the time axis is not
        strictly increasing, a stop bin's label is not one the analyses read
        (``analysis.constants.STARTS_IN_WELL_VISIT``), or a stop bin's visit
        is not the visit of its samples.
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

    # each bin's visit, no cap: the label of the bins for the counts; the cap
    # is applied below to the stop time's bins, on the rows' own clock
    visit = well_visit_index(time, arrival, departure)
    inside = visit >= 0
    first = arrival[0] if arrival.size else np.inf
    last = departure[-1] if departure.size else -np.inf
    before = ~inside & (time < first)
    after = ~inside & ~before & (time >= last)
    between = ~inside & ~before & ~after
    immobile = is_still(speed, immobility_threshold)
    # the stops' in-visit time: the rate design's in-visit bins, contiguous
    # within each piece of analyzed time (cohort_rows selected them by their
    # label)
    labels = set(visit_bins["visit_context"].astype(str))
    if not labels <= set(STARTS_IN_WELL_VISIT):
        raise ValueError(
            f"the stop bins hold the labels {sorted(labels - set(STARTS_IN_WELL_VISIT))}"
            f", not only {STARTS_IN_WELL_VISIT}"
        )
    pieces = visit_bins.sort_values("bin_start_s", kind="stable")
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
    # the cap, on the time since arrival at the bin's center (the clock the
    # row carries): the one rule, within_visit_time_cap
    since = (
        (time - arrival[np.clip(visit, 0, None)]) + (edges[1:] - time) / 2
        if arrival.size
        else np.full(time.size, np.nan)
    )
    capped = np.zeros(time.size, dtype=bool)
    capped[in_stop] = ~within_visit_time_cap(since[in_stop], visit_time_cap_s)
    reached = (
        interval_mask(time, pad_intervals(excluded_intervals, half_width_s))
        if len(excluded_intervals)
        else np.zeros(time.size, dtype=bool)
    )
    keep = in_stop & ~capped & ~reached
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
        "after_visit_time_cap": int(capped.sum()),
        "kernel_reaches_excluded": int((in_stop & ~capped & reached).sum()),
        "rows_not_immobile": int((keep & ~immobile).sum()),
        "in_visit_immobile_outside_stop": int((inside & immobile & ~in_stop).sum()),
        "rows_without_visit_covariates": int((~has).sum()),
        "visits_without_visit_covariates": int(rows.loc[~has, sf.UNIT].nunique()),
    }
    return rows, left_out


# --- Event sets ---------------------------------------------------------------------


def _recency_rows(content_rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The rows ``rec`` reads (the visited wells), and the recency.

    Raises
    ------
    ValueError
        If such a row has no finite recency.
    """
    acts = content_rows[_RECENCY_ACTS].to_numpy(dtype=float) == 1
    recency = content_rows[_RECENCY].to_numpy(dtype=float)
    if not np.isfinite(recency[acts]).all():
        raise ValueError(
            f"{int((~np.isfinite(recency[acts])).sum())} visited well "
            "row(s) have no finite recency"
        )
    return acts, recency


def recency_centers(content_rows: pd.DataFrame) -> dict[str, float]:
    """The center ``c`` of ``rec`` for each place: the share-weighted mean of
    the content series' recency over the place's rows that ``rec`` reads (the
    visited wells), over every event of the rows given (a day's, of both
    kinds). A place with no share on such rows has no center (its part of
    ``rec`` is 0).

    Parameters
    ----------
    content_rows : pd.DataFrame
        Content rows as :func:`nonlocal_event_sets` takes them (``arm_fraction``,
        ``place``, ``well_visited``, ``log_trials_since_last_visit``).
    """
    require_columns(
        content_rows,
        [cc.PLACE, "arm_fraction", _RECENCY, _RECENCY_ACTS],
        "the content rows",
    )
    acts, recency = _recency_rows(content_rows)
    share = content_rows["arm_fraction"].to_numpy(dtype=float)
    place = content_rows[cc.PLACE].to_numpy()
    centers = {}
    for p in cc.PLACES:
        on = acts & (place == p)
        total = float(share[on].sum())
        if total > 0:
            centers[p] = float((share[on] * recency[on]).sum() / total)
    return centers


def nonlocal_event_sets(
    content_rows: pd.DataFrame, centers: Mapping[str, float] | None = None
) -> dict[str, pd.DataFrame]:
    """``E_swr``, ``E_noswr`` and ``E_nonlocal`` with their weights, from the
    content series' rows.

    Parameters
    ----------
    content_rows : pd.DataFrame
        The content series' rows of both kinds (``content_cohort.content_rows``
        after ``content_cohort.leave_out_not_at_risk``, each kind's sessions
        concatenated): nine rows per event.
    centers : mapping of str to float, optional
        ``rec``'s center ``c`` for each place; by default
        :func:`recency_centers` of ``content_rows`` (:func:`day_rows` gives
        the day's).

    Returns
    -------
    dict of str to pd.DataFrame
        Each set one row per event, in session and start order: the session
        columns, ``event_id``, ``kind``, ``event_start_s``, ``event_end_s``,
        ``well_visit_id``, ``visit_context``, the share on each place of
        ``content_cohort.EFFECT_PLACES`` (``current``, ``near_well``,
        ``near_trunk``, ``far_trunk``: summed over the event's rows of that
        place, read from the rows' ``content_cohort.PLACE``; 0 with no such
        row), ``rec`` (summed over its rows where the recency curve acts, the
        share times the recency less its place's ``c``; 0 with no such row), ``rew``
        (module docstring) and the nine shares :data:`ARM_SHARES`
        (``arm_<a>``: the share on arm ``a``, 0 with no row on it).

    Raises
    ------
    ValueError
        If a column is missing, a kind is not one of ``declared_tests.KINDS``,
        an event has no ``current`` row or more than one, or a row the
        recency curve acts on has no finite recency, or has a share and no
        center for its place.
    """
    require_columns(content_rows, list(_CONTENT_COLUMNS), "the content rows")
    unknown = set(content_rows["kind"]) - set(_KIND_SETS)
    if unknown:
        raise ValueError(f"unknown kinds in the content rows: {sorted(unknown)}")
    acts, recency = _recency_rows(content_rows)
    centers = recency_centers(content_rows) if centers is None else centers
    keys = [*SESSION_COLUMNS, "event_id"]
    events = content_rows.groupby(keys, sort=False)[
        [c for c in _EVENT_COLUMNS if c not in keys] + [sf.REWARD]
    ].first()
    place = content_rows[cc.PLACE].to_numpy()
    n_current = (
        content_rows[place == "current"]
        .groupby(keys, sort=False)
        .size()
        .reindex(events.index)
    )
    if not (n_current == 1).all():
        raise ValueError(
            f"{int((n_current.fillna(0) != 1).sum())} event(s) have no current "
            "row or more than one"
        )
    share = content_rows["arm_fraction"].to_numpy(dtype=float)
    on = pd.MultiIndex.from_frame(content_rows[keys])
    # the share on each place of the content series (far_well, the
    # reference, has no weight)
    for name in cc.EFFECT_PLACES:
        events[name] = (
            pd.Series(np.where(place == name, share, 0.0), index=on)
            .groupby(level=keys, sort=False)
            .sum()
            .reindex(events.index, fill_value=0.0)
        )
    # 0 off the rows the recency curve acts on (not NaN times 0); an event with
    # none has rec 0
    read = acts & (share > 0)
    without = set(place[read]) - set(centers)
    if without:
        raise ValueError(f"no recency center for the places {sorted(without)}")
    center = np.array([centers[p] for p in place[read]], dtype=float)
    product = np.zeros(len(content_rows))
    product[read] = share[read] * (recency[read] - center)
    events["rec"] = (
        pd.Series(product, index=on)
        .groupby(level=keys, sort=False)
        .sum()
        .reindex(events.index, fill_value=0.0)
    )
    # the share on each of the nine arms, 0 for an arm with no row
    arm = content_rows["candidate_arm"].astype(int).to_numpy()
    unknown_arms = set(np.unique(arm).tolist()) - set(ALL_ARMS)
    if unknown_arms:
        raise ValueError(f"content rows on arms not of the track: {unknown_arms}")
    for a, name in zip(ALL_ARMS, ARM_SHARES, strict=True):
        events[name] = (
            pd.Series(np.where(arm == a, share, 0.0), index=on)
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
    columns = [*_EVENT_COLUMNS, *ARM_WEIGHTS, "rew", *ARM_SHARES]
    events = events[columns]
    out = {
        name: events[events["kind"] == kind].reset_index(drop=True)
        for kind, name in _KIND_SETS.items()
    }
    out["E_nonlocal"] = events
    return out


#: The reasons (``visit_cohort.not_at_risk_starts``'s names) for which an
#: event left out of every set is treated as an event the analyzed-time rule
#: dropped (the lead's decision of 2026-12-08): it is in the day's
#: ``dropped_windows`` with its reason, the rows in its kernel's reach are
#: counted (:func:`dropped_reach`), and no control window overlaps it. The
#: events of an active analysis exclusion, those left out only because the
#: animal was away from the well among them, and those that start after the cap
#: (the last two stay in the rate and content series' event history; here they are
#: dropped). An event left out only for starting
#: with no at-risk time before it (the rate design's other reasons) is not.
LEFT_OUT_AS_DROPPED: tuple[str, ...] = (
    IN_ANALYSIS_EXCLUSION,
    AWAY_FROM_WELL,
    AFTER_VISIT_TIME_CAP,
)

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
        overlapping such an event (``overlaps_dropped_event``), and ``reason``
        (that drop reason), sorted by start.
    """
    reasons = {*EXCLUDED_TIME_REASONS, DropReason.OVERLAPS_DROPPED_EVENT.value}
    selected = drops["event_col"].isin(ARTIFACT_DROP_COLUMNS) & drops[
        "drop_reason"
    ].isin(reasons)
    return (
        drops.loc[selected, ["start_time", "end_time", "drop_reason"]]
        .rename(columns={"drop_reason": "reason"})
        .astype({"reason": object})
        .sort_values("start_time")
        .reset_index(drop=True)
    )


def dropped_reach(
    rows: pd.DataFrame,
    dropped_windows: pd.DataFrame,
    half_width_s: float = KERNEL_HALF_WIDTH_S,
) -> dict[str, dict]:
    """The dropped events whose kernel window covers rows, per epoch, in all
    and by reason.

    A dropped event (:func:`artifact_dropped_events`, or an event left out
    for the cap or an active analysis exclusion, :data:`LEFT_OUT_AS_DROPPED`)
    is in no event set, so a model treats the rows near it as free of events. Its kernel window is
    ``(start - half_width_s, max(end + one sample, start + half_width_s))``,
    open at both ends (the kernel's reach: a row is in it when its center lies
    strictly inside, ``design.kernel_pairs``), extended to the time the event
    stops occupying (its end is its last sample, so its end plus one sample,
    ``parameters.DECODE_SAMPLE_S``).

    Parameters
    ----------
    rows : pd.DataFrame
        The day's rows: the session columns, ``bin_start_s``, ``bin_end_s``.
    dropped_windows : pd.DataFrame
        The session columns, ``start_time``, ``end_time`` (s) and ``reason``
        (``DayRows.dropped_windows``).
    half_width_s : float

    Returns
    -------
    dict
        ``"animal/session_date/epoch"`` of each epoch of the rows ->
        ``n_dropped`` (its dropped events), ``n_dropped_reaching_rows`` (those
        whose window covers at least one row), ``n_rows_in_reach`` (the rows
        inside at least one window, each counted once), ``seconds_in_reach``
        (their seconds) and ``by_reason`` (each reason of the epoch's dropped
        events -> the same four counts over its events only).
    """
    require_columns(
        dropped_windows, ["start_time", "end_time", "reason"], "the dropped windows"
    )
    sessions, codes = epoch_codes(rows)
    center = row_centers(rows)
    seconds = (rows["bin_end_s"] - rows["bin_start_s"]).to_numpy(dtype=float)
    epoch = event_epochs(dropped_windows, sessions)
    reason = dropped_windows["reason"].astype(str).to_numpy()
    start = dropped_windows["start_time"].to_numpy(dtype=float)
    lo = start - half_width_s
    hi = np.maximum(
        dropped_windows["end_time"].to_numpy(dtype=float) + DECODE_SAMPLE_S,
        start + half_width_s,
    )

    def reach(mine: NDArray, events: NDArray) -> dict:
        t = center[mine]
        order = np.argsort(t, kind="stable")
        first = np.searchsorted(t[order], lo[events], side="right")
        last = np.searchsorted(t[order], hi[events], side="left")
        cover = np.zeros(t.size + 1, dtype=np.int64)
        np.add.at(cover, first, 1)
        np.add.at(cover, last, -1)
        inside = np.zeros(t.size, dtype=bool)
        inside[order] = np.cumsum(cover[:-1]) > 0
        return {
            "n_dropped": int(events.sum()),
            "n_dropped_reaching_rows": int(np.sum(last > first)),
            "n_rows_in_reach": int(inside.sum()),
            "seconds_in_reach": float(seconds[mine[inside]].sum()),
        }

    out = {}
    for k, key in enumerate(sessions):
        mine = np.flatnonzero(codes == k)
        events = epoch == k
        out["/".join(key)] = {
            **reach(mine, events),
            "by_reason": {
                r: reach(mine, events & (reason == r))
                for r in sorted(set(reason[events]))
            },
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
    *,
    exclusions: ActiveExclusions,
    visit_time_cap_s: float | None = VISIT_TIME_CAP_S,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict[str, int]]:
    """``E_lfp`` and ``E_lfp_only`` of one epoch, and the SWRs left out for
    an active exclusion or the cap.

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
        The epoch's dropped windows (``start_time``, ``end_time``, ``reason``:
        :func:`artifact_dropped_events` and the non-local events left out for
        the cap or an active exclusion, ``family.epoch_nonlocal_rows``); an
        SWR that overlaps one of the analyzed-time rule's and no non-local
        event has an unknown class (a left-out non-local event is among
        ``non_local_events``, so it gives no unknown).
    port_experiences : pd.DataFrame
        The epoch's port experiences.
    exclusions : ActiveExclusions
        The epoch's active analysis exclusions
        (``analysis_exclusions.active_epoch_exclusions``), or
        ``NO_EXCLUSIONS`` on purpose: an SWR whose window (start to its last
        sample) overlaps one is not in ``E_lfp``, counted.
    visit_time_cap_s : float or None
        The cap on the time since a visit's first poke-in (s; the run's);
        None: no cap.

    Returns
    -------
    sets : dict of str to pd.DataFrame
        ``E_lfp`` (the SWRs whose first sample is inside a visit and no later
        than the cap after its first poke-in, and whose window touches no
        active exclusion, ``well_visits.window_in_analyzed_visit_time``) and
        ``E_lfp_only`` (those of ``E_lfp`` that overlap no non-local event and
        no dropped window), each with ``event_id`` (the epoch's
        ``SWR_event`` label: unique within the epoch, not within the day, so
        an event of these sets is keyed by its session columns and
        ``event_id``, as the matched windows' draws are; nothing joins them on
        ``event_id`` alone), ``event_start_s``, ``event_end_s`` and
        ``well_visit_id``, in start order.
    left_out : pd.DataFrame
        The SWRs that start inside a visit and are not in ``E_lfp`` for an
        active exclusion or the cap, as dropped windows (``start_time``,
        ``end_time``, ``reason``: :data:`LEFT_OUT_AS_DROPPED`, by the non-local
        events' rule; the lead's decision of 2026-12-08), in start order.
    counts : dict
        ``n_swr``, ``n_swr_start_outside_visit``,
        ``n_swr_overlaps_analysis_exclusion`` (starts inside a visit, its
        window overlaps an active exclusion),
        ``n_swr_start_after_visit_time_cap`` (starts inside a visit, overlaps
        no exclusion, starts after the cap), ``n_lfp`` and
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
    starts = swrs["start_time"].to_numpy(dtype=float)
    ends = swrs["end_time"].to_numpy(dtype=float)
    arrival = experiences["arrival_time"].to_numpy(dtype=float)
    departure = experiences["departure_time"].to_numpy(dtype=float)
    # the visit and the cap by each SWR's first sample, the exclusions by its
    # whole window (window_in_analyzed_visit_time); for the counts the same
    # with each rule lifted in turn (the exclusions, then the cap)
    in_any_visit = analyzed_visit_index(
        starts, arrival, departure, None, exclusions=NO_EXCLUSIONS
    )
    not_excluded = window_in_analyzed_visit_time(
        starts, ends, arrival, departure, None, exclusions=exclusions
    )
    keep = window_in_analyzed_visit_time(
        starts, ends, arrival, departure, visit_time_cap_s, exclusions=exclusions
    )
    visit = analyzed_visit_index(
        starts, arrival, departure, visit_time_cap_s, exclusions=NO_EXCLUSIONS
    )
    lfp = swrs.loc[keep].assign(**{sf.UNIT: visit[keep]})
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
        "n_swr_start_outside_visit": int((in_any_visit < 0).sum()),
        "n_swr_overlaps_analysis_exclusion": int(
            ((in_any_visit >= 0) & ~not_excluded).sum()
        ),
        "n_swr_start_after_visit_time_cap": int((not_excluded & ~keep).sum()),
        "n_lfp": int(len(lfp)),
        **only_counts,
    }
    excluded = (in_any_visit >= 0) & ~not_excluded
    # left out only because the animal was away from the well: no other active
    # reason's interval (the non-local events' rule, analysis_exclusions.history_only)
    others = ActiveExclusions(
        exclusions.intervals,
        tuple(r for r in exclusions.active if r not in KEPT_IN_HISTORY_REASONS),
    )
    away = excluded & ~others.window_mask(starts, ends)
    capped = not_excluded & ~keep
    left_out = pd.DataFrame(
        {
            "start_time": starts,
            "end_time": ends,
            "reason": np.select(
                [away, excluded],
                [AWAY_FROM_WELL, IN_ANALYSIS_EXCLUSION],
                AFTER_VISIT_TIME_CAP,
            ),
        }
    ).loc[excluded | capped]
    return (
        {"E_lfp": named(lfp), "E_lfp_only": named(only)},
        left_out.astype({"reason": object}).reset_index(drop=True),
        counts,
    )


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
    # the visit the ripple's start lies in, no cap: a label of the event,
    # counted only (every event of E_swr is kept, selected by its start)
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
    exclusions : ActiveExclusions
        The epoch's active analysis exclusions, as :func:`lfp_event_sets`
        takes them (``analysis_exclusions.active_epoch_exclusions``, or
        ``NO_EXCLUSIONS`` on purpose).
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
    exclusions: ActiveExclusions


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
        The windows of the events in no event set that the day treats as
        dropped, of every epoch: those the analyzed-time rule dropped
        (:func:`artifact_dropped_events`), the non-local events left out for
        the cap or an active analysis exclusion, and the SWRs
        :func:`lfp_event_sets` leaves out for either
        (:data:`LEFT_OUT_AS_DROPPED`): the session columns, ``start_time``,
        ``end_time`` and ``reason``. None when not recorded (a day made by
        hand, or stored before the field; a day stored before the reasons has
        no ``reason``).
    recency_centers : dict of str to float
        Each place's center ``c`` of the non-local events' ``rec`` (:func:`recency_centers`
        over the day's content rows of every epoch and both kinds), stored
        with the day so that every fit, fold and simulation reads the
        ``rec`` made with them; empty when not made by :func:`day_rows`.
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
    recency_centers: dict[str, float] = field(default_factory=dict)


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
    visit_time_cap_s: float | None = VISIT_TIME_CAP_S,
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
    visit_time_cap_s : float or None
        The cap on the time since a visit's first poke-in (s; the run's
        ``VisitRateSettings.visit_time_cap_s``), as :func:`epoch_rows` and
        :func:`lfp_event_sets` take it.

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
    all_rows, left_out, event_counts, dropped = [], {}, {}, []
    sets: dict[str, list[pd.DataFrame]] = {name: [] for name in EVENT_SETS}
    # rec's centers: once over the day's events of both kinds (covariates only)
    centers = recency_centers(pd.concat([e.content_rows for e in epochs]))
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
            visit_time_cap_s=visit_time_cap_s,
        )
        all_rows.append(rows)

        content = epoch.content_rows
        other = content[list(SESSION_COLUMNS)].astype(str).drop_duplicates()
        if len(other) and set(other.itertuples(index=False)) != {key}:
            raise ValueError(
                f"the content rows of {'/'.join(key)} hold another session"
            )
        nonlocal_sets = nonlocal_event_sets(content, centers)
        nonlocal_sets["E_swr@lfp"], at_lfp_counts = swr_at_lfp_start(
            nonlocal_sets["E_swr"],
            epoch.matched_swrs,
            epoch.port_experiences,
            epoch.time,
            rows["bin"].to_numpy(),
        )
        lfp_sets, lfp_left_out, counts = lfp_event_sets(
            epoch.swr_intervals,
            epoch.non_local_events,
            epoch.dropped_windows,
            epoch.port_experiences,
            exclusions=epoch.exclusions,
            visit_time_cap_s=visit_time_cap_s,
        )
        session = dict(zip(SESSION_COLUMNS, key, strict=True))
        lfp_sets = {
            name: frame.assign(**session)[[*SESSION_COLUMNS, *frame.columns]]
            for name, frame in lfp_sets.items()
        }
        for name, frame in {**nonlocal_sets, **lfp_sets}.items():
            sets[name].append(frame)
        # the epoch's dropped windows, then the SWRs E_lfp left out for an
        # active exclusion or the cap
        require_columns(
            epoch.dropped_windows,
            ["start_time", "end_time", "reason"],
            f"the dropped windows of {'/'.join(key)}",
        )
        dropped.extend(
            {**session, **w}
            for frame in (epoch.dropped_windows, lfp_left_out)
            for w in frame[["start_time", "end_time", "reason"]].to_dict("records")
        )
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
            dropped, columns=[*SESSION_COLUMNS, "start_time", "end_time", "reason"]
        ),
        recency_centers=centers,
    )
