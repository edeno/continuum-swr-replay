"""Which events and stops an analysis is about.

:func:`select_analyzed_events` selects the analyzed rows: by their well-visit
label (``visit_context``; by default the rows that start inside a well visit,
``analysis.constants.STARTS_IN_WELL_VISIT``: ``in_visit`` and
``spans_visit_end``) and no later than the cap on the time since the visit's
first poke-in (``analysis.constants.VISIT_TIME_CAP_S``): the one subset every
analysis reads. :func:`select_visit_context_uncapped` is the label alone, for
the code that needs every event that happened (the event history); a
repository test refuses its other callers.
:func:`count_visit_context`
counts the rows per label, kept and dropped, for a summary to record.
:func:`subset_staleness` says why an output's manifest does not record the
subset (:data:`ANALYZED_SUBSET`), :func:`time_mask_staleness` adds why an output
whose content depends on the well visits was not made from the present session
cache entries, :func:`output_staleness` composes them with the event table's
check (``runs.staleness.event_table_staleness``) for every stored output the
events summary and the figures read, and :func:`check_visit_context_starts`
refuses a table whose labels disagree with the visits a time mask reads.
:func:`select_events_in` keeps the rows of a stored per-event table (one that
carries ``event_id``) whose event is among those selected, so a table made over
every event is read over the same events.
:func:`events_in_stops` marks the events that start inside a set of stops.

The older occupancy-state stop cohort (``select_stop_cohort``,
``select_event_cohort``) and the retired ladders' complete-case selection
(``freeze_common_cohort``) were here until 2026-12-05
(``docs/history/2026-12-retired-model-families.md``).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from continuum_swr_replay import pinned_runs, session_cache
from continuum_swr_replay.analysis.constants import (
    STARTS_IN_WELL_VISIT,
    VISIT_CONTEXTS,
    VISIT_TIME_CAP_S,
)
from continuum_swr_replay.analysis.event_definition import (
    analysis_exclusions,
    analysis_rules,
)
from continuum_swr_replay.analysis.event_definition.swr_source import event_epoch_ids
from continuum_swr_replay.analysis.event_definition.well_visits import (
    in_well_visit,
    within_visit_time_cap,
)
from continuum_swr_replay.columns import require_columns
from continuum_swr_replay.runs.io import rel
from continuum_swr_replay.runs.staleness import (
    event_table_staleness,
    read_output_manifest,
)
from continuum_swr_replay.session_cache import session_cache_staleness
from continuum_swr_replay.tables.io import read_attrs, resolved_table_path

#: Column names a stop table carries for the absolute-time bounds of one
#: immobility bout. Both are inclusive edges in seconds on the same clock as
#: ``position_info.index``.
_STOP_BOUND_COLUMNS = ("stop_start", "stop_end")


def _stop_bounds(stops: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Start/end arrays of ``stops``, sorted by start and checked for overlap.

    Overlap is a correctness precondition, not a style preference: the
    ``searchsorted`` membership test below only inspects the latest stop that
    begins at or before a time, so an earlier, longer stop containing that time
    would be missed silently.

    Raises
    ------
    ValueError
        If either bound column is absent, a bound is missing/non-finite, a stop
        ends before it starts, or two stops overlap.
    """
    require_columns(stops, _STOP_BOUND_COLUMNS, "the stop table")
    order = np.argsort(stops["stop_start"].to_numpy(dtype=float), kind="stable")
    starts = stops["stop_start"].to_numpy(dtype=float)[order]
    ends = stops["stop_end"].to_numpy(dtype=float)[order]
    if not (np.isfinite(starts).all() and np.isfinite(ends).all()):
        raise ValueError("stop bounds must all be finite")
    if (ends < starts).any():
        raise ValueError("every stop must satisfy stop_end >= stop_start")
    if starts.size > 1 and (starts[1:] < ends[:-1]).any():
        overlapping = int((starts[1:] < ends[:-1]).sum())
        raise ValueError(
            f"{overlapping} stop interval(s) overlap their predecessor; the "
            "interval mask assumes disjoint stops. Restrict to one session "
            "before calling."
        )
    return starts, ends


def events_in_stops(event_starts: np.ndarray, stops: pd.DataFrame) -> np.ndarray:
    """Mark the events whose onset falls inside one of ``stops``.

    An event is assigned to a stop by its onset alone, so an event that begins
    inside a kept stop stays whole even if its tail runs past the stop's end.
    That keeps the event count here equal to the count any onset-keyed table
    reports for the same cohort.

    Parameters
    ----------
    event_starts : numpy.ndarray, shape (n_events,)
        Event onset times in seconds, on the stop table's clock.
    stops : pandas.DataFrame
        Stops to test against, carrying ``stop_start`` and ``stop_end``. Must be
        disjoint, which the canonical stop table is within a session. An empty
        frame marks nothing.

    Returns
    -------
    numpy.ndarray of bool, shape (n_events,)
        True where ``stop_start <= onset <= stop_end`` for some stop. Both edges
        are inclusive, matching the closed intervals the stop table records.

    Raises
    ------
    ValueError
        If ``stop_start`` or ``stop_end`` is absent, or the stops are
        non-finite, inverted, or overlapping.
    """
    times = np.asarray(event_starts, dtype=float)
    starts, ends = _stop_bounds(stops)
    if starts.size == 0:
        return np.zeros(times.shape, dtype=bool)
    # The latest stop beginning at or before each onset is the only one that can
    # contain it, because the stops are disjoint.
    index = np.searchsorted(starts, times, side="right") - 1
    has_candidate = index >= 0
    candidate = np.where(has_candidate, index, 0)
    return np.asarray(has_candidate & (times <= ends[candidate]), dtype=bool)


_VISIT_CONTEXT_COLUMN = "visit_context"
_SINCE_ARRIVAL = "time_since_visit_start_s"

ANALYZED_SUBSET = (
    "the events that start inside a well visit (visit_context in_visit or "
    "spans_visit_end) and no later than "
    f"{VISIT_TIME_CAP_S:g} s after its first poke-in; seconds, time bins and SWRs "
    "inside a well visit (from the first poke-in at a well to the final poke-out) "
    f"and no later than {VISIT_TIME_CAP_S:g} s after the first poke-in (an SWR "
    "counts when its first sample is inside)"
)
"""The analyses' one subset, the start of what an output made over it records as
its ``subset`` (in its manifest; :func:`analyzed_subset`), so a reader can
refuse or mark pending one made otherwise."""


def analyzed_subset(active_exclusions: Sequence[str] | None = None) -> str:
    """What an output made over the analyses' subset records as its ``subset``.

    :data:`ANALYZED_SUBSET`; which end defines a visit (the setting
    ``session_cache.VISIT_END``, read now); and, while an analysis-exclusion
    run is pinned (``pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN``), the active
    reasons it leaves out (``analysis_exclusions.active_reasons`` of
    ``active_exclusions``; None: the default set), so an output records what
    it excluded.
    """
    visit_end = session_cache.VISIT_END_TEXT[session_cache.check_visit_end()]
    subset = f"{ANALYZED_SUBSET}; {visit_end}"
    run = pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN
    if run is None:
        return subset
    active = analysis_exclusions.active_reasons(active_exclusions)
    named = ", ".join(active) if active else "none"
    return (
        f"{subset}; leaving out the rows and time that carry an active "
        f"analysis exclusion of run {run} ({named})"
    )


def subset_staleness(manifest: Mapping[str, Any], what: str) -> str | None:
    """Why an output is not over the analyses' subset, or None.

    An output made over the subset records :func:`analyzed_subset` as its
    ``subset``; one recording another or none was made over other events,
    other time or visits with the other end. One made under a pinned
    analysis-only intervals run whose recorded settings are not the code's is
    stale too (``analysis_rules.intervals_run_staleness``). The events
    summary marks the values read from such an output pending; a figure
    refuses it.

    Parameters
    ----------
    manifest : Mapping
        The output's manifest.
    what : str
        The output, for the note.
    """
    return _off_subset(manifest, what) or analysis_rules.intervals_run_staleness()


def _off_subset(manifest: Mapping[str, Any], what: str) -> str | None:
    """Why an output's recorded ``subset`` is not :func:`analyzed_subset`, or
    None (:func:`subset_staleness` without the run's settings)."""
    if manifest.get("subset") == analyzed_subset():
        return None
    return (
        f"{what} was not made over the analyzed events and time (those that "
        "start inside a well visit, no later than the cap after its first "
        "poke-in, the visit ending at the setting's end); rerun it before "
        "citing"
    )


def _joined(*notes: str | None) -> str | None:
    """The notes that are not None, joined; None when there are none."""
    return "; ".join(note for note in notes if note) or None


def time_mask_staleness(
    manifest: Mapping[str, Any],
    epoch_ids: Iterable[str],
    what: str,
    *,
    cache_dir: Path | None = None,
) -> str | None:
    """Why a time-masked output is not over the analyses' subset and the current
    well visits, or None: ``cohort_selection.subset_staleness`` and
    ``session_cache.session_cache_staleness`` (in ``cache_dir``, default
    ``session_cache_dir``), joined."""
    return _joined(
        subset_staleness(manifest, what),
        session_cache_staleness(manifest, epoch_ids, what, cache_dir=cache_dir),
    )


def stamp_table_rules(
    frame: pd.DataFrame, visit_end: str, exclusions_run: str | None
) -> pd.DataFrame:
    """Stamp a canonical table (in place, and return it) with the rules it was
    built by: the end its visits used (``session_cache.stamp_visit_end``) and
    the analysis-only intervals run that labeled it, None for none
    (``analysis_exclusions.stamp_exclusions_run``); :func:`table_staleness`
    reads both."""
    session_cache.stamp_visit_end(frame, visit_end)
    return analysis_exclusions.stamp_exclusions_run(frame, exclusions_run)


def table_staleness(table: Path) -> list[str]:
    """Why a canonical table's stamps are not the code's settings, read from its
    footer alone (``tables.io.read_attrs``): in this order, it was built with
    another visit end than the setting
    (``session_cache.table_visit_end_staleness``; a table without the stamp was
    built with the visit ending at the final beam break), and it was labeled by
    another analysis-only intervals run than the pinned one
    (``analysis_exclusions.table_exclusions_run_staleness``, given whether it
    carries labels). Empty when it is current."""
    parquet = resolved_table_path(table)
    attrs = read_attrs(parquet)
    has_labels = analysis_exclusions.LABEL_COLUMN in pq.read_schema(parquet).names
    notes = (
        session_cache.table_visit_end_staleness(attrs, rel(table)),
        analysis_exclusions.table_exclusions_run_staleness(
            attrs, has_labels, rel(table)
        ),
    )
    return [note for note in notes if note is not None]


def output_staleness(
    folder: Path,
    *,
    event_table_sha256: str | None = None,
    event_table: Path | None = None,
    subset: bool = True,
    epoch_ids: Iterable[str] | None = None,
    visits_of: Iterable[str] | None = None,
) -> str | None:
    """Why a stored output is stale, or None: the first of its reasons. The one
    composition of the staleness rules over an output's ``manifest.json``: the
    events summary's checks (``reported.events.common.SummaryReads``) and the
    figures' are this function.

    In this order: the current event table (``event_table``, when given) was
    built with the other visit end than the setting, or labeled by another
    analysis-only intervals run than the pinned one (:func:`table_staleness`),
    so every output made from it is too; the pinned analysis-only intervals
    run was made with other settings than the code's
    (``analysis_rules.intervals_run_staleness``);
    it was not made from the current event table
    (``event_table_staleness``, checked when ``event_table_sha256`` is given);
    for a time-masked output (``epoch_ids`` given, the epochs it holds) it is
    not over the analyses' subset from the current well visits
    (:func:`time_mask_staleness`), otherwise, with ``subset``, not
    over the subset (``cohort_selection.subset_staleness``); with
    ``visits_of``, it was not made from the current visits of those epochs
    (``session_cache.session_cache_staleness``).

    Parameters
    ----------
    folder : Path
        The output's folder, with its ``manifest.json``.
    event_table_sha256 : str, optional
        The current canonical event table's SHA-256.
    event_table : Path, optional
        The current canonical event table, whose visit-end stamp is checked.
    subset : bool, optional
        Check that it was made over the analyses' subset (the default).
    epoch_ids : iterable of str, optional
        The epochs a time-masked output holds.
    visits_of : iterable of str, optional
        The epochs whose well visits it must have read.
    """
    manifest = read_output_manifest(folder)
    what = rel(folder)
    # The run's note comes before the subset's, so the subset is checked here
    # without it (subset_staleness would read the run's manifest again).
    reasons = (
        *(() if event_table is None else table_staleness(event_table)),
        analysis_rules.intervals_run_staleness(),
        None
        if event_table_sha256 is None
        else event_table_staleness(manifest, event_table_sha256, what),
        _joined(
            _off_subset(manifest, what),
            session_cache_staleness(manifest, epoch_ids, what),
        )
        if epoch_ids is not None
        else _off_subset(manifest, what)
        if subset
        else None,
        None
        if visits_of is None
        else session_cache_staleness(manifest, visits_of, what),
    )
    return next((reason for reason in reasons if reason is not None), None)


def _visit_contexts(contexts: str | Sequence[str]) -> tuple[str, ...]:
    """The requested labels as a tuple, refusing one the vocabulary lacks."""
    requested = (contexts,) if isinstance(contexts, str) else tuple(contexts)
    unknown = sorted(set(requested) - set(VISIT_CONTEXTS))
    if not requested or unknown:
        raise ValueError(
            f"unknown visit_context value(s) {unknown or requested!r}; expected "
            f"some of {list(VISIT_CONTEXTS)}"
        )
    return requested


def select_visit_context_uncapped(
    table: pd.DataFrame, contexts: str | Sequence[str] = STARTS_IN_WELL_VISIT
) -> pd.DataFrame:
    """Keep the rows of a table whose ``visit_context`` is one of ``contexts``,
    with NO cap on the time since arrival: the label only.

    Not the analyzed events (:func:`select_analyzed_events`). Only the code
    that needs every event that happened reads it: the event history of the
    rate bins, the bins before the cohort step's cap, the content rows before
    the previous event's columns are made (``replay_models.visit_design``,
    ``visit_cohort``, ``content_cohort``); a repository test refuses every
    other caller.

    Every event and stop carries a well-visit label (``visit_context``, made by
    ``event_tables.visit_context``); the tables keep the rows outside a visit,
    and this is where an analysis drops them. The default keeps the rows that
    start inside a well visit (from the first nose-poke in at a well to the
    final poke-out there): ``analysis.constants.STARTS_IN_WELL_VISIT``, the
    rows wholly inside one (``in_visit``) and those that start inside one and
    end after its final poke-out (``spans_visit_end``), because an event
    belongs to the time when it starts. Pass ``"in_visit"`` for the rows wholly
    inside a visit only.

    Parameters
    ----------
    table : pandas.DataFrame
        Any canonical table carrying ``visit_context`` (event, stop,
        event-arm or event-patch grain).
    contexts : str or sequence of str
        The labels to keep, from ``analysis.constants.VISIT_CONTEXTS``;
        default ``STARTS_IN_WELL_VISIT``.

    Returns
    -------
    pandas.DataFrame
        A copy of the kept rows with a fresh integer index; ``table`` is not
        changed.

    Raises
    ------
    ValueError
        If ``table`` has no ``visit_context``, or a requested label is not in
        the vocabulary.
    """
    return table.loc[_in_contexts(table, contexts)].reset_index(drop=True)


def _in_contexts(table: pd.DataFrame, contexts: str | Sequence[str]) -> np.ndarray:
    """True for each row whose ``visit_context`` is one of ``contexts``."""
    keep = _visit_contexts(contexts)
    require_columns(table, [_VISIT_CONTEXT_COLUMN], "the table to select from")
    return table[_VISIT_CONTEXT_COLUMN].isin(keep).to_numpy()


def select_analyzed_events(
    table: pd.DataFrame,
    contexts: str | Sequence[str] = STARTS_IN_WELL_VISIT,
    *,
    cap_s: float | None = VISIT_TIME_CAP_S,
    active_exclusions: Sequence[str] | None = None,
) -> pd.DataFrame:
    """The analyzed rows of a table: those whose ``visit_context`` is one of
    ``contexts`` and that start no later than the cap after their visit's
    first poke-in (``well_visits.within_visit_time_cap`` of
    ``time_since_visit_start_s``; ``analysis.constants.VISIT_TIME_CAP_S``,
    the lead's decision of 2026-12-06). The one selection of the events (and
    of the event-arm rows and the rate bins) that every analysis reads: the
    events summary, the event figures, the measure scripts and the models.

    Parameters
    ----------
    table : pandas.DataFrame
        A table with ``visit_context`` and ``time_since_visit_start_s`` (the
        event, event-arm or event-patch table, the rate bins).
    contexts : str or sequence of str
        As :func:`select_visit_context_uncapped`; default
        ``STARTS_IN_WELL_VISIT``. The cap reads the rows of the labels that
        start inside a visit; a row of another label is not capped.
    cap_s : float or None
        The cap (s); None: no cap (a sensitivity check only).
    active_exclusions : sequence of str, optional
        The analysis exclusions that leave the selection
        (``analysis_exclusions.active_reasons``); None: the default set
        (``DEFAULT_ACTIVE_REASONS``), ``()``: no new rule. While a run is
        pinned, a row whose ``analysis_exclusions`` label names an active
        reason is left out; with no run pinned no label acts
        (``analysis_exclusions.active_labeled``, the one decision). A table
        without labels passes only while no run is pinned
        (``analysis_exclusions.require_labels_when_pinned``).

    Returns
    -------
    pandas.DataFrame
        A copy of the kept rows with a fresh integer index.

    Raises
    ------
    ValueError
        As :func:`select_visit_context_uncapped`, if the table has no
        ``time_since_visit_start_s``, or a row that starts inside a visit has
        none; if a run is pinned and the table has no labels.
    """
    what = "the table to select from"
    # Every row's labels are checked, also with no run pinned (active_labeled
    # checks only the selected rows, and only while a run is pinned).
    analysis_exclusions.require_labels_when_pinned(table, what)
    keep = _in_contexts(table, contexts)
    labels = table.loc[
        keep, table.columns.intersection([analysis_exclusions.LABEL_COLUMN])
    ]
    keep[keep] = ~analysis_exclusions.active_labeled(labels, active_exclusions, what)
    if cap_s is not None:
        require_columns(table, [_SINCE_ARRIVAL], what)
        inside = (
            keep & table[_VISIT_CONTEXT_COLUMN].isin(STARTS_IN_WELL_VISIT).to_numpy()
        )
        keep[inside] = within_visit_time_cap(
            table.loc[inside, _SINCE_ARRIVAL].to_numpy(dtype=float), cap_s
        )
    return table.loc[keep].reset_index(drop=True)


def count_visit_context(
    table: pd.DataFrame,
    contexts: str | Sequence[str] = STARTS_IN_WELL_VISIT,
    *,
    unit_col: str | None = None,
) -> pd.DataFrame:
    """Count a table's rows (or units) per ``visit_context``, kept or dropped.

    The record a summary keeps of what :func:`select_analyzed_events` with the
    same ``contexts`` keeps and drops.

    Parameters
    ----------
    table : pandas.DataFrame
        A table carrying ``visit_context``.
    contexts : str or sequence of str
        The labels :func:`select_analyzed_events` would keep; default
        ``STARTS_IN_WELL_VISIT``.
    unit_col : str, optional
        Count distinct values of this column (``event_id`` on a candidate-row
        table) instead of rows.

    Returns
    -------
    pandas.DataFrame
        One row per label of ``analysis.constants.VISIT_CONTEXTS``, in that
        order, indexed by ``visit_context``: ``n`` (rows, or distinct units)
        and ``kept`` (bool). Labels with no rows have ``n`` 0.

    Raises
    ------
    ValueError
        As :func:`select_analyzed_events`, or if ``unit_col`` is absent.
    """
    keep = _visit_contexts(contexts)
    require_columns(
        table,
        [_VISIT_CONTEXT_COLUMN, *([unit_col] if unit_col else [])],
        "the table to count",
    )
    labels = table[_VISIT_CONTEXT_COLUMN]
    if unit_col is None:
        counts = labels.value_counts()
    else:
        counts = table.groupby(labels, observed=True)[unit_col].nunique()
    out = pd.DataFrame(
        {
            "n": counts.reindex(list(VISIT_CONTEXTS), fill_value=0).astype(int),
            "kept": [label in keep for label in VISIT_CONTEXTS],
        }
    )
    out.index.name = _VISIT_CONTEXT_COLUMN
    return out


def select_events_in(table: pd.DataFrame, event_ids: Sequence[Any]) -> pd.DataFrame:
    """Keep the rows of a per-event table whose ``event_id`` is among ``event_ids``.

    A stored table made over every event (a per-event measure, its time bins,
    an event with its matched control row under the same id) is read over the
    events :func:`select_analyzed_events` keeps by passing their ``event_id``.
    Every row of a kept id is kept, however many it has.

    Parameters
    ----------
    table : pandas.DataFrame
        A table carrying ``event_id``.
    event_ids : sequence
        The ids to keep, for example ``select_analyzed_events(events)["event_id"]``.

    Returns
    -------
    pandas.DataFrame
        A copy of the kept rows, in their order, with a fresh integer index;
        ``table`` is not changed.

    Raises
    ------
    ValueError
        If ``table`` has no ``event_id``.
    """
    require_columns(table, ["event_id"], "the per-event table to select from")
    keep = table["event_id"].isin(pd.unique(np.asarray(event_ids)))
    return table.loc[keep].reset_index(drop=True)


def check_visit_context_starts(
    events: pd.DataFrame, visits: Mapping[str, tuple[np.ndarray, np.ndarray]]
) -> None:
    """Raise unless each event's label says what its start says about the visits.

    The selection reads ``visit_context``; the time-masked outputs read the
    visits themselves (``well_visits.in_well_visit``). They describe one subset
    only if, for every event, ``visit_context`` is one of
    ``STARTS_IN_WELL_VISIT`` exactly when ``event_start_s`` is inside one of
    its epoch's visits. A table labeled from other visits than ``visits`` (a
    refreshed session cache, another table) fails here.

    Parameters
    ----------
    events : pandas.DataFrame
        Every event of the table: ``animal``, ``session_date``, ``epoch``,
        ``event_start_s`` and ``visit_context``.
    visits : Mapping
        Each epoch id (``swr_source.swr_epoch_id_of_session``) to its visits'
        ``(arrival_times, departure_times)``.

    Raises
    ------
    ValueError
        If an epoch of ``events`` has no visits in ``visits``, or some events'
        label and start disagree (their count, and an example).
    """
    require_columns(
        events,
        ["event_start_s", _VISIT_CONTEXT_COLUMN],
        "the events to check against the visits",
    )
    epoch_ids = event_epoch_ids(events).to_numpy()
    if missing := sorted(set(epoch_ids) - set(visits)):
        raise ValueError(
            f"no well visits for {len(missing)} epochs of the events, e.g. "
            f"{missing[:3]}"
        )
    starts = events["event_start_s"].to_numpy(dtype=np.float64)
    inside = np.zeros(len(events), dtype=bool)
    for identifier in pd.unique(epoch_ids):
        rows = epoch_ids == identifier
        inside[rows] = in_well_visit(starts[rows], *visits[identifier])
    labeled = events[_VISIT_CONTEXT_COLUMN].isin(STARTS_IN_WELL_VISIT).to_numpy()
    disagree = np.flatnonzero(inside != labeled)
    if disagree.size:
        example = events.iloc[disagree[0]]
        raise ValueError(
            f"{disagree.size} of {len(events)} events' visit_context disagrees with "
            "their start against the well visits, e.g. the event of "
            f"{epoch_ids[disagree[0]]} starting at {example['event_start_s']} s, "
            f"labeled {example[_VISIT_CONTEXT_COLUMN]!r} but "
            f"{'inside' if inside[disagree[0]] else 'outside'} a visit"
        )
