"""The cohort step of the model series: one session's rows of one kind, the
in-visit bins of the visit time-bin design, from the session's tables.

:func:`cohort_rows`: ``visit_design.visit_timebins`` of a session and kind ->
``select_visit_context_uncapped`` (the only filter of the bins) -> each visit's outcome
columns (``series_form.outcome_columns``) and each bin's past events
(:func:`history_columns`) -> with ``qvals``, each bin's visit covariates
(``visit_covariates``) -> the bins after the cap on the time since arrival
left out (``analysis.constants.VISIT_TIME_CAP_S``), as :class:`CohortRows`,
with the counts of what was kept and dropped. :func:`not_at_risk_starts` lists
the event starts the design does not count, those after the cap among them. The rate series fits these rows (``rate.fit``); the
content series leaves out the same starts and reads the bins' at-risk time
(``content.models``, ``content.content_weighted_rates``); the mPFC
series reads the bins of a session with no event (``mpfc.rows``). So the
three series analyze the same events, and none imports another for its rows.

A bin's history (:func:`history_columns`) is the lags from the ends of the
past events of its visit, of the kind and of the other kind, up to
:data:`MAX_LAG_S`; the rate series' history terms read them
(``rate.event_history``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyarrow as pa

from continuum_swr_replay import pinned_runs
from continuum_swr_replay.analysis.constants import VISIT_TIME_CAP_S
from continuum_swr_replay.analysis.event_definition import analysis_exclusions
from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    excluded_intervals_by_session,
)
from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    count_visit_context,
    select_visit_context_uncapped,
)
from continuum_swr_replay.analysis.event_definition.swr_source import (
    swr_epoch_id_of_session,
)
from continuum_swr_replay.analysis.event_definition.well_visits import (
    within_visit_time_cap,
)
from continuum_swr_replay.analysis.replay_models.series_form import RATE_BIN_S
from continuum_swr_replay.intervals import pad_intervals
from continuum_swr_replay.parameters import NON_LOCAL_DEAD_TIME_S, NON_LOCAL_MIN_GAP_S
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

from .series_form import outcome_columns
from .visit_covariates import attach_visit_covariates, visit_covariates
from .visit_design import (
    EVENT_KINDS,
    HISTORY_ONLY,
    KIND_GIVEN_AN_EVENT,
    TIME_TOLERANCE_S,
    past_events_in_visit,
    visit_timebins,
)

__all__ = [
    "AFTER_VISIT_TIME_CAP",
    "AWAY_FROM_WELL",
    "EXPOSURE",
    "MAX_LAG_S",
    "MIN_LAG_S",
    "OTHER_KIND_LAGS",
    "RESPONSE",
    "SAME_KIND_LAGS",
    "CohortRows",
    "cohort_rows",
    "cohort_rows_from_tables",
    "cohort_rows_tables",
    "history_columns",
    "lag_lists",
    "not_at_risk_starts",
    "session_visit_covariates",
    "run_excluded_time",
]

#: The reason :func:`not_at_risk_starts` gives an event of the default set
#: that starts after the cap on the time since its visit's first poke-in.
AFTER_VISIT_TIME_CAP = "after_visit_time_cap"

#: The reason :func:`not_at_risk_starts` gives an event of the default set that
#: carries an active analysis exclusion (``analysis_exclusions``).
IN_ANALYSIS_EXCLUSION = "in_analysis_exclusion"

#: The reason it gives one left out only because the animal was away from the
#: well (``analysis_exclusions.history_only``): it stays in the history.
AWAY_FROM_WELL = "away_from_well"

#: The bin's at-risk seconds, the Poisson offset's column.
EXPOSURE = "exposure"
#: The bin's event starts of the kind, the response.
RESPONSE = "count"

#: DECIDED (lead, 2026-11-29, 18:39: "ok", to lags up to 5 s): the longest lag
#: from a past event's end (s); an event that ended longer ago has no effect.
MAX_LAG_S = 5.0

#: The shortest lag from a past event's end (s): the dead time after an
#: event's end (2 ms), which cannot give a recorded start, so that the at-risk
#: time after an event starts there (``parameters.NON_LOCAL_DEAD_TIME_S``). The
#: lower end of the history curves' lag axis.
MIN_LAG_S = NON_LOCAL_DEAD_TIME_S

#: The lags (s) of each bin's past events of the kind modeled and of the
#: other kind, from each event's end (lists, :func:`lag_lists`).
SAME_KIND_LAGS = "history_lags_same_kind_s"
OTHER_KIND_LAGS = "history_lags_other_kind_s"


def _kind(kind: str) -> str:
    if kind not in EVENT_KINDS:
        raise ValueError(f"kind must be one of {sorted(EVENT_KINDS)}: {kind!r}")
    return kind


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
    if np.any(lag < MIN_LAG_S - TIME_TOLERANCE_S):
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


# --- The cohort step ---------------------------------------------------------


def _require_int_counts(counts: Mapping, where: str) -> None:
    """Refuse cohort counts whose values are not whole numbers or flags (a
    nested mapping is read the same way): ``rate.fit._summed`` sums them."""
    for name, value in counts.items():
        if isinstance(value, Mapping):
            _require_int_counts(value, f"{where}[{name!r}]")
        elif not isinstance(value, bool | np.bool_ | int | np.integer):
            raise ValueError(
                f"{where}[{name!r}] must be a count (an int) or a flag: {value!r}"
            )


@dataclass(frozen=True)
class CohortRows:
    """One session's in-visit bins of one kind, with the outcome columns, and
    the counts of what the cohort step kept and dropped.

    Attributes
    ----------
    kind : str
    rows : pd.DataFrame
        The selected bins with ``series_form.outcome_columns`` and the lags
        of their past events (:func:`history_columns`).
    counts : dict
        JSON-ready (:func:`cohort_rows`).
    design_rows : pd.DataFrame or None
        The rows the design's constants come from: given exactly for the rows
        of :data:`KIND_GIVEN_AN_EVENT` (its rows are the event starts, its
        design rows the bins of the rate models, ``event_kind_model``); None
        for the rows of an event kind, whose design is built on ``rows``.

    Raises
    ------
    ValueError
        If ``kind`` is not an event kind or :data:`KIND_GIVEN_AN_EVENT`,
        ``design_rows`` are given for an event kind or missing for the kind
        given an event, or a count is not an int (or a flag).
    """

    kind: str
    rows: pd.DataFrame
    counts: dict
    design_rows: pd.DataFrame | None = None

    def __post_init__(self) -> None:
        if self.kind not in (*EVENT_KINDS, KIND_GIVEN_AN_EVENT):
            raise ValueError(
                f"kind must be one of {[*EVENT_KINDS, KIND_GIVEN_AN_EVENT]}: "
                f"{self.kind!r}"
            )
        if (self.design_rows is not None) != (self.kind == KIND_GIVEN_AN_EVENT):
            raise ValueError(
                f"design_rows are given exactly for the rows of {KIND_GIVEN_AN_EVENT!r} "
                f"(the bins its design is built on), not for {self.kind!r}"
            )
        _require_int_counts(self.counts, "counts")


def cohort_rows_tables(
    cohort: Mapping[tuple[str, str, str], CohortRows],
) -> tuple[dict[str, dict], dict]:
    """A cohort's rows as the series' store keeps them
    (``series_io.StoredCohort``): its tables and its JSON fields.

    Parameters
    ----------
    cohort : mapping of (animal, session_date, epoch) to CohortRows

    Returns
    -------
    tables : dict
        ``rows`` (session key -> ``CohortRows.rows``) and, where the sessions
        give them, ``design_rows``.
    fields : dict
        ``sessions`` (each key, a list, in order), ``kind`` and ``counts``,
        one entry per session.

    Raises
    ------
    ValueError
        If some sessions give ``design_rows`` and others do not.
    """
    given = [rows.design_rows is not None for rows in cohort.values()]
    if any(given) and not all(given):
        raise ValueError("some sessions give design_rows and others do not")
    tables: dict[str, dict] = {"rows": {key: c.rows for key, c in cohort.items()}}
    if any(given):
        tables["design_rows"] = {key: c.design_rows for key, c in cohort.items()}
    fields = {
        "sessions": [list(key) for key in cohort],
        "kind": [c.kind for c in cohort.values()],
        "counts": [c.counts for c in cohort.values()],
    }
    return tables, fields


def cohort_rows_from_tables(
    tables: Mapping[str, Mapping], fields: Mapping
) -> dict[tuple[str, str, str], CohortRows]:
    """The cohort of :func:`cohort_rows_tables`'s tables and fields, read
    back (session key -> :class:`CohortRows`, in the stored order)."""
    keys = [tuple(key) for key in fields["sessions"]]
    design = tables.get("design_rows")
    return {
        key: CohortRows(
            kind,
            tables["rows"][key],
            counts,
            None if design is None else design[key],
        )
        for key, kind, counts in zip(
            keys, fields["kind"], fields["counts"], strict=True
        )
    }


def _label_counts(table: pd.DataFrame) -> dict[str, dict]:
    counted = count_visit_context(table)
    return {
        str(label): {"n": int(row["n"]), "kept": bool(row["kept"])}
        for label, row in counted.iterrows()
    }


def bins_and_events(
    rows: pd.DataFrame, name: str, events: str | None = RESPONSE
) -> dict[str, int]:
    """``bins_<name>`` and ``events_<name>``: the rows (bins) of ``rows`` and
    their event starts (the column ``events`` summed; with None, each row is
    one event)."""
    n_events = len(rows) if events is None else int(rows[events].sum())
    return {f"bins_{name}": len(rows), f"events_{name}": n_events}


def cohort_rows(
    stop_table: pd.DataFrame,
    events: pd.DataFrame,
    port_experiences: pd.DataFrame,
    *,
    kind: str,
    excluded_intervals: pd.DataFrame | None = None,
    bin_s: float = RATE_BIN_S,
    qvals: pd.DataFrame | None = None,
    dead_time_s: float = NON_LOCAL_DEAD_TIME_S,
    min_gap_s: float = NON_LOCAL_MIN_GAP_S,
    visit_time_cap_s: float | None = VISIT_TIME_CAP_S,
    active_exclusions: Sequence[str] | None = None,
) -> CohortRows:
    """One session's rows of one kind, by the cohort step (module docstring).

    Parameters
    ----------
    stop_table, events, port_experiences : pd.DataFrame
        One session's stops, its events and its port experiences, as
        ``visit_timebins`` takes them.
    qvals : pd.DataFrame, optional
        ``qvals_table``: when given, each bin gets its visit's covariates
        (``visit_covariates.visit_covariates`` and
        ``attach_visit_covariates``, one to one, no bin dropped), and
        ``counts["visit_covariates"]`` their counts. Needed by every model
        that reads a visit covariate.
    kind : {"SWR", "No SWR"}
    excluded_intervals : pd.DataFrame, optional
        As ``visit_timebins`` takes it (None reads it from the SWR source).
    bin_s : float
        Bin width (s); default ``RATE_BIN_S``.
    dead_time_s, min_gap_s : float
        As ``visit_timebins`` takes them: the non-local events' dead time
        and minimum gap by default; an event source with another rule (a
        continuous-time simulation) gives its own.
    visit_time_cap_s : float or None
        The cap on the time since a visit's first poke-in (s; default
        ``analysis.constants.VISIT_TIME_CAP_S``, a run passes its settings'
        ``visit_time_cap_s``; None: no cap). The design is cut at the cap
        (``visit_timebins``) and the bins after it are left out, last
        (``well_visits.within_visit_time_cap`` of each bin's
        ``time_since_visit_start_s``): the outcome columns, the history and
        the visit covariates are made before, so an event after the cap
        stays in every history and no visit's place in the session changes.
    active_exclusions : sequence of str, optional
        The active analysis exclusions (``analysis_exclusions.active_reasons``;
        None: the default set, the run's
        ``VisitRateSettings.analysis_exclusions``), applied as excluded time is
        (:func:`_as_excluded_time`, one convention): their widened intervals are
        cut out of the bins, and an event carrying one is not in the design
        (no count, no history, no blocked exposure), so its start bin, when it
        lies outside the interval, stays at risk with the event not counted;
        an event left out only because the animal was away from the well
        (``analysis_exclusions.KEPT_IN_HISTORY_REASONS``) is not counted either,
        but stays in the history and blocks its time, as one after the cap.
        Applied only while a run of them is pinned; then ``counts`` also holds
        ``events_in_analysis_exclusion`` (the kind's events of the default set
        left out).

    Returns
    -------
    CohortRows
        ``counts`` holds, for the session and kind: ``bins_visit_context``
        and ``events_visit_context`` (``count_visit_context`` of the bins and
        of the kind's events: per label, ``n`` and ``kept``);
        ``starts_not_at_risk`` and ``starts_not_at_risk_by_reason`` (the event
        starts the design does not count, ``visit_timebins``' ``attrs``);
        ``events_on_stop_first_sample`` (those of them on a stop's first
        sample; these three are over all the session's bins), and
        ``events_not_at_risk_in_default_set`` (the kind's events of the
        default set among those starts, so that the default set's events are
        ``events_selected`` plus these); ``bins_selected`` and
        ``events_selected`` (by ``select_visit_context_uncapped``);
        ``bins_selected_split_at_risk`` (the selected bins whose at-risk
        time is in two pieces, ``visit_timebins``' ``split_at_risk``);
        ``bins_after_visit_time_cap`` and ``events_after_visit_time_cap``
        (the in-visit bins after the cap, left out, and their event starts
        of the kind). A model's rows are counted at the fit
        (``rate.fit.model_rows``).
    """
    _kind(kind)
    labeled_counts = _labeled_counts(events, kind, active_exclusions)
    events, excluded_intervals = _as_excluded_time(
        stop_table, events, excluded_intervals, active_exclusions
    )
    bins = visit_timebins(
        stop_table,
        events,
        port_experiences,
        kind=kind,
        bin_s=bin_s,
        excluded_intervals=excluded_intervals,
        dead_time_s=dead_time_s,
        min_gap_s=min_gap_s,
        visit_time_cap_s=visit_time_cap_s,
    )
    kind_events = _counted_events(events, kind)
    selected = select_visit_context_uncapped(bins).reset_index(drop=True)
    selected = pd.concat(
        [
            selected,
            outcome_columns(selected, port_experiences),
            history_columns(selected, events, kind),
        ],
        axis=1,
    )
    counts: dict = {
        "bins_visit_context": _label_counts(bins),
        "events_visit_context": _label_counts(kind_events),
        "starts_not_at_risk": int(bins.attrs["n_starts_not_at_risk"]),
        "starts_not_at_risk_by_reason": dict(
            bins.attrs["n_starts_not_at_risk_by_reason"]
        ),
        "events_on_stop_first_sample": int(
            bins.attrs["n_starts_not_at_risk_by_reason"]["stop_start"]
        ),
        "events_not_at_risk_in_default_set": int(
            select_visit_context_uncapped(kind_events)["event_start_s"]
            .isin(bins.attrs["starts_not_at_risk_s"])
            .sum()
        ),
    }
    if qvals is not None:
        visits = visit_covariates(selected, port_experiences, qvals)
        selected = attach_visit_covariates(selected, visits)
        counts["visit_covariates"] = visits.attrs["counts"]
    # the cap, last: everything above read the bins after it too
    capped = ~within_visit_time_cap(
        selected["time_since_visit_start_s"].to_numpy(dtype=float), visit_time_cap_s
    )
    counts |= bins_and_events(selected.loc[capped], "after_visit_time_cap")
    selected = selected.loc[~capped].reset_index(drop=True)
    counts |= labeled_counts
    counts |= bins_and_events(selected, "selected")
    # bins whose at-risk time is in two pieces: history read at the first
    counts["bins_selected_split_at_risk"] = int(selected["split_at_risk"].sum())
    return CohortRows(kind, selected, counts)


def session_visit_covariates(
    stop_table: pd.DataFrame,
    events: pd.DataFrame,
    port_experiences: pd.DataFrame,
    qvals: pd.DataFrame,
    *,
    excluded_intervals: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """The covariates of every visit a session's events can be in
    (``visit_covariates.visit_covariates``): the visit table the content and
    the mPFC series join to the events (``content_cohort.content_rows``).

    The visits are those with a time bin outside excluded time, with NO cap on
    the time since arrival and NO analysis exclusion cut out, whatever the
    run's settings. Both leave out events and bins, not visits: the events
    are joined to their visits before they leave (:func:`not_at_risk_starts`),
    because some of them stay in the history, and an exclusion can cover
    every bin of a visit that has events.

    Parameters
    ----------
    stop_table, events, port_experiences, excluded_intervals
        As :func:`cohort_rows`; no event is counted.
    qvals : pd.DataFrame
        ``qvals_table``.
    """
    bins = cohort_rows(
        stop_table,
        events.iloc[:0],
        port_experiences,
        kind="SWR",
        excluded_intervals=excluded_intervals,
        visit_time_cap_s=None,
        active_exclusions=(),
    ).rows
    return visit_covariates(bins, port_experiences, qvals)


def not_at_risk_starts(
    stop_table: pd.DataFrame,
    events: pd.DataFrame,
    port_experiences: pd.DataFrame,
    *,
    kind: str,
    excluded_intervals: pd.DataFrame | None = None,
    visit_time_cap_s: float | None = VISIT_TIME_CAP_S,
    active_exclusions: Sequence[str] | None = None,
) -> pd.DataFrame:
    """The event starts of a kind that the rate design does not count, with
    the design's reason: those with no at-risk time before them
    (``visit_timebins`` called as :func:`cohort_rows` calls it, its
    ``attrs`` read), and the events of the kind in the default set that
    start after the cap on the time since their visit's first poke-in
    (``visit_time_cap_s``, as :func:`cohort_rows` takes it; reason
    :data:`AFTER_VISIT_TIME_CAP`; an event listed for the first reason keeps
    it), and, while an analysis-exclusion run is pinned, those whose
    ``analysis_exclusions`` label names an active reason (``active_exclusions``,
    as :func:`cohort_rows` takes it; reason :data:`AWAY_FROM_WELL` when its only
    active reasons are ``analysis_exclusions.KEPT_IN_HISTORY_REASONS``, so that
    it stays in the history, else :data:`IN_ANALYSIS_EXCLUSION`). The
    content series leaves out the same events, so that both families analyze
    the same events.

    Returns
    -------
    pd.DataFrame
        One row per start: ``event_start_s``, ``reason`` (one of the
        design's reasons: ``stop_start``, ``poke_in``, ``poke_out``,
        ``excluded_end``, ``after_event``, or :data:`AFTER_VISIT_TIME_CAP`,
        :data:`IN_ANALYSIS_EXCLUSION` or :data:`AWAY_FROM_WELL`)
        and ``in_default_set``: whether
        the start is that of an event of the kind in the default set
        (``select_visit_context_uncapped``), within the design's tolerance
        (``visit_design.TIME_TOLERANCE_S``); their number is
        :func:`cohort_rows`' ``events_not_at_risk_in_default_set``.
    """
    _kind(kind)
    labeled, labeled_reason = _labeled_starts(events, kind, active_exclusions)
    events, excluded_intervals = _as_excluded_time(
        stop_table, events, excluded_intervals, active_exclusions
    )
    bins = visit_timebins(
        stop_table,
        events,
        port_experiences,
        kind=kind,
        excluded_intervals=excluded_intervals,
        visit_time_cap_s=visit_time_cap_s,
    )
    start = np.asarray(bins.attrs["starts_not_at_risk_s"], dtype=float)
    reason = np.asarray(bins.attrs["starts_not_at_risk_reason"], object)
    default = select_visit_context_uncapped(_counted_events(events, kind))
    capped = ~within_visit_time_cap(
        default["time_since_visit_start_s"].to_numpy(dtype=float), visit_time_cap_s
    )
    default = default["event_start_s"].to_numpy(dtype=float)
    near = np.abs(start[:, None] - default[None, :]) <= TIME_TOLERANCE_S
    late = default[capped & ~near.any(axis=0)]
    return pd.DataFrame(
        {
            "event_start_s": np.concatenate([start, late, labeled]),
            "reason": np.concatenate(
                [
                    reason,
                    np.full(late.size, AFTER_VISIT_TIME_CAP, dtype=object),
                    labeled_reason,
                ]
            ),
            "in_default_set": np.concatenate(
                [
                    near.any(axis=1),
                    np.ones(late.size, dtype=bool),
                    np.ones(labeled.size, dtype=bool),
                ]
            ),
        }
    )


def _counted_events(events: pd.DataFrame, kind: str) -> pd.DataFrame:
    """The kind's events of :func:`_as_excluded_time` that the design counts:
    all but those that stay only for the history (``HISTORY_ONLY``)."""
    kind_events = events[events["is_swr"] == EVENT_KINDS[kind]]
    if HISTORY_ONLY not in kind_events:
        return kind_events
    return kind_events[~kind_events[HISTORY_ONLY].to_numpy(dtype=bool)]


def _labeled_starts(
    events: pd.DataFrame, kind: str, active_exclusions
) -> tuple[np.ndarray, np.ndarray]:
    """The starts of the kind's events of the default set that carry an active
    analysis exclusion, and each one's reason (:data:`AWAY_FROM_WELL` or
    :data:`IN_ANALYSIS_EXCLUSION`)."""
    kind_events = select_visit_context_uncapped(
        events[events["is_swr"] == EVENT_KINDS[kind]]
    )
    active = analysis_exclusions.active_labeled(
        kind_events, active_exclusions, "the events"
    )
    away = analysis_exclusions.history_only(
        kind_events, active_exclusions, "the events"
    )
    reason = np.where(away, AWAY_FROM_WELL, IN_ANALYSIS_EXCLUSION).astype(object)
    return kind_events["event_start_s"].to_numpy(dtype=float)[active], reason[active]


def _labeled_counts(events: pd.DataFrame, kind: str, active_exclusions) -> dict:
    """``events_in_analysis_exclusion``: the kind's events of the default set
    that carry an active reason (only while a run is pinned)."""
    if pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN is None:
        return {}
    return {
        "events_in_analysis_exclusion": int(
            _labeled_starts(events, kind, active_exclusions)[0].size
        )
    }


def _as_excluded_time(
    stop_table: pd.DataFrame,
    events: pd.DataFrame,
    excluded_intervals: pd.DataFrame | None,
    active_exclusions,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """The events and excluded time the rate design reads, with the active
    analysis exclusions treated as excluded time is (one convention).

    While a run is pinned: the events that carry an active reason leave
    ``events`` (as an event the excluded-time rule drops is not in the event
    table: no count, no history, no blocked exposure), and the active reasons'
    widened intervals join the session's excluded time, so the bins are cut
    there (as at excluded time). A start bin that lies outside the interval
    stays at risk with the event not counted, exactly as at the edge of
    excluded time. An event whose active reasons are all of
    ``analysis_exclusions.KEPT_IN_HISTORY_REASONS`` (the animal was away from the
    well) stays, marked :data:`HISTORY_ONLY`: not counted, and in the history and
    the blocked exposure as every event that happened. With no run pinned both
    are returned as given.
    """
    if pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN is None:
        return events, excluded_intervals
    labeled = analysis_exclusions.active_labeled(
        events, active_exclusions, "the events"
    )
    away = analysis_exclusions.history_only(events, active_exclusions, "the events")
    return (
        events.assign(**{HISTORY_ONLY: away}).loc[~labeled | away],
        run_excluded_time(stop_table, excluded_intervals, active_exclusions),
    )


def run_excluded_time(
    stop_table: pd.DataFrame,
    excluded_intervals: pd.DataFrame | None,
    active_exclusions: Sequence[str] | None,
) -> pd.DataFrame | None:
    """The excluded time a run's rate design cuts its bins at: the session's
    excluded time with, while a run of analysis exclusions is pinned, the
    active reasons' intervals joined to it (:func:`_as_excluded_time`); with
    no run pinned, ``excluded_intervals`` as given.

    Parameters
    ----------
    stop_table : pd.DataFrame
        The sessions' stops (their session columns).
    excluded_intervals : pd.DataFrame or None
        The sessions' excluded time; None, read from the stops
        (``excluded_intervals_by_session``).
    active_exclusions : sequence of str or None
        The run's active analysis exclusions (``VisitRateSettings``); None,
        the default set.
    """
    if pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN is None:
        return excluded_intervals
    if excluded_intervals is None:
        excluded_intervals = excluded_intervals_by_session(stop_table)
    keys = stop_table[list(SESSION_COLUMNS)].drop_duplicates()
    parts = [excluded_intervals[[*SESSION_COLUMNS, "start_time", "end_time"]]]
    for key in keys.itertuples(index=False):
        exclusions = analysis_exclusions.active_epoch_exclusions(
            swr_epoch_id_of_session(*key), active_exclusions
        )
        parts.append(
            exclusions.active_intervals.assign(
                **dict(zip(SESSION_COLUMNS, key, strict=True))
            )[[*SESSION_COLUMNS, "start_time", "end_time"]]
        )
    combined = pd.concat(parts, ignore_index=True)
    merged = []
    for key, part in combined.groupby(list(SESSION_COLUMNS), sort=False):
        whole = pad_intervals(part, 0.0)
        merged.append(whole.assign(**dict(zip(SESSION_COLUMNS, key, strict=True))))
    return (
        pd.concat(merged, ignore_index=True)[
            [*SESSION_COLUMNS, "start_time", "end_time"]
        ]
        if merged
        else combined
    )
