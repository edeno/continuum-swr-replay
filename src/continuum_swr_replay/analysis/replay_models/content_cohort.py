"""The content series' cohort step: the rows of the non-local events, one per
event and track arm, with the arms' roles and covariates, from the event-arm
table, the port experiences and the rate series' visit table.

:func:`content_rows`: ``select_visit_context_uncapped`` (the events that start inside
a well visit) -> the nine rows of each event checked (:func:`check_candidates`)
-> each row's role (:func:`assign_roles`) -> the event-level covariates of the
event's visit and the arm-level covariates (:func:`arm_reward_lags`,
:func:`arm_visit_lags`, :func:`left_patch_of`) -> ``len`` against ``L0``, as a
:class:`ContentCohort` with the counts of what was kept and dropped. The
columns are named here (:data:`RESPONSE`, :data:`ARM`, :data:`ROLE`, ...);
what each covariate is, is written in ``content.models``' module
docstring. :meth:`ContentCohort.kind_rows` splits one kind's rows by session
(:func:`session_rows`); :func:`leave_out_not_at_risk` leaves out the events
whose start the rate design does not count (``visit_cohort.not_at_risk_starts``),
so that the rate and the content models analyze the same events; and
:func:`reference_log_duration` is ``L0``, the median log event duration over
the cohort's events of both kinds. The content series fits these rows
(``content.models``); the mPFC series builds an mPFC day's events from
them (``mpfc.rows``), and neither imports the other for them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.constants import STARTS_IN_WELL_VISIT
from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    count_visit_context,
    select_analyzed_events,
    select_visit_context_uncapped,
)
from continuum_swr_replay.analysis.regression.sessions import SessionKey
from continuum_swr_replay.columns import require_columns
from continuum_swr_replay.data_loaders.constants import (
    ALL_ARMS,
    LEAF_ARMS,
    TRUNK_ARMS,
    WELL_ARMS,
    WELL_PATCH_MAPPING,
)
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

from ..behavior.covariates.history import prepare_port_experiences
from . import declared_tests as dt
from . import series_form as sf
from .covariate_timing import assert_predictor_timing
from .visit_cohort import IN_ANALYSIS_EXCLUSION
from .visit_covariates import (
    AFTER_PATCH_SWITCH,
    AFTER_RULE_CHANGE,
    SINCE_PATCH_SWITCH,
    SINCE_RULE_CHANGE,
    attach_visit_covariates,
    evidence_count,
)
from .visit_design import TIME_TOLERANCE_S

__all__ = [
    "ARM",
    "ARM_REWARD_LAGS",
    "ARM_VISIT_LAGS",
    "ARRIVAL",
    "BELIEF_COLUMNS",
    "CANDIDATE_ARM_COLUMNS",
    "CUR",
    "EVENT_DURATION",
    "EVENT_END",
    "EVENT_START",
    "EVIDENCE_ARM",
    "KIND",
    "LEAF",
    "LEAVING",
    "LEFT_PATCH",
    "LEN",
    "LEN_X_ROLE",
    "LOG_COUNT",
    "NEVER_X_OTH",
    "NOT_AT_RISK_LEFT_OUT",
    "NOT_IN_HISTORY_REASONS",
    "OTH",
    "OTH_VISITED",
    "PATCH_SWITCH_APPLIES",
    "RECENCY_TRIALS",
    "REFERENCE_ROLE",
    "RESPONSE",
    "REWARD",
    "REW_X_CUR",
    "ROLE",
    "ROLES",
    "RULE_CHANGE_APPLIES",
    "SINCE_VISIT",
    "TRIAL",
    "UNCERT_ARM",
    "UNIT",
    "VALUE_ARM",
    "VISIT",
    "VISIT_REWARDED",
    "ContentCohort",
    "arm_reward_lags",
    "arm_visit_lags",
    "assign_roles",
    "check_candidates",
    "content_rows",
    "leave_out_not_at_risk",
    "left_patch_of",
    "reference_log_duration",
    "session_rows",
]

UNIT = "event_id"
KIND = "kind"
#: The event's start (s, the session's clock).
EVENT_START = "event_start_s"


RESPONSE = "arm_fraction"
ARM = "candidate_arm"
ROLE = "role"
#: The arm roles, the reference first (``content.models``' module
#: docstring).
ROLES: tuple[str, ...] = ("other_leaf", "current", "previous", "trunk")
REFERENCE_ROLE = "other_leaf"
VISIT = sf.UNIT

#: The event-level covariates of the rate series (their columns there).
REWARD = sf.REWARD
VISIT_REWARDED = sf.VISIT_REWARDED
ARRIVAL = sf.ARRIVAL
LEAVING = sf.LEAVING
TRIAL = sf.TRIAL

#: The arm indicators: 1 on the current arm's row, on the other-leaf rows, on
#: the six arms that end in a well.
CUR = "cur"
OTH = "oth"
LEAF = "leaf"
#: ``rew`` on the current arm's row (0 elsewhere): the column of ``rew:cur``.
REW_X_CUR = "rew_x_cur"
#: 1 on the leaf arms of the patch the animal left at its last patch switch.
LEFT_PATCH = "left_patch"
#: The outcomes of the arm's own earlier visits, lag 1 the most recent.
ARM_REWARD_LAGS: tuple[str, ...] = tuple(f"arm_reward_lag_{k}" for k in sf.LAGS)
#: Whether the k-th most recent earlier visit to this arm's well exists (1)
#: or not (0), on the other-leaf rows only (0 elsewhere), lag 1 the most
#: recent: the familiarity curve's columns.
ARM_VISIT_LAGS: tuple[str, ...] = tuple(f"arm_visited_lag_{k}_x_oth" for k in sf.LAGS)
#: The belief about the arm's well before the outcome (leaf rows).
VALUE_ARM = "reward_belief_mean_candidate_arm_preoutcome"
UNCERT_ARM = "reward_belief_variance_candidate_arm_preoutcome"
#: The two belief columns of a candidate arm, on the leaf rows (0 on the trunk
#: rows): the columns of the content series' belief slopes
#: (``content.models.BELIEF_SLOPES``, in this order).
BELIEF_COLUMNS: tuple[str, ...] = (VALUE_ARM, UNCERT_ARM)
#: The log evidence count of the belief about the arm's well, ``log(n + 1)``
#: with ``n`` from its mean and variance (``visit_covariates.evidence_count``),
#: on the visited other-leaf rows (:data:`OTH_VISITED`; NaN there where the
#: value or the variance is missing, 0 on every other row), made by
#: :func:`content_rows`.
EVIDENCE_ARM = "log1p_evidence_count_candidate_arm"
#: The trials since the arm's well was last visited, on ``log``, clipped
#: (other-leaf rows; 0 elsewhere). An arm never visited so far carries the
#: log of the censored count (the port experiences so far plus one), a
#: stand-in the recency curve does not read (its ``by``, :data:`OTH_VISITED`,
#: is 0 there).
SINCE_VISIT = "log_trials_since_last_visit"
#: Never visited so far in the session, on the other-leaf rows (no model
#: term reads it: the familiarity curve carries an arm never visited;
#: :data:`OTH_VISITED` is made from it).
NEVER_X_OTH = "never_visited_x_oth"
#: 1 on the other-leaf rows of an arm visited before in the session
#: (:data:`OTH` times ``1 -`` :data:`NEVER_X_OTH`): the rows the recency curve
#: acts on (decision C11).
OTH_VISITED = "oth_visited"
#: ``log(duration) - L0``.
LEN = "len"
#: The event's end (s, the session's clock): its last sample's time, the
#: event table's ``event_end_s`` (an interval's end is its last sample, as in
#: the rate series' lag from an event's end, ``visit_design``).
EVENT_END = "event_end_s"
#: The event's duration (s): the number of its samples times the sample
#: interval, the event table's ``event_duration_s``; not :data:`EVENT_END`
#: less :data:`EVENT_START`, which is one sample interval shorter.
EVENT_DURATION = "event_duration_s"
#: The by of each count curve: 1 where it applies. The rule-change curve
#: applies on the current arm's row after the session's first real rule change
#: (and where the count is known); the patch-switch curve on the
#: ``left_patch`` rows (after the session's first patch switch by
#: construction).
RULE_CHANGE_APPLIES = "rule_change_curve_applies_cur"
PATCH_SWITCH_APPLIES = "patch_switch_curve_applies_left"
LOG_COUNT = sf.LOG_COUNT
#: The length products of the role levels: ``len`` on the rows of a role.
LEN_X_ROLE: dict[str, str] = {
    role: f"len_x_{role}" for role in ("current", "previous", "trunk")
}

#: The recency's range in trials.
RECENCY_TRIALS = (1.0, 200.0)


def session_rows(rows: pd.DataFrame) -> dict[SessionKey, pd.DataFrame]:
    """The rows split by session, ``(animal, session_date, epoch)`` -> rows,
    in sorted order."""
    return {
        tuple(str(v) for v in key): part.reset_index(drop=True)
        for key, part in rows.groupby(list(SESSION_COLUMNS), sort=True)
    }


class ContentCohort(NamedTuple):
    """The cohort rows and their counts (:func:`content_rows`).

    Attributes
    ----------
    rows : pd.DataFrame
        Nine rows per event, events contiguous, sorted by session, event and
        arm: the session columns, ``kind``, ``event_id``, ``well_visit_id``,
        ``visit_context``, ``candidate_arm``, ``role``, ``arm_fraction`` and
        every covariate (``content.models``' module docstring). A
        value or uncertainty missing on a leaf row is NaN (the unit step
        fills it); a missing count of the rule change is NaN, with its curve's
        ``by`` 0.
    counts : dict
        ``visit_context`` (events per label, kept or not); per kind
        ``events`` and ``rows``; ``value_missing`` and
        ``uncertainty_missing`` (leaf rows and events per kind);
        ``rule_change_missing_events`` (events per kind).
    reference_log_duration : float
        ``L0``: the median log event duration (s) over the events of both
        kinds.
    """

    rows: pd.DataFrame
    counts: dict
    reference_log_duration: float

    def kind_rows(self, kind: str) -> dict[SessionKey, pd.DataFrame]:
        """The rows of one kind, by session (:func:`session_rows`)."""
        if kind not in dt.KINDS:
            raise ValueError(f"kind must be one of {dt.KINDS}: {kind!r}")
        return session_rows(self.rows.loc[self.rows[KIND] == kind])


#: The key of the content cohort's counts of the events left out because the
#: rate design does not count their start (:func:`leave_out_not_at_risk`).
NOT_AT_RISK_LEFT_OUT = "events_not_at_risk_left_out"


#: The rate design's reasons (``visit_cohort.not_at_risk_starts``) whose events
#: are in no history: an event that carries an active analysis exclusion is
#: treated as an event the analyzed-time rule drops (not in the event table),
#: the previous event of nothing in both series (the rate series:
#: ``visit_cohort._as_excluded_time``). The events left out for every other
#: reason (no at-risk time before them, after the cap) are real events of
#: analyzed quality and stay the previous event of the later events of their
#: visit (``content.design.fitted_cohort``).
NOT_IN_HISTORY_REASONS = (IN_ANALYSIS_EXCLUSION,)


def leave_out_not_at_risk(
    sessions: Mapping[SessionKey, pd.DataFrame],
    starts: Mapping[SessionKey, pd.DataFrame],
    reasons: Callable[[str], bool] | None = None,
) -> tuple[dict[SessionKey, pd.DataFrame], dict[str, dict]]:
    """One kind's rows without the events whose start the rate design does
    not count, and their counts.

    The rate series counts no event that starts with no at-risk time before
    it (``visit_design.visit_timebins``; in the real cohort every one is on a
    stop's first sample). So that the rate and the content models analyze the
    same events, the content cohort leaves those events out, by the rate
    design's own list for the session and kind
    (``visit_cohort.not_at_risk_starts``): each listed start of an event of the
    default set (``in_default_set``) is matched to the content event that
    starts within the design's tolerance (``visit_design.TIME_TOLERANCE_S``)
    of it, and must match exactly one. An event listed for a reason of
    :data:`NOT_IN_HISTORY_REASONS` is left out before
    ``content.design.with_previous_events``, every other one after it: such an
    event is still a real earlier event, so it stays the previous event of
    the later events of its visit.

    Parameters
    ----------
    sessions : mapping of (animal, session_date, epoch) to pd.DataFrame
        One kind's rows, by session (with :data:`EVENT_START`).
    starts : mapping of (animal, session_date, epoch) to pd.DataFrame
        Each session's starts the rate design does not count, of the same
        kind (``event_start_s``, ``reason``, ``in_default_set``).
    reasons : callable, optional
        ``reason -> bool``: only the listed starts of the reasons it accepts
        leave; None, every listed start (``content.design.fitted_cohort``
        leaves out those of :data:`NOT_IN_HISTORY_REASONS` before the previous
        events are found and the others after).

    Returns
    -------
    rows : dict
        Each session's rows without those events.
    counts : dict
        ``"<animal>/<session_date>/<epoch>"`` -> ``events`` (left out) and
        ``by_reason`` (the design's reason -> events).

    Raises
    ------
    ValueError
        If a session has no list of starts, a start of the default set is
        listed more than once, a listed start matches no event of the rows or
        more than one, or two listed starts match the same event.
    """
    kept, counts = {}, {}
    for key, rows in sessions.items():
        if key not in starts:
            raise ValueError(f"session {'/'.join(key)}: no list of not-at-risk starts")
        listed = starts[key]
        listed = listed[listed["in_default_set"].astype(bool)]
        if reasons is not None:
            listed = listed[listed["reason"].map(reasons).astype(bool)]
        events = rows.groupby(UNIT, sort=False)[EVENT_START].first()
        near = (
            np.abs(
                listed["event_start_s"].to_numpy(dtype=float)[:, None]
                - events.to_numpy(dtype=float)[None, :]
            )
            <= TIME_TOLERANCE_S
        )
        n_matched = near.sum(axis=1)
        where = f"session {'/'.join(key)}"
        repeated = listed["event_start_s"].duplicated()
        if repeated.any():
            raise ValueError(
                f"{where}: a not-at-risk start is listed more than once "
                f"(at {listed.loc[repeated, 'event_start_s'].tolist()} s)"
            )
        if (n_matched == 0).any():
            raise ValueError(
                f"{where}: a not-at-risk start of the default set matches no event "
                f"(at {listed['event_start_s'].to_numpy()[n_matched == 0].tolist()} s)"
            )
        if (n_matched > 1).any():
            raise ValueError(
                f"{where}: a not-at-risk start matches more than one event "
                f"(at {listed['event_start_s'].to_numpy()[n_matched > 1].tolist()} s)"
            )
        left = events.index[near.argmax(axis=1)] if len(listed) else events.index[:0]
        if left.duplicated().any():
            raise ValueError(
                f"{where}: two not-at-risk starts match the same event "
                f"({left[left.duplicated()].tolist()})"
            )
        by_reason: dict[str, int] = {}
        for reason in listed["reason"]:
            by_reason[reason] = by_reason.get(reason, 0) + 1
        out = rows[UNIT].isin(left).to_numpy()
        kept[key] = rows.loc[~out].reset_index(drop=True)
        counts["/".join(key)] = {
            "events": int(rows.loc[out, UNIT].nunique()),
            "by_reason": by_reason,
        }
    return kept, counts


def _median_log_duration(table: pd.DataFrame) -> float:
    """The median over the events of ``table`` of their log duration (s)."""
    per_event = table.groupby(UNIT, sort=False)["event_duration_s"].first()
    return float(np.median(np.log(per_event.to_numpy(dtype=float))))


def reference_log_duration(
    event_arm_table: pd.DataFrame,
    *,
    contexts: str | Sequence[str] = STARTS_IN_WELL_VISIT,
) -> float:
    """``L0``: the median log event duration (s) over the analyzed events of
    both kinds of ``event_arm_table`` (``select_analyzed_events``: the label
    and the cap on the time since arrival), the centering of ``len``. The
    events after the cap are not in it; the events the rate design does not
    count for want of at-risk time (:func:`leave_out_not_at_risk`) are.

    One reference for every run (the lead's decision, 2026-12-08): it is taken
    over every session of the table, at the default cap and the default set of
    exclusions, never over a run's own sessions or settings, so that readings
    "at the reference length" are at one length in the main run, a
    sensitivity run and a run of some sessions. The content and the mPFC
    series both pass the table's rows of every epoch the register analyzes
    (``visit_tables.register_reference_log_duration``)."""
    return _median_log_duration(select_analyzed_events(event_arm_table, contexts))


def missing_counts(rows: pd.DataFrame, where: np.ndarray, column: str) -> dict:
    """The rows of ``where`` with ``column`` missing and their events."""
    missing = where & rows[column].isna().to_numpy()
    return {
        "rows": int(missing.sum()),
        "events": int(rows.loc[missing, UNIT].nunique()),
    }


def assign_roles(
    candidate_arm: np.ndarray, current_arm: np.ndarray, previous_arm: np.ndarray
) -> np.ndarray:
    """Each candidate row's role (``content.models``' module docstring).

    Parameters
    ----------
    candidate_arm, current_arm, previous_arm : np.ndarray, shape (n_rows,)
        The row's arm, the current well's arm and the previous trial's well's
        arm (NaN when there is none).

    Returns
    -------
    np.ndarray of str, shape (n_rows,)
        One of :data:`ROLES`.
    """
    arm = np.asarray(candidate_arm, dtype=float)
    current = np.asarray(current_arm, dtype=float)
    previous = np.asarray(previous_arm, dtype=float)
    role = np.full(arm.shape, REFERENCE_ROLE, dtype=object)
    role[(arm == previous) & (previous != current)] = "previous"
    role[arm == current] = "current"
    role[np.isin(arm, TRUNK_ARMS)] = "trunk"  # a trunk arm is no well's arm
    return role


def check_candidates(table: pd.DataFrame) -> None:
    """Nine rows per event, each arm of the track once; one current leaf arm;
    shares summing to one. A junction place bin is not an arm: a candidate
    arm outside the nine is refused."""
    arms = table[ARM].to_numpy(dtype=float)
    if not np.isin(arms, ALL_ARMS).all():
        bad = sorted(set(arms[~np.isin(arms, ALL_ARMS)].tolist()))
        raise ValueError(f"candidate arms outside the nine arms {ALL_ARMS}: {bad}")
    sizes = table.groupby(UNIT, sort=False)[ARM].agg(["size", "nunique"])
    if not (
        (sizes["size"] == len(ALL_ARMS)) & (sizes["nunique"] == len(ALL_ARMS))
    ).all():
        raise ValueError(
            "every event must have exactly one row for each of the nine arms"
        )
    current = table["occupancy_well_arm"].to_numpy(dtype=float)
    if not np.isin(current, LEAF_ARMS).all():
        raise ValueError(
            "the current arm must be the leaf arm of the visited well "
            f"(one of {LEAF_ARMS}) for every selected event"
        )
    total = table.groupby(UNIT, sort=False)[RESPONSE].sum()
    if not np.allclose(total.to_numpy(dtype=float), 1.0, atol=1e-6):
        raise ValueError("an event's shares over its nine arms must sum to one")


#: The columns about each candidate arm that the cohort reads from the
#: event-arm table: each must be known before the event
#: (``covariate_timing.assert_predictor_timing``, the default rule; checked in
#: :func:`content_rows`, as the rate series checks the columns of its terms).
CANDIDATE_ARM_COLUMNS: tuple[str, ...] = (
    "visit_recency_trials",
    "is_candidate_arm_never_visited",
    VALUE_ARM,
    UNCERT_ARM,
)

_TABLE_COLUMNS = (
    *SESSION_COLUMNS,
    UNIT,
    ARM,
    VISIT,
    "is_swr",
    "visit_context",
    "occupancy_well_arm",
    "prev_arm",
    EVENT_START,
    EVENT_END,
    EVENT_DURATION,
    ARRIVAL,
    LEAVING,
    RESPONSE,
    "visit_recency_trials",
    "is_candidate_arm_never_visited",
    VALUE_ARM,
    UNCERT_ARM,
)


def arm_reward_lags(
    visit: np.ndarray, arm: np.ndarray, port: np.ndarray, rewarded: np.ndarray
) -> np.ndarray:
    """Each row's outcomes of its arm's own earlier visits in the session.

    Parameters
    ----------
    visit : np.ndarray of int, shape (n_rows,)
        The row's event's visit (its ``experience_id``).
    arm : np.ndarray of int, shape (n_rows,)
        The row's arm.
    port : np.ndarray of int, shape (n_experiences,)
        Each port experience's well, in ``experience_id`` order.
    rewarded : np.ndarray of bool, shape (n_experiences,)

    Returns
    -------
    np.ndarray, shape (n_rows, len(ARM_REWARD_LAGS))
        Column ``k - 1``: the outcome of the k-th most recent visit to the
        row's arm's well before the row's visit (the visit itself is not
        counted), +1/2 a reward, -1/2 an omission, 0 where the session has no
        such visit and on a trunk arm.
    """
    visit = np.asarray(visit, dtype=np.int64)
    arm = np.asarray(arm, dtype=np.int64)
    out = np.zeros((visit.size, len(ARM_REWARD_LAGS)))
    coded = np.where(np.asarray(rewarded, dtype=bool), 0.5, -0.5)
    for well in WELL_ARMS:
        rows = np.flatnonzero(arm == well)  # well w's arm is arm w
        visits = np.flatnonzero(np.asarray(port) == well)
        earlier = np.searchsorted(visits, visit[rows], side="left")
        for k in range(1, len(ARM_REWARD_LAGS) + 1):
            at = earlier - k
            known = at >= 0
            out[rows[known], k - 1] = coded[visits[at[known]]]
    return out


def arm_visit_lags(visit: np.ndarray, arm: np.ndarray, port: np.ndarray) -> np.ndarray:
    """Whether each row's arm has its k-th most recent earlier visit in the
    session (:func:`arm_reward_lags`' visits: the row's visit itself is not
    counted).

    Parameters
    ----------
    visit : np.ndarray of int, shape (n_rows,)
    arm : np.ndarray of int, shape (n_rows,)
    port : np.ndarray of int, shape (n_experiences,)

    Returns
    -------
    np.ndarray, shape (n_rows, len(ARM_VISIT_LAGS))
        Column ``k - 1``: 1 when the visit ``k`` back to the row's arm's well
        exists, else 0 (and 0 on a trunk arm).
    """
    rewarded = np.zeros(np.asarray(port).size, dtype=bool)
    return (arm_reward_lags(visit, arm, port, rewarded) != 0).astype(float)


def left_patch_of(patch: np.ndarray) -> np.ndarray:
    """The patch each visit's animal left at its last patch switch.

    Parameters
    ----------
    patch : np.ndarray of int, shape (n_experiences,)
        The patch of each port experience, in order.

    Returns
    -------
    np.ndarray of float, shape (n_experiences,)
        The patch of the visit before the latest switch at or before each
        visit (a switch: the visit's patch differs from the one before); NaN
        before the session's first switch.
    """
    patch = np.asarray(patch, dtype=float)
    switch = np.r_[False, patch[1:] != patch[:-1]]
    index = np.where(switch, np.arange(patch.size), -1)
    last = np.maximum.accumulate(index) if patch.size else index
    out = np.full(patch.size, np.nan)
    has = last > 0
    out[has] = patch[last[has] - 1]
    return out


def _session_covariates(
    table: pd.DataFrame, port_experiences: pd.DataFrame
) -> pd.DataFrame:
    """One session's event-level and arm-level covariates from its port
    experiences (``content.models``' module docstring), on ``table``'s index.

    Raises
    ------
    ValueError
        If an event's visit is not a port experience, its well is not the
        visit's well, or its clocks disagree with the visit's poke times.
    """
    experiences = prepare_port_experiences(port_experiences)
    port = experiences["port"].to_numpy(dtype=np.int64)
    patch = experiences["patch"].to_numpy(dtype=np.int64)
    visit = table[VISIT].to_numpy(dtype=float, na_value=np.nan)
    if np.isnan(visit).any() or not np.isin(visit, np.arange(len(port))).all():
        raise ValueError("an event's well_visit_id is not a port experience")
    visit = visit.astype(np.int64)
    start = table["event_start_s"].to_numpy(dtype=float)
    outcome = sf.outcome_columns(
        pd.DataFrame({sf.UNIT: visit, "bin_start_s": start}, index=table.index),
        port_experiences,
    )
    current = table["occupancy_well_arm"].to_numpy(dtype=float)
    well_arm = np.asarray(WELL_ARMS, dtype=float)[outcome[sf.WELL].to_numpy()]
    if not np.array_equal(well_arm, current):
        raise ValueError(
            "an event's current arm is not the arm of its visit's well: the "
            "event-arm table and the port experiences disagree"
        )
    arrival = experiences["arrival_time"].to_numpy(dtype=float)[visit]
    departure = experiences["departure_time"].to_numpy(dtype=float)[visit]
    t_arr = table[ARRIVAL].to_numpy(dtype=float)
    t_leave = table[LEAVING].to_numpy(dtype=float)
    if (np.abs(start - t_arr - arrival) > TIME_TOLERANCE_S).any() or (
        np.abs(start + t_leave - departure) > TIME_TOLERANCE_S
    ).any():
        raise ValueError(
            "an event's clocks disagree with its visit's first poke-in or final "
            "poke-out"
        )
    arm = table[ARM].to_numpy(dtype=np.int64)
    out = pd.DataFrame(index=table.index)
    out[REWARD] = outcome[REWARD].to_numpy()
    out[VISIT_REWARDED] = outcome[VISIT_REWARDED].to_numpy()
    out[TRIAL] = outcome[TRIAL].to_numpy()
    lags = arm_reward_lags(
        visit, arm, port, experiences["is_reward"].to_numpy(dtype=bool)
    )
    for j, column in enumerate(ARM_REWARD_LAGS):
        out[column] = lags[:, j]
    visited = arm_visit_lags(visit, arm, port)
    for j, column in enumerate(ARM_VISIT_LAGS):
        out[column] = visited[:, j]
    left = left_patch_of(patch)[visit]
    patch_of_arm = np.full(max(ALL_ARMS) + 1, np.nan)
    for a in LEAF_ARMS:
        patch_of_arm[a] = WELL_PATCH_MAPPING.get(int(a), np.nan)
    arm_patch = patch_of_arm[arm]
    out[LEFT_PATCH] = (arm_patch == left).astype(float)
    return out


def content_rows(
    event_arm_table: pd.DataFrame,
    port_experiences: Mapping[SessionKey, pd.DataFrame],
    visits: pd.DataFrame,
    *,
    contexts: str | Sequence[str] = STARTS_IN_WELL_VISIT,
    reference_log_duration: float | None = None,
) -> ContentCohort:
    """The cohort rows of the content series (``content.models``'
    module docstring).

    Parameters
    ----------
    event_arm_table : pd.DataFrame
        Nine rows per event (the canonical event-arm table, or the rows of
        some sessions of it).
    port_experiences : mapping of (animal, session_date, epoch) to pd.DataFrame
        Each session's port experiences (the rate series reads the same).
    visits : pd.DataFrame
        The rate series' visit covariates of the sessions
        (``visit_covariates.visit_covariates`` of each session's bins,
        concatenated): one row per analyzed visit.
    contexts : str or sequence of str
        The ``visit_context`` labels kept (``select_visit_context_uncapped``).
    reference_log_duration : float, optional
        ``L0``, when the rows given are part of a larger cohort (one animal's
        of a run): :func:`reference_log_duration` of the whole cohort's
        table. Default: that of ``event_arm_table``'s analyzed events.

    Returns
    -------
    ContentCohort

    Raises
    ------
    ValueError
        If a candidate-arm column fails the timing check
        (:data:`CANDIDATE_ARM_COLUMNS`); a column is missing; the nine rows of an event are not as
        ``check_candidates`` asks; an event's visit has no port
        experience or no row in ``visits``; its well, or its clocks, disagree
        with the port experiences; a session has no port experiences.
    """
    assert_predictor_timing(CANDIDATE_ARM_COLUMNS)
    require_columns(event_arm_table, list(_TABLE_COLUMNS), "the event-arm table")
    visit_counts = count_visit_context(event_arm_table, contexts, unit_col=UNIT)
    table = select_visit_context_uncapped(event_arm_table, contexts)
    check_candidates(table)
    table = table.assign(
        **{c: table[c].astype(str) for c in SESSION_COLUMNS}
    ).sort_values([*SESSION_COLUMNS, UNIT, ARM], kind="stable")
    table = table.reset_index(drop=True)
    role = assign_roles(
        table[ARM].to_numpy(),
        table["occupancy_well_arm"].to_numpy(),
        table["prev_arm"].to_numpy(),
    )
    rows = pd.DataFrame(
        {
            **{c: table[c].to_numpy() for c in SESSION_COLUMNS},
            KIND: np.where(table["is_swr"].astype(bool), dt.KINDS[0], dt.KINDS[1]),
            UNIT: table[UNIT].to_numpy(),
            VISIT: table[VISIT].to_numpy(dtype=float, na_value=np.nan),
            "visit_context": table["visit_context"].to_numpy(),
            ARM: table[ARM].astype(int).to_numpy(),
            ROLE: role,
            RESPONSE: table[RESPONSE].to_numpy(dtype=float),
            ARRIVAL: table[ARRIVAL].to_numpy(dtype=float),
            LEAVING: table[LEAVING].to_numpy(dtype=float),
            EVENT_START: table[EVENT_START].to_numpy(dtype=float),
            EVENT_END: table[EVENT_END].to_numpy(dtype=float),
            EVENT_DURATION: table[EVENT_DURATION].to_numpy(dtype=float),
        }
    )
    parts = []
    for key, part in table.groupby(list(SESSION_COLUMNS), sort=False):
        key = tuple(str(v) for v in key)
        if key not in port_experiences:
            raise ValueError(f"session {'/'.join(key)}: no port experiences given")
        parts.append(_session_covariates(part, port_experiences[key]))
    rows = pd.concat([rows, pd.concat(parts).sort_index()], axis=1)

    # The rate series' visit table, joined on the event's visit.
    joined = attach_visit_covariates(
        rows[[*SESSION_COLUMNS, VISIT]].astype({VISIT: np.int64}), visits
    )
    for column in (SINCE_RULE_CHANGE, AFTER_RULE_CHANGE, SINCE_PATCH_SWITCH):
        rows[column] = joined[column].to_numpy(dtype=float)
    rows[AFTER_PATCH_SWITCH] = joined[AFTER_PATCH_SWITCH].to_numpy(dtype=float)

    is_role = {r: (rows[ROLE] == r).to_numpy() for r in ROLES}
    leaf = rows[ARM].isin(LEAF_ARMS).to_numpy()
    rows[CUR] = is_role["current"].astype(float)
    rows[OTH] = is_role[REFERENCE_ROLE].astype(float)
    rows[LEAF] = leaf.astype(float)
    rows[REW_X_CUR] = rows[REWARD] * rows[CUR]
    for column in BELIEF_COLUMNS:
        rows[column] = np.where(leaf, table[column].to_numpy(dtype=float), 0.0)
    recency = np.clip(
        table["visit_recency_trials"].to_numpy(dtype=float), *RECENCY_TRIALS
    )
    rows[SINCE_VISIT] = np.where(is_role[REFERENCE_ROLE], np.log(recency), 0.0)
    never = table["is_candidate_arm_never_visited"].to_numpy(dtype=float)
    rows[NEVER_X_OTH] = np.where(is_role[REFERENCE_ROLE], never, 0.0)
    rows[OTH_VISITED] = rows[OTH] * (1.0 - rows[NEVER_X_OTH])
    visited = rows[OTH_VISITED].to_numpy() == 1
    rows[EVIDENCE_ARM] = 0.0
    rows.loc[visited, EVIDENCE_ARM] = np.log1p(
        evidence_count(
            rows.loc[visited, VALUE_ARM].to_numpy(dtype=float),
            rows.loc[visited, UNCERT_ARM].to_numpy(dtype=float),
        )
    )
    for column in ARM_VISIT_LAGS:
        rows[column] = np.where(is_role[REFERENCE_ROLE], rows[column], 0.0)

    known = rows[SINCE_RULE_CHANGE].notna().to_numpy()
    rows[RULE_CHANGE_APPLIES] = (
        known & (rows[AFTER_RULE_CHANGE].to_numpy() == 1) & is_role["current"]
    ).astype(float)
    rows[PATCH_SWITCH_APPLIES] = (
        (rows[LEFT_PATCH].to_numpy() == 1) & (rows[AFTER_PATCH_SWITCH].to_numpy() == 1)
    ).astype(float)
    for count in (SINCE_RULE_CHANGE, SINCE_PATCH_SWITCH):
        rows[LOG_COUNT[count]] = np.log1p(rows[count].fillna(0.0).to_numpy())

    log_duration = np.log(table["event_duration_s"].to_numpy(dtype=float))
    reference = (
        _median_log_duration(select_analyzed_events(table, contexts))
        if reference_log_duration is None
        else float(reference_log_duration)
    )
    rows[LEN] = log_duration - reference
    for role_name, column in LEN_X_ROLE.items():
        rows[column] = rows[LEN] * is_role[role_name]

    counts = {
        "visit_context": {
            label: {"n": int(entry.n), "kept": bool(entry.kept)}
            for label, entry in visit_counts.iterrows()
        },
    }
    for kind in dt.KINDS:
        of_kind = (rows[KIND] == kind).to_numpy()
        events = rows.loc[of_kind, UNIT]
        counts[kind] = {
            "events": int(events.nunique()),
            "rows": int(of_kind.sum()),
            "value_missing": missing_counts(rows, of_kind & leaf, VALUE_ARM),
            "uncertainty_missing": missing_counts(rows, of_kind & leaf, UNCERT_ARM),
            "rule_change_missing_events": int(
                rows.loc[of_kind & ~known, UNIT].nunique()
            ),
        }
    return ContentCohort(rows, counts, reference)
