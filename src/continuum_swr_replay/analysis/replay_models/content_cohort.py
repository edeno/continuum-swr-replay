"""The content series' cohort step: the rows of the non-local events, one per
event and track arm, with the arms' roles and covariates, from the event-arm
table, the port experiences and the rate series' visit table.

:func:`content_rows`: ``select_visit_context_uncapped`` (the events that start inside
a well visit) -> the nine rows of each event checked (:func:`check_candidates`)
-> each row's role (:func:`assign_roles`, read by the mPFC series and the plain
shares) and place (:func:`assign_places`, read by the content models) -> the
event-level covariates of the event's visit and the arm-level covariates
(:func:`arm_reward_lags`, :func:`arm_visit_lags`, :func:`left_patch_of`,
:func:`next_patch_of`) -> ``len`` against ``L0``, as a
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
    TRACK_SEGMENT_TO_PATCH,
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
    BEFORE_PATCH_SWITCH,
    SINCE_PATCH_SWITCH,
    SINCE_RULE_CHANGE,
    UNTIL_PATCH_SWITCH,
    attach_visit_covariates,
    evidence_count,
)
from .visit_design import TIME_TOLERANCE_S

__all__ = [
    "ARM",
    "ARM_REWARD_LAGS",
    "ARM_VISIT_LAGS",
    "ARRIVAL",
    "BEFORE_SWITCH_APPLIES",
    "BELIEF_COLUMNS",
    "CANDIDATE_ARM_COLUMNS",
    "CUR",
    "CURRENT_WELL_COLUMNS",
    "EFFECT_PLACES",
    "EVENT_DURATION",
    "EVENT_END",
    "EVENT_START",
    "EVIDENCE_ARM",
    "FAR_VISITED",
    "FAR_WELL",
    "FIRST_VISIT",
    "KIND",
    "LEAF",
    "LEAVING",
    "LEFT_PATCH",
    "LEN",
    "LOG_COUNT",
    "NEVER_VISITED",
    "NEVER_X_OTH",
    "NEXT_PATCH",
    "NOT_AT_RISK_LEFT_OUT",
    "NOT_IN_HISTORY_REASONS",
    "OTH",
    "PATCH_SWITCH_APPLIES",
    "PLACE",
    "PLACES",
    "PLACE_COLUMNS",
    "RECENCY_TRIALS",
    "REFERENCE_PLACE",
    "REFERENCE_ROLE",
    "RESPONSE",
    "REWARD",
    "REW_X_CUR",
    "REW_X_PLACE",
    "ROLE",
    "ROLES",
    "RULE_CHANGE_APPLIES",
    "SINCE_VISIT",
    "SWITCH_PLACES",
    "TRIAL",
    "UNCERT_ARM",
    "UNCODED_PLACES",
    "UNIT",
    "VALUE_ARM",
    "VALUE_CURRENT",
    "VISIT",
    "VISIT_REWARDED",
    "WELL_VISITED",
    "ContentCohort",
    "arm_reward_lags",
    "arm_visit_lags",
    "assign_places",
    "assign_roles",
    "check_candidates",
    "content_rows",
    "first_visit",
    "leave_out_not_at_risk",
    "left_patch_of",
    "next_patch_of",
    "reference_log_duration",
    "session_rows",
    "trials_since_previous_visit",
]

UNIT = "event_id"
KIND = "kind"
#: The event's start (s, the session's clock).
EVENT_START = "event_start_s"


RESPONSE = "arm_fraction"
ARM = "candidate_arm"
ROLE = "role"
#: The arm roles, the reference first: the mPFC series (``mpfc.rows``) and the
#: plain shares (``content.plain_shares``) read them; no content model does
#: (the lead, 2026-12-11: the places replace them).
ROLES: tuple[str, ...] = ("other_leaf", "current", "previous", "trunk")
REFERENCE_ROLE = "other_leaf"
#: Each arm's place relative to the animal (:func:`assign_places`, the lead's
#: decision of 2026-12-11), the reference first: the current well's arm; the
#: other well of the current patch (``near_well``); the current patch's trunk
#: (``near_trunk``); the trunks of the other patches (``far_trunk``); the
#: wells of the other patches (``far_well``, the reference: the previous well
#: is among them on the first visit after a patch switch).
PLACE = "place"
PLACES: tuple[str, ...] = (
    "far_well",
    "current",
    "near_well",
    "near_trunk",
    "far_trunk",
)
REFERENCE_PLACE = "far_well"
#: The place with no coded level: on a trunk of another patch the level is the
#: arm effect itself (``arm:session``), as the trunk role's was.
UNCODED_PLACES: tuple[str, ...] = ("far_trunk",)
#: The places an event-level term acts on (each against the far wells).
EFFECT_PLACES: tuple[str, ...] = ("current", "near_well", "near_trunk", "far_trunk")
VISIT = sf.UNIT

#: The event-level covariates of the rate series (their columns there).
REWARD = sf.REWARD
VISIT_REWARDED = sf.VISIT_REWARDED
ARRIVAL = sf.ARRIVAL
LEAVING = sf.LEAVING
TRIAL = sf.TRIAL

#: The arm indicators: 1 on the current arm's row, on the other-leaf rows (the
#: role ``other_leaf``), on the six arms that end in a well.
CUR = "cur"
OTH = "oth"
LEAF = "leaf"
#: 1 on the rows of each place: ``by`` of the terms by place.
FAR_WELL = "far_well_arm"
PLACE_COLUMNS: dict[str, str] = {
    "current": CUR,
    "near_well": "near_well_arm",
    "near_trunk": "near_trunk_arm",
    "far_trunk": "far_trunk_arm",
    "far_well": FAR_WELL,
}
#: ``rew`` on the rows of each place of :data:`EFFECT_PLACES` (0 elsewhere):
#: the columns of ``rew:<place>``.
REW_X_PLACE: dict[str, str] = {
    p: ("rew_x_cur" if p == "current" else f"rew_x_{p}") for p in EFFECT_PLACES
}
REW_X_CUR = REW_X_PLACE["current"]
#: 1 on the leaf arms of the patch the animal left at its last patch switch.
LEFT_PATCH = "left_patch"
#: 1 on the leaf arms of the patch the animal moves to at its next patch
#: switch (:func:`next_patch_of`; 0 on every row of a visit after the
#: session's last switch).
NEXT_PATCH = "next_patch"
#: The rows each patch-switch term acts on: each place of
#: :data:`EFFECT_PLACES` and the leaf arms of the patch just left.
SWITCH_PLACES: tuple[str, ...] = (*EFFECT_PLACES, LEFT_PATCH)
#: The outcomes of the arm's own earlier visits, lag 1 the most recent, on the
#: far-well rows only (0 elsewhere; the lead, 2026-12-11).
ARM_REWARD_LAGS: tuple[str, ...] = tuple(f"arm_reward_lag_{k}_x_far" for k in sf.LAGS)
#: Whether the k-th most recent earlier visit to this arm's well exists (1)
#: or not (0), on the far-well rows only (0 elsewhere), lag 1 the most
#: recent: the familiarity curve's columns.
ARM_VISIT_LAGS: tuple[str, ...] = tuple(f"arm_visited_lag_{k}_x_far" for k in sf.LAGS)
#: The belief about the arm's well before the outcome (leaf rows).
VALUE_ARM = "reward_belief_mean_candidate_arm_preoutcome"
UNCERT_ARM = "reward_belief_variance_candidate_arm_preoutcome"
#: The current well's belief mean before the outcome (the event's current
#: row's :data:`VALUE_ARM`), on every row of the event: the value in the
#: surprise terms (``content.models``).
VALUE_CURRENT = "value_current_well"
#: The two belief columns of a candidate arm, on the leaf rows (0 on the trunk
#: rows): the columns of the content series' belief slopes
#: (``content.models.BELIEF_SLOPES``, in this order).
BELIEF_COLUMNS: tuple[str, ...] = (VALUE_ARM, UNCERT_ARM)
#: The log evidence count of the belief about the arm's well, ``log(n + 1)``
#: with ``n`` from its mean and variance (``visit_covariates.evidence_count``),
#: on the visited far-well rows (:data:`FAR_VISITED`; NaN there where the
#: value or the variance is missing, 0 on every other row), made by
#: :func:`content_rows`.
EVIDENCE_ARM = "log1p_evidence_count_candidate_arm"
#: The trials since the arm's well was last visited, on ``log``, clipped, on
#: every leaf row (0 on the trunk rows); the current arm's is counted from the
#: visit to the current well before the present one
#: (:func:`trials_since_previous_visit`). An arm never visited so far carries
#: the log of the censored count (the port experiences so far plus one), a
#: stand-in the recency curve does not read (its ``by``, :data:`WELL_VISITED`,
#: is 0 there).
SINCE_VISIT = "log_trials_since_last_visit"
#: Never visited so far in the session, on the other-leaf rows (a stored
#: column that nothing reads: no model term, and the plain shares read
#: :data:`FAR_VISITED`).
NEVER_X_OTH = "never_visited_x_oth"
#: 1 on the leaf rows of an arm whose well was visited before the present visit
#: in the session, whatever its place: the rows the recency curve acts on (the
#: lead, 2026-12-27; on the far wells only before).
WELL_VISITED = "well_visited"
#: 1 on the rows of the place where the well was not visited before the present
#: visit in the session: the current well and the near well (a far well never
#: visited has the familiarity curve's level).
NEVER_VISITED: dict[str, str] = {
    p: f"never_visited_x_{p}" for p in ("current", "near_well")
}
#: 1 on the far-well rows of an arm visited before in the session.
FAR_VISITED = "far_well_visited"
#: Each well but the last, effect coded on the current arm's row: 1 where the
#: current well is that well, -1 where it is the last well, 0 elsewhere (and
#: on every other row): the columns of ``current:well``, whose six levels sum
#: to zero.
CURRENT_WELL_COLUMNS: dict[int, str] = {w: f"current_well_{w}" for w in WELL_ARMS[:-1]}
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
#: The by of each count curve: 1 where it applies. The rule-change curves
#: apply on the rows of each place after the session's first real rule change
#: (and where the count is known); the patch-switch curves on the rows of
#: each place and on the ``left_patch`` rows, after the session's first patch
#: switch; the curve over the visits until the next switch on the
#: ``next_patch`` rows, before the session's last switch.
RULE_CHANGE_APPLIES: dict[str, str] = {
    p: f"rule_change_curve_applies_{p}" for p in EFFECT_PLACES
}
PATCH_SWITCH_APPLIES: dict[str, str] = {
    p: f"patch_switch_curve_applies_{p}" for p in SWITCH_PLACES
}
BEFORE_SWITCH_APPLIES = "before_switch_curve_applies_next"
#: 1 on the rows of each place (and of the patch just left) of an event in the
#: first visit after a patch switch (:func:`first_visit`), else 0.
FIRST_VISIT: dict[str, str] = {p: f"first_visit_x_{p}" for p in SWITCH_PLACES}
LOG_COUNT = sf.LOG_COUNT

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
    analyzed = select_analyzed_events(event_arm_table, contexts)
    per_event = analyzed.groupby(UNIT, sort=False)["event_duration_s"].first()
    return float(np.median(np.log(per_event.to_numpy(dtype=float))))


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


#: The patch of each arm (a leaf arm: its well's; a trunk: the patch it joins).
_ARM_PATCH = np.array([TRACK_SEGMENT_TO_PATCH[a] for a in ALL_ARMS], dtype=float)


def assign_places(candidate_arm: np.ndarray, current_arm: np.ndarray) -> np.ndarray:
    """Each candidate row's place relative to the animal (:data:`PLACES`).

    Parameters
    ----------
    candidate_arm, current_arm : np.ndarray, shape (n_rows,)
        The row's arm and the current well's arm (a leaf arm).

    Returns
    -------
    np.ndarray of str, shape (n_rows,)
        ``current`` (the current well's arm), ``near_well`` (the other well
        of the current patch), ``near_trunk`` (the current patch's trunk),
        ``far_trunk`` (another patch's trunk) or ``far_well`` (a well of
        another patch).
    """
    arm = np.asarray(candidate_arm, dtype=np.int64)
    current = np.asarray(current_arm, dtype=np.int64)
    same = _ARM_PATCH[arm] == _ARM_PATCH[current]
    trunk = np.isin(arm, TRUNK_ARMS)
    place = np.full(arm.shape, REFERENCE_PLACE, dtype=object)
    place[~trunk & same] = "near_well"
    place[trunk & same] = "near_trunk"
    place[trunk & ~same] = "far_trunk"
    place[arm == current] = "current"
    return place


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


def trials_since_previous_visit(
    visit: np.ndarray, port: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The trials since the visited well's visit before the present one.

    Counted as the event-arm table's ``visit_recency_trials`` counts the other
    arms' (the port experiences from that visit to the present one, plus one:
    2 for the well visited just before the present visit).

    Parameters
    ----------
    visit : np.ndarray of int, shape (n_rows,)
        The row's event's visit (its ``experience_id``).
    port : np.ndarray of int, shape (n_experiences,)
        Each port experience's well, in ``experience_id`` order.

    Returns
    -------
    trials : np.ndarray of float, shape (n_rows,)
        With no earlier visit to the well, the censored count: the port
        experiences so far plus one.
    never : np.ndarray of bool, shape (n_rows,)
        Whether the well has no earlier visit in the session.
    """
    port = pd.Series(np.asarray(port))
    index = pd.Series(np.arange(port.size, dtype=float))
    previous = index.groupby(port).shift(1).to_numpy()
    never = np.isnan(previous)
    trials = index.to_numpy() - np.where(never, -1.0, previous) + 1.0
    visit = np.asarray(visit, dtype=np.int64)
    return trials[visit], never[visit]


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


def next_patch_of(patch: np.ndarray) -> np.ndarray:
    """The patch each visit's animal moves to at its next patch switch.

    Parameters
    ----------
    patch : np.ndarray of int, shape (n_experiences,)
        The patch of each port experience, in order.

    Returns
    -------
    np.ndarray of float, shape (n_experiences,)
        The patch of the first visit after the visit's present stay in its
        patch ends (the first later visit whose patch differs from the one
        before it); NaN after the session's last switch. The mirror of
        :func:`left_patch_of`.
    """
    patch = np.asarray(patch, dtype=float)
    n = patch.size
    switch = np.r_[False, patch[1:] != patch[:-1]]
    index = np.where(switch, np.arange(n), n)
    # the first switch strictly after each visit
    after = np.r_[np.minimum.accumulate(index[::-1])[::-1][1:], n] if n else index
    out = np.full(n, np.nan)
    has = after < n
    out[has] = patch[after[has]]
    return out


#: The current well's recency and whether it was never visited before, on
#: every row of the event: working columns of :func:`content_rows`, not kept.
_CURRENT_TRIALS = "_current_well_trials"
_CURRENT_NEVER = "_current_well_never"


def first_visit(rows: pd.DataFrame) -> np.ndarray:
    """1.0 on the rows of an event in the first visit after a patch switch
    (the session's first visit, which no switch is before, is not one), else
    0.0, shape ``(n_rows,)``: the rate series' ``rate.models.first_visit``
    on the rows' visit columns."""
    return (
        rows[SINCE_PATCH_SWITCH].notna().to_numpy()
        & (rows[AFTER_PATCH_SWITCH].to_numpy(dtype=float) == 1)
        & (rows[SINCE_PATCH_SWITCH].to_numpy(dtype=float) == 0)
    ).astype(float)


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
    patch_of_arm = np.full(max(ALL_ARMS) + 1, np.nan)
    for a in LEAF_ARMS:
        patch_of_arm[a] = WELL_PATCH_MAPPING.get(int(a), np.nan)
    arm_patch = patch_of_arm[arm]
    out[LEFT_PATCH] = (arm_patch == left_patch_of(patch)[visit]).astype(float)
    out[NEXT_PATCH] = (arm_patch == next_patch_of(patch)[visit]).astype(float)
    out[_CURRENT_TRIALS], out[_CURRENT_NEVER] = trials_since_previous_visit(visit, port)
    return out


def content_rows(
    event_arm_table: pd.DataFrame,
    port_experiences: Mapping[SessionKey, pd.DataFrame],
    visits: pd.DataFrame,
    *,
    reference_log_duration: float,
    contexts: str | Sequence[str] = STARTS_IN_WELL_VISIT,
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
        The sessions' visit covariates
        (``visit_cohort.session_visit_covariates``, concatenated): one row per
        visit with a bin outside excluded time, also a visit an analysis
        exclusion covers (its events are joined here and leave afterward,
        :func:`leave_out_not_at_risk`).
    reference_log_duration : float
        ``L0`` (:func:`reference_log_duration`), of the whole cohort's table
        when the rows given are part of it (one animal's of a run).
    contexts : str or sequence of str
        The ``visit_context`` labels kept (``select_visit_context_uncapped``).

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
    for column in (
        SINCE_RULE_CHANGE,
        AFTER_RULE_CHANGE,
        SINCE_PATCH_SWITCH,
        AFTER_PATCH_SWITCH,
        UNTIL_PATCH_SWITCH,
        BEFORE_PATCH_SWITCH,
    ):
        rows[column] = joined[column].to_numpy(dtype=float)

    is_role = {r: (rows[ROLE] == r).to_numpy() for r in ROLES}
    place = assign_places(
        table[ARM].to_numpy(), table["occupancy_well_arm"].to_numpy(dtype=float)
    )
    rows[PLACE] = place
    is_place = {p: place == p for p in PLACES}
    leaf = rows[ARM].isin(LEAF_ARMS).to_numpy()
    rows[OTH] = is_role[REFERENCE_ROLE].astype(float)
    rows[LEAF] = leaf.astype(float)
    for p, column in PLACE_COLUMNS.items():
        rows[column] = is_place[p].astype(float)
    for p, column in REW_X_PLACE.items():
        rows[column] = rows[REWARD] * rows[PLACE_COLUMNS[p]]
    for column in BELIEF_COLUMNS:
        rows[column] = np.where(leaf, table[column].to_numpy(dtype=float), 0.0)
    # nine contiguous rows per event (sorted by session, event and arm), one
    # of them the current arm's
    n_arms = len(ALL_ARMS)
    on_current = is_place["current"].reshape(-1, n_arms)
    value = rows[VALUE_ARM].to_numpy(dtype=float).reshape(-1, n_arms)
    rows[VALUE_CURRENT] = np.repeat(
        np.where(on_current, value, 0.0).sum(axis=1), n_arms
    )
    arm = rows[ARM].to_numpy()
    for w, column in CURRENT_WELL_COLUMNS.items():
        rows[column] = is_place["current"] * (
            (arm == w).astype(float) - (arm == WELL_ARMS[-1]).astype(float)
        )
    # the table counts the current arm from the present visit: its recency is
    # from the visit to that well before it
    recency = np.where(
        is_place["current"],
        rows.pop(_CURRENT_TRIALS).to_numpy(dtype=float),
        table["visit_recency_trials"].to_numpy(dtype=float),
    )
    never = np.where(
        is_place["current"],
        rows.pop(_CURRENT_NEVER).to_numpy(dtype=float),
        table["is_candidate_arm_never_visited"].to_numpy(dtype=float),
    )
    rows[SINCE_VISIT] = np.where(leaf, np.log(np.clip(recency, *RECENCY_TRIALS)), 0.0)
    rows[WELL_VISITED] = (leaf & (never != 1)).astype(float)
    for p, column in NEVER_VISITED.items():
        rows[column] = (is_place[p] & (never == 1)).astype(float)
    rows[NEVER_X_OTH] = np.where(is_role[REFERENCE_ROLE], never, 0.0)
    far = is_place[REFERENCE_PLACE]
    rows[FAR_VISITED] = (far & (never != 1)).astype(float)
    visited = rows[FAR_VISITED].to_numpy() == 1
    rows[EVIDENCE_ARM] = 0.0
    rows.loc[visited, EVIDENCE_ARM] = np.log1p(
        evidence_count(
            rows.loc[visited, VALUE_ARM].to_numpy(dtype=float),
            rows.loc[visited, UNCERT_ARM].to_numpy(dtype=float),
        )
    )
    for column in (*ARM_VISIT_LAGS, *ARM_REWARD_LAGS):
        rows[column] = np.where(far, rows[column], 0.0)

    known = rows[SINCE_RULE_CHANGE].notna().to_numpy()
    after_rule = known & (rows[AFTER_RULE_CHANGE].to_numpy() == 1)
    for p, column in RULE_CHANGE_APPLIES.items():
        rows[column] = (after_rule & is_place[p]).astype(float)
    after_switch = rows[SINCE_PATCH_SWITCH].notna().to_numpy() & (
        rows[AFTER_PATCH_SWITCH].to_numpy() == 1
    )
    first = first_visit(rows) == 1
    for p in SWITCH_PLACES:
        on = rows[LEFT_PATCH].to_numpy() == 1 if p == LEFT_PATCH else is_place[p]
        rows[PATCH_SWITCH_APPLIES[p]] = (after_switch & on).astype(float)
        rows[FIRST_VISIT[p]] = (first & on).astype(float)
    rows[BEFORE_SWITCH_APPLIES] = (
        rows[UNTIL_PATCH_SWITCH].notna().to_numpy()
        & (rows[BEFORE_PATCH_SWITCH].to_numpy() == 1)
        & (rows[NEXT_PATCH].to_numpy() == 1)
    ).astype(float)
    for count in (SINCE_RULE_CHANGE, SINCE_PATCH_SWITCH, UNTIL_PATCH_SWITCH):
        rows[LOG_COUNT[count]] = np.log1p(rows[count].fillna(0.0).to_numpy())

    log_duration = np.log(table["event_duration_s"].to_numpy(dtype=float))
    reference = float(reference_log_duration)
    rows[LEN] = log_duration - reference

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
