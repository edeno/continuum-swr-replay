"""The content series' cohort, the part the other series read: one kind's
rows by session, the events the rate design does not count left out, and the
cohort's reference log duration.

The content series builds its cohort rows (``content.content_series.content_rows``:
one row per event and track arm, with the arms' roles and covariates) as a
:class:`ContentCohort`; :meth:`ContentCohort.kind_rows` splits one kind's rows
by session (:func:`session_rows`). :func:`leave_out_not_at_risk` leaves out the
events whose start the rate design does not count
(``visit_cohort.not_at_risk_starts``), so that the rate and the content models
analyze the same events, and :func:`reference_log_duration` is ``L0``, the
median log event duration over the cohort's events of both kinds. The content
series (``content.content_series``) and the mPFC series (an mPFC day's events
are the content cohort's) read these, and neither imports the other for them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.constants import STARTS_IN_WELL_VISIT
from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    select_visit_context,
)
from continuum_swr_replay.analysis.regression.sessions import SessionKey
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

from . import declared_tests as dt
from .visit_design import TIME_TOLERANCE_S

__all__ = [
    "EVENT_START",
    "KIND",
    "NOT_AT_RISK_LEFT_OUT",
    "UNIT",
    "ContentCohort",
    "leave_out_not_at_risk",
    "reference_log_duration",
    "session_rows",
]

UNIT = "event_id"
KIND = "kind"
#: The event's start (s, the session's clock).
EVENT_START = "event_start_s"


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
        every covariate (``content.content_series``' module docstring). A
        value or uncertainty missing on a leaf row is NaN (the unit step fills it); a missing count of the
        rule change is NaN, with its curve's ``by`` 0.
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


def leave_out_not_at_risk(
    sessions: Mapping[SessionKey, pd.DataFrame],
    starts: Mapping[SessionKey, pd.DataFrame],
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
    of it, and must match exactly one. Call it
    after :func:`with_previous_events`: a left-out event is still a real
    earlier event, so it stays the previous event of the later events of its
    visit.

    Parameters
    ----------
    sessions : mapping of (animal, session_date, epoch) to pd.DataFrame
        One kind's rows, by session (with :data:`EVENT_START`).
    starts : mapping of (animal, session_date, epoch) to pd.DataFrame
        Each session's starts the rate design does not count, of the same
        kind (``event_start_s``, ``reason``, ``in_default_set``).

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
    """``L0``: the median log event duration (s) over the events of both
    kinds that :func:`content_rows` selects from ``event_arm_table``. The
    cohort stage reads it before it leaves out the events the rate design
    does not count (:func:`leave_out_not_at_risk`), so those events are in
    it."""
    return _median_log_duration(select_visit_context(event_arm_table, contexts))
