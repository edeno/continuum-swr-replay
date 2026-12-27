"""The content series' rows and design: what turns the cohort rows into one
unit's rows and columns and its design (the models are ``models``, the fit
``fit``).

- the rows the series fits (:func:`fitted_cohort`): the cohort rows
  (``content_cohort.content_rows``) with the previous event's columns
  (:func:`previous_event_shares`, :func:`with_previous_events`), without the
  events the rate design does not count;
- the unit step (:func:`unit_rows`, :func:`event_columns`): one unit's rows
  ready for its design (``models``' module docstring, "The unit step");
- the design on a unit's rows (:func:`build_content_design`), each session's
  reference arm (:func:`reference_arms`) and the refusal of a column that is
  the same on every row of each event (:func:`refuse_event_level_columns`);
- the counts along each curve's axis in one unit (:func:`axis_counts`), which
  the fit records with each unit.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from continuum_swr_replay.analysis.regression.design import (
    Design,
    DesignCache,
    build_design,
)
from continuum_swr_replay.analysis.regression.sessions import (
    SessionKey,
    UnitNotFitted,
)
from continuum_swr_replay.analysis.regression.support import require_tested_penalized
from continuum_swr_replay.analysis.regression.terms import (
    Category,
    Slope,
)
from continuum_swr_replay.columns import require_columns
from continuum_swr_replay.data_loaders.constants import (
    ALL_ARMS,
    TRACK_SEGMENT_TO_PATCH,
)

from .. import declared_tests as dt
from .. import series_form as sf
from ..content_cohort import (
    ARM,
    ARM_REWARD_LAGS,
    ARM_VISIT_LAGS,
    ARRIVAL,
    CUR,
    EVENT_END,
    EVENT_START,
    FAR_WELL,
    KIND,
    LEAF,
    LEAVING,
    NEVER_VISITED,
    NOT_IN_HISTORY_REASONS,
    PLACE,
    PLACE_COLUMNS,
    REFERENCE_PLACE,
    RESPONSE,
    REW_X_PLACE,
    SINCE_VISIT,
    TRIAL,
    UNIT,
    VALUE_ARM,
    VALUE_CURRENT,
    VISIT,
    WELL_VISITED,
    ContentCohort,
    content_rows,
    leave_out_not_at_risk,
    missing_counts,
)
from .models import (
    BASELINE,
    CENTERED_LEVELS,
    CLOCK_CURVES,
    COUNT_CURVES,
    DRIFT_CURVES,
    FAMILIARITY_KEY,
    HISTORY_KEY,
    LOG_ARRIVAL,
    LOG_LEAVING,
    PER_DAY,
    PREV_HAS,
    PREV_OTHER,
    PREV_OTHER_LAG,
    PREV_SELF,
    PREV_SELF_LAG,
    READ_SLOPES,
    RECENCY_KEY,
    RELATIVE_VALUE,
    RELATIVE_VALUE_KEYS,
    REWARD_EFFECT_KEYS,
    SURPRISE,
    SURPRISE_KEYS,
    VALUE_SMOOTH_KEY,
    VALUE_WITHIN_EVENT,
    WITHIN_EVENT_SLOPES,
    ContentModel,
    model_spec,
    model_terms,
    previous_event_columns,
)

__all__ = [
    "AXIS_COUNTS",
    "RECENCY_DRAWN_END",
    "RECENCY_GRID",
    "VISITS_SINCE_OFFSET",
    "visits_since_last_visit",
    "recency_grid_cells",
    "axis_counts",
    "REWARD_AXIS",
    "CENTERS",
    "RECENCY_MIX",
    "RELATIVE_VALUE_CENTER",
    "SURPRISE_CENTER",
    "LEVEL_CENTERS",
    "VALUE_AXIS",
    "centered_families",
    "unit_centers",
    "axis_name",
    "FittedCohort",
    "fitted_cohort",
    "build_content_design",
    "reference_arms",
    "refuse_event_level_columns",
    "previous_event_shares",
    "event_columns",
    "has_relative_value",
    "has_surprise",
    "recency_mix",
    "relative_value",
    "unit_rows",
    "with_previous_events",
    "value_within_event",
    "within_event_deviation",
]

# --- The rows ------------------------------------------------------------------


def previous_event_shares(rows: pd.DataFrame) -> pd.DataFrame:
    """Each row's share of its arm in the visit's most recent earlier event
    of the same kind and of the other kind.

    An earlier event ended at or before this event's start (an event's end is
    its last sample, :data:`EVENT_END`); events of one visit must not overlap
    (non-local events do not), whatever their kinds.
    Only the events of the same visit (``well_visit_id``) count: a visit's
    first event of a kind has no earlier one, and nothing carries over from
    another visit.

    Parameters
    ----------
    rows : pd.DataFrame
        One session's rows of BOTH kinds, nine per event:
        ``event_id``, ``kind``, ``well_visit_id``, ``candidate_arm``,
        ``arm_fraction`` (the shares that are fitted: drawn ones in a
        simulated run), :data:`EVENT_START` and :data:`EVENT_END`.

    Returns
    -------
    pd.DataFrame
        On ``rows``' index: :data:`PREV_SELF` and :data:`PREV_OTHER` (the
        earlier event's share on the row's arm; 0 with none), and
        :data:`PREV_SELF_LAG` and :data:`PREV_OTHER_LAG` (s from that event's
        end, its last sample, to this event's start; NaN with none).

    Raises
    ------
    ValueError
        If a column is missing, an event does not have its nine arms, its
        rows disagree on its kind, visit or times, an event is of another
        kind than the two, or two events of a visit overlap.
    """
    require_columns(
        rows,
        [UNIT, KIND, VISIT, ARM, RESPONSE, EVENT_START, EVENT_END],
        "the rows of both kinds",
    )
    per = rows.groupby(UNIT, sort=False)
    events = per[[KIND, VISIT, EVENT_START, EVENT_END]].first()
    if (per[[KIND, VISIT, EVENT_START, EVENT_END]].nunique(dropna=False) > 1).any(
        axis=None
    ):
        raise ValueError("an event's rows disagree on its kind, visit or times")
    if not events[KIND].isin(dt.KINDS).all():
        raise ValueError(f"an event of a kind other than {dt.KINDS}")
    shares = rows.pivot_table(
        index=UNIT, columns=ARM, values=RESPONSE, aggfunc="sum"
    ).reindex(index=events.index, columns=list(ALL_ARMS))
    if shares.isna().any(axis=None) or (per.size() != len(ALL_ARMS)).any():
        raise ValueError("every event needs its nine arms")
    events = events.assign(_row=np.arange(len(events))).sort_values(
        [VISIT, EVENT_START], kind="stable"
    )
    visit = events[VISIT].to_numpy(dtype=float)
    start = events[EVENT_START].to_numpy(dtype=float)
    end = events[EVENT_END].to_numpy(dtype=float)
    same_visit = np.r_[False, visit[1:] == visit[:-1]]
    if (same_visit & (start < np.r_[np.inf, end[:-1]] - 1e-9)).any():
        raise ValueError("two events of a visit overlap")
    position = np.arange(len(events), dtype=float)
    last = {}
    for kind in dt.KINDS:
        mine = pd.Series(np.where(events[KIND].to_numpy() == kind, position, np.nan))
        # the latest event of the kind before each event, inside its visit
        last[kind] = mine.groupby(visit).ffill().groupby(visit).shift(1).to_numpy()
    kind = events[KIND].to_numpy()
    choose = {
        "self": np.where(kind == dt.KINDS[0], last[dt.KINDS[0]], last[dt.KINDS[1]]),
        "other": np.where(kind == dt.KINDS[0], last[dt.KINDS[1]], last[dt.KINDS[0]]),
    }
    matrix = shares.to_numpy(dtype=float)[events["_row"].to_numpy()]
    out_events = {}
    for name, earlier in choose.items():
        has = np.isfinite(earlier)
        values = np.zeros((len(events), len(ALL_ARMS)))
        values[has] = matrix[earlier[has].astype(int)]
        lag = np.full(len(events), np.nan)
        lag[has] = start[has] - end[earlier[has].astype(int)]
        out_events[name] = (pd.DataFrame(values, index=events.index), lag)
    arm_index = rows[ARM].map({a: j for j, a in enumerate(ALL_ARMS)}).to_numpy()
    out = pd.DataFrame(index=rows.index)
    for name, share_column, lag_column in (
        ("self", PREV_SELF, PREV_SELF_LAG),
        ("other", PREV_OTHER, PREV_OTHER_LAG),
    ):
        values, lag = out_events[name]
        at = values.index.get_indexer(rows[UNIT])
        out[share_column] = values.to_numpy()[at, arm_index]
        out[lag_column] = pd.Series(lag, index=values.index).to_numpy()[at]
    return out


def with_previous_events(
    by_kind: Mapping[str, Mapping[SessionKey, pd.DataFrame]],
) -> dict[str, dict[SessionKey, pd.DataFrame]]:
    """Each kind's rows with :func:`previous_event_shares` from both kinds'
    events of each session, computed from the shares given (in a simulated
    run, the drawn shares of both kinds; in a real run, the real ones). Give
    it every event of the visits, those the cohort then leaves out
    (:func:`leave_out_not_at_risk`) included: an event left out is still an
    earlier event of its visit; but not an event with an active analysis
    exclusion, which is in no history (``NOT_IN_HISTORY_REASONS``).

    Parameters
    ----------
    by_kind : mapping of kind to (mapping of session key to pd.DataFrame)
        Every kind's rows of the sessions (a kind or a session may have
        none).

    Returns
    -------
    dict of kind to dict of session key to pd.DataFrame
        Copies of the rows with the four columns.
    """
    keys = sorted({k for sessions in by_kind.values() for k in sessions})
    out: dict[str, dict[SessionKey, pd.DataFrame]] = {k: {} for k in by_kind}
    for key in keys:
        parts = {
            kind: sessions[key] for kind, sessions in by_kind.items() if key in sessions
        }
        both = pd.concat(
            [p.assign(_kind_of=kind) for kind, p in parts.items()], ignore_index=True
        )
        columns = previous_event_shares(both)
        for kind, part in parts.items():
            mine = (both["_kind_of"] == kind).to_numpy()
            out[kind][key] = part.assign(
                **{c: columns.loc[mine, c].to_numpy() for c in columns}
            )
    return out


class FittedCohort(NamedTuple):
    """The rows the content series fits (:func:`fitted_cohort`).

    Attributes
    ----------
    cohort : ContentCohort
        :func:`content_rows` of the tables (its ``counts`` and
        ``reference_log_duration``).
    rows : dict of kind to dict of session key to pd.DataFrame
        Each kind's fitted rows, by session: with the previous event's
        columns, without the events the rate design does not count.
    left_out : dict of kind to dict
        Each kind's counts of those events (:func:`leave_out_not_at_risk`).
    """

    cohort: ContentCohort
    rows: dict[str, dict[SessionKey, pd.DataFrame]]
    left_out: dict[str, dict[str, dict]]


def fitted_cohort(
    event_arm_table: pd.DataFrame,
    port_experiences: Mapping[SessionKey, pd.DataFrame],
    visits: pd.DataFrame,
    not_at_risk: Callable[[SessionKey, str], pd.DataFrame],
    *,
    reference_log_duration: float,
    kinds: Sequence[str] = dt.KINDS,
    draw: Callable[[str, dict[SessionKey, pd.DataFrame]], dict] | None = None,
) -> FittedCohort:
    """The rows the content series fits, from the tables: the cohort rows
    (:func:`content_rows`); each kind's rows, drawn by ``draw`` when given
    (a simulated response); the previous event's columns from both kinds'
    events of each session (:func:`with_previous_events`, every event of the
    visits, those left out next included, but not the events with an active
    analysis exclusion, which are in no history:
    ``content_cohort.NOT_IN_HISTORY_REASONS``, left out first); then, for each
    kind of ``kinds``, without the events whose start the rate design does
    not count (:func:`leave_out_not_at_risk`).

    Parameters
    ----------
    event_arm_table, port_experiences, visits
        As :func:`content_rows`.
    not_at_risk : callable
        ``(session key, kind) -> the starts the rate design does not count``
        (``visit_cohort.not_at_risk_starts``), for each session of a kind's
        rows.
    reference_log_duration : float
        As :func:`content_rows`.
    kinds : sequence of str
        The kinds whose fitted rows are returned (of ``KINDS``).
    draw : callable, optional
        ``(kind, that kind's rows by session) -> the rows with the drawn
        shares``, called for every kind with rows (both kinds: the previous
        event's columns read both kinds' shares).

    Returns
    -------
    FittedCohort
    """
    cohort = content_rows(
        event_arm_table,
        port_experiences,
        visits,
        reference_log_duration=reference_log_duration,
    )
    by_kind, listed, out_of_history = {}, {}, {}
    for kind in dt.KINDS:
        rows = cohort.kind_rows(kind)
        rows = draw(kind, rows) if draw is not None and rows else rows
        listed[kind] = {key: not_at_risk(key, kind) for key in rows}
        # an event with an active analysis exclusion is in no history (as an
        # event the analyzed-time rule drops): it leaves before the previous
        # events are found, in both kinds
        by_kind[kind], out_of_history[kind] = leave_out_not_at_risk(
            rows, listed[kind], lambda reason: reason in NOT_IN_HISTORY_REASONS
        )
    # every other event is an earlier event of its visit, those left out below too
    by_kind = with_previous_events(by_kind)
    fitted, left_out = {}, {}
    for kind in kinds:
        fitted[kind], after = leave_out_not_at_risk(
            by_kind[kind],
            listed[kind],
            lambda reason: reason not in NOT_IN_HISTORY_REASONS,
        )
        left_out[kind] = _added_counts(out_of_history[kind], after)
    return FittedCohort(cohort, fitted, left_out)


def _added_counts(first: Mapping[str, dict], second: Mapping[str, dict]) -> dict:
    """Two counts of :func:`leave_out_not_at_risk` of one kind's sessions as
    one: each session's ``events`` added and its ``by_reason`` merged."""
    out = {}
    for session in [*first, *(s for s in second if s not in first)]:
        a = first.get(session, {"events": 0, "by_reason": {}})
        b = second.get(session, {"events": 0, "by_reason": {}})
        by_reason = dict(a["by_reason"])
        for reason, n in b["by_reason"].items():
            by_reason[reason] = by_reason.get(reason, 0) + n
        out[session] = {"events": a["events"] + b["events"], "by_reason": by_reason}
    return out


# --- The unit step -------------------------------------------------------------

_PREV_LAG = {PREV_SELF: PREV_SELF_LAG, PREV_OTHER: PREV_OTHER_LAG}


def within_event_deviation(
    rows: pd.DataFrame, column: str, where: str = LEAF
) -> np.ndarray:
    """Each row of ``where`` (default the leaf rows): its ``column`` less the
    mean of its event's rows of ``where`` with a value; 0 on every other row
    and on a row without a value (the event's mean, the neutral value), shape
    ``(n_rows,)``.

    A slope on this deviation is purely within the event's rows of ``where``:
    a constant added to every such row's value in one event changes nothing,
    so an event's mean value cannot act as a contrast of those rows against
    the others (under the grouped softmax only differences between an
    event's arms are fitted).
    """
    leaf = rows[where].to_numpy() == 1
    values = rows[column].where(leaf)
    mean = values.groupby(rows[UNIT].to_numpy(), sort=False).transform("mean")
    deviation = (values - mean).to_numpy(dtype=float)
    return np.where(leaf & np.isfinite(deviation), deviation, 0.0)


def value_within_event(rows: pd.DataFrame) -> np.ndarray:
    """The column of ``joint:value-smooth``'s curve (:data:`VALUE_WITHIN_EVENT`):
    each leaf row's value (:data:`VALUE_ARM`); on a leaf row without one and
    on every row that is not a leaf (the trunk), the mean of its event's leaf
    rows with a value (0.5, the middle of the value's range, in an event with
    none), shape ``(n_rows,)``.

    A straight line on this column is the straight-line value slope (on the
    value's deviation within the event, :func:`within_event_deviation`) plus a
    constant within the event, which the grouped softmax cancels: the value
    slope is the smooth's limit.
    """
    leaf = rows[LEAF].to_numpy() == 1
    values = rows[VALUE_ARM].where(leaf)
    mean = values.groupby(rows[UNIT].to_numpy(), sort=False).transform("mean")
    filled = values.fillna(mean).fillna(sf.VALUE_REFERENCE)
    return filled.to_numpy(dtype=float)


#: The key of the unit step's record (``covariate_scale``) that holds the
#: surprise's centering: the unit's mean of the current well's value over its
#: events (``center``) and the events with a value (``n_events_known``).
SURPRISE_CENTER = "surprise_value_center"


#: The key of the unit step's record that holds the relative value's
#: centering: the unit's mean of :func:`relative_value` over its events
#: (``center``) and the events with one (``n_events_known``).
RELATIVE_VALUE_CENTER = "relative_value_center"


def relative_value(rows: pd.DataFrame) -> np.ndarray:
    """Each event's relative value for the animal's next choice, on every row
    of the event, shape ``(n_rows,)``: the larger of the other two patches'
    mean values (each the mean of its two wells' :data:`VALUE_ARM`) less the
    near well's value; NaN for an event with a missing leaf value among them.

    The current well's value is not read: the animal cannot choose the well
    it is at.
    """
    unit = rows[UNIT].to_numpy()
    patch = rows[ARM].map(TRACK_SEGMENT_TO_PATCH).to_numpy()
    near = rows[VALUE_ARM].where(rows[PLACE_COLUMNS["near_well"]] == 1)
    far = rows[VALUE_ARM].where(rows[FAR_WELL] == 1)
    stay = near.groupby(unit).transform("sum", min_count=1)
    patch_mean = far.groupby([unit, patch]).transform("sum", min_count=2) / 2
    switch = patch_mean.groupby(unit).transform("max")
    known = far.groupby(unit).transform("count") == 4  # both wells of both patches
    return (switch - stay).where(known).to_numpy(dtype=float)


#: The keys of the unit step's record (``covariate_scale``) that hold the
#: centering of each family of :data:`models.CENTERED_LEVELS` (the lead's
#: decision 13 of 2026-12-11): the unit's mean of the 0/1 variable over its
#: events (``center``) and its events (``n_events``).
LEVEL_CENTERS: dict[str, str] = {
    family: f"{family}_level_center" for family in CENTERED_LEVELS
}


#: Every centering constant of the unit step's record.
CENTERS: tuple[str, ...] = (
    SURPRISE_CENTER,
    RELATIVE_VALUE_CENTER,
    *LEVEL_CENTERS.values(),
)


def has_surprise(spec: ContentModel) -> bool:
    """Whether a model has a surprise term (:data:`models.SURPRISE_KEYS`)."""
    return any(key in spec.terms for key in SURPRISE_KEYS.values())


#: The key of the unit step's record that holds how long ago the wells were
#: visited at the unit's events (:func:`recency_mix`).
RECENCY_MIX = "recency_mix"


def recency_mix(rows: pd.DataFrame) -> dict[str, dict]:
    """How long ago and how often the wells of the current patch and the far
    wells were visited, over a unit's rows: what a typical visit is, for the
    place levels read at it (``summaries.PLACE_TYPICAL``).

    Returns
    -------
    dict
        Place (the current well, the near well, the far wells) ->
        ``log_trials`` (the values of :data:`SINCE_VISIT` on its rows of
        visited wells), ``weights`` (the share of those rows at each, summing
        to 1; empty with no such row), ``never`` (the share of the place's
        rows whose well was not visited before) and ``visit_lags`` (the mean
        of each of :data:`ARM_VISIT_LAGS` over the place's rows: 0 but on the
        far wells, where the familiarity curve acts).
    """
    out = {}
    for place in (*NEVER_VISITED, REFERENCE_PLACE):
        on = rows[rows[PLACE] == place]
        visited = on[on[WELL_VISITED] == 1]
        counts = visited[SINCE_VISIT].value_counts(normalize=True).sort_index()
        out[place] = {
            "log_trials": counts.index.to_numpy(dtype=float).tolist(),
            "weights": counts.to_numpy(dtype=float).tolist(),
            "never": 1.0 - len(visited) / len(on) if len(on) else 0.0,
            "visit_lags": (
                on[list(ARM_VISIT_LAGS)].mean().to_numpy(dtype=float).tolist()
                if len(on)
                else [0.0] * len(ARM_VISIT_LAGS)
            ),
        }
    return out


def has_relative_value(spec: ContentModel) -> bool:
    """Whether a model has the relative value (:data:`models.RELATIVE_VALUE_KEYS`)."""
    return any(key in spec.terms for key in RELATIVE_VALUE_KEYS.values())


def centered_families(spec: ContentModel) -> tuple[str, ...]:
    """The families of :data:`models.CENTERED_LEVELS` whose centered column a
    slope of the model reads."""
    built = {
        term.column
        for term in model_terms(spec, sf.VisitRateSettings())
        if isinstance(term, Slope)
    }
    return tuple(
        family
        for family, places in CENTERED_LEVELS.items()
        if any(centered in built for _, centered in places.values())
    )


def unit_centers(scale: Mapping[str, Mapping]) -> dict[str, float]:
    """The centering constants a unit step recorded (its ``covariate_scale``):
    each of :data:`CENTERS` it has -> ``center``, for :func:`event_columns` on
    rows the unit did not see (held-out rows)."""
    return {k: float(scale[k]["center"]) for k in CENTERS if k in scale}


def event_columns(
    rows: pd.DataFrame,
    model: str | ContentModel,
    settings: sf.VisitRateSettings,
    *,
    centers: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """One session's rows with the columns of the unit step, for a model (a
    copy): the clocks on the series' log axis; for a previous event's term,
    whether the row's event has an earlier event of each kind
    (:data:`PREV_HAS`); for a model that reads the value or the uncertainty,
    the column replaced by its deviation within the event
    (:func:`within_event_deviation`), and for ``joint:unc-visited``
    :data:`models.UNCERT_VISITED`, the uncertainty's deviation over the visited
    far-well rows (for ``joint:evidence`` :data:`models.EVIDENCE_VISITED`, the
    log evidence count's; :data:`WITHIN_EVENT_SLOPES`); for
    ``joint:value-smooth`` :data:`VALUE_WITHIN_EVENT` (:func:`value_within_event`);
    for a model with the surprise, its columns (:data:`models.SURPRISE`, on
    each place's rows ``rew`` times the current well's value less the center
    ``centers[SURPRISE_CENTER]``; a missing value at the center, the neutral
    value); for a model with the relative value, its columns
    (:data:`models.RELATIVE_VALUE`, on each place's rows :func:`relative_value`
    less ``centers[RELATIVE_VALUE_CENTER]``; a missing one at the center); for
    each family of :func:`centered_families`, its centered columns
    (:data:`models.CENTERED_LEVELS`: on the rows of place ``p`` the 0/1
    variable less ``centers[LEVEL_CENTERS[family]]``, 0 on every other row).
    The other columns use no constant of the unit, so held-out rows get them
    as the training rows do (the design's own constants, its centering and
    scales, come from the training rows); the centers are the training
    unit's (:func:`unit_rows`, :func:`unit_centers`).

    Raises
    ------
    ValueError
        For a model with the surprise, the relative value or a centered
        level without its center in ``centers``.
    """
    spec = model_spec(model)
    out = rows.copy()
    out[LOG_ARRIVAL] = settings.axis(out[ARRIVAL].to_numpy(dtype=float))
    if previous_event_columns(spec):
        for column, has in PREV_HAS.items():
            out[has] = out[_PREV_LAG[column]].notna().to_numpy(dtype=float)
    out[LOG_LEAVING] = settings.axis(out[LEAVING].to_numpy(dtype=float))
    for key, source, column, where in WITHIN_EVENT_SLOPES:
        if key in spec.terms:
            out[column] = within_event_deviation(rows, source, where)
    if VALUE_SMOOTH_KEY in spec.terms:
        out[VALUE_WITHIN_EVENT] = value_within_event(rows)
    centers = dict(centers or {})
    for family in centered_families(spec):
        key = LEVEL_CENTERS[family]
        if key not in centers:
            raise ValueError(f"{spec.name} reads {family} centered: {key} is needed")
        for p, (raw, centered) in CENTERED_LEVELS[family].items():
            out[centered] = out[raw].to_numpy(dtype=float) - centers[key] * out[
                PLACE_COLUMNS[p]
            ].to_numpy(dtype=float)
    if has_surprise(spec):
        if SURPRISE_CENTER not in centers:
            raise ValueError(
                f"{spec.name} has the surprise: its value's centering is needed"
            )
        value_center = centers[SURPRISE_CENTER]
        value = out[VALUE_CURRENT].fillna(value_center).to_numpy(dtype=float)
        for p, column in SURPRISE.items():
            out[column] = out[REW_X_PLACE[p]].to_numpy(dtype=float) * (
                value - value_center
            )
    if has_relative_value(spec):
        if RELATIVE_VALUE_CENTER not in centers:
            raise ValueError(
                f"{spec.name} has the relative value: its centering is needed"
            )
        deviation = np.nan_to_num(relative_value(rows) - centers[RELATIVE_VALUE_CENTER])
        for p, column in RELATIVE_VALUE.items():
            out[column] = out[PLACE_COLUMNS[p]].to_numpy(dtype=float) * deviation
    return out


def unit_rows(
    sessions: Mapping[SessionKey, pd.DataFrame],
    model: str | ContentModel,
    settings: sf.VisitRateSettings,
) -> tuple[dict[SessionKey, pd.DataFrame], dict]:
    """One unit's rows ready for its design (module docstring).

    Each session's rows with :func:`event_columns`: the clocks on the
    series' log axis; for a model that reads the value or the uncertainty,
    the column replaced by its deviation within the event (each leaf row
    less the mean of its event's leaf rows with a value; 0 on a trunk row
    and on a leaf row without a value, counted), so that the slope, per SD
    of that deviation over the unit's leaf rows, compares an event's leaf
    arms with each other only; for ``joint:unc-visited`` the same over the
    visited other-leaf rows (:data:`WITHIN_EVENT_SLOPES`); for
    ``joint:value-smooth`` the value of each leaf row and the event's mean
    value on every other row (:func:`value_within_event`; its leaf rows
    without a value counted); for a model with the surprise, its columns,
    centered on the unit's mean of the current well's value over its events
    (recorded as :data:`SURPRISE_CENTER`; a missing value at it, counted);
    for a model with the relative value, its columns, centered the same way
    (:data:`RELATIVE_VALUE_CENTER`);
    for each family of :func:`centered_families`, its centered columns, the
    0/1 variable less its mean over the unit's events (each event once: the
    mean of its current-arm rows; recorded as :data:`LEVEL_CENTERS`).

    Returns
    -------
    rows : dict
        The unit's rows, by session (copies).
    prepared : dict
        ``covariate_scale`` (design column -> ``rows``, the 0/1 column of the
        rows its deviation is over; ``mean`` and ``sd`` of the raw values over
        the unit's such rows with a value; ``within_event_sd``, the SD of the
        deviation over the unit's such rows; and ``n_rows_known``) and
        ``neutral_filled`` (design column -> ``rows``, ``events``: the such
        rows without a value).

    Raises
    ------
    UnitNotFitted
        If a model reads the value or the uncertainty and no row of the unit
        it acts on has one, or its deviation within the event is zero on
        every such row; for ``joint:value-smooth``, if the unit's leaf rows
        have fewer than two values.
    """
    spec = model_spec(model)
    if previous_event_columns(spec):
        for key, rows in sessions.items():
            if not {PREV_SELF, PREV_OTHER} <= set(rows.columns):
                raise ValueError(
                    f"session {'/'.join(key)} has no previous event's columns: "
                    "make them from both kinds' shares (with_previous_events)"
                )
    scale, filled = {}, {}
    pooled = pd.concat(list(sessions.values()), ignore_index=True)
    current = pooled[pooled[CUR].to_numpy() == 1]
    for family in centered_families(spec):
        # the 0/1 variable of an event is its current-arm row's column
        raw = CENTERED_LEVELS[family]["current"][0]
        scale[LEVEL_CENTERS[family]] = {
            "center": float(current[raw].mean()) if len(current) else 0.0,
            "n_events": len(current),
        }
    if RECENCY_KEY in spec.terms:
        scale[RECENCY_MIX] = recency_mix(pooled)
    if has_surprise(spec):
        known = current[VALUE_CURRENT].dropna()
        if known.empty:
            raise UnitNotFitted(
                f"no_known_value: no event of the unit has {VALUE_CURRENT}"
            )
        center = float(known.mean())
        scale[SURPRISE_CENTER] = {"center": center, "n_events_known": int(known.size)}
        filled[SURPRISE_CENTER] = {
            "rows": int(pooled[VALUE_CURRENT].isna().sum()),
            "events": int(current[VALUE_CURRENT].isna().sum()),
        }
    if has_relative_value(spec):
        # an event's value is on each of its rows: each event once
        relative = np.concatenate(
            [relative_value(r)[r[CUR].to_numpy() == 1] for r in sessions.values()]
        )
        known = np.isfinite(relative)
        if not known.any():
            raise UnitNotFitted("no_known_value: no event has a relative value")
        scale[RELATIVE_VALUE_CENTER] = {
            "center": float(relative[known].mean()),
            "n_events_known": int(known.sum()),
        }
        missing = int((~known).sum())
        filled[RELATIVE_VALUE_CENTER] = {
            "rows": missing * len(ALL_ARMS),
            "events": missing,
        }
    out = {
        key: event_columns(rows, spec, settings, centers=unit_centers(scale))
        for key, rows in sessions.items()
    }
    reads = set(spec.terms)
    for key, source, column, where in WITHIN_EVENT_SLOPES:
        if key not in reads:
            continue
        on = pooled[where].to_numpy() == 1
        values = pooled.loc[on, source].dropna()
        if values.empty:
            raise UnitNotFitted(
                f"no_known_value: no row of {where} in the unit has {source}"
            )
        deviation = np.concatenate(
            [r[column].to_numpy()[r[where].to_numpy() == 1] for r in out.values()]
        )
        if not np.any(deviation != 0):
            raise UnitNotFitted(
                f"constant_covariate: {source} is constant within every event "
                f"on the rows of {where}"
            )
        scale[column] = {
            "rows": where,
            "mean": float(values.mean()),
            "sd": float(values.std(ddof=0)),
            "within_event_sd": float(deviation.std()),
            "n_rows_known": int(values.size),
        }
        filled[column] = missing_counts(pooled, on, source)
    if VALUE_SMOOTH_KEY in reads:
        leaf = pooled[LEAF].to_numpy() == 1
        if pooled.loc[leaf, VALUE_ARM].dropna().nunique() < 2:
            raise UnitNotFitted(
                f"constant_covariate: {VALUE_ARM} has fewer than two values on the "
                f"rows of {LEAF} in the unit"
            )
        filled[VALUE_WITHIN_EVENT] = missing_counts(pooled, leaf, VALUE_ARM)
    return out, {"covariate_scale": scale, "neutral_filled": filled}


# --- The design ---------------------------------------------------------------


#: The columns of the read slopes (besides the place levels).
_READ_COLUMNS = frozenset(READ_SLOPES)


def _require_weak_penalty(design: Design) -> None:
    """Every read coefficient that the design has carries a penalty: the place
    levels and the read slopes."""
    read = [
        t.name
        for t in design.terms
        if t.term == PLACE or (t.kind != "smooth" and t.covariate in _READ_COLUMNS)
    ]
    if read:
        require_tested_penalized(design, read)


def refuse_event_level_columns(
    design: Design, rows: pd.DataFrame, cache: DesignCache | None = None
) -> None:
    """Refuse a design column that is the same on every row of each event
    and not zero on every row (a column zero on every row has no data: the
    fitter's support rule makes it inactive).

    Under the grouped softmax such a column cancels: an event-level
    covariate enters only as a product with an arm indicator. The fitter
    would keep it, held at zero by its penalty (or not identified without
    one), so the series refuses it here.

    Parameters
    ----------
    design : Design
        Built on ``rows``.
    rows : pd.DataFrame
        The rows, with :data:`UNIT`.
    cache : DesignCache, optional
        The design's pieces built before (``design.DesignCache``).

    Raises
    ------
    ValueError
        Naming the columns that are constant within every event.
    """
    X = design.build(rows, cache=cache).X
    order = np.argsort(rows[UNIT].to_numpy(), kind="stable")
    events = rows[UNIT].to_numpy()[order]
    starts = np.flatnonzero(np.r_[True, events[1:] != events[:-1]])
    spread = np.maximum.reduceat(X[order], starts) - np.minimum.reduceat(
        X[order], starts
    )
    nonzero = np.any(X != 0, axis=0)
    constant = [
        name
        for j, name in enumerate(design.coef_names)
        if nonzero[j] and not np.any(spread[:, j] > 0)
    ]
    if constant:
        raise ValueError(
            f"columns the same on every row of each event: {constant}; an "
            "event-level covariate enters only as a product with an arm indicator"
        )


def reference_arms(sessions: Mapping[SessionKey, pd.DataFrame]) -> dict:
    """Each session's reference arm: the arm with the largest summed share
    over the rows given (a missing share counts as zero), ties to the lowest
    arm. It does not depend on the model.

    Parameters
    ----------
    sessions : mapping of (animal, session_date, epoch) to pd.DataFrame
        A unit's rows of each session, with :data:`ARM` and :data:`RESPONSE`.

    Returns
    -------
    dict
        Session key -> its reference arm (int).
    """
    out = {}
    for key, rows in sessions.items():
        mass = np.bincount(
            rows[ARM].to_numpy(dtype=int),
            weights=np.nan_to_num(rows[RESPONSE].to_numpy(dtype=float)),
            minlength=len(ALL_ARMS),
        )
        out[key] = int(ALL_ARMS[int(np.argmax(mass))])
    return out


def build_content_design(
    model: str | ContentModel,
    rows: pd.DataFrame,
    settings: sf.VisitRateSettings,
    references: Mapping[SessionKey, int] | None = None,
    cache: DesignCache | None = None,
    stored_basis: Mapping[str, Mapping] | None = None,
) -> Design:
    """A model's design on the rows given (one unit's rows after
    :func:`unit_rows`, with :data:`UNIT`): no intercept (the grouped softmax
    sees none), the arm category the baseline (copied per session in a fit of
    several), the place levels per day (:data:`PER_DAY`; copied for each day
    in a fit of several days), each ``Smooth`` curve summing to zero over the
    rows where it applies (the clock, reward-effect, recency, drift and count
    curves; a count curve's level is its own slope) while the history and
    familiarity curves (``LinearFunctional``) have no constraint (their level
    is part of the effect), every read coefficient with the weak penalty, and no column the same on
    every row of each event (:func:`refuse_event_level_columns`).

    ``references`` (:func:`reference_arms`, by session in the fit's order):
    each session's reference arm in the arm baseline, so that an arm with no
    content in a session loses its rows there and the other arms keep theirs
    (module docstring); without it every session's reference is arm 0.
    ``cache`` (``design.DesignCache``): the pieces of designs built before,
    read again where they are the same (the design is the same, to the bit).
    ``stored_basis`` (a ``FitRecord.basis``): the curves' constraints read
    from it, not computed (``design.build_design``)."""
    terms = model_terms(model, settings)
    if references:
        first = next(iter(references.values()))
        terms = [
            replace(t, reference=first)
            if isinstance(t, Category) and t.column == ARM
            else t
            for t in terms
        ]
    categories = {t.column for t in terms if isinstance(t, Category)}
    per_day = [c for c in PER_DAY if c in categories]
    design = build_design(
        terms,
        rows,
        intercept=False,
        baseline=BASELINE,
        per_day=per_day,
        cache=cache,
        stored_basis=stored_basis,
    )
    if references:
        design = design.with_baseline_references(ARM, references)
    _require_weak_penalty(design)
    refuse_event_level_columns(design, rows, cache)
    return design


# --- The counts along the curves' axes ---------------------------------------------

#: The points of the recency curve (the model's count, the port experiences
#: since the arm's last one; :func:`visits_since_last_visit` is what the
#: figures draw): the well visited just before the present visit is at 2, and
#: the current well, counted from its visit before the present one, at 3 when
#: the animal goes back and forth in its patch.
RECENCY_GRID: tuple[int, ...] = (2, 3, 4, 6, 8, 11, 16, 23, 32, 45, 64, 100, 141, 200)
#: What the model's recency count less this is: the visits since the arm's
#: last visit, as the figures draw it and the behavior summary reports it
#: (the lead, 2026-12-13; the model is unchanged). The model's count
#: (the port experiences since the arm's last one; the current well's from its
#: visit before the present one, ``content_cohort.trials_since_previous_visit``)
#: is 2 on the well visited just before the present visit, which is 1 visit
#: since its last visit.
VISITS_SINCE_OFFSET = 1


def visits_since_last_visit(count: ArrayLike) -> np.ndarray:
    """The visits since an arm's last visit: the model's recency count (the
    stored ``point`` of a recency table, :data:`RECENCY_GRID`'s units) less
    :data:`VISITS_SINCE_OFFSET`, the one definition every drawer and reader
    of the recency count uses.

    Parameters
    ----------
    count : array_like
        The model's recency counts.

    Returns
    -------
    np.ndarray
        The visits since the arm's last visit, the same shape.
    """
    return np.asarray(count, dtype=float) - VISITS_SINCE_OFFSET


#: The end (visits since the arm's last visit, :func:`visits_since_last_visit`)
#: of the recency curve's drawn range: Figure 5d's x axis
#: (``content_series_panels.RECENCY_MODEL_AXIS``, ticks every 5; the lead,
#: 2026-12-04: "only show it out to 20 trials, it's hard to see the effect"),
#: and the range over which the behavior summary reads the curve's band
#: (``reported.behavior.content_series.recency_values``). It is the model's
#: count 21, so the grid points drawn are those drawn before the shift (2 to
#: 16, 1 to 15 visits since).
RECENCY_DRAWN_END = 20.0


def recency_grid_cells() -> tuple[np.ndarray, np.ndarray]:
    """The recency grid's points (:data:`RECENCY_GRID`, trials) and its cells'
    edges: from 1, half way between the points on the log axis, to ``inf``.

    Returns
    -------
    points : np.ndarray, shape (n_points,)
    edges : np.ndarray, shape (n_points + 1,)
    """
    points = np.asarray(RECENCY_GRID, dtype=float)
    middle = np.exp((np.log(points[:-1]) + np.log(points[1:])) / 2)
    return points, np.r_[1.0, middle, np.inf]


AXIS_COUNTS = sf.AXIS_COUNTS
#: The axis of the reward-effect curves' counts: the arrival clock's cells on
#: a place's rows, by reward state (``series_form.STATES``).
REWARD_AXIS = "time_since_arrival_by_reward"
#: The axis of the value curve's counts (``joint:value-smooth``): the value's
#: cells (``series_form.value_cells``) on the leaf rows.
VALUE_AXIS = "value"


def axis_name(axis: str, place: str) -> str:
    """The name of an axis of :func:`axis_counts` on the rows of a place (a
    curve by place): ``"<axis>@<place>"``."""
    return f"{axis}@{place}"


def _state_cells(
    sessions: Sequence[pd.DataFrame], where: str, points: np.ndarray, edges: np.ndarray
) -> dict:
    """The events and rows of ``where`` (a place's 0/1 column) of each
    arrival cell in each reward state (``series_form.STATES``:
    ``events_<state>``, ``rows_<state>``)."""
    n = points.size
    out: dict = {"grid": points.tolist(), "edges": edges.tolist()}
    events = {state: np.zeros(n, dtype=int) for state in sf.STATES}
    rows = {state: np.zeros(n, dtype=int) for state in sf.STATES}
    for part in sessions:
        on = part[part[where] == 1]
        if not len(on):
            continue
        cell = sf.cell_index(on[ARRIVAL].to_numpy(dtype=float), edges, name=ARRIVAL)
        state = sf.state_index(on)
        for k, name in enumerate(sf.STATES):
            mine = state == k
            rows[name] += np.bincount(cell[mine], minlength=n)
            pairs = pd.DataFrame(
                {"cell": cell[mine], "event": on[UNIT].to_numpy()[mine]}
            )
            per = pairs.drop_duplicates().groupby("cell").size()
            events[name][per.index.to_numpy()] += per.to_numpy()
    for name in sf.STATES:
        out[f"events_{name}"] = events[name].tolist()
        out[f"rows_{name}"] = rows[name].tolist()
    return out


def _cells(
    sessions: Sequence[pd.DataFrame],
    where: str | None,
    values_of,
    points: np.ndarray,
    edges: np.ndarray,
    name: str,
) -> dict:
    """The events and rows of each cell of a grid, over the rows where the
    curve applies (``where`` 1; every row for None)."""
    n = points.size
    events, rows = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
    for part in sessions:
        on = part if where is None else part[part[where] == 1]
        if not len(on):
            continue
        cell = sf.cell_index(values_of(on), edges, name=name)
        rows += np.bincount(cell, minlength=n)
        pairs = pd.DataFrame({"cell": cell, "event": on[UNIT].to_numpy()})
        per = pairs.drop_duplicates().groupby("cell").size()
        events[per.index.to_numpy()] += per.to_numpy()
    return {
        "grid": points.tolist(),
        "edges": edges.tolist(),
        "events": events.tolist(),
        "rows": rows.tolist(),
    }


def _lag_cells(sessions: Sequence[pd.DataFrame], columns: tuple[str, ...]) -> dict:
    """The rows and events with a nonzero value at each lag's column, one
    entry per lag of ``series_form.LAGS``, JSON-ready."""
    events, rows = [], []
    for column in columns:
        at = [part[part[column] != 0] for part in sessions]
        rows.append(int(sum(len(a) for a in at)))
        events.append(int(sum(a[UNIT].nunique() for a in at)))
    return {
        "grid": np.asarray(sf.LAGS, dtype=float).tolist(),
        "edges": [],
        "events": events,
        "rows": rows,
    }


def axis_counts(
    sessions: Sequence[pd.DataFrame],
    model: str | ContentModel,
    settings: sf.VisitRateSettings,
) -> dict[str, dict]:
    """The data along each curve's axis in one unit of the fit: at each grid
    point, the events and the rows in the point's cell, over the rows where
    the curve applies. No response is read and nothing is judged.

    The cells: a clock's (``series_form.clock_cells``) on each place's rows
    (axis :func:`axis_name` of the clock column and the place); for the
    reward-effect curves (axis :data:`REWARD_AXIS` at the place), the arrival
    clock's on the place's rows in each reward state (``events_<state>``,
    ``rows_<state>`` of ``series_form.STATES``); the visit index's
    (``series_form.drift_grid``, each cell from a point to the next) on each
    place's rows (``TRIAL`` at the place); at each lag ``k``, the far-well
    rows whose arm has a visit ``k`` back (``R_arm`` at ``k`` not 0, axis
    ``"lag"``; ``V_arm`` at ``k`` 1, axis ``"familiarity_lag"``); the recency
    grid's (:data:`RECENCY_GRID`, edges half way between points on the log
    axis) on the visited wells' rows (:data:`WELL_VISITED`, the rows the
    recency curve acts on); a count's (``series_form.COUNT_GRID``) on the
    rows where each of its curves applies (the count column at the curve's
    place); for the value as a smooth (axis :data:`VALUE_AXIS`), the value's
    (``series_form.value_cells``) on the leaf rows.

    Parameters
    ----------
    sessions : sequence of pd.DataFrame
        The rows of each session in the unit (:func:`unit_rows`).
    model : str or ContentModel
    settings : VisitRateSettings

    Returns
    -------
    dict
        Axis -> ``{"grid", "edges", "events", "rows"}`` (for
        :data:`REWARD_AXIS` the events and rows of each state in place of
        ``events`` and ``rows``), one entry per grid point, JSON-ready.
    """
    terms = set(model_spec(model).terms)
    out: dict[str, dict] = {}
    for key, clock, place in CLOCK_CURVES:
        if key in terms:
            points, edges = sf.clock_cells(clock, settings)
            out[axis_name(clock, place)] = _cells(
                sessions,
                PLACE_COLUMNS[place],
                lambda r, c=clock: r[c].to_numpy(dtype=float),
                points,
                edges,
                clock,
            )
    for place, key in REWARD_EFFECT_KEYS.items():
        if key in terms:
            points, edges = sf.clock_cells(ARRIVAL, settings)
            out[axis_name(REWARD_AXIS, place)] = _state_cells(
                sessions, PLACE_COLUMNS[place], points, edges
            )
    for key, place in DRIFT_CURVES:
        if key in terms:
            grid, edges = sf.drift_cells()
            out[axis_name(TRIAL, place)] = _cells(
                sessions,
                PLACE_COLUMNS[place],
                lambda r: r[TRIAL].to_numpy(dtype=float),
                grid,
                edges,
                TRIAL,
            )
    if HISTORY_KEY in terms:
        out["lag"] = _lag_cells(sessions, ARM_REWARD_LAGS)
    if FAMILIARITY_KEY in terms:
        out["familiarity_lag"] = _lag_cells(sessions, ARM_VISIT_LAGS)
    if RECENCY_KEY in terms:
        points, edges = recency_grid_cells()
        out["trials_since_last_visit"] = _cells(
            sessions,
            WELL_VISITED,
            lambda r: np.exp(r[SINCE_VISIT].to_numpy(dtype=float)),
            points,
            edges,
            "trials_since_last_visit",
        )
    if VALUE_SMOOTH_KEY in terms:
        points, edges = sf.value_cells()
        out[VALUE_AXIS] = _cells(
            sessions,
            LEAF,
            lambda r: r[VALUE_WITHIN_EVENT].to_numpy(dtype=float),
            points,
            edges,
            VALUE_AXIS,
        )
    for key, count, applies, place in COUNT_CURVES:
        if key in terms:
            edges = np.asarray(sf.COUNT_GRID, dtype=float)
            out[axis_name(count, place)] = _cells(
                sessions,
                applies,
                lambda r, c=count: r[c].to_numpy(dtype=float),
                edges[:-1],
                edges,
                count,
            )
    return out
