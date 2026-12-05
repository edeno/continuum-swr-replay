"""The content series: which arms a non-local event represents, one model for each question.

The content models in the rate series' form (``rate.visit_rate``). The
response is each event's share of content on each of the nine track arms (the
event-arm table's ``arm_fraction``; the nine shares of an event sum to 1),
fitted by the grouped softmax, one event per group: ``share ~ terms | event``.
A term that is the same on the nine rows of an event cancels, so an
event-level covariate enters only as a product with an arm indicator. Each
kind (``SWR``, ``No SWR``) is fitted alone.

THE LIKELIHOOD'S ASSUMPTION. The fit is a grouped softmax with one draw per
event: no event weight (a long event counts as much as a short one), no
dispersion parameter, and no clustering by visit (the events of one visit
are treated as independent). Real shares are neither one multinomial draw
(many events put all their content on one arm, others spread it over
several, and the two err in opposite directions) nor independent within a
visit, so a unit's standard errors and bands are not calibrated by
construction. The validation (``content_series_simulation``, whose noise and
visit-level deviations are calibrated to the real events) measures their
coverage; the intervals over the animals rest on the spread between the
animals' estimates, not on the units' standard errors.

The series has three layers (:data:`MODELS`, the one table of its models):

- the base, a short chain ``C0`` to ``C6``, each step its parent's terms and
  one term more (``C6``, the last, the familiarity curve; decision C6);
- one model for each question (``Q-...``): the base and that question's term;
- the joint model: the base and every question's term but the uncertainty's
  (:data:`SUPPLEMENTAL`, the lead's decision of 2026-12-03).

The variants of the joint model (:data:`VARIANTS`, ``series_form.variant``):
``joint:unc`` (with the uncertainty slope on every leaf row, the joint model
as it was), ``joint:unc-visited`` (with the uncertainty slope on the visited
other leaf arms), ``joint:value-smooth`` (the value as a smooth) and
``joint:evidence`` (with a slope on the log evidence count on the visited
other leaf arms).

One alternative full model, ``joint:prev`` (:data:`PREVIOUS_EVENT_ADJUSTED`;
the lead's decision C8, 2026-12-02): ``joint`` and two simple coefficients
(:data:`PREV_TERM_KEYS`, the weak penalty), each on an arm's share in an earlier
event of the same visit (:func:`previous_event_shares`): ``prev_self_arm``,
the share the visit's most recent earlier event of the SAME kind put on the
row's arm, and ``prev_other_arm``, that of the most recent earlier event of
the OTHER kind; zero on every row when the visit has no such event (a column
constant within an event cancels). They are lagged outcomes, so they are
made from the response that is fitted (the drawn shares of both kinds in a
simulated run; :func:`with_previous_events`). No other model has them.

``joint:unc-visited`` (:data:`UNCERTAINTY_VISITED`): ``joint`` and an
uncertainty slope on the visited other leaf arms only
(:data:`UNCERTAINTY_VISITED_KEY`, read as ``uncert_visited_arm``): the test of
whether the uncertainty adds anything beyond the trials since an arm's last
visit and its earlier visits, which the recency and familiarity curves hold
on the same rows.

Every model is fitted a second time with the length terms (:data:`LEN_KEY`,
:func:`length_adjusted`), the length-adjusted variant. Its readings are
conditional: each is read at ``len = 0``, the event of the cohort's median
log duration, so they are not the unadjusted model's readings (those
average over the events' own lengths); both are reported.

One fit for each unit of the fit (``VisitRateSettings.fit_by``: a recording
day or an animal; a session for the validation), by the shared fitter
(``regression.sessions.fit_units``). Inside a unit each session keeps its own
arm effects (``arm:session``, the baseline, not penalized); every other term
is shared. A session's reference arm in the baseline is the arm with the
largest summed share over the unit's rows of that session, ties to the lowest
arm (:func:`reference_arms`), so the reference has content: an arm with no
content in a session has no finite maximum, the fitter leaves its level out
and drops its rows there, and the session's events become events of eight
arms. The fitted shares do not depend on which arm is the reference; only the
arm effects do, by a constant per session, and no reading reads them. The curves' penalties follow ``sessions.PENALTY_RULES``: chosen by
REML at the animal, held at a day at the value its animal's fit chose. Every
simple coefficient that is read has the weak penalty (``WEAK_PRIOR_SD`` of
the rate series, per SD of its column over the unit's rows where it is read).

The role levels are per recording day in an animal's fit (the lead's
decision R1, 2026-11-27; :data:`PER_DAY`): the
shared fitter copies each coded role level once for each day of a fit of
several days (``regression.terms``, "Day copies"), each copy with the weak
penalty; the curves and slopes stay shared in the animal. The animal's value
is the plain mean of its active day copies, its variance from the full
covariance (``Design.contrast_on``); a day copy without support is left out
of the mean and counted. A copy left out DROPS that role's rows on that day
(the fitter drops a level's rows; it does not put them at the reference):
those events become events of eight arms, and for a dropped ``current`` copy
they also leave ``rew:cur``, the clocks, the drift and the rule-change curve,
which are read on the current arm's row. A day fit has one level per role,
the day's.

Rows (:func:`content_rows`): one per (event, arm) for the events
``cohort_selection.select_visit_context`` selects (its default, the events
that start inside a well visit). The checks of the nine rows of each event
and the roles are checked and assigned here (:func:`check_candidates`,
:func:`assign_roles`). The event-level covariates are the rate series' values
for the event's visit (the visit that holds the event's start, so an event
that crosses its visit's final poke-out takes that visit's values):

- ``rew``: ``series_form.outcome_columns`` at the event's start (1 from
  the pump onset of a rewarded visit on, else 0), and whether the visit is
  rewarded (``visit_rewarded``; the reward states of the counts,
  ``series_form.STATES``); ``trial``: the visit's
  place among the session's port experiences, from the same function;
- ``t_arr``, ``t_leave``: the time from the visit's first poke-in to the
  event's start and from the event's start to the visit's final poke-out
  (the event-arm table's clocks, checked against the port experiences);
- ``since_rule_change``, ``since_patch_switch`` and their flags (after the
  session's first real change or switch): the rate series' visit table
  (``visit_covariates.visit_covariates``), joined on the visit by
  ``attach_visit_covariates``.

The arm-level covariates:

- ``role`` (``current``, ``previous``, ``other_leaf``, the reference,
  ``trunk``); ``cur``, ``oth``: 1 on the current arm's row, on the other-leaf
  rows; ``leaf``: 1 on the six arms that end in a well;
- ``left_patch``: 1 on the leaf arms of the patch the animal was in before its
  last patch switch (no switch yet in the session: 0 on every row);
- ``R_arm`` at lag ``k`` (:data:`ARM_REWARD_LAGS`): the outcome of the k-th
  most recent earlier visit to this arm's well in the session (the current
  visit is not counted), +1/2 a reward, -1/2 an omission, 0 where there is no
  such visit and on the trunk rows (the rate series' coding of its reward
  history, ``series_form.outcome_columns``); ten lags, as the rate series'
  reward-history curve;
- ``value_arm``, ``uncert_arm``: the behavior model's belief about this arm's
  well before the outcome (the event-arm table's candidate-arm belief mean and
  variance), on the leaf rows only; the trunk rows carry none (0, with no
  column of their own: the slope is fitted on the leaf rows); the unit step
  reads each as its deviation within the event (:func:`unit_rows`);
- ``V_arm`` at lag ``k`` (:data:`ARM_VISIT_LAGS`): 1 when the k-th most
  recent earlier visit to this arm's well in the session exists (the current
  visit is not counted; the ordering and the ten lags of ``R_arm``), else 0;
  on the other-leaf rows only (0 on the current, previous and trunk rows):
  the familiarity curve's columns (the lead's decision C6, 2026-12-01). An
  arm never visited has 0 at every lag, so the curve carries it (there is no
  never-visited term);
- ``since_visit``, ``never``: the trials since the arm's well was last visited
  (``log``, clipped to 1 to 200 trials) and whether it
  was never visited in the session, on the other-leaf rows only (decided:
  Phase 6a, option B); ``never`` is read by no model term. An arm never
  visited so far still has a ``since_visit`` on its row: the log of the
  censored count (the port experiences so far plus one, as the event-arm
  table sets it), a stand-in that no model reads;
- ``oth_visited``: 1 on the other-leaf rows of an arm visited before in the
  session (``oth`` times ``1 - never``; the same rows as ``V_arm`` at lag 1),
  the ``by`` of the recency curve: the lead's decision C11 (2026-12-02), the
  recency curve acts on the visited other leaf arms only. On every other row
  the curve is zero, whatever ``since_visit`` holds there; a never-visited
  arm's level is the familiarity curve's (C6, every ``V_arm`` 0), and the
  recency counts (:func:`axis_counts`) count the visited arms only;
- ``len``: the log event duration less the median log duration over the
  cohort's events of both kinds (``L0``).

The reward on this visit (``C3``, ``C4``; the lead's decision C7,
2026-12-02, the rate series' steps B2 and B3): ``rew:cur`` is one
coefficient on :data:`REW_X_CUR` (``rew`` on the current arm's row), and
``s(t_arr, by = rew:cur)`` a curve over the time since arrival on the same
rows, on the arrival clock's log axis, basis and range
(``series_form.CLOCK_BASES``), its penalty chosen by REML at the animal (held
at a day). The curve is zero on every row with ``rew:cur`` 0 and sums to zero
over the unit's rows with ``rew:cur`` 1 (the current arm's row of each event
that starts in a rewarded visit at or after its pump onset, each event once).
So ``rew:cur`` is the mean reward effect over those rows, and the curve is
how the effect changes with time since arrival: the reward effect at a time
``t`` is the coefficient plus the curve there (the log odds ratio of the
current arm's share, rewarded against not, the other terms equal). A unit
with no row of ``rew:cur`` 1 leaves the curve out (``series_form.unit_keys``).

The unit step (:func:`unit_rows`): the clocks on the log axis, the value and
the uncertainty as their deviation within the event (each leaf row less the
mean of its event's leaf rows with a value; 0 on a trunk row, and on a leaf
row without a value: the event's mean, the neutral value, counted), so that
their slopes compare an event's leaf arms with each other only, per SD of
that deviation over the unit's leaf rows; and the length products. A missing
rule-change count gives no contribution of its curve (its ``by`` is 0 there).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.constants import STARTS_IN_WELL_VISIT
from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    count_visit_context,
    select_visit_context,
)
from continuum_swr_replay.analysis.regression.likelihoods import GroupedSoftmax
from continuum_swr_replay.analysis.regression.record import FitRecord
from continuum_swr_replay.analysis.regression.sessions import (
    SessionKey,
    UnitDesign,
    UnitNotFitted,
    fit_units,
)
from continuum_swr_replay.analysis.regression.support import require_tested_penalized
from continuum_swr_replay.analysis.regression.terms import (
    Category,
    Design,
    DesignCache,
    Slope,
    Smooth,
    Term,
    build_design,
    term_reads,
)
from continuum_swr_replay.data_loaders.constants import (
    ALL_ARMS,
    LEAF_ARMS,
    TRUNK_ARMS,
    WELL_ARMS,
    WELL_PATCH_MAPPING,
)
from continuum_swr_replay.tables.columns import require_columns
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS, unit_key

from ...behavior.covariates.history import prepare_port_experiences
from .. import declared_tests as dt
from .. import series_form as sf
from ..covariate_timing import assert_predictor_timing
from ..visit_covariates import (
    AFTER_PATCH_SWITCH,
    AFTER_RULE_CHANGE,
    SINCE_PATCH_SWITCH,
    SINCE_RULE_CHANGE,
    attach_visit_covariates,
    evidence_count,
)
from ..visit_design import TIME_TOLERANCE_S

__all__ = [
    "ROLES",
    "REFERENCE_ROLE",
    "assign_roles",
    "check_candidates",
    "session_rows",
    "ARM_REWARD_LAGS",
    "ARM_VISIT_LAGS",
    "arm_visit_lags",
    "AXIS_COUNTS",
    "RECENCY_GRID",
    "recency_grid_cells",
    "axis_counts",
    "BASE",
    "BASELINE",
    "BELIEF_SLOPES",
    "CLOCK_CURVES",
    "COUNT_CURVES",
    "REWARD_AXIS",
    "REWARD_EFFECT_KEY",
    "PER_DAY",
    "LEN_KEY",
    "LENGTH_ADJUSTED",
    "PREV_KEY",
    "PREV_TERM_KEYS",
    "PREV_OTHER",
    "PREV_OTHER_LAG",
    "PREV_SELF",
    "PREV_SELF_LAG",
    "PREVIOUS_EVENT_ADJUSTED",
    "SUPPLEMENTAL",
    "EVIDENCE_ARM",
    "EVIDENCE_VISITED",
    "EVIDENCE_VISITED_KEY",
    "VALUE_AXIS",
    "VALUE_SMOOTH_KEY",
    "VALUE_WITHIN_EVENT",
    "VARIANTS",
    "UNCERT_VISITED",
    "UNCERT_VISITED_SUFFIX",
    "UNCERTAINTY_VISITED",
    "UNCERTAINTY_VISITED_KEY",
    "WITHIN_EVENT_SLOPES",
    "EVENT_END",
    "EVENT_START",
    "MODELS",
    "ALL_MODELS",
    "READ_SLOPES",
    "TERMS",
    "ContentCohort",
    "ContentModel",
    "ContentSeriesFit",
    "FittedCohort",
    "fitted_cohort",
    "build_content_design",
    "reference_arms",
    "refuse_event_level_columns",
    "reference_log_duration",
    "content_rows",
    "fit_content_series",
    "length_adjusted",
    "model_term_pairs",
    "model_terms",
    "previous_event_shares",
    "leave_out_not_at_risk",
    "NOT_AT_RISK_LEFT_OUT",
    "OTH_VISITED",
    "event_columns",
    "unit_rows",
    "with_previous_events",
    "value_within_event",
    "within_event_deviation",
]

# --- The columns ------------------------------------------------------------

RESPONSE = "arm_fraction"
UNIT = "event_id"
ARM = "candidate_arm"
ROLE = "role"
KIND = "kind"
#: The arm roles, the reference first (module docstring).
ROLES: tuple[str, ...] = ("other_leaf", "current", "previous", "trunk")
REFERENCE_ROLE = "other_leaf"
VISIT = sf.UNIT

#: The event-level covariates of the rate series (their columns there).
REWARD = sf.REWARD
VISIT_REWARDED = sf.VISIT_REWARDED
ARRIVAL = sf.ARRIVAL
LEAVING = sf.LEAVING
TRIAL = sf.TRIAL
LOG_ARRIVAL = sf.LOG_ARRIVAL
LOG_LEAVING = sf.LOG_LEAVING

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
#: The uncertainty's deviation within the event over its visited other-leaf
#: rows (:data:`OTH_VISITED`; 0 on every other row), made by the unit step
#: for ``joint:unc-visited`` (:data:`UNCERTAINTY_VISITED`).
UNCERT_VISITED = "uncert_visited_arm"
#: The log evidence count of the belief about the arm's well, ``log(n + 1)``
#: with ``n`` from its mean and variance (``visit_covariates.evidence_count``),
#: on the visited other-leaf rows (:data:`OTH_VISITED`; NaN there where the
#: value or the variance is missing, 0 on every other row), made by
#: :func:`content_rows`; and its deviation within the event over those rows,
#: made by the unit step for ``joint:evidence``.
EVIDENCE_ARM = "log1p_evidence_count_candidate_arm"
EVIDENCE_VISITED = "evidence_visited_arm"
#: The value on the rows of ``joint:value-smooth``'s curve (the unit step
#: makes it, :func:`value_within_event`): the arm's value on a leaf row with
#: one, the mean of its event's leaf rows with a value on every other row.
VALUE_WITHIN_EVENT = "value_arm_within_event"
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
#: The event's start and end (s, the session's clock).
EVENT_START = "event_start_s"
EVENT_END = "event_end_s"
#: On each of an event's rows, the share that the visit's most recent earlier
#: event of the same kind (of the other kind) put on the row's arm, 0 with
#: none (:func:`previous_event_shares`).
PREV_SELF = "prev_self_arm"
PREV_OTHER = "prev_other_arm"
#: The time (s) from that earlier event's end to this event's start, NaN with
#: none; recorded, not modeled.
PREV_SELF_LAG = "prev_self_lag_s"
PREV_OTHER_LAG = "prev_other_lag_s"
#: 1 on the rows of an event whose visit has an earlier event of the kind
#: (the same kind, the other kind; the unit step makes them): the rows each
#: previous-event slope's support is counted on (``terms.Slope.support``).
PREV_HAS: dict[str, str] = {
    PREV_SELF: "prev_self_exists",
    PREV_OTHER: "prev_other_exists",
}
_PREV_LAG = {PREV_SELF: PREV_SELF_LAG, PREV_OTHER: PREV_OTHER_LAG}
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
_RECENCY_BASIS = (0.0, float(np.log(RECENCY_TRIALS[1])), 10)

#: Every model's baseline: the arm category, copied for each session.
BASELINE: tuple[str, ...] = (ARM,)
#: The categories whose coded levels are copied for each day in a fit of
#: several days (``build_design(..., per_day=...)``): the role levels, the
#: lead's decision R1 (2026-11-27; the animal's value the mean of its day
#: values).
PER_DAY: tuple[str, ...] = (ROLE,)

# --- The term keys -----------------------------------------------------------

ARM_SESSION_KEY = "arm:session"
ROLE_KEY = "role"
ARRIVAL_KEY = "s(t_arr, by = cur)"
REW_X_CUR_KEY = "rew:cur"
#: The reward-effect curve on the current arm (the rate series' B3).
REWARD_EFFECT_KEY = "s(t_arr, by = rew:cur)"
LEAVING_KEY = "s(t_leave, by = cur)"
FAMILIARITY_KEY = "s(log(k), by = V_arm:oth)"
HISTORY_KEY = "s(log(k), by = R_arm)"
VALUE_KEY = "value_arm"
RECENCY_KEY = "s(log(since_visit), by = visited:oth)"
DRIFT_KEY = "s(trial, by = cur)"
UNCERTAINTY_KEY = "uncert_arm"
#: The uncertainty slope on the visited other leaf arms only
#: (``joint:unc-visited``).
UNCERTAINTY_VISITED_KEY = "uncert_visited_arm"
#: The value as a smooth (``joint:value-smooth``) and the slope on the log
#: evidence count on the visited other leaf arms (``joint:evidence``): terms
#: of the variants only.
VALUE_SMOOTH_KEY = "s(value_arm)"
EVIDENCE_VISITED_KEY = "evidence_visited_arm"
PATCH_SWITCH_KEY = "s(since_patch_switch, by = left_patch)"
RULE_CHANGE_KEY = "s(since_rule_change, by = cur)"

#: The clock curves: each term's key and its clock column.
CLOCK_CURVES: tuple[tuple[str, str], ...] = (
    (ARRIVAL_KEY, ARRIVAL),
    (LEAVING_KEY, LEAVING),
)
#: The slopes on the arm's belief (leaf rows): each term's key and its column.
BELIEF_SLOPES: tuple[tuple[str, str], ...] = (
    (VALUE_KEY, VALUE_ARM),
    (UNCERTAINTY_KEY, UNCERT_ARM),
)
#: The slopes read as each row's deviation within its event (the unit step,
#: :func:`event_columns`): each term's key, its source column, its design
#: column, and the 0/1 column of the rows the deviation is taken over and the
#: slope acts on (the leaf rows, or the visited other-leaf rows).
WITHIN_EVENT_SLOPES: tuple[tuple[str, str, str, str], ...] = (
    (VALUE_KEY, VALUE_ARM, VALUE_ARM, LEAF),
    (UNCERTAINTY_KEY, UNCERT_ARM, UNCERT_ARM, LEAF),
    (UNCERTAINTY_VISITED_KEY, UNCERT_ARM, UNCERT_VISITED, OTH_VISITED),
    (EVIDENCE_VISITED_KEY, EVIDENCE_ARM, EVIDENCE_VISITED, OTH_VISITED),
)
#: The count curves: each term's key, its count column, and the column that
#: is 1 where it applies.
COUNT_CURVES: tuple[tuple[str, str, str], ...] = (
    (RULE_CHANGE_KEY, SINCE_RULE_CHANGE, RULE_CHANGE_APPLIES),
    (PATCH_SWITCH_KEY, SINCE_PATCH_SWITCH, PATCH_SWITCH_APPLIES),
)
#: The length terms of the length-adjusted variant (:func:`length_adjusted`).
LEN_KEY = ":len"
#: The suffix of the name of ``joint:prev`` (:data:`PREVIOUS_EVENT_ADJUSTED`).
PREV_KEY = ":prev"
#: The previous event's terms of ``joint:prev``, one key for each slope: the
#: same kind's and the other kind's (the held-out comparison reads each
#: adjusted for the other).
PREV_TERM_KEYS: dict[str, str] = {PREV_SELF: ":prev_self", PREV_OTHER: ":prev_other"}


def _indicator(column: str) -> Category:
    """A 0/1 column as the ``by`` of a term (not a term: its penalty is not
    read)."""
    return Category(column, (0, 1), 0, "none")


def _leaf_slope(column: str, settings: sf.VisitRateSettings) -> Slope:
    """One slope fitted on the leaf rows (the trunk rows carry no value), on
    the column's deviation within the event (:func:`unit_rows`), per SD of
    that deviation over the unit's leaf rows."""
    return Slope(column, settings.weak_log_penalty, by=_indicator(LEAF), levels=(1,))


#: Every term of the series, by its key (``series_form.TermDefinition``).
TERMS: dict[str, sf.TermDefinition] = {
    t.key: t
    for t in (
        sf.TermDefinition(
            ARM_SESSION_KEY,
            "one effect for each arm in each session (the arm category, copied "
            "per session; not penalized)",
            reads=(ARM,),
            build=lambda settings: [Category(ARM, ALL_ARMS, ALL_ARMS[0], "none")],
        ),
        sf.TermDefinition(
            ROLE_KEY,
            "the role levels: current and previous against another leaf arm "
            "(the trunk level is uncoded: on the trunk arms it is the arm "
            "effect itself); the weak penalty",
            reads=(ROLE,),
            build=lambda settings: [
                Category(
                    ROLE,
                    ROLES,
                    REFERENCE_ROLE,
                    settings.weak_log_penalty,
                    uncoded=("trunk",),
                )
            ],
        ),
        sf.TermDefinition(
            ARRIVAL_KEY,
            "a curve over time since the first poke-in on the current arm's row",
            reads=(ARRIVAL, CUR),
            build=lambda settings: [
                sf.clock_smooth(ARRIVAL, settings, by=_indicator(CUR), levels=(1,))
            ],
        ),
        sf.TermDefinition(
            REW_X_CUR_KEY,
            "this visit's outcome from the pump onset on, on the current arm's "
            "row (the weak penalty)",
            reads=(REW_X_CUR,),
            build=lambda settings: [Slope(REW_X_CUR, settings.weak_log_penalty)],
        ),
        sf.TermDefinition(
            REWARD_EFFECT_KEY,
            "the reward-effect curve on the current arm's row: how the reward "
            "effect changes with time since arrival (zero where rew:cur is 0, "
            "summing to zero over the unit's rows where rew:cur is 1)",
            reads=(ARRIVAL, REW_X_CUR),
            build=lambda settings: [
                sf.clock_smooth(
                    ARRIVAL, settings, by=_indicator(REW_X_CUR), levels=(1,)
                )
            ],
        ),
        sf.TermDefinition(
            LEAVING_KEY,
            "a curve over time until the final poke-out on the current arm's row",
            reads=(LEAVING, CUR),
            build=lambda settings: [
                sf.clock_smooth(LEAVING, settings, by=_indicator(CUR), levels=(1,))
            ],
            descriptive=True,
        ),
        sf.TermDefinition(
            FAMILIARITY_KEY,
            "a curve over the arm's own last ten earlier visits, on the "
            "other-leaf rows: whether the visit k back exists, lag 1 the most "
            "recent (the familiarity curve)",
            reads=ARM_VISIT_LAGS,
            build=lambda settings: [sf.lag_functional(ARM_VISIT_LAGS)],
        ),
        sf.TermDefinition(
            HISTORY_KEY,
            "a curve over the outcomes of the arm's own last ten earlier visits, "
            "lag 1 the most recent",
            reads=ARM_REWARD_LAGS,
            build=lambda settings: [sf.lag_functional(ARM_REWARD_LAGS)],
        ),
        sf.TermDefinition(
            VALUE_KEY,
            "the belief mean of the arm's well before the outcome (leaf rows; "
            "the weak penalty)",
            reads=(VALUE_ARM, LEAF),
            build=lambda settings: [_leaf_slope(VALUE_ARM, settings)],
        ),
        sf.TermDefinition(
            RECENCY_KEY,
            "a curve over log trials since the arm's well was last visited, on "
            "the other-leaf rows of the arms visited before (decision C11)",
            reads=(SINCE_VISIT, OTH_VISITED),
            build=lambda settings: [
                Smooth(
                    SINCE_VISIT,
                    *_RECENCY_BASIS,
                    sf.START_LOG_PENALTY,
                    by=_indicator(OTH_VISITED),
                    levels=(1,),
                )
            ],
        ),
        sf.TermDefinition(
            DRIFT_KEY,
            "a drift over the session on the current arm's row: a curve over "
            "the visit's place among the session's port experiences",
            reads=(TRIAL, CUR),
            build=lambda settings: [sf.drift_smooth(by=_indicator(CUR), levels=(1,))],
        ),
        sf.TermDefinition(
            UNCERTAINTY_KEY,
            "the belief variance of the arm's well before the outcome (leaf "
            "rows; the weak penalty)",
            reads=(UNCERT_ARM, LEAF),
            build=lambda settings: [_leaf_slope(UNCERT_ARM, settings)],
        ),
        sf.TermDefinition(
            UNCERTAINTY_VISITED_KEY,
            "the belief variance of the arm's well before the outcome, on the "
            "other-leaf rows of the arms visited before only, as its deviation "
            "within the event over those rows (the weak penalty; "
            "joint:unc-visited)",
            reads=(UNCERT_ARM, OTH_VISITED),
            build=lambda settings: [
                Slope(
                    UNCERT_VISITED,
                    settings.weak_log_penalty,
                    by=_indicator(OTH_VISITED),
                    levels=(1,),
                )
            ],
        ),
        sf.TermDefinition(
            VALUE_SMOOTH_KEY,
            "the belief mean of the arm's well before the outcome as a smooth "
            "(its penalty chosen by REML; the straight line is its limit), on "
            "the value of each leaf row and the event's mean value on every "
            "other row (joint:value-smooth)",
            reads=(VALUE_ARM, LEAF),
            build=lambda settings: [sf.value_smooth(VALUE_WITHIN_EVENT, settings)],
        ),
        sf.TermDefinition(
            EVIDENCE_VISITED_KEY,
            "the log evidence count of the belief about the arm's well, on the "
            "other-leaf rows of the arms visited before only, as its deviation "
            "within the event over those rows (the weak penalty; joint:evidence)",
            reads=(EVIDENCE_ARM, OTH_VISITED),
            build=lambda settings: [
                Slope(
                    EVIDENCE_VISITED,
                    settings.weak_log_penalty,
                    by=_indicator(OTH_VISITED),
                    levels=(1,),
                )
            ],
        ),
        sf.TermDefinition(
            PATCH_SWITCH_KEY,
            "a level and a curve over the visits since the patch switch, on the "
            "leaf arms of the patch just left",
            reads=(SINCE_PATCH_SWITCH, PATCH_SWITCH_APPLIES),
            build=lambda settings: sf.count_smooth(
                SINCE_PATCH_SWITCH, PATCH_SWITCH_APPLIES, settings
            ),
        ),
        sf.TermDefinition(
            RULE_CHANGE_KEY,
            "a level and a curve over the trials since the reward rule changed, "
            "on the current arm's row",
            reads=(SINCE_RULE_CHANGE, RULE_CHANGE_APPLIES),
            build=lambda settings: sf.count_smooth(
                SINCE_RULE_CHANGE, RULE_CHANGE_APPLIES, settings
            ),
        ),
    )
}

#: The simple coefficients that are read, each with the weak penalty: the
#: columns of the slopes (a role level is read from the role category).
READ_SLOPES: tuple[str, ...] = (
    REW_X_CUR,
    VALUE_ARM,
    UNCERT_ARM,
    UNCERT_VISITED,
    EVIDENCE_VISITED,
    *(applies for _, _, applies in COUNT_CURVES),
    PREV_SELF,
    PREV_OTHER,
)


def _length_product(column: str) -> str:
    """The column of a read slope's column times ``len``."""
    return f"{column}_x_{LEN}"


# --- The table of models -------------------------------------------------------


@dataclass(frozen=True)
class ContentModel(sf.BaseSeriesModel):
    """One model of the content series (``series_form.BaseSeriesModel``:
    name, layer, question, terms, parent), its terms keys of :data:`TERMS`
    (and :data:`LEN_KEY`), ``arm:session`` first."""

    def __post_init__(self) -> None:
        super().__post_init__()
        # the keys in the order ``model_term_pairs`` builds their terms: the
        # table's terms, then the previous event's (in :data:`PREV_TERM_KEYS`
        # order), then the length terms (pinned by the rows' tests; no reader
        # needs it since the pairs name each term's key)
        prev = [k for k in PREV_TERM_KEYS.values() if k in self.terms]
        table = [k for k in self.terms if k not in (*prev, LEN_KEY)]
        order = [*table, *prev, *([LEN_KEY] if LEN_KEY in self.terms else [])]
        if list(self.terms) != order:
            raise ValueError(
                f"{self.name}: the terms must be in the order of the table's "
                f"terms, then {list(PREV_TERM_KEYS.values())} (those present), "
                f"then {LEN_KEY!r}: {self.terms}"
            )

    def known_terms(self) -> set[str]:
        return {*TERMS, LEN_KEY, *PREV_TERM_KEYS.values()}

    def first_term(self) -> str:
        return ARM_SESSION_KEY


_BASE_STEPS = (
    ("C0", ARM_SESSION_KEY, "Which arms does content favor in each session?"),
    (
        "C1",
        ROLE_KEY,
        "Is the current arm, or the arm just visited, represented more than "
        "another arm?",
    ),
    ("C2", ARRIVAL_KEY, "Does the current arm's share change over the visit?"),
    (
        "C3",
        REW_X_CUR_KEY,
        "Does a reward on this visit change the current arm's share?",
    ),
    (
        "C4",
        REWARD_EFFECT_KEY,
        "Does the reward effect on the current arm change with time since arrival?",
    ),
    ("C5", LEAVING_KEY, "Does the current arm's share change before leaving?"),
    (
        "C6",
        FAMILIARITY_KEY,
        "Is another arm represented more when the animal has visited it "
        "recently and often?",
    ),
)

#: The base model: the last step of the base.
BASE = "C6"

_QUESTIONS = (
    (
        "Q-history",
        (HISTORY_KEY,),
        "Is an arm represented less after it paid on its recent visits?",
        BASE,
    ),
    (
        "Q-value",
        (VALUE_KEY,),
        "Is an arm the animal expects to pay represented more or less?",
        BASE,
    ),
    (
        "Q-recency",
        (RECENCY_KEY,),
        "Is an arm represented more when it has not been visited for long?",
        BASE,
    ),
    (
        "Q-drift",
        (DRIFT_KEY,),
        "Does the current arm's share change slowly over the session?",
        BASE,
    ),
    (
        "Q-uncertainty",
        (DRIFT_KEY, UNCERTAINTY_KEY),
        "Is an arm the animal is unsure about represented more?",
        "Q-drift",
    ),
    (
        "Q-patch-switch",
        (PATCH_SWITCH_KEY,),
        "After a move to a new patch, are the arms of the patch just left "
        "represented more, and for how long?",
        BASE,
    ),
    (
        "Q-rule-change",
        (RULE_CHANGE_KEY,),
        "After the reward rule changes, does content move away from the current arm?",
        BASE,
    ),
)


#: The question models whose own terms the joint model does not have (the
#: lead's decision of 2026-12-03, as the rate series'): in the behavior model
#: the uncertainty is ``value (1 - value) / (n + 1)``, ``n`` the evidence
#: count. ``Q-uncertainty`` stays (against ``Q-drift``); the joint model with
#: the uncertainty slope is ``joint:unc`` (:data:`VARIANTS`).
SUPPLEMENTAL: tuple[str, ...] = ("Q-uncertainty",)

#: The models of the series, by name, in the order of the layers.
MODELS: dict[str, ContentModel] = sf.series_models(
    ContentModel,
    _BASE_STEPS,
    BASE,
    _QUESTIONS,
    "What is each effect with every other term in the model?",
    supplemental=SUPPLEMENTAL,
)


def _model(model: str | ContentModel) -> ContentModel:
    """A model given by name (of :data:`ALL_MODELS`) or given whole."""
    if isinstance(model, ContentModel):
        return model
    if model not in ALL_MODELS:
        raise ValueError(f"model must be one of {list(ALL_MODELS)}: {model!r}")
    return ALL_MODELS[model]


def length_adjusted(model: str | ContentModel) -> ContentModel:
    """A model's length-adjusted variant: its terms and :data:`LEN_KEY`, named
    ``"<name>:len"``, its parent the model itself.

    The length terms (:func:`_length_terms`) are ``len`` on the rows of each
    coded role (current, previous; and the trunk, not penalized) and the
    product of each read slope with ``len``, each a plain column (not
    centered), so that at ``len = 0`` they are zero and every reading of the
    model is read there.

    Raises
    ------
    ValueError
        For a model with no role level and no read slope (``C0``): its
        variant would be the model itself.
    """
    spec = _model(model)
    if ROLE_KEY not in spec.terms:
        raise ValueError(
            f"{spec.name} has no role level and no slope: its length-adjusted "
            "variant is the model itself"
        )
    return ContentModel(
        f"{spec.name}{LEN_KEY}",
        spec.layer,
        spec.question,
        (*spec.terms, LEN_KEY),
        spec.name,
    )


#: The length-adjusted variant of every model with a role level, by the
#: model's name.
LENGTH_ADJUSTED: dict[str, ContentModel] = {
    name: length_adjusted(spec)
    for name, spec in MODELS.items()
    if ROLE_KEY in spec.terms
}


#: The alternative full model with the previous event's terms (decision C8),
#: by its parent's name: ``joint:prev``, ``joint``'s terms and
#: :data:`PREV_TERM_KEYS` (the slopes on :data:`PREV_SELF` and
#: :data:`PREV_OTHER`, each with the weak penalty), its parent ``joint``. Each
#: slope, per raw unit, is the log share ratio of an arm that held all of the
#: previous event's content against one that held none (positive: events
#: repeat an arm; negative: they avoid it).
#:
#: Each is a plain slope: its design column is the share divided by its SD
#: over the unit's rows (a row with no share stays 0), and per raw unit (the
#: coefficient over that SD) it is the reading above. Only its support is
#: stated (``terms.Slope.support``, :data:`PREV_HAS`): the median split of the
#: default rule is 0 here (most arms held nothing of the previous event) and
#: never passes, so the rule counts the events that have an earlier event of
#: the kind, and among their rows those of arms that held none of it and those
#: of arms that held a share; both must reach the rule's minimum.
PREVIOUS_EVENT_ADJUSTED: dict[str, ContentModel] = {
    "joint": sf.variant(
        MODELS["joint"],
        PREV_KEY,
        "Does an event repeat the arms of the visit's earlier events, and does "
        "a main reading move when they are in the model?",
        (*MODELS["joint"].terms, *PREV_TERM_KEYS.values()),
    )
}

#: The suffix of the name of ``joint:unc-visited`` (:data:`UNCERTAINTY_VISITED`).
UNCERT_VISITED_SUFFIX = ":unc-visited"

#: The variants of the joint model (``series_form.variant``, the lead's
#: decision of 2026-12-03; the rate series has the first, third and fourth),
#: alternative models compared against it (``content_series_comparison``),
#: not models of :data:`MODELS`, by name:
#:
#: - ``joint:unc``: the joint model with the uncertainty slope on every leaf
#:   row (:data:`UNCERTAINTY_KEY`), in its place among the questions' terms:
#:   the joint model as it was before the decision, term for term.
#: - ``joint:unc-visited``: the joint model and the uncertainty slope on the
#:   visited other leaf arms only (:data:`UNCERTAINTY_VISITED_KEY`,
#:   :data:`OTH_VISITED`, the rows the recency curve acts on, decision C11),
#:   on the uncertainty's deviation within the event over those rows, per SD
#:   of that deviation over the unit's visited other-leaf rows; nothing on the
#:   current, previous, never-visited or trunk rows. Read as
#:   ``uncert_visited_arm``: the test of whether the uncertainty adds anything
#:   beyond the trials since an arm's last visit and its earlier visits. Why
#:   no residual covariate: on a visited other arm the uncertainty is close to
#:   a function of the trials since its last visit and of its number of
#:   earlier visits; the model holds a flexible recency curve and the
#:   familiarity curve on the same rows, so the slope of the uncertainty there
#:   is already the effect of its part that recency and the visit count do not
#:   carry, and a covariate made of its residual on the two would give the
#:   same test.
#: - ``joint:value-smooth``: the straight-line value slope replaced, in its
#:   place, by a smooth of the value (:data:`VALUE_SMOOTH_KEY`) on
#:   :data:`VALUE_WITHIN_EVENT` (each leaf row's value, the event's mean value
#:   on every other row): with a straight line the event's mean cancels in the
#:   softmax, so the straight-line value slope (on the value's deviation within
#:   the event) is the smooth's limit.
#: - ``joint:evidence``: the joint model and a slope on the log evidence count
#:   on the visited other leaf arms (:data:`EVIDENCE_VISITED_KEY`, the rows of
#:   ``joint:unc-visited``'s slope), on its deviation within the event over
#:   those rows.
VARIANTS: dict[str, ContentModel] = {
    m.name: m
    for m in (
        sf.variant(
            MODELS["joint"],
            sf.UNCERTAINTY_SUFFIX,
            "Is an arm the animal is unsure about represented more, with every "
            "other term in the model?",
            # every question's terms, none left out: the joint model's terms
            # before the decision, in their order
            sf.joint_terms(MODELS[BASE].terms, _QUESTIONS),
        ),
        sf.variant(
            MODELS["joint"],
            UNCERT_VISITED_SUFFIX,
            "Is an arm the animal is unsure about represented more, beyond the "
            "trials since its last visit and its earlier visits, among the visited "
            "other arms?",
            (*MODELS["joint"].terms, UNCERTAINTY_VISITED_KEY),
        ),
        sf.variant(
            MODELS["joint"],
            sf.VALUE_SMOOTH_SUFFIX,
            "Does the value's effect bend (an inverted U, the shape of value "
            "(1 - value), among others), with every other term in the model?",
            [VALUE_SMOOTH_KEY if t == VALUE_KEY else t for t in MODELS["joint"].terms],
        ),
        sf.variant(
            MODELS["joint"],
            sf.EVIDENCE_SUFFIX,
            "Is a visited other arm represented more or less when the belief "
            "about it rests on more outcomes, with every other term in the "
            "model?",
            (*MODELS["joint"].terms, EVIDENCE_VISITED_KEY),
        ),
    )
}

#: ``joint:unc-visited`` by its parent's name (:data:`VARIANTS`).
UNCERTAINTY_VISITED: dict[str, ContentModel] = {
    "joint": VARIANTS[f"joint{UNCERT_VISITED_SUFFIX}"]
}

#: Every model by name: :data:`MODELS`, :data:`LENGTH_ADJUSTED`,
#: :data:`PREVIOUS_EVENT_ADJUSTED`, :data:`VARIANTS`.
ALL_MODELS: dict[str, ContentModel] = {
    **MODELS,
    **{m.name: m for m in LENGTH_ADJUSTED.values()},
    **{m.name: m for m in PREVIOUS_EVENT_ADJUSTED.values()},
    **VARIANTS,
}


def _previous_event_columns(spec: ContentModel) -> list[str]:
    """The previous event's slopes a model has (:data:`PREV_TERM_KEYS`)."""
    return [c for c, key in PREV_TERM_KEYS.items() if key in spec.terms]


def _length_terms(built: Sequence[Term], settings: sf.VisitRateSettings) -> list[Term]:
    """The length terms of a model whose other terms are ``built``: ``len`` on
    the current and the previous role's rows (the weak penalty) and on the
    trunk rows (not penalized: the trunk level itself is the arm effect), and
    each read slope's column times ``len`` (the weak penalty)."""
    weak = settings.weak_log_penalty
    out: list[Term] = [
        Slope(LEN_X_ROLE["current"], weak),
        Slope(LEN_X_ROLE["previous"], weak),
        Slope(LEN_X_ROLE["trunk"], "none"),
    ]
    read = [t.column for t in built if isinstance(t, Slope) and t.column in READ_SLOPES]
    out += [Slope(_length_product(c), weak) for c in dict.fromkeys(read)]
    return out


def model_term_pairs(
    model: str | ContentModel, settings: sf.VisitRateSettings
) -> list[tuple[str, Term]]:
    """A model's regression terms, each with the key of the model's term that
    builds it: :data:`TERMS` of each key, in order, then the previous event's
    slopes (:data:`PREV_TERM_KEYS`, in its order), then the length terms
    (:data:`LEN_KEY`); a curve of ``settings.held_log_penalties`` at its
    held log penalty and one of ``settings.start_log_penalties`` at its
    start.

    Raises
    ------
    ValueError
        If a held or start penalty names no curve of the model.
    """
    spec = _model(model)
    keys: list[str] = []
    out: list[Term] = []
    for key in spec.terms:
        if key not in (LEN_KEY, *PREV_TERM_KEYS.values()):
            built = TERMS[key].build(settings)
            keys += [key] * len(built)
            out += built
    for c in _previous_event_columns(spec):
        keys.append(PREV_TERM_KEYS[c])
        out.append(Slope(c, settings.weak_log_penalty, support=PREV_HAS[c]))
    if LEN_KEY in spec.terms:
        length = _length_terms(out, settings)
        keys += [LEN_KEY] * len(length)
        out += length
    return list(zip(keys, sf.with_given_penalties(out, settings), strict=True))


def model_terms(
    model: str | ContentModel, settings: sf.VisitRateSettings
) -> list[Term]:
    """A model's regression terms (:func:`model_term_pairs` without the
    keys)."""
    return [t for _, t in model_term_pairs(model, settings)]


#: The columns of the read slopes (besides the role levels): the read slopes,
#: their length products, the current and previous role's length levels.
_READ_COLUMNS = frozenset(
    (
        *READ_SLOPES,
        *(_length_product(c) for c in READ_SLOPES),
        LEN_X_ROLE["current"],
        LEN_X_ROLE["previous"],
    )
)


def _require_weak_penalty(design: Design) -> None:
    """Every read coefficient that the design has carries a penalty: the role
    levels, the read slopes and their length products."""
    read = [
        t.name
        for t in design.terms
        if t.term == ROLE or (t.kind != "smooth" and t.covariate in _READ_COLUMNS)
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
        The design's pieces built before (``terms.DesignCache``).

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
) -> Design:
    """A model's design on the rows given (one unit's rows after
    :func:`unit_rows`, with :data:`UNIT`): no intercept (the grouped softmax
    sees none), the arm category the baseline (copied per session in a fit of
    several), the role levels per day (:data:`PER_DAY`; copied for each day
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
    ``cache`` (``terms.DesignCache``): the pieces of designs built before,
    read again where they are the same (the design is the same, to the bit)."""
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
        terms, rows, intercept=False, baseline=BASELINE, per_day=per_day, cache=cache
    )
    if references:
        design = design.with_baseline_references(ARM, references)
    _require_weak_penalty(design)
    refuse_event_level_columns(design, rows, cache)
    return design


# --- The rows ------------------------------------------------------------------


def assign_roles(
    candidate_arm: np.ndarray, current_arm: np.ndarray, previous_arm: np.ndarray
) -> np.ndarray:
    """Each candidate row's role (module docstring).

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
        every covariate (module docstring). A value or uncertainty missing on
        a leaf row is NaN (the unit step fills it); a missing count of the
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
    "event_start_s",
    "event_duration_s",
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
    experiences (module docstring), on ``table``'s index.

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
    """The cohort rows of the content series (module docstring).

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
        The ``visit_context`` labels kept (``select_visit_context``).
    reference_log_duration : float, optional
        ``L0``, when the rows given are part of a larger cohort (one animal's
        of a run): :func:`reference_log_duration` of the whole cohort's
        table. Default: that of ``event_arm_table``.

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
    table = select_visit_context(event_arm_table, contexts)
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
            EVENT_START: table["event_start_s"].to_numpy(dtype=float),
            EVENT_END: (table["event_start_s"] + table["event_duration_s"]).to_numpy(
                dtype=float
            ),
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
    for _, column in BELIEF_SLOPES:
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
        _median_log_duration(table)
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
            "value_missing": _missing_counts(rows, of_kind & leaf, VALUE_ARM),
            "uncertainty_missing": _missing_counts(rows, of_kind & leaf, UNCERT_ARM),
            "rule_change_missing_events": int(
                rows.loc[of_kind & ~known, UNIT].nunique()
            ),
        }
    return ContentCohort(rows, counts, reference)


def previous_event_shares(rows: pd.DataFrame) -> pd.DataFrame:
    """Each row's share of its arm in the visit's most recent earlier event
    of the same kind and of the other kind.

    An earlier event ended at or before this event's start; events of one
    visit must not overlap (non-local events do not), whatever their kinds.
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
        end to this event's start; NaN with none).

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
    earlier event of its visit.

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
    kinds: Sequence[str] = dt.KINDS,
    reference_log_duration: float | None = None,
    draw: Callable[[str, dict[SessionKey, pd.DataFrame]], dict] | None = None,
) -> FittedCohort:
    """The rows the content series fits, from the tables: the cohort rows
    (:func:`content_rows`); each kind's rows, drawn by ``draw`` when given
    (a simulated response); the previous event's columns from both kinds'
    events of each session (:func:`with_previous_events`, every event of the
    visits, those left out next included); then, for each kind of
    ``kinds``, without the events whose start the rate design does not
    count (:func:`leave_out_not_at_risk`).

    Parameters
    ----------
    event_arm_table, port_experiences, visits
        As :func:`content_rows`.
    not_at_risk : callable
        ``(session key, kind) -> the starts the rate design does not count``
        (``visit_cohort.not_at_risk_starts``), for each session of a kind's
        rows.
    kinds : sequence of str
        The kinds whose fitted rows are returned (of ``KINDS``).
    reference_log_duration : float, optional
        As :func:`content_rows`.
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
    by_kind = {}
    for kind in dt.KINDS:
        rows = cohort.kind_rows(kind)
        by_kind[kind] = draw(kind, rows) if draw is not None and rows else rows
    # every event is an earlier event of its visit, those left out below too
    by_kind = with_previous_events(by_kind)
    fitted, left_out = {}, {}
    for kind in kinds:
        fitted[kind], left_out[kind] = leave_out_not_at_risk(
            by_kind[kind], {key: not_at_risk(key, kind) for key in by_kind[kind]}
        )
    return FittedCohort(cohort, fitted, left_out)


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


def _missing_counts(rows: pd.DataFrame, where: np.ndarray, column: str) -> dict:
    """The rows of ``where`` with ``column`` missing and their events."""
    missing = where & rows[column].isna().to_numpy()
    return {
        "rows": int(missing.sum()),
        "events": int(rows.loc[missing, UNIT].nunique()),
    }


# --- The unit step -------------------------------------------------------------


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


def event_columns(
    rows: pd.DataFrame,
    model: str | ContentModel,
    settings: sf.VisitRateSettings,
) -> pd.DataFrame:
    """One session's rows with the columns of the unit step that depend on a
    row and its event only, for a model (a copy): the clocks on the series'
    log axis; for a previous event's term, whether the row's event has an earlier
    event of each kind (:data:`PREV_HAS`); for a model that reads the value
    or the uncertainty, the column replaced by its deviation within the event
    (:func:`within_event_deviation`), and for ``joint:unc-visited``
    :data:`UNCERT_VISITED`, the uncertainty's deviation over the visited
    other-leaf rows (for ``joint:evidence`` :data:`EVIDENCE_VISITED`, the log
    evidence count's; :data:`WITHIN_EVENT_SLOPES`); for
    ``joint:value-smooth`` :data:`VALUE_WITHIN_EVENT`
    (:func:`value_within_event`); for the length-adjusted variant, each
    read slope's column times ``len``. They use no constant of the unit, so
    held-out rows get them as the training rows do (the design's own
    constants, its centering and scales, come from the training rows)."""
    spec = _model(model)
    out = rows.copy()
    out[LOG_ARRIVAL] = settings.axis(out[ARRIVAL].to_numpy(dtype=float))
    if _previous_event_columns(spec):
        for column, has in PREV_HAS.items():
            out[has] = out[_PREV_LAG[column]].notna().to_numpy(dtype=float)
    out[LOG_LEAVING] = settings.axis(out[LEAVING].to_numpy(dtype=float))
    for key, source, column, where in WITHIN_EVENT_SLOPES:
        if key in spec.terms:
            out[column] = within_event_deviation(rows, source, where)
    if VALUE_SMOOTH_KEY in spec.terms:
        out[VALUE_WITHIN_EVENT] = value_within_event(rows)
    if LEN_KEY in spec.terms:
        for column in READ_SLOPES:
            if column in out:
                out[_length_product(column)] = out[column] * out[LEN]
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
    without a value counted); for the length-adjusted variant, each read
    slope's column times ``len``.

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
    spec = _model(model)
    if _previous_event_columns(spec):
        for key, rows in sessions.items():
            if not {PREV_SELF, PREV_OTHER} <= set(rows.columns):
                raise ValueError(
                    f"session {'/'.join(key)} has no previous event's columns: "
                    "make them from both kinds' shares (with_previous_events)"
                )
    out = {key: event_columns(rows, spec, settings) for key, rows in sessions.items()}
    reads = set(spec.terms)
    scale, filled = {}, {}
    pooled = pd.concat(list(sessions.values()), ignore_index=True)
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
        filled[column] = _missing_counts(pooled, on, source)
    if VALUE_SMOOTH_KEY in reads:
        leaf = pooled[LEAF].to_numpy() == 1
        if pooled.loc[leaf, VALUE_ARM].dropna().nunique() < 2:
            raise UnitNotFitted(
                f"constant_covariate: {VALUE_ARM} has fewer than two values on the "
                f"rows of {LEAF} in the unit"
            )
        filled[VALUE_WITHIN_EVENT] = _missing_counts(pooled, leaf, VALUE_ARM)
    return out, {"covariate_scale": scale, "neutral_filled": filled}


#: The rules by which a unit's design leaves a term out
#: (``series_form.unit_keys``): a count curve, or the reward-effect curve,
#: leaves a unit with no row where it applies (it can be centered on no row).
_UNIT_KEY_RULES: tuple[tuple[str, str, str], ...] = (
    (REWARD_EFFECT_KEY, REW_X_CUR, "the unit has no row of rew:cur 1"),
    *(
        (key, applies, "the unit has no row where the curve applies")
        for key, _, applies in COUNT_CURVES
    ),
)


# --- The counts along the curves' axes ---------------------------------------------

#: The points of the recency curve (trials since the arm's last visit): a
#: visited other-leaf arm is at least 3 trials since its last visit (the
#: current arm is 1, the previous arm 2), so the cell of 2 holds no row the
#: curve acts on (only a never-visited arm's stand-in can be 2; decision C11).
RECENCY_GRID: tuple[int, ...] = (2, 3, 4, 6, 8, 11, 16, 23, 32, 45, 64, 100, 141, 200)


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
#: The axis of the reward-effect curve's counts: the arrival clock's cells on
#: the current arm's rows, by reward state (``series_form.STATES``).
REWARD_AXIS = "time_since_arrival_by_reward"
#: The axis of the value curve's counts (``joint:value-smooth``): the value's
#: cells (``series_form.value_cells``) on the leaf rows.
VALUE_AXIS = "value"


def _state_cells(
    sessions: Sequence[pd.DataFrame], points: np.ndarray, edges: np.ndarray
) -> dict:
    """The events and current-arm rows of each arrival cell in each reward
    state (``series_form.STATES``: ``events_<state>``, ``rows_<state>``); a
    current-arm row is one event, so the two counts are equal."""
    n = points.size
    out: dict = {"grid": points.tolist(), "edges": edges.tolist()}
    counts = {state: np.zeros(n, dtype=int) for state in sf.STATES}
    for part in sessions:
        on = part[part[CUR] == 1]
        if not len(on):
            continue
        cell = sf.cell_index(on[ARRIVAL].to_numpy(dtype=float), edges, name=ARRIVAL)
        state = sf.state_index(on)
        for k, name in enumerate(sf.STATES):
            counts[name] += np.bincount(cell[state == k], minlength=n)
    for name, values in counts.items():
        out[f"events_{name}"] = values.tolist()
        out[f"rows_{name}"] = values.tolist()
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

    The cells: a clock's (``series_form.clock_cells``) on the current arm's
    rows; for the reward-effect curve (axis :data:`REWARD_AXIS`), the
    arrival clock's on the current arm's rows in each reward state
    (``events_<state>``, ``rows_<state>`` of ``series_form.STATES``); the visit index's (``series_form.drift_grid``, each cell from a
    point to the next) on the current arm's rows; at each lag ``k``, the rows
    whose arm has a visit ``k`` back (``R_arm`` at ``k`` not 0), and for the
    familiarity curve (axis ``"familiarity_lag"``) the other-leaf rows whose
    arm has a visit ``k`` back (``V_arm`` at ``k`` 1); the recency
    grid's (:data:`RECENCY_GRID`, edges half way between points on the log
    axis) on the other-leaf rows of an arm visited before (:data:`OTH_VISITED`,
    the rows the recency curve acts on);
    a count's
    (``series_form.COUNT_GRID``) on the rows where its curve applies; for the
    value as a smooth (axis :data:`VALUE_AXIS`), the value's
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
        Axis (a clock column, ``TRIAL``, ``"lag"``, ``"familiarity_lag"``,
        ``"trials_since_last_visit"``, :data:`VALUE_AXIS` or a count column) ->
        ``{"grid", "edges", "events", "rows"}`` (for :data:`REWARD_AXIS`
        the events and rows of each state in place of ``events`` and
        ``rows``), one entry per grid point, JSON-ready.
    """
    terms = set(_model(model).terms)
    out: dict[str, dict] = {}
    for key, clock in CLOCK_CURVES:
        if key in terms:
            points, edges = sf.clock_cells(clock, settings)
            out[clock] = _cells(
                sessions,
                CUR,
                lambda r, c=clock: r[c].to_numpy(dtype=float),
                points,
                edges,
                clock,
            )
    if REWARD_EFFECT_KEY in terms:
        points, edges = sf.clock_cells(ARRIVAL, settings)
        out[REWARD_AXIS] = _state_cells(sessions, points, edges)
    if DRIFT_KEY in terms:
        grid, edges = sf.drift_cells()
        out[TRIAL] = _cells(
            sessions,
            CUR,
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
            OTH_VISITED,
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
    for key, count, applies in COUNT_CURVES:
        if key in terms:
            edges = np.asarray(sf.COUNT_GRID, dtype=float)
            out[count] = _cells(
                sessions,
                applies,
                lambda r, c=count: r[c].to_numpy(dtype=float),
                edges[:-1],
                edges,
                count,
            )
    return out


# --- The fit -------------------------------------------------------------------


class ContentSeriesFit(NamedTuple):
    """One model's fit of one kind over a set of sessions, in the form of
    ``visit_rate.VisitRateFit`` (so that the rate series' readings over units
    read its tables).

    Attributes
    ----------
    spec : ContentModel
    kind : str
    settings : VisitRateSettings
    designs : dict of tuple to Design or None
        Each unit's design, by the unit's key; None for a unit not fitted.
    records : list of FitRecord
        One per unit, its ``model_settings`` naming the model, its terms, the
        terms left out, the penalty rule, the animal fit held from, the weak
        prior SD, the unit step's ``covariate_scale``, and whether the role
        levels are per day (:data:`PER_DAY`); its
        ``cohort_counts`` the unit step's ``neutral_filled``.
    animal_fit : ContentSeriesFit or None
        At a day or a session, the animal fit whose penalties the units hold.
    """

    spec: ContentModel
    kind: str
    settings: sf.VisitRateSettings
    designs: dict[tuple, Design | None]
    records: list[FitRecord]
    animal_fit: ContentSeriesFit | None = None

    @property
    def model(self) -> str:
        """The model's name."""
        return self.spec.name

    def design_of(self, record: FitRecord) -> Design | None:
        """The design of a record's unit (None for a unit not fitted)."""
        return self.designs[record.unit_key]


def _curve_names(spec: ContentModel, settings: sf.VisitRateSettings) -> tuple:
    return sf.curve_terms(model_terms(spec, settings))


def fit_content_series(
    sessions: Mapping[SessionKey, pd.DataFrame],
    *,
    model: str | ContentModel,
    kind: str,
    settings: sf.VisitRateSettings,
    animal_fit: ContentSeriesFit | None = None,
    table_sha256: Mapping[str, str] | None = None,
    collinearity: bool = True,
    count_axes: bool = True,
) -> ContentSeriesFit:
    """Fit one model of one kind in every unit of the sessions given.

    For each unit of ``settings.fit_by`` the rows are prepared
    (:func:`unit_rows`) and the design built on them
    (:func:`build_content_design`; a count curve with no row where it
    applies, and the reward-effect curve in a unit with no rewarded
    current-arm row (``rew:cur`` 1), is left out of the unit's design, with
    the reason). The loop over the
    units, each unit's fit (grouped softmax, one event per group) and the
    penalty rule are the shared fitter's (``sessions.fit_units``), each
    session with its own arm effects. At a day or a session the curves'
    penalties are held at the values the unit's animal fit chose
    (``animal_fit``, or fitted here first on the same sessions).

    Parameters
    ----------
    sessions : mapping of (animal, session_date, epoch) to pd.DataFrame
        Each session's rows of ``kind`` (:meth:`ContentCohort.kind_rows`).
    model : str or ContentModel
    kind : {"SWR", "No SWR"}
    settings : VisitRateSettings
        The rate series' settings: the weak prior SD, the clocks' axis
        constant, the unit of the fit, held and start penalties.
    animal_fit : ContentSeriesFit, optional
    table_sha256 : mapping, optional
        Recorded.
    collinearity : bool
        As ``sessions.fit_units``.
    count_axes : bool
        Whether each unit's record carries :func:`axis_counts` (its
        ``cohort_counts``, :data:`AXIS_COUNTS`; an empty dict without). A fit
        whose curves' counts are not read may skip them.

    Returns
    -------
    ContentSeriesFit

    Raises
    ------
    ValueError
        If a session holds rows of another kind, or ``animal_fit`` is of
        another model, kind or settings.
    """
    spec = _model(model)
    if kind not in dt.KINDS:
        raise ValueError(f"kind must be one of {dt.KINDS}: {kind!r}")
    for key, rows in sessions.items():
        if not (rows[KIND] == kind).all():
            raise ValueError(f"session {'/'.join(key)} holds rows of another kind")
    animal_fit = sf.resolve_animal_fit(
        animal_fit,
        spec,
        kind,
        settings,
        lambda animal_settings: fit_content_series(
            sessions,
            model=spec,
            kind=kind,
            settings=animal_settings,
            table_sha256=table_sha256,
            collinearity=collinearity,
            count_axes=count_axes,
        ),
    )
    plain = settings.plain()
    # one cache for this call: the event-level check and each unit's fit read
    # each design column once
    cache = DesignCache()
    built: dict[tuple, tuple[dict, dict]] = {}

    def unit_design(own: Mapping[SessionKey, pd.DataFrame]) -> UnitDesign:
        unit = unit_key(next(iter(own)), settings.fit_by)
        built[unit] = ({}, {})
        own, prepared = unit_rows(own, spec, settings)
        keys, left = sf.unit_keys(spec, list(own.values()), _UNIT_KEY_RULES)
        if count_axes:
            prepared[AXIS_COUNTS] = axis_counts(list(own.values()), spec, settings)
        built[unit] = (prepared, left)
        reduced = replace(spec, terms=keys)
        reads = [*term_reads(model_terms(reduced, plain)), UNIT]
        on = pd.concat([rows[reads] for rows in own.values()], ignore_index=True)
        references = reference_arms(own)
        return UnitDesign(
            build_content_design(reduced, on, plain, references, cache), own
        )

    fits = fit_units(
        unit_design,
        sessions,
        GroupedSoftmax(),
        model=spec.name,
        kind=kind,
        response=RESPONSE,
        unit=UNIT,
        table_sha256=dict(table_sha256 or {}),
        fit_by=settings.fit_by,
        reml_terms=_curve_names(spec, plain),
        held_log_penalties=settings.held_log_penalties,
        start_log_penalties=settings.start_log_penalties,
        penalties_from=None if animal_fit is None else animal_fit.records,
        cache=cache,
        collinearity=collinearity,
    )
    designs, records = {}, []
    for fit in fits:
        record = fit.record
        prepared, left = built.get(record.unit_key, ({}, {}))
        record = replace(
            record,
            cohort_counts={
                **record.cohort_counts,
                "neutral_filled": prepared.get("neutral_filled", {}),
                AXIS_COUNTS: prepared.get(AXIS_COUNTS, {}),
            },
            model_settings={
                **sf.model_settings(
                    spec,
                    settings,
                    left=left,
                    from_animal=fit.held_from,
                    start=fit.start,
                    covariate_scale=prepared.get("covariate_scale", {}),
                ),
                "role_levels_per_day": ROLE in PER_DAY,
            },
        )
        designs[record.unit_key] = fit.design
        records.append(record)
    return ContentSeriesFit(spec, kind, settings, designs, records, animal_fit)
