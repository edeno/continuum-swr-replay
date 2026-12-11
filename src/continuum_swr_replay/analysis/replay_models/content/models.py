"""The content series: which arms a non-local event represents, one model for each question.

The content models in the rate series' form (``rate.models``). The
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
construction. The validation (``simulation``, whose noise and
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
event of the same visit (:func:`design.previous_event_shares`): ``prev_self_arm``,
the share the visit's most recent earlier event of the SAME kind put on the
row's arm, and ``prev_other_arm``, that of the most recent earlier event of
the OTHER kind; zero on every row when the visit has no such event (a column
constant within an event cancels). They are lagged outcomes, so they are
made from the response that is fitted (the drawn shares of both kinds in a
simulated run; :func:`design.with_previous_events`). No other model has them.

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
arm (:func:`design.reference_arms`), so the reference has content: an arm with no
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
several days (``regression.design``, "Day copies"), each copy with the weak
penalty; the curves and slopes stay shared in the animal. The animal's value
is the plain mean of its active day copies, its variance from the full
covariance (``Design.contrast_on``); a day copy without support is left out
of the mean and counted. A copy left out DROPS that role's rows on that day
(the fitter drops a level's rows; it does not put them at the reference):
those events become events of eight arms, and for a dropped ``current`` copy
they also leave ``rew:cur``, the clocks, the drift and the rule-change curve,
which are read on the current arm's row. A day fit has one level per role,
the day's.

Rows (``content_cohort.content_rows``): one per (event, arm) for the events
``cohort_selection.select_analyzed_events`` selects (its default, the events
that start inside a well visit). The checks of the nine rows of each event
and the roles are checked and assigned there (``content_cohort.check_candidates``,
``content_cohort.assign_roles``). The event-level covariates are the rate series' values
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
  reads each as its deviation within the event (:func:`design.unit_rows`);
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
  recency counts (:func:`design.axis_counts`) count the visited arms only;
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

The unit step (:func:`design.unit_rows`): the clocks on the log axis, the value and
the uncertainty as their deviation within the event (each leaf row less the
mean of its event's leaf rows with a value; 0 on a trunk row, and on a leaf
row without a value: the event's mean, the neutral value, counted), so that
their slopes compare an event's leaf arms with each other only, per SD of
that deviation over the unit's leaf rows; and the length products. A missing
rule-change count gives no contribution of its curve (its ``by`` is 0 there).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from continuum_swr_replay.analysis.regression.terms import (
    Category,
    Slope,
    Smooth,
    Term,
)
from continuum_swr_replay.data_loaders.constants import (
    ALL_ARMS,
)

from .. import series_form as sf
from ..content_cohort import (
    ARM,
    ARM_REWARD_LAGS,
    ARM_VISIT_LAGS,
    ARRIVAL,
    CUR,
    EVIDENCE_ARM,
    LEAF,
    LEAVING,
    LEN,
    LEN_X_ROLE,
    OTH_VISITED,
    PATCH_SWITCH_APPLIES,
    RECENCY_TRIALS,
    REFERENCE_ROLE,
    REW_X_CUR,
    ROLE,
    ROLES,
    RULE_CHANGE_APPLIES,
    SINCE_VISIT,
    TRIAL,
    UNCERT_ARM,
    VALUE_ARM,
)
from ..visit_covariates import (
    SINCE_PATCH_SWITCH,
    SINCE_RULE_CHANGE,
)

__all__ = [
    "BASE",
    "BASELINE",
    "BELIEF_SLOPES",
    "CLOCK_CURVES",
    "COUNT_CURVES",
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
    "EVIDENCE_VISITED",
    "EVIDENCE_VISITED_KEY",
    "VALUE_SMOOTH_KEY",
    "VALUE_WITHIN_EVENT",
    "VARIANTS",
    "UNCERT_VISITED",
    "UNCERT_VISITED_SUFFIX",
    "UNCERTAINTY_VISITED",
    "UNCERTAINTY_VISITED_KEY",
    "WITHIN_EVENT_SLOPES",
    "MODELS",
    "ALL_MODELS",
    "READ_SLOPES",
    "TERMS",
    "ContentModel",
    "length_adjusted",
    "model_term_pairs",
    "model_terms",
]

# --- The columns ------------------------------------------------------------

#: The clocks on the log axis (the rate series' columns).
LOG_ARRIVAL = sf.LOG_ARRIVAL
LOG_LEAVING = sf.LOG_LEAVING
#: The uncertainty's deviation within the event over its visited other-leaf
#: rows (:data:`OTH_VISITED`; 0 on every other row), made by the unit step
#: for ``joint:unc-visited`` (:data:`UNCERTAINTY_VISITED`).
UNCERT_VISITED = "uncert_visited_arm"
#: The deviation within the event of the log evidence count
#: (``content_cohort.EVIDENCE_ARM``) over the visited other-leaf rows, made by
#: the unit step for ``joint:evidence``.
EVIDENCE_VISITED = "evidence_visited_arm"
#: The value on the rows of ``joint:value-smooth``'s curve (the unit step
#: makes it, :func:`design.value_within_event`): the arm's value on a leaf row with
#: one, the mean of its event's leaf rows with a value on every other row.
VALUE_WITHIN_EVENT = "value_arm_within_event"
#: On each of an event's rows, the share that the visit's most recent earlier
#: event of the same kind (of the other kind) put on the row's arm, 0 with
#: none (:func:`design.previous_event_shares`).
PREV_SELF = "prev_self_arm"
PREV_OTHER = "prev_other_arm"
#: The time (s) from that earlier event's end (its last sample) to this
#: event's start (its first sample), the rate series' lag from an event's end
#: (``visit_design``), NaN with none; recorded, not modeled.
PREV_SELF_LAG = "prev_self_lag_s"
PREV_OTHER_LAG = "prev_other_lag_s"
#: 1 on the rows of an event whose visit has an earlier event of the kind
#: (the same kind, the other kind; the unit step makes them): the rows each
#: previous-event slope's support is counted on (``terms.Slope.support``).
PREV_HAS: dict[str, str] = {
    PREV_SELF: "prev_self_exists",
    PREV_OTHER: "prev_other_exists",
}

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
#: :func:`design.event_columns`): each term's key, its source column, its design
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
    the column's deviation within the event (:func:`design.unit_rows`), per SD of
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


def length_product(column: str) -> str:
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


def model_spec(model: str | ContentModel) -> ContentModel:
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
    spec = model_spec(model)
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
#: alternative models compared against it (``comparison``),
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


def previous_event_columns(spec: ContentModel) -> list[str]:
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
    out += [Slope(length_product(c), weak) for c in dict.fromkeys(read)]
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
    spec = model_spec(model)
    keys: list[str] = []
    out: list[Term] = []
    for key in spec.terms:
        if key not in (LEN_KEY, *PREV_TERM_KEYS.values()):
            built = TERMS[key].build(settings)
            keys += [key] * len(built)
            out += built
    for c in previous_event_columns(spec):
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
