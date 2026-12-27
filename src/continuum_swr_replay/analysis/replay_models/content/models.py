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

THE PLACES (the lead's decisions of 2026-12-11). Each arm has a place relative
to the animal (``content_cohort.assign_places``): the current well's arm
(``current``), the other well of the current patch (``near_well``), the current
patch's trunk (``near_trunk``), the trunks of the other patches
(``far_trunk``) and the wells of the other patches (``far_well``, the
reference; the previous well is among them on the first visit after a patch
switch). The place is one penalized category (:data:`PLACE_KEY`, the weak
penalty): ``far_trunk`` is uncoded (its level is the arm effect itself, in
``arm:session``), so the coded levels are those of ``current``, ``near_well``
and ``near_trunk``, each the log odds of the place's share against a far
well's for the unit's typical event: the levels by place of the event-level
0/1 variables (reward on this visit, after a patch switch, after a rule
change, the first visit after a switch) are on columns centered on the unit's
mean over its events (:data:`CENTERED_LEVELS`; the lead's decision 13 of
2026-12-11), not at the rare corner where every one of them is 0. In a model
with the recency curve, which sums to zero over the visited wells of every
place, the levels of the current patch's wells are with the terms about when
each well was visited held equal (``summaries.PLACE_TYPICAL`` has them at the
visits as they were). Every
event-level term acts BY PLACE: one curve (or level) for each of
the four places of ``content_cohort.EFFECT_PLACES``, against the far wells
(each term's key names its place; :func:`by_place`).

The series has three layers (:data:`MODELS`, the one table of its models):

- the base, a chain ``C0`` to ``C6``, each step its parent's terms and the
  terms of one effect (by place: one key per place);
- one model for each question (``Q-...``): the base and that question's terms;
- the joint model: the base and every question's terms but those of
  :data:`SUPPLEMENTAL` (the uncertainty, the first visit after a switch and the
  relative value).

The variants of the joint model (:data:`VARIANTS`, ``series_form.variant``):
``joint:unc`` (with the uncertainty slope on every leaf row),
``joint:unc-visited`` (with the uncertainty slope on the visited far wells),
``joint:value-smooth`` (the value as a smooth), ``joint:evidence`` (with a
slope on the log evidence count on the visited far wells),
``joint:first-visit`` (the indicators of the first visit after a patch switch
in place of the patch-switch curves; not nested, :data:`NOT_NESTED`),
``joint:relative-value`` (with the relative value of the next choice by place)
and ``joint:before-switch`` (with a curve over the visits until the next switch on
the leaf arms of the patch the animal moves to next; it reads the later
visits: it describes). Two reduced forms of the joint model
(:data:`REDUCED_FORMS`) are checks of the held-out stage only, not models of
the run: the leaving curves on the current arm and the near trunk only, and
one drift curve on the far wells in place of the four by place.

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

There are no length-adjusted models (the lead, 2026-12-11): ``len`` stays in
the rows (the mPFC series and the plain shares read it).

One fit for each unit of the fit (``VisitRateSettings.fit_by``: an animal by
default, a recording day on request; a session for the validation), by the
shared fitter (``regression.sessions.fit_units``). Inside a unit each session
keeps its own arm effects (``arm:session``, the baseline, not penalized);
every other term is shared. A session's reference arm in the baseline is the
arm with the largest summed share over the unit's rows of that session, ties
to the lowest arm (:func:`design.reference_arms`), so the reference has
content: an arm with no content in a session has no finite maximum, the
fitter leaves its level out and drops its rows there, and the session's
events become events of eight arms. The fitted shares do not depend on which
arm is the reference; only the arm effects do, by a constant per session, and
no reading reads them. The curves' penalties follow ``sessions.PENALTY_RULES``:
chosen by REML at the animal, held at a day at the value its animal's fit
chose. Every simple coefficient that is read has the weak penalty
(``WEAK_PRIOR_SD`` of the rate series, per SD of its column over the unit's
rows where it is read).

The place levels are per recording day in an animal's fit (the lead's
decisions R1, 2026-11-27, and of 2026-12-11; :data:`PER_DAY`): the shared
fitter copies each coded place level once for each day of a fit of several
days (``regression.design``, "Day copies"), each copy with the weak penalty;
the curves and slopes stay shared in the animal. The animal's value is the
plain mean of its active day copies, its variance from the full covariance
(``Design.contrast_on``); a day copy without support is left out of the mean
and counted. A copy left out DROPS that place's rows on that day (the fitter
drops a level's rows; it does not put them at the reference): those events
become events of fewer arms, and for a dropped ``current`` copy they also
leave the terms that act on the current arm. A day fit has one level per
place, the day's.

Rows (``content_cohort.content_rows``): one per (event, arm) for the events
``cohort_selection.select_analyzed_events`` selects (its default, the events
that start inside a well visit). The event-level covariates are the rate
series' values for the event's visit (the visit that holds the event's
start, so an event that crosses its visit's final poke-out takes that visit's
values):

- ``rew``: ``series_form.outcome_columns`` at the event's start (1 from
  the pump onset of a rewarded visit on, else 0), and whether the visit is
  rewarded (``visit_rewarded``; the reward states of the counts,
  ``series_form.STATES``); ``trial``: the visit's place among the session's
  port experiences, from the same function;
- ``t_arr``, ``t_leave``: the time from the visit's first poke-in to the
  event's start and from the event's start to the visit's final poke-out
  (the event-arm table's clocks, checked against the port experiences);
- ``since_rule_change``, ``since_patch_switch``, ``until_patch_switch`` and
  their flags (after the session's first real change or switch; before its
  last switch): the rate series' visit table
  (``visit_covariates.visit_covariates``), joined on the visit by
  ``attach_visit_covariates``.

The arm-level covariates:

- ``place`` and its 0/1 columns (``content_cohort.PLACE_COLUMNS``); ``leaf``:
  1 on the six arms that end in a well; ``role`` (``current``, ``previous``,
  ``other_leaf``, ``trunk``), read by the mPFC series and the plain shares,
  by no model;
- ``rew:<place>``: ``rew`` on the rows of the place
  (``content_cohort.REW_X_PLACE``);
- ``current:well``: the current well's own level on the current arm's row,
  the six wells' levels summing to zero (``content_cohort.CURRENT_WELL_COLUMNS``,
  effect coded);
- ``left_patch``, ``next_patch``: 1 on the leaf arms of the patch the animal
  left at its last patch switch (moves to at its next one);
- ``R_arm`` at lag ``k`` (:data:`ARM_REWARD_LAGS`): the outcome of the k-th
  most recent earlier visit to this arm's well in the session (the current
  visit is not counted), +1/2 a reward, -1/2 an omission, 0 where there is no
  such visit, on the far-well rows only (the lead, 2026-12-11: the near
  well's own level covers it); ten lags, as the rate series' reward-history
  curve;
- ``V_arm`` at lag ``k`` (:data:`ARM_VISIT_LAGS`): 1 when the k-th most
  recent earlier visit to this arm's well in the session exists, else 0;
  on the far-well rows only: the familiarity curve's columns. An arm never
  visited has 0 at every lag, so the curve carries it on a far
  well (the current and the near well have ``never:<place>``, below);
- ``since_visit``: the trials since the arm's well was last visited
  (``log``, clipped to 1 to 200 trials), on the leaf rows (the current arm's
  from the visit to its well before the present one); ``visited``
  (``content_cohort.WELL_VISITED``): 1 on the leaf rows of an arm visited
  before the present visit in the session, the ``by`` of the recency curve.
  One curve acts on every visited well, whatever its place (the lead,
  2026-12-27): while the animal stays in a patch the count hardly varies on
  its two wells (2 for the near well, 3 for the current one), but on the
  first visits after a patch switch both have gone unvisited for a while,
  and a term of the switch alone would take that. An arm never visited so
  far still has a ``since_visit`` (the log of the censored count), a
  stand-in that no model reads;
- ``never:<place>`` (``content_cohort.NEVER_VISITED``): 1 on the row of the
  current well or the near well when it was not visited before the present
  visit in the session (the recency curve does not act there), with the
  recency curve in every model that has it. A far well never visited has the
  familiarity curve's level;
- ``value_arm``, ``uncert_arm``: the behavior model's belief about this arm's
  well before the outcome (the event-arm table's candidate-arm belief mean and
  variance), on the leaf rows only; the unit step reads each as its deviation
  within the event (:func:`design.unit_rows`); ``value_current_well``: the
  current well's value, on every row of the event (the surprise terms').

The reward on this visit (``C3``, ``C4``; the lead's decision C7,
2026-12-02, the rate series' steps B2 and B3, by place since 2026-12-11):
``rew:<place>`` is one coefficient on ``rew`` on the place's rows (the column
centered on the unit's mean of ``rew`` over its events, :data:`CENTERED`; the
coefficient is still ``rew`` 1 against 0), and
``s(t_arr, by = rew:<place>)`` a curve over the time since arrival on the same
rows, on the arrival clock's log axis, basis and range
(``series_form.CLOCK_BASES``), its penalty chosen by REML at the animal (held
at a day). The curve is zero on every row with ``rew:<place>`` 0 and sums to
zero over the unit's rows with ``rew:<place>`` 1. So ``rew:<place>`` is the
mean reward effect on the place's share (against a far well's) over those
rows, and the curve is how the effect changes with time since arrival. A
unit with no row of ``rew:<place>`` 1 leaves the curve out
(``series_form.unit_keys``).

The surprise (``Q-surprise``, as the rate series' ``rew:value``):
``rew:value_cur:<place>``, ``rew`` times the current well's value less the
unit's mean of it over its events (the constant is recorded, and a held-out
event reads the training fit's), on the place's rows, so that ``rew:<place>``
stays the reward effect at the unit's mean value. A missing current value is
the unit's mean (the neutral value, counted).

The relative value (``Q-relative-value``, ``joint:relative-value``):
``rel_value:<place>``, on the place's rows, the value of leaving for the better
of the other two patches less the value of staying, for the animal's NEXT
choice: the larger of the other patches' mean values (each the mean of its
two wells') less the near well's value (:func:`design.relative_value`), the
beliefs before this visit's outcome, less the unit's mean of it over its
events. It is Comrie et al.'s Switch value less Stay value, seen from the well
the animal is at. An event with a missing value among the five other wells has the unit's mean (the neutral value, counted).

The unit step (:func:`design.unit_rows`): the clocks on the log axis, the value and
the uncertainty as their deviation within the event (each leaf row less the
mean of its event's leaf rows with a value; 0 on a trunk row, and on a leaf
row without a value: the event's mean, the neutral value, counted), so that
their slopes compare an event's leaf arms with each other only, per SD of
that deviation over the unit's leaf rows; and the surprise columns. A missing
rule-change count gives no contribution of its curves (their ``by`` is 0 there).
"""

from __future__ import annotations

from collections.abc import Mapping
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
    BEFORE_SWITCH_APPLIES,
    CUR,
    CURRENT_WELL_COLUMNS,
    EFFECT_PLACES,
    EVIDENCE_ARM,
    FAR_VISITED,
    FAR_WELL,
    FIRST_VISIT,
    LEAF,
    LEAVING,
    LEFT_PATCH,
    NEVER_VISITED,
    NEXT_PATCH,
    PATCH_SWITCH_APPLIES,
    PLACE,
    PLACE_COLUMNS,
    PLACES,
    RECENCY_TRIALS,
    REFERENCE_PLACE,
    REW_X_PLACE,
    ROLE,
    RULE_CHANGE_APPLIES,
    SINCE_VISIT,
    SWITCH_PLACES,
    TRIAL,
    UNCERT_ARM,
    UNCODED_PLACES,
    VALUE_ARM,
    VALUE_CURRENT,
    WELL_VISITED,
)
from ..visit_covariates import (
    SINCE_PATCH_SWITCH,
    SINCE_RULE_CHANGE,
    UNTIL_PATCH_SWITCH,
)

__all__ = [
    "ARM_SESSION_KEY",
    "ARRIVAL_KEYS",
    "BASE",
    "BASELINE",
    "BEFORE_SWITCH_KEY",
    "BEFORE_SWITCH_MODEL",
    "BELIEF_SLOPES",
    "CENTERED",
    "CENTERED_LEVELS",
    "CLOCK_CURVES",
    "COUNT_CURVES",
    "CURRENT_WELL_KEY",
    "DRIFT_FAR_KEY",
    "DRIFT_KEYS",
    "FAMILIARITY_KEY",
    "FIRST_VISIT_KEYS",
    "FIRST_VISIT_MODEL",
    "HISTORY_KEY",
    "LEAVING_KEYS",
    "NOT_NESTED",
    "OWN_COLUMNS",
    "PATCH_SWITCH_KEYS",
    "PER_DAY",
    "PLACE_KEY",
    "PREV_KEY",
    "PREV_TERM_KEYS",
    "PREV_OTHER",
    "PREV_OTHER_LAG",
    "PREV_SELF",
    "PREV_SELF_LAG",
    "PREVIOUS_EVENT_ADJUSTED",
    "NEVER_KEYS",
    "RECENCY_KEY",
    "REDUCED_FORMS",
    "RELATIVE_VALUE",
    "RELATIVE_VALUE_KEYS",
    "RELATIVE_VALUE_MODEL",
    "RELATIVE_VALUE_SUFFIX",
    "REWARD_EFFECT_KEYS",
    "REW_KEYS",
    "RULE_CHANGE_KEYS",
    "SUPPLEMENTAL",
    "SURPRISE",
    "SURPRISE_KEYS",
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
    "by_place",
    "model_term_pairs",
    "model_terms",
]

# --- The columns ------------------------------------------------------------

#: The clocks on the log axis (the rate series' columns).
LOG_ARRIVAL = sf.LOG_ARRIVAL
LOG_LEAVING = sf.LOG_LEAVING
#: The uncertainty's deviation within the event over its visited far-well
#: rows (:data:`FAR_VISITED`; 0 on every other row), made by the unit step
#: for ``joint:unc-visited`` (:data:`UNCERTAINTY_VISITED`).
UNCERT_VISITED = "uncert_visited_arm"
#: The deviation within the event of the log evidence count
#: (``content_cohort.EVIDENCE_ARM``) over the visited far-well rows, made by
#: the unit step for ``joint:evidence``.
EVIDENCE_VISITED = "evidence_visited_arm"
#: The value on the rows of ``joint:value-smooth``'s curve (the unit step
#: makes it, :func:`design.value_within_event`): the arm's value on a leaf row with
#: one, the mean of its event's leaf rows with a value on every other row.
VALUE_WITHIN_EVENT = "value_arm_within_event"
#: The surprise's columns (the unit step makes them,
#: :func:`design.surprise_columns`): on the rows of each place of
#: ``EFFECT_PLACES``, ``rew`` times the current well's value less the unit's
#: mean of it over its events; 0 on every other row.
SURPRISE: dict[str, str] = {p: f"rew_x_value_cur_x_{p}" for p in EFFECT_PLACES}
#: The relative value's columns (the unit step makes them,
#: :func:`design.event_columns`): on the rows of each place of
#: ``EFFECT_PLACES``, the event's relative value (:func:`design.relative_value`)
#: less the unit's mean of it over its events; 0 on every other row.
RELATIVE_VALUE: dict[str, str] = {p: f"relative_value_x_{p}" for p in EFFECT_PLACES}
#: The event-level 0/1 variables that have a level by place, each centered on
#: the unit's mean of it over its events (the lead's decision 13 of
#: 2026-12-11; :func:`design.event_columns`, the constant recorded by
#: :func:`design.unit_rows`): the family -> each place of ``EFFECT_PLACES`` ->
#: (the 0/1 column, the centered column the level's slope reads). On the rows
#: of place ``p`` the centered column is ``X - mean(X)``, 0 on every other row,
#: so that a place level is the log odds against a far well for the unit's
#: typical event, and the slope keeps its meaning (``X`` 1 against 0). The
#: curves' ``by`` stay the 0/1 columns, and the terms on the leaf arms of the
#: patch just left (``left_patch``) are not centered.
CENTERED_LEVELS: dict[str, dict[str, tuple[str, str]]] = {
    family: {p: (columns[p], f"{columns[p]}_centered") for p in EFFECT_PLACES}
    for family, columns in (
        ("rew", REW_X_PLACE),
        ("after_patch_switch", PATCH_SWITCH_APPLIES),
        ("after_rule_change", RULE_CHANGE_APPLIES),
        ("first_visit", FIRST_VISIT),
    )
}
#: Each 0/1 column of :data:`CENTERED_LEVELS` -> its centered column.
CENTERED: dict[str, str] = {
    raw: centered
    for places in CENTERED_LEVELS.values()
    for raw, centered in places.values()
}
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
#: several days (``build_design(..., per_day=...)``): the place levels (the
#: lead's decisions R1, 2026-11-27, and of 2026-12-11; the animal's value the
#: mean of its day values).
PER_DAY: tuple[str, ...] = (PLACE,)

# --- The term keys -----------------------------------------------------------


def by_place(template: str, places: tuple[str, ...] = EFFECT_PLACES) -> dict[str, str]:
    """One key for each place: ``template`` with ``{place}`` replaced, by
    place (the key of a term that acts on the place's rows)."""
    return {p: template.format(place=p) for p in places}


ARM_SESSION_KEY = "arm:session"
PLACE_KEY = "place"
ARRIVAL_KEYS = by_place("s(t_arr, by = {place})")
REW_KEYS = by_place("rew:{place}")
#: The reward-effect curves by place (the rate series' B3).
REWARD_EFFECT_KEYS = by_place("s(t_arr, by = rew:{place})")
LEAVING_KEYS = by_place("s(t_leave, by = {place})")
#: The current well's own level, the six summing to zero.
CURRENT_WELL_KEY = "current:well"
FAMILIARITY_KEY = "s(log(k), by = V_arm:far)"
HISTORY_KEY = "s(log(k), by = R_arm:far)"
VALUE_KEY = "value_arm"
SURPRISE_KEYS = by_place("rew:value_cur:{place}")
#: The relative value by place (``Q-relative-value``, ``joint:relative-value``).
RELATIVE_VALUE_KEYS = by_place("rel_value:{place}")
RECENCY_KEY = "s(log(since_visit), by = visited)"
#: The current well's and the near well's level when the well was not visited
#: before the present visit in the session, beside the recency curve.
NEVER_KEYS = by_place("never:{place}", tuple(NEVER_VISITED))
DRIFT_KEYS = by_place("s(trial, by = {place})")
#: The one drift curve on the far wells of a reduced form (:data:`REDUCED_FORMS`).
DRIFT_FAR_KEY = f"s(trial, by = {REFERENCE_PLACE})"
UNCERTAINTY_KEY = "uncert_arm"
#: The uncertainty slope on the visited far wells only (``joint:unc-visited``).
UNCERTAINTY_VISITED_KEY = "uncert_visited_arm"
#: The value as a smooth (``joint:value-smooth``) and the slope on the log
#: evidence count on the visited far wells (``joint:evidence``): terms of the
#: variants only.
VALUE_SMOOTH_KEY = "s(value_arm)"
EVIDENCE_VISITED_KEY = "evidence_visited_arm"
#: The patch-switch curves: by place and on the leaf arms of the patch just
#: left (``content_cohort.SWITCH_PLACES``).
PATCH_SWITCH_KEYS = by_place("s(since_patch_switch, by = {place})", SWITCH_PLACES)
#: The first visit after a patch switch, by place and on the leaf arms of the
#: patch just left (``Q-first-visit``, ``joint:first-visit``).
FIRST_VISIT_KEYS = by_place("first_visit:{place}", SWITCH_PLACES)
RULE_CHANGE_KEYS = by_place("s(since_rule_change, by = {place})")
#: The curve over the visits until the next patch switch, on the leaf arms of
#: the patch the animal moves to next (``joint:before-switch``).
BEFORE_SWITCH_KEY = f"s(until_patch_switch, by = {NEXT_PATCH})"

#: The clock curves: each term's key, its clock column and its place.
CLOCK_CURVES: tuple[tuple[str, str, str], ...] = (
    *((ARRIVAL_KEYS[p], ARRIVAL, p) for p in EFFECT_PLACES),
    *((LEAVING_KEYS[p], LEAVING, p) for p in EFFECT_PLACES),
)
#: The slopes on the arm's belief (leaf rows): each term's key and its column.
BELIEF_SLOPES: tuple[tuple[str, str], ...] = (
    (VALUE_KEY, VALUE_ARM),
    (UNCERTAINTY_KEY, UNCERT_ARM),
)
#: The slopes read as each row's deviation within its event (the unit step,
#: :func:`design.event_columns`): each term's key, its source column, its design
#: column, and the 0/1 column of the rows the deviation is taken over and the
#: slope acts on (the leaf rows, or the visited far-well rows).
WITHIN_EVENT_SLOPES: tuple[tuple[str, str, str, str], ...] = (
    (VALUE_KEY, VALUE_ARM, VALUE_ARM, LEAF),
    (UNCERTAINTY_KEY, UNCERT_ARM, UNCERT_ARM, LEAF),
    (UNCERTAINTY_VISITED_KEY, UNCERT_ARM, UNCERT_VISITED, FAR_VISITED),
    (EVIDENCE_VISITED_KEY, EVIDENCE_ARM, EVIDENCE_VISITED, FAR_VISITED),
)
#: The count curves: each term's key, its count column, the column that is 1
#: where it applies, and its place (``left_patch``, ``next_patch`` for the
#: curves on a patch's leaf arms).
COUNT_CURVES: tuple[tuple[str, str, str, str], ...] = (
    *(
        (RULE_CHANGE_KEYS[p], SINCE_RULE_CHANGE, RULE_CHANGE_APPLIES[p], p)
        for p in EFFECT_PLACES
    ),
    *(
        (PATCH_SWITCH_KEYS[p], SINCE_PATCH_SWITCH, PATCH_SWITCH_APPLIES[p], p)
        for p in SWITCH_PLACES
    ),
    (BEFORE_SWITCH_KEY, UNTIL_PATCH_SWITCH, BEFORE_SWITCH_APPLIES, NEXT_PATCH),
)
#: The drift curves: each term's key and its place.
DRIFT_CURVES: tuple[tuple[str, str], ...] = (
    *((DRIFT_KEYS[p], p) for p in EFFECT_PLACES),
    (DRIFT_FAR_KEY, REFERENCE_PLACE),
)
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


def _on(place: str) -> dict:
    """The ``by`` and ``levels`` of a term on the rows of ``place``."""
    return {"by": _indicator(PLACE_COLUMNS[place]), "levels": (1,)}


def _leaf_slope(column: str, settings: sf.VisitRateSettings) -> Slope:
    """One slope fitted on the leaf rows (the trunk rows carry no value), on
    the column's deviation within the event (:func:`design.unit_rows`), per SD of
    that deviation over the unit's leaf rows."""
    return Slope(column, settings.weak_log_penalty, by=_indicator(LEAF), levels=(1,))


def _count_terms(
    count: str, applies: str, settings: sf.VisitRateSettings
) -> list[Term]:
    """A count curve's level and curve (``series_form.count_smooth``), its
    level's slope on the centered column of ``applies`` when it has one
    (:data:`CENTERED`: a place of ``EFFECT_PLACES``; the curve's ``by`` stays
    ``applies``)."""
    level, curve = sf.count_smooth(count, applies, settings)
    return [Slope(CENTERED.get(applies, applies), level.penalty), curve]


def _place_terms() -> list[sf.TermDefinition]:
    """The terms by place: each event-level term once for each place of
    ``EFFECT_PLACES`` (and the patch-switch and first-visit terms also on the
    leaf arms of the patch just left)."""
    out = []
    for p in EFFECT_PLACES:
        on = PLACE_COLUMNS[p]
        rew = REW_X_PLACE[p]
        out += [
            sf.TermDefinition(
                ARRIVAL_KEYS[p],
                f"a curve over time since the first poke-in on the {p} rows",
                reads=(ARRIVAL, on),
                build=lambda s, p=p: [sf.clock_smooth(ARRIVAL, s, **_on(p))],
            ),
            sf.TermDefinition(
                REW_KEYS[p],
                f"this visit's outcome from the pump onset on, on the {p} rows, "
                "less its mean over the unit's events (the weak penalty)",
                reads=(rew,),
                build=lambda s, rew=rew: [Slope(CENTERED[rew], s.weak_log_penalty)],
            ),
            sf.TermDefinition(
                REWARD_EFFECT_KEYS[p],
                f"the reward-effect curve on the {p} rows: how the reward effect "
                f"changes with time since arrival (zero where rew:{p} is 0, "
                f"summing to zero over the unit's rows where rew:{p} is 1)",
                reads=(ARRIVAL, rew),
                build=lambda s, rew=rew: [
                    sf.clock_smooth(ARRIVAL, s, by=_indicator(rew), levels=(1,))
                ],
            ),
            sf.TermDefinition(
                LEAVING_KEYS[p],
                f"a curve over time until the final poke-out on the {p} rows",
                reads=(LEAVING, on),
                build=lambda s, p=p: [sf.clock_smooth(LEAVING, s, **_on(p))],
                descriptive=True,
            ),
            sf.TermDefinition(
                SURPRISE_KEYS[p],
                f"this visit's outcome times the current well's value (less the "
                f"unit's mean of it), on the {p} rows (the weak penalty)",
                reads=(rew, VALUE_ARM),
                build=lambda s, p=p: [
                    Slope(SURPRISE[p], s.weak_log_penalty, support=PLACE_COLUMNS[p])
                ],
            ),
            sf.TermDefinition(
                RELATIVE_VALUE_KEYS[p],
                "the better other patch's mean value less the near well's (less "
                f"the unit's mean of it), on the {p} rows (the weak penalty; "
                "Q-relative-value, joint:relative-value)",
                reads=(VALUE_ARM, on),
                # the default support rule: the median over every row is 0 (most
                # rows are off the place), so it counts the events above and
                # below the center
                build=lambda s, p=p: [Slope(RELATIVE_VALUE[p], s.weak_log_penalty)],
            ),
            sf.TermDefinition(
                DRIFT_KEYS[p],
                f"a drift over the session on the {p} rows: a curve over the "
                "visit's place among the session's port experiences",
                reads=(TRIAL, on),
                build=lambda s, p=p: [sf.drift_smooth(**_on(p))],
            ),
            sf.TermDefinition(
                RULE_CHANGE_KEYS[p],
                "a level and a curve over the trials since the reward rule "
                f"changed, on the {p} rows",
                reads=(SINCE_RULE_CHANGE, RULE_CHANGE_APPLIES[p]),
                build=lambda s, p=p: _count_terms(
                    SINCE_RULE_CHANGE, RULE_CHANGE_APPLIES[p], s
                ),
            ),
        ]
    for p in SWITCH_PLACES:
        rows = "the leaf arms of the patch just left" if p == LEFT_PATCH else p
        out += [
            sf.TermDefinition(
                PATCH_SWITCH_KEYS[p],
                "a level and a curve over the visits since the patch switch, "
                f"on {rows}{'' if p == LEFT_PATCH else ' rows'}",
                reads=(SINCE_PATCH_SWITCH, PATCH_SWITCH_APPLIES[p]),
                build=lambda s, p=p: _count_terms(
                    SINCE_PATCH_SWITCH, PATCH_SWITCH_APPLIES[p], s
                ),
            ),
            sf.TermDefinition(
                FIRST_VISIT_KEYS[p],
                "1 on the first visit after a patch switch, against every other "
                f"visit, on {rows}{'' if p == LEFT_PATCH else ' rows'} (the weak "
                "penalty; Q-first-visit, joint:first-visit)",
                reads=(SINCE_PATCH_SWITCH, FIRST_VISIT[p]),
                build=lambda s, p=p: [
                    Slope(
                        CENTERED.get(FIRST_VISIT[p], FIRST_VISIT[p]), s.weak_log_penalty
                    )
                ],
            ),
        ]
    return out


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
            PLACE_KEY,
            "the place levels: the current well's arm, the other well of the "
            "current patch and the current patch's trunk against a well of "
            "another patch (the trunks of the other patches uncoded: their level "
            "is the arm effect itself); the weak penalty",
            reads=(PLACE,),
            build=lambda settings: [
                Category(
                    PLACE,
                    PLACES,
                    REFERENCE_PLACE,
                    settings.weak_log_penalty,
                    uncoded=UNCODED_PLACES,
                )
            ],
        ),
        *_place_terms(),
        sf.TermDefinition(
            CURRENT_WELL_KEY,
            "the current well's own level on the current arm's row, the six "
            "wells' levels summing to zero (effect coded; the weak penalty)",
            reads=(*CURRENT_WELL_COLUMNS.values(),),
            build=lambda settings: [
                Slope(column, settings.weak_log_penalty, support=CUR)
                for column in CURRENT_WELL_COLUMNS.values()
            ],
        ),
        sf.TermDefinition(
            FAMILIARITY_KEY,
            "a curve over the arm's own last ten earlier visits, on the "
            "far-well rows: whether the visit k back exists, lag 1 the most "
            "recent (the familiarity curve)",
            reads=ARM_VISIT_LAGS,
            build=lambda settings: [sf.lag_functional(ARM_VISIT_LAGS)],
        ),
        sf.TermDefinition(
            HISTORY_KEY,
            "a curve over the outcomes of the arm's own last ten earlier visits, "
            "lag 1 the most recent, on the far-well rows",
            reads=ARM_REWARD_LAGS,
            build=lambda settings: [sf.lag_functional(ARM_REWARD_LAGS)],
        ),
        sf.TermDefinition(
            VALUE_KEY,
            "the belief mean of the arm's well before the outcome (leaf rows; "
            "the weak penalty)",
            reads=(VALUE_ARM,),
            build=lambda settings: [_leaf_slope(VALUE_ARM, settings)],
        ),
        sf.TermDefinition(
            RECENCY_KEY,
            "a curve over log trials since the arm's well was last visited, on "
            "the leaf rows of the arms visited before, whatever their place",
            reads=(SINCE_VISIT, WELL_VISITED),
            build=lambda settings: [
                Smooth(
                    SINCE_VISIT,
                    *_RECENCY_BASIS,
                    sf.START_LOG_PENALTY,
                    by=_indicator(WELL_VISITED),
                    levels=(1,),
                )
            ],
        ),
        *(
            sf.TermDefinition(
                NEVER_KEYS[p],
                f"1 on the {p} row when its well was not visited before the "
                "present visit in the session (the weak penalty)",
                reads=(column,),
                build=lambda s, column=column: [Slope(column, s.weak_log_penalty)],
            )
            for p, column in NEVER_VISITED.items()
        ),
        sf.TermDefinition(
            DRIFT_FAR_KEY,
            "a drift over the session on the far-well rows (a reduced form of "
            "the drift by place: a check of the held-out stage)",
            reads=(TRIAL, FAR_WELL),
            build=lambda settings: [sf.drift_smooth(**_on(REFERENCE_PLACE))],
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
            "far-well rows of the arms visited before only, as its deviation "
            "within the event over those rows (the weak penalty; "
            "joint:unc-visited)",
            reads=(UNCERT_ARM, FAR_VISITED),
            build=lambda settings: [
                Slope(
                    UNCERT_VISITED,
                    settings.weak_log_penalty,
                    by=_indicator(FAR_VISITED),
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
            "far-well rows of the arms visited before only, as its deviation "
            "within the event over those rows (the weak penalty; joint:evidence)",
            reads=(EVIDENCE_ARM, FAR_VISITED),
            build=lambda settings: [
                Slope(
                    EVIDENCE_VISITED,
                    settings.weak_log_penalty,
                    by=_indicator(FAR_VISITED),
                    levels=(1,),
                )
            ],
        ),
        sf.TermDefinition(
            BEFORE_SWITCH_KEY,
            "a level and a curve over the visits until the animal leaves the "
            "present patch, on log(1 + n), on the leaf arms of the patch it "
            "moves to next, in the stays that a switch ends "
            "(joint:before-switch). It reads the later visits: it describes",
            reads=(UNTIL_PATCH_SWITCH, BEFORE_SWITCH_APPLIES),
            build=lambda settings: sf.count_smooth(
                UNTIL_PATCH_SWITCH, BEFORE_SWITCH_APPLIES, settings
            ),
            descriptive=True,
        ),
    )
}

#: The simple coefficients that are read, each with the weak penalty: the
#: columns of the slopes (a place level is read from the place category).
READ_SLOPES: tuple[str, ...] = (
    *CENTERED.values(),
    *CURRENT_WELL_COLUMNS.values(),
    VALUE_ARM,
    *SURPRISE.values(),
    *RELATIVE_VALUE.values(),
    *NEVER_VISITED.values(),
    UNCERT_ARM,
    UNCERT_VISITED,
    EVIDENCE_VISITED,
    *(applies for _, _, applies, _ in COUNT_CURVES if applies not in CENTERED),
    *(c for c in FIRST_VISIT.values() if c not in CENTERED),
    PREV_SELF,
    PREV_OTHER,
)

#: The columns the content series makes itself, from an event's places and
#: the session's port experiences (``content_cohort.content_rows``) or in the
#: unit step: not covariates of the timing catalog
#: (``tests/analysis/replay_models/test_covariate_timing.py``).
OWN_COLUMNS: frozenset[str] = frozenset(
    (
        ARM,
        ROLE,
        PLACE,
        *PLACE_COLUMNS.values(),
        LEAF,
        *REW_X_PLACE.values(),
        *CURRENT_WELL_COLUMNS.values(),
        SINCE_VISIT,
        WELL_VISITED,
        *NEVER_VISITED.values(),
        FAR_VISITED,
        VALUE_CURRENT,
        *SURPRISE.values(),
        *RELATIVE_VALUE.values(),
        *CENTERED.values(),
        *(applies for _, _, applies, _ in COUNT_CURVES),
        *FIRST_VISIT.values(),
        *ARM_REWARD_LAGS,
        *ARM_VISIT_LAGS,
    )
)


# --- The table of models -------------------------------------------------------


@dataclass(frozen=True)
class ContentModel(sf.BaseSeriesModel):
    """One model of the content series (``series_form.BaseSeriesModel``:
    name, layer, question, terms, parent), its terms keys of :data:`TERMS`
    (and of :data:`PREV_TERM_KEYS`), ``arm:session`` first."""

    def __post_init__(self) -> None:
        super().__post_init__()
        # the keys in the order ``model_term_pairs`` builds their terms: the
        # table's terms, then the previous event's (in :data:`PREV_TERM_KEYS`
        # order) (pinned by the rows' tests; no reader needs it since the
        # pairs name each term's key)
        prev = [k for k in PREV_TERM_KEYS.values() if k in self.terms]
        table = [k for k in self.terms if k not in prev]
        if list(self.terms) != [*table, *prev]:
            raise ValueError(
                f"{self.name}: the terms must be in the order of the table's "
                f"terms, then {list(PREV_TERM_KEYS.values())} (those present): "
                f"{self.terms}"
            )

    def known_terms(self) -> set[str]:
        return {*TERMS, *PREV_TERM_KEYS.values()}

    def first_term(self) -> str:
        return ARM_SESSION_KEY


def _keys(keys: Mapping[str, str]) -> tuple[str, ...]:
    return tuple(keys.values())


_BASE_STEPS = (
    ("C0", ARM_SESSION_KEY, "Which arms does content favor in each session?"),
    (
        "C1",
        PLACE_KEY,
        "Is the current arm, the other well of its patch or its patch's trunk "
        "represented more than a well of another patch?",
    ),
    (
        "C2",
        _keys(ARRIVAL_KEYS),
        "Does each place's share change over the visit?",
    ),
    (
        "C3",
        _keys(REW_KEYS),
        "Does a reward on this visit change each place's share?",
    ),
    (
        "C4",
        _keys(REWARD_EFFECT_KEYS),
        "Does the reward effect on each place change with time since arrival?",
    ),
    ("C5", _keys(LEAVING_KEYS), "Does each place's share change before leaving?"),
    (
        "C6",
        CURRENT_WELL_KEY,
        "Is the current arm represented more at some wells than at others?",
    ),
)

#: The base model: the last step of the base.
BASE = "C6"

_QUESTIONS = (
    (
        "Q-familiarity",
        (FAMILIARITY_KEY,),
        "Is a well of another patch represented more when the animal has "
        "visited it recently and often?",
        BASE,
    ),
    (
        "Q-history",
        (FAMILIARITY_KEY, HISTORY_KEY),
        "Is a well of another patch represented less after it paid on its recent "
        "visits?",
        "Q-familiarity",
    ),
    (
        "Q-value",
        (VALUE_KEY,),
        "Is an arm the animal expects to pay represented more or less?",
        BASE,
    ),
    (
        "Q-surprise",
        (VALUE_KEY, *_keys(SURPRISE_KEYS)),
        "Does a reward change each place's share more when it was not expected?",
        "Q-value",
    ),
    (
        "Q-relative-value",
        (VALUE_KEY, *_keys(RELATIVE_VALUE_KEYS)),
        "Does each place's share change when another patch is expected to pay "
        "more than the other well of this patch, beyond each arm's own value?",
        "Q-value",
    ),
    (
        "Q-recency-and-switch",
        (RECENCY_KEY, *_keys(NEVER_KEYS), *_keys(PATCH_SWITCH_KEYS)),
        "Are the wells not visited for long represented more, "
        "and does each place's share change over the visits after a move to a "
        "new patch (on the patch just left too)?",
        BASE,
    ),
    (
        "Q-first-visit",
        _keys(FIRST_VISIT_KEYS),
        "Is each place's share different on the first visit after the animal "
        "moves to a new patch?",
        BASE,
    ),
    (
        "Q-drift",
        _keys(DRIFT_KEYS),
        "Does each place's share change slowly over the session?",
        BASE,
    ),
    (
        "Q-uncertainty",
        (*_keys(DRIFT_KEYS), UNCERTAINTY_KEY),
        "Is an arm the animal is unsure about represented more?",
        "Q-drift",
    ),
    (
        "Q-rule-change",
        _keys(RULE_CHANGE_KEYS),
        "After the reward rule changes, does each place's share change?",
        BASE,
    ),
)


#: The question models whose own terms the joint model does not have (the
#: lead's decisions of 2026-12-03 and 2026-12-11, as the rate series'): in the
#: behavior model the uncertainty is ``value (1 - value) / (n + 1)``, ``n``
#: the evidence count (the joint model with the uncertainty slope is
#: ``joint:unc``); the first visit after a patch switch is a point of the
#: curves over the visits since it (the joint model with the indicators in
#: their place is ``joint:first-visit``); the relative value is made from the
#: same beliefs as the arm's value and is nearly the near well's value with
#: its sign turned (the joint model with it is ``joint:relative-value``).
SUPPLEMENTAL: tuple[str, ...] = (
    "Q-relative-value",
    "Q-first-visit",
    "Q-uncertainty",
)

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
    """A model given by name (of :data:`ALL_MODELS` or :data:`REDUCED_FORMS`)
    or given whole."""
    if isinstance(model, ContentModel):
        return model
    if model in ALL_MODELS:
        return ALL_MODELS[model]
    if model in REDUCED_FORMS:
        return REDUCED_FORMS[model]
    raise ValueError(f"model must be one of {list(ALL_MODELS)}: {model!r}")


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
#: The suffixes of the two variants about the patch switch (as the rate
#: series' ``rate.models.BEFORE_SWITCH_SUFFIX``, ``FIRST_VISIT_SUFFIX``).
BEFORE_SWITCH_SUFFIX = ":before-switch"
FIRST_VISIT_SUFFIX = ":first-visit"
#: The suffix of the name of ``joint:relative-value``.
RELATIVE_VALUE_SUFFIX = ":relative-value"

#: Each patch-switch curve's key -> the first-visit indicator's on its rows.
_SWITCH_TO_FIRST_VISIT = {
    PATCH_SWITCH_KEYS[p]: FIRST_VISIT_KEYS[p] for p in SWITCH_PLACES
}

#: The variants of the joint model (``series_form.variant``, the lead's
#: decisions of 2026-12-03 and 2026-12-11; the rate series has the same but
#: ``joint:unc-visited``), alternative models compared against it
#: (``comparison``), not models of :data:`MODELS`, by name:
#:
#: - ``joint:unc``: the joint model with the uncertainty slope on every leaf
#:   row (:data:`UNCERTAINTY_KEY`), in its place among the questions' terms.
#: - ``joint:unc-visited``: the joint model and the uncertainty slope on the
#:   visited far wells only (:data:`UNCERTAINTY_VISITED_KEY`,
#:   ``content_cohort.FAR_VISITED``; the recency curve acts there too), on
#:   the uncertainty's deviation within the event over those rows, per SD of
#:   that deviation over the unit's visited far-well rows. Read as
#:   ``uncert_visited_arm``: the test of whether the uncertainty adds anything
#:   beyond the trials since an arm's last visit and its earlier visits, which
#:   the recency and familiarity curves hold on the same rows.
#: - ``joint:value-smooth``: the straight-line value slope replaced, in its
#:   place, by a smooth of the value (:data:`VALUE_SMOOTH_KEY`) on
#:   :data:`VALUE_WITHIN_EVENT` (each leaf row's value, the event's mean value
#:   on every other row): with a straight line the event's mean cancels in the
#:   softmax, so the straight-line value slope (on the value's deviation within
#:   the event) is the smooth's limit.
#: - ``joint:evidence``: the joint model and a slope on the log evidence count
#:   on the visited far wells (:data:`EVIDENCE_VISITED_KEY`).
#: - ``joint:first-visit``: the patch-switch curves (by place and on the patch
#:   just left) replaced, each in its place, by the indicator of the first
#:   visit after a switch on the same rows (:data:`FIRST_VISIT_KEYS`; the
#:   lead, 2026-12-11, as the rate series'). Neither model is a limit of the
#:   other (:data:`NOT_NESTED`).
#: - ``joint:before-switch``: the joint model and a curve over the visits until
#:   the next patch switch on the leaf arms of the patch the animal moves to
#:   next (:data:`BEFORE_SWITCH_KEY`). It reads the later visits, as the time
#:   until leaving does: it describes.
#: - ``joint:relative-value``: the joint model and the relative value by place
#:   (:data:`RELATIVE_VALUE_KEYS`): whether the paths to the other patches are
#:   represented more when leaving is worth more than staying, beyond each
#:   arm's own value.
VARIANTS: dict[str, ContentModel] = {
    m.name: m
    for m in (
        sf.variant(
            MODELS["joint"],
            sf.UNCERTAINTY_SUFFIX,
            "Is an arm the animal is unsure about represented more, with every "
            "other term in the model?",
            # every question's terms but the relative value's and the first
            # visit's, in their order
            sf.joint_terms(
                MODELS[BASE].terms, _QUESTIONS, ("Q-relative-value", "Q-first-visit")
            ),
        ),
        sf.variant(
            MODELS["joint"],
            UNCERT_VISITED_SUFFIX,
            "Is a well of another patch the animal is unsure about represented "
            "more, beyond the trials since its last visit and its earlier visits?",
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
            "Is a visited well of another patch represented more or less when "
            "the belief about it rests on more outcomes, with every other term "
            "in the model?",
            (*MODELS["joint"].terms, EVIDENCE_VISITED_KEY),
        ),
        sf.variant(
            MODELS["joint"],
            FIRST_VISIT_SUFFIX,
            "Is the effect of a move to a new patch a step on the first visit only?",
            [_SWITCH_TO_FIRST_VISIT.get(t, t) for t in MODELS["joint"].terms],
        ),
        sf.variant(
            MODELS["joint"],
            BEFORE_SWITCH_SUFFIX,
            "Does content on the next patch's wells change over the last visits "
            "before the animal moves there, with every other term in the model?",
            (*MODELS["joint"].terms, BEFORE_SWITCH_KEY),
        ),
        sf.variant(
            MODELS["joint"],
            RELATIVE_VALUE_SUFFIX,
            "Does each place's share change when another patch is expected to pay "
            "more than the other well of this patch, with every other term in the "
            "model?",
            (*MODELS["joint"].terms, *_keys(RELATIVE_VALUE_KEYS)),
        ),
    )
}

#: ``joint:unc-visited`` by its parent's name (:data:`VARIANTS`).
UNCERTAINTY_VISITED: dict[str, ContentModel] = {
    "joint": VARIANTS[f"joint{UNCERT_VISITED_SUFFIX}"]
}
#: The names of the two variants about the patch switch (:data:`VARIANTS`).
BEFORE_SWITCH_MODEL = f"joint{BEFORE_SWITCH_SUFFIX}"
FIRST_VISIT_MODEL = f"joint{FIRST_VISIT_SUFFIX}"
#: The name of the variant with the relative value (:data:`VARIANTS`).
RELATIVE_VALUE_MODEL = f"joint{RELATIVE_VALUE_SUFFIX}"
#: The variants that are not nested with the joint model: their comparison
#: with it is a ``rival`` (``series_comparison.variant_comparisons``).
NOT_NESTED: tuple[str, ...] = (FIRST_VISIT_MODEL,)

#: Two reduced forms of the joint model (the lead, 2026-12-11): checks of the
#: held-out stage only, not a selection and not models of the run (no fit of
#: the plan reads them; ``comparison.COMPARISONS`` compares the joint model
#: with each): the leaving curves on the current arm and the near trunk only;
#: one drift curve on the far wells (:data:`DRIFT_FAR_KEY`) in place of the
#: four by place.
REDUCED_FORMS: dict[str, ContentModel] = {
    m.name: m
    for m in (
        ContentModel(
            "joint with leaving on current and near_trunk only",
            "joint",
            "Do the leaving curves on the near well and the far trunks add to "
            "the prediction?",
            tuple(
                t
                for t in MODELS["joint"].terms
                if t not in (LEAVING_KEYS["near_well"], LEAVING_KEYS["far_trunk"])
            ),
            "joint",
        ),
        ContentModel(
            "joint with drift on far wells only",
            "joint",
            "Does a drift by place predict better than one drift of the far wells?",
            tuple(
                DRIFT_FAR_KEY if t == DRIFT_KEYS["current"] else t
                for t in MODELS["joint"].terms
                if t == DRIFT_KEYS["current"] or t not in DRIFT_KEYS.values()
            ),
            "joint",
        ),
    )
}

#: Every model by name: :data:`MODELS`, :data:`PREVIOUS_EVENT_ADJUSTED`,
#: :data:`VARIANTS` (the models a run fits; not :data:`REDUCED_FORMS`).
ALL_MODELS: dict[str, ContentModel] = {
    **MODELS,
    **{m.name: m for m in PREVIOUS_EVENT_ADJUSTED.values()},
    **VARIANTS,
}


def previous_event_columns(spec: ContentModel) -> list[str]:
    """The previous event's slopes a model has (:data:`PREV_TERM_KEYS`)."""
    return [c for c, key in PREV_TERM_KEYS.items() if key in spec.terms]


def model_term_pairs(
    model: str | ContentModel, settings: sf.VisitRateSettings
) -> list[tuple[str, Term]]:
    """A model's regression terms, each with the key of the model's term that
    builds it: :data:`TERMS` of each key, in order, then the previous event's
    slopes (:data:`PREV_TERM_KEYS`, in its order); a curve of
    ``settings.held_log_penalties`` at its held log penalty and one of
    ``settings.start_log_penalties`` at its start.

    Raises
    ------
    ValueError
        If a held or start penalty names no curve of the model.
    """
    spec = model_spec(model)
    keys: list[str] = []
    out: list[Term] = []
    for key in spec.terms:
        if key not in PREV_TERM_KEYS.values():
            built = TERMS[key].build(settings)
            keys += [key] * len(built)
            out += built
    for c in previous_event_columns(spec):
        keys.append(PREV_TERM_KEYS[c])
        out.append(Slope(c, settings.weak_log_penalty, support=PREV_HAS[c]))
    return list(zip(keys, sf.with_given_penalties(out, settings), strict=True))


def model_terms(
    model: str | ContentModel, settings: sf.VisitRateSettings
) -> list[Term]:
    """A model's regression terms (:func:`model_term_pairs` without the
    keys)."""
    return [t for _, t in model_term_pairs(model, settings)]
