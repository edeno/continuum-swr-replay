"""The visit rate series: event starts during the well visits, one model for each question.

This module holds the columns the models read, the term keys and the table of
models, and builds a model's terms and design. The fit is ``fit.py``
(with the family of a fit, the rows of a model and of a unit, and the counts
along each curve's axis that each record keeps); what is read from one fit is
``readings``.

The series has three layers (:data:`MODELS`, the one table of its models):

- the base, a short chain ``B0`` to ``B7`` (the structure of a visit), each
  step its parent's terms and one term more;
- one model for each question (``Q-...``): the base and that question's term;
- the joint model: the base and every question's term but the uncertainty's
  and the first visit's (:data:`SUPPLEMENTAL`, the lead's decisions of
  2026-12-03 and 2026-12-11) and the relative value's.

Beside the table, the variants of the joint model (:data:`VARIANTS`,
``series_form.variant``): ``joint:unc`` (with the uncertainty slope),
``joint:value-smooth`` (the value as a smooth),
``joint:evidence`` (with a slope on the log evidence count),
``joint:relative-value`` (with the relative value of the next choice),
``joint:before-switch`` (with a curve over the visits until the next patch
switch) and ``joint:first-visit`` (one indicator of the first visit after a
patch switch in place of the curve); :data:`ALL_MODELS` holds both.

Each model is a name, its layer, its question, its terms (keys of
:data:`TERMS`, in mgcv notation) and its parent. :func:`model_terms` builds a
model's terms from the table; a term whose covariate or design is not built
yet is in the table with the reason, and the builder refuses every model that
has it (:class:`NotBuiltError`). So a later term needs only its definition in
:data:`TERMS`.

One fit for each unit of the fit (``VisitRateSettings.fit_by``: a recording
day or an animal, ``fit_by.BEHAVIOR_FIT_BY``; or a session, for the
validation and comparison) and each kind (SWR, No SWR), by the shared fitter
(``analysis.regression``): penalized maximum likelihood, Poisson with the
offset ``log(exposure)``, on the in-visit at-risk bins of the visit time-bin
design (``replay_models.visit_design.visit_timebins``; the two kinds share one
risk set). Inside a unit each session keeps its own intercept (the baseline,
:data:`BASELINE`); every other term is shared.

The form of the base up to B4 (mgcv notation; ``rew`` is :data:`REWARD`):
``session + s(t_arr) + rew + s(t_arr, by = rew) + s(t_leave)``. The
reward-effect curve ``s(t_arr, by = rew)`` is zero on the rows with ``rew``
0 and sums to zero over the unit's rows with ``rew`` 1 (each bin once, not
weighted by its at-risk seconds), so ``rew``'s coefficient is the mean of the
reward effect over the unit's rewarded bins and the curve is how the effect
changes with time since arrival. The reward effect at a time ``t`` since
arrival is the coefficient plus the curve there (``readings.reward_effect_rows``).

The outcome ``rew`` of a bin is THIS visit's outcome from the moment it is
known: 1 from the pump onset of a rewarded visit on, 0 before it and 0 on a
visit with no reward (:func:`outcome_columns`). So ``rew`` 0 holds two
states, a rewarded visit before its pump onset and a visit with no reward; the
counts keep them apart (:data:`STATES`), and where no visit with no reward has
data the reward effect rests on the rows before the pump and on the penalty.
The outcomes of earlier visits are the reward history (``Q-history``: lag 1 is
the visit before), coded +1/2, -1/2, and 0 where the session has no such
visit, so that no bin is dropped for a missing past outcome.

Every curve over time (the arrival curve, the reward-effect curve, the
leaving curve) is a cubic P-spline on the log axis ``log(t + c)``, ``c`` the
setting ``axis_constant_s`` (:data:`AXIS_CONSTANT_S`), with knots evenly
spaced on that axis over a range set in seconds (:data:`CLOCK_BASES`; a
clock beyond its range is clamped). The curves' grids and the counts along
their axes are in seconds, at points even on the log axis
(:func:`clock_cells`). The curves' penalties follow the fitter's rule
(``sessions.PENALTY_RULES``, applied by ``sessions.fit_units``): chosen by
REML in an animal's fit; held at its animal's values in a day's or a
session's fit.
A penalty held at a given value is a setting (``held_log_penalties``). Each
simple coefficient that is read (``rew``) carries the weak penalty (a Normal
prior of mean 0 and SD :data:`WEAK_PRIOR_SD`); the intercepts are not
penalized. The bands are conditional on the chosen penalties.

Each unit's design is built on that unit's own rows (``fit.fit_visit_rate``;
a unit with no row of ``rew`` 1 leaves out the reward-effect curve), so its
curves are centered on its own rows and, with its penalties given, its fit
does not depend on the other units in the run.

The cohort step (``visit_cohort.cohort_rows``): ``visit_timebins`` of a session and
kind -> ``select_analyzed_events`` (the only filter of the bins) -> the outcome
columns -> with ``qvals``, each bin's visit covariates
(``visit_covariates``: value, uncertainty, the trials since the rule change,
the visits since the patch entry, the trials since the well's previous visit
and their flags, one to one). At the fit, a
model's rows are the bins with every column it reads (``fit.model_rows``),
counted; a missing visit covariate does not drop a bin
(:data:`NEUTRAL_FILLED`): the unit step (``fit.unit_rows``) sets it to the
neutral value and counts it, so every model of the series reads every
in-visit bin. No bin is dropped for its time since arrival.

The question terms that read a visit covariate (the unit step builds their
columns on the unit's rows):

- ``value`` and ``uncert``: one slope each, with the weak penalty. As every
  continuous slope of the shared fitter, the column enters divided by its SD
  over the unit's bins (the convention's "per SD"; the prior SD is in that
  unit); ``readings.slope_readings`` gives each slope per that SD, per raw unit
  (probability, probability squared) and per SD of the unit's visits. Which
  is reported is not chosen here.
- ``rel_value`` (``Q-relative-value``, ``joint:relative-value``; not in the
  joint model): one slope with the weak penalty, as ``value``, on the value of
  leaving the patch less the value of staying, for the animal's next choice
  (``visit_covariates.RELATIVE_VALUE``): the larger of the other two patches'
  mean beliefs less the belief about the other well of this patch.
- ``rew:value``: ``rew`` times the value less the unit's mean value over its
  visits (:data:`REW_X_VALUE`; the constant is recorded), so that ``rew``
  stays the reward effect at the unit's mean value.
- ``s(since_rule_change)``, ``s(since_patch_switch)``: each a level and a
  curve, applying only after the session's first real change or switch
  (DECIDED, lead, 2026-11-29, 18:14: "neutral - the curve applies only after
  a real change."): a 0/1 term after the change with the weak penalty, and a
  curve on ``log(1 + n)`` (:data:`COUNT_BASES`, the penalty chosen by REML),
  zero where it does not apply (:data:`APPLIES`: before the first change, or
  where the count is missing) and summing to zero over the rows where it
  does, as ``rew`` and the reward-effect curve.
- ``s(log(since_visit))`` and ``never_visited`` (``Q-recency``; the lead,
  2026-12-27): how long ago the animal was last at the well it is at. A curve
  on the log of the trials since the well's visit before the present one
  (``series_form.recency_smooth``, the content series' recency curve; the
  count clipped to 1 to 200 trials, the penalty chosen by REML), on the
  visits to a well visited before in the session, summing to zero over their
  rows; and a level, with the weak penalty, on the visits to a well not
  visited before. While the animal goes back and forth in a patch the count is
  3, but on the first and the second visit after a patch switch the well has
  gone unvisited for a while, and the curve over the visits since the switch
  alone would take that.

The well (B7, the last step of the base; lead, 2026-12-01, D46): one level
for each well (:data:`WELLS`), the visit's well (:data:`WELL`, the port of
its port experience), as one 0/1 column per well (:data:`WELL_COLUMNS`), each
with the weak penalty and no reference well. With each session's own
baseline the six columns sum to the baselines' columns, so the likelihood
does not see the levels' mean: the weak penalty, the same on every level,
sets it to zero (exactly, when every well has its level in the unit). A level
is read as the well's deviation from the mean of the unit's wells with a
level, each well once (``summaries.WELL_LEVEL_ESTIMANDS``): the
log rate ratio of a bin at that well against the mean over the wells, the
other terms equal. A well with too few visits in a unit is left out by the
support rule: its rows stay in the fit with no column of their own, so that
well becomes the reference of the raw well coefficients and the session
baselines fit its rows; the readings stay right, because they are re-centered
on the unit's wells with a level (nothing reads the baselines).

Every model of :data:`MODELS` builds; the question models and the joint model
have the base B7. :func:`on_b4` gives a question's model on B4, a lighter test
path for a question's own terms on bins without event times (the simulation
engine's), which cannot carry the history terms. Every term's predictors pass
the timing check when it is built (:func:`terms_of`).

The fit's family (``fit.SeriesFamily``) says what is fitted: the rate of a
kind (``fit.RATE_FAMILY``, the default), or the kind given an event, a
Bernoulli model on the events with the same terms and rules
(``event_kind_model``).

The two clocks that count down reference the future
(``covariate_timing.FUTURE_REFERENCING``): this model describes; it does not
predict.

The event history (B5 and B6, :mod:`.event_history`): a bin's past events
are the analyzed events of its visit that ended at or before its first
at-risk instant (``risk_start_s``: its left edge, or the end of the dead time
after an event ongoing there), within 5 s, each lag from the event's end to
that instant (so at least the dead time, ``visit_cohort.MIN_LAG_S``); B5
adds a curve over ``log(lag + c)`` (``c`` the setting
``history_axis_constant_s``) from ``MIN_LAG_S`` to 5 s, from each past event
of the same kind's end,
summed over those events and held at zero at 5 s, and B6 the same for the
other kind. The cohort step joins each bin's lags
(:func:`.visit_cohort.history_columns`).
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.design import (
    Design,
    DesignCache,
    build_design,
)
from continuum_swr_replay.analysis.regression.support import require_tested_penalized
from continuum_swr_replay.analysis.regression.terms import (
    Category,
    LinearFunctional,
    Offset,
    Slope,
    Term,
)
from continuum_swr_replay.data_loaders.constants import WELL_ARMS

from .. import series_form as sf
from .. import series_readings as sr
from ..covariate_timing import assert_predictor_timing
from ..series_form import (
    ARRIVAL,
    AXIS_CONSTANT_S,
    AXIS_CONSTANT_SENSITIVITY_S,
    AXIS_COUNTS,
    CLOCK_BASES,
    CLOCK_GRID_POINTS,
    COEFFICIENT_LEFT_OUT,
    COUNT_BASES,
    COUNT_FLAG,
    COUNT_GRID,
    DRIFT_BASIS,
    DRIFT_GRID_STEP,
    FIT_NOT_KEPT,
    LAG_N_BASIS,
    LAGS,
    LAYERS,
    LEAVING,
    LOG_ARRIVAL,
    LOG_COUNT,
    LOG_LEAVING,
    NO_VALUE_REASONS,
    NO_VISIT_SD,
    NOT_IN_MODEL,
    PAST_OUTCOME_COLUMNS,
    PAST_STATES,
    REWARD,
    STATES,
    TERM_LEFT_OUT,
    TRIAL,
    UNIT,
    VALUE_NOT_FINITE,
    VISIT_REWARDED,
    WEAK_PRIOR_SD,
    WEAK_PRIOR_SD_SENSITIVITY,
    WELL,
    BaseSeriesModel,
    TermDefinition,
    VisitRateSettings,
    cell_index,
    clock_cells,
    clock_grid,
    coefficient_left_out,
    curve_applies,
    curve_terms,
    drift_grid,
    fit_not_kept,
    no_value,
    no_value_reason,
    outcome_columns,
    state_index,
    term_left_out,
    unit_columns,
)
from ..visit_cohort import EXPOSURE, RESPONSE, CohortRows
from ..visit_covariates import (
    AFTER_PATCH_SWITCH,
    AFTER_RULE_CHANGE,
    BEFORE_PATCH_SWITCH,
    RELATIVE_VALUE,
    SINCE_PATCH_SWITCH,
    SINCE_RULE_CHANGE,
    SINCE_WELL_VISIT,
    UNCERTAINTY,
    UNTIL_PATCH_SWITCH,
    VALUE,
    VISITED_BEFORE,
)
from . import event_history as eh

__all__ = [
    "model_spec",
    "require_weak_penalty",
    "ALL_MODELS",
    "APPLIES",
    "DesignCache",
    "ARRIVAL",
    "ARRIVAL_KEY",
    "ARRIVAL_TERM",
    "AXIS_CONSTANT_S",
    "AXIS_CONSTANT_SENSITIVITY_S",
    "AXIS_COUNTS",
    "BASE",
    "BASELINE",
    "BASELINE_KEY",
    "BEFORE_SWITCH_KEY",
    "BEFORE_SWITCH_MODEL",
    "CLOCK_BASES",
    "CLOCK_GRID_POINTS",
    "COEFFICIENT_LEFT_OUT",
    "COUNT_BASES",
    "COUNT_CURVE_TERMS",
    "COUNT_GRID",
    "COUNT_FLAG",
    "COUNT_NOT_APPLIED",
    "COUNT_TERMS",
    "CohortRows",
    "DERIVED_TIMING",
    "DRIFT_BASIS",
    "DRIFT_GRID_STEP",
    "DRIFT_KEY",
    "DRIFT_TERM",
    "EVIDENCE",
    "EVIDENCE_KEY",
    "EXPOSURE",
    "FIRST_VISIT",
    "FIRST_VISIT_KEY",
    "FIRST_VISIT_MODEL",
    "FIT_NOT_KEPT",
    "HISTORY_OTHER_KEY",
    "HISTORY_OTHER_TERM",
    "HISTORY_SELF_KEY",
    "HISTORY_SELF_TERM",
    "LAGS",
    "LAG_N_BASIS",
    "LAG_TERM",
    "LAYERS",
    "LEAVING",
    "LEAVING_KEY",
    "LEAVING_TERM",
    "LOG_ARRIVAL",
    "LOG_COUNT",
    "LOG_LEAVING",
    "LOG_SINCE_WELL_VISIT",
    "MODELS",
    "NEUTRAL_FILLED",
    "NEVER_KEY",
    "NEVER_VISITED",
    "NOT_IN_MODEL",
    "NOT_NESTED",
    "NO_VALUE_REASONS",
    "NO_VISIT_SD",
    "NotBuiltError",
    "PAST_OUTCOME_COLUMNS",
    "PAST_STATES",
    "PATCH_SWITCH_KEY",
    "READ_SLOPES",
    "RECENCY_KEY",
    "RECENCY_TERM",
    "RELATIVE_VALUE_KEY",
    "RELATIVE_VALUE_MODEL",
    "RESPONSE",
    "REWARD",
    "REWARD_EFFECT_KEY",
    "REWARD_EFFECT_TERM",
    "REWARD_HISTORY_KEY",
    "REWARD_KEY",
    "REW_X_VALUE",
    "REW_X_VALUE_KEY",
    "RULE_CHANGE_KEY",
    "STATES",
    "SUPPLEMENTAL",
    "SeriesModel",
    "TERMS",
    "TERM_LEFT_OUT",
    "TRIAL",
    "TermDefinition",
    "UNCERTAINTY_KEY",
    "UNCERTAINTY_MODEL",
    "UNIT",
    "VALUE_KEY",
    "VALUE_SMOOTH_KEY",
    "VALUE_SMOOTH_TERM",
    "VARIANTS",
    "VALUE_NOT_FINITE",
    "VISIT_REWARDED",
    "VisitRateSettings",
    "WEAK_PRIOR_SD",
    "WEAK_PRIOR_SD_SENSITIVITY",
    "WELL",
    "WELL_COLUMNS",
    "WELL_KEY",
    "WELLS",
    "build_visit_rate_design",
    "cell_index",
    "clock_cells",
    "clock_grid",
    "coefficient_left_out",
    "curve_applies",
    "curve_terms",
    "drift_grid",
    "first_visit",
    "fit_not_kept",
    "model_terms",
    "no_value",
    "no_value_reason",
    "on_b4",
    "outcome_columns",
    "recency_columns",
    "state_index",
    "term_left_out",
    "terms_of",
    "timing_atoms",
    "unit_columns",
    "well_columns",
    "well_terms",
]

# --- The columns the model reads -------------------------------------------

#: ``rew`` times the value centered on the unit's mean over its visits
#: (:func:`unit_rows` makes it): the column of ``rew:value``.
REW_X_VALUE = "reward_this_visit_x_value_centered"
#: The log evidence count of the belief about the visited well, ``log(n +
#: 1)`` with ``n`` from its mean and variance
#: (``visit_covariates.evidence_count``; :func:`model_rows` makes it, NaN
#: where either is missing, which the unit step sets to the unit's mean over
#: its visits): the column of ``joint:evidence``'s slope.
EVIDENCE = "log1p_evidence_count_chosen_arm"
#: 1 on the first visit after a patch switch, else 0 (:func:`first_visit`;
#: :func:`model_rows` makes it): the column of ``joint:first-visit``'s slope.
FIRST_VISIT = "first_visit_after_patch_switch"
#: The log of the trials since the visited well's visit before the present one,
#: clipped to ``series_form.RECENCY_TRIALS`` (:func:`recency_columns`): the
#: axis of the recency curve. Where the well was not visited before it holds
#: the stand-in's log, which the curve does not read (its ``by``,
#: ``visit_covariates.VISITED_BEFORE``, is 0 there).
LOG_SINCE_WELL_VISIT = f"log_{SINCE_WELL_VISIT}"
#: 1 on the rows of a visit to a well not visited before in the session, else
#: 0 (:func:`recency_columns`): the column of ``never_visited``.
NEVER_VISITED = "well_never_visited_before"
#: The covariates a missing value of which is set to the neutral value at the
#: unit (:func:`unit_rows`) in place of dropping the bin: value,
#: uncertainty and relative value to the unit's mean over its visits, the
#: rule-change count to no contribution of its curve.
NEUTRAL_FILLED: tuple[str, ...] = (
    VALUE,
    UNCERTAINTY,
    RELATIVE_VALUE,
    SINCE_RULE_CHANGE,
    AFTER_RULE_CHANGE,
)
#: The wells, in order (``data_loaders.constants.WELL_ARMS``).
WELLS: tuple[int, ...] = tuple(WELL_ARMS)
#: Each well's 0/1 column: 1 on the rows of a visit at that well
#: (:func:`well_columns` makes them); each is a level of the well term
#: (:func:`well_terms`).
WELL_COLUMNS: dict[int, str] = {w: f"at_well_{w}" for w in WELLS}


#: Every model's baseline: the intercept, copied for each session in a fit of
#: several sessions.
BASELINE: tuple[str, ...] = ("(Intercept)",)

# --- The term keys ----------------------------------------------------------

#: The keys of :data:`TERMS` (mgcv notation), one constant for each: every
#: use of a term's key in the code reads its constant.
BASELINE_KEY = "session"
ARRIVAL_KEY = "s(t_arr)"
REWARD_KEY = "rew"
REWARD_EFFECT_KEY = "s(t_arr, by = rew)"
LEAVING_KEY = "s(t_leave)"
HISTORY_SELF_KEY = "s(lag, by = H_self)"
HISTORY_OTHER_KEY = "s(lag, by = H_other)"
REWARD_HISTORY_KEY = "s(log(lag), by = R_past)"
VALUE_KEY = "value"
REW_X_VALUE_KEY = "rew:value"
#: The relative value of the next choice (``Q-relative-value``,
#: ``joint:relative-value``): not a term of the joint model.
RELATIVE_VALUE_KEY = "rel_value"
DRIFT_KEY = "s(trial)"
UNCERTAINTY_KEY = "uncert"
#: The value as a smooth (``joint:value-smooth``) and the slope on the log
#: evidence count (``joint:evidence``): terms of the variants only.
VALUE_SMOOTH_KEY = "s(value)"
EVIDENCE_KEY = "evidence"
RULE_CHANGE_KEY = "s(since_rule_change)"
#: The curve over the trials since the visited well's visit before the present
#: one, on the wells visited before, and the level of a visit to a well not
#: visited before.
RECENCY_KEY = "s(log(since_visit))"
NEVER_KEY = "never_visited"
PATCH_SWITCH_KEY = "s(since_patch_switch)"
#: The curve over the visits until the next patch switch
#: (``joint:before-switch``) and the indicator of the first visit after one
#: (``Q-first-visit``, ``joint:first-visit``): not terms of the joint model.
BEFORE_SWITCH_KEY = "s(until_patch_switch)"
FIRST_VISIT_KEY = "first_visit"
WELL_KEY = "well"

#: Each count curve's ``by``: 1 on the rows where the curve applies
#: (:func:`unit_rows`), else 0, where the curve is zero.
APPLIES: dict[str, str] = {
    SINCE_RULE_CHANGE: "rule_change_curve_applies",
    SINCE_PATCH_SWITCH: "patch_switch_curve_applies",
    UNTIL_PATCH_SWITCH: "before_switch_curve_applies",
}
#: The name of the rows where a count is known and its curve does not apply.
COUNT_NOT_APPLIED: dict[str, str] = {
    SINCE_RULE_CHANGE: "before_first_change",
    SINCE_PATCH_SWITCH: "before_first_change",
    UNTIL_PATCH_SWITCH: "after_last_change",
}


def first_visit(rows: pd.DataFrame) -> np.ndarray:
    """1.0 on the rows of the first visit after a patch switch, else 0.0 (the
    session's first visit, which no switch is before, is 0), shape
    ``(n_rows,)``."""
    return (
        curve_applies(rows, SINCE_PATCH_SWITCH)
        & (rows[SINCE_PATCH_SWITCH].to_numpy(dtype=float) == 0)
    ).astype(float)


#: The term key of each count curve.
COUNT_TERMS: dict[str, str] = {
    RULE_CHANGE_KEY: SINCE_RULE_CHANGE,
    PATCH_SWITCH_KEY: SINCE_PATCH_SWITCH,
    BEFORE_SWITCH_KEY: UNTIL_PATCH_SWITCH,
}


def recency_columns(rows: pd.DataFrame) -> pd.DataFrame:
    """``rows`` with :data:`LOG_SINCE_WELL_VISIT` and :data:`NEVER_VISITED`,
    from the visit's count and whether its well was visited before
    (``visit_covariates.SINCE_WELL_VISIT``, ``VISITED_BEFORE``)."""
    trials = np.clip(rows[SINCE_WELL_VISIT].to_numpy(dtype=float), *sf.RECENCY_TRIALS)
    return rows.assign(
        **{
            LOG_SINCE_WELL_VISIT: np.log(trials),
            NEVER_VISITED: 1.0 - rows[VISITED_BEFORE].to_numpy(dtype=float),
        }
    )


def well_columns(rows: pd.DataFrame) -> pd.DataFrame:
    """``rows`` with each well's 0/1 column (:data:`WELL_COLUMNS`), 1 where
    :data:`WELL` is that well."""
    well = rows[WELL].to_numpy(dtype=float)
    return rows.assign(
        **{column: (well == w).astype(float) for w, column in WELL_COLUMNS.items()}
    )


def well_terms(settings: VisitRateSettings) -> list[Term]:
    """The well term: a slope on each well's 0/1 column
    (:data:`WELL_COLUMNS`), each with the weak penalty and no reference
    well."""
    return [Slope(WELL_COLUMNS[w], settings.weak_log_penalty) for w in WELLS]


class NotBuiltError(ValueError):
    """A model has a term whose covariate or design is not built yet."""


#: ``rew`` as the ``by`` of the reward-effect curve (a category used only as
#: a ``by``, so not a term: its penalty is not read).
_REW = Category(REWARD, (0, 1), 0, "none")
#: Whether the visited well was visited before, as the ``by`` of the recency
#: curve.
_VISITED = Category(VISITED_BEFORE, (0, 1), 0, "none")


#: Every term of the series, by its key.
TERMS: dict[str, TermDefinition] = {
    t.key: t
    for t in (
        TermDefinition(
            BASELINE_KEY,
            "one baseline for each session (the intercept, copied per session)",
            build=lambda settings: [],
        ),
        TermDefinition(
            ARRIVAL_KEY,
            "a curve over time since the first poke-in, shared by both outcomes",
            reads=(ARRIVAL,),
            build=lambda settings: [sf.clock_smooth(ARRIVAL, settings)],
        ),
        TermDefinition(
            REWARD_KEY,
            "this visit's outcome from the pump onset on (one coefficient, the "
            "weak penalty)",
            reads=(REWARD,),
            build=lambda settings: [Slope(REWARD, settings.weak_log_penalty)],
        ),
        TermDefinition(
            REWARD_EFFECT_KEY,
            "the reward-effect curve: how the reward effect changes with time "
            "since arrival (zero where rew is 0, summing to zero over the rows "
            "where rew is 1)",
            reads=(ARRIVAL, REWARD),
            build=lambda settings: [
                sf.clock_smooth(ARRIVAL, settings, by=_REW, levels=(1,))
            ],
        ),
        TermDefinition(
            LEAVING_KEY,
            "a curve over time until the final poke-out",
            reads=(LEAVING,),
            build=lambda settings: [sf.clock_smooth(LEAVING, settings)],
            descriptive=True,
        ),
        TermDefinition(
            HISTORY_SELF_KEY,
            "history of events of the same kind in the visit: a curve over "
            "log(lag + c) from the end of each past event of the kind (within "
            "5 s), summed over those events; 0 with none",
            reads=(eh.SAME_KIND_LAGS,),
            build=lambda settings: [
                eh.history_smooth(
                    eh.LOG_SAME_KIND,
                    settings.history_axis_constant_s,
                    sf.START_LOG_PENALTY,
                )
            ],
        ),
        TermDefinition(
            HISTORY_OTHER_KEY,
            "history of events of the other kind in the visit: a curve over "
            "log(lag + c) from the end of each past event of the other kind "
            "(within 5 s), summed over those events; 0 with none",
            reads=(eh.OTHER_KIND_LAGS,),
            build=lambda settings: [
                eh.history_smooth(
                    eh.LOG_OTHER_KIND,
                    settings.history_axis_constant_s,
                    sf.START_LOG_PENALTY,
                )
            ],
        ),
        TermDefinition(
            WELL_KEY,
            "one level for each well (the visit's well): a 0/1 column per well, "
            "each with the weak penalty and no reference well, so the penalty "
            "sets the levels' mean, which the session baselines leave unseen, "
            "to zero (a well left out by the support rule becomes the "
            "reference)",
            reads=(WELL,),
            build=well_terms,
        ),
        TermDefinition(
            REWARD_HISTORY_KEY,
            "a curve over the outcomes of the last ten visits, lag 1 the visit before",
            reads=PAST_OUTCOME_COLUMNS,
            build=lambda settings: [sf.lag_functional(PAST_OUTCOME_COLUMNS)],
        ),
        TermDefinition(
            VALUE_KEY,
            "the value of the visited well (the belief mean before the outcome, "
            "probability; the weak penalty)",
            reads=(VALUE,),
            build=lambda settings: [Slope(VALUE, settings.weak_log_penalty)],
        ),
        TermDefinition(
            REW_X_VALUE_KEY,
            "the outcome times the value of the visited well centered on the "
            "unit's mean over its visits (the weak penalty), so that rew is the "
            "reward effect at the unit's mean value",
            reads=(REWARD, VALUE),
            build=lambda settings: [Slope(REW_X_VALUE, settings.weak_log_penalty)],
        ),
        TermDefinition(
            RELATIVE_VALUE_KEY,
            "the value of leaving the patch less the value of staying, for the "
            "next choice: the better other patch's mean belief less the belief "
            "about the other well of this patch, before the outcome "
            "(probability; the weak penalty; Q-relative-value, "
            "joint:relative-value)",
            reads=(RELATIVE_VALUE,),
            build=lambda settings: [Slope(RELATIVE_VALUE, settings.weak_log_penalty)],
        ),
        TermDefinition(
            DRIFT_KEY,
            "a drift over the session: a curve over the visit's place among the "
            "session's port experiences",
            reads=(TRIAL,),
            build=lambda settings: [sf.drift_smooth()],
        ),
        TermDefinition(
            UNCERTAINTY_KEY,
            "the uncertainty of the belief about the visited well (its variance, "
            "probability squared; the weak penalty)",
            reads=(UNCERTAINTY,),
            build=lambda settings: [Slope(UNCERTAINTY, settings.weak_log_penalty)],
        ),
        TermDefinition(
            VALUE_SMOOTH_KEY,
            "the value of the visited well as a smooth (its penalty chosen by "
            "REML; the straight line is its limit; joint:value-smooth)",
            reads=(VALUE,),
            build=lambda settings: [sf.value_smooth(VALUE, settings)],
        ),
        TermDefinition(
            EVIDENCE_KEY,
            "the log evidence count of the belief about the visited well, "
            "log(n + 1), n = value (1 - value) / variance - 1 (the weak "
            "penalty; joint:evidence)",
            reads=(VALUE, UNCERTAINTY),
            build=lambda settings: [Slope(EVIDENCE, settings.weak_log_penalty)],
        ),
        TermDefinition(
            RULE_CHANGE_KEY,
            "a curve over the trials since the reward rule changed, on log(1 + n)",
            reads=(SINCE_RULE_CHANGE, AFTER_RULE_CHANGE),
            build=lambda settings: sf.count_smooth(
                SINCE_RULE_CHANGE, APPLIES[SINCE_RULE_CHANGE], settings
            ),
        ),
        TermDefinition(
            RECENCY_KEY,
            "a curve over log trials since the visited well's visit before the "
            "present one, on the visits to a well visited before in the session",
            reads=(SINCE_WELL_VISIT, VISITED_BEFORE),
            build=lambda settings: [
                sf.recency_smooth(LOG_SINCE_WELL_VISIT, by=_VISITED, levels=(1,))
            ],
        ),
        TermDefinition(
            NEVER_KEY,
            "1 on a visit to a well not visited before in the session (the weak "
            "penalty), against a well visited before at the recency curve's mean",
            reads=(VISITED_BEFORE,),
            build=lambda settings: [Slope(NEVER_VISITED, settings.weak_log_penalty)],
        ),
        TermDefinition(
            PATCH_SWITCH_KEY,
            "a curve over the visits since the animal entered the present patch, "
            "on log(1 + n)",
            reads=(SINCE_PATCH_SWITCH, AFTER_PATCH_SWITCH),
            build=lambda settings: sf.count_smooth(
                SINCE_PATCH_SWITCH, APPLIES[SINCE_PATCH_SWITCH], settings
            ),
        ),
        TermDefinition(
            BEFORE_SWITCH_KEY,
            "a curve over the visits until the animal leaves the present patch, "
            "on log(1 + n), in the stays that a switch ends "
            "(joint:before-switch). It reads the later visits: it describes",
            reads=(UNTIL_PATCH_SWITCH, BEFORE_PATCH_SWITCH),
            build=lambda settings: sf.count_smooth(
                UNTIL_PATCH_SWITCH, APPLIES[UNTIL_PATCH_SWITCH], settings
            ),
            descriptive=True,
        ),
        TermDefinition(
            FIRST_VISIT_KEY,
            "1 on the first visit after a patch switch, against every other "
            "visit (the weak penalty; Q-first-visit, joint:first-visit)",
            reads=(SINCE_PATCH_SWITCH, AFTER_PATCH_SWITCH),
            build=lambda settings: [Slope(FIRST_VISIT, settings.weak_log_penalty)],
        ),
    )
}


# --- The table of models -------------------------------------------------------


@dataclass(frozen=True)
class SeriesModel(BaseSeriesModel):
    """One model of the rate series (``series_form.BaseSeriesModel``): its
    terms keys of :data:`TERMS`, ``"session"`` first."""

    def known_terms(self) -> Collection[str]:
        return TERMS

    def first_term(self) -> str:
        return BASELINE_KEY


_BASE_STEPS = (
    ("B0", BASELINE_KEY, "How common is each kind?"),
    ("B1", ARRIVAL_KEY, "Does the rate change over the visit?"),
    ("B2", REWARD_KEY, "Is the rate different after a reward?"),
    (
        "B3",
        REWARD_EFFECT_KEY,
        "Does the reward effect change with time since arrival?",
    ),
    (
        "B4",
        LEAVING_KEY,
        "Does the rate change before leaving, beyond what the event rule gives?",
    ),
    ("B5", HISTORY_SELF_KEY, "Do events of a kind come in clusters?"),
    ("B6", HISTORY_OTHER_KEY, "Does one kind follow the other?"),
    ("B7", WELL_KEY, "Does the rate differ between the wells?"),
)

#: The base model: the last step of the base.
BASE = "B7"

_QUESTIONS = (
    (
        "Q-history",
        (REWARD_HISTORY_KEY,),
        "Does reward history beyond this visit's outcome matter?",
        BASE,
    ),
    (
        "Q-value",
        (VALUE_KEY,),
        "Are events more or less frequent at a well the animal expects to pay?",
        BASE,
    ),
    (
        "Q-surprise",
        (VALUE_KEY, REW_X_VALUE_KEY),
        "Does a reward change the rate more when it was not expected?",
        BASE,
    ),
    (
        "Q-relative-value",
        (VALUE_KEY, RELATIVE_VALUE_KEY),
        "Are events more or less frequent when another patch is expected to pay "
        "more than the other well of this patch, beyond this well's own value?",
        "Q-value",
    ),
    ("Q-drift", (DRIFT_KEY,), "Does the rate change slowly over the session?", BASE),
    (
        "Q-uncertainty",
        (UNCERTAINTY_KEY,),
        "Are events more frequent when the animal is unsure about this well?",
        BASE,
    ),
    (
        "Q-uncertainty-drift",
        (DRIFT_KEY, UNCERTAINTY_KEY),
        "Are events more frequent when the animal is unsure about this well, "
        "with the drift over the session in the model?",
        "Q-drift",
    ),
    (
        "Q-rule-change",
        (RULE_CHANGE_KEY,),
        "Does the rate change after the reward rule changes?",
        BASE,
    ),
    (
        "Q-recency",
        (RECENCY_KEY, NEVER_KEY),
        "Does the rate depend on how long ago the animal was last at the well?",
        BASE,
    ),
    (
        "Q-patch-switch",
        (PATCH_SWITCH_KEY,),
        "Does the rate differ just after the animal moves to a new patch?",
        BASE,
    ),
    (
        "Q-first-visit",
        (FIRST_VISIT_KEY,),
        "Is the rate different on the first visit after the animal moves to a "
        "new patch?",
        BASE,
    ),
)


#: The question models whose terms the joint model does not have (the
#: lead's decision of 2026-12-03): in the behavior model the uncertainty is
#: ``value (1 - value) / (n + 1)``, ``n`` the evidence count, so it is not a
#: covariate of its own. The two models stay (the uncertainty against its
#: parent), and the joint model with it is ``joint:unc`` (:data:`VARIANTS`).
#: The first visit after a patch switch is a point of the curve over the
#: visits since it, which the joint model has (the lead, 2026-12-11): the
#: joint model with the one indicator in the curve's place is
#: ``joint:first-visit``. The relative value of the next choice is made of the
#: same beliefs as the value, and because the beliefs about the patches not
#: visited return to 0.5 within a few trials it is nearly the other well's
#: value with its sign turned: the joint model with it is
#: ``joint:relative-value``.
SUPPLEMENTAL: tuple[str, ...] = (
    "Q-uncertainty",
    "Q-uncertainty-drift",
    "Q-first-visit",
    "Q-relative-value",
)

#: The models of the series, by name, in the order of the layers.
MODELS: dict[str, SeriesModel] = sf.series_models(
    SeriesModel,
    _BASE_STEPS,
    BASE,
    _QUESTIONS,
    "What is each question's effect with every other question's term in the model?",
    supplemental=SUPPLEMENTAL,
)

#: The suffixes of the two variants about the patch switch, the rate
#: series' own (:data:`VARIANTS`).
BEFORE_SWITCH_SUFFIX = ":before-switch"
FIRST_VISIT_SUFFIX = ":first-visit"
#: The suffix of the variant with the relative value of the next choice (the
#: content series' ``content.models.RELATIVE_VALUE_SUFFIX``).
RELATIVE_VALUE_SUFFIX = ":relative-value"

#: The variants of the joint model (``series_form.variant``), alternative
#: models compared against it (``comparison``), not models of
#: :data:`MODELS`, by name:
#:
#: - ``joint:unc``: the joint model with the uncertainty slope, in its place
#:   among the questions' terms: the joint model as it was before the lead's
#:   decision of 2026-12-03, and the recency's terms.
#: - ``joint:value-smooth``: the straight-line value slope replaced, in its
#:   place, by a smooth of the value on the same rows
#:   (:data:`VALUE_SMOOTH_KEY`); ``rew:value`` stays a straight line. The
#:   smooth is centered with the second-order penalty, so its limit is the
#:   straight line (unpenalized there, where the slope has the weak penalty).
#: - ``joint:evidence``: the joint model and a slope on the log evidence count
#:   (:data:`EVIDENCE_KEY`).
#: - ``joint:relative-value``: the joint model and the slope on the relative
#:   value of the next choice (:data:`RELATIVE_VALUE_KEY`).
#: - ``joint:before-switch``: the joint model and a curve over the visits
#:   until the next patch switch (:data:`BEFORE_SWITCH_KEY`), beside the curve
#:   over the visits since the last one: stays are short, so a visit just
#:   after a switch is often just before the next (the lead, 2026-12-11). It
#:   reads the later visits, as the time until leaving does: it describes.
#: - ``joint:first-visit``: the curve over the visits since the switch and its
#:   level replaced, in their place, by one indicator of the first visit after
#:   a switch (:data:`FIRST_VISIT_KEY`; the lead, 2026-12-11). Neither model
#:   is a limit of the other (:data:`NOT_NESTED`).
VARIANTS: dict[str, SeriesModel] = {
    m.name: m
    for m in (
        sf.variant(
            MODELS["joint"],
            sf.UNCERTAINTY_SUFFIX,
            "Are events more frequent when the animal is unsure about this "
            "well, with every question's term in the model?",
            # every question's terms but the first visit's and the relative
            # value's, in their order
            sf.joint_terms(
                MODELS[BASE].terms, _QUESTIONS, ("Q-relative-value", "Q-first-visit")
            ),
        ),
        sf.variant(
            MODELS["joint"],
            sf.VALUE_SMOOTH_SUFFIX,
            "Does the value's effect bend (an inverted U, the shape of value "
            "(1 - value), among others), with every question's term in the "
            "model?",
            [VALUE_SMOOTH_KEY if t == VALUE_KEY else t for t in MODELS["joint"].terms],
        ),
        sf.variant(
            MODELS["joint"],
            sf.EVIDENCE_SUFFIX,
            "Are events more or less frequent when the belief about this well "
            "rests on more outcomes, with every question's term in the model?",
            [*MODELS["joint"].terms, EVIDENCE_KEY],
        ),
        sf.variant(
            MODELS["joint"],
            RELATIVE_VALUE_SUFFIX,
            "Are events more or less frequent when another patch is expected to "
            "pay more than the other well of this patch, with every question's "
            "term in the model?",
            [*MODELS["joint"].terms, RELATIVE_VALUE_KEY],
        ),
        sf.variant(
            MODELS["joint"],
            BEFORE_SWITCH_SUFFIX,
            "Does the rate change over the last visits before the animal moves "
            "to another patch, with every question's term in the model?",
            [*MODELS["joint"].terms, BEFORE_SWITCH_KEY],
        ),
        sf.variant(
            MODELS["joint"],
            FIRST_VISIT_SUFFIX,
            "Is the effect of a move to a new patch a step on the first visit only?",
            [
                FIRST_VISIT_KEY if t == PATCH_SWITCH_KEY else t
                for t in MODELS["joint"].terms
            ],
        ),
    )
}

#: The name of the joint model with the uncertainty slope (:data:`VARIANTS`),
#: whose slope Figure S4e draws and the behavior summary reports.
UNCERTAINTY_MODEL = f"joint{sf.UNCERTAINTY_SUFFIX}"

#: The names of the two variants about the patch switch (:data:`VARIANTS`).
BEFORE_SWITCH_MODEL = f"joint{BEFORE_SWITCH_SUFFIX}"
FIRST_VISIT_MODEL = f"joint{FIRST_VISIT_SUFFIX}"
#: The name of the variant with the relative value (:data:`VARIANTS`).
RELATIVE_VALUE_MODEL = f"joint{RELATIVE_VALUE_SUFFIX}"

#: The variants that are not nested with the joint model: their comparison
#: with it is a ``rival`` (``series_comparison.variant_comparisons``).
NOT_NESTED: tuple[str, ...] = (FIRST_VISIT_MODEL,)

#: Every model by name: :data:`MODELS` and :data:`VARIANTS`.
ALL_MODELS: dict[str, SeriesModel] = {**MODELS, **VARIANTS}


def model_spec(
    model: str | SeriesModel, table: Mapping[str, SeriesModel] | None = None
) -> SeriesModel:
    """A model given by name, read from ``table`` (:data:`ALL_MODELS` by
    default; a family's table, ``SeriesFamily.models``), or given whole (a
    function that reads only its terms takes any model).

    Raises
    ------
    ValueError
        If the name is not in the table, or, with ``table`` given, a model
        given whole has the name of another model of the table.
    """
    if isinstance(model, SeriesModel):
        if table is not None and model.name in table and table[model.name] != model:
            raise ValueError(
                f"{model.name!r} is another model in this table (a model given "
                "whole must not take the name of one of the table)"
            )
        return model
    table = ALL_MODELS if table is None else table
    if model not in table:
        raise ValueError(f"model must be one of {list(table)}: {model!r}")
    return table[model]


def on_b4(question: str) -> SeriesModel:
    """A question's model with B4 in place of the base: a test path.

    The base B7 has the history terms of B5 and B6, which read each bin's
    past events, and the well's levels; the simulation engine's bins have no
    event times, so a question's own terms are fitted and tested on them on
    B4 through this
    model (named ``"<question> on B4"``), which every function that takes a
    model accepts in place of a name. It is not a model of the series: no
    record of a real fit is made of it.

    Parameters
    ----------
    question : str
        A question's model of :data:`MODELS` (layer ``"question"``).

    Returns
    -------
    SeriesModel
        B4's terms and the terms the question's model adds to the base (for
        Q-uncertainty-drift, the drift's and the uncertainty's).
    """
    spec = model_spec(question)
    if spec.layer != "question":
        raise ValueError(f"{question!r} is not a question's model")
    base = set(MODELS[BASE].terms)
    added = tuple(t for t in spec.terms if t not in base)
    return SeriesModel(
        f"{question} on B4",
        "question",
        spec.question,
        (*MODELS["B4"].terms, *added),
        "B4",
    )


#: The curves' names in a design (``terms.term_name`` of the term each key
#: builds).
ARRIVAL_TERM = sr.curve_name(TERMS, ARRIVAL_KEY)
REWARD_EFFECT_TERM = sr.curve_name(TERMS, REWARD_EFFECT_KEY)
LEAVING_TERM = sr.curve_name(TERMS, LEAVING_KEY)
LAG_TERM = sr.curve_name(TERMS, REWARD_HISTORY_KEY)
DRIFT_TERM = sr.curve_name(TERMS, DRIFT_KEY)
RECENCY_TERM = sr.curve_name(TERMS, RECENCY_KEY)
VALUE_SMOOTH_TERM = sr.curve_name(TERMS, VALUE_SMOOTH_KEY)
#: The history curves' names (``terms.SmoothSum``): of the same kind, of the
#: other kind.
HISTORY_SELF_TERM = sr.curve_name(TERMS, HISTORY_SELF_KEY)
HISTORY_OTHER_TERM = sr.curve_name(TERMS, HISTORY_OTHER_KEY)
#: Each count curve's name, by the count's column (its level is the slope on
#: :data:`APPLIES`).
COUNT_CURVE_TERMS: dict[str, str] = {
    count: curve_terms(TERMS[key].build(VisitRateSettings()))[0]
    for key, count in COUNT_TERMS.items()
}


#: The columns the series builds from others -> the predictors whose timing
#: they carry, in the catalog's names (:func:`timing_atoms`).
DERIVED_TIMING: dict[str, tuple[str, ...]] = {
    LOG_ARRIVAL: (ARRIVAL,),
    LOG_LEAVING: (LEAVING,),
    REW_X_VALUE: (REWARD, VALUE),
    EVIDENCE: (VALUE, UNCERTAINTY),
    LOG_COUNT[SINCE_RULE_CHANGE]: (SINCE_RULE_CHANGE,),
    LOG_COUNT[SINCE_PATCH_SWITCH]: (SINCE_PATCH_SWITCH,),
    LOG_COUNT[UNTIL_PATCH_SWITCH]: (UNTIL_PATCH_SWITCH,),
    APPLIES[SINCE_RULE_CHANGE]: (SINCE_RULE_CHANGE,),
    APPLIES[SINCE_PATCH_SWITCH]: (SINCE_PATCH_SWITCH,),
    APPLIES[UNTIL_PATCH_SWITCH]: (UNTIL_PATCH_SWITCH,),
    FIRST_VISIT: (SINCE_PATCH_SWITCH,),
    LOG_SINCE_WELL_VISIT: (SINCE_WELL_VISIT,),
    NEVER_VISITED: (VISITED_BEFORE,),
    eh.LOG_SAME_KIND: (eh.SAME_KIND_LAGS,),
    eh.LOG_OTHER_KIND: (eh.OTHER_KIND_LAGS,),
    **dict.fromkeys(WELL_COLUMNS.values(), (WELL,)),
}


def timing_atoms(terms: Sequence[Term]) -> list[str]:
    """The predictors whose timing the built regression terms carry: every
    column a term reads (a slope's, a smooth's and its ``by``'s, a lag
    functional's lags), a derived column by :data:`DERIVED_TIMING`. The
    offset is not a predictor."""
    columns: list[str] = []
    for term in terms:
        if isinstance(term, Offset):
            continue
        if isinstance(term, LinearFunctional):
            columns += list(term.lag_columns)
            continue
        columns.append(term.column)
        if getattr(term, "by", None) is not None:
            columns.append(term.by.column)
    atoms = [a for c in columns for a in DERIVED_TIMING.get(c, (c,))]
    return list(dict.fromkeys(atoms))


def terms_of(
    keys: Sequence[str], settings: VisitRateSettings, *, offset: bool = True
) -> list[Term]:
    """The regression terms of a list of term keys: the offset (with
    ``offset``; the Poisson rate's, not the kind model's), then each term's,
    in order; a curve of ``settings.held_log_penalties`` at its held log
    penalty, else a curve of ``settings.start_log_penalties`` at its start.

    The columns each built term reads (:func:`timing_atoms`) pass
    ``covariate_timing.assert_predictor_timing`` on a bin inside the visit
    (``in_visit_bin=True``; ``descriptive=True`` for a clock that counts
    down); a column the catalog does not classify is refused.

    Parameters
    ----------
    keys : sequence of str
        Keys of :data:`TERMS`.
    settings : VisitRateSettings
    offset : bool
        Whether the terms start with the offset ``log(exposure)``.

    Returns
    -------
    list of Term

    Raises
    ------
    NotBuiltError
        If a term is not built yet, naming every such term and what it needs.
    ValueError
        If a key is not a term of :data:`TERMS`, a held or start penalty
        names no curve of the terms, or a term's timing is refused.
    """
    unknown = [k for k in keys if k not in TERMS]
    if unknown:
        raise ValueError(f"terms not in the series: {unknown}")
    missing = [f"{k}: {TERMS[k].missing}" for k in keys if TERMS[k].build is None]
    if missing:
        raise NotBuiltError("; ".join(missing))
    out: list[Term] = [Offset(EXPOSURE)] if offset else []
    for key in keys:
        built = TERMS[key].build(settings)
        assert_predictor_timing(
            timing_atoms(built), in_visit_bin=True, descriptive=TERMS[key].descriptive
        )
        out += built
    return sf.with_given_penalties(out, settings)


def model_terms(model: str | SeriesModel, settings: VisitRateSettings) -> list[Term]:
    """A model's regression terms (:func:`terms_of` of its entry in
    :data:`ALL_MODELS`).

    Raises
    ------
    NotBuiltError
        If the model has a term not built yet; the message names the model,
        each such term and what it needs.
    """
    spec = model_spec(model)
    try:
        return terms_of(spec.terms, settings)
    except NotBuiltError as error:
        raise NotBuiltError(f"model {spec.name} cannot be built: {error}") from None


#: The simple coefficients that are read: each carries the weak penalty
#: (``support.require_tested_penalized``).
READ_SLOPES: tuple[str, ...] = (
    REWARD,
    VALUE,
    UNCERTAINTY,
    REW_X_VALUE,
    RELATIVE_VALUE,
    EVIDENCE,
    FIRST_VISIT,
    NEVER_VISITED,
    *APPLIES.values(),
    *WELL_COLUMNS.values(),
)


def require_weak_penalty(design: Design) -> None:
    read = tuple(c for c in READ_SLOPES if c in design.coef_names)
    if read:
        require_tested_penalized(design, read)


def build_visit_rate_design(
    model: str | SeriesModel, rows: pd.DataFrame, settings: VisitRateSettings
) -> Design:
    """A model's design on the rows given (one unit's model rows, for the
    fit; :func:`model_rows`, prepared by :func:`unit_rows` when the model
    reads a visit covariate): each curve sums to zero over these rows (the
    reward-effect curve over those with ``rew`` 1, a count curve over those
    where it applies), and every simple coefficient that is read carries the
    weak penalty (checked by ``support.require_tested_penalized``).

    Raises
    ------
    NotBuiltError
        If the model has a term not built yet.
    """
    design = build_design(
        model_terms(model, settings), rows, intercept=True, baseline=BASELINE
    )
    require_weak_penalty(design)
    return design
