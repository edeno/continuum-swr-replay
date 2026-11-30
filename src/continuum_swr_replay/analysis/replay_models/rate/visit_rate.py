"""The visit rate series: event starts during the well visits, one model for each question.

The series has three layers (:data:`MODELS`, the one table of its models):

- the base, a short chain ``B0`` to ``B6`` (the structure of a visit), each
  step its parent's terms and one term more;
- one model for each question (``Q-...``): the base and that question's term;
- the joint model: the base and every question's term.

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
arrival is the coefficient plus the curve there (:func:`reward_effect_rows`).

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
(:func:`clock_cells`). The curves' penalties follow :data:`PENALTY_RULES`:
chosen by REML in an animal's fit (``sessions.fit_sessions``,
``reml_terms``); held at its animal's values in a day's or a session's fit.
A penalty held at a given value is a setting (``held_log_penalties``). Each
simple coefficient that is read (``rew``) carries the weak penalty (a Normal
prior of mean 0 and SD :data:`WEAK_PRIOR_SD`); the intercepts are not
penalized. The bands are conditional on the chosen penalties.

Each unit's design is built on that unit's own rows (:func:`fit_visit_rate`;
a unit with no row of ``rew`` 1 leaves out the reward-effect curve), so its
curves are centered on its own rows and, with its penalties given, its fit
does not depend on the other units in the run.

The cohort step (:func:`cohort_rows`): ``visit_timebins`` of a session and
kind -> ``select_visit_context`` (the only filter of the bins) -> the outcome
columns -> with ``qvals``, each bin's visit covariates
(``visit_covariates``: value, uncertainty, the trials since the rule change,
the visits since the patch entry and their flags, one to one). At the fit, a
model's rows are the bins with every column it reads (:func:`model_rows`),
counted; a missing visit covariate does not drop a bin
(:data:`NEUTRAL_FILLED`): the unit step (:func:`unit_rows`) sets it to the
neutral value and counts it, so every model of the series reads every
in-visit bin. No bin is dropped for its time since arrival.

The question terms that read a visit covariate (the unit step builds their
columns on the unit's rows):

- ``value`` and ``uncert``: one slope each, with the weak penalty. As every
  continuous slope of the shared fitter, the column enters divided by its SD
  over the unit's bins (the convention's "per SD"; the prior SD is in that
  unit); :func:`slope_readings` gives each slope per that SD, per raw unit
  (probability, probability squared) and per SD of the unit's visits. Which
  is reported is not chosen here.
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

Every model of :data:`MODELS` builds; the question models and the joint model
have the base B6. :func:`on_b4` gives a question's model on B4, a lighter test
path for a question's own terms on bins without event times (the simulation
engine's), which cannot carry the history terms. Every term's predictors pass
the timing check when it is built (:func:`terms_of`).

The fit's family (:class:`SeriesFamily`) says what is fitted: the rate of a
kind (:data:`RATE_FAMILY`, the default), or the kind given an event, a
Bernoulli model on the events with the same terms and rules
(``event_kind_model``).

The two clocks that count down reference the future
(``covariate_timing.FUTURE_REFERENCING``): this model describes; it does not
predict.

The event history (B5 and B6, :mod:`.event_history`): a bin's past events
are the analyzed events of its visit that ended at or before its first
at-risk instant (``risk_start_s``: its left edge, or the end of an event
ongoing there), within 5 s, each lag from the event's end to that instant;
B5 adds a curve over ``log(lag + c)`` (``c`` the setting
``history_axis_constant_s``) from each past event of the same kind's end,
summed over those events and held at zero at 5 s, and B6 the same for the
other kind. The cohort step joins each bin's lags
(:func:`.event_history.history_columns`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, NamedTuple

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.behavior.covariates.history import (
    prepare_port_experiences,
)
from continuum_swr_replay.analysis.behavior.design_constants import (
    RATE_BIN_S,
    REWARD_HISTORY_N_LAGS,
)
from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    count_visit_context,
    select_visit_context,
)
from continuum_swr_replay.analysis.regression import contrasts
from continuum_swr_replay.analysis.regression.constants import (
    LOG_PENALTY_BOUNDS,
    REML_GRID_CENTER,
)
from continuum_swr_replay.analysis.regression.likelihoods import Likelihood, Poisson
from continuum_swr_replay.analysis.regression.newton import CONVERGED
from continuum_swr_replay.analysis.regression.record import FitRecord
from continuum_swr_replay.analysis.regression.sessions import (
    NOT_FITTED,
    SessionKey,
    fit_sessions,
)
from continuum_swr_replay.analysis.regression.support import require_tested_penalized
from continuum_swr_replay.analysis.regression.terms import (
    Category,
    Design,
    LinearFunctional,
    Offset,
    Slope,
    Smooth,
    SmoothSum,
    Term,
    build_design,
    log_penalty_from_prior_sd,
    term_name,
)
from continuum_swr_replay.tables.columns import require_columns
from continuum_swr_replay.tables.session_keys import (
    FitBy,
    fit_by_columns,
    unit_fields,
    unit_key,
)

from ..covariate_timing import assert_predictor_timing
from ..fit_by import BEHAVIOR_FIT_BY
from ..visit_design import EVENT_KINDS, visit_timebins
from . import event_history as eh
from .visit_covariates import (
    AFTER_PATCH_SWITCH,
    AFTER_RULE_CHANGE,
    SINCE_PATCH_SWITCH,
    SINCE_RULE_CHANGE,
    UNCERTAINTY,
    VALUE,
    attach_visit_covariates,
    visit_covariates,
)
from .visit_covariates import TRIAL as _VISIT_INDEX

__all__ = [
    "APPLIES",
    "ARRIVAL",
    "ARRIVAL_KEY",
    "ARRIVAL_TERM",
    "AXIS_CONSTANT_S",
    "AXIS_CONSTANT_SENSITIVITY_S",
    "AXIS_COUNTS",
    "BASE",
    "BASELINE",
    "BASELINE_KEY",
    "BINARY_SLOPES",
    "CLOCK_BASES",
    "CLOCK_GRID_POINTS",
    "COEFFICIENT_LEFT_OUT",
    "COUNT_BASES",
    "COUNT_CURVE_TERMS",
    "COUNT_GRID",
    "COUNT_TERMS",
    "CohortRows",
    "DERIVED_TIMING",
    "DRIFT_BASIS",
    "DRIFT_GRID_STEP",
    "DRIFT_KEY",
    "DRIFT_TERM",
    "EXPOSURE",
    "FIT_NOT_KEPT",
    "HELD_RULE",
    "HISTORY_OTHER_KEY",
    "HISTORY_OTHER_TERM",
    "HISTORY_SELF_KEY",
    "HISTORY_SELF_TERM",
    "KIND_GIVEN_AN_EVENT",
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
    "MODELS",
    "NEUTRAL_FILLED",
    "NOT_IN_MODEL",
    "NO_VALUE_REASONS",
    "NO_VISIT_SD",
    "NotBuiltError",
    "PAST_OUTCOME_COLUMNS",
    "PAST_STATES",
    "PATCH_SWITCH_KEY",
    "PENALTY_RULES",
    "RATE_FAMILY",
    "READ_SLOPES",
    "REML_RULE",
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
    "SeriesFamily",
    "SeriesModel",
    "TERMS",
    "TERM_LEFT_OUT",
    "TRIAL",
    "TermDefinition",
    "UNCERTAINTY_KEY",
    "UNIT",
    "UnitNotFitted",
    "VALUE_KEY",
    "VALUE_NOT_FINITE",
    "VISIT_REWARDED",
    "VisitRateFit",
    "VisitRateSettings",
    "WEAK_PRIOR_SD",
    "WEAK_PRIOR_SD_SENSITIVITY",
    "axis_counts",
    "build_visit_rate_design",
    "cell_index",
    "clock_cells",
    "clock_grid",
    "coefficient_left_out",
    "cohort_rows",
    "count_effect_rows",
    "curve_rows",
    "curve_terms",
    "drift_grid",
    "fit_not_kept",
    "fit_visit_rate",
    "held_from_animal",
    "history_curve_rows",
    "kept",
    "lag_curve_rows",
    "model_reads",
    "model_rows",
    "model_terms",
    "no_value",
    "no_value_reason",
    "on_b4",
    "outcome_columns",
    "reward_effect_rows",
    "slope_bin_sd",
    "slope_readings",
    "state_index",
    "term_left_out",
    "terms_of",
    "timing_atoms",
    "unit_columns",
    "unit_rows",
]

# --- The columns the model reads -------------------------------------------

#: Time since the first poke-in of the visit (s).
ARRIVAL = "time_since_visit_start_s"
#: Time until the final poke-out of the visit (s); counts down.
LEAVING = "time_until_visit_end_s"
#: This visit's outcome from the moment it is known: 1 from the pump onset of
#: a rewarded visit on, else 0 (:func:`outcome_columns`).
REWARD = "reward_this_visit"
#: Whether the bin's visit is rewarded (1) or not (0), from its first bin on:
#: no model reads it; the counts tell the bins before a pump onset from those
#: of a visit with no reward by it.
VISIT_REWARDED = "visit_rewarded"
#: The outcomes of the ten visits before this one, lag 1 the visit before:
#: +1/2 a reward, -1/2 an omission, 0 an outcome that does not exist (before
#: the session's first visits), so "unknown" is halfway between the two.
PAST_OUTCOME_COLUMNS: tuple[str, ...] = tuple(
    f"past_visit_reward_lag_{j}" for j in range(1, REWARD_HISTORY_N_LAGS + 1)
)
#: The visit's place among the session's port experiences (0 the initial
#: one): the axis of the drift over the session (``visit_covariates.TRIAL``;
#: :func:`outcome_columns` makes it).
TRIAL = _VISIT_INDEX
#: ``rew`` times the value centered on the unit's mean over its visits
#: (:func:`unit_rows` makes it): the column of ``rew:value``.
REW_X_VALUE = "reward_this_visit_x_value_centered"
#: The covariates a missing value of which is set to the neutral value at the
#: unit (:func:`unit_rows`) in place of dropping the bin: value and
#: uncertainty to the unit's mean over its visits, the rule-change count to
#: no contribution of its curve.
NEUTRAL_FILLED: tuple[str, ...] = (
    VALUE,
    UNCERTAINTY,
    SINCE_RULE_CHANGE,
    AFTER_RULE_CHANGE,
)
#: The bin's at-risk seconds, the Poisson offset's column.
EXPOSURE = "exposure"
#: The bin's event starts of the kind, the response.
RESPONSE = "count"
#: The unit of the support rule: the well visit.
UNIT = "well_visit_id"

#: The columns of the clocks on the log axis (:func:`model_rows` adds them).
LOG_ARRIVAL = "log_time_since_visit_start"
LOG_LEAVING = "log_time_until_visit_end"
_LOG_COLUMN = {ARRIVAL: LOG_ARRIVAL, LEAVING: LOG_LEAVING}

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
DRIFT_KEY = "s(trial)"
UNCERTAINTY_KEY = "uncert"
RULE_CHANGE_KEY = "s(since_rule_change)"
PATCH_SWITCH_KEY = "s(since_patch_switch)"

# --- The bases -------------------------------------------------------------

#: The constant ``c`` of the log axis ``log(t + c)`` of the curves over time
#: (s): the default, with the sensitivity pair beside it.
AXIS_CONSTANT_S = 0.1
AXIS_CONSTANT_SENSITIVITY_S: tuple[float, float] = (0.05, 0.25)

#: Each clock's range (s) and number of basis functions. The knots are evenly
#: spaced on the log axis between ``log(lo + c)`` and ``log(hi + c)``; beyond
#: ``hi`` a clock is clamped (the curve is flat there).
CLOCK_BASES: dict[str, tuple[float, float, int]] = {
    ARRIVAL: (0.0, 20.0, 43),
    LEAVING: (0.0, 3.0, 33),
}

#: The reward-history curve over the last ten outcomes: basis functions over
#: ``[log 1, log 10]``.
LAG_N_BASIS = 8
#: The lags of the reward history (1 the visit before).
LAGS: tuple[int, ...] = tuple(range(1, REWARD_HISTORY_N_LAGS + 1))

#: The drift over the session: the visit index's range and number of basis
#: functions (beyond the range the curve is flat), the knots 20 visits apart.
#: The range is the author's number, chosen from the range of the real
#: covariates (a design count; see the dated decision record): it holds the
#: largest visit index of the analyzed visits.
DRIFT_BASIS: tuple[float, float, int] = (0.0, 300.0, 18)

#: The two curves over a count of trials or visits, by the count's column:
#: the count's range and the number of basis functions. The axis is
#: ``log(1 + n)`` with the knots even on it (the author's choice, as for log
#: time: most visits and any fast change are in the first few trials); beyond
#: ``hi`` the count is clamped (the curve is flat). The range is chosen from
#: the range of the real covariates (a design count; see the dated decision
#: record): few analyzed visits are beyond it.
COUNT_BASES: dict[str, tuple[float, float, int]] = {
    SINCE_RULE_CHANGE: (0.0, 100.0, 12),
    SINCE_PATCH_SWITCH: (0.0, 100.0, 12),
}
#: Each count's column on the axis ``log(1 + n)`` (:func:`unit_rows`).
LOG_COUNT: dict[str, str] = {
    SINCE_RULE_CHANGE: "log1p_trials_since_block_change",
    SINCE_PATCH_SWITCH: "log1p_visits_since_patch_entry",
}
#: Each count curve's ``by``: 1 on the rows where the curve applies
#: (:func:`unit_rows`), else 0, where the curve is zero.
APPLIES: dict[str, str] = {
    SINCE_RULE_CHANGE: "rule_change_curve_applies",
    SINCE_PATCH_SWITCH: "patch_switch_curve_applies",
}
_AFTER = {SINCE_RULE_CHANGE: AFTER_RULE_CHANGE, SINCE_PATCH_SWITCH: AFTER_PATCH_SWITCH}
#: The term key of each count curve.
COUNT_TERMS: dict[str, str] = {
    RULE_CHANGE_KEY: SINCE_RULE_CHANGE,
    PATCH_SWITCH_KEY: SINCE_PATCH_SWITCH,
}

#: The log penalty a curve starts its fit at, before REML chooses its own.
_START_LOG_PENALTY = REML_GRID_CENTER

#: DECIDED (lead, 2026-11-23): the weak penalty on ``rew`` and on every
#: simple coefficient that is read, a Normal prior of mean 0 and this SD (the
#: author's value under the lead's "pick a penalty that's reasonable"). An SD
#: of 2 says that a rate ratio within a factor of about 50 either way is
#: plausible (``exp(1.96 * 2)``). The log penalty is ``log(1 / SD^2)``
#: (``terms.log_penalty_from_prior_sd``).
WEAK_PRIOR_SD = 2.0
#: The stiffer and looser prior SDs reported beside :data:`WEAK_PRIOR_SD`.
WEAK_PRIOR_SD_SENSITIVITY: tuple[float, float] = (1.0, 4.0)


class _ReadOnly(Mapping):
    """A read-only copy of a mapping of str to float (a setting's penalties):
    it can be pickled and compared with any mapping."""

    def __init__(self, given: Mapping[str, float]) -> None:
        self._items = tuple((str(k), float(v)) for k, v in given.items())

    def __getitem__(self, key: str) -> float:
        for k, v in self._items:
            if k == key:
                return v
        raise KeyError(key)

    def __iter__(self):
        return (k for k, _ in self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __hash__(self) -> int:
        return hash(frozenset(self._items))

    def __repr__(self) -> str:
        return repr(dict(self._items))


@dataclass(frozen=True)
class VisitRateSettings:
    """One choice of each setting of the series.

    Attributes
    ----------
    weak_prior_sd : float
        The weak penalty's prior SD: :data:`WEAK_PRIOR_SD`, or one of
        :data:`WEAK_PRIOR_SD_SENSITIVITY` (any positive value).
    axis_constant_s : float
        The constant ``c`` of the log axis (s): :data:`AXIS_CONSTANT_S`, or
        one of :data:`AXIS_CONSTANT_SENSITIVITY_S` (any positive value).
    history_axis_constant_s : float
        The constant ``c`` of the history curves' lag axis ``log(lag + c)``
        (s): ``event_history.HISTORY_AXIS_CONSTANT_S``, or one of
        ``event_history.HISTORY_AXIS_CONSTANT_SENSITIVITY_S`` (any positive
        value).
    fit_by : {"day", "animal", "session"}
        The unit of the fit, one for each run: one of
        ``fit_by.BEHAVIOR_FIT_BY`` (the first is the default); ``"session"``
        is the earlier design, kept for the validation and for comparison.
    held_log_penalties : mapping of str to float or None
        Curve (its design name, such as :data:`ARRIVAL_TERM`) -> a log
        penalty held at this value in every unit, in place of the value REML
        chooses: for example a penalty taken from another fit. None: every
        curve's penalty is chosen in each unit. Kept as a read-only copy;
        each value must be finite and inside ``LOG_PENALTY_BOUNDS``.
    start_log_penalties : mapping of str to float or None
        Curve -> the log penalty its REML search starts from (a warm start,
        for example the value another fit chose); REML still chooses it. A
        held curve is held. None: every search starts from the default. As
        ``held_log_penalties``, a checked read-only copy.
    """

    weak_prior_sd: float = WEAK_PRIOR_SD
    axis_constant_s: float = AXIS_CONSTANT_S
    history_axis_constant_s: float = eh.HISTORY_AXIS_CONSTANT_S
    fit_by: FitBy = BEHAVIOR_FIT_BY[0]
    held_log_penalties: Mapping[str, float] | None = None
    start_log_penalties: Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        if not (np.isfinite(self.weak_prior_sd) and self.weak_prior_sd > 0):
            raise ValueError(f"weak_prior_sd must be positive: {self.weak_prior_sd}")
        for name in ("axis_constant_s", "history_axis_constant_s"):
            value = getattr(self, name)
            if not (np.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be positive: {value}")
        fit_by_columns(self.fit_by)
        lo, hi = LOG_PENALTY_BOUNDS
        for name in ("held_log_penalties", "start_log_penalties"):
            given = getattr(self, name)
            if given is None:
                continue
            for curve, value in given.items():
                if isinstance(value, bool) or not (
                    isinstance(value, int | float | np.integer | np.floating)
                    and np.isfinite(value)
                    and lo <= value <= hi
                ):
                    raise ValueError(
                        f"{name}[{curve!r}] must be a finite log penalty in "
                        f"[{lo}, {hi}]: {value!r}"
                    )
            # a read-only copy: the caller's mapping can change after this
            object.__setattr__(self, name, _ReadOnly(given))

    @property
    def weak_log_penalty(self) -> float:
        """The weak penalty's log penalty, ``log(1 / SD^2)``."""
        return log_penalty_from_prior_sd(self.weak_prior_sd)

    def axis(self, t: np.ndarray) -> np.ndarray:
        """Seconds on a clock -> the log axis, ``log(t + c)``."""
        return np.log(np.asarray(t, dtype=float) + self.axis_constant_s)


def _kind(kind: str) -> str:
    if kind not in EVENT_KINDS:
        raise ValueError(f"kind must be one of {sorted(EVENT_KINDS)}: {kind!r}")
    return kind


# --- The terms -----------------------------------------------------------------


@dataclass(frozen=True)
class TermDefinition:
    """One term of the series.

    Attributes
    ----------
    key : str
        The term in mgcv notation, as the table of models names it.
    description : str
    reads : tuple of str
        The cohort rows' columns it reads; a row missing one is not in the
        rows of a model that has the term.
    build : callable or None
        ``settings -> list of regression terms``; None for a term that is not
        built yet.
    missing : str
        What is not built yet (empty for a built term).
    descriptive : bool
        The term references the future (a clock that counts down): it is
        checked with ``descriptive=True``, and the model describes.
    """

    key: str
    description: str
    reads: tuple[str, ...] = ()
    build: Callable[[VisitRateSettings], list[Term]] | None = None
    missing: str = ""
    descriptive: bool = False

    def __post_init__(self) -> None:
        if (self.build is None) == (not self.missing):
            raise ValueError(
                f"term {self.key!r}: a build or what is missing, one of the two"
            )


class NotBuiltError(ValueError):
    """A model has a term whose covariate or design is not built yet."""


class UnitNotFitted(ValueError):
    """A unit's rows cannot give a term of the model: no visit of the unit has
    the covariate, or the covariate is constant there. The unit gets a record
    with the reason in ``no_fit``; the other units are fitted."""


def _count_smooth(count: str, settings: VisitRateSettings) -> list[Term]:
    """A count curve on ``log(1 + n)``, zero where it does not apply
    (``by`` :data:`APPLIES`, the curve summing to zero over the rows where it
    applies), at the REML start penalty, after a level: a 0/1 slope on
    :data:`APPLIES` (after the session's first real change or switch) with the
    weak penalty, so a lasting step after the change is the level, and the
    curve is how the effect changes with the count (as ``rew`` and the
    reward-effect curve)."""
    lo, hi, n_basis = COUNT_BASES[count]
    return [
        Slope(APPLIES[count], settings.weak_log_penalty),
        Smooth(
            LOG_COUNT[count],
            float(np.log1p(lo)),
            float(np.log1p(hi)),
            n_basis,
            _START_LOG_PENALTY,
            by=Category(APPLIES[count], (0, 1), 0, "none"),
            levels=(1,),
        ),
    ]


def _clock_smooth(clock: str, settings: VisitRateSettings, **by) -> Smooth:
    """A clock's smooth on the log axis, at the REML start penalty."""
    lo, hi, n_basis = CLOCK_BASES[clock]
    lo_axis, hi_axis = settings.axis(np.array([lo, hi]))
    return Smooth(
        _LOG_COLUMN[clock],
        float(lo_axis),
        float(hi_axis),
        n_basis,
        _START_LOG_PENALTY,
        **by,
    )


#: ``rew`` as the ``by`` of the reward-effect curve (a category used only as
#: a ``by``, so not a term: its penalty is not read).
_REW = Category(REWARD, (0, 1), 0, "none")


def _not_built(what: str) -> str:
    return f"not built yet: {what}"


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
            build=lambda settings: [_clock_smooth(ARRIVAL, settings)],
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
                _clock_smooth(ARRIVAL, settings, by=_REW, levels=(1,))
            ],
        ),
        TermDefinition(
            LEAVING_KEY,
            "a curve over time until the final poke-out",
            reads=(LEAVING,),
            build=lambda settings: [_clock_smooth(LEAVING, settings)],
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
                    _START_LOG_PENALTY,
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
                    _START_LOG_PENALTY,
                )
            ],
        ),
        TermDefinition(
            REWARD_HISTORY_KEY,
            "a curve over the outcomes of the last ten visits, lag 1 the visit before",
            reads=PAST_OUTCOME_COLUMNS,
            build=lambda settings: [
                LinearFunctional(
                    PAST_OUTCOME_COLUMNS,
                    LAGS,
                    0.0,
                    float(np.log(LAGS[-1])),
                    LAG_N_BASIS,
                    _START_LOG_PENALTY,
                )
            ],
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
            DRIFT_KEY,
            "a drift over the session: a curve over the visit's place among the "
            "session's port experiences",
            reads=(TRIAL,),
            build=lambda settings: [
                Smooth(TRIAL, *DRIFT_BASIS[:2], DRIFT_BASIS[2], _START_LOG_PENALTY)
            ],
        ),
        TermDefinition(
            UNCERTAINTY_KEY,
            "the uncertainty of the belief about the visited well (its variance, "
            "probability squared; the weak penalty)",
            reads=(UNCERTAINTY,),
            build=lambda settings: [Slope(UNCERTAINTY, settings.weak_log_penalty)],
        ),
        TermDefinition(
            RULE_CHANGE_KEY,
            "a curve over the trials since the reward rule changed, on log(1 + n)",
            reads=(SINCE_RULE_CHANGE, AFTER_RULE_CHANGE),
            build=lambda settings: _count_smooth(SINCE_RULE_CHANGE, settings),
        ),
        TermDefinition(
            PATCH_SWITCH_KEY,
            "a curve over the visits since the animal entered the present patch, "
            "on log(1 + n)",
            reads=(SINCE_PATCH_SWITCH, AFTER_PATCH_SWITCH),
            build=lambda settings: _count_smooth(SINCE_PATCH_SWITCH, settings),
        ),
    )
}


def _curve_name(key: str) -> str:
    """The design name of the one curve a term of :data:`TERMS` builds
    (``terms.term_name``), at the default settings."""
    (name,) = curve_terms(TERMS[key].build(VisitRateSettings()))
    return name


# --- The table of models -------------------------------------------------------


#: The layers of the series.
LAYERS: tuple[str, ...] = ("base", "question", "joint")


@dataclass(frozen=True)
class SeriesModel:
    """One model of the series.

    Attributes
    ----------
    name : str
    layer : {"base", "question", "joint"}
    question : str
    terms : tuple of str
        Its terms, keys of :data:`TERMS`, ``"session"`` first.
    parent : str or None
        The model it adds to: for a step of the base, the step before; for a
        question's model, the base (for the uncertainty beside the drift, the
        drift's model); for the joint model, the base. None for ``B0``.
    """

    name: str
    layer: Literal["base", "question", "joint"]
    question: str
    terms: tuple[str, ...]
    parent: str | None

    def __post_init__(self) -> None:
        if self.layer not in LAYERS:
            raise ValueError(f"{self.name}: layer must be one of {LAYERS}")
        unknown = [t for t in self.terms if t not in TERMS]
        if unknown:
            raise ValueError(f"{self.name}: terms not in the series: {unknown}")
        if len(set(self.terms)) != len(self.terms):
            raise ValueError(f"{self.name}: a term is repeated: {self.terms}")
        if not self.terms or self.terms[0] != BASELINE_KEY:
            raise ValueError(f"{self.name}: the first term must be {BASELINE_KEY!r}")

    def added(self, table: Mapping[str, SeriesModel]) -> tuple[str, ...]:
        """The terms it has that its parent has not, the parent read from
        ``table`` (the table the model belongs to: :data:`MODELS`, the kind
        model's, or for a model built on one, such as :func:`on_b4`, the
        table its parent is in).

        Raises
        ------
        ValueError
            If the parent is not in ``table``, or ``table`` holds another
            model of this name (the model is not of that table).
        """
        if self.name in table and table[self.name] != self:
            raise ValueError(f"{self.name} of this table is another model")
        if self.parent is None:
            return self.terms
        if self.parent not in table:
            raise ValueError(
                f"{self.name}: its parent {self.parent} is not in the table"
            )
        before = set(table[self.parent].terms)
        return tuple(t for t in self.terms if t not in before)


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
)

#: The base model: the last step of the base.
BASE = "B6"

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
        "Q-patch-switch",
        (PATCH_SWITCH_KEY,),
        "Does the rate differ just after the animal moves to a new patch?",
        BASE,
    ),
)


def _series() -> dict[str, SeriesModel]:
    """The table: the base's steps, the questions' models, the joint model."""
    out: dict[str, SeriesModel] = {}
    terms: tuple[str, ...] = ()
    parent = None
    for name, term, question in _BASE_STEPS:
        terms = (*terms, term)
        out[name] = SeriesModel(name, "base", question, terms, parent)
        parent = name
    base = out[BASE].terms
    every: list[str] = []
    for name, added, question, of in _QUESTIONS:
        out[name] = SeriesModel(name, "question", question, (*base, *added), of)
        every += [t for t in added if t not in every]
    out["joint"] = SeriesModel(
        "joint",
        "joint",
        "What is each question's effect with every other question's term in the model?",
        (*base, *every),
        BASE,
    )
    return out


#: The models of the series, by name, in the order of the layers.
MODELS: dict[str, SeriesModel] = _series()


def _model(
    model: str | SeriesModel, table: Mapping[str, SeriesModel] | None = None
) -> SeriesModel:
    """A model given by name, read from ``table`` (:data:`MODELS` by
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
    table = MODELS if table is None else table
    if model not in table:
        raise ValueError(f"model must be one of {list(table)}: {model!r}")
    return table[model]


def on_b4(question: str) -> SeriesModel:
    """A question's model with B4 in place of the base: a test path.

    The base B6 has the history terms of B5 and B6, which read each bin's
    past events; the simulation engine's bins have no event times, so a
    question's own terms are fitted and tested on them on B4 through this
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
    spec = _model(question)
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


def _names(terms: Sequence[Term]) -> list[str | None]:
    """Each term's design name for a curve (``terms.term_name``: a smooth
    fitted for at most one level, a lag functional, a history curve); None
    for the others."""
    out: list[str | None] = []
    for t in terms:
        if isinstance(t, LinearFunctional | SmoothSum):
            out.append(term_name(t))
        elif isinstance(t, Smooth):
            if t.by is not None and len(t.levels) != 1:
                raise ValueError(f"{term_name(t)}: a curve of the series has one level")
            out.append(term_name(t, None if t.by is None else t.levels[0]))
        else:
            out.append(None)
    return out


def curve_terms(terms: Sequence[Term]) -> tuple[str, ...]:
    """The design names of the curves among ``terms`` (smooths, lag
    functionals and history curves), in order."""
    return tuple(name for name in _names(terms) if name is not None)


#: The curves' names in a design (``terms.term_name`` of the term each key
#: builds).
ARRIVAL_TERM = _curve_name(ARRIVAL_KEY)
REWARD_EFFECT_TERM = _curve_name(REWARD_EFFECT_KEY)
LEAVING_TERM = _curve_name(LEAVING_KEY)
LAG_TERM = _curve_name(REWARD_HISTORY_KEY)
DRIFT_TERM = _curve_name(DRIFT_KEY)
#: The history curves' names (``terms.SmoothSum``): of the same kind, of the
#: other kind.
HISTORY_SELF_TERM = _curve_name(HISTORY_SELF_KEY)
HISTORY_OTHER_TERM = _curve_name(HISTORY_OTHER_KEY)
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
    LOG_COUNT[SINCE_RULE_CHANGE]: (SINCE_RULE_CHANGE,),
    LOG_COUNT[SINCE_PATCH_SWITCH]: (SINCE_PATCH_SWITCH,),
    APPLIES[SINCE_RULE_CHANGE]: (SINCE_RULE_CHANGE,),
    APPLIES[SINCE_PATCH_SWITCH]: (SINCE_PATCH_SWITCH,),
    eh.LOG_SAME_KIND: (eh.SAME_KIND_LAGS,),
    eh.LOG_OTHER_KIND: (eh.OTHER_KIND_LAGS,),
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
    names = _names(out)
    held = dict(settings.held_log_penalties or {})
    start = dict(settings.start_log_penalties or {})
    for what, given in (("held_log_penalties", held), ("start_log_penalties", start)):
        unknown_given = sorted(set(given) - {n for n in names if n is not None})
        if unknown_given:
            raise ValueError(f"{what} of curves not in the model: {unknown_given}")
    given = start | held
    return [
        _with_penalty(t, float(given[name])) if name in given else t
        for t, name in zip(out, names, strict=True)
    ]


def _with_penalty(
    term: Smooth | LinearFunctional | SmoothSum, log_penalty: float
) -> Term:
    """``term`` at another log penalty."""
    if isinstance(term, Smooth) and term.by is None:
        return replace(term, penalty=log_penalty, levels=None)
    return replace(term, penalty=log_penalty)


def model_terms(model: str | SeriesModel, settings: VisitRateSettings) -> list[Term]:
    """A model's regression terms (:func:`terms_of` of its entry in
    :data:`MODELS`).

    Raises
    ------
    NotBuiltError
        If the model has a term not built yet; the message names the model,
        each such term and what it needs.
    """
    spec = _model(model)
    try:
        return terms_of(spec.terms, settings)
    except NotBuiltError as error:
        raise NotBuiltError(f"model {spec.name} cannot be built: {error}") from None


def model_reads(
    model: str | SeriesModel, family: SeriesFamily | None = None
) -> tuple[str, ...]:
    """The cohort rows' columns a model reads: the exposure, the family's
    response (``SeriesFamily.response``; :data:`RATE_FAMILY` by default) and
    its terms' columns."""
    family = RATE_FAMILY if family is None else family
    reads = [c for key in _model(model).terms for c in TERMS[key].reads]
    return tuple(dict.fromkeys([EXPOSURE, family.response, *reads]))


#: The simple coefficients that are read: each carries the weak penalty
#: (``support.require_tested_penalized``).
READ_SLOPES: tuple[str, ...] = (
    REWARD,
    VALUE,
    UNCERTAINTY,
    REW_X_VALUE,
    *APPLIES.values(),
)


#: The read slopes whose columns are 0/1: the fitter enters them as they are
#: (``terms.standardization``), so their SD over the bins is 1 by rule. Every
#: other read slope is standardized and has its SD in the design's record.
BINARY_SLOPES: tuple[str, ...] = (REWARD, *APPLIES.values())


def slope_bin_sd(design: Design, column: str) -> float:
    """The SD over the unit's bins by which the fitter divides a read slope's
    column: 1 for a 0/1 column (:data:`BINARY_SLOPES`), else the design's
    standardization record.

    Raises
    ------
    ValueError
        If a column that is not 0/1 has no SD in the record.
    """
    entry = design.standardization_record().get(column)
    if entry is not None:
        return float(entry["sd"])
    if column in BINARY_SLOPES:
        return 1.0
    raise ValueError(
        f"{column} has no SD in the design's standardization record; only a 0/1 "
        f"column ({', '.join(BINARY_SLOPES)}) enters without one"
    )


def _require_weak_penalty(design: Design) -> None:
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
    _require_weak_penalty(design)
    return design


# --- The curves on the model's own terms ---------------------------------------


def _probe(design: Design, n: int) -> pd.DataFrame:
    """Rows at which every column the design reads is 0 (a history column:
    no past event), the exposure 1."""
    frame = pd.DataFrame(0.0, index=np.arange(n), columns=list(design.columns))
    frame[EXPOSURE] = 1.0
    return eh.with_empty_history(frame)


def curve_rows(design: Design, term: str) -> Callable[[np.ndarray], np.ndarray]:
    """The map from a smooth's variable, on its own axis (the log axis for a
    clock), to the rows of the coefficient vector that give the curve there.

    Parameters
    ----------
    design : Design
    term : str
        A smooth term of the design.

    Returns
    -------
    callable
        ``x`` of shape ``(n_points,)`` -> shape ``(n_points, n_coef)``, zero
        outside the term's columns.
    """
    designed = design.by_name[term]
    if designed.kind != "smooth":
        raise ValueError(f"{term!r} is not a smooth term of the design")
    columns = designed.columns

    def rows(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        frame = _probe(design, x.size)
        frame[designed.covariate] = x
        if designed.level is not None:
            frame[designed.level[0]] = designed.level[1]
        out = np.zeros((x.size, len(design.coef_names)))
        out[:, columns] = design.build(frame).X[:, columns]
        return out

    return rows


def reward_effect_rows(
    design: Design, grid_s: np.ndarray, settings: VisitRateSettings
) -> np.ndarray:
    """The rows of the coefficient vector that give the reward effect at each
    time since arrival of ``grid_s``: ``rew``'s coefficient plus the
    reward-effect curve there, the log rate ratio of a bin with ``rew`` 1
    against one with ``rew`` 0 at the same time since arrival (and the same
    other terms).

    Parameters
    ----------
    design : Design
        A unit's design with ``rew`` and the reward-effect curve.
    grid_s : np.ndarray, shape (n_points,)
        Times since arrival (s).
    settings : VisitRateSettings
        Its axis constant takes the times to the curve's log axis.

    Returns
    -------
    np.ndarray, shape (n_points, n_coef)
    """
    level = contrasts.coefficient_contrast(design.coef_names, (REWARD,))
    curve = curve_rows(design, REWARD_EFFECT_TERM)(settings.axis(grid_s))
    return level[None, :] + curve


def lag_curve_rows(design: Design) -> np.ndarray:
    """The rows of the coefficient vector that give the reward-history curve
    ``f(log l)`` at each lag ``l`` of :data:`LAGS`, shape ``(n_lags, n_coef)``."""
    columns = design.by_name[LAG_TERM].columns
    frame = _probe(design, len(LAGS))
    frame[list(PAST_OUTCOME_COLUMNS)] = np.eye(len(LAGS))
    out = np.zeros((len(LAGS), len(design.coef_names)))
    out[:, columns] = design.build(frame).X[:, columns]
    return out


def history_curve_rows(
    design: Design, term: str, grid_s: np.ndarray, settings: VisitRateSettings
) -> np.ndarray:
    """The rows of the coefficient vector that give a history curve at each
    lag of ``grid_s``: the log rate ratio of a bin with one past event of
    that kind at the lag against a bin with none within
    ``event_history.MAX_LAG_S``.

    Parameters
    ----------
    design : Design
        A unit's design with the curve.
    term : str
        :data:`HISTORY_SELF_TERM` or :data:`HISTORY_OTHER_TERM`.
    grid_s : np.ndarray, shape (n_points,)
        Lags from the past event's end (s).
    settings : VisitRateSettings
        Its history axis constant takes the lags to the curve's log axis.

    Returns
    -------
    np.ndarray, shape (n_points, n_coef)
    """
    designed = design.by_name[term]
    column = {
        HISTORY_SELF_TERM: eh.LOG_SAME_KIND,
        HISTORY_OTHER_TERM: eh.LOG_OTHER_KIND,
    }[term]
    grid_s = np.asarray(grid_s, dtype=float)
    frame = _probe(design, grid_s.size)
    frame[column] = eh.lag_lists(
        np.log(grid_s + settings.history_axis_constant_s), np.ones(grid_s.size, int)
    )
    out = np.zeros((grid_s.size, len(design.coef_names)))
    out[:, designed.columns] = design.build(frame).X[:, designed.columns]
    return out


def slope_readings(fit: VisitRateFit, column: str) -> pd.DataFrame:
    """A simple coefficient of each unit's fit, on each scale it can be read.

    The fitter enters a continuous slope divided by its SD over the unit's
    pooled rows (bins, ``Design.standardization_record``; the convention's
    "per SD"), and the weak penalty's prior SD is in that unit. Which scale a
    slope is reported on is not chosen here: the reader takes one.

    Parameters
    ----------
    fit : VisitRateFit
    column : str
        A slope's column (``VALUE``, ``UNCERTAINTY``, :data:`REW_X_VALUE`).

    Returns
    -------
    pd.DataFrame
        One row per unit: ``animal``, ``unit_key``, ``status``,
        ``per_bin_sd`` and ``se_per_bin_sd`` (the fitted coefficient),
        ``bin_sd`` (1 for a 0/1 column), ``per_raw_unit`` and
        ``se_per_raw_unit``, and, where the unit step recorded it
        (``covariate_scale``: value and uncertainty), ``visit_sd`` (the SD
        over the unit's visits) with ``per_visit_sd`` and ``se_per_visit_sd``,
        and ``why_no_value`` (empty for a value; else why it is NaN, one of
        :data:`NO_VALUE_REASONS` with its detail: the model has no such
        slope, the fit is not kept (its status and ``no_fit`` cause), the
        unit's design leaves the term out (with the design's reason), or the
        fitter left the coefficient out (with its reason)). The product :data:`REW_X_VALUE` has no visit SD: ``rew`` is on
        the bin clock, so the product has no one value per visit (NaN). The
        values of a unit without a kept fit are NaN.

    The weak prior (SD 2) acts per SD over the unit's bins, so its width in
    raw units differs between units (the raw width is 2 divided by
    ``bin_sd``).
    """
    rows = []
    key = next((t for t in fit.spec.terms if column in _read_slopes_of(t)), None)
    for record in fit.records:
        design = fit.design_of(record)
        entry = {
            "animal": record.animal,
            "unit_key": record.unit_key,
            "status": record.status,
        }
        b = se = sd = visit_sd = np.nan
        if key is None:
            why = no_value(NOT_IN_MODEL, column)
        elif design is None or not kept(record):
            why = fit_not_kept(record)
        elif column not in design.coef_names:
            why = term_left_out(record, key, column)
        elif column not in record.coef_names:
            why = coefficient_left_out(record, [column])
        else:
            why = ""
        if design is not None and column in design.coef_names:
            sd = slope_bin_sd(design, column)
            scale = record.model_settings.get("covariate_scale", {}).get(column, {})
            visit_sd = float(scale.get("visit_sd", np.nan))
            if column in record.coef_names and kept(record):
                j = record.coef_names.index(column)
                b, se = float(record.coef[j]), float(np.sqrt(record.vcov[j][j]))
                if not np.isfinite(b) and not why:
                    why = coefficient_left_out(record, [column])
        entry |= {
            "per_bin_sd": b,
            "se_per_bin_sd": se,
            "bin_sd": float(sd),
            "per_raw_unit": b / sd,
            "se_per_raw_unit": se / sd,
            "visit_sd": visit_sd,
            "per_visit_sd": b / sd * visit_sd,
            "se_per_visit_sd": se / sd * visit_sd,
            "why_no_value": why,
        }
        rows.append(entry)
    return pd.DataFrame(rows)


def _read_slopes_of(key: str) -> tuple[str, ...]:
    """The read slopes' columns a term key builds (:data:`READ_SLOPES`)."""
    return tuple(
        t.column
        for t in TERMS[key].build(VisitRateSettings())
        if isinstance(t, Slope) and t.column in READ_SLOPES
    )


def count_effect_rows(design: Design, count: str, grid: np.ndarray) -> np.ndarray:
    """The rows of the coefficient vector that give a count curve's total
    effect at each count of ``grid``: the level after the session's first
    real change (the slope on :data:`APPLIES`) plus the curve there, the log
    rate ratio of a bin where the curve applies against one where it does
    not.

    Parameters
    ----------
    design : Design
        A unit's design with the count curve and its level.
    count : str
        The count's column, a value of :data:`COUNT_TERMS`.
    grid : np.ndarray, shape (n_points,)
        Counts (trials or visits).

    Returns
    -------
    np.ndarray, shape (n_points, n_coef)
    """
    applies = APPLIES[count]
    curve = curve_rows(design, COUNT_CURVE_TERMS[count])(
        np.log1p(np.asarray(grid, dtype=float))
    )
    level = contrasts.coefficient_contrast(design.coef_names, (applies,))
    return level[None, :] + curve


# --- The data counts along each curve's axis --------------------------------------

#: The key of a record's ``cohort_counts`` that holds :func:`axis_counts`.
AXIS_COUNTS = "axis_counts"

#: The number of points of each clock's grid (:func:`clock_cells`): even on
#: the log axis, so dense in the first second.
CLOCK_GRID_POINTS: dict[str, int] = {ARRIVAL: 40, LEAVING: 30}

#: The step of the drift's grid (visits).
DRIFT_GRID_STEP = 10

#: The cells of a count curve's counts (trials or visits): cell ``j`` is
#: ``[COUNT_GRID[j], COUNT_GRID[j + 1])``, even on ``log(1 + n)`` near
#: enough; the last also holds the counts beyond.
COUNT_GRID: tuple[int, ...] = (0, 1, 2, 3, 4, 6, 8, 11, 16, 23, 32, 45, 64, 100)

#: The states of a bin the counts along a time axis tell apart: a visit with
#: no reward; a rewarded visit before its pump onset (``rew`` 0); a rewarded
#: visit from its pump onset on (``rew`` 1).
STATES: tuple[str, ...] = ("omission", "rewarded_before_pump", "rewarded_after_pump")

#: The states of a past outcome on the reward history's axis.
PAST_STATES: dict[float, str] = {-0.5: "omission", 0.5: "rewarded", 0.0: "unknown"}


def clock_cells(
    clock: str, settings: VisitRateSettings
) -> tuple[np.ndarray, np.ndarray]:
    """A clock's grid and cells (s): :data:`CLOCK_GRID_POINTS` cells even on
    the log axis ``log(t + c)`` from the clock's range's start to its end
    (:data:`CLOCK_BASES`), each point the cell's middle on that axis.

    Returns
    -------
    points : np.ndarray, shape (n_points,)
        Where the curves are given (s); none at 0.
    edges : np.ndarray, shape (n_points + 1,)
        The cells' edges (s): cell ``j`` is ``[edges[j], edges[j + 1])``; the
        last cell also holds the rows beyond the range (where the clock is
        clamped and the curve is flat).
    """
    lo, hi, _ = CLOCK_BASES[clock]
    c = settings.axis_constant_s
    on_axis = np.linspace(np.log(lo + c), np.log(hi + c), CLOCK_GRID_POINTS[clock] + 1)
    edges = np.exp(on_axis) - c
    edges[0], edges[-1] = lo, hi
    points = np.exp((on_axis[:-1] + on_axis[1:]) / 2) - c
    return points, edges


def clock_grid(clock: str, settings: VisitRateSettings) -> np.ndarray:
    """The points of a clock's grid (s) (:func:`clock_cells`)."""
    return clock_cells(clock, settings)[0]


def drift_grid() -> np.ndarray:
    """The drift's grid (visits): :data:`DRIFT_GRID_STEP` steps over its
    range (:data:`DRIFT_BASIS`); cell ``j`` runs from point ``j`` to point
    ``j + 1``, the last also holds the visits beyond."""
    lo, hi, _ = DRIFT_BASIS
    return np.arange(lo, hi + 1e-9, DRIFT_GRID_STEP)


def state_index(rows: pd.DataFrame) -> np.ndarray:
    """Each row's place in :data:`STATES` (0 a visit with no reward, 1 a
    rewarded visit before its pump onset, 2 after it), shape ``(n_rows,)``.

    Raises
    ------
    ValueError
        If ``rew`` or the visit's outcome is not 0 or 1, or ``rew`` is 1 on
        a visit with no reward.
    """
    rew = rows[REWARD].to_numpy(dtype=float)
    rewarded = rows[VISIT_REWARDED].to_numpy(dtype=float)
    ok = np.isin(rew, (0.0, 1.0)) & np.isin(rewarded, (0.0, 1.0)) & (rew <= rewarded)
    if not ok.all():
        raise ValueError(
            f"{REWARD} and {VISIT_REWARDED} must be 0 or 1, and {REWARD} 1 only on "
            "a rewarded visit"
        )
    return (rewarded + rew).astype(int)


def _counts_on(
    sessions: Sequence[pd.DataFrame],
    cell: Callable[[pd.DataFrame], np.ndarray],
    state: Callable[[pd.DataFrame], np.ndarray],
    names: Sequence[str],
    n_cells: int,
) -> dict[str, dict[str, list]]:
    """The visits, bins and at-risk seconds of each cell and state, summed
    over the sessions (a visit counted in each session apart)."""
    measures = {
        "visits": {name: np.zeros(n_cells, dtype=int) for name in names},
        "bins": {name: np.zeros(n_cells, dtype=int) for name in names},
        "at_risk_s": {name: np.zeros(n_cells) for name in names},
    }
    for rows in sessions:
        if rows.empty:
            continue
        frame = pd.DataFrame(
            {
                "cell": cell(rows),
                "state": state(rows),
                "visit": rows[UNIT].to_numpy(),
                "exposure": rows[EXPOSURE].to_numpy(dtype=float),
            }
        )
        grouped = frame.groupby(["state", "cell"])
        for (k, j), group in grouped:
            name = names[int(k)]
            measures["visits"][name][int(j)] += int(group["visit"].nunique())
            measures["bins"][name][int(j)] += len(group)
            measures["at_risk_s"][name][int(j)] += float(group["exposure"].sum())
    return {
        m: {name: values.tolist() for name, values in by.items()}
        for m, by in measures.items()
    }


def cell_index(
    values: np.ndarray,
    edges: np.ndarray,
    *,
    name: str,
    beyond: Literal["last", "refuse"] = "last",
) -> np.ndarray:
    """Each value's cell: cell ``j`` is ``[edges[j], edges[j + 1])``. The one
    rule by which a value is put in a cell of a grid (the axis counts, the
    residual cells of the checks, the event rule's drop, a rate table).

    Parameters
    ----------
    values : np.ndarray, shape (n_values,)
    edges : np.ndarray, shape (n_cells + 1,)
        Increasing; the last may be ``inf``.
    name : str
        The values' name, for the message.
    beyond : {"last", "refuse"}
        A value at or beyond the last edge: in the last cell (``"last"``, a
        clock clamped beyond its range) or refused.

    Returns
    -------
    np.ndarray of int, shape (n_values,)

    Raises
    ------
    ValueError
        If a value is not finite, is below the first edge, or (``"refuse"``)
        is at or beyond the last edge.
    """
    x = np.asarray(values, dtype=float)
    edges = np.asarray(edges, dtype=float)
    if not np.isfinite(x).all() or np.any(x < edges[0]):
        raise ValueError(f"a value of {name} below its first cell or missing")
    index = np.searchsorted(edges, x, side="right") - 1
    if beyond == "refuse" and np.any(index > edges.size - 2):
        raise ValueError(f"a value of {name} at or beyond its last edge")
    return np.minimum(index, edges.size - 2)


def _cell_of(column: str, edges: np.ndarray) -> Callable[[pd.DataFrame], np.ndarray]:
    """``rows -> `` :func:`cell_index` of ``rows[column]``."""

    def cell(rows: pd.DataFrame) -> np.ndarray:
        return cell_index(rows[column].to_numpy(dtype=float), edges, name=column)

    return cell


def _past_state(column: str) -> Callable[[pd.DataFrame], np.ndarray]:
    codes = np.array(list(PAST_STATES))

    def state(rows: pd.DataFrame) -> np.ndarray:
        values = rows[column].to_numpy(dtype=float)
        index = np.flatnonzero(np.isin(values, codes, invert=True))
        if index.size:
            raise ValueError(f"a past outcome must be one of {list(codes)}")
        return np.searchsorted(np.sort(codes), values)

    return state


def _one_cell(rows: pd.DataFrame) -> np.ndarray:
    return np.zeros(len(rows), dtype=int)


def axis_counts(
    sessions: Sequence[pd.DataFrame],
    model: str | SeriesModel,
    settings: VisitRateSettings,
) -> dict[str, dict]:
    """The data counts along each curve's axis in one unit of the fit: where
    the data are, and what identifies each curve. No response is read and
    nothing is judged.

    For each history curve (B5 and B6), on the lag axis's cells
    (``event_history.history_cells``): ``event_history.history_counts``.
    For each clock the model has a curve over (the reward-effect curve is on
    the arrival clock), on its cells (:func:`clock_cells`), and for the drift
    on the visit index (:func:`drift_grid`): at each point, the visits, bins
    and at-risk seconds of each of :data:`STATES` in the point's cell. The
    reward effect is identified where both rewarded rows after the pump and
    rows of the other two states have data; where no omission visit has data
    the curve there is set by the penalty. For a count curve, on the cells of
    :data:`COUNT_GRID`, the same over the rows where the curve applies, and
    ``bins_not_applied``. For the reward history, at each lag
    of :data:`LAGS`, the same measures for each state of the past outcome
    (:data:`PAST_STATES`: an omission, a reward, or unknown).

    Parameters
    ----------
    sessions : sequence of pd.DataFrame
        The rows of each session in the unit's fit.
    model : str or SeriesModel
        A model of :data:`MODELS` by name, or a model given whole.
    settings : VisitRateSettings
        Its axis constant sets the clocks' cells.

    Returns
    -------
    dict
        Axis (a clock column, :data:`TRIAL`, :data:`LAG_TERM`, or a history
        curve's term) ->
        ``{"grid": [...], "edges": [...] (not for the lags), "visits": {state:
        [...]}, "bins": {...}, "at_risk_s": {...}}``, one entry per grid
        point, JSON-ready.
    """
    terms = set(_model(model).terms)
    if REWARD_EFFECT_KEY in terms:
        terms.add(ARRIVAL_KEY)
    out = {}
    for key, column in ((ARRIVAL_KEY, ARRIVAL), (LEAVING_KEY, LEAVING)):
        if key in terms:
            out[column] = _clock_counts(sessions, column, settings)
    if DRIFT_KEY in terms:
        out[TRIAL] = _drift_counts(sessions)
    for key, count in COUNT_TERMS.items():
        if key in terms:
            out[count] = _count_curve_counts(sessions, count)
    if REWARD_HISTORY_KEY in terms:
        out[LAG_TERM] = _lag_counts(sessions)
    for key, column, term in (
        (HISTORY_SELF_KEY, eh.SAME_KIND_LAGS, HISTORY_SELF_TERM),
        (HISTORY_OTHER_KEY, eh.OTHER_KIND_LAGS, HISTORY_OTHER_TERM),
    ):
        if key in terms:
            out[term] = eh.history_counts(
                sessions, column, settings.history_axis_constant_s, unit=UNIT
            )
    return out


def _clock_counts(
    sessions: Sequence[pd.DataFrame], clock: str, settings: VisitRateSettings
) -> dict:
    """The counts along a clock (:func:`clock_cells`), by state."""
    points, edges = clock_cells(clock, settings)
    return {
        "grid": points.tolist(),
        "edges": edges.tolist(),
        **_counts_on(
            sessions, _cell_of(clock, edges), state_index, STATES, points.size
        ),
    }


def _drift_counts(sessions: Sequence[pd.DataFrame]) -> dict:
    """The counts along the visit index (:func:`drift_grid`), by state."""
    grid = drift_grid()
    edges = np.append(grid, np.inf)
    return {
        "grid": grid.tolist(),
        "edges": edges[:-1].tolist(),
        **_counts_on(sessions, _cell_of(TRIAL, edges), state_index, STATES, grid.size),
    }


def _count_curve_counts(sessions: Sequence[pd.DataFrame], count: str) -> dict:
    """The counts along a count curve (:data:`COUNT_GRID`) over the rows
    where it applies, by state, and ``bins_not_applied``."""
    edges = np.asarray(COUNT_GRID, dtype=float)
    applied = [rows[rows[APPLIES[count]] == 1] for rows in sessions]
    return {
        "grid": edges[:-1].tolist(),
        "edges": edges.tolist(),
        "bins_not_applied": int(
            sum(int((rows[APPLIES[count]] != 1).sum()) for rows in sessions)
        ),
        **_counts_on(
            applied, _cell_of(count, edges), state_index, STATES, edges.size - 1
        ),
    }


def _lag_counts(sessions: Sequence[pd.DataFrame]) -> dict:
    """The counts at each lag of :data:`LAGS`, by the past outcome's state
    (:data:`PAST_STATES`)."""
    names = [PAST_STATES[c] for c in sorted(PAST_STATES)]
    lags: dict = {"grid": list(LAGS)}
    for measure in ("visits", "bins", "at_risk_s"):
        lags[measure] = {name: [] for name in names}
    for column in PAST_OUTCOME_COLUMNS:
        counted = _counts_on(sessions, _one_cell, _past_state(column), names, 1)
        for measure in ("visits", "bins", "at_risk_s"):
            for name, values in counted[measure].items():
                lags[measure][name].append(values[0])
    return lags


# --- The family of a fit ------------------------------------------------------


@dataclass(frozen=True)
class SeriesFamily:
    """What a fit of the series models, and how it reads and counts its rows.

    The rate of a kind (:data:`RATE_FAMILY`, the default of
    :func:`fit_visit_rate`) is a Poisson model of each bin's event starts
    with the offset ``log(exposure)``; the kind given an event
    (``event_kind_model.KIND_FAMILY``) is a Bernoulli model on the events,
    with no offset. Both read the same terms and follow the same unit,
    penalty and neutral-filling rules.

    Attributes
    ----------
    name : str
    likelihood : Likelihood
    response : str
        The response column the fitter reads.
    offset : bool
        Whether the design has the offset ``log(exposure)``.
    kinds : tuple of str
        The values of ``kind`` a fit of the family takes.
    axis_counts : callable
        ``(sessions, model, settings) -> dict``: the counts along each
        curve's axis of one unit's rows (as :func:`axis_counts`), kept in
        each record's ``cohort_counts[AXIS_COUNTS]``.
    axis_measures : tuple of str
        The measures of each grid point and state in those counts.
    history_measures : tuple of str
        The measures of each cell of a history curve's lag axis there.
    past_kind : mapping of str to str
        Each history curve (its design name) -> the kind of its past events
        as the readings name it.
    models : mapping of str to SeriesModel
        The family's table of models: a model named in a fit is read from
        it (the rate's :data:`MODELS`; the kind model's own table).
    event_count : str or None
        The column of each row's events, which the cohort counts
        (``events_<step>``) sum; None for rows that are each one event.
    check_unit : callable or None
        ``sessions -> None``, on a unit's rows of each session (a mapping)
        before its design is built: raises :class:`UnitNotFitted` for a unit
        the family cannot fit. None: no check.
    """

    name: str
    likelihood: Likelihood
    response: str
    offset: bool
    kinds: tuple[str, ...]
    axis_counts: Callable[..., dict]
    axis_measures: tuple[str, ...]
    history_measures: tuple[str, ...]
    past_kind: Mapping[str, str]
    models: Mapping[str, SeriesModel]
    event_count: str | None = RESPONSE
    check_unit: Callable[[Mapping[SessionKey, pd.DataFrame]], None] | None = None


#: The rate of one kind: Poisson on the bins, the offset ``log(exposure)``.
RATE_FAMILY = SeriesFamily(
    name="rate",
    likelihood=Poisson(),
    response=RESPONSE,
    offset=True,
    kinds=tuple(EVENT_KINDS),
    axis_counts=axis_counts,
    axis_measures=("visits", "bins", "at_risk_s"),
    history_measures=("pairs", "bins", "at_risk_s", "visits", "past_events"),
    past_kind={HISTORY_SELF_TERM: "same", HISTORY_OTHER_TERM: "other"},
    models=MODELS,
)


# --- The cohort step ----------------------------------------------------------


def outcome_columns(bins: pd.DataFrame, port_experiences: pd.DataFrame) -> pd.DataFrame:
    """Each in-visit bin's outcome columns: :data:`REWARD`,
    :data:`VISIT_REWARDED`, :data:`PAST_OUTCOME_COLUMNS` and :data:`TRIAL`.

    ``rew`` is 1 when the bin's visit is rewarded and its outcome is known at
    the bin's left edge, else 0. An outcome is known at a time ``t`` when its
    ``outcome_known_time`` is at or before ``t`` (the rule by which
    ``lagged_trial_rewards`` gives the bins' known outcomes): for a rewarded
    visit that is its pump onset (``reward_on_time``), so a bin whose left
    edge is at or after the pump onset has ``rew`` 1 and a bin that holds the
    onset inside it has 0. A visit with no reward has 0 in every bin (when
    its omission becomes known does not change the value). Lag ``j`` of the
    reward history is the outcome of the ``j``-th port experience before the
    bin's visit (lag 1 the visit before), the same in every bin of the visit
    (each earlier outcome is known before the visit starts): +1/2 a reward,
    -1/2 an omission, 0 where the session has no such visit. The trial is
    the visit's ``experience_id``.

    Parameters
    ----------
    bins : pd.DataFrame
        In-visit bins of one session (``well_visit_id`` and ``bin_start_s``).
    port_experiences : pd.DataFrame
        The session's port experiences (``visit_timebins`` reads the same).
        Their checks refuse a rewarded visit without a pump onset and an
        outcome without a time, so every in-visit bin has an outcome.

    Returns
    -------
    pd.DataFrame
        The columns, on the index of ``bins``.

    Raises
    ------
    ValueError
        If a bin has no visit.
    """
    require_columns(bins, [UNIT, "bin_start_s"], "the bins")
    experiences = prepare_port_experiences(port_experiences)
    rewarded = experiences["is_reward"].to_numpy(dtype=bool)
    known = experiences["outcome_known_time"].to_numpy(dtype=float)
    visit = bins[UNIT].to_numpy(dtype=float, na_value=np.nan)
    if np.isnan(visit).any():
        raise ValueError("an outcome needs the bin's visit: in-visit bins only")
    visit = visit.astype(np.int64)
    out = pd.DataFrame(index=bins.index)
    out[REWARD] = (
        rewarded[visit] & (bins["bin_start_s"].to_numpy(dtype=float) >= known[visit])
    ).astype(float)
    out[VISIT_REWARDED] = rewarded[visit].astype(float)
    coded = np.where(rewarded, 0.5, -0.5)
    for j, column in enumerate(PAST_OUTCOME_COLUMNS, start=1):
        before = visit - j
        values = np.zeros(visit.size)
        values[before >= 0] = coded[before[before >= 0]]
        out[column] = values
    out[TRIAL] = visit.astype(float)
    return out


#: The ``kind`` of the rows and fits of the kind given an event
#: (``event_kind_model``): rows that are event starts, not bins.
KIND_GIVEN_AN_EVENT = "SWR given an event"


def _require_int_counts(counts: Mapping, where: str) -> None:
    """Refuse cohort counts whose values are not whole numbers or flags (a
    nested mapping is read the same way): :func:`_summed` sums them."""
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
        The selected bins with :func:`outcome_columns` and the lags of their
        past events (``event_history.history_columns``).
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


def _label_counts(table: pd.DataFrame) -> dict[str, dict]:
    counted = count_visit_context(table)
    return {
        str(label): {"n": int(row["n"]), "kept": bool(row["kept"])}
        for label, row in counted.iterrows()
    }


def _counted(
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
        ``events_selected`` (by ``select_visit_context``);
        ``bins_selected_split_at_risk`` (the selected bins whose at-risk
        time is in two pieces, ``visit_timebins``' ``split_at_risk``). A
        model's rows are counted at the fit (:func:`model_rows`).
    """
    _kind(kind)
    bins = visit_timebins(
        stop_table,
        events,
        port_experiences,
        kind=kind,
        bin_s=bin_s,
        excluded_intervals=excluded_intervals,
    )
    kind_events = events[events["is_swr"] == EVENT_KINDS[kind]]
    selected = select_visit_context(bins).reset_index(drop=True)
    selected = pd.concat(
        [
            selected,
            outcome_columns(selected, port_experiences),
            eh.history_columns(selected, events, kind),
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
            select_visit_context(kind_events)["event_start_s"]
            .isin(bins.attrs["starts_not_at_risk_s"])
            .sum()
        ),
    }
    counts |= _counted(selected, "selected")
    # bins whose at-risk time is in two pieces: history read at the first
    counts["bins_selected_split_at_risk"] = int(selected["split_at_risk"].sum())
    if qvals is not None:
        visits = visit_covariates(selected, port_experiences, qvals)
        selected = attach_visit_covariates(selected, visits)
        counts["visit_covariates"] = visits.attrs["counts"]
    return CohortRows(kind, selected, counts)


def model_rows(
    rows: pd.DataFrame,
    model: str | SeriesModel,
    settings: VisitRateSettings,
    family: SeriesFamily | None = None,
) -> tuple[pd.DataFrame, dict]:
    """A model's rows of one session: the cohort rows with every column the
    model reads (:func:`model_reads`), with the clocks on the log axis.

    Parameters
    ----------
    rows : pd.DataFrame
        One session's cohort rows (``CohortRows.rows``).
    model : str or SeriesModel
    settings : VisitRateSettings
        Its ``axis_constant_s`` sets the log axis.
    family : SeriesFamily, optional
        The family whose rows these are (its response is read, its
        ``event_count`` counted); :data:`RATE_FAMILY` by default.

    Returns
    -------
    rows : pd.DataFrame
        The rows kept, with :data:`LOG_ARRIVAL` and :data:`LOG_LEAVING` for
        the clocks the model reads (and, for a model with a history curve,
        its lags on the log axis, ``event_history.LOG_COLUMNS``).
    counts : dict
        ``bins_missing`` (each column's missing values), the bins and their
        event starts ``missing_any`` (dropped: a missing column other than
        :data:`NEUTRAL_FILLED`, which the unit sets to the neutral value,
        :func:`unit_rows`) and ``model`` (kept), and the visits of the rows
        kept with a reward (``visits_rewarded``) and with none
        (``visits_omission``): what identifies the reward effect.
    """
    family = RATE_FAMILY if family is None else family
    read = list(model_reads(model, family))
    require_columns(
        rows,
        [*read, UNIT, VISIT_REWARDED],
        "the cohort rows (the visit covariates come from "
        "cohort_rows(..., qvals=qvals_table))",
    )
    missing = rows[read].isna()
    dropped_for = [c for c in read if c not in NEUTRAL_FILLED]
    any_missing = missing[dropped_for].any(axis=1).to_numpy()
    counts: dict = {"bins_missing": {c: int(missing[c].sum()) for c in read}}
    counts |= _counted(rows.loc[any_missing], "missing_any", family.event_count)
    kept = rows.loc[~any_missing].reset_index(drop=True)
    for clock, column in _LOG_COLUMN.items():
        if clock in read:
            kept[column] = settings.axis(kept[clock].to_numpy(dtype=float))
    for lags, column in eh.LOG_COLUMNS.items():
        if lags in read:
            kept[column] = eh.on_axis(kept[lags], settings.history_axis_constant_s)
    counts |= _counted(kept, "model", family.event_count)
    visits = kept.groupby(UNIT)[VISIT_REWARDED].first()
    counts["visits_rewarded"] = int((visits == 1).sum())
    counts["visits_omission"] = int((visits == 0).sum())
    return kept, counts


def _summed(counts: Sequence[Mapping]) -> dict:
    """The cohort counts of a unit: its sessions' counts, summed key by key
    (a count summed, a nested mapping summed by its keys, a flag that must
    agree kept once). The counts of one session are themselves."""
    out: dict = {}
    for name in dict.fromkeys(k for c in counts for k in c):
        values = [c[name] for c in counts if name in c]
        if all(isinstance(v, Mapping) for v in values):
            out[name] = _summed(values)
        elif all(isinstance(v, bool | np.bool_) for v in values):
            if len(set(values)) > 1:
                raise ValueError(f"cohort count {name!r} differs between sessions")
            out[name] = values[0]
        elif all(isinstance(v, int | np.integer) for v in values):
            out[name] = int(sum(values))
        else:
            raise ValueError(f"cohort count {name!r} cannot be summed: {values}")
    return out


def _lag_curve_identified(sessions: Sequence[pd.DataFrame]) -> bool:
    """Whether the unit's rows identify the reward-history curve's
    unpenalized part.

    The curve's penalty leaves a constant and a line in log lag unpenalized;
    on a row they give ``sum_l r_l`` and ``sum_l r_l log l``. With each
    session's intercept, these columns must have full rank on the unit's
    rows. They do not when, in every session of the unit, every outcome is
    the same (each lag column constant in each session).
    """
    parts = [rows for rows in sessions if len(rows)]
    if not parts:
        return False
    lags = np.vstack(
        [p[list(PAST_OUTCOME_COLUMNS)].to_numpy(dtype=float) for p in parts]
    )
    sizes = [len(p) for p in parts]
    indicators = np.repeat(np.eye(len(parts)), sizes, axis=0)
    columns = np.column_stack(
        [indicators, lags.sum(axis=1), lags @ np.log(np.asarray(LAGS))]
    )
    return np.linalg.matrix_rank(columns) == columns.shape[1]


def _filled_counts(pooled: pd.DataFrame, where: np.ndarray) -> dict:
    """The visits, bins and at-risk seconds of the rows ``where``, in all and
    by ``qvals_missing_reason`` (``by_reason``)."""

    def measured(rows: pd.DataFrame) -> dict:
        return {
            "visits": int(len(rows.drop_duplicates(["_session", UNIT]))),
            "bins": int(len(rows)),
            "at_risk_s": float(rows[EXPOSURE].sum()),
        }

    rows = pooled.loc[where]
    by_reason = {}
    if "qvals_missing_reason" in rows:
        reasons = rows["qvals_missing_reason"].fillna("none").astype(str)
        by_reason = {
            reason: measured(part) for reason, part in rows.groupby(reasons.to_numpy())
        }
    return {**measured(rows), "by_reason": by_reason}


def unit_rows(
    sessions: Mapping[SessionKey, pd.DataFrame],
    model: str | SeriesModel,
    settings: VisitRateSettings,
    *,
    covariate_scale: Mapping[str, Mapping[str, float]] | None = None,
) -> tuple[dict[SessionKey, pd.DataFrame], dict]:
    """The unit step: one unit's model rows with what the unit sets.

    For the terms of ``model``:

    - ``value``, ``uncert``: a visit with no value (or no uncertainty) gets
      the neutral value, the unit's mean over its visits with one (each visit
      once), so the centered covariate is 0 there (the author's reading, by
      analogy, of the lead's rule that a count curve applies only after a
      real change, neutral before it; these visits are mostly the sessions'
      final omission visits, ``visit_covariates``).
    - ``rew:value``: :data:`REW_X_VALUE`, ``rew`` times the value less the
      unit's mean value over its visits (the centering constant, recorded).
    - a count curve: the count on ``log(1 + n)`` (:data:`LOG_COUNT`) and its
      level and ``by`` (:data:`APPLIES`): 1 where the count is known and the
      visit is after the session's first real change or switch; else 0, where
      neither the level nor the curve contributes (a missing rule-change count
      is neutral).

    Nothing is dropped; the rows set to a neutral value are counted.

    Parameters
    ----------
    sessions : mapping of (animal, session_date, epoch) to pd.DataFrame
        The unit's model rows of each session (:func:`model_rows`).
    model : str or SeriesModel
    settings : VisitRateSettings
    covariate_scale : mapping, optional
        The ``covariate_scale`` of another unit step's record (the training
        rows of a held-out score, or the bins of the kind model's design):
        its means and centering constant are applied to these rows, and none
        is computed from them. None computes them from these rows.

    Returns
    -------
    sessions : dict
        The rows, with the columns above.
    record : dict
        ``covariate_scale`` (for value and uncertainty: the mean and SD over
        the unit's visits, the visits with a value, and the centering constant
        of ``rew:value``; a slope per raw unit times the SD is the slope per
        SD of the unit's visits) and ``neutral_filled`` (per covariate, the
        visits, bins and at-risk seconds set to the neutral value, the visits
        by reason; per count curve, those where it does not apply).

    Raises
    ------
    UnitNotFitted
        If no visit of the unit has a value (or an uncertainty) the model
        reads, or it is the same on every visit of the unit (not checked
        with ``covariate_scale``).
    """
    terms = _model(model).terms
    out = {key: rows.copy() for key, rows in sessions.items()}
    record: dict = {"covariate_scale": {}, "neutral_filled": {}}
    parts = [
        rows.assign(_session=i) for i, rows in enumerate(out.values()) if len(rows)
    ]
    if not parts:
        return out, record
    pooled = pd.concat(parts, ignore_index=True)
    reads = {c for key in terms for c in TERMS[key].reads}
    for column in (VALUE, UNCERTAINTY):
        if column in reads:
            scale, filled = _fill_neutral(
                out,
                pooled,
                column,
                None if covariate_scale is None else covariate_scale[column],
            )
            record["covariate_scale"][column] = scale
            record["neutral_filled"][column] = filled
    if REW_X_VALUE_KEY in terms:
        _add_rew_x_value(out, record["covariate_scale"][VALUE])
    for key, count in COUNT_TERMS.items():
        if key in terms:
            record["neutral_filled"][count] = _add_count_columns(out, pooled, count)
    return out, record


def _fill_neutral(
    out: Mapping[SessionKey, pd.DataFrame],
    pooled: pd.DataFrame,
    column: str,
    given: Mapping[str, float] | None,
) -> tuple[dict, dict]:
    """Value or uncertainty: each missing value of ``column`` set to the
    unit's mean over its visits (``given``'s, when another unit step's scale
    is given), in place in ``out``.

    Returns
    -------
    scale : dict
        ``visit_mean``, ``visit_sd`` and ``n_visits_known`` (a copy of
        ``given`` when given).
    filled : dict
        :func:`_filled_counts` of the rows set to the mean.

    Raises
    ------
    UnitNotFitted
        If, with no ``given``, no visit of the unit has ``column`` or it is
        the same on every visit.
    """
    if given is not None:
        scale = dict(given)
    else:
        visits = pooled.drop_duplicates(["_session", UNIT])[column].dropna()
        if visits.empty:
            raise UnitNotFitted(f"no_known_value: no visit of the unit has {column}")
        if visits.nunique() < 2:
            raise UnitNotFitted(f"constant_covariate: {column} is constant in the unit")
        scale = {
            "visit_mean": float(visits.mean()),
            "visit_sd": float(visits.std(ddof=0)),
            "n_visits_known": int(len(visits)),
        }
    filled = _filled_counts(pooled, pooled[column].isna().to_numpy())
    for rows in out.values():
        rows[column] = rows[column].fillna(scale["visit_mean"])
    return scale, filled


def _add_rew_x_value(out: Mapping[SessionKey, pd.DataFrame], scale: dict) -> None:
    """:data:`REW_X_VALUE` in place in ``out``: ``rew`` times the value less
    the centering constant, ``scale``'s ``rew_x_value_center`` (set to its
    ``visit_mean`` when absent, and so recorded)."""
    center = scale.setdefault("rew_x_value_center", scale["visit_mean"])
    for rows in out.values():
        rows[REW_X_VALUE] = rows[REWARD] * (rows[VALUE] - center)


def _add_count_columns(
    out: Mapping[SessionKey, pd.DataFrame], pooled: pd.DataFrame, count: str
) -> dict:
    """A count curve's columns in place in ``out``: the count on
    ``log(1 + n)`` (:data:`LOG_COUNT`, 0 where missing) and its level and
    ``by`` (:data:`APPLIES`: 1 where the count is known and the visit is
    after the session's first real change or switch). Returns the rows
    whose count is missing and those where the curve does not apply
    (:func:`_filled_counts` of each)."""
    for rows in out.values():
        known = rows[count].notna().to_numpy()
        applies = known & (rows[_AFTER[count]].to_numpy(dtype=float) == 1)
        rows[LOG_COUNT[count]] = np.log1p(rows[count].fillna(0.0).to_numpy(dtype=float))
        rows[APPLIES[count]] = applies.astype(float)
    known = pooled[count].notna().to_numpy()
    not_applied = ~known | (pooled[_AFTER[count]].to_numpy(dtype=float) != 1)
    return {
        "missing": _filled_counts(pooled, ~known),
        "not_applied": _filled_counts(pooled, not_applied),
    }


# --- The fit -------------------------------------------------------------------

#: The penalty rule of a unit whose curves' penalties REML chooses.
REML_RULE = "reml"
#: The penalty rule of a unit that holds the penalties its animal's fit chose.
HELD_RULE = "held from the animal's fit"
#: How the curves' penalties are set at each unit of the fit (lead,
#: 2026-11-29, 14:47: "Animal stiffness"): an animal's fit chooses them by
#: REML; a day's (and a session's) fit holds those its animal's fit chose.
#: :func:`fit_visit_rate` acts by this table.
PENALTY_RULES: dict[str, str] = {
    "animal": REML_RULE,
    "day": HELD_RULE,
    "session": HELD_RULE,
}


def kept(record: FitRecord) -> bool:
    """Whether a unit's fit is kept: converged, with no ``no_fit`` cause."""
    return record.status == CONVERGED and not record.no_fit


#: Why a unit has no value of a reading. Each is the first part of a
#: ``why_no_value`` entry (``"<reason>"`` or ``"<reason>: <detail>"``); the
#: entry is empty where the unit has a value. The model has no such term; the
#: unit's fit is not kept (its status and ``no_fit`` cause); the unit's design
#: leaves the term out (with the design's reason, ``terms_left_out``); the
#: fitter left a coefficient the reading uses out (with its reason,
#: ``FitRecord.left_out``); the unit step recorded no SD over the visits; the
#: value is not finite for no other recorded reason.
NOT_IN_MODEL = "not in the model"
FIT_NOT_KEPT = "fit not kept"
TERM_LEFT_OUT = "term left out"
COEFFICIENT_LEFT_OUT = "coefficient left out"
NO_VISIT_SD = "no visit SD"
VALUE_NOT_FINITE = "value not finite"
NO_VALUE_REASONS: tuple[str, ...] = (
    NOT_IN_MODEL,
    FIT_NOT_KEPT,
    TERM_LEFT_OUT,
    COEFFICIENT_LEFT_OUT,
    NO_VISIT_SD,
    VALUE_NOT_FINITE,
)


def no_value(reason: str, detail: str = "") -> str:
    """A ``why_no_value`` entry: one of :data:`NO_VALUE_REASONS` and its
    detail.

    Raises
    ------
    ValueError
        If ``reason`` is not one of :data:`NO_VALUE_REASONS`.
    """
    if reason not in NO_VALUE_REASONS:
        raise ValueError(f"reason must be one of {NO_VALUE_REASONS}: {reason!r}")
    return f"{reason}: {detail}" if detail else reason


def no_value_reason(why: str) -> str:
    """The reason of a ``why_no_value`` entry (:data:`NO_VALUE_REASONS`; the
    part before ``": "``), ``""`` for an empty entry.

    Raises
    ------
    ValueError
        If the entry does not start with one of :data:`NO_VALUE_REASONS`.
    """
    if not why:
        return ""
    reason = why.split(": ", 1)[0]
    if reason not in NO_VALUE_REASONS:
        raise ValueError(f"an unknown reason for no value: {why!r}")
    return reason


def fit_not_kept(record: FitRecord) -> str:
    """The ``why_no_value`` entry of a unit whose fit is not kept: its status
    and its ``no_fit`` cause."""
    return no_value(
        FIT_NOT_KEPT, record.status + (f"; {record.no_fit}" if record.no_fit else "")
    )


def term_left_out(record: FitRecord, key: str, name: str) -> str:
    """The ``why_no_value`` entry of a unit whose design has no ``name`` (a
    design term or column) of the term ``key``: the design's reason
    (``model_settings["terms_left_out"]``), else that the design lacks it."""
    reason = record.model_settings.get("terms_left_out", {}).get(key)
    return no_value(
        TERM_LEFT_OUT,
        f"{key}: {reason}" if reason else f"the unit's design has no {name}",
    )


def coefficient_left_out(record: FitRecord, names: Sequence[str]) -> str:
    """The ``why_no_value`` entry of a unit whose fit has no finite value of
    the coefficients ``names``: each of the fitter's reasons
    (``record.left_out``; ``"not finite"`` where it gives none) with the
    coefficients it left out, ``"<reason>: <name>, ..."``, joined by ``"; "``."""
    by_reason: dict[str, list[str]] = {}
    for name in names:
        by_reason.setdefault(str(record.left_out.get(name) or "not finite"), []).append(
            name
        )
    return no_value(
        COEFFICIENT_LEFT_OUT,
        "; ".join(f"{r}: {', '.join(n)}" for r, n in sorted(by_reason.items())),
    )


def unit_columns(record: FitRecord) -> dict[str, str]:
    """A record's unit as table columns: ``animal``, ``session_date``,
    ``epoch`` (``""`` for a part the unit lacks) and ``fit_by``."""
    return {
        "animal": record.animal,
        "session_date": record.session_date,
        "epoch": record.epoch,
        "fit_by": record.fit_by,
    }


class VisitRateFit(NamedTuple):
    """One model's fit of one kind over a set of sessions.

    Attributes
    ----------
    spec : SeriesModel
        The model fitted (its terms, layer and parent; :attr:`model` is its
        name). A reader takes the model's terms from it, not from its name.
    kind : str
    settings : VisitRateSettings
    designs : dict of tuple to Design or None
        Each unit's design, by the unit's key (``FitRecord.unit_key``),
        built on the unit's own rows; None for a unit that cannot be fitted
        for a term (its record's ``no_fit`` says why).
    records : list of FitRecord
        One per unit of the fit, in the order of each unit's first session
        given; ``cohort_counts`` holds the cohort step's counts too, summed
        over the unit's sessions, the model's counts and the counts along
        each curve's axis (:data:`AXIS_COUNTS`); ``model_settings``
        (:func:`_model_settings`, the same keys for every unit) names the
        model, its layer, parent and terms, the axis and its constant, the
        penalty rule (and, at a day or a session, the animal fit the
        penalties are held from), the held and start penalties, the weak
        prior SD, the terms the unit's design leaves out and the unit step's
        constants.
    animal_fit : VisitRateFit or None
        At ``fit_by`` day or session, the animal fit whose penalties the
        units hold; None at the animal.
    family : SeriesFamily
        What the fit models (:data:`RATE_FAMILY`, the rate of ``kind``).
    """

    spec: SeriesModel
    kind: str
    settings: VisitRateSettings
    designs: dict[tuple, Design | None]
    records: list[FitRecord]
    animal_fit: VisitRateFit | None = None
    family: SeriesFamily = RATE_FAMILY

    @property
    def model(self) -> str:
        """The model's name (``spec.name``)."""
        return self.spec.name

    def design_of(self, record: FitRecord) -> Design | None:
        """The design of a record's unit (None for a unit not fitted)."""
        return self.designs[record.unit_key]


def _fitted_rows(
    record: FitRecord, sessions: Mapping[SessionKey, pd.DataFrame]
) -> list[pd.DataFrame]:
    """The rows one unit's fit used: each session with rows in the fit, whole.

    Raises
    ------
    ValueError
        If the fit kept only part of a session's rows: the counts along the
        axis could not say which rows the fit used.
    """
    out = []
    for entry in record.sessions:
        if entry["n_rows"] == 0:
            continue
        rows = sessions[(entry["animal"], entry["session_date"], entry["epoch"])]
        if entry["n_rows"] != len(rows):
            raise ValueError(
                f"session {entry['animal']}/{entry['session_date']}/{entry['epoch']}: "
                f"the fit used {entry['n_rows']} of its {len(rows)} rows; the counts "
                "along the axis count whole sessions"
            )
        out.append(rows)
    return out


def _unit_keys(spec: SeriesModel, rows: pd.DataFrame) -> tuple[tuple[str, ...], dict]:
    """The term keys of a unit's design and the terms it leaves out, with
    why: the reward-effect curve leaves a unit with no row of ``rew`` 1, a
    count curve a unit with no row where it applies (neither can be
    centered on the unit's rows, and neither has data there)."""
    keys = spec.terms
    left = {}
    if REWARD_EFFECT_KEY in keys and not (rows[REWARD] == 1).any():
        left[REWARD_EFFECT_KEY] = "the unit has no row with rew 1"
    for key, count in COUNT_TERMS.items():
        if key in keys and not (rows[APPLIES[count]] == 1).any():
            left[key] = "the unit has no row where the curve applies"
    return tuple(k for k in keys if k not in left), left


def held_from_animal(animal: FitRecord, curves: Sequence[str]) -> tuple[dict, dict]:
    """The log penalties a day holds from its animal's fit, and what is
    recorded of them.

    The rule: a curve whose penalty REML chose in the animal's converged fit
    is held at that value, at a bound or not (the bound is recorded); a curve
    without a chosen value there (the animal's fit not converged, the search
    not run, the curve inactive) is chosen by REML in the day's own fit, and
    the record says why.

    Parameters
    ----------
    animal : FitRecord
        The animal's record in the animal fit of the same model, kind and
        settings.
    curves : sequence of str
        The design names of the curves whose penalties the day would hold.

    Returns
    -------
    held : dict of str to float
        Curve -> the log penalty held.
    record : dict
        JSON-ready: the animal fit's identity (``animal``, ``model``,
        ``kind``, ``status``, ``no_fit``), its ``log_penalty`` entry of each
        curve, ``held`` and ``chosen_by_the_unit`` (curve -> why the day
        chooses it).
    """
    held, own = {}, {}
    for curve in curves:
        entry = animal.log_penalty.get(curve, {})
        if kept(animal) and entry.get("set") == REML_RULE:
            held[curve] = float(entry["log_penalty"])
        else:
            own[curve] = (
                f"the animal's fit has no chosen value ({animal.status}"
                + (f", {animal.no_fit}" if animal.no_fit else "")
                + f", {entry.get('set', 'no entry')})"
            )
    record = {
        "animal": animal.animal,
        "model": animal.model,
        "kind": animal.kind,
        "status": animal.status,
        "no_fit": animal.no_fit,
        "log_penalty": {c: animal.log_penalty.get(c) for c in curves},
        "held": held,
        "chosen_by_the_unit": own,
    }
    return held, record


def _model_settings(
    spec: SeriesModel,
    settings: VisitRateSettings,
    *,
    left: Mapping[str, str],
    from_animal: dict | None,
    start: Mapping[str, float],
    covariate_scale: Mapping,
) -> dict:
    """A record's ``model_settings``, the same keys for a fitted unit and
    one not fitted: the model (its name, layer, parent and terms), the terms
    the unit's design leaves out (``terms_left_out``), the axis and its
    constant, the penalty rule (:data:`PENALTY_RULES`) and, at a day or a
    session, the animal fit the penalties are held from (``animal_fit``,
    :func:`held_from_animal`'s record; None at the animal or for a unit not
    fitted), the held penalties of the settings, the start penalties the
    unit used, the weak prior SD and the unit step's constants
    (``covariate_scale``)."""
    return {
        "model": spec.name,
        "layer": spec.layer,
        "parent": spec.parent,
        "terms": list(spec.terms),
        "terms_left_out": dict(left),
        "axis": "log(t + c)",
        "axis_constant_s": settings.axis_constant_s,
        "penalty_rule": PENALTY_RULES[settings.fit_by],
        "animal_fit": from_animal,
        "held_log_penalties": dict(settings.held_log_penalties or {}),
        "start_log_penalties": dict(start),
        "weak_prior_sd": settings.weak_prior_sd,
        "covariate_scale": dict(covariate_scale),
    }


def _not_fitted(
    spec: SeriesModel,
    kind: str,
    unit: tuple,
    own: Mapping[SessionKey, pd.DataFrame],
    unit_counts: dict,
    settings: VisitRateSettings,
    error: UnitNotFitted,
    family: SeriesFamily,
) -> FitRecord:
    """The record of a unit that cannot be fitted for a term
    (:class:`UnitNotFitted`): no coefficients, ``no_fit`` the reason."""
    animal, session_date, epoch = unit_fields(unit)
    rows = pd.concat(list(own.values()), ignore_index=True)
    return FitRecord(
        model=spec.name,
        kind=kind,
        animal=animal,
        session_date=session_date,
        epoch=epoch,
        likelihood=family.likelihood.name,
        n_rows=len(rows),
        n_units=int(rows[UNIT].nunique()) if len(rows) else 0,
        n_events=float(rows[family.response].sum()) if len(rows) else 0.0,
        cohort_counts={**unit_counts, AXIS_COUNTS: {}},
        coef_names=[],
        coef=[],
        vcov=[],
        log_penalty={},
        edf={},
        status=NOT_FITTED,
        newton_decrement=float("nan"),
        n_iter=0,
        left_out={},
        left_out_round={},
        support={},
        collinearity={},
        basis={},
        standardization={},
        table_sha256={},
        no_fit=str(error),
        fit_by=settings.fit_by,
        sessions=[
            {
                "animal": key[0],
                "session_date": key[1],
                "epoch": key[2],
                "n_rows": len(part),
            }
            for key, part in own.items()
        ],
        model_settings=_model_settings(
            spec, settings, left={}, from_animal=None, start={}, covariate_scale={}
        ),
    )


def _animal_fit(
    cohort: Mapping[SessionKey, CohortRows],
    spec: SeriesModel,
    kind: str,
    settings: VisitRateSettings,
    table_sha256: Mapping[str, str] | None,
    animal_fit: VisitRateFit | None,
    family: SeriesFamily,
) -> VisitRateFit:
    """The animal fit whose penalties a held unit holds: ``animal_fit``,
    checked, or the fit at the animal of the same sessions.

    Raises
    ------
    ValueError
        If ``animal_fit`` is of another model, kind, settings or family.
    """
    animal_settings = replace(settings, fit_by="animal")
    if animal_fit is None:
        animal_fit = fit_visit_rate(
            cohort,
            model=spec,
            kind=kind,
            settings=animal_settings,
            table_sha256=table_sha256,
            family=family,
        )
    if (
        animal_fit.spec,
        animal_fit.kind,
        animal_fit.settings,
        animal_fit.family,
    ) != (spec, kind, animal_settings, family):
        raise ValueError(
            "animal_fit must be the animal fit of the same model, kind and settings"
        )
    return animal_fit


def _session_rows(
    cohort: Mapping[SessionKey, CohortRows],
    spec: SeriesModel,
    kind: str,
    settings: VisitRateSettings,
    family: SeriesFamily,
) -> tuple[dict, dict, dict, dict]:
    """Each session's model rows (:func:`model_rows`), its design rows (the
    rows of the kind given an event give them, rows of the rate family;
    ``CohortRows`` checks that), its counts, and the sessions of each unit of
    ``settings.fit_by``.

    Raises
    ------
    ValueError
        If a session's rows are of another kind.
    """
    sessions, design_sessions, counts, units = {}, {}, {}, {}
    for key, rows in cohort.items():
        if rows.kind != kind:
            raise ValueError(
                f"session {'/'.join(key)}: rows of {rows.kind}, not {kind}"
            )
        sessions[key], own_counts = model_rows(rows.rows, spec, settings, family)
        if rows.design_rows is not None:
            design_sessions[key], own_counts["design_rows"] = model_rows(
                rows.design_rows, spec, settings, RATE_FAMILY
            )
        counts[key] = rows.counts | own_counts
        units.setdefault(unit_key(key, settings.fit_by), []).append(key)
    return sessions, design_sessions, counts, units


def _prepared_unit(
    own: Mapping[SessionKey, pd.DataFrame],
    design_own: Mapping[SessionKey, pd.DataFrame] | None,
    spec: SeriesModel,
    settings: VisitRateSettings,
    family: SeriesFamily,
    unit_counts: dict,
) -> tuple[dict, dict, dict]:
    """A unit's rows ready for its design and fit: the unit step
    (:func:`unit_rows`; with design rows, their constants applied to the
    rows fitted), the family's check, and, for a model with the
    reward-history curve, the check that the unit identifies it (counted in
    ``unit_counts`` as ``bins_lag_curve_not_identified``).

    Returns
    -------
    own : dict
        The rows fitted, by session.
    design_own : dict
        The rows the design is built on, by session (``own`` without
        design rows).
    prepared : dict
        The unit step's record (``covariate_scale``, ``neutral_filled`` of
        the rows fitted).

    Raises
    ------
    UnitNotFitted
        If the unit step or the family's check refuses the unit, or the
        unit's rows do not identify the reward-history curve
        (``lag_curve_not_identified``).
    """
    if design_own is not None:
        # the constants from the design rows, applied to the rows fitted
        design_own, prepared = unit_rows(design_own, spec, settings)
        own, filled = unit_rows(
            own, spec, settings, covariate_scale=prepared["covariate_scale"]
        )
        prepared = {**prepared, "neutral_filled": filled["neutral_filled"]}
    else:
        own, prepared = unit_rows(own, spec, settings)
        design_own = own
    if family.check_unit is not None:
        family.check_unit(own)
    if REWARD_HISTORY_KEY in spec.terms:
        identified = _lag_curve_identified(list(own.values()))
        rows = pd.concat(list(own.values()), ignore_index=True)
        unit_counts |= _counted(
            rows.iloc[: 0 if identified else len(rows)],
            "lag_curve_not_identified",
            family.event_count,
        )
        if not identified:
            raise UnitNotFitted(
                "lag_curve_not_identified: every past outcome is the same in each "
                "session of the unit"
            )
    return dict(own), dict(design_own), prepared


def _unit_penalties(
    curves: Sequence[str],
    settings: VisitRateSettings,
    animal: FitRecord | None,
) -> tuple[dict, dict, dict | None]:
    """A unit's held and start penalties.

    A curve of ``settings.held_log_penalties`` is held at its value. With
    ``animal`` (a unit whose rule is :data:`HELD_RULE`), every other curve
    is held at the value the animal's fit chose (:func:`held_from_animal`);
    else REML chooses it, from its start in ``settings.start_log_penalties``
    if given there.

    Returns
    -------
    held : dict of str to float
    start : dict of str to float
    from_animal : dict or None
        :func:`held_from_animal`'s record, None without ``animal``.
    """
    held = {c: v for c, v in (settings.held_log_penalties or {}).items() if c in curves}
    from_animal = None
    if animal is not None:
        from_animal_held, from_animal = held_from_animal(
            animal, [c for c in curves if c not in held]
        )
        held |= from_animal_held
    start = {
        c: v
        for c, v in (settings.start_log_penalties or {}).items()
        if c in curves and c not in held
    }
    return held, start, from_animal


def _held_entry(curve: str, value: float, from_animal: dict | None) -> dict:
    """The ``log_penalty`` entry of a held curve: held from the animal's fit
    (with the animal entry's ``at_boundary`` and ``search``), or held by the
    settings."""
    if from_animal is not None and curve in from_animal["held"]:
        animal = from_animal["log_penalty"][curve]
        return {
            "set": HELD_RULE,
            "log_penalty": value,
            "at_boundary": animal.get("at_boundary"),
            "search": animal.get("search"),
        }
    return {"set": "held_log_penalties", "log_penalty": value}


def fit_visit_rate(
    cohort: Mapping[SessionKey, CohortRows],
    *,
    model: str | SeriesModel,
    kind: str,
    settings: VisitRateSettings,
    table_sha256: Mapping[str, str] | None = None,
    animal_fit: VisitRateFit | None = None,
    family: SeriesFamily = RATE_FAMILY,
) -> VisitRateFit:
    """Fit one model of one kind in every unit of the sessions given.

    Each session's rows are the model's (:func:`model_rows`). For each unit
    of ``settings.fit_by`` the design is built on the unit's own rows
    (:func:`build_visit_rate_design`; a unit with no row of ``rew`` 1 leaves
    out the reward-effect curve), or, where the cohort gives
    ``CohortRows.design_rows``, on the unit's design rows: their unit step's
    constants (``covariate_scale``) are applied to the rows fitted, and the
    design's centering, constraints and scales are theirs. Either way it is
    fitted by ``sessions.fit_sessions`` on the rows,
    each session with its own intercept. The curves' penalties follow
    :data:`PENALTY_RULES`: at the animal, chosen by REML on the animal's rows;
    at a day or a session, held at the values the fit of the unit's animal
    chose (``animal_fit``, or fitted here first on the same sessions), by the
    rule of :func:`held_from_animal`. A curve of ``held_log_penalties`` is held at
    every unit. A unit that cannot identify the reward-history curve of a
    model with it (:func:`_lag_curve_identified`) is not fitted, with the
    reason ``lag_curve_not_identified``.

    Parameters
    ----------
    cohort : mapping of (animal, session_date, epoch) to CohortRows
        Each session's rows of the kind (:func:`cohort_rows`).
    model : str or SeriesModel
        A model of ``family.models`` by name, or a model given whole (a
        model given whole may not take the name of another model of that
        table).
    kind : {"SWR", "No SWR"}
    settings : VisitRateSettings
    table_sha256 : mapping of str to str, optional
        The tables the rows were read from -> their hashes; recorded.
    animal_fit : VisitRateFit, optional
        At ``fit_by`` day or session: the animal fit of the same model, kind
        and settings (but ``fit_by``) to hold the penalties from; None fits
        it first. Not read at the animal.
    family : SeriesFamily
        What is fitted: the rate of ``kind`` (:data:`RATE_FAMILY`), or the
        kind given an event (``event_kind_model.fit_event_kind``). A unit
        that ``family.check_unit`` refuses gets a record with the reason in
        ``no_fit``.

    Returns
    -------
    VisitRateFit

    Raises
    ------
    NotBuiltError
        If the model has a term not built yet.
    ValueError
        If a session's rows are of another kind; a unit has no rows of the
        model; ``animal_fit`` is of another model, kind or setting, or lacks
        an animal of the sessions.
    """
    spec = _model(model, family.models)
    model_terms(spec, settings)
    if kind not in family.kinds:
        raise ValueError(f"kind must be one of {list(family.kinds)}: {kind!r}")
    rule = PENALTY_RULES[settings.fit_by]
    if rule == HELD_RULE:
        animal_fit = _animal_fit(
            cohort, spec, kind, settings, table_sha256, animal_fit, family
        )
        animals = {r.animal: r for r in animal_fit.records}
    else:
        animal_fit = None
    sessions, design_sessions, counts, units = _session_rows(
        cohort, spec, kind, settings, family
    )
    designs, records = {}, []
    for unit, keys in units.items():
        own = {key: sessions[key] for key in keys}
        unit_counts = _summed([counts[key] for key in keys])
        if not any(len(part) for part in own.values()):
            raise ValueError(
                f"unit {'/'.join(unit)}: no rows of model {spec.name} (every bin of "
                "its sessions lacks a column the model reads, or none is given)"
            )
        try:
            own, design_own, prepared = _prepared_unit(
                own,
                {key: design_sessions[key] for key in keys}
                if design_sessions
                else None,
                spec,
                settings,
                family,
                unit_counts,
            )
        except UnitNotFitted as error:
            record = _not_fitted(
                spec, kind, unit, own, unit_counts, settings, error, family
            )
            designs[record.unit_key] = None
            records.append(record)
            continue
        on = pd.concat(list(design_own.values()), ignore_index=True)
        keys_of_unit, left = _unit_keys(spec, on)
        curves = curve_terms(
            terms_of(
                keys_of_unit,
                replace(settings, held_log_penalties=None, start_log_penalties=None),
                offset=family.offset,
            )
        )
        animal = None
        if animal_fit is not None:
            if unit[0] not in animals:
                raise ValueError(f"animal_fit has no fit of the animal {unit[0]}")
            animal = animals[unit[0]]
        held, start, from_animal = _unit_penalties(curves, settings, animal)
        terms = terms_of(
            keys_of_unit,
            replace(settings, held_log_penalties=held, start_log_penalties=start),
            offset=family.offset,
        )
        design = build_design(terms, on, intercept=True, baseline=BASELINE)
        _require_weak_penalty(design)
        (record,) = fit_sessions(
            design,
            own,
            family.likelihood,
            model=spec.name,
            kind=kind,
            response=family.response,
            unit=UNIT,
            table_sha256=dict(table_sha256 or {}),
            fit_by=settings.fit_by,
            reml_terms=tuple(c for c in curves if c not in held),
        )
        designs[record.unit_key] = design
        records.append(
            replace(
                record,
                log_penalty=dict(record.log_penalty)
                | {c: _held_entry(c, v, from_animal) for c, v in held.items()},
                cohort_counts={
                    **record.cohort_counts,
                    **unit_counts,
                    "neutral_filled": prepared["neutral_filled"],
                    AXIS_COUNTS: family.axis_counts(
                        _fitted_rows(record, own), spec, settings
                    ),
                },
                model_settings=_model_settings(
                    spec,
                    settings,
                    left=left,
                    from_animal=from_animal,
                    start=start,
                    covariate_scale=prepared["covariate_scale"],
                ),
            )
        )
    return VisitRateFit(spec, kind, settings, designs, records, animal_fit, family)
