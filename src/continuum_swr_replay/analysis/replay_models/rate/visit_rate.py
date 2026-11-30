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
columns. At the fit, a model's rows are the bins with every column it reads
(:func:`model_rows`), counted; every model of the series reads every
in-visit bin. No bin is dropped for its time since arrival.
The two clocks that count down reference the future
(``covariate_timing.FUTURE_REFERENCING``): this model describes; it does not
predict.

The event history (B5 and B6, :mod:`.event_history`): a bin's past events
are the analyzed events of its visit that ended at or before its left edge,
within 5 s; B5 adds a curve over ``log(lag + c)`` (``c`` the setting
``history_axis_constant_s``) from each past event of the same kind's end,
summed over those events, and B6 the same for the other kind. The cohort
step joins each bin's lags (:func:`.event_history.history_columns`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, NamedTuple

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.behavior.covariates.history._common import (
    _prepare_port_experiences,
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
from continuum_swr_replay.analysis.regression.constants import REML_GRID_CENTER
from continuum_swr_replay.analysis.regression.likelihoods import Poisson
from continuum_swr_replay.analysis.regression.newton import CONVERGED
from continuum_swr_replay.analysis.regression.record import FitRecord
from continuum_swr_replay.analysis.regression.sessions import SessionKey, fit_sessions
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
)
from continuum_swr_replay.tables.session_keys import FitBy, fit_by_columns, unit_key

from ..fit_by import BEHAVIOR_FIT_BY
from ..visit_design import EVENT_KINDS, visit_timebins
from . import event_history as eh

__all__ = [
    "ARRIVAL",
    "ARRIVAL_TERM",
    "AXIS_CONSTANT_S",
    "AXIS_CONSTANT_SENSITIVITY_S",
    "AXIS_COUNTS",
    "BASE",
    "BASELINE",
    "CLOCK_BASES",
    "DRIFT_BASIS",
    "DRIFT_TERM",
    "EXPOSURE",
    "HISTORY_OTHER_TERM",
    "HISTORY_SELF_TERM",
    "LAGS",
    "LAG_TERM",
    "LEAVING",
    "LEAVING_TERM",
    "LOG_ARRIVAL",
    "LOG_LEAVING",
    "MODELS",
    "PAST_OUTCOME_COLUMNS",
    "PENALTY_RULES",
    "RESPONSE",
    "REWARD",
    "REWARD_EFFECT_TERM",
    "TERMS",
    "TRIAL",
    "UNIT",
    "VISIT_REWARDED",
    "STATES",
    "PAST_STATES",
    "CLOCK_GRID_POINTS",
    "clock_cells",
    "WEAK_PRIOR_SD",
    "WEAK_PRIOR_SD_SENSITIVITY",
    "CohortRows",
    "NotBuiltError",
    "SeriesModel",
    "TermDefinition",
    "VisitRateFit",
    "VisitRateSettings",
    "axis_counts",
    "build_visit_rate_design",
    "clock_grid",
    "cohort_rows",
    "curve_rows",
    "curve_terms",
    "drift_grid",
    "fit_visit_rate",
    "history_curve_rows",
    "lag_curve_rows",
    "model_reads",
    "model_rows",
    "model_terms",
    "outcome_columns",
    "reward_effect_rows",
    "terms_of",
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
#: one): the axis of the drift over the session.
TRIAL = "visit_index"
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
#: functions (beyond the range the curve is flat).
DRIFT_BASIS: tuple[float, float, int] = (0.0, 400.0, 23)

#: The log penalty a curve starts its fit at, before REML chooses its own.
_START_LOG_PENALTY = REML_GRID_CENTER

#: DECIDED (lead, 2026-11-23, twenty-fifth round; kept 2026-11-29): the weak
#: penalty on ``rew`` and on every simple coefficient that is read, a Normal
#: prior of mean 0 and this SD (the author's value under the lead's "pick a
#: penalty that's reasonable"). An SD of 2 says that a rate ratio within a
#: factor of about 50 either way is plausible (``exp(1.96 * 2)``). The log
#: penalty is ``log(1 / SD^2)`` (``terms.log_penalty_from_prior_sd``).
WEAK_PRIOR_SD = 2.0
#: The stiffer and looser prior SDs reported beside :data:`WEAK_PRIOR_SD`.
WEAK_PRIOR_SD_SENSITIVITY: tuple[float, float] = (1.0, 4.0)


def _smooth_name(column: str) -> str:
    return f"s({column})"


#: The curves' names in a design (``terms`` names them).
ARRIVAL_TERM = _smooth_name(LOG_ARRIVAL)
REWARD_EFFECT_TERM = f"{ARRIVAL_TERM}:{REWARD}=1"
LEAVING_TERM = _smooth_name(LOG_LEAVING)
LAG_TERM = f"lf({PAST_OUTCOME_COLUMNS[0]}..{PAST_OUTCOME_COLUMNS[-1]})"
DRIFT_TERM = _smooth_name(TRIAL)
#: The history curves' names (``terms.SmoothSum``): of the same kind, of the
#: other kind.
HISTORY_SELF_TERM = f"lf({eh.LOG_SAME_KIND})"
HISTORY_OTHER_TERM = f"lf({eh.LOG_OTHER_KIND})"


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
        curve's penalty is chosen in each unit.
    """

    weak_prior_sd: float = WEAK_PRIOR_SD
    axis_constant_s: float = AXIS_CONSTANT_S
    history_axis_constant_s: float = eh.HISTORY_AXIS_CONSTANT_S
    fit_by: FitBy = BEHAVIOR_FIT_BY[0]
    held_log_penalties: Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        if not (np.isfinite(self.weak_prior_sd) and self.weak_prior_sd > 0):
            raise ValueError(f"weak_prior_sd must be positive: {self.weak_prior_sd}")
        for name in ("axis_constant_s", "history_axis_constant_s"):
            value = getattr(self, name)
            if not (np.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be positive: {value}")
        fit_by_columns(self.fit_by)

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
    """

    key: str
    description: str
    reads: tuple[str, ...] = ()
    build: Callable[[VisitRateSettings], list[Term]] | None = None
    missing: str = ""

    def __post_init__(self) -> None:
        if (self.build is None) == (not self.missing):
            raise ValueError(
                f"term {self.key!r}: a build or what is missing, one of the two"
            )


class NotBuiltError(ValueError):
    """A model has a term whose covariate or design is not built yet."""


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


_VALUE_MISSING = _not_built(
    "the value of the visited well (reward_belief_mean_chosen_arm_preoutcome) is "
    "not joined to the bins; its timing check (covariate_timing) and the "
    "collinearity gate are not run"
)

#: Every term of the series, by its key.
TERMS: dict[str, TermDefinition] = {
    t.key: t
    for t in (
        TermDefinition(
            "session",
            "one baseline for each session (the intercept, copied per session)",
            build=lambda settings: [],
        ),
        TermDefinition(
            "s(t_arr)",
            "a curve over time since the first poke-in, shared by both outcomes",
            reads=(ARRIVAL,),
            build=lambda settings: [_clock_smooth(ARRIVAL, settings)],
        ),
        TermDefinition(
            "rew",
            "this visit's outcome from the pump onset on (one coefficient, the "
            "weak penalty)",
            reads=(REWARD,),
            build=lambda settings: [Slope(REWARD, settings.weak_log_penalty)],
        ),
        TermDefinition(
            "s(t_arr, by = rew)",
            "the reward-effect curve: how the reward effect changes with time "
            "since arrival (zero where rew is 0, summing to zero over the rows "
            "where rew is 1)",
            reads=(ARRIVAL, REWARD),
            build=lambda settings: [
                _clock_smooth(ARRIVAL, settings, by=_REW, levels=(1,))
            ],
        ),
        TermDefinition(
            "s(t_leave)",
            "a curve over time until the final poke-out",
            reads=(LEAVING,),
            build=lambda settings: [_clock_smooth(LEAVING, settings)],
        ),
        TermDefinition(
            "s(lag, by = H_self)",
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
            "s(lag, by = H_other)",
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
            "s(log(lag), by = R_past)",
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
            "value", "the value of the visited well", missing=_VALUE_MISSING
        ),
        TermDefinition(
            "rew:value",
            "the outcome times the value of the visited well",
            missing=_VALUE_MISSING,
        ),
        TermDefinition(
            "s(trial)",
            "a drift over the session: a curve over the visit's place among the "
            "session's port experiences",
            reads=(TRIAL,),
            build=lambda settings: [
                Smooth(TRIAL, *DRIFT_BASIS[:2], DRIFT_BASIS[2], _START_LOG_PENALTY)
            ],
        ),
        TermDefinition(
            "uncert",
            "the uncertainty of the belief about the visited well",
            missing=_not_built(
                "the uncertainty of the visited well "
                "(reward_belief_variance_chosen_arm_preoutcome) is not joined to "
                "the bins; its timing check and the collinearity gate are not run"
            ),
        ),
        TermDefinition(
            "s(since_rule_change)",
            "a curve over the trials since the reward rule changed",
            missing=_not_built(
                "trials_since_block_change is not joined to the bins; its timing "
                "check and the collinearity gate are not run; its range is not set"
            ),
        ),
        TermDefinition(
            "s(since_patch_switch)",
            "a curve over the trials since the animal entered the present patch",
            missing=_not_built(
                "the count of trials since the animal entered the present patch is "
                "not built (periswitch_index_trials covers a window around a "
                "switch only); its timing check and the collinearity gate are not "
                "run"
            ),
        ),
    )
}


# --- The table of models -------------------------------------------------------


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

    @property
    def added(self) -> tuple[str, ...]:
        """The terms it has that its parent has not."""
        if self.parent is None:
            return self.terms
        before = set(MODELS[self.parent].terms)
        return tuple(t for t in self.terms if t not in before)


_BASE_STEPS = (
    ("B0", "session", "How common is each kind?"),
    ("B1", "s(t_arr)", "Does the rate change over the visit?"),
    ("B2", "rew", "Is the rate different after a reward?"),
    (
        "B3",
        "s(t_arr, by = rew)",
        "Does the reward effect change with time since arrival?",
    ),
    (
        "B4",
        "s(t_leave)",
        "Does the rate change before leaving, beyond what the event rule gives?",
    ),
    ("B5", "s(lag, by = H_self)", "Do events of a kind come in clusters?"),
    ("B6", "s(lag, by = H_other)", "Does one kind follow the other?"),
)

#: The base model: the last step of the base.
BASE = "B6"

_QUESTIONS = (
    (
        "Q-history",
        ("s(log(lag), by = R_past)",),
        "Does reward history beyond this visit's outcome matter?",
        BASE,
    ),
    (
        "Q-value",
        ("value",),
        "Are events more or less frequent at a well the animal expects to pay?",
        BASE,
    ),
    (
        "Q-surprise",
        ("value", "rew:value"),
        "Does a reward change the rate more when it was not expected?",
        BASE,
    ),
    ("Q-drift", ("s(trial)",), "Does the rate change slowly over the session?", BASE),
    (
        "Q-uncertainty",
        ("uncert",),
        "Are events more frequent when the animal is unsure about this well?",
        BASE,
    ),
    (
        "Q-uncertainty-drift",
        ("s(trial)", "uncert"),
        "Are events more frequent when the animal is unsure about this well, "
        "with the drift over the session in the model?",
        "Q-drift",
    ),
    (
        "Q-rule-change",
        ("s(since_rule_change)",),
        "Does the rate change after the reward rule changes?",
        BASE,
    ),
    (
        "Q-patch-switch",
        ("s(since_patch_switch)",),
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


def _model(model: str) -> SeriesModel:
    if model not in MODELS:
        raise ValueError(f"model must be one of {list(MODELS)}: {model!r}")
    return MODELS[model]


def _names(terms: Sequence[Term]) -> list[str | None]:
    """Each term's design name for a curve (a smooth fitted for at most one
    level, a lag functional, a history curve); None for the others."""
    out: list[str | None] = []
    for t in terms:
        if isinstance(t, LinearFunctional):
            out.append(f"lf({t.lag_columns[0]}..{t.lag_columns[-1]})")
        elif isinstance(t, SmoothSum):
            out.append(f"lf({t.column})")
        elif isinstance(t, Smooth):
            name = _smooth_name(t.column)
            if t.by is not None:
                if len(t.levels) != 1:
                    raise ValueError(f"{name}: a curve of the series has one level")
                name = f"{name}:{t.by.column}={t.levels[0]}"
            out.append(name)
        else:
            out.append(None)
    return out


def curve_terms(terms: Sequence[Term]) -> tuple[str, ...]:
    """The design names of the curves among ``terms`` (smooths, lag
    functionals and history curves), in order."""
    return tuple(name for name in _names(terms) if name is not None)


def terms_of(keys: Sequence[str], settings: VisitRateSettings) -> list[Term]:
    """The regression terms of a list of term keys: the offset, then each
    term's, in order; a curve of ``settings.held_log_penalties`` at its held
    log penalty.

    Raises
    ------
    NotBuiltError
        If a term is not built yet, naming every such term and what it needs.
    ValueError
        If a key is not a term of :data:`TERMS`, or a held penalty names no
        curve of the terms.
    """
    unknown = [k for k in keys if k not in TERMS]
    if unknown:
        raise ValueError(f"terms not in the series: {unknown}")
    missing = [f"{k}: {TERMS[k].missing}" for k in keys if TERMS[k].build is None]
    if missing:
        raise NotBuiltError("; ".join(missing))
    out: list[Term] = [Offset(EXPOSURE)]
    for key in keys:
        out += TERMS[key].build(settings)
    held = dict(settings.held_log_penalties or {})
    names = _names(out)
    unknown_held = sorted(set(held) - {n for n in names if n is not None})
    if unknown_held:
        raise ValueError(
            f"held_log_penalties of curves not in the model: {unknown_held}"
        )
    return [
        _with_penalty(t, float(held[name])) if name in held else t
        for t, name in zip(out, names, strict=True)
    ]


def _with_penalty(
    term: Smooth | LinearFunctional | SmoothSum, log_penalty: float
) -> Term:
    """``term`` at another log penalty."""
    if isinstance(term, Smooth) and term.by is None:
        return replace(term, penalty=log_penalty, levels=None)
    return replace(term, penalty=log_penalty)


def model_terms(model: str, settings: VisitRateSettings) -> list[Term]:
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
        raise NotBuiltError(f"model {model} cannot be built: {error}") from None


def model_reads(model: str) -> tuple[str, ...]:
    """The cohort rows' columns a model reads: the exposure, the response and
    its terms' columns."""
    reads = [c for key in _model(model).terms for c in TERMS[key].reads]
    return tuple(dict.fromkeys([EXPOSURE, RESPONSE, *reads]))


def build_visit_rate_design(
    model: str, rows: pd.DataFrame, settings: VisitRateSettings
) -> Design:
    """A model's design on the rows given (one unit's model rows, for the
    fit; :func:`model_rows`): each curve sums to zero over these rows (the
    reward-effect curve over those with ``rew`` 1), and ``rew`` carries the
    weak penalty (checked by ``support.require_tested_penalized``).

    Raises
    ------
    NotBuiltError
        If the model has a term not built yet.
    """
    design = build_design(
        model_terms(model, settings), rows, intercept=True, baseline=BASELINE
    )
    if "rew" in _model(model).terms:
        require_tested_penalized(design, (REWARD,))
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
    time since arrival of ``grid_s`` (s): ``rew``'s coefficient plus the
    reward-effect curve there, the log rate ratio of a bin with ``rew`` 1
    against one with ``rew`` 0 at the same time since arrival (and the same
    other terms), shape ``(n_points, n_coef)``."""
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
    """The rows of the coefficient vector that give a history curve
    (:data:`HISTORY_SELF_TERM` or :data:`HISTORY_OTHER_TERM`) at each lag of
    ``grid_s`` (s from the past event's end): the log rate ratio of a bin
    with one past event of that kind at the lag against a bin with none
    within ``event_history.MAX_LAG_S``, shape ``(n_points, n_coef)``."""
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


# --- The data counts along each curve's axis --------------------------------------

#: The key of a record's ``cohort_counts`` that holds :func:`axis_counts`.
AXIS_COUNTS = "axis_counts"

#: The number of points of each clock's grid (:func:`clock_cells`): even on
#: the log axis, so dense in the first second.
CLOCK_GRID_POINTS: dict[str, int] = {ARRIVAL: 40, LEAVING: 30}

#: The step of the drift's grid (visits).
DRIFT_GRID_STEP = 10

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


def _state(rows: pd.DataFrame) -> np.ndarray:
    """Each row's place in :data:`STATES`."""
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


def _cell_of(column: str, edges: np.ndarray) -> Callable[[pd.DataFrame], np.ndarray]:
    def cell(rows: pd.DataFrame) -> np.ndarray:
        x = rows[column].to_numpy(dtype=float)
        if np.any(x < edges[0]) or not np.isfinite(x).all():
            raise ValueError(f"a value of {column} below its first cell or missing")
        index = np.searchsorted(edges, x, side="right") - 1
        return np.minimum(index, edges.size - 2)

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
    sessions: Sequence[pd.DataFrame], model: str, settings: VisitRateSettings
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
    the curve there is set by the penalty. For the reward history, at each lag
    of :data:`LAGS`, the same measures for each state of the past outcome
    (:data:`PAST_STATES`: an omission, a reward, or unknown).

    Parameters
    ----------
    sessions : sequence of pd.DataFrame
        The rows of each session in the unit's fit.
    model : str
        A model of :data:`MODELS`.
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
    if "s(t_arr, by = rew)" in terms:
        terms.add("s(t_arr)")
    out = {}
    for key, column in (("s(t_arr)", ARRIVAL), ("s(t_leave)", LEAVING)):
        if key in terms:
            points, edges = clock_cells(column, settings)
            out[column] = {
                "grid": points.tolist(),
                "edges": edges.tolist(),
                **_counts_on(
                    sessions, _cell_of(column, edges), _state, STATES, points.size
                ),
            }
    if "s(trial)" in terms:
        grid = drift_grid()
        edges = np.append(grid, np.inf)
        out[TRIAL] = {
            "grid": grid.tolist(),
            "edges": edges[:-1].tolist(),
            **_counts_on(sessions, _cell_of(TRIAL, edges), _state, STATES, grid.size),
        }
    if "s(log(lag), by = R_past)" in terms:
        names = [PAST_STATES[c] for c in sorted(PAST_STATES)]
        lags: dict = {"grid": list(LAGS)}
        for measure in ("visits", "bins", "at_risk_s"):
            lags[measure] = {name: [] for name in names}
        for column in PAST_OUTCOME_COLUMNS:
            counted = _counts_on(sessions, _one_cell, _past_state(column), names, 1)
            for measure in ("visits", "bins", "at_risk_s"):
                for name, values in counted[measure].items():
                    lags[measure][name].append(values[0])
        out[LAG_TERM] = lags
    for key, column, term in (
        ("s(lag, by = H_self)", eh.SAME_KIND_LAGS, HISTORY_SELF_TERM),
        ("s(lag, by = H_other)", eh.OTHER_KIND_LAGS, HISTORY_OTHER_TERM),
    ):
        if key in terms:
            out[term] = eh.history_counts(
                sessions, column, settings.history_axis_constant_s, unit=UNIT
            )
    return out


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
    experiences = _prepare_port_experiences(port_experiences)
    rewarded = experiences["is_reward"].to_numpy(dtype=bool)
    known = experiences["outcome_known_time"].to_numpy(dtype=float)
    visit = bins["well_visit_id"].to_numpy(dtype=float, na_value=np.nan)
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
    """

    kind: str
    rows: pd.DataFrame
    counts: dict


def _label_counts(table: pd.DataFrame) -> dict[str, dict]:
    counted = count_visit_context(table)
    return {
        str(label): {"n": int(row["n"]), "kept": bool(row["kept"])}
        for label, row in counted.iterrows()
    }


def _counted(rows: pd.DataFrame, name: str) -> dict[str, int]:
    """``bins_<name>`` and ``events_<name>``: the bins of ``rows`` and their
    event starts."""
    return {f"bins_{name}": len(rows), f"events_{name}": int(rows[RESPONSE].sum())}


def cohort_rows(
    stop_table: pd.DataFrame,
    events: pd.DataFrame,
    port_experiences: pd.DataFrame,
    *,
    kind: str,
    excluded_intervals: pd.DataFrame | None = None,
    bin_s: float = RATE_BIN_S,
) -> CohortRows:
    """One session's rows of one kind, by the cohort step (module docstring).

    Parameters
    ----------
    stop_table, events, port_experiences : pd.DataFrame
        One session's stops, its events and its port experiences, as
        ``visit_timebins`` takes them.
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
        ``events_selected`` (by ``select_visit_context``). A model's rows
        are counted at the fit (:func:`model_rows`).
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
    return CohortRows(kind, selected, counts)


def model_rows(
    rows: pd.DataFrame, model: str, settings: VisitRateSettings
) -> tuple[pd.DataFrame, dict]:
    """A model's rows of one session: the cohort rows with every column the
    model reads (:func:`model_reads`), with the clocks on the log axis.

    Parameters
    ----------
    rows : pd.DataFrame
        One session's cohort rows (``CohortRows.rows``).
    model : str
    settings : VisitRateSettings
        Its ``axis_constant_s`` sets the log axis.

    Returns
    -------
    rows : pd.DataFrame
        The rows kept, with :data:`LOG_ARRIVAL` and :data:`LOG_LEAVING` (and,
        for a model with a history curve, its lags on the log axis,
        ``event_history.LOG_COLUMNS``).
    counts : dict
        ``bins_missing`` (each column's missing values), the bins and their
        event starts ``missing_any`` (dropped) and ``model`` (kept), and the
        visits of the rows kept with a reward (``visits_rewarded``) and with
        none (``visits_omission``): what identifies the reward effect.
    """
    read = list(model_reads(model))
    missing = rows[read].isna()
    any_missing = missing.any(axis=1).to_numpy()
    counts: dict = {"bins_missing": {c: int(missing[c].sum()) for c in read}}
    counts |= _counted(rows.loc[any_missing], "missing_any")
    kept = rows.loc[~any_missing].reset_index(drop=True)
    for clock, column in _LOG_COLUMN.items():
        kept[column] = settings.axis(kept[clock].to_numpy(dtype=float))
    for lags, column in eh.LOG_COLUMNS.items():
        if lags in read:
            kept[column] = eh.on_axis(kept[lags], settings.history_axis_constant_s)
    counts |= _counted(kept, "model")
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


# --- The fit -------------------------------------------------------------------

#: How the curves' penalties are set at each unit of the fit (lead,
#: 2026-11-29, 14:47: "Animal stiffness"): an animal's fit chooses them by
#: REML; a day's (and a session's) fit holds those its animal's fit chose.
PENALTY_RULES: dict[str, str] = {
    "animal": "reml",
    "day": "held from the animal's fit",
    "session": "held from the animal's fit",
}


class VisitRateFit(NamedTuple):
    """One model's fit of one kind over a set of sessions.

    Attributes
    ----------
    model, kind : str
    settings : VisitRateSettings
    designs : dict of tuple to Design
        Each unit's design, by the unit's key (``FitRecord.unit_key``),
        built on the unit's own rows.
    records : list of FitRecord
        One per unit of the fit, in the order of each unit's first session
        given; ``cohort_counts`` holds the cohort step's counts too, summed
        over the unit's sessions, the model's counts and the counts along
        each curve's axis (:data:`AXIS_COUNTS`); ``model_settings`` names the
        model, its layer, parent and terms, the axis and its constant, the
        penalty rule (and, at a day or a session, the animal fit the
        penalties are held from), the held penalties, the weak prior SD and
        the terms the unit's design leaves out.
    animal_fit : VisitRateFit or None
        At ``fit_by`` day or session, the animal fit whose penalties the
        units hold; None at the animal.
    """

    model: str
    kind: str
    settings: VisitRateSettings
    designs: dict[tuple, Design]
    records: list[FitRecord]
    animal_fit: VisitRateFit | None = None

    def design_of(self, record: FitRecord) -> Design:
        """The design of a record's unit."""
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


def _unit_keys(model: str, rows: pd.DataFrame) -> tuple[tuple[str, ...], dict]:
    """The term keys of a unit's design and the terms it leaves out, with
    why: the reward-effect curve leaves a unit with no row of ``rew`` 1 (it
    cannot be centered on the unit's rows and has no data there)."""
    keys = _model(model).terms
    if "s(t_arr, by = rew)" in keys and not (rows[REWARD] == 1).any():
        return tuple(k for k in keys if k != "s(t_arr, by = rew)"), {
            "s(t_arr, by = rew)": "the unit has no row with rew 1"
        }
    return keys, {}


def _held_from(animal: FitRecord, curves: Sequence[str]) -> tuple[dict, dict]:
    """The log penalties a day holds from its animal's fit, and what is
    recorded of them. The rule: a curve whose penalty REML chose in the
    animal's converged fit is held at that value, at a bound or not (the
    bound is recorded); a curve without a chosen value there (the animal's
    fit not converged, the search not run, the curve inactive) is chosen by
    REML in the day's own fit, and the record says why."""
    held, own = {}, {}
    for curve in curves:
        entry = animal.log_penalty.get(curve, {})
        if (
            animal.status == CONVERGED
            and not animal.no_fit
            and entry.get("set") == "reml"
        ):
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


def fit_visit_rate(
    cohort: Mapping[SessionKey, CohortRows],
    *,
    model: str,
    kind: str,
    settings: VisitRateSettings,
    table_sha256: Mapping[str, str] | None = None,
    animal_fit: VisitRateFit | None = None,
) -> VisitRateFit:
    """Fit one model of one kind in every unit of the sessions given.

    Each session's rows are the model's (:func:`model_rows`). For each unit
    of ``settings.fit_by`` the design is built on the unit's own rows
    (:func:`build_visit_rate_design`; a unit with no row of ``rew`` 1 leaves
    out the reward-effect curve) and fitted by ``sessions.fit_sessions``,
    each session with its own intercept. The curves' penalties follow
    :data:`PENALTY_RULES`: at the animal, chosen by REML on the animal's rows;
    at a day or a session, held at the values the fit of the unit's animal
    chose (``animal_fit``, or fitted here first on the same sessions), by the
    rule of :func:`_held_from`. A curve of ``held_log_penalties`` is held at
    every unit. A model with the reward-history curve leaves out the rows of
    a unit that cannot identify the curve (:func:`_lag_curve_identified`),
    counted as ``bins_lag_curve_not_identified``.

    Parameters
    ----------
    cohort : mapping of (animal, session_date, epoch) to CohortRows
        Each session's rows of the kind (:func:`cohort_rows`).
    model : str
        A model of :data:`MODELS`.
    kind : {"SWR", "No SWR"}
    settings : VisitRateSettings
    table_sha256 : mapping of str to str, optional
        The tables the rows were read from -> their hashes; recorded.
    animal_fit : VisitRateFit, optional
        At ``fit_by`` day or session: the animal fit of the same model, kind
        and settings (but ``fit_by``) to hold the penalties from; None fits
        it first. Not read at the animal.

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
    spec = _model(model)
    model_terms(model, settings)
    held_all = dict(settings.held_log_penalties or {})
    if settings.fit_by != "animal":
        animal_settings = replace(settings, fit_by="animal")
        if animal_fit is None:
            animal_fit = fit_visit_rate(
                cohort,
                model=model,
                kind=kind,
                settings=animal_settings,
                table_sha256=table_sha256,
            )
        if (animal_fit.model, animal_fit.kind, animal_fit.settings) != (
            model,
            kind,
            animal_settings,
        ):
            raise ValueError(
                "animal_fit must be the animal fit of the same model, kind and settings"
            )
        animals = {r.animal: r for r in animal_fit.records}
    else:
        animal_fit = None
    sessions, counts, units = {}, {}, {}
    for key, rows in cohort.items():
        if rows.kind != _kind(kind):
            raise ValueError(
                f"session {'/'.join(key)}: rows of {rows.kind}, not {kind}"
            )
        sessions[key], own_counts = model_rows(rows.rows, model, settings)
        counts[key] = rows.counts | own_counts
        units.setdefault(unit_key(key, settings.fit_by), []).append(key)

    designs, records = {}, []
    for unit, keys in units.items():
        own = {key: sessions[key] for key in keys}
        unit_counts = _summed([counts[key] for key in keys])
        rows = pd.concat(list(own.values()), ignore_index=True)
        if rows.empty:
            raise ValueError(
                f"unit {'/'.join(unit)}: no rows of model {model} (every bin of its "
                "sessions lacks a column the model reads, or none is given)"
            )
        if "s(log(lag), by = R_past)" in spec.terms:
            identified = _lag_curve_identified(list(own.values()))
            unit_counts |= _counted(
                rows.iloc[: 0 if identified else len(rows)],
                "lag_curve_not_identified",
            )
            if not identified:
                own = {key: part.iloc[:0] for key, part in own.items()}
        keys_of_unit, left = _unit_keys(model, rows)
        terms = terms_of(keys_of_unit, replace(settings, held_log_penalties=None))
        curves = curve_terms(terms)
        held = {c: v for c, v in held_all.items() if c in curves}
        rule = PENALTY_RULES[settings.fit_by]
        from_animal = None
        if animal_fit is not None:
            if unit[0] not in animals:
                raise ValueError(f"animal_fit has no fit of the animal {unit[0]}")
            from_animal_held, from_animal = _held_from(
                animals[unit[0]], [c for c in curves if c not in held]
            )
            held |= from_animal_held
        terms = terms_of(keys_of_unit, replace(settings, held_log_penalties=held))
        design = build_design(terms, rows, intercept=True, baseline=BASELINE)
        if "rew" in keys_of_unit:
            require_tested_penalized(design, (REWARD,))
        (record,) = fit_sessions(
            design,
            own,
            Poisson(),
            model=model,
            kind=kind,
            response=RESPONSE,
            unit=UNIT,
            table_sha256=dict(table_sha256 or {}),
            fit_by=settings.fit_by,
            reml_terms=tuple(c for c in curves if c not in held),
        )
        log_penalty = dict(record.log_penalty)
        for curve, value in held.items():
            source = (
                "held from the animal's fit"
                if from_animal is not None and curve in from_animal["held"]
                else "held_log_penalties"
            )
            log_penalty[curve] = {"set": source, "log_penalty": value}
        designs[record.unit_key] = design
        records.append(
            replace(
                record,
                log_penalty=log_penalty,
                cohort_counts={
                    **record.cohort_counts,
                    **unit_counts,
                    AXIS_COUNTS: axis_counts(
                        _fitted_rows(record, own), model, settings
                    ),
                },
                model_settings={
                    "model": model,
                    "layer": spec.layer,
                    "parent": spec.parent,
                    "terms": list(spec.terms),
                    "terms_left_out": left,
                    "axis": "log(t + c)",
                    "axis_constant_s": settings.axis_constant_s,
                    "penalty_rule": rule,
                    "animal_fit": from_animal,
                    "held_log_penalties": held_all,
                    "weak_prior_sd": settings.weak_prior_sd,
                },
            )
        )
    return VisitRateFit(model, kind, settings, designs, records, animal_fit)
