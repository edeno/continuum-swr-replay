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
0 and sums to zero over the unit's rows with ``rew`` 1, so ``rew``'s
coefficient is the mean reward effect over the unit's rewarded rows and the
curve is how the effect changes with time since arrival. The reward effect
at a time ``t`` since arrival is the coefficient plus the curve there
(:func:`reward_effect_rows`).

The outcome ``rew`` of a bin is THIS visit's outcome from the moment it is
known: 1 from the pump onset of a rewarded visit on, 0 before it and 0 on a
visit with no reward (:func:`outcome_columns`). The outcomes of earlier
visits are the reward history (``Q-history``: lag 1 is the visit before).

Every curve over time (the arrival curve, the reward-effect curve, the
leaving curve) is a cubic P-spline on the log axis ``log(t + c)``, ``c`` the
setting ``axis_constant_s`` (:data:`AXIS_CONSTANT_S`), with knots evenly
spaced on that axis over a range set in seconds (:data:`CLOCK_BASES`; a
clock beyond its range is clamped). The curves' grids and the counts along
their axes are in seconds. Each curve's penalty is chosen by REML in each
unit's fit (``sessions.fit_sessions``, ``reml_terms``); a penalty held from
another fit is a setting (``held_log_penalties``). Each simple coefficient
that is read (``rew``) carries the weak penalty (a Normal prior of mean 0 and
SD :data:`WEAK_PRIOR_SD`); the intercepts are not penalized.

Each unit's design is built on that unit's own rows (:func:`fit_visit_rate`),
so its curves are centered on its own rows and its fit does not depend on the
other units in the run.

The cohort step (:func:`cohort_rows`): ``visit_timebins`` of a session and
kind -> ``select_visit_context`` (the only filter of the bins) -> the outcome
columns. At the fit, a model's rows are the bins with every column it reads
(:func:`model_rows`), counted. No bin is dropped for its time since arrival.
The two clocks that count down reference the future
(``covariate_timing.FUTURE_REFERENCING``): this model describes; it does not
predict.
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
    Term,
    build_design,
    log_penalty_from_prior_sd,
)
from continuum_swr_replay.tables.session_keys import FitBy, fit_by_columns, unit_key

from ..fit_by import BEHAVIOR_FIT_BY
from ..visit_design import EVENT_KINDS, visit_timebins

__all__ = [
    "ARRIVAL",
    "ARRIVAL_TERM",
    "AXIS_CONSTANT_S",
    "AXIS_CONSTANT_SENSITIVITY_S",
    "AXIS_COUNTS",
    "BASE",
    "BASELINE",
    "CLOCK_BASES",
    "CLOCK_GRID_STEP_S",
    "DRIFT_BASIS",
    "DRIFT_TERM",
    "EXPOSURE",
    "LAGS",
    "LAG_TERM",
    "LEAVING",
    "LEAVING_TERM",
    "LOG_ARRIVAL",
    "LOG_LEAVING",
    "MODELS",
    "PAST_OUTCOME_COLUMNS",
    "PENALTY_RULE",
    "RESPONSE",
    "REWARD",
    "REWARD_EFFECT_TERM",
    "TERMS",
    "TRIAL",
    "UNIT",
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
#: The outcomes of the ten visits before this one, lag 1 the visit before
#: (1 rewarded, 0 not; NaN where the session has fewer).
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

#: The penalty rule of every curve: chosen by REML in each unit's fit.
PENALTY_RULE = "reml"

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
    fit_by: FitBy = BEHAVIOR_FIT_BY[0]
    held_log_penalties: Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        if not (np.isfinite(self.weak_prior_sd) and self.weak_prior_sd > 0):
            raise ValueError(f"weak_prior_sd must be positive: {self.weak_prior_sd}")
        if not (np.isfinite(self.axis_constant_s) and self.axis_constant_s > 0):
            raise ValueError(
                f"axis_constant_s must be positive: {self.axis_constant_s}"
            )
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


_HISTORY_MISSING = _not_built(
    "the lags from the past events of the bin's stop "
    "(visit_design.past_events_in_stop) are not joined to the bins, and the "
    "history term (a curve over lag for each kind of past event) is not defined"
)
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
            "history of events of the same kind in the stop",
            missing=_HISTORY_MISSING,
        ),
        TermDefinition(
            "s(lag, by = H_other)",
            "history of events of the other kind in the stop",
            missing=_HISTORY_MISSING,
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
    level, a lag functional); None for the others."""
    out: list[str | None] = []
    for t in terms:
        if isinstance(t, LinearFunctional):
            out.append(f"lf({t.lag_columns[0]}..{t.lag_columns[-1]})")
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
    """The design names of the curves among ``terms`` (smooths and lag
    functionals), in order."""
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


def _with_penalty(term: Smooth | LinearFunctional, log_penalty: float) -> Term:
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
    """Rows at which every column the design reads is 0, the exposure 1."""
    frame = pd.DataFrame(0.0, index=np.arange(n), columns=list(design.columns))
    frame[EXPOSURE] = 1.0
    return frame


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


# --- The data counts along each curve's axis --------------------------------------

#: The key of a record's ``cohort_counts`` that holds :func:`axis_counts`.
AXIS_COUNTS = "axis_counts"

#: The step of each clock's grid (s): the points at which a clock curve, the
#: reward effect and the counts along a clock are given.
CLOCK_GRID_STEP_S = 0.1

#: The step of the drift's grid (visits).
DRIFT_GRID_STEP = 10

#: The tolerance of a time on a grid (s): a clock value within it below a
#: grid point is at that point (0.7 - 0.4 is at 0.3).
_TIME_TOL_S = 1e-9

#: The names of the two values of ``rew`` in the counts: ``not_rewarded`` is
#: before the pump onset of a rewarded visit or on a visit with no reward.
_OUTCOME_NAMES: dict[int, str] = {0: "not_rewarded", 1: "rewarded"}


def clock_grid(clock: str) -> np.ndarray:
    """A clock's grid (s): :data:`CLOCK_GRID_STEP_S` steps over its range
    (:data:`CLOCK_BASES`), shape ``(n_points,)``."""
    lo, hi, _ = CLOCK_BASES[clock]
    return np.round(np.arange(lo, hi + _TIME_TOL_S, CLOCK_GRID_STEP_S), 10)


def drift_grid() -> np.ndarray:
    """The drift's grid (visits): :data:`DRIFT_GRID_STEP` steps over its
    range (:data:`DRIFT_BASIS`)."""
    lo, hi, _ = DRIFT_BASIS
    return np.arange(lo, hi + 1e-9, DRIFT_GRID_STEP)


def _counts_on(
    sessions: Sequence[pd.DataFrame],
    cell: Callable[[pd.DataFrame], np.ndarray],
    outcome: Callable[[pd.DataFrame], np.ndarray],
    n_cells: int,
) -> dict[str, dict[str, list]]:
    """The visits and at-risk seconds of each cell and outcome, summed over
    the sessions (a visit counted in each session apart)."""
    visits = {name: np.zeros(n_cells, dtype=int) for name in _OUTCOME_NAMES.values()}
    seconds = {name: np.zeros(n_cells) for name in _OUTCOME_NAMES.values()}
    for rows in sessions:
        if rows.empty:
            continue
        levels = outcome(rows)
        if not np.isin(levels, (0.0, 1.0)).all():
            bad = sorted(set(levels[~np.isin(levels, (0.0, 1.0))].tolist()), key=str)
            raise ValueError(f"an outcome of the counts must be 0 or 1, not {bad}")
        frame = pd.DataFrame(
            {
                "cell": cell(rows),
                "outcome": levels,
                "visit": rows[UNIT].to_numpy(),
                "exposure": rows[EXPOSURE].to_numpy(dtype=float),
            }
        )
        grouped = frame.groupby(["outcome", "cell"])
        n_visits = grouped["visit"].nunique()
        at_risk = grouped["exposure"].sum()
        for (level, j), n in n_visits.items():
            name = _OUTCOME_NAMES[int(level)]
            visits[name][int(j)] += int(n)
            seconds[name][int(j)] += float(at_risk[(level, j)])
    return {
        "visits": {k: v.tolist() for k, v in visits.items()},
        "at_risk_s": {k: v.tolist() for k, v in seconds.items()},
    }


def _grid_cell(column: str, grid: np.ndarray) -> Callable[[pd.DataFrame], np.ndarray]:
    def cell(rows: pd.DataFrame) -> np.ndarray:
        x = rows[column].to_numpy(dtype=float)
        index = np.searchsorted(grid, x + _TIME_TOL_S, side="right") - 1
        if np.any(index < 0):
            raise ValueError(f"a value of {column} below its grid's first point")
        return index

    return cell


def _column_of(column: str) -> Callable[[pd.DataFrame], np.ndarray]:
    def values(rows: pd.DataFrame) -> np.ndarray:
        return rows[column].to_numpy(dtype=float)

    return values


def _one_cell(rows: pd.DataFrame) -> np.ndarray:
    return np.zeros(len(rows), dtype=int)


#: The axes of the counts: a term key -> the column and the grid it is
#: counted on.
_AXES: dict[str, tuple[str, Callable[[], np.ndarray]]] = {
    "s(t_arr)": (ARRIVAL, lambda: clock_grid(ARRIVAL)),
    "s(t_leave)": (LEAVING, lambda: clock_grid(LEAVING)),
    "s(trial)": (TRIAL, drift_grid),
}


def axis_counts(sessions: Sequence[pd.DataFrame], model: str) -> dict[str, dict]:
    """The data counts along each curve's axis in one unit of the fit: where
    the data are. No response is read and nothing is judged.

    For each clock the model has a curve over, on its grid in seconds
    (:func:`clock_grid`; the reward-effect curve is on the arrival clock), the
    point ``x_j`` holds the rows whose clock lies in ``[x_j, x_(j+1))``, and
    the last point the rows at or beyond it (where the clock is clamped); for
    the drift, the same on the visit index (:func:`drift_grid`). For each
    point and each value of ``rew`` (``not_rewarded``, ``rewarded``), the
    visits with such a row (each session's visits apart) and their at-risk
    seconds. For the reward-history curve, at each lag ``l`` of :data:`LAGS`,
    the visits and at-risk seconds of the rows whose outcome at lag ``l`` was
    not rewarded, or rewarded.

    Parameters
    ----------
    sessions : sequence of pd.DataFrame
        The rows of each session in the unit's fit.
    model : str
        A model of :data:`MODELS`.

    Returns
    -------
    dict
        Axis (a clock column, :data:`TRIAL`, or :data:`LAG_TERM`) ->
        ``{"grid": [...], "visits": {"not_rewarded": [...], "rewarded":
        [...]}, "at_risk_s": {...}}``, one entry per grid point, JSON-ready.
    """
    terms = set(_model(model).terms)
    if "s(t_arr, by = rew)" in terms:
        terms.add("s(t_arr)")
    out = {}
    for key, (column, grid_of) in _AXES.items():
        if key not in terms:
            continue
        grid = grid_of()
        out[column] = {
            "grid": grid.tolist(),
            **_counts_on(
                sessions, _grid_cell(column, grid), _column_of(REWARD), grid.size
            ),
        }
    if "s(log(lag), by = R_past)" in terms:
        lags = {"grid": list(LAGS), "visits": {}, "at_risk_s": {}}
        for name in _OUTCOME_NAMES.values():
            lags["visits"][name], lags["at_risk_s"][name] = [], []
        for column in PAST_OUTCOME_COLUMNS:
            counted = _counts_on(sessions, _one_cell, _column_of(column), 1)
            for measure in ("visits", "at_risk_s"):
                for name, values in counted[measure].items():
                    lags[measure][name].append(values[0])
        out[LAG_TERM] = lags
    return out


# --- The cohort step ----------------------------------------------------------


def outcome_columns(bins: pd.DataFrame, port_experiences: pd.DataFrame) -> pd.DataFrame:
    """Each in-visit bin's outcome columns: :data:`REWARD`,
    :data:`PAST_OUTCOME_COLUMNS` and :data:`TRIAL`.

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
    (each earlier outcome is known before the visit starts); NaN where the
    session has fewer. The trial is the visit's ``experience_id``.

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
    for j, column in enumerate(PAST_OUTCOME_COLUMNS, start=1):
        before = visit - j
        values = np.full(visit.size, np.nan)
        values[before >= 0] = rewarded[before[before >= 0]]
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
        The selected bins with :func:`outcome_columns`.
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
        [selected, outcome_columns(selected, port_experiences)], axis=1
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
        The rows kept, with :data:`LOG_ARRIVAL` and :data:`LOG_LEAVING`.
    counts : dict
        ``bins_missing`` (each column's missing values), and the bins and
        their event starts ``missing_any`` (dropped) and ``model`` (kept).
    """
    read = list(model_reads(model))
    missing = rows[read].isna()
    any_missing = missing.any(axis=1).to_numpy()
    counts: dict = {"bins_missing": {c: int(missing[c].sum()) for c in read}}
    counts |= _counted(rows.loc[any_missing], "missing_any")
    kept = rows.loc[~any_missing].reset_index(drop=True)
    for clock, column in _LOG_COLUMN.items():
        kept[column] = settings.axis(kept[clock].to_numpy(dtype=float))
    counts |= _counted(kept, "model")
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
        penalty rule, the held penalties, the weak prior SD and the rows the
        design is centered on (``"unit"``, or ``"run"`` for a unit that
        cannot center a curve it has).
    """

    model: str
    kind: str
    settings: VisitRateSettings
    designs: dict[tuple, Design]
    records: list[FitRecord]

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


def _centering_rows(
    model: str, unit_rows: pd.DataFrame, every_row: Callable[[], pd.DataFrame]
) -> tuple[pd.DataFrame, str]:
    """The rows a unit's design is built on, and their name: the unit's own
    (``"unit"``); the run's rows (``every_row()``, ``"run"``) only for a unit
    whose rows cannot center a curve it has (no rows, or no row with ``rew``
    1 for the reward-effect curve). Such a unit cannot fit that curve (the
    support rule makes it inactive), so the centering reaches no value it
    has."""
    needs_reward = "s(t_arr, by = rew)" in _model(model).terms
    if len(unit_rows) and not (needs_reward and not (unit_rows[REWARD] == 1).any()):
        return unit_rows, "unit"
    return every_row(), "run"


def fit_visit_rate(
    cohort: Mapping[SessionKey, CohortRows],
    *,
    model: str,
    kind: str,
    settings: VisitRateSettings,
    table_sha256: Mapping[str, str] | None = None,
) -> VisitRateFit:
    """Fit one model of one kind in every unit of the sessions given.

    Each session's rows are the model's (:func:`model_rows`). For each unit
    of ``settings.fit_by`` the design is built on the unit's own rows
    (:func:`build_visit_rate_design`) and fitted by ``sessions.fit_sessions``,
    each session with its own intercept, every curve's penalty chosen by
    REML on the unit's rows (a curve of ``held_log_penalties`` held). A
    model with the reward-history curve leaves out the rows of a unit that
    cannot identify the curve (:func:`_lag_curve_identified`), counted as
    ``bins_lag_curve_not_identified``.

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

    Returns
    -------
    VisitRateFit

    Raises
    ------
    NotBuiltError
        If the model has a term not built yet.
    ValueError
        If a session's rows are of another kind.
    """
    spec = _model(model)
    terms = model_terms(model, settings)
    held = dict(settings.held_log_penalties or {})
    reml_terms = tuple(t for t in curve_terms(terms) if t not in held)
    sessions, counts, units = {}, {}, {}
    for key, rows in cohort.items():
        if rows.kind != _kind(kind):
            raise ValueError(
                f"session {'/'.join(key)}: rows of {rows.kind}, not {kind}"
            )
        sessions[key], own_counts = model_rows(rows.rows, model, settings)
        counts[key] = rows.counts | own_counts
        units.setdefault(unit_key(key, settings.fit_by), []).append(key)

    def every_row() -> pd.DataFrame:
        return pd.concat(list(sessions.values()), ignore_index=True)

    designs, records = {}, []
    for keys in units.values():
        own = {key: sessions[key] for key in keys}
        unit_counts = _summed([counts[key] for key in keys])
        if "s(log(lag), by = R_past)" in spec.terms:
            identified = _lag_curve_identified(list(own.values()))
            dropped = pd.concat(list(own.values()), ignore_index=True)
            unit_counts |= _counted(
                dropped.iloc[: 0 if identified else len(dropped)],
                "lag_curve_not_identified",
            )
            if not identified:
                own = {key: rows.iloc[:0] for key, rows in own.items()}
        centering, centered_on = _centering_rows(
            model, pd.concat(list(own.values()), ignore_index=True), every_row
        )
        design = build_visit_rate_design(model, centering, settings)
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
            reml_terms=reml_terms,
        )
        designs[record.unit_key] = design
        records.append(
            replace(
                record,
                cohort_counts={
                    **record.cohort_counts,
                    **unit_counts,
                    AXIS_COUNTS: axis_counts(_fitted_rows(record, own), model),
                },
                model_settings={
                    "model": model,
                    "layer": spec.layer,
                    "parent": spec.parent,
                    "terms": list(spec.terms),
                    "axis": "log(t + c)",
                    "axis_constant_s": settings.axis_constant_s,
                    "penalty_rule": PENALTY_RULE,
                    "held_log_penalties": held,
                    "weak_prior_sd": settings.weak_prior_sd,
                    "centered_on": centered_on,
                },
            )
        )
    return VisitRateFit(model, kind, settings, designs, records)
