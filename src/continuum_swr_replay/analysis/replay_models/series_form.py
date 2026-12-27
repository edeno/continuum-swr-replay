"""The form both behavior model series share: the rate series
(``rate.models``) and the content series (``content.models``).

What a series is made of, whatever its response: the visit's columns and
their log axes, the curves' bases and the grids they are read on, the
settings of a series (:class:`VisitRateSettings`), a term's definition
(:class:`TermDefinition`), a model of the table (:class:`BaseSeriesModel`),
each visit's outcome columns (:func:`outcome_columns`), and why a unit has no
value of a reading (:data:`NO_VALUE_REASONS`). The readings over units are in
``series_readings``. The families import these from here and do not import
each other.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.behavior.covariates.history import (
    prepare_port_experiences,
)
from continuum_swr_replay.analysis.behavior.design_constants import (
    REWARD_HISTORY_N_LAGS,
)
from continuum_swr_replay.analysis.constants import ARRIVAL_RANGE_S, VISIT_TIME_CAP_S
from continuum_swr_replay.analysis.event_definition import analysis_exclusions
from continuum_swr_replay.analysis.event_definition.well_visits import (
    check_visit_time_cap,
)
from continuum_swr_replay.analysis.regression.constants import (
    REML_GRID_CENTER,
    check_log_penalty,
)
from continuum_swr_replay.analysis.regression.record import FitRecord, PenaltySet
from continuum_swr_replay.analysis.regression.sessions import PENALTY_RULES
from continuum_swr_replay.analysis.regression.terms import (
    Category,
    LinearFunctional,
    Slope,
    Smooth,
    SmoothSum,
    Term,
    design_names,
    log_penalty_from_prior_sd,
    term_name,
    with_penalty,
)
from continuum_swr_replay.columns import require_columns
from continuum_swr_replay.tables.session_keys import (
    SESSION_COLUMNS,
    FitBy,
    fit_by_columns,
    unit_key,
)

from .fit_by import BEHAVIOR_FIT_BY
from .visit_covariates import (
    AFTER_PATCH_SWITCH,
    AFTER_RULE_CHANGE,
    BEFORE_PATCH_SWITCH,
    SINCE_PATCH_SWITCH,
    SINCE_RULE_CHANGE,
    UNTIL_PATCH_SWITCH,
)
from .visit_covariates import TRIAL as _VISIT_INDEX

__all__ = [
    "exclusion_reasons",
    "ARRIVAL",
    "arrival_n_basis",
    "AXIS_CONSTANT_S",
    "AXIS_CONSTANT_SENSITIVITY_S",
    "AXIS_COUNTS",
    "BaseSeriesModel",
    "category_cells",
    "cell_index",
    "curve_applies",
    "CLOCK_BASES",
    "clock_basis",
    "clock_cells",
    "clock_smooth",
    "count_smooth",
    "observed_cells",
    "even_cells",
    "EVIDENCE_SUFFIX",
    "joint_terms",
    "OBSERVED_CELLS",
    "clock_grid",
    "CLOCK_GRID_POINTS",
    "DRAWN_CLOCK_ENDS_S",
    "DRAWN_CLOCK_NAMES",
    "drawn_clock_end_s",
    "in_drawn_range",
    "FIRST_SECOND",
    "COEFFICIENT_LEFT_OUT",
    "coefficient_left_out",
    "COUNT_BASES",
    "COUNT_FLAG",
    "COUNT_GRID",
    "curve_terms",
    "DRIFT_BASIS",
    "drift_cells",
    "drift_grid",
    "drift_smooth",
    "DRIFT_GRID_STEP",
    "FIT_NOT_KEPT",
    "fit_not_kept",
    "grid_cells",
    "HISTORY_AXIS_CONSTANT_S",
    "RATE_BIN_S",
    "HISTORY_AXIS_CONSTANT_SENSITIVITY_S",
    "lag_functional",
    "LAG_N_BASIS",
    "LAGS",
    "LAYERS",
    "LEAVING",
    "LOG_ARRIVAL",
    "LOG_CLOCK",
    "LOG_COUNT",
    "PATCH_COUNTS",
    "LOG_LEAVING",
    "model_settings",
    "no_value",
    "no_value_reason",
    "NO_VALUE_REASONS",
    "NO_VISIT_SD",
    "N_QUANTILE_CELLS",
    "NOT_IN_MODEL",
    "optional_seconds",
    "outcome_columns",
    "PAST_OUTCOME_COLUMNS",
    "PAST_STATES",
    "pooled_units",
    "quantile_cells",
    "RECENCY_BASIS",
    "RECENCY_GRID",
    "recency_grid_cells",
    "recency_smooth",
    "RECENCY_TRIALS",
    "resolve_animal_fit",
    "RESIDUAL_BAND",
    "REWARD",
    "series_models",
    "SETTING_TYPES",
    "START_LOG_PENALTY",
    "STATES",
    "state_index",
    "term_curve_names",
    "TERM_LEFT_OUT",
    "term_left_out",
    "TermDefinition",
    "TRIAL",
    "UNCERTAINTY_SUFFIX",
    "UNIT",
    "unit_columns",
    "unit_keys",
    "VALUE_BASIS",
    "value_cells",
    "VALUE_GRID",
    "VALUE_NOT_FINITE",
    "VALUE_REFERENCE",
    "value_smooth",
    "VALUE_SMOOTH_SUFFIX",
    "variant",
    "VISIT_REWARDED",
    "VisitRateSettings",
    "WEAK_PRIOR_SD",
    "WEAK_PRIOR_SD_SENSITIVITY",
    "WELL",
    "with_given_penalties",
]

# --- The columns -------------------------------------------------------------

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


#: The visit's well (the port of its port experience, 0 to 5), the same in
#: every bin of the visit (:func:`outcome_columns`).
WELL = "visit_well"


#: The unit of the support rule: the well visit.
UNIT = "well_visit_id"


#: The columns of the clocks on the log axis (the families' unit steps add them).
LOG_ARRIVAL = "log_time_since_visit_start"
LOG_LEAVING = "log_time_until_visit_end"
#: Each clock's column on the log axis.
LOG_CLOCK = {ARRIVAL: LOG_ARRIVAL, LEAVING: LOG_LEAVING}


# --- The bases -------------------------------------------------------------

#: The constant ``c`` of the log axis ``log(t + c)`` of the curves over time
#: (s): the default, with the sensitivity pair beside it.
AXIS_CONSTANT_S = 0.1
AXIS_CONSTANT_SENSITIVITY_S: tuple[float, float] = (0.05, 0.25)

#: Each clock's range (s) and number of basis functions. The knots are evenly
#: spaced on the log axis between ``log(lo + c)`` and ``log(hi + c)``; beyond
#: ``hi`` a clock is clamped (the curve is flat there). The arrival clock's
#: range is the cap on the time since arrival (the lead's decision of
#: 2026-12-06: 60 s, ``analysis.constants.VISIT_TIME_CAP_S``); its 51 basis
#: functions keep the knots as far apart on the log axis (at ``c`` =
#: :data:`AXIS_CONSTANT_S`) as the 43 over 0 to 20 s before it (0.1333
#: against 0.1326; :func:`arrival_n_basis`). A run's settings may give the
#: arrival clock another range (``VisitRateSettings.arrival_range_s``, a
#: sensitivity check): :func:`clock_basis` is the basis of a run.
CLOCK_BASES: dict[str, tuple[float, float, int]] = {
    ARRIVAL: (0.0, ARRIVAL_RANGE_S, 51),
    LEAVING: (0.0, 3.0, 33),
}

#: The degree of the clocks' P-splines (``regression.pspline.PSplineBasis``):
#: a basis of ``n`` functions has ``n - 3`` intervals between its knots.
_DEGREE = 3


def arrival_n_basis(hi: float) -> int:
    """The number of basis functions of the arrival clock over ``[0, hi]``
    (s): the one whose knots are nearest, on the log axis at ``c`` =
    :data:`AXIS_CONSTANT_S`, to the spacing of :data:`CLOCK_BASES`' arrival
    basis (``log(60.1 / 0.1) / 48``). 51 at 60 s; 43 at 20 s, the basis of the
    series before the cap.

    Raises
    ------
    ValueError
        If ``hi`` is not positive and finite.
    """
    if not (np.isfinite(hi) and hi > 0):
        raise ValueError(f"the arrival range must be positive: {hi!r}")
    lo, hi0, n0 = CLOCK_BASES[ARRIVAL]
    c = AXIS_CONSTANT_S
    spacing = np.log((hi0 + c) / (lo + c)) / (n0 - _DEGREE)
    return int(round(np.log((hi + c) / (lo + c)) / spacing)) + _DEGREE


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

#: The curves over a count of trials or visits, by the count's column:
#: the count's range and the number of basis functions. The axis is
#: ``log(1 + n)`` with the knots even on it (the author's choice, as for log
#: time: most visits and any fast change are in the first few trials); beyond
#: ``hi`` the count is clamped (the curve is flat). The range is chosen from
#: the range of the real covariates (a design count; see the dated decision
#: record): few analyzed visits are beyond it.
COUNT_BASES: dict[str, tuple[float, float, int]] = {
    SINCE_RULE_CHANGE: (0.0, 100.0, 12),
    SINCE_PATCH_SWITCH: (0.0, 100.0, 12),
    UNTIL_PATCH_SWITCH: (0.0, 100.0, 12),
}
#: Each count's column on the axis ``log(1 + n)`` (the families' unit steps).
LOG_COUNT: dict[str, str] = {
    SINCE_RULE_CHANGE: "log1p_trials_since_block_change",
    SINCE_PATCH_SWITCH: "log1p_visits_since_patch_entry",
    UNTIL_PATCH_SWITCH: "log1p_visits_until_patch_switch",
}
#: Each count's 0/1 column of the visits its curve is about: 1 after the
#: session's first real change or switch; for the visits until a switch, 1 in
#: a stay that a switch ends. The one rule of where a count applies, in the
#: rate series' curves and observed rates and in the content series' observed
#: shares (:func:`curve_applies`).
COUNT_FLAG: dict[str, str] = {
    SINCE_RULE_CHANGE: AFTER_RULE_CHANGE,
    SINCE_PATCH_SWITCH: AFTER_PATCH_SWITCH,
    UNTIL_PATCH_SWITCH: BEFORE_PATCH_SWITCH,
}


#: The counts of the visits beside a patch switch whose observed values are
#: stored (the rate series' observed rates, Figure 4c, and the content series'
#: observed shares, Figure 5a and S5t; the lead, 2026-12-13): the visits since the
#: switch into the present patch (0 the first visit after it) and until the
#: switch out of it (0 the last visit before it), each over the visits its
#: model curve is about (:func:`curve_applies`: after the session's first
#: switch; in a stay that a switch ends).
PATCH_COUNTS: tuple[str, ...] = (SINCE_PATCH_SWITCH, UNTIL_PATCH_SWITCH)


def curve_applies(rows: pd.DataFrame, count: str) -> np.ndarray:
    """Where the count curve of ``count`` applies, shape ``(n_rows,)``: the
    count is known and the visit is one its curve is about
    (:data:`COUNT_FLAG` is 1)."""
    return rows[count].notna().to_numpy() & (
        rows[COUNT_FLAG[count]].to_numpy(dtype=float) == 1
    )


#: The recency's range in trials (a longer count is clipped to its end).
RECENCY_TRIALS = (1.0, 200.0)
#: The curve over the trials since a well's last visit, in both series: the
#: range of its log axis (0 to ``log 200``) and its number of basis functions.
RECENCY_BASIS: tuple[float, float, int] = (0.0, float(np.log(RECENCY_TRIALS[1])), 10)
#: The points of the recency curve (trials since the well's last visit: 2 for
#: the well visited just before the present visit, 3 for the present well when
#: the animal goes back and forth in its patch).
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


#: The value as a smooth (``joint:value-smooth``, the lead's decision of
#: 2026-12-03): the range of a belief mean (a probability) and the number of
#: basis functions (the author's number). The curve is centered and has the
#: second-order penalty, whose null space is the straight line, so the
#: straight-line value slope is its limit.
VALUE_BASIS: tuple[float, float, int] = (0.0, 1.0, 10)
#: The points of the value curve's reading (:func:`value_cells`), and the
#: value it is read against: the log ratio at a value against value 0.5.
VALUE_GRID: tuple[float, ...] = tuple(
    float(v) for v in np.round(np.arange(0.05, 1.0, 0.1), 2)
)
VALUE_REFERENCE = 0.5


#: DECIDED (lead, 2026-11-23): the weak penalty on ``rew`` and on every
#: simple coefficient that is read, a Normal prior of mean 0 and this SD (the
#: author's value under the lead's "pick a penalty that's reasonable"). An SD
#: of 2 says that a rate ratio within a factor of about 50 either way is
#: plausible (``exp(1.96 * 2)``). The log penalty is ``log(1 / SD^2)``
#: (``terms.log_penalty_from_prior_sd``).
WEAK_PRIOR_SD = 2.0
#: The stiffer and looser prior SDs reported beside :data:`WEAK_PRIOR_SD`.
WEAK_PRIOR_SD_SENSITIVITY: tuple[float, float] = (1.0, 4.0)


#: The width (s) of a rate design's time bin, the visit rate series' bins (15 ms;
#: refractory <60 ms, bursty ~100 ms). Fine bins are needed for the
#: event-history terms and the time-rescaling check.
RATE_BIN_S = 0.015

#: The constant ``c`` of the history curves' lag axis ``log(lag + c)`` (s):
#: one bin (the author's number), with the sensitivity pair beside it
#: (``rate.event_history``).
HISTORY_AXIS_CONSTANT_S = RATE_BIN_S
HISTORY_AXIS_CONSTANT_SENSITIVITY_S: tuple[float, float] = (0.0075, 0.03)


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
        (s): :data:`HISTORY_AXIS_CONSTANT_S`, or one of
        :data:`HISTORY_AXIS_CONSTANT_SENSITIVITY_S` (any positive
        value).
    fit_by : {"day", "animal", "session"}
        The unit of the fit, one for each run: one of
        ``fit_by.BEHAVIOR_FIT_BY`` (the first is the default); ``"session"``
        is the earlier design, kept for the validation and for comparison.
    held_log_penalties : mapping of str to float or None
        Curve (its design name, such as ``rate.models.ARRIVAL_TERM``) -> a log
        penalty held at this value in every unit, in place of the value REML
        chooses: for example a penalty taken from another fit. None: every
        curve's penalty is chosen in each unit. Kept as a read-only copy;
        each value must be finite and inside ``LOG_PENALTY_BOUNDS``.
    start_log_penalties : mapping of str to float or None
        Curve -> the log penalty its REML search starts from (a warm start,
        for example the value another fit chose); REML still chooses it. A
        held curve is held. None: every search starts from the default. As
        ``held_log_penalties``, a checked read-only copy.
    visit_time_cap_s : float or None
        The cap on the time since a visit's first poke-in (s): the rows and
        events later than it are not analyzed (the cohort step,
        ``visit_cohort.cohort_rows``); None: no cap. Default
        ``analysis.constants.VISIT_TIME_CAP_S`` (60 s).
    arrival_range_s : float
        The end of the arrival clock's basis (s; :func:`clock_basis`): beyond
        it the clock is clamped. Default the end of :data:`CLOCK_BASES`'
        (60 s). The two sensitivity checks of the cap set both: a cap of 20 s
        with a range of 20 s, and no cap with a range of 20 s (the series
        before the cap: the rows past 20 s clamped onto its end).
    analysis_exclusions : tuple of str or None
        The analysis exclusions whose rows and bins leave the cohort
        (``analysis_exclusions.active_reasons``): None, the default set
        (``DEFAULT_ACTIVE_REASONS``, every approved reason); ``()``, no new
        rule applied. They apply only while a run of them is pinned
        (``pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN``). On the command line:
        ``--analysis-exclusions default``, ``none`` or a comma-separated list
        (:func:`exclusion_reasons`).
    """

    weak_prior_sd: float = WEAK_PRIOR_SD
    axis_constant_s: float = AXIS_CONSTANT_S
    history_axis_constant_s: float = HISTORY_AXIS_CONSTANT_S
    fit_by: FitBy = BEHAVIOR_FIT_BY[0]
    held_log_penalties: Mapping[str, float] | None = None
    start_log_penalties: Mapping[str, float] | None = None
    visit_time_cap_s: float | None = VISIT_TIME_CAP_S
    arrival_range_s: float = CLOCK_BASES[ARRIVAL][1]
    analysis_exclusions: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not (np.isfinite(self.weak_prior_sd) and self.weak_prior_sd > 0):
            raise ValueError(f"weak_prior_sd must be positive: {self.weak_prior_sd}")
        check_visit_time_cap(self.visit_time_cap_s)
        if self.analysis_exclusions is not None:
            object.__setattr__(
                self,
                "analysis_exclusions",
                analysis_exclusions.active_reasons(self.analysis_exclusions),
            )
        for name in ("axis_constant_s", "history_axis_constant_s", "arrival_range_s"):
            value = getattr(self, name)
            if not (np.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be positive: {value}")
        fit_by_columns(self.fit_by)
        for name in ("held_log_penalties", "start_log_penalties"):
            given = getattr(self, name)
            if given is None:
                continue
            for curve, value in given.items():
                check_log_penalty(value, f"{name}[{curve!r}]")
            # a read-only copy: the caller's mapping can change after this
            object.__setattr__(self, name, _ReadOnly(given))

    def resolved(self) -> VisitRateSettings:
        """These settings with the analysis exclusions resolved
        (``analysis_exclusions.active_reasons``: the default set as its
        reasons), as a stored fit holds them; two settings that a fit uses
        alike are equal once resolved."""
        return replace(
            self,
            analysis_exclusions=analysis_exclusions.active_reasons(
                self.analysis_exclusions
            ),
        )

    @property
    def weak_log_penalty(self) -> float:
        """The weak penalty's log penalty, ``log(1 / SD^2)``."""
        return log_penalty_from_prior_sd(self.weak_prior_sd)

    def axis(self, t: np.ndarray) -> np.ndarray:
        """Seconds on a clock -> the log axis, ``log(t + c)``."""
        return np.log(np.asarray(t, dtype=float) + self.axis_constant_s)

    def plain(self) -> VisitRateSettings:
        """These settings without held or start log penalties (they change
        no term's name or columns)."""
        return replace(self, held_log_penalties=None, start_log_penalties=None)


def optional_seconds(text: str) -> float | None:
    """A setting in seconds on the command line, or ``none`` for None (no
    cap: ``VisitRateSettings.visit_time_cap_s``)."""
    return None if text.strip().lower() == "none" else float(text)


def exclusion_reasons(text: str) -> tuple[str, ...] | None:
    """The analysis exclusions on the command line
    (``VisitRateSettings.analysis_exclusions``): ``default`` (None, the default
    set), ``none`` (no new rule) or reasons joined by commas.

    Raises
    ------
    ValueError
        If a reason is not one of ``analysis_exclusions.REASONS``.
    """
    words = text.strip().lower()
    if words == "default":
        return None
    if words == "none":
        return ()
    return analysis_exclusions.active_reasons(
        part.strip() for part in words.split(",") if part.strip()
    )


#: How a plan's command line reads a setting that is not a plain number
#: (``series_runner.plan_parser``), by its field of :class:`VisitRateSettings`.
SETTING_TYPES: dict[str, Callable[[str], object]] = {
    "visit_time_cap_s": optional_seconds,
    "analysis_exclusions": exclusion_reasons,
}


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


#: The layers of the series.
LAYERS: tuple[str, ...] = ("base", "question", "joint")

#: The log penalty a curve starts its fit at, before REML chooses its own.
START_LOG_PENALTY = REML_GRID_CENTER


def clock_basis(clock: str, settings: VisitRateSettings) -> tuple[float, float, int]:
    """A clock's range (s) and number of basis functions in a run of
    ``settings``: :data:`CLOCK_BASES`, the arrival clock's range
    ``settings.arrival_range_s`` with :func:`arrival_n_basis` functions."""
    if clock != ARRIVAL:
        return CLOCK_BASES[clock]
    hi = float(settings.arrival_range_s)
    return CLOCK_BASES[ARRIVAL][0], hi, arrival_n_basis(hi)


def clock_smooth(clock: str, settings: VisitRateSettings, **by: Any) -> Smooth:
    """A clock's smooth on the log axis ``settings.axis``, its basis and
    range :func:`clock_basis`, at :data:`START_LOG_PENALTY`; ``by`` (a
    ``by`` and its ``levels``) passed to ``terms.Smooth``."""
    lo, hi, n_basis = clock_basis(clock, settings)
    lo_axis, hi_axis = settings.axis(np.array([lo, hi]))
    return Smooth(
        LOG_CLOCK[clock],
        float(lo_axis),
        float(hi_axis),
        n_basis,
        START_LOG_PENALTY,
        **by,
    )


def count_smooth(count: str, applies: str, settings: VisitRateSettings) -> list[Term]:
    """A count curve on ``log(1 + n)`` (:data:`COUNT_BASES`,
    :data:`LOG_COUNT`), zero where it does not apply (``by`` the 0/1 column
    ``applies``, the curve summing to zero over the rows where it applies),
    at :data:`START_LOG_PENALTY`, after a level: a 0/1 slope on ``applies``
    with the weak penalty, so a lasting step after the change is the level,
    and the curve is how the effect changes with the count."""
    lo, hi, n_basis = COUNT_BASES[count]
    return [
        Slope(applies, settings.weak_log_penalty),
        Smooth(
            LOG_COUNT[count],
            float(np.log1p(lo)),
            float(np.log1p(hi)),
            n_basis,
            START_LOG_PENALTY,
            by=Category(applies, (0, 1), 0, "none"),
            levels=(1,),
        ),
    ]


def value_smooth(column: str, settings: VisitRateSettings, **by: Any) -> Smooth:
    """The value as a smooth: a curve of the belief mean ``column`` over
    :data:`VALUE_BASIS`, at :data:`START_LOG_PENALTY` (REML chooses its
    penalty, as for every curve); ``by`` (a ``by`` and its ``levels``) passed
    to ``terms.Smooth``. ``settings`` is not read (the signature of a term's
    build)."""
    lo, hi, n_basis = VALUE_BASIS
    return Smooth(column, lo, hi, n_basis, START_LOG_PENALTY, **by)


def lag_functional(columns: tuple[str, ...]) -> LinearFunctional:
    """A curve over ``log k`` read at the lags :data:`LAGS` of ``columns``
    (one column per lag, lag 1 the most recent), :data:`LAG_N_BASIS` basis
    functions, at :data:`START_LOG_PENALTY`: the reward-history curves (and
    the content series' familiarity curve)."""
    return LinearFunctional(
        columns,
        LAGS,
        0.0,
        float(np.log(LAGS[-1])),
        LAG_N_BASIS,
        START_LOG_PENALTY,
    )


def drift_smooth(**by: Any) -> Smooth:
    """The drift over the session: a curve over the visit's place among the
    session's port experiences (:data:`TRIAL`, :data:`DRIFT_BASIS`), at
    :data:`START_LOG_PENALTY`; ``by`` (a ``by`` and its ``levels``) passed to
    ``terms.Smooth``."""
    return Smooth(TRIAL, *DRIFT_BASIS[:2], DRIFT_BASIS[2], START_LOG_PENALTY, **by)


def recency_smooth(column: str, **by: Any) -> Smooth:
    """The curve over the trials since a well's last visit: ``column`` their
    log, clipped to :data:`RECENCY_TRIALS`, over :data:`RECENCY_BASIS`, at
    :data:`START_LOG_PENALTY`; ``by`` (the wells visited before, and its
    ``levels``) passed to ``terms.Smooth``."""
    return Smooth(column, *RECENCY_BASIS, START_LOG_PENALTY, **by)


def value_cells() -> tuple[np.ndarray, np.ndarray]:
    """The value curve's points (:data:`VALUE_GRID`) and cells: cell ``j``
    is ``[edges[j], edges[j + 1])``, the edges half way between the points
    and the range's ends (:data:`VALUE_BASIS`); a value of 1 is in the last
    cell (:func:`cell_index`)."""
    points = np.asarray(VALUE_GRID, dtype=float)
    lo, hi, _ = VALUE_BASIS
    return points, np.r_[lo, (points[:-1] + points[1:]) / 2, hi]


def with_given_penalties(
    terms: Sequence[Term], settings: VisitRateSettings
) -> list[Term]:
    """``terms`` with each curve of ``settings.held_log_penalties`` at its
    held log penalty, else each curve of ``settings.start_log_penalties`` at
    its start.

    Raises
    ------
    ValueError
        If a held or start penalty names no curve of ``terms``.
    """
    names = term_curve_names(terms)
    held = dict(settings.held_log_penalties or {})
    start = dict(settings.start_log_penalties or {})
    for what, given in (("held_log_penalties", held), ("start_log_penalties", start)):
        unknown = sorted(set(given) - {n for n in names if n is not None})
        if unknown:
            raise ValueError(f"{what} of curves not in the model: {unknown}")
    given = start | held
    return [
        with_penalty(t, float(given[name])) if name in given else t
        for t, name in zip(terms, names, strict=True)
    ]


@dataclass(frozen=True)
class BaseSeriesModel:
    """One model of a series (the rate series' ``rate.models.SeriesModel``,
    the content series' ``content.models.ContentModel``).

    Attributes
    ----------
    name : str
    layer : {"base", "question", "joint"}
    question : str
    terms : tuple of str
        Its terms, keys of the family's table of terms, the family's first
        term first (:meth:`first_term`).
    parent : str or None
        The model it adds to: for a step of the base, the step before; for a
        question's model, the base (or the model it is built on); for the
        joint model, the base. None for the first step of the base.
    """

    name: str
    layer: Literal["base", "question", "joint"]
    question: str
    terms: tuple[str, ...]
    parent: str | None

    def known_terms(self) -> Collection[str]:
        """The keys a model of the family may have."""
        raise NotImplementedError

    def first_term(self) -> str:
        """The key every model of the family starts with (its baseline)."""
        raise NotImplementedError

    def __post_init__(self) -> None:
        if self.layer not in LAYERS:
            raise ValueError(f"{self.name}: layer must be one of {LAYERS}")
        known = self.known_terms()
        unknown = [t for t in self.terms if t not in known]
        if unknown:
            raise ValueError(f"{self.name}: terms not in the series: {unknown}")
        if len(set(self.terms)) != len(self.terms):
            raise ValueError(f"{self.name}: a term is repeated: {self.terms}")
        first = self.first_term()
        if not self.terms or self.terms[0] != first:
            raise ValueError(f"{self.name}: the first term must be {first!r}")

    def added(self, table: Mapping[str, BaseSeriesModel]) -> tuple[str, ...]:
        """The terms it has that its parent has not, the parent read from
        ``table`` (the table the model belongs to, or for a model built on
        one, the table its parent is in).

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


#: The suffixes of the names of the variants of the joint model that both
#: families have (:func:`variant`; the lead's decision of 2026-12-03): the
#: joint model with the uncertainty slope (the joint model as it was before
#: the decision), with the value as a smooth in place of its straight line,
#: with a slope on the log evidence count.
UNCERTAINTY_SUFFIX = ":unc"
VALUE_SMOOTH_SUFFIX = ":value-smooth"
EVIDENCE_SUFFIX = ":evidence"


def joint_terms(
    base_terms: Sequence[str],
    questions: Sequence[tuple[str, tuple[str, ...], str, str]],
    supplemental: Collection[str] = (),
) -> tuple[str, ...]:
    """The joint model's terms: the base's, then each question's added terms
    in the order they first appear, less the terms that only the questions
    of ``supplemental`` add.

    Parameters
    ----------
    base_terms : sequence of str
    questions : sequence of tuple
        Each ``(name, added terms, question, parent)``, as
        :func:`series_models` takes them.
    supplemental : collection of str
        Question models whose own terms the joint model does not have (a term
        that another question adds too stays).

    Raises
    ------
    ValueError
        If ``supplemental`` names a model that is not a question's.
    """
    names = [name for name, *_ in questions]
    unknown = sorted(set(supplemental) - set(names))
    if unknown:
        raise ValueError(f"supplemental names no question's model: {unknown}")
    kept = {
        t for name, added, *_ in questions if name not in supplemental for t in added
    }
    every: list[str] = []
    for _, added, *_ in questions:
        every += [t for t in added if t not in every and t in kept]
    return (*base_terms, *every)


def series_models(
    model: type[BaseSeriesModel],
    base_steps: Sequence[tuple[str, str | tuple[str, ...], str]],
    base: str,
    questions: Sequence[tuple[str, tuple[str, ...], str, str]],
    joint_question: str,
    supplemental: Collection[str] = (),
) -> dict[str, Any]:
    """A family's table of models: the base's steps (each ``(name, term,
    question)``, each adding its term to the step before; ``term`` a key, or
    a tuple of keys a step adds together, as the content series' terms by
    place), the questions' models (each ``(name, added terms, question,
    parent)``, the base's terms and its own), the joint model (the base's
    terms and every question's but those only ``supplemental`` questions add,
    :func:`joint_terms`; its parent the base).

    Parameters
    ----------
    model : type
        The family's model class (a :class:`BaseSeriesModel`).
    base_steps, questions : sequence of tuple
    base : str
        The base model: the last step of the base.
    joint_question : str
        The joint model's question.
    supplemental : collection of str
        Question models whose own terms are not in the joint model (the
        model stays in the table, read against its parent; the joint model
        with its terms is a variant, :func:`variant`).

    Returns
    -------
    dict of str to model
        By name, in the order of the layers.
    """
    out: dict[str, Any] = {}
    terms: tuple[str, ...] = ()
    parent = None
    for name, term, question in base_steps:
        terms = (*terms, *((term,) if isinstance(term, str) else term))
        out[name] = model(name, "base", question, terms, parent)
        parent = name
    base_terms = out[base].terms
    for name, added, question, of in questions:
        out[name] = model(name, "question", question, (*base_terms, *added), of)
    out["joint"] = model(
        "joint",
        "joint",
        joint_question,
        joint_terms(base_terms, questions, supplemental),
        base,
    )
    return out


def variant(
    parent: BaseSeriesModel, suffix: str, question: str, terms: Sequence[str]
) -> Any:
    """An alternative model named by its parent: ``"<parent><suffix>"``, of
    the parent's class and layer, with ``terms``, its parent ``parent``
    (content's ``joint:prev``, both families' ``joint:unc``, ...). It is not
    a model of the family's table (``MODELS``); each family lists its
    variants beside it."""
    return type(parent)(
        f"{parent.name}{suffix}", parent.layer, question, tuple(terms), parent.name
    )


def term_curve_names(terms: Sequence[Term]) -> list[str | None]:
    """Each term's design name for a curve (``terms.design_names``: a smooth
    fitted for at most one level, a lag functional, a history curve); None
    for the others."""
    out: list[str | None] = []
    for t in terms:
        if isinstance(t, LinearFunctional | SmoothSum | Smooth):
            names = design_names(t)
            if len(names) != 1:
                raise ValueError(f"{term_name(t)}: a curve of the series has one level")
            out.append(names[0])
        else:
            out.append(None)
    return out


def curve_terms(terms: Sequence[Term]) -> tuple[str, ...]:
    """The design names of the curves among ``terms`` (smooths, lag
    functionals and history curves), in order."""
    return tuple(name for name in term_curve_names(terms) if name is not None)


#: The number of points of each clock's grid (:func:`clock_cells`): even on
#: the log axis, so dense in the first second; one point for each interval
#: between the knots of the clock's basis (:data:`CLOCK_BASES`; in a run, of
#: :func:`clock_basis`): 48 and 30.
CLOCK_GRID_POINTS: dict[str, int] = {
    clock: n - _DEGREE for clock, (_, _, n) in CLOCK_BASES.items()
}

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


def clock_cells(
    clock: str, settings: VisitRateSettings
) -> tuple[np.ndarray, np.ndarray]:
    """A clock's grid and cells (s): one cell for each interval of the
    clock's basis in a run of ``settings`` (:data:`CLOCK_GRID_POINTS` at the
    default range), even on the log axis ``log(t + c)`` from the clock's
    range's start to its end (:func:`clock_basis`), each point the cell's
    middle on that axis.

    Returns
    -------
    points : np.ndarray, shape (n_points,)
        Where the curves are given (s); none at 0.
    edges : np.ndarray, shape (n_points + 1,)
        The cells' edges (s): cell ``j`` is ``[edges[j], edges[j + 1])``; the
        last cell also holds the rows beyond the range (where the clock is
        clamped and the curve is flat).
    """
    lo, hi, n_basis = clock_basis(clock, settings)
    c = settings.axis_constant_s
    on_axis = np.linspace(np.log(lo + c), np.log(hi + c), n_basis - _DEGREE + 1)
    edges = np.exp(on_axis) - c
    edges[0], edges[-1] = lo, hi
    points = np.exp((on_axis[:-1] + on_axis[1:]) / 2) - c
    return points, edges


#: The observed (model-free) cells of each clock: its range's end (s) and the
#: cells' width (s). Cells of equal width on a linear axis from 0 (the
#: arrival, or the final poke-out), each point its cell's middle, and one
#: open-ended cell beyond the range. The lead, 2026-12-02: the time axes of
#: the observed panels are linear ("I don't think [the log scale] is
#: intuitive for readers"); the wide cells merge the sparse first and last
#: moments of a visit. Not the model's grid (:func:`clock_cells`).
OBSERVED_CELLS: dict[str, tuple[float, float]] = {
    ARRIVAL: (10.0, 0.5),
    LEAVING: (5.0, 0.25),
}


#: The end (s) of each visit clock the figures draw on a linear axis, from 0
#: (the arrival, or the final poke-out), by its name: 8 s after arrival (past
#: 8 s an animal has a few SWR events per cell or none) and 3 s before leaving
#: (the model's leaving curve ends near 2.8 s); within the observed cells
#: (:data:`OBSERVED_CELLS`). The figures' axes
#: (``visualization.series_figure_standards.VISIT_AXES``) and the reported values
#: read over the cells drawn (the highest observed rate, the merged first
#: cells of the content shares) use it, and the model's clock curves are read
#: and banded only inside it (:func:`in_drawn_range`).
DRAWN_CLOCK_ENDS_S: dict[str, float] = {"arrival": 8.0, "leaving": 3.0}

#: The name of each visit clock's drawn range (:data:`DRAWN_CLOCK_ENDS_S`)
#: by the clock's column.
DRAWN_CLOCK_NAMES: dict[str, str] = {ARRIVAL: "arrival", LEAVING: "leaving"}


def drawn_clock_end_s(clock: str) -> float:
    """The end (s) of a visit clock's drawn range (:data:`DRAWN_CLOCK_ENDS_S`),
    the clock given by its column (:data:`ARRIVAL`, :data:`LEAVING`) or its
    name (``"arrival"``, ``"leaving"``).

    Raises
    ------
    ValueError
        For anything else.
    """
    name = DRAWN_CLOCK_NAMES.get(clock, clock)
    if name not in DRAWN_CLOCK_ENDS_S:
        raise ValueError(
            f"{clock!r} is not a visit clock: one of {sorted(DRAWN_CLOCK_NAMES)} "
            f"or {sorted(DRAWN_CLOCK_ENDS_S)}"
        )
    return DRAWN_CLOCK_ENDS_S[name]


def in_drawn_range(points: Sequence[float] | np.ndarray, end_s: float) -> np.ndarray:
    """Whether each point (s) of a visit clock's grid lies inside the range
    the figures draw, from 0 to ``end_s`` (:func:`drawn_clock_end_s`), both
    included; shape ``(n_points,)``.

    The one rule by which both series read and band their clock curves (the
    lead, 2026-12-10): a reading, a simultaneous band's critical value, a
    peak or any other statistic across a clock curve's grid takes only these
    points. Past the drawn range many recording days have no visit (a
    diagnostic of 2026-12-10 on the session cache: every one of the 42 days
    has visits that reach 8 s after arrival, 33 have one at 15 s, 24 at 20 s,
    21 at 30 s and 10 at 60 s), so a value there averages days whose curve is
    the model's extension, not data.
    """
    x = np.asarray(points, dtype=float)
    return (x >= 0.0) & (x <= float(end_s) + 1e-9)


#: The first second after arrival (s), as the cells it is made of: few events
#: start there. The rate summary reads the plain rate over it and the content
#: figures shade it (Figure 5b, 5c, S5o).
FIRST_SECOND: tuple[float, float] = (0.0, 1.0)


def observed_cells(clock: str) -> tuple[np.ndarray, np.ndarray]:
    """A clock's observed cells (:data:`OBSERVED_CELLS`): even cells from 0
    to the range's end, then one open-ended cell.

    Returns
    -------
    points : np.ndarray, shape (n_cells,)
        Each cell's middle (s); NaN for the open-ended last cell, which has
        no defined width or place on the axis.
    edges : np.ndarray, shape (n_cells + 1,)
        Cell ``j`` is ``[edges[j], edges[j + 1])``; ``edges[-1]`` is ``inf``.
    """
    return even_cells(*OBSERVED_CELLS[clock])


def even_cells(end: float, width: float) -> tuple[np.ndarray, np.ndarray]:
    """Cells of equal ``width`` from 0 to ``end``, then one open-ended cell:
    each point its cell's middle (NaN for the open cell), the last edge
    ``inf``. The observed panels' cells on a linear axis."""
    edges = np.arange(round(end / width) + 1) * width
    points = np.append((edges[:-1] + edges[1:]) / 2, np.nan)
    return points, np.append(edges, np.inf)


def clock_grid(clock: str, settings: VisitRateSettings) -> np.ndarray:
    """The points of a clock's grid (s) (:func:`clock_cells`)."""
    return clock_cells(clock, settings)[0]


def drift_grid() -> np.ndarray:
    """The drift's grid (visits): :data:`DRIFT_GRID_STEP` steps over its
    range (:data:`DRIFT_BASIS`); cell ``j`` runs from point ``j`` to point
    ``j + 1``, the last also holds the visits beyond."""
    lo, hi, _ = DRIFT_BASIS
    return np.arange(lo, hi + 1e-9, DRIFT_GRID_STEP)


def drift_cells() -> tuple[np.ndarray, np.ndarray]:
    """The drift's grid (:func:`drift_grid`) and its cells' edges: the grid
    and ``inf`` (the last cell holds the visits beyond).

    Returns
    -------
    points : np.ndarray, shape (n_points,)
    edges : np.ndarray, shape (n_points + 1,)
    """
    grid = drift_grid()
    return grid, np.append(grid, np.inf)


#: The key of a record's ``cohort_counts`` that holds the counts along the
#: curves' axes (each family's ``axis_counts``).
AXIS_COUNTS = "axis_counts"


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


#: The 95 % band of a standardized residual of one cell (the checks of
#: every family).
RESIDUAL_BAND = 1.96

#: The number of cells of a covariate with no grid in the checks (its
#: quantiles).
N_QUANTILE_CELLS = 10


def grid_cells(
    x: np.ndarray, edges: np.ndarray, points: np.ndarray | None, extra: dict
) -> tuple[np.ndarray, list]:
    """Codes of ``x`` in the cells of ``edges`` (:func:`cell_index`: the last
    cell also holds the values beyond; a value below the first edge is
    refused); NaN has no cell (-1) unless an ``extra`` cell takes it.

    Parameters
    ----------
    x : np.ndarray, shape (n_rows,)
    edges : np.ndarray, shape (n_cells + 1,)
    points : np.ndarray or None, shape (n_cells,)
        Each cell's grid point (NaN labels when None).
    extra : dict of str to np.ndarray of bool, shape (n_rows,)
        Cells after the grid's, in order: a row where the mask is True takes
        that cell (a later mask wins).

    Returns
    -------
    codes : np.ndarray of int, shape (n_rows,)
        Each row's cell, -1 for none.
    labels : list of tuple
        Cell code -> ``(label, lo, hi, point)``.

    Raises
    ------
    ValueError
        If a finite value is below the first edge.
    """
    x = np.asarray(x, dtype=float)
    n = edges.size - 1
    finite = np.isfinite(x)
    codes = np.full(x.shape, -1)
    codes[finite] = cell_index(x[finite], edges, name="the axis")
    labels = [
        (j, edges[j], edges[j + 1], np.nan if points is None else points[j])
        for j in range(n)
    ]
    for name, where in extra.items():
        codes = np.where(where, len(labels), codes)
        labels.append((name, np.nan, np.nan, np.nan))
    return codes.astype(int), labels


def quantile_cells(
    x: np.ndarray, values: np.ndarray, missing: np.ndarray
) -> tuple[np.ndarray, list]:
    """Codes of ``x`` in the cells between the quantiles of ``values``
    (:data:`N_QUANTILE_CELLS` cells, repeated edges merged; :func:`grid_cells`,
    each point its cell's middle), and a cell ``"missing"`` for the rows of
    ``missing``. With no value, every row has no cell (-1) but the missing
    ones (the one cell ``"missing"``).

    Parameters
    ----------
    x : np.ndarray, shape (n_rows,)
        A finite value of a row that is not missing must not be below the
        least of ``values`` (:func:`grid_cells` refuses it).
    values : np.ndarray, shape (n_values,)
        The values whose quantiles are the edges.
    missing : np.ndarray of bool, shape (n_rows,)

    Returns
    -------
    codes, labels
        As :func:`grid_cells`.
    """
    values = np.asarray(values, dtype=float)
    if not values.size:
        return np.where(missing, 0, -1), [("missing", np.nan, np.nan, np.nan)]
    edges = np.unique(np.quantile(values, np.linspace(0, 1, N_QUANTILE_CELLS + 1)))
    if edges.size < 2:
        edges = np.array([edges[0], edges[0]])
    points = (edges[:-1] + edges[1:]) / 2
    filled = np.where(missing, edges[0], x)
    return grid_cells(filled, edges, points, {"missing": missing})


def category_cells(values: np.ndarray, names: Sequence) -> tuple[np.ndarray, list]:
    """Codes of ``values`` among the categories ``names`` (-1 for a value not
    among them) and the labels ``(name, nan, nan, nan)``, as :func:`grid_cells`
    gives them."""
    codes = pd.Categorical(values, categories=list(names)).codes.astype(int)
    return codes, [(name, np.nan, np.nan, np.nan) for name in names]


def outcome_columns(bins: pd.DataFrame, port_experiences: pd.DataFrame) -> pd.DataFrame:
    """Each in-visit bin's outcome columns: :data:`REWARD`,
    :data:`VISIT_REWARDED`, :data:`PAST_OUTCOME_COLUMNS`, :data:`TRIAL` and
    :data:`WELL`.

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
    the visit's ``experience_id``, the well its ``port`` (a well visit is at
    one well; the port experiences' checks refuse a port that is not a
    well, so every in-visit bin has its well).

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
    out[WELL] = experiences["port"].to_numpy(dtype=np.int64)[visit]
    return out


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


def pooled_units(
    sessions: Mapping[tuple[str, str, str], pd.DataFrame], fit_bys: Sequence[FitBy]
) -> Iterator[tuple[FitBy, list[tuple[str, str, str]], pd.DataFrame, dict[str, str]]]:
    """Each unit of each ``fit_by`` over the sessions (in ``fit_bys`` order,
    the units in the order of their sorted sessions): its ``fit_by``, its
    sessions' keys (sorted), their rows pooled (``pd.concat``, a new index)
    and the unit as table columns (``animal``, ``session_date``, ``epoch``;
    ``""`` for a part the unit lacks)."""
    for fit_by in fit_bys:
        units: dict[tuple, list] = {}
        for key in sorted(sessions):
            units.setdefault(unit_key(key, fit_by), []).append(key)
        for unit, keys in units.items():
            pooled = pd.concat([sessions[k] for k in keys], ignore_index=True)
            fields = dict(zip(SESSION_COLUMNS, (*unit, "", "")[:3], strict=True))
            yield fit_by, keys, pooled, fields


# --- The fit -------------------------------------------------------------------


def unit_keys(
    spec: BaseSeriesModel,
    sessions: Sequence[pd.DataFrame],
    rules: Sequence[tuple[str, str, str]],
) -> tuple[tuple[str, ...], dict]:
    """The term keys of a unit's design and the terms it leaves out, with
    why: each rule ``(key, column, reason)`` leaves out the term ``key`` of
    the model when no row of the unit's sessions has ``column`` 1 (it can be
    centered on no row, and has no data there), with ``reason``.

    Parameters
    ----------
    spec : BaseSeriesModel
    sessions : sequence of pd.DataFrame
        The rows of the unit's sessions the design is built on.
    rules : sequence of (str, str, str)

    Returns
    -------
    keys : tuple of str
        The model's terms but those left out, in order.
    left : dict of str to str
        Term key -> why, in the order of ``rules``.
    """
    left = {}
    for key, column, reason in rules:
        if key in spec.terms and not any(
            (rows[column] == 1).any() for rows in sessions
        ):
            left[key] = reason
    return tuple(k for k in spec.terms if k not in left), left


def model_settings(
    spec: BaseSeriesModel,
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
    constant, the penalty rule (``sessions.PENALTY_RULES``) and, at a day or a
    session, the animal fit the penalties are held from (``animal_fit``,
    ``sessions.held_from``'s record; None at the animal or for a unit not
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


def resolve_animal_fit(
    animal_fit: Any,
    spec: BaseSeriesModel,
    kind: str,
    settings: VisitRateSettings,
    fit_at_animal: Callable[[VisitRateSettings], Any],
    **identity: Any,
) -> Any:
    """The animal fit whose penalties the units of a fit hold, or None when
    the units choose their own (``sessions.PENALTY_RULES`` of
    ``settings.fit_by``): ``animal_fit``, checked, or
    ``fit_at_animal(<settings at the animal>)``, the fit at the animal of the
    same sessions.

    Parameters
    ----------
    animal_fit : fit or None
        A fit with ``spec``, ``kind``, ``settings`` (and the attributes of
        ``identity``).
    spec, kind, settings
        The fit's model, kind and settings.
    fit_at_animal : callable
        ``settings at the animal -> the fit``.
    **identity
        Other attributes the animal fit must have, with their values (the
        rate family's ``family``).

    Raises
    ------
    ValueError
        If ``animal_fit`` is of another model, kind, settings or identity.
    """
    if PENALTY_RULES[settings.fit_by] != PenaltySet.HELD_FROM_ANIMAL:
        return None
    animal_settings = replace(settings, fit_by="animal")
    if animal_fit is None:
        animal_fit = fit_at_animal(animal_settings)
    given = (animal_fit.spec, animal_fit.kind, animal_fit.settings.resolved())
    given += tuple(getattr(animal_fit, name) for name in identity)
    if given != (spec, kind, animal_settings.resolved(), *identity.values()):
        raise ValueError(
            "animal_fit must be the animal fit of the same model, kind and settings"
        )
    return animal_fit
