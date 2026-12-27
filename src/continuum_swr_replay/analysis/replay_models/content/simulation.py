"""A simulated response for the content series: each event's nine shares
drawn on the real rows from a planted truth.

Only the response (``arm_fraction``) is drawn. The rows are the series' own
(``content_cohort.content_rows``: the events, their arms, places, covariates
and lengths), so the design, the fit and the readings are the series' real
functions. A data set is one animal's sessions of one kind.

THE DRAW (:func:`draw_response`). Each row's linear predictor is::

    baseline[session, arm]
      + PLACE_LEVELS[place] + u[day, place]          (current, near_well, near_trunk)
      + arrival_curve[place](t_arr)                  (the four places of
      + leaving_curve[place](t_leave)                 content_cohort.EFFECT_PLACES)
      + v[visit, arm]                                (every row)
      + the scenario's planted question terms (:data:`EFFECTS`)

and each event's expected shares are its softmax over the nine arms. The
shares are drawn about them by the calibrated noise
(``noise.CALIBRATED_NOISE`` of the kind, by event length).

- The baseline of each session and arm is fit-free: the log of the arm's
  mean real share over the session's events in which it is a far well or a
  far trunk (the places with no level of their own), floored at
  :data:`BASELINE_FLOOR` (an arm with no such event: the floor's log of
  ``1 / 9``). The real shares give nothing else.
- ``u[day, place]`` is the day-level deviation of the coded place levels:
  one Normal draw per recording day, kind and place, of SD
  :data:`PLACE_DAY_SD`.
- Every term by place is planted with the place's factor
  (:data:`PLACE_FACTORS`: a different size and sign for each place, so that a
  fit that mixed the places up would not recover them): the clocks, the
  reward on this visit and its curve, the surprise, the drift, the curves
  after a rule change and a patch switch, the first visit after a switch.
- ``v[visit, arm]`` is the visit's deviation of the arm preferences: one
  Normal draw per visit and arm, of SD :data:`VISIT_SD` of the kind, shared
  by the visit's events (77 to 81 % of the real events share their visit with
  another), always planted. It is not in the model, and its mean is zero:
  it is part of the noise the validation's coverage measures (it also
  shrinks the fitted values a little toward zero, as an unmodeled random
  effect does in a logit).
- Each curve is planted on the series' axis with its value held flat
  beyond the basis range (as the model's basis is), and centered over the
  animal's rows where it applies (so that at the animal unit a place level's
  truth is its planted level plus the mean of the day deviations).
- A slope is planted on its column's deviation within the event
  (``design.within_event_deviation``: each leaf row less the mean of
  its event's leaf rows with a value; 0 on a trunk row and on a leaf row
  without a value), per SD of that deviation over the animal's leaf rows,
  ``size / SD * deviation``, as the model reads it; the uncertainty slope of
  ``joint:unc-visited`` the same over the visited far-well rows
  (``models.WITHIN_EVENT_SLOPES``).
- The relative value on a place's rows is ``size * (relative value - c)``
  (``design.relative_value``), ``c`` the animal's mean of it over its events (a
  missing one at ``c``).
- The surprise on a place's rows is ``size * rew * (value_current - c)``, ``c``
  the animal's mean of the current well's value over its events (a missing
  value at ``c``), as the model's column is made at the animal unit
  (``design.unit_rows``).

There is no length term (the lead, 2026-12-11: no length-adjusted models):
an event's length sets only its noise.

THE RANDOM STREAMS: the day deviations from the seed, the animal, the day and
the kind; each session's visit deviations and its draws from the seed, the
session and the kind (two streams). None
depends on the scenario, so two scenarios' data sets share their day
deviations and their random numbers (common random numbers).

THE TRUTH (:func:`truth_table`): one row for every reading of
``summaries`` (each estimand on each scale; each curve at
each point of its grid), per unit of the fit, in the reading's units. It is
the truth of the model with every planted term (in a model without one of
them, another term may take a part of its effect). The model's levels of the
0/1 variables by place (``rew``, after a patch switch, after a rule change,
the first visit after a switch) are on columns centered on the unit's mean
over its events (the lead's decision 13 of 2026-12-11), so a place level's
truth is the planted level plus each such level times its unit mean: the
place's log odds against a far well for the unit's typical event (for the
near trunk, less the far trunks' levels times their means: the far trunks
have no level, :func:`_mix`).

Where each value comes from:

- :data:`PLACE_DAY_SD`: the current arm's measured on the real event-arm
  table, model-free (``calibrate_content_noise.py`` of the content-series
  validation study of 2026-12-01, scratch not in the repository; its
  ``role_day_sd.json``): per animal, the variance over recording days of the
  log ratio of the day's mean share on the current arm to its mean share on
  another leaf arm, less the mean bootstrap sampling variance of a day's
  ratio; the mean over the five animals; its root. The near well's and the
  near trunk's are the previous arm's of the same measure (the only other arm
  measured; the author's stand-in, not a measure of those places).
- :data:`VISIT_SD`: measured model-free on the same table by the same command
  (``visit_sd.json``: the SD whose draw gives the real share of successive
  events of one visit with their largest share on the same arm, pooled over
  the animals).
- :data:`PLACE_LEVELS`, :data:`PLACE_FACTORS`, the clock curves and the sizes
  of :data:`EFFECTS`: stated by the author, of plausible size (a log share
  ratio of 0.3 for each question term); none is an estimate of the real data.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.sessions import SessionKey
from continuum_swr_replay.analysis.regression.support import MIN_UNITS
from continuum_swr_replay.data_loaders.constants import ALL_ARMS, WELL_ARMS
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

from .. import content_cohort as cc
from .. import series_form as sf
from ..visit_covariates import SINCE_PATCH_SWITCH, SINCE_RULE_CHANGE, UNTIL_PATCH_SWITCH
from . import design as content_design
from . import models as content_models
from . import noise as cn
from . import summaries as css

__all__ = [
    "BASELINE_FLOOR",
    "CURRENT_WELL_LEVELS",
    "EFFECTS",
    "MODERATE",
    "PLACE_DAY_SD",
    "PLACE_FACTORS",
    "PLACE_LEVELS",
    "REWARD_CURVE_TAU_S",
    "SCENARIOS",
    "RELATIVE_VALUE_SIZE",
    "SURPRISE_SIZE",
    "TRUTH_OF",
    "VISIT_SD",
    "AnimalContext",
    "Scenario",
    "animal_context",
    "arrival_curve",
    "draw_response",
    "expected_shares",
    "leaving_curve",
    "linear_predictor",
    "term_values",
    "truth_table",
    "visit_deviation",
]

_PLACES = cc.EFFECT_PLACES

# --- The base ------------------------------------------------------------------------

#: The planted levels of the coded places against a far well (log share ratio).
PLACE_LEVELS: dict[str, float] = {"current": 1.0, "near_well": 0.4, "near_trunk": -0.3}

#: The SD of the day-level deviation of each coded place level, per kind
#: (module docstring; ``role_day_sd.json`` of 2026-12-01, ``pooled_day_sd``:
#: the current arm's, and the previous arm's for the near well and trunk).
PLACE_DAY_SD: dict[str, dict[str, float]] = {
    "SWR": {"current": 0.335, "near_well": 0.192, "near_trunk": 0.192},
    "No SWR": {"current": 0.282, "near_well": 0.291, "near_trunk": 0.291},
}

#: Each place's factor on the terms planted by place (and on the leaf arms of
#: the patch just left, for the patch-switch terms): the term's planted curve
#: or level times it.
PLACE_FACTORS: dict[str, float] = {
    "current": 1.0,
    "near_well": -0.6,
    "near_trunk": 0.5,
    "far_trunk": -0.8,
    cc.LEFT_PATCH: 1.0,
}

#: The SD of the visit's deviation of the arm preferences (log share ratio),
#: per kind: ``u[visit, arm] ~ Normal(0, VISIT_SD**2)``, one per visit and
#: arm, added to every event of the visit (module docstring). For SWR events
#: it is 0: successive SWR events of one visit put their largest share on the
#: same arm LESS often than independent draws do (0.141 real against 0.167
#: drawn with no deviation), which no deviation shared by the visit gives.
VISIT_SD: dict[str, float] = {"SWR": 0.0, "No SWR": 0.582}

#: The floor of a baseline's mean share.
BASELINE_FLOOR = 1e-3


def arrival_curve(t: np.ndarray) -> np.ndarray:
    """The planted curve over time since the first poke-in (s), times the
    place's factor: a rise from -0.5 at the poke-in to 0."""
    return -0.5 * np.exp(-np.asarray(t, dtype=float) / 1.0)


def leaving_curve(t: np.ndarray) -> np.ndarray:
    """The planted curve over time until the final poke-out (s), times the
    place's factor: a fall to -0.4 at the poke-out."""
    return -0.4 * np.exp(-np.asarray(t, dtype=float) / 0.5)


# --- The questions -------------------------------------------------------------------

#: The size of every planted question term: a log share ratio of 0.3 (per SD
#: of the animal's leaf rows for a slope; at the curve's largest point for a
#: curve; times the place's factor for a term by place).
MODERATE = 0.3

#: The surprise's size per unit of the current well's value (log share ratio,
#: times the place's factor): a reward moves a place's share by 0.15 more at a
#: current value 0.1 below the animal's mean.
SURPRISE_SIZE = -1.5

#: The relative value's size per unit (log share ratio, times the place's
#: factor): a relative value 0.1 above the animal's mean moves a place's share
#: by 0.15.
RELATIVE_VALUE_SIZE = 1.5

#: The current well's own levels on the current arm's row, by well (summing to
#: zero, as the model's effect coding).
CURRENT_WELL_LEVELS: dict[int, float] = dict(
    zip(WELL_ARMS, (0.3, -0.3, 0.2, -0.2, 0.1, -0.1), strict=True)
)


def _history(lag: np.ndarray) -> np.ndarray:
    """Per lag (1 the arm's last earlier visit), on a far well: a reward
    against an omission there; an arm is represented less after it paid,
    fading over its visits."""
    return -MODERATE * np.exp(-(np.asarray(lag, dtype=float) - 1.0) / 2.0)


def _familiarity(lag: np.ndarray) -> np.ndarray:
    """Per lag (1 the arm's last earlier visit), on a far well: that visit
    exists against not; an arm visited recently is represented more, +0.3 at
    lag 1 fading over its visits (the author's size)."""
    return MODERATE * np.exp(-(np.asarray(lag, dtype=float) - 1.0) / 3.0)


def _recency(trials: np.ndarray) -> np.ndarray:
    """Over the trials since a well's last visit, on every visited well: a
    rise to 0.3."""
    return MODERATE * (1.0 - np.exp(-(np.asarray(trials, dtype=float) - 1.0) / 10.0))


#: The time constant (s) of the planted reward-effect curve's fall.
REWARD_CURVE_TAU_S = 3.0


def _reward_curve(t: np.ndarray) -> np.ndarray:
    """Over the time since arrival (s), on a place's rows with ``rew`` 1: the
    reward effect is larger early in the visit, 0.3 above its late value at
    the poke-in, fading with a time constant of :data:`REWARD_CURVE_TAU_S`.
    Planted centered over the animal's rows with ``rew:<place>`` 1 (as the
    model's curve), so the planted ``rew:<place>`` level stays the mean reward
    effect over those rows."""
    return MODERATE * np.exp(-np.asarray(t, dtype=float) / REWARD_CURVE_TAU_S)


def _drift(trial: np.ndarray) -> np.ndarray:
    """Over the visit's place in the session: a fall by 0.3."""
    return -MODERATE * (1.0 - np.exp(-np.asarray(trial, dtype=float) / 60.0))


def _patch_switch(n: np.ndarray) -> np.ndarray:
    """Over the visits since the patch entry: a rise of 0.3 fading in about
    three visits."""
    return MODERATE * np.exp(-np.asarray(n, dtype=float) / 3.0)


def _before_switch(n: np.ndarray) -> np.ndarray:
    """Over the visits until the patch switch, on the leaf arms of the patch
    the animal moves to next (``joint:before-switch``): a rise of 0.3 toward
    the switch, fading in about three visits before it."""
    return MODERATE * np.exp(-np.asarray(n, dtype=float) / 3.0)


def _rule_change(n: np.ndarray) -> np.ndarray:
    """Over the trials since the rule changed: a fall of 0.3 fading in about
    five trials."""
    return -MODERATE * np.exp(-np.asarray(n, dtype=float) / 5.0)


def _by(curve: Callable[[np.ndarray], np.ndarray], place: str) -> Callable:
    """``curve`` times the place's factor (:data:`PLACE_FACTORS`)."""
    factor = PLACE_FACTORS[place]
    return lambda x: factor * curve(x)


#: The size of the uncertainty slope on the visited far wells
#: (``joint:unc-visited``), per kind, per SD of its deviation within the
#: event over the animal's visited far-well rows: the size the real fits
#: would need if the uncertainty were the cause of what the recency curve
#: shows (the draft fits' ``Q-uncertainty`` estimates, per row SD, the lead's
#: brief of 2026-12-02; not a measurement made here).
UNCERTAINTY_VISITED_SIZE: dict[str, float] = {"SWR": 0.40, "No SWR": 0.20}

#: Each planted question term, by its key in ``models.TERMS``: a level
#: (``rew:<place>``, the first visit; the reward-effect curve over time since
#: arrival is added to ``rew:<place>``), the current well's levels, a slope
#: per SD of the animal's leaf rows (value, uncertainty), a slope of a size
#: per kind (the uncertainty on the visited far wells), the surprise per unit
#: of value, or a curve.
EFFECTS: dict[str, object] = {
    **{content_models.REW_KEYS[p]: MODERATE * PLACE_FACTORS[p] for p in _PLACES},
    **{content_models.REWARD_EFFECT_KEYS[p]: _by(_reward_curve, p) for p in _PLACES},
    content_models.CURRENT_WELL_KEY: CURRENT_WELL_LEVELS,
    content_models.FAMILIARITY_KEY: _familiarity,
    content_models.HISTORY_KEY: _history,
    content_models.VALUE_KEY: -MODERATE,
    **{
        content_models.SURPRISE_KEYS[p]: SURPRISE_SIZE * PLACE_FACTORS[p]
        for p in _PLACES
    },
    **{
        content_models.RELATIVE_VALUE_KEYS[p]: RELATIVE_VALUE_SIZE * PLACE_FACTORS[p]
        for p in _PLACES
    },
    content_models.RECENCY_KEY: _recency,
    **{
        content_models.NEVER_KEYS[p]: MODERATE * PLACE_FACTORS[p]
        for p in cc.NEVER_VISITED
    },
    **{
        content_models.PATCH_SWITCH_KEYS[p]: _by(_patch_switch, p)
        for p in cc.SWITCH_PLACES
    },
    **{
        content_models.FIRST_VISIT_KEYS[p]: MODERATE * PLACE_FACTORS[p]
        for p in cc.SWITCH_PLACES
    },
    **{content_models.DRIFT_KEYS[p]: _by(_drift, p) for p in _PLACES},
    content_models.UNCERTAINTY_KEY: MODERATE,
    **{content_models.RULE_CHANGE_KEYS[p]: _by(_rule_change, p) for p in _PLACES},
    content_models.UNCERTAINTY_VISITED_KEY: UNCERTAINTY_VISITED_SIZE,
    content_models.BEFORE_SWITCH_KEY: _before_switch,
}

_REW = {content_models.REW_KEYS[p]: p for p in _PLACES}
_SURPRISE = {content_models.SURPRISE_KEYS[p]: p for p in _PLACES}
_RELATIVE_VALUE = {content_models.RELATIVE_VALUE_KEYS[p]: p for p in _PLACES}
_FIRST_VISIT = {content_models.FIRST_VISIT_KEYS[p]: p for p in cc.SWITCH_PLACES}
_NEVER = {content_models.NEVER_KEYS[p]: p for p in cc.NEVER_VISITED}
#: Each count curve: its key -> its count column, where it applies and its
#: place (``models.COUNT_CURVES``).
_COUNTS = {
    key: (count, applies, place)
    for key, count, applies, place in content_models.COUNT_CURVES
}
#: The slopes: their key -> the source column, the design column (the key of
#: ``AnimalContext.slope_sd``) and the rows the deviation is over.
_SLOPES = {
    key: (source, column, where)
    for key, source, column, where in content_models.WITHIN_EVENT_SLOPES
}


@dataclass(frozen=True)
class Scenario:
    """One scenario: the base (always) and the question terms planted.

    Attributes
    ----------
    planted : tuple of str
        Keys of :data:`EFFECTS`.
    description : str
    """

    planted: tuple[str, ...]
    description: str

    def __post_init__(self) -> None:
        unknown = sorted(set(self.planted) - set(EFFECTS))
        if unknown:
            raise ValueError(f"no planted effect for {unknown}")


def _keys(keys: Mapping[str, str]) -> tuple[str, ...]:
    return tuple(keys.values())


#: The scenarios by name.
SCENARIOS: dict[str, Scenario] = {
    "nothing": Scenario(
        (),
        "the baselines, the place levels with their day deviations and the "
        "visit time course by place only; every question term and the "
        "familiarity curve zero",
    ),
    "every_effect": Scenario(
        tuple(k for k in EFFECTS if k in content_models.MODELS["joint"].terms),
        "every term of the joint model (not the uncertainty and the first "
        "visit: the lead's decisions of 2026-12-03 and 2026-12-11)",
    ),
    "places_only": Scenario(
        (
            *_keys(content_models.REW_KEYS),
            *_keys(content_models.REWARD_EFFECT_KEYS),
            content_models.CURRENT_WELL_KEY,
        ),
        "the base's terms by place (the reward on this visit and its curves) and "
        "the current well's levels: are they recovered place by place?",
    ),
    "familiarity_only": Scenario(
        (content_models.FAMILIARITY_KEY,),
        "the familiarity curve alone: do the recency curve, the patch-switch "
        "curves, the uncertainty slope, the history curve or the value slope "
        "show an effect that is not there?",
    ),
    "recency_only": Scenario(
        (content_models.RECENCY_KEY,),
        "the recency curve alone: do the familiarity or the patch-switch curves "
        "show an effect that is not there?",
    ),
    "patch_switch_only": Scenario(
        _keys(content_models.PATCH_SWITCH_KEYS),
        "the patch-switch curves alone (by place and on the patch just left): "
        "does the recency curve or a place level show an effect that is not "
        "there?",
    ),
    "first_visit_only": Scenario(
        _keys(content_models.FIRST_VISIT_KEYS),
        "the first visit after a switch alone (by place and on the patch just "
        "left): is it recovered by Q-first-visit, and what do the patch-switch "
        "curves take of it?",
    ),
    "history_only": Scenario(
        (content_models.HISTORY_KEY,),
        "the reward-history curve alone: which of history and value does each "
        "model credit?",
    ),
    "value_only": Scenario(
        (content_models.VALUE_KEY,),
        "the value slope alone: which of history and value does each model credit?",
    ),
    "surprise_only": Scenario(
        (*_keys(content_models.REW_KEYS), *_keys(content_models.SURPRISE_KEYS)),
        "the reward on this visit and the surprise by place: is the surprise "
        "recovered place by place, and does the value slope take any of it?",
    ),
    "relative_value_only": Scenario(
        _keys(content_models.RELATIVE_VALUE_KEYS),
        "the relative value by place alone: is it recovered place by place, and "
        "does the value slope, made from the same beliefs, take any of it?",
    ),
    "drift_only": Scenario(
        _keys(content_models.DRIFT_KEYS),
        "the drift by place alone: is each place's drift recovered?",
    ),
    "rule_change_only": Scenario(
        _keys(content_models.RULE_CHANGE_KEYS),
        "the curves after a rule change by place alone",
    ),
    "reward_curve_only": Scenario(
        _keys(content_models.REWARD_EFFECT_KEYS),
        "the reward-effect curves alone, centered (the reward levels zero): do "
        "the curves show their fall, the reward levels stay at zero, and the "
        "arrival curves take none of it?",
    ),
    "before_switch_only": Scenario(
        (content_models.BEFORE_SWITCH_KEY,),
        "the curve before a patch switch alone (joint:before-switch's term, on the "
        "leaf arms of the next patch): is it recovered?",
    ),
    "uncertainty_only": Scenario(
        (content_models.UNCERTAINTY_VISITED_KEY,),
        "the uncertainty slope on the visited far wells alone, of the size "
        "the real fits would need if uncertainty were the cause "
        "(UNCERTAINTY_VISITED_SIZE): does joint:unc-visited recover it, and how "
        "much of it do the recency curve and the leaf uncertainty slope take?",
    ),
}

# --- The animal's context ------------------------------------------------------------


def _clip(values: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip(np.asarray(values, dtype=float), lo, hi)


def _curve_of(key: str) -> Callable[[np.ndarray], np.ndarray]:
    """A planted curve on its raw axis, flat beyond the basis range (the
    module's ``EFFECTS[key]`` read when called)."""
    if key in content_models.DRIFT_KEYS.values():
        return lambda x: EFFECTS[key](_clip(x, *sf.DRIFT_BASIS[:2]))
    if key in content_models.REWARD_EFFECT_KEYS.values():
        # clamped at the run's arrival range by :func:`_on_curve`
        return lambda x: EFFECTS[key](np.asarray(x, dtype=float))
    if key == content_models.RECENCY_KEY:
        return lambda x: EFFECTS[key](_clip(x, *cc.RECENCY_TRIALS))
    if key in _COUNTS:
        count = _COUNTS[key][0]
        return lambda x: EFFECTS[key](_clip(x, *sf.COUNT_BASES[count][:2]))
    raise ValueError(f"{key} is not a curve over one covariate")


def _clock(name: str) -> tuple[str, str]:
    """The clock (``"arrival"``, ``"leaving"``) and place of a base clock
    curve's name (``"arrival:<place>"``)."""
    clock, place = name.split(":", 1)
    return clock, place


def _clock_curve(name: str) -> Callable[[np.ndarray], np.ndarray]:
    """A base clock curve times its place's factor (the module's curve read
    when called)."""
    clock, place = _clock(name)
    factor = PLACE_FACTORS[place]
    if clock == "arrival":
        # clamped at the run's arrival range by :func:`_on_curve`
        return lambda t: factor * arrival_curve(t)
    return lambda t: factor * leaving_curve(_clip(t, *sf.CLOCK_BASES[cc.LEAVING][:2]))


def _raw(column: str) -> Callable[[pd.DataFrame], np.ndarray]:
    return lambda r: r[column].to_numpy(dtype=float)


#: The centered curves: name -> (the row mask's column, the raw value of a
#: row, the curve). Each is centered over the animal's rows where it applies,
#: as the model's curve sums to zero over the unit's. The base's clock curves
#: are named ``"arrival:<place>"`` and ``"leaving:<place>"``; the others by
#: their key.
_CENTERED: dict[str, tuple[str, Callable[[pd.DataFrame], np.ndarray], Callable]] = {
    **{
        f"{clock}:{p}": (
            cc.PLACE_COLUMNS[p],
            _raw(column),
            _clock_curve(f"{clock}:{p}"),
        )
        for p in _PLACES
        for clock, column in (("arrival", cc.ARRIVAL), ("leaving", cc.LEAVING))
    },
    **{
        content_models.REWARD_EFFECT_KEYS[p]: (
            cc.REW_X_PLACE[p],
            _raw(cc.ARRIVAL),
            _curve_of(content_models.REWARD_EFFECT_KEYS[p]),
        )
        for p in _PLACES
    },
    **{
        content_models.DRIFT_KEYS[p]: (
            cc.PLACE_COLUMNS[p],
            _raw(cc.TRIAL),
            _curve_of(content_models.DRIFT_KEYS[p]),
        )
        for p in _PLACES
    },
    # every visited well
    content_models.RECENCY_KEY: (
        cc.WELL_VISITED,
        lambda r: np.exp(r[cc.SINCE_VISIT].to_numpy(dtype=float)),
        _curve_of(content_models.RECENCY_KEY),
    ),
}

#: The base's centered curves (planted in every scenario).
_BASE_CURVES = tuple(
    n for n in _CENTERED if n.split(":", 1)[0] in ("arrival", "leaving")
)

#: The centered curves over the time since arrival: flat beyond the run's
#: arrival range (``VisitRateSettings.arrival_range_s``), as the model's basis
#: is (:func:`_on_curve`).
_ARRIVAL_AXIS = (
    *(f"arrival:{p}" for p in _PLACES),
    *content_models.REWARD_EFFECT_KEYS.values(),
)


def _on_curve(name: str, x: np.ndarray, arrival_range_s: float) -> np.ndarray:
    """The centered curve ``name`` (:data:`_CENTERED`) at ``x``, its raw
    values, a curve over the time since arrival clamped at
    ``[0, arrival_range_s]``."""
    if name in _ARRIVAL_AXIS:
        x = _clip(x, sf.CLOCK_BASES[cc.ARRIVAL][0], arrival_range_s)
    return _CENTERED[name][2](x)


@dataclass(frozen=True)
class AnimalContext:
    """What one animal's draw needs from its rows of one kind, computed once
    (:func:`animal_context`).

    Attributes
    ----------
    animal, kind : str
    baselines : dict of session key to np.ndarray, shape (9,)
        Each session's arm baselines, by arm.
    day_deviation : dict of str to dict of str to float
        Recording day -> coded place -> the day's deviation of the place level.
    slope_sd : dict of str to float
        Each slope's design column -> the SD (``ddof = 0``) of its deviation
        within the event over the animal's rows it acts on (leaf rows; for
        the restricted uncertainty, visited far-well rows).
    curve_center : dict of str to float
        Each centered curve (:data:`_CENTERED`) -> its mean over the
        animal's rows where it applies.
    value_center : float
        The animal's mean of the current well's value over its events (the
        surprise's centering; 0 with no value).
    relative_value_center : float
        The animal's mean of the relative value over its events (0 with none).
    arrival_range_s : float
        The run's arrival range (s): the planted curves over the time since
        arrival are flat beyond it (:func:`_on_curve`).
    """

    animal: str
    kind: str
    baselines: dict
    day_deviation: dict
    slope_sd: dict
    curve_center: dict
    value_center: float
    relative_value_center: float
    arrival_range_s: float

    def slope(self, key: str) -> float:
        """A planted slope per raw unit of its column (of the context's kind
        for a size per kind)."""
        size = EFFECTS[key]
        size = size[self.kind] if isinstance(size, dict) else size
        return float(size) / self.slope_sd[_SLOPES[key][1]]


def _hash(*parts: str) -> int:
    return zlib.crc32("/".join(parts).encode())


def _day_rng(seed: int, animal: str, day: str, kind: str) -> np.random.Generator:
    return np.random.default_rng([int(seed), _hash(animal, day), _hash(kind), 0])


def _session_rng(seed: int, key: SessionKey, kind: str) -> np.random.Generator:
    return np.random.default_rng([int(seed), _hash(*key), _hash(kind), 1])


def _baselines(rows: pd.DataFrame) -> np.ndarray:
    """One session's arm baselines (module docstring), shape (9,)."""
    free = rows[cc.PLACE].isin((cc.REFERENCE_PLACE, *cc.UNCODED_PLACES)).to_numpy()
    means = rows.loc[free].groupby(cc.ARM)[cc.RESPONSE].mean()
    share = np.full(len(ALL_ARMS), 1.0 / len(ALL_ARMS))
    share[means.index.to_numpy(dtype=int)] = means.to_numpy()
    return np.log(np.maximum(share, BASELINE_FLOOR))


def _one(sessions: Mapping[SessionKey, pd.DataFrame], column: str) -> str:
    values = {str(v) for rows in sessions.values() for v in rows[column].unique()}
    if len(values) != 1:
        raise ValueError(f"the sessions must be of one {column}: {sorted(values)}")
    return values.pop()


def _slope_sd(sessions: Sequence[pd.DataFrame], key: str) -> float:
    """The SD (``ddof = 0``) over the rows a slope acts on in the sessions
    of its column's deviation within the event (``design.unit_rows``)."""
    source, _, where = _SLOPES[key]
    on_leaf = [
        content_design.within_event_deviation(rows, source, where)[
            rows[where].to_numpy() == 1
        ]
        for rows in sessions
    ]
    on_leaf = np.concatenate(on_leaf) if on_leaf else np.array([])
    return float(on_leaf.std()) if on_leaf.size else np.nan


def _value_center(rows: pd.DataFrame) -> float:
    """The mean of the current well's value over the rows' events (their
    current-arm rows), as ``design.unit_rows`` centers the surprise; 0 with
    none."""
    known = rows.loc[rows[cc.CUR] == 1, cc.VALUE_CURRENT].dropna()
    return float(known.mean()) if len(known) else 0.0


def _relative_value_center(rows: pd.DataFrame) -> float:
    """The mean of the relative value over the rows' events, as
    ``design.unit_rows`` centers it; 0 with none."""
    known = content_design.relative_value(rows)[rows[cc.CUR].to_numpy() == 1]
    known = known[np.isfinite(known)]
    return float(known.mean()) if known.size else 0.0


def animal_context(
    sessions: Mapping[SessionKey, pd.DataFrame],
    *,
    seed: int,
    arrival_range_s: float = sf.CLOCK_BASES[cc.ARRIVAL][1],
) -> AnimalContext:
    """The :class:`AnimalContext` of one animal's sessions of one kind.

    Parameters
    ----------
    sessions : mapping of (animal, session_date, epoch) to pd.DataFrame
        The series' rows (``ContentCohort.kind_rows``), with their real
        shares (read for the baselines only).
    seed : int
    arrival_range_s : float
        The run's arrival range (s; ``VisitRateSettings.arrival_range_s``).

    Raises
    ------
    ValueError
        If the sessions hold more than one animal or kind.
    """
    animal = _one(sessions, "animal")
    kind = _one(sessions, cc.KIND)
    pooled = pd.concat(list(sessions.values()), ignore_index=True)
    days = sorted({key[1] for key in sessions})
    deviation = {}
    for day in days:
        z = _day_rng(seed, animal, day, kind).standard_normal(len(PLACE_LEVELS))
        deviation[day] = {
            place: float(z[j] * PLACE_DAY_SD[kind][place])
            for j, place in enumerate(PLACE_LEVELS)
        }
    sd = {c: _slope_sd(list(sessions.values()), k) for k, (_, c, _) in _SLOPES.items()}
    curve_center = {}
    for name, (where, raw, _) in _CENTERED.items():
        on = pooled[where].to_numpy() == 1
        curve_center[name] = (
            float(_on_curve(name, raw(pooled.loc[on]), arrival_range_s).mean())
            if on.any()
            else 0.0
        )
    return AnimalContext(
        animal,
        kind,
        {key: _baselines(rows) for key, rows in sessions.items()},
        deviation,
        sd,
        curve_center,
        _value_center(pooled),
        _relative_value_center(pooled),
        float(arrival_range_s),
    )


# --- The linear predictor ------------------------------------------------------------


def _centered(name: str, rows: pd.DataFrame, context: AnimalContext) -> np.ndarray:
    """A centered curve on the rows where it applies, 0 elsewhere."""
    where, raw, _ = _CENTERED[name]
    on = rows[where].to_numpy() == 1
    out = np.zeros(len(rows))
    out[on] = (
        _on_curve(name, raw(rows.loc[on]), context.arrival_range_s)
        - context.curve_center[name]
    )
    return out


def _surprise_value(rows: pd.DataFrame, center: float) -> np.ndarray:
    """The current well's value less ``center`` on each row, 0 where it is
    missing (the value at the center)."""
    value = rows[cc.VALUE_CURRENT].to_numpy(dtype=float)
    return np.where(np.isfinite(value), value - center, 0.0)


def term_values(
    rows: pd.DataFrame, scenario: Scenario, context: AnimalContext
) -> dict[str, np.ndarray]:
    """Each part of the linear predictor on one session's rows (module
    docstring), by name: ``baseline``, ``place``, ``day``, the base's clock
    curves (``arrival:<place>``, ``leaving:<place>``) and each planted key
    (the visit's deviation is drawn in :func:`draw_response`), shape
    ``(n_rows,)`` each."""
    key = tuple(str(rows[c].iloc[0]) for c in SESSION_COLUMNS)
    place = rows[cc.PLACE].to_numpy()
    deviation = context.day_deviation[key[1]]
    out = {
        "baseline": context.baselines[key][rows[cc.ARM].to_numpy(dtype=int)],
        "place": sum(level * (place == p) for p, level in PLACE_LEVELS.items()),
        "day": sum(deviation[p] * (place == p) for p in PLACE_LEVELS),
    }
    for name in _BASE_CURVES:
        out[name] = _centered(name, rows, context)
    for name in scenario.planted:
        if name in _CENTERED:
            out[name] = _centered(name, rows, context)
        elif name in _SLOPES:
            source, _, where = _SLOPES[name]
            deviation_in_event = content_design.within_event_deviation(
                rows, source, where
            )
            out[name] = context.slope(name) * deviation_in_event
        elif name in _COUNTS:
            count, applies, _ = _COUNTS[name]
            on = rows[applies].to_numpy() == 1
            n = rows[count].fillna(0.0).to_numpy(dtype=float)
            out[name] = np.where(on, _curve_of(name)(n), 0.0)
        elif name == content_models.HISTORY_KEY:
            lags = rows[list(cc.ARM_REWARD_LAGS)].to_numpy(dtype=float)
            out[name] = lags @ EFFECTS[name](np.asarray(sf.LAGS, dtype=float))
        elif name == content_models.FAMILIARITY_KEY:
            visited = rows[list(cc.ARM_VISIT_LAGS)].to_numpy(dtype=float)
            out[name] = visited @ EFFECTS[name](np.asarray(sf.LAGS, dtype=float))
        elif name in _REW:
            column = cc.REW_X_PLACE[_REW[name]]
            out[name] = EFFECTS[name] * rows[column].to_numpy(dtype=float)
        elif name in _FIRST_VISIT:
            column = cc.FIRST_VISIT[_FIRST_VISIT[name]]
            out[name] = EFFECTS[name] * rows[column].to_numpy(dtype=float)
        elif name in _NEVER:
            column = cc.NEVER_VISITED[_NEVER[name]]
            out[name] = EFFECTS[name] * rows[column].to_numpy(dtype=float)
        elif name in _SURPRISE:
            column = cc.REW_X_PLACE[_SURPRISE[name]]
            out[name] = (
                EFFECTS[name]
                * rows[column].to_numpy(dtype=float)
                * _surprise_value(rows, context.value_center)
            )
        elif name in _RELATIVE_VALUE:
            on = rows[cc.PLACE_COLUMNS[_RELATIVE_VALUE[name]]].to_numpy(dtype=float)
            value = content_design.relative_value(rows) - context.relative_value_center
            out[name] = EFFECTS[name] * on * np.nan_to_num(value)
        elif name == content_models.CURRENT_WELL_KEY:
            arm = rows[cc.ARM].to_numpy(dtype=int)
            current = rows[cc.CUR].to_numpy() == 1
            level = np.array([CURRENT_WELL_LEVELS.get(a, 0.0) for a in ALL_ARMS])
            out[name] = np.where(current, level[arm], 0.0)
    return out


def linear_predictor(
    rows: pd.DataFrame, scenario: Scenario, context: AnimalContext
) -> np.ndarray:
    """The sum of :func:`term_values`, shape ``(n_rows,)``."""
    return np.sum(list(term_values(rows, scenario, context).values()), axis=0)


def _events(rows: pd.DataFrame) -> int:
    """The number of events of rows sorted as the series sorts them (nine
    rows per event, its arms in order).

    Raises
    ------
    ValueError
        If the rows are not nine per event in the arms' order.
    """
    n = len(rows) // len(ALL_ARMS)
    arms = rows[cc.ARM].to_numpy(dtype=int)
    events = rows[cc.UNIT].to_numpy()
    if (
        len(rows) != n * len(ALL_ARMS)
        or not np.array_equal(arms, np.tile(ALL_ARMS, n))
        or not (events.reshape(n, -1) == events[:: len(ALL_ARMS), None]).all()
    ):
        raise ValueError(
            "the rows must be nine per event, events contiguous, arms in order"
        )
    return n


def _softmax(eta: np.ndarray) -> np.ndarray:
    """Each event's shares, shape ``(n_events, 9)``, of ``eta`` (n_rows,)."""
    eta = eta.reshape(-1, len(ALL_ARMS))
    weight = np.exp(eta - eta.max(axis=1, keepdims=True))
    return weight / weight.sum(axis=1, keepdims=True)


def expected_shares(
    sessions: Mapping[SessionKey, pd.DataFrame],
    scenario: Scenario,
    context: AnimalContext,
) -> dict[SessionKey, np.ndarray]:
    """Each session's expected shares, shape ``(n_rows,)``: the softmax of
    :func:`linear_predictor` within each event."""
    out = {}
    for key, rows in sessions.items():
        _events(rows)
        out[key] = _softmax(linear_predictor(rows, scenario, context)).ravel()
    return out


def visit_deviation(rows: pd.DataFrame, *, seed: int, kind: str) -> np.ndarray:
    """The visit's deviation of the arm preferences on one session's rows
    (module docstring): ``v[visit, arm]``, shape ``(n_rows,)``, from the
    session's own stream (the same in every scenario)."""
    key = tuple(str(rows[c].iloc[0]) for c in SESSION_COLUMNS)
    rng = np.random.default_rng([int(seed), _hash(*key), _hash(kind), 2])
    visits, visit = np.unique(rows[cc.VISIT].to_numpy(dtype=float), return_inverse=True)
    v = rng.normal(0.0, VISIT_SD[kind], (visits.size, len(ALL_ARMS)))
    return v[visit, rows[cc.ARM].to_numpy(dtype=int)]


def draw_response(
    sessions: Mapping[SessionKey, pd.DataFrame],
    scenario: Scenario | str,
    *,
    seed: int,
    reference_log_duration: float,
    noise: cn.NoiseParameters | None = None,
    arrival_range_s: float = sf.CLOCK_BASES[cc.ARRIVAL][1],
) -> dict[SessionKey, pd.DataFrame]:
    """One data set: each session's rows with ``arm_fraction`` drawn.

    Parameters
    ----------
    sessions : mapping of (animal, session_date, epoch) to pd.DataFrame
        One animal's rows of one kind (``ContentCohort.kind_rows``), with the
        real shares (read for the baselines only).
    scenario : Scenario or str
        Or a name of :data:`SCENARIOS`.
    seed : int
    reference_log_duration : float
        The cohort's ``L0`` (``ContentCohort.reference_log_duration``): an
        event's duration is ``exp(len + L0)`` (it sets the event's noise).
    noise : NoiseParameters, optional
        ``noise.CALIBRATED_NOISE`` of the kind when None.
    arrival_range_s : float
        The run's arrival range (s; ``VisitRateSettings.arrival_range_s``):
        the planted curves over the time since arrival are flat beyond it.

    Returns
    -------
    dict of (animal, session_date, epoch) to pd.DataFrame
        Copies of the rows, ``arm_fraction`` replaced.
    """
    if isinstance(scenario, str):
        scenario = SCENARIOS[scenario]
    context = animal_context(sessions, seed=seed, arrival_range_s=arrival_range_s)
    noise = noise or cn.CALIBRATED_NOISE[context.kind]
    expected = expected_shares(sessions, scenario, context)
    out = {}
    for key in sorted(sessions):
        rows = sessions[key]
        p = expected[key].reshape(-1, len(ALL_ARMS))
        if VISIT_SD[context.kind] > 0:
            deviation = visit_deviation(rows, seed=seed, kind=context.kind)
            eta = linear_predictor(rows, scenario, context) + deviation
            p = _softmax(eta)
        log_length = rows[cc.LEN].to_numpy(dtype=float)[:: len(ALL_ARMS)]
        duration = np.exp(log_length + reference_log_duration)
        shares = cn.draw_shares(
            p, duration, noise, _session_rng(seed, key, context.kind)
        )
        out[key] = rows.assign(**{cc.RESPONSE: shares.ravel()})
    return out


# --- The truth -----------------------------------------------------------------------


def _mean_where(rows: pd.DataFrame, where: str, values: np.ndarray) -> float:
    on = rows[where].to_numpy() == 1
    return float(values[on].mean()) if on.any() else np.nan


def _expected_place_shares(
    rows: pd.DataFrame, scenario: Scenario, context: AnimalContext
) -> dict[str, float]:
    """Each place's expected share (the planted linear predictor's softmax, no
    visit deviation) averaged over the events of the unit's pooled rows."""
    totals = dict.fromkeys(cc.PLACES, 0.0)
    n = 0
    for _, part in rows.groupby(list(SESSION_COLUMNS), sort=False):
        p = _softmax(linear_predictor(part, scenario, context)).ravel()
        place = part[cc.PLACE].to_numpy()
        for name in cc.PLACES:
            totals[name] += float(p[place == name].sum())
        n += len(part) // len(ALL_ARMS)
    return {name: total / n if n else np.nan for name, total in totals.items()}


def _level_centers(rows: pd.DataFrame) -> dict[str, float]:
    """Each family of ``models.CENTERED_LEVELS`` -> the mean of its 0/1
    variable over the rows' events (their current-arm rows), as
    ``design.unit_rows`` centers it; 0 with none."""
    current = rows[cc.CUR].to_numpy() == 1
    return {
        family: float(rows.loc[current, places["current"][0]].mean())
        if current.any()
        else 0.0
        for family, places in content_models.CENTERED_LEVELS.items()
    }


#: The estimand of each family of ``models.CENTERED_LEVELS`` at a place.
_CENTERED_ESTIMANDS = {
    "rew": "rew:{}",
    "after_patch_switch": "after_patch_switch:{}",
    "after_rule_change": "after_rule_change:{}",
    "first_visit": "first_visit:{}",
}


def _mix(
    values: Mapping[str, Mapping[str, float]], centers: Mapping[str, float], place: str
) -> float:
    """What a place level holds of the 0/1 variables' levels by place at the
    unit's mix: each family's truth on the place (per raw unit) times its
    unit mean (``X L = L (X - m) + m L`` on the place's rows); a level with
    no truth (NaN: no row where it applies) holds nothing. The far trunks
    have no level: their ``m L`` is on the trunk arms' effects
    (``arm:session``) less the near trunk's level (far trunk = trunk - near
    trunk), so the near trunk's level holds its own mix less the far
    trunks'."""
    total = 0.0
    signs = {place: 1.0}
    if place == "near_trunk":
        signs["far_trunk"] = -1.0
    for family, template in _CENTERED_ESTIMANDS.items():
        for at, sign in signs.items():
            level = values[template.format(at)]["per_raw_unit"]
            if np.isfinite(level):
                total += sign * centers[family] * level
    return total


def _unit_truth(
    rows: pd.DataFrame,
    days: Sequence[str],
    scenario: Scenario,
    context: AnimalContext,
    settings: sf.VisitRateSettings,
) -> list[dict]:
    """The truth of one unit (its pooled rows and recording days): one dict
    per reading, name, place, scale and point."""
    planted = set(scenario.planted)
    out: list[dict] = []

    def add(reading, name, values, points=(np.nan,), scale="", place="", **extra):
        for point, value in zip(np.ravel(points), np.ravel(values), strict=True):
            out.append(
                {
                    "reading": reading,
                    "name": name,
                    "place": place,
                    "scale": scale,
                    "point": float(point),
                    "truth": float(value),
                    **extra,
                }
            )

    def remainder(name: str) -> float:
        """The mean over the unit's rows of a centered curve (a part of the
        level the model's curve, centered over the unit, does not hold)."""
        if name not in _BASE_CURVES and name not in planted:
            return 0.0
        return _mean_where(rows, _CENTERED[name][0], _centered(name, rows, context))

    values: dict[str, dict[str, float]] = {}

    def same(estimand: str, value: float) -> None:
        values[estimand] = dict.fromkeys(css.SCALES, value)

    # each place's fitted share over the unit's events: the planted expected
    # shares without the visit deviation (exact only for a kind drawn without
    # one: the deviation's average shift of the softmax has no closed form)
    shares = _expected_place_shares(rows, scenario, context)
    for place, estimand in css.SHARES.items():
        same(estimand, shares[place] if VISIT_SD[context.kind] == 0 else np.nan)
    # the surprise's centering at the unit (the model's) against the animal's
    # (the draw's): a reward level absorbs the difference times the surprise
    unit_center = _value_center(rows)
    current_rows = rows[cc.CUR].to_numpy() == 1
    arrival_at_events = rows.loc[current_rows, cc.ARRIVAL].to_numpy(dtype=float)
    reward_level = {}
    for place in _PLACES:
        rew_key = content_models.REW_KEYS[place]
        curve_key = content_models.REWARD_EFFECT_KEYS[place]
        surprise_key = content_models.SURPRISE_KEYS[place]
        level = float(EFFECTS[rew_key]) if rew_key in planted else 0.0
        if surprise_key in planted:
            level += float(EFFECTS[surprise_key]) * (unit_center - context.value_center)
        reward_level[place] = level
        # rew:<place> is the mean reward effect over the unit's rows with
        # rew:<place> 1: the level plus the unit's mean of the centered curve
        same(f"rew:{place}", level + remainder(curve_key))
        at_events = np.full(arrival_at_events.size, level)
        if curve_key in planted:
            at_events += (
                _on_curve(curve_key, arrival_at_events, context.arrival_range_s)
                - context.curve_center[curve_key]
            )
        same(
            f"{css.REWARD_AT_EVENT_TIMES}:{place}",
            float(at_events.mean()) if at_events.size else np.nan,
        )
        # the leaving contrast: the planted curve at the two times (its
        # centering cancels)
        late, early = _clock_curve(f"leaving:{place}")(
            np.asarray(css.LEAVING_CONTRAST_TIMES_S, dtype=float)
        )
        same(f"{css.LEAVING_CONTRAST}:{place}", float(late - early))
        # the surprise per raw unit of value, and per SD of its column over
        # the unit's rows (every row: the slope's standardization), the
        # column made at the unit's centering as the design makes it
        size = float(EFFECTS[surprise_key]) if surprise_key in planted else 0.0
        column = rows[cc.REW_X_PLACE[place]].to_numpy(dtype=float) * _surprise_value(
            rows, unit_center
        )
        values[f"surprise:{place}"] = {
            "per_row_sd": size * float(column.std()),
            "per_raw_unit": size,
        }
    # the relative value, per raw unit and per SD of its column over the unit's
    # rows; the unit's centering against the draw's moves the place levels
    # (the far trunks' to the near trunk's, as :func:`_mix`)
    relative_center = _relative_value_center(rows)
    relative = np.nan_to_num(content_design.relative_value(rows) - relative_center)
    relative_level = {}
    for place in _PLACES:
        key = content_models.RELATIVE_VALUE_KEYS[place]
        size = float(EFFECTS[key]) if key in planted else 0.0
        column = rows[cc.PLACE_COLUMNS[place]].to_numpy(dtype=float) * relative
        values[f"relative_value:{place}"] = {
            "per_row_sd": size * float(column.std()),
            "per_raw_unit": size,
        }
        relative_level[place] = size * (relative_center - context.relative_value_center)
    relative_level["near_trunk"] -= relative_level["far_trunk"]
    # the value and the two uncertainty slopes; the leaf and the restricted
    # uncertainty slopes are two forms of one effect: with one planted, the
    # other's model is not the planted one, and its slope has no closed form
    # (NaN)
    other_form = {
        content_models.UNCERTAINTY_KEY: content_models.UNCERTAINTY_VISITED_KEY,
        content_models.UNCERTAINTY_VISITED_KEY: content_models.UNCERTAINTY_KEY,
    }
    for estimand, key in (
        ("value_arm", content_models.VALUE_KEY),
        ("uncert_arm", content_models.UNCERTAINTY_KEY),
        ("uncert_visited_arm", content_models.UNCERTAINTY_VISITED_KEY),
    ):
        raw = context.slope(key) if key in planted else 0.0
        if other_form.get(key) in planted:
            raw = np.nan
        unit_sd = _slope_sd([rows], key)
        values[estimand] = {"per_row_sd": raw * unit_sd, "per_raw_unit": raw}
    # joint:evidence's slope: no scenario plants the evidence count
    same("evidence_visited_arm", 0.0)
    # the levels after a change (and before a switch): the mean of the planted
    # curve over the unit's rows where it applies (NaN with none)
    for key, (count, applies, place) in _COUNTS.items():
        on = rows[applies].to_numpy() == 1
        n = rows.loc[on, count].fillna(0.0).to_numpy(dtype=float)
        level = np.nan
        if on.any():
            level = float(_curve_of(key)(n).mean()) if key in planted else 0.0
        estimand = {
            SINCE_PATCH_SWITCH: f"after_patch_switch:{place}",
            SINCE_RULE_CHANGE: f"after_rule_change:{place}",
            UNTIL_PATCH_SWITCH: "before_patch_switch",
        }[count]
        same(estimand, level)
    for place in cc.SWITCH_PLACES:
        key = content_models.FIRST_VISIT_KEYS[place]
        same(f"first_visit:{place}", float(EFFECTS[key]) if key in planted else 0.0)
    # a well never visited has no recency curve, and the place's level holds
    # the curve's remainder on the visited ones (below): it is taken off here
    for place, key in content_models.NEVER_KEYS.items():
        level = float(EFFECTS[key]) if key in planted else 0.0
        same(f"never:{place}", level - remainder(content_models.RECENCY_KEY))
    centers = _level_centers(rows)
    # the coded place levels, each the mean over the days whose copy the fit
    # keeps (the support rule: MIN_UNITS events with a row of the place; all
    # days when none is),
    # each at the unit's mean mix of the 0/1 variables by place (their columns
    # centered on the unit's means, the lead's decision 13 of 2026-12-11:
    # :func:`_mix`)
    day_of = rows["session_date"].astype(str).to_numpy()
    unit_of = rows[cc.UNIT].to_numpy()
    place_of = rows[cc.PLACE].to_numpy()
    place_truth = {}
    for place, estimand in css.PLACE_LEVELS.items():
        kept = [
            d
            for d in days
            if np.unique(unit_of[(place_of == place) & (day_of == d)]).size >= MIN_UNITS
        ] or list(days)
        on_place = sum(
            remainder(n)
            for n in (
                f"arrival:{place}",
                f"leaving:{place}",
                content_models.DRIFT_KEYS[place],
            )
        )
        if place in cc.NEVER_VISITED:
            on_place += remainder(content_models.RECENCY_KEY)
        on_place += _mix(values, centers, place) + relative_level[place]
        by_day = {
            d: PLACE_LEVELS[place] + context.day_deviation[d][place] + on_place
            for d in days
        }
        place_truth[place] = float(np.mean([by_day[d] for d in kept]))
        same(estimand, place_truth[place])
        if len(days) > 1:
            for d, level in by_day.items():
                add("day_levels", estimand, level, day=d)
    # the levels at a typical visit: the planted recency on the place's rows
    # (and the level of a well never visited) against the planted recency and
    # familiarity on the far wells' rows; the curve's remainder cancels
    typical_truth = dict(place_truth)
    recency_key = content_models.RECENCY_KEY
    planted_recency = np.zeros(len(rows))
    if recency_key in planted:
        planted_recency = _centered(recency_key, rows, context)
    far = place_of == cc.REFERENCE_PLACE
    familiar = np.zeros(len(rows))
    if content_models.FAMILIARITY_KEY in planted:
        familiar = rows[list(cc.ARM_VISIT_LAGS)].to_numpy(dtype=float) @ EFFECTS[
            content_models.FAMILIARITY_KEY
        ](np.asarray(sf.LAGS, dtype=float))
    of_far = float((planted_recency + familiar)[far].mean()) if far.any() else 0.0
    for place, column in cc.NEVER_VISITED.items():
        key = content_models.NEVER_KEYS[place]
        never = float(EFFECTS[key]) if key in planted else 0.0
        own = planted_recency + never * rows[column].to_numpy(dtype=float)
        typical_truth[place] = (
            place_truth[place]
            - remainder(recency_key)
            + float(own[place_of == place].mean())
            - of_far
        )
        same(css.PLACE_TYPICAL[place], typical_truth[place])
    for well in WELL_ARMS:
        level = (
            CURRENT_WELL_LEVELS[well]
            if content_models.CURRENT_WELL_KEY in planted
            else 0.0
        )
        same(f"current_well:{well}", level)
    # joint:prev's coefficients (no previous-event effect is planted): the
    # kinds' draws are independent given the model (each kind's own streams,
    # and the visit deviation drawn per kind), so the other kind's previous
    # event carries nothing; within a kind, events of a visit are
    # independent given the model only without a visit deviation
    same(content_models.PREV_OTHER, 0.0)
    same(content_models.PREV_SELF, 0.0 if VISIT_SD[context.kind] == 0 else np.nan)
    missing = set(css.ESTIMANDS) - set(values)
    if missing:
        raise AssertionError(f"no truth for {sorted(missing)}")
    for estimand in css.ESTIMANDS:
        for scale in css.SCALES:
            add("values", estimand, values[estimand][scale], scale=scale)

    for clock, column in (("arrival", cc.ARRIVAL), ("leaving", cc.LEAVING)):
        grid = sf.clock_grid(column, settings)
        for place in _PLACES:
            name = f"{clock}:{place}"
            mean = _mean_where(
                rows,
                cc.PLACE_COLUMNS[place],
                _on_curve(name, _CENTERED[name][1](rows), context.arrival_range_s),
            )
            curve = _on_curve(name, grid, context.arrival_range_s) - mean
            add("clock_curves", column, curve, grid, place=place)
            # a coded place's level plus the curve
            if place in place_truth:
                add(
                    css.PLACE_CLOCK_CURVES,
                    column,
                    typical_truth[place] + curve,
                    grid,
                    place=place,
                )
    grid = sf.clock_grid(cc.ARRIVAL, settings)
    for place in _PLACES:
        key = content_models.REWARD_EFFECT_KEYS[place]
        effect = np.full(grid.size, reward_level[place])
        if key in planted:
            effect += (
                _on_curve(key, grid, context.arrival_range_s)
                - context.curve_center[key]
            )
        add("reward_effect_curves", cc.ARRIVAL, effect, grid, place=place)
    # joint:value-smooth's curve against value 0.5: the planted value slope
    # is a straight line on the value (its event's mean cancels)
    value_grid = np.asarray(sf.VALUE_GRID, dtype=float)
    value_slope = (
        context.slope(content_models.VALUE_KEY)
        if content_models.VALUE_KEY in planted
        else 0.0
    )
    add(
        "value_curves",
        cc.VALUE_ARM,
        value_slope * (value_grid - sf.VALUE_REFERENCE),
        value_grid,
    )
    trials = sf.drift_grid()
    for key, place in content_models.DRIFT_CURVES:
        drift = np.zeros(trials.size)
        if key in planted:
            curve = _curve_of(key)
            drift = curve(trials) - _mean_where(
                rows,
                cc.PLACE_COLUMNS[place],
                curve(rows[cc.TRIAL].to_numpy(dtype=float)),
            )
        add("drift_curves", cc.TRIAL, drift, trials, place=place)
    lags = np.asarray(sf.LAGS, dtype=float)
    history = (
        EFFECTS[content_models.HISTORY_KEY](lags)
        if content_models.HISTORY_KEY in planted
        else np.zeros(lags.size)
    )
    familiar_curve = (
        EFFECTS[content_models.FAMILIARITY_KEY](lags)
        if content_models.FAMILIARITY_KEY in planted
        else np.zeros(lags.size)
    )
    # the recency curve's remainder is a level of the visited wells: on the far
    # wells the familiarity curve holds it at lag 1 (every visited arm has a
    # visit 1 back, a never-visited arm none), on the current and the near well
    # the place levels and ``never:<place>`` (above)
    familiar_curve = familiar_curve + np.where(
        lags == 1.0, remainder(content_models.RECENCY_KEY), 0.0
    )
    far = cc.REFERENCE_PLACE
    add("familiarity_curves", "lag", familiar_curve, lags, place=far)
    add("lag_curves", "lag", history, lags, place=far)
    grid = np.asarray(content_design.RECENCY_GRID, dtype=float)
    recency = np.zeros(grid.size)
    if content_models.RECENCY_KEY in planted:
        curve = _curve_of(content_models.RECENCY_KEY)
        recency = curve(grid) - _mean_where(
            rows,
            cc.WELL_VISITED,
            curve(_CENTERED[content_models.RECENCY_KEY][1](rows)),
        )
    add("recency_curves", "trials_since_last_visit", recency, grid, place=far)
    counts = np.asarray(sf.COUNT_GRID[:-1], dtype=float)
    for key, (count, _, place) in _COUNTS.items():
        total = _curve_of(key)(counts) if key in planted else np.zeros(counts.size)
        add("count_effect_curves", count, total, counts, place=place)
    return out


#: What every truth is the truth of (a column of :func:`truth_table`).
TRUTH_OF = (
    "the planted linear predictor of the model with every planted term, read "
    "at the unit; a place level is the unweighted mean of the planted level "
    "plus the day's deviation over the unit's days whose copy of the level has "
    "the fit's support, at the unit's mean mix of the 0/1 variables by place; a fitted share the planted expected share averaged over "
    "the unit's events (NaN for a kind drawn with a visit deviation)"
)


def truth_table(
    sessions: Mapping[SessionKey, pd.DataFrame],
    scenario: Scenario | str,
    *,
    seed: int,
    settings: sf.VisitRateSettings,
    fit_bys: Sequence[str] = ("animal",),
    context: AnimalContext | None = None,
) -> pd.DataFrame:
    """The planted truth of one animal's data set of one kind, for every
    reading of ``summaries``, per unit of the fit.

    - ``values``: each estimand of ``summaries.ESTIMANDS`` on each scale of
      ``SCALES``. A place level is the UNWEIGHTED mean over the unit's
      recording days of the day's value (the lead's R1: an animal's value is
      the mean of its day values, whatever their sizes), over the days whose
      copy of the level the fit keeps, as the estimate is: those with at least
      ``regression.support.MIN_UNITS`` events (every event has a row of every
      place; every day when no day has them). A day's value is the planted
      level plus the day's deviation, plus the unit's mean of the centered
      curves on the place's rows (the part of the level that the model's
      curves, centered over the unit, do not hold; zero at the animal unit).
      ``share_<place>`` is the planted expected share of the place averaged
      over the unit's events, without the visit deviation (NaN for a kind
      drawn with one). ``rew:<place>`` is the planted level plus the unit's
      mean of the reward-effect curve (planted centered over the animal's
      rows with ``rew:<place>`` 1) over its rows with ``rew:<place>`` 1,
      plus, with the surprise planted, the surprise times the unit's
      centering of the current value less the animal's (zero at the animal
      unit); ``rew_at_event_times:<place>`` the same level plus that centered
      curve, averaged over the unit's events at their own times since arrival
      (each event's current-arm row once). A slope is the planted slope per
      raw unit, and that times the SD over the unit's rows it is scaled on.
      ``uncert_arm`` is NaN when the restricted slope is planted and
      ``uncert_visited_arm`` when the leaf slope is (two forms of one effect:
      the other form's model is not the planted one). A level after a change
      is the mean of its planted curve over the unit's rows where it applies
      (NaN for a unit with none). ``current_well:<well>`` is the planted well
      level (the six sum to zero).
    - ``clock_curves`` (name the clock column, point s), ``drift_curves``
      (name ``TRIAL``), ``recency_curves`` (name ``trials_since_last_visit``,
      point trials): the planted curve less its mean over the unit's rows
      where it applies (each sums to zero there), each with its ``place``.
    - ``place_clock_curves`` (name the clock column, point s, a coded place):
      the place level's truth (of the current patch's wells, at a typical visit)
      plus the ``clock_curves`` truth at each point.
    - ``reward_effect_curves`` (name ``ARRIVAL``, point s, by place): the
      reward level above plus the reward-effect curve centered over the
      animal's rows with ``rew:<place>`` 1.
    - ``value_curves`` (name ``VALUE_ARM``, point the value;
      ``joint:value-smooth``): the planted value slope per raw unit times
      the value less 0.5.
    - ``lag_curves`` (name ``lag``): the planted reward-history curve at
      each lag, the step from an omission to a reward ``k`` visits back.
    - ``familiarity_curves`` (name ``lag``): the planted familiarity curve at
      each lag, on a far well the step from no visit ``k`` back to one (not
      centered, as the model's lag curve is not); at lag 1 plus the unit's
      mean of the planted recency curve (centered over the animal's visited
      rows) over the unit's visited rows, a level of the visited arms that
      the model's recency curve, centered over the unit, does not hold and,
      on the far wells, the familiarity curve's lag 1 does (on the current
      and the near well the place levels hold it, and ``never:<place>`` is
      less by it; zero at the animal unit).
    - ``count_effect_curves`` (name the count column, by place): the level
      plus the curve, the planted curve itself, at each count.
    - ``day_levels`` (name the place level's estimand; ``session_date`` the
      day), for a unit of several days: each day's value above, the truth of
      ``summaries.day_levels``.
    - ``prev_self_arm``, ``prev_other_arm`` (``joint:prev``; no effect of
      the previous event is planted, the covariates are made from the drawn
      shares): ``prev_other_arm`` is 0 for both kinds (the kinds are drawn
      from their own random streams, the visit deviation per kind, so given
      the model they are independent). ``prev_self_arm`` is 0 for a kind
      drawn with no visit deviation (``VISIT_SD`` 0: SWR); for a kind with
      one (No SWR) it is NaN, unknown: the shared deviation makes the events
      of a visit alike, so a POSITIVE ``prev_self_arm`` is expected there,
      of a size with no closed form. Every other reading of ``joint:prev``
      has the truth of ``joint``.

    Parameters
    ----------
    sessions : mapping of (animal, session_date, epoch) to pd.DataFrame
        As :func:`draw_response` takes them.
    scenario : Scenario or str
    seed : int
        The data set's seed (it sets the day deviations).
    settings : VisitRateSettings
        The grids of the readings.
    fit_bys : sequence of {"animal", "day", "session"}
        The units of the fit (default: the animal only, the runner's default).
    context : AnimalContext, optional
        The draw's context, when the truth is of a subset of the rows drawn
        on (the cohort draws on every event and fits those the rate design
        counts): its baselines, day deviations and curve centers are the
        draw's, and the units' readings are those of ``sessions``. Default:
        the context of ``sessions`` (:func:`animal_context`).

    Returns
    -------
    pd.DataFrame
        ``animal``, ``session_date``, ``epoch`` (``""`` for a part the unit
        lacks; for a day level the day), ``fit_by``, ``kind``, ``reading``,
        ``name``, ``place`` (empty for a reading not by place), ``scale``
        (empty for a curve), ``point`` (NaN for a value), ``truth``,
        ``truth_of``.
    """
    if isinstance(scenario, str):
        scenario = SCENARIOS[scenario]
    if context is None:
        context = animal_context(
            sessions, seed=seed, arrival_range_s=settings.arrival_range_s
        )
    elif context.arrival_range_s != settings.arrival_range_s:
        raise ValueError(
            f"the context's arrival range ({context.arrival_range_s} s) is not the "
            f"run's ({settings.arrival_range_s} s)"
        )
    elif (context.animal, context.kind) != (
        _one(sessions, "animal"),
        _one(sessions, cc.KIND),
    ):
        raise ValueError("the context is of another animal or kind")
    parts = []
    for fit_by, keys, pooled, fields in sf.pooled_units(sessions, fit_bys):
        days = sorted({k[1] for k in keys})
        table = pd.DataFrame(_unit_truth(pooled, days, scenario, context, settings))
        table = table.assign(**fields, fit_by=fit_by, kind=context.kind)
        if "day" in table:
            of_day = table["day"].notna().to_numpy()
            table.loc[of_day, "session_date"] = table.loc[of_day, "day"]
        parts.append(table)
    columns = [*SESSION_COLUMNS, "fit_by", "kind", "reading", "name", "place"]
    out = pd.concat(parts, ignore_index=True)[[*columns, "scale", "point", "truth"]]
    return out.assign(truth_of=TRUTH_OF)
