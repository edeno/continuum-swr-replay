"""A simulated response for the content series: each event's nine shares
drawn on the real rows from a planted truth.

Only the response (``arm_fraction``) is drawn. The rows are the series' own
(``content_series.content_rows``: the events, their arms, roles, covariates
and lengths), so the design, the fit and the readings are the series' real
functions. A data set is one animal's sessions of one kind.

THE DRAW (:func:`draw_response`). Each row's linear predictor is::

    baseline[session, arm]
      + ROLE_LEVELS[role] + u[day, role]                (current, previous)
      + LENGTH_SLOPES[kind][role] * len                 (current, previous, trunk)
      + arrival_curve(t_arr) + leaving_curve(t_leave)   (current row)
      + v[visit, arm]                                   (every row)
      + the scenario's planted question terms (:data:`EFFECTS`)

and each event's expected shares are its softmax over the nine arms. The
shares are drawn about them by the calibrated noise
(``content_series_noise.CALIBRATED_NOISE`` of the kind, by event length).

- The baseline of each session and arm is fit-free: the log of the arm's
  mean real share over the session's events in which it is another leaf arm
  or a trunk arm (the roles with no level), floored at
  :data:`BASELINE_FLOOR` (an arm with no such event: the floor's log of
  ``1 / 9``). The real shares give nothing else.
- ``u[day, role]`` is the day-level deviation of the role levels: one Normal
  draw per recording day, kind and role, of SD :data:`ROLE_DAY_SD`.
- The role levels change with the event's ``len`` (the same products the
  length-adjusted variant fits), by :data:`LENGTH_SLOPES`, always planted.
- ``v[visit, arm]`` is the visit's deviation of the arm preferences: one
  Normal draw per visit and arm, of SD :data:`VISIT_SD` of the kind, shared
  by the visit's events (77 to 81 % of the real events share their visit with
  another), always planted. It is not in the model, and its mean is zero:
  it is part of the noise the validation's coverage measures (it also
  shrinks the fitted values a little toward zero, as an unmodeled random
  effect does in a logit).
- Each curve is planted on the series' axis with its value held flat
  beyond the basis range (as the model's basis is), and centered over the
  animal's rows where it applies (so that at the animal unit a role level's
  truth is its planted level plus the mean of the day deviations).
- A slope is planted on its column's deviation within the event
  (``content_series.within_event_deviation``: each leaf row less the mean of
  its event's leaf rows with a value; 0 on a trunk row and on a leaf row
  without a value), per SD of that deviation over the animal's leaf rows,
  ``size / SD * deviation``, as the model reads it.

THE RANDOM STREAMS: the day deviations from the seed, the animal, the day and
the kind; each session's visit deviations and its draws from the seed, the
session and the kind (two streams). None
depends on the scenario, so two scenarios' data sets share their day
deviations and their random numbers (common random numbers).

THE TRUTH (:func:`truth_table`): one row for every reading of
``content_series_statistics`` (each estimand on each scale; each curve at
each point of its grid), per unit of the fit, in the reading's units. It is
the truth of the model with every planted term (in a model without one of
them, another term may take a part of its effect). A reading of a term over
an event-level covariate on the rows where the length term is planted has a
truth for the length-adjusted variant only (:data:`ON_THE_LENGTH_ROWS`).

Where each value comes from:

- :data:`ROLE_DAY_SD`: measured on the real event-arm table, model-free
  (``.claude/research/2026-12-01-content-series-validation/
  calibrate_content_noise.py``, ``role_day_sd.json``): per animal, the
  variance over recording days of the log ratio of the day's mean share on
  the current (previous) arm to its mean share on another leaf arm, less the
  mean bootstrap sampling variance of a day's ratio; the mean over the five
  animals; its root.
- :data:`LENGTH_SLOPES` and :data:`VISIT_SD`: measured model-free on the same
  table by the same command (``length_slopes.json``: per kind, in ten length
  deciles, the log of the mean share of the current arm, of the previous arm
  and of a trunk arm over that of another leaf arm, its slope over ``len``,
  weighted by the bins' events; ``visit_sd.json``: the SD whose draw gives
  the real share of successive events of one visit with their largest share
  on the same arm, pooled over the animals).
- :data:`ROLE_LEVELS`, the clock curves and the sizes of :data:`EFFECTS`:
  stated by the author, of plausible size (a log share ratio of 0.3 for each
  question term); none is an estimate of the real data.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.sessions import SessionKey
from continuum_swr_replay.analysis.regression.support import MIN_UNITS
from continuum_swr_replay.data_loaders.constants import ALL_ARMS
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS, unit_key

from .. import series_form as sf
from . import content_series as cs
from . import content_series_noise as cn
from . import content_series_statistics as css

__all__ = [
    "ANY_VARIANT",
    "BASELINE_FLOOR",
    "LENGTH_SLOPES",
    "ON_THE_LENGTH_ROWS",
    "VARIANTS",
    "VISIT_SD",
    "REWARD_CURVE_TAU_S",
    "visit_deviation",
    "EFFECTS",
    "MODERATE",
    "ROLE_DAY_SD",
    "ROLE_LEVELS",
    "SCENARIOS",
    "AnimalContext",
    "Scenario",
    "animal_context",
    "arrival_curve",
    "draw_response",
    "expected_shares",
    "leaving_curve",
    "linear_predictor",
    "TRUTH_OF",
    "term_values",
    "truth_table",
]

# --- The base ------------------------------------------------------------------------

#: The planted role levels against another leaf arm (log share ratio).
ROLE_LEVELS: dict[str, float] = {"current": 1.0, "previous": 0.5}

#: The SD of the day-level deviation of each role level, per kind (module
#: docstring; ``role_day_sd.json`` of 2026-12-01, ``pooled_day_sd``).
ROLE_DAY_SD: dict[str, dict[str, float]] = {
    "SWR": {"current": 0.335, "previous": 0.192},
    "No SWR": {"current": 0.282, "previous": 0.291},
}

#: The change of each role level with ``len`` (log share ratio per unit of
#: log duration), per kind: the role's level on a row is ``ROLE_LEVELS[role]
#: + LENGTH_SLOPES[kind][role] * len`` (the trunk's, against another leaf
#: arm, has no level of its own). Measured model-free on the real table
#: (module docstring).
LENGTH_SLOPES: dict[str, dict[str, float]] = {
    "SWR": {"current": -0.858, "previous": -0.328, "trunk": -0.174},
    "No SWR": {"current": -0.351, "previous": -0.238, "trunk": -0.657},
}

#: The SD of the visit's deviation of the arm preferences (log share ratio),
#: per kind: ``u[visit, arm] ~ Normal(0, VISIT_SD**2)``, one per visit and
#: arm, added to every event of the visit (module docstring). For SWR events
#: it is 0: successive SWR events of one visit put their largest share on the
#: same arm LESS often than independent draws do (0.141 real against 0.167
#: drawn with no deviation), which no deviation shared by the visit gives.
VISIT_SD: dict[str, float] = {"SWR": 0.0, "No SWR": 0.582}

#: The two variants a truth is of: the models without the length terms
#: (their role levels are averaged over the events' own lengths) and the
#: length-adjusted ones (read at ``len = 0``); ``ANY_VARIANT`` for a reading
#: the length terms do not change.
VARIANTS: tuple[str, str] = ("unadjusted", "length_adjusted")
ANY_VARIANT = "any"

#: The readings of a term over an event-level covariate on the rows where
#: the length term is planted (the current, previous or trunk arm's), by
#: reading (``values``: the estimands; None: every name of the reading).
#: Wherever ``len`` differs along that covariate (with the reward, along the
#: clocks, over the session), a model without the length terms gives such a
#: term a part of the planted length term, and that part has no closed form:
#: the softmax is not linear, and the length terms of the other roles move
#: the event's normalization too. In a data set with ``len`` 0.6 longer after
#: the pump and a current slope of -0.86, C3's ``rew:cur`` is -0.02 for a
#: planted 0.3 (the expected shares as the response), where the role's slope
#: times the difference of the mean ``len`` predicts -0.21. Their planted
#: value is the truth of the length-adjusted variant; the unadjusted
#: variant's is not known (NaN).
ON_THE_LENGTH_ROWS: dict[str, frozenset[str] | None] = {
    "values": frozenset(
        {
            "rew:cur",
            css.REWARD_AT_EVENT_TIMES,
            "after_patch_switch",
            "after_rule_change",
        }
    ),
    "clock_curves": None,
    "reward_effect_curves": None,
    "drift_curves": None,
    "count_effect_curves": None,
}

#: The floor of a baseline's mean share.
BASELINE_FLOOR = 1e-3


def arrival_curve(t: np.ndarray) -> np.ndarray:
    """The current arm's planted curve over time since the first poke-in
    (s): a rise from -0.5 at the poke-in to 0."""
    return -0.5 * np.exp(-np.asarray(t, dtype=float) / 1.0)


def leaving_curve(t: np.ndarray) -> np.ndarray:
    """The current arm's planted curve over time until the final poke-out
    (s): a fall to -0.4 at the poke-out."""
    return -0.4 * np.exp(-np.asarray(t, dtype=float) / 0.5)


# --- The questions -------------------------------------------------------------------

#: The size of every planted question term: a log share ratio of 0.3 (per SD
#: of the animal's leaf rows for a slope; at the curve's largest point for a
#: curve).
MODERATE = 0.3


def _history(lag: np.ndarray) -> np.ndarray:
    """Per lag (1 the arm's last earlier visit): a reward against an omission
    there; an arm is represented less after it paid, fading over its visits."""
    return -MODERATE * np.exp(-(np.asarray(lag, dtype=float) - 1.0) / 2.0)


def _familiarity(lag: np.ndarray) -> np.ndarray:
    """Per lag (1 the arm's last earlier visit), on another leaf arm: that
    visit exists against not; an arm visited recently is represented more,
    +0.3 at lag 1 fading over its visits (the author's size)."""
    return MODERATE * np.exp(-(np.asarray(lag, dtype=float) - 1.0) / 3.0)


def _recency(trials: np.ndarray) -> np.ndarray:
    """Over the trials since another leaf arm's last visit, on the visited
    other leaf arms only (decision C11): a rise to 0.3."""
    return MODERATE * (1.0 - np.exp(-(np.asarray(trials, dtype=float) - 1.0) / 10.0))


#: The time constant (s) of the planted reward-effect curve's fall.
REWARD_CURVE_TAU_S = 3.0


def _reward_curve(t: np.ndarray) -> np.ndarray:
    """Over the time since arrival (s), on the current arm's rows with
    ``rew:cur`` 1: the reward effect is larger early in the visit, 0.3 above
    its late value at the poke-in, fading with a time constant of
    :data:`REWARD_CURVE_TAU_S`. Planted centered over the animal's rows with
    ``rew:cur`` 1 (as the model's curve), so the planted ``rew:cur`` level
    stays the mean reward effect over those rows."""
    return MODERATE * np.exp(-np.asarray(t, dtype=float) / REWARD_CURVE_TAU_S)


def _drift(trial: np.ndarray) -> np.ndarray:
    """Over the visit's place in the session: the current arm's share falls
    by 0.3."""
    return -MODERATE * (1.0 - np.exp(-np.asarray(trial, dtype=float) / 60.0))


def _patch_switch(n: np.ndarray) -> np.ndarray:
    """Over the visits since the patch entry: the arms of the patch just left
    are represented more, fading in about three visits."""
    return MODERATE * np.exp(-np.asarray(n, dtype=float) / 3.0)


def _rule_change(n: np.ndarray) -> np.ndarray:
    """Over the trials since the rule changed: the current arm is represented
    less, fading in about five trials."""
    return -MODERATE * np.exp(-np.asarray(n, dtype=float) / 5.0)


#: Each planted question term, by its key in ``content_series.TERMS``: a
#: level (``rew:cur``; the reward-effect curve over time since arrival is
#: added to it), a slope per SD of the animal's leaf
#: rows (value, uncertainty) or a curve.
EFFECTS: dict[str, float | Callable[[np.ndarray], np.ndarray]] = {
    cs.REW_X_CUR_KEY: MODERATE,
    cs.REWARD_EFFECT_KEY: _reward_curve,
    cs.FAMILIARITY_KEY: _familiarity,
    cs.HISTORY_KEY: _history,
    cs.VALUE_KEY: -MODERATE,
    cs.RECENCY_KEY: _recency,
    cs.DRIFT_KEY: _drift,
    cs.UNCERTAINTY_KEY: MODERATE,
    cs.PATCH_SWITCH_KEY: _patch_switch,
    cs.RULE_CHANGE_KEY: _rule_change,
}

#: Each count curve: its key, count column, where it applies.
_COUNTS = {
    cs.PATCH_SWITCH_KEY: (cs.SINCE_PATCH_SWITCH, cs.PATCH_SWITCH_APPLIES),
    cs.RULE_CHANGE_KEY: (cs.SINCE_RULE_CHANGE, cs.RULE_CHANGE_APPLIES),
}
#: The slopes: their key and column.
_SLOPES = {cs.VALUE_KEY: cs.VALUE_ARM, cs.UNCERTAINTY_KEY: cs.UNCERT_ARM}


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


#: The scenarios by name.
SCENARIOS: dict[str, Scenario] = {
    "nothing": Scenario(
        (),
        "the baselines, the role levels with their day deviations and the "
        "visit time course only; every question term and the familiarity "
        "curve zero",
    ),
    "every_effect": Scenario(tuple(EFFECTS), "every term of the model table"),
    "familiarity_only": Scenario(
        (cs.FAMILIARITY_KEY,),
        "the familiarity curve alone: do the recency curve, the patch-switch "
        "curve, the uncertainty slope, the history curve or the value slope "
        "show an effect that is not there?",
    ),
    "recency_only": Scenario(
        (cs.RECENCY_KEY,),
        "the recency curve alone: do the familiarity or the patch-switch curve "
        "show an effect that is not there?",
    ),
    "patch_switch_only": Scenario(
        (cs.PATCH_SWITCH_KEY,),
        "the patch-switch curve alone: does the recency curve or the previous "
        "arm's level show an effect that is not there?",
    ),
    "history_only": Scenario(
        (cs.HISTORY_KEY,),
        "the reward-history curve alone: which of history and value does each "
        "model credit?",
    ),
    "value_only": Scenario(
        (cs.VALUE_KEY,),
        "the value slope alone: which of history and value does each model credit?",
    ),
    "reward_curve_only": Scenario(
        (cs.REWARD_EFFECT_KEY,),
        "the reward-effect curve alone, centered (the reward level zero): does "
        "the curve show its fall, the reward level stay at zero, and the "
        "arrival curve take none of it?",
    ),
}

# --- The animal's context ------------------------------------------------------------


def _clip(values: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip(np.asarray(values, dtype=float), lo, hi)


def _arrival(t: np.ndarray) -> np.ndarray:
    return arrival_curve(_clip(t, *sf.CLOCK_BASES[cs.ARRIVAL][:2]))


def _leaving(t: np.ndarray) -> np.ndarray:
    return leaving_curve(_clip(t, *sf.CLOCK_BASES[cs.LEAVING][:2]))


def _curve_of(key: str) -> Callable[[np.ndarray], np.ndarray]:
    """A planted curve on its raw axis, flat beyond the basis range."""
    if key == cs.DRIFT_KEY:
        return lambda x: EFFECTS[key](_clip(x, *sf.DRIFT_BASIS[:2]))
    if key == cs.REWARD_EFFECT_KEY:
        return lambda x: EFFECTS[key](_clip(x, *sf.CLOCK_BASES[cs.ARRIVAL][:2]))
    if key == cs.RECENCY_KEY:
        return lambda x: EFFECTS[key](_clip(x, *cs.RECENCY_TRIALS))
    if key in _COUNTS:
        count = _COUNTS[key][0]
        return lambda x: EFFECTS[key](_clip(x, *sf.COUNT_BASES[count][:2]))
    raise ValueError(f"{key} is not a curve over one covariate")


#: The centered curves: name -> (the row mask's column, the raw value of a
#: row, the curve). Each is centered over the animal's rows where it applies,
#: as the model's curve sums to zero over the unit's.
_CENTERED: dict[str, tuple[str, Callable[[pd.DataFrame], np.ndarray], Callable]] = {
    "arrival": (cs.CUR, lambda r: r[cs.ARRIVAL].to_numpy(dtype=float), _arrival),
    "leaving": (cs.CUR, lambda r: r[cs.LEAVING].to_numpy(dtype=float), _leaving),
    cs.REWARD_EFFECT_KEY: (
        cs.REW_X_CUR,
        lambda r: r[cs.ARRIVAL].to_numpy(dtype=float),
        _curve_of(cs.REWARD_EFFECT_KEY),
    ),
    cs.DRIFT_KEY: (
        cs.CUR,
        lambda r: r[cs.TRIAL].to_numpy(dtype=float),
        _curve_of(cs.DRIFT_KEY),
    ),
    # the visited other leaf arms only (decision C11)
    cs.RECENCY_KEY: (
        cs.OTH_VISITED,
        lambda r: np.exp(r[cs.SINCE_VISIT].to_numpy(dtype=float)),
        _curve_of(cs.RECENCY_KEY),
    ),
}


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
        Recording day -> role -> the day's deviation of the role level.
    slope_sd : dict of str to float
        Each slope's column -> the SD (``ddof = 0``) of its deviation within
        the event over the animal's leaf rows.
    curve_center : dict of str to float
        Each centered curve (:data:`_CENTERED`) -> its mean over the
        animal's rows where it applies.
    """

    animal: str
    kind: str
    baselines: dict
    day_deviation: dict
    slope_sd: dict
    curve_center: dict

    def slope(self, key: str) -> float:
        """A planted slope per raw unit of its column."""
        return float(EFFECTS[key]) / self.slope_sd[_SLOPES[key]]


def _hash(*parts: str) -> int:
    return zlib.crc32("/".join(parts).encode())


def _day_rng(seed: int, animal: str, day: str, kind: str) -> np.random.Generator:
    return np.random.default_rng([int(seed), _hash(animal, day), _hash(kind), 0])


def _session_rng(seed: int, key: SessionKey, kind: str) -> np.random.Generator:
    return np.random.default_rng([int(seed), _hash(*key), _hash(kind), 1])


def _baselines(rows: pd.DataFrame) -> np.ndarray:
    """One session's arm baselines (module docstring), shape (9,)."""
    free = rows[cs.ROLE].isin((cs.REFERENCE_ROLE, "trunk")).to_numpy()
    means = rows.loc[free].groupby(cs.ARM)[cs.RESPONSE].mean()
    share = np.full(len(ALL_ARMS), 1.0 / len(ALL_ARMS))
    share[means.index.to_numpy(dtype=int)] = means.to_numpy()
    return np.log(np.maximum(share, BASELINE_FLOOR))


def _one(sessions: Mapping[SessionKey, pd.DataFrame], column: str) -> str:
    values = {str(v) for rows in sessions.values() for v in rows[column].unique()}
    if len(values) != 1:
        raise ValueError(f"the sessions must be of one {column}: {sorted(values)}")
    return values.pop()


def _leaf_sd(sessions: Sequence[pd.DataFrame], column: str) -> float:
    """The SD (``ddof = 0``) over the leaf rows of the sessions of the
    column's deviation within the event (``content_series.unit_rows``)."""
    on_leaf = [
        cs.within_event_deviation(rows, column)[rows[cs.LEAF].to_numpy() == 1]
        for rows in sessions
    ]
    on_leaf = np.concatenate(on_leaf) if on_leaf else np.array([])
    return float(on_leaf.std()) if on_leaf.size else np.nan


def animal_context(
    sessions: Mapping[SessionKey, pd.DataFrame], *, seed: int
) -> AnimalContext:
    """The :class:`AnimalContext` of one animal's sessions of one kind.

    Parameters
    ----------
    sessions : mapping of (animal, session_date, epoch) to pd.DataFrame
        The series' rows (``ContentCohort.kind_rows``), with their real
        shares (read for the baselines only).
    seed : int

    Raises
    ------
    ValueError
        If the sessions hold more than one animal or kind.
    """
    animal = _one(sessions, "animal")
    kind = _one(sessions, cs.KIND)
    pooled = pd.concat(list(sessions.values()), ignore_index=True)
    days = sorted({key[1] for key in sessions})
    deviation = {}
    for day in days:
        z = _day_rng(seed, animal, day, kind).standard_normal(2)
        deviation[day] = {
            role: float(z[j] * ROLE_DAY_SD[kind][role])
            for j, role in enumerate(("current", "previous"))
        }
    sd = {c: _leaf_sd(list(sessions.values()), c) for c in _SLOPES.values()}
    curve_center = {}
    for name, (where, raw, curve) in _CENTERED.items():
        on = pooled[where].to_numpy() == 1
        curve_center[name] = (
            float(curve(raw(pooled.loc[on])).mean()) if on.any() else 0.0
        )
    return AnimalContext(
        animal,
        kind,
        {key: _baselines(rows) for key, rows in sessions.items()},
        deviation,
        sd,
        curve_center,
    )


# --- The linear predictor ------------------------------------------------------------


def _centered(name: str, rows: pd.DataFrame, context: AnimalContext) -> np.ndarray:
    """A centered curve on the rows where it applies, 0 elsewhere."""
    where, raw, curve = _CENTERED[name]
    on = rows[where].to_numpy() == 1
    out = np.zeros(len(rows))
    out[on] = curve(raw(rows.loc[on])) - context.curve_center[name]
    return out


def term_values(
    rows: pd.DataFrame, scenario: Scenario, context: AnimalContext
) -> dict[str, np.ndarray]:
    """Each part of the linear predictor on one session's rows (module
    docstring), by name: ``baseline``, ``role``, ``length``, ``day``,
    ``arrival``, ``leaving`` and each planted key (the visit's deviation is
    drawn in :func:`draw_response`), shape ``(n_rows,)`` each."""
    key = tuple(str(rows[c].iloc[0]) for c in SESSION_COLUMNS)
    role = rows[cs.ROLE].to_numpy()
    deviation = context.day_deviation[key[1]]
    out = {
        "baseline": context.baselines[key][rows[cs.ARM].to_numpy(dtype=int)],
        "role": sum(ROLE_LEVELS[r] * (role == r) for r in ROLE_LEVELS),
        "length": rows[cs.LEN].to_numpy(dtype=float)
        * sum(
            LENGTH_SLOPES[context.kind][r] * (role == r)
            for r in LENGTH_SLOPES[context.kind]
        ),
        "day": sum(deviation[r] * (role == r) for r in ROLE_LEVELS),
        "arrival": _centered("arrival", rows, context),
        "leaving": _centered("leaving", rows, context),
    }
    for name in scenario.planted:
        if name in _CENTERED:
            out[name] = _centered(name, rows, context)
        elif name in _SLOPES:
            deviation = cs.within_event_deviation(rows, _SLOPES[name])
            out[name] = context.slope(name) * deviation
        elif name in _COUNTS:
            count, applies = _COUNTS[name]
            on = rows[applies].to_numpy() == 1
            n = rows[count].fillna(0.0).to_numpy(dtype=float)
            out[name] = np.where(on, _curve_of(name)(n), 0.0)
        elif name == cs.HISTORY_KEY:
            lags = rows[list(cs.ARM_REWARD_LAGS)].to_numpy(dtype=float)
            out[name] = lags @ EFFECTS[name](np.asarray(sf.LAGS, dtype=float))
        elif name == cs.REW_X_CUR_KEY:
            out[name] = EFFECTS[name] * rows[cs.REW_X_CUR].to_numpy(dtype=float)
        elif name == cs.FAMILIARITY_KEY:
            visited = rows[list(cs.ARM_VISIT_LAGS)].to_numpy(dtype=float)
            out[name] = visited @ EFFECTS[name](np.asarray(sf.LAGS, dtype=float))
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
    arms = rows[cs.ARM].to_numpy(dtype=int)
    events = rows[cs.UNIT].to_numpy()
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
    visits, visit = np.unique(rows[cs.VISIT].to_numpy(dtype=float), return_inverse=True)
    v = rng.normal(0.0, VISIT_SD[kind], (visits.size, len(ALL_ARMS)))
    return v[visit, rows[cs.ARM].to_numpy(dtype=int)]


def draw_response(
    sessions: Mapping[SessionKey, pd.DataFrame],
    scenario: Scenario | str,
    *,
    seed: int,
    reference_log_duration: float,
    noise: cn.NoiseParameters | None = None,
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
        event's duration is ``exp(len + L0)``.
    noise : NoiseParameters, optional
        ``content_series_noise.CALIBRATED_NOISE`` of the kind when None.

    Returns
    -------
    dict of (animal, session_date, epoch) to pd.DataFrame
        Copies of the rows, ``arm_fraction`` replaced.
    """
    if isinstance(scenario, str):
        scenario = SCENARIOS[scenario]
    context = animal_context(sessions, seed=seed)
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
        log_length = rows[cs.LEN].to_numpy(dtype=float)[:: len(ALL_ARMS)]
        duration = np.exp(log_length + reference_log_duration)
        shares = cn.draw_shares(
            p, duration, noise, _session_rng(seed, key, context.kind)
        )
        out[key] = rows.assign(**{cs.RESPONSE: shares.ravel()})
    return out


# --- The truth -----------------------------------------------------------------------


def _mean_where(rows: pd.DataFrame, where: str, values: np.ndarray) -> float:
    on = rows[where].to_numpy() == 1
    return float(values[on].mean()) if on.any() else np.nan


def _unit_truth(
    rows: pd.DataFrame,
    days: Sequence[str],
    scenario: Scenario,
    context: AnimalContext,
    settings: sf.VisitRateSettings,
) -> list[dict]:
    """The truth of one unit (its pooled rows and recording days): one dict
    per reading, name, scale and point."""
    planted = set(scenario.planted)
    out: list[dict] = []

    def add(reading, name, values, points=(np.nan,), scale="", **extra):
        for point, value in zip(np.ravel(points), np.ravel(values), strict=True):
            out.append(
                {
                    "reading": reading,
                    "name": name,
                    "scale": scale,
                    "point": float(point),
                    "truth": float(value),
                    "variant": ANY_VARIANT,
                    **extra,
                }
            )

    def add_on_length_rows(reading, name, values, points=(np.nan,), scale=""):
        """A reading of a term on the length rows over an event-level
        covariate (:data:`ON_THE_LENGTH_ROWS`): its planted value is the
        truth of the length-adjusted variant; the unadjusted variant's is
        not known (NaN)."""
        add(reading, name, values, points, scale, variant=VARIANTS[1])
        add(
            reading,
            name,
            np.full(np.size(values), np.nan),
            points,
            scale,
            variant=VARIANTS[0],
        )

    def remainder(name: str) -> float:
        """The mean over the unit's rows of a centered curve (a part of the
        level the model's curve, centered over the unit, does not hold)."""
        if name not in ("arrival", "leaving") and name not in planted:
            return 0.0
        return _mean_where(rows, _CENTERED[name][0], _centered(name, rows, context))

    on_cur = sum(remainder(n) for n in ("arrival", "leaving", cs.DRIFT_KEY))
    # the recency curve's remainder is a level of the visited other arms:
    # the familiarity curve holds it at lag 1 (every visited arm has a visit
    # 1 back, a never-visited arm none), not the role levels
    on_visited = remainder(cs.RECENCY_KEY)
    values: dict[str, dict[str, float]] = {}
    role = rows[cs.ROLE].to_numpy()
    day_of = rows["session_date"].astype(str).to_numpy()
    length = rows[cs.LEN].to_numpy(dtype=float)
    unit_of = rows[cs.UNIT].to_numpy()
    for name in ROLE_LEVELS:
        remainder_of_role = on_cur if name == "current" else 0.0
        slope = LENGTH_SLOPES[context.kind][name]
        # the days whose copy of the level the fit keeps (the support rule:
        # MIN_UNITS events with a row of the role; all days when none is)
        kept = [
            d
            for d in days
            if np.unique(unit_of[(role == name) & (day_of == d)]).size >= MIN_UNITS
        ] or list(days)
        for variant in VARIANTS:
            by_day = {}
            for d in days:
                level = ROLE_LEVELS[name] + context.day_deviation[d][name]
                on = (role == name) & (day_of == d)
                if variant == VARIANTS[0] and on.any():
                    level += slope * float(length[on].mean())
                by_day[d] = level + remainder_of_role
            for scale in css.SCALES:
                add(
                    "values",
                    f"role_{name}",
                    np.mean([by_day[d] for d in kept]),
                    scale=scale,
                    variant=variant,
                )
            if len(days) > 1:
                for d, level in by_day.items():
                    add("day_levels", f"role_{name}", level, variant=variant, day=d)
    reward_level = (
        float(EFFECTS[cs.REW_X_CUR_KEY]) if cs.REW_X_CUR_KEY in planted else 0.0
    )
    # rew:cur is the mean reward effect over the unit's rows with rew:cur 1:
    # the planted level plus the unit's mean of the curve centered over the
    # animal's rows (zero at the animal)
    values["rew:cur"] = dict.fromkeys(
        css.SCALES, reward_level + remainder(cs.REWARD_EFFECT_KEY)
    )
    # the reward effect at each event's time since arrival, averaged over the
    # unit's events (each event's current-arm row once)
    current_rows = rows[cs.CUR].to_numpy() == 1
    at_events = np.full(int(current_rows.sum()), reward_level)
    if cs.REWARD_EFFECT_KEY in planted:
        curve = _CENTERED[cs.REWARD_EFFECT_KEY][2]
        at_events += curve(rows.loc[current_rows, cs.ARRIVAL].to_numpy(dtype=float))
        at_events -= context.curve_center[cs.REWARD_EFFECT_KEY]
    values[css.REWARD_AT_EVENT_TIMES] = dict.fromkeys(
        css.SCALES, float(at_events.mean()) if at_events.size else np.nan
    )
    for estimand, key in (
        ("value_arm", cs.VALUE_KEY),
        ("uncert_arm", cs.UNCERTAINTY_KEY),
    ):
        raw = context.slope(key) if key in planted else 0.0
        unit_sd = _leaf_sd([rows], _SLOPES[key])
        values[estimand] = {"per_row_sd": raw * unit_sd, "per_raw_unit": raw}
    # joint:unc-visited's slope on the visited other leaf arms: zero with no
    # uncertainty planted; with the slope planted on every leaf row, the
    # restricted model is not the planted one and its slope has no closed
    # form (NaN)
    restricted = np.nan if cs.UNCERTAINTY_KEY in planted else 0.0
    values["uncert_visited_arm"] = dict.fromkeys(css.SCALES, restricted)
    for estimand, key in (
        ("after_patch_switch", cs.PATCH_SWITCH_KEY),
        ("after_rule_change", cs.RULE_CHANGE_KEY),
    ):
        count, applies = _COUNTS[key]
        on = rows[applies].to_numpy() == 1
        n = rows.loc[on, count].fillna(0.0).to_numpy(dtype=float)
        level = np.nan
        if on.any():
            level = float(_curve_of(key)(n).mean()) if key in planted else 0.0
        values[estimand] = dict.fromkeys(css.SCALES, level)
    # joint:prev's coefficients (no previous-event effect is planted): the
    # kinds' draws are independent given the model (each kind's own streams,
    # and the visit deviation drawn per kind), so the other kind's previous
    # event carries nothing; within a kind, events of a visit are
    # independent given the model only without a visit deviation
    values[cs.PREV_OTHER] = dict.fromkeys(css.SCALES, 0.0)
    values[cs.PREV_SELF] = dict.fromkeys(
        css.SCALES, 0.0 if VISIT_SD[context.kind] == 0 else np.nan
    )
    for estimand in css.ESTIMANDS:
        if estimand in ("role_current", "role_previous"):
            continue
        on_length_rows = estimand in ON_THE_LENGTH_ROWS["values"]
        for scale in css.SCALES:
            (add_on_length_rows if on_length_rows else add)(
                "values", estimand, values[estimand][scale], scale=scale
            )

    for clock, name, curve in (
        (cs.ARRIVAL, "arrival", _arrival),
        (cs.LEAVING, "leaving", _leaving),
    ):
        grid = sf.clock_grid(clock, settings)
        mean = _mean_where(rows, cs.CUR, curve(_CENTERED[name][1](rows)))
        add_on_length_rows("clock_curves", clock, curve(grid) - mean, grid)
    grid = sf.clock_grid(cs.ARRIVAL, settings)
    effect = np.full(grid.size, reward_level)
    if cs.REWARD_EFFECT_KEY in planted:
        curve = _CENTERED[cs.REWARD_EFFECT_KEY][2]
        effect += curve(grid) - context.curve_center[cs.REWARD_EFFECT_KEY]
    add_on_length_rows("reward_effect_curves", cs.ARRIVAL, effect, grid)
    trials = sf.drift_grid()
    drift = np.zeros(trials.size)
    if cs.DRIFT_KEY in planted:
        curve = _curve_of(cs.DRIFT_KEY)
        drift = curve(trials) - _mean_where(
            rows, cs.CUR, curve(rows[cs.TRIAL].to_numpy(dtype=float))
        )
    add_on_length_rows("drift_curves", cs.TRIAL, drift, trials)
    lags = np.asarray(sf.LAGS, dtype=float)
    history = (
        EFFECTS[cs.HISTORY_KEY](lags)
        if cs.HISTORY_KEY in planted
        else np.zeros(lags.size)
    )
    familiar = (
        EFFECTS[cs.FAMILIARITY_KEY](lags)
        if cs.FAMILIARITY_KEY in planted
        else np.zeros(lags.size)
    )
    familiar = familiar + np.where(lags == 1.0, on_visited, 0.0)
    add("familiarity_curves", "lag", familiar, lags)
    add("lag_curves", "lag", history, lags)
    grid = np.asarray(css.RECENCY_GRID, dtype=float)
    recency = np.zeros(grid.size)
    if cs.RECENCY_KEY in planted:
        curve = _curve_of(cs.RECENCY_KEY)
        recency = curve(grid) - _mean_where(
            rows, cs.OTH_VISITED, curve(_CENTERED[cs.RECENCY_KEY][1](rows))
        )
    add("recency_curves", "trials_since_last_visit", recency, grid)
    counts = np.asarray(sf.COUNT_GRID[:-1], dtype=float)
    for key, (count, _) in _COUNTS.items():
        total = _curve_of(key)(counts) if key in planted else np.zeros(counts.size)
        add_on_length_rows("count_effect_curves", count, total, counts)
    return out


#: What every truth is the truth of (a column of :func:`truth_table`).
TRUTH_OF = (
    "the planted linear predictor of the model with every planted term, read "
    "at the unit; a role level is the unweighted mean of the planted level "
    "plus the day's deviation (unadjusted models: plus the length slope times "
    "the day's mean len of the role) over the unit's days whose copy of the "
    "level has the fit's support; a reading of a term over an event-level "
    "covariate on the rows of the length term has none for the unadjusted "
    "models (NaN)"
)


def truth_table(
    sessions: Mapping[SessionKey, pd.DataFrame],
    scenario: Scenario | str,
    *,
    seed: int,
    settings: sf.VisitRateSettings,
    fit_bys: Sequence[str] = ("animal", "day"),
    context: AnimalContext | None = None,
) -> pd.DataFrame:
    """The planted truth of one animal's data set of one kind, for every
    reading of ``content_series_statistics``, per unit of the fit.

    - ``values``: each estimand of ``content_series_statistics.ESTIMANDS``
      on each scale of ``SCALES``. A role level is the UNWEIGHTED mean over
      the unit's recording days of the day's value (the lead's R1: an
      animal's value is the mean of its day values, whatever their sizes),
      over the days whose copy of the level the fit keeps, as the estimate
      is: those with at least ``regression.support.MIN_UNITS`` events with a
      row of the role (every day when no day has them).
      A day's value is the planted level plus the day's deviation, plus the
      unit's mean of the centered curves on the current row (for
      ``role_current``; the part of the level that the model's curves,
      centered over the unit, do not hold; zero at the animal unit); and,
      for the models without the length terms (``variant`` "unadjusted"),
      plus the role's length slope times the mean ``len`` of the day's rows
      of that role (to first order, what a level fitted without ``len``
      takes of the planted length term at the events' own lengths). For the
      length-adjusted variant (``variant`` "length_adjusted") the day's
      value has no length part: it is read at ``len = 0``. ``rew:cur`` is
      the planted level plus the unit's mean of the reward-effect curve
      (planted centered over the animal's rows with ``rew:cur`` 1) over its
      rows with ``rew:cur`` 1; ``rew_at_event_times`` the planted level plus
      that centered curve, averaged over the unit's events at their own
      times since arrival (each event's current-arm row once). A slope is the
      planted slope per raw unit, and that times the SD over the unit's
      leaf rows of its deviation within the event per SD. A level after a
      change is the mean of its planted curve over the unit's rows where it
      applies (NaN for a unit with none).
    - ``clock_curves`` (name the clock column, point s), ``drift_curves``
      (name ``TRIAL``), ``recency_curves`` (name
      ``trials_since_last_visit``, point trials): the planted curve less its
      mean over the unit's rows where it applies (each sums to zero there).
    - ``reward_effect_curves`` (name ``ARRIVAL``, point s): the planted
      ``rew:cur`` level plus the reward-effect curve centered over the
      animal's rows with ``rew:cur`` 1, on the arrival clock's grid (the
      level plus the curve does not depend on the centering).
    - ``lag_curves`` (name ``lag``): the planted reward-history curve at
      each lag, the step from an omission to a reward ``k`` visits back.
    - ``familiarity_curves`` (name ``lag``): the planted familiarity curve at
      each lag, on another leaf arm the step from no visit ``k`` back to one
      (not centered, as the model's lag curve is not); at lag 1 plus the
      unit's mean of the planted recency curve (centered over the animal's
      visited other-leaf rows) over the unit's visited other-leaf rows, a
      level of the visited arms that the model's recency curve, centered
      over the unit, does not hold and the familiarity curve's lag 1 does
      (zero at the animal unit; decision C11).
    - ``count_effect_curves`` (name the count column): the level plus the
      curve, the planted curve itself, at each count.
    - ``day_levels`` (name the role estimand; ``session_date`` the day), for
      a unit of several days: each day's value above, of each variant, the
      truth of ``content_series_statistics.day_levels``.

    - ``prev_self_arm``, ``prev_other_arm`` (``joint:prev``; no effect of
      the previous event is planted, the covariates are made from the drawn
      shares): ``prev_other_arm`` is 0 for both kinds (the kinds are drawn
      from their own random streams, the visit deviation per kind, so given
      the model they are independent). ``prev_self_arm`` is 0 for a kind
      drawn with no visit deviation (``VISIT_SD`` 0: SWR); for a kind with
      one (No SWR) it is NaN, unknown: the shared deviation makes the events
      of a visit alike, so a POSITIVE ``prev_self_arm`` is expected there,
      of a size with no closed form. Every other reading of ``joint:prev``
      has the truth of ``joint`` (the ``unadjusted`` variant).

    The readings of :data:`ON_THE_LENGTH_ROWS` (``rew:cur``, the reward
    effect at the events' times, the levels after a change, the clock,
    reward-effect, drift and count curves) have two rows: the value above,
    of ``variant`` "length_adjusted", and NaN (not known), of ``variant``
    "unadjusted". Every other reading but the role levels and the day
    levels has ``variant`` "any".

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
        lacks; for a day level the day), ``fit_by``, ``kind``, ``variant``
        (:data:`VARIANTS` or :data:`ANY_VARIANT`), ``reading``, ``name``,
        ``scale`` (empty for a curve), ``point`` (NaN for a value),
        ``truth``, ``truth_of``.
    """
    if isinstance(scenario, str):
        scenario = SCENARIOS[scenario]
    if context is None:
        context = animal_context(sessions, seed=seed)
    elif (context.animal, context.kind) != (
        _one(sessions, "animal"),
        _one(sessions, cs.KIND),
    ):
        raise ValueError("the context is of another animal or kind")
    parts = []
    for fit_by in fit_bys:
        units: dict[tuple, list] = {}
        for key in sorted(sessions):
            units.setdefault(unit_key(key, fit_by), []).append(key)
        for unit, keys in units.items():
            pooled = pd.concat([sessions[k] for k in keys], ignore_index=True)
            days = sorted({k[1] for k in keys})
            fields = dict(zip(SESSION_COLUMNS, (*unit, "", "")[:3], strict=True))
            table = pd.DataFrame(_unit_truth(pooled, days, scenario, context, settings))
            table = table.assign(**fields, fit_by=fit_by, kind=context.kind)
            if "day" in table:
                of_day = table["day"].notna().to_numpy()
                table.loc[of_day, "session_date"] = table.loc[of_day, "day"]
            parts.append(table)
    columns = [*SESSION_COLUMNS, "fit_by", "kind", "variant", "reading", "name"]
    out = pd.concat(parts, ignore_index=True)[[*columns, "scale", "point", "truth"]]
    return out.assign(truth_of=TRUTH_OF)
