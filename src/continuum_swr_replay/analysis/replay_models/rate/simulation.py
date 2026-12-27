"""A simulated response for the rate series: events of both kinds drawn forward
in time on the real visits, with a planted truth.

The rate series runner's response ``simulated:<scenario>:<seed>``
(``analysis/replay_models/series_runner.py``) fits events drawn here in
place of the real ones. Only the events are drawn. The real rows give the
time: each session's in-visit bins of the cohort step with no event
(``visit_cohort.cohort_rows`` on an empty event table, with ``qvals_table``),
their clocks, outcome and visit covariates. The drawn events then go through
the same cohort step as real events, so the bins at risk, the exposure, the
split bins and the lags of the past events are made from the drawn events by
the real row builders, not taken from the real events. No real event is read.

THE DRAW (:func:`draw_session`). In each visit, through its bins in time
order (``forward_draw.draw_events``), the rate of kind ``k`` per at-risk
second at a bin's first at-risk instant is::

    exp(BASE_LOG_RATE[k] + arrival_curve(t_arr) + REWARD_LOG_RATIO * rew
        + planted effects of the bin's covariates + u_visit,k
        + history of the visit's drawn events of both kinds)

drawn on the 2 ms decode grid (``forward_draw.draw_events``): the first
possible start is two samples after an event's end
(``parameters.NON_LOCAL_MIN_GAP_S``), whose sample interval is at-risk time,
as the real grid makes it; events of both kinds block each other. An event
takes a duration from its animal's and kind's quantiles, in whole samples.

THE EVENT RULE. A drawn event that does not lie wholly inside one piece of
its stop's analyzed time (the stop less the excluded time) is dropped from
the tables, as the event rule drops real events (``D9``). This stands for
the rule's per-sample form (every sample of an event immobile and outside
excluded time): a stop is a stretch in which every sample is immobile, so an
event inside one piece of a stop meets the rule, and one that runs past the
stop's end or into excluded time has a sample that does not. A dropped event
still blocks the draw while it lasts and acts as history in the draw, as in
the real process (it happened; it is not in the table): on the smoke of j16,
6.2 % of bins have such an event in their drawn history. The rule drops more
events in short visits (12.4 % of the events drawn in unrewarded visits, 3.1 %
in rewarded ones, on that smoke), so the kept starts' rate differs from the
planted one by state; the truth is the planted rate before the rule
(:data:`TRUTH_OF`), and the scenarios ``*_no_event_rule`` keep every drawn
event in the tables so that the rule's effect and the model's error can be
told apart on the same seeds.

THE RANDOM STREAMS. The visit terms of a session come from one stream of the
data set's seed and the session (:func:`visit_term_rng`), and each visit's
events from one stream of the seed, the session and the visit
(:func:`visit_rng`), none of the scenario: scenarios that differ only in
their planted effects or in the event rule share their visit terms, and their
draws of a visit differ only where their rates differ (common random
numbers, for paired comparisons).

With the noise ``"independent"`` there is no history and no visit effect
(the starts still block each other); with ``"history_only"`` the history is
drawn and is the truth, and no visit has its own level (the control
scenarios ``*_no_visit_term``: what the visit term, which the models do not
hold, does to their estimates).

THE TRUTH (:func:`truth_table`): each planted term on the scale and axis its
reading reports (``summaries``), per unit of the fit and kind,
stored beside the data set.

Where each nuisance value comes from (none is computed from the real
response here):

- :data:`HISTORY_BANDS` and :data:`VISIT_SD`: the nuisance-structure study
  (the 2026-11-20 regression-prototypes study of the nuisance structure,
  scratch not in the repository: ``nuisance_kernel.csv`` column ``est_re``, ``nuisance_visit_sd.csv`` column
  ``visit_sd``): fitted to the real events with the lead's permission (D17).
  That study states that its visit SD is too small by about 35 to 40 % and
  that its draws are less clustered than the real events.
- :data:`DURATION_QUANTILES`: the same study (``nuisance_params.json``,
  ``duration_quantiles_s``): the real events' durations.
- :func:`arrival_curve`: the planning simulation's planted arrival curve
  (``rate_series_planning_sim/fit_ours.py``, ``f0``), the author's shape.
- :data:`BASE_LOG_RATE` and :data:`REWARD_LOG_RATIO`: the runner's synthetic
  response (0.3 and 0.5 starts per at-risk second, a reward ratio of 1.5);
  plain values, not estimates of the real data.
- :data:`MODERATE_LOG_RATIO`: the planning simulation's planted size, a rate
  ratio of 1.25 (``rate_series_planning_sim/jobs.txt``); the shapes of the
  planted curves (:data:`EFFECTS`) are the author's.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

from continuum_swr_replay.analysis.event_tables.exclusion_labels import (
    attach_exclusion_labels,
    exclusion_label_columns,
)
from continuum_swr_replay.intervals import subtract
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

from .. import series_form as sf
from .. import series_readings
from .. import visit_cohort as vc
from ..visit_covariates import (
    RELATIVE_VALUE,
    SINCE_WELL_VISIT,
    UNCERTAINTY,
    VALUE,
    VISITED_BEFORE,
)
from ..visit_design import KIND_GIVEN_AN_EVENT, TIME_TOLERANCE_S
from . import event_history as eh
from . import models as rate_models
from .forward_draw import (
    KINDS,
    Kernel,
    Planted,
    draw_events,
    quantile_duration,
)
from .summaries import (
    REWARD_AT_EVENT_TIMES,
    VALUE_IN_REWARDED_TIME,
    VALUE_IN_UNREWARDED_TIME,
    VALUE_REWARDED_LESS_UNREWARDED,
    WELL_LEVEL_ESTIMANDS,
    WELL_SD,
    WELL_SD_NOISE_FLOOR,
)

__all__ = [
    "BASE_LOG_RATE",
    "DURATION_PROBABILITIES",
    "DURATION_QUANTILES",
    "EFFECTS",
    "EFFECT_NAMES",
    "HISTORY_BANDS",
    "HISTORY_BAND_EDGES_S",
    "MODERATE_LOG_RATIO",
    "REWARD_LOG_RATIO",
    "JOINT_EFFECTS",
    "SCENARIOS",
    "Scales",
    "Scenario",
    "VISIT_SD",
    "arrival_curve",
    "history_kernel",
    "history_kernel_roughness",
    "draw_session",
    "planted_log_ratio",
    "scales_of",
    "simulated_cohort",
    "step_log_ratio",
    "table_events",
    "visit_rng",
    "visit_term_rng",
    "TRUTH_OF",
    "truth_table",
]

# --- The nuisance ---------------------------------------------------------------

#: Each kind's log rate per at-risk second where the arrival curve is 0, before
#: the reward, the effects, the visit and the history.
BASE_LOG_RATE: dict[str, float] = {
    "SWR": float(np.log(0.3)),
    "No SWR": float(np.log(0.5)),
}
#: The log rate ratio of ``rew`` (this visit's reward, from its pump onset).
REWARD_LOG_RATIO = float(np.log(1.5))


def arrival_curve(t: np.ndarray) -> np.ndarray:
    """The planted arrival curve: ``-exp(-t / 1 s)``, a rise from -1 at the
    first poke-in to 0."""
    return -np.exp(-np.asarray(t, dtype=float) / 1.0)


#: The lag bands of the history kernels (s from a past event's end).
HISTORY_BAND_EDGES_S: tuple[float, ...] = (0.0, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2)
#: Per animal and kind: the log rate ratio of one past event of the same kind
#: (``self``) and of the other kind (``other``) in each lag band (both signs:
#: a rise in the first band, mostly a dip after it). The planted kernel is a
#: smooth curve through them (:func:`history_kernel`).
HISTORY_BANDS: dict[str, dict[str, dict[str, tuple[float, ...]]]] = {
    "chimi": {
        "SWR": {
            "self": (0.7175, -0.0268, -0.0765, 0.0305, 0.1241, 0.1514),
            "other": (0.5138, 0.0870, 0.0772, 0.0649, 0.0562, 0.0283),
        },
        "No SWR": {
            "self": (0.5128, 0.2742, 0.2064, 0.1769, 0.1113, 0.0789),
            "other": (0.2102, -0.0760, 0.0233, 0.0515, 0.0710, 0.0567),
        },
    },
    "j16": {
        "SWR": {
            "self": (0.6533, -0.2139, -0.2089, -0.1351, -0.0420, -0.0436),
            "other": (0.4237, -0.1370, 0.0644, 0.0006, 0.0121, 0.0721),
        },
        "No SWR": {
            "self": (0.6688, 0.1424, 0.1142, -0.0000, -0.0076, 0.0449),
            "other": (0.2025, -0.3168, -0.2303, -0.0412, 0.0419, -0.0391),
        },
    },
    "peanut": {
        "SWR": {
            "self": (0.4252, -0.5126, -0.5810, -0.2631, -0.2214, -0.0974),
            "other": (0.2418, -0.0604, -0.0315, -0.1100, -0.0263, 0.0700),
        },
        "No SWR": {
            "self": (0.3794, -0.0380, 0.0194, 0.0313, 0.0018, 0.0210),
            "other": (0.1206, -0.5524, -0.2705, -0.0952, -0.0618, -0.0026),
        },
    },
    "senor": {
        "SWR": {
            "self": (0.5593, -0.5873, -0.6400, -0.3730, -0.3330, -0.2710),
            "other": (0.6721, -0.3133, -0.1135, -0.0957, -0.0274, -0.0469),
        },
        "No SWR": {
            "self": (0.3804, -0.1530, -0.1796, -0.0759, -0.0761, -0.0686),
            "other": (0.2875, -0.4380, -0.4161, -0.0680, -0.0289, 0.0161),
        },
    },
    "wilbur": {
        "SWR": {
            "self": (0.2422, -1.0898, -1.0441, -0.6210, -0.5174, -0.6405),
            "other": (0.8930, -0.0100, -0.1838, 0.0060, -0.1271, -0.0475),
        },
        "No SWR": {
            "self": (0.4890, -0.2935, -0.1523, -0.1200, -0.1324, -0.0266),
            "other": (0.4844, -0.6893, -0.4447, -0.0579, -0.0062, -0.0579),
        },
    },
}
#: Per animal and kind: the SD of the visit's log rate term (independent
#: between the kinds).
VISIT_SD: dict[str, dict[str, float]] = {
    "chimi": {"SWR": 0.1963, "No SWR": 0.1378},
    "j16": {"SWR": 0.1660, "No SWR": 0.1958},
    "peanut": {"SWR": 0.3663, "No SWR": 0.1857},
    "senor": {"SWR": 0.4894, "No SWR": 0.2802},
    "wilbur": {"SWR": 0.6176, "No SWR": 0.3120},
}


def history_kernel(animal: str, kind: str, which: str) -> Kernel:
    """The planted history kernel of a kind from one past event (``which``:
    ``"self"`` or ``"other"``): a smooth curve on the history axis
    ``log(lag + c)`` (``c`` = ``event_history.HISTORY_AXIS_CONSTANT_S``)
    through each band's value at the band's middle (the first band's at
    0.05 s, the others' at their geometric middle) and through 0 at
    ``visit_cohort.MAX_LAG_S``, where the model holds its curve at zero: a
    cubic spline with zero slope at both ends (``scipy`` ``CubicSpline``,
    clamped), so twice differentiable between the end points; flat before the
    first middle (continuous with its slope there) and 0 beyond 5 s.
    :func:`history_kernel_roughness` gives its largest second difference."""
    edges = np.asarray(HISTORY_BAND_EDGES_S)
    middle = np.r_[edges[1] / 2, np.sqrt(edges[1:-1] * edges[2:])]
    c = eh.HISTORY_AXIS_CONSTANT_S
    x = np.log(np.r_[middle, eh.MAX_LAG_S] + c)
    spline = CubicSpline(
        x, np.r_[HISTORY_BANDS[animal][kind][which], 0.0], bc_type="clamped"
    )

    def kernel(lag: np.ndarray) -> np.ndarray:
        on_axis = np.clip(np.log(np.asarray(lag, dtype=float) + c), x[0], None)
        return np.where(on_axis <= x[-1], spline(np.minimum(on_axis, x[-1])), 0.0)

    return kernel


def history_kernel_roughness(n_points: int = 200) -> float:
    """The largest absolute second difference of every planted history kernel
    on ``n_points`` points even on the history axis from the dead time to
    ``visit_cohort.MAX_LAG_S`` (log rate per step squared of the axis)."""
    c = eh.HISTORY_AXIS_CONSTANT_S
    axis = np.linspace(np.log(eh.MIN_LAG_S + c), np.log(eh.MAX_LAG_S + c), n_points)
    lag = np.exp(axis) - c
    out = 0.0
    for animal, kinds in HISTORY_BANDS.items():
        for kind, which in kinds.items():
            for name in which:
                values = history_kernel(animal, kind, name)(lag)
                out = max(out, float(np.max(np.abs(np.diff(values, 2)))))
    return out


#: The probabilities of :data:`DURATION_QUANTILES`.
DURATION_PROBABILITIES: tuple[float, ...] = (
    0.01,
    0.05,
    0.10,
    0.25,
    0.50,
    0.75,
    0.90,
    0.95,
    0.99,
)
#: Per animal and kind: the events' durations (s) at
#: :data:`DURATION_PROBABILITIES`.
DURATION_QUANTILES: dict[str, dict[str, tuple[float, ...]]] = {
    "chimi": {
        "SWR": (0.016, 0.024, 0.032, 0.050, 0.080, 0.132, 0.198, 0.250, 0.371),
        "No SWR": (0.012, 0.016, 0.018, 0.028, 0.046, 0.076, 0.141, 0.209, 0.426),
    },
    "j16": {
        "SWR": (0.018, 0.028, 0.034, 0.054, 0.094, 0.152, 0.214, 0.260, 0.374),
        "No SWR": (0.012, 0.016, 0.022, 0.030, 0.048, 0.076, 0.122, 0.174, 0.404),
    },
    "peanut": {
        "SWR": (0.020, 0.032, 0.040, 0.064, 0.104, 0.162, 0.228, 0.272, 0.370),
        "No SWR": (0.012, 0.016, 0.022, 0.030, 0.046, 0.070, 0.106, 0.134, 0.228),
    },
    "senor": {
        "SWR": (0.018, 0.026, 0.034, 0.052, 0.090, 0.144, 0.210, 0.252, 0.352),
        "No SWR": (0.012, 0.016, 0.018, 0.028, 0.042, 0.068, 0.108, 0.142, 0.226),
    },
    "wilbur": {
        "SWR": (0.020, 0.032, 0.042, 0.060, 0.098, 0.160, 0.222, 0.272, 0.361),
        "No SWR": (0.012, 0.018, 0.024, 0.034, 0.050, 0.080, 0.126, 0.162, 0.295),
    },
}

# --- The planted effects of the questions ---------------------------------------

#: The size of every planted effect: a rate ratio of 1.25 (per SD of the
#: animal's visits for a slope; at the curve's largest point for a curve).
MODERATE_LOG_RATIO = float(np.log(1.25))


def _reward_history(lag: np.ndarray) -> np.ndarray:
    """Per lag (1 the visit before): a reward against an omission there."""
    return MODERATE_LOG_RATIO * np.exp(-(np.asarray(lag, dtype=float) - 1.0) / 2.0)


def _drift(trial: np.ndarray) -> np.ndarray:
    """Over the visit's place in the session: a decline to 1/1.25."""
    return -MODERATE_LOG_RATIO * (1.0 - np.exp(-np.asarray(trial, dtype=float) / 60.0))


def _rule_change(n: np.ndarray) -> np.ndarray:
    """Over the trials since the rule changed: a rise that fades in ~5 trials."""
    return MODERATE_LOG_RATIO * np.exp(-np.asarray(n, dtype=float) / 5.0)


def _patch_switch(n: np.ndarray) -> np.ndarray:
    """Over the visits since the patch entry: a rise that fades in ~3 visits."""
    return MODERATE_LOG_RATIO * np.exp(-np.asarray(n, dtype=float) / 3.0)


def _recency(trials: np.ndarray) -> np.ndarray:
    """Over the trials since the visited well's previous visit, on the wells
    visited before: a rise to 1.25 (the content series' shape)."""
    n = np.clip(np.asarray(trials, dtype=float), *sf.RECENCY_TRIALS)
    return MODERATE_LOG_RATIO * (1.0 - np.exp(-(n - 1.0) / 10.0))


#: Each question's planted effect, by its term key: a slope per SD of the
#: animal's visits (the number is the log rate ratio per SD), the level of the
#: visits to a well not visited before, or a curve.
EFFECTS: dict[str, float | Callable[[np.ndarray], np.ndarray]] = {
    rate_models.REWARD_HISTORY_KEY: _reward_history,
    rate_models.VALUE_KEY: MODERATE_LOG_RATIO,
    rate_models.REW_X_VALUE_KEY: MODERATE_LOG_RATIO,
    rate_models.RELATIVE_VALUE_KEY: MODERATE_LOG_RATIO,
    rate_models.DRIFT_KEY: _drift,
    rate_models.UNCERTAINTY_KEY: MODERATE_LOG_RATIO,
    rate_models.RULE_CHANGE_KEY: _rule_change,
    rate_models.RECENCY_KEY: _recency,
    rate_models.NEVER_KEY: MODERATE_LOG_RATIO,
    rate_models.PATCH_SWITCH_KEY: _patch_switch,
}

#: Each planted slope's covariate, by its term key.
_SLOPE_COLUMNS: dict[str, str] = {
    rate_models.VALUE_KEY: VALUE,
    rate_models.REW_X_VALUE_KEY: VALUE,
    rate_models.RELATIVE_VALUE_KEY: RELATIVE_VALUE,
    rate_models.UNCERTAINTY_KEY: UNCERTAINTY,
}

#: The noises: with the history and the visit term, with the history only,
#: or with neither.
NOISES: tuple[str, ...] = ("nuisance", "history_only", "independent")


@dataclass(frozen=True)
class Scenario:
    """One scenario of the simulated response.

    Attributes
    ----------
    planted : tuple of str
        The keys of :data:`EFFECTS` planted.
    noise : {"nuisance", "history_only", "independent"}
    event_rule : bool
        Whether a drawn event that is not wholly inside one piece of its
        stop's analyzed time is dropped from the tables (the event rule, as on
        the real events). False keeps every drawn event in the tables (the
        row builders take an event that runs past a piece's end: its time
        inside later bins is not at risk), so that the same seeds with the
        rule on and off separate the rule's effect from the model's error.
    kinds : tuple of str
        The kinds the effects are planted for (both by default).
    """

    planted: tuple[str, ...]
    noise: str = "nuisance"
    event_rule: bool = True
    kinds: tuple[str, ...] = KINDS

    def __post_init__(self) -> None:
        unknown = sorted(set(self.planted) - set(EFFECTS))
        if unknown:
            raise ValueError(f"no planted effect for {unknown}")
        if self.noise not in NOISES:
            raise ValueError(f"noise must be one of {NOISES}: {self.noise!r}")
        if not set(self.kinds) <= set(KINDS):
            raise ValueError(f"kinds must be of {KINDS}: {self.kinds!r}")


#: Each planted effect's short name, for the scenarios that plant it alone.
EFFECT_NAMES: dict[str, str] = {
    rate_models.REWARD_HISTORY_KEY: "reward_history",
    rate_models.VALUE_KEY: "value",
    rate_models.REW_X_VALUE_KEY: "surprise",
    rate_models.RELATIVE_VALUE_KEY: "relative_value",
    rate_models.DRIFT_KEY: "drift",
    rate_models.UNCERTAINTY_KEY: "uncertainty",
    rate_models.RULE_CHANGE_KEY: "rule_change",
    rate_models.RECENCY_KEY: "recency",
    rate_models.NEVER_KEY: "never_visited",
    rate_models.PATCH_SWITCH_KEY: "patch_switch",
}

#: The planted effects of the scenarios that plant every effect: the terms of
#: the joint model (``models.MODELS["joint"]``), so not the uncertainty
#: (the lead's decision of 2026-12-03: it is not in the joint model; its
#: scenario ``alone_uncertainty`` stays, read by ``joint:unc``) nor the
#: relative value (``alone_relative_value``, read by ``joint:relative-value``).
JOINT_EFFECTS: tuple[str, ...] = tuple(
    k for k in EFFECTS if k in rate_models.MODELS["joint"].terms
)

#: The scenarios by name: nothing planted, every term of the joint model
#: planted (:data:`JOINT_EFFECTS`), each effect planted alone
#: (``alone_<name>``, the rows of the confusion table; the uncertainty and
#: the relative value among them), the first two with the event rule's drop
#: off (``*_no_event_rule``), every term of the joint model planted for SWR only (``kind_difference``:
#: the difference between the kinds and the kind model's terms have a truth),
#: and the first two without history and visit term (``*_independent``; not
#: in the core set: the lead keeps the visit variation). A later scenario is
#: one more row.
SCENARIOS: dict[str, Scenario] = {
    "nothing_planted": Scenario(()),
    "all_planted": Scenario(JOINT_EFFECTS),
    **{f"alone_{name}": Scenario((key,)) for key, name in EFFECT_NAMES.items()},
    "nothing_planted_no_event_rule": Scenario((), event_rule=False),
    "all_planted_no_event_rule": Scenario(JOINT_EFFECTS, event_rule=False),
    "kind_difference": Scenario(JOINT_EFFECTS, kinds=("SWR",)),
    "nothing_planted_independent": Scenario((), "independent"),
    "all_planted_independent": Scenario(JOINT_EFFECTS, "independent"),
}
#: The controls without the visit term (the history stays): nothing planted,
#: every effect planted and each effect alone, on the same random streams as
#: the scenario with the visit term.
SCENARIOS.update(
    {
        f"{name}_no_visit_term": replace(SCENARIOS[name], noise="history_only")
        for name in (
            "nothing_planted",
            "all_planted",
            *(f"alone_{name}" for name in EFFECT_NAMES.values()),
        )
    }
)


@dataclass(frozen=True)
class Scales:
    """An animal's centers and SDs of value, uncertainty and relative value
    over its visits (each visit once, those with a value), which set the
    planted slopes.

    Attributes
    ----------
    center, sd : dict of str to float
        By column (``VALUE``, ``UNCERTAINTY``, ``RELATIVE_VALUE``).
    """

    center: dict
    sd: dict

    def slope(self, key: str) -> float:
        """A planted slope per raw unit of its column."""
        return float(EFFECTS[key]) / self.sd[_SLOPE_COLUMNS[key]]


def _visits(rows: Mapping[tuple, pd.DataFrame]) -> pd.DataFrame:
    """Each visit once (its first bin), over sessions."""
    return pd.concat(
        [r.drop_duplicates(rate_models.UNIT) for r in rows.values() if len(r)],
        ignore_index=True,
    )


def scales_of(rows: Mapping[tuple, pd.DataFrame]) -> Scales:
    """:class:`Scales` of an animal from its sessions' cohort rows (a design
    count of the real covariates); NaN where no visit has the column. The
    center is the mean over the animal's visits with a value: the neutral
    value the unit step gives a missing value at the animal unit
    (``fit.unit_rows``); at a day unit the unit step uses the day's
    mean, so a missing value there gets a small effect the draw did not give
    it (4,359 of 2,047,020 bins of j16 have no value)."""
    visits = _visits(rows)
    center, sd = {}, {}
    for column in (VALUE, UNCERTAINTY, RELATIVE_VALUE):
        known = visits[column].dropna() if column in visits else pd.Series(dtype=float)
        center[column] = float(known.mean()) if len(known) else np.nan
        sd[column] = float(known.std(ddof=0)) if len(known) > 1 else np.nan
    return Scales(center, sd)


def planted_log_ratio(
    rows: pd.DataFrame, scenario: Scenario, scales: Scales
) -> np.ndarray:
    """The planted effects of the questions at each bin, read at the bin's
    left edge as the model reads them (for each kind of ``scenario.kinds``;
    the other kind has none).

    A slope is ``size / SD * (x - center)`` (:class:`Scales`), 0 where the
    covariate is missing; ``rew:value`` is ``rew`` times that; a count curve
    is its curve where it applies (``models.APPLIES``: after the
    session's first real change or switch, the count known), else 0; the
    recency curve is its curve on the visits to a well visited before, and
    ``never_visited`` its level on the others.

    Parameters
    ----------
    rows : pd.DataFrame, shape (n_bins, ...)
        Cohort rows with the columns the planted terms read.
    scenario : Scenario
    scales : Scales

    Returns
    -------
    np.ndarray, shape (n_bins,)
    """
    out = np.zeros(len(rows))
    for key in scenario.planted:
        effect = EFFECTS[key]
        if key == rate_models.REWARD_HISTORY_KEY:
            past = rows[list(rate_models.PAST_OUTCOME_COLUMNS)].to_numpy(dtype=float)
            out += past @ effect(np.asarray(rate_models.LAGS, dtype=float))
        elif key == rate_models.DRIFT_KEY:
            out += effect(rows[rate_models.TRIAL].to_numpy(dtype=float))
        elif key in rate_models.COUNT_TERMS:
            count = rate_models.COUNT_TERMS[key]
            applies = rate_models.curve_applies(rows, count)
            n = rows[count].fillna(0.0).to_numpy(dtype=float)
            out += np.where(applies, effect(n), 0.0)
        elif key == rate_models.RECENCY_KEY:
            visited = rows[VISITED_BEFORE].to_numpy(dtype=float)
            out += visited * effect(rows[SINCE_WELL_VISIT].to_numpy(dtype=float))
        elif key == rate_models.NEVER_KEY:
            out += effect * (1.0 - rows[VISITED_BEFORE].to_numpy(dtype=float))
        else:
            column = _SLOPE_COLUMNS[key]
            x = rows[column].to_numpy(dtype=float) - scales.center[column]
            term = scales.slope(key) * np.nan_to_num(x, nan=0.0)
            if key == rate_models.REW_X_VALUE_KEY:
                term = term * rows[rate_models.REWARD].to_numpy(dtype=float)
            out += term
    return out


def _planted_history(animal: str, noise: str) -> Planted:
    """The history of the draw: the animal's kernels (none with the noise
    ``"independent"``); the log rates are in the step's log ratio."""
    if noise == "independent":
        return Planted(log_rate=dict.fromkeys(KINDS, 0.0))
    return Planted(
        log_rate=dict.fromkeys(KINDS, 0.0),
        self_kernel={k: history_kernel(animal, k, "self") for k in KINDS},
        cross_kernel={k: history_kernel(animal, k, "other") for k in KINDS},
    )


def _session_entropy(seed: int, key: Sequence[str]) -> list[int]:
    return [int(seed), zlib.crc32("/".join(key).encode())]


def visit_term_rng(seed: int, key: Sequence[str]) -> np.random.Generator:
    """The generator of one session's visit terms: fixed by the data set's
    seed and the session, not by the scenario, so that scenarios that differ
    only in their planted effects share their visit terms (common random
    numbers)."""
    return np.random.default_rng([*_session_entropy(seed, key), 0])


def visit_rng(seed: int, key: Sequence[str], visit: int) -> np.random.Generator:
    """The generator of one visit's events: fixed by the data set's seed, the
    session and the visit, so that two scenarios' draws of a visit differ
    only where their rates differ, and a visit's draw does not depend on the
    visits before it but through their last event's end."""
    return np.random.default_rng([*_session_entropy(seed, key), 1, int(visit)])


def step_log_ratio(
    rows: pd.DataFrame,
    scenario: Scenario,
    scales: Scales,
    animal: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Each bin's log rate of each kind but the history: the baseline, the
    arrival curve, the reward, the planted effects (for the scenario's
    kinds) and, with the noise ``"nuisance"``, the visit's term (one draw per
    visit and kind from ``rng``, the visits in sorted order).

    Parameters
    ----------
    rows : pd.DataFrame, shape (n_bins, ...)
    scenario, scales, animal
    rng : np.random.Generator
        :func:`visit_term_rng`.

    Returns
    -------
    np.ndarray, shape (n_bins, 2)
        In the order of ``forward_draw.KINDS``.
    """
    shared = arrival_curve(
        rows[rate_models.ARRIVAL].to_numpy(dtype=float)
    ) + REWARD_LOG_RATIO * rows[rate_models.REWARD].to_numpy(dtype=float)
    planted = planted_log_ratio(rows, scenario, scales)
    out = np.column_stack(
        [
            BASE_LOG_RATE[k] + shared + (planted if k in scenario.kinds else 0.0)
            for k in KINDS
        ]
    )
    if scenario.noise == "nuisance":
        visit = rows[rate_models.UNIT].to_numpy(dtype=np.int64)
        ids = np.unique(visit)
        sd = np.array([VISIT_SD[animal][k] for k in KINDS])
        u = rng.normal(0.0, 1.0, (ids.size, 2)) * sd
        out = out + u[np.searchsorted(ids, visit)]
    return out


def _analyzed_pieces(stops: pd.DataFrame, excluded: pd.DataFrame) -> np.ndarray:
    """The pieces of the stops' analyzed time (each stop less the excluded
    time), shape (n_pieces, 2), in time order."""
    spans = stops[["stop_start", "stop_end"]].to_numpy(dtype=float)
    cut = excluded[["start_time", "end_time"]].to_numpy(dtype=float)
    pieces = [subtract(span[None, :], cut) for span in spans]
    out = np.vstack([p for p in pieces if len(p)] or [np.empty((0, 2))])
    return out[np.argsort(out[:, 0], kind="stable")]


def draw_session(
    rows: pd.DataFrame,
    stops: pd.DataFrame,
    port_experiences: pd.DataFrame,
    excluded: pd.DataFrame,
    *,
    animal: str,
    scenario: Scenario,
    scales: Scales,
    seed: int,
    key: Sequence[str],
) -> pd.DataFrame:
    """One session's events of both kinds, drawn forward (module docstring),
    every drawn event, with whether it enters the tables.

    Parameters
    ----------
    rows : pd.DataFrame
        The session's cohort rows with no event (``visit_cohort.cohort_rows``
        on an empty event table): its in-visit bins, the clocks, ``rew`` and
        the columns the scenario's effects read.
    stops, port_experiences, excluded : pd.DataFrame
        The session's stops, port experiences and excluded time.
    animal : str
        A key of :data:`HISTORY_BANDS`.
    scenario : Scenario
    scales : Scales
        The animal's (:func:`scales_of`).
    seed : int
        The data set's seed.
    key : (animal, session_date, epoch)

    Returns
    -------
    pd.DataFrame
        One row per drawn event, as ``visit_cohort.cohort_rows`` takes events
        (the session columns, ``event_start_s``, ``event_end_s``,
        ``is_swr``, ``visit_context``: ``in_visit``, or ``spans_visit_end``
        for an event that ends after the final poke-out, ``well_visit_id``,
        ``time_since_visit_start_s``, ``time_until_visit_end_s``), and:
        ``crosses_piece_end`` (not wholly inside one piece of its stop's
        analyzed time), ``starts_on_piece_end`` (its start is on its piece's
        end, within 1e-5 s: a piece holds starts in [start, end), as the
        design does, so such an event never enters the tables; with the
        event rule it crosses the end anyway), ``in_tables`` (it enters the
        tables: not crossing, or the scenario without the event rule, and
        not starting on the end; :func:`table_events`),
        ``rew_at_start`` (``rew`` of the bin it starts in),
        ``visit_rewarded`` and ``time_to_piece_end_s``; while a run of
        analysis-only intervals is pinned, the event's exclusion label
        (``exclusion_labels.attach_exclusion_labels``), as the event table's.
    """
    if animal not in HISTORY_BANDS:
        raise ValueError(f"no nuisance values for the animal {animal!r}")
    ordered = rows.sort_values("bin_start_s", kind="stable").reset_index(drop=True)
    visit = ordered[rate_models.UNIT].to_numpy(dtype=np.int64)
    log_ratio = step_log_ratio(
        ordered, scenario, scales, animal, visit_term_rng(seed, key)
    )
    planted = _planted_history(animal, scenario.noise)
    duration = quantile_duration(DURATION_PROBABILITIES, DURATION_QUANTILES[animal])
    left = ordered["bin_start_s"].to_numpy(dtype=float)
    right = ordered["bin_end_s"].to_numpy(dtype=float)
    drawn, ongoing = [], -np.inf
    # the visits do not overlap in time: each visit's bins lie together
    for mine in np.split(np.arange(visit.size), np.flatnonzero(np.diff(visit)) + 1):
        if not mine.size:
            continue
        events, ongoing = draw_events(
            visit_rng(seed, key, visit[mine[0]]),
            left[mine],
            right[mine],
            planted,
            duration,
            log_ratio=log_ratio[mine],
            ongoing=ongoing,
        )
        drawn += [(start, end, is_swr, mine[0]) for start, end, is_swr in events]
    events = pd.DataFrame(
        drawn, columns=["event_start_s", "event_end_s", "is_swr", "first_bin"]
    )
    start = events["event_start_s"].to_numpy(dtype=float)
    # the bin each start lies in, (left, right]
    in_bin = np.clip(np.searchsorted(left, start, side="left") - 1, 0, None)
    pieces = _analyzed_pieces(stops, excluded)
    piece = np.clip(np.searchsorted(pieces[:, 0], start, side="right") - 1, 0, None)
    crosses = events["event_end_s"].to_numpy() > pieces[piece, 1]
    # a piece holds starts in [start, end), as the design does: a start on
    # the last sample of a piece, its end, has no at-risk time in the piece
    on_end = start >= pieces[piece, 1] - TIME_TOLERANCE_S
    out = _event_table(events, ordered, port_experiences, stops)
    out["crosses_piece_end"] = crosses
    out["starts_on_piece_end"] = on_end
    out["in_tables"] = (~crosses | (not scenario.event_rule)) & ~on_end
    out["rew_at_start"] = ordered[rate_models.REWARD].to_numpy(dtype=float)[in_bin]
    out["visit_rewarded"] = ordered[rate_models.VISIT_REWARDED].to_numpy(dtype=float)[
        in_bin
    ]
    out["time_to_piece_end_s"] = pieces[piece, 1] - start
    # the two reasons an event is not kept, each counted once: the rule drops
    # every crossing event (a start on the end crosses it); without the rule
    # only a start on the end is not kept
    dropped = crosses & scenario.event_rule
    out = attach_exclusion_labels(out, "event_start_s", "event_end_s")
    out.attrs["n_dropped_by_event_rule"] = int(dropped.sum())
    out.attrs["n_starts_on_piece_end_not_kept"] = int((on_end & ~dropped).sum())
    return out


def table_events(events: pd.DataFrame) -> pd.DataFrame:
    """The drawn events that enter the tables (:func:`draw_session`), with the
    event-table columns only."""
    columns = [*_EVENT_COLUMNS, *exclusion_label_columns()]
    return events.loc[events["in_tables"], columns].reset_index(drop=True)


_EVENT_COLUMNS: tuple[str, ...] = (
    *SESSION_COLUMNS,
    "event_start_s",
    "event_end_s",
    "is_swr",
    "visit_context",
    "well_visit_id",
    "time_since_visit_start_s",
    "time_until_visit_end_s",
)


def _event_table(
    events: pd.DataFrame,
    rows: pd.DataFrame,
    port_experiences: pd.DataFrame,
    stops: pd.DataFrame,
) -> pd.DataFrame:
    """Drawn events as an event table (:func:`draw_session`)."""
    ports = port_experiences.set_index("experience_id")
    visit = rows[rate_models.UNIT].to_numpy(dtype=np.int64)[
        events["first_bin"].to_numpy(dtype=np.int64)
    ]
    arrival = ports.loc[visit, "arrival_time"].to_numpy(dtype=float)
    departure = ports.loc[visit, "departure_time"].to_numpy(dtype=float)
    start = events["event_start_s"].to_numpy(dtype=float)
    end = events["event_end_s"].to_numpy(dtype=float)
    session = {c: stops[c].iloc[0] for c in SESSION_COLUMNS}
    return pd.DataFrame(
        {
            **{c: np.repeat(v, len(events)) for c, v in session.items()},
            "event_start_s": start,
            "event_end_s": end,
            "is_swr": events["is_swr"].to_numpy(dtype=bool),
            "visit_context": np.where(end <= departure, "in_visit", "spans_visit_end"),
            "well_visit_id": pd.array(visit, dtype="Int64"),
            "time_since_visit_start_s": start - arrival,
            "time_until_visit_end_s": departure - start,
        }
    )


# --- The truth ----------------------------------------------------------------------


def _unit_visit_mean(rows: pd.DataFrame, column: str) -> float:
    """The unit's mean of a covariate over its visits (each once, those with
    a value): the center the unit step uses (``fit.unit_rows``)."""
    keys = [*SESSION_COLUMNS, rate_models.UNIT]
    return float(rows.drop_duplicates(keys)[column].dropna().mean())


#: What every truth is the truth of (a column of :func:`truth_table`).
TRUTH_OF = (
    "the planted hazard of drawn starts, before the event rule drops events "
    "that leave their stop's analyzed time"
)


def _truth_rows(
    rows: pd.DataFrame,
    scenario: Scenario,
    scales: Scales,
    animal: str,
    kind: str,
    settings: rate_models.VisitRateSettings,
) -> list[dict]:
    """The truth of one unit and kind: one dict per reading and point."""
    planted = set(scenario.planted) if kind in scenario.kinds else set()
    out: list[dict] = []

    def add(reading: str, name: str, points, values, past_kind: str = "") -> None:
        for point, value in zip(np.ravel(points), np.ravel(values), strict=True):
            out.append(
                {
                    "reading": reading,
                    "name": name,
                    "past_kind": past_kind,
                    "point": float(point),
                    "truth": float(value),
                }
            )

    def slope(key: str) -> float:
        return scales.slope(key) if key in planted else 0.0

    # the reward effect at the unit's mean value (the center of rew:value)
    rew = REWARD_LOG_RATIO
    if rate_models.REW_X_VALUE_KEY in planted:
        rew += slope(rate_models.REW_X_VALUE_KEY) * (
            _unit_visit_mean(rows, VALUE) - scales.center[VALUE]
        )
    add("values", "rew", [np.nan], [rew])
    # no scenario plants a reward-by-time curve: the planted effect is the
    # same at every time, so its mean over the events' times is rew itself
    add("values", REWARD_AT_EVENT_TIMES, [np.nan], [rew])
    add("values", VALUE, [np.nan], [slope(rate_models.VALUE_KEY)])
    add("values", UNCERTAINTY, [np.nan], [slope(rate_models.UNCERTAINTY_KEY)])
    add("values", RELATIVE_VALUE, [np.nan], [slope(rate_models.RELATIVE_VALUE_KEY)])
    # no scenario plants the evidence count (joint:evidence's slope); as for
    # every term, its truth is the same in every model that has it
    add("values", rate_models.EVIDENCE, [np.nan], [0.0])
    # the first visit after a patch switch (joint:first-visit): 0 where the
    # curve over the visits since it is not planted; a planted curve is not a
    # step, so there it has no exact truth
    step = np.nan if rate_models.PATCH_SWITCH_KEY in planted else 0.0
    add("values", rate_models.FIRST_VISIT, [np.nan], [step])
    add(
        "values",
        rate_models.REW_X_VALUE,
        [np.nan],
        [slope(rate_models.REW_X_VALUE_KEY)],
    )
    add(
        "values",
        VALUE_IN_REWARDED_TIME,
        [np.nan],
        [slope(rate_models.VALUE_KEY) + slope(rate_models.REW_X_VALUE_KEY)],
    )
    add("values", VALUE_IN_UNREWARDED_TIME, [np.nan], [slope(rate_models.VALUE_KEY)])
    add(
        "values",
        VALUE_REWARDED_LESS_UNREWARDED,
        [np.nan],
        [slope(rate_models.REW_X_VALUE_KEY)],
    )
    # no scenario plants a well effect; the noise floor's 0 is not a truth of
    # it (it is never 0), kept so that every reading has a truth row
    for name in (*WELL_LEVEL_ESTIMANDS.values(), WELL_SD, WELL_SD_NOISE_FLOOR):
        add("values", name, [np.nan], [0.0])
    grid = rate_models.clock_grid(rate_models.ARRIVAL, settings)
    add(
        "reward_effect_curves",
        rate_models.REWARD_EFFECT_TERM,
        grid,
        np.full(grid.size, rew),
    )
    lags = np.asarray(rate_models.LAGS, dtype=float)
    history = EFFECTS[rate_models.REWARD_HISTORY_KEY]
    add(
        "lag_curves",
        rate_models.LAG_TERM,
        lags,
        history(lags)
        if rate_models.REWARD_HISTORY_KEY in planted
        else np.zeros(lags.size),
    )
    # the value as a smooth (joint:value-smooth) against value 0.5: the planted
    # value slope is a straight line (rew:value stays a line beside it)
    value_grid = np.asarray(sf.VALUE_GRID, dtype=float)
    add(
        "value_curves",
        rate_models.VALUE_SMOOTH_TERM,
        value_grid,
        slope(rate_models.VALUE_KEY) * (value_grid - sf.VALUE_REFERENCE),
    )
    trials = rate_models.drift_grid()
    drift = np.zeros(trials.size)
    if rate_models.DRIFT_KEY in planted:
        drift_of = EFFECTS[rate_models.DRIFT_KEY]
        on_rows = drift_of(rows[rate_models.TRIAL].to_numpy(dtype=float)).mean()
        drift = drift_of(trials) - on_rows
    add("drift_curves", rate_models.DRIFT_TERM, trials, drift)
    counts = np.asarray(rate_models.COUNT_GRID[:-1], dtype=float)
    for key, count in rate_models.COUNT_TERMS.items():
        effect = EFFECTS[key] if key in planted else (lambda n: np.zeros(np.shape(n)))
        add(series_readings.count_effect_table(count), count, counts, effect(counts))
        level = np.nan
        if count in rows:
            n = rows.loc[rate_models.curve_applies(rows, count), count].to_numpy(
                dtype=float
            )
            level = float(effect(n).mean()) if n.size else np.nan
        shape = effect(counts) - level
        add(series_readings.count_shape_table(count), count, counts, shape)
        add("values", rate_models.APPLIES[count], [np.nan], [level])
    # the recency curve less its mean over the unit's rows of a well visited
    # before, where the fitted curve sums to zero; the level of a well not
    # visited before is against that mean
    recency = np.asarray(sf.RECENCY_GRID, dtype=float)
    curve, mean = np.zeros(recency.size), 0.0
    if rate_models.RECENCY_KEY in planted:
        recency_of = EFFECTS[rate_models.RECENCY_KEY]
        visited = rows[VISITED_BEFORE].to_numpy(dtype=float) == 1
        trials = rows.loc[visited, SINCE_WELL_VISIT].to_numpy(dtype=float)
        curve, mean = recency_of(recency), float(recency_of(trials).mean())
    add("recency_curves", rate_models.RECENCY_TERM, recency, curve - mean)
    level = EFFECTS[rate_models.NEVER_KEY] if rate_models.NEVER_KEY in planted else 0.0
    add("values", rate_models.NEVER_VISITED, [np.nan], [level - mean])
    lag_s, _ = eh.history_cells(settings.history_axis_constant_s)
    for past_kind, which in (("same", "self"), ("other", "other")):
        values = np.zeros(lag_s.size)
        if scenario.noise != "independent":
            values = history_kernel(animal, kind, which)(lag_s)
        add("history_curves", which, lag_s, values, past_kind)
    return out


def _kind_model_truth(swr: pd.DataFrame, no_swr: pd.DataFrame) -> pd.DataFrame:
    """The truth of the kind model (SWR given an event, log odds) from the
    two rates' truths: each term's SWR truth less its No SWR truth (exact
    under the shared risk set; ``event_kind_model``). A history curve is by
    the past event's kind: past SWR, the SWR rate's same-kind curve less the
    No SWR rate's other-kind curve; past No SWR, the SWR rate's other-kind
    curve less the No SWR rate's same-kind curve."""
    on = ["reading", "name", "point"]
    rest = swr[swr["reading"] != "history_curves"].merge(
        no_swr[no_swr["reading"] != "history_curves"],
        on=[*on, "past_kind"],
        suffixes=("_swr", "_no"),
    )
    parts = [rest.assign(truth=rest["truth_swr"] - rest["truth_no"])]
    hist_swr = swr[swr["reading"] == "history_curves"]
    hist_no = no_swr[no_swr["reading"] == "history_curves"]
    for past, swr_which, no_which in (
        ("SWR", "self", "other"),
        ("No SWR", "other", "self"),
    ):
        a = hist_swr[hist_swr["name"] == swr_which]
        b = hist_no[hist_no["name"] == no_which]
        both = a.merge(b, on=["reading", "point"], suffixes=("_swr", "_no"))
        parts.append(
            both.assign(
                name=f"past {past}",
                past_kind=past,
                truth=both["truth_swr"] - both["truth_no"],
            )
        )
    out = pd.concat(parts, ignore_index=True)
    return out[["reading", "name", "past_kind", "point", "truth"]]


def truth_table(
    rows: Mapping[tuple, pd.DataFrame],
    scenario: Scenario,
    scales: Scales,
    *,
    animal: str,
    fit_bys: Sequence[str],
    settings: rate_models.VisitRateSettings,
) -> pd.DataFrame:
    """The planted truth of one animal's data set, on the scale and axis of
    each reading (``summaries``), per unit of the fit and kind
    (the two rates, and the kind given an event, ``visit_design.
    KIND_GIVEN_AN_EVENT``).

    Every truth is that of the planted hazard of drawn starts BEFORE the event
    rule (:data:`TRUTH_OF`): where the rule drops events (the scenarios with
    ``event_rule``), the kept starts' rate differs from it, by state and near
    the pieces' ends, and the fit is expected to show that difference; the
    scenarios without the rule measure it.

    - ``values``: the simple coefficients per raw unit of their column
      (``rew``, value, uncertainty, ``rew:value``, the relative value, the
      levels after a change)
      and the value slope in rewarded time (``summaries.
      VALUE_IN_REWARDED_TIME``: the planted value slope plus the planted
      ``rew:value`` slope, per raw unit of value; 0 where neither is
      planted), with the value slope in unrewarded time (the planted value
      slope, ``VALUE_IN_UNREWARDED_TIME``) and their difference (the
      planted ``rew:value`` slope, ``VALUE_REWARDED_LESS_UNREWARDED``);
      ``rew`` is the reward effect at the unit's mean value; the reward
      effect at the events' times (``summaries.
      REWARD_AT_EVENT_TIMES``) is the same number, since no scenario plants
      a reward-by-time curve (the planted effect is the same at every time
      since arrival, so its mean over the drawn events' times is ``rew``);
      a level after a
      change is the mean of its planted curve over the unit's
      bins where the curve applies (each bin once, as the curve is
      centered); each well's level and the SD of the levels
      (``summaries.WELL_LEVEL_ESTIMANDS``, ``WELL_SD``) are 0:
      no scenario plants a well effect (the SD's estimate is above 0 by its
      noise, so its truth measures that floor). The SD's noise floor
      (``WELL_SD_NOISE_FLOOR``) has the row 0 as well, so that every reading
      has a truth; it is not a planted effect, and the floor's error against
      it is the floor itself, to be compared with the SD's.
    - ``reward_effect_curves``: the reward effect at each time since arrival
      (constant: no timing of the reward effect is planted).
    - ``value_curves``: the value as a smooth (``joint:value-smooth``) at
      each value of ``series_form.VALUE_GRID`` against value 0.5: the planted
      value slope times the value less 0.5 (a straight line; 0 where it is
      not planted). The log evidence count's slope (``joint:evidence``,
      ``models.EVIDENCE``) is 0: no scenario plants it.
    - ``lag_curves``: the reward-history coefficient at each lag.
    - ``drift_curves``: the planted drift less its mean over the unit's bins
      (the curve sums to zero over its unit's rows).
    - ``count_effect_curves_<count>``: the level plus the curve where it
      applies, at each count.
    - ``count_shape_curves_<count>``: the same less its mean over the unit's
      bins where the curve applies (NaN for a unit without such a bin).
    - ``recency_curves``: the planted curve over the trials since the well's
      previous visit less its mean over the unit's bins at a well visited
      before; the level of a well not visited before (the value
      ``models.NEVER_VISITED``) is the planted level less that mean, so with
      the curve planted alone it is not 0.
    - ``history_curves``: the planted kernel (:func:`history_kernel`) of one
      past event of the same kind and of the other kind at each lag (zero
      with the noise ``"independent"``); for the kind model, by the past
      event's kind (:func:`_kind_model_truth`).

    The truth of a term is the same in every model that has it: in a
    question's model that lacks another planted term, the term may also take
    a part of that term's effect (the reading "alone").

    Parameters
    ----------
    rows : mapping of session key to pd.DataFrame
        The animal's cohort rows of the data set (its at-risk bins; the same
        bins for both kinds), each with the covariates.
    scenario : Scenario
    scales : Scales
    animal : str
    fit_bys : sequence of {"animal", "day"}
    settings : VisitRateSettings
        The run's (the grids of the readings).

    Returns
    -------
    pd.DataFrame
        ``animal``, ``session_date``, ``epoch`` (``""`` for a part the unit
        lacks), ``fit_by``, ``kind``, ``reading``, ``name`` (the estimand id
        of a value, the design term of a curve, ``self``/``other`` or ``past
        <kind>`` for a history curve), ``past_kind``, ``point`` (NaN for a
        value), ``truth``, ``event_rule`` and ``truth_of``.
    """
    parts = []
    for fit_by, _, pooled, fields in sf.pooled_units(rows, fit_bys):
        by_kind = {
            kind: pd.DataFrame(
                _truth_rows(pooled, scenario, scales, animal, kind, settings)
            )
            for kind in KINDS
        }
        by_kind[KIND_GIVEN_AN_EVENT] = _kind_model_truth(*by_kind.values())
        for kind, table in by_kind.items():
            parts.append(table.assign(**fields, fit_by=fit_by, kind=kind))
    columns = [*SESSION_COLUMNS, "fit_by", "kind", "reading", "name", "past_kind"]
    out = pd.concat(parts, ignore_index=True)[[*columns, "point", "truth"]]
    return out.assign(event_rule=scenario.event_rule, truth_of=TRUTH_OF)


def simulated_cohort(
    sessions: Mapping[tuple, tuple],
    no_events: pd.DataFrame,
    qvals: pd.DataFrame | None,
    scenario: str,
    seed: int,
    *,
    animal: str,
    fit_bys: Sequence[str],
    settings: rate_models.VisitRateSettings,
) -> tuple[dict, dict, pd.DataFrame]:
    """One animal's cohort rows of both rate kinds from events drawn forward on
    its real visits, and the planted truth.

    Each session's in-visit bins with no event give the time, the clocks, the
    outcome and the covariates; the events are drawn there
    (:func:`draw_session`) and go through the cohort step
    (``visit_cohort.cohort_rows``) as real events do. No real event is read.

    Parameters
    ----------
    sessions : mapping of session key to (stops, port experiences, excluded)
    no_events : pd.DataFrame
        An event table with no row (the columns only).
    qvals : pd.DataFrame or None
    scenario : str
        The planted scenario (a key of :data:`SCENARIOS`).
    seed : int
        The seed of the draw.
    animal : str
    fit_bys : sequence of str
        The run's units (the truth is made for each).
    settings : VisitRateSettings
        The run's settings (the grids of the truth, the cap on the time since
        arrival of the rows: the events are drawn over the whole visit, and
        the rows after the cap are left out as real ones are; and the active
        analysis exclusions: the events are drawn on the rows they leave, and
        the rows are made from the drawn events by their labels as from real
        ones).

    Returns
    -------
    rate : dict
        ``"SWR"`` and ``"No SWR"`` -> session key -> CohortRows.
    events : dict
        Session key -> every drawn event (:func:`draw_session`: with
        ``in_tables``, the events the rows are made from).
    truth : pd.DataFrame
        :func:`truth_table`.
    """
    planted = SCENARIOS[scenario]
    # the draw runs over the whole visit (no cap): an event after the cap
    # happens, and the cohort step below leaves out the rows after it
    free = {
        key: vc.cohort_rows(
            stops,
            no_events,
            experiences,
            kind="SWR",
            excluded_intervals=excluded,
            qvals=qvals,
            visit_time_cap_s=None,
            active_exclusions=settings.analysis_exclusions,
        ).rows
        for key, (stops, experiences, excluded) in sessions.items()
    }
    scales = scales_of(free)
    rate: dict = {"SWR": {}, "No SWR": {}}
    events = {}
    for key, (stops, experiences, excluded) in sessions.items():
        events[key] = draw_session(
            free[key],
            stops,
            experiences,
            excluded,
            animal=animal,
            scenario=planted,
            scales=scales,
            seed=seed,
            key=key,
        )
        for kind in rate:
            rate[kind][key] = vc.cohort_rows(
                stops,
                table_events(events[key]),
                experiences,
                kind=kind,
                excluded_intervals=excluded,
                qvals=qvals,
                visit_time_cap_s=settings.visit_time_cap_s,
                active_exclusions=settings.analysis_exclusions,
            )
    truth = truth_table(
        {key: rows.rows for key, rows in rate["SWR"].items()},
        planted,
        scales,
        animal=animal,
        fit_bys=fit_bys,
        settings=settings,
    )
    return rate, events, truth
