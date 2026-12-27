"""Synthetic cohorts of the visit rate series' tests.

:func:`synthetic_visit_rows` lays the in-visit at-risk bins of one session as
the cohort step returns them (``visit_cohort.cohort_rows``), with zero counts.
A test draws the counts from a planted rate (:class:`PlantedClocks` and a
reward effect: :func:`constant_ratio`, :func:`from_curves`), here by
:func:`planted_cohort`, and can give each visit synthetic covariates
(:func:`with_visit_covariates`). Every fitted number on these cohorts is a
simulation number.

The random draws are part of each test: :func:`planted_cohort` draws the
rows of session ``i`` with the seed ``seed + i`` (or ``rows_seed + i``), its
covariates with ``seed + 10 + i``, and every count from one generator seeded
with ``seed``, in the order of the keys.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.analysis.replay_models.visit_covariates import (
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
    _after_first_switch,
    _before_last_switch,
    visits_since_patch_entry,
    visits_until_patch_switch,
)
from continuum_swr_replay.data_loaders.constants import WELL_PATCH_MAPPING

__all__ = [
    "ANIMAL",
    "CLOCKS",
    "DAY",
    "KEYS",
    "LOG_RATIO",
    "Planted",
    "PlantedClocks",
    "constant_ratio",
    "from_curves",
    "planted_cohort",
    "synthetic_cohort_rows",
    "synthetic_visit_rows",
    "with_visit_covariates",
]

LogCurve = Callable[[np.ndarray], np.ndarray]


def synthetic_visit_rows(
    key: tuple[str, str, str],
    *,
    n_visits: int,
    seed: int,
    bin_s: float = 0.05,
    p_reward: float = 0.6,
    two_stretch_share: float = 0.5,
    length_s: tuple[float, float] = (1.5, 8.0),
    rewarded_length_s: tuple[float, float] | None = None,
    pump_delay_s: tuple[float, float] = (0.1, 0.6),
    p_reward_of: Sequence[float] | None = None,
) -> pd.DataFrame:
    """One session's synthetic in-visit bins, as the cohort step returns them.

    A session of ``n_visits`` port experiences, one each 100 s: each of
    random length, with one or two immobile stretches (with a 0.3 s movement
    between them), bins of ``bin_s`` from each stretch's start, and the two
    clocks at the bin center. A rewarded visit's pump onset is
    ``pump_delay_s`` after its first poke-in (uniform, at most its length);
    an omission is known 0.3 s after it (or at the final poke-out). The
    outcome columns come from ``series_form.outcome_columns`` on these port
    experiences, the path the real cohort takes. The counts are zero.

    Parameters
    ----------
    key : tuple of str
        (animal, session_date, epoch).
    n_visits : int
    seed : int
    bin_s : float
        Bin width (s).
    p_reward : float
        The chance that a visit is rewarded.
    two_stretch_share : float
        The share of visits with two stretches (a visit shorter than 0.9 s
        has one).
    length_s : tuple of float
        The range of the visits' lengths (uniform).
    rewarded_length_s : tuple of float, optional
        The range of the rewarded visits' lengths; None draws them from
        ``length_s`` too.
    pump_delay_s : tuple of float
        The range of the pump onset after the first poke-in (s).
    p_reward_of : sequence of float, optional
        Each visit's chance of a reward in place of ``p_reward`` (0 for an
        omission, 1 for a reward).

    Returns
    -------
    pd.DataFrame
        One row per bin.
    """
    gap_s = 0.3
    rng = np.random.default_rng(seed)
    chance = (
        np.full(n_visits, p_reward) if p_reward_of is None else np.asarray(p_reward_of)
    )
    rewarded = rng.random(n_visits) < chance
    arrival = 100.0 * np.arange(n_visits)
    lengths, parts = np.empty(n_visits), []
    for visit in range(n_visits):
        span = rewarded_length_s if rewarded[visit] and rewarded_length_s else length_s
        length = lengths[visit] = rng.uniform(*span)
        # A visit too short for two stretches of 0.3 s and the gap has one.
        if rng.random() < two_stretch_share and length > 2 * 0.3 + gap_s:
            cut = rng.uniform(0.3, length - gap_s - 0.3)
            stretches = [(0.0, cut), (cut + gap_s, length)]
        else:
            stretches = [(0.0, length)]
        for index, (start, end) in enumerate(stretches):
            left = np.arange(start, end - 1e-9, bin_s)
            right = np.minimum(left + bin_s, end)
            center = (left + right) / 2
            parts.append(
                pd.DataFrame(
                    {
                        "well_visit_id": visit,
                        "visit_stretch_index": index,
                        "bin_start_s": arrival[visit] + left,
                        "bin_end_s": arrival[visit] + right,
                        "exposure": right - left,
                        "count": 0.0,
                        rate_models.ARRIVAL: center,
                        rate_models.LEAVING: length - center,
                    }
                )
            )
    delay = np.minimum(rng.uniform(*pump_delay_s, n_visits), lengths)
    known = arrival + np.where(rewarded, delay, np.minimum(0.3, lengths))
    ports = np.arange(n_visits) % 6
    experiences = pd.DataFrame(
        {
            "experience_id": np.arange(n_visits),
            "movement_trial_number": pd.array(
                [pd.NA, *range(1, n_visits)], dtype="Int64"
            ),
            "is_initial_experience": np.arange(n_visits) == 0,
            "is_boundary_derived": False,
            "outcome_observed": True,
            "port": ports,
            "patch": [WELL_PATCH_MAPPING[p] for p in ports],
            "arrival_time": arrival,
            "departure_time": arrival + lengths,
            "reward_on_time": np.where(rewarded, known, np.nan),
            "outcome_known_time": known,
            "is_reward": rewarded,
        }
    )
    rows = pd.concat(parts, ignore_index=True)
    rows["visit_context"] = "in_visit"
    rows["well_visit_id"] = pd.array(rows["well_visit_id"], dtype="Int64")
    rows = pd.concat([rows, rate_models.outcome_columns(rows, experiences)], axis=1)
    for column, value in zip(("animal", "session_date", "epoch"), key, strict=True):
        rows.insert(0, column, value)
    return rows


def synthetic_cohort_rows(rows: pd.DataFrame, kind: str) -> rate_models.CohortRows:
    """Synthetic rows as the cohort step gives them (no step counts but the
    rows selected)."""
    counts = {
        "bins_selected": len(rows),
        "events_selected": int(rows[rate_models.RESPONSE].sum()),
    }
    return rate_models.CohortRows(kind, rows, counts)


# --- The planted rate ----------------------------------------------------------


@dataclass(frozen=True)
class PlantedClocks:
    """The planted log-rate curves of the clocks.

    Attributes
    ----------
    arrival : callable
        ``f_s``, over time since arrival (s).
    leaving : callable
        ``f_u``, over time until leaving (s).
    """

    arrival: LogCurve
    leaving: LogCurve

    def log_rate(self, rows: pd.DataFrame) -> np.ndarray:
        """``f_s + f_u`` at each row, shape ``(n_rows,)``."""
        return self.arrival(
            rows[rate_models.ARRIVAL].to_numpy(dtype=float)
        ) + self.leaving(rows[rate_models.LEAVING].to_numpy(dtype=float))


class Planted(NamedTuple):
    """A planted rate in one session.

    Attributes
    ----------
    expected : np.ndarray, shape (n_rows,)
        The expected count of each bin.
    """

    expected: np.ndarray


def _scaled(
    rows: pd.DataFrame, log_rate: np.ndarray, total: float | None
) -> np.ndarray:
    """``exposure * exp(log_rate)``, scaled to ``total`` when given."""
    expected = rows[rate_models.EXPOSURE].to_numpy(dtype=float) * np.exp(log_rate)
    if total is not None:
        if not (total > 0 and expected.sum() > 0):
            raise ValueError("a positive total needs rows with exposure")
        expected = expected * (total / expected.sum())
    return expected


def _rewarded(rows: pd.DataFrame) -> np.ndarray:
    reward = rows[rate_models.REWARD].to_numpy(dtype=float)
    if not np.isin(reward, (0.0, 1.0)).all():
        raise ValueError(f"{rate_models.REWARD} must be 0 or 1 on every row")
    return reward


def from_curves(
    rows: pd.DataFrame,
    clocks: PlantedClocks,
    effect: LogCurve,
    *,
    total: float | None,
) -> Planted:
    """The planted rate ``log mu = b0 + f_s + f_u + g(s) * rew``: the clock
    curves ``clocks`` and the reward effect ``effect`` (``g``, over time since
    arrival), ``b0`` set so that the session's expected total is ``total``
    (when given; else ``b0 = 0``)."""
    g = effect(rows[rate_models.ARRIVAL].to_numpy(dtype=float)) * _rewarded(rows)
    return Planted(_scaled(rows, clocks.log_rate(rows) + g, total))


def constant_ratio(
    rows: pd.DataFrame,
    clocks: PlantedClocks,
    *,
    log_ratio: float,
    total: float | None = None,
) -> Planted:
    """A constant rate ratio on the rows with ``rew`` 1, ``g = log_ratio``
    (:func:`from_curves`)."""

    def effect(x: np.ndarray) -> np.ndarray:
        return np.full(np.shape(x), float(log_ratio))

    return from_curves(rows, clocks, effect, total=total)


#: Planted clocks: a fast rise after arrival (time constant 0.3 s) and a drop
#: in the last half second before leaving.
CLOCKS = PlantedClocks(
    arrival=lambda s: -1.0 * np.exp(-np.asarray(s) / 0.3),
    leaving=lambda u: -0.5 * np.exp(-((np.asarray(u) / 0.2) ** 2)),
)
#: The planted log ratio of the rate after a reward to the rate after an
#: omission.
LOG_RATIO = float(np.log(1.5))
#: Three sessions of one animal on one day.
KEYS = [("rat", "20200101", e) for e in ("02_r1", "04_r2", "06_r3")]
#: One fit for each animal, one for each day.
ANIMAL = rate_models.VisitRateSettings(fit_by="animal")
DAY = rate_models.VisitRateSettings(fit_by="day")


def with_visit_covariates(
    rows: pd.DataFrame,
    seed: int,
    missing: Sequence[int] = (),
    first_switch: int = 0,
    value_from_length: bool = False,
) -> pd.DataFrame:
    """Synthetic visit covariates, one value per visit.

    Value and uncertainty are uniform (or the value rises with the visit's
    length); a rule change every 40 visits (the first block before any
    change); a patch kept for a geometric number of visits (no switch before
    ``first_switch``; with ``first_switch`` given, the first switch is at
    that visit). The first six visits are each at a well not visited before;
    the trials since the well's previous visit are drawn for the others (2 to
    60, even on the log axis: the synthetic wells are visited in turn, so
    their own count is always 7), and the relative value of the next choice is
    uniform. The visits of ``missing`` have no qvals row; their true
    value stays in ``true_value``.

    Parameters
    ----------
    rows : pd.DataFrame
        Bins with ``well_visit_id`` (0 to n_visits - 1).
    seed : int
        The seed of the draws.
    missing : sequence of int
        The visits with no qvals row.
    first_switch : int
        The visit of the first patch switch (0: drawn like the others).
    value_from_length : bool
        The value rises with the visit's length (its rank), not drawn.

    Returns
    -------
    pd.DataFrame
        ``rows`` with the covariate columns, ``qvals_missing_reason`` and
        ``true_value``.
    """
    rng = np.random.default_rng(seed)
    visit = rows["well_visit_id"].to_numpy(dtype=int)
    n = int(visit.max()) + 1
    value = rng.uniform(0.2, 0.8, n)
    if value_from_length:
        first = rows.drop_duplicates("well_visit_id")
        length = (first[rate_models.ARRIVAL] + first[rate_models.LEAVING]).to_numpy()
        rank = np.argsort(np.argsort(length)) / max(n - 1, 1)
        value = 0.2 + 0.6 * rank
    true_value = value.copy()
    uncert = rng.uniform(0.01, 0.08, n)
    since_rule = (np.arange(n) % 40).astype(float)
    after_rule = (np.arange(n) >= 40).astype(float)
    entry = np.r_[True, rng.random(n - 1) < 0.15]
    entry[1 : max(first_switch, 1)] = False
    if first_switch:
        entry[first_switch] = True
    patch = np.cumsum(entry)  # a new patch at each entry
    since_patch = visits_since_patch_entry(patch)
    after_patch = _after_first_switch(patch)
    since_visit = np.floor(np.exp(rng.uniform(np.log(2.0), np.log(61.0), n)))
    visited = (np.arange(n) >= 6).astype(float)
    relative = rng.uniform(-0.4, 0.4, n)
    reason = np.full(n, None, dtype=object)
    for m in missing:
        value[m] = uncert[m] = since_rule[m] = after_rule[m] = relative[m] = np.nan
        reason[m] = "session_final_visit"
    return rows.assign(
        **{
            VALUE: value[visit],
            UNCERTAINTY: uncert[visit],
            SINCE_RULE_CHANGE: since_rule[visit],
            AFTER_RULE_CHANGE: after_rule[visit],
            SINCE_PATCH_SWITCH: since_patch[visit],
            AFTER_PATCH_SWITCH: after_patch[visit],
            UNTIL_PATCH_SWITCH: visits_until_patch_switch(patch)[visit],
            BEFORE_PATCH_SWITCH: _before_last_switch(patch)[visit],
            SINCE_WELL_VISIT: since_visit[visit],
            VISITED_BEFORE: visited[visit],
            RELATIVE_VALUE: relative[visit],
            "qvals_missing_reason": reason[visit],
            "true_value": true_value[visit],
        }
    )


def planted_cohort(
    keys: Sequence[tuple[str, str, str]],
    *,
    n_visits: int,
    total: float,
    seed: int,
    clocks: PlantedClocks = CLOCKS,
    log_ratio: float = LOG_RATIO,
    scenario: Callable | None = None,
    effect: Callable[[pd.DataFrame], np.ndarray] | None = None,
    covariates: dict | None = None,
    prepare: Callable | None = None,
    rows_seed: int | None = None,
    kind: str = "SWR",
    **rows_kwargs,
) -> dict[tuple, rate_models.CohortRows]:
    """Sessions of synthetic bins whose counts are drawn from a planted rate.

    Parameters
    ----------
    keys : sequence of (animal, session_date, epoch)
    n_visits : int
        The visits of each session.
    total : float
        The expected events of each session.
    seed : int
        The seed of the counts (one generator for all sessions), of the rows
        (``seed + i``) and of the covariates (``seed + 10 + i``).
    clocks, log_ratio
        The planted rate: :func:`constant_ratio` on ``clocks`` with
        ``log_ratio``.
    scenario : callable, optional
        ``scenario(rows, total)`` -> a :class:`Planted` (``expected``), in
        place of the constant ratio.
    effect : callable, optional
        ``effect(rows)`` -> a log rate added to every bin.
    covariates : dict, optional
        The arguments of :func:`with_visit_covariates` but the seed; None
        gives no covariates.
    prepare : callable, optional
        ``prepare(rows, i, rng)`` -> rows, called after the covariates and
        before the counts; ``rng`` is the generator of the counts.
    rows_seed : int, optional
        The seed of the first session's rows (``seed`` by default).
    kind : str
        The event kind of the cohort rows.
    **rows_kwargs
        Passed to :func:`synthetic_visit_rows`.

    Returns
    -------
    dict of key to rate_models.CohortRows
    """
    first_seed = seed if rows_seed is None else rows_seed
    rng = np.random.default_rng(seed)
    cohort = {}
    for i, key in enumerate(keys):
        rows = synthetic_visit_rows(
            key, n_visits=n_visits, seed=first_seed + i, **rows_kwargs
        )
        if covariates is not None:
            rows = with_visit_covariates(rows, seed + 10 + i, **covariates)
        if prepare is not None:
            rows = prepare(rows, i, rng)
        if scenario is None:
            truth = constant_ratio(rows, clocks, log_ratio=log_ratio, total=total)
        else:
            truth = scenario(rows, total)
        expected = truth.expected
        if effect is not None:
            expected = expected * np.exp(effect(rows))
        rows["count"] = rng.poisson(expected).astype(float)
        cohort[key] = synthetic_cohort_rows(rows, kind)
    return cohort
