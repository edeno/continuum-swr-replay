"""Synthetic cohorts of the visit rate series' tests.

The bins come from the simulation engine
(``visit_rate_simulation.synthetic_visit_rows``): in-visit at-risk bins of
one session as the cohort step returns them, with zero counts. A test draws
the counts from a planted rate (``visit_rate_scenarios``), here by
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

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr
from continuum_swr_replay.analysis.replay_models.rate import (
    visit_rate_scenarios as scenarios,
)
from continuum_swr_replay.analysis.replay_models.rate.visit_covariates import (
    AFTER_PATCH_SWITCH,
    AFTER_RULE_CHANGE,
    SINCE_PATCH_SWITCH,
    SINCE_RULE_CHANGE,
    UNCERTAINTY,
    VALUE,
    _after_first_switch,
    visits_since_patch_entry,
)
from continuum_swr_replay.analysis.replay_models.rate.visit_rate_simulation import (
    synthetic_cohort_rows,
    synthetic_visit_rows,
)

__all__ = [
    "ANIMAL",
    "CLOCKS",
    "DAY",
    "KEYS",
    "LOG_RATIO",
    "planted_cohort",
    "with_visit_covariates",
]

#: Planted clocks: a fast rise after arrival (time constant 0.3 s) and a drop
#: in the last half second before leaving.
CLOCKS = scenarios.PlantedClocks(
    arrival=lambda s: -1.0 * np.exp(-np.asarray(s) / 0.3),
    leaving=lambda u: -0.5 * np.exp(-((np.asarray(u) / 0.2) ** 2)),
)
#: The planted log ratio of the rate after a reward to the rate after an
#: omission.
LOG_RATIO = float(np.log(1.5))
#: Three sessions of one animal on one day.
KEYS = [("rat", "20200101", e) for e in ("02_r1", "04_r2", "06_r3")]
#: One fit for each animal, one for each day.
ANIMAL = vr.VisitRateSettings(fit_by="animal")
DAY = vr.VisitRateSettings(fit_by="day")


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
    that visit). The visits of ``missing`` have no qvals row; their true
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
        length = (first[vr.ARRIVAL] + first[vr.LEAVING]).to_numpy()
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
    reason = np.full(n, None, dtype=object)
    for m in missing:
        value[m] = uncert[m] = since_rule[m] = after_rule[m] = np.nan
        reason[m] = "session_final_visit"
    return rows.assign(
        **{
            VALUE: value[visit],
            UNCERTAINTY: uncert[visit],
            SINCE_RULE_CHANGE: since_rule[visit],
            AFTER_RULE_CHANGE: after_rule[visit],
            SINCE_PATCH_SWITCH: since_patch[visit],
            AFTER_PATCH_SWITCH: after_patch[visit],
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
    clocks: scenarios.PlantedClocks = CLOCKS,
    log_ratio: float = LOG_RATIO,
    scenario: Callable | None = None,
    effect: Callable[[pd.DataFrame], np.ndarray] | None = None,
    covariates: dict | None = None,
    prepare: Callable | None = None,
    rows_seed: int | None = None,
    kind: str = "SWR",
    **rows_kwargs,
) -> dict[tuple, vr.CohortRows]:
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
        The planted rate: ``scenarios.constant_ratio`` on ``clocks`` with
        ``log_ratio``.
    scenario : callable, optional
        ``scenario(rows, total)`` -> a planted truth with ``expected``, in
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
        Passed to ``synthetic_visit_rows``.

    Returns
    -------
    dict of key to vr.CohortRows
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
            truth = scenarios.constant_ratio(
                rows, clocks, log_ratio=log_ratio, total=total
            )
        else:
            truth = scenario(rows, total)
        expected = truth.expected
        if effect is not None:
            expected = expected * np.exp(effect(rows))
        rows["count"] = rng.poisson(expected).astype(float)
        cohort[key] = synthetic_cohort_rows(rows, kind)
    return cohort
