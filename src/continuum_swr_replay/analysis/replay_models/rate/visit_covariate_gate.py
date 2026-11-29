"""The collinearity gate of the rate series: the covariates alone, before a fit.

:func:`collinearity_gate` reports, for each scope (each animal, and all
animals), on the analyzed visits (one row per visit; no event is read):

- for each pair of covariates, the correlation within session (each
  covariate less its session's mean, pooled over the scope's visits);
- for each covariate, the share of its variance that is between sessions
  (a session baseline takes that part);
- for each covariate, the R^2 from all the others within session and its VIF
  (``r2_linear``, ``vif_linear``: every covariate one linear column), and the
  same with each curve covariate entered as a small spline basis
  (``r2_with_curves``; for a curve covariate, mgcv's concurvity of its basis
  on the others, ``curve_estimate`` and ``curve_worst``), so that a relation
  that is not a line is seen.

"Within session" is the session indicators projected out of every column
(``regression.collinearity.concurvity`` with the indicators as the
intercept): the fits of the series give each session its own baseline. A
covariate constant in every session (the recording day) has no variance left:
it is not measured (``not_measured``), and its between-session share is 1.

The gate reports; it drops nothing. A visit with a missing covariate is left
out of the measures of its scope and counted (``counts``).

:func:`visit_outcome_columns` gives a visit's outcome and the outcomes of the
ten visits before it in the coding of the series (+1/2 a reward, -1/2 an
omission, 0 where the session has no such visit), at the visit grain.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.behavior.design_constants import (
    REWARD_HISTORY_N_LAGS,
)
from continuum_swr_replay.analysis.regression.collinearity import (
    NOT_VARYING,
    RANK_TOL,
    concurvity,
)
from continuum_swr_replay.analysis.regression.pspline import PSplineBasis
from continuum_swr_replay.tables.columns import require_columns
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

__all__ = [
    "ALL",
    "DAY",
    "GATE_N_BASIS",
    "GateResult",
    "OUTCOME",
    "PAST_OUTCOME_COLUMNS",
    "PAIR_COLUMNS",
    "TERM_COLUMNS",
    "collinearity_gate",
    "recording_day_index",
    "visit_outcome_columns",
]

#: This visit's outcome: 1 a reward, 0 an omission.
OUTCOME = "visit_rewarded"
#: The outcomes of the ten visits before, lag 1 the visit before.
PAST_OUTCOME_COLUMNS: tuple[str, ...] = tuple(
    f"past_visit_reward_lag_{j}" for j in range(1, REWARD_HISTORY_N_LAGS + 1)
)
#: The recording day among the animal's days in the table (1 the first).
DAY = "recording_day_index"
#: The scope of all animals together.
ALL = "all"
#: The B-spline basis functions of a curve covariate (cubic, knots equally
#: spaced over the scope's range); with the sum-to-zero constraint, one
#: column fewer.
GATE_N_BASIS = 6

#: The columns of :attr:`GateResult.terms`.
TERM_COLUMNS: tuple[str, ...] = (
    "scope",
    "covariate",
    "curve",
    "n_visits",
    "n_sessions",
    "between_session_share",
    "r2_linear",
    "vif_linear",
    "r2_with_curves",
    "vif_with_curves",
    "curve_estimate",
    "curve_worst",
    "not_measured",
)
#: The columns of :attr:`GateResult.pairs`.
PAIR_COLUMNS: tuple[str, ...] = ("scope", "a", "b", "n_visits", "r_within_session")


@dataclass(frozen=True)
class GateResult:
    """The gate's tables.

    Attributes
    ----------
    terms : pd.DataFrame
        One row per scope and covariate (:data:`TERM_COLUMNS`).
    pairs : pd.DataFrame
        One row per scope and pair of covariates (:data:`PAIR_COLUMNS`).
    counts : dict
        Scope -> ``n_visits`` (its visits) and ``n_missing_any`` (those left
        out for a missing covariate).
    """

    terms: pd.DataFrame
    pairs: pd.DataFrame
    counts: dict = field(default_factory=dict)


def visit_outcome_columns(
    visits: pd.DataFrame, port_experiences: pd.DataFrame
) -> pd.DataFrame:
    """Each visit's outcome and the ten outcomes before it.

    Parameters
    ----------
    visits : pd.DataFrame
        Visits of one session (``well_visit_id``).
    port_experiences : pd.DataFrame
        The session's port experiences (``experience_id``, ``is_reward``).

    Returns
    -------
    pd.DataFrame
        On the index of ``visits``: :data:`OUTCOME` (1 or 0) and
        :data:`PAST_OUTCOME_COLUMNS` (lag ``j`` the outcome of the ``j``-th
        port experience before: +1/2, -1/2, or 0 before the session's first).
    """
    order = port_experiences.sort_values("experience_id")
    if not np.array_equal(order["experience_id"], np.arange(len(order))):
        raise ValueError("port experience IDs must be contiguous from zero")
    rewarded = order["is_reward"].to_numpy(dtype=bool)
    visit = visits["well_visit_id"].to_numpy(dtype=np.int64)
    out = pd.DataFrame(index=visits.index)
    out[OUTCOME] = rewarded[visit].astype(float)
    coded = np.where(rewarded, 0.5, -0.5)
    for j, column in enumerate(PAST_OUTCOME_COLUMNS, start=1):
        before = visit - j
        values = np.zeros(visit.size)
        values[before >= 0] = coded[before[before >= 0]]
        out[column] = values
    return out


def recording_day_index(visits: pd.DataFrame) -> pd.Series:
    """The recording day of each visit among its animal's days in ``visits``.

    1 the animal's first ``session_date`` in the table, 2 the next one, ...:
    the days recorded and analyzed, not the calendar days of training.
    """
    require_columns(visits, ["animal", "session_date"], "visits")
    return (
        visits.groupby("animal")["session_date"]
        .transform(lambda d: d.astype(str).rank(method="dense"))
        .astype(int)
        .rename(DAY)
    )


def _session_indicators(rows: pd.DataFrame) -> np.ndarray:
    codes = rows.groupby(list(SESSION_COLUMNS), sort=True).ngroup().to_numpy()
    return np.eye(codes.max() + 1)[codes]


def _curve_basis(x: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(x)), float(np.max(x))
    if not hi > lo:
        raise ValueError("a curve covariate must vary in the scope")
    return PSplineBasis(lo, hi, GATE_N_BASIS).constrained(x).design


def _measures(
    indicators: np.ndarray, blocks: dict[str, np.ndarray]
) -> dict[str, dict[str, float]]:
    """:func:`concurvity` of each block of columns on the others, the session
    indicators projected out first."""
    columns, terms, start = [indicators], {}, indicators.shape[1]
    for name, block in blocks.items():
        block = block.reshape(len(block), -1)
        terms[name] = np.arange(start, start + block.shape[1])
        columns.append(block)
        start += block.shape[1]
    X = np.column_stack(columns).astype(float)
    return concurvity(
        X,
        terms,
        np.zeros(X.shape[1]),
        intercept=list(range(indicators.shape[1])),
    )


def _vif(r2: float) -> float:
    if np.isnan(r2):
        return np.nan
    return np.inf if 1.0 - r2 <= RANK_TOL else 1.0 / (1.0 - r2)


def _scope(
    rows: pd.DataFrame, linear: Sequence[str], curves: Sequence[str], scope: str
) -> tuple[list[dict], list[dict]]:
    names = [*linear, *curves]
    indicators = _session_indicators(rows)
    values = {name: rows[name].to_numpy(dtype=float) for name in names}
    by_session = rows.groupby(list(SESSION_COLUMNS), sort=True)
    within = {
        name: values[name] - by_session[name].transform("mean").to_numpy(dtype=float)
        for name in names
    }
    flat = _measures(indicators, values)
    with_curves = _measures(
        indicators,
        {
            name: _curve_basis(values[name]) if name in curves else values[name]
            for name in names
        },
    )
    n_sessions = indicators.shape[1]
    terms = []
    for name in names:
        total = np.sum((values[name] - values[name].mean()) ** 2)
        between = 1.0 - np.sum(within[name] ** 2) / total if total > 0 else np.nan
        curve = name in curves
        r2 = flat[name]["estimate"]
        r2_curves = np.nan if curve else with_curves[name]["estimate"]
        terms.append(
            {
                "scope": scope,
                "covariate": name,
                "curve": curve,
                "n_visits": len(rows),
                "n_sessions": n_sessions,
                "between_session_share": float(between),
                "r2_linear": r2,
                "vif_linear": _vif(r2),
                "r2_with_curves": r2_curves,
                "vif_with_curves": _vif(r2_curves),
                "curve_estimate": with_curves[name]["estimate"] if curve else np.nan,
                "curve_worst": with_curves[name]["worst"] if curve else np.nan,
                "not_measured": flat[name].get("not_measured") == NOT_VARYING,
            }
        )
    pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            denominator = np.sqrt(np.sum(within[a] ** 2) * np.sum(within[b] ** 2))
            r = (
                np.sum(within[a] * within[b]) / denominator
                if denominator > 0
                else np.nan
            )
            pairs.append(
                {
                    "scope": scope,
                    "a": a,
                    "b": b,
                    "n_visits": len(rows),
                    "r_within_session": float(r),
                }
            )
    return terms, pairs


def collinearity_gate(
    visits: pd.DataFrame,
    *,
    linear: Sequence[str],
    curves: Sequence[str],
    by: str = "animal",
) -> GateResult:
    """The gate's tables for each value of ``by`` and for all visits.

    Parameters
    ----------
    visits : pd.DataFrame
        One row per analyzed visit: the session columns, ``by``, and the
        covariates.
    linear : sequence of str
        The covariates entered as one linear column each.
    curves : sequence of str
        The covariates of the curve terms: one linear column in the linear
        measures, a spline basis (:data:`GATE_N_BASIS`) in the others.
    by : str
        The column of the scopes (default ``"animal"``).

    Returns
    -------
    GateResult
    """
    names = [*linear, *curves]
    if len(set(names)) != len(names):
        raise ValueError("a covariate is named twice")
    require_columns(visits, [*SESSION_COLUMNS, by, *names], "visits")
    terms, pairs, counts = [], [], {}
    scopes = [(str(value), rows) for value, rows in visits.groupby(by, sort=True)]
    for scope, rows in [*scopes, (ALL, visits)]:
        missing = rows[names].isna().any(axis=1).to_numpy()
        counts[scope] = {"n_visits": len(rows), "n_missing_any": int(missing.sum())}
        scope_terms, scope_pairs = _scope(
            rows.loc[~missing].reset_index(drop=True), linear, curves, scope
        )
        terms += scope_terms
        pairs += scope_pairs
    return GateResult(
        pd.DataFrame(terms, columns=list(TERM_COLUMNS)),
        pd.DataFrame(pairs, columns=list(PAIR_COLUMNS)),
        counts,
    )
