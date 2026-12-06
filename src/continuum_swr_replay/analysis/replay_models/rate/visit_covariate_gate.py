"""The collinearity gate of the rate series: the covariates alone, before a fit.

:func:`collinearity_gate` reports, for each scope (each animal, and all
animals), on the analyzed visits (one row per visit; no event is read):

- for each pair of covariates, the correlation within session (each
  covariate less its session's mean, pooled over the scope's visits);
- for each covariate, the share of its variance that is between sessions
  (a session baseline takes that part);
- for each covariate, the R^2 from all the others within session and its VIF
  (``r2_linear``, ``vif_linear``: every covariate one linear column), and the
  same with each curve covariate entered as the basis the model gives its
  curve (``r2_with_curves``; for a curve covariate, mgcv's concurvity of its
  basis on the others, ``curve_estimate`` and ``curve_worst``), so that a
  relation that is not a line is seen.

"Within session" is the session indicators projected out of every column
(``regression.collinearity.concurvity`` with the indicators as the
intercept): the fits of the series give each session its own baseline. A
covariate constant in every session (the recording day) has no variance left:
it is not measured (``not_measured``), and its between-session share is 1.

**What the gate weights.** It weights each visit once and reads the visit's
whole outcome (rewarded or not). The rate model weights its bins by their
at-risk seconds (a long visit counts more) and reads ``rew`` on the bin
clock (0 before the pump onset), so its collinearity differs from the gate's
by that weighting; the gate is a view of the design at the visit grain.

The gate reports; it drops nothing. A visit with a missing covariate is left
out of the measures of its scope and counted (``counts``); a scope where every
visit lacks a covariate is skipped and counted.

:func:`model_curve_bases` gives each curve covariate's basis as the model
builds it (``models``: the drift's P-spline on the visit index, the
count curves' on ``log(1 + n)``), with the sum-to-zero constraint on the
scope's visits.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.collinearity import (
    NOT_VARYING,
    concurvity,
    vif,
)
from continuum_swr_replay.analysis.regression.design import (
    smooth_basis,
)
from continuum_swr_replay.analysis.regression.terms import (
    Smooth,
)
from continuum_swr_replay.columns import require_columns
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS
from continuum_swr_replay.tables.standardization import Reference, attach_standardized

from ..covariate_timing import assert_predictor_timing
from ..visit_covariates import MISSING_REASONS, VISIT_COVARIATES
from . import models as rate_models

__all__ = [
    "ALL",
    "DAY",
    "GateResult",
    "PAIR_COLUMNS",
    "STANDARDIZATION_SUPPORT",
    "TERM_COLUMNS",
    "check_in_visit_timing",
    "collinearity_gate",
    "missing_counts",
    "model_curve_bases",
    "recording_day_index",
    "scale_reference",
]

#: The recording day among the animal's days in the table (1 the first).
DAY = "recording_day_index"
#: The scope of all animals together.
ALL = "all"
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
        out for a missing covariate); a scope with no visit left (every
        visit lacks a covariate) has no rows in the tables and ``skipped``
        (why).
    """

    terms: pd.DataFrame
    pairs: pd.DataFrame
    counts: dict = field(default_factory=dict)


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


def _model_smooth(key: str) -> Smooth:
    """The ``Smooth`` the series term ``key`` builds (``models.TERMS``)."""
    (smooth,) = [
        t
        for t in rate_models.TERMS[key].build(rate_models.VisitRateSettings())
        if isinstance(t, Smooth)
    ]
    return smooth


def model_curve_bases() -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    """Each curve covariate of the series -> its basis as the model builds it.

    The basis of the model's own ``Smooth`` (``models.TERMS``;
    ``design.smooth_basis``): the drift's on the visit index
    (:data:`series_form.TRIAL`), a count's (:data:`models.COUNT_TERMS`) on
    ``log(1 + n)``. Each is clamped to its range and constrained to sum to
    zero over the rows given. The count curves' ``by`` (where a curve
    applies) is not read: the gate sees the count from the session's start.
    """
    drift = _model_smooth(rate_models.DRIFT_KEY)

    def count_basis(key: str) -> Callable[[np.ndarray], np.ndarray]:
        smooth = _model_smooth(key)
        return lambda x: smooth_basis(smooth, np.log1p(x))

    return {
        rate_models.TRIAL: partial(smooth_basis, drift),
        **{column: count_basis(key) for key, column in rate_models.COUNT_TERMS.items()},
    }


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


def _scope(
    rows: pd.DataFrame,
    linear: Sequence[str],
    curves: Mapping[str, Callable[[np.ndarray], np.ndarray]],
    scope: str,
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
            name: curves[name](values[name]) if name in curves else values[name]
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
                "vif_linear": vif(r2),
                "r2_with_curves": r2_curves,
                "vif_with_curves": vif(r2_curves),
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
    curves: Mapping[str, Callable[[np.ndarray], np.ndarray]],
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
    curves : mapping of str to callable
        The covariates of the curve terms -> their basis (values of the
        scope's visits -> columns; :func:`model_curve_bases`): one linear
        column in the linear measures, the basis in the others.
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
        if missing.all():
            counts[scope]["skipped"] = "no visit has every covariate"
            continue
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


#: The support label of :func:`scale_reference`.
STANDARDIZATION_SUPPORT = "analyzed_well_visits"


def missing_counts(visits: pd.DataFrame, by: str = "animal") -> pd.DataFrame:
    """The missing values of each covariate and the visits of each missing
    reason, by ``by`` and over all visits.

    Parameters
    ----------
    visits : pd.DataFrame
        :func:`visit_covariates`' rows of any sessions.
    by : str
        The column to count by.

    Returns
    -------
    pd.DataFrame
        Index the values of ``by`` and ``"all"``; columns ``n_visits``, one
        per covariate (its missing values) and one per reason of
        :data:`MISSING_REASONS`.
    """
    missing = visits[list(VISIT_COVARIATES)].isna().assign(n_visits=1)
    for reason in MISSING_REASONS:
        missing[reason] = (visits["qvals_missing_reason"] == reason).to_numpy()
    missing[by] = visits[by].to_numpy()
    table = missing.groupby(by).sum()
    table.loc["all"] = table.sum()
    return table[["n_visits", *VISIT_COVARIATES, *MISSING_REASONS]].astype(int)


def scale_reference(
    visits: pd.DataFrame, columns: Sequence[str] = VISIT_COVARIATES
) -> Reference:
    """Each covariate's mean and SD over the visits given, by the project's
    rule (``tables.standardization.attach_standardized``: pooled, population
    SD, missing values left out).

    Returns
    -------
    dict
        Column -> ``mean``, ``std``, ``support`` (:data:`STANDARDIZATION_SUPPORT`)
        and ``n_reference_rows``. A slope per raw unit times ``std`` is the
        slope per SD of these visits.
    """
    _, reference = attach_standardized(
        visits[list(columns)].copy(),
        list(columns),
        support_label=STANDARDIZATION_SUPPORT,
    )
    return reference


def check_in_visit_timing(predictors: Sequence[str]) -> None:
    """Refuse a predictor that is not known on every bin inside a well visit.

    ``covariate_timing.assert_predictor_timing(predictors, in_visit_bin=True)``:
    the values of the visited well and the outcome on the bin clock pass; a
    post-outcome or future-referencing column is refused.
    """
    assert_predictor_timing(list(predictors), in_visit_bin=True)
