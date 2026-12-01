"""The content series' values and curves, per unit of the fit and over units.

The readings of the content series (``content_series``) in the rate series'
table shapes (``rate.visit_rate_statistics``), so that the readings over units
of that module read these tables as they are:

- each simple coefficient of a unit (:func:`unit_estimands`): a role level
  against another leaf arm, ``rew:cur``, the value and uncertainty slopes, the
  never-visited level, the levels after a patch switch and after a rule
  change; with its variance, on one of :data:`SCALES`. A value is a log odds
  ratio of an arm's share within the event (the grouped softmax).
- each curve of a unit with its pointwise and simultaneous band, by the rate
  series' one function (``visit_rate_statistics.unit_curve_rows``):
  :func:`clock_curves` (time since arrival and time until leaving, on the
  current arm's row), :func:`drift_curves`, :func:`lag_curves` (the arm's
  reward history over lags 1 to 10), :func:`recency_curves` (trials since the
  arm's last visit, other-leaf rows) and :func:`count_effect_curves` (the level
  after the change plus the curve).
- over the animals for each kind and for SWR less No SWR, and the spread over
  days: ``visit_rate_statistics.summarize_estimands``,
  ``curve_over_animals`` and ``spread_over_days``, re-exported here.

In the length-adjusted variant every reading is at ``len = 0`` (the event of
the cohort's median log duration): the length terms are plain products with
``len``, zero there, so a reading is the same contrast of the coefficients.

Every value that cannot exist is NaN with its reason in ``why_no_value``
(``visit_rate.NO_VALUE_REASONS``). The counts along each curve's axis are
not joined yet (the rate series' ``axis_counts`` are of bins; the content
series' are not built).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.contrasts import (
    coefficient_contrast,
    evaluate_contrast,
)
from continuum_swr_replay.analysis.regression.terms import Design

from ..rate import visit_rate as vr
from ..rate import visit_rate_statistics as vs
from . import content_series as cs

__all__ = [
    "ESTIMANDS",
    "RECENCY_GRID",
    "SCALES",
    "clock_curves",
    "count_effect_curves",
    "curve_over_animals",
    "drift_curves",
    "lag_curves",
    "recency_curves",
    "spread_over_days",
    "summarize_estimands",
    "unit_estimands",
]

summarize_estimands = vs.summarize_estimands
curve_over_animals = vs.curve_over_animals
spread_over_days = vs.spread_over_days


def _slope_name(column: str) -> str:
    """The coefficient of a slope fitted on the leaf rows."""
    return f"{column}:{cs.LEAF}=1"


#: Each simple coefficient that is read: its estimand id -> its coefficient's
#: name, the column it is per SD of, and the key of its term.
ESTIMANDS: dict[str, tuple[str, str, str]] = {
    "role_current": ("role[current]", "", cs.ROLE_KEY),
    "role_previous": ("role[previous]", "", cs.ROLE_KEY),
    "rew:cur": (cs.REW_X_CUR, cs.REW_X_CUR, cs.REW_X_CUR_KEY),
    "value_arm": (_slope_name(cs.VALUE_ARM), cs.VALUE_ARM, cs.VALUE_KEY),
    "uncert_arm": (_slope_name(cs.UNCERT_ARM), cs.UNCERT_ARM, cs.UNCERTAINTY_KEY),
    "never:oth": (cs.NEVER_X_OTH, cs.NEVER_X_OTH, cs.NEVER_KEY),
    "after_patch_switch": (
        cs.PATCH_SWITCH_APPLIES,
        cs.PATCH_SWITCH_APPLIES,
        cs.PATCH_SWITCH_KEY,
    ),
    "after_rule_change": (
        cs.RULE_CHANGE_APPLIES,
        cs.RULE_CHANGE_APPLIES,
        cs.RULE_CHANGE_KEY,
    ),
}

#: The scales a coefficient is read on: per SD of its column over the unit's
#: rows where it is read (the fitted coefficient; a 0/1 column and a role
#: level are not scaled, so there it is the coefficient), and per raw unit of
#: the column.
SCALES: tuple[str, ...] = ("per_row_sd", "per_raw_unit")

#: The points of the recency curve (trials since the arm's last visit): a
#: visited other-leaf arm is at least 2 trials since its last visit.
RECENCY_GRID: tuple[int, ...] = (2, 3, 4, 6, 8, 11, 16, 23, 32, 45, 64, 100, 141, 200)


def _has(fit: cs.ContentSeriesFit, key: str) -> bool:
    return key in fit.spec.terms


def unit_estimands(
    fit: cs.ContentSeriesFit, estimand: str, *, scale: str = SCALES[0]
) -> pd.DataFrame:
    """A simple coefficient in each unit of the fit, with its variance.

    Parameters
    ----------
    fit : ContentSeriesFit
        A fit of one kind of a model with the coefficient.
    estimand : str
        One of :data:`ESTIMANDS`.
    scale : str
        One of :data:`SCALES`.

    Returns
    -------
    pd.DataFrame
        One row per unit, in the columns of
        ``visit_rate_statistics.unit_estimands``: the unit's key, ``fit_by``,
        ``kind``, ``model``, ``settings``, ``estimand_id``, ``scale``,
        ``estimate``, ``variance``, ``se``, ``why_no_value``.

    Raises
    ------
    ValueError
        For an estimand the model lacks, or a scale not in :data:`SCALES`.
    """
    if estimand not in ESTIMANDS:
        raise ValueError(f"estimand must be one of {sorted(ESTIMANDS)}: {estimand!r}")
    if scale not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}: {scale!r}")
    name, column, key = ESTIMANDS[estimand]
    if not _has(fit, key):
        raise ValueError(f"model {fit.model} has no coefficient of {key}")
    rows = []
    for record in fit.records:
        design = fit.design_of(record)
        estimate = variance = np.nan
        if design is None or not record.kept:
            why = vr.fit_not_kept(record)
        elif name not in design.coef_names:
            why = vr.term_left_out(record, key, name)
        else:
            contrast = coefficient_contrast(design.coef_names, (name,))
            value = evaluate_contrast(
                design.contrast_on(contrast, record.coef_names),
                np.asarray(record.coef, dtype=float),
                np.asarray(record.vcov, dtype=float),
            )
            factor = (
                1.0
                if scale == "per_row_sd" or not column
                else 1.0 / design.column_sd(column)
            )
            estimate = value.estimate * factor
            variance = value.variance * factor**2
            if not np.isfinite(value.estimate):
                why = vr.coefficient_left_out(record, [name])
            elif not np.isfinite(estimate):
                why = vr.no_value(vr.VALUE_NOT_FINITE)
            else:
                why = ""
        rows.append(
            {
                **vr.unit_columns(record),
                "kind": fit.kind,
                "model": fit.model,
                "settings": vs.settings_id(fit.settings),
                "estimand_id": estimand,
                "scale": scale,
                "estimate": estimate,
                "variance": variance,
                "se": float(np.sqrt(variance)),
                "why_no_value": why,
            }
        )
    return pd.DataFrame(rows)


def _probe(design: Design, n: int) -> pd.DataFrame:
    """``n`` rows at which every column the design reads is 0, the arm 0 and
    the role the reference (another leaf arm)."""
    frame = pd.DataFrame(0.0, index=np.arange(n), columns=list(design.columns))
    if cs.ROLE in frame:
        frame[cs.ROLE] = cs.rc.REFERENCE_ROLE
    return frame


def _term_rows(design: Design, term: str, frame: pd.DataFrame) -> np.ndarray:
    """The rows of the coefficient vector that give the term ``term`` at the
    probe rows ``frame``, shape ``(n, n_coef)``, zero outside its columns."""
    columns = design.by_name[term].columns
    out = np.zeros((len(frame), len(design.coef_names)))
    out[:, columns] = design.build(frame).X[:, columns]
    return out


def curve_rows(design: Design, term: str) -> Callable[[np.ndarray], np.ndarray]:
    """A smooth's map from its variable (on its own axis) to the rows of the
    coefficient vector that give the curve there, its ``by`` set to the
    level it is fitted for (``visit_rate.curve_rows`` on the series' probe
    rows)."""
    designed = design.by_name[term]
    if designed.kind != "smooth":
        raise ValueError(f"{term!r} is not a smooth term of the design")

    def rows(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        frame = _probe(design, x.size)
        frame[designed.covariate] = x
        if designed.level is not None:
            frame[designed.level[0]] = designed.level[1]
        return _term_rows(design, term, frame)

    return rows


def _curve_name(key: str) -> str:
    """The design name of the one curve a term of the series builds."""
    (name,) = vr.curve_terms(cs.TERMS[key].build(vr.VisitRateSettings()))
    return name


_CLOCK_CURVES = {
    cs.ARRIVAL_KEY: cs.ARRIVAL,
    cs.LEAVING_KEY: cs.LEAVING,
}


def clock_curves(fit: cs.ContentSeriesFit, *, seed: int) -> pd.DataFrame:
    """The clock curves on the current arm's row in each unit: the log odds
    ratio of the current arm's share at a time against its mean over the
    unit's current rows (each curve sums to zero there; the role level is the
    mean), on the rate series' clock grid (s).

    Returns
    -------
    pd.DataFrame
        As ``visit_rate_statistics.clock_curves`` without the counts:
        ``axis`` the clock column, ``point`` in s.
    """
    tables = []
    for key, clock in _CLOCK_CURVES.items():
        if not _has(fit, key):
            continue
        term = _curve_name(key)
        grid = vr.clock_grid(clock, fit.settings)
        axis = fit.settings.axis(grid)
        table = vs.unit_curve_rows(
            fit,
            lambda design, t=term, x=axis: curve_rows(design, t)(x),
            grid,
            "point",
            seed,
            (term,),
            key,
        )
        tables.append(table.assign(axis=clock))
    if not tables:
        raise ValueError(f"model {fit.model} has no clock curve")
    return pd.concat(tables, ignore_index=True)


def drift_curves(fit: cs.ContentSeriesFit, *, seed: int) -> pd.DataFrame:
    """The current arm's drift over the session in each unit, on the rate
    series' drift grid (the visit index), summing to zero over the unit's
    current rows."""
    if not _has(fit, cs.DRIFT_KEY):
        raise ValueError(f"model {fit.model} has no {cs.DRIFT_KEY}")
    term = _curve_name(cs.DRIFT_KEY)
    grid = vr.drift_grid()
    table = vs.unit_curve_rows(
        fit,
        lambda design: curve_rows(design, term)(grid),
        grid,
        "point",
        seed,
        (term,),
        cs.DRIFT_KEY,
    )
    return table.assign(axis=cs.TRIAL)


def lag_curve_rows(design: Design) -> np.ndarray:
    """The rows of the coefficient vector that give the arm's reward-history
    curve ``f(log k)`` at each lag ``k`` of ``visit_rate.LAGS``: the log odds
    ratio of an arm whose visit ``k`` back was rewarded against one whose
    visit ``k`` back did not exist, half the step from an omission to a
    reward (the coding +1/2, -1/2)."""
    term = _curve_name(cs.HISTORY_KEY)
    frame = _probe(design, len(vr.LAGS))
    frame[list(cs.ARM_REWARD_LAGS)] = np.eye(len(vr.LAGS))
    return _term_rows(design, term, frame)


def lag_curves(fit: cs.ContentSeriesFit, *, seed: int) -> pd.DataFrame:
    """The arm's reward-history curve over lags 1 to 10 in each unit
    (:func:`lag_curve_rows`), the point column ``lag``."""
    if not _has(fit, cs.HISTORY_KEY):
        raise ValueError(f"model {fit.model} has no {cs.HISTORY_KEY}")
    term = _curve_name(cs.HISTORY_KEY)
    return vs.unit_curve_rows(
        fit,
        lag_curve_rows,
        np.asarray(vr.LAGS),
        "lag",
        seed,
        (term,),
        cs.HISTORY_KEY,
    )


def recency_curves(fit: cs.ContentSeriesFit, *, seed: int) -> pd.DataFrame:
    """The other-leaf rows' curve over the trials since the arm's last visit
    in each unit, at :data:`RECENCY_GRID` (trials; the curve is over their
    log), summing to zero over the unit's other-leaf rows."""
    if not _has(fit, cs.RECENCY_KEY):
        raise ValueError(f"model {fit.model} has no {cs.RECENCY_KEY}")
    term = _curve_name(cs.RECENCY_KEY)
    grid = np.asarray(RECENCY_GRID, dtype=float)
    table = vs.unit_curve_rows(
        fit,
        lambda design: curve_rows(design, term)(np.log(grid)),
        grid,
        "point",
        seed,
        (term,),
        cs.RECENCY_KEY,
    )
    return table.assign(axis="trials_since_last_visit")


_COUNT_KEYS = {
    cs.SINCE_RULE_CHANGE: cs.RULE_CHANGE_KEY,
    cs.SINCE_PATCH_SWITCH: cs.PATCH_SWITCH_KEY,
}


def count_effect_curves(
    fit: cs.ContentSeriesFit, count: str, *, seed: int
) -> pd.DataFrame:
    """A count curve's total effect in each unit: the level where it applies
    plus the curve, at each count of ``visit_rate.COUNT_GRID`` but the last
    (the log odds ratio of a row where the curve applies against the same row
    where it does not), the point column named ``count``, as
    ``visit_rate_statistics.count_effect_curves``.

    Parameters
    ----------
    fit : ContentSeriesFit
    count : str
        ``SINCE_RULE_CHANGE`` (on the current arm's row) or
        ``SINCE_PATCH_SWITCH`` (on the leaf arms of the patch just left).
    seed : int
    """
    if count not in _COUNT_KEYS:
        raise ValueError(f"count must be one of {sorted(_COUNT_KEYS)}: {count!r}")
    key = _COUNT_KEYS[count]
    if not _has(fit, key):
        raise ValueError(f"model {fit.model} has no {key}")
    term = _curve_name(key)
    applies = cs.COUNT_APPLIES[count]
    grid = np.asarray(vr.COUNT_GRID[:-1], dtype=float)

    def rows(design: Design) -> np.ndarray:
        level = coefficient_contrast(design.coef_names, (applies,))
        return level[None, :] + curve_rows(design, term)(np.log1p(grid))

    return vs.unit_curve_rows(fit, rows, grid, count, seed, (applies, term), key)
