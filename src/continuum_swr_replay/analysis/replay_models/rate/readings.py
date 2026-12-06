"""What is read from one fit of the visit rate series on the model's own terms.

The rows of the coefficient vector that give a curve or an effect at the
points of its axis, on the probe rows of :func:`probe`: the reward effect at
each time since arrival (:func:`reward_effect_rows`), a history curve at each
lag (:func:`history_curve_rows`), a count curve's total effect at each count
(:func:`count_effect_rows`); and each unit's simple coefficient on each scale
it can be read (:func:`slope_readings`). The models are ``models``, the fit
``fit.py``; the readings over units are ``summaries``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.design import (
    Design,
)
from continuum_swr_replay.analysis.regression.terms import (
    Slope,
)

from .. import series_readings as sr
from ..series_form import (
    NOT_IN_MODEL,
    REWARD,
    VisitRateSettings,
    coefficient_left_out,
    fit_not_kept,
    no_value,
    term_left_out,
)
from ..visit_cohort import EXPOSURE
from . import event_history as eh
from .models import (
    APPLIES,
    COUNT_CURVE_TERMS,
    HISTORY_OTHER_TERM,
    HISTORY_SELF_TERM,
    READ_SLOPES,
    REWARD_EFFECT_TERM,
    TERMS,
)

if TYPE_CHECKING:
    from .fit import VisitRateFit

__all__ = [
    "count_effect_rows",
    "history_curve_rows",
    "probe",
    "reward_effect_rows",
    "slope_readings",
]

# --- The curves on the model's own terms ---------------------------------------


def probe(design: Design, n: int) -> pd.DataFrame:
    """The rate family's probe rows (``series_readings.curve_rows``): every
    column the design reads 0 (a history column: no past event), the
    exposure 1."""
    frame = sr.probe_frame(design, n)
    frame[EXPOSURE] = 1.0
    return eh.with_empty_history(frame)


def reward_effect_rows(
    design: Design, grid_s: np.ndarray, settings: VisitRateSettings
) -> np.ndarray:
    """The rows of the coefficient vector that give the reward effect at each
    time since arrival of ``grid_s``: ``rew``'s coefficient plus the
    reward-effect curve there, the log rate ratio of a bin with ``rew`` 1
    against one with ``rew`` 0 at the same time since arrival (and the same
    other terms).

    Parameters
    ----------
    design : Design
        A unit's design with ``rew`` and the reward-effect curve.
    grid_s : np.ndarray, shape (n_points,)
        Times since arrival (s).
    settings : VisitRateSettings
        Its axis constant takes the times to the curve's log axis.

    Returns
    -------
    np.ndarray, shape (n_points, n_coef)
    """
    return sr.level_plus_curve_rows(
        design, REWARD, REWARD_EFFECT_TERM, probe, settings.axis(grid_s)
    )


def history_curve_rows(
    design: Design, term: str, grid_s: np.ndarray, settings: VisitRateSettings
) -> np.ndarray:
    """The rows of the coefficient vector that give a history curve at each
    lag of ``grid_s``: the log rate ratio of a bin with one past event of
    that kind at the lag against a bin with none within
    ``visit_cohort.MAX_LAG_S``.

    Parameters
    ----------
    design : Design
        A unit's design with the curve.
    term : str
        :data:`HISTORY_SELF_TERM` or :data:`HISTORY_OTHER_TERM`.
    grid_s : np.ndarray, shape (n_points,)
        Lags from the past event's end (s).
    settings : VisitRateSettings
        Its history axis constant takes the lags to the curve's log axis.

    Returns
    -------
    np.ndarray, shape (n_points, n_coef)
    """
    column = {
        HISTORY_SELF_TERM: eh.LOG_SAME_KIND,
        HISTORY_OTHER_TERM: eh.LOG_OTHER_KIND,
    }[term]
    grid_s = np.asarray(grid_s, dtype=float)
    frame = probe(design, grid_s.size)
    frame[column] = eh.lag_lists(
        np.log(grid_s + settings.history_axis_constant_s), np.ones(grid_s.size, int)
    )
    return sr.term_rows(design, term, frame)


def slope_readings(fit: VisitRateFit, column: str) -> pd.DataFrame:
    """A simple coefficient of each unit's fit, on each scale it can be read.

    The fitter enters a continuous slope divided by its SD over the unit's
    pooled rows (bins, ``Design.standardization_record``; the convention's
    "per SD"), and the weak penalty's prior SD is in that unit. Which scale a
    slope is reported on is not chosen here: the reader takes one.

    Parameters
    ----------
    fit : VisitRateFit
    column : str
        A slope's column (``VALUE``, ``UNCERTAINTY``, :data:`REW_X_VALUE`).

    Returns
    -------
    pd.DataFrame
        One row per unit: ``animal``, ``unit_key``, ``status``,
        ``per_bin_sd`` and ``se_per_bin_sd`` (the fitted coefficient),
        ``bin_sd`` (1 for a 0/1 column), ``per_raw_unit`` and
        ``se_per_raw_unit``, and, where the unit step recorded it
        (``covariate_scale``: value and uncertainty), ``visit_sd`` (the SD
        over the unit's visits) with ``per_visit_sd`` and ``se_per_visit_sd``,
        and ``why_no_value`` (empty for a value; else why it is NaN, one of
        :data:`NO_VALUE_REASONS` with its detail: the model has no such
        slope, the fit is not kept (its status and ``no_fit`` cause), the
        unit's design leaves the term out (with the design's reason), or the
        fitter left the coefficient out (with its reason)). The product :data:`REW_X_VALUE` has no visit SD: ``rew`` is on
        the bin clock, so the product has no one value per visit (NaN). The
        values of a unit without a kept fit are NaN.

    The weak prior (SD 2) acts per SD over the unit's bins, so its width in
    raw units differs between units (the raw width is 2 divided by
    ``bin_sd``).
    """
    rows = []
    key = next((t for t in fit.spec.terms if column in _read_slopes_of(t)), None)
    for record in fit.records:
        design = fit.design_of(record)
        entry = {
            "animal": record.animal,
            "unit_key": record.unit_key,
            "status": record.status,
        }
        b = se = sd = visit_sd = np.nan
        if key is None:
            why = no_value(NOT_IN_MODEL, column)
        elif design is None or not record.kept:
            why = fit_not_kept(record)
        elif column not in design.coef_names:
            why = term_left_out(record, key, column)
        elif column not in record.coef_names:
            why = coefficient_left_out(record, [column])
        else:
            why = ""
        if design is not None and column in design.coef_names:
            sd = design.column_sd(column)
            scale = record.model_settings.get("covariate_scale", {}).get(column, {})
            visit_sd = float(scale.get("visit_sd", np.nan))
            if column in record.coef_names and record.kept:
                j = record.coef_names.index(column)
                b, se = float(record.coef[j]), float(np.sqrt(record.vcov[j][j]))
                if not np.isfinite(b) and not why:
                    why = coefficient_left_out(record, [column])
        entry |= {
            "per_bin_sd": b,
            "se_per_bin_sd": se,
            "bin_sd": float(sd),
            "per_raw_unit": b / sd,
            "se_per_raw_unit": se / sd,
            "visit_sd": visit_sd,
            "per_visit_sd": b / sd * visit_sd,
            "se_per_visit_sd": se / sd * visit_sd,
            "why_no_value": why,
        }
        rows.append(entry)
    return pd.DataFrame(rows)


def _read_slopes_of(key: str) -> tuple[str, ...]:
    """The read slopes' columns a term key builds (:data:`READ_SLOPES`)."""
    return tuple(
        t.column
        for t in TERMS[key].build(VisitRateSettings())
        if isinstance(t, Slope) and t.column in READ_SLOPES
    )


def count_effect_rows(design: Design, count: str, grid: np.ndarray) -> np.ndarray:
    """The rows of the coefficient vector that give a count curve's total
    effect at each count of ``grid``: the level after the session's first
    real change (the slope on :data:`APPLIES`) plus the curve there, the log
    rate ratio of a bin where the curve applies against one where it does
    not.

    Parameters
    ----------
    design : Design
        A unit's design with the count curve and its level.
    count : str
        The count's column, a value of :data:`COUNT_TERMS`.
    grid : np.ndarray, shape (n_points,)
        Counts (trials or visits).

    Returns
    -------
    np.ndarray, shape (n_points, n_coef)
    """
    return sr.level_plus_curve_rows(
        design,
        APPLIES[count],
        COUNT_CURVE_TERMS[count],
        probe,
        np.log1p(np.asarray(grid, dtype=float)),
    )
