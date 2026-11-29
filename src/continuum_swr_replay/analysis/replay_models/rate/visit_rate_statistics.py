"""The visit rate model's curves and values, per unit of the fit and over units.

A fit of the model gives one record per unit of the fit (``fit_by``: a
recording day or an animal, or a session for the validation and comparison;
``visit_rate.VisitRateSettings.fit_by``). The model has no declared time
window (the convention's thirty-first round). What it reports:

- The difference curve of the by-outcome form (the log rate ratio after a
  reward against after an omission over the time since arrival), per unit
  with its simultaneous band (``bands.simultaneous_band``), and across units
  with its band (``bands.across_session_band``, one row per unit). So is
  model D's curve over lags 1 to 10, and the clock curves of every form
  (:func:`clock_curves`: each centered, so only its shape has a meaning).
- The data counts along each curve's axis (:func:`axis_count_table`, from
  ``visit_rate.axis_counts``): the visits and at-risk seconds of each last
  outcome at each grid point, so that a reader sees where the data are.
  Nothing is judged on them.
- The coefficient form's one value, its reward coefficient
  (``visit_rate.SECONDARY_ESTIMAND``): a linear functional of the fit's
  coefficients (``visit_rate.declared_contrasts``), mapped onto each record's
  coefficients by name (``terms.Design.contrast_on``, which refuses a
  contrast that reads a baseline), so its variance in a unit is exact:
  ``c' V c`` with ``V`` the fit's Bayesian covariance
  (``regression.contrasts``). A unit without a kept fit, or with the
  coefficient left out, has no value (NaN). Over units it is summarized for
  each kind and for the difference between the kinds (the SWR unit value
  less the No SWR one, unit by unit) by ``regression.units.unit_summary`` at
  the records' ``fit_by`` (design note ``docs/design/2026-11-24-unit-of-fit.md``,
  section 7), with every finite value: no threshold is applied (the
  thirtieth round). Values of records of different units are refused. The
  estimates are on the log scale (a log rate ratio).
"""

from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

from continuum_swr_replay.analysis.regression.bands import (
    BAND_LEVEL,
    Band,
    across_session_band,
    simultaneous_band,
)
from continuum_swr_replay.analysis.regression.contrasts import evaluate_contrast
from continuum_swr_replay.analysis.regression.newton import CONVERGED
from continuum_swr_replay.analysis.regression.record import FitRecord
from continuum_swr_replay.analysis.regression.units import unit_summary
from continuum_swr_replay.tables.session_keys import (
    SESSION_COLUMNS,
    FitBy,
    fit_by_columns,
)

from ..declared_tests import DIFFERENCE, KINDS
from .visit_rate import (
    ARRIVAL,
    ARRIVAL_BY_OUTCOME,
    AXIS_COUNTS,
    LAGS,
    LEAVING,
    VisitRateFit,
    VisitRateSettings,
    clock_grid,
    curve_rows,
    declared_contrasts,
    difference_curve_rows,
    lag_curve_rows,
)

__all__ = [
    "axis_count_table",
    "clock_curves",
    "difference_curve_band",
    "difference_curves",
    "lag_curve_band",
    "lag_curves",
    "settings_id",
    "summarize_estimands",
    "unit_estimands",
]

#: The key columns of every unit table: the record's key (``""`` where the
#: unit has no such part, ``FitRecord``) and the unit of the fit.
_KEY = (*SESSION_COLUMNS, "fit_by")


def _records(fit: VisitRateFit) -> list[FitRecord]:
    """The fit's records, each of the fit's unit.

    Raises
    ------
    ValueError
        If a record is of another unit than ``fit.settings.fit_by``.
    """
    other = sorted({r.fit_by for r in fit.records} - {fit.settings.fit_by})
    if other:
        raise ValueError(
            f"records with fit_by {other} in a fit by {fit.settings.fit_by!r}"
        )
    return list(fit.records)


def _key(record: FitRecord) -> dict[str, str]:
    return {
        "animal": record.animal,
        "session_date": record.session_date,
        "epoch": record.epoch,
        "fit_by": record.fit_by,
    }


def _kept(record: FitRecord) -> bool:
    """A record whose fit is kept (converged, no ``no_fit`` cause)."""
    return record.status == CONVERGED and not record.no_fit


def axis_count_table(fit: VisitRateFit) -> pd.DataFrame:
    """The data counts along each curve's axis in each unit of the fit
    (``visit_rate.axis_counts``, held in each record's ``cohort_counts``).

    Parameters
    ----------
    fit : VisitRateFit
        Model A's or D's fit of one kind (``visit_rate.fit_visit_rate``).

    Returns
    -------
    pd.DataFrame
        One row per unit, axis, grid point and last outcome: the unit's key,
        ``fit_by``, ``kind``, ``axis`` (a clock column, or model D's lag
        term), ``point`` (the grid point: s on a clock, the lag on the lag
        axis), ``outcome`` (``"omitted"`` or ``"rewarded"``; on the lag axis,
        the outcome at that lag), ``visits`` and ``at_risk_s``. A clock's
        point holds the rows from it to the next point, the last point the
        rows at or beyond it. The counts are of the unit's rows, whether or
        not its fit is kept.
    """
    rows = []
    for record in _records(fit):
        for axis, counted in record.cohort_counts[AXIS_COUNTS].items():
            for outcome, visits in counted["visits"].items():
                seconds = counted["at_risk_s"][outcome]
                for point, n, t in zip(counted["grid"], visits, seconds, strict=True):
                    rows.append(
                        {
                            **_key(record),
                            "kind": fit.kind,
                            "axis": axis,
                            "point": point,
                            "outcome": outcome,
                            "visits": n,
                            "at_risk_s": t,
                        }
                    )
    return pd.DataFrame(rows)


def unit_estimands(fit: VisitRateFit) -> pd.DataFrame:
    """The coefficient form's value in each unit of the fit, with its
    variance.

    Parameters
    ----------
    fit : VisitRateFit
        Model A's fit of one kind in the coefficient form
        (``visit_rate.fit_visit_rate``).

    Returns
    -------
    pd.DataFrame
        One row per unit: ``animal``, ``session_date``, ``epoch`` (``""``
        for a part the unit lacks), ``fit_by``, ``kind``, ``settings``
        (:func:`settings_id`), ``estimand_id``, ``estimate``, ``variance``
        and ``se``. The value is NaN only for a unit without a kept fit (not
        converged, or a ``no_fit`` cause) or with the coefficient left out by
        the fitter.

    Raises
    ------
    ValueError
        For model D, or for the by-outcome form, which has no scalar value
        (``visit_rate.declared_contrasts``).
    """
    if fit.model != "A":
        raise ValueError(f"the reward coefficient is model A's, not {fit.model}'s")
    c = declared_contrasts(fit.design, fit.settings)
    rows = []
    for record in _records(fit):
        beta = np.asarray(record.coef, dtype=float)
        vcov = np.asarray(record.vcov, dtype=float)
        for estimand_id, contrast in c.items():
            value = None
            if _kept(record):
                on_fit = fit.design.contrast_on(contrast, record.coef_names)
                value = evaluate_contrast(on_fit, beta, vcov)
            estimate = np.nan if value is None else value.estimate
            variance = np.nan if value is None else value.variance
            rows.append(
                {
                    **_key(record),
                    "kind": fit.kind,
                    "settings": settings_id(fit.settings),
                    "estimand_id": estimand_id,
                    "estimate": estimate,
                    "variance": variance,
                    "se": float(np.sqrt(variance)),
                }
            )
    return pd.DataFrame(rows)


def _canonical(value: object) -> object:
    """A value in one form for each meaning: a number as a float, a mapping
    as a tuple of its items sorted by key, a sequence as a tuple, a dataclass
    as its fields by name; recursively."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return tuple(
            (f.name, _canonical(getattr(value, f.name)))
            for f in dataclasses.fields(value)
        )
    if isinstance(value, Mapping):
        items = [(_canonical(k), _canonical(v)) for k, v in value.items()]
        return ("mapping", tuple(sorted(items, key=repr)))
    if isinstance(value, list | tuple):
        return tuple(_canonical(v) for v in value)
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | float | np.integer | np.floating):
        return float(value)
    return value


def settings_id(settings: VisitRateSettings) -> str:
    """A short fingerprint of a fit's settings, carried with each unit table
    so that tables of other settings are not reduced together. It is
    canonical (:func:`_canonical`): equal settings give one id however their
    numbers are typed and their mappings ordered (the calibrated penalties
    and their records included); settings that differ in any field differ."""
    text = repr(_canonical(settings))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _fit_by(values: pd.DataFrame) -> FitBy:
    """The one unit of a table's values.

    Raises
    ------
    ValueError
        If the values are of more than one unit of the fit.
    """
    units = sorted(set(values["fit_by"]))
    if len(units) != 1:
        raise ValueError(f"values of fit_by {units}: one unit of the fit at a time")
    return units[0]


def _indexed(values: pd.DataFrame, fit_by: FitBy, column: str) -> pd.Series:
    """One value per unit, indexed by the unit's key (``unit_summary``)."""
    columns = list(fit_by_columns(fit_by))
    index = (
        pd.Index(values[columns[0]].to_numpy(), name=columns[0])
        if len(columns) == 1
        else pd.MultiIndex.from_frame(values[columns])
    )
    return pd.Series(values[column].to_numpy(dtype=float), index=index)


def _summary(
    values: pd.DataFrame, fit_by: FitBy, n_draws: int, seed: int
) -> dict[str, float | str]:
    """``unit_summary`` of one estimand's finite values (one per unit), with
    the units without a finite value beside it. With no such value the
    summary is NaN, with no unit."""
    finite = np.isfinite(values["estimate"].to_numpy(dtype=float))
    kept = _indexed(values, fit_by, "estimate")
    if finite.any():
        summary = unit_summary(kept, fit_by, n_draws=n_draws, seed=seed)
    else:
        summary = dict.fromkeys(_SUMMARY_NUMBERS, np.nan) | {
            "n_animals": 0,
            "n_animals_same_sign": 0,
            "n_draws": n_draws,
            "seed": seed,
            "fit_by": fit_by,
            "n_units": 0,
        }
    return {**summary, "n_units_without_value": int((~finite).sum())}


#: The entries of a summary that are NaN when no unit has a value.
_SUMMARY_NUMBERS = ("estimate", "low", "high", "sd", "n_days", "n_sessions", "day_p")


def summarize_estimands(
    unit_values: pd.DataFrame, *, n_draws: int, seed: int
) -> pd.DataFrame:
    """Each value over the units, for each kind and for their difference.

    Parameters
    ----------
    unit_values : pd.DataFrame
        :func:`unit_estimands` of both kinds, concatenated, of one unit of the
        fit.
    n_draws, seed : int
        The bootstrap's (``units.unit_summary``), the same for every row.

    Returns
    -------
    pd.DataFrame
        One row per estimand and tested (``SWR``, ``No SWR``, ``SWR minus No
        SWR``): ``estimand_id``, ``tested``, the entries of ``unit_summary``
        (on the log scale; with ``fit_by`` and ``n_units``) and
        ``n_units_without_value`` (for a kind, the units of the table whose
        estimate is not finite; for the difference, the units of either kind
        without a finite difference, a unit that one kind lacks included).
        Every finite value enters; the difference is taken unit by unit,
        over the units where both kinds have a finite value.

    Raises
    ------
    ValueError
        If a kind is missing, the values are of more than one unit of the fit
        or of more than one setting (:func:`settings_id`), or a unit has more
        than one value of an estimand and kind.
    """
    missing = set(KINDS) - set(unit_values["kind"])
    if missing:
        raise ValueError(f"no unit values of {sorted(missing)}")
    fit_by = _fit_by(unit_values)
    settings = sorted(set(unit_values["settings"]))
    if len(settings) != 1:
        raise ValueError(
            f"unit values of {len(settings)} settings: the kinds' fits must share "
            "every setting (prior SD, penalties, form, unit)"
        )
    keys = [*_KEY, "estimand_id", "kind"]
    if unit_values.duplicated(keys).any():
        raise ValueError("a unit has more than one value of an estimand and kind")
    out = []
    for estimand_id, values in unit_values.groupby("estimand_id", sort=False):
        for kind in KINDS:
            of_kind = values[values["kind"] == kind]
            summary = _summary(of_kind, fit_by, n_draws, seed)
            out.append({"estimand_id": estimand_id, "tested": kind, **summary})
        estimate = values.pivot(index=list(_KEY), columns="kind", values="estimate")
        wide = pd.DataFrame(
            {"estimate": estimate[KINDS[0]] - estimate[KINDS[1]]}
        ).reset_index()
        summary = _summary(wide, fit_by, n_draws, seed)
        out.append({"estimand_id": estimand_id, "tested": DIFFERENCE, **summary})
    return pd.DataFrame(out)


def _curve_rows(
    fit: VisitRateFit, C: np.ndarray, grid: np.ndarray, name: str, seed: int
) -> pd.DataFrame:
    """One row per unit and grid point of the curve ``C @ beta`` with its
    simultaneous band (``low``, ``high``; ``bands.simultaneous_band``) and its
    pointwise band (``pointwise_low``, ``pointwise_high``: the estimate plus
    or minus the normal quantile of ``BAND_LEVEL`` times ``se``); NaN for a
    unit without a kept fit or with the curve left out."""
    rows = []
    for record in _records(fit):
        C_fit = np.stack([fit.design.contrast_on(c, record.coef_names) for c in C])
        beta = np.asarray(record.coef, dtype=float)
        used = np.any(C_fit != 0.0, axis=0)
        if _kept(record) and np.isfinite(beta[used]).all():
            band = simultaneous_band(C_fit, beta, np.asarray(record.vcov), seed=seed)
            values = (band.estimate, band.se, band.low, band.high, band.critical)
        else:
            values = (*(np.full(grid.size, np.nan),) * 4, np.nan)
        estimate, se, low, high, critical = values
        for j, point in enumerate(grid):
            rows.append(
                {
                    **_key(record),
                    "kind": fit.kind,
                    name: point,
                    "estimate": estimate[j],
                    "se": se[j],
                    "low": low[j],
                    "high": high[j],
                    "pointwise_low": estimate[j] - _POINTWISE_Z * se[j],
                    "pointwise_high": estimate[j] + _POINTWISE_Z * se[j],
                    "critical": critical,
                }
            )
    return pd.DataFrame(rows)


#: The pointwise band's normal quantile, at the simultaneous band's level.
_POINTWISE_Z = float(norm.ppf(0.5 + BAND_LEVEL / 2))

#: The outcome a curve reads, by term: an arrival curve of the by-outcome
#: form reads one outcome's rows; a shared curve reads both.
_CURVE_OUTCOME = {ARRIVAL_BY_OUTCOME[0]: "omitted", ARRIVAL_BY_OUTCOME[1]: "rewarded"}


def clock_curves(fit: VisitRateFit, *, seed: int) -> pd.DataFrame:
    """The clock curves of a fit in each unit, with their bands.

    The curves are the arrival curve after an omission and after a reward
    (the by-outcome form) or the one arrival curve (the coefficient form and
    model D), and the leaving curve, each on its clock's grid
    (``visit_rate.clock_grid``). Each curve sums to zero over its pooled rows
    (of its outcome), so only its shape has a meaning: the difference of the
    curve between two times, not its level. Each curve has its own
    simultaneous band and pointwise band (:func:`_curve_rows`, as
    :func:`difference_curves`). Shown, not tested.

    The rows join the counts along the axis (:func:`axis_count_table`) on
    the unit's key, ``axis`` and ``point``, and on ``outcome`` for an arrival
    curve of the by-outcome form; a shared curve reads both outcomes' rows.

    Parameters
    ----------
    fit : VisitRateFit
        A fit of model A (either form) or model D of one kind.
    seed : int
        The bands' seed, the same in every unit and curve.

    Returns
    -------
    pd.DataFrame
        One row per unit, curve and grid point: the unit's key, ``fit_by``,
        ``kind``, ``term``, ``axis`` (the clock column), ``outcome``
        (``"omitted"``, ``"rewarded"`` or ``"both"``), ``point`` (s),
        ``estimate``, ``se``, ``low``, ``high``, ``pointwise_low``,
        ``pointwise_high`` and ``critical``. NaN for a unit without a kept
        fit or with the curve left out.
    """
    by_outcome = fit.model == "A" and fit.settings.reward_form == "by_outcome"
    arrival = tuple(ARRIVAL_BY_OUTCOME.values()) if by_outcome else (f"s({ARRIVAL})",)
    terms = [(term, ARRIVAL) for term in arrival] + [(f"s({LEAVING})", LEAVING)]
    tables = []
    for term, clock in terms:
        grid = clock_grid(clock)
        table = _curve_rows(
            fit, curve_rows(fit.design, term)(grid), grid, "point", seed
        )
        tables.append(
            table.assign(
                term=term, axis=clock, outcome=_CURVE_OUTCOME.get(term, "both")
            )
        )
    return pd.concat(tables, ignore_index=True)


def lag_curves(fit: VisitRateFit, *, seed: int) -> pd.DataFrame:
    """Model D's curve over lags in each unit of the fit, with its
    simultaneous band.

    Parameters
    ----------
    fit : VisitRateFit
        Model D's fit of one kind.
    seed : int
        The band's seed (``bands.simultaneous_band``), the same in every
        unit.

    Returns
    -------
    pd.DataFrame
        One row per unit and lag: the unit's key, ``fit_by``, ``kind``,
        ``lag``, ``estimate``, ``se``, ``low``, ``high`` and ``critical``. A
        unit without a kept fit, or with the curve left out, has NaN.
    """
    if fit.model != "D":
        raise ValueError(f"the lag curve is model D's, not {fit.model}'s")
    grid = np.asarray(LAGS)
    return _curve_rows(fit, lag_curve_rows(fit.design), grid, "lag", seed)


def difference_curves(fit: VisitRateFit, *, seed: int) -> pd.DataFrame:
    """The by-outcome form's difference curve in each unit of the fit, with
    its simultaneous band: the outcome coefficient plus the arrival curve
    after a reward less the one after an omission, the log rate ratio after a
    reward at each time since arrival (``visit_rate.difference_curve_rows``,
    on the arrival clock's grid, ``visit_rate.clock_grid``). Shown, not
    tested; its data counts are :func:`axis_count_table`'s.

    Returns
    -------
    pd.DataFrame
        One row per unit and grid point: the unit's key, ``fit_by``,
        ``kind``, ``time_since_arrival_s``, ``estimate``, ``se``, ``low``,
        ``high`` and ``critical``; NaN for a unit without a kept fit or with
        a coefficient the curve uses left out.
    """
    if fit.model != "A" or fit.settings.reward_form != "by_outcome":
        raise ValueError("the difference curve is model A's by-outcome form's")
    grid = clock_grid(ARRIVAL)
    C = difference_curve_rows(fit.design, grid)
    return _curve_rows(fit, C, grid, "time_since_arrival_s", seed)


def _band(
    curves: pd.DataFrame, point: str, points: Sequence, n_draws: int, seed: int
) -> Band:
    """The across-unit band of one kind's curves: one row per unit, with the
    animal and the day (the recording day for a session or a day; the animal
    itself for an animal) as ``across_session_band`` reads them."""
    if curves["kind"].nunique() != 1:
        raise ValueError("the curves of one kind")
    fit_by = _fit_by(curves)
    wide = curves.pivot(index=list(_KEY), columns=point, values="estimate")
    wide = wide.reset_index()
    day = wide["animal"] if fit_by == "animal" else wide["session_date"]
    return across_session_band(
        wide[list(points)].to_numpy(dtype=float),
        wide["animal"].to_numpy(),
        day.astype(str).to_numpy(),
        n_draws=n_draws,
        seed=seed,
    )


def lag_curve_band(
    curves: pd.DataFrame, *, n_draws: int, seed: int, lags: Sequence[int] = LAGS
) -> Band:
    """The lag curve across units, with its band.

    Parameters
    ----------
    curves : pd.DataFrame
        :func:`lag_curves` of one kind.
    n_draws, seed : int
        As ``bands.across_session_band`` takes them.
    lags : sequence of int
        The lags of the grid (all by default).

    Returns
    -------
    Band
    """
    return _band(curves, "lag", lags, n_draws, seed)


def difference_curve_band(curves: pd.DataFrame, *, n_draws: int, seed: int) -> Band:
    """The difference curve across units, with its band
    (``bands.across_session_band``, one row per unit), on the grid of
    :func:`difference_curves`.

    Parameters
    ----------
    curves : pd.DataFrame
        :func:`difference_curves` of one kind.
    n_draws, seed : int
        As ``bands.across_session_band`` takes them.
    """
    grid = sorted(curves["time_since_arrival_s"].unique())
    return _band(curves, "time_since_arrival_s", grid, n_draws, seed)
