"""The estimands of the visit rate model, per unit of the fit and over units.

A fit of the model gives one record per unit of the fit (``fit_by``: a
recording day or an animal, or a session for the validation and comparison;
``visit_rate.VisitRateSettings.fit_by``). Each estimand of model A's form is a
linear functional of the fit's coefficients (``visit_rate.declared_contrasts``:
the declared Q1, Q2, Q2-onset and Q7a of the by-outcome form, or the secondary
reward coefficient of the coefficient form), mapped onto each record's
coefficients by name (``terms.Design.contrast_on``, which refuses a contrast
that reads a baseline), so its variance in a unit is exact: ``c' V c`` with
``V`` the fit's Bayesian covariance (``regression.contrasts``). A unit without
a kept fit, or with a coefficient the contrast uses left out, has no value
(NaN). No other value is left out of the unit table.

The data counts of a window contrast (Q1, Q2, Q2-onset;
``visit_rate.window_support``, read in parts of at most 2 s) are recorded
beside each value: the fewest visits and at-risk seconds of each outcome over
the parts it reads. No threshold is applied before the summary over units
(the thirtieth round, 2026-11-29): a value whose window has few visits keeps
its value, and the threshold is an argument of :func:`summarize_estimands`
(``min_visits``; by default none). Where a part of a window has no visits of
an outcome, the kept value is held by the weak prior, not by data
(:func:`unit_estimands`), and the summary weighs it as any other unless a
threshold is given. Each summary row records the threshold, the units it
left out (``n_units_below_min_visits``) and the units without a finite value
(``n_units_without_value``).

Over units, each estimand is summarized for each kind and for the difference
(the window tests Q2 and Q2-onset only at the animal unit, where they are
declared tests: ``visit_rate.is_declared_test``)
between the kinds (the SWR unit value less the No SWR one, unit by unit, over
the units where both kinds have a value that passes the threshold) by
``regression.units.unit_summary`` at the records' ``fit_by`` (design note
``docs/design/2026-11-24-unit-of-fit.md``, section 7). Values of records of
different units are refused. The estimates are on the log scale (a log rate
ratio).

The difference curve of the by-outcome form (the log rate ratio after a reward
against after an omission over the time since arrival) is shown, not tested:
per unit with its simultaneous band (``bands.simultaneous_band``), and across
units with its band (``bands.across_session_band``, one row per unit). So is
model D's curve over lags 1 to 10.
"""

from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.bands import (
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
    LAGS,
    WINDOW_SUPPORT,
    WINDOW_TESTS,
    VisitRateFit,
    VisitRateSettings,
    declared_contrasts,
    difference_curve_rows,
    difference_grid,
    is_declared_test,
    lag_curve_rows,
)

__all__ = [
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


def _count_columns(record: FitRecord, estimand_id: str) -> dict:
    """The window counts beside one value: for each outcome the contrast
    reads, its fewest visits and at-risk seconds over the parts of the
    windows it reads (NaN where it reads none)."""
    entry = record.cohort_counts.get(WINDOW_SUPPORT, {}).get(estimand_id)
    out = {}
    for level, name in ((0, "omitted"), (1, "rewarded")):
        reads = (
            []
            if entry is None
            else [r for r in entry["reads"] if r["outcome"] == level]
        )
        out[f"visits_{name}"] = min((r["visits"] for r in reads), default=np.nan)
        out[f"at_risk_s_{name}"] = min((r["at_risk_s"] for r in reads), default=np.nan)
    return out


def unit_estimands(fit: VisitRateFit) -> pd.DataFrame:
    """Each estimand of model A's form in each unit of the fit, with its
    variance and, for a window contrast, its data counts.

    Parameters
    ----------
    fit : VisitRateFit
        Model A's fit of one kind (``visit_rate.fit_visit_rate``).

    Returns
    -------
    pd.DataFrame
        One row per unit and estimand: ``animal``, ``session_date``,
        ``epoch`` (``""`` for a part the unit lacks), ``fit_by``, ``kind``,
        ``settings`` (:func:`settings_id`),
        ``estimand_id``, ``estimate``, ``variance``, ``se``, and
        ``visits_omitted``, ``visits_rewarded``, ``at_risk_s_omitted``,
        ``at_risk_s_rewarded`` (``visit_rate.window_support``: the fewest
        over the parts the contrast reads of that outcome; NaN where it reads
        none). The value is computed whatever the counts. It is NaN only for
        a unit without a kept fit (not converged, or a ``no_fit`` cause) or
        with a coefficient the contrast uses left out by the fitter.

        Where a part of a window has no visits of an outcome
        (``visits_omitted`` or ``visits_rewarded`` 0), the value is not an
        estimate from data there. Each arrival curve is centered on Q2's
        window, and the second-difference penalty does not set a curve's
        mean over a part without rows, so the outcome coefficient (which is
        Q2) is held by its Normal(0, SD) weak prior: Q2 is near 0 and its
        standard error is near the prior SD
        (``VisitRateSettings.weak_prior_sd``). A synthetic check of the
        review, 2026-11-29 (3 synthetic sessions, omission visits that end
        before the window): a standard error of 0.99, 1.94 and 3.59 at prior
        SDs of 1, 2 and 4, against about 0.13 with full support.
    """
    if fit.model != "A":
        raise ValueError(f"the declared estimands are model A's, not {fit.model}'s")
    c = declared_contrasts(fit.design, fit.settings)
    rows = []
    for record in _records(fit):
        beta = np.asarray(record.coef, dtype=float)
        vcov = np.asarray(record.vcov, dtype=float)
        for estimand_id, contrast in c.items():
            counts = _count_columns(record, estimand_id)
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
                    **counts,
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


def _passes(values: pd.DataFrame, min_visits: int) -> np.ndarray:
    """Whether each value's window counts reach ``min_visits`` visits of
    each outcome it reads (a count NaN, not read, passes), shape
    ``(n_values,)``."""
    passes = np.ones(len(values), dtype=bool)
    for column in ("visits_omitted", "visits_rewarded"):
        visits = values[column].to_numpy(dtype=float)
        passes &= np.isnan(visits) | (visits >= min_visits)
    return passes


def _summary(
    values: pd.DataFrame,
    passes: np.ndarray,
    fit_by: FitBy,
    n_draws: int,
    seed: int,
    min_visits: int,
) -> dict[str, float | str]:
    """``unit_summary`` of one estimand's finite values (one per unit) that
    pass the threshold (``passes``), with the threshold, the finite values it
    left out and the units without a finite value beside it. With no such
    value the summary is NaN, with no unit."""
    finite = np.isfinite(values["estimate"].to_numpy(dtype=float))
    kept = _indexed(values[passes], fit_by, "estimate")
    if np.isfinite(kept.to_numpy()).any():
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
    return {
        **summary,
        "min_visits": min_visits,
        "n_units_below_min_visits": int((finite & ~passes).sum()),
        "n_units_without_value": int((~finite).sum()),
    }


#: The entries of a summary that are NaN when no unit has a value.
_SUMMARY_NUMBERS = ("estimate", "low", "high", "sd", "n_days", "n_sessions", "day_p")


def summarize_estimands(
    unit_values: pd.DataFrame, *, n_draws: int, seed: int, min_visits: int = 0
) -> pd.DataFrame:
    """Each estimand over the units, for each kind and for their difference.

    Parameters
    ----------
    unit_values : pd.DataFrame
        :func:`unit_estimands` of both kinds, concatenated, of one unit of the
        fit.
    n_draws, seed : int
        The bootstrap's (``units.unit_summary``), the same for every row.
    min_visits : int
        The fewest visits of each outcome that every part of a window read
        must have for a unit's value to enter the summary (the
        ``visits_omitted`` and ``visits_rewarded`` columns; an outcome the
        contrast does not read passes). The default, 0, is no threshold:
        every finite value enters (the thirtieth round). ``support.MIN_UNITS``
        (5) is the conventional value a caller may pass for a sensitivity
        row. The threshold is the same for every estimand and kind. An
        integer (a Python or NumPy integer, not a bool and not a float).
        ``unit_summary`` gives every unit the same weight and does not read
        the unit's standard error, so without a threshold a value whose
        window has no visits of an outcome (a value held by the weak prior,
        :func:`unit_estimands`) enters with the weight of a well-supported
        one.

    Returns
    -------
    pd.DataFrame
        One row per estimand and tested (``SWR``, ``No SWR``, ``SWR minus No
        SWR``): ``estimand_id``, ``tested``, the entries of
        ``unit_summary`` (on the log scale; with ``fit_by`` and ``n_units``),
        ``min_visits`` (the threshold used), ``n_units_below_min_visits``
        (the units with a finite value that the threshold left out; 0 with
        the default) and ``n_units_without_value`` (for a kind, the units of
        the table whose estimate is not finite; for the difference, the
        units of either kind without a finite difference, a unit that one
        kind lacks included). The difference is taken unit by unit, over the units
        where both kinds have a finite value and both pass the threshold; a
        unit with a finite difference is counted as left out when either
        kind is below it. The window tests (Q2 and the onset test) are
        declared tests per animal only (``visit_rate.is_declared_test``, the
        twenty-sixth round): at another unit they are left out here, and the
        unit table keeps their values and counts as a description.

    Raises
    ------
    ValueError
        If a kind is missing, the values are of more than one unit of the fit
        or of more than one setting (:func:`settings_id`), a unit has more
        than one value of an estimand and kind, or ``min_visits`` is not an
        integer of 0 or more.
    """
    if (
        isinstance(min_visits, bool | np.bool_)
        or not isinstance(min_visits, int | np.integer)
        or min_visits < 0
    ):
        raise ValueError(
            f"min_visits must be an integer of 0 or more, not {min_visits!r}"
        )
    min_visits = int(min_visits)
    missing = set(KINDS) - set(unit_values["kind"])
    if missing:
        raise ValueError(f"no unit values of {sorted(missing)}")
    fit_by = _fit_by(unit_values)
    settings = sorted(set(unit_values["settings"]))
    if len(settings) != 1:
        raise ValueError(
            f"unit values of {len(settings)} settings: the kinds' fits must share "
            "every setting (prior SD, penalties, Q1 reference, cap, form, unit)"
        )
    keys = [*_KEY, "estimand_id", "kind"]
    if unit_values.duplicated(keys).any():
        raise ValueError("a unit has more than one value of an estimand and kind")
    out = []
    for estimand_id, values in unit_values.groupby("estimand_id", sort=False):
        if estimand_id in WINDOW_TESTS and not is_declared_test(estimand_id, fit_by):
            continue
        values = values.assign(passes=_passes(values, min_visits))
        for kind in KINDS:
            of_kind = values[values["kind"] == kind]
            summary = _summary(
                of_kind,
                of_kind["passes"].to_numpy(),
                fit_by,
                n_draws,
                seed,
                min_visits,
            )
            out.append({"estimand_id": estimand_id, "tested": kind, **summary})
        estimate = values.pivot(index=list(_KEY), columns="kind", values="estimate")
        # As 1.0 and 0.0, so that a unit one kind lacks is NaN and fails,
        # without a downcast of an object column.
        passes = values.assign(passes=values["passes"].astype(float)).pivot(
            index=list(_KEY), columns="kind", values="passes"
        )
        wide = pd.DataFrame(
            {"estimate": estimate[KINDS[0]] - estimate[KINDS[1]]}
        ).reset_index()
        both = (passes[list(KINDS)] == 1.0).all(axis=1).to_numpy()
        summary = _summary(wide, both, fit_by, n_draws, seed, min_visits)
        out.append({"estimand_id": estimand_id, "tested": DIFFERENCE, **summary})
    return pd.DataFrame(out)


def _curve_rows(
    fit: VisitRateFit, C: np.ndarray, grid: np.ndarray, name: str, seed: int
) -> pd.DataFrame:
    """One row per unit and grid point of the curve ``C @ beta`` with its
    simultaneous band; NaN for a unit without a kept fit or with the curve
    left out."""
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
                    "critical": critical,
                }
            )
    return pd.DataFrame(rows)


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
    on ``visit_rate.difference_grid``). Shown, not tested.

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
    grid = difference_grid(fit.settings)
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
