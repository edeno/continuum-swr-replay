"""The visit rate series' curves and values, per unit of the fit and over units.

A fit of a model of the series gives one record per unit of the fit
(``fit_by``: a recording day or an animal, or a session for the validation
and comparison; ``visit_rate.VisitRateSettings.fit_by``), each with its own
design (``visit_rate.VisitRateFit.designs``). The series has no declared time
window and no single reading point (the convention's thirty-first round), and
no unit is left out for few data (the thirtieth round): a unit with few data
stays, with its counts.

Every curve is read in the same four ways, in the same columns:

- (a) Each unit's curve with its pointwise and its simultaneous band, from
  one function (:func:`_curve_rows`): ``estimate``, ``se``,
  ``pointwise_low``, ``pointwise_high``, ``low``, ``high``, ``critical``.
  The curve tables: :func:`clock_curves` (the arrival and the leaving curve,
  each summing to zero over its unit's rows, so that only its shape has a
  meaning), :func:`reward_effect_curves` (``rew``'s coefficient plus the
  reward-effect curve), :func:`lag_curves` (the reward history over lags 1
  to 10), :func:`history_curves` (one past event of a kind at a lag from its
  end against none within 5 s), :func:`drift_curves` (the drift over the
  session) and :func:`count_effect_curves` (the level after the session's
  first real change plus the curve over the trials since the rule change or
  the visits since the patch switch). Every row carries its unit's key,
  ``kind``, ``model`` and ``term``.
- (b) The data counts along the axis, joined to each point: on a time,
  visit or count axis the ``visits_<state>``, ``bins_<state>`` and
  ``at_risk_s_<state>`` of ``visit_rate.STATES`` (on the lag axis of the
  reward history, of ``visit_rate.PAST_STATES``) in the point's cell
  (:func:`axis_count_table`); on the history's lag axis the counts of
  ``event_history.history_counts``. Nothing is judged on them.
- (c) The curve over the animals (:func:`curve_over_animals`) on the grid of
  the unit tables: at each point the mean of the animals' curves (at a day or
  a session, the mean over the animals of each animal's mean over its days),
  with the interval over animals of every scalar of the series
  (``regression.units.unit_summary``) as the pointwise band and the
  simultaneous band of ``bands.across_session_band``, and the counts summed
  over the units.
- (d) The spread over days inside each animal (:func:`spread_over_days`):
  each day's curve is the day fit's own row; at each point, per animal, the
  number of days with a value, their mean, SD, smallest and largest.

The simple coefficients that are read (``rew``, value, ``rew:value``,
uncertainty and the levels after a change; ``visit_rate.READ_SLOPES``) are
read the same way: each unit's value with its variance
(:func:`unit_estimands`, on the scale asked for), the value over the
animals for each kind and for the difference between the kinds
(:func:`summarize_estimands`, ``units.unit_summary``), and the spread over
days (:func:`spread_over_days`). A coefficient is a linear functional of the
fit's coefficients, mapped onto each record's coefficients by name
(``terms.Design.contrast_on``, which refuses a contrast that reads a
baseline), so its variance in a unit is exact: ``c' V c`` with ``V`` the
fit's Bayesian covariance (``regression.contrasts``). A unit without a kept
fit, or with the coefficient left out, has no value (NaN) and is counted.
Values of records of different units are refused. The estimates are on the
log scale (a log rate ratio).

The bands of one unit are conditional on the penalties REML chose (no
correction for the choice is implemented). The band over the animals
resamples the units' point estimates; it does not carry each unit's own
uncertainty.
"""

from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.stats import t as student_t

from continuum_swr_replay.analysis.regression.bands import (
    BAND_LEVEL,
    across_session_band,
    simultaneous_band,
)
from continuum_swr_replay.analysis.regression.contrasts import (
    coefficient_contrast,
    evaluate_contrast,
)
from continuum_swr_replay.analysis.regression.newton import CONVERGED
from continuum_swr_replay.analysis.regression.record import FitRecord
from continuum_swr_replay.analysis.regression.terms import Design
from continuum_swr_replay.analysis.regression.units import unit_summary
from continuum_swr_replay.analysis.shared_statistics import draws_sd_scale
from continuum_swr_replay.tables.session_keys import (
    SESSION_COLUMNS,
    FitBy,
    fit_by_columns,
)

from ..declared_tests import DIFFERENCE, KINDS
from . import event_history as eh
from .visit_rate import (
    APPLIES,
    ARRIVAL,
    ARRIVAL_TERM,
    AXIS_COUNTS,
    COUNT_GRID,
    COUNT_TERMS,
    DRIFT_TERM,
    HISTORY_OTHER_TERM,
    HISTORY_SELF_TERM,
    LAG_TERM,
    LAGS,
    LEAVING,
    LEAVING_TERM,
    LOG_COUNT,
    MODELS,
    REW_X_VALUE,
    REWARD,
    REWARD_EFFECT_TERM,
    SINCE_PATCH_SWITCH,
    SINCE_RULE_CHANGE,
    TRIAL,
    UNCERTAINTY,
    VALUE,
    VisitRateFit,
    VisitRateSettings,
    clock_grid,
    count_effect_rows,
    curve_rows,
    drift_grid,
    history_curve_rows,
    lag_curve_rows,
    reward_effect_rows,
    slope_bin_sd,
)

__all__ = [
    "ESTIMANDS",
    "REWARD_ESTIMAND",
    "SCALES",
    "axis_count_table",
    "clock_curves",
    "count_effect_curves",
    "curve_over_animals",
    "drift_curves",
    "history_curves",
    "lag_curves",
    "reward_effect_curves",
    "settings_id",
    "spread_over_days",
    "summarize_estimands",
    "unit_estimands",
]

#: The estimand id of the coefficient of ``rew``.
REWARD_ESTIMAND = "rew"

#: Each simple coefficient that is read (``visit_rate.READ_SLOPES``): its
#: estimand id -> its column and the key of its term in the series.
ESTIMANDS: dict[str, tuple[str, str]] = {
    REWARD_ESTIMAND: (REWARD, "rew"),
    VALUE: (VALUE, "value"),
    UNCERTAINTY: (UNCERTAINTY, "uncert"),
    REW_X_VALUE: (REW_X_VALUE, "rew:value"),
    **{APPLIES[count]: (APPLIES[count], key) for key, count in COUNT_TERMS.items()},
}

#: The scales a simple coefficient is read on (``visit_rate.slope_readings``):
#: per SD of its column over the unit's bins (the fitted coefficient; a 0/1
#: column is not scaled, so there it is the coefficient itself), per raw unit
#: of the column, and per SD over the unit's visits (only where the unit step
#: recorded that SD). Which one is reported is not chosen here.
SCALES: tuple[str, ...] = ("per_bin_sd", "per_raw_unit", "per_visit_sd")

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
        A fit of one kind (``visit_rate.fit_visit_rate``).

    Returns
    -------
    pd.DataFrame
        One row per unit, axis, grid point and state: the unit's key,
        ``fit_by``, ``kind``, ``model``, ``axis`` (a clock column, the visit
        index, a count column, or the reward-history curve's term), ``point``
        (the grid point: s on a clock, the visit index on the drift, the
        count on a count axis, the lag on the lag axis), ``state`` (on a
        time, visit or count axis one of ``visit_rate.STATES``: an omission
        visit, a rewarded visit before its pump onset, after it; on the lag
        axis the past outcome: ``omission``, ``rewarded`` or ``unknown``),
        and the measures of the fit's family (``fit.family.axis_measures``):
        for a rate ``visits``, ``bins`` and ``at_risk_s``; for the kind given
        an event ``visits``, ``swr_events`` and ``no_swr_events``. A point
        holds the rows of its cell (``visit_rate.clock_cells``), the last
        cell also those beyond the axis's range. The counts are of the unit's
        rows, whether or not its fit is kept.
    """
    measures = fit.family.axis_measures
    rows = []
    for record in _records(fit):
        for axis, counted in record.cohort_counts.get(AXIS_COUNTS, {}).items():
            for state in counted[measures[0]]:
                for j, point in enumerate(counted["grid"]):
                    rows.append(
                        {
                            **_key(record),
                            "kind": fit.kind,
                            "model": fit.model,
                            "axis": axis,
                            "point": point,
                            "state": state,
                            **{m: counted[m][state][j] for m in measures},
                        }
                    )
    return pd.DataFrame(rows)


def _with_axis_counts(
    curves: pd.DataFrame, fit: VisitRateFit, axis: str, point: str
) -> pd.DataFrame:
    """``curves`` with the counts of each point's cell on ``axis`` in each
    state (``<measure>_<state>``, each of the family's measures,
    :func:`axis_count_table`), joined on the
    unit's key and the point (named ``point`` in ``curves``); NaN for a
    unit with no counts.

    Raises
    ------
    ValueError
        If the counts do not join one to one.
    """
    counts = axis_count_table(fit)
    counts = counts[counts["axis"] == axis] if not counts.empty else counts
    if counts.empty:
        return curves
    wide = counts.pivot_table(
        index=[*_KEY, "point"], columns="state", values=list(fit.family.axis_measures)
    )
    wide.columns = [f"{measure}_{state}" for measure, state in wide.columns]
    wide = wide.reset_index().rename(columns={"point": point})
    joined = curves.merge(wide, on=[*_KEY, point], how="left", validate="many_to_one")
    if len(joined) != len(curves):
        raise ValueError(f"the counts on {axis} do not join the curve's points")
    return joined


def _estimand(fit: VisitRateFit, estimand: str) -> str:
    """The column of a simple coefficient the fit's model has.

    Raises
    ------
    ValueError
        If ``estimand`` is not one of :data:`ESTIMANDS` or the model lacks it.
    """
    if estimand not in ESTIMANDS:
        raise ValueError(f"estimand must be one of {sorted(ESTIMANDS)}: {estimand!r}")
    column, term = ESTIMANDS[estimand]
    if not _has(fit, term):
        raise ValueError(f"model {fit.model} has no coefficient of {term}")
    return column


def _scale_factor(design: Design, record: FitRecord, column: str, scale: str) -> float:
    """The factor that takes the fitted coefficient of ``column`` (per SD
    over the unit's bins) to ``scale`` (:data:`SCALES`)."""
    if scale == "per_bin_sd":
        return 1.0
    bin_sd = slope_bin_sd(design, column)
    if scale == "per_raw_unit":
        return 1.0 / bin_sd
    visit = record.model_settings.get("covariate_scale", {}).get(column, {})
    return float(visit.get("visit_sd", np.nan)) / bin_sd


def unit_estimands(
    fit: VisitRateFit, estimand: str = REWARD_ESTIMAND, *, scale: str = SCALES[0]
) -> pd.DataFrame:
    """A simple coefficient in each unit of the fit, with its variance.

    Parameters
    ----------
    fit : VisitRateFit
        A fit of one kind of a model with the coefficient.
    estimand : str
        One of :data:`ESTIMANDS`: :data:`REWARD_ESTIMAND` (the default; in B2
        the one constant reward effect, in B3 and after the mean reward
        effect over the unit's rewarded rows), value, uncertainty,
        ``rew:value``, or a level after a change.
    scale : str
        One of :data:`SCALES` (default: the fitted coefficient). For ``rew``
        and the levels (0/1 columns) the first two are the same, and there
        is no visit SD.

    Returns
    -------
    pd.DataFrame
        One row per unit: ``animal``, ``session_date``, ``epoch`` (``""``
        for a part the unit lacks), ``fit_by``, ``kind``, ``model``,
        ``settings`` (:func:`settings_id`), ``estimand_id``, ``scale``,
        ``estimate``, ``variance`` and ``se``. The value is NaN for a unit
        without a kept fit (not converged, or a ``no_fit`` cause), with the
        coefficient left out by the fitter, or with no SD of the scale.

    Raises
    ------
    ValueError
        For an estimand the model lacks, or a scale not in :data:`SCALES`.
    """
    column = _estimand(fit, estimand)
    if scale not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}: {scale!r}")
    rows = []
    for record in _records(fit):
        design = fit.design_of(record)
        estimate = variance = np.nan
        if design is not None and _kept(record) and column in design.coef_names:
            contrast = coefficient_contrast(design.coef_names, (column,))
            on_fit = design.contrast_on(contrast, record.coef_names)
            value = evaluate_contrast(
                on_fit,
                np.asarray(record.coef, dtype=float),
                np.asarray(record.vcov, dtype=float),
            )
            if value is not None:
                factor = _scale_factor(design, record, column, scale)
                estimate = value.estimate * factor
                variance = value.variance * factor**2
        rows.append(
            {
                **_key(record),
                "kind": fit.kind,
                "model": fit.model,
                "settings": settings_id(fit.settings),
                "estimand_id": estimand,
                "scale": scale,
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
        fit (one or more estimands and scales).
    n_draws, seed : int
        The bootstrap's (``units.unit_summary``), the same for every row.

    Returns
    -------
    pd.DataFrame
        One row per estimand, scale and tested (``SWR``, ``No SWR``, ``SWR
        minus No SWR``): ``estimand_id``, ``scale``, ``tested``, the entries
        of ``unit_summary`` (on the log scale; with ``fit_by`` and
        ``n_units``) and ``n_units_without_value`` (for a kind, the units of
        the table whose estimate is not finite; for the difference, the
        units of either kind without a finite difference, a unit that one
        kind lacks included). Every finite value enters; the difference is
        taken unit by unit, over the units where both kinds have a finite
        value.

    Raises
    ------
    ValueError
        If a kind is missing, the values are of more than one unit of the fit
        or of more than one setting (:func:`settings_id`), or a unit has more
        than one value of an estimand, scale and kind.
    """
    missing = set(KINDS) - set(unit_values["kind"])
    if missing:
        raise ValueError(f"no unit values of {sorted(missing)}")
    fit_by = _fit_by(unit_values)
    settings = sorted(set(unit_values["settings"]))
    if len(settings) != 1:
        raise ValueError(
            f"unit values of {len(settings)} settings: the kinds' fits must share "
            "every setting (prior SD, axis, held penalties, unit)"
        )
    keys = [*_KEY, "estimand_id", "scale", "kind"]
    if unit_values.duplicated(keys).any():
        raise ValueError(
            "a unit has more than one value of an estimand, scale and kind"
        )
    out = []
    grouped = unit_values.groupby(["estimand_id", "scale"], sort=False)
    for (estimand_id, scale), values in grouped:
        named = {"estimand_id": estimand_id, "scale": scale}
        for kind in KINDS:
            of_kind = values[values["kind"] == kind]
            summary = _summary(of_kind, fit_by, n_draws, seed)
            out.append({**named, "tested": kind, **summary})
        estimate = values.pivot(index=list(_KEY), columns="kind", values="estimate")
        wide = pd.DataFrame(
            {"estimate": estimate[KINDS[0]] - estimate[KINDS[1]]}
        ).reset_index()
        summary = _summary(wide, fit_by, n_draws, seed)
        out.append({**named, "tested": DIFFERENCE, **summary})
    return pd.DataFrame(out)


def _curve_rows(
    fit: VisitRateFit,
    C_of: Callable[[Design], np.ndarray],
    grid: np.ndarray,
    name: str,
    seed: int,
    terms: Sequence[str],
) -> pd.DataFrame:
    """One row per unit and grid point of the curve ``C @ beta`` (``C`` from
    the unit's design, ``C_of(design)``) with its simultaneous band (``low``,
    ``high``; ``bands.simultaneous_band``) and its pointwise band
    (``pointwise_low``, ``pointwise_high``: the estimate plus or minus the
    normal quantile of ``BAND_LEVEL`` times ``se``); NaN for a unit without
    a kept fit, with the curve left out, or whose design lacks a term of
    ``terms`` (the design terms ``C`` reads). Beside each point, the curve's
    ``term`` (the last of ``terms``) and how its penalty was set
    (``penalty_set``, ``log_penalty``, ``at_boundary``: the record's
    ``log_penalty`` entry).

    The bands of a unit are conditional on the penalties REML chose: they
    do not include the uncertainty of the choice of the smoothing parameters
    (no such correction is implemented)."""
    rows = []
    for record in _records(fit):
        design = fit.design_of(record)
        C = (
            C_of(design)
            if design is not None and all(t in design.by_name for t in terms)
            else None
        )
        beta = np.asarray(record.coef, dtype=float)
        values = (*(np.full(grid.size, np.nan),) * 4, np.nan)
        if C is not None:
            C_fit = np.stack([design.contrast_on(c, record.coef_names) for c in C])
            used = np.any(C_fit != 0.0, axis=0)
            if _kept(record) and np.isfinite(beta[used]).all():
                band = simultaneous_band(
                    C_fit, beta, np.asarray(record.vcov), seed=seed
                )
                values = (band.estimate, band.se, band.low, band.high, band.critical)
        estimate, se, low, high, critical = values
        penalty = record.log_penalty.get(terms[-1], {})
        for j, point in enumerate(grid):
            rows.append(
                {
                    **_key(record),
                    "kind": fit.kind,
                    "model": fit.model,
                    "settings": settings_id(fit.settings),
                    "term": terms[-1],
                    "penalty_set": penalty.get("set", ""),
                    "log_penalty": penalty.get("log_penalty"),
                    "at_boundary": penalty.get("at_boundary"),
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
    table = pd.DataFrame(rows)
    # one dtype for the penalty columns in every table, so that a table whose
    # curve has no chosen value (all None) concatenates cleanly
    table["log_penalty"] = table["log_penalty"].astype(float)
    table["at_boundary"] = table["at_boundary"].astype(object)
    return table


#: The pointwise band's normal quantile, at the simultaneous band's level.
_POINTWISE_Z = float(norm.ppf(0.5 + BAND_LEVEL / 2))

#: The clock curves: a term key of the series -> its design term and clock.
_CLOCK_CURVES = {
    "s(t_arr)": (ARRIVAL_TERM, ARRIVAL),
    "s(t_leave)": (LEAVING_TERM, LEAVING),
}


def _has(fit: VisitRateFit, key: str) -> bool:
    """Whether the fit's model has the term ``key``: its records' terms (a
    model of ``MODELS`` or a question's model on B4, ``visit_rate.on_b4``)."""
    if fit.model in MODELS:
        return key in MODELS[fit.model].terms
    return any(key in r.model_settings.get("terms", ()) for r in fit.records)


def clock_curves(fit: VisitRateFit, *, seed: int) -> pd.DataFrame:
    """The clock curves of a fit in each unit, with their bands and the
    counts along their axes.

    The curves are the arrival curve shared by both values of ``rew`` and the
    leaving curve, those the model has, each on its clock's grid in seconds
    (``visit_rate.clock_grid``; the curve is on the log axis). Each curve
    sums to zero over its unit's rows, so only its shape has a meaning: the
    difference of the curve between two times, not its level. Each curve has
    its own simultaneous band and pointwise band (:func:`_curve_rows`).
    Shown, not tested. The curve reads the rows of both values of ``rew``.
    The leaving clock counts down to the final poke-out, so the leaving
    curve describes and uses the future; the event rule alone lowers it in
    the last moments before the poke-out (``event_rule_drop.expected_drop``
    gives that drop on the same points).

    Parameters
    ----------
    fit : VisitRateFit
        A fit of one kind of a model with a clock curve.
    seed : int
        The bands' seed, the same in every unit and curve.

    Returns
    -------
    pd.DataFrame
        One row per unit, curve and grid point: the unit's key, ``fit_by``,
        ``kind``, ``model``, ``term``, ``axis`` (the clock column), ``point``
        (s), ``estimate``, ``se``, ``low``, ``high``, ``pointwise_low``,
        ``pointwise_high``, ``critical``, ``penalty_set``, ``log_penalty``,
        ``at_boundary``, and the counts of the point's cell in each state
        (``visits_<state>``, ``bins_<state>``, ``at_risk_s_<state>``). NaN
        for a unit without a kept fit or with the curve left out.
    """
    tables = []
    for key, (term, clock) in _CLOCK_CURVES.items():
        if not _has(fit, key):
            continue
        grid = clock_grid(clock, fit.settings)
        axis = fit.settings.axis(grid)
        table = _curve_rows(
            fit,
            lambda design, t=term, x=axis: curve_rows(design, t)(x),
            grid,
            "point",
            seed,
            (term,),
        )
        table = _with_axis_counts(table.assign(axis=clock), fit, clock, "point")
        tables.append(table)
    if not tables:
        raise ValueError(f"model {fit.model} has no clock curve")
    return pd.concat(tables, ignore_index=True)


def drift_curves(fit: VisitRateFit, *, seed: int) -> pd.DataFrame:
    """The drift over the session in each unit of the fit, with its bands
    and the counts along its axis.

    The curve is over the visit's place among the session's port
    experiences (``visit_rate.TRIAL``), on the drift's grid
    (``visit_rate.drift_grid``). It sums to zero over its unit's rows, so
    only its shape has a meaning. Shown, not tested.

    Parameters
    ----------
    fit : VisitRateFit
        A fit of one kind of a model with the drift (Q-drift and the models
        built on it).
    seed : int
        The bands' seed, the same in every unit.

    Returns
    -------
    pd.DataFrame
        As :func:`clock_curves`, with ``axis`` ``visit_rate.TRIAL`` and
        ``point`` the visit index.

    Raises
    ------
    ValueError
        For a model without the drift.
    """
    if not _has(fit, "s(trial)"):
        raise ValueError(f"model {fit.model} has no {DRIFT_TERM}")
    grid = drift_grid()
    table = _curve_rows(
        fit,
        lambda design: curve_rows(design, DRIFT_TERM)(grid),
        grid,
        "point",
        seed,
        (DRIFT_TERM,),
    )
    return _with_axis_counts(table.assign(axis=TRIAL), fit, TRIAL, "point")


def lag_curves(fit: VisitRateFit, *, seed: int) -> pd.DataFrame:
    """The reward-history curve over lags in each unit of the fit, with its
    bands and the counts at each lag.

    Parameters
    ----------
    fit : VisitRateFit
        A fit of one kind of a model with the reward-history curve.
    seed : int
        The band's seed (``bands.simultaneous_band``), the same in every
        unit.

    Returns
    -------
    pd.DataFrame
        One row per unit and lag: the unit's key, ``fit_by``, ``kind``,
        ``model``, ``term``, ``lag``, ``estimate``, ``se``, ``low``,
        ``high``, ``pointwise_low``, ``pointwise_high``, ``critical``, the
        penalty's ``penalty_set``, ``log_penalty`` and ``at_boundary``, and
        the counts of the bins whose past outcome at the lag is each of
        ``visit_rate.PAST_STATES`` (``visits_<state>``, ``bins_<state>``,
        ``at_risk_s_<state>``). A unit without a kept fit, or with the curve
        left out, has NaN estimates.
    """
    if not _has(fit, "s(log(lag), by = R_past)"):
        raise ValueError(f"model {fit.model} has no {LAG_TERM}")
    grid = np.asarray(LAGS)
    table = _curve_rows(fit, lag_curve_rows, grid, "lag", seed, (LAG_TERM,))
    return _with_axis_counts(table, fit, LAG_TERM, "lag")


#: The history curves: a term key of the series -> its design term.
_HISTORY_CURVES = {
    "s(lag, by = H_self)": HISTORY_SELF_TERM,
    "s(lag, by = H_other)": HISTORY_OTHER_TERM,
}


def history_curves(fit: VisitRateFit, *, seed: int) -> pd.DataFrame:
    """The event-history curves of a fit in each unit, with their bands and
    the counts along the lag axis.

    Each curve, at a lag ``l`` (s from a past event's end to the bin's left
    edge), is the log rate ratio of a bin with one past event of that kind
    at ``l`` against a bin with no past event of that kind within
    ``event_history.MAX_LAG_S`` (the other terms equal); a bin's history is
    the sum of the curve over its past events
    (``visit_rate.history_curve_rows``). The grid is the lag axis's cells
    (``event_history.history_cells``: even on ``log(lag + c)``, in s). Each
    curve has its own simultaneous band and pointwise band, conditional on
    the penalties chosen (``_curve_rows``). Where the counts are thin (the
    far end near ``MAX_LAG_S``) the curve is set by its penalty, which
    leaves a straight line on the log axis unpenalized. Shown, not tested.

    Parameters
    ----------
    fit : VisitRateFit
        A fit of one kind of a model with a history curve (B5 and after).
    seed : int
        The bands' seed, the same in every unit and curve.

    Returns
    -------
    pd.DataFrame
        One row per unit, curve and grid point: the unit's key, ``fit_by``,
        ``kind``, ``model``, ``term``, ``past_kind`` (for a rate ``same`` or
        ``other``, relative to ``kind``; for the kind given an event ``SWR``
        or ``No SWR``: ``fit.family.past_kind``), ``lag_s``, ``estimate``,
        ``se``, ``low``, ``high``, ``pointwise_low``, ``pointwise_high``,
        ``critical``, ``penalty_set``, ``log_penalty``, ``at_boundary``, and
        the counts of the point's cell (``fit.family.history_measures``):
        for a rate ``pairs``, ``bins``, ``at_risk_s``, ``visits`` and
        ``past_events``; for the kind given an event ``pairs``,
        ``swr_events``, ``no_swr_events``, ``visits`` and ``past_events``.
        NaN estimates for a unit without a kept fit or with
        the curve left out; the counts are of the unit's rows either way
        (NaN for a unit not fitted, which has none).

    Raises
    ------
    ValueError
        For a model without a history curve.
    """
    grid, _ = eh.history_cells(fit.settings.history_axis_constant_s)
    tables = []
    for key, term in _HISTORY_CURVES.items():
        if not _has(fit, key):
            continue
        table = _curve_rows(
            fit,
            lambda design, t=term: history_curve_rows(design, t, grid, fit.settings),
            grid,
            "lag_s",
            seed,
            (term,),
        )
        # a unit not fitted has no counts along the axis: NaN
        counts = {
            measure: np.concatenate(
                [
                    r.cohort_counts[AXIS_COUNTS][term][measure]["all"]
                    if term in r.cohort_counts[AXIS_COUNTS]
                    else np.full(grid.size, np.nan)
                    for r in fit.records
                ]
            )
            for measure in fit.family.history_measures
        }
        tables.append(table.assign(past_kind=fit.family.past_kind[term], **counts))
    if not tables:
        raise ValueError(f"model {fit.model} has no history curve")
    return pd.concat(tables, ignore_index=True)


def reward_effect_curves(fit: VisitRateFit, *, seed: int) -> pd.DataFrame:
    """The reward effect in each unit of the fit, with its bands:
    ``rew``'s coefficient plus the reward-effect curve, the log rate ratio of
    a bin with ``rew`` 1 against one with ``rew`` 0 at each time since
    arrival (``visit_rate.reward_effect_rows``, on the arrival clock's grid
    in seconds, ``visit_rate.clock_grid``). Shown, not tested. Beside each
    point, the counts of its cell in each state, the family's measures
    (``fit.family.axis_measures``): for a rate the visits, bins and at-risk
    seconds (``visits_omission``, ``visits_rewarded_before_pump``,
    ``visits_rewarded_after_pump``, and ``bins_...``, ``at_risk_s_...``), for
    the kind given an event the visits and the events of each kind
    (``swr_events_...``, ``no_swr_events_...``): the effect compares the
    rewarded rows after the pump with the other two states, and where no
    omission visit has data it rests on the rows before the pump and on the
    penalty, which sets the curve where no row of a state is.

    Returns
    -------
    pd.DataFrame
        One row per unit and grid point: the unit's key, ``fit_by``,
        ``kind``, ``model``, ``term``, ``time_since_arrival_s``,
        ``estimate``, ``se``, ``low``, ``high``, ``pointwise_low``,
        ``pointwise_high``, ``critical``, the penalty's ``penalty_set``,
        ``log_penalty`` and ``at_boundary``, and the counts; NaN for a unit
        without a kept fit, with a coefficient the curve uses left out, or
        whose design leaves the curve out (a unit with no row of ``rew`` 1).

    Raises
    ------
    ValueError
        For a model without the reward-effect curve (before B3).
    """
    if not _has(fit, "s(t_arr, by = rew)"):
        raise ValueError(f"model {fit.model} has no {REWARD_EFFECT_TERM}")
    grid = clock_grid(ARRIVAL, fit.settings)
    curves = _curve_rows(
        fit,
        lambda design: reward_effect_rows(design, grid, fit.settings),
        grid,
        "time_since_arrival_s",
        seed,
        (REWARD_EFFECT_TERM,),
    )
    return _with_axis_counts(curves, fit, ARRIVAL, "time_since_arrival_s")


def count_effect_curves(fit: VisitRateFit, count: str, *, seed: int) -> pd.DataFrame:
    """A count curve's total effect in each unit of the fit, with its
    bands: the level after the session's first real change or switch plus
    the curve (``visit_rate.count_effect_rows``), at each count of
    ``COUNT_GRID`` but the last (the log rate ratio of a bin where the curve
    applies against one where it does not), and beside it the level alone
    (``level``, ``level_se``) and the counts of the point's cell over the
    rows where the curve applies, in each state. Shown, not tested.

    Parameters
    ----------
    fit : VisitRateFit
    count : str
        ``visit_rate.SINCE_RULE_CHANGE`` or ``SINCE_PATCH_SWITCH``.
    seed : int

    Returns
    -------
    pd.DataFrame
        As :func:`reward_effect_curves`, the point named ``count``, with
        ``level`` and ``level_se``.
    """
    key = next(k for k, c in COUNT_TERMS.items() if c == count)
    if not _has(fit, key):
        raise ValueError(f"model {fit.model} has no {key}")
    grid = np.asarray(COUNT_GRID[:-1], dtype=float)
    curve = f"s({LOG_COUNT[count]}):{APPLIES[count]}=1"
    curves = _curve_rows(
        fit,
        lambda design: count_effect_rows(design, count, grid),
        grid,
        count,
        seed,
        (curve,),
    )
    levels = {}
    for record in _records(fit):
        design = fit.design_of(record)
        level = (np.nan, np.nan)
        if (
            design is not None
            and _kept(record)
            and APPLIES[count] in design.coef_names
            and APPLIES[count] in record.coef_names
        ):
            j = record.coef_names.index(APPLIES[count])
            level = (float(record.coef[j]), float(np.sqrt(record.vcov[j][j])))
        levels[tuple(_key(record).values())] = level
    keys = [tuple(row) for row in curves[list(_KEY)].itertuples(index=False)]
    curves["level"] = [levels[k][0] for k in keys]
    curves["level_se"] = [levels[k][1] for k in keys]
    return _with_axis_counts(curves, fit, count, count)


# --- The readings over the units of one curve table ------------------------------

#: The point column of each curve table: its one axis variable.
_POINT_COLUMNS = (
    "point",
    "time_since_arrival_s",
    "lag",
    "lag_s",
    SINCE_RULE_CHANGE,
    SINCE_PATCH_SWITCH,
)

#: The columns that name one curve (or one coefficient) of a table.
_IDENTITY = (
    "kind",
    "model",
    "settings",
    "term",
    "axis",
    "past_kind",
    "estimand_id",
    "scale",
)

#: The measures of the counts along an axis: a column is a count when it is
#: one of them or starts with one and ``_`` (the rate's, and the kind
#: model's events of each kind).
_COUNT_MEASURES = (
    "visits",
    "bins",
    "at_risk_s",
    "pairs",
    "past_events",
    "swr_events",
    "no_swr_events",
)


def _point_column(table: pd.DataFrame) -> str | None:
    """The one point column of a curve table; None for a table of values.

    Raises
    ------
    ValueError
        If the table has more than one.
    """
    found = [c for c in _POINT_COLUMNS if c in table.columns]
    if len(found) > 1:
        raise ValueError(f"a table with more than one point column: {found}")
    return found[0] if found else None


def _count_columns(table: pd.DataFrame) -> list[str]:
    return [
        c
        for c in table.columns
        if any(c == m or c.startswith(f"{m}_") for m in _COUNT_MEASURES)
    ]


def _simultaneous(
    values: np.ndarray,
    keys: pd.DataFrame,
    fit_by: FitBy,
    estimate: np.ndarray,
    sd: np.ndarray,
    n_draws: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """The simultaneous band over the animals on the same SD as the
    pointwise interval at each point (``unit_summary``'s ``sd``), so that it
    contains the pointwise interval at every point.

    The half width is ``c * sqrt(A / (A - 1)) * sd``, ``c`` the larger of
    ``bands.across_session_band``'s critical value (on the points where the
    units differ) and ``t(0.975, A - 1)``, the pointwise interval's. A point
    where every unit has the same value has ``sd`` 0 and a band of zero
    width; with fewer than two animals the band is NaN.

    Parameters
    ----------
    values : np.ndarray, shape (n_units, n_points)
        The curves of the units with a value at every point.
    keys : pd.DataFrame, shape (n_units, ...)
        Their keys (``animal``, ``session_date``).
    fit_by : {"session", "day", "animal"}
    estimate, sd : np.ndarray, shape (n_points,)
        ``unit_summary``'s at each point.
    n_draws, seed : int

    Returns
    -------
    low, high : np.ndarray, shape (n_points,)
    critical : float
    """
    n_animals = keys["animal"].nunique()
    nan = np.full(estimate.size, np.nan)
    if n_animals < 2:
        return nan, nan.copy(), float("nan")
    critical = float(student_t.ppf(0.5 + BAND_LEVEL / 2, n_animals - 1))
    varying = np.isfinite(sd) & (sd > 0)
    if varying.any():
        day = keys["animal"] if fit_by == "animal" else keys["session_date"]
        found = across_session_band(
            values[:, varying],
            keys["animal"].to_numpy(),
            day.astype(str).to_numpy(),
            n_draws=n_draws,
            seed=seed,
        )
        critical = max(critical, found.critical)
    half = critical * draws_sd_scale(n_animals) * np.where(varying, sd, 0.0)
    return estimate - half, estimate + half, critical


def curve_over_animals(
    curves: pd.DataFrame, *, n_draws: int, seed: int
) -> pd.DataFrame:
    """Each curve of a curve table over the animals, on the table's grid.

    At each point, the estimate is the mean of the animals' curves: at the
    animal, the mean of the animals' curves; at a day or a session, the mean
    over the animals of each animal's mean over its days (and a day's mean
    over its sessions). The pointwise band is the interval over the animals
    of every scalar of the series (``units.unit_summary`` at the point: at
    the animal the t interval over the animals; at a day or a session the
    nested bootstrap, scaled to the t interval over the animals). The
    simultaneous band has the same SD at each point and a critical value for
    the whole curve, the larger of ``bands.across_session_band``'s and the
    pointwise t quantile, so it contains the pointwise band at every point
    (:func:`_simultaneous`). A point where every unit has the same value has
    bands of zero width. A unit enters when its curve has a value at every
    point, at every point alike; the others are counted. No unit is left out
    for few data. With fewer than two animals the bands are NaN. Curves of
    other kinds, models or settings (``settings``, :func:`settings_id`) are
    read apart.

    Parameters
    ----------
    curves : pd.DataFrame
        A curve table of one unit of the fit: :func:`clock_curves`,
        :func:`reward_effect_curves`, :func:`lag_curves`,
        :func:`history_curves`, :func:`drift_curves` or
        :func:`count_effect_curves`, of one or both kinds (or several of one
        sort, concatenated).
    n_draws, seed : int
        The bootstrap's, the same at every point and curve.

    Returns
    -------
    pd.DataFrame
        One row per curve (``kind``, ``model``, ``settings``, ``term``, and
        ``axis`` or ``past_kind`` where the table has them) and point (the table's point
        column): ``estimate``, ``pointwise_low``, ``pointwise_high``,
        ``low``, ``high`` (the simultaneous band), ``critical``, ``sd`` (the
        SD both bands scale: at a day or a session the bootstrap draws' SD at
        the point; at the animal, where no draws are made, the animals' SD
        over ``sqrt(A)`` divided by ``sqrt(A / (A - 1))``, as
        ``units.unit_summary`` gives it), ``n_animals``, ``n_days``, ``n_units``,
        ``n_units_without_value``, ``n_animals_same_sign``, ``fit_by``,
        ``n_draws``, ``seed``, and each count column of the table summed over
        its units (all of them, with a value or not).

    Raises
    ------
    ValueError
        If the table is of more than one unit of the fit, has no point
        column, or has more than one row of a unit at a point of one curve.
    """
    fit_by = _fit_by(curves)
    point = _point_column(curves)
    if point is None:
        raise ValueError("a curve table has a point column")
    identity = [c for c in _IDENTITY if c in curves.columns]
    counted = _count_columns(curves)
    out = []
    for name, group in curves.groupby(identity, sort=False, dropna=False):
        named = dict(zip(identity, name, strict=True))
        if group.duplicated([*_KEY, point]).any():
            raise ValueError(
                f"more than one row of a unit at a point of one curve {named}: two "
                "tables of the same kind, model and settings concatenated"
            )
        wide = group.pivot(index=list(_KEY), columns=point, values="estimate")
        points = wide.columns.to_numpy()
        values = wide.to_numpy(dtype=float)
        with_value = np.isfinite(values).all(axis=1)
        values[~with_value] = np.nan
        keys = wide.index.to_frame(index=False)
        summaries = [
            _summary(keys.assign(estimate=values[:, j]), fit_by, n_draws, seed)
            for j in range(points.size)
        ]
        estimate = np.array([s["estimate"] for s in summaries], dtype=float)
        sd = np.array([s["sd"] for s in summaries], dtype=float)
        low, high, critical = _simultaneous(
            values[with_value], keys[with_value], fit_by, estimate, sd, n_draws, seed
        )
        sums = group.groupby(point)[counted].sum(min_count=1) if counted else None
        for j, at in enumerate(points):
            summary = summaries[j]
            out.append(
                {
                    **named,
                    point: at,
                    "estimate": summary["estimate"],
                    "pointwise_low": summary["low"],
                    "pointwise_high": summary["high"],
                    "low": low[j],
                    "high": high[j],
                    "critical": critical,
                    "sd": summary["sd"],
                    "n_animals": summary["n_animals"],
                    "n_days": summary["n_days"],
                    "n_units": summary["n_units"],
                    "n_units_without_value": summary["n_units_without_value"],
                    "n_animals_same_sign": summary["n_animals_same_sign"],
                    "fit_by": fit_by,
                    "n_draws": n_draws,
                    "seed": seed,
                    **({} if sums is None else sums.loc[at].to_dict()),
                }
            )
    return pd.DataFrame(out)


def spread_over_days(table: pd.DataFrame) -> pd.DataFrame:
    """The spread of day fits inside each animal: of each curve at each
    point, or of each coefficient.

    Each day's curve (or value) is the day fit's own row of the table; this
    gives, per animal, how the days differ. The days of one animal are
    fitted at the stiffness its animal fit chose, so the spread is that of
    separate day fits at one stiffness. No day is left out for few data.

    Parameters
    ----------
    table : pd.DataFrame
        A curve table (as :func:`curve_over_animals` takes it) or
        :func:`unit_estimands`, of day fits.

    Returns
    -------
    pd.DataFrame
        One row per curve or coefficient (``kind``, ``model``, ``settings``
        and, where the table has them, ``term``, ``axis``, ``past_kind``, ``estimand_id``,
        ``scale``), point (a curve table's point column) and animal:
        ``n_days`` (the days with a finite estimate), ``n_days_without_value``,
        ``day_mean``, ``day_sd`` (ddof 1; NaN with fewer than two days),
        ``day_min`` and ``day_max``.

    Raises
    ------
    ValueError
        If the table is not of day fits.
    """
    fit_by = _fit_by(table)
    if fit_by != "day":
        raise ValueError(f"the spread over days reads day fits, not {fit_by!r} fits")
    point = _point_column(table)
    by = [c for c in _IDENTITY if c in table.columns]
    by += [point] if point is not None else []
    estimate = table.assign(
        _finite=np.isfinite(table["estimate"].to_numpy(dtype=float))
    ).groupby([*by, "animal"], sort=False, dropna=False)
    out = estimate["estimate"].agg(
        n_days="count", day_mean="mean", day_sd="std", day_min="min", day_max="max"
    )
    out["n_days_without_value"] = estimate["_finite"].agg(lambda f: int((~f).sum()))
    columns = ["n_days", "n_days_without_value", "day_mean", "day_sd"]
    return out[[*columns, "day_min", "day_max"]].reset_index()
