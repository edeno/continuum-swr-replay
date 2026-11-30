"""The visit rate series' curves and values, per unit of the fit and over units.

A fit of a model of the series gives one record per unit of the fit
(``fit_by``: a recording day or an animal, or a session for the validation
and comparison; ``visit_rate.VisitRateSettings.fit_by``), each with its own
design (``visit_rate.VisitRateFit.designs``). The series has no declared time
window (the convention's thirty-first round). What it reports:

- The reward effect of B3 and the steps after it (the log rate ratio of the
  bins with ``rew`` 1 against those with ``rew`` 0 over the time since
  arrival: ``rew``'s coefficient plus the reward-effect curve), per unit with
  its simultaneous band (``bands.simultaneous_band``), and across units with
  its band (``bands.across_session_band``, one row per unit)
  (:func:`reward_effect_curves`, :func:`reward_effect_band`). So is the
  reward-history curve over lags 1 to 10 (:func:`lag_curves`), the clock
  curves (:func:`clock_curves`: each centered on its unit's rows, so only its
  shape has a meaning), and the event-history curves of B5 and B6
  (:func:`history_curves`: the log rate ratio of one past event of a kind at
  a lag from its end against none within 5 s, joined to the counts along
  the lag axis).
- The data counts along each curve's axis (:func:`axis_count_table`, from
  ``visit_rate.axis_counts``): the visits and at-risk seconds of each value
  of ``rew`` at each grid point, so that a reader sees where the data are.
  Nothing is judged on them.
- The coefficient of ``rew`` (:data:`REWARD_ESTIMAND`): in B2 the one
  constant reward effect, in B3 and after the mean reward effect over the
  unit's rewarded rows. It is a linear functional of the fit's coefficients,
  mapped onto each record's coefficients by name
  (``terms.Design.contrast_on``, which refuses a contrast that reads a
  baseline), so its variance in a unit is exact: ``c' V c`` with ``V`` the
  fit's Bayesian covariance (``regression.contrasts``). A unit without a kept
  fit, or with the coefficient left out, has no value (NaN). Over units it is
  summarized for each kind and for the difference between the kinds (the
  SWR unit value less the No SWR one, unit by unit) by
  ``regression.units.unit_summary`` at the records' ``fit_by`` (design note
  ``docs/design/2026-11-24-unit-of-fit.md``, section 7), with every finite
  value: no threshold is applied (the thirtieth round). Values of records of
  different units are refused. The estimates are on the log scale (a log
  rate ratio).
"""

from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

from continuum_swr_replay.analysis.regression.bands import (
    BAND_LEVEL,
    Band,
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
    HISTORY_OTHER_TERM,
    HISTORY_SELF_TERM,
    LAG_TERM,
    LAGS,
    LEAVING,
    LEAVING_TERM,
    LOG_COUNT,
    MODELS,
    REWARD,
    REWARD_EFFECT_TERM,
    VisitRateFit,
    VisitRateSettings,
    clock_grid,
    count_effect_rows,
    curve_rows,
    history_curve_rows,
    lag_curve_rows,
    reward_effect_rows,
)

__all__ = [
    "REWARD_ESTIMAND",
    "axis_count_table",
    "clock_curves",
    "history_curve_band",
    "history_curves",
    "count_effect_curves",
    "lag_curve_band",
    "lag_curves",
    "reward_effect_band",
    "reward_effect_curves",
    "settings_id",
    "summarize_estimands",
    "unit_estimands",
]

#: The estimand id of the coefficient of ``rew``.
REWARD_ESTIMAND = "rew"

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
        index, or the reward-history curve's term), ``point`` (the grid
        point: s on a clock, the visit index on the drift, the lag on the lag
        axis), ``state`` (on a time axis one of ``visit_rate.STATES``: an
        omission visit, a rewarded visit before its pump onset, after it; on
        the lag axis the past outcome: ``omission``, ``rewarded`` or
        ``unknown``), and the measures of the fit's family
        (``fit.family.axis_measures``): for a rate, ``visits``, ``bins`` and
        ``at_risk_s``; for the kind given an event, ``visits``,
        ``swr_events`` and ``no_swr_events``. A clock's point holds the rows
        of its cell (``visit_rate.clock_cells``), the last cell also those
        beyond the clock's range. The counts are of the unit's rows, whether
        or not its fit is kept.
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


def unit_estimands(fit: VisitRateFit) -> pd.DataFrame:
    """The coefficient of ``rew`` in each unit of the fit, with its variance.

    Parameters
    ----------
    fit : VisitRateFit
        A fit of one kind of a model with ``rew`` (B2 and after).

    Returns
    -------
    pd.DataFrame
        One row per unit: ``animal``, ``session_date``, ``epoch`` (``""``
        for a part the unit lacks), ``fit_by``, ``kind``, ``model``,
        ``settings`` (:func:`settings_id`), ``estimand_id``
        (:data:`REWARD_ESTIMAND`), ``estimate``, ``variance`` and ``se``. The
        value is NaN only for a unit without a kept fit (not converged, or a
        ``no_fit`` cause) or with the coefficient left out by the fitter.

    Raises
    ------
    ValueError
        For a model without ``rew``.
    """
    if not _has(fit, "rew"):
        raise ValueError(f"model {fit.model} has no coefficient of rew")
    rows = []
    for record in _records(fit):
        design = fit.design_of(record)
        value = None
        if design is not None and _kept(record):
            contrast = coefficient_contrast(design.coef_names, (REWARD,))
            on_fit = design.contrast_on(contrast, record.coef_names)
            value = evaluate_contrast(
                on_fit,
                np.asarray(record.coef, dtype=float),
                np.asarray(record.vcov, dtype=float),
            )
        estimate = np.nan if value is None else value.estimate
        variance = np.nan if value is None else value.variance
        rows.append(
            {
                **_key(record),
                "kind": fit.kind,
                "model": fit.model,
                "settings": settings_id(fit.settings),
                "estimand_id": REWARD_ESTIMAND,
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
            "every setting (prior SD, axis, held penalties, unit)"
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
    ``terms`` (the design terms ``C`` reads). Beside each point, how the
    penalty of the last of ``terms`` was set (``penalty_set``,
    ``log_penalty``, ``at_boundary``: the record's ``log_penalty`` entry).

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
        penalty = record.log_penalty.get(terms[-1], {}) if terms else {}
        for j, point in enumerate(grid):
            rows.append(
                {
                    **_key(record),
                    "kind": fit.kind,
                    "model": fit.model,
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
    return pd.DataFrame(rows)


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
    """The clock curves of a fit in each unit, with their bands.

    The curves are the arrival curve shared by both values of ``rew`` and the
    leaving curve, those the model has, each on its clock's grid in seconds
    (``visit_rate.clock_grid``; the curve is on the log axis). Each curve
    sums to zero over its unit's rows, so only its shape has a meaning: the
    difference of the curve between two times, not its level. Each curve has
    its own simultaneous band and pointwise band (:func:`_curve_rows`).
    Shown, not tested. The rows join the counts along the axis
    (:func:`axis_count_table`) on the unit's key, ``axis`` and ``point``;
    the curve reads the rows of both values of ``rew``.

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
        ``pointwise_high``, ``critical``, ``penalty_set``, ``log_penalty``
        and ``at_boundary``. NaN for a unit without a kept fit or with the
        curve left out.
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
        tables.append(table.assign(term=term, axis=clock))
    if not tables:
        raise ValueError(f"model {fit.model} has no clock curve")
    return pd.concat(tables, ignore_index=True)


def lag_curves(fit: VisitRateFit, *, seed: int) -> pd.DataFrame:
    """The reward-history curve over lags in each unit of the fit, with its
    simultaneous band.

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
        ``model``, ``lag``, ``estimate``, ``se``, ``low``, ``high`` and
        ``critical``. A unit without a kept fit, or with the curve left out,
        has NaN.
    """
    if not _has(fit, "s(log(lag), by = R_past)"):
        raise ValueError(f"model {fit.model} has no {LAG_TERM}")
    grid = np.asarray(LAGS)
    return _curve_rows(fit, lag_curve_rows, grid, "lag", seed, (LAG_TERM,))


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
        table = table.assign(term=term, past_kind=fit.family.past_kind[term], **counts)
        # one dtype for the penalty columns in every table, so that a table
        # whose curve has no chosen value (all None) concatenates cleanly
        table["log_penalty"] = table["log_penalty"].astype(float)
        table["at_boundary"] = table["at_boundary"].astype(object)
        tables.append(table)
    if not tables:
        raise ValueError(f"model {fit.model} has no history curve")
    return pd.concat(tables, ignore_index=True)


def history_curve_band(
    curves: pd.DataFrame, term: str, *, n_draws: int, seed: int
) -> Band:
    """One history curve across units, with its band
    (``bands.across_session_band``, one row per unit), on the grid of
    :func:`history_curves`.

    Parameters
    ----------
    curves : pd.DataFrame
        :func:`history_curves` of one kind.
    term : str
        ``visit_rate.HISTORY_SELF_TERM`` or ``visit_rate.HISTORY_OTHER_TERM``.
    n_draws, seed : int
        As ``bands.across_session_band`` takes them.
    """
    of_term = curves[curves["term"] == term]
    grid = sorted(of_term["lag_s"].unique())
    return _band(of_term, "lag_s", grid, n_draws, seed)


def reward_effect_curves(fit: VisitRateFit, *, seed: int) -> pd.DataFrame:
    """The reward effect in each unit of the fit, with its simultaneous band:
    ``rew``'s coefficient plus the reward-effect curve, the log rate ratio of
    a bin with ``rew`` 1 against one with ``rew`` 0 at each time since
    arrival (``visit_rate.reward_effect_rows``, on the arrival clock's grid
    in seconds, ``visit_rate.clock_grid``). Shown, not tested. Beside each
    point, the counts of its cell in each state, the family's measures but
    ``bins``: for a rate the visits and at-risk seconds
    (``visits_omission``, ``visits_rewarded_before_pump``,
    ``visits_rewarded_after_pump``, and ``at_risk_s_...``), for the kind
    given an event the visits and the events of each kind
    (``swr_events_...``, ``no_swr_events_...``): the effect
    compares the rewarded rows after the pump with the other two states, and
    where no omission visit has data it rests on the rows before the pump
    and on the penalty, which sets the curve where no row of a state is.

    Returns
    -------
    pd.DataFrame
        One row per unit and grid point: the unit's key, ``fit_by``,
        ``kind``, ``model``, ``time_since_arrival_s``, ``estimate``, ``se``,
        ``low``, ``high``, ``pointwise_low``, ``pointwise_high``,
        ``critical``, the penalty's ``penalty_set``, ``log_penalty`` and
        ``at_boundary``, and the counts; NaN for a unit without a kept fit,
        with a coefficient the curve uses left out, or whose design leaves
        the curve out (a unit with no row of ``rew`` 1).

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
    counts = axis_count_table(fit)
    measures = [m for m in fit.family.axis_measures if m != "bins"]
    counts = counts[counts["axis"] == ARRIVAL].pivot_table(
        index=[*_KEY, "point"], columns="state", values=measures
    )
    counts.columns = [f"{measure}_{state}" for measure, state in counts.columns]
    counts = counts.reset_index().rename(columns={"point": "time_since_arrival_s"})
    joined = curves.merge(
        counts, on=[*_KEY, "time_since_arrival_s"], how="left", validate="one_to_one"
    )
    if len(joined) != len(curves):
        raise ValueError("the counts do not join the reward effect's points")
    return joined


def count_effect_curves(fit: VisitRateFit, count: str, *, seed: int) -> pd.DataFrame:
    """A count curve's total effect in each unit of the fit, with its
    simultaneous band: the level after the session's first real change or
    switch plus the curve
    (``visit_rate.count_effect_rows``), at each count of ``COUNT_GRID``
    but the last (the log rate ratio of a bin where the curve applies
    against one where it does not), and beside it the level alone
    (``level``, ``level_se``). Shown,
    not tested.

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
    return curves


def _band(
    curves: pd.DataFrame, point: str, points: Sequence, n_draws: int, seed: int
) -> Band:
    """The across-unit band of one kind's curves: one row per unit, with the
    animal and the day (the recording day for a session or a day; the animal
    itself for an animal) as ``across_session_band`` reads them. The band
    resamples the units' point estimates; it does not carry each unit's own
    uncertainty or that of its chosen penalties (no correction is
    implemented)."""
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


def reward_effect_band(curves: pd.DataFrame, *, n_draws: int, seed: int) -> Band:
    """The reward effect across units, with its band
    (``bands.across_session_band``, one row per unit), on the grid of
    :func:`reward_effect_curves`.

    Parameters
    ----------
    curves : pd.DataFrame
        :func:`reward_effect_curves` of one kind.
    n_draws, seed : int
        As ``bands.across_session_band`` takes them.
    """
    grid = sorted(curves["time_since_arrival_s"].unique())
    return _band(curves, "time_since_arrival_s", grid, n_draws, seed)
