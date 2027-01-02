"""The visit rate series' curves and values, per unit of the fit and over units.

A fit of a model of the series gives one record per unit of the fit
(``fit_by``: a recording day or an animal, or a session for the validation
and comparison; ``series_form.VisitRateSettings.fit_by``), each with its own
design (``fit.VisitRateFit.designs``). The series has no declared time
window and no single reading point: a curve is read as the curve with its
variability and the counts along its axis. No unit is left out for few data:
a unit with few data stays, with its counts.

Every curve is read in the same four ways, in the same columns:

- (a) Each unit's curve with its pointwise and its simultaneous band, from
  one function (:func:`unit_curve_rows`): ``estimate``, ``se``,
  ``pointwise_low``, ``pointwise_high``, ``low``, ``high``, ``critical``.
  The curve tables: :func:`clock_curves` (the arrival and the leaving curve,
  each summing to zero over its unit's rows, so that only its shape has a
  meaning), :func:`reward_effect_curves` (``rew``'s coefficient plus the
  reward-effect curve), :func:`lag_curves` (the reward history over lags 1
  to 10), :func:`history_curves` (one past event of a kind at a lag from its
  end against none within 5 s), :func:`drift_curves` (the drift over the
  session), :func:`count_effect_curves` (the level after the session's
  first real change plus the curve over the trials since the rule change or
  the visits since the patch switch), :func:`count_shape_curves` (that curve
  without the level, against its own mean), :func:`recency_curves` (the
  trials since the visited well's previous visit) and :func:`value_curves`
  (the value as a smooth, ``joint:value-smooth``, against value 0.5). Every row carries
  its unit's key, ``kind``, ``model`` and ``term``.
- (b) The data counts along the axis, joined to each point: on a time,
  visit or count axis the ``visits_<state>``, ``bins_<state>`` and
  ``at_risk_s_<state>`` of ``series_form.STATES`` (on the lag axis of the
  reward history, of ``series_form.PAST_STATES``) in the point's cell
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
uncertainty, the log evidence count, the relative value of the next choice,
the level of a well not visited before
and the levels after a change;
``models.READ_SLOPES``), the
value slope in rewarded time, the sum of the value's and ``rew:value``'s
(:data:`VALUE_IN_REWARDED_TIME`), each well's level (its deviation from the
mean of the unit's wells, :data:`WELL_LEVEL_ESTIMANDS`) and the SD of the
levels (:data:`WELL_SD`, no variance) with its noise floor
(:data:`WELL_SD_NOISE_FLOOR`, no variance), and the reward effect at the times
events start (:data:`REWARD_AT_EVENT_TIMES`, read with the cohort rows), are
read the same way: each unit's value
with its variance (:func:`unit_estimands`, on the scale asked for), the
value over the animals for each kind and for the difference between the
kinds (:func:`summarize_estimands`, ``units.unit_summary``), and the spread
over days (:func:`spread_over_days`). A coefficient is a linear functional of the
fit's coefficients, mapped onto each record's coefficients by name
(``design.Design.contrast_on``, which refuses a contrast that reads a
baseline), so its variance in a unit is exact: ``c' V c`` with ``V`` the
fit's Bayesian covariance (``regression.contrasts``). Values of records of
different units are refused. The estimates are on the log scale (a log rate
ratio).

A value that cannot exist is NaN and has a recorded reason: every unit table
has the column ``why_no_value``, empty where the unit has a value, else one
of ``series_form.NO_VALUE_REASONS`` with its detail (``"<reason>: <detail>"``):
the fit is not kept (its status and ``no_fit`` cause), the unit's design
leaves the term out (with the design's reason), the fitter left a
coefficient the reading uses out (with its reason), the unit step recorded
no SD over the visits, or the value is not finite for no other reason. Each
summary over units counts the units without a value, in all and for each
reason (:data:`NO_VALUE_COUNT_COLUMNS`); no unit is left out silently.

The readings over units read a table by one written contract
(:data:`UNIT_KEY_COLUMNS`, :data:`CURVE_IDENTITY_COLUMNS` or
:data:`VALUE_IDENTITY_COLUMNS`, :data:`POINT_COLUMNS`, :data:`VALUE_COLUMNS`,
and the counts :data:`COUNT_COLUMNS`); a table that lacks a column is
refused.

The bands of one unit are conditional on the penalties REML chose (no
correction for the choice is implemented). The band over the animals
resamples the units' point estimates; it does not carry each unit's own
uncertainty.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.contrasts import (
    coefficient_contrast,
    evaluate_contrast,
)
from continuum_swr_replay.analysis.regression.design import (
    Design,
)
from continuum_swr_replay.analysis.regression.record import FitRecord

from .. import series_form as sf
from ..series_form import PAST_OUTCOME_COLUMNS
from ..series_readings import (
    COUNT_COLUMNS,
    CURVE_IDENTITY_COLUMNS,
    CURVE_LABEL_COLUMNS,
    NO_ROW_OF_A_KIND,
    NO_VALUE_COUNT_COLUMNS,
    POINT_COLUMNS,
    REWARD_AT_EVENT_TIMES,
    UNIT_KEY_COLUMNS,
    VALUE_COLUMNS,
    VALUE_IDENTITY_COLUMNS,
    curve_over_animals,
    curve_rows,
    estimand_row,
    event_time_estimands,
    fit_records,
    lag_curve_rows,
    settings_id,
    spread_over_days,
    summarize_estimands,
    unit_curve_rows,
    value_curve_rows,
)
from ..visit_covariates import RELATIVE_VALUE, SINCE_WELL_VISIT
from . import event_history as eh
from .fit import VisitRateFit, model_rows
from .models import (
    APPLIES,
    ARRIVAL,
    ARRIVAL_KEY,
    ARRIVAL_TERM,
    AXIS_COUNTS,
    COUNT_CURVE_TERMS,
    COUNT_GRID,
    COUNT_TERMS,
    DRIFT_KEY,
    DRIFT_TERM,
    EVIDENCE,
    EVIDENCE_KEY,
    FIRST_VISIT,
    FIRST_VISIT_KEY,
    HISTORY_OTHER_KEY,
    HISTORY_OTHER_TERM,
    HISTORY_SELF_KEY,
    HISTORY_SELF_TERM,
    LAG_TERM,
    LAGS,
    LEAVING,
    LEAVING_KEY,
    LEAVING_TERM,
    LOG_ARRIVAL,
    NEVER_KEY,
    NEVER_VISITED,
    NO_VISIT_SD,
    NOT_IN_MODEL,
    RECENCY_KEY,
    RECENCY_TERM,
    RELATIVE_VALUE_KEY,
    REW_X_VALUE,
    REW_X_VALUE_KEY,
    REWARD,
    REWARD_EFFECT_KEY,
    REWARD_EFFECT_TERM,
    REWARD_HISTORY_KEY,
    REWARD_KEY,
    TRIAL,
    UNCERTAINTY,
    UNCERTAINTY_KEY,
    VALUE,
    VALUE_KEY,
    VALUE_NOT_FINITE,
    VALUE_SMOOTH_KEY,
    VALUE_SMOOTH_TERM,
    WELL,
    WELL_COLUMNS,
    WELL_KEY,
    WELLS,
    CohortRows,
    clock_grid,
    coefficient_left_out,
    drift_grid,
    fit_not_kept,
    no_value,
    term_left_out,
    unit_columns,
)
from .readings import count_effect_rows, history_curve_rows, probe, reward_effect_rows

__all__ = [
    "COUNT_COLUMNS",
    "CURVE_IDENTITY_COLUMNS",
    "CURVE_LABEL_COLUMNS",
    "ESTIMANDS",
    "NO_ROW_OF_A_KIND",
    "NO_VALUE_COUNT_COLUMNS",
    "POINT_COLUMNS",
    "REWARD_AT_EVENT_TIMES",
    "REWARD_ESTIMAND",
    "SCALES",
    "UNIT_KEY_COLUMNS",
    "VALUE_COLUMNS",
    "VALUE_IDENTITY_COLUMNS",
    "VALUE_IN_REWARDED_TIME",
    "VALUE_IN_UNREWARDED_TIME",
    "VALUE_REWARDED_LESS_UNREWARDED",
    "WELL_LEVEL_ESTIMANDS",
    "WELL_SD",
    "WELL_SD_NOISE_FLOOR",
    "axis_count_table",
    "clock_curves",
    "count_effect_curves",
    "count_shape_curves",
    "curve_over_animals",
    "drift_curves",
    "history_curves",
    "lag_curves",
    "recency_curves",
    "reward_effect_curves",
    "settings_id",
    "spread_over_days",
    "summarize_estimands",
    "unit_curve_rows",
    "model_estimands",
    "unit_estimands",
    "value_curves",
]

#: The estimand id of the coefficient of ``rew``.
REWARD_ESTIMAND = "rew"

#: The reward effect at the times events start (D51;
#: ``series_readings.REWARD_AT_EVENT_TIMES``): in a
#: model with ``rew`` and the reward-effect curve ``f``, the log rate ratio of
#: rewarded to unrewarded time at time ``t`` since arrival is ``rew + f(t)``;
#: this reading is its mean over the unit's events of the fitted kind (every
#: event in the unit's fitted rows, rewarded or not, each event once, at the
#: time since arrival of the bin it starts in). ``rew`` alone is that log ratio
#: averaged over the unit's rewarded bins, the first second after arrival
#: included, where events are rare and the curve is set by the penalty. In the
#: kind model the events are every row, and the reading is the log odds ratio
#: averaged the same way.

#: The estimand id of the value slope in rewarded time: in a model with
#: ``value`` and ``rew:value``, the log rate changes with the value by ``a``
#: (the value's coefficient) while no reward has been delivered and by
#: ``a + b`` (``b`` the product's) after it; this reading is ``a + b``, per
#: unit of value. The value's reading is ``a`` (the slope in unrewarded
#: time), the product's ``b`` (their difference).
VALUE_IN_REWARDED_TIME = "value_in_rewarded_time"
#: The estimand id of the value slope in unrewarded time, ``a``, on the
#: value's scales: in a model with both terms, the same numbers as its
#: ``value`` rows.
VALUE_IN_UNREWARDED_TIME = "value_in_unrewarded_time"
#: The estimand id of the value slope in rewarded time less that in
#: unrewarded time, ``b``, on the value's scales (per unit of value; the
#: ``rew:value`` rows are per unit of the product).
VALUE_REWARDED_LESS_UNREWARDED = "value_rewarded_less_unrewarded"

#: The estimand id of each well's level (D46), by well: the well's
#: coefficient less the mean of the coefficients of the unit's wells with a
#: level (each well once), the log rate ratio of a bin at the well against the
#: mean over those wells, the other terms equal. When every well has its level
#: the fitted levels already sum to zero (the weak penalty sets their mean,
#: which the session baselines leave unseen), so a reading is its coefficient.
WELL_LEVEL_ESTIMANDS: dict[int, str] = {w: f"well_level_{w}" for w in WELLS}
#: The estimand id of how much the wells differ in a unit: the SD of its well
#: levels (:data:`WELL_LEVEL_ESTIMANDS`) over its wells with a level, each well
#: once (population SD, the root mean square of the readings, which average
#: zero). It has no variance (NaN): an SD near zero has no useful normal
#: interval; it is read over the animals. It is biased upward by the levels'
#: estimation noise: its expected square is the square of the SD of the true
#: levels plus that of :data:`WELL_SD_NOISE_FLOOR`, which differs by unit of
#: the fit (larger at a day than at an animal); it is not corrected.
WELL_SD = "well_sd"
#: The estimand id of the SD of the well levels expected from estimation
#: noise alone, when the wells do not differ: ``sqrt(mean(diag(C V C')))``
#: over the unit's wells with a level, ``C`` the contrasts of their readings
#: (:data:`WELL_LEVEL_ESTIMANDS`) and ``V`` the fit's covariance, the root of
#: the mean of the readings' variances. Read beside :data:`WELL_SD`, whose
#: expected square is the true levels' SD squared plus this squared. It has
#: no variance (NaN).
WELL_SD_NOISE_FLOOR = "well_sd_noise_floor"

#: Each simple coefficient that is read (``models.READ_SLOPES``): its
#: estimand id -> its column and the key of its term in the series. The three
#: numbers of the value part (D43: the value slope in rewarded time, in
#: unrewarded time and their difference) are read on the value's scales from
#: the coefficients of :data:`_SUMMED`: their column is the value (the column
#: whose unit and SD they are read in) and their term ``rew:value``, which
#: every model that has it builds beside ``value``; on every scale the first
#: is the second plus the third. A model with ``value`` but without
#: ``rew:value`` (``Q-value``) has none of them: its value slope is one slope
#: for all time, read as ``value``.
ESTIMANDS: dict[str, tuple[str, str]] = {
    REWARD_ESTIMAND: (REWARD, REWARD_KEY),
    REWARD_AT_EVENT_TIMES: (REWARD, REWARD_EFFECT_KEY),
    VALUE: (VALUE, VALUE_KEY),
    UNCERTAINTY: (UNCERTAINTY, UNCERTAINTY_KEY),
    EVIDENCE: (EVIDENCE, EVIDENCE_KEY),
    RELATIVE_VALUE: (RELATIVE_VALUE, RELATIVE_VALUE_KEY),
    FIRST_VISIT: (FIRST_VISIT, FIRST_VISIT_KEY),
    # a visit to a well not visited before in the session against one to a well
    # visited before, at the recency curve's mean over the unit's rows
    NEVER_VISITED: (NEVER_VISITED, NEVER_KEY),
    REW_X_VALUE: (REW_X_VALUE, REW_X_VALUE_KEY),
    **{APPLIES[count]: (APPLIES[count], key) for key, count in COUNT_TERMS.items()},
    VALUE_IN_REWARDED_TIME: (VALUE, REW_X_VALUE_KEY),
    VALUE_IN_UNREWARDED_TIME: (VALUE, REW_X_VALUE_KEY),
    VALUE_REWARDED_LESS_UNREWARDED: (VALUE, REW_X_VALUE_KEY),
    **{e: (WELL_COLUMNS[w], WELL_KEY) for w, e in WELL_LEVEL_ESTIMANDS.items()},
    WELL_SD: (WELL, WELL_KEY),
    WELL_SD_NOISE_FLOOR: (WELL, WELL_KEY),
}

#: The reward at the events' times is read on ``rew``'s scales: its column is
#: ``rew``, and its term the reward-effect curve, which every model that has
#: it builds beside ``rew``.

#: The readings of coefficients on another column's scale: estimand id ->
#: each coefficient's column and the key of its term. Each coefficient is
#: taken to the unit of the estimand's column (:data:`ESTIMANDS`), and the
#: reading is their sum.
_SUMMED: dict[str, tuple[tuple[str, str], ...]] = {
    VALUE_IN_REWARDED_TIME: ((VALUE, VALUE_KEY), (REW_X_VALUE, REW_X_VALUE_KEY)),
    VALUE_IN_UNREWARDED_TIME: ((VALUE, VALUE_KEY),),
    VALUE_REWARDED_LESS_UNREWARDED: ((REW_X_VALUE, REW_X_VALUE_KEY),),
}

#: The scales a simple coefficient is read on (``readings.slope_readings``):
#: per SD of its column over the unit's bins (the fitted coefficient; a 0/1
#: column is not scaled, so there it is the coefficient itself), per raw unit
#: of the column, and per SD over the unit's visits (only where the unit step
#: recorded that SD). Which one is reported is not chosen here.
SCALES: tuple[str, ...] = ("per_bin_sd", "per_raw_unit", "per_visit_sd")


def axis_count_table(fit: VisitRateFit) -> pd.DataFrame:
    """The data counts along each curve's axis in each unit of the fit
    (``fit.axis_counts``, held in each record's ``cohort_counts``).

    Parameters
    ----------
    fit : VisitRateFit
        A fit of one kind (``fit.fit_visit_rate``).

    Returns
    -------
    pd.DataFrame
        One row per unit, axis, grid point and state: the unit's key,
        ``fit_by``, ``kind``, ``model``, ``axis`` (a clock column, the visit
        index, a count column, or the reward-history curve's term), ``point``
        (the grid point: s on a clock, the visit index on the drift, the
        count on a count axis, the lag on the lag axis), ``state`` (on a
        time, visit or count axis one of ``series_form.STATES``: an omission
        visit, a rewarded visit before its pump onset, after it; on the lag
        axis the past outcome: ``omission``, ``rewarded`` or ``unknown``),
        and the measures of the fit's family (``fit.family.axis_measures``):
        for a rate ``visits``, ``bins`` and ``at_risk_s``; for the kind given
        an event ``visits``, ``swr_events`` and ``no_swr_events``. A point
        holds the rows of its cell (``series_form.clock_cells``), the last
        cell also those beyond the axis's range. The counts are of the unit's
        rows, whether or not its fit is kept.
    """
    return pd.DataFrame(_axis_count_rows(fit))


def _axis_count_rows(fit: VisitRateFit, axis: str | None = None) -> list[dict]:
    """The rows of :func:`axis_count_table`, only those of ``axis`` when
    given."""
    measures = fit.family.axis_measures
    rows = []
    for record in fit_records(fit):
        for on, counted in record.cohort_counts.get(AXIS_COUNTS, {}).items():
            if axis is not None and on != axis:
                continue
            for state in counted[measures[0]]:
                for j, point in enumerate(counted["grid"]):
                    rows.append(
                        {
                            **unit_columns(record),
                            "kind": fit.kind,
                            "model": fit.model,
                            "axis": on,
                            "point": point,
                            "state": state,
                            **{m: counted[m][state][j] for m in measures},
                        }
                    )
    return rows


def _with_axis_counts(
    curves: pd.DataFrame, fit: VisitRateFit, axis: str, point: str
) -> pd.DataFrame:
    """``curves`` with the counts of each point's cell on ``axis`` in each
    state (``<measure>_<state>``, each of the family's measures,
    :func:`axis_count_table`), joined on the
    unit's key and the point (named ``point`` in ``curves``); NaN for a
    unit with no counts along the axis (a unit not fitted).

    Raises
    ------
    ValueError
        If the counts do not join one to one, or a unit with counts along
        the axis has none at a point of its curve (the curve's grid and the
        counts' grid must match exactly).
    """
    counts = pd.DataFrame(_axis_count_rows(fit, axis))
    if counts.empty:
        return curves
    wide = counts.pivot_table(
        index=[*UNIT_KEY_COLUMNS, "point"],
        columns="state",
        values=list(fit.family.axis_measures),
    )
    wide.columns = [f"{measure}_{state}" for measure, state in wide.columns]
    wide = wide.reset_index().rename(columns={"point": point})
    joined = curves.merge(
        wide,
        on=[*UNIT_KEY_COLUMNS, point],
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    if len(joined) != len(curves):
        raise ValueError(f"the counts on {axis} do not join the curve's points")
    has_counts = pd.MultiIndex.from_frame(joined[list(UNIT_KEY_COLUMNS)]).isin(
        pd.MultiIndex.from_frame(wide[list(UNIT_KEY_COLUMNS)])
    )
    unmatched = (joined["_merge"] == "left_only").to_numpy() & has_counts
    if unmatched.any():
        first = joined.loc[unmatched, [*UNIT_KEY_COLUMNS, point]].iloc[0].to_dict()
        raise ValueError(
            f"{int(unmatched.sum())} curve point(s) on {axis} have no counts in a "
            f"unit with counts along the axis (first: {first}): the curve's grid "
            "and the counts' grid differ"
        )
    return joined.drop(columns="_merge")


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
    for key in _keys_of(estimand):
        if not _has(fit, key):
            why = ""
            if estimand in _SUMMED and key == REW_X_VALUE_KEY:
                why = (
                    f": without {REW_X_VALUE_KEY} its value slope is one slope for "
                    f"all time, read as {VALUE}"
                )
            elif key == VALUE_KEY and _has(fit, VALUE_SMOOTH_KEY):
                why = (
                    f": its value is a smooth ({VALUE_SMOOTH_KEY}), with no "
                    "straight-line value slope"
                )
            raise ValueError(f"model {fit.model} has no coefficient of {key}{why}")
    return column


def _keys_of(estimand: str) -> list[str]:
    """The term keys a simple coefficient's reading reads: its term's and,
    for a reading of :data:`_SUMMED`, each summed coefficient's."""
    return [ESTIMANDS[estimand][1], *(k for _, k in _SUMMED.get(estimand, ()))]


def model_estimands(fit: VisitRateFit) -> list[str]:
    """The simple coefficients of :data:`ESTIMANDS` the fit's model can give
    (:func:`unit_estimands`): those whose every term key the model has. A
    model with ``rew:value`` and the value as a smooth (``joint:value-smooth``)
    has no straight-line value slope, so of the value's three readings it
    gives :data:`VALUE_REWARDED_LESS_UNREWARDED` only; the others are not its
    readings (no row), as any term a model lacks."""
    return [e for e in ESTIMANDS if all(_has(fit, k) for k in _keys_of(e))]


def _scale_factor(design: Design, record: FitRecord, column: str, scale: str) -> float:
    """The factor that takes the fitted coefficient of ``column`` (per SD
    over the unit's bins) to ``scale`` (:data:`SCALES`)."""
    if scale == "per_bin_sd":
        return 1.0
    bin_sd = design.column_sd(column)
    if scale == "per_raw_unit":
        return 1.0 / bin_sd
    visit = record.model_settings.get("covariate_scale", {}).get(column, {})
    return float(visit.get("visit_sd", np.nan)) / bin_sd


def _reading_contrast(design: Design, column: str, names: Sequence[str]) -> np.ndarray:
    """The contrast over the design's coefficients of a reading per SD of
    ``column`` over the unit's bins.

    One coefficient (``names`` is ``[column]``) is itself. A sum takes each
    coefficient, fitted per SD of its own column over the bins, to the unit
    of ``column`` first: its weight is the SD of ``column`` over the SD of
    its own column (``Design.column_sd``), so that the sum is formed on one
    scale.

    Returns
    -------
    np.ndarray, shape (n_coef,)
    """
    if list(names) == [column]:
        return coefficient_contrast(design.coef_names, (column,))
    contrast = np.zeros(len(design.coef_names))
    sd = design.column_sd(column)
    for name in names:
        contrast[design.coef_names.index(name)] = sd / design.column_sd(name)
    return contrast


def _raw_reading(
    design: Design,
    record: FitRecord,
    summed: Sequence[tuple[str, str]],
    scale: str,
) -> tuple[np.ndarray, float]:
    """A summed reading per raw unit of the value, in a model with no slope
    of the value itself (the value as a smooth): each coefficient over the
    SD of its own column (``Design.column_sd``), and the factor of ``scale``:
    1 per raw unit, the value's SD over the unit's visits per visit SD
    (``covariate_scale``), NaN per SD over the bins (the design has no SD of
    the value)."""
    contrast = np.zeros(len(design.coef_names))
    for name, _ in summed:
        contrast[design.coef_names.index(name)] = 1.0 / design.column_sd(name)
    if scale == "per_raw_unit":
        return contrast, 1.0
    if scale == "per_visit_sd":
        visit = record.model_settings.get("covariate_scale", {}).get(VALUE, {})
        return contrast, float(visit.get("visit_sd", np.nan))
    return contrast, np.nan


def _not_finite(record: FitRecord, summed: Sequence[tuple[str, str]]) -> list[str]:
    """The coefficients of a reading (``summed``: each one's column and term
    key) that the record has no finite value of; all of them if none is
    found."""
    names = [name for name, _ in summed]
    found = [
        name
        for name in names
        if name in record.coef_names
        and not np.isfinite(record.coef[record.coef_names.index(name)])
    ]
    return found or names


def unit_estimands(
    fit: VisitRateFit,
    estimand: str = REWARD_ESTIMAND,
    *,
    scale: str = SCALES[0],
    cohort: Mapping[tuple[str, str, str], CohortRows] | None = None,
) -> pd.DataFrame:
    """A simple coefficient in each unit of the fit, with its variance.

    Parameters
    ----------
    fit : VisitRateFit
        A fit of one kind of a model with the coefficient.
    estimand : str
        One of :data:`ESTIMANDS`: :data:`REWARD_ESTIMAND` (the default; in B2
        the one constant reward effect, in B3 and after the mean reward
        effect over the unit's rewarded rows), value (in a model with
        ``rew:value``, the value slope in unrewarded time), uncertainty,
        ``rew:value`` (the value slope in rewarded time less that in
        unrewarded time), a level after a change, or one of the three
        numbers of the value part, only in a model with both terms and each
        on the value's scales: :data:`VALUE_IN_REWARDED_TIME`, the value
        slope in rewarded time ``a + b`` (``a`` the value's coefficient,
        ``b`` the product's); :data:`VALUE_IN_UNREWARDED_TIME`, ``a`` (the
        ``value`` rows' numbers); :data:`VALUE_REWARDED_LESS_UNREWARDED`,
        ``b`` per unit of value. On every scale the first is the second plus
        the third. A well's level (:data:`WELL_LEVEL_ESTIMANDS`), the SD
        of the levels (:data:`WELL_SD`) or its noise floor
        (:data:`WELL_SD_NOISE_FLOOR`), in a model with the well term
        (:func:`_well_estimands`). The reward effect at the times events
        start (:data:`REWARD_AT_EVENT_TIMES`), in a model with the
        reward-effect curve, read from ``cohort``
        (:func:`_event_time_estimands`).
    scale : str
        One of :data:`SCALES` (default: the fitted coefficient). For ``rew``
        and the levels (0/1 columns) the first two are the same, and there
        is no visit SD. The value slope in rewarded time is read on the
        value's scales, as the value slope is. With ``a`` and ``b`` the
        fitted coefficients (each per SD of its own column over the unit's
        bins) and ``sd_v`` and ``sd_p`` the SDs of the value and of the
        product over the bins (by which the fit divides their columns): per
        SD of the value over the bins ``a + b sd_v / sd_p``, per raw unit of
        value ``a / sd_v + b / sd_p``, and
        per SD of the value over the unit's visits (the raw slope times that
        SD). Its variance is ``w' V w`` over the two coefficients, the
        covariance of ``a`` and ``b`` included. The difference is read the
        same way with ``a`` left out: ``b sd_v / sd_p`` per SD of the value
        over the bins, ``b / sd_p`` per raw unit, the raw slope times the
        value's visit SD per SD over the visits. Per SD the ``rew:value``
        reading is per SD of the product, so it is not this difference.
    cohort : mapping of (animal, session_date, epoch) to CohortRows, optional
        The cohort rows the fit was made from (``visit_cohort.cohort_rows``;
        the kind model's, ``event_kind_model``): where the events are. Read
        only for :data:`REWARD_AT_EVENT_TIMES`, which needs it.

    Returns
    -------
    pd.DataFrame
        One row per unit: ``animal``, ``session_date``, ``epoch`` (``""``
        for a part the unit lacks), ``fit_by``, ``kind``, ``model``,
        ``settings`` (:func:`settings_id`), ``estimand_id``, ``scale``,
        ``estimate``, ``variance``, ``se`` and ``why_no_value``. The value
        is NaN for a unit without a kept fit (not converged, or a ``no_fit``
        cause), whose design leaves the term out, with the coefficient left
        out by the fitter, or with no SD of the scale; ``why_no_value`` says
        which (one of ``series_form.NO_VALUE_REASONS`` with its detail), and is
        empty where the unit has a value.

    Raises
    ------
    ValueError
        For an estimand the model lacks, or a scale not in :data:`SCALES`;
        for :data:`REWARD_AT_EVENT_TIMES` without ``cohort``, or with rows
        that are not those the fit used.
    """
    column = _estimand(fit, estimand)
    summed = _SUMMED.get(estimand, ((column, ESTIMANDS[estimand][1]),))
    if scale not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}: {scale!r}")
    if ESTIMANDS[estimand][1] == WELL_KEY:
        return _well_estimands(fit, estimand, scale)
    if estimand == REWARD_AT_EVENT_TIMES:
        return _event_time_estimands(fit, scale, cohort)
    rows = []
    for record in fit_records(fit):
        design = fit.design_of(record)
        estimate = variance = np.nan
        absent = [
            (name, key)
            for name, key in summed
            if design is not None and name not in design.coef_names
        ]
        if design is None or not record.kept:
            why = fit_not_kept(record)
        elif absent:
            why = term_left_out(record, absent[0][1], absent[0][0])
        else:
            # a reading on the value's scales in a model whose value is not a
            # straight line (no slope of the value, no SD of it over the bins):
            # read per raw unit of the value
            raw = column not in design.coef_names
            if raw:
                contrast, factor = _raw_reading(design, record, summed, scale)
            else:
                contrast = _reading_contrast(design, column, [n for n, _ in summed])
                factor = _scale_factor(design, record, column, scale)
            on_fit = design.contrast_on(contrast, record.coef_names)
            value = evaluate_contrast(
                on_fit,
                np.asarray(record.coef, dtype=float),
                np.asarray(record.vcov, dtype=float),
            )
            estimate = value.estimate * factor
            variance = value.variance * factor**2
            if raw and scale == "per_bin_sd":
                why = no_value(
                    NOT_IN_MODEL,
                    f"{column}: no straight-line slope of it, so no SD of it over "
                    "the bins",
                )
            elif not np.isfinite(value.estimate):
                why = coefficient_left_out(record, _not_finite(record, summed))
            elif scale == "per_visit_sd" and not np.isfinite(factor):
                why = no_value(NO_VISIT_SD, column)
            elif not np.isfinite(estimate):
                why = no_value(VALUE_NOT_FINITE)
            else:
                why = ""
        rows.append(estimand_row(fit, record, estimand, scale, estimate, variance, why))
    return pd.DataFrame(rows)


def _unit_events(
    fit: VisitRateFit,
    record: FitRecord,
    cohort: Mapping[tuple[str, str, str], CohortRows],
) -> tuple[np.ndarray, np.ndarray]:
    """The events of one unit's fitted rows: each bin's time since arrival
    on the curve's log axis and its events, for the bins with an event.

    The fitted rows are the model's rows of each of the unit's sessions
    (``fit.model_rows``, the rows the fit reads). A row of the rate
    holds its bin's event starts (its response); a row of the kind model is
    one event.

    Returns
    -------
    x : np.ndarray, shape (n_bins_with_events,)
        The bins' times since arrival on the log axis
        (``series_form.LOG_ARRIVAL``).
    n : np.ndarray, shape (n_bins_with_events,)
        The events of each bin.

    Raises
    ------
    ValueError
        If a session of the unit is not in ``cohort``, its rows are of
        another kind, or its model rows are not as many as the fit used.
    """
    x, n = [], []
    for entry, key in zip(record.sessions, record.session_keys, strict=True):
        if entry["n_rows"] == 0:
            continue
        if key not in cohort:
            raise ValueError(f"session {'/'.join(key)} is not in the cohort rows")
        if cohort[key].kind != fit.kind:
            raise ValueError(
                f"session {'/'.join(key)}: rows of {cohort[key].kind}, not {fit.kind}"
            )
        rows, _ = model_rows(cohort[key].rows, fit.spec, fit.settings, fit.family)
        if len(rows) != entry["n_rows"]:
            raise ValueError(
                f"session {'/'.join(key)}: {len(rows)} model rows, but the fit "
                f"used {entry['n_rows']}: the rows are not the fit's"
            )
        count = fit.family.event_count
        events = (
            rows[count].to_numpy(dtype=float)
            if count is not None
            else np.ones(len(rows))
        )
        has = events > 0
        x.append(rows[LOG_ARRIVAL].to_numpy(dtype=float)[has])
        n.append(events[has])
    return np.concatenate([np.empty(0), *x]), np.concatenate([np.empty(0), *n])


def _event_time_estimands(
    fit: VisitRateFit,
    scale: str,
    cohort: Mapping[tuple[str, str, str], CohortRows] | None,
) -> pd.DataFrame:
    """:func:`unit_estimands` of the reward effect at the times events start
    (:data:`REWARD_AT_EVENT_TIMES`).

    In each unit the reading is the contrast ``c = e_rew + sum_e n_e r(x_e) /
    sum_e n_e`` of the fit's coefficients: ``e_rew`` picks ``rew``'s
    coefficient, ``r(x)`` is the row of the reward-effect curve's basis at
    the log time since arrival ``x`` (``series_readings.curve_rows``), and the sum
    runs over the bins of the unit's fitted rows with ``n_e`` events of the
    fitted kind (:func:`_unit_events`). It is ``rew + f(t)`` averaged over
    the events. Its variance is ``c' V c`` from the fit's covariance: the
    events' times are taken as fixed, as the other constants of the design
    are. A unit with no event of the kind has no value
    (``VALUE_NOT_FINITE``, with that detail); the scales are ``rew``'s (a
    0/1 column: per SD over the bins and per raw unit the same, no visit SD).

    Raises
    ------
    ValueError
        Without ``cohort``, or with rows that are not the fit's
        (:func:`_unit_events`).
    """
    if cohort is None:
        raise ValueError(
            f"{REWARD_AT_EVENT_TIMES} needs the cohort rows the fit was made from"
        )
    return event_time_estimands(
        fit,
        scale,
        level=REWARD,
        key=REWARD_EFFECT_KEY,
        term=REWARD_EFFECT_TERM,
        events=lambda record: _unit_events(fit, record, cohort),
        probe=probe,
        factor=lambda design, record: _scale_factor(design, record, REWARD, scale),
    )


def _well_estimands(fit: VisitRateFit, estimand: str, scale: str) -> pd.DataFrame:
    """:func:`unit_estimands` of a well's level, of the SD of the levels or
    of the SD's noise floor.

    In each unit, the wells with a level are those whose coefficient is
    finite. The support rule leaves out a well with too few visits: its rows
    stay in the fit with no column of their own, so that well becomes the
    reference of the raw well coefficients (each is then the log rate ratio
    against the left-out well, the session baselines fitting its rows); the
    readings are not, because they are re-centered on the wells with a
    level. A well's reading is its coefficient less the mean of those wells'
    coefficients, with the variance of that contrast; the SD is the
    population SD of the readings over those wells, and the noise floor the
    root of the mean of their variances, each with no variance. A unit with
    fewer than two wells with a level has no value (the fitter's reasons for
    the wells left out). The scales are those of a 0/1 column: per SD over
    the bins and per raw unit the same, no visit SD.
    """
    target = next((w for w, e in WELL_LEVEL_ESTIMANDS.items() if e == estimand), None)
    named = WELL if target is None else WELL_COLUMNS[target]
    rows = []
    for record in fit_records(fit):
        design = fit.design_of(record)
        estimate = variance = np.nan
        if design is None or not record.kept:
            why = fit_not_kept(record)
        elif WELL_COLUMNS[WELLS[0]] not in design.coef_names:
            why = term_left_out(record, WELL_KEY, named)
        else:
            coef = np.asarray(record.coef, dtype=float)
            at = {name: j for j, name in enumerate(record.coef_names)}
            active = [w for w, c in WELL_COLUMNS.items() if np.isfinite(coef[at[c]])]
            left = [c for w, c in WELL_COLUMNS.items() if w not in active]
            if target is not None and target not in active:
                why = coefficient_left_out(record, [named])
            elif len(active) < 2:
                why = coefficient_left_out(record, left)
            else:
                readings = []
                column = {k: design.coef_names.index(WELL_COLUMNS[k]) for k in active}
                for w in active if target is None else [target]:
                    contrast = np.zeros(len(design.coef_names))
                    for k in active:
                        contrast[column[k]] -= 1 / len(active)
                    contrast[column[w]] += 1.0
                    readings.append(
                        evaluate_contrast(
                            design.contrast_on(contrast, record.coef_names),
                            coef,
                            np.asarray(record.vcov, dtype=float),
                        )
                    )
                factor = _scale_factor(design, record, WELL_COLUMNS[active[0]], scale)
                if estimand == WELL_SD:
                    d = np.array([r.estimate for r in readings])
                    estimate = float(np.sqrt(np.mean(d**2))) * factor
                elif estimand == WELL_SD_NOISE_FLOOR:
                    v = np.array([r.variance for r in readings])
                    estimate = float(np.sqrt(np.mean(v))) * factor
                else:
                    estimate = readings[0].estimate * factor
                    variance = readings[0].variance * factor**2
                if scale == "per_visit_sd" and not np.isfinite(factor):
                    why = no_value(NO_VISIT_SD, named)
                elif not np.isfinite(estimate):
                    why = no_value(VALUE_NOT_FINITE)
                else:
                    why = ""
        rows.append(
            {
                **unit_columns(record),
                "kind": fit.kind,
                "model": fit.model,
                "settings": settings_id(fit.settings),
                "estimand_id": estimand,
                "scale": scale,
                "estimate": estimate,
                "variance": variance,
                "se": float(np.sqrt(variance)),
                "why_no_value": why,
            }
        )
    return pd.DataFrame(rows)


#: The clock curves: a term key of the series -> its design term and clock.
_CLOCK_CURVES = {
    ARRIVAL_KEY: (ARRIVAL_TERM, ARRIVAL),
    LEAVING_KEY: (LEAVING_TERM, LEAVING),
}


def _has(fit: VisitRateFit, key: str) -> bool:
    """Whether the fit's model has the term ``key`` (``fit.spec``)."""
    return key in fit.spec.terms


def _curve_table(
    fit: VisitRateFit,
    key: str,
    term: str,
    read: Callable[[Design], np.ndarray],
    grid: np.ndarray,
    point: str,
    seed: int,
    counts: str,
    axis: str | None = None,
    clock: str | None = None,
) -> pd.DataFrame:
    """The one curve of the term ``key`` (the design term ``term``) in each
    unit (:func:`unit_curve_rows`: ``read`` gives a unit design's rows at the
    points ``grid``, shape ``(n_points,)``, named ``point``), with the counts
    of each point's cell on the axis ``counts`` (:func:`_with_axis_counts`);
    given ``axis``, the table's column ``axis``; given ``clock``, a curve on
    that visit clock, banded over its drawn range (``unit_curve_rows``). A
    model without the term is refused."""
    if not _has(fit, key):
        raise ValueError(f"model {fit.model} has no {term}")
    table = unit_curve_rows(fit, read, grid, point, seed, (term,), key, clock=clock)
    if axis is not None:
        table = table.assign(axis=axis)
    return _with_axis_counts(table, fit, counts, point)


def clock_curves(fit: VisitRateFit, *, seed: int) -> pd.DataFrame:
    """The clock curves of a fit in each unit, with their bands and the
    counts along their axes.

    The curves are the arrival curve shared by both values of ``rew`` and the
    leaving curve, those the model has, each on its clock's grid in seconds
    (``series_form.clock_grid``; the curve is on the log axis). Each curve
    sums to zero over its unit's rows, so only its shape has a meaning: the
    difference of the curve between two times, not its level. Each curve has
    its own simultaneous band and pointwise band (:func:`unit_curve_rows`).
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
        for a unit without a kept fit or with the curve left out, and
        ``why_no_value`` says why (empty where the point has a value).
    """
    tables = []
    for key, (term, clock) in _CLOCK_CURVES.items():
        if not _has(fit, key):
            continue
        grid = clock_grid(clock, fit.settings)
        axis = fit.settings.axis(grid)
        tables.append(
            _curve_table(
                fit,
                key,
                term,
                lambda design, t=term, x=axis: curve_rows(design, t, probe)(x),
                grid,
                "point",
                seed,
                clock,
                clock,
                clock,
            )
        )
    if not tables:
        raise ValueError(f"model {fit.model} has no clock curve")
    return pd.concat(tables, ignore_index=True)


def drift_curves(fit: VisitRateFit, *, seed: int) -> pd.DataFrame:
    """The drift over the session in each unit of the fit, with its bands
    and the counts along its axis.

    The curve is over the visit's place among the session's port
    experiences (``series_form.TRIAL``), on the drift's grid
    (``series_form.drift_grid``). It sums to zero over its unit's rows, so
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
        As :func:`clock_curves`, with ``axis`` ``series_form.TRIAL`` and
        ``point`` the visit index.

    Raises
    ------
    ValueError
        For a model without the drift.
    """
    grid = drift_grid()
    return _curve_table(
        fit,
        DRIFT_KEY,
        DRIFT_TERM,
        lambda design: curve_rows(design, DRIFT_TERM, probe)(grid),
        grid,
        "point",
        seed,
        TRIAL,
        TRIAL,
    )


def recency_curves(fit: VisitRateFit, *, seed: int) -> pd.DataFrame:
    """The curve over the trials since the visited well's visit before the
    present one, in each unit of the fit, with its bands and the counts along
    its axis.

    The curve is read at ``series_form.RECENCY_GRID`` (trials; the curve is
    over their log). It sums to zero over the unit's rows of a well visited
    before, so a point is the log rate ratio of a visit at that count against
    the curve's mean over those rows; the level of a well not visited before,
    against the same mean, is the estimand ``models.NEVER_VISITED``. Shown,
    not tested.

    Parameters
    ----------
    fit : VisitRateFit
        A fit of one kind of a model with the recency curve.
    seed : int
        The bands' seed, the same in every unit.

    Returns
    -------
    pd.DataFrame
        As :func:`clock_curves`, with ``axis``
        ``visit_covariates.SINCE_WELL_VISIT`` and ``point`` the trials, and
        the counts of the point's cell (``series_form.recency_grid_cells``)
        over the rows of a well visited before, in each state.

    Raises
    ------
    ValueError
        For a model without the recency curve.
    """
    grid = np.asarray(sf.RECENCY_GRID, dtype=float)
    return _curve_table(
        fit,
        RECENCY_KEY,
        RECENCY_TERM,
        lambda design: curve_rows(design, RECENCY_TERM, probe)(np.log(grid)),
        grid,
        "point",
        seed,
        SINCE_WELL_VISIT,
        SINCE_WELL_VISIT,
    )


def value_curves(fit: VisitRateFit, *, seed: int) -> pd.DataFrame:
    """The value as a smooth (``joint:value-smooth``) in each unit of the
    fit, with its bands and the counts along its axis.

    The curve over the visited well's value is read at each point of
    ``series_form.VALUE_GRID`` against value 0.5
    (``series_readings.value_curve_rows``): the log rate ratio of a bin at
    that value against one at 0.5, the other terms equal. A straight line of
    slope ``b`` per unit of value reads ``b (v - 0.5)``.

    Parameters
    ----------
    fit : VisitRateFit
        A fit of one kind of a model with the value as a smooth.
    seed : int
        The bands' seed, the same in every unit.

    Returns
    -------
    pd.DataFrame
        As :func:`clock_curves`, with ``axis`` ``VALUE`` and ``point`` the
        value, and the counts of the point's cell
        (``series_form.value_cells``) in each state.

    Raises
    ------
    ValueError
        For a model without the value as a smooth.
    """
    return _curve_table(
        fit,
        VALUE_SMOOTH_KEY,
        VALUE_SMOOTH_TERM,
        lambda design: value_curve_rows(design, VALUE_SMOOTH_TERM, probe),
        np.asarray(sf.VALUE_GRID, dtype=float),
        "point",
        seed,
        VALUE,
        VALUE,
    )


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
        ``series_form.PAST_STATES`` (``visits_<state>``, ``bins_<state>``,
        ``at_risk_s_<state>``). A unit without a kept fit, or with the curve
        left out, has NaN estimates, and ``why_no_value`` says why (empty
        where the point has a value).
    """
    return _curve_table(
        fit,
        REWARD_HISTORY_KEY,
        LAG_TERM,
        lambda design: lag_curve_rows(design, LAG_TERM, PAST_OUTCOME_COLUMNS, probe),
        np.asarray(LAGS),
        "lag",
        seed,
        LAG_TERM,
    )


#: The history curves: a term key of the series -> its design term.
_HISTORY_CURVES = {
    HISTORY_SELF_KEY: HISTORY_SELF_TERM,
    HISTORY_OTHER_KEY: HISTORY_OTHER_TERM,
}


def history_curves(fit: VisitRateFit, *, seed: int) -> pd.DataFrame:
    """The event-history curves of a fit in each unit, with their bands and
    the counts along the lag axis.

    Each curve, at a lag ``l`` (s from a past event's end to the bin's first
    at-risk instant, ``risk_start_s``), is the log rate ratio of a bin with one past event of that kind
    at ``l`` against a bin with no past event of that kind within
    ``visit_cohort.MAX_LAG_S`` (the other terms equal); a bin's history is
    the sum of the curve over its past events
    (``readings.history_curve_rows``). The grid is the lag axis's cells
    (``event_history.history_cells``: even on ``log(lag + c)``, in s). Each
    curve has its own simultaneous band and pointwise band, conditional on
    the penalties chosen (``unit_curve_rows``). Where the counts are thin (the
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
        NaN estimates for a unit without a kept fit or with the curve left
        out, and ``why_no_value`` says why (empty where the point has a
        value); the counts are of the unit's rows either way (NaN for a unit
        not fitted, which has none).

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
        table = unit_curve_rows(
            fit,
            lambda design, t=term: history_curve_rows(design, t, grid, fit.settings),
            grid,
            "lag_s",
            seed,
            (term,),
            key,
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
    arrival (``readings.reward_effect_rows``, on the arrival clock's grid
    in seconds, ``series_form.clock_grid``). Shown, not tested. Beside each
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
        ``log_penalty`` and ``at_boundary``, the counts, and ``why_no_value``;
        NaN for a unit without a kept fit, with a coefficient the curve uses
        left out, or whose design leaves the curve out (a unit with no row of
        ``rew`` 1), and ``why_no_value`` says which (empty where the point has
        a value).

    Raises
    ------
    ValueError
        For a model without the reward-effect curve (before B3).
    """
    grid = clock_grid(ARRIVAL, fit.settings)
    return _curve_table(
        fit,
        REWARD_EFFECT_KEY,
        REWARD_EFFECT_TERM,
        lambda design: reward_effect_rows(design, grid, fit.settings),
        grid,
        "time_since_arrival_s",
        seed,
        ARRIVAL,
        clock=ARRIVAL,
    )


def _count_key(fit: VisitRateFit, count: str) -> str:
    """The term key of the count curve over ``count``; a ``count`` that is
    not one of the series' counts, or a model without its curve, is
    refused."""
    keys = [k for k, c in COUNT_TERMS.items() if c == count]
    if not keys:
        raise ValueError(
            f"count must be one of {sorted(COUNT_TERMS.values())}: {count!r}"
        )
    (key,) = keys
    if not _has(fit, key):
        raise ValueError(f"model {fit.model} has no {key}")
    return key


def count_shape_curves(fit: VisitRateFit, count: str, *, seed: int) -> pd.DataFrame:
    """A count curve alone, without its level, in each unit of the fit, with
    its bands: the log rate ratio at each count of ``COUNT_GRID`` but the
    last against the curve's own mean over the unit's bins where it applies
    (after the session's first real change or switch). It says how the rate
    changes with the count, and :func:`count_effect_curves` how the rate at
    a count compares with the visits before the first change, a comparison
    that holds the level's uncertainty too. Shown, not tested.

    Parameters
    ----------
    fit : VisitRateFit
    count : str
        ``visit_covariates.SINCE_RULE_CHANGE``, ``SINCE_PATCH_SWITCH`` or
        ``UNTIL_PATCH_SWITCH``.
    seed : int

    Returns
    -------
    pd.DataFrame
        As :func:`drift_curves`, the point named ``count``.

    Raises
    ------
    ValueError
        For a ``count`` that is not one of the series' counts, or a model
        without its curve.
    """
    key, term = _count_key(fit, count), COUNT_CURVE_TERMS[count]
    grid = np.asarray(COUNT_GRID[:-1], dtype=float)
    return _curve_table(
        fit,
        key,
        term,
        lambda design: curve_rows(design, term, probe)(np.log1p(grid)),
        grid,
        count,
        seed,
        count,
    )


def count_effect_curves(fit: VisitRateFit, count: str, *, seed: int) -> pd.DataFrame:
    """A count curve's total effect in each unit of the fit, with its
    bands: the level after the session's first real change or switch plus
    the curve (``readings.count_effect_rows``), at each count of
    ``COUNT_GRID`` but the last (the log rate ratio of a bin where the curve
    applies against one where it does not), and beside it the level alone
    (``level``, ``level_se``) and the counts of the point's cell over the
    rows where the curve applies, in each state. Shown, not tested.

    Parameters
    ----------
    fit : VisitRateFit
    count : str
        ``visit_covariates.SINCE_RULE_CHANGE``, ``SINCE_PATCH_SWITCH`` or
        ``UNTIL_PATCH_SWITCH``.
    seed : int

    Returns
    -------
    pd.DataFrame
        As :func:`reward_effect_curves`, the point named ``count``, with
        ``level`` and ``level_se``.

    Raises
    ------
    ValueError
        For a ``count`` that is not one of the series' counts, or a model
        without its curve.
    """
    key = _count_key(fit, count)
    grid = np.asarray(COUNT_GRID[:-1], dtype=float)
    curve = COUNT_CURVE_TERMS[count]
    curves = unit_curve_rows(
        fit,
        lambda design: count_effect_rows(design, count, grid),
        grid,
        count,
        seed,
        (curve,),
        key,
    )
    levels = {}
    for record in fit_records(fit):
        design = fit.design_of(record)
        level = (np.nan, np.nan)
        if (
            design is not None
            and record.kept
            and APPLIES[count] in design.coef_names
            and APPLIES[count] in record.coef_names
        ):
            j = record.coef_names.index(APPLIES[count])
            level = (float(record.coef[j]), float(np.sqrt(record.vcov[j][j])))
        levels[tuple(unit_columns(record).values())] = level
    keys = [
        tuple(row) for row in curves[list(UNIT_KEY_COLUMNS)].itertuples(index=False)
    ]
    curves["level"] = [levels[k][0] for k in keys]
    curves["level_se"] = [levels[k][1] for k in keys]
    return _with_axis_counts(curves, fit, count, count)
