"""The visit rate series' curves and values, per unit of the fit and over units.

A fit of a model of the series gives one record per unit of the fit
(``fit_by``: a recording day or an animal, or a session for the validation
and comparison; ``visit_rate.VisitRateSettings.fit_by``), each with its own
design (``visit_rate.VisitRateFit.designs``). The series has no declared time
window and no single reading point: a curve is read as the curve with its
variability and the counts along its axis. No unit is left out for few data:
a unit with few data stays, with its counts.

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
uncertainty and the levels after a change; ``visit_rate.READ_SLOPES``), the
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
(``terms.Design.contrast_on``, which refuses a contrast that reads a
baseline), so its variance in a unit is exact: ``c' V c`` with ``V`` the
fit's Bayesian covariance (``regression.contrasts``). Values of records of
different units are refused. The estimates are on the log scale (a log rate
ratio).

A value that cannot exist is NaN and has a recorded reason: every unit table
has the column ``why_no_value``, empty where the unit has a value, else one
of ``visit_rate.NO_VALUE_REASONS`` with its detail (``"<reason>: <detail>"``):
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
from continuum_swr_replay.analysis.regression.record import FitRecord
from continuum_swr_replay.analysis.regression.terms import Design
from continuum_swr_replay.analysis.regression.units import (
    summarize_units,
    without_value_column,
)
from continuum_swr_replay.analysis.shared_statistics import draws_sd_scale
from continuum_swr_replay.columns import require_columns
from continuum_swr_replay.tables.session_keys import (
    SESSION_COLUMNS,
    FitBy,
)

from ..declared_tests import DIFFERENCE, KINDS
from . import event_history as eh
from .visit_rate import (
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
    NO_VALUE_REASONS,
    NO_VISIT_SD,
    PAST_STATES,
    REW_X_VALUE,
    REW_X_VALUE_KEY,
    REWARD,
    REWARD_EFFECT_KEY,
    REWARD_EFFECT_TERM,
    REWARD_HISTORY_KEY,
    REWARD_KEY,
    SINCE_PATCH_SWITCH,
    SINCE_RULE_CHANGE,
    STATES,
    TRIAL,
    UNCERTAINTY,
    UNCERTAINTY_KEY,
    VALUE,
    VALUE_KEY,
    VALUE_NOT_FINITE,
    WELL,
    WELL_COLUMNS,
    WELL_KEY,
    WELLS,
    CohortRows,
    VisitRateFit,
    VisitRateSettings,
    clock_grid,
    coefficient_left_out,
    count_effect_rows,
    curve_rows,
    drift_grid,
    fit_not_kept,
    history_curve_rows,
    lag_curve_rows,
    model_rows,
    no_value,
    no_value_reason,
    reward_effect_rows,
    term_left_out,
    unit_columns,
)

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

#: The estimand id of the reward effect at the times events start (D51): in a
#: model with ``rew`` and the reward-effect curve ``f``, the log rate ratio of
#: rewarded to unrewarded time at time ``t`` since arrival is ``rew + f(t)``;
#: this reading is its mean over the unit's events of the fitted kind (every
#: event in the unit's fitted rows, rewarded or not, each event once, at the
#: time since arrival of the bin it starts in). ``rew`` alone is that log ratio
#: averaged over the unit's rewarded bins, the first second after arrival
#: included, where events are rare and the curve is set by the penalty. In the
#: kind model the events are every row, and the reading is the log odds ratio
#: averaged the same way.
REWARD_AT_EVENT_TIMES = "rew_at_event_times"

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

#: Each simple coefficient that is read (``visit_rate.READ_SLOPES``): its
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

#: The scales a simple coefficient is read on (``visit_rate.slope_readings``):
#: per SD of its column over the unit's bins (the fitted coefficient; a 0/1
#: column is not scaled, so there it is the coefficient itself), per raw unit
#: of the column, and per SD over the unit's visits (only where the unit step
#: recorded that SD). Which one is reported is not chosen here.
SCALES: tuple[str, ...] = ("per_bin_sd", "per_raw_unit", "per_visit_sd")

#: The key columns of every unit table: the record's key (``""`` where the
#: unit has no such part, ``FitRecord``) and the unit of the fit.
UNIT_KEY_COLUMNS: tuple[str, ...] = (*SESSION_COLUMNS, "fit_by")

# --- The column contract of the unit tables ---------------------------------

#: The columns that name one curve of a curve table (every curve table has
#: them): the kind, the model, the fit's settings (:func:`settings_id`) and
#: the curve's design term.
CURVE_IDENTITY_COLUMNS: tuple[str, ...] = ("kind", "model", "settings", "term")

#: The columns that describe a curve where a table has them (the clock
#: column or the visit index of the axis; the past event's kind of a history
#: curve). Each is a function of the curve's term: one value per curve.
CURVE_LABEL_COLUMNS: tuple[str, ...] = ("axis", "past_kind")

#: The point column of each curve table: a curve table has exactly one.
POINT_COLUMNS: tuple[str, ...] = (
    "point",
    "time_since_arrival_s",
    "lag",
    "lag_s",
    SINCE_RULE_CHANGE,
    SINCE_PATCH_SWITCH,
)

#: The columns that name one coefficient of a value table
#: (:func:`unit_estimands`).
VALUE_IDENTITY_COLUMNS: tuple[str, ...] = (
    "kind",
    "model",
    "settings",
    "estimand_id",
    "scale",
)

#: The columns of every unit table that the readings over units read: the
#: unit's value and why it has none (empty where it has one).
VALUE_COLUMNS: tuple[str, ...] = ("estimate", "why_no_value")

#: The measures of the counts along a time, visit, count or lag axis, of
#: every family (``SeriesFamily.axis_measures``: the rate's, and the kind
#: given an event's), each joined to a point once per state.
_AXIS_MEASURES = ("visits", "bins", "at_risk_s", "swr_events", "no_swr_events")

#: The measures of the counts along the history's lag axis, of every family
#: (``SeriesFamily.history_measures``).
_HISTORY_MEASURES = (
    "pairs",
    "bins",
    "at_risk_s",
    "visits",
    "past_events",
    "swr_events",
    "no_swr_events",
)

#: Every count column a curve table can have, each named in full: a measure
#: of the axis in each state (``<measure>_<state>``: ``visit_rate.STATES``,
#: and the past outcomes ``visit_rate.PAST_STATES`` of the lag axis), and the
#: history's measures. The readings over units sum these, and only these,
#: over the units.
COUNT_COLUMNS: tuple[str, ...] = tuple(
    dict.fromkeys(
        [
            *(
                f"{measure}_{state}"
                for measure in _AXIS_MEASURES
                for state in dict.fromkeys([*STATES, *PAST_STATES.values()])
            ),
            *_HISTORY_MEASURES,
        ]
    )
)

#: A unit of the difference between the kinds that has no row of one kind.
NO_ROW_OF_A_KIND = "no row of a kind"

#: The count of units without a value for each reason, in each summary over
#: units (:func:`summarize_estimands`, :func:`curve_over_animals`,
#: :func:`spread_over_days`): reason (``visit_rate.NO_VALUE_REASONS`` and
#: :data:`NO_ROW_OF_A_KIND`) -> its column, ``n_without_value_<reason>``.
NO_VALUE_COUNT_COLUMNS: dict[str, str] = {
    reason: without_value_column(reason)
    for reason in (*NO_VALUE_REASONS, NO_ROW_OF_A_KIND)
}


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
                            **unit_columns(record),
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
    unit with no counts along the axis (a unit not fitted).

    Raises
    ------
    ValueError
        If the counts do not join one to one, or a unit with counts along
        the axis has none at a point of its curve (the curve's grid and the
        counts' grid must match exactly).
    """
    counts = axis_count_table(fit)
    counts = counts[counts["axis"] == axis] if not counts.empty else counts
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
    for key in [term, *(k for _, k in _SUMMED.get(estimand, ()))]:
        if not _has(fit, key):
            why = (
                f": without {REW_X_VALUE_KEY} its value slope is one slope for all "
                f"time, read as {VALUE}"
                if estimand in _SUMMED
                else ""
            )
            raise ValueError(f"model {fit.model} has no coefficient of {key}{why}")
    return column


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
        The cohort rows the fit was made from (``visit_rate.cohort_rows``;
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
        which (one of ``visit_rate.NO_VALUE_REASONS`` with its detail), and is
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
    for record in _records(fit):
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
            contrast = _reading_contrast(design, column, [n for n, _ in summed])
            on_fit = design.contrast_on(contrast, record.coef_names)
            value = evaluate_contrast(
                on_fit,
                np.asarray(record.coef, dtype=float),
                np.asarray(record.vcov, dtype=float),
            )
            factor = _scale_factor(design, record, column, scale)
            estimate = value.estimate * factor
            variance = value.variance * factor**2
            if not np.isfinite(value.estimate):
                why = coefficient_left_out(record, _not_finite(record, summed))
            elif scale == "per_visit_sd" and not np.isfinite(factor):
                why = no_value(NO_VISIT_SD, column)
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


def _unit_events(
    fit: VisitRateFit,
    record: FitRecord,
    cohort: Mapping[tuple[str, str, str], CohortRows],
) -> tuple[np.ndarray, np.ndarray]:
    """The events of one unit's fitted rows: each bin's time since arrival
    on the curve's log axis and its events, for the bins with an event.

    The fitted rows are the model's rows of each of the unit's sessions
    (``visit_rate.model_rows``, the rows the fit reads). A row of the rate
    holds its bin's event starts (its response); a row of the kind model is
    one event.

    Returns
    -------
    x : np.ndarray, shape (n_bins_with_events,)
        The bins' times since arrival on the log axis
        (``visit_rate.LOG_ARRIVAL``).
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
    the log time since arrival ``x`` (``visit_rate.curve_rows``), and the sum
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
    rows = []
    for record in _records(fit):
        design = fit.design_of(record)
        estimate = variance = np.nan
        if design is None or not record.kept:
            why = fit_not_kept(record)
        elif REWARD_EFFECT_TERM not in design.by_name:
            why = term_left_out(record, REWARD_EFFECT_KEY, REWARD_EFFECT_TERM)
        else:
            x, n = _unit_events(fit, record, cohort)
            if n.sum() == 0:
                why = no_value(VALUE_NOT_FINITE, "the unit has no event of the kind")
            else:
                contrast = coefficient_contrast(design.coef_names, (REWARD,))
                curve = curve_rows(design, REWARD_EFFECT_TERM)(x)
                contrast = contrast + n @ curve / n.sum()
                on_fit = design.contrast_on(contrast, record.coef_names)
                beta = np.asarray(record.coef, dtype=float)
                used = on_fit != 0.0
                lost = np.flatnonzero(used & ~np.isfinite(beta))
                factor = _scale_factor(design, record, REWARD, scale)
                if lost.size:
                    why = coefficient_left_out(
                        record, [record.coef_names[j] for j in lost]
                    )
                else:
                    value = evaluate_contrast(
                        on_fit, beta, np.asarray(record.vcov, dtype=float)
                    )
                    estimate = value.estimate * factor
                    variance = value.variance * factor**2
                    if scale == "per_visit_sd" and not np.isfinite(factor):
                        why = no_value(NO_VISIT_SD, REWARD)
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
                "estimand_id": REWARD_AT_EVENT_TIMES,
                "scale": scale,
                "estimate": estimate,
                "variance": variance,
                "se": float(np.sqrt(variance)),
                "why_no_value": why,
            }
        )
    return pd.DataFrame(rows)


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
    for record in _records(fit):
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
                for w in active if target is None else [target]:
                    contrast = np.zeros(len(design.coef_names))
                    for k in active:
                        contrast[design.coef_names.index(WELL_COLUMNS[k])] -= 1 / len(
                            active
                        )
                    contrast[design.coef_names.index(WELL_COLUMNS[w])] += 1.0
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


def _reasons(table: pd.DataFrame) -> np.ndarray:
    """Each row's reason for no value (``visit_rate.no_value_reason`` of its
    ``why_no_value``; ``""`` for a row with a value).

    Returns
    -------
    np.ndarray of str, shape (n_rows,)

    Raises
    ------
    ValueError
        If a row without a finite estimate has no reason, a row with one has
        a reason, or a reason is not one of ``visit_rate.NO_VALUE_REASONS``.
    """
    finite = np.isfinite(table["estimate"].to_numpy(dtype=float))
    why = table["why_no_value"].fillna("").astype(str)
    reasons = np.array([no_value_reason(w) for w in why], dtype=object)
    if (~finite & (reasons == "")).any():
        raise ValueError(
            f"{int((~finite & (reasons == '')).sum())} row(s) without a value have "
            "no reason in why_no_value: no unit is left out without its reason"
        )
    if (finite & (reasons != "")).any():
        raise ValueError("a row with a value has a reason for no value")
    return reasons


def _summary(
    values: pd.DataFrame,
    fit_by: FitBy,
    n_draws: int,
    seed: int,
    reasons: Sequence[str],
) -> dict[str, float | str]:
    """``units.summarize_units`` of one estimand (one row per unit), with the
    units without a finite value for each reason (``reasons``: the reason of
    each unit without a value, :data:`NO_VALUE_COUNT_COLUMNS`)."""
    return summarize_units(
        values,
        fit_by,
        "estimate",
        n_draws=n_draws,
        seed=seed,
        reasons=reasons,
        reason_set=tuple(NO_VALUE_COUNT_COLUMNS),
    )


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
        ``n_units``), ``n_units_without_value`` (for a kind, the units of
        the table whose estimate is not finite; for the difference, the
        units of either kind without a finite difference, a unit that one
        kind lacks included) and the same units for each reason
        (:data:`NO_VALUE_COUNT_COLUMNS`: for a kind, its ``why_no_value``;
        for the difference, :data:`NO_ROW_OF_A_KIND` for a unit that one kind
        lacks, else the reason of the first kind of ``SWR``, ``No SWR``
        without a value). Every finite value enters; the difference is taken
        unit by unit, over the units where both kinds have a finite value.

    Raises
    ------
    ValueError
        If the table lacks a column of the contract
        (:data:`UNIT_KEY_COLUMNS`, :data:`VALUE_IDENTITY_COLUMNS`,
        :data:`VALUE_COLUMNS`), a kind is missing, the values are of more
        than one unit of the fit or of more than one setting
        (:func:`settings_id`), a unit has more than one value of an
        estimand, scale and kind, or a unit without a value has no reason.
    """
    require_columns(
        unit_values,
        [*UNIT_KEY_COLUMNS, *VALUE_IDENTITY_COLUMNS, *VALUE_COLUMNS],
        "the unit values",
    )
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
    keys = [*UNIT_KEY_COLUMNS, "estimand_id", "scale", "kind"]
    if unit_values.duplicated(keys).any():
        raise ValueError(
            "a unit has more than one value of an estimand, scale and kind"
        )
    unit_values = unit_values.assign(_reason=_reasons(unit_values))
    out = []
    grouped = unit_values.groupby(["estimand_id", "scale"], sort=False)
    for (estimand_id, scale), values in grouped:
        named = {"estimand_id": estimand_id, "scale": scale}
        for kind in KINDS:
            of_kind = values[values["kind"] == kind]
            reasons = of_kind["_reason"][of_kind["_reason"] != ""]
            summary = _summary(of_kind, fit_by, n_draws, seed, list(reasons))
            out.append({**named, "tested": kind, **summary})
        index = list(UNIT_KEY_COLUMNS)
        estimate = values.pivot(index=index, columns="kind", values="estimate")
        reason = values.pivot(index=index, columns="kind", values="_reason")
        estimate, reason = (t.reindex(columns=list(KINDS)) for t in (estimate, reason))
        wide = pd.DataFrame(
            {"estimate": estimate[KINDS[0]] - estimate[KINDS[1]]}
        ).reset_index()
        summary = _summary(
            wide,
            fit_by,
            n_draws,
            seed,
            _difference_reasons(estimate, reason),
        )
        out.append({**named, "tested": DIFFERENCE, **summary})
    return pd.DataFrame(out)


def _difference_reasons(estimate: pd.DataFrame, reason: pd.DataFrame) -> list[str]:
    """The reason of each unit without a finite difference between the kinds
    (in the order of ``estimate``'s units): :data:`NO_ROW_OF_A_KIND` for a
    unit that one kind lacks, else the reason of the first kind in
    ``KINDS`` without a value, else ``VALUE_NOT_FINITE``.

    Parameters
    ----------
    estimate, reason : pd.DataFrame, shape (n_units, len(KINDS))
        Each unit's estimate and reason (``""`` for a value; NaN for a unit
        the kind lacks) of each kind, the columns in the order of ``KINDS``.
    """
    difference = estimate[KINDS[0]] - estimate[KINDS[1]]
    out = []
    for at in np.flatnonzero(~np.isfinite(difference.to_numpy(dtype=float))):
        of_unit = reason.iloc[at]
        if of_unit.isna().any():
            out.append(NO_ROW_OF_A_KIND)
            continue
        given = [r for r in of_unit if r]
        out.append(given[0] if given else VALUE_NOT_FINITE)
    return out


def _curve_rows(
    fit: VisitRateFit,
    C_of: Callable[[Design], np.ndarray],
    grid: np.ndarray,
    name: str,
    seed: int,
    terms: Sequence[str],
    key: str,
) -> pd.DataFrame:
    """One row per unit and grid point of the curve ``C @ beta`` (``C`` from
    the unit's design, ``C_of(design)``) with its simultaneous band (``low``,
    ``high``; ``bands.simultaneous_band``) and its pointwise band
    (``pointwise_low``, ``pointwise_high``: the estimate plus or minus the
    normal quantile of ``BAND_LEVEL`` times ``se``); NaN for a unit without
    a kept fit, whose design lacks a term of ``terms`` (the design terms
    ``C`` reads; of the series' term ``key``), or with a coefficient the
    curve uses left out, and ``why_no_value`` says which
    (``visit_rate.NO_VALUE_REASONS``; empty where the point has a value).
    Beside each point, the curve's ``term`` (the last of ``terms``) and how
    its penalty was set (``penalty_set``, ``log_penalty``, ``at_boundary``:
    the record's ``log_penalty`` entry).

    The bands of a unit are conditional on the penalties REML chose: they
    do not include the uncertainty of the choice of the smoothing parameters
    (no such correction is implemented)."""
    rows = []
    for record in _records(fit):
        design = fit.design_of(record)
        values = (*(np.full(grid.size, np.nan),) * 4, np.nan)
        if design is None or not record.kept:
            why = fit_not_kept(record)
        elif missing := [t for t in terms if t not in design.by_name]:
            why = term_left_out(record, key, missing[0])
        else:
            beta = np.asarray(record.coef, dtype=float)
            C_fit = np.stack(
                [design.contrast_on(c, record.coef_names) for c in C_of(design)]
            )
            used = np.any(C_fit != 0.0, axis=0)
            if np.isfinite(beta[used]).all():
                band = simultaneous_band(
                    C_fit, beta, np.asarray(record.vcov), seed=seed
                )
                values = (band.estimate, band.se, band.low, band.high, band.critical)
                why = ""
            else:
                lost = np.flatnonzero(used & ~np.isfinite(beta))
                why = coefficient_left_out(record, [record.coef_names[j] for j in lost])
        estimate, se, low, high, critical = values
        penalty = record.penalty(terms[-1])
        for j, point in enumerate(grid):
            rows.append(
                {
                    **unit_columns(record),
                    "kind": fit.kind,
                    "model": fit.model,
                    "settings": settings_id(fit.settings),
                    "term": terms[-1],
                    "penalty_set": "" if penalty is None else penalty.set.value,
                    "log_penalty": None if penalty is None else penalty.log_penalty,
                    "at_boundary": None if penalty is None else penalty.at_boundary,
                    name: point,
                    "estimate": estimate[j],
                    "se": se[j],
                    "low": low[j],
                    "high": high[j],
                    "pointwise_low": estimate[j] - _POINTWISE_Z * se[j],
                    "pointwise_high": estimate[j] + _POINTWISE_Z * se[j],
                    "critical": critical,
                    "why_no_value": why
                    or ("" if np.isfinite(estimate[j]) else no_value(VALUE_NOT_FINITE)),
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
    ARRIVAL_KEY: (ARRIVAL_TERM, ARRIVAL),
    LEAVING_KEY: (LEAVING_TERM, LEAVING),
}


def _has(fit: VisitRateFit, key: str) -> bool:
    """Whether the fit's model has the term ``key`` (``fit.spec``)."""
    return key in fit.spec.terms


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
        for a unit without a kept fit or with the curve left out, and
        ``why_no_value`` says why (empty where the point has a value).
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
            key,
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
    if not _has(fit, DRIFT_KEY):
        raise ValueError(f"model {fit.model} has no {DRIFT_TERM}")
    grid = drift_grid()
    table = _curve_rows(
        fit,
        lambda design: curve_rows(design, DRIFT_TERM)(grid),
        grid,
        "point",
        seed,
        (DRIFT_TERM,),
        DRIFT_KEY,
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
        left out, has NaN estimates, and ``why_no_value`` says why (empty
        where the point has a value).
    """
    if not _has(fit, REWARD_HISTORY_KEY):
        raise ValueError(f"model {fit.model} has no {LAG_TERM}")
    grid = np.asarray(LAGS)
    table = _curve_rows(
        fit, lag_curve_rows, grid, "lag", seed, (LAG_TERM,), REWARD_HISTORY_KEY
    )
    return _with_axis_counts(table, fit, LAG_TERM, "lag")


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
        table = _curve_rows(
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
    if not _has(fit, REWARD_EFFECT_KEY):
        raise ValueError(f"model {fit.model} has no {REWARD_EFFECT_TERM}")
    grid = clock_grid(ARRIVAL, fit.settings)
    curves = _curve_rows(
        fit,
        lambda design: reward_effect_rows(design, grid, fit.settings),
        grid,
        "time_since_arrival_s",
        seed,
        (REWARD_EFFECT_TERM,),
        REWARD_EFFECT_KEY,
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

    Raises
    ------
    ValueError
        For a ``count`` that is not one of the series' counts, or a model
        without its curve.
    """
    keys = [k for k, c in COUNT_TERMS.items() if c == count]
    if not keys:
        raise ValueError(
            f"count must be one of {sorted(COUNT_TERMS.values())}: {count!r}"
        )
    (key,) = keys
    if not _has(fit, key):
        raise ValueError(f"model {fit.model} has no {key}")
    grid = np.asarray(COUNT_GRID[:-1], dtype=float)
    curve = COUNT_CURVE_TERMS[count]
    curves = _curve_rows(
        fit,
        lambda design: count_effect_rows(design, count, grid),
        grid,
        count,
        seed,
        (curve,),
        key,
    )
    levels = {}
    for record in _records(fit):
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


# --- The readings over the units of one curve table ------------------------------


def _point_column(table: pd.DataFrame) -> str | None:
    """The one point column of a table (:data:`POINT_COLUMNS`); None for a
    table of values.

    Raises
    ------
    ValueError
        If the table has more than one.
    """
    found = [c for c in POINT_COLUMNS if c in table.columns]
    if len(found) > 1:
        raise ValueError(f"a table with more than one point column: {found}")
    return found[0] if found else None


def _curve_contract(curves: pd.DataFrame) -> tuple[str, list[str], list[str]]:
    """A curve table's point column, its label columns and its count columns,
    after it is checked against the contract (:data:`UNIT_KEY_COLUMNS`,
    :data:`CURVE_IDENTITY_COLUMNS`, one of :data:`POINT_COLUMNS`,
    :data:`VALUE_COLUMNS`; :data:`CURVE_LABEL_COLUMNS` and
    :data:`COUNT_COLUMNS` where the table has them).

    Raises
    ------
    ValueError
        If the table lacks a column of the contract, has no point column or
        more than one, or a label has more than one value in a curve.
    """
    require_columns(
        curves,
        [*UNIT_KEY_COLUMNS, *CURVE_IDENTITY_COLUMNS, *VALUE_COLUMNS],
        "a curve table",
    )
    point = _point_column(curves)
    if point is None:
        raise ValueError(f"a curve table has one point column of {POINT_COLUMNS}")
    labels = [c for c in CURVE_LABEL_COLUMNS if c in curves.columns]
    if labels:
        n_values = curves.groupby(list(CURVE_IDENTITY_COLUMNS), dropna=False)[
            labels
        ].nunique(dropna=False)
        if (n_values > 1).to_numpy().any():
            raise ValueError(f"a curve with more than one value of {labels}")
    counted = [c for c in COUNT_COLUMNS if c in curves.columns]
    return point, labels, counted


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
    point, at every point alike; the others are counted, in all and for each
    reason (the reason of the unit's first point without a value, its
    ``why_no_value``). No unit is left out for few data. With fewer than two
    animals the bands are NaN. Curves of other kinds, models or settings
    (``settings``, :func:`settings_id`) are read apart.

    The table must hold the curve tables' columns (:data:`UNIT_KEY_COLUMNS`,
    :data:`CURVE_IDENTITY_COLUMNS`, one of :data:`POINT_COLUMNS`,
    :data:`VALUE_COLUMNS`); the counts summed are its columns of
    :data:`COUNT_COLUMNS`, and no other column.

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
        ``axis`` or ``past_kind`` where the table has them) and point (the
        table's point column): ``estimate``, ``pointwise_low``, ``pointwise_high``,
        ``low``, ``high`` (the simultaneous band), ``critical``, ``sd`` (the
        SD both bands scale: at a day or a session the bootstrap draws' SD at
        the point; at the animal, where no draws are made, the animals' SD
        over ``sqrt(A)`` divided by ``sqrt(A / (A - 1))``, as
        ``units.unit_summary`` gives it), ``n_animals``, ``n_days``, ``n_units``,
        ``n_units_without_value`` and the same units for each reason
        (:data:`NO_VALUE_COUNT_COLUMNS`), ``n_animals_same_sign``,
        ``fit_by``, ``n_draws``, ``seed``, and each count column of the
        table summed over its units (all of them, with a value or not).

    Raises
    ------
    ValueError
        If the table lacks a column of the contract, is of more than one unit
        of the fit, has no point column or more than one, has more than one
        row of a unit at a point of one curve, a unit lacks a point of its
        curve, or a unit without a value has no reason.
    """
    point, labels, counted = _curve_contract(curves)
    fit_by = _fit_by(curves)
    identity = [*CURVE_IDENTITY_COLUMNS, *labels]
    curves = curves.assign(_reason=_reasons(curves))
    out = []
    for name, group in curves.groupby(identity, sort=False, dropna=False):
        named = dict(zip(identity, name, strict=True))
        if group.duplicated([*UNIT_KEY_COLUMNS, point]).any():
            raise ValueError(
                f"more than one row of a unit at a point of one curve {named}: two "
                "tables of the same kind, model and settings concatenated"
            )
        wide = group.pivot(
            index=list(UNIT_KEY_COLUMNS), columns=point, values="estimate"
        )
        if (group.groupby(list(UNIT_KEY_COLUMNS)).size() != wide.shape[1]).any():
            raise ValueError(f"a unit lacks a point of the curve {named}")
        points = wide.columns.to_numpy()
        values = wide.to_numpy(dtype=float)
        with_value = np.isfinite(values).all(axis=1)
        values[~with_value] = np.nan
        keys = wide.index.to_frame(index=False)
        without = group[group["_reason"] != ""].sort_values(point)
        first = without.groupby(list(UNIT_KEY_COLUMNS))["_reason"].first()
        reasons = first.reindex(wide.index[~with_value]).tolist()
        summaries = [
            _summary(keys.assign(estimate=values[:, j]), fit_by, n_draws, seed, reasons)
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
                    **{c: summary[c] for c in NO_VALUE_COUNT_COLUMNS.values()},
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
        A curve table (as :func:`curve_over_animals` takes it; a table with
        a column of :data:`POINT_COLUMNS`) or :func:`unit_estimands` (with
        :data:`UNIT_KEY_COLUMNS`, :data:`VALUE_IDENTITY_COLUMNS` and
        :data:`VALUE_COLUMNS`), of day fits.

    Returns
    -------
    pd.DataFrame
        One row per curve or coefficient (a curve table's
        :data:`CURVE_IDENTITY_COLUMNS` and the :data:`CURVE_LABEL_COLUMNS` it
        has; a value table's :data:`VALUE_IDENTITY_COLUMNS`), point (a curve
        table's point column) and animal: ``n_days`` (the days with a finite
        estimate), ``n_days_without_value`` and the same days for each reason
        (:data:`NO_VALUE_COUNT_COLUMNS`, from each day's ``why_no_value``),
        ``day_mean``, ``day_sd`` (ddof 1; NaN with fewer than two days),
        ``day_min`` and ``day_max``.

    Raises
    ------
    ValueError
        If the table lacks a column of its contract, is not of day fits, or
        a day without a value has no reason.
    """
    if _point_column(table) is None:
        require_columns(
            table,
            [*UNIT_KEY_COLUMNS, *VALUE_IDENTITY_COLUMNS, *VALUE_COLUMNS],
            "a value table",
        )
        by = list(VALUE_IDENTITY_COLUMNS)
    else:
        point, labels, _ = _curve_contract(table)
        by = [*CURVE_IDENTITY_COLUMNS, *labels, point]
    fit_by = _fit_by(table)
    if fit_by != "day":
        raise ValueError(f"the spread over days reads day fits, not {fit_by!r} fits")
    grouped = table.assign(_reason=_reasons(table)).groupby(
        [*by, "animal"], sort=False, dropna=False
    )
    out = grouped["estimate"].agg(
        n_days="count", day_mean="mean", day_sd="std", day_min="min", day_max="max"
    )
    out["n_days_without_value"] = grouped["_reason"].agg(lambda r: int((r != "").sum()))
    for reason, column in NO_VALUE_COUNT_COLUMNS.items():
        out[column] = grouped["_reason"].agg(lambda r, x=reason: int((r == x).sum()))
    columns = [
        "n_days",
        "n_days_without_value",
        *NO_VALUE_COUNT_COLUMNS.values(),
        "day_mean",
        "day_sd",
    ]
    return out[[*columns, "day_min", "day_max"]].reset_index()
