"""The readings both behavior model series share: each unit's curve with its
bands, and every reading over the units.

A fit of the rate series (``rate.fit.VisitRateFit``) or of the content
series (``content.fit.ContentSeriesFit``) gives one record per unit
of the fit. Its tables are read here by one written contract
(:data:`UNIT_KEY_COLUMNS`, :data:`CURVE_IDENTITY_COLUMNS` or
:data:`VALUE_IDENTITY_COLUMNS`, :data:`POINT_COLUMNS`, :data:`VALUE_COLUMNS`,
and the counts :data:`COUNT_COLUMNS`): each unit's curve with its pointwise
and simultaneous band (:func:`unit_curve_rows`), each value over the units
for each kind and their difference (:func:`summarize_estimands`), each curve
over the animals (:func:`curve_over_animals`) and the spread over days
(:func:`spread_over_days`). The families' own readings
(``rate.summaries``, ``content.summaries``) make
the unit tables; neither family imports the other.

A value that cannot exist is NaN and has its reason in ``why_no_value``
(``series_form.NO_VALUE_REASONS``); each summary over units counts the units
without a value, in all and for each reason (:data:`NO_VALUE_COUNT_COLUMNS`).

The bands of one unit are conditional on the penalties REML chose (no
correction for the choice is implemented). The band over the animals
resamples the units' point estimates; it does not carry each unit's own
uncertainty.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Literal, NamedTuple, Protocol

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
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
from continuum_swr_replay.analysis.regression.design import (
    Design,
)
from continuum_swr_replay.analysis.regression.record import FitRecord
from continuum_swr_replay.analysis.regression.units import (
    summarize_units,
    without_value_column,
)
from continuum_swr_replay.analysis.shared_statistics import draws_sd_scale
from continuum_swr_replay.columns import require_columns
from continuum_swr_replay.runs.io import json_ready
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS, FitBy

from .declared_tests import DIFFERENCE, KINDS
from .series_form import (
    NO_VALUE_REASONS,
    NO_VISIT_SD,
    PAST_STATES,
    STATES,
    VALUE_GRID,
    VALUE_NOT_FINITE,
    VALUE_REFERENCE,
    TermDefinition,
    VisitRateSettings,
    coefficient_left_out,
    curve_terms,
    drawn_clock_end_s,
    fit_not_kept,
    in_drawn_range,
    no_value,
    no_value_reason,
    term_left_out,
    unit_columns,
)
from .visit_covariates import (
    SINCE_PATCH_SWITCH,
    SINCE_RULE_CHANGE,
    UNTIL_PATCH_SWITCH,
)

__all__ = [
    "count_effect_table",
    "count_shape_table",
    "COUNT_COLUMNS",
    "CURVE_IDENTITY_COLUMNS",
    "CURVE_LABEL_COLUMNS",
    "DRAWN_END",
    "REACH_COLUMNS",
    "NO_EVENT_OF_THE_KIND",
    "NO_ROW_OF_A_KIND",
    "NO_VALUE_COUNT_COLUMNS",
    "REWARD_AT_EVENT_TIMES",
    "POINT_COLUMNS",
    "UNIT_KEY_COLUMNS",
    "VALUE_COLUMNS",
    "VALUE_IDENTITY_COLUMNS",
    "FitOfASeries",
    "CurveBand",
    "as_ratio",
    "band_over",
    "ratio_from_log",
    "curve_contrast_units",
    "drawn_range",
    "curve_name",
    "curve_at",
    "curve_peak",
    "curve_trough",
    "nearest_points",
    "curve_over_animals",
    "curve_rows",
    "event_averaged_value",
    "estimand_row",
    "event_time_estimands",
    "fit_records",
    "lag_curve_rows",
    "level_plus_curve_rows",
    "point_column",
    "points_band_excludes",
    "probe_frame",
    "reasons",
    "settings_id",
    "spread_over_days",
    "summarize_curve_contrasts",
    "summarize_estimands",
    "summaries",
    "unit_curve_rows",
    "with_days_reaching",
    "units_table",
    "value_curve_rows",
]


class FitOfASeries(Protocol):
    """A fit of either series: ``rate.fit.VisitRateFit`` or
    ``content.fit.ContentSeriesFit``."""

    kind: str
    settings: VisitRateSettings
    records: list[FitRecord]

    @property
    def model(self) -> str: ...

    def design_of(self, record: FitRecord) -> Any: ...


#: The key columns of every unit table: the record's key (``""`` where the
#: unit has no such part, ``FitRecord``) and the unit of the fit.
UNIT_KEY_COLUMNS: tuple[str, ...] = (*SESSION_COLUMNS, "fit_by")

# --- The column contract of the unit tables ---------------------------------

#: The columns that name one curve of a curve table (every curve table has
#: them): the kind, the model, the fit's settings (:func:`settings_id`) and
#: the curve's design term.
CURVE_IDENTITY_COLUMNS: tuple[str, ...] = ("kind", "model", "settings", "term")

#: The column of a curve on a visit clock that holds the end (s) of the
#: clock's drawn range (``series_form.drawn_clock_end_s``), inside which the
#: curve is read and banded (``series_form.in_drawn_range``); a table of
#: curves on another axis has no such column.
DRAWN_END = "drawn_end_s"

#: The columns that describe a curve where a table has them (the clock
#: column or the visit index of the axis; the past event's kind of a history
#: curve; the end of a clock curve's drawn range; the content series' place,
#: the rows a curve acts on). Each is a function of the curve's term: one
#: value per curve.
CURVE_LABEL_COLUMNS: tuple[str, ...] = ("axis", "past_kind", DRAWN_END, "place")

#: The point column of each curve table: a curve table has exactly one.
POINT_COLUMNS: tuple[str, ...] = (
    "point",
    "time_since_arrival_s",
    "lag",
    "lag_s",
    SINCE_RULE_CHANGE,
    SINCE_PATCH_SWITCH,
    UNTIL_PATCH_SWITCH,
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
#: given an event's; the content series' events and rows on the reward
#: effect curve's axis), each joined to a point once per state.
_AXIS_MEASURES = (
    "visits",
    "bins",
    "at_risk_s",
    "swr_events",
    "no_swr_events",
    "events",
    "rows",
)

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

#: The measures of the counts along a content series curve's axis
#: (``content.design.axis_counts``): the events and the rows in each cell.
_CONTENT_MEASURES = ("events", "rows")

#: Every count column a curve table can have, each named in full: a measure
#: of the axis in each state (``<measure>_<state>``: ``series_form.STATES``,
#: and the past outcomes ``series_form.PAST_STATES`` of the lag axis), and the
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
            *_CONTENT_MEASURES,
        ]
    )
)

#: A unit of the difference between the kinds that has no row of one kind.
NO_ROW_OF_A_KIND = "no row of a kind"

#: The count of units without a value for each reason, in each summary over
#: units (:func:`summarize_estimands`, :func:`curve_over_animals`,
#: :func:`spread_over_days`): reason (``series_form.NO_VALUE_REASONS`` and
#: :data:`NO_ROW_OF_A_KIND`) -> its column, ``n_without_value_<reason>``.
NO_VALUE_COUNT_COLUMNS: dict[str, str] = {
    reason: without_value_column(reason)
    for reason in (*NO_VALUE_REASONS, NO_ROW_OF_A_KIND)
}


#: The estimand id of the reward effect at the times events start (D51 of
#: the rate plan; C7 of the content plan), in both series: the reward level
#: plus the reward-by-time curve, averaged over the times since arrival at
#: which the unit's events of the fitted kind start (every event, rewarded or
#: not, each once), with the events' times held fixed
#: (:func:`event_averaged_value`).
REWARD_AT_EVENT_TIMES = "rew_at_event_times"

#: The detail of a unit with no event to average over.
NO_EVENT_OF_THE_KIND = "the unit has no event of the kind"


def count_effect_table(count: str) -> str:
    """The name of the curve table by the count column ``count`` (such as
    ``trials_since_block_change``): ``count_effect_curves_<count>``, as both
    series' runs write it (``rate.family.CURVE_TABLES``,
    ``content.readings.CURVE_TABLES``, the rate simulation's truth) and the
    figures, the summaries and the validation read it."""
    return f"count_effect_curves_{count}"


def count_shape_table(count: str) -> str:
    """The name of the rate series' table of the curve by the count column
    ``count`` alone, without its level: ``count_shape_curves_<count>``
    (``rate.summaries.count_shape_curves``)."""
    return f"count_shape_curves_{count}"


def event_averaged_value(
    record: FitRecord,
    design: Design,
    level: np.ndarray,
    curve: np.ndarray,
    weights: np.ndarray,
) -> tuple[float, float, str]:
    """A level plus a curve averaged over a unit's events, with its
    delta-method variance, the events' times held fixed.

    The contrast over the design's coefficients is ``c = level + sum_e w_e
    curve_e / sum_e w_e`` (``curve_e`` the row of the curve's basis at event
    ``e``'s time), mapped onto the record's coefficients by name
    (``Design.contrast_on``); the value is ``c' beta`` and its variance
    ``c' V c`` from the fit's covariance. Nothing is scaled and the value's
    finiteness is not judged here (the caller's reading does).

    Parameters
    ----------
    record : FitRecord
        A kept fit of one unit.
    design : Design
        The unit's design.
    level : np.ndarray, shape (n_coef,)
        The level's contrast over the design's coefficients.
    curve : np.ndarray, shape (n_events, n_coef)
        The curve's rows at each event's time (zero outside its columns).
    weights : np.ndarray, shape (n_events,)
        Each row's events (1 for a row that is one event).

    Returns
    -------
    estimate, variance : float
        NaN when there is no event, or a coefficient the contrast reads is
        left out.
    why : str
        Empty, or why there is no value: ``VALUE_NOT_FINITE`` with
        :data:`NO_EVENT_OF_THE_KIND`, or the coefficients left out
        (``series_form.coefficient_left_out``).
    """
    weights = np.asarray(weights, dtype=float)
    if weights.sum() == 0:
        return np.nan, np.nan, no_value(VALUE_NOT_FINITE, NO_EVENT_OF_THE_KIND)
    contrast = level + weights @ curve / weights.sum()
    on_fit = design.contrast_on(contrast, record.coef_names)
    beta = np.asarray(record.coef, dtype=float)
    lost = np.flatnonzero((on_fit != 0.0) & ~np.isfinite(beta))
    if lost.size:
        return (
            np.nan,
            np.nan,
            coefficient_left_out(record, [record.coef_names[j] for j in lost]),
        )
    value = evaluate_contrast(on_fit, beta, np.asarray(record.vcov, dtype=float))
    return float(value.estimate), float(value.variance), ""


def fit_records(fit: FitOfASeries) -> list[FitRecord]:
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


def event_time_estimands(
    fit: FitOfASeries,
    scale: str,
    *,
    level: str,
    key: str,
    term: str,
    events: Callable[[FitRecord], tuple[np.ndarray, np.ndarray]],
    probe: Callable[[Design, int], pd.DataFrame],
    factor: Callable[[Design, FitRecord], float],
    extra: Mapping[str, Any] | None = None,
    level_weight: Callable[[Design], float] | None = None,
) -> pd.DataFrame:
    """A family's reading of :data:`REWARD_AT_EVENT_TIMES` in each unit: the
    level plus the reward-effect curve averaged over the unit's events
    (:func:`event_averaged_value`), on ``scale``.

    Parameters
    ----------
    fit : FitOfASeries
    scale : str
        The scale's name (recorded; ``"per_visit_sd"`` is the scale whose
        missing SD has its own reason, ``NO_VISIT_SD``).
    level : str
        The coefficient of the reward level (its contrast is read).
    key : str
        The reward-effect curve's term key (for a unit whose design leaves
        it out).
    term : str
        The reward-effect curve's design name.
    events : callable
        ``record -> (x, n)``: the unit's events on the curve's own axis and
        each one's weight (its events; 1 for a row that is one event).
    probe : callable
        The family's probe rows (:func:`curve_rows`).
    factor : callable
        ``(design, record) -> float``: the factor that takes the value to
        ``scale``.
    extra : mapping, optional
        Columns added to every row, last.
    level_weight : callable, optional
        ``design -> float``: the weight of the level's coefficient in the
        contrast (1 without; the reciprocal of the column's SD for a level
        read per raw unit of a standardized column).

    Returns
    -------
    pd.DataFrame
        One row per unit, the columns of a family's ``unit_estimands``.
    """
    rows = []
    for record in fit_records(fit):
        design = fit.design_of(record)
        estimate = variance = np.nan
        if design is None or not record.kept:
            why = fit_not_kept(record)
        elif term not in design.by_name:
            why = term_left_out(record, key, term)
        else:
            x, n = events(record)
            estimate, variance, why = event_averaged_value(
                record,
                design,
                (1.0 if level_weight is None else level_weight(design))
                * coefficient_contrast(design.coef_names, (level,)),
                curve_rows(design, term, probe)(x),
                n,
            )
            if not why:
                f = factor(design, record)
                estimate = estimate * f
                variance = variance * f**2
                if scale == "per_visit_sd" and not np.isfinite(f):
                    why = no_value(NO_VISIT_SD, level)
                elif not np.isfinite(estimate):
                    why = no_value(VALUE_NOT_FINITE)
        rows.append(
            estimand_row(
                fit,
                record,
                REWARD_AT_EVENT_TIMES,
                scale,
                estimate,
                variance,
                why,
                **dict(extra or {}),
            )
        )
    return pd.DataFrame(rows)


def estimand_row(
    fit: FitOfASeries,
    record: FitRecord,
    estimand: str,
    scale: str,
    estimate: float,
    variance: float,
    why: str,
    **extra: Any,
) -> dict[str, Any]:
    """One unit's row of a family's ``unit_estimands``: the unit's key
    (``series_form.unit_columns``), ``kind``, ``model``, ``settings``,
    ``estimand_id``, ``scale``, ``estimate``, ``variance``, ``se`` (its
    square root) and ``why_no_value``, then the columns ``extra``, in that
    order."""
    return {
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
        **extra,
    }


# --- The curves on a design's own terms ------------------------------------------


def curve_name(terms: Mapping[str, TermDefinition], key: str) -> str:
    """The design name of the one curve the term ``key`` of a family's table
    of terms builds (``terms.term_name``), at the default settings."""
    (name,) = curve_terms(terms[key].build(VisitRateSettings()))
    return name


def probe_frame(design: Design, n: int) -> pd.DataFrame:
    """``n`` rows at which every column the design reads is 0: the start of
    a family's probe rows (each family sets its own columns on it)."""
    return pd.DataFrame(0.0, index=np.arange(n), columns=list(design.columns))


def term_rows(design: Design, term: str, frame: pd.DataFrame) -> np.ndarray:
    """The rows of the coefficient vector that give the term ``term`` at the
    probe rows ``frame``, shape ``(n, n_coef)``, zero outside its columns."""
    columns = design.by_name[term].columns
    out = np.zeros((len(frame), len(design.coef_names)))
    out[:, columns] = design.build(frame).X[:, columns]
    return out


def curve_rows(
    design: Design, term: str, probe: Callable[[Design, int], pd.DataFrame]
) -> Callable[[np.ndarray], np.ndarray]:
    """The map from a smooth's variable, on its own axis (the log axis for a
    clock), to the rows of the coefficient vector that give the curve there,
    its ``by`` set to the level it is fitted for.

    Parameters
    ----------
    design : Design
    term : str
        A smooth term of the design.
    probe : callable
        ``(design, n) -> n probe rows``: the family's rows at which every
        other term is at its reference (:func:`probe_frame` and the family's
        own columns).

    Returns
    -------
    callable
        ``x`` of shape ``(n_points,)`` -> shape ``(n_points, n_coef)``, zero
        outside the term's columns.
    """
    designed = design.by_name[term]
    if designed.kind != "smooth":
        raise ValueError(f"{term!r} is not a smooth term of the design")

    def rows(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        frame = probe(design, x.size)
        frame[designed.covariate] = x
        if designed.level is not None:
            frame[designed.level[0]] = designed.level[1]
        return term_rows(design, term, frame)

    return rows


def level_plus_curve_rows(
    design: Design,
    level: str,
    term: str,
    probe: Callable[[Design, int], pd.DataFrame],
    x: np.ndarray,
    *,
    level_weight: float = 1.0,
) -> np.ndarray:
    """The rows of the coefficient vector that give a level plus a curve at
    each point of ``x`` (the curve's own axis): the coefficient ``level``
    (``Design.contrast_on`` reads its copies) times ``level_weight`` (1; the
    reciprocal of the column's SD for a level read per raw unit of a
    standardized column) plus :func:`curve_rows` of ``term`` there, shape
    ``(n_points, n_coef)``."""
    level_row = level_weight * coefficient_contrast(design.coef_names, (level,))
    return level_row[None, :] + curve_rows(design, term, probe)(x)


def value_curve_rows(
    design: Design, term: str, probe: Callable[[Design, int], pd.DataFrame]
) -> np.ndarray:
    """The rows of the coefficient vector that give the value curve (a
    smooth of a belief mean, ``series_form.value_smooth``) at each point of
    ``series_form.VALUE_GRID``, against the curve at
    ``series_form.VALUE_REFERENCE``: the log ratio at a value against value
    0.5 (the other terms equal), shape ``(n_points, n_coef)``. A straight
    line of slope ``b`` per unit of value reads ``b (v - 0.5)``."""
    at = curve_rows(design, term, probe)
    return at(np.asarray(VALUE_GRID, dtype=float)) - at(np.array([VALUE_REFERENCE]))


def lag_curve_rows(
    design: Design,
    term: str,
    columns: Sequence[str],
    probe: Callable[[Design, int], pd.DataFrame],
) -> np.ndarray:
    """The rows of the coefficient vector that give a lag functional's curve
    ``f(log k)`` at each lag ``k`` of its lag ``columns`` (lag 1 first): the
    probe sets the column of lag ``k`` to 1 and the others to 0, shape
    ``(n_lags, n_coef)``."""
    frame = probe(design, len(columns))
    frame[list(columns)] = np.eye(len(columns))
    return term_rows(design, term, frame)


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
    and their records included); settings that differ in any field differ.
    It is a function of the settings as stored alone: the analysis exclusions
    always enter as their resolved set (``VisitRateSettings.resolved``, as a
    stored fit holds it): None and the default set it resolves to are one id,
    two different sets never share one, and a stored fit's id does not move
    when the code's default set does.
    """
    text = repr(_canonical(settings.resolved()))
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


def reasons(table: pd.DataFrame) -> np.ndarray:
    """Each row's reason for no value (``series_form.no_value_reason`` of its
    ``why_no_value``; ``""`` for a row with a value).

    Returns
    -------
    np.ndarray of str, shape (n_rows,)

    Raises
    ------
    ValueError
        If a row without a finite estimate has no reason, a row with one has
        a reason, or a reason is not one of ``series_form.NO_VALUE_REASONS``.
    """
    finite = np.isfinite(table["estimate"].to_numpy(dtype=float))
    why = table["why_no_value"].fillna("").astype(str)
    # each distinct entry read once
    out = why.map({w: no_value_reason(w) for w in why.unique()}).to_numpy(dtype=object)
    if (~finite & (out == "")).any():
        raise ValueError(
            f"{int((~finite & (out == '')).sum())} row(s) without a value have "
            "no reason in why_no_value: no unit is left out without its reason"
        )
    if (finite & (out != "")).any():
        raise ValueError("a row with a value has a reason for no value")
    return out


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
    unit_values = unit_values.assign(_reason=reasons(unit_values))
    out = []
    grouped = unit_values.groupby(["estimand_id", "scale"], sort=False)
    for (estimand_id, scale), values in grouped:
        named = {"estimand_id": estimand_id, "scale": scale}
        for kind in KINDS:
            of_kind = values[values["kind"] == kind]
            without = of_kind["_reason"][of_kind["_reason"] != ""]
            summary = _summary(of_kind, fit_by, n_draws, seed, list(without))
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


def drawn_range(clock: str | None, grid: np.ndarray) -> tuple[float | None, np.ndarray]:
    """The points of a curve's grid that its simultaneous band is over.

    Parameters
    ----------
    clock : str or None
        The visit clock ``grid`` is on (``series_form.drawn_clock_end_s``);
        None for another axis.
    grid : ndarray, shape (n_points,)

    Returns
    -------
    end : float or None
        The end (s) of the clock's drawn range; None without a clock.
    inside : ndarray of bool, shape (n_points,)
        Whether each point lies in that range (``series_form.in_drawn_range``);
        all True without a clock.

    Raises
    ------
    ValueError
        If no point of ``grid`` lies in the clock's drawn range.
    """
    end = None if clock is None else drawn_clock_end_s(clock)
    inside = (
        np.ones(np.size(grid), dtype=bool) if end is None else in_drawn_range(grid, end)
    )
    if not inside.any():
        raise ValueError(f"no point of the grid lies in the drawn range of {clock}")
    return end, inside


class CurveBand(NamedTuple):
    """A curve on a grid with its simultaneous band over some of the points
    (:func:`band_over`); each but ``critical`` of shape ``(n_points,)``."""

    estimate: np.ndarray
    se: np.ndarray
    low: np.ndarray
    high: np.ndarray
    critical: float


def band_over(
    C: np.ndarray,
    beta: np.ndarray,
    vcov: np.ndarray,
    inside: np.ndarray,
    seed: int,
) -> CurveBand:
    """The curve ``C @ beta`` with a band simultaneous over the points
    ``inside`` (:func:`drawn_range`): the critical value is
    ``bands.simultaneous_band``'s over those points, and the band at every
    point is the estimate plus or minus that value times ``se``.

    Parameters
    ----------
    C : ndarray, shape (n_points, n_coef)
    beta : ndarray, shape (n_coef,)
    vcov : ndarray, shape (n_coef, n_coef)
    inside : ndarray of bool, shape (n_points,)
        At least one True.
    seed : int
        The seed of the critical value's draws.
    """
    band = simultaneous_band(C, beta, vcov, seed=seed)
    critical = band.critical
    if not inside.all():
        critical = simultaneous_band(C[inside], beta, vcov, seed=seed).critical
    return CurveBand(
        band.estimate,
        band.se,
        band.estimate - critical * band.se,
        band.estimate + critical * band.se,
        critical,
    )


def unit_curve_rows(
    fit: FitOfASeries,
    C_of: Callable[[Design], np.ndarray],
    grid: np.ndarray,
    name: str,
    seed: int,
    terms: Sequence[str],
    key: str,
    *,
    active_copies: bool = False,
    clock: str | None = None,
) -> pd.DataFrame:
    """One row per unit and grid point of the curve ``C @ beta`` (``C`` from
    the unit's design, ``C_of(design)``) with its simultaneous band (``low``,
    ``high``; ``bands.simultaneous_band``) and its pointwise band
    (``pointwise_low``, ``pointwise_high``: the estimate plus or minus the
    normal quantile of ``BAND_LEVEL`` times ``se``); NaN for a unit without
    a kept fit, whose design lacks a term of ``terms`` (the design terms
    ``C`` reads; of the series' term ``key``), or with a coefficient the
    curve uses left out, and ``why_no_value`` says which
    (``series_form.NO_VALUE_REASONS``; empty where the point has a value).
    Beside each point, the curve's ``term`` (the last of ``terms``) and how
    its penalty was set (``penalty_set``, ``log_penalty``, ``at_boundary``:
    the record's ``log_penalty`` entry).

    ``fit`` is a fit of the rate series or of another series of the same
    form (the content series): any fit with ``records``, ``design_of``,
    ``kind``, ``model`` and ``settings``.

    With ``active_copies``, an entry of ``C`` on a per-day level copied in an
    animal's fit reads the plain mean of its copies the fitter kept
    (``design.Design.contrast_on`` with the record's ``left_out``), as a role
    level's value is read; by default every copy is read (a copy left out
    makes the curve NaN).

    Given ``clock`` (a visit clock's column, ``series_form.ARRIVAL`` or
    ``LEAVING``), ``grid`` is in seconds on that clock and the simultaneous
    band is simultaneous over the points of the clock's drawn range only
    (:func:`drawn_range`, :func:`band_over`); past it the band is not
    simultaneous, and nothing reads or draws it there. The table then has
    :data:`DRAWN_END`, the range's end.

    The bands of a unit are conditional on the penalties REML chose: they
    do not include the uncertainty of the choice of the smoothing parameters
    (no such correction is implemented)."""
    drawn_end, inside = drawn_range(clock, grid)
    rows = []
    for record in fit_records(fit):
        design = fit.design_of(record)
        values = (*(np.full(grid.size, np.nan),) * 4, np.nan)
        if design is None or not record.kept:
            why = fit_not_kept(record)
        elif missing := [t for t in terms if t not in design.by_name]:
            why = term_left_out(record, key, missing[0])
        else:
            beta = np.asarray(record.coef, dtype=float)
            left = record.left_out if active_copies else ()
            C_fit = np.stack(
                [design.contrast_on(c, record.coef_names, left) for c in C_of(design)]
            )
            used = np.any(C_fit != 0.0, axis=0)
            if np.isfinite(beta[used]).all():
                values = band_over(C_fit, beta, np.asarray(record.vcov), inside, seed)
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
                    **({} if drawn_end is None else {DRAWN_END: drawn_end}),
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


# --- The readings over the units of one curve table ------------------------------


def point_column(table: pd.DataFrame) -> str | None:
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
    point = point_column(curves)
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
    inside: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """The simultaneous band over the animals on the same SD as the
    pointwise interval at each point (``unit_summary``'s ``sd``), so that it
    contains the pointwise interval at every point.

    The half width is ``c * sqrt(A / (A - 1)) * sd``, ``c`` the larger of
    ``bands.across_session_band``'s critical value (on the points ``inside``
    where the units differ) and ``t(0.975, A - 1)``, the pointwise
    interval's. ``inside`` is every point but on a visit clock, where it is
    the clock's drawn range (``series_form.in_drawn_range``): the band is
    simultaneous over that range, and past it (where nothing reads or draws
    it) it has the same ``c``. A point where every unit has the same value
    has ``sd`` 0 and a band of zero width; with fewer than two animals the
    band is NaN.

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
    inside : np.ndarray of bool, shape (n_points,)
        The points the critical value is taken over.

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
    if (varying & inside).any():
        day = keys["animal"] if fit_by == "animal" else keys["session_date"]
        found = across_session_band(
            values[:, varying & inside],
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
    (:func:`_simultaneous`); for a curve on a visit clock (a table with
    :data:`DRAWN_END`) the critical value is taken over the points of the
    clock's drawn range only (``series_form.in_drawn_range``). A point where
    every unit has the same value has bands of zero width. A unit enters when its curve has a value at every
    point, at every point alike; the others are counted, in all and for each
    reason (the reason of the unit's first point without a value, its
    ``why_no_value``). No unit is left out for few data. With fewer than two
    animals the bands are NaN. Curves of other kinds, models or settings
    (``settings``, :func:`settings_id`) are read apart. A curve both kinds
    have on the same grid has a third, ``kind`` :data:`DIFFERENCE` (SWR
    minus No SWR, taken unit by unit and summarized as a kind's curve, as
    :func:`summarize_estimands` takes a scalar's difference; a unit one kind
    lacks counted as :data:`NO_ROW_OF_A_KIND`; no count column summed).

    A curve on a visit clock (a table with :data:`DRAWN_END` and count
    columns) also has, at each point, the units of the fit with data there
    (:data:`REACH_COLUMNS`): a unit has data at a point when one of its count
    columns is positive in the point's cell or a later one (it has a row at
    or past the cell's start); ``n_animals_reaching`` counts their animals and
    ``n_days_reaching`` their recording days (NaN at the animal, whose counts
    are summed over its days: :func:`summaries` takes it from the day fits of
    the same curve). For the difference between the kinds a unit has data
    where both kinds have.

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
        ``fit_by``, ``n_draws``, ``seed``, each count column of the table
        summed over its units (all of them, with a value or not), and for a
        clock curve :data:`REACH_COLUMNS`.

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
    curves = curves.assign(_reason=reasons(curves))
    out = []
    wides: dict[tuple, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]] = {}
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
        without = group[group["_reason"] != ""].sort_values(point)
        first = without.groupby(list(UNIT_KEY_COLUMNS))["_reason"].first()
        sums = group.groupby(point)[counted].sum(min_count=1) if counted else None
        end = named.get(DRAWN_END)
        reach = (
            _reach(group, point, counted, wide)
            if counted and end is not None and not pd.isna(end)
            else None
        )
        out += _curve_summary_rows(
            named, point, wide, first, fit_by, n_draws, seed, sums, reach
        )
        wides[tuple(name)] = (wide, first, reach)
    out += _difference_curves(wides, identity, point, fit_by, n_draws, seed)
    return pd.DataFrame(out)


def _curve_summary_rows(
    named: Mapping[str, object],
    point: str,
    wide: pd.DataFrame,
    first_reason: pd.Series,
    fit_by: FitBy,
    n_draws: int,
    seed: int,
    sums: pd.DataFrame | None,
    reach: pd.DataFrame | None = None,
) -> list[dict]:
    """The rows of :func:`curve_over_animals` of one curve: ``wide`` its units'
    estimates (one row per unit, one column per point), ``first_reason`` the
    reason of each unit's first point without a value, ``sums`` the count
    columns summed by point (or None), ``reach`` whether each unit has data
    at or past each point (:func:`_reach`; or None)."""
    points = wide.columns.to_numpy()
    end = named.get(DRAWN_END)
    inside = (
        np.ones(points.size, dtype=bool)
        if end is None or pd.isna(end)
        else in_drawn_range(points, float(end))
    )
    values = wide.to_numpy(dtype=float)
    with_value = np.isfinite(values).all(axis=1)
    values[~with_value] = np.nan
    keys = wide.index.to_frame(index=False)
    missing = first_reason.reindex(wide.index[~with_value]).tolist()
    summaries = [
        _summary(keys.assign(estimate=values[:, j]), fit_by, n_draws, seed, missing)
        for j in range(points.size)
    ]
    estimate = np.array([s["estimate"] for s in summaries], dtype=float)
    sd = np.array([s["sd"] for s in summaries], dtype=float)
    low, high, critical = _simultaneous(
        values[with_value],
        keys[with_value],
        fit_by,
        estimate,
        sd,
        n_draws,
        seed,
        inside,
    )
    out = []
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
                **({} if reach is None else _reach_counts(reach.iloc[:, j], fit_by)),
            }
        )
    return out


#: The units of the fit with data at or past each point of a clock curve
#: (:func:`curve_over_animals`): their animals and their recording days.
REACH_COLUMNS: tuple[str, ...] = ("n_days_reaching", "n_animals_reaching")


def _reach(
    group: pd.DataFrame, point: str, counted: Sequence[str], wide: pd.DataFrame
) -> pd.DataFrame:
    """Whether each unit of ``wide`` (its rows and columns) has data at or
    past each point: one of its count columns ``counted`` positive in the
    point's cell or a later one (NaN counts, a unit not fitted, are none)."""
    has = (
        group.set_index([*UNIT_KEY_COLUMNS, point])[list(counted)]
        .fillna(0.0)
        .gt(0)
        .any(axis=1)
        .unstack(point)
        .reindex(index=wide.index, columns=wide.columns)
        .fillna(False)
        .to_numpy(dtype=bool)
    )
    later = np.logical_or.accumulate(has[:, ::-1], axis=1)[:, ::-1]
    return pd.DataFrame(later, index=wide.index, columns=wide.columns)


def _reach_counts(reaching: pd.Series, fit_by: FitBy) -> dict[str, float]:
    """The animals and the recording days of the units ``reaching`` (one bool
    per unit, indexed by the unit's key); the days NaN at the animal."""
    units = reaching.index.to_frame(index=False)[reaching.to_numpy(dtype=bool)]
    days = units[["animal", "session_date"]].drop_duplicates()
    return {
        "n_days_reaching": float("nan") if fit_by == "animal" else float(len(days)),
        "n_animals_reaching": float(units["animal"].nunique()),
    }


def _difference_curves(
    wides: Mapping[tuple, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]],
    identity: Sequence[str],
    point: str,
    fit_by: FitBy,
    n_draws: int,
    seed: int,
) -> list[dict]:
    """The curve SWR minus No SWR (``kind`` :data:`DIFFERENCE`) of every curve
    both kinds have on the same grid, as :func:`summarize_estimands` takes
    the scalar difference: unit by unit (each unit's SWR curve less its No
    SWR curve, over the units where both have a value at every point), then
    summarized as a kind's curve is (:func:`_curve_summary_rows`). A unit
    that one kind lacks is counted (:data:`NO_ROW_OF_A_KIND`); a unit
    without a value of a kind takes that kind's reason (SWR's first). No
    count column is summed for the difference; a unit has data at a point
    where both kinds have (:func:`_reach`)."""
    at = identity.index("kind")
    out = []
    for name, (swr, swr_reason, swr_reach) in wides.items():
        if name[at] != KINDS[0]:
            continue
        other = (*name[:at], KINDS[1], *name[at + 1 :])
        if other not in wides:
            continue
        no_swr, no_swr_reason, no_swr_reach = wides[other]
        if not np.array_equal(swr.columns.to_numpy(), no_swr.columns.to_numpy()):
            continue
        units = swr.index.union(no_swr.index)
        a, b = swr.reindex(units), no_swr.reindex(units)
        reason = pd.Series("", index=units, dtype=object)
        lacks = ~units.isin(swr.index) | ~units.isin(no_swr.index)
        reason[lacks] = NO_ROW_OF_A_KIND
        for of_kind in (no_swr_reason, swr_reason):
            given = of_kind.reindex(units).fillna("")
            reason = reason.where(lacks | (given == ""), given)
        named = dict(zip(identity, name, strict=True)) | {"kind": DIFFERENCE}
        both = None
        if swr_reach is not None and no_swr_reach is not None:
            both = swr_reach.reindex(units, fill_value=False) & no_swr_reach.reindex(
                units, fill_value=False
            )
        out += _curve_summary_rows(
            named,
            point,
            a - b,
            reason[reason != ""],
            fit_by,
            n_draws,
            seed,
            None,
            both,
        )
    return out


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
    if point_column(table) is None:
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
    grouped = table.assign(_reason=reasons(table)).groupby(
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


def ratio_from_log(log_ratio: ArrayLike) -> np.ndarray:
    """A value stored on the log scale (a log rate ratio or a log odds ratio),
    or an array of them, as the ratio itself: ``exp`` of each."""
    return np.exp(np.asarray(log_ratio, dtype=float))


def as_ratio(summary: Mapping[str, float]) -> dict[str, float]:
    """A summary over the units stored on the log scale (a log rate ratio or
    a log odds ratio: ``estimate``, ``low``, ``high``) as the ratio itself:
    ``exp`` of each (:func:`ratio_from_log`). The bounds stay bounds, since
    ``exp`` is increasing.

    Parameters
    ----------
    summary : mapping
        With ``estimate``, ``low`` and ``high`` (a row of
        :func:`summarize_estimands` or :func:`curve_over_animals`).

    Returns
    -------
    dict
        ``estimate``, ``low`` and ``high``, each ``exp`` of the stored one.
    """
    return {
        k: float(ratio_from_log(float(summary[k]))) for k in ("estimate", "low", "high")
    }


def curve_peak(curve: pd.DataFrame, point: str) -> dict[str, float]:
    """The highest point of a mean curve: the row of ``curve`` with the
    largest ``estimate``, its ``point`` and its band there.

    Parameters
    ----------
    curve : pd.DataFrame
        One line of a curve over the animals (:func:`curve_over_animals`, or
        a summary of observed rates by cell), one row per point, with
        ``point``, ``estimate``, ``low`` and ``high``. The caller selects the
        line and the range read.
    point : str
        The column of the curve's grid.

    Returns
    -------
    dict
        ``point``, ``estimate``, ``low`` and ``high`` at the highest
        ``estimate`` (the first such point on a tie, in grid order).

    Raises
    ------
    ValueError
        If no point has a finite estimate, or a grid point repeats.
    """
    rows = curve[np.isfinite(curve["estimate"].to_numpy(dtype=float))]
    if rows.empty:
        raise ValueError("The curve has no point with a finite estimate.")
    if rows[point].duplicated().any():
        raise ValueError(f"The curve repeats a point of {point!r}: one line only.")
    rows = rows.sort_values(point)
    top = rows.iloc[int(np.argmax(rows["estimate"].to_numpy(dtype=float)))]
    return {
        "point": float(top[point]),
        "estimate": float(top["estimate"]),
        "low": float(top["low"]),
        "high": float(top["high"]),
    }


def curve_trough(curve: pd.DataFrame, point: str) -> dict[str, float]:
    """The lowest point of a mean curve after its highest
    (:func:`curve_peak`): of the rows of ``curve`` past the peak's ``point``,
    the one with the smallest ``estimate``, its ``point`` and its band there.

    Parameters
    ----------
    curve : pd.DataFrame
        One line of a curve over the animals, as :func:`curve_peak` reads.
    point : str
        The column of the curve's grid.

    Returns
    -------
    dict
        ``point``, ``estimate``, ``low`` and ``high`` at the lowest finite
        ``estimate`` after the peak (the first such point on a tie, in grid
        order).

    Raises
    ------
    ValueError
        If no point has a finite estimate, a grid point repeats, or no point
        with a finite estimate follows the peak.
    """
    peak = curve_peak(curve, point)["point"]
    rows = curve[np.isfinite(curve["estimate"].to_numpy(dtype=float))]
    rows = rows[rows[point].to_numpy(dtype=float) > peak].sort_values(point)
    if rows.empty:
        raise ValueError(f"The curve has no point after its peak at {peak:g}.")
    low = rows.iloc[int(np.argmin(rows["estimate"].to_numpy(dtype=float)))]
    return {
        "point": float(low[point]),
        "estimate": float(low["estimate"]),
        "low": float(low["low"]),
        "high": float(low["high"]),
    }


def _one_line(curve: pd.DataFrame, point: str) -> pd.DataFrame:
    """``curve``'s rows in grid order; refuse a repeated grid point."""
    if curve[point].duplicated().any():
        raise ValueError(f"The curve repeats a point of {point!r}: one line only.")
    return curve.sort_values(point)


def curve_at(
    curve: pd.DataFrame,
    point: str,
    at: float,
    band: Literal["pointwise", "simultaneous"] = "pointwise",
) -> dict[str, float]:
    """A mean curve's value at one point of its grid, with a band there.

    Parameters
    ----------
    curve : pd.DataFrame
        One line of a curve over the animals (:func:`curve_over_animals`),
        one row per point, with ``point``, ``estimate``, ``pointwise_low``,
        ``pointwise_high``, ``low``, ``high``, ``n_animals`` and
        ``n_animals_same_sign``. The caller selects the line.
    point : str
        The column of the curve's grid.
    at : float
        The grid point read.
    band : {"pointwise", "simultaneous"}
        The band whose bounds are returned: the pointwise interval at the
        point (``pointwise_low``, ``pointwise_high``) or the simultaneous
        band (``low``, ``high``).

    Returns
    -------
    dict
        ``point``, ``estimate``, ``low`` and ``high`` (the chosen band's
        bounds; on the curve's scale, so :func:`as_ratio` reads a log curve
        as a ratio), ``n_animals`` and ``n_animals_same_sign``.

    Raises
    ------
    ValueError
        If ``at`` is not a point of the grid, a grid point repeats, or
        ``band`` is neither.
    """
    if band not in ("pointwise", "simultaneous"):
        raise ValueError(f"band is 'pointwise' or 'simultaneous', not {band!r}")
    rows = _one_line(curve, point)
    rows = rows[rows[point] == at]
    if rows.empty:
        raise ValueError(f"The curve has no point {point} = {at:g}.")
    row = rows.iloc[0]
    low, high = (
        ("pointwise_low", "pointwise_high") if band == "pointwise" else ("low", "high")
    )
    return {
        "point": float(row[point]),
        "estimate": float(row["estimate"]),
        "low": float(row[low]),
        "high": float(row[high]),
        "n_animals": float(row["n_animals"]),
        "n_animals_same_sign": float(row["n_animals_same_sign"]),
    }


def points_band_excludes(
    curve: pd.DataFrame, point: str, null: float, upto: float
) -> dict[str, int]:
    """How many grid points up to ``upto`` a mean curve's simultaneous band
    excludes ``null`` at.

    Parameters
    ----------
    curve : pd.DataFrame
        One line of a curve over the animals (:func:`curve_over_animals`),
        one row per point, with ``point``, ``low`` and ``high`` (the
        simultaneous band).
    point : str
        The column of the curve's grid.
    null : float
        The value of no effect on the curve's scale (0 for a log ratio).
    upto : float
        The end of the range read (a figure's drawn range): the points
        ``<= upto``.

    Returns
    -------
    dict
        ``n_points``: the grid points read; ``n_excluding``: those at which
        the band lies wholly above or wholly below ``null`` (``low > null``
        or ``high < null``). A point without a finite band excludes nothing.

    Raises
    ------
    ValueError
        If no grid point lies within ``upto``, or a grid point repeats.
    """
    rows = _one_line(curve, point)
    rows = rows[rows[point] <= upto]
    if rows.empty:
        raise ValueError(f"The curve has no point of {point!r} up to {upto:g}.")
    low = rows["low"].to_numpy(dtype=float)
    high = rows["high"].to_numpy(dtype=float)
    return {
        "n_points": len(rows),
        "n_excluding": int(((low > null) | (high < null)).sum()),
    }


def nearest_points(grid: Sequence[float], times: Sequence[float]) -> list[float]:
    """The point of ``grid`` nearest each of ``times`` (the first on a tie).

    Raises
    ------
    ValueError
        If two of ``times`` fall on one point: they would read one value.
    """
    grid = np.sort(np.asarray(grid, dtype=float))
    if grid.size == 0:
        raise ValueError("An empty grid has no nearest point.")
    points = [float(grid[int(np.argmin(np.abs(grid - t)))]) for t in times]
    if len(set(points)) != len(points):
        raise ValueError(
            f"The times {list(times)} fall on the grid points {points}: two read "
            "one point."
        )
    return points


def curve_contrast_units(
    unit_curves: pd.DataFrame,
    term: str,
    point: float,
    against: float,
    estimand_id: str,
) -> pd.DataFrame:
    """Each unit's curve at ``point`` less the same curve at ``against``: one
    value per unit and curve, in the contract of :func:`summarize_estimands`
    (a contrast within a curve, so the curve's centering cancels).

    Parameters
    ----------
    unit_curves : pd.DataFrame
        A per-unit curve table (:func:`unit_curve_rows`) of one model and unit
        of the fit, selected by the caller: :data:`UNIT_KEY_COLUMNS`,
        :data:`CURVE_IDENTITY_COLUMNS`, ``point``, ``estimate`` and
        ``why_no_value``.
    term : str
        The curve's term.
    point, against : float
        Two points of the stored grid.
    estimand_id : str
        The name of the contrast in the result.

    Returns
    -------
    pd.DataFrame
        One row per unit and kind: :data:`UNIT_KEY_COLUMNS`, ``kind``,
        ``model``, ``settings``, ``estimand_id``, ``scale``
        (``"per_raw_unit"``), ``estimate`` (NaN where either point has no
        value) and ``why_no_value`` (the first point's reason, else the
        other's).

    Raises
    ------
    ValueError
        If a unit's curve lacks one of the two points, or has one twice.
    """
    rows = unit_curves[unit_curves["term"] == term]
    keys = [*UNIT_KEY_COLUMNS, "kind", "model", "settings"]
    out = []
    for key, curve in rows.groupby(keys, sort=False):
        picked = []
        for x in (point, against):
            at = curve[np.isclose(curve["point"].to_numpy(dtype=float), x)]
            if len(at) != 1:
                raise ValueError(
                    f"The curve {term!r} of {dict(zip(keys, key, strict=True))} has "
                    f"{len(at)} rows at the point {x:g}, not one."
                )
            picked.append(at.iloc[0])
        first, second = picked
        why = str(first["why_no_value"] or "") or str(second["why_no_value"] or "")
        estimate = float(first["estimate"]) - float(second["estimate"])
        out.append(
            {
                **dict(zip(keys, key, strict=True)),
                "estimand_id": estimand_id,
                "scale": "per_raw_unit",
                "estimate": estimate if np.isfinite(estimate) else np.nan,
                "why_no_value": why,
            }
        )
    return pd.DataFrame(out)


def summarize_curve_contrasts(
    unit_values: pd.DataFrame, *, n_draws: int, seed: int
) -> pd.DataFrame:
    """:func:`curve_contrast_units` over the units, by the rule of every
    value of the series: the two rate kinds and their difference by
    :func:`summarize_estimands`, any other kind (the kind model) alone by the
    same summary over the units (``units.summarize_units``).

    Returns
    -------
    pd.DataFrame
        One row per estimand, scale and tested, as :func:`summarize_estimands`.
    """
    rate = unit_values[unit_values["kind"].isin(KINDS)]
    parts = []
    if not rate.empty:
        parts.append(summarize_estimands(rate, n_draws=n_draws, seed=seed))
    others = unit_values[~unit_values["kind"].isin(KINDS)]
    for (estimand_id, scale, kind), values in others.groupby(
        ["estimand_id", "scale", "kind"], sort=False
    ):
        why = reasons(values)
        summary = _summary(
            values, _fit_by(values), n_draws, seed, [r for r in why if r != ""]
        )
        parts.append(
            pd.DataFrame(
                [
                    {
                        "estimand_id": estimand_id,
                        "scale": scale,
                        "tested": kind,
                        **summary,
                    }
                ]
            )
        )
    return pd.concat(parts, ignore_index=True)


def units_table(fit: object) -> pd.DataFrame:
    """One row per unit of a fit of any family (with ``records``, ``kind``,
    ``model`` and ``settings``): its key, the fit's status and counts, and its
    penalties and edf (JSON)."""
    rows = []
    for record in fit.records:
        rows.append(
            {
                **unit_columns(record),
                "kind": fit.kind,
                "model": fit.model,
                "settings": settings_id(fit.settings),
                "status": record.status,
                "no_fit": record.no_fit,
                "n_rows": record.n_rows,
                "n_units": record.n_units,
                "n_events": float(record.n_events),
                "n_sessions": len(record.sessions),
                "newton_decrement": float(record.newton_decrement),
                "n_iter": record.n_iter,
                "left_out": json.dumps(json_ready(record.left_out)),
                "log_penalty": json.dumps(json_ready(record.log_penalty)),
                "edf": json.dumps(json_ready(record.edf)),
            }
        )
    return pd.DataFrame(rows)


def summaries(
    tables: dict[str, pd.DataFrame],
    curve_tables: Iterable[str],
    more: Callable[[str, str, pd.DataFrame, pd.DataFrame], Mapping] | None = None,
    *,
    n_draws: int,
    seed: int,
) -> tuple[dict, dict]:
    """The readings over units of a run's gathered tables, and the errors by
    name: every table as it is; each curve table (``curve_tables``) over the
    animals at each unit (``<name>__over_animals__<unit>``); the values over
    the animals for each kind and their difference, per model, where a model
    has both event kinds (``values__over_animals__<unit>__<model>``); at the
    day, each curve table's and the values' spread over days; and what
    ``more(name, fit_by, part, table)`` adds (summary name -> a function that
    makes it). A summary that fails is listed in the errors; the others are
    made. ``n_draws`` and ``seed`` are the run's bootstrap draws."""
    curve_tables = set(curve_tables)
    out, errors = {}, {}
    draws = {"n_draws": n_draws, "seed": seed}

    def attempt(name, make):
        try:
            out[name] = make()
        except Exception as error:  # listed; the other summaries are made
            errors[name] = f"{type(error).__name__}: {error}"

    for name, table in tables.items():
        out[name] = table
        if not len(table) or "fit_by" not in table:
            continue
        for fit_by, part in table.groupby("fit_by"):
            if name in curve_tables:
                attempt(
                    f"{name}__over_animals__{fit_by}",
                    lambda p=part: curve_over_animals(p, **draws),
                )
            elif name == "values":
                rate = part[part["kind"].isin(KINDS)]
                for model, values in rate.groupby("model"):
                    if set(values["kind"]) != {"SWR", "No SWR"}:
                        continue  # the summary is of both kinds and their difference
                    attempt(
                        f"values__over_animals__{fit_by}__{model}",
                        lambda v=values: summarize_estimands(v, **draws),
                    )
            for summary, make in (
                more(name, fit_by, part, table) if more else {}
            ).items():
                attempt(summary, make)
            if fit_by == "day" and (name in curve_tables or name == "values"):
                attempt(
                    f"{name}__spread_over_days",
                    lambda p=part: spread_over_days(p),
                )
    for name in curve_tables:
        animal, day = (f"{name}__over_animals__{u}" for u in ("animal", "day"))
        if animal in out and day in out and REACH_COLUMNS[0] in out[animal]:
            attempt(
                animal,
                lambda a=out[animal], d=out[day]: with_days_reaching(a, d),
            )
    return out, errors


def with_days_reaching(animal: pd.DataFrame, day: pd.DataFrame) -> pd.DataFrame:
    """The animal fits' clock curves over the animals (``animal``) with the
    recording days that have data at or past each point (``n_days_reaching``)
    read from the day fits' summary of the same curves (``day``,
    :func:`curve_over_animals`): an animal fit's counts are summed over its
    days, a day fit's are the day's, and both are of the same cohort rows.
    The curves are matched on their kind, model, term, labels and point (the
    settings ids differ by the unit of the fit); a curve the day fits lack
    keeps NaN.

    Raises
    ------
    ValueError
        If the day fits have more than one row at a curve's point (two
        settings of one curve).
    """
    point = point_column(animal)
    keys = [
        *(c for c in (*CURVE_IDENTITY_COLUMNS, *CURVE_LABEL_COLUMNS) if c in animal),
        point,
    ]
    keys.remove("settings")
    if REACH_COLUMNS[0] not in day:
        return animal
    days = day.loc[day[REACH_COLUMNS[0]].notna(), [*keys, REACH_COLUMNS[0]]]
    if days.duplicated(keys).any():
        raise ValueError(
            "the day fits have more than one row at a point of one curve: "
            "two settings of one curve"
        )
    out = animal.drop(columns=REACH_COLUMNS[0]).merge(
        days, on=keys, how="left", validate="many_to_one"
    )
    return out[list(animal.columns)]
