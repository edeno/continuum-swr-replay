"""The content series' values and curves, per unit of the fit and over units.

The readings of the content series (``models``) in the rate series'
table shapes (``rate.summaries``), so that the readings over units
(``series_readings``) read these tables as they are:

- each simple coefficient of a unit (:func:`unit_estimands`): a role level
  against another leaf arm, ``rew:cur``, the value and uncertainty slopes
  (and ``joint:unc-visited``'s uncertainty slope on the visited other leaf
  arms, ``uncert_visited_arm``; ``joint:evidence``'s slope on the log
  evidence count there, ``evidence_visited_arm``),
  the levels after a patch switch and after a rule change; with its
  variance, on one of :data:`SCALES`. And the reward effect at the times the
  unit's events start (:data:`REWARD_AT_EVENT_TIMES`, read with the cohort
  rows; the rate series' reading, ``series_readings.event_averaged_value``). A value is a log odds
  ratio of an arm's share within the event (the grouped softmax). In an
  animal's fit a role level is the mean of its active day copies
  (``models.PER_DAY``), with the copies left out counted;
  :func:`day_levels` reads each day's copy.
- each curve of a unit with its pointwise and simultaneous band, by the rate
  series' one function (``series_readings.unit_curve_rows``):
  :func:`clock_curves` (time since arrival and time until leaving, on the
  current arm's row), :func:`reward_effect_curves` (``rew:cur`` plus the
  reward-effect curve, the reward effect on the current arm over time since
  arrival), :func:`drift_curves`, :func:`lag_curves` (the arm's
  reward history over lags 1 to 10), :func:`familiarity_curves` (whether the
  arm's visit k back exists, other-leaf rows), :func:`recency_curves` (trials since the
  arm's last visit, visited other-leaf rows), :func:`count_effect_curves` (the level
  after the change plus the curve) and :func:`value_curves` (the value as a
  smooth, ``joint:value-smooth``, against value 0.5).
- over the animals for each kind and for SWR less No SWR, and the spread over
  days: ``series_readings.summarize_estimands``,
  ``curve_over_animals`` and ``spread_over_days``.

In the length-adjusted variant every reading is at ``len = 0`` (the event of
the cohort's median log duration): the length terms are plain products with
``len``, zero there, so a reading is the same contrast of the coefficients. These are
conditional readings, at the median-duration event; they are not the
unadjusted model's readings, which average over the events' own lengths.

In an animal's fit a role level is the mean of its active day copies; a copy
left out drops that role's rows on that day from the fit (``models``,
the role levels per day), and ``copies_left_out`` counts them.

Every value that cannot exist is NaN with its reason in ``why_no_value``
(``series_form.NO_VALUE_REASONS``). The counts along each curve's axis
(``design.axis_counts``, held in each record's ``cohort_counts``)
are joined to each curve point: ``events`` and ``rows`` in the point's cell
over the rows where the curve applies (for the reward effect, those of the
current arm's rows in each reward state, ``events_<state>`` and
``rows_<state>``; NaN for a unit not fitted). Nothing is judged on them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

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
from continuum_swr_replay.analysis.regression.sessions import SessionKey

from .. import content_cohort
from .. import series_form as sf
from .. import series_readings as sr
from . import design as content_design
from . import fit as content_fit
from . import models as content_models

__all__ = [
    "ESTIMANDS",
    "LEAVING_CONTRAST",
    "LEAVING_CONTRAST_TIMES_S",
    "REWARD_AT_EVENT_TIMES",
    "SCALES",
    "clock_curves",
    "compare_models",
    "count_effect_curves",
    "CURRENT_ARM_CLOCK_CURVES",
    "current_arm_clock_curves",
    "current_arm_clock_rows",
    "day_levels",
    "drift_curves",
    "familiarity_curves",
    "lag_curves",
    "recency_curves",
    "reward_effect_curves",
    "reward_effect_rows",
    "unit_estimands",
    "value_curves",
]

REWARD_AT_EVENT_TIMES = sr.REWARD_AT_EVENT_TIMES


def _slope_name(column: str) -> str:
    """The coefficient of a slope fitted on the leaf rows."""
    return f"{column}:{content_cohort.LEAF}=1"


#: The leaving contrast (Figure 5c; the lead, 2026-12-03): the current arm's
#: odds against another well arm in the last 0.25 s before leaving over the
#: same odds 2 s before leaving, the two times (s before the poke-out) named
#: here once.
LEAVING_CONTRAST = "leaving_quarter_s_vs_2_s"
LEAVING_CONTRAST_TIMES_S: tuple[float, float] = (0.25, 2.0)

#: Each simple coefficient that is read: its estimand id -> its coefficient's
#: name, the column it is per SD of, and the key of its term.
ESTIMANDS: dict[str, tuple[str, str, str]] = {
    "role_current": ("role[current]", "", content_models.ROLE_KEY),
    "role_previous": ("role[previous]", "", content_models.ROLE_KEY),
    "rew:cur": (
        content_cohort.REW_X_CUR,
        content_cohort.REW_X_CUR,
        content_models.REW_X_CUR_KEY,
    ),
    # read on rew:cur's scales (a 0/1 column: both the coefficient), from the
    # coefficient and the reward-effect curve (:func:`_event_time_estimands`)
    REWARD_AT_EVENT_TIMES: (
        content_cohort.REW_X_CUR,
        content_cohort.REW_X_CUR,
        content_models.REWARD_EFFECT_KEY,
    ),
    # the leaving clock's curve at two times (:func:`_leaving_contrast`): a
    # log odds ratio, the same on both scales
    LEAVING_CONTRAST: ("", "", content_models.LEAVING_KEY),
    "value_arm": (
        _slope_name(content_cohort.VALUE_ARM),
        content_cohort.VALUE_ARM,
        content_models.VALUE_KEY,
    ),
    "uncert_arm": (
        _slope_name(content_cohort.UNCERT_ARM),
        content_cohort.UNCERT_ARM,
        content_models.UNCERTAINTY_KEY,
    ),
    # joint:unc-visited only: the uncertainty slope on the visited other leaf
    # arms, per SD of its deviation within the event over the unit's visited
    # other-leaf rows (or per raw unit)
    "uncert_visited_arm": (
        f"{content_models.UNCERT_VISITED}:{content_cohort.OTH_VISITED}=1",
        content_models.UNCERT_VISITED,
        content_models.UNCERTAINTY_VISITED_KEY,
    ),
    # joint:evidence only: the slope on the log evidence count on the visited
    # other leaf arms, per SD of its deviation within the event over the
    # unit's visited other-leaf rows (or per raw unit)
    "evidence_visited_arm": (
        f"{content_models.EVIDENCE_VISITED}:{content_cohort.OTH_VISITED}=1",
        content_models.EVIDENCE_VISITED,
        content_models.EVIDENCE_VISITED_KEY,
    ),
    "after_patch_switch": (
        content_cohort.PATCH_SWITCH_APPLIES,
        content_cohort.PATCH_SWITCH_APPLIES,
        content_models.PATCH_SWITCH_KEY,
    ),
    "after_rule_change": (
        content_cohort.RULE_CHANGE_APPLIES,
        content_cohort.RULE_CHANGE_APPLIES,
        content_models.RULE_CHANGE_KEY,
    ),
    # joint:prev only: per raw unit, the log share ratio of an arm that held
    # all of the visit's previous event (of the kind; of the other kind)
    # against one that held none; positive, events repeat an arm
    **{
        column: (column, column, content_models.PREV_TERM_KEYS[column])
        for column in content_models.PREV_HAS
    },
}

#: The scales a coefficient is read on: per SD of its column over the unit's
#: rows where it is read (the fitted coefficient; a 0/1 column and a role
#: level are not scaled, so there it is the coefficient), and per raw unit of
#: the column.
SCALES: tuple[str, ...] = ("per_row_sd", "per_raw_unit")


def _has(fit: content_fit.ContentSeriesFit, key: str) -> bool:
    return key in fit.spec.terms


def unit_estimands(
    fit: content_fit.ContentSeriesFit,
    estimand: str,
    *,
    scale: str = SCALES[0],
    cohort: Mapping[SessionKey, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """A simple coefficient in each unit of the fit, with its variance.

    Parameters
    ----------
    fit : ContentSeriesFit
        A fit of one kind of a model with the coefficient.
    estimand : str
        One of :data:`ESTIMANDS`. ``rew:cur`` is the reward level: in C3 the
        one reward effect on the current arm, from C4 on its mean over the
        unit's current-arm rows with ``rew:cur`` 1.
        :data:`REWARD_AT_EVENT_TIMES` is the reward effect averaged over the
        times since arrival at which the unit's events start, in a model with
        the reward-effect curve (:func:`_event_time_estimands`).
    scale : str
        One of :data:`SCALES`.
    cohort : mapping of (animal, session_date, epoch) to pd.DataFrame, optional
        The rows of the kind the fit was made from (the cohort stage's; only
        their covariates are read). Read only for
        :data:`REWARD_AT_EVENT_TIMES`, which needs it.

    Returns
    -------
    pd.DataFrame
        One row per unit, in the columns of
        ``rate.summaries.unit_estimands``: the unit's key, ``fit_by``,
        ``kind``, ``model``, ``settings``, ``estimand_id``, ``scale``,
        ``estimate``, ``variance``, ``se``, ``why_no_value``, and
        ``copies_left_out``: the day copies of a per-day level that the fit
        left out of the mean (0 where the level is not copied).

    Raises
    ------
    ValueError
        For an estimand the model lacks, or a scale not in :data:`SCALES`;
        for :data:`REWARD_AT_EVENT_TIMES` without ``cohort``, or with rows
        that are not the fit's (:func:`_unit_event_times`).
    """
    if estimand not in ESTIMANDS:
        raise ValueError(f"estimand must be one of {sorted(ESTIMANDS)}: {estimand!r}")
    if scale not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}: {scale!r}")
    name, column, key = ESTIMANDS[estimand]
    if not _has(fit, key):
        raise ValueError(f"model {fit.model} has no coefficient of {key}")
    if estimand == REWARD_AT_EVENT_TIMES:
        return _event_time_estimands(fit, scale, cohort)
    if estimand == LEAVING_CONTRAST:
        return _leaving_contrast(fit, scale)
    rows = []
    for record in fit.records:
        design = fit.design_of(record)
        estimate = variance = np.nan
        copies = design.copies_of(name, record.coef_names) if design else []
        left = [n for n in copies if n in record.left_out]
        if design is None or not record.kept:
            why = sf.fit_not_kept(record)
        elif name not in design.coef_names:
            why = sf.term_left_out(record, key, name)
        else:
            contrast = coefficient_contrast(design.coef_names, (name,))
            value = evaluate_contrast(
                design.contrast_on(contrast, record.coef_names, record.left_out),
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
                why = sf.coefficient_left_out(record, copies or [name])
            elif not np.isfinite(estimate):
                why = sf.no_value(sf.VALUE_NOT_FINITE)
            else:
                why = ""
        rows.append(
            sr.estimand_row(
                fit,
                record,
                estimand,
                scale,
                estimate,
                variance,
                why,
                copies_left_out=len(left),
            )
        )
    return pd.DataFrame(rows)


def _leaving_contrast(fit: content_fit.ContentSeriesFit, scale: str) -> pd.DataFrame:
    """:func:`unit_estimands` of :data:`LEAVING_CONTRAST` in each unit: the
    current arm's leaving curve at the first time of
    :data:`LEAVING_CONTRAST_TIMES_S` less the curve at the second (the rows of
    :func:`current_arm_clock_rows`: the level and every other term cancel),
    the log odds ratio of the current arm against another well arm 0.25 s
    before leaving over 2 s before, with its variance from the fit's
    covariance; the same on both scales."""
    rows = []
    times = np.asarray(LEAVING_CONTRAST_TIMES_S, dtype=float)
    term = sr.curve_name(content_models.TERMS, content_models.LEAVING_KEY)
    for record in fit.records:
        design = fit.design_of(record)
        estimate = variance = np.nan
        if design is None or not record.kept:
            why = sf.fit_not_kept(record)
        elif term not in design.by_name:
            why = sf.term_left_out(record, content_models.LEAVING_KEY, term)
        else:
            late, early = current_arm_clock_rows(
                design, content_cohort.LEAVING, times, fit.settings
            )
            value = evaluate_contrast(
                design.contrast_on(late - early, record.coef_names, record.left_out),
                np.asarray(record.coef, dtype=float),
                np.asarray(record.vcov, dtype=float),
            )
            estimate, variance = value.estimate, value.variance
            why = "" if np.isfinite(estimate) else sf.no_value(sf.VALUE_NOT_FINITE)
        rows.append(
            sr.estimand_row(
                fit,
                record,
                LEAVING_CONTRAST,
                scale,
                estimate,
                variance,
                why,
                copies_left_out=0,
            )
        )
    return pd.DataFrame(rows)


def day_levels(fit: content_fit.ContentSeriesFit, estimand: str) -> pd.DataFrame:
    """Each day's copy of a role level in each unit of an animal's fit.

    Parameters
    ----------
    fit : ContentSeriesFit
    estimand : {"role_current", "role_previous"}

    Returns
    -------
    pd.DataFrame
        One row per day copy, in the fit's order: the unit's key with
        ``session_date`` the copy's day, ``fit_by``, ``kind``, ``model``,
        ``settings``, ``estimand_id``, ``estimate``, ``variance``, ``se``,
        ``why_no_value`` (the fitter's reason for a copy left out). A unit
        whose fit has no copies has no row.

    Raises
    ------
    ValueError
        For an estimand that is not a role level.
    """
    if estimand not in ("role_current", "role_previous"):
        raise ValueError(f"estimand must be a role level: {estimand!r}")
    name = ESTIMANDS[estimand][0]
    rows = []
    for record in fit.records:
        design = fit.design_of(record)
        if design is None:
            continue
        coef = np.asarray(record.coef, dtype=float)
        vcov = np.asarray(record.vcov, dtype=float)
        for copy in design.copies_of(name, record.coef_names):
            j = record.coef_names.index(copy)
            estimate, variance = coef[j], vcov[j, j]
            why = ""
            if not np.isfinite(estimate):
                estimate = variance = np.nan
                why = sf.coefficient_left_out(record, [copy])
            rows.append(
                {
                    **sf.unit_columns(record),
                    "session_date": copy.rsplit("/", 1)[1],
                    "kind": fit.kind,
                    "model": fit.model,
                    "settings": sr.settings_id(fit.settings),
                    "estimand_id": estimand,
                    "estimate": estimate,
                    "variance": variance,
                    "se": float(np.sqrt(variance)),
                    "why_no_value": why,
                }
            )
    return pd.DataFrame(rows)


def _with_counts(
    table: pd.DataFrame, fit: content_fit.ContentSeriesFit, axis: str, point: str
) -> pd.DataFrame:
    """``table`` (a curve's rows, the point column ``point``) with the
    counts of each point's cell on ``axis`` in its unit
    (:data:`design.AXIS_COUNTS`: ``events`` and ``rows``, or on
    ``design.REWARD_AXIS`` those of each reward state); NaN for a
    unit with none.

    Raises
    ------
    ValueError
        If a unit's counts are on another grid than the curve's points.
    """
    parts = []
    measures = (
        [f"{m}_{state}" for m in ("events", "rows") for state in sf.STATES]
        if axis == content_design.REWARD_AXIS
        else ["events", "rows"]
    )
    for record in fit.records:
        counted = record.cohort_counts.get(content_design.AXIS_COUNTS, {}).get(axis)
        if counted is None:
            continue
        parts.append(
            pd.DataFrame(
                {
                    **sf.unit_columns(record),
                    point: np.asarray(counted["grid"], dtype=float),
                    **{m: counted[m] for m in measures},
                }
            )
        )
    keys = ["animal", "session_date", "epoch", "fit_by", point]
    if not parts:
        return table.assign(**dict.fromkeys(measures, np.nan))
    counts = pd.concat(parts, ignore_index=True)
    joined = table.merge(
        counts.astype({point: table[point].dtype}),
        on=keys,
        how="left",
        validate="many_to_one",
    )
    have = table[["animal", "session_date", "epoch", "fit_by"]].apply(tuple, axis=1)
    counted_units = set(counts[keys[:-1]].apply(tuple, axis=1))
    if joined.loc[have.isin(counted_units).to_numpy(), measures[0]].isna().any():
        raise ValueError(f"the counts on {axis} do not join the curve's points")
    return joined


def _probe(design: Design, n: int) -> pd.DataFrame:
    """The content family's probe rows (``series_readings.curve_rows``):
    every column the design reads 0, the arm 0 and the role the reference
    (another leaf arm)."""
    frame = sr.probe_frame(design, n)
    if content_cohort.ROLE in frame:
        frame[content_cohort.ROLE] = content_cohort.REFERENCE_ROLE
    return frame


def _curve_table(
    fit: content_fit.ContentSeriesFit,
    key: str,
    rows: Callable[[Design], np.ndarray] | np.ndarray,
    grid: np.ndarray,
    point: str,
    counts: str,
    seed: int,
    axis: str | None = None,
    clock: str | None = None,
) -> pd.DataFrame:
    """The one curve of the term ``key`` in each unit, with the counts of
    each point's cell (:func:`_with_counts`).

    Parameters
    ----------
    fit : ContentSeriesFit
    key : str
        The term's key; a model without it is refused.
    rows : callable or np.ndarray
        The rows of the coefficient vector at the points, from a unit's
        design; or the points on the curve's own axis, shape (n_points,),
        read by ``series_readings.curve_rows``.
    grid : np.ndarray, shape (n_points,)
        The points, as the table names them (the column ``point``).
    point : str
        The point column.
    counts : str
        The axis of :func:`.design.axis_counts` that counts the cells.
    seed : int
    axis : str, optional
        Given, the table's column ``axis``.
    clock : str, optional
        Given, the visit clock the curve is on: its band is simultaneous over
        the clock's drawn range (``series_readings.unit_curve_rows``).
    """
    if not _has(fit, key):
        raise ValueError(f"model {fit.model} has no {key}")
    term = sr.curve_name(content_models.TERMS, key)
    read = rows
    if not callable(rows):
        at = np.asarray(rows, dtype=float)

        def read(design: Design) -> np.ndarray:
            return sr.curve_rows(design, term, _probe)(at)

    table = sr.unit_curve_rows(fit, read, grid, point, seed, (term,), key, clock=clock)
    table = _with_counts(table, fit, counts, point)
    return table if axis is None else table.assign(axis=axis)


def clock_curves(fit: content_fit.ContentSeriesFit, *, seed: int) -> pd.DataFrame:
    """The clock curves on the current arm's row in each unit: the log odds
    ratio of the current arm's share at a time against its mean over the
    unit's current rows (each curve sums to zero there; the role level is the
    mean), on the rate series' clock grid (s).

    Returns
    -------
    pd.DataFrame
        As ``rate.summaries.clock_curves``, with the content
        series' counts of each point's cell in place of the rate series'
        (``events`` and ``rows``, :func:`_with_counts`; NaN for a unit with
        none): ``axis`` the clock column, ``point`` in s.
    """
    tables = []
    for key, clock in content_models.CLOCK_CURVES:
        if not _has(fit, key):
            continue
        grid = sf.clock_grid(clock, fit.settings)
        tables.append(
            _curve_table(
                fit,
                key,
                fit.settings.axis(grid),
                grid,
                "point",
                clock,
                seed,
                clock,
                clock=clock,
            )
        )
    if not tables:
        raise ValueError(f"model {fit.model} has no clock curve")
    return pd.concat(tables, ignore_index=True)


#: The name of the current arm's level plus a clock curve
#: (:func:`current_arm_clock_curves`), the table and the curve.
CURRENT_ARM_CLOCK_CURVES = "current_arm_clock_curves"


def current_arm_clock_rows(
    design: Design, clock: str, grid_s: np.ndarray, settings: sf.VisitRateSettings
) -> np.ndarray:
    """The rows of the coefficient vector that give the current arm's level
    plus its curve over ``clock`` at each time of ``grid_s`` (s): the current
    role's level (``role[current]``, an animal's day copies read through
    ``Design.contrast_on``) plus the clock's curve on the current arm's row
    there, shape ``(n_points, n_coef)``."""
    key = {c: k for k, c in content_models.CLOCK_CURVES}[clock]
    return sr.level_plus_curve_rows(
        design,
        ESTIMANDS["role_current"][0],
        sr.curve_name(content_models.TERMS, key),
        _probe,
        settings.axis(np.asarray(grid_s, dtype=float)),
    )


def current_arm_clock_curves(
    fit: content_fit.ContentSeriesFit, *, seed: int
) -> pd.DataFrame:
    """The current arm against another well arm over the visit, in each
    unit: the current role's level plus the current arm's curve over each
    clock the model has (the time since arrival, the time until leaving), on
    the log odds scale of the share, on the rate series' clock grid (s).

    The reading at a time ``t`` of a clock is ``role_current + f(t)``: the
    log odds ratio of the current arm's share against another leaf arm's
    (the reference role) at ``t``, with every other term of the current
    arm's row at the value it has in the design's probe (``_probe``: every
    column 0, the role the reference): ``rew:cur`` 0 (no reward: before the
    pump or a visit without one; the reward's addition is
    :func:`reward_effect_curves`), so the reward-effect curve 0 too; the
    other clock's curve, the drift and every other curve centered on the
    unit's rows at 0, which is their mean over the unit's current-arm rows
    (each curve sums to zero there); the level and the curve after a rule
    change 0 (the rows where it does not apply); the length terms of a
    ``:len`` variant at ``len = 0`` (the event of the median length); the
    previous event's shares of ``joint:prev`` 0. So the reading is the
    level plus the curve as each is read alone (:func:`unit_estimands`'s
    ``role_current``, :func:`clock_curves`), and its mean over the unit's
    current-arm rows (each event once) is the level: the curve sums to zero
    there.

    Its variance is that of the one contrast of the level and the curve's
    coefficients together (the fit's covariance, their covariance included),
    with the band rules of every curve (``series_readings.unit_curve_rows``:
    the pointwise and the simultaneous band, the seed given). In an animal's
    fit the level is the plain mean of its day copies the fitter kept, as
    ``role_current`` is read.

    Returns
    -------
    pd.DataFrame
        As :func:`clock_curves` (``axis`` the clock column, ``point`` in s,
        the counts of each point's cell on the current arm's rows), with
        ``term`` :data:`CURRENT_ARM_CLOCK_CURVES`'s clock curve's design name.

    Raises
    ------
    ValueError
        For a model with no role level or no clock curve.
    """
    if not _has(fit, content_models.ROLE_KEY):
        raise ValueError(f"model {fit.model} has no {content_models.ROLE_KEY}")
    tables = []
    for key, clock in content_models.CLOCK_CURVES:
        if not _has(fit, key):
            continue
        grid = sf.clock_grid(clock, fit.settings)
        term = sr.curve_name(content_models.TERMS, key)
        table = sr.unit_curve_rows(
            fit,
            lambda design, c=clock, g=grid: current_arm_clock_rows(
                design, c, g, fit.settings
            ),
            grid,
            "point",
            seed,
            (ESTIMANDS["role_current"][0], term),
            key,
            active_copies=True,
            clock=clock,
        )
        tables.append(_with_counts(table, fit, clock, "point").assign(axis=clock))
    if not tables:
        raise ValueError(f"model {fit.model} has no clock curve")
    return pd.concat(tables, ignore_index=True)


def reward_effect_rows(
    design: Design, grid_s: np.ndarray, settings: sf.VisitRateSettings
) -> np.ndarray:
    """The rows of the coefficient vector that give the reward effect on the
    current arm at each time since arrival of ``grid_s`` (s): ``rew:cur``'s
    coefficient plus the reward-effect curve there, the log odds ratio of the
    current arm's share with ``rew`` 1 against ``rew`` 0 at that time (the
    other terms equal), shape ``(n_points, n_coef)``."""
    return sr.level_plus_curve_rows(
        design,
        content_cohort.REW_X_CUR,
        sr.curve_name(content_models.TERMS, content_models.REWARD_EFFECT_KEY),
        _probe,
        settings.axis(np.asarray(grid_s, dtype=float)),
    )


def reward_effect_curves(
    fit: content_fit.ContentSeriesFit, *, seed: int
) -> pd.DataFrame:
    """The reward effect on the current arm in each unit, with its bands:
    ``rew:cur`` plus the reward-effect curve at each time since arrival of the
    arrival clock's grid (s; :func:`reward_effect_rows`), as
    ``rate.summaries.reward_effect_curves``. Beside each point the
    current arm's rows (each one event) of its cell in each reward state
    (``events_<state>``, ``rows_<state>`` of ``series_form.STATES``): the
    effect compares the rewarded rows after the pump with the other two
    states, and where a state has no row the curve is set by the penalty.

    Returns
    -------
    pd.DataFrame
        One row per unit and grid point, the point column
        ``time_since_arrival_s``; NaN for a unit without a kept fit, with a
        coefficient the curve uses left out, or whose design leaves the curve
        out (a unit with no row of ``rew:cur`` 1), and ``why_no_value`` says
        which.

    Raises
    ------
    ValueError
        For a model without the reward-effect curve (before C4).
    """
    if not _has(fit, content_models.REWARD_EFFECT_KEY):
        raise ValueError(f"model {fit.model} has no {content_models.REWARD_EFFECT_KEY}")
    term = sr.curve_name(content_models.TERMS, content_models.REWARD_EFFECT_KEY)
    grid = sf.clock_grid(content_cohort.ARRIVAL, fit.settings)
    table = sr.unit_curve_rows(
        fit,
        lambda design: reward_effect_rows(design, grid, fit.settings),
        grid,
        "time_since_arrival_s",
        seed,
        (content_cohort.REW_X_CUR, term),
        content_models.REWARD_EFFECT_KEY,
        clock=content_cohort.ARRIVAL,
    )
    return _with_counts(table, fit, content_design.REWARD_AXIS, "time_since_arrival_s")


def _unit_event_times(
    fit: content_fit.ContentSeriesFit,
    record: FitRecord,
    cohort: Mapping[SessionKey, pd.DataFrame],
) -> np.ndarray:
    """The times since arrival (s) at which the unit's events start: the
    current arm's row of each event in the unit's sessions (every event has
    one), shape ``(n_events,)``.

    Every event of the kind in the unit's rows counts, rewarded or not; an
    event whose rows the fit dropped (a role's day copy left out) is still
    read at its time.

    Raises
    ------
    ValueError
        If a session of the unit is not in ``cohort``, holds rows of another
        kind, has fewer rows than the fit used (or, with no row removed by
        the fit, not as many), or has an event without one current-arm row.
    """
    times = []
    for entry, key in zip(record.sessions, record.session_keys, strict=True):
        if key not in cohort:
            raise ValueError(f"session {'/'.join(key)} is not in the cohort rows")
        rows = cohort[key]
        if not (rows[content_cohort.KIND] == fit.kind).all():
            raise ValueError(f"session {'/'.join(key)}: rows of another kind")
        removed = int(entry.get("rows_missing_values", 0)) + sum(
            entry.get("rows_dropped", {}).values()
        )
        n = int(entry["n_rows"])
        if (removed == 0 and len(rows) != n) or len(rows) < n:
            raise ValueError(
                f"session {'/'.join(key)}: {len(rows)} cohort rows, but the fit "
                f"used {n}: the rows are not the fit's"
            )
        current = rows[rows[content_cohort.CUR] == 1]
        if (
            current[content_cohort.UNIT].duplicated().any()
            or current[content_cohort.UNIT].nunique()
            != rows[content_cohort.UNIT].nunique()
        ):
            raise ValueError(
                f"session {'/'.join(key)}: an event without one current-arm row"
            )
        times.append(current[content_cohort.ARRIVAL].to_numpy(dtype=float))
    return np.concatenate([np.empty(0), *times])


def _event_time_estimands(
    fit: content_fit.ContentSeriesFit,
    scale: str,
    cohort: Mapping[SessionKey, pd.DataFrame] | None,
) -> pd.DataFrame:
    """:func:`unit_estimands` of the reward effect at the times events start
    (:data:`REWARD_AT_EVENT_TIMES`): in each unit, ``rew:cur`` plus the
    reward-effect curve averaged over the times since arrival of the unit's
    events (:func:`_unit_event_times`), each event once, with its variance
    from the fit's covariance, the times held fixed
    (``series_readings.event_averaged_value``). The scales are ``rew:cur``'s
    (a 0/1 column: on both the coefficient). A unit with no event has no
    value (``VALUE_NOT_FINITE``, with that detail).

    Raises
    ------
    ValueError
        Without ``cohort``, or with rows that are not the fit's.
    """
    if cohort is None:
        raise ValueError(
            f"{REWARD_AT_EVENT_TIMES} needs the cohort rows the fit was made from"
        )
    return sr.event_time_estimands(
        fit,
        scale,
        level=content_cohort.REW_X_CUR,
        key=content_models.REWARD_EFFECT_KEY,
        term=sr.curve_name(content_models.TERMS, content_models.REWARD_EFFECT_KEY),
        events=lambda record: _event_times_on_axis(fit, record, cohort),
        probe=_probe,
        factor=lambda design, record: 1.0,
        extra={"copies_left_out": 0},
    )


def _event_times_on_axis(
    fit: content_fit.ContentSeriesFit,
    record: FitRecord,
    cohort: Mapping[SessionKey, pd.DataFrame],
) -> tuple[np.ndarray, np.ndarray]:
    """The unit's events' times since arrival on the clock's log axis
    (:func:`_unit_event_times`), each event once (weight 1)."""
    t = _unit_event_times(fit, record, cohort)
    return fit.settings.axis(t), np.ones(t.size)


def drift_curves(fit: content_fit.ContentSeriesFit, *, seed: int) -> pd.DataFrame:
    """The current arm's drift over the session in each unit, on the rate
    series' drift grid (the visit index), summing to zero over the unit's
    current rows."""
    grid = sf.drift_grid()
    return _curve_table(
        fit,
        content_models.DRIFT_KEY,
        grid,
        grid,
        "point",
        content_cohort.TRIAL,
        seed,
        content_cohort.TRIAL,
    )


def value_curves(fit: content_fit.ContentSeriesFit, *, seed: int) -> pd.DataFrame:
    """The value as a smooth (``joint:value-smooth``) in each unit, at each
    value of ``series_form.VALUE_GRID`` against value 0.5
    (``series_readings.value_curve_rows``): the log odds ratio of a leaf
    arm's share at that value against one at 0.5 (the other terms equal),
    with the leaf rows and events of each value's cell
    (``design.VALUE_AXIS``); ``axis`` ``VALUE_ARM``. A straight line
    of slope ``b`` per unit of value reads ``b (v - 0.5)``."""
    term = sr.curve_name(content_models.TERMS, content_models.VALUE_SMOOTH_KEY)
    return _curve_table(
        fit,
        content_models.VALUE_SMOOTH_KEY,
        lambda design: sr.value_curve_rows(design, term, _probe),
        np.asarray(sf.VALUE_GRID, dtype=float),
        "point",
        content_design.VALUE_AXIS,
        seed,
        content_cohort.VALUE_ARM,
    )


def lag_curves(fit: content_fit.ContentSeriesFit, *, seed: int) -> pd.DataFrame:
    """The arm's reward-history curve ``f(log k)`` over lags 1 to 10 in each
    unit, the point column ``lag``. The probe sets ``R_arm`` at ``k`` to 1
    (``series_readings.lag_curve_rows``), so the row reads ``f(log k)``
    itself: with the coding +1/2 a reward, -1/2 an omission, that is the
    full step from an omission to a reward ``k`` visits back (the log odds
    ratio of the arm's share), twice the step from a visit that does not
    exist (0) to a reward."""
    term = sr.curve_name(content_models.TERMS, content_models.HISTORY_KEY)
    return _curve_table(
        fit,
        content_models.HISTORY_KEY,
        lambda design: sr.lag_curve_rows(
            design, term, content_cohort.ARM_REWARD_LAGS, _probe
        ),
        np.asarray(sf.LAGS),
        "lag",
        "lag",
        seed,
    )


def familiarity_curves(fit: content_fit.ContentSeriesFit, *, seed: int) -> pd.DataFrame:
    """The familiarity curve ``g(log k)`` over lags 1 to 10 in each unit, the
    point column ``lag``, with the other-leaf rows and events that have a
    visit ``k`` back: the probe sets ``V_arm`` at ``k`` to 1
    (``series_readings.lag_curve_rows``), so the row reads ``g(log k)``, the
    log odds ratio of another leaf arm's share when its visit ``k`` back
    exists against when it does not (the other visits held)."""
    term = sr.curve_name(content_models.TERMS, content_models.FAMILIARITY_KEY)
    return _curve_table(
        fit,
        content_models.FAMILIARITY_KEY,
        lambda design: sr.lag_curve_rows(
            design, term, content_cohort.ARM_VISIT_LAGS, _probe
        ),
        np.asarray(sf.LAGS),
        "lag",
        "familiarity_lag",
        seed,
    )


def recency_curves(fit: content_fit.ContentSeriesFit, *, seed: int) -> pd.DataFrame:
    """The curve over the trials since the arm's last visit in each unit, on
    the other-leaf rows of the arms visited before (decision C11), at
    ``design.RECENCY_GRID`` (trials; the curve is over their log), summing to
    zero over the unit's visited other-leaf rows."""
    grid = np.asarray(content_design.RECENCY_GRID, dtype=float)
    axis = "trials_since_last_visit"
    return _curve_table(
        fit, content_models.RECENCY_KEY, np.log(grid), grid, "point", axis, seed, axis
    )


_COUNT_CURVES = {
    count: (key, applies) for key, count, applies in content_models.COUNT_CURVES
}


def count_effect_curves(
    fit: content_fit.ContentSeriesFit, count: str, *, seed: int
) -> pd.DataFrame:
    """A count curve's total effect in each unit: the level where it applies
    plus the curve, at each count of ``series_form.COUNT_GRID`` but the last
    (the log odds ratio of a row where the curve applies against the same row
    where it does not), the point column named ``count``, as
    ``rate.summaries.count_effect_curves``.

    Parameters
    ----------
    fit : ContentSeriesFit
    count : str
        ``SINCE_RULE_CHANGE`` (on the current arm's row) or
        ``SINCE_PATCH_SWITCH`` (on the leaf arms of the patch just left).
    seed : int
    """
    if count not in _COUNT_CURVES:
        raise ValueError(f"count must be one of {sorted(_COUNT_CURVES)}: {count!r}")
    key, applies = _COUNT_CURVES[count]
    if not _has(fit, key):
        raise ValueError(f"model {fit.model} has no {key}")
    term = sr.curve_name(content_models.TERMS, key)
    grid = np.asarray(sf.COUNT_GRID[:-1], dtype=float)

    def rows(design: Design) -> np.ndarray:
        return sr.level_plus_curve_rows(design, applies, term, _probe, np.log1p(grid))

    table = sr.unit_curve_rows(fit, rows, grid, count, seed, (applies, term), key)
    return _with_counts(table, fit, count, count)


#: The columns that name one reading in a table of either form (per unit or
#: over the animals): those a table has are the join keys of
#: :func:`compare_models`.
_READING_KEYS: tuple[str, ...] = (
    *sr.UNIT_KEY_COLUMNS,
    "kind",
    "tested",
    "settings",
    "estimand_id",
    "scale",
    "term",
    "axis",
    *sr.POINT_COLUMNS,
)


def compare_models(
    table: pd.DataFrame, base: str = "joint", variant: str = "joint:prev"
) -> pd.DataFrame:
    """Every reading of ``base`` beside the same reading of ``variant``.

    Parameters
    ----------
    table : pd.DataFrame
        A values or curve table, per unit or over the animals, with
        ``model``, ``estimate`` and an uncertainty column (``se``; a table
        over the animals has ``sd``, the spread of the bootstrap draws).
    base, variant : str
        The two models.

    Returns
    -------
    pd.DataFrame
        One row per reading the two models share (an estimand of one only,
        such as the variant's own coefficients, has none): the reading's keys
        (those of ``UNIT_KEY_COLUMNS``, ``kind`` or ``tested``, ``settings``,
        ``estimand_id``, ``scale``, ``term``, ``axis`` and the point column
        the table has), ``estimate_<base>``, ``<u>_<base>``,
        ``estimate_<variant>``, ``<u>_<variant>`` (``<u>`` the uncertainty
        column) and ``difference`` (the variant's estimate less the base's).
        Model names are written with ``:`` as ``_``.

    Raises
    ------
    ValueError
        If the table has no uncertainty column, or a reading twice for one
        model.
    """
    spread = "se" if "se" in table else "sd" if "sd" in table else None
    if spread is None:
        raise ValueError("the table has no se or sd column")
    keys = [c for c in _READING_KEYS if c in table]
    parts = []
    for model in (base, variant):
        mine = table.loc[table["model"] == model, [*keys, "estimate", spread]]
        if mine.duplicated(keys).any():
            raise ValueError(f"a reading of {model} twice")
        tag = model.replace(":", "_")
        parts.append(
            mine.rename(
                columns={"estimate": f"estimate_{tag}", spread: f"{spread}_{tag}"}
            )
        )
    out = parts[0].merge(parts[1], on=keys, how="inner", validate="one_to_one")
    out["difference"] = (
        out[f"estimate_{variant.replace(':', '_')}"]
        - out[f"estimate_{base.replace(':', '_')}"]
    )
    return out.reset_index(drop=True)
