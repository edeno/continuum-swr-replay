"""The readings of the mPFC series over cells, recording days and animals.

A day fit of the series (``fit.fit_day``) gives one fit per cell, and
its readings (``readings.kernel_curves``, ``kernel_difference_curves``,
``own_history_curves``, ``clock_curves``, ``simple_values``) give one row per
cell (and grid point). Every population number is reduced cell -> day ->
animal: this module takes the step from the cells of a day to the day; the
step from the days to the animals is the shared one of the rate and content
series (``series_readings.curve_over_animals`` and ``spread_over_days`` for a
curve, ``regression.units.summarize_units`` and ``spread_over_days`` for a
value), where a day's value plays the part of a day fit's value. So each day
weighs once in its animal and each animal once, and the interval is the
project's over the animals; an animal with one day (chimi, peanut) needs
nothing more.

The readings:

- the mean curve over the cells of a day (:func:`cell_curves_by_day`), over
  the animals (:func:`curves_over_animals`) and the spread over days
  (:func:`spread_of_days`);
- whether a cell responds: its simultaneous band excludes zero somewhere on
  the grid (:func:`responding_cells`), and the share of a day's cells that
  respond (:func:`responding_share_by_day`);
- how much the cells' curves differ: the SD over the cells of a day at each
  grid point, with its noise floor beside it (:func:`cell_sd_by_day`);
- each cell's peak time and sign with an interval from draws of its
  coefficients (:func:`peak_of_curve`, :func:`peak_times`), and their median
  and quartiles over a day's cells (:func:`peak_times_by_day`);
- how alike two kernels are over a day's cells (:func:`kind_similarity_by_day`):
  the share of the cells responding to both whose peaks have one sign, and
  the rank correlation of the two peaks;
- the distribution of the responding cells' peak times, balanced over the
  days and the animals (:func:`peak_time_histogram`);
- the simple values over a day's cells (:func:`cell_values_by_day`);
- a reading of a model beside the same reading of its variants on the other
  bases (:func:`beside_variants`);
- the state of each curve's smoothness over a day's cells, from the penalty
  table (:func:`penalty_states_by_day`): the share and count of cells whose
  curve is at its flat state (shrunk to its penalty's null space: for a
  kernel, flat at zero), and the quartiles of the cells' chosen log
  penalties. A flat kernel has a narrow band at zero, which is not evidence
  that the cell does not respond: the count says how many cells' kernels
  were read in that state.

A cell without a value is in every table with its ``why_no_value``
(``series_form.NO_VALUE_REASONS``); each day row counts the day's cells with
a value (``n_cells``) and without one, in all (``n_cells_without_value``) and
for each reason (:data:`CELL_COUNT_COLUMNS`), and each summary over the
animals sums those counts over its days beside the shared summary's own
counts of days (``n_units``, ``n_units_without_value``). No cell is left out
for few spikes or a wide band.

Choices that set what a number means (each the simplest reading consistent
with the rate series; an alternative is named):

- A day's curve is the plain mean over its cells with a value at every grid
  point, each cell once (not weighted by the cell's rate or precision). A day
  with one such cell has that cell's curve and enters the animal's mean (no
  threshold on cells; a threshold would be a setting of the final summary).
- A day whose cells all lack a value has the cells' reason when they share
  one, else ``value not finite`` with the counts by reason in the detail.
- Responding is split into three disjoint classes: above zero somewhere and
  never below (``above``), below somewhere and never above (``below``), and
  both (``both``); the share of responding cells is their sum. (Alternative:
  overlapping "above somewhere" and "below somewhere" shares.)
- The SD over cells is the sample SD (ddof 1) and its noise floor
  ``sqrt(mean(se^2))`` over the same cells, so that, for cells fitted
  independently, ``E[SD^2]`` is the sample variance of the true curves plus
  the floor squared. The rate series' SD over wells is a population SD
  (ddof 0) of readings already centered on their mean (their variances
  include the centering), where the same identity holds.
- The peak is the grid point of the largest absolute value of the curve
  (the first one on a tie); its interval is the 2.5 and 97.5 % points of the
  peak lag over draws of the curve from the fit's covariance (each draw's
  own peak, its sign free to change). A day's peak summaries are the median
  and quartiles of the cells' peak lags and the share of cells with a
  positive peak.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression import newton
from continuum_swr_replay.analysis.regression.bands import BAND_LEVEL
from continuum_swr_replay.analysis.regression.record import PenaltySet
from continuum_swr_replay.analysis.regression.units import summarize_units
from continuum_swr_replay.analysis.replay_models import series_form as sf
from continuum_swr_replay.analysis.replay_models import series_readings as sr
from continuum_swr_replay.columns import require_columns

from . import design as mpfc_design
from . import fit as mpfc_fit
from . import models as mpfc_models
from . import readings as mpfc_readings
from . import rows as mr

__all__ = [
    "CELL_COUNT_COLUMNS",
    "CONTENT_WEIGHT",
    "JOINT",
    "KINDS_MODEL",
    "KIND_DIFFERENCE",
    "KIND_KERNELS",
    "LFP_ONLY_KERNEL",
    "LFP_ONLY_MODEL",
    "NO_SWR_KERNEL",
    "REWARD_WEIGHT",
    "SWR_KERNEL",
    "PEAK_DRAWS",
    "SIMILARITY_DRAWS",
    "SIMILARITY_SEED",
    "beside_variants",
    "cell_curves_by_day",
    "cell_sd_by_day",
    "cell_values_by_day",
    "curves_over_animals",
    "kind_similarity_by_day",
    "peak_of_curve",
    "peak_time_histogram",
    "peak_times",
    "peak_times_by_day",
    "penalty_states_by_day",
    "responding_cells",
    "responding_share_by_day",
    "spread_of_days",
    "values_over_animals",
    "weighted_term",
]

#: The cells of a day without a value for each reason: reason
#: (``series_form.NO_VALUE_REASONS``) -> ``n_cells_without_value_<reason>``.
CELL_COUNT_COLUMNS: dict[str, str] = {
    reason: "n_cells_" + c.removeprefix("n_")
    for reason, c in sr.NO_VALUE_COUNT_COLUMNS.items()
    if reason in sf.NO_VALUE_REASONS
}

#: Draws of a cell's curve behind its peak's interval.
PEAK_DRAWS = 2_000

#: The bootstrap of :func:`kind_similarity_by_day`'s values over the animals
#: (:func:`values_over_animals`), as Figure 7c and the mpfc summary read them.
SIMILARITY_DRAWS, SIMILARITY_SEED = 2_000, 0

#: The day's key columns, as the shared unit tables have them for a day fit.
_DAY = list(sr.UNIT_KEY_COLUMNS)

#: The labels of a curve this series' tables carry beside the shared ones
#: (``series_readings.CURVE_LABEL_COLUMNS``, whose ``place`` holds a
#: place-difference term's arm's plain name): a kernel's event set and weight
#: (functions of its ``term``).
_KERNEL_LABELS = ("event_set", "weight")

#: The columns that tell apart the readings of one day table that the
#: shared readings would otherwise reduce together.
_READING_SPLIT = ("reading", "term", "cells")

#: The columns of the cells' counts, summed over the days of a summary.
_CELL_COUNTS = (
    "n_cells",
    "n_cells_without_value",
    "n_cells_not_responding",
    "n_cells_flat",
    *CELL_COUNT_COLUMNS.values(),
)


# --- The cells of a day -------------------------------------------------------------


def _cell_reasons(table: pd.DataFrame) -> np.ndarray:
    """Each row's reason for no value (``""`` with a value).

    Raises
    ------
    ValueError
        If a row without a finite estimate has no reason, a row with one has
        a reason, or a reason is not one of ``series_form.NO_VALUE_REASONS``.
    """
    finite = np.isfinite(table["estimate"].to_numpy(dtype=float))
    why = table["why_no_value"].fillna("").astype(str)
    reasons = np.array([sf.no_value_reason(w) for w in why], dtype=object)
    if (~finite & (reasons == "")).any():
        raise ValueError(
            "a cell without a value has no reason in why_no_value: no cell is "
            "left out without its reason"
        )
    if (finite & (reasons != "")).any():
        raise ValueError("a cell with a value has a reason for no value")
    return reasons


def _cell_counts(n_with: int, reasons: Sequence[str]) -> dict[str, int]:
    """The day's cells with a value and without one, in all and per reason."""
    reasons = list(reasons)
    return {
        "n_cells": int(n_with),
        "n_cells_without_value": len(reasons),
        **{c: reasons.count(r) for r, c in CELL_COUNT_COLUMNS.items()},
    }


def _no_cell_why(reasons: Sequence[str]) -> str:
    """The ``why_no_value`` of a day none of whose cells has a value: the
    cells' reason when they share one, else ``value not finite``, with the
    counts in the detail."""
    found = sorted(set(reasons))
    counts = ", ".join(f"{r} {list(reasons).count(r)}" for r in found)
    detail = f"no cell of the day has a value ({counts})"
    if len(found) == 1:
        return sf.no_value(found[0], detail)
    return sf.no_value(sf.VALUE_NOT_FINITE, detail)


def _point_column(table: pd.DataFrame) -> str:
    """The table's one point column (``series_readings.POINT_COLUMNS``)."""
    found = [c for c in sr.POINT_COLUMNS if c in table.columns]
    if len(found) != 1:
        raise ValueError(f"a curve table has one point column of {sr.POINT_COLUMNS}")
    return found[0]


def _curve_labels(table: pd.DataFrame) -> list[str]:
    return [c for c in (*sr.CURVE_LABEL_COLUMNS, *_KERNEL_LABELS) if c in table]


#: The key under which :func:`_cells_by_day` hands a day's count columns by
#: point (``readings.CLOCK_COUNT_COLUMNS``, the same for every cell of the
#: day) to :func:`_curve_rows`.
_BY_POINT = "_counts_by_point"


def _cells_by_day(curves: pd.DataFrame):
    """Each curve and day of a per-cell curve table, as a matrix of the
    cells' estimates and standard errors on the grid.

    Yields
    ------
    named : dict
        The day's key, the curve's identity and labels, and under
        :data:`_BY_POINT` the day's count columns by point (None without).
    points : np.ndarray, shape (n_points,)
    estimate, se : np.ndarray, shape (n_cells, n_points)
        The cells with a value at every point (estimate and se).
    reasons : list of str
        The reason of each cell without a value at some point (its first such
        point's).
    """
    require_columns(
        curves,
        [*_DAY, mr.CELL, *sr.CURVE_IDENTITY_COLUMNS, *sr.VALUE_COLUMNS],
        "a per-cell curve table",
    )
    point = _point_column(curves)
    curves = curves.assign(_reason=_cell_reasons(curves))
    identity = [*sr.CURVE_IDENTITY_COLUMNS, *_curve_labels(curves)]
    for name, group in curves.groupby([*identity, *_DAY], sort=False, dropna=False):
        named = dict(zip([*identity, *_DAY], name, strict=True))
        if group.duplicated([mr.CELL, point]).any():
            raise ValueError(f"a cell has two rows at a point of one curve {named}")
        estimate = group.pivot(index=mr.CELL, columns=point, values="estimate")
        se = (
            group.pivot(index=mr.CELL, columns=point, values="se")
            if "se" in group
            else None
        )
        with_value = np.isfinite(estimate.to_numpy(dtype=float)).all(axis=1)
        if se is not None:
            with_value &= np.isfinite(se.to_numpy(dtype=float)).all(axis=1)
        without = group[group["_reason"] != ""].sort_values(point)
        first = without.groupby(mr.CELL)["_reason"].first()
        reasons = first.reindex(estimate.index[~with_value]).fillna(sf.VALUE_NOT_FINITE)
        counted = [c for c in mpfc_readings.CLOCK_COUNT_COLUMNS if c in group]
        if counted and (group.groupby(point)[counted].nunique(dropna=False) > 1).any(
            axis=None
        ):
            raise ValueError(
                f"the cells of a day differ in a count at a point of {named}: the "
                "counts along a curve's axis are the day's"
            )
        by_point = (
            group.groupby(point)[counted].first().reindex(estimate.columns)
            if counted
            else None
        )
        yield (
            # the day's counts at each point (one value per point), under a
            # key no column has
            {**named, _BY_POINT: by_point},
            estimate.columns.to_numpy(dtype=float),
            estimate.to_numpy(dtype=float)[with_value],
            None if se is None else se.to_numpy(dtype=float)[with_value],
            reasons.tolist(),
        )


def _curve_rows(
    named: dict,
    point: str,
    points: np.ndarray,
    values: np.ndarray,
    counts: dict,
    why: str,
    reading: str,
) -> list[dict]:
    named = dict(named)
    by_point = named.pop(_BY_POINT, None)
    return [
        {
            **named,
            "reading": reading,
            point: float(x),
            "estimate": float(values[j]),
            **counts,
            **({} if by_point is None else by_point.iloc[j].to_dict()),
            "why_no_value": why,
        }
        for j, x in enumerate(points)
    ]


def cell_curves_by_day(curves: pd.DataFrame) -> pd.DataFrame:
    """Each curve's mean over the cells of a day, at each grid point.

    Parameters
    ----------
    curves : pd.DataFrame
        A per-cell curve table of day fits: ``readings.kernel_curves``,
        ``kernel_difference_curves``, ``own_history_curves`` or
        ``clock_curves`` (or several, concatenated), with ``cell_id``.

    Returns
    -------
    pd.DataFrame
        One row per curve (``kind``, ``model``, ``settings``, ``term`` and the
        labels the table has: ``axis``, ``event_set``, ``weight``), day and
        point: the day's key (``animal``, ``session_date``, ``epoch`` empty,
        ``fit_by`` ``"day"``), ``reading`` (``"cell_mean"``), the point column,
        ``estimate`` (the mean over the cells with a value at every point,
        each cell once; NaN with none), ``n_cells``,
        ``n_cells_without_value`` and the same per reason
        (:data:`CELL_COUNT_COLUMNS`), ``why_no_value`` (empty, or the reason
        of a day with no cell with a value). A curve table of days, as
        ``series_readings.curve_over_animals`` takes it
        (:func:`curves_over_animals`).

    Notes
    -----
    Cells respond with either sign, so the mean curve cancels responses of
    opposite sign: it is read with the share of responding cells
    (:func:`responding_share_by_day`) and the SD over cells
    (:func:`cell_sd_by_day`).
    """
    point = _point_column(curves)
    rows = []
    for named, points, estimate, _, reasons in _cells_by_day(curves):
        counts = _cell_counts(len(estimate), reasons)
        if len(estimate):
            mean, why = estimate.mean(axis=0), ""
        else:
            mean, why = np.full(points.size, np.nan), _no_cell_why(reasons)
        rows += _curve_rows(named, point, points, mean, counts, why, "cell_mean")
    return pd.DataFrame(rows)


def cell_sd_by_day(curves: pd.DataFrame) -> pd.DataFrame:
    """How much the cells' curves differ in a day: the SD over the day's cells
    at each grid point, with its noise floor beside it.

    The SD is the sample SD (ddof 1) over the cells with a value at every
    point; the noise floor is ``sqrt(mean(se^2))`` over the same cells, the
    SD expected from estimation noise alone when every cell has the same true
    curve: for cells fitted independently, ``E[SD^2]`` is the sample variance
    of the true curves plus the floor squared. The floor is read beside the
    SD and not subtracted from it. (The pattern is the rate series' SD over
    wells, ``rate.summaries.WELL_SD`` and
    ``WELL_SD_NOISE_FLOOR``; here the cells' curves are not centered, so the
    SD is about the cells' mean with ddof 1.)

    Parameters
    ----------
    curves : pd.DataFrame
        As :func:`cell_curves_by_day`, with ``se``.

    Returns
    -------
    pd.DataFrame
        :func:`cell_curves_by_day`'s columns, two rows per curve, day and
        point: ``reading`` ``"cell_sd"`` and ``"cell_sd_noise_floor"``. With
        fewer than two cells with a value both are NaN, ``value not finite``
        (or the cells' reason with none), with the counts.
    """
    require_columns(curves, ["se"], "a per-cell curve table")
    point = _point_column(curves)
    rows = []
    for named, points, estimate, se, reasons in _cells_by_day(curves):
        counts = _cell_counts(len(estimate), reasons)
        nan = np.full(points.size, np.nan)
        if len(estimate) >= 2:
            sd = estimate.std(axis=0, ddof=1)
            floor = np.sqrt(np.mean(se**2, axis=0))
            why = ""
        else:
            sd, floor = nan, nan
            why = (
                _no_cell_why(reasons)
                if not len(estimate)
                else sf.no_value(
                    sf.VALUE_NOT_FINITE, "fewer than two cells with a value"
                )
            )
        rows += _curve_rows(named, point, points, sd, counts, why, "cell_sd")
        rows += _curve_rows(
            named, point, points, floor, counts, why, "cell_sd_noise_floor"
        )
    return pd.DataFrame(rows)


# --- Responding cells --------------------------------------------------------------


#: A cell's response class (:func:`responding_cells`).
RESPONSES = ("none", "above", "below", "both")


def responding_cells(curves: pd.DataFrame) -> pd.DataFrame:
    """Whether each cell responds: its simultaneous band excludes zero
    somewhere on the grid.

    Parameters
    ----------
    curves : pd.DataFrame
        A per-cell curve table (``readings.kernel_curves`` or
        ``kernel_difference_curves``), with ``low`` and ``high`` (the
        simultaneous band).

    Returns
    -------
    pd.DataFrame
        One row per cell and curve: the day's key, ``cell_id``, the curve's
        identity and labels, ``call`` (:data:`RESPONSES`: ``"above"``
        when the band is above zero at some point and never below,
        ``"below"`` the reverse, ``"both"`` when it is above at one point and
        below at another, ``"none"`` when it holds zero everywhere; ``""``
        for a cell without a value at some point), ``band_level`` (the band's
        nominal level, ``regression.bands.BAND_LEVEL``) and ``why_no_value``.
        The rate at which this rule calls a cell with no response is not the
        band's nominal level: it is measured in simulation. The column is
        ``call``, not ``response``: a stored table carries the run's label
        ``response`` (the real or simulated response), which overwrote a
        per-cell column of that name.
    """
    require_columns(
        curves,
        [*_DAY, mr.CELL, *sr.CURVE_IDENTITY_COLUMNS, *sr.VALUE_COLUMNS, "low", "high"],
        "a per-cell curve table",
    )
    curves = curves.assign(_reason=_cell_reasons(curves))
    keys = [*_DAY, mr.CELL, *sr.CURVE_IDENTITY_COLUMNS, *_curve_labels(curves)]
    rows = []
    for name, cell in curves.groupby(keys, sort=False, dropna=False):
        low, high = (cell[c].to_numpy(dtype=float) for c in ("low", "high"))
        finite = np.isfinite(low).all() and np.isfinite(high).all()
        reasons = cell["_reason"][cell["_reason"] != ""]
        if finite and reasons.empty:
            above, below = bool((low > 0).any()), bool((high < 0).any())
            call = RESPONSES[int(above) + 2 * int(below)]
            why = ""
        else:
            call = ""
            first = cell.loc[cell["_reason"] != "", "why_no_value"]
            why = first.iloc[0] if len(first) else sf.no_value(sf.VALUE_NOT_FINITE)
        rows.append(
            {
                **dict(zip(keys, name, strict=True)),
                "call": call,
                "band_level": BAND_LEVEL,
                "why_no_value": why,
            }
        )
    return pd.DataFrame(rows)


#: The shares of :func:`responding_share_by_day`: estimand id -> the
#: response classes it counts.
_SHARES: dict[str, tuple[str, ...]] = {
    "share_responding": ("above", "below", "both"),
    "share_above_only": ("above",),
    "share_below_only": ("below",),
    "share_both": ("both",),
}


def _value_row(
    named: dict,
    estimand: str,
    estimate: float,
    counts: dict,
    why: str,
    scale: str = "raw",
) -> dict:
    """One day row of a value table: the reading, its value, its cells'
    counts and its reason (empty with a value)."""
    return {
        **named,
        "estimand_id": estimand,
        "scale": scale,
        "estimate": float(estimate),
        **counts,
        "why_no_value": why if not np.isfinite(estimate) else "",
    }


def responding_share_by_day(responding: pd.DataFrame) -> pd.DataFrame:
    """The share of a day's cells with a value that respond, per curve.

    Parameters
    ----------
    responding : pd.DataFrame
        :func:`responding_cells`.

    Returns
    -------
    pd.DataFrame
        One row per curve, day and share (``estimand_id``: ``share_responding``,
        ``share_above_only``, ``share_below_only``, ``share_both``): the day's
        key, ``kind``, ``model``, ``settings``, ``term``, ``cells`` (``"all"``),
        the labels, ``scale`` (``"raw"``), ``estimate`` (NaN with no cell with
        a value), the cell counts, ``band_level`` and ``why_no_value``. A
        value table of days (:func:`values_over_animals`).
    """
    require_columns(
        responding,
        [*_DAY, mr.CELL, *sr.CURVE_IDENTITY_COLUMNS, "call", "why_no_value"],
        "the responding cells",
    )
    identity = [*sr.CURVE_IDENTITY_COLUMNS, *_curve_labels(responding)]
    rows = []
    for name, day in responding.groupby([*identity, *_DAY], sort=False, dropna=False):
        named = dict(zip([*identity, *_DAY], name, strict=True)) | {"cells": "all"}
        has = day["call"] != ""
        reasons = [sf.no_value_reason(w) for w in day.loc[~has, "why_no_value"]]
        counts = _cell_counts(int(has.sum()), reasons)
        why = _no_cell_why(reasons) if not has.any() else ""
        levels = sorted(set(day["band_level"]))
        for estimand, classes in _SHARES.items():
            share = day.loc[has, "call"].isin(classes).mean() if has.any() else np.nan
            row = _value_row(named, estimand, share, counts, why)
            rows.append(row | {"band_level": levels[0] if len(levels) == 1 else np.nan})
    return pd.DataFrame(rows)


# --- Peak time and sign --------------------------------------------------------------


def peak_of_curve(
    curve_matrix: np.ndarray,
    beta: np.ndarray,
    covariance: np.ndarray,
    grid: np.ndarray,
    *,
    n_draws: int = PEAK_DRAWS,
    seed: int,
) -> dict[str, float]:
    """The peak of one fit's curve ``C @ beta`` on its grid, with an interval
    for its time.

    The peak is the grid point of the largest absolute value (the first on a
    tie); its sign and value are the curve's there. The interval is the
    ``(1 - BAND_LEVEL) / 2`` and ``(1 + BAND_LEVEL) / 2`` points of the peak
    lag over ``n_draws`` draws of the curve from ``N(C beta, C V C')``
    (each draw's own peak).

    Parameters
    ----------
    curve_matrix : np.ndarray, shape (n_points, n_coef)
    beta : np.ndarray, shape (n_coef,)
    covariance : np.ndarray, shape (n_coef, n_coef)
    grid : np.ndarray, shape (n_points,)
    n_draws : int
    seed : int
        ``numpy.random.default_rng(seed)``.

    Returns
    -------
    dict
        ``peak_lag_s``, ``peak_sign`` (+1 or -1), ``peak_value``,
        ``peak_lag_low``, ``peak_lag_high`` (grid points).
    """
    C = np.asarray(curve_matrix, dtype=float)
    curve = C @ np.asarray(beta, dtype=float)
    cov = C @ np.asarray(covariance, dtype=float) @ C.T
    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal(curve, (cov + cov.T) / 2, n_draws, method="eigh")
    lags = np.asarray(grid, dtype=float)[np.argmax(np.abs(draws), axis=1)]
    at = int(np.argmax(np.abs(curve)))
    tail = (1 - BAND_LEVEL) / 2
    low, high = np.quantile(lags, [tail, 1 - tail], method="inverted_cdf")
    return {
        "peak_lag_s": float(grid[at]),
        "peak_sign": float(np.sign(curve[at])),
        "peak_value": float(curve[at]),
        "peak_lag_low": float(low),
        "peak_lag_high": float(high),
    }


def peak_times(
    fit: mpfc_fit.DayFit, *, n_draws: int = PEAK_DRAWS, seed: int = 0
) -> pd.DataFrame:
    """Each unit's peak time and sign for each kernel of a day fit, and for
    each curve of a place-difference term, on ``models.KERNEL_GRID_S``
    (:func:`peak_of_curve`). Every unit with a kept fit has its peak, whether
    its band holds zero or not.

    The curves are those of ``readings.kernel_curves``: each kernel, and for a
    place-difference term (``models.PlaceTerm``) two curves per arm, the
    arm's difference ``d_a`` (term ``d(<set>:arm_<a>)``) and the response to
    an event wholly on the arm, ``g + d_a`` (term ``k(<set>:arm_<a>)``, with
    ``g`` the kind's kernel). An arm left out of the term by the support rule
    has no difference (NaN, with the reason) and its response is ``g``. A
    unit's reason for no value is the one of its curve in ``kernel_curves``.

    Parameters
    ----------
    fit : DayFit
    n_draws : int
    seed : int
        The draws of unit ``cell_id`` and the ``k``-th curve are seeded from
        ``numpy.random.SeedSequence((seed, cell_id, k))``: reproducible, and
        the same whatever other units the day has. The kernels come first
        (``k`` the kernel's place in the model), then the place curves.

    Returns
    -------
    pd.DataFrame
        One row per curve and unit: ``kernel_curves``' identity columns (the
        day's key, ``cell_id``, ``kind``, ``model``, ``settings``, ``term``,
        ``event_set``, ``weight``, ``place``: an arm's plain name,
        ``models.SHARE_LABELS``, for a place curve and ``""`` for a kernel),
        :func:`peak_of_curve`'s values (NaN for a unit without a value),
        ``n_draws``, ``seed`` and ``why_no_value``.
    """
    # the coefficients are in the basis of the design's kernel constraint
    basis, Z, _ = mpfc_models.kernel_basis(fit.design.kernel_constraint)
    grid = mpfc_models.KERNEL_GRID_S
    rows_of_grid = basis.design(grid) @ Z
    design = fit.design
    settings = sr.settings_id(fit.settings)
    kernels = [
        (key, piece)
        for key in fit.model.terms
        for piece in mpfc_models.TERMS[key].build(fit.settings)
        if isinstance(piece, mpfc_models.KernelTerm)
    ]
    nan = dict.fromkeys(
        ("peak_lag_s", "peak_sign", "peak_value", "peak_lag_low", "peak_lag_high"),
        np.nan,
    )
    rows = []

    def add_curve(k, identity, available, reason, keys, peak):
        """One row per unit of the ``k``-th curve: its peak (``peak(b, seed)``),
        or NaN and why (``reason`` when the curve is not ``available``)."""
        for b, cell in enumerate(fit.cell_ids.tolist()):
            if not available:
                found, why = nan, sf.no_value(sf.TERM_LEFT_OUT, reason)
            elif fit.status[b] != newton.CONVERGED:
                found, why = nan, fit.why_no_value(b)
            elif fit.why_term_no_value(b, keys):
                found, why = nan, fit.why_term_no_value(b, keys)
            else:
                found, why = peak(b, _cell_seed(seed, int(cell), k)), ""
            rows.append(
                {
                    "animal": fit.day[0],
                    "session_date": fit.day[1],
                    "epoch": "",
                    "fit_by": "day",
                    mr.CELL: int(cell),
                    "kind": mpfc_models.KIND,
                    "model": fit.model.name,
                    "settings": settings,
                    **identity,
                    **found,
                    "n_draws": n_draws,
                    "seed": seed,
                    "why_no_value": why,
                }
            )

    for k, (key, piece) in enumerate(kernels):
        columns = design.term_columns.get(key)
        add_curve(
            k,
            {
                "term": piece.name,
                "event_set": piece.event_set,
                "weight": piece.weight or "",
                "place": "",
            },
            columns is not None,
            f"{key}: {design.left_out.get(piece.name, '')}",
            (key,),
            lambda b, s, columns=columns: peak_of_curve(
                rows_of_grid,
                fit.beta[b, columns],
                fit.covariance[b][np.ix_(columns, columns)],
                grid,
                n_draws=n_draws,
                seed=s,
            ),
        )
    # the place curves after every kernel, so that the kernels keep their seeds
    k = len(kernels)
    for key, piece in mpfc_readings._places_of(fit):
        g_key = mpfc_models.kernel_key(piece.event_set)
        arms = mpfc_design.place_arms(design, piece)
        for w in mpfc_models.SHARE_WEIGHTS:
            d, response = mpfc_readings._place_rows(design, piece, w, grid)
            why_d, why_response = mpfc_readings._place_reasons(design, piece, w)
            for term, C, reason, keys in (
                (piece.arm_name(w), d, f"{key}: {why_d}", (key,)),
                (
                    piece.response_name(w),
                    response,
                    f"{g_key} + {key}: {why_response}",
                    (g_key, key) if w in arms else (g_key,),
                ),
            ):
                add_curve(
                    k,
                    {
                        "term": term,
                        "event_set": piece.event_set,
                        "weight": w,
                        "place": mpfc_models.SHARE_LABELS[w],
                    },
                    C is not None,
                    reason,
                    keys,
                    lambda b, s, C=C: peak_of_curve(
                        C,
                        fit.beta[b],
                        fit.covariance[b],
                        grid,
                        n_draws=n_draws,
                        seed=s,
                    ),
                )
                k += 1
    return pd.DataFrame(rows)


def _cell_seed(seed: int, cell: int, k: int) -> int:
    """One integer seed per (seed, cell, kernel), from ``SeedSequence``."""
    return int(np.random.SeedSequence((seed, cell, k)).generate_state(1)[0])


#: A day's peak summaries over its cells (:func:`peak_times_by_day`):
#: estimand id -> the statistic of the cells' peaks.
_PEAK_SUMMARIES: dict[str, Callable[[pd.DataFrame], float]] = {
    "peak_lag_median": lambda p: float(np.median(p["peak_lag_s"])),
    "peak_lag_q25": lambda p: float(np.quantile(p["peak_lag_s"], 0.25)),
    "peak_lag_q75": lambda p: float(np.quantile(p["peak_lag_s"], 0.75)),
    "peak_positive_share": lambda p: float((p["peak_sign"] > 0).mean()),
}


def peak_times_by_day(peaks: pd.DataFrame, responding: pd.DataFrame) -> pd.DataFrame:
    """The median and quartiles of a day's cells' peak times and the share
    with a positive peak, over every cell and over the responding cells.

    Parameters
    ----------
    peaks : pd.DataFrame
        :func:`peak_times`.
    responding : pd.DataFrame
        :func:`responding_cells` of the same fits' ``readings.kernel_curves``
        (the kernels and the place curves; its ``call`` is joined on the
        day, cell, model, settings and term).

    Returns
    -------
    pd.DataFrame
        One row per curve (a kernel or a place curve), day, ``cells``
        (``"all"``: every cell with a peak; ``"responding"``: those whose band
        excludes zero somewhere) and
        summary (``estimand_id``: ``peak_lag_median``, ``peak_lag_q25``,
        ``peak_lag_q75`` in s, ``peak_positive_share``): ``estimate`` (NaN
        with no such cell), the cell counts (with ``n_cells_not_responding``
        for ``"responding"``), ``why_no_value``. A value table of days
        (:func:`values_over_animals`).

    Raises
    ------
    ValueError
        If a cell with a peak has no row in ``responding``.
    """
    keys = ["animal", "session_date", mr.CELL, "model", "settings", "term"]
    merged = peaks.merge(
        responding[[*keys, "call"]], on=keys, how="left", validate="one_to_one"
    )
    has = np.isfinite(merged["peak_lag_s"].to_numpy(dtype=float))
    if merged.loc[has, "call"].isna().any():
        raise ValueError("a cell with a peak has no row in the responding cells")
    merged = merged.assign(_has=has)
    identity = [*sr.CURVE_IDENTITY_COLUMNS, *_curve_labels(merged)]
    rows = []
    for name, day in merged.groupby([*identity, *_DAY], sort=False, dropna=False):
        named = dict(zip([*identity, *_DAY], name, strict=True))
        reasons = [sf.no_value_reason(w) for w in day.loc[~day["_has"], "why_no_value"]]
        with_peak = day[day["_has"]]
        for cells, chosen in (
            ("all", with_peak),
            (
                "responding",
                with_peak[with_peak["call"].isin(_SHARES["share_responding"])],
            ),
        ):
            counts = _cell_counts(len(chosen), reasons)
            if cells == "responding":
                counts["n_cells_not_responding"] = len(with_peak) - len(chosen)
            if len(chosen):
                why = ""
            elif not len(with_peak):
                why = _no_cell_why(reasons)
            else:
                why = sf.no_value(sf.VALUE_NOT_FINITE, "no responding cell")
            for estimand, statistic in _PEAK_SUMMARIES.items():
                value = statistic(chosen) if len(chosen) else np.nan
                rows.append(
                    _value_row(named | {"cells": cells}, estimand, value, counts, why)
                )
    return pd.DataFrame(rows)


# --- How alike the two kinds' responses are -------------------------------------------

#: The models Figure 7 and the mpfc summary read: the model of the two kinds
#: (Figure 7 a to e), the model with the SWRs without a non-local event (e)
#: and the model of every term, with the weighted kernels (g).
KINDS_MODEL, LFP_ONLY_MODEL, JOINT = "Q-kinds", "Q-lfp-only", "joint"
#: The kernels of SWR events, of No SWR events and of the SWRs without a
#: non-local event (``models.KernelTerm.name``), and the difference of
#: the two kinds' kernels (``readings.kernel_difference_curves``' term).
SWR_KERNEL, NO_SWR_KERNEL, LFP_ONLY_KERNEL = (
    mpfc_models.KernelTerm(event_set).name
    for event_set in ("E_swr", "E_noswr", "E_lfp_only")
)
KIND_DIFFERENCE = f"{SWR_KERNEL} - {NO_SWR_KERNEL}"
#: The kernels :func:`kind_similarity_by_day` compares by default.
KIND_KERNELS = (SWR_KERNEL, NO_SWR_KERNEL)
#: The weights of what a kind's response depends on (Figure 7g; of
#: ``models.WEIGHTS``): the content on the arm of the current well and
#: reward on this visit.
CONTENT_WEIGHT, REWARD_WEIGHT = "current", "rew"


def weighted_term(kernel: str, weight: str) -> str:
    """A kernel's term weighted by ``weight``: ``k(E_swr)`` and ``current``
    give ``k(E_swr:current)`` (``models.KernelTerm.name``)."""
    return f"{kernel[:-1]}:{weight})"


def kind_similarity_by_day(
    peaks: pd.DataFrame,
    responding: pd.DataFrame,
    kernels: tuple[str, str] = KIND_KERNELS,
) -> pd.DataFrame:
    """How alike two kernels of one model are over a day's cells: the share
    of the cells responding to both whose two peaks have the same sign, and
    the rank correlation of the two peaks over the cells.

    Parameters
    ----------
    peaks : pd.DataFrame
        Per-cell peaks (:func:`peak_times`): the day's key, ``cell_id``,
        ``kind``, ``model``, ``settings``, ``term``, ``peak_value`` (the
        curve's value at its largest absolute value) and ``why_no_value``.
    responding : pd.DataFrame
        :func:`responding_cells` of the same fits' kernel curves (its
        ``call``).
    kernels : tuple of str, optional
        The two terms, by default SWR and No SWR events (:data:`KIND_KERNELS`).

    Returns
    -------
    pd.DataFrame
        A value table of days (:func:`values_over_animals`,
        :func:`spread_of_days`): per model and day, ``term``
        (``"<first> vs <second>"``), two rows (``scale`` ``"raw"``):

        - ``same_sign_share``, ``cells`` ``"responding to both"``: over the
          cells whose two bands each exclude zero somewhere, the share whose
          two peaks have the same sign; ``n_cells`` those cells,
          ``n_cells_not_responding`` the cells with both values that do not
          respond to both;
        - ``peak_rank_correlation``, ``cells`` ``"all"``: Spearman's rank
          correlation of the two peaks over the cells with both
          (``n_cells``); NaN with fewer than three such cells.

        A cell without a value for either kernel is counted by its reason
        (the first kernel's when both lack one). A day with no cell for a
        value has it NaN with ``why_no_value``.

    Notes
    -----
    A peak's sign is that of the largest absolute value on the grid, so a
    cell whose curve rises and falls has the sign of the larger excursion.
    """
    keys = ["animal", "session_date", "epoch", "fit_by", mr.CELL]
    identity = ["kind", "model", "settings"]
    require_columns(
        peaks, [*keys, *identity, "term", "peak_value", "why_no_value"], "the peaks"
    )
    require_columns(
        responding, [*keys, *identity, "term", "call"], "the responding cells"
    )
    first, second = kernels
    wide = []
    for term, tag in ((first, "1"), (second, "2")):
        p = peaks.loc[
            peaks["term"] == term, [*keys, *identity, "peak_value", "why_no_value"]
        ]
        c = responding.loc[responding["term"] == term, [*keys, *identity, "call"]]
        part = p.merge(c, on=[*keys, *identity], how="left", validate="one_to_one")
        wide.append(
            part.rename(
                columns={
                    "peak_value": f"peak_{tag}",
                    "why_no_value": f"why_{tag}",
                    "call": f"call_{tag}",
                }
            )
        )
    both = wide[0].merge(
        wide[1], on=[*keys, *identity], how="inner", validate="one_to_one"
    )
    rows = []
    responds = set(_SHARES["share_responding"])
    term = f"{first} vs {second}"
    for name, day in both.groupby([*identity, *_DAY], sort=False, dropna=False):
        named = dict(zip([*identity, *_DAY], name, strict=True)) | {"term": term}
        p1, p2 = (day[f"peak_{t}"].to_numpy(dtype=float) for t in ("1", "2"))
        has = np.isfinite(p1) & np.isfinite(p2)
        reasons = [
            sf.no_value_reason(w1 if w1 else w2)
            for w1, w2 in zip(
                day.loc[~has, "why_1"].fillna(""),
                day.loc[~has, "why_2"].fillna(""),
                strict=True,
            )
        ]
        both_respond = (
            has
            & day["call_1"].isin(responds).to_numpy()
            & day["call_2"].isin(responds).to_numpy()
        )
        counts = _cell_counts(int(both_respond.sum()), reasons)
        counts["n_cells_not_responding"] = int(has.sum() - both_respond.sum())
        if both_respond.any():
            share = float(
                np.mean(np.sign(p1[both_respond]) == np.sign(p2[both_respond]))
            )
            why = ""
        else:
            share = np.nan
            why = (
                _no_cell_why(reasons)
                if not has.any()
                else sf.no_value(sf.VALUE_NOT_FINITE, "no cell responds to both")
            )
        rows.append(
            _value_row(
                named | {"cells": "responding to both"},
                "same_sign_share",
                share,
                counts,
                why,
            )
        )
        counts = _cell_counts(int(has.sum()), reasons)
        if has.sum() >= 3:
            rho = float(pd.Series(p1[has]).corr(pd.Series(p2[has]), method="spearman"))
            why = (
                ""
                if np.isfinite(rho)
                else sf.no_value(sf.VALUE_NOT_FINITE, "a constant peak")
            )
        else:
            rho = np.nan
            why = (
                _no_cell_why(reasons)
                if not has.any()
                else sf.no_value(sf.VALUE_NOT_FINITE, "fewer than three cells")
            )
        rows.append(
            _value_row(
                named | {"cells": "all"}, "peak_rank_correlation", rho, counts, why
            )
        )
    return pd.DataFrame(rows)


# --- When the responding cells' peaks fall -------------------------------------------


def peak_time_histogram(
    peaks: pd.DataFrame,
    responding: pd.DataFrame,
    edges: np.ndarray,
    terms: Sequence[str] = KIND_KERNELS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The distribution of the responding cells' peak times, balanced over
    the animals.

    A cell has a peak time for a kernel only when it responds to it (its
    ``call`` is ``above``, ``below`` or ``both``): a cell with no response
    has a peak that is noise or a flat curve. The reduction is unit -> day
    -> animal: per day, the share of its responding cells whose peak lag
    falls in each bin and their median peak lag; an animal's shares and
    median the mean of its days' (each day once, whatever its cells); the
    histogram the mean of the animals' shares, so neither the animal nor the
    day with the most cells sets the shape. Beside it, each animal's median
    and the mean of those over the animals. A kernel held at zero at both
    ends of its window cannot peak at the ends.

    Parameters
    ----------
    peaks : pd.DataFrame
        :func:`peak_times` rows: the day's key, ``cell_id``, ``model``,
        ``settings``, ``term``, ``peak_lag_s``.
    responding : pd.DataFrame
        :func:`responding_cells` of the same fits (``call``).
    edges : np.ndarray, shape (n_bins + 1,)
        The bins' edges (s), increasing; a bin holds ``lo <= lag < hi``.
    terms : sequence of str, optional

    Returns
    -------
    hist : pd.DataFrame
        One row per term and bin: ``term``, ``lo``, ``hi``, ``share`` (the
        mean over the animals), ``n_animals``, ``n_days``, ``n_cells`` (the
        days with a responding cell with a peak, and those cells, summed
        over the animals).
    medians : pd.DataFrame
        One row per term and animal: ``term``, ``animal``,
        ``median_peak_lag_s`` (the mean of its days' medians), ``n_cells``,
        ``n_days``, and ``mean_over_animals`` (the mean of the term's animal
        medians).
    """
    keys = [
        "animal",
        "session_date",
        "epoch",
        "fit_by",
        mr.CELL,
        "model",
        "settings",
        "term",
    ]
    require_columns(peaks, [*keys, "peak_lag_s"], "the peaks")
    require_columns(responding, [*keys, "call"], "the responding cells")
    merged = peaks[[*keys, "peak_lag_s"]].merge(
        responding[[*keys, "call"]], on=keys, how="left", validate="one_to_one"
    )
    edges = np.asarray(edges, dtype=float)
    lo, hi = edges[:-1], edges[1:]
    hists, medians = [], []
    for term in terms:
        mine = merged[
            (merged["term"] == term)
            & merged["call"].isin(_SHARES["share_responding"])
            & np.isfinite(merged["peak_lag_s"].to_numpy(float))
        ]
        shares, rows = [], []
        for animal, part in mine.groupby("animal", sort=True):
            day_shares, day_medians = [], []
            for _, day in part.groupby("session_date", sort=True):
                lags = day["peak_lag_s"].to_numpy(float)
                day_shares.append(np.histogram(lags, bins=edges)[0] / lags.size)
                day_medians.append(float(np.median(lags)))
            shares.append(np.mean(day_shares, axis=0))
            rows.append(
                {
                    "term": term,
                    "animal": animal,
                    "median_peak_lag_s": float(np.mean(day_medians)),
                    "n_cells": int(len(part)),
                    "n_days": len(day_medians),
                }
            )
        mean = np.mean(shares, axis=0) if shares else np.full(lo.size, np.nan)
        hists.append(
            pd.DataFrame(
                {
                    "term": term,
                    "lo": lo,
                    "hi": hi,
                    "share": mean,
                    "n_animals": len(shares),
                    "n_days": sum(r["n_days"] for r in rows),
                    "n_cells": int(len(mine)),
                }
            )
        )
        table = pd.DataFrame(rows)
        if len(table):
            table["mean_over_animals"] = table["median_peak_lag_s"].mean()
        medians.append(table)
    return pd.concat(hists, ignore_index=True), pd.concat(medians, ignore_index=True)


# --- Simple values ---------------------------------------------------------------------


def cell_values_by_day(values: pd.DataFrame) -> pd.DataFrame:
    """Each simple value's mean over the cells of a day.

    Parameters
    ----------
    values : pd.DataFrame
        ``readings.simple_values`` (one row per cell and estimand).

    Returns
    -------
    pd.DataFrame
        One row per estimand, scale and day: the day's key, ``kind``,
        ``model``, ``settings``, ``term`` (``""``), ``cells`` (``"all"``),
        ``estimand_id``, ``scale``, ``estimate`` (the mean over the cells
        with a value, each cell once; NaN with none), the cell counts and
        ``why_no_value``. A value table of days (:func:`values_over_animals`).
    """
    require_columns(
        values,
        [*_DAY, mr.CELL, *sr.VALUE_IDENTITY_COLUMNS, *sr.VALUE_COLUMNS],
        "the cells' values",
    )
    values = values.assign(_reason=_cell_reasons(values))
    keys = [*sr.VALUE_IDENTITY_COLUMNS, *_DAY]
    rows = []
    for name, day in values.groupby(keys, sort=False, dropna=False):
        named = dict(zip(keys, name, strict=True))
        estimand, scale = named.pop("estimand_id"), named.pop("scale")
        has = day["_reason"] == ""
        reasons = day.loc[~has, "_reason"].tolist()
        counts = _cell_counts(int(has.sum()), reasons)
        mean = float(day.loc[has, "estimate"].mean()) if has.any() else np.nan
        why = "" if has.any() else _no_cell_why(reasons)
        named |= {"term": "", "cells": "all"}
        rows.append(_value_row(named, estimand, mean, counts, why, scale))
    return pd.DataFrame(rows)


# --- The cells' smoothness --------------------------------------------------------------


#: The estimands of :func:`penalty_states_by_day`.
PENALTY_STATES = (
    "share_flat",
    "log_penalty_q25",
    "log_penalty_median",
    "log_penalty_q75",
)


def penalty_states_by_day(penalties: pd.DataFrame) -> pd.DataFrame:
    """Each REML-chosen curve's smoothness over the cells of a day.

    Parameters
    ----------
    penalties : pd.DataFrame
        ``io.penalty_table`` of day fits (one row per cell and
        block).

    Returns
    -------
    pd.DataFrame
        One row per day, model, block (``term`` the block's name, the kernel
        ``k(E_x)``, a curve, the own history) and estimand
        (:data:`PENALTY_STATES`): ``share_flat`` (the share of the day's cells
        with a value whose curve is at its flat state, ``in_null_space``)
        and the 25, 50 and 75 % points of the cells' log penalties
        (``numpy.quantile``, linear), with ``n_cells`` (the cells with a
        value), ``n_cells_flat``, ``n_cells_without_value`` and per reason,
        ``choice`` and ``why_no_value``. A value table of days
        (:func:`values_over_animals`). Blocks not chosen by REML (weak and
        held penalties) are not read.

    Notes
    -----
    Under the pooled choice every cell has the day's value, so the quartiles
    are that value and the share flat is 0 or 1 (a curve flat in every cell
    of the choice).
    """
    require_columns(
        penalties,
        [
            *_DAY,
            mr.CELL,
            "kind",
            "model",
            "settings",
            "block",
            "penalty_set",
            "log_penalty",
            "in_null_space",
            "choice",
            "why_no_value",
        ],
        "a penalty table",
    )
    reml = penalties[penalties["penalty_set"] == PenaltySet.REML]
    keys = ["kind", "model", "settings", "block", *_DAY]
    rows = []
    for name, day in reml.groupby(keys, sort=False, dropna=False):
        named = dict(zip(keys, name, strict=True))
        named["term"] = named.pop("block")
        named |= {"cells": "all", "choice": ",".join(sorted(set(day["choice"])))}
        why = day["why_no_value"].fillna("").astype(str)
        has = (why == "") & np.isfinite(day["log_penalty"].to_numpy(dtype=float))
        reasons = [sf.no_value_reason(w) or sf.VALUE_NOT_FINITE for w in why[~has]]
        counts = _cell_counts(int(has.sum()), reasons)
        flat = day.loc[has, "in_null_space"].astype(bool)
        counts["n_cells_flat"] = int(flat.sum())
        lam = day.loc[has, "log_penalty"].to_numpy(dtype=float)
        no = _no_cell_why(reasons) if not has.any() else ""
        values = {
            "share_flat": float(flat.mean()) if has.any() else np.nan,
            **dict(
                zip(
                    PENALTY_STATES[1:],
                    np.quantile(lam, [0.25, 0.5, 0.75]) if lam.size else [np.nan] * 3,
                    strict=True,
                )
            ),
        }
        for estimand, value in values.items():
            rows.append(_value_row(named, estimand, value, counts, no))
    return pd.DataFrame(rows)


# --- From the days to the animals --------------------------------------------------------


def _split(table: pd.DataFrame) -> list[str]:
    """The columns of a day table that tell apart its readings (beside the
    shared identity)."""
    return [c for c in _READING_SPLIT if c in table]


def _cell_sums(table: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    counted = [c for c in _CELL_COUNTS if c in table]
    return table.groupby(by, sort=False, dropna=False)[counted].sum().reset_index()


def curves_over_animals(
    day_curves: pd.DataFrame, *, n_draws: int, seed: int
) -> pd.DataFrame:
    """Each curve of a day table over the animals:
    ``series_readings.curve_over_animals`` of each reading, a day as a day
    fit's curve, with the cells' counts summed over the days.

    Parameters
    ----------
    day_curves : pd.DataFrame
        :func:`cell_curves_by_day` or :func:`cell_sd_by_day` (or both,
        concatenated).
    n_draws, seed : int
        The bootstrap's, the same at every point and curve.

    Returns
    -------
    pd.DataFrame
        ``curve_over_animals``' columns (its ``n_units`` and
        ``n_units_without_value`` count days), ``reading``, the kernel
        labels, and the cells' counts summed over the day rows (with a value
        or not). With fewer than two animals the bands are NaN.
    """
    point = _point_column(day_curves)
    out = []
    for name, part in day_curves.groupby(_split(day_curves), sort=False):
        named = dict(zip(_split(day_curves), name, strict=True))
        found = sr.curve_over_animals(part, n_draws=n_draws, seed=seed)
        identity = [
            *sr.CURVE_IDENTITY_COLUMNS,
            *[c for c in sr.CURVE_LABEL_COLUMNS if c in part],
        ]
        found = found.merge(
            _cell_sums(part, [*identity, point]),
            on=[*identity, point],
            how="left",
            validate="one_to_one",
        )
        labels = [c for c in _KERNEL_LABELS if c in part]
        if labels:
            found = found.merge(
                part[[*identity, *labels]].drop_duplicates(),
                on=identity,
                how="left",
                validate="many_to_one",
            )
        out.append(found.assign(**named))
    return pd.concat(out, ignore_index=True)


def values_over_animals(
    day_values: pd.DataFrame, *, n_draws: int, seed: int
) -> pd.DataFrame:
    """Each value of a day table over the animals:
    ``regression.units.summarize_units`` at the day (a day as a day fit's
    value), with the days without a value counted by reason and the cells'
    counts summed over the days.

    Parameters
    ----------
    day_values : pd.DataFrame
        :func:`responding_share_by_day`, :func:`peak_times_by_day` or
        :func:`cell_values_by_day`.
    n_draws, seed : int

    Returns
    -------
    pd.DataFrame
        One row per value (``kind``, ``model``, ``settings``, ``term``,
        ``cells``, the labels, ``estimand_id``, ``scale``):
        ``summarize_units``' keys (its ``n_units`` and
        ``n_units_without_value`` count days; the days for each reason,
        ``series_readings.NO_VALUE_COUNT_COLUMNS``), the cells' counts
        summed over the days, and ``band_level`` where the table has it.
    """
    require_columns(
        day_values,
        [*_DAY, *sr.VALUE_IDENTITY_COLUMNS, *sr.VALUE_COLUMNS],
        "a value table of days",
    )
    keys = [
        *[c for c in ("kind", "model", "settings", "term", "cells") if c in day_values],
        *_curve_labels(day_values),
        "estimand_id",
        "scale",
    ]
    if day_values.duplicated([*keys, *_DAY]).any():
        raise ValueError("a day has two values of one reading")
    day_values = day_values.assign(_reason=_cell_reasons(day_values))
    rows = []
    for name, part in day_values.groupby(keys, sort=False, dropna=False):
        reasons = part.loc[part["_reason"] != "", "_reason"].tolist()
        summary = summarize_units(
            part,
            "day",
            "estimate",
            n_draws=n_draws,
            seed=seed,
            reasons=reasons,
            reason_set=tuple(sr.NO_VALUE_COUNT_COLUMNS),
        )
        counted = [c for c in _CELL_COUNTS if c in part]
        extra = {}
        if "band_level" in part:
            levels = sorted(set(part["band_level"].dropna()))
            extra["band_level"] = levels[0] if len(levels) == 1 else np.nan
        rows.append(
            {
                **dict(zip(keys, name, strict=True)),
                **summary,
                **part[counted].sum().to_dict(),
                **extra,
            }
        )
    return pd.DataFrame(rows)


def spread_of_days(day_table: pd.DataFrame) -> pd.DataFrame:
    """The spread over the days inside each animal of a day table:
    ``series_readings.spread_over_days`` of each reading (a day as a day
    fit's row), with the reading's columns (``reading``, ``term``,
    ``cells``) beside it.

    Parameters
    ----------
    day_table : pd.DataFrame
        A curve table of days (:func:`cell_curves_by_day`,
        :func:`cell_sd_by_day`) or a value table of days
        (:func:`responding_share_by_day`, :func:`peak_times_by_day`,
        :func:`cell_values_by_day`).

    Returns
    -------
    pd.DataFrame
        ``spread_over_days``' columns (per animal: ``n_days``,
        ``n_days_without_value`` and per reason, ``day_mean``, ``day_sd``,
        ``day_min``, ``day_max``) and the reading's columns.
    """
    split = _split(day_table)
    curve = any(c in day_table for c in sr.POINT_COLUMNS)
    if not curve:
        split = [c for c in split if c != "reading"]
    out = []
    for name, part in day_table.groupby(split, sort=False, dropna=False):
        named = dict(zip(split, name, strict=True))
        out.append(sr.spread_over_days(part).assign(**named))
    return pd.concat(out, ignore_index=True)


# --- A model beside its variants --------------------------------------------------------


#: The columns that name one reading of a table, where it has them (the
#: content series' ``compare_models`` keys, with this series' own).
_READING_KEYS: tuple[str, ...] = (
    *sr.UNIT_KEY_COLUMNS,
    mr.CELL,
    "kind",
    "tested",
    "settings",
    "estimand_id",
    "scale",
    "term",
    "event_set",
    "weight",
    "axis",
    "reading",
    "cells",
    *sr.POINT_COLUMNS,
)


def beside_variants(table: pd.DataFrame, model: str) -> pd.DataFrame:
    """Every reading of ``model`` beside the same reading of its variants on
    the other bases (``models.VARIANTS`` named ``"<model> on <base>"``),
    as the content series' summary puts ``joint`` beside ``joint:prev``
    (``content.summaries.compare_models``).

    Parameters
    ----------
    table : pd.DataFrame
        Any table of this module or of ``readings``, per cell,
        per day or over the animals, holding ``model`` and its variants (other
        models are ignored), with ``estimate`` and, where it has one, an
        uncertainty column (``se`` or ``sd``) and ``why_no_value``.
    model : str
        The model of ``models.MODELS``.

    Returns
    -------
    pd.DataFrame
        One row per reading of any of the models (the reading's keys that the
        table has): for each model ``m`` (``model`` and each variant in the
        table), ``estimate_<m>``, ``<se or sd>_<m>`` and ``why_no_value_<m>``
        where the table has them; for each variant ``v``, ``difference_<v>``
        (its estimate less the model's). A reading one model lacks is kept,
        NaN for that model.

    Raises
    ------
    ValueError
        If the table holds no reading of ``model`` or of a variant of it, or
        a reading twice for one model.
    """
    variants = [
        v
        for v in sorted(set(table["model"]))
        if v.startswith(f"{model} on ") and v in mpfc_models.VARIANTS
    ]
    if model not in set(table["model"]) or not variants:
        raise ValueError(f"the table does not hold {model!r} and a variant of it")
    keys = [c for c in _READING_KEYS if c in table]
    shown = [c for c in ("estimate", "se", "sd", "why_no_value") if c in table]
    out = None
    for m in (model, *variants):
        mine = table.loc[table["model"] == m, [*keys, *shown]]
        if mine.duplicated(keys).any():
            raise ValueError(f"a reading of {m} twice")
        mine = mine.rename(columns={c: f"{c}_{m}" for c in shown})
        out = (
            mine
            if out is None
            else out.merge(mine, on=keys, how="outer", validate="one_to_one")
        )
    for v in variants:
        out[f"difference_{v}"] = out[f"estimate_{v}"] - out[f"estimate_{model}"]
    return out.reset_index(drop=True)
