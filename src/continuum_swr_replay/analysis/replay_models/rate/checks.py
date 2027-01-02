"""The goodness-of-fit checks of a fitted model of the visit rate series.

For each unit of a fit (``fit.VisitRateFit``: one model, one kind, one
record per recording day or animal) with a kept fit, the checks a reader
expects of a point-process model (the point-process math is in
:mod:`.model_checks`):

- the time-rescaling test (``model_checks.time_rescaling_check``) over the
  unit's at-risk bins in time order, a well visit as a piece;
- the residuals in cells along each covariate of the series
  (``model_checks.binned_residuals``): the observed minus the expected event
  starts in each cell, the expected count and the standardized residual.
  The covariates are those of the series' terms whether the model has the
  term or not (``in_model``), so that a term the model lacks is seen; the
  visit index, the axis of time in the session (the drift's axis); and the
  visit's well (``series_form.WELL``, a category, one cell per well);
- the influence of each well visit on the fit (``visit_influence``): its
  one-step leave-one-visit-out change, leverage and distance, and each
  term's shift in standard errors.

The fitted expected count of a bin is ``exp(linear predictor) * exposure``,
the exposure the shared risk set's at-risk seconds (:func:`fitted_bins`): the
unit's rows are those of the fit (``fit.model_rows`` and
``fit.unit_rows``, as ``fit.fit_visit_rate`` makes them), the
design is the unit's own and each session's intercept is its own copy. A
column the fit left out adds nothing, as in the fit.

The cells are the curve tables' cells where the series has a grid: the
clocks' (``series_form.clock_cells``; the reward-effect curve is on the
arrival clock, so the clock axes are also split by the three reward states,
``series_form.STATES``), the drift's (``series_form.drift_grid``), the count
curves' (``series_form.COUNT_GRID``, on the visits after the session's first
real change, with one cell for the visits before it and one for a missing
count), the recency curve's (``series_form.recency_grid_cells``, on the visits
to a well visited before, with one cell for a well not visited before) and the
history curves' lag cells (``event_history.history_cells``,
for the lag of the most recent past event of each kind, with one cell for
none within 5 s, and the classes of the number of past events). Value and
uncertainty have no grid: their cells are the deciles of the unit's visits
(each visit once) of the values the cohort gives, before the unit step fills
a missing value, so they are the same for every model, with one cell for a
missing value. The reward state and each past outcome are categories. A
value is never moved into a neighbor cell: a value below an axis's first
cell is refused (``series_form.cell_index``), and a bin with no cell on an
axis (a missing value where the axis has no cell for one) is counted in the
table's ``bins_in_no_cell``. The
axis :data:`END_IN_BIN` tells apart the bins that hold the end of an event
(of the kind modeled, of the other kind, of both). A bin's history is read at
its first at-risk instant (``risk_start_s``), so an event ongoing at the bin's
left edge whose dead time ends inside it is history of the bin at the lag of
the dead time (``visit_cohort.MIN_LAG_S``); but the kernel
is held over the bin's at-risk time, and in a bin whose at-risk time is in
two pieces the event in the middle is history only of the bins after it. A
misfit of the history in the bins where events end is seen on this axis.

Nothing is judged (no threshold): each table holds the statistic, the usual
reference band and the counts it rests on. The bands are those of a correct
model with independent bins. For a fitted correct model (simulation:
``calibrate_fitted.py``, output ``fitted_b4_200.txt``, of the 2026-11-20
regression-prototypes study of the series checks' calibration, scratch not in the
repository; 200 data sets of three
sessions of 150 visits with nothing planted, fitted with B4, binomial SEs):
the KS statistic was beyond its band in 0.005 +/- 0.005 of the data sets (the
fitted parameters make it conservative); the lag-1 autocorrelation in 0.075
+/- 0.019; the largest over lags 1 to 50 beyond its simultaneous band in
0.065 +/- 0.017 (beyond the band of one lag in 0.88). Of the residual cells,
0.036 +/- 0.002 of those on an axis the model has a term on and 0.032 +/- 0.001
of the others were beyond +/- 1.96, with a mean squared standardized
residual of 0.86 and 0.83: the cells are under-dispersed, because the fit
estimates the levels the cells sum over (each session's intercept, the
curves); the shares on different axes are not comparable. A cell with a
small expected count (11 cells under 1 in these runs) has a standardized
residual far from normal, and +/- 1.96 means little there; such cells stay,
with their counts. For history models with events drawn in continuous
time (simulation; ``docs/rate_series.md``, "Calibration of the history
models"), fitted B5 and B6 are within the KS band (0.000 to 0.005 of 200 data
sets) and the cell of the bins that hold the end of an event of the kind
modeled is centered (mean z -0.08 to -0.09); a dead time after each event's
end that the model lacks (4 ms in the project's simulator, before the design
took the dead time out) showed in that cell (mean z -1.29). A term the model lacks is seen on
its own axis and also on the axes of covariates that go with it (for
example, with self-excitation planted and fitted with B4, on the visit index
and the past outcomes as well as on the history axes, because visits with
more events differ in length and outcome): an axis's residuals do not say
which term is missing.

The residual code reads ``expected`` and ``variance`` columns only, so a
model of the kind given an event (Bernoulli) can use :func:`residual_table`
with its own probabilities and ``p (1 - p)``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.likelihoods import Poisson
from continuum_swr_replay.analysis.regression.record import FitRecord
from continuum_swr_replay.analysis.regression.sessions import SessionKey
from continuum_swr_replay.parameters import DECODE_SAMPLE_S
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

from .. import visit_influence as vi
from ..series_form import (
    N_QUANTILE_CELLS,
    category_cells,
    grid_cells,
    quantile_cells,
    recency_grid_cells,
)
from ..visit_covariates import (
    SINCE_WELL_VISIT,
    UNCERTAINTY,
    VALUE,
    VISITED_BEFORE,
)
from ..visit_design import TIME_TOLERANCE_S
from . import event_history as eh
from . import fit as rate_fit
from . import models as rate_models
from .model_checks import (
    GRID_HAZARD_KEYS,
    RESIDUAL_BAND,
    TIME_RESCALING_KEYS,
    binned_residuals,
    grid_hazard,
    time_rescaling_check,
)

__all__ = [
    "BEFORE_FILL",
    "END_IN_BIN",
    "EXPECTED",
    "N_QUANTILE_CELLS",
    "REWARD_STATE",
    "ResidualAxis",
    "SeriesChecks",
    "fitted_bins",
    "residual_axes",
    "residual_table",
    "series_checks",
]

#: The fitted expected count of a bin.
EXPECTED = "expected_count"

#: The axis of the reward state of a bin (``series_form.STATES``).
REWARD_STATE = "reward_state"


#: The axis of whether a bin holds the end of an event: ``"none"``,
#: ``"same_kind"`` (an event of the kind modeled), ``"other_kind"`` or
#: ``"both"``.
END_IN_BIN = "event_end_in_bin"
_END_CELLS = ("none", "same_kind", "other_kind", "both")

#: Each visit covariate's values as the cohort gives them, before the unit
#: step fills a missing value (only in a model that reads it): the cells are
#: made from these, the same for every model.
BEFORE_FILL = {
    VALUE: f"{VALUE}_before_fill",
    UNCERTAINTY: f"{UNCERTAINTY}_before_fill",
}

_ORDER = "_order"


class SeriesChecks(NamedTuple):
    """The checks of one fit.

    Attributes
    ----------
    time_rescaling : pd.DataFrame
        One row per unit of the fit: the unit's key, ``fit_by``, ``model``,
        ``kind``, ``status``, ``no_fit``, ``starts_not_at_risk`` (the starts
        of the unit's sessions the design does not count, from the cohort
        counts: a start with no at-risk time before it in its bin; NaN when
        the cohort lacks the count), ``why_no_check`` (empty for a checked
        unit; else why there is no check: the unit's fit is not kept, with
        its status and ``no_fit``) and every key of
        ``model_checks.TIME_RESCALING_KEYS`` and of
        ``model_checks.GRID_HAZARD_KEYS`` (NaN for a unit without a kept
        fit). The grid-hazard columns (``model_checks.grid_hazard``) say
        whether the 2 ms decode grid bites: the per-sample hazard ``q`` of
        the bins, the fitted rate of the fit's KIND times
        ``parameters.DECODE_SAMPLE_S``, its quantiles over the unit's bins and
        over its bins with a start, the factor ``(1 - exp(-q)) / q`` by which
        the expected count is too large there, and the share of the starts in
        bins with ``q`` above 0.02 and 0.1. The grid's bias is set by the
        hazard of both kinds together, ``Q``: one kind's fit sees only its
        own ``q``, so ``Q`` is the sum of the two kinds' columns, bin by bin,
        which needs both fits.
    residuals : pd.DataFrame
        One row per unit with a kept fit, axis, state and cell: the unit's
        key, ``fit_by``, ``model``, ``kind``, ``axis``, ``in_model``,
        ``state`` (``"all"``, or one of ``series_form.STATES`` on a clock
        axis), ``cell`` (the cell's label: its index on a grid, or a
        category), ``lo``, ``hi`` and ``point`` (the cell's bounds and grid
        point on the axis's own scale; NaN for a category), ``bins``,
        ``pieces`` (visits), ``at_risk_s``, ``observed``, ``expected``,
        ``residual``, ``standardized``, ``bins_in_no_cell`` (the bins of the
        unit, and of the state, that are in no cell of the axis; the same on
        each row of an axis and state) and ``band`` (+/- 1.96).
    visit_influence : pd.DataFrame
        One row per unit, well visit and term (``visit_influence``): the
        unit's key, ``fit_by``, ``model``, ``kind`` and
        ``visit_influence.COLUMNS`` (``events`` the visit's event starts,
        ``seconds`` its at-risk seconds); one row with the reason for a unit
        without a kept fit.
    """

    time_rescaling: pd.DataFrame
    residuals: pd.DataFrame
    visit_influence: pd.DataFrame


def _spec(fit: rate_fit.VisitRateFit) -> rate_models.SeriesModel:
    """The fit's model (``VisitRateFit.spec``: a model of the table, a
    question on B4, a drop-one model, any model given whole).

    Raises
    ------
    ValueError
        If the fit is not of the rate family: a fit of the kind given an event
        (``event_kind_model``) has events for rows, not at-risk bins, and its
        checks are not built.
    """
    if fit.family is not rate_fit.RATE_FAMILY:
        raise ValueError(
            f"the checks take a fit of the rate family; this fit is of the "
            f"{fit.family.name!r} family (the kind model's checks are not built)"
        )
    return fit.spec


def _check_kind(
    fit: rate_fit.VisitRateFit, cohort: Mapping[SessionKey, rate_models.CohortRows]
) -> None:
    """Refuse a cohort whose rows are not of the fit's kind.

    The cohorts of the two kinds have the same bins and the same number of
    rows (only the response differs), so the row counts cannot tell them
    apart; only the kind can.

    Raises
    ------
    ValueError
        If a session of a record of the fit has rows of another kind.
    """
    for record in fit.records:
        for key in record.session_keys:
            if cohort[key].kind != fit.kind:
                raise ValueError(
                    f"session {'/'.join(key)}: the cohort has rows of "
                    f"{cohort[key].kind!r}, the fit is of {fit.kind!r}"
                )


def _unit_sessions(
    fit: rate_fit.VisitRateFit,
    spec: rate_models.SeriesModel,
    cohort: Mapping[SessionKey, rate_models.CohortRows],
    record: FitRecord,
) -> dict[SessionKey, pd.DataFrame]:
    """The rows of each session of a record's fit, as the fit made them."""
    keys = record.session_keys
    rows = {
        key: rate_fit.model_rows(cohort[key].rows, spec, fit.settings)[0]
        for key in keys
    }
    for part in rows.values():
        for column, before in BEFORE_FILL.items():
            if column in part:
                part[before] = part[column]
    rows, _ = rate_fit.unit_rows(rows, spec, fit.settings)
    for entry, key in zip(record.sessions, keys, strict=True):
        if entry["n_rows"] != len(rows[key]):
            raise ValueError(
                f"session {'/'.join(key)}: the fit used {entry['n_rows']} of the "
                f"{len(rows[key])} rows rebuilt here; the cohort is not the one fitted"
            )
    return rows


def fitted_bins(
    fit: rate_fit.VisitRateFit, cohort: Mapping[SessionKey, rate_models.CohortRows]
) -> dict[tuple, pd.DataFrame]:
    """Each kept unit's fitted rows with their expected counts.

    Parameters
    ----------
    fit : VisitRateFit
    cohort : mapping of (animal, session_date, epoch) to CohortRows
        The rows the fit was made from (``fit.fit_visit_rate``).

    Returns
    -------
    dict
        Unit key -> pd.DataFrame, shape (n_rows, n_columns): the unit's rows
        as the fit read them, its sessions in the record's order and each
        sorted in time order (by ``bin_start_s``), with :data:`EXPECTED` (``exp(eta) * exposure``) and
        ``_order`` (the place in that order). Units without a kept fit are
        left out.

    Raises
    ------
    ValueError
        If the fit is not of the rate family, a session's rows are not of
        the fit's kind, the rows rebuilt from ``cohort`` are not the rows
        the fit used, or a coefficient is not finite and not left out by the
        fit (``design.Design.linear_predictor``).
    """
    spec = _spec(fit)
    _check_kind(fit, cohort)
    out = {}
    for record in fit.records:
        if not record.kept:
            continue
        design = fit.design_of(record)
        sessions = _unit_sessions(fit, spec, cohort, record)
        parts = []
        for key, rows in sessions.items():
            if rows.empty:
                continue
            predicted = design.linear_predictor(record, rows, key)
            eta = predicted.eta + predicted.offset
            fitted = rows.assign(**{EXPECTED: np.exp(eta)})
            parts.append(fitted.sort_values("bin_start_s", kind="stable"))
        frame = pd.concat(parts, ignore_index=True)
        frame[_ORDER] = np.arange(len(frame))
        out[record.unit_key] = frame
    return out


# --- The cells of each axis ---------------------------------------------------------


class ResidualAxis(NamedTuple):
    """One axis of the residual tables.

    Attributes
    ----------
    name : str
    in_model : bool
        Whether the model has a term on this covariate.
    codes : np.ndarray of int, shape (n_bins,)
        Each bin's cell, -1 for none.
    labels : list of tuple
        Cell code -> ``(label, lo, hi, point)``.
    by_state : bool
        Whether the axis is also split by the reward state.
    """

    name: str
    in_model: bool
    codes: np.ndarray
    labels: list
    by_state: bool = False


def _states(rows: pd.DataFrame) -> np.ndarray:
    """Each row's state name (``series_form.state_index``, checked)."""
    return np.asarray(rate_models.STATES, dtype=object)[rate_models.state_index(rows)]


def _quantile_cells(rows: pd.DataFrame, column: str) -> tuple[np.ndarray, list]:
    """``series_form.quantile_cells`` of a visit covariate: the edges from
    its values over the visits (each visit once), a cell for a missing
    value."""
    x = rows[column].to_numpy(dtype=float)
    visits = rows.drop_duplicates(["session_date", "epoch", rate_models.UNIT])[column]
    return quantile_cells(x, visits.dropna().to_numpy(dtype=float), ~np.isfinite(x))


def _last_lag(rows: pd.DataFrame, column: str) -> tuple[np.ndarray, np.ndarray]:
    """Each bin's lag (s) of its most recent past event of a kind (NaN with
    none) and its number of past events."""
    values, lengths = eh.flat(rows[column])
    last = np.full(len(rows), np.nan)
    has = lengths > 0
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    if values.size:
        last[has] = np.minimum.reduceat(values, starts[has])
    return last, lengths


def _ends_in_bins(rows: pd.DataFrame, column: str) -> np.ndarray:
    """True for a bin that holds the end of a past event of ``column``'s kind
    (strictly after its left edge, before its right edge).

    Each past event's end is its bin's first at-risk instant
    (``risk_start_s``) less its lag; one end seen from several bins is one
    end (``event_history.first_of_each_end``). So an event ongoing at a bin's
    left edge that ends inside it, with its dead time, is found from the bin
    itself (at the lag of the dead time, ``visit_cohort.MIN_LAG_S``, or more
    when another event follows it at once); an event that starts and ends
    inside a bin (its at-risk time split) is found from the bins after it; an
    event whose dead time fills the rest of its end bin (the bin has no
    at-risk time and no row) is not found. An event whose end no bin of its visit sees
    within ``visit_cohort.MAX_LAG_S`` (the visit ends first) is not found.
    """
    owner, past_end = eh.past_event_ends(rows, column)
    start = rows["bin_start_s"].to_numpy(dtype=float)
    end = rows["bin_end_s"].to_numpy(dtype=float)
    visit = pd.MultiIndex.from_frame(rows[["session_date", "epoch", rate_models.UNIT]])
    visit = visit.factorize()[0]
    held = np.zeros(len(rows), dtype=bool)
    if not owner.size:
        return held
    first = eh.first_of_each_end(visit[owner], past_end)
    ends = pd.DataFrame({"visit": visit[owner][first], "end": past_end[first]})
    for v, group in ends.groupby("visit"):
        mine = np.flatnonzero(visit == v)
        order = mine[np.argsort(start[mine], kind="stable")]
        t = group["end"].to_numpy()
        j = np.searchsorted(start[order], t, side="right") - 1
        ok = j >= 0
        bins = order[j[ok]]
        inside = (t[ok] > start[bins] + TIME_TOLERANCE_S) & (t[ok] < end[bins])
        held[bins[inside]] = True
    return held


def residual_axes(
    rows: pd.DataFrame, terms: set[str], settings: rate_models.VisitRateSettings
) -> list[ResidualAxis]:
    """The axes of the residual tables that ``rows`` can give (module
    docstring), each with ``in_model`` from ``terms`` (keys of
    ``models.TERMS``)."""
    out = []
    for column, key in (
        (rate_models.ARRIVAL, rate_models.ARRIVAL_KEY),
        (rate_models.LEAVING, rate_models.LEAVING_KEY),
    ):
        points, edges = rate_models.clock_cells(column, settings)
        x = rows[column].to_numpy(dtype=float)
        codes, labels = grid_cells(x, edges, points, {})
        out.append(ResidualAxis(column, key in terms, codes, labels, by_state=True))
    out.append(
        ResidualAxis(
            REWARD_STATE,
            rate_models.REWARD_KEY in terms,
            *category_cells(_states(rows), rate_models.STATES),
        )
    )
    grid = rate_models.drift_grid()
    x = rows[rate_models.TRIAL].to_numpy(dtype=float)
    out.append(
        ResidualAxis(
            rate_models.TRIAL,
            rate_models.DRIFT_KEY in terms,
            *grid_cells(x, np.append(grid, np.inf), grid, {}),
        )
    )
    if rate_models.WELL in rows:
        out.append(
            ResidualAxis(
                rate_models.WELL,
                rate_models.WELL_KEY in terms,
                *category_cells(rows[rate_models.WELL].to_numpy(), rate_models.WELLS),
            )
        )
    lag_term = rate_models.REWARD_HISTORY_KEY in terms
    past = [rate_models.PAST_STATES[c] for c in sorted(rate_models.PAST_STATES)]
    for column in rate_models.PAST_OUTCOME_COLUMNS:
        if column in rows:
            values = rows[column].map(rate_models.PAST_STATES).to_numpy(dtype=object)
            out.append(ResidualAxis(column, lag_term, *category_cells(values, past)))
    for column, key in (
        (VALUE, rate_models.VALUE_KEY),
        (UNCERTAINTY, rate_models.UNCERTAINTY_KEY),
    ):
        source = BEFORE_FILL[column] if BEFORE_FILL[column] in rows else column
        if source in rows:
            out.append(
                ResidualAxis(column, key in terms, *_quantile_cells(rows, source))
            )
    for key, count in rate_models.COUNT_TERMS.items():
        if count in rows and rate_models.COUNT_FLAG[count] in rows:
            x = rows[count].to_numpy(dtype=float)
            known = np.isfinite(x)
            applies = rate_models.curve_applies(rows, count)
            edges = np.asarray(rate_models.COUNT_GRID, dtype=float)
            codes, labels = grid_cells(
                np.where(known & applies, x, np.nan),
                edges,
                edges[:-1],
                {
                    rate_models.COUNT_NOT_APPLIED[count]: known & ~applies,
                    "missing": ~known,
                },
            )
            out.append(ResidualAxis(count, key in terms, codes, labels))
    if SINCE_WELL_VISIT in rows and VISITED_BEFORE in rows:
        visited = rows[VISITED_BEFORE].to_numpy(dtype=float) == 1
        trials = rows[SINCE_WELL_VISIT].to_numpy(dtype=float)
        points, edges = recency_grid_cells()
        codes, labels = grid_cells(
            np.where(visited, trials, np.nan),
            edges,
            points,
            {"never_visited": ~visited},
        )
        out.append(
            ResidualAxis(
                SINCE_WELL_VISIT, rate_models.RECENCY_KEY in terms, codes, labels
            )
        )
    points, edges = eh.history_cells(settings.history_axis_constant_s)
    for column, key in (
        (eh.SAME_KIND_LAGS, rate_models.HISTORY_SELF_KEY),
        (eh.OTHER_KIND_LAGS, rate_models.HISTORY_OTHER_KEY),
    ):
        if column not in rows:
            continue
        last, n = _last_lag(rows, column)
        codes, labels = grid_cells(last, edges, points, {"none": np.isnan(last)})
        out.append(ResidualAxis(f"last_{column}", key in terms, codes, labels))
        classes = np.minimum(n, len(eh.PAST_EVENT_CLASSES) - 1)
        out.append(
            ResidualAxis(
                f"n_{column}",
                key in terms,
                classes,
                [(c, np.nan, np.nan, np.nan) for c in eh.PAST_EVENT_CLASSES],
            )
        )
    lags = (eh.SAME_KIND_LAGS, eh.OTHER_KIND_LAGS)
    if all(c in rows for c in (*lags, "bin_end_s", "risk_start_s")):
        same, other = (_ends_in_bins(rows, c) for c in lags)
        codes = same.astype(int) + 2 * other.astype(int)
        history = {rate_models.HISTORY_SELF_KEY, rate_models.HISTORY_OTHER_KEY}
        out.append(
            ResidualAxis(
                END_IN_BIN,
                bool(history & terms),
                codes,
                [(c, np.nan, np.nan, np.nan) for c in _END_CELLS],
            )
        )
    return out


def _no_cell_row(axis: ResidualAxis, state: str, n_bins: int) -> pd.DataFrame:
    """The one row of an axis and state whose bins are all in no cell: cell
    ``""``, no bin in a cell, every bin counted in ``bins_in_no_cell``."""
    nan = np.nan
    return pd.DataFrame(
        {
            "axis": [axis.name],
            "in_model": axis.in_model,
            "state": state,
            "cell": "",
            "bins": 0,
            "pieces": 0,
            "at_risk_s": 0.0,
            "observed": 0.0,
            "expected": 0.0,
            "residual": 0.0,
            "standardized": nan,
            "bins_in_no_cell": n_bins,
            "lo": nan,
            "hi": nan,
            "point": nan,
        }
    )


def residual_table(
    rows: pd.DataFrame,
    axes: Sequence[ResidualAxis],
    *,
    count: str = rate_models.RESPONSE,
    expected: str = EXPECTED,
    variance: str | None = None,
) -> pd.DataFrame:
    """The residuals of one unit's rows along each axis.

    Parameters
    ----------
    rows : pd.DataFrame, shape (n_bins, n_columns)
        The unit's rows with ``count``, ``expected``, ``exposure`` and the
        session and visit columns.
    axes : sequence
        Each axis's cell codes (:func:`residual_axes`).
    count, expected, variance : str
        As ``model_checks.binned_residuals`` takes them.

    Returns
    -------
    pd.DataFrame
        The columns of :attr:`SeriesChecks.residuals` from ``axis`` on. A
        state of a split axis with no bin has no row; an axis and state whose
        bins are all in no cell have one row with cell ``""``, ``bins`` 0 and
        the bins in ``bins_in_no_cell``.
    """
    states = _states(rows)
    visit = pd.MultiIndex.from_frame(rows[["session_date", "epoch", rate_models.UNIT]])
    rows = rows.assign(_visit=visit.factorize()[0])
    parts = []
    for axis in axes:
        for state in ("all", *(rate_models.STATES if axis.by_state else ())):
            where = np.ones(len(rows), bool) if state == "all" else states == state
            if not where.any():
                continue
            codes = axis.codes[where]
            if (codes < 0).all():
                parts.append(_no_cell_row(axis, state, int(where.sum())))
                continue
            table = binned_residuals(
                rows[where],
                np.where(codes >= 0, codes, None),
                count=count,
                expected=expected,
                variance=variance,
                exposure=rate_models.EXPOSURE,
                piece="_visit",
            )
            labels = [axis.labels[int(c)] for c in table["cell"]]
            table["cell"] = [str(label[0]) for label in labels]
            for k, name in enumerate(("lo", "hi", "point"), start=1):
                table[name] = [float(label[k]) for label in labels]
            table.insert(0, "state", state)
            table.insert(0, "in_model", axis.in_model)
            table.insert(0, "axis", axis.name)
            parts.append(table)
    out = pd.concat(parts, ignore_index=True)
    out["band"] = RESIDUAL_BAND
    return out


def _starts_not_at_risk(
    record: FitRecord, cohort: Mapping[SessionKey, rate_models.CohortRows]
) -> float:
    """The starts of the unit's sessions that the design does not count (the
    cohort step's ``starts_not_at_risk``); NaN when a session's counts lack
    it."""
    counts = [
        cohort[key].counts.get("starts_not_at_risk") for key in record.session_keys
    ]
    return np.nan if None in counts else float(sum(counts))


def _key(record: FitRecord, fit: rate_fit.VisitRateFit) -> dict:
    return rate_models.unit_columns(record) | {"model": fit.model, "kind": fit.kind}


def _visit_influence(
    fit: rate_fit.VisitRateFit, record: FitRecord, rows: pd.DataFrame, key: dict
) -> pd.DataFrame:
    """The visit-influence table of a kept unit (``visit_influence``) on its
    fitted rows (:func:`fitted_bins`), the design rebuilt on them."""
    design = fit.design_of(record)
    keys = record.session_keys
    session = pd.MultiIndex.from_tuples(keys).get_indexer(
        pd.MultiIndex.from_frame(rows[list(SESSION_COLUMNS)])
    )
    built = design.for_sessions(keys).build(rows, session)
    y = rows[rate_models.RESPONSE].to_numpy(dtype=float)
    offset = np.zeros(len(rows)) if built.offset is None else built.offset
    return vi.visit_influence(
        Poisson(),
        design,
        record,
        built.X,
        y,
        offset,
        rows,
        y,
        key,
        seconds=rows[rate_models.EXPOSURE].to_numpy(dtype=float),
    )


def series_checks(
    fit: rate_fit.VisitRateFit, cohort: Mapping[SessionKey, rate_models.CohortRows]
) -> SeriesChecks:
    """The time-rescaling test, the residual tables and the visit influence of
    every unit of a fit.

    Parameters
    ----------
    fit : VisitRateFit
        One model's fit of one kind (``fit.fit_visit_rate``).
    cohort : mapping of (animal, session_date, epoch) to CohortRows
        The rows the fit was made from.

    Returns
    -------
    SeriesChecks
    """
    frames = fitted_bins(fit, cohort)
    terms = set(_spec(fit).terms)
    order = (_ORDER,)
    piece = ["session_date", "epoch", rate_models.UNIT]
    tests, residuals, influence = [], [], []
    for record in fit.records:
        key = _key(record, fit)
        row = {
            **key,
            "status": record.status,
            "no_fit": record.no_fit,
            "starts_not_at_risk": _starts_not_at_risk(record, cohort),
            "why_no_check": "",
        }
        rows = frames.get(record.unit_key)
        if rows is None:
            row["why_no_check"] = (
                f"fit not kept: status {record.status!r}, no_fit {record.no_fit!r}"
            )
            tests.append(
                row | dict.fromkeys((*TIME_RESCALING_KEYS, *GRID_HAZARD_KEYS), np.nan)
            )
            influence.append(vi.not_checked(key, row["why_no_check"]))
            continue
        row |= time_rescaling_check(
            rows,
            order=order,
            count=rate_models.RESPONSE,
            expected=EXPECTED,
            piece=piece,
            exposure=rate_models.EXPOSURE,
        )
        row |= grid_hazard(
            rows,
            sample_s=DECODE_SAMPLE_S,
            count=rate_models.RESPONSE,
            expected=EXPECTED,
            exposure=rate_models.EXPOSURE,
        )
        tests.append(row)
        table = residual_table(rows, residual_axes(rows, terms, fit.settings))
        for name, value in reversed(key.items()):
            table.insert(0, name, value)
        residuals.append(table)
        influence.append(_visit_influence(fit, record, rows, key))
    time_rescaling = pd.DataFrame(tests)
    columns = [*SESSION_COLUMNS, "fit_by", "model", "kind"]
    return SeriesChecks(
        time_rescaling,
        pd.concat(residuals, ignore_index=True)
        if residuals
        else pd.DataFrame(columns=[*columns, "axis"]),
        pd.concat(influence, ignore_index=True)
        if influence
        else pd.DataFrame(columns=[*columns, *vi.COLUMNS]),
    )
