"""The goodness of fit of a day fit of the mPFC series.

For one model's fit of a recording day (``mpfc_series.DayFit``) and the day
it was fitted on (``mpfc_series.PreparedDay``), each cell's expected count on
each row is rebuilt from the fit (:func:`expected_counts`): the shared
columns (``DayDesign.X``: the epochs' baselines, the base terms, the
kernels), the cell's own-history columns from its observed spikes
(``mpfc_series.OwnHistory``), the offset (the log of the row's length), and
the cell's silent epochs (an epoch with no spike of the cell is left out of
its fit, ``DayFit.silent_epochs``: its rows are left out of its checks too,
counted as ``rows_not_in_fit``). The checks, per cell, with the counts each
rests on (:func:`day_checks`); nothing is judged, each table holds the
statistic, its usual band and the counts:

1. **Observed against expected in covariate cells** (:attr:`DayChecks.residuals`).
   The axes (:func:`day_axes`, :func:`own_lag_axis`), each marked
   ``in_model`` when the model has a term on it, whether it has or not, so
   that a term the model lacks is seen:

   - ``lag_<set>`` for every event set of ``mpfc_rows.EVENT_SETS``, the sets
     the model has no kernel for among them: a row's lag from the start of
     the NEAREST event of the set in its epoch whose start lies within the
     kernel's half-width of the row's center (the kernel's reach,
     ``mpfc_series.kernel_columns``; ``E_swr@lfp`` at its ripple start), in
     the cells of the kernel's reading grid (``mpfc_series.KERNEL_GRID_S``,
     each point the middle of its cell, the outer cells to +/-250 ms), and one
     cell for the rows with no event of the set in reach (``out_of_reach``).
     A row in reach of several events is in the cell of the nearest one (the
     earlier one on a tie) and counted in ``rows_near_two_or_more``;
   - the two clocks on the series' clock cells (``series_form.clock_cells``;
     the last cell holds the rows beyond the range), also split by reward
     state (``state``), as the rate series' checks split them;
   - the reward state (``series_form.STATES``), the well, the epoch;
   - ``own_last_spike_lag``: the lag (in rows of 2 ms, 1 to
     ``OwnHistory.n_lags``) since the cell's own most recent spike in the
     earlier rows of the row's piece, and one cell (``none``) for no such
     spike within reach: the own history's own axis.

   Each cell holds ``rows``, ``seconds``, ``visits``, ``observed`` and
   ``expected`` spikes, ``residual`` (observed less expected) and
   ``standardized``, the Pearson residual of the cell, ``residual /
   sqrt(expected)``, with the band +/- ``series_form.RESIDUAL_BAND``. Every
   row of the cell's fit is in one cell of each axis or counted in
   ``rows_in_no_cell`` (never moved to a neighbor cell); every cell of an
   axis is given, a cell with no row with ``rows`` 0.
2. **Calibration** (:attr:`DayChecks.calibration`): observed against expected
   in the deciles of the cell's predicted rate over its rows (each row once;
   ties merge deciles), with the observed and the predicted rate (Hz).
3. **Dispersion** (in :attr:`DayChecks.cells`): the Pearson statistic
   ``sum (y - mu)^2 / mu`` over the cell's rows against its expectation for
   a Poisson count per row, ``n_rows``, with the SD ``sqrt(sum(1 / mu + 2))``
   (``Var((y - mu)^2 / mu) = 1 / mu + 2`` for a Poisson count) and the band
   of the ratio ``pearson / n_rows`` (1 +/- 1.96 SD / ``n_rows``); and the
   rows with 2 or more spikes against the Poisson expectation ``sum(1 -
   exp(-mu) (1 + mu))``, with its SD ``sqrt(sum p (1 - p))``. Assumption:
   independent rows and ``mu`` known (the fit's edf, tens against hundreds of
   thousands of rows, is not subtracted). At 2 ms most ``mu`` are small and
   ``(y - mu)^2 / mu`` is heavy-tailed, so the normal band is approximate.
   A sorted cell has a refractory period, so at high rates it has fewer rows
   with two spikes than the Poisson count the model assumes (the cost of
   treating a 2 ms count as Poisson): the second comparison shows it.
4. **Dependence** (in :attr:`DayChecks.cells`, and per lag in
   :attr:`DayChecks.autocorrelation`): the time-rescaling test over the cell's
   rows in time order, joined end to end (the pieces and epochs, as the rate
   series joins its visits), and the autocorrelation of the Pearson
   residuals ``(y - mu) / sqrt(mu)`` at lags 1 to :data:`RESIDUAL_ACF_LAGS`
   rows, over the pairs of rows of one piece: ``mean(r_j r_{j+k}) /
   mean(r^2)``, band ``1.96 / sqrt(n_pairs)`` for independent rows, and the
   largest absolute value over the lags with its simultaneous (Sidak) band.
   What the own-history term leaves shows here.

   **The discrete-time issue and what is done about it.** A row is at risk
   over its whole length and may hold several spikes; the spikes' times
   within a row are not used. The model is a Poisson count per row whose
   mean depends on the earlier rows only: that is a point process whose
   intensity is constant over each row, ``mu_j / length``, a predictable
   intensity. Given a row's count, the spikes of such a process are uniform
   in the row. So each spike is placed at a uniform draw within its row (a
   stream seeded by the day, the cell and ``seed``), and the rescaled time of
   a spike is the summed ``mu`` of the rows before it plus its draw times
   ``mu_j``: for a correct model the rescaled spikes are a Poisson process of
   unit rate exactly, at any rate and any number of spikes per row. (The
   rate series' bins are cut at each start, so it needs no draw; the
   correction of Haslinger, Pipa and Brown 2010 is for a model of at most
   one spike per bin, which this is not.) The KS statistic of ``1 -
   exp(-interval)`` against the uniform law has the band ``1.36 / sqrt(n)``;
   the autocorrelation of the rescaled intervals on the normal scale at lags
   1 to :data:`RESCALED_ACF_LAGS`, with the bands of the rate series
   (``rate.model_checks`` is the pattern; the families do not import each
   other). What the test cannot see: a misfit within a row (the counts are
   all it reads); the draw adds its own noise to the statistic, the same
   for every model of a seed.
5. **By epoch** (:attr:`DayChecks.by_epoch`): each kernel's lag axis (a
   ``lag_<set>`` axis whose set has a kernel in the model) in each epoch of
   the day apart: the fit has one kernel for the day, so a response that
   changes over the day shows as residuals of opposite sign in the epochs.

The bands are those of a correct model with independent rows; the fit's
shrinkage, and the dependence of nearby rows (the own history, a response
that varies between events), make them approximate, and the share of cells
beyond a band for a correct model is measured in simulation (``docs/mpfc_series.md``,
"Goodness of fit"). An axis's residuals do not say which term is missing: a
missing term shows on its own axis and on the axes of covariates that go
with it.

A cell whose fit is not kept has one row in every table with
``why_no_check`` (``DayFit.why_no_value``) and NaN for every statistic.

The reductions over cells, days and animals are ``mpfc_series_statistics``'
(cell -> day -> animal): :func:`check_values` gives each cell's check
statistics and whether each lies outside its band as a value table of cells
(``cell_values_by_day``: the share of a day's cells outside a band, the mean
statistic), and :func:`residual_curves` each axis's relative residual
``observed / expected - 1`` as a curve table of cells (``cell_curves_by_day``:
the mean residual curve over a day's cells).

Choices that set what a number means (the simplest readings consistent with
the rate series' checks; an alternative is named):

- a row near several events of a set is in the cell of the nearest event
  (alternative: one entry per row and event, which breaks "every row in one
  cell");
- a cell's rows exclude the rows of its silent epochs (alternative: keep
  them with expected 0, where the Pearson residual is not defined);
- the calibration's cells are the deciles of each cell's own predicted rate
  (alternative: fixed rate cells shared by the cells);
- the population residual curve is the relative residual (alternative: the
  Pearson residual, which grows with the cell's rate).
"""

from __future__ import annotations

import zlib
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

from .. import series_form as sf
from ..series_readings import settings_id
from . import mpfc_rows as mr
from . import mpfc_series as ms

__all__ = [
    "Axis",
    "DayChecks",
    "KS_BAND_COEFFICIENT",
    "OUT_OF_REACH",
    "RESCALED_ACF_LAGS",
    "RESIDUAL_ACF_LAGS",
    "check_values",
    "day_axes",
    "day_checks",
    "expected_counts",
    "lag_cells",
    "nearest_event_lags",
    "own_lag_axis",
    "residual_curves",
    "residual_table",
    "time_rescaling",
]

#: The 95 % band of the KS statistic is ``KS_BAND_COEFFICIENT / sqrt(n)``.
KS_BAND_COEFFICIENT = 1.36
#: The lags (rescaled intervals) of the rescaled intervals' autocorrelation.
RESCALED_ACF_LAGS = 50
#: The lags (rows) of the Pearson residuals' autocorrelation: 1 to 150 ms.
RESIDUAL_ACF_LAGS = 75
#: The 95 % band of one lag of an autocorrelation is ``1.96 / sqrt(n)``.
_ONE_LAG = float(norm.ppf(0.975))


def _sidak(n_lags: int) -> float:
    """The two-sided normal quantile of the largest of ``n_lags`` independent
    normal lags at 95 % (Sidak)."""
    return float(norm.ppf(1 - (1 - 0.95 ** (1 / n_lags)) / 2))


#: The cell of a lag axis for the rows with no event of the set in reach.
OUT_OF_REACH = "out_of_reach"
#: The cell of the own-lag axis for the rows with no earlier own spike in
#: reach.
NO_OWN_SPIKE = "none"
#: The own-lag axis's name.
OWN_LAG_AXIS = "own_last_spike_lag"
#: The reward-state axis's name.
REWARD_STATE = "reward_state"
#: The epoch axis's name.
EPOCH_AXIS = "epoch_of_day"

#: The residual tables' statistic columns, NaN in a row without a check.
_CELL_COLUMNS = (
    "cell",
    "lo",
    "hi",
    "point",
    "rows",
    "seconds",
    "visits",
    "observed",
    "expected",
    "residual",
    "standardized",
    "rows_near_two_or_more",
    "rows_in_no_cell",
)


# --- The cells ---------------------------------------------------------------------


def lag_cells() -> tuple[np.ndarray, np.ndarray]:
    """The kernel's reading grid as cells (s).

    Returns
    -------
    points : np.ndarray, shape (n_points,)
        ``mpfc_series.KERNEL_GRID_S``.
    edges : np.ndarray, shape (n_points + 1,)
        The middles between the points, and +/- the kernel's half-width at
        the two ends.
    """
    points = ms.KERNEL_GRID_S
    h = ms.KERNEL_HALF_WIDTH_S
    edges = np.concatenate([[-h], (points[:-1] + points[1:]) / 2, [h]])
    return points, edges


def _row_centers(rows: pd.DataFrame) -> np.ndarray:
    return (
        rows["bin_start_s"].to_numpy(dtype=float)
        + rows["bin_end_s"].to_numpy(dtype=float)
    ) / 2


def _epoch_codes(rows: pd.DataFrame) -> tuple[list[tuple], np.ndarray]:
    codes, uniques = pd.factorize(
        pd.MultiIndex.from_frame(rows[list(SESSION_COLUMNS)].astype(str))
    )
    return [tuple(u) for u in uniques], codes.astype(np.int64)


def nearest_event_lags(
    rows: pd.DataFrame, events: pd.DataFrame, start_column: str = "event_start_s"
) -> tuple[np.ndarray, np.ndarray]:
    """Each row's lag from the nearest event of its epoch within the kernel's
    reach, and the events in reach.

    Parameters
    ----------
    rows : pd.DataFrame
        The day's rows: the session columns, ``bin_start_s``, ``bin_end_s``.
    events : pd.DataFrame
        One event set: the session columns and ``start_column``.
    start_column : str
        The events' start (``lfp_start_s`` for ``E_swr@lfp``).

    Returns
    -------
    lag : np.ndarray, shape (n_rows,)
        The row's center less the nearest start among the events of its epoch
        whose start lies strictly within ``mpfc_series.KERNEL_HALF_WIDTH_S``
        of the center (the kernel's reach); on a tie, the earlier event (a
        positive lag); NaN with none.
    n_near : np.ndarray of int, shape (n_rows,)
        The events of the set in reach of the row.
    """
    h = ms.KERNEL_HALF_WIDTH_S
    center = _row_centers(rows)
    lag = np.full(len(rows), np.nan)
    n_near = np.zeros(len(rows), dtype=np.int64)
    sessions, codes = _epoch_codes(rows)
    keys = events[list(SESSION_COLUMNS)].astype(str).itertuples(index=False)
    event_epoch = np.array(
        [sessions.index(tuple(k)) if tuple(k) in sessions else -1 for k in keys],
        dtype=np.int64,
    )
    start = events[start_column].to_numpy(dtype=float)
    for e in range(len(sessions)):
        mine = np.flatnonzero(codes == e)
        s = np.sort(start[(event_epoch == e) & np.isfinite(start)])
        if not s.size or not mine.size:
            continue
        c = center[mine]
        n_near[mine] = np.searchsorted(s, c + h, side="left") - np.searchsorted(
            s, c - h, side="right"
        )
        after = np.searchsorted(s, c, side="right")  # first start after c
        before_lag = np.where(after > 0, c - s[np.maximum(after - 1, 0)], np.inf)
        after_lag = np.where(
            after < s.size, c - s[np.minimum(after, s.size - 1)], -np.inf
        )
        nearest = np.where(before_lag <= -after_lag, before_lag, after_lag)
        lag[mine] = np.where(np.abs(nearest) < h, nearest, np.nan)
    return lag, n_near


class Axis(NamedTuple):
    """One axis of the residual tables.

    Attributes
    ----------
    name : str
    in_model : bool
        Whether the model has a term on it.
    codes : np.ndarray of int, shape (n_rows,)
        Each row's cell, -1 for none.
    labels : list of tuple
        Cell code -> ``(label, lo, hi, point)``.
    by_state : bool
        Whether the axis is also split by the reward state.
    near : np.ndarray of int or None, shape (n_rows,)
        A lag axis's events in reach of each row.
    """

    name: str
    in_model: bool
    codes: np.ndarray
    labels: list
    by_state: bool = False
    near: np.ndarray | None = None


def _start_column(event_set: str) -> str:
    return ms.KernelTerm(event_set).start_column


def day_axes(fit: ms.DayFit, prepared: ms.PreparedDay) -> list[Axis]:
    """The axes shared by the day's cells (module docstring): a lag axis per
    event set, the two clocks, the reward state, the well and the epoch, each
    with ``in_model`` from the fit's design."""
    rows = prepared.rows
    columns = fit.design.term_columns
    out = []
    points, edges = lag_cells()
    for event_set in mr.EVENT_SETS:
        events = prepared.events.get(event_set)
        if events is None:
            continue
        lag, near = nearest_event_lags(rows, events, _start_column(event_set))
        codes, labels = sf.grid_cells(
            lag, edges, points, {OUT_OF_REACH: ~np.isfinite(lag)}
        )
        out.append(
            Axis(
                f"lag_{event_set}",
                ms.kernel_key(event_set) in columns,
                codes,
                labels,
                near=near,
            )
        )
    for clock, key in ((sf.ARRIVAL, ms.ARRIVAL_KEY), (sf.LEAVING, ms.LEAVING_KEY)):
        p, e = sf.clock_cells(clock, fit.settings)
        codes, labels = sf.grid_cells(rows[clock].to_numpy(dtype=float), e, p, {})
        in_model = key in columns or (
            clock == sf.ARRIVAL and ms.REWARD_EFFECT_KEY in columns
        )
        out.append(Axis(clock, in_model, codes, labels, by_state=True))
    out.append(
        Axis(
            REWARD_STATE,
            ms.REWARD_KEY in columns or ms.REWARD_EFFECT_KEY in columns,
            *sf.category_cells(_states(rows), sf.STATES),
        )
    )
    out.append(
        Axis(
            sf.WELL,
            ms.WELL_KEY in columns,
            *sf.category_cells(rows[sf.WELL].to_numpy(), ms.WELLS),
        )
    )
    labels = ["/".join(s) for s in prepared.sessions]
    out.append(
        Axis(
            EPOCH_AXIS,
            True,
            prepared.session_index.astype(int),
            [(name, np.nan, np.nan, np.nan) for name in labels],
        )
    )
    return out


def _states(rows: pd.DataFrame) -> np.ndarray:
    return np.asarray(sf.STATES, dtype=object)[sf.state_index(rows)]


def own_lag_axis(own: ms.OwnHistory, y: np.ndarray, in_model: bool) -> Axis:
    """The lag (rows) since the cell's most recent earlier spike in the row's
    piece, 1 to ``own.n_lags`` rows, and ``none`` beyond or with none.

    Parameters
    ----------
    own : mpfc_series.OwnHistory
        The day's pieces and lags.
    y : np.ndarray, shape (n_rows,)
        The cell's counts.
    in_model : bool
    """
    n = y.size
    index = np.arange(n)
    last = np.maximum.accumulate(np.where(y > 0, index, -1))
    previous = np.r_[-1, last[:-1]]  # the last spike row before each row
    k = index - previous
    ok = (previous >= 0) & (k <= own.n_lags)
    ok[ok] = own.piece[previous[ok]] == own.piece[ok.nonzero()[0]]
    codes = np.where(ok, k - 1, own.n_lags)
    lags = np.arange(1, own.n_lags + 1)
    labels = [
        (int(j), (j - 0.5) * own.step, (j + 0.5) * own.step, j * own.step) for j in lags
    ]
    labels.append((NO_OWN_SPIKE, np.nan, np.nan, np.nan))
    return Axis(OWN_LAG_AXIS, in_model, codes.astype(int), labels)


# --- The expected counts -----------------------------------------------------------


def _cell_rows(fit: ms.DayFit, prepared: ms.PreparedDay, b: int) -> np.ndarray:
    """True for the rows of cell position ``b``'s fit (not in a silent epoch)."""
    silent = fit.silent_epochs.get(int(fit.cell_ids[b]), {})
    names = ["/".join(s) for s in prepared.sessions]
    out = np.ones(len(prepared.rows), dtype=bool)
    for name in silent:
        out &= prepared.session_index != names.index(name)
    return out


def _check_match(fit: ms.DayFit, prepared: ms.PreparedDay) -> None:
    if fit.day != prepared.day or fit.design.X.shape[0] != len(prepared.rows):
        raise ValueError(
            f"the fit is of {fit.day} on {fit.design.X.shape[0]} rows; the day "
            f"given is {prepared.day} with {len(prepared.rows)} rows"
        )
    if [tuple(s) for s in fit.sessions] != [tuple(s) for s in prepared.sessions]:
        raise ValueError("the fit's epochs are not the day's")


def expected_counts(
    fit: ms.DayFit, prepared: ms.PreparedDay, b: int
) -> tuple[np.ndarray, np.ndarray]:
    """One cell's expected count on each row, from its fit.

    Parameters
    ----------
    fit : mpfc_series.DayFit
    prepared : mpfc_series.PreparedDay
        The day the fit was made on.
    b : int
        The cell's position in ``fit.cell_ids``.

    Returns
    -------
    mu : np.ndarray, shape (n_rows,)
        ``exp(X beta_shared + own beta_own + offset)``; NaN on the rows of the
        cell's silent epochs, and on every row for a fit not kept.
    in_fit : np.ndarray of bool, shape (n_rows,)
        The rows of the cell's fit.

    Raises
    ------
    ValueError
        If the fit is not of this day, or a coefficient of a kept fit other
        than a silent epoch's baseline is not finite.
    """
    _check_match(fit, prepared)
    in_fit = _cell_rows(fit, prepared, b)
    mu = np.full(len(prepared.rows), np.nan)
    if not fit.kept[b]:
        return mu, in_fit
    d = fit.design
    beta = fit.beta[b].copy()
    silent = ~np.isfinite(beta)
    baselines = np.zeros(beta.size, dtype=bool)
    baselines[d.term_columns[ms.SESSION_KEY]] = True
    if np.any(silent & ~baselines):
        raise ValueError("a coefficient other than a silent epoch's baseline is NaN")
    beta[silent] = 0.0
    eta = d.X @ beta[: d.n_shared] + prepared.offset
    if d.n_own:
        eta = eta + prepared.own_history().columns(b) @ beta[d.n_shared :]
    mu[in_fit] = np.exp(eta[in_fit])
    return mu, in_fit


# --- The tables of one cell -----------------------------------------------------------


def residual_table(
    axis: Axis,
    y: np.ndarray,
    mu: np.ndarray,
    seconds: np.ndarray,
    visit: np.ndarray,
    where: np.ndarray,
) -> pd.DataFrame:
    """Observed against expected in every cell of one axis, over the rows
    ``where`` (the pattern: ``rate.model_checks.binned_residuals``).

    Parameters
    ----------
    axis : Axis
    y, mu, seconds : np.ndarray, shape (n_rows,)
        Observed spikes, expected spikes, row lengths (s).
    visit : np.ndarray of int, shape (n_rows,)
        Each row's visit code.
    where : np.ndarray of bool, shape (n_rows,)
        The rows counted.

    Returns
    -------
    pd.DataFrame
        One row per cell of the axis, in the axis's order: the columns of
        the residual tables from ``cell`` on (module docstring).
    """
    codes = axis.codes[where]
    n = len(axis.labels)
    inside = codes >= 0
    c = codes[inside]

    def summed(x: np.ndarray) -> np.ndarray:
        return np.bincount(c, weights=x[where][inside].astype(float), minlength=n)

    rows = np.bincount(c, minlength=n)
    observed, expected = summed(y), summed(mu)
    v = visit[where][inside]
    pairs = np.unique(c.astype(np.int64) * (int(visit.max(initial=0)) + 1) + v)
    visits = np.bincount(pairs // (int(visit.max(initial=0)) + 1), minlength=n)
    near = (
        summed((axis.near >= 2).astype(float))
        if axis.near is not None
        else np.full(n, np.nan)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        standardized = np.where(
            expected > 0, (observed - expected) / np.sqrt(expected), np.nan
        )
    return pd.DataFrame(
        {
            "cell": [str(lab[0]) for lab in axis.labels],
            "lo": [float(lab[1]) for lab in axis.labels],
            "hi": [float(lab[2]) for lab in axis.labels],
            "point": [float(lab[3]) for lab in axis.labels],
            "rows": rows,
            "seconds": summed(seconds),
            "visits": visits,
            "observed": observed,
            "expected": expected,
            "residual": observed - expected,
            "standardized": standardized,
            "rows_near_two_or_more": near,
            "rows_in_no_cell": int((~inside).sum()),
        }
    )


def _calibration_table(
    y: np.ndarray, mu: np.ndarray, seconds: np.ndarray
) -> pd.DataFrame:
    """Observed against expected in the deciles of the predicted rate."""
    rate = mu / seconds
    edges = np.unique(np.quantile(rate, np.linspace(0, 1, sf.N_QUANTILE_CELLS + 1)))
    if edges.size < 2:
        edges = np.array([edges[0], edges[0] + 1.0])
    codes = sf.cell_index(rate, edges, name="the predicted rate")
    n = edges.size - 1
    total_s = np.bincount(codes, weights=seconds, minlength=n)
    observed = np.bincount(codes, weights=y.astype(float), minlength=n)
    expected = np.bincount(codes, weights=mu, minlength=n)
    with np.errstate(divide="ignore", invalid="ignore"):
        return pd.DataFrame(
            {
                "cell": np.arange(n),
                "lo": edges[:-1],
                "hi": edges[1:],
                "rows": np.bincount(codes, minlength=n),
                "seconds": total_s,
                "observed": observed,
                "expected": expected,
                "residual": observed - expected,
                "standardized": np.where(
                    expected > 0, (observed - expected) / np.sqrt(expected), np.nan
                ),
                "observed_rate_hz": observed / total_s,
                "predicted_rate_hz": expected / total_s,
            }
        )


def time_rescaling(
    y: np.ndarray, mu: np.ndarray, piece: np.ndarray, rng: np.random.Generator
) -> dict:
    """The time-rescaling test of one cell's rows in time order, joined end to
    end, each spike at a uniform draw within its row (module docstring).

    Parameters
    ----------
    y, mu : np.ndarray, shape (n_rows,)
        Counts and expected counts of the rows, in time order.
    piece : np.ndarray of int, shape (n_rows,)
        Each row's piece (counted, and whether an interval spans pieces).
    rng : numpy.random.Generator

    Returns
    -------
    dict
        ``n_pieces``, ``n_intervals`` (the spikes), ``n_intervals_across_pieces``,
        ``ks_statistic`` (NaN below two), ``ks_band``, ``rescaled_acf_lag1`` and
        ``max_rescaled_acf`` (lags 1 to :data:`RESCALED_ACF_LAGS`; NaN below
        three), ``rescaled_acf_band``, ``max_rescaled_acf_band``.
    """
    y = np.asarray(y, dtype=np.int64)
    before = np.concatenate([[0.0], np.cumsum(mu)[:-1]])
    rows = np.repeat(np.arange(y.size), y)
    u = rng.random(rows.size)
    # each row's draws lie in [before_j, before_j + mu_j), so sorting the times
    # sorts the spikes of one row and keeps the rows' order
    times = before[rows] + u * mu[rows]
    order = np.argsort(times, kind="stable")
    times, rows = times[order], rows[order]
    interval = np.diff(np.concatenate([[0.0], times]))
    n = interval.size
    spike_piece = piece[rows]
    begins = np.concatenate([piece[:1], spike_piece[:-1]])
    out = {
        "n_pieces": int(np.unique(piece).size),
        "n_intervals": int(n),
        "n_intervals_across_pieces": int((spike_piece != begins).sum()),
        "ks_statistic": np.nan,
        "ks_band": KS_BAND_COEFFICIENT / np.sqrt(n) if n else np.nan,
        "rescaled_acf_lag1": np.nan,
        "max_rescaled_acf": np.nan,
        "rescaled_acf_band": _ONE_LAG / np.sqrt(n) if n else np.nan,
        "max_rescaled_acf_band": _sidak(RESCALED_ACF_LAGS) / np.sqrt(n)
        if n
        else np.nan,
    }
    uniform = -np.expm1(-interval)
    if n >= 2:
        s = np.sort(uniform)
        i = np.arange(1, n + 1)
        out["ks_statistic"] = float(max(np.max(i / n - s), np.max(s - (i - 1) / n)))
    if n >= 3:
        eps = np.finfo(float).eps
        z = norm.ppf(np.clip(uniform, eps, 1 - eps))
        z = z - z.mean()
        zz = float(z @ z)
        lags = [
            float(z[:-k] @ z[k:]) / zz
            for k in range(1, min(RESCALED_ACF_LAGS, n - 1) + 1)
        ]
        out["rescaled_acf_lag1"] = lags[0]
        out["max_rescaled_acf"] = float(np.max(np.abs(lags)))
    return out


def _residual_autocorrelation(r: np.ndarray, piece: np.ndarray) -> pd.DataFrame:
    """The autocorrelation of the Pearson residuals over the pairs of rows of
    one piece, lags 1 to :data:`RESIDUAL_ACF_LAGS`."""
    denominator = float(np.mean(r**2)) if r.size else np.nan
    out = []
    for k in range(1, RESIDUAL_ACF_LAGS + 1):
        same = piece[k:] == piece[:-k] if r.size > k else np.zeros(0, dtype=bool)
        n_pairs = int(same.sum())
        value = (
            float(np.mean((r[:-k] * r[k:])[same])) / denominator if n_pairs else np.nan
        )
        out.append(
            {
                "lag_rows": k,
                "lag_s": np.nan,
                "n_pairs": n_pairs,
                "acf": value,
                "band": _ONE_LAG / np.sqrt(n_pairs) if n_pairs else np.nan,
            }
        )
    return pd.DataFrame(out)


class DayChecks(NamedTuple):
    """The checks of one day fit (:func:`day_checks`).

    Every table has the day's key (``animal``, ``session_date``, ``epoch``
    empty, ``fit_by`` ``"day"``), ``cell_id``, ``kind``, ``model``,
    ``settings`` and ``why_no_check`` (empty for a checked cell; a cell
    whose fit is not kept has one row with NaN statistics).

    Attributes
    ----------
    cells : pd.DataFrame
        One row per cell: ``status``, ``n_rows`` (the rows of its fit),
        ``rows_not_in_fit`` (its silent epochs' rows), ``n_spikes``,
        ``seconds``, ``expected_spikes``; the dispersion (``pearson``,
        ``pearson_expected``, ``pearson_sd``, ``dispersion``,
        ``dispersion_band_low``, ``dispersion_band_high``,
        ``rows_two_or_more``, ``rows_two_or_more_expected``,
        ``rows_two_or_more_sd``, ``rows_two_or_more_standardized``); the
        time-rescaling test (:func:`time_rescaling`'s keys and
        ``rescaling_seed``); the residuals' autocorrelation
        (``residual_acf_lag1``, ``max_residual_acf`` over lags 1 to
        :data:`RESIDUAL_ACF_LAGS`, ``residual_acf_band`` of one lag at the
        fewest pairs, ``max_residual_acf_band``, its Sidak band).
    residuals : pd.DataFrame
        One row per cell, axis, ``state`` (``"all"``, or a reward state of a
        clock axis) and cell of the axis: ``axis``, ``in_model``, ``state``,
        the residual columns (module docstring) and ``band``.
    calibration : pd.DataFrame
        One row per cell and decile of its predicted rate.
    autocorrelation : pd.DataFrame
        One row per cell and lag (``lag_rows``, ``lag_s``): ``n_pairs``,
        ``acf``, ``band``.
    by_epoch : pd.DataFrame
        The residual columns per cell, kernel axis, ``day_epoch`` and lag cell.
    """

    cells: pd.DataFrame
    residuals: pd.DataFrame
    calibration: pd.DataFrame
    autocorrelation: pd.DataFrame
    by_epoch: pd.DataFrame


def _key(fit: ms.DayFit, b: int, why: str) -> dict:
    return {
        "animal": fit.day[0],
        "session_date": fit.day[1],
        "epoch": "",
        "fit_by": "day",
        mr.CELL: int(fit.cell_ids[b]),
        "kind": ms.KIND,
        "model": fit.model.name,
        "settings": settings_id(fit.settings),
        "why_no_check": why,
    }


def _seed(seed: int, day: tuple[str, str], cell: int) -> np.random.Generator:
    return np.random.default_rng(
        [int(seed), zlib.crc32("/".join(day).encode()), int(cell)]
    )


def _framed(key: dict, table: pd.DataFrame, **extra) -> pd.DataFrame:
    for name, value in reversed(list({**key, **extra}.items())):
        table.insert(0, name, value)
    return table


def day_checks(fit: ms.DayFit, prepared: ms.PreparedDay, *, seed: int = 0) -> DayChecks:
    """The goodness-of-fit checks of every cell of a day fit (module
    docstring).

    Parameters
    ----------
    fit : mpfc_series.DayFit
    prepared : mpfc_series.PreparedDay
        The day the fit was made on.
    seed : int
        The time-rescaling draws of cell ``c`` come from
        ``numpy.random.default_rng([seed, crc32(day), c])``.

    Returns
    -------
    DayChecks
    """
    _check_match(fit, prepared)
    rows = prepared.rows
    seconds = (rows["bin_end_s"] - rows["bin_start_s"]).to_numpy(dtype=float)
    visit = prepared.unit.astype(np.int64)
    states = _states(rows)
    shared = day_axes(fit, prepared)
    own = prepared.own_history()
    own_in_model = ms.OWN_KEY in fit.design.term_columns
    kernel_axes = [a for a in shared if a.name.startswith("lag_") and a.in_model]
    labels = ["/".join(s) for s in prepared.sessions]
    cells, residuals, calibration, acf, by_epoch = [], [], [], [], []
    for b in range(fit.cell_ids.size):
        why = "" if fit.kept[b] else fit.why_no_value(b)
        key = _key(fit, b, why)
        y = prepared.counts[:, b].astype(np.int64)
        mu, in_fit = expected_counts(fit, prepared, b)
        n_rows = int(in_fit.sum())
        base = {
            "status": fit.status[b],
            "n_rows": n_rows,
            "rows_not_in_fit": int((~in_fit).sum()),
            "n_spikes": int(y[in_fit].sum()),
            "seconds": float(seconds[in_fit].sum()),
        }
        if why:
            cells.append({**key, **base})
            for frame in (residuals, calibration, acf, by_epoch):
                frame.append(pd.DataFrame([key]))
            continue
        yy, mm, piece = y[in_fit], mu[in_fit], own.piece[in_fit]
        r = (yy - mm) / np.sqrt(mm)
        pearson = float(np.sum(r**2))
        pearson_sd = float(np.sqrt(np.sum(1.0 / mm + 2.0)))
        p2 = -np.expm1(-mm) - mm * np.exp(-mm)
        two = int((yy >= 2).sum())
        two_sd = float(np.sqrt(np.sum(p2 * (1 - p2))))
        autocorrelation = _residual_autocorrelation(r, piece)
        autocorrelation["lag_s"] = autocorrelation["lag_rows"] * own.step
        min_pairs = autocorrelation["n_pairs"].min()
        row = {
            **key,
            **base,
            "expected_spikes": float(mm.sum()),
            "pearson": pearson,
            "pearson_expected": float(n_rows),
            "pearson_sd": pearson_sd,
            "dispersion": pearson / n_rows,
            "dispersion_band_low": 1 - _ONE_LAG * pearson_sd / n_rows,
            "dispersion_band_high": 1 + _ONE_LAG * pearson_sd / n_rows,
            "rows_two_or_more": two,
            "rows_two_or_more_expected": float(p2.sum()),
            "rows_two_or_more_sd": two_sd,
            "rows_two_or_more_standardized": (two - float(p2.sum())) / two_sd
            if two_sd > 0
            else np.nan,
            **time_rescaling(yy, mm, piece, _seed(seed, fit.day, fit.cell_ids[b])),
            "rescaling_seed": int(seed),
            "residual_acf_lag1": float(autocorrelation["acf"].iloc[0]),
            "max_residual_acf": float(np.nanmax(np.abs(autocorrelation["acf"]))),
            "residual_acf_band": _ONE_LAG / np.sqrt(min_pairs) if min_pairs else np.nan,
            "max_residual_acf_band": _sidak(RESIDUAL_ACF_LAGS) / np.sqrt(min_pairs)
            if min_pairs
            else np.nan,
        }
        cells.append(row)
        acf.append(_framed(key, autocorrelation))
        axes = [*shared, own_lag_axis(own, y, own_in_model)]
        for axis in axes:
            for state in ("all", *(sf.STATES if axis.by_state else ())):
                where = in_fit & (states == state if state != "all" else True)
                if not where.any():
                    continue
                table = residual_table(axis, y, mu, seconds, visit, where)
                residuals.append(
                    _framed(
                        key, table, axis=axis.name, in_model=axis.in_model, state=state
                    )
                )
        calibration.append(_framed(key, _calibration_table(yy, mm, seconds[in_fit])))
        for axis in kernel_axes:
            for e, label in enumerate(labels):
                where = in_fit & (prepared.session_index == e)
                if not where.any():
                    continue
                table = residual_table(axis, y, mu, seconds, visit, where)
                by_epoch.append(
                    _framed(key, table, axis=axis.name, in_model=True, day_epoch=label)
                )
    residual = _concat(residuals)
    residual["band"] = sf.RESIDUAL_BAND
    epoch_table = _concat(by_epoch)
    epoch_table["band"] = sf.RESIDUAL_BAND
    return DayChecks(
        pd.DataFrame(cells),
        residual,
        _concat(calibration),
        _concat(acf),
        epoch_table,
    )


def _concat(frames: list[pd.DataFrame]) -> pd.DataFrame:
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# --- The reductions over cells ---------------------------------------------------------


#: The check statistics of :func:`check_values`: estimand id -> (the
#: statistic, its band's low and high columns of :attr:`DayChecks.cells`; a
#: band of the absolute value has no low column).
_STATISTICS: dict[str, tuple[str, str | None, str]] = {
    "dispersion": ("dispersion", "dispersion_band_low", "dispersion_band_high"),
    "ks_statistic": ("ks_statistic", None, "ks_band"),
    "max_rescaled_acf": ("max_rescaled_acf", None, "max_rescaled_acf_band"),
    "residual_acf_lag1": ("residual_acf_lag1", "_neg_acf_band", "residual_acf_band"),
    "max_residual_acf": ("max_residual_acf", None, "max_residual_acf_band"),
    "rows_two_or_more_standardized": (
        "rows_two_or_more_standardized",
        "_neg_residual_band",
        "_residual_band",
    ),
}


def check_values(checks: DayChecks) -> pd.DataFrame:
    """Each cell's check statistics and whether each lies outside its band,
    as a value table of cells (``mpfc_series_statistics.cell_values_by_day``:
    the share of a day's cells outside each band is the day's mean of the
    ``<statistic>_outside_band`` value).

    Parameters
    ----------
    checks : DayChecks
        Of one or several day fits (concatenated tables are fine).

    Returns
    -------
    pd.DataFrame
        One row per cell and estimand: the day's key, ``cell_id``, ``kind``,
        ``model``, ``settings``, ``estimand_id`` (each statistic of
        :data:`_STATISTICS` and ``<statistic>_outside_band``, 1 or 0),
        ``scale`` (``"raw"``), ``estimate`` and ``why_no_value`` (the cell's
        ``why_no_check``, or ``value not finite`` for a statistic that cannot
        be computed, as with fewer than two spikes).
    """
    table = checks.cells.copy()
    table["_neg_acf_band"] = -table.get("residual_acf_band", np.nan)
    table["_residual_band"] = sf.RESIDUAL_BAND
    table["_neg_residual_band"] = -sf.RESIDUAL_BAND
    keys = [
        "animal",
        "session_date",
        "epoch",
        "fit_by",
        mr.CELL,
        "kind",
        "model",
        "settings",
    ]
    out = []
    for _, cell in table.iterrows():
        named = {k: cell[k] for k in keys}
        for estimand, (column, low, high) in _STATISTICS.items():
            value = float(cell.get(column, np.nan))
            lo = -np.inf if low is None else float(cell.get(low, np.nan))
            hi = float(cell.get(high, np.nan))
            if cell["why_no_check"]:
                why = cell["why_no_check"]
            elif not (np.isfinite(value) and np.isfinite(hi) and not np.isnan(lo)):
                why = sf.no_value(sf.VALUE_NOT_FINITE, f"{column} or its band")
            else:
                why = ""
            outside = float(value < lo or value > hi) if not why else np.nan
            for name, estimate in (
                (estimand, value if not why else np.nan),
                (f"{estimand}_outside_band", outside),
            ):
                out.append(
                    {
                        **named,
                        "estimand_id": name,
                        "scale": "raw",
                        "estimate": estimate,
                        "why_no_value": why,
                    }
                )
    return pd.DataFrame(out)


def residual_curves(checks: DayChecks) -> pd.DataFrame:
    """Each grid axis's relative residual ``observed / expected - 1`` per cell,
    as a curve table of cells (``mpfc_series_statistics.cell_curves_by_day``:
    the mean residual curve over a day's cells; ``curves_over_animals``).

    The axes with a grid point: the lag axes (``point`` the lag, s), the
    clocks (s) and the own lag (s); the cells without a point (out of reach,
    no own spike) and the categories are left to :attr:`DayChecks.residuals`.
    A clock's split by reward state is its own curve (``term``
    ``"<axis> | <state>"``).

    Returns
    -------
    pd.DataFrame
        One row per cell, curve and point: the day's key, ``cell_id``,
        ``kind``, ``model``, ``settings``, ``term`` (the axis), ``in_model``,
        ``point``, ``estimate``, ``se`` (``1 / sqrt(expected)``, the Poisson
        SD of the ratio), ``rows``, ``observed``, ``expected`` and
        ``why_no_value`` (the cell's ``why_no_check``, or ``value not
        finite`` for a point with no row).
    """
    table = checks.residuals
    keys = [
        "animal",
        "session_date",
        "epoch",
        "fit_by",
        mr.CELL,
        "kind",
        "model",
        "settings",
    ]
    checked = table[table["why_no_check"] == ""]
    checked = checked[np.isfinite(checked["point"].to_numpy(dtype=float))]
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = checked["expected"].to_numpy(dtype=float)
        estimate = np.where(
            expected > 0,
            checked["observed"].to_numpy(dtype=float) / expected - 1,
            np.nan,
        )
        se = np.where(expected > 0, 1 / np.sqrt(expected), np.nan)
    out = checked[keys].copy()
    out["term"] = np.where(
        checked["state"] == "all",
        checked["axis"],
        checked["axis"] + " | " + checked["state"],
    )
    out["in_model"] = checked["in_model"].to_numpy()
    out["point"] = checked["point"].to_numpy(dtype=float)
    out["estimate"] = estimate
    out["se"] = se
    for c in ("rows", "observed", "expected"):
        out[c] = checked[c].to_numpy()
    out["why_no_value"] = np.where(
        np.isfinite(estimate),
        "",
        sf.no_value(sf.VALUE_NOT_FINITE, "no row in the cell"),
    )
    unchecked = table[table["why_no_check"] != ""]
    if len(unchecked):
        # a cell without a check has a row on every curve's points, with its reason
        grid = out[["term", "in_model", "point"]].drop_duplicates()
        filler = unchecked[keys + ["why_no_check"]].drop_duplicates()
        filler = filler.merge(grid, how="cross").rename(
            columns={"why_no_check": "why_no_value"}
        )
        filler[["estimate", "se", "rows", "observed", "expected"]] = np.nan
        out = pd.concat([out, filler[out.columns]], ignore_index=True)
    return out.reset_index(drop=True)
