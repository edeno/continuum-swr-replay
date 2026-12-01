"""Point-process checks of a fitted event-rate model, on a generic bin frame.

A fitted rate model gives each time bin an expected count of event starts. These
checks treat the event starts as a point process and ask whether the expected
counts describe it: the time-rescaling test (Brown et al. 2002), the
cumulative point-process residual, and the observed against the expected
counts in cells along a covariate. Nothing here judges a fit: each check gives
its statistic, the usual reference band and the counts it rests on.

The interface is one bin frame with one row per bin of one fit and these columns
(each name is a keyword argument):

- ``count``: the event starts in the bin (an integer >= 0).
- ``expected``: the bin's fitted expected count, ``exp(linear predictor) *
  exposure``. Give the expected count, not the rate: the integral of the
  intensity over the bin's at-risk time is the rate times the exposure.
- ``piece``: one column, or several, whose values together name a stretch of
  at-risk time (a well visit; a visit id that repeats across sessions needs
  the session columns beside it).
- ``order``: the columns that put the bins in time order (for example the
  session columns, then the bin start). After this sort the bins of each piece
  must be contiguous; a piece whose bins are not contiguous is refused (two
  pieces with one name, as a repeated id does).

**The time-rescaling test** (:func:`rescaled_intervals`,
:func:`time_rescaling_check`). The rescaled time is the running sum of the
expected counts over the bins in time order, so it runs only through at-risk
time: a bin with no at-risk time has no row, and the time between two pieces
adds nothing. The rescaled interval of an event start is the rescaled time from
the start before it (or from the frame's first bin) to the end of its own bin.
The intervals run through the end of one piece into the next. If the model is
correct, the event starts in rescaled time are a Poisson process of unit rate
over the at-risk time of all the pieces joined end to end (the time-rescaling
theorem: the at-risk indicator is known before each instant, and the
integrated intensities of the pieces are joined), so every interval is
exponential with mean 1 and ``1 - exp(-interval)`` is uniform. Joining the
pieces is what avoids censored intervals: only the tail after the frame's last
start is left out. The other form, intervals inside each piece with the
correction of Wiener (2003) for the censored ones, needs the integrated
intensity up to the piece's end on the path with no event; that path is not
observed after the next event (the event's own duration is not at risk), and
the bound read on the observed path is too small.

**The bins are short against an event, and the bin of a start is cut at it.**
The design's exposure is the bin's length less the time inside an event of
either kind and the dead time after it, so the at-risk time of the bin that
holds a start ends at the start (``visit_design.visit_timebins``). Its expected count is then the
integral of the intensity up to the start, and the running sum through that
bin is the continuous-time rescaled time of the start. Where a bin's at-risk
time starts after its left edge (``risk_start_s``, the end of the dead time
after an event ongoing there), nothing changes: the model's intensity is constant over the
bin's at-risk time, so its integral is that intensity times the at-risk
seconds (the exposure), wherever in the bin they lie. The discrete-time
correction of Haslinger, Pipa and Brown (2010, Neural Computation
22(10):2477-2506), which draws the place of a start inside a bin whose whole
length is at risk, does not apply to these bins and is not implemented. A frame
whose bins are at risk over their whole length, whatever happens in them,
needs that correction; this module does not give it.

Calibration with the true model, constant rates of both kinds (simulation:
``.claude/research/2026-11-20-regression-prototypes/rate_series_checks_calibration/``,
``calibrate_forms.py``, output ``forms_400.txt``; 400 data sets of 300 visits
per case; the share of data sets beyond the 95 % KS band, with its binomial
SE). Events drawn on the bin grid by the project's simulator: 0.045 +/- 0.010,
0.045 +/- 0.010 and 0.062 +/- 0.012 at 0.5, 1 and 4 events per s of each
kind. Events drawn in continuous time by an independent simulator: 0.050 +/-
0.011, 0.070 +/- 0.013 and 0.040 +/- 0.010. The Wiener form: 0.09 to 0.64
(bin grid) and 0.25 to 0.97 (continuous time); the Haslinger correction at
4 per s: 0.217 +/- 0.021 and 0.203 +/- 0.020. What the bin frame cannot place,
an event that ends inside the bin of its own start (its at-risk time after
the end is counted in that start's interval) and a second start in one bin
(``n_bins_with_two_or_more_starts``), is negligible in these runs: no bin with
two starts occurred, at 4 per s either. A start with no at-risk time before
it in its bin (it starts where an event's dead time ends, within 1e-5 s) is
not counted by the design (``visit_design.visit_timebins``): the at-risk time is counted
but the start is not, so a process with many starts back to back fails the
check for that reason, not for its intensity. The cohort step counts them
(``cohort_rows(...).counts["starts_not_at_risk"]``; ``series_checks`` gives
them for each unit beside the test): read the test only where they are few.

History models (simulation; the table and its scripts are in
``docs/rate_models.md``, "Calibration of the history models"): with events
drawn in continuous time at bounded settings, the true model in the model's
discrete form (the kernel at the lags read at each bin's first at-risk
instant, held over the bin) is beyond the KS band in 0.075 +/- 0.019 and
0.115 +/- 0.023 of the data sets for a kernel of 1.0 and 1.5; the excess at
1.5 comes from holding a kernel that falls within 15 ms over the bin. Fitted
B5 and B6 are within it (0.000 to 0.005).

**Residuals in cells** (:func:`binned_residuals`): for each cell of a
covariate, the observed minus the expected count, and that difference over
the square root of the summed variance of the bins (by default the expected
count, the Poisson variance; a Bernoulli model gives its own). The cells are
the caller's; a bin whose cell is missing is counted (``bins_in_no_cell``),
not put in a cell.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.signal import correlate
from scipy.stats import norm

from continuum_swr_replay.tables.columns import require_columns

__all__ = [
    "AUTOCORRELATION_BAND_COEFFICIENT",
    "GRID_HAZARD_KEYS",
    "GRID_HAZARD_LIMITS",
    "GRID_HAZARD_QUANTILES",
    "ISI_LAG_MAX",
    "KS_BAND_COEFFICIENT",
    "MAX_AUTOCORRELATION_BAND_COEFFICIENT",
    "RESIDUAL_BAND",
    "TIME_RESCALING_KEYS",
    "binned_residuals",
    "cumulative_residuals",
    "grid_hazard",
    "isi_autocorrelation_window",
    "rescaled_autocorrelation",
    "rescaled_intervals",
    "time_rescaling_check",
]

#: The 95 % band of the KS statistic is ``KS_BAND_COEFFICIENT / sqrt(n)``,
#: ``n`` the rescaled intervals.
KS_BAND_COEFFICIENT = 1.36

#: The 95 % band of one lag of the rescaled intervals' autocorrelation is
#: ``AUTOCORRELATION_BAND_COEFFICIENT / sqrt(n)``.
AUTOCORRELATION_BAND_COEFFICIENT = 1.96

#: The lags 1 to ``ISI_LAG_MAX`` of the autocorrelation that the check reads.
ISI_LAG_MAX = 50

#: The 95 % simultaneous band of the largest absolute autocorrelation over
#: lags 1 to :data:`ISI_LAG_MAX` is ``MAX_AUTOCORRELATION_BAND_COEFFICIENT /
#: sqrt(n)``: each lag's two-sided normal quantile at the Sidak level
#: ``1 - 0.95 ** (1 / ISI_LAG_MAX)``, treating the lags of independent
#: intervals as independent normals of variance ``1 / n`` (about 3.29 for 50
#: lags).
MAX_AUTOCORRELATION_BAND_COEFFICIENT = float(
    norm.ppf(1 - (1 - 0.95 ** (1 / ISI_LAG_MAX)) / 2)
)

#: The 95 % band of a standardized residual of one cell.
RESIDUAL_BAND = 1.96

#: The keys of :func:`time_rescaling_check`, in its order: a table of units
#: gives a unit with no check these keys as NaN.
#: The quantiles of the per-sample hazard that :func:`grid_hazard` gives.
GRID_HAZARD_QUANTILES: tuple[float, ...] = (0.5, 0.9, 0.99, 0.999)

#: The per-sample hazards above which :func:`grid_hazard` gives the share of
#: the starts: about 1 % and about 5 % of bias in the expected count.
GRID_HAZARD_LIMITS: tuple[float, ...] = (0.02, 0.1)


def _quantile_label(p: float) -> str:
    return "p" + f"{100 * p:g}".replace(".", "_")


#: The keys of :func:`grid_hazard`, in order.
GRID_HAZARD_KEYS: tuple[str, ...] = (
    *(
        f"{measure}_{rows}_{label}"
        for rows in ("rows", "starts")
        for label in (*map(_quantile_label, GRID_HAZARD_QUANTILES), "max")
        for measure in ("q", "factor")
    ),
    *(f"share_starts_q_above_{limit:g}" for limit in GRID_HAZARD_LIMITS),
)


def grid_hazard(
    frame: pd.DataFrame,
    *,
    sample_s: float,
    count: str = "count",
    expected: str = "expected",
    exposure: str = "exposure",
) -> dict:
    """How far the bins' expected counts are from the starts on a sample grid.

    Where starts can fall only on a grid of samples ``sample_s`` apart (the
    decode's 2 ms), a start's sample interval counts as at-risk time whole.
    At a per-sample hazard ``q`` (the bin's fitted rate, ``expected /
    exposure``, times ``sample_s``) the chance of a start in a sample is ``1 -
    exp(-q)``, while the expected count is ``q``: the expected count is too
    large by the factor ``(1 - exp(-q)) / q`` (about ``1 - q / 2``), and the
    rescaled times are quantized in steps of about ``q``, a floor under the KS
    statistic. This gives ``q`` over the bins (each bin once) and over the
    bins that hold a start, the factor at each, and the share of the starts
    in bins whose ``q`` is above each of :data:`GRID_HAZARD_LIMITS`. Nothing
    is judged and nothing is dropped.

    Parameters
    ----------
    frame : pd.DataFrame
        One fit's bins, with ``count``, ``expected`` and ``exposure`` (> 0).
    sample_s : float
        The grid's step (s).
    count, expected, exposure : str
        The columns.

    Returns
    -------
    dict
        :data:`GRID_HAZARD_KEYS`: ``q_rows_<p>`` and ``factor_rows_<p>`` at
        each quantile of :data:`GRID_HAZARD_QUANTILES` and the largest
        (``max``), the same over the bins with a start (``starts``; NaN with
        none), and ``share_starts_q_above_<limit>`` (NaN with no start).
    """
    require_columns(frame, [count, expected, exposure], "the bins (grid hazard)")
    q = frame[expected].to_numpy(dtype=float) / frame[exposure].to_numpy(dtype=float)
    q = q * sample_s
    starts = frame[count].to_numpy(dtype=float)
    out: dict = {}
    for rows, values in (("rows", q), ("starts", q[starts > 0])):
        for label, p in (
            *zip(
                map(_quantile_label, GRID_HAZARD_QUANTILES),
                GRID_HAZARD_QUANTILES,
                strict=True,
            ),
            ("max", 1.0),
        ):
            value = float(np.quantile(values, p)) if values.size else np.nan
            out[f"q_{rows}_{label}"] = value
            out[f"factor_{rows}_{label}"] = (
                float(-np.expm1(-value) / value) if value > 0 else np.nan
            )
    total = starts.sum()
    for limit in GRID_HAZARD_LIMITS:
        out[f"share_starts_q_above_{limit:g}"] = (
            float(starts[q > limit].sum() / total) if total > 0 else np.nan
        )
    return {k: out[k] for k in GRID_HAZARD_KEYS}


TIME_RESCALING_KEYS: tuple[str, ...] = (
    "n_bins",
    "n_pieces",
    "n_starts",
    "n_bins_with_two_or_more_starts",
    "at_risk_s",
    "n_intervals",
    "n_intervals_across_pieces",
    "ks_statistic",
    "ks_band",
    "isi_autocorr_lag1",
    "max_isi_autocorr",
    "autocorr_band",
    "max_autocorr_band",
    "mean_expected_count",
    "max_expected_count",
)


def _ordered(
    bins: pd.DataFrame, columns: Sequence[str], order: Sequence[str]
) -> pd.DataFrame:
    require_columns(bins, [*columns, *order], "bins (model checks)")
    return bins.sort_values(list(order), kind="stable")


def _piece_columns(piece: str | Sequence[str]) -> list[str]:
    return [piece] if isinstance(piece, str) else list(piece)


def _piece_codes(ordered: pd.DataFrame, piece: Sequence[str]) -> np.ndarray:
    """One integer per bin naming its piece, numbered in time order.

    Raises
    ------
    ValueError
        If the bins of a piece are not contiguous in ``ordered``.
    """
    codes = ordered.groupby(list(piece), sort=False).ngroup().to_numpy()
    n_runs = 1 + int(np.count_nonzero(np.diff(codes))) if codes.size else 0
    n_pieces = int(codes.max()) + 1 if codes.size else 0
    if n_runs != n_pieces:
        raise ValueError(
            f"the bins of a piece are not contiguous after the sort by the order "
            f"columns: {n_pieces} pieces named by {list(piece)} fall in {n_runs} "
            "runs (does a piece id repeat across sessions? name the session "
            "columns in piece too)"
        )
    return codes


def rescaled_intervals(
    bins: pd.DataFrame,
    *,
    order: Sequence[str],
    count: str = "count",
    expected: str = "expected_count",
    piece: str | Sequence[str] = "piece_id",
) -> pd.DataFrame:
    """The rescaled interval of each bin with a start (module docstring).

    Parameters
    ----------
    bins : pd.DataFrame, shape (n_bins, n_columns)
        One fit's bins, with the columns that ``count``, ``expected``, ``piece``
        and ``order`` name.
    order : sequence of str
        The columns that put the bins in time order.
    count, expected : str
        The names of the event-count and expected-count columns.
    piece : str or sequence of str
        The column, or the columns, that together name a bin's piece.

    Returns
    -------
    pd.DataFrame, shape (n_intervals, 4)
        One row per bin with a start, in time order: ``interval`` (the
        rescaled interval), ``uniform`` (``1 - exp(-interval)``), ``piece``
        (the piece's place in time order) and ``across_pieces`` (True when
        the interval begins in an earlier piece: at the start before it or,
        for the frame's first start, at the frame's first bin).

    Raises
    ------
    ValueError
        If an expected count is missing or below zero, or the bins of a piece
        are not contiguous.
    """
    pieces = _piece_columns(piece)
    ordered = _ordered(bins, [count, expected, *pieces], order)
    codes = _piece_codes(ordered, pieces)
    mu = ordered[expected].to_numpy(dtype=float)
    if not np.isfinite(mu).all() or (mu < 0).any():
        raise ValueError(f"{expected}: an expected count is missing or below zero")
    event = ordered[count].to_numpy() > 0
    interval = np.diff(np.concatenate([[0.0], np.cumsum(mu)[event]]))
    piece_of = codes[event]
    # the piece where each interval begins: the frame's first bin's for the
    # first, the start before it for every other
    begins = np.concatenate([codes[:1], piece_of[:-1]])
    return pd.DataFrame(
        {
            "interval": interval,
            "uniform": -np.expm1(-interval),
            "piece": piece_of,
            "across_pieces": piece_of != begins,
        }
    )


def rescaled_autocorrelation(uniform: np.ndarray) -> np.ndarray:
    """The autocorrelation of the rescaled intervals on the normal scale:
    ``Phi^-1(uniform)`` less its mean, correlated with itself. The mean is
    subtracted so that a misfit of scale alone (independent intervals that
    are not uniform) is not read as dependence.

    Parameters
    ----------
    uniform : np.ndarray, shape (n_intervals,)
        ``rescaled_intervals(...)["uniform"]``, in time order.

    Returns
    -------
    np.ndarray, shape (2 * n_intervals - 1,)
        Normalized to 1 at lag 0, which is at index ``n_intervals - 1``.
    """
    eps = np.finfo(float).eps
    z = norm.ppf(np.clip(np.asarray(uniform, dtype=float), eps, 1 - eps))
    z = z - z.mean()
    c = correlate(z, z)
    return c / c.max()


def time_rescaling_check(
    bins: pd.DataFrame,
    *,
    order: Sequence[str],
    count: str = "count",
    expected: str = "expected_count",
    piece: str | Sequence[str] = "piece_id",
    exposure: str | None = None,
    intervals: pd.DataFrame | None = None,
) -> dict:
    """The time-rescaling test of one fit, as numbers. No threshold is applied.

    Parameters
    ----------
    bins, order, count, expected, piece
        As :func:`rescaled_intervals` takes them.
    exposure : str, optional
        The at-risk seconds of each bin, summed into ``at_risk_s``.
    intervals : pd.DataFrame, optional
        ``rescaled_intervals`` of the same ``bins``, ``order``, ``count``,
        ``expected`` and ``piece``, when the caller has them already (a plot
        that also draws them); None computes them. Only their number is
        checked against the bins with a start.

    Returns
    -------
    dict
        The keys of :data:`TIME_RESCALING_KEYS`, in that order:

        - ``n_bins``, ``n_pieces``, ``n_starts`` (the count total),
          ``n_bins_with_two_or_more_starts`` and ``at_risk_s`` (NaN without
          ``exposure``).
        - ``n_intervals`` (the bins with a start, one interval each) and
          ``n_intervals_across_pieces`` (those that begin in an earlier piece).
        - ``ks_statistic``: the two-sided Kolmogorov-Smirnov statistic ``D``
          of the uniform-scaled intervals against the uniform law, ``max_i
          max(i / n - u_(i), u_(i) - (i - 1) / n)`` (NaN below two intervals);
          ``ks_band``: ``1.36 / sqrt(n_intervals)``, its 95 % band.
        - ``isi_autocorr_lag1`` (NaN below three intervals) with
          ``autocorr_band``, ``1.96 / sqrt(n_intervals)``, the band of one lag;
          ``max_isi_autocorr``, the largest absolute value over the lags 1 to
          :data:`ISI_LAG_MAX` (or fewer, below ``ISI_LAG_MAX + 1`` intervals),
          with ``max_autocorr_band``, its simultaneous band
          (:data:`MAX_AUTOCORRELATION_BAND_COEFFICIENT`), both of
          :func:`rescaled_autocorrelation`.
        - ``mean_expected_count``, ``max_expected_count``: of the bins.

    Raises
    ------
    ValueError
        As :func:`rescaled_intervals`; or if ``intervals`` are given and their
        number is not the number of bins with a start.
    """
    pieces = _piece_columns(piece)
    needed = [count, expected, *pieces, *([exposure] if exposure else [])]
    ordered = _ordered(bins, needed, order)
    counts = ordered[count].to_numpy(dtype=float)
    if intervals is None:
        intervals = rescaled_intervals(
            ordered, order=order, count=count, expected=expected, piece=piece
        )
    elif len(intervals) != int((counts > 0).sum()):
        raise ValueError(
            f"{len(intervals)} intervals given for {int((counts > 0).sum())} bins "
            "with a start: the intervals are not of these bins"
        )
    mu = ordered[expected].to_numpy(dtype=float)
    n = len(intervals)
    out: dict = {
        "n_bins": len(ordered),
        "n_pieces": int(ordered.groupby(pieces, sort=False).ngroups),
        "n_starts": int(counts.sum()),
        "n_bins_with_two_or_more_starts": int((counts >= 2).sum()),
        "at_risk_s": float(ordered[exposure].sum()) if exposure else np.nan,
        "n_intervals": n,
        "n_intervals_across_pieces": int(intervals["across_pieces"].sum()),
        "ks_statistic": np.nan,
        "ks_band": KS_BAND_COEFFICIENT / np.sqrt(n) if n else np.nan,
        "isi_autocorr_lag1": np.nan,
        "max_isi_autocorr": np.nan,
        "autocorr_band": (
            AUTOCORRELATION_BAND_COEFFICIENT / np.sqrt(n) if n else np.nan
        ),
        "max_autocorr_band": (
            MAX_AUTOCORRELATION_BAND_COEFFICIENT / np.sqrt(n) if n else np.nan
        ),
        "mean_expected_count": float(mu.mean()) if mu.size else np.nan,
        "max_expected_count": float(mu.max()) if mu.size else np.nan,
    }
    if n >= 2:
        u = np.sort(intervals["uniform"].to_numpy())
        i = np.arange(1, n + 1)
        out["ks_statistic"] = float(max(np.max(i / n - u), np.max(u - (i - 1) / n)))
    if n >= 3:
        lags = rescaled_autocorrelation(intervals["uniform"].to_numpy())[
            n : n + ISI_LAG_MAX
        ]  # lags 1, 2, ...
        out["isi_autocorr_lag1"] = float(lags[0])
        out["max_isi_autocorr"] = float(np.max(np.abs(lags)))
    return out


def cumulative_residuals(
    bins: pd.DataFrame,
    *,
    order: Sequence[str],
    count: str = "count",
    expected: str = "expected_count",
) -> np.ndarray:
    """The cumulative point-process residual over the bins in time order.

    The running sum of (event indicator - expected count). For a correct model
    it stays near zero; a drift shows structure the model does not have (for
    example a slow change over the session).

    Parameters
    ----------
    bins : pd.DataFrame, shape (n_bins, n_columns)
        One fit's bins (see the module docstring).
    order : sequence of str
        The columns that put the bins in time order.
    count, expected : str
        The names of the event-count and expected-count columns.

    Returns
    -------
    np.ndarray, shape (n_bins,)
        The residual after each bin, in the order of ``order``.
    """
    ordered = _ordered(bins, [count, expected], order)
    event = ordered[count].to_numpy() > 0
    return np.cumsum(event - ordered[expected].to_numpy(dtype=float))


def binned_residuals(
    bins: pd.DataFrame,
    cell: np.ndarray,
    *,
    count: str = "count",
    expected: str = "expected_count",
    variance: str | None = None,
    exposure: str = "exposure",
    piece: str | Sequence[str] = "piece_id",
) -> pd.DataFrame:
    """Observed against expected counts in cells of a covariate.

    Parameters
    ----------
    bins : pd.DataFrame, shape (n_bins, n_columns)
        One fit's bins, with the columns named below.
    cell : np.ndarray, shape (n_bins,)
        Each bin's cell (any sortable values of one type; a bin whose cell is
        missing is in no cell: it is counted in ``bins_in_no_cell``, not
        moved into a cell).
    count, expected : str
        The observed response and its fitted mean.
    variance : str, optional
        The fitted variance of each bin's response; None uses ``expected``
        (the Poisson variance). A Bernoulli model gives ``p (1 - p)``.
    exposure : str
        The at-risk seconds of each bin.
    piece : str or sequence of str
        The column, or columns, that name a bin's piece (a visit): counted.

    Returns
    -------
    pd.DataFrame
        One row per cell, in sorted order: ``cell``, ``bins``, ``pieces``,
        ``at_risk_s``, ``observed``, ``expected``, ``residual`` (observed less
        expected), ``standardized`` (the residual over the square root of
        the summed variance; NaN where that is 0) and ``bins_in_no_cell``.
        The reference band of ``standardized`` is
        +/- :data:`RESIDUAL_BAND` for a correct model with independent bins.
        The fit's shrinkage and the dependence of the bins of one visit make
        that band only approximate. ``bins_in_no_cell`` (the same on every
        row) is the number of bins whose cell is missing: with ``bins``
        summed over the rows, it gives every bin of the frame.

    Raises
    ------
    ValueError
        If ``cell`` does not give one value per bin, or the frame has bins
        and none of them is in a cell (the count of bins in no cell would
        have no row to go on).
    """
    pieces = _piece_columns(piece)
    var = expected if variance is None else variance
    require_columns(
        bins,
        list(dict.fromkeys([count, expected, var, exposure, *pieces])),
        "bins (binned residuals)",
    )
    cell = np.asarray(cell, dtype=object)
    if cell.shape != (len(bins),):
        raise ValueError("cell must give one value per bin")
    codes, cells = pd.factorize(cell, sort=True)  # a missing cell is -1
    keep = codes >= 0
    if len(bins) and not keep.any():
        raise ValueError(f"none of the {len(bins)} bins is in a cell")
    codes = codes[keep]
    if len(pieces) == 1:
        piece_codes = pd.factorize(bins[pieces[0]].to_numpy())[0]
    else:
        piece_codes = pd.MultiIndex.from_frame(bins[pieces]).factorize()[0]
    piece_codes = piece_codes[keep].astype(np.int64)
    n = len(cells)

    def summed(column: str) -> np.ndarray:
        values = bins[column].to_numpy(dtype=float)[keep]
        return np.bincount(codes, weights=values, minlength=n)

    pairs = np.unique(
        codes.astype(np.int64) * (piece_codes.max(initial=0) + 1) + piece_codes
    )
    observed, mean = summed(count), summed(expected)
    sd = np.sqrt(summed(var))
    residual = observed - mean
    with np.errstate(divide="ignore", invalid="ignore"):
        standardized = np.where(sd > 0, residual / sd, np.nan)
    return pd.DataFrame(
        {
            "cell": cells,
            "bins": np.bincount(codes, minlength=n),
            "pieces": np.bincount(
                pairs // (piece_codes.max(initial=0) + 1), minlength=n
            ),
            "at_risk_s": summed(exposure),
            "observed": observed,
            "expected": mean,
            "residual": residual,
            "standardized": standardized,
            "bins_in_no_cell": int(np.count_nonzero(~keep)),
        }
    )


def isi_autocorrelation_window(
    autocorrelation: np.ndarray, lag_max: int
) -> tuple[np.ndarray, np.ndarray]:
    """Lags ``-(lag_max - 1) ... lag_max - 1`` of a rescaled-interval
    autocorrelation, centered on the zero lag.

    Parameters
    ----------
    autocorrelation : np.ndarray, shape (2 * n_intervals - 1,)
        :func:`rescaled_autocorrelation`; lag 0 is at index
        ``n_intervals - 1``.
    lag_max : int
        The largest lag shown, exclusive. A value above ``n_intervals`` keeps
        every lag.

    Returns
    -------
    lags : np.ndarray, shape (2 * min(lag_max, n_intervals) - 1,)
    values : np.ndarray, shape (2 * min(lag_max, n_intervals) - 1,)
    """
    n_intervals = autocorrelation.size // 2 + 1
    half = min(lag_max, n_intervals) - 1
    lags = np.arange(-half, half + 1)
    return lags, autocorrelation[n_intervals - 1 + lags]
