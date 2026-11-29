"""Point-process checks of a fitted event-rate model, on a generic bin frame.

A fitted rate model gives each time bin an expected count of event starts. These
checks treat the event starts as a point process and ask whether the expected
counts describe it: the time-rescaling test (Brown et al. 2002) and the
cumulative point-process residual. The time-rescaling math is not written here:
it comes from ``non_local_detector.model_checking.sorted_spikes``.

The interface is one bin frame with one row per bin of one fit and these columns
(each name is a keyword argument):

- ``count``: the event starts in the bin (an integer >= 0). A bin with a count
  above zero is a bin with an event; the check uses only that indicator.
- ``expected``: the bin's fitted expected count, ``exp(linear predictor) *
  exposure``. Give the expected count, not the rate. ``TimeRescaling``
  integrates the intensity with unit spacing, so the integral over a bin of
  width ``Delta`` must be ``rate * Delta``, the expected count. A bin with a
  short exposure (a stop's or a visit's last bin) then has the correct small
  weight. If you divide by the exposure, the partial bins get too much weight
  and the test fails on a correct model (on a homogeneous Poisson process the
  KS statistic was about 0.10 with the expected count and about 0.99 with the
  rate).
- ``piece``: one column, or several, whose values together name the stretch of
  time over which the intensity is integrated (a stop or a visit piece). A visit
  id that repeats across sessions needs the session columns beside it. The
  rescaled waiting times do not cross from one piece to the next.
- ``order``: the columns that put the bins in time order (for example the
  session columns, then the bin start). After this sort the bins of each piece
  must be contiguous and in time order; a piece whose bins are not contiguous is
  refused (two pieces with one name, as a repeated id does). The cumulative
  residual follows this order over the pieces, and the pieces are taken in it.

A caller with the linear predictor and the exposure makes ``expected`` from
them. A caller with several units of a fit calls a check once per unit.

The test treats a bin as one moment and uses only whether it has an event. When
a bin expects more than a few hundredths of an event, a correct model can fall
outside the band: on synthetic pieces where the true model expects 0.06 events
per bin, its KS statistic was 0.047 against a band of 0.029 (2,200 events); at
0.03 events per bin or less it was inside the band. Haslinger, Pipa and Brown
(2010, "Discrete time rescaling theorem: determining goodness of fit for
discrete time statistical models of neural spiking", Neural Computation
22(10):2477-2506) give a discrete-time correction for this bias; it is not
implemented here. ``max_expected_count`` reports the largest expected count of
a fit's bins, so that the reader can judge whether the bias matters.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from non_local_detector.model_checking.sorted_spikes import (
    TimeRescaling,
    point_process_residuals,
)

from continuum_swr_replay.tables.columns import require_columns

__all__ = [
    "cumulative_residuals",
    "isi_autocorrelation_window",
    "time_rescaling",
    "time_rescaling_check",
]

#: The 95 % band of the KS statistic is ``KS_BAND_COEFFICIENT / sqrt(n_events)``.
KS_BAND_COEFFICIENT = 1.36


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


def time_rescaling(
    bins: pd.DataFrame,
    *,
    order: Sequence[str],
    count: str = "count",
    expected: str = "expected_count",
    piece: str | Sequence[str] = "piece_id",
    adjust_for_short_trials: bool = True,
) -> TimeRescaling:
    """The time-rescaling object of one fit's bins.

    Parameters
    ----------
    bins : pd.DataFrame, shape (n_bins, n_columns)
        One fit's bins, with the columns that ``count``, ``expected``, ``piece``
        and ``order`` name (see the module docstring).
    order : sequence of str
        The columns that put the bins in time order.
    count, expected : str
        The names of the event-count and expected-count columns.
    piece : str or sequence of str
        The column, or the columns, that together name a bin's piece.
    adjust_for_short_trials : bool
        Apply the censoring correction of Wiener (2003) for short pieces and
        pieces of different lengths.

    Returns
    -------
    TimeRescaling
        ``non_local_detector``'s object, for its KS statistic, its rescaled
        waiting times and its plots.
    """
    pieces = _piece_columns(piece)
    ordered = _ordered(bins, [count, expected, *pieces], order)
    return TimeRescaling(
        conditional_intensity=ordered[expected].to_numpy(dtype=float),
        is_spike=ordered[count].to_numpy() > 0,
        trial_id=_piece_codes(ordered, pieces),
        adjust_for_short_trials=adjust_for_short_trials,
    )


def time_rescaling_check(
    bins: pd.DataFrame,
    *,
    order: Sequence[str],
    count: str = "count",
    expected: str = "expected_count",
    piece: str | Sequence[str] = "piece_id",
    adjust_for_short_trials: bool = True,
) -> dict:
    """The time-rescaling test of one fit, as numbers.

    Parameters are those of :func:`time_rescaling`.

    Returns
    -------
    dict
        - ``n_events``: the bins with an event.
        - ``ks_statistic``: the largest distance between the rescaled waiting
          times' distribution and the uniform one; NaN below two events.
        - ``ks_within_band``: ``ks_statistic < 1.36 / sqrt(n_events)`` (the 95 %
          band); False below two events.
        - ``max_isi_autocorr``: the largest absolute autocorrelation of the
          rescaled waiting times at a lag other than zero; NaN below two events
          or when there is no lag other than zero.
        - ``mean_expected_count``, ``max_expected_count``: of the bins (a check
          that a bin seldom expects more than one event); NaN with no bin.
    """
    pieces = _piece_columns(piece)
    ordered = _ordered(bins, [count, expected, *pieces], order)
    expected_count = ordered[expected].to_numpy(dtype=float)
    n_events = int((ordered[count].to_numpy() > 0).sum())
    out: dict = {
        "n_events": n_events,
        "mean_expected_count": (
            float(expected_count.mean()) if expected_count.size else np.nan
        ),
        "max_expected_count": (
            float(expected_count.max()) if expected_count.size else np.nan
        ),
        "ks_statistic": np.nan,
        "ks_within_band": False,
        "max_isi_autocorr": np.nan,
    }
    tr = time_rescaling(
        ordered,
        order=order,
        count=count,
        expected=expected,
        piece=piece,
        adjust_for_short_trials=adjust_for_short_trials,
    )
    if n_events < 2:
        return out

    # The library rescales the waiting times piece by piece each time its KS
    # statistic or its autocorrelation asks for them; rescale once and let both
    # read the copy (the autocorrelation changes its array in place).
    rescaled = tr.uniform_rescaled_ISIs()
    tr.uniform_rescaled_ISIs = lambda: rescaled.copy()
    ks = float(tr.ks_statistic())
    out["ks_statistic"] = ks
    out["ks_within_band"] = bool(ks < KS_BAND_COEFFICIENT / np.sqrt(n_events))

    isi_ac = tr.rescaled_ISI_autocorrelation()
    if isi_ac.size > 1:
        center = isi_ac.size // 2  # the zero lag (1 by construction)
        off_center = np.delete(np.abs(isi_ac), center)
        out["max_isi_autocorr"] = float(off_center.max())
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
    return np.asarray(
        point_process_residuals(
            ordered[expected].to_numpy(dtype=float), ordered[count].to_numpy() > 0
        )
    )


def isi_autocorrelation_window(
    autocorrelation: np.ndarray, lag_max: int
) -> tuple[np.ndarray, np.ndarray]:
    """Lags ``-(lag_max - 1) ... lag_max - 1`` of a rescaled-ISI autocorrelation.

    ``non_local_detector``'s own lag slice is empty
    (LorenFrankLab/non_local_detector#64); this one is centered on the zero lag.

    Parameters
    ----------
    autocorrelation : np.ndarray, shape (2 * n_spikes - 1,)
        ``TimeRescaling.rescaled_ISI_autocorrelation()``; lag 0 is at index
        ``n_spikes - 1``.
    lag_max : int
        The largest lag shown, exclusive. A value above ``n_spikes`` keeps every
        lag.

    Returns
    -------
    lags : np.ndarray, shape (2 * min(lag_max, n_spikes) - 1,)
    values : np.ndarray, shape (2 * min(lag_max, n_spikes) - 1,)
    """
    n_spikes = autocorrelation.size // 2 + 1
    half = min(lag_max, n_spikes) - 1
    lags = np.arange(-half, half + 1)
    return lags, autocorrelation[n_spikes - 1 + lags]
