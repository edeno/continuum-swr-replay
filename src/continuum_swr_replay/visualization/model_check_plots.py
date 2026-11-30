"""Plots of the point-process checks of a fitted event-rate model.

The numbers come from :mod:`continuum_swr_replay.analysis.replay_models.rate.model_checks`;
the bin frame and its column names are the ones that module describes.
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from non_local_detector.model_checking.sorted_spikes import plot_ks, plot_qq

from continuum_swr_replay.analysis.replay_models.rate.model_checks import (
    AUTOCORRELATION_BAND_COEFFICIENT,
    cumulative_residuals,
    isi_autocorrelation_window,
    rescaled_autocorrelation,
    rescaled_intervals,
    time_rescaling_check,
)

__all__ = ["plot_model_check_quartet", "plot_rescaled_isi_autocorrelation"]


def plot_rescaled_isi_autocorrelation(
    ax: plt.Axes, uniform: np.ndarray, lag_max: int
) -> None:
    """Scatter the rescaled-interval autocorrelation with its +/- 1.96 /
    sqrt(n) lines.

    Parameters
    ----------
    ax : plt.Axes
    uniform : np.ndarray, shape (n_intervals,)
        The uniform-scaled rescaled intervals in time order
        (``model_checks.rescaled_intervals(...)["uniform"]``).
    lag_max : int
        The largest lag shown, exclusive
        (:func:`~continuum_swr_replay.analysis.replay_models.rate.model_checks.isi_autocorrelation_window`).
    """
    autocorrelation = rescaled_autocorrelation(uniform)
    lags, values = isi_autocorrelation_window(autocorrelation, lag_max)
    ci = AUTOCORRELATION_BAND_COEFFICIENT / np.sqrt(np.size(uniform))
    ax.scatter(lags, values)
    ax.axhline(ci, linestyle="--", color="red")
    ax.axhline(-ci, linestyle="--", color="red")
    ax.set_xlabel("Lag")
    ax.set_ylabel("Autocorrelation")


def plot_model_check_quartet(
    axes: np.ndarray,
    bins: pd.DataFrame,
    *,
    order: Sequence[str],
    count: str = "count",
    expected: str = "expected_count",
    piece: str | Sequence[str] = "piece_id",
    lag_max: int = 50,
) -> None:
    """Draw the KS plot, the Q-Q plot, the rescaled-ISI autocorrelation and the
    cumulative residual of one fit's bins.

    Parameters
    ----------
    axes : np.ndarray of plt.Axes, shape (2, 2)
        KS, Q-Q (top row); autocorrelation, cumulative residual (bottom row).
    bins : pd.DataFrame, shape (n_bins, n_columns)
        One fit's bins, with the columns that ``count``, ``expected``, ``piece``
        and ``order`` name.
    order : sequence of str
        The columns that put the bins in time order.
    count, expected : str
        The names of the event-count and expected-count columns.
    piece : str or sequence of str
        The column, or the columns, that together name a bin's piece.
    lag_max : int
        The largest autocorrelation lag shown, exclusive.
    """
    named = {"order": order, "count": count, "expected": expected, "piece": piece}
    intervals = rescaled_intervals(bins, **named)
    check = time_rescaling_check(bins, **named, intervals=intervals)
    uniform = intervals["uniform"].to_numpy()
    plot_ks(uniform, ax=axes[0, 0])
    axes[0, 0].set_title(
        f"KS (stat={check['ks_statistic']:.3f}, n={check['n_intervals']})"
    )
    plot_qq(uniform, ax=axes[0, 1])
    axes[0, 1].set_title("Q-Q rescaled ISIs")
    plot_rescaled_isi_autocorrelation(axes[1, 0], uniform, lag_max=lag_max)
    axes[1, 0].set_title(f"Rescaled-ISI autocorrelation (|lag| < {lag_max})")

    # A drift of the cumulative residual over time shows structure the model
    # misses (for example a slow change over the session).
    resid = cumulative_residuals(bins, order=order, count=count, expected=expected)
    axes[1, 1].plot(np.arange(resid.size), resid, color="C3")
    axes[1, 1].axhline(0, color="0.5", ls=":")
    axes[1, 1].set_xlabel("bin index (within-session time order)")
    axes[1, 1].set_ylabel("cumulative point-process residual")
    axes[1, 1].set_title("Cumulative residual vs time (drift check)")
