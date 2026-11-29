"""Plots of the point-process checks of a fitted event-rate model.

The numbers come from :mod:`continuum_swr_replay.analysis.replay_models.rate.model_checks`;
the bin frame and its column names are the ones that module describes.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.replay_models.rate.model_checks import (
    cumulative_residuals,
    isi_autocorrelation_window,
    time_rescaling,
)

if TYPE_CHECKING:
    from non_local_detector.model_checking.sorted_spikes import TimeRescaling

__all__ = ["plot_model_check_quartet", "plot_rescaled_isi_autocorrelation"]


def plot_rescaled_isi_autocorrelation(
    ax: plt.Axes, tr: TimeRescaling, lag_max: int
) -> None:
    """Scatter the rescaled-ISI autocorrelation with its +/- 1.96 / sqrt(n) lines.

    The values, the bounds and the labels are the ones non_local_detector's own
    ``plot_rescaled_ISI_autocorrelation`` draws; only the lag selection differs
    (:func:`~continuum_swr_replay.analysis.replay_models.rate.model_checks.isi_autocorrelation_window`).
    """
    autocorrelation = tr.rescaled_ISI_autocorrelation()
    lags, values = isi_autocorrelation_window(autocorrelation, lag_max)
    n_spikes = autocorrelation.size // 2 + 1
    ci = 1.96 / np.sqrt(n_spikes)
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
    tr = time_rescaling(bins, order=order, count=count, expected=expected, piece=piece)
    tr.plot_ks(ax=axes[0, 0])
    axes[0, 0].set_title(f"KS (stat={tr.ks_statistic():.3f}, n={tr.n_spikes})")
    tr.plot_qq(ax=axes[0, 1])
    axes[0, 1].set_title("Q-Q rescaled ISIs")
    # Drawn here, not by ``tr.plot_rescaled_ISI_autocorrelation``: the library's
    # lag slice is empty (LorenFrankLab/non_local_detector#64). Return to the
    # library call once #64 is fixed.
    plot_rescaled_isi_autocorrelation(axes[1, 0], tr, lag_max=lag_max)
    axes[1, 0].set_title(f"Rescaled-ISI autocorrelation (|lag| < {lag_max})")

    # A drift of the cumulative residual over time shows structure the model
    # misses (for example a slow change over the session).
    resid = cumulative_residuals(bins, order=order, count=count, expected=expected)
    axes[1, 1].plot(np.arange(resid.size), resid, color="C3")
    axes[1, 1].axhline(0, color="0.5", ls=":")
    axes[1, 1].set_xlabel("bin index (within-session time order)")
    axes[1, 1].set_ylabel("cumulative point-process residual")
    axes[1, 1].set_title("Cumulative residual vs time (drift check)")
