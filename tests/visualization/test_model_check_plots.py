"""The plots of the point-process checks of a fitted rate model."""

from __future__ import annotations

import numpy as np
import pandas as pd

from continuum_swr_replay.visualization.model_check_plots import (
    plot_model_check_quartet,
    plot_rescaled_isi_autocorrelation,
)


def test_the_isi_autocorrelation_panel_draws_its_points_and_the_bounds():
    import matplotlib.pyplot as plt
    from non_local_detector.model_checking.sorted_spikes import TimeRescaling

    rng = np.random.default_rng(3)
    rate = np.full(4000, 0.05)
    is_spike = rng.random(rate.size) < rate
    trial_id = np.repeat(np.arange(40), 100)
    tr = TimeRescaling(rate, is_spike, trial_id, adjust_for_short_trials=True)
    autocorrelation = tr.rescaled_ISI_autocorrelation()
    n_spikes = autocorrelation.size // 2 + 1
    assert n_spikes > 50

    fig, ax = plt.subplots()
    plot_rescaled_isi_autocorrelation(ax, tr, lag_max=50)
    offsets = ax.collections[0].get_offsets()
    bounds = sorted(line.get_ydata()[0] for line in ax.lines)
    plt.close(fig)

    assert offsets.shape == (2 * 50 - 1, 2)
    np.testing.assert_array_equal(offsets[:, 0], np.arange(-49, 50))
    np.testing.assert_allclose(
        offsets[:, 1], autocorrelation[n_spikes - 1 - 49 : n_spikes + 49]
    )
    ci = 1.96 / np.sqrt(n_spikes)
    np.testing.assert_allclose(bounds, [-ci, ci])


def test_the_quartet_draws_four_panels_and_the_residual_in_time_order():
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(4)
    n_pieces, n_bins = 30, 50
    expected = np.full(n_pieces * n_bins, 0.05)
    bins = pd.DataFrame(
        {
            "stop_id": np.repeat(np.arange(n_pieces), n_bins),
            "binj": np.tile(np.arange(n_bins), n_pieces),
            "count": rng.poisson(expected),
            "expected_count": expected,
        }
    )
    fig, axes = plt.subplots(2, 2)
    plot_model_check_quartet(
        axes, bins.iloc[::-1], order=("stop_id", "binj"), piece="stop_id"
    )
    residual = axes[1, 1].lines[0].get_ydata()
    titles = [ax.get_title() for ax in axes.ravel()]
    plt.close(fig)

    assert titles[0].startswith("KS (stat=")
    assert f"n={int((bins['count'] > 0).sum())}" in titles[0]
    assert titles[2] == "Rescaled-ISI autocorrelation (|lag| < 50)"
    np.testing.assert_allclose(
        residual, np.cumsum((bins["count"] > 0) - bins["expected_count"])
    )
