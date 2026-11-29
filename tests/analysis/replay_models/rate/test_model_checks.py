"""The point-process checks of a fitted rate model, on synthetic bin frames."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models.rate.model_checks import (
    cumulative_residuals,
    isi_autocorrelation_window,
    time_rescaling,
    time_rescaling_check,
)

ORDER = ("piece_id", "bin_start_s")


def _bins(
    *, n_pieces: int = 400, n_bins: int = 200, bin_s: float = 0.015, seed: int = 0
) -> pd.DataFrame:
    """Pieces of ``n_bins`` bins; the last bin of each piece is a third of a bin.

    Every second piece has a rate four times the others' (``fast``: 2 against 0.5
    events per second, so a bin expects at most 0.03 events). ``mu`` is the true
    expected count of the bin, the rate times the exposure; ``count`` is drawn
    from a Poisson with that mean.
    """
    rng = np.random.default_rng(seed)
    piece = np.repeat(np.arange(n_pieces), n_bins)
    binj = np.tile(np.arange(n_bins), n_pieces)
    exposure = np.where(binj == n_bins - 1, bin_s / 3, bin_s)
    fast = piece % 2 == 1
    rate = np.where(fast, 2.0, 0.5)  # events per second
    mu = rate * exposure
    return pd.DataFrame(
        {
            "piece_id": piece,
            "bin_start_s": 100.0 * piece + binj * bin_s,
            "exposure": exposure,
            "fast": fast,
            "mu": mu,
            "count": rng.poisson(mu),
        }
    )


def _constant_rate_fit(bins: pd.DataFrame) -> pd.Series:
    """The expected counts of a model with one rate for every bin (the maximum
    likelihood rate: events over exposure)."""
    return bins["exposure"] * bins["count"].sum() / bins["exposure"].sum()


def _two_rate_fit(bins: pd.DataFrame) -> pd.Series:
    """The expected counts of a model with one rate for each value of ``fast``."""
    by_kind = bins.groupby("fast")
    rate = by_kind["count"].sum() / by_kind["exposure"].sum()
    return bins["exposure"] * bins["fast"].map(rate)


def test_a_correct_model_passes():
    bins = _bins()
    for expected in (bins["mu"], _two_rate_fit(bins)):
        check = time_rescaling_check(bins.assign(expected_count=expected), order=ORDER)
        assert check["n_events"] == int((bins["count"] > 0).sum())
        assert check["n_events"] > 500
        assert check["ks_within_band"] is True
        assert check["ks_statistic"] < 1.36 / np.sqrt(check["n_events"])


def test_a_model_that_misses_a_planted_term_fails():
    """The rate of every second piece is four times the others'; a model with one
    rate for all bins misses that term and fails, the model with it passes."""
    bins = _bins()
    missing = time_rescaling_check(
        bins.assign(expected_count=_constant_rate_fit(bins)), order=ORDER
    )
    full = time_rescaling_check(
        bins.assign(expected_count=_two_rate_fit(bins)), order=ORDER
    )
    assert missing["ks_within_band"] is False
    assert missing["ks_statistic"] > 1.5 * 1.36 / np.sqrt(missing["n_events"])
    assert full["ks_within_band"] is True
    assert missing["ks_statistic"] > 2 * full["ks_statistic"]


def test_the_integrand_is_the_expected_count_not_the_rate():
    """With the rate in place of the expected count, a correct model fails."""
    bins = _bins()
    as_rate = time_rescaling_check(
        bins.assign(expected_count=bins["mu"] / bins["exposure"]), order=ORDER
    )
    assert as_rate["ks_within_band"] is False
    assert as_rate["ks_statistic"] > 0.5


def test_the_result_does_not_depend_on_the_row_order():
    bins = _bins(n_pieces=40).assign(expected_count=lambda b: b["mu"])
    shuffled = bins.sample(frac=1.0, random_state=3)
    assert time_rescaling_check(shuffled, order=ORDER) == time_rescaling_check(
        bins, order=ORDER
    )


def test_the_check_names_its_columns():
    bins = _bins(n_pieces=40)
    renamed = bins.rename(
        columns={"count": "n_start", "mu": "fitted", "piece_id": "visit_id"}
    )
    a = time_rescaling_check(bins.assign(expected_count=bins["mu"]), order=ORDER)
    b = time_rescaling_check(
        renamed,
        order=("visit_id", "bin_start_s"),
        count="n_start",
        expected="fitted",
        piece="visit_id",
    )
    assert a == b


def test_the_expected_counts_summary_by_hand():
    bins = pd.DataFrame(
        {
            "piece_id": [0, 0, 1],
            "bin_start_s": [0.0, 0.015, 5.0],
            "count": [0, 1, 0],
            "expected_count": [0.1, 0.3, 0.2],
        }
    )
    check = time_rescaling_check(bins, order=ORDER)
    assert check["n_events"] == 1
    assert check["mean_expected_count"] == pytest.approx(0.2)
    assert check["max_expected_count"] == pytest.approx(0.3)
    # below two events there is no test
    assert np.isnan(check["ks_statistic"])
    assert check["ks_within_band"] is False
    assert np.isnan(check["max_isi_autocorr"])


def test_a_missing_column_is_refused():
    bins = _bins(n_pieces=4)
    with pytest.raises(ValueError, match="expected_count"):
        time_rescaling_check(bins, order=ORDER)


def test_the_cumulative_residual_by_hand():
    """The running sum of (event indicator - expected count) in time order; a bin
    with two events counts once."""
    bins = pd.DataFrame(
        {
            "piece_id": [1, 0, 0, 1],
            "bin_start_s": [10.0, 0.015, 0.0, 10.015],
            "count": [2, 1, 0, 0],
            "expected_count": [0.5, 0.25, 0.25, 0.5],
        }
    )
    # time order: (0, 0.0) 0 - 0.25; (0, 0.015) 1 - 0.25; (1, 10.0) 1 - 0.5;
    # (1, 10.015) 0 - 0.5
    np.testing.assert_allclose(
        cumulative_residuals(bins, order=ORDER), [-0.25, 0.5, 1.0, 0.5]
    )


def test_the_cumulative_residual_of_a_missed_term_drifts():
    """Pieces in time order: the first half slow, the second half fast. A
    constant rate leaves a residual that falls, then rises, far from zero."""
    bins = _bins()
    bins["fast"] = bins["piece_id"] >= bins["piece_id"].max() / 2
    bins["mu"] = np.where(bins["fast"], 2.0, 0.5) * bins["exposure"]
    bins["count"] = np.random.default_rng(1).poisson(bins["mu"])
    missing = cumulative_residuals(
        bins.assign(expected_count=_constant_rate_fit(bins)), order=ORDER
    )
    full = cumulative_residuals(
        bins.assign(expected_count=_two_rate_fit(bins)), order=ORDER
    )
    assert np.abs(missing).max() > 5 * np.abs(full).max()


def test_time_rescaling_gives_the_library_object_in_time_order():
    bins = _bins(n_pieces=6).assign(expected_count=lambda b: b["mu"])
    tr = time_rescaling(bins.iloc[::-1], order=ORDER)
    np.testing.assert_array_equal(tr.conditional_intensity, bins["mu"].to_numpy())
    np.testing.assert_array_equal(tr.trial_id, bins["piece_id"].to_numpy())
    assert tr.adjust_for_short_trials is True


def _symmetric_autocorrelation(n_spikes: int) -> np.ndarray:
    """A normalized autocorrelation of length ``2 * n_spikes - 1``."""
    from scipy.signal import correlate

    values = np.random.default_rng(2).normal(size=n_spikes)
    c = correlate(values, values)
    return c / c.max()


@pytest.mark.parametrize(
    ("n_spikes", "lag_max"), [(100, 50), (100, 3), (60, 60), (30, 50)]
)
def test_the_isi_autocorrelation_window_is_centered_on_the_zero_lag(n_spikes, lag_max):
    """non_local_detector#64: ``slice(-lag_max + 1, lag_max)`` is empty for every
    ``lag_max <= n_spikes`` because its start counts from the end of the array and
    its stop from the start."""
    autocorrelation = _symmetric_autocorrelation(n_spikes)
    assert autocorrelation.size == 2 * n_spikes - 1

    lags, values = isi_autocorrelation_window(autocorrelation, lag_max)

    half = min(lag_max, n_spikes) - 1
    assert lags.size == values.size == 2 * half + 1
    np.testing.assert_array_equal(lags, np.arange(-half, half + 1))
    # lag 0 is the autocorrelation's maximum, 1.0, at index n_spikes - 1
    assert values[lags == 0] == pytest.approx(1.0)
    np.testing.assert_array_equal(values, autocorrelation[n_spikes - 1 + lags])
    np.testing.assert_allclose(values, values[::-1])
