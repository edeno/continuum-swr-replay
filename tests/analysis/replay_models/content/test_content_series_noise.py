"""The content series' share noise: its draw, its statistics, its calibration."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models.content import (
    content_series_noise as cn,
)

N_ARMS = 9


def _cohort(n_events: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Expected shares with one arm favored, and log-normal durations (s)
    from about 15 ms to 400 ms."""
    rng = np.random.default_rng(seed)
    eta = rng.normal(0.0, 0.7, (n_events, N_ARMS))
    eta[np.arange(n_events), rng.integers(0, 6, n_events)] += 2.0
    p = np.exp(eta) / np.exp(eta).sum(axis=1, keepdims=True)
    duration = np.clip(np.exp(rng.normal(np.log(0.06), 0.7, n_events)), 0.014, 0.6)
    return p, duration


#: pi falls from about 0.73 at 20 ms to 0.27 at 200 ms; a rises from 0.5 to 3.
KNOWN = cn.NoiseParameters(
    (np.log(0.02), np.log(0.2)), (1.0, -1.0), (np.log(0.5), np.log(3.0))
)


def test_the_number_of_bins_is_the_duration_on_the_decode_grid():
    np.testing.assert_array_equal(cn.n_bins(np.array([0.014, 0.1, 0.0021])), [7, 50, 1])


def test_pi_and_the_concentration_follow_log_length():
    duration = np.array([0.01, 0.02, np.sqrt(0.02 * 0.2), 0.2, 0.5])
    np.testing.assert_allclose(
        KNOWN.one_draw_probability(duration),
        1 / (1 + np.exp(-np.array([1.0, 1.0, 0.0, -1.0, -1.0]))),
    )
    np.testing.assert_allclose(
        KNOWN.concentration(duration), [0.5, 0.5, np.sqrt(1.5), 3.0, 3.0]
    )
    with pytest.raises(ValueError, match="increase"):
        cn.NoiseParameters((0.0, 0.0), (0.0, 0.0), (0.0, 0.0))


def test_drawn_shares_sum_to_one_and_lie_on_the_bins():
    p, duration = _cohort(400, seed=0)
    shares = cn.draw_shares(p, duration, KNOWN, np.random.default_rng(1))
    assert shares.shape == p.shape
    np.testing.assert_allclose(shares.sum(axis=1), 1.0)
    counts = shares * cn.n_bins(duration)[:, None]
    one = np.isclose(shares.max(axis=1), 1.0)
    # an event of several bins has whole counts (a one-draw event too)
    np.testing.assert_allclose(counts, np.round(counts), atol=1e-9)
    assert 0 < one.mean() < 1


def test_the_mean_share_is_the_expected_share():
    p = np.tile(
        np.array([[0.5, 0.2, 0.1, 0.05, 0.05, 0.04, 0.03, 0.02, 0.01]]), (20000, 1)
    )
    duration = np.full(20000, 0.08)
    shares = cn.draw_shares(p, duration, KNOWN, np.random.default_rng(2))
    se = shares.std(axis=0) / np.sqrt(len(shares))
    assert np.all(np.abs(shares.mean(axis=0) - p[0]) < 4 * se + 1e-12)


def test_the_statistics_by_length_are_those_of_the_shares():
    shares = np.array(
        [
            [1.0] + [0.0] * 8,
            [0.5, 0.3, 0.2] + [0.0] * 6,
            [0.9, 0.06, 0.04] + [0.0] * 6,
        ]
    )
    table = cn.concentration_statistics(shares, np.array([0.01, 0.01, 0.3]))
    first = table.iloc[0]
    assert first["n_events"] == 2
    assert first["one_arm"] == 0.5
    assert first["three_or_more"] == 0.5
    assert first["sum_of_squares"] == pytest.approx((1.0 + 0.25 + 0.09 + 0.04) / 2)
    last = table.iloc[-1]
    assert last["n_events"] == 1 and last["three_or_more"] == 0.0  # 0.04 < 5 %
    assert table["n_events"].sum() == 3


def test_a_draw_reproduces_its_seed():
    p, duration = _cohort(200, seed=3)
    a = cn.draw_shares(p, duration, KNOWN, np.random.default_rng(7))
    b = cn.draw_shares(p, duration, KNOWN, np.random.default_rng(7))
    np.testing.assert_array_equal(a, b)


def test_the_calibration_reproduces_its_statistics_on_a_simulated_cohort():
    p, duration = _cohort(8000, seed=4)
    target_shares = cn.draw_shares(p, duration, KNOWN, np.random.default_rng(5))
    target = cn.concentration_statistics(target_shares, duration)
    fitted, table = cn.calibrate_noise(p, duration, target, seed=6, n_grid=21)
    drawn = cn.draw_shares(p, duration, fitted, np.random.default_rng(8))
    redrawn = cn.concentration_statistics(drawn, duration)
    merged = target.merge(redrawn, on="length_bin", suffixes=("_target", "_drawn"))
    n = merged["n_events_target"].to_numpy()
    enough = n >= 200
    for stat in cn.STATISTICS:
        spread = np.sqrt(
            (cn.concentration_sd(target_shares, duration)[stat] ** 2)
            + cn.concentration_sd(drawn, duration)[stat] ** 2
        ).to_numpy()
        error = np.abs(merged[f"{stat}_target"] - merged[f"{stat}_drawn"]).to_numpy()
        allowed = cn.CALIBRATION_TOLERANCE + 3 * spread / np.sqrt(n)
        assert (error <= allowed)[enough].all(), (stat, error, allowed)
    assert set(table.columns) >= {"length_bin", *(f"{s}_fitted" for s in cn.STATISTICS)}
    # the known noise is found again, at the knots of the bins with events
    known_pi = KNOWN.one_draw_probability(np.exp(fitted.log_duration_knots))
    np.testing.assert_allclose(
        fitted.one_draw_probability(np.exp(fitted.log_duration_knots)),
        known_pi,
        atol=0.1,
    )


def test_the_calibrated_noise_has_both_kinds():
    assert set(cn.CALIBRATED_NOISE) == {"SWR", "No SWR"}
    for noise in cn.CALIBRATED_NOISE.values():
        assert isinstance(noise, cn.NoiseParameters)


def test_shares_that_are_not_shares_are_refused():
    p, duration = _cohort(5, seed=0)
    with pytest.raises(ValueError, match="sum to one"):
        cn.draw_shares(p * 2, duration, KNOWN, np.random.default_rng(0))
    with pytest.raises(ValueError, match="one duration per event"):
        cn.draw_shares(p, duration[:3], KNOWN, np.random.default_rng(0))


def test_the_statistics_table_has_every_bin():
    table = cn.concentration_statistics(np.eye(N_ARMS)[:2], np.array([0.01, 0.02]))
    assert list(table["length_bin"]) == list(cn.length_bin_labels())
    assert isinstance(table, pd.DataFrame)
