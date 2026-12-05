"""The point-process checks of a fitted rate model, on synthetic bin frames."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models.rate.model_checks import (
    GRID_HAZARD_KEYS,
    TIME_RESCALING_KEYS,
    binned_residuals,
    cumulative_residuals,
    grid_hazard,
    isi_autocorrelation_window,
    rescaled_autocorrelation,
    rescaled_intervals,
    time_rescaling_check,
)
from tests.support._event_history_simulation import (
    Planted,
    simulate_session,
    simulated_cohort,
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


def test_the_rescaled_intervals_by_hand_with_short_exposure_and_two_visits():
    """Two visits of 15 ms bins. The bin that holds a start is at risk only
    up to it (exposure 6 and 9 ms), a bin after an event's end only after it
    (exposure 5 ms). The expected count is the rate times the exposure; the
    rescaled time is its running sum over the bins in time order, and it runs
    from the last start of visit 0 into visit 1 (the time between the visits
    is not at risk and adds nothing)."""
    bins = pd.DataFrame(
        {
            "session": ["s"] * 6,
            "visit": [0, 0, 0, 0, 1, 1],
            "bin_start_s": [1.0, 1.015, 1.1, 1.115, 9.0, 9.015],
            "exposure": [0.015, 0.006, 0.005, 0.009, 0.015, 0.015],
            "rate": [10.0, 20.0, 10.0, 30.0, 20.0, 10.0],
            "count": [0, 1, 0, 1, 0, 1],
        }
    )
    bins["expected_count"] = bins["rate"] * bins["exposure"]
    # running sum: 0.15, 0.27, 0.32, 0.59, 0.89, 1.04
    order = ("session", "visit", "bin_start_s")
    out = rescaled_intervals(bins.iloc[::-1], order=order, piece=("session", "visit"))
    np.testing.assert_allclose(out["interval"], [0.27, 0.32, 0.45])
    np.testing.assert_allclose(
        out["uniform"], 1 - np.exp(-np.array([0.27, 0.32, 0.45]))
    )
    assert out["across_pieces"].tolist() == [False, False, True]
    assert out["piece"].tolist() == [0, 0, 1]
    check = time_rescaling_check(
        bins, order=order, piece=("session", "visit"), exposure="exposure"
    )
    assert check["n_intervals"] == 3
    assert check["n_intervals_across_pieces"] == 1
    assert check["n_pieces"] == 2
    assert check["at_risk_s"] == pytest.approx(0.065)


def test_a_correct_model_passes():
    bins = _bins()
    for expected in (bins["mu"], _two_rate_fit(bins)):
        check = time_rescaling_check(bins.assign(expected_count=expected), order=ORDER)
        assert check["n_intervals"] == int((bins["count"] > 0).sum())
        assert check["n_intervals"] > 500
        assert check["ks_band"] == pytest.approx(1.36 / np.sqrt(check["n_intervals"]))
        assert check["ks_statistic"] < check["ks_band"]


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
    assert missing["ks_statistic"] > 1.5 * missing["ks_band"]
    assert full["ks_statistic"] < full["ks_band"]
    assert missing["ks_statistic"] > 2 * full["ks_statistic"]


def test_the_integrand_is_the_expected_count_not_the_rate():
    """With the rate in place of the expected count, a correct model fails."""
    bins = _bins()
    as_rate = time_rescaling_check(
        bins.assign(expected_count=bins["mu"] / bins["exposure"]), order=ORDER
    )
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
    assert check["n_intervals"] == 1
    assert check["mean_expected_count"] == pytest.approx(0.2)
    assert check["max_expected_count"] == pytest.approx(0.3)
    # below two intervals there is no test
    assert np.isnan(check["ks_statistic"])
    assert np.isnan(check["max_isi_autocorr"])
    assert np.isnan(check["at_risk_s"])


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


def _two_sessions_that_reuse_visit_ids() -> pd.DataFrame:
    """Two sessions whose visits are numbered 0, 1, 2 in each."""
    frames = []
    for session in (1, 2):
        bins = _bins(n_pieces=3, n_bins=50, seed=session)
        frames.append(bins.assign(session=session, visit_id=bins["piece_id"]))
    return pd.concat(frames, ignore_index=True).assign(expected_count=lambda b: b["mu"])


def test_a_piece_id_that_repeats_across_sessions_is_refused():
    """Sorted by session, then visit, the bins of visit 0 of session 1 and of
    session 2 are not contiguous: one piece column cannot tell them apart."""
    bins = _two_sessions_that_reuse_visit_ids()
    with pytest.raises(ValueError, match="contiguous"):
        time_rescaling_check(
            bins, order=("session", "visit_id", "bin_start_s"), piece="visit_id"
        )


def test_several_piece_columns_name_one_piece():
    bins = _two_sessions_that_reuse_visit_ids()
    unique = bins.assign(piece_id=bins["session"] * 100 + bins["visit_id"])
    by_columns = time_rescaling_check(
        bins,
        order=("session", "visit_id", "bin_start_s"),
        piece=("session", "visit_id"),
    )
    by_one_id = time_rescaling_check(
        unique, order=("session", "visit_id", "bin_start_s"), piece="piece_id"
    )
    assert by_columns == by_one_id
    assert by_columns["n_intervals"] == int((bins["count"] > 0).sum())


def test_the_isi_autocorrelation_reads_lags_one_to_fifty():
    """The check's lag-1 value and largest absolute value over lags 1 to 50
    are those of the normal-scale autocorrelation, by hand (the zero lag, 1
    by construction, is left out)."""
    from scipy.stats import norm

    count = np.zeros(300, dtype=int)
    count[::7] = 1
    bins = pd.DataFrame(
        {
            "piece_id": np.repeat(np.arange(3), 100),
            "bin_start_s": np.arange(300, dtype=float),
            "count": count,
            "expected_count": np.random.default_rng(0).uniform(0.05, 0.3, 300),
        }
    )
    check = time_rescaling_check(bins, order=ORDER)
    u = rescaled_intervals(bins, order=ORDER)["uniform"].to_numpy()
    z = norm.ppf(u)
    z = z - z.mean()
    c = np.correlate(z, z, mode="full")
    c = c / c.max()
    n = u.size
    np.testing.assert_allclose(rescaled_autocorrelation(u), c, atol=1e-12)
    assert check["isi_autocorr_lag1"] == pytest.approx(c[n])
    assert check["max_isi_autocorr"] == pytest.approx(np.abs(c[n : n + 50]).max())
    assert check["autocorr_band"] == pytest.approx(1.96 / np.sqrt(n))
    # the band of the largest of 50 lags: each lag at 1 - 0.05 / 50 / 2 ...
    z50 = norm.ppf(1 - (1 - 0.95 ** (1 / 50)) / 2)
    assert check["max_autocorr_band"] == pytest.approx(z50 / np.sqrt(n))


def _lag_statistics(u: np.ndarray) -> tuple[float, float, float, float]:
    """The check's lag statistics of uniform-scaled intervals given directly
    (one piece, one bin per interval with the interval as its expected
    count)."""
    tau = -np.log1p(-u)
    bins = pd.DataFrame(
        {
            "piece_id": 0,
            "bin_start_s": np.arange(tau.size, dtype=float),
            "count": 1,
            "expected_count": tau,
        }
    )
    c = time_rescaling_check(bins, order=ORDER)
    return (
        c["isi_autocorr_lag1"],
        c["autocorr_band"],
        c["max_isi_autocorr"],
        c["max_autocorr_band"],
    )


def test_a_scale_misfit_with_independent_intervals_gives_no_lag_one_excess():
    """Simulation, 400 data sets of 1,000 independent intervals that are
    exponential with mean 1, rescaled by a rate off by 1.5 (the model's
    intervals are the true ones over 1.5): the intervals are not uniform but
    they are independent, so the lag-1 autocorrelation is beyond its band in
    about 5 % of data sets (the mean is subtracted before the correlation)."""
    rng = np.random.default_rng(11)
    beyond = 0
    for _ in range(400):
        u = -np.expm1(-rng.exponential(size=1000) / 1.5)
        lag1, band, _, _ = _lag_statistics(u)
        beyond += abs(lag1) > band
    assert beyond / 400 < 0.09


def test_the_largest_autocorrelation_is_beyond_its_band_at_about_the_nominal_share():
    """Simulation, 400 data sets of 1,000 independent uniform intervals: the
    largest absolute autocorrelation over lags 1 to 50 is beyond its
    simultaneous band in about 5 % of data sets (and beyond the band of one
    lag in most of them)."""
    rng = np.random.default_rng(12)
    beyond, beyond_one_lag = 0, 0
    for _ in range(400):
        _, band, largest, simultaneous = _lag_statistics(rng.uniform(size=1000))
        beyond += largest > simultaneous
        beyond_one_lag += largest > band
    assert 0.01 < beyond / 400 < 0.09
    assert beyond_one_lag / 400 > 0.5


# --- The rescaled intervals on the series' bins ---------------------------------


def test_a_bin_with_two_starts_is_one_interval_and_counted():
    bins = pd.DataFrame(
        {
            "piece_id": [0, 0, 0],
            "bin_start_s": [0.0, 0.015, 0.03],
            "count": [0, 2, 1],
            "expected_count": [0.1, 0.2, 0.3],
        }
    )
    check = time_rescaling_check(bins, order=ORDER)
    assert check["n_starts"] == 3
    assert check["n_intervals"] == 2
    assert check["n_bins_with_two_or_more_starts"] == 1


def test_a_negative_or_missing_expected_count_is_refused():
    bins = pd.DataFrame(
        {"piece_id": [0, 0], "bin_start_s": [0.0, 1.0], "count": [1, 1]}
    )
    for bad in ([0.1, -0.1], [0.1, np.nan]):
        with pytest.raises(ValueError, match="expected"):
            rescaled_intervals(bins.assign(expected_count=bad), order=ORDER)


def _series_bins(seed: int, rate: float = 1.0, self_kernel=None) -> pd.DataFrame:
    """One simulated session through the real cohort step (SWR rows), with
    the true expected count of each bin: the planted rate times the
    exposure, the self-excitation summed over the bin's past events."""
    from continuum_swr_replay.analysis.replay_models.rate import event_history as eh

    planted = Planted(
        log_rate={"SWR": np.log(rate), "No SWR": np.log(rate)},
        self_kernel={} if self_kernel is None else {"SWR": self_kernel},
    )
    session = simulate_session(
        ("a", "d", "e"), n_visits=300, seed=seed, planted=planted
    )
    rows = simulated_cohort([session], "SWR")[session.key].rows
    eta = np.full(len(rows), np.log(rate))
    if self_kernel is not None:
        lags, lengths = eh.flat(rows[eh.SAME_KIND_LAGS])
        owner = np.repeat(np.arange(len(rows)), lengths)
        eta += np.bincount(owner, weights=self_kernel(lags), minlength=len(rows))
    return rows.assign(expected_count=np.exp(eta) * rows["exposure"])


SERIES_ORDER = ("bin_start_s",)


def test_the_true_intensity_passes_on_the_series_bins():
    """Simulation: one data set of 300 visits whose events are drawn forward
    with a shared risk set; with the true expected counts the KS statistic is
    inside its band."""
    rows = _series_bins(seed=0)
    check = time_rescaling_check(
        rows, order=SERIES_ORDER, piece="well_visit_id", exposure="exposure"
    )
    assert check["n_intervals"] > 500
    assert check["n_intervals_across_pieces"] > 100
    assert check["ks_statistic"] < check["ks_band"]


@pytest.mark.slow
@pytest.mark.parametrize(
    "case",
    ["1 per s", "self-excitation"],
)
def test_the_true_intensity_is_inside_the_band_at_about_the_nominal_share(case):
    """Simulation, 20 data sets of 300 visits each, events drawn on the
    model's own bin grid (so the model's form is the truth, history included):
    with the true expected counts the KS statistic is beyond its 95 % band in
    at most 3 of 20. A coarse guard of the code; the calibration with 200 data
    sets and more, and with events drawn in finer steps than a bin, is in the
    research folder that the module docstring names."""
    kernel = None if case == "1 per s" else (lambda lag: np.exp(-np.asarray(lag) / 0.3))
    beyond = 0
    for seed in range(20):
        rows = _series_bins(seed=seed, self_kernel=kernel)
        check = time_rescaling_check(rows, order=SERIES_ORDER, piece="well_visit_id")
        beyond += check["ks_statistic"] > check["ks_band"]
    assert beyond <= 3


# --- Residuals in cells ------------------------------------------------------------


def test_binned_residuals_by_hand():
    bins = pd.DataFrame(
        {
            "visit": [0, 0, 1, 1, 2],
            "count": [1, 0, 2, 0, 1],
            "expected_count": [0.5, 0.5, 0.25, 0.75, 1.0],
            "exposure": [0.015, 0.015, 0.01, 0.015, 0.015],
            "p_var": [0.25, 0.25, 0.1875, 0.1875, 0.5],
        }
    )
    cell = np.array(["b", "a", "a", None, "b"], dtype=object)
    out = binned_residuals(bins, cell, piece="visit").set_index("cell")
    assert out.index.tolist() == ["a", "b"]
    assert out.loc["a", "bins"] == 2 and out.loc["a", "pieces"] == 2
    assert out.loc["a", "observed"] == 2 and out.loc["a", "expected"] == 0.75
    assert out.loc["a", "residual"] == pytest.approx(1.25)
    assert out.loc["a", "standardized"] == pytest.approx(1.25 / np.sqrt(0.75))
    assert out.loc["b", "at_risk_s"] == pytest.approx(0.03)
    assert out.loc["b", "standardized"] == pytest.approx(0.5 / np.sqrt(1.5))
    other = binned_residuals(bins, cell, piece="visit", variance="p_var")
    assert other.set_index("cell").loc["a", "standardized"] == pytest.approx(
        1.25 / np.sqrt(0.4375)
    )
    # the bin with no cell is counted, not put in a cell
    assert out["bins_in_no_cell"].tolist() == [1, 1]
    assert out["bins"].sum() + out["bins_in_no_cell"].iloc[0] == len(bins)


def test_binned_residuals_refuse_a_frame_with_no_bin_in_a_cell():
    bins = pd.DataFrame(
        {"visit": [0, 1], "count": [0, 1], "expected_count": 0.1, "exposure": 0.015}
    )
    with pytest.raises(ValueError, match="none of the 2 bins"):
        binned_residuals(bins, np.array([None, None], dtype=object), piece="visit")


def test_the_time_rescaling_keys_are_those_of_the_check():
    bins = _bins(n_pieces=4, n_bins=50)
    check = time_rescaling_check(bins.assign(expected_count=bins["mu"]), order=ORDER)
    assert tuple(check) == TIME_RESCALING_KEYS


def test_the_check_reads_intervals_given_once_and_refuses_others():
    """Intervals the caller has already computed give the same check; the
    intervals of other bins are refused by their number."""
    bins = _bins(n_pieces=20, n_bins=100).assign(expected_count=lambda b: b["mu"])
    intervals = rescaled_intervals(bins, order=ORDER)
    given = time_rescaling_check(bins, order=ORDER, intervals=intervals)
    assert given == time_rescaling_check(bins, order=ORDER)
    with pytest.raises(ValueError, match="not of these bins"):
        time_rescaling_check(bins, order=ORDER, intervals=intervals.iloc[1:])


def test_the_ks_statistic_is_the_standard_two_sided_d():
    from scipy.stats import kstest

    count = np.zeros(400, dtype=int)
    count[::9] = 1
    bins = pd.DataFrame(
        {
            "piece_id": 0,
            "bin_start_s": np.arange(400, dtype=float),
            "count": count,
            "expected_count": np.random.default_rng(1).uniform(0.02, 0.3, 400),
        }
    )
    u = rescaled_intervals(bins, order=ORDER)["uniform"].to_numpy()
    check = time_rescaling_check(bins, order=ORDER)
    assert check["ks_statistic"] == pytest.approx(kstest(u, "uniform").statistic)


def test_the_first_interval_crosses_pieces_when_its_piece_is_not_the_first():
    """Piece 0 has no start: the frame's first interval runs from piece 0's
    first bin into piece 1."""
    bins = pd.DataFrame(
        {
            "piece_id": [0, 0, 1, 1, 1],
            "bin_start_s": [0.0, 0.015, 5.0, 5.015, 5.03],
            "count": [0, 0, 1, 0, 1],
            "expected_count": [0.1, 0.1, 0.2, 0.1, 0.3],
        }
    )
    out = rescaled_intervals(bins, order=ORDER)
    np.testing.assert_allclose(out["interval"], [0.4, 0.4])
    assert out["across_pieces"].tolist() == [True, False]


def test_binned_residuals_count_visits_not_bins():
    bins = pd.DataFrame(
        {
            "visit": [0, 0, 0, 1],
            "count": [0, 1, 0, 0],
            "expected_count": [0.1, 0.1, 0.1, 0.1],
            "exposure": 0.015,
        }
    )
    out = binned_residuals(bins, np.array(["a", "a", "a", "a"]), piece="visit")
    assert out["bins"].tolist() == [4]
    assert out["pieces"].tolist() == [2]


def test_the_grid_hazard_by_hand() -> None:
    """Bins of a constant rate 5 per s and 15 ms (some partial, some with a
    start): every quantile of ``q`` is ``5 x 0.002 = 0.01``, the factor
    ``(1 - exp(-0.01)) / 0.01``, and no start lies above 0.02. Doubling the
    rate of the bins with a start makes their ``q`` 0.02 (not above the first
    limit); four times makes it 0.04: every start above 0.02, none above
    0.1."""
    exposure = np.array([0.015, 0.015, 0.005, 0.015, 0.010])
    count = np.array([0.0, 1.0, 0.0, 2.0, 0.0])
    frame = pd.DataFrame(
        {"count": count, "expected": 5.0 * exposure, "exposure": exposure}
    )
    out = grid_hazard(frame, sample_s=0.002)
    assert list(out) == list(GRID_HAZARD_KEYS)
    for key, value in out.items():
        if key.startswith("q_"):
            assert value == pytest.approx(0.01), key
        elif key.startswith("factor_"):
            assert value == pytest.approx(-np.expm1(-0.01) / 0.01), key
    assert out["share_starts_q_above_0.02"] == 0.0
    assert out["share_starts_q_above_0.1"] == 0.0
    started = count > 0
    for scale, above_002 in ((2.0, 0.0), (4.0, 1.0)):
        rate = np.where(started, 5.0 * scale, 5.0)
        out = grid_hazard(frame.assign(expected=rate * exposure), sample_s=0.002)
        assert out["q_starts_max"] == pytest.approx(0.01 * scale)
        assert out["q_rows_p50"] == pytest.approx(0.01)
        assert out["share_starts_q_above_0.02"] == above_002
        assert out["share_starts_q_above_0.1"] == 0.0
    none = grid_hazard(frame.assign(count=0.0), sample_s=0.002)
    assert np.isnan(none["q_starts_p50"]) and np.isnan(
        none["share_starts_q_above_0.02"]
    )


@pytest.mark.slow
def test_the_true_model_on_the_decode_grid_at_a_high_and_a_low_rate() -> None:
    """The grid limit of the model (simulation): events drawn on the 2 ms
    decode grid (``forward_draw.draw_events``) at a constant rate of each
    kind, durations 30 ms, one session of 400 visits, the TRUE model's
    expected counts (the planted rate times the exposure). At 50 per s of
    each kind the per-sample hazard of the two together is ``Q = 0.2`` and
    the observed over the expected starts is near ``(1 - exp(-Q)) / Q =
    0.906`` (within 0.02), and the KS statistic is above its band (each
    start's sample interval counts as at-risk time whole, and the rescaled
    times are quantized). At 1 per s (``Q = 0.004``) the KS statistic is
    inside its band and the ratio within 3 Poisson SE of
    ``(1 - exp(-0.004)) / 0.004``. Earlier runs (3 sessions each, seed 7):
    0.90 to 0.91 and KS 0.095 against a band of 0.011 at 50 per s; 0.98 to
    1.00 and KS 0.015 to 0.021 against 0.036 to 0.039 at 1 per s."""
    for rate, inside in ((50.0, False), (1.0, True)):
        session = simulate_session(
            ("rat", "20200101", "02_r1"),
            n_visits=400,
            seed=7,
            planted=Planted(log_rate={"SWR": np.log(rate), "No SWR": np.log(rate)}),
            duration=(0.03, 0.3),
        )
        (rows,) = simulated_cohort([session], "SWR").values()
        bins = rows.rows.assign(expected=rate * rows.rows["exposure"])
        check = time_rescaling_check(
            bins,
            order=("bin_start_s",),
            count="count",
            expected="expected",
            piece="well_visit_id",
        )
        q_both = 2 * rate * 0.002
        factor = -np.expm1(-q_both) / q_both
        n = bins["count"].sum()
        ratio = n / bins["expected"].sum()
        if inside:
            assert check["ks_statistic"] < check["ks_band"]
            assert abs(ratio - factor) < 3 * np.sqrt(n) / bins["expected"].sum()
        else:
            assert check["ks_statistic"] > check["ks_band"]
            assert ratio == pytest.approx(factor, abs=0.02)
