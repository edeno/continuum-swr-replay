"""Unit tests for decoding quality metrics.

Tests each quality metric function with synthetic data_over_time DataFrames
that have known properties, verifying correct computation of error metrics,
state fractions, event context classification, and calibration curves.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.decode_quality.quality_metrics import (
    compute_calibration_curve,
    compute_local_decoding_error,
    compute_state_fraction_during_movement,
)

N_BINS = 1000
SAMPLING_FREQUENCY = 500.0


def _with_valid_nonlocal_probabilities(data: pd.DataFrame) -> pd.DataFrame:
    """Attach the decoder-probability invariant required by saved NL labels."""
    data = data.copy()
    active = data["non_local_event"].to_numpy() > 0
    data["Non-Local_Continuous_prob"] = np.where(active, 0.9, 0.1)
    data["Non-Local_Fragmented_prob"] = 0.0
    return data


@pytest.fixture
def perfect_session() -> pd.DataFrame:
    """Session with perfect local decoding: Local_prob=1, error=0."""
    n = N_BINS
    time = np.arange(n) / SAMPLING_FREQUENCY
    rng = np.random.default_rng(42)

    return pd.DataFrame(
        {
            "Local_prob": np.ones(n),
            "No-Spike_prob": np.zeros(n),
            "Non-Local_Continuous_prob": np.zeros(n),
            "Non-Local_Fragmented_prob": np.zeros(n),
            "ahead_behind_distance": np.zeros(n),
            "map_estimate": np.linspace(0, 100, n),
            "linear_position": np.linspace(0, 100, n),
            "head_speed": np.full(n, 10.0),
            "track_segment_id": np.repeat([0, 1, 2, 3, 4], n // 5),
            "hpd": np.full(n, 5.0),
            "non_local_event": np.zeros(n, dtype=int),
            "SWR_event": np.zeros(n, dtype=int),
            "MUA_event": np.zeros(n, dtype=int),
            "theta_phase": rng.uniform(0, 2 * np.pi, n),
            "theta_power_zscore": rng.normal(0, 1, n),
            "SWR_zscore": rng.normal(0, 1, n),
            "MUA_zscore": rng.normal(0, 1, n),
            "animal": "mouse1",
            "day": 20200101,
            "epoch": "02_r1",
            "in_excluded_time": np.zeros(n, dtype=bool),
        },
        index=time,
    )


@pytest.fixture
def collapsed_session() -> pd.DataFrame:
    """Session where local state collapses during movement."""
    n = N_BINS
    time = np.arange(n) / SAMPLING_FREQUENCY

    local_prob = np.ones(n) * 0.9
    local_prob[200:600] = 0.1  # collapse during bins 200-599

    nonlocal_prob = 1.0 - local_prob
    error = np.zeros(n)
    error[200:600] = 50.0  # high error during collapse

    return pd.DataFrame(
        {
            "Local_prob": local_prob,
            "No-Spike_prob": np.zeros(n),
            "Non-Local_Continuous_prob": nonlocal_prob * 0.7,
            "Non-Local_Fragmented_prob": nonlocal_prob * 0.3,
            "ahead_behind_distance": error,
            "map_estimate": np.linspace(0, 100, n),
            "linear_position": np.linspace(0, 100, n),
            "head_speed": np.full(n, 10.0),
            "track_segment_id": np.repeat([0, 1, 2, 3, 4], n // 5),
            "hpd": np.where(local_prob > 0.5, 5.0, 50.0),
            "non_local_event": np.zeros(n, dtype=int),
            "SWR_event": np.zeros(n, dtype=int),
            "MUA_event": np.zeros(n, dtype=int),
            "theta_phase": np.zeros(n),
            "theta_power_zscore": np.zeros(n),
            "SWR_zscore": np.zeros(n),
            "MUA_zscore": np.zeros(n),
            "animal": "mouse2",
            "day": 20200102,
            "epoch": "02_r1",
            "in_excluded_time": np.zeros(n, dtype=bool),
        },
        index=time,
    )


@pytest.fixture
def session_with_events() -> pd.DataFrame:
    """Session with non-local events in different neural contexts."""
    n = N_BINS
    time = np.arange(n) / SAMPLING_FREQUENCY

    non_local_event = np.zeros(n, dtype=int)
    swr_event = np.zeros(n, dtype=int)
    theta_power = np.zeros(n)

    # Event 1: during SWR (bins 100-120)
    non_local_event[100:121] = 1
    swr_event[100:121] = 1

    # Event 2: during high theta (bins 300-320)
    non_local_event[300:321] = 2
    theta_power[300:321] = 3.0

    # Event 3: neither (bins 500-520)
    non_local_event[500:521] = 3

    return pd.DataFrame(
        {
            "Local_prob": np.where(non_local_event > 0, 0.1, 0.9),
            "No-Spike_prob": np.full(n, 0.05),
            "Non-Local_Continuous_prob": np.where(non_local_event > 0, 0.7, 0.05),
            "Non-Local_Fragmented_prob": np.where(non_local_event > 0, 0.15, 0.0),
            "ahead_behind_distance": np.zeros(n),
            "map_estimate": np.linspace(0, 100, n),
            "linear_position": np.linspace(0, 100, n),
            "head_speed": np.full(n, 2.0),  # immobile
            "track_segment_id": np.repeat([0, 1, 2, 3, 4], n // 5),
            "hpd": np.full(n, 5.0),
            "non_local_event": non_local_event,
            "SWR_event": swr_event,
            "MUA_event": np.zeros(n, dtype=int),
            "theta_phase": np.full(n, np.pi),  # all at pi
            "theta_power_zscore": theta_power,
            "SWR_zscore": np.zeros(n),
            "MUA_zscore": np.zeros(n),
            "animal": "mouse3",
            "day": 20200103,
            "epoch": "02_r1",
            "in_excluded_time": np.zeros(n, dtype=bool),
        },
        index=time,
    )


class TestComputeLocalDecodingError:
    def test_perfect_session_has_zero_error(self, perfect_session):
        result = compute_local_decoding_error(perfect_session)
        assert len(result) == 1
        assert result["median_error_cm"].iloc[0] == pytest.approx(0.0)
        assert result["p90_error_cm"].iloc[0] == pytest.approx(0.0)

    def test_collapsed_session_excludes_bad_bins(self, collapsed_session):
        result = compute_local_decoding_error(
            collapsed_session, local_prob_threshold=0.5
        )
        assert result["median_error_cm"].iloc[0] == pytest.approx(0.0)
        assert result["n_local_bins"].iloc[0] < N_BINS

    def test_higher_threshold_fewer_bins(self, collapsed_session):
        low = compute_local_decoding_error(collapsed_session, local_prob_threshold=0.3)
        high = compute_local_decoding_error(collapsed_session, local_prob_threshold=0.8)
        assert high["n_local_bins"].iloc[0] <= low["n_local_bins"].iloc[0]

    def test_empty_data_returns_empty_df(self):
        empty = pd.DataFrame(
            columns=[
                "Local_prob",
                "ahead_behind_distance",
                "animal",
                "day",
                "epoch",
                "in_excluded_time",
            ]
        ).astype({"in_excluded_time": bool})
        result = compute_local_decoding_error(empty)
        assert len(result) == 0


class TestComputeStateFractionDuringMovement:
    def test_perfect_session_local_fraction_is_one(self, perfect_session):
        result = compute_state_fraction_during_movement(
            perfect_session,
            sampling_frequency=SAMPLING_FREQUENCY,
        )
        assert result["local_fraction"].iloc[0] == pytest.approx(1.0)
        assert result["max_collapse_duration_sec"].iloc[0] == pytest.approx(0.0)
        assert result["n_collapse_episodes"].iloc[0] == 0

    def test_collapsed_session_detects_collapse(self, collapsed_session):
        result = compute_state_fraction_during_movement(
            collapsed_session,
            sampling_frequency=SAMPLING_FREQUENCY,
        )
        # local_fraction is mean of Local_prob during movement: (0.9*600 + 0.1*400)/1000 = 0.58
        assert result["local_fraction"].iloc[0] < 1.0
        assert result["max_collapse_duration_sec"].iloc[0] > 0
        assert result["n_collapse_episodes"].iloc[0] >= 1
        # Collapse spans bins 200-599: elapsed time = (599-200)/500 + 1/500 = 0.8 sec
        assert result["max_collapse_duration_sec"].iloc[0] == pytest.approx(0.8)

    def test_immobile_session_excluded(self, session_with_events):
        """Session where animal is immobile should have no moving bins."""
        result = compute_state_fraction_during_movement(
            session_with_events,
            speed_threshold=4.0,
        )
        assert len(result) == 0


class TestComputeCalibrationCurve:
    def test_perfect_session_monotonic(self, perfect_session):
        result = compute_calibration_curve(perfect_session)
        assert (
            result["is_monotonic_decreasing"].iloc[0] is True
            or result["is_monotonic_decreasing"].iloc[0] == True  # noqa: E712
        )

    def test_negative_slope_for_good_decoder(self):
        """Higher Local_prob should mean lower error."""
        n = 10000
        rng = np.random.default_rng(42)
        local_prob = rng.uniform(0, 1, n)
        error = (1 - local_prob) * 50 + rng.normal(0, 1, n)

        data = pd.DataFrame(
            {
                "Local_prob": local_prob,
                "ahead_behind_distance": error,
                "animal": "mouse1",
                "day": 20200101,
                "epoch": "02_r1",
                "in_excluded_time": False,
            }
        )
        result = compute_calibration_curve(data)
        assert result["calibration_slope"].iloc[0] < 0

    def test_nan_error_bin_does_not_poison_slope(self):
        """Regression: a probability bin that contains only rows with
        NaN ``ahead_behind_distance`` (e.g. timepoints outside the
        linearized track) used to emit a row with
        ``median_error_cm = NaN`` and ``n_bins_in_group = 0``. That
        row then poisoned ``stats.linregress``, leaving every bin's
        ``calibration_slope`` NaN and ``is_monotonic_decreasing``
        False — so a session with otherwise usable calibration bins
        lost the slope diagnostic, and
        the calibration diagnostic silently never tripped. The fix
        drops NaN-error rows before bin aggregation so each emitted
        bin reflects actual decoded errors.
        """
        df = pd.DataFrame(
            {
                "animal": ["a"] * 8,
                "day": [1] * 8,
                "epoch": ["e"] * 8,
                # Two finite-error bins (low and mid Local_prob);
                # the high bin contains only NaN-error rows.
                "Local_prob": [0.05, 0.10, 0.40, 0.60, 0.85, 0.95, 0.90, 0.92],
                "ahead_behind_distance": [
                    42.0,
                    40.0,
                    12.0,
                    10.0,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                ],
                "in_excluded_time": False,
            }
        )
        out = compute_calibration_curve(df, n_bins=3)
        # The all-NaN-error high bin must be dropped, leaving exactly
        # the two finite bins.
        assert len(out) == 2
        # Slope must be finite (and negative for a good calibration).
        slope = float(out["calibration_slope"].iloc[0])
        assert np.isfinite(slope), (
            f"calibration_slope={slope} — NaN-error bin still poisons "
            "the linregress over the surviving finite bins."
        )
        assert slope < 0
        # The two surviving bins are monotonically decreasing
        # (41 cm at low p → 11 cm at mid p), so the diagnostic must
        # report True.
        assert bool(out["is_monotonic_decreasing"].iloc[0]) is True
