"""The readings both series share: hand cases."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.regression.terms import Slope, build_design
from continuum_swr_replay.analysis.replay_models import series_form as sf
from continuum_swr_replay.analysis.replay_models import series_readings as sr


def _design_and_record(coef):
    rows = pd.DataFrame({"a": [0.0, 1.0, 0.0, 1.0], "b": [1.0, 2.0, 3.0, 4.0]})
    design = build_design(
        [Slope("a", "none"), Slope("b", "none")], rows, intercept=False
    )
    record = SimpleNamespace(
        coef_names=list(design.coef_names),
        coef=list(coef),
        vcov=[[0.04, 0.01], [0.01, 0.09]],
        left_out={"b": "no support"} if not np.isfinite(coef[1]) else {},
    )
    return design, record


def test_a_level_plus_a_curve_averaged_over_the_events_by_hand():
    design, record = _design_and_record([0.5, 2.0])
    assert list(design.coef_names) == ["a", "b"]
    level = np.array([1.0, 0.0])
    # the "curve" at three events: 0.1, 0.2 and 0.6 times b
    curve = np.array([[0.0, 0.1], [0.0, 0.2], [0.0, 0.6]])
    estimate, variance, why = sr.event_averaged_value(
        record, design, level, curve, np.ones(3)
    )
    c = np.array([1.0, 0.3])
    assert why == ""
    np.testing.assert_allclose(estimate, 0.5 + 0.3 * 2.0)
    np.testing.assert_allclose(variance, c @ np.asarray(record.vcov) @ c)
    # each row weighs by its events: two events at 0.6, one at 0.1
    estimate, _, _ = sr.event_averaged_value(
        record, design, level, curve[[0, 2]], np.array([1.0, 2.0])
    )
    np.testing.assert_allclose(estimate, 0.5 + (0.1 + 1.2) / 3 * 2.0)


def test_no_event_or_a_lost_coefficient_has_no_value_and_says_why():
    design, record = _design_and_record([0.5, 2.0])
    level = np.array([1.0, 0.0])
    estimate, variance, why = sr.event_averaged_value(
        record, design, level, np.zeros((0, 2)), np.zeros(0)
    )
    assert np.isnan(estimate) and np.isnan(variance)
    assert why == sf.no_value(sf.VALUE_NOT_FINITE, sr.NO_EVENT_OF_THE_KIND)
    design, record = _design_and_record([0.5, np.nan])
    estimate, _, why = sr.event_averaged_value(
        record, design, level, np.array([[0.0, 1.0]]), np.ones(1)
    )
    assert np.isnan(estimate)
    assert why == sf.no_value(sf.COEFFICIENT_LEFT_OUT, "no support: b")
    # a curve that does not read the lost coefficient keeps its value
    estimate, _, why = sr.event_averaged_value(
        record, design, level, np.array([[0.0, 0.0]]), np.ones(1)
    )
    assert why == "" and estimate == 0.5


def test_the_reward_states_of_a_row_by_hand():
    rows = pd.DataFrame(
        {sf.REWARD: [0.0, 0.0, 1.0], sf.VISIT_REWARDED: [0.0, 1.0, 1.0]}
    )
    states = np.asarray(sf.STATES)[sf.state_index(rows)]
    assert states.tolist() == [
        "omission",
        "rewarded_before_pump",
        "rewarded_after_pump",
    ]


def test_a_log_summary_as_a_ratio_is_exp_of_each_number():
    from continuum_swr_replay.analysis.replay_models.series_readings import as_ratio

    got = as_ratio({"estimate": np.log(2.0), "low": 0.0, "high": np.log(5.0), "x": 9})
    assert got == pytest.approx({"estimate": 2.0, "low": 1.0, "high": 5.0})


def test_the_peak_of_a_curve_is_its_highest_mean_point_with_its_band():
    from continuum_swr_replay.analysis.replay_models.series_readings import curve_peak

    curve = pd.DataFrame(
        {
            "lag_s": [0.3, 0.1, 0.2, 0.4],
            "estimate": [0.5, 1.0, 2.0, np.nan],
            "low": [0.0, 0.1, 0.9, 0.0],
            "high": [1.0, 1.9, 3.1, 0.0],
        }
    )
    assert curve_peak(curve, "lag_s") == {
        "point": 0.2,
        "estimate": 2.0,
        "low": 0.9,
        "high": 3.1,
    }
    with pytest.raises(ValueError, match="repeats"):
        curve_peak(pd.concat([curve, curve]), "lag_s")
