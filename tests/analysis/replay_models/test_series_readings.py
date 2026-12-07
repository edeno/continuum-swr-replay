"""The readings both series share: hand cases."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.regression.design import (
    build_design,
)
from continuum_swr_replay.analysis.regression.terms import (
    Slope,
)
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


def test_the_nearest_points_refuse_two_times_on_one_point():
    from continuum_swr_replay.analysis.replay_models.series_readings import (
        nearest_points,
    )

    assert nearest_points([0.1, 0.8, 2.9, 8.4], [0.75, 3.0, 8.0]) == [0.8, 2.9, 8.4]
    with pytest.raises(ValueError, match="two read one point"):
        nearest_points([0.1, 0.8], [0.75, 0.9])


def _unit_curve(animal, kind, slope, grid=(1.0, 2.0, 3.0)):
    return [
        {
            "animal": animal,
            "session_date": "",
            "epoch": "",
            "fit_by": "animal",
            "kind": kind,
            "model": "joint",
            "settings": "s",
            "term": "t",
            "point": x,
            "estimate": slope * x,
            "why_no_value": "",
        }  # fmt: skip
        for x in grid
    ]


def test_a_curve_contrast_is_each_unit_s_difference_then_the_series_summary():
    from continuum_swr_replay.analysis.replay_models.series_readings import (
        curve_contrast_units,
        summarize_curve_contrasts,
    )

    rows = []
    for animal, slopes in (("a1", (1.0, 0.5, 2.0)), ("a2", (3.0, 0.5, 2.0))):
        for kind, slope in zip(
            ("SWR", "No SWR", "SWR given an event"), slopes, strict=True
        ):
            rows += _unit_curve(animal, kind, slope)
    units = curve_contrast_units(pd.DataFrame(rows), "t", 3.0, 1.0, "late")
    # each unit: slope * (3 - 1)
    got = units.set_index(["animal", "kind"])["estimate"]
    assert got[("a2", "SWR")] == pytest.approx(6.0)
    summary = summarize_curve_contrasts(units, n_draws=100, seed=0).set_index("tested")
    assert summary.loc["SWR", "estimate"] == pytest.approx(4.0)
    # the difference animal by animal: 2 - 1 and 6 - 1
    assert summary.loc["SWR minus No SWR", "estimate"] == pytest.approx(3.0)
    assert summary.loc["SWR given an event", "estimate"] == pytest.approx(4.0)
    assert summary.loc["SWR given an event", "n_animals"] == 2
    with pytest.raises(ValueError, match="not one"):
        curve_contrast_units(pd.DataFrame(rows), "t", 2.5, 1.0, "late")


def test_a_curve_window_mean_is_each_unit_s_mean_over_seconds_by_hand():
    from continuum_swr_replay.analysis.replay_models.series_readings import (
        curve_window_mean_units,
        summarize_curve_contrasts,
    )

    grid = (0.25, 0.5, 1.0, 2.0)
    rows = []
    for animal, slope in (("a1", 1.0), ("a2", 3.0)):
        rows += _unit_curve(animal, "SWR given an event", slope, grid)
    units = curve_window_mean_units(pd.DataFrame(rows), "t", 0.0, 0.75, "first")
    # the curve slope * x, flat at its first point below 0.25 s: the integral
    # over [0, 0.75] s is slope * (0.25 * 0.25 + (0.75**2 - 0.25**2) / 2), over
    # 0.75 s
    by_hand = (0.25 * 0.25 + (0.75**2 - 0.25**2) / 2) / 0.75
    got = units.set_index("animal")["estimate"]
    assert got["a1"] == pytest.approx(by_hand)
    assert got["a2"] == pytest.approx(3 * by_hand)
    assert set(units["estimand_id"]) == {"first"}
    summary = summarize_curve_contrasts(units, n_draws=100, seed=0)
    assert summary["estimate"].iloc[0] == pytest.approx(2 * by_hand)


def test_a_curve_window_mean_has_no_value_where_a_point_in_it_has_none():
    from continuum_swr_replay.analysis.replay_models.series_readings import (
        curve_window_mean_units,
    )

    rows = _unit_curve("a1", "SWR given an event", 1.0, (0.25, 0.5, 1.0, 2.0))
    rows[1] = {**rows[1], "estimate": np.nan, "why_no_value": "no fit"}
    units = curve_window_mean_units(pd.DataFrame(rows), "t", 0.0, 1.0, "first")
    assert np.isnan(units["estimate"].iloc[0])
    assert units["why_no_value"].iloc[0] == "no fit"
    # a point past the window does not count: it is not read
    later = _unit_curve("a1", "SWR given an event", 1.0, (0.25, 0.5, 1.0, 2.0))
    later[3] = {**later[3], "estimate": np.nan, "why_no_value": "no fit"}
    units = curve_window_mean_units(pd.DataFrame(later), "t", 0.0, 0.75, "first")
    assert np.isfinite(units["estimate"].iloc[0])
    with pytest.raises(ValueError, match="fewer than two"):
        curve_window_mean_units(pd.DataFrame(later), "t", 1.1, 1.9, "first")
