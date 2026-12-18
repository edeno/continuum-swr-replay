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


def test_the_trough_of_a_curve_is_its_lowest_mean_point_after_its_peak():
    from continuum_swr_replay.analysis.replay_models.series_readings import (
        curve_trough,
    )

    # lower before the peak (0.1) than after it: only the points past the
    # peak (0.2) are read; the missing estimate (0.5) is skipped
    curve = pd.DataFrame(
        {
            "lag_s": [0.4, 0.1, 0.2, 0.3, 0.5],
            "estimate": [-0.2, -1.0, 2.0, -0.5, np.nan],
            "low": [-0.6, -1.5, 0.9, -0.9, 0.0],
            "high": [0.1, -0.4, 3.1, -0.1, 0.0],
        }
    )
    assert curve_trough(curve, "lag_s") == {
        "point": 0.3,
        "estimate": -0.5,
        "low": -0.9,
        "high": -0.1,
    }
    with pytest.raises(ValueError, match="after its peak"):
        curve_trough(curve[curve["lag_s"] <= 0.2], "lag_s")


#: One line of a log curve over the animals: the simultaneous band excludes
#: 0 at the points 2 (above) and 32 (below), the pointwise one at 2 and 4.
_LINE = pd.DataFrame(
    {
        "point": [4.0, 2.0, 16.0, 32.0],
        "estimate": [0.3, 0.6, 0.0, -0.4],
        "pointwise_low": [0.1, 0.4, -0.1, -0.6],
        "pointwise_high": [0.5, 0.8, 0.1, -0.2],
        "low": [-0.1, 0.2, -0.2, -0.8],
        "high": [0.7, 1.0, 0.2, -0.05],
        "n_animals": [5, 5, 5, 5],
        "n_animals_same_sign": [4, 5, 2, 5],
    }
)


def test_a_curve_at_a_point_is_its_row_there_with_the_band_asked_for():
    assert sr.curve_at(_LINE, "point", 2.0) == {
        "point": 2.0,
        "estimate": 0.6,
        "low": 0.4,
        "high": 0.8,
        "n_animals": 5.0,
        "n_animals_same_sign": 5.0,
    }
    got = sr.curve_at(_LINE, "point", 4.0, band="simultaneous")
    assert (got["low"], got["high"]) == (-0.1, 0.7)
    with pytest.raises(ValueError, match="no point"):
        sr.curve_at(_LINE, "point", 3.0)
    with pytest.raises(ValueError, match="repeats"):
        sr.curve_at(pd.concat([_LINE, _LINE]), "point", 2.0)


def test_the_points_a_band_excludes_the_null_at_are_counted_within_the_range():
    # up to 20: the points 2, 4 and 16; the band excludes 0 at 2 only
    assert sr.points_band_excludes(_LINE, "point", 0.0, 20.0) == {
        "n_points": 3,
        "n_excluding": 1,
    }
    # 32 lies below 0 as well
    assert sr.points_band_excludes(_LINE, "point", 0.0, 50.0) == {
        "n_points": 4,
        "n_excluding": 2,
    }
    with pytest.raises(ValueError, match="no point"):
        sr.points_band_excludes(_LINE, "point", 0.0, 1.0)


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
