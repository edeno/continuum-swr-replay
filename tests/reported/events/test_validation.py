"""The events summary's builder ``reported/events/validation.py``: the decoder's validation: non-local probability, the rule sweep and the state calibration.

Each test calls one builder function on a hand-made input whose statistics all
differ, so a value filed under a neighboring key (the other class, the other
bound, the other detector) fails.
"""

from __future__ import annotations

import pytest

from continuum_swr_replay.reported.events import (
    common,
    validation,
)
from tests.support._events_values import (
    _by_key,
    _state_calibration,
)


def test_nonlocal_probability_values_are_the_three_shares_with_the_animals_range():
    """The shares at most 0.2, between 0.2 and 0.8, and above 0.8 of the small
    table of the analysis test, each with its smallest and largest animal,
    tagged to question 2a.6 and the supplement's panel."""
    from tests.analysis.decode_quality.test_nonlocal_probability import _stored

    counts = _stored(
        {
            ("a", "1"): {0.0: 10},
            ("a", "2"): {0.1: 5, 0.9: 5},
            ("b", "1"): {0.5: 1, 0.98: 3},
        }
    ).assign(epoch_id="e")
    values = _by_key(validation.nonlocal_probability_values(counts, "s"))
    assert values["nonlocal_probability_low_share"].value == pytest.approx(0.375)
    assert values["nonlocal_probability_middle_share"].value == pytest.approx(0.125)
    assert values["nonlocal_probability_high_share"].value == pytest.approx(0.5)
    assert values["nonlocal_probability_high_share_animal_min"].value == 0.25
    assert values["nonlocal_probability_high_share_animal_max"].value == 0.75
    assert len(values) == 9
    assert {v.figures for v in values.values()} == {("S2c",)}
    assert {v.questions for v in values.values()} == {("2a.6",)}


def test_rule_sweep_values_name_each_setting_and_value_and_the_criterion_check():
    """Every swept value's share with no SWR (pooled, lowest and highest animal)
    and events (against the rule's and counted), from
    ``rule_sweep.sweep_statistics``; the
    rule's own share; the criterion's agreement. Question 2a.5, the sweep
    panel."""
    from continuum_swr_replay.analysis.event_properties import rule_sweep
    from tests.analysis.event_properties.test_rule_sweep import _counts

    values = _by_key(validation.rule_sweep_values(_counts(), "s"))
    stats = rule_sweep.sweep_statistics(_counts()).set_index(["setting", "value"])
    key = "rule_sweep_probability_threshold_point_nine"
    assert values[f"{key}_no_swr_fraction"].value == pytest.approx(
        stats.loc[("probability_threshold", 0.9), "no_swr_fraction"]
    )
    assert values[f"{key}_events_vs_rule"].value == pytest.approx(30 / 40)
    assert values[f"{key}_events"].value == 30
    assert values[
        "rule_sweep_minimum_samples_twenty_five_no_swr_fraction_animal_max"
    ].value == (pytest.approx(10 / 16))
    assert values[
        "rule_sweep_swr_threshold_two_no_swr_fraction"
    ].value == pytest.approx(0.5)
    assert values["rule_sweep_swr_criterion_agreement"].value == pytest.approx(37 / 40)
    n_values = sum(len(v) for v in rule_sweep.SETTINGS.values())
    assert values[
        "rule_sweep_minimum_samples_twenty_five_no_swr_fraction_animal_mean"
    ].value == pytest.approx((0.5 + 10 / 16) / 2)
    # per value: the share, the animals' mean, its two animal bounds, events
    # against the rule's and the events
    assert len(values) == 6 * n_values + 1
    assert not any(c.isdigit() for k in values for c in k)
    for key, value in values.items():
        assert value.questions == ("2a.5",)
        pooled = key.endswith("_no_swr_fraction")
        assert value.figures == (() if pooled else common.TAGS["rule_sweep"].figures)


def test_state_calibration_values_name_each_state_and_state_the_caveats():
    bins, trends = _state_calibration()
    values = _by_key(validation.state_calibration_values(bins, trends, "s"))
    numbers = {k: v.value for k, v in values.items()}
    assert numbers["state_calibration_local_top_bin_per_spike"] == 4
    assert numbers[
        "state_calibration_continuous_top_bin_per_spike_ci_low"
    ] == pytest.approx(4.5)
    assert numbers["state_calibration_fragmented_bottom_bin_per_spike"] == 2
    assert numbers["state_calibration_fragmented_slope_per_spike"] == 3.0
    assert numbers["state_calibration_local_slope_per_spike_ci_high"] == pytest.approx(
        1.4
    )
    assert numbers["state_calibration_windows"] == 500
    assert not any(c.isdigit() for k in values for c in k)
    description = values["state_calibration_continuous_top_bin_per_spike"].description
    for caveat in ("every tetrode", "only the remote place", "other time blocks"):
        assert caveat in description
    for value in values.values():
        assert value.questions == ("2a.7",)
        assert value.figures == common.TAGS["state_calibration"].figures
