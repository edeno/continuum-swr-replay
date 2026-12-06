"""The events summary's builder ``reported/events/detectors.py``: the other detectors' events against the non-local events.

Each test calls one builder function on a hand-made input whose statistics all
differ, so a value filed under a neighboring key (the other class, the other
bound, the other detector) fails.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.detector_comparison.features import (
    STATE_SHARE_COLUMNS,
)
from continuum_swr_replay.reported.events.detectors import (
    DETECTORS,
    TEXT_FOUND_DETECTORS,
    detections_with_nonlocal_values,
    left_out_values,
    nonlocal_found_values,
    other_detector_values,
)
from tests.analysis.detector_comparison.test_inventory_nonlocal_comparison import (
    SELECTED,
    VISITS,
    _exposure,
    _write_run,
)
from tests.support._events_values import (
    _by_key,
    _numbers,
)


def _other_detector_events() -> pd.DataFrame:
    """Kay: three events of animal a overlap no non-local event (two mostly
    Local, one mostly No-Spike) and one of animal b overlaps one. The Widloski
    detector has three events, the other detectors two."""
    kay = [
        ("kay", "a", False, 0.8, 0.1, 0.0, 0.1),
        ("kay", "a", False, 0.9, 0.0, 0.0, 0.1),
        ("kay", "a", False, 0.2, 0.6, 0.0, 0.2),
        ("kay", "b", True, 0.0, 0.1, 0.9, 0.0),
    ]
    others = []
    for detector in DETECTORS.values():
        if detector == "kay":
            continue
        others += [
            (detector, "a", True, 0.0, 0.0, 1.0, 0.0),
            (detector, "a", False, 0.8, 0.1, 0.0, 0.1),
        ]
    others.append(("memoryless", "a", False, 0.8, 0.1, 0.0, 0.1))
    return pd.DataFrame(
        kay + others, columns=["detector", "animal", "matched", *STATE_SHARE_COLUMNS]
    ).assign(day="d1", epoch="e1")


def test_nonlocal_found_values_are_figure_2es_right_bars():
    """For every detector Figure 2e draws, the share of the selected non-local
    events its events overlap, the mean over animals (under the headline key
    too), with the lowest and highest animal (an animal's share the mean over
    its epochs), from the function the
    figure draws with; tagged with question 2b.3 and panel 2e."""
    from continuum_swr_replay.analysis.detector_comparison import nonlocal_comparison

    detectors = (*nonlocal_comparison.FIGURE_DETECTORS, *TEXT_FOUND_DETECTORS)
    rows = []
    for k, detector in enumerate(detectors):
        # animal a: 1 of 2 events matched in epoch 1, 1 of 1 in epoch 2 (0.75);
        # animal b: k % 2 of 1
        rows += [
            ("a", 1, detector, True), ("a", 1, detector, False),
            ("a", 2, detector, True), ("b", 1, detector, bool(k % 2)),
        ]  # fmt: skip
    memberships = pd.DataFrame(
        rows, columns=["animal", "day", "other_detector", "matched"]
    ).assign(epoch="02_r1")
    values = _by_key(nonlocal_found_values(memberships, "s"))
    words = {detector: word for word, detector in DETECTORS.items()}
    expected = {}
    for k, detector in enumerate(detectors):
        key = f"nonlocal_events_found_by_{words[detector]}_fraction"
        expected[key] = (0.75 + k % 2) / 2
        expected[f"{key}_animal_mean"] = (0.75 + k % 2) / 2
        expected[f"{key}_animal_min"] = min(0.75, k % 2)
        expected[f"{key}_animal_max"] = max(0.75, k % 2)
    assert {k: v.value for k, v in values.items()} == pytest.approx(expected)
    assert "nonlocal_events_found_by_widloski_fraction" in values
    # the criteria-only Widloski inventory is a value for the text, untagged,
    # and so is every pooled share: the panel draws the animals' mean
    text = "nonlocal_events_found_by_widloski_criteria_fraction"
    for key, value in values.items():
        assert value.questions == ("2b.3",)
        untagged = key.startswith(text) or key.endswith("_fraction")
        assert value.figures == (() if untagged else ("2e",))
        assert value.kind == "fraction"
        assert value.function == "nonlocal_found_values"


def test_detections_with_nonlocal_values_are_figure_2es_left_statistic():
    """The statistic of Figure 2e's left bars: for each detector the panel
    draws, the mean over animals of each animal's share of its events that
    overlap a non-local event and the lowest and highest animal, tagged to
    the panel; for the criteria-only Widloski inventory, also under the
    headline key, for the text."""
    from continuum_swr_replay.analysis.detector_comparison import nonlocal_comparison

    detectors = (*nonlocal_comparison.FIGURE_DETECTORS, "memoryless_criteria")
    events = pd.DataFrame(
        {
            "animal": ["a", "a", "a", "b"] * len(detectors),
            "day": [1, 1, 2, 1] * len(detectors),
            "epoch": "02_r1",
            "detector": np.repeat(detectors, 4),
            "matched": [True, False, True, False] * len(detectors),
        }
    )
    values = _by_key(detections_with_nonlocal_values(events, "s"))
    key = "widloski_criteria_with_nonlocal_fraction"
    # a: the mean of its epochs' 1/2 and 1; b: 0
    assert {k: v.value for k, v in values.items() if k.startswith(key)} == (
        pytest.approx(
            {
                key: 0.375,
                f"{key}_animal_mean": 0.375,
                f"{key}_animal_min": 0.0,
                f"{key}_animal_max": 0.75,
            }
        )
    )
    assert values["kay_with_nonlocal_fraction_animal_mean"].value == 0.375
    assert "kay_with_nonlocal_fraction" not in values
    for name, value in values.items():
        assert value.figures == (() if name.startswith(key) else ("2e",))


def test_other_detector_values_name_each_detector_and_each_state():
    values = _by_key(other_detector_values(_other_detector_events(), "s"))
    numbers = {key: value.value for key, value in values.items()}
    kay = {
        key.removeprefix("kay_"): number
        for key, number in numbers.items()
        if key.startswith("kay_")
    }
    assert kay == {
        "events": 4,
        # the headline shares are the animals' means (a 1 and 2/3, b 0; pooled
        # over the four events: 0.75 and 0.5)
        "no_nonlocal_fraction": 0.5,
        "no_nonlocal_fraction_animal_min": 0.0,
        "no_nonlocal_fraction_animal_max": 1.0,
        "no_nonlocal_fraction_animal_mean": 0.5,
        "mostly_local_fraction": pytest.approx(1 / 3),
        "mostly_local_fraction_animal_mean": pytest.approx(1 / 3),
        # b has no event overlapping no non-local event: it is left out
        "no_nonlocal_mostly_local_fraction": pytest.approx(2 / 3),
        "no_nonlocal_mostly_no_spike_fraction": pytest.approx(1 / 3),
        "no_nonlocal_mixed_fraction": 0.0,
        "overlap_local_share_median": 0.0,
        "overlap_no_spike_share_median": 0.1,
        "overlap_nonlocal_share_median": 0.9,
        "overlap_uncertain_share_median": 0.0,
        "overlap_any_local_fraction": 0.0,
        "overlap_any_no_spike_fraction": 1.0,
        "overlap_all_nonlocal_fraction": 0.0,
    }
    # the Widloski detector's two inventories, under their words
    assert numbers["widloski_events"] == 3
    assert numbers["widloski_no_nonlocal_fraction"] == pytest.approx(2 / 3)
    assert numbers["widloski_criteria_events"] == 2
    assert numbers["widloski_criteria_no_nonlocal_fraction"] == 0.5
    assert numbers["yu_overlap_all_nonlocal_fraction"] == 1.0
    # only the main figure's detector has the per-animal range and its figure
    assert "yu_no_nonlocal_fraction_animal_min" not in numbers
    assert values["kay_events"].figures == ("2",)
    assert values["yu_events"].figures == ()
    # Figure 2c draws the main detector's animal means; its headline shares
    # (the same numbers) no figure
    assert values["kay_mostly_local_fraction_animal_mean"].figures == ("2c",)
    assert values["kay_no_nonlocal_fraction_animal_mean"].figures == ("2c",)
    assert values["kay_mostly_local_fraction"].figures == ()
    assert values["kay_no_nonlocal_fraction"].figures == ()


def test_left_out_values_name_each_covering_and_each_rate(tmp_path):
    _write_run(tmp_path / "run", tmp_path / "inventory")
    numbers = _numbers(
        left_out_values(
            tmp_path / "run", tmp_path / "inventory", SELECTED, VISITS, _exposure(), "s"
        )
    )
    assert numbers == {
        "rest_hours": 1.0,
        "nonlocal_time_s": 2.0,
        "kay_time_s": 0.5,
        "nonlocal_time_outside_kay_s": 1.5,
        "nonlocal_time_outside_kay_fraction": 0.75,
        "nonlocal_time_outside_swr_s": 1.25,
        "nonlocal_time_outside_swr_fraction": 0.625,
        "nonlocal_time_outside_trigger_s": 1.0,
        "nonlocal_time_outside_trigger_fraction": 0.5,
        "nonlocal_time_outside_widloski_s": 1.75,
        "nonlocal_time_outside_widloski_fraction": 0.875,
        "nonlocal_events_outside_kay": 1,
        "nonlocal_events_outside_kay_fraction": 0.5,
        "nonlocal_events_outside_kay_per_hour": 1.0,
        "nonlocal_events_outside_widloski": 2,
        "nonlocal_events_outside_widloski_fraction": 1.0,
        "nonlocal_events_outside_widloski_per_hour": 2.0,
        "nonlocal_events_outside_trigger": 4,
        "nonlocal_events_outside_trigger_fraction": pytest.approx(4 / 7),
        "nonlocal_events_outside_trigger_per_hour": 4.0,
    }
