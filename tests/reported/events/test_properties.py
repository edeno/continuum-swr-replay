"""The events summary's builder ``reported/events/properties.py``: the events' properties.

Each test calls one builder function on a hand-made input whose statistics all
differ, so a value filed under a neighboring key (the other class, the other
bound, the other detector) fails.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.reported.events import (
    common,
)
from continuum_swr_replay.reported.events.properties import (
    _PROPERTIES,
    content_distance_values,
    hpd_tight_values,
    property_interval_values,
    property_values,
    rest_theta_values,
    speed_values,
    start_distance_values,
    state_composition_values,
)
from tests.support._events_values import (
    _by_key,
    _numbers,
    _property_events,
)


def test_property_values_name_each_property_class_and_direction():
    values = _by_key(
        property_values(_property_events(), "s")
        + start_distance_values(_property_events(), "s")
        + speed_values(_property_events(), "s")
    )
    assert len(values) == 3 * len(_PROPERTIES)
    for i, (word, _, scale, unit, _, direction, _) in enumerate(_PROPERTIES):
        assert values[f"{word}_median_non_swr"].value == scale * (i + 2.0), word
        assert values[f"{word}_median_swr"].value == scale * (i + 10.0), word
        assert values[f"{word}_median_swr"].unit == unit
        # the non-SWR median is the lower one in every property
        assert values[f"{word}_animals_in_direction"].value == (
            1 if direction == "lower" else 0
        ), word
    # durations are reported in milliseconds
    assert values["duration_median_non_swr"].value == 2000.0
    assert values["peak_animals_in_direction"].value == 0
    assert values["extent_animals_in_direction"].value == 1


def test_content_distance_values_are_each_class_share_by_distance_band():
    """Per class and band (under 20 cm, 20 to 100 cm, 100 cm or more): the
    share pooled over events with no figure, and the mean over animals of each
    animal's share with the lowest and highest animal, tagged to the
    figure's distance panel (3g); and the two cuts."""
    from tests.analysis.event_properties.test_event_statistics import (
        _distance_events,
    )

    values = _by_key(content_distance_values(_distance_events(), "s"))
    assert len(values) == 2 * 3 * 3 + 2
    key = "content_distance_under_non_swr_fraction"
    assert values[key].value == pytest.approx(1 / 12)  # the animals' mean
    assert values[f"{key}_animal_max"].value == pytest.approx(1 / 6)
    assert values["content_distance_beyond_swr_fraction"].value == (
        pytest.approx(3 / 8)
    )
    assert values["content_distance_between_swr_fraction_animal_min"].value == 0.0
    assert values["content_distance_near_cm"].value == 20.0
    assert values["content_distance_remote_cm"].value == 100.0
    for name, value in values.items():
        assert value.questions == ("2d.1",)
        assert value.figures == ("3g",), name
    assert "under 20 cm from the animal" in values[key].description


def test_hpd_tight_values_are_the_share_below_the_cut():
    """The share of each class's events below the cut with its interval, the
    animals whose no-SWR share is higher and the cut, from the panel's
    function; tagged to the panel, while the pooled hpd_median_* values carry
    no figure tag."""
    # three animals of one epoch each, alike: no-SWR 10 and 300 cm (half
    # tight), SWR 10, 300, 400, 400 (a quarter)
    events = pd.DataFrame(
        {
            "animal": np.repeat(["a", "b", "c"], 6),
            "session_date": 1,
            "epoch": "02_r1",
            "is_swr": np.tile([False, False, True, True, True, True], 3),
            "hpd_coverage_cm": np.tile([10.0, 300.0, 10.0, 300.0, 400.0, 400.0], 3),
        }
    )
    values = _by_key(hpd_tight_values(events, "s"))
    numbers = {k: v.value for k, v in values.items()}
    assert numbers["hpd_tight_share_non_swr"] == pytest.approx(0.5)
    assert numbers["hpd_tight_share_swr"] == pytest.approx(0.25)
    assert numbers["hpd_tight_share_animals_non_swr_higher"] == 3
    assert numbers["hpd_tight_cut_cm"] == 50.0
    assert set(numbers) == {
        f"hpd_tight_share_{w}{end}"
        for w in ("non_swr", "swr")
        for end in ("", "_ci_low", "_ci_high")
    } | {"hpd_tight_share_animals_non_swr_higher", "hpd_tight_cut_cm"}
    assert "95 % of the decoded probability" in (
        values["hpd_tight_share_swr"].description
    )
    for value in values.values():
        assert value.questions == ("2d.5",)
        assert value.figures == common.TAGS["hpd"].figures
    (hpd,) = [p for p in _PROPERTIES if p[0] == "hpd"]
    assert hpd[6].figures == ()


def test_property_interval_values_name_each_bound():
    rows = {}
    for i, (word, *_) in enumerate(_PROPERTIES):
        rows[word] = {
            "difference_low": i + 0.1,
            "difference_high": i + 0.2,
            "matched_difference": i + 0.3,
            "matched_difference_low": i + 0.4,
            "matched_difference_high": i + 0.5,
            "matched_difference_nan_replicates": 0,
            "n_replicates": 1000,
            "matched_replicates_skipping_strata": 0,
            "n_animals": 5,
        }
    intervals = pd.DataFrame.from_dict(rows, orient="index")
    numbers = _numbers(property_interval_values(intervals, "s"))
    # extent is the second property
    assert {k: v for k, v in numbers.items() if k.startswith("extent_")} == {
        "extent_difference_low": 1.1,
        "extent_difference_high": 1.2,
        "extent_matched_difference": 1.3,
        "extent_matched_difference_low": 1.4,
        "extent_matched_difference_high": 1.5,
    }
    # duration is not matched on itself
    assert {k: v for k, v in numbers.items() if k.startswith("duration_")} == {
        "duration_difference_low": 0.1,
        "duration_difference_high": 0.2,
    }


def test_rest_theta_values_name_each_class():
    events = pd.DataFrame(
        {
            "animal": ["a", "a", "b", "a", "b"],
            "session_date": "d1",
            "epoch": "e1",
            "is_swr": [False, False, False, True, True],
            "theta_z": [2.0, 0.0, 0.0, 5.0, 5.0],
            "theta_running_median": 1.0,
            "rest_windows": 10,
            "rest_theta_like_share": [0.2, 0.4, 0.1, 0.3, 0.9],
        }
    )
    assert _numbers(rest_theta_values(events, "s")) == {
        # a's epoch 0.3 (0.2, 0.4), b's 0.1: their mean (pooled: 0.7 / 3)
        "theta_like_fraction_rest_matched_non_swr": pytest.approx(0.2),
        # a: half its events against 0.3 of its windows; b: none against 0.1
        "theta_like_animals_above_rest_matched_non_swr": 1,
        "theta_like_fraction_rest_matched_swr": pytest.approx(0.6),
        "theta_like_animals_above_rest_matched_swr": 2,
    }


def test_figure_3_values_are_tagged_to_the_panel_that_shows_them():
    """Spatial extent is panel b. The arm count answers the same question and is
    in no panel. The share of content at a well is quoted on Figure 3f; the
    shares that depend on where the animal is (own and remote wells, remote
    paths, near the animal) are in no panel."""
    values = _by_key(property_values(_property_events(), "s"))
    assert values["extent_median_swr"].figures == ("3b",)
    assert values["arms_median_swr"].figures == ()
    assert values["arms_median_swr"].questions == values["extent_median_swr"].questions
    assert common.TAGS["content_occupancy"].figures == ("3f",)
    assert common.TAGS["content_by_animal"].figures == ()
    assert common.TAGS["content_well_side"].figures == ("S3c",)
    assert (
        common.TAGS["content_by_animal"].questions
        == common.TAGS["content_occupancy"].questions
    )


def test_state_composition_values_name_each_group_and_state():
    events = pd.DataFrame(
        {
            "animal": ["a", "a", "b", "b"],
            "session_date": ["d1"] * 4,
            "epoch": ["02_r1"] * 4,
            "is_swr": [False, True, False, True],
            "continuous_prob_mean": [0.9, 0.6, 0.7, 0.8],
            "fragmented_prob_mean": [0.05, 0.3, 0.2, 0.1],
        }
    )
    values = _by_key(state_composition_values(events, "s"))
    assert values["non_swr_continuous_share"].value == pytest.approx(0.8)
    assert values["swr_fragmented_share"].value == pytest.approx(0.2)
    assert values["swr_fragmented_share"].figures == ("3d",)
    assert len(values) == 4
