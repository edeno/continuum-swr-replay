"""The events summary's builder ``reported/events/cohort.py``: the events by SWR overlap and the event boundaries' timing.

Each test calls one builder function on a hand-made input whose statistics all
differ, so a value filed under a neighboring key (the other class, the other
bound, the other detector) fails.
"""

from __future__ import annotations

import pytest

from continuum_swr_replay.reported.events import (
    cohort,
)
from tests.support._events_values import (
    _by_key,
    _events,
    _numbers,
)


def test_event_cohort_values_name_each_class_and_each_animal_count():
    numbers = _numbers(cohort.event_cohort_values(_events(), "s"))
    assert numbers == {
        "nonlocal_events": 13,
        "nonlocal_events_non_swr": 7,
        "nonlocal_events_swr_contained": 2,
        "nonlocal_events_swr_partial": 4,
        # the headline shares are the animal-first shares (pooled over the 13
        # events they would be 7/13, 2/13 and 4/13): a 3/4, b 2/5, c 1/2
        # non-SWR; a 1/4, b 0, c 1/4 contained; a 0, b 3/5, c 1/4 partial
        "non_swr_fraction": pytest.approx(0.55),
        "swr_contained_fraction": pytest.approx(1 / 6),
        "swr_partial_fraction": pytest.approx(0.85 / 3),
        # Figure 2d's bars: the mean over animals of each animal's shares
        "non_swr_fraction_animal_mean": pytest.approx(0.55),
        "swr_contained_fraction_animal_mean": pytest.approx(1 / 6),
        "swr_partial_fraction_animal_mean": pytest.approx(0.85 / 3),
        "non_swr_fraction_animal_min": pytest.approx(0.4),
        "non_swr_fraction_animal_max": pytest.approx(0.75),
        "animals": 3,
        "epochs": 4,
        # a and c (2 non-SWR against 1 and 1); in c they are half, not more
        "animals_non_swr_plurality": 2,
        "animals_non_swr_majority": 1,
    }


def test_boundary_offset_values_are_in_milliseconds_start_and_end_apart():
    values = _by_key(cohort.boundary_offset_values(_events(), "s"))
    assert values["swr_overlapping_events"].value == 6
    # one epoch per animal: starts a 10; b 5, 30, 50 (median 30); c 60, 300
    # (180) ms -> (10 + 30 + 180) / 3 (pooled over the six: 40); ends a -10; b
    # -5, -30, -40 (-30); c -50, 900 (425) -> 385 / 3 (pooled: -20)
    assert values["start_offset_median_ms"].value == pytest.approx(220 / 3)
    assert values["end_offset_median_ms"].value == pytest.approx(385 / 3)
    assert values["start_offset_median_ms"].unit == "ms"
    # starts beyond 10 ms (strictly): a 0, b 2/3, c 1; beyond 50: a 0, b 0, c 1
    assert values["start_offset_beyond_ten_ms_fraction"].value == pytest.approx(5 / 9)
    assert values["start_offset_beyond_fifty_ms_fraction"].value == pytest.approx(1 / 3)
    # ends beyond 10 ms: a 0, b 2/3, c 1; beyond 50: a 0, b 0, c 1/2
    assert values["end_offset_beyond_ten_ms_fraction"].value == pytest.approx(5 / 9)
    assert values["end_offset_beyond_fifty_ms_fraction"].value == pytest.approx(1 / 6)
    # c's second event spans two SWRs: a 0, b 0, c 1/2 of the overlapping events
    assert values["several_swrs_fraction"].value == pytest.approx(1 / 6)
    # without it no end is beyond 50 ms (c's other end is at -50 ms, not beyond)
    assert values["one_swr_end_offset_beyond_fifty_ms_fraction"].value == 0.0


def test_boundary_timing_values_are_the_nine_shares_with_the_animals_range():
    """The six SWR-overlapping events: a (together, together); b (together,
    together), (later, earlier) twice; c (later, earlier), (later, later)."""
    values = _by_key(cohort.boundary_timing_values(_events(), "s"))
    assert len(values) == 9 * 4 + 3
    shares = {k: v.value for k, v in values.items() if k.endswith("_share")}
    assert sum(shares.values()) == pytest.approx(1.0)
    means = {
        k: v.value
        for k, v in values.items()
        if k.endswith("_animal_mean") and "both_ends" not in k
    }
    assert sum(means.values()) == pytest.approx(1.0)
    # both ends apart: a 0, b 2/3, c 1 (later-earlier and later-later)
    both = "timing_both_ends_differ_share"
    assert values[f"{both}_animal_mean"].value == pytest.approx((0 + 2 / 3 + 1) / 3)
    assert values[f"{both}_animal_min"].value == 0.0
    assert values[f"{both}_animal_max"].value == pytest.approx(1.0)
    # later-earlier, the mean over animals: (0 + 2/3 + 1/2) / 3
    assert values[
        "timing_start_later_end_earlier_share_animal_mean"
    ].value == pytest.approx(7 / 18)
    # the headline shares are the animals' means (pooled over the six events
    # they would be 2/6, 3/6 and 1/6): together-together a 1, b 1/3, c 0
    assert values["timing_start_together_end_together_share"].value == pytest.approx(
        4 / 9
    )
    assert values["timing_start_later_end_earlier_share"].value == pytest.approx(7 / 18)
    # later-later: a 0, b 0, c 1/2
    assert values["timing_start_later_end_later_share"].value == pytest.approx(1 / 6)
    # later-earlier: a 0, b 2/3, c 1/2
    assert values["timing_start_later_end_earlier_share_animal_min"].value == 0.0
    assert values[
        "timing_start_later_end_earlier_share_animal_max"
    ].value == pytest.approx(2 / 3)
    # the panel draws the animals' mean and range of the nine combinations; the
    # pooled shares and the share with both bounds apart no figure
    for key, value in values.items():
        drawn = not key.endswith("_share") and "both_ends" not in key
        assert value.figures == (("S2g",) if drawn else ()), key
    assert {v.questions for v in values.values()} == {("2b.4",)}
    assert "more than 10 ms later than the matched SWR's start" in (
        values["timing_start_later_end_earlier_share"].description
    )
