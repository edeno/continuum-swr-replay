"""The events summary's builder ``reported/events/signals.py``: the brain-state signals around the events.

Each test calls one builder function on a hand-made input whose statistics all
differ, so a value filed under a neighboring key (the other class, the other
bound, the other detector) fails.
"""

from __future__ import annotations

import pandas as pd
import pytest

from continuum_swr_replay.reported.events import (
    signals,
)
from continuum_swr_replay.reported.events.properties import (
    property_values,
    start_distance_values,
)
from tests.support._events_values import (
    _by_key,
    _numbers,
    _property_events,
    _signal_tables,
)


def test_brain_state_values_name_each_signal_class_and_reference():
    values = _by_key(
        signals.brain_state_values(*_signal_tables(), "s")
        + signals.gamma_z_values(*_signal_tables(), "s")
    )
    numbers = {key: value.value for key, value in values.items()}
    for k, signal in enumerate(signals._SIGNAL_EVENT_COLUMNS):
        own = {
            key.removeprefix(f"{signal}_"): number
            for key, number in numbers.items()
            if key.startswith(f"{signal}_")
        }
        expected = {
            "running_reference": 10 * k + 4.0,
            "rest_reference": 10 * k + 1.8,
            "median_non_swr": 10 * k + 1.5,
            "median_swr": 10 * k + 5.0,
            # non-SWR: 1.5 is below running (4) and not above rest (1.8)
            "animals_below_running_non_swr": 1,
            "animals_above_rest_non_swr": 0,
            # SWR: 5 is not below running and is above rest
            "animals_below_running_swr": 0,
            "animals_above_rest_swr": 1,
        }
        if signal == "theta":
            # of the SWR events, 7 reaches the running level and 3 does not
            expected |= {"like_fraction_non_swr": 0.0, "like_fraction_swr": 0.5}
        if signal.endswith("gamma"):
            # Gamma is compared with windows as long as each class's events.
            expected = {
                "median_non_swr": 10 * k + 1.5,
                "median_swr": 10 * k + 5.0,
                "rest_matched_reference_non_swr": 10 * k + 1.2,
                "rest_matched_reference_swr": 10 * k + 5.5,
                "running_matched_reference_non_swr": 10 * k + 4.5,
                "running_matched_reference_swr": 10 * k + 4.8,
                # non-SWR: 1.5 is above its windows' rest (1.2), below running (4.5)
                "animals_above_rest_non_swr": 1,
                "animals_below_running_non_swr": 1,
                # SWR: 5 is not above its windows' rest (5.5), though it is above
                # the median of single rest bins (1.8); nor below running (4.8)
                "animals_above_rest_swr": 0,
                "animals_below_running_swr": 0,
            }
        assert own == pytest.approx(expected), signal
    assert values["ripple_median_swr"].figures == ("2g",)
    assert values["mua_median_swr"].figures == ("2g",)
    assert values["theta_median_swr"].figures == ("2g",)


def test_gamma_db_values_name_each_band_and_class():
    reference = pd.DataFrame(
        {
            "animal": ["a", "a", "b"],
            "slow_gamma_db_non_swr": [1.0, 3.0, -1.0],
            "slow_gamma_db_swr": [2.0, 4.0, 6.0],
            "fast_gamma_db_non_swr": [-3.0, -1.0, -2.0],
            "fast_gamma_db_swr": [0.5, 0.7, -0.2],
        }
    )
    assert _numbers(signals.gamma_db_values(reference, "s")) == {
        # each animal's median over its epochs, then the mean over animals: a
        # (1, 3) 2, b -1 (the median over the three epochs would be 1)
        "slow_gamma_db_median_non_swr": pytest.approx(0.5),
        "slow_gamma_db_animals_above_rest_non_swr": 1,
        # a (2, 4) 3, b 6 (over the epochs: 4)
        "slow_gamma_db_median_swr": pytest.approx(4.5),
        "slow_gamma_db_animals_above_rest_swr": 2,
        # a (-3, -1) -2, b -2
        "fast_gamma_db_median_non_swr": pytest.approx(-2.0),
        "fast_gamma_db_animals_above_rest_non_swr": 0,
        # a (0.5, 0.7) 0.6, b -0.2 (over the epochs: 0.5)
        "fast_gamma_db_median_swr": pytest.approx(0.2),
        "fast_gamma_db_animals_above_rest_swr": 1,
    }


def test_the_values_read_from_another_output_have_a_builder_of_their_own():
    """The summary pends the values of a stale output by their builder: the
    gamma pass's are ``gamma_z_values``', the start-distance output's
    ``start_distance_values``'; the event table's are in neither."""
    gamma = _by_key(signals.gamma_z_values(*_signal_tables(), "s"))
    assert len(gamma) == 20
    assert {key.split("_")[0] for key in gamma} == {"slow", "fast"}
    assert {v.function for v in gamma.values()} == {"gamma_z_values"}
    brain_state = _by_key(signals.brain_state_values(*_signal_tables(), "s"))
    assert {key.split("_")[0] for key in brain_state} == {"theta", "ripple", "mua"}

    start = _by_key(start_distance_values(_property_events(), "s"))
    assert set(start) == {
        "start_distance_median_non_swr",
        "start_distance_median_swr",
        "start_distance_animals_in_direction",
    }
    assert {v.function for v in start.values()} == {"start_distance_values"}
    properties = property_values(_property_events(), "s")
    assert not {v.key for v in properties} & set(start)
