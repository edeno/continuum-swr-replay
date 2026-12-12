"""Which times lie inside a well visit (``event_definition/well_visits.py``)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.behavior.covariates.context import (
    behavioral_location_from_port_experiences,
)
from continuum_swr_replay.analysis.event_definition.analysis_exclusions import (
    NO_EXCLUSIONS,
)
from continuum_swr_replay.analysis.event_definition.well_visits import (
    in_analyzed_visit_time,
    in_well_visit,
    well_visit_index,
    window_in_analyzed_visit_time,
)

#: Two visits: [10, 20) and [40, 50) s.
_ARRIVALS = np.array([10.0, 40.0])
_DEPARTURES = np.array([20.0, 50.0])


def test_poke_in_is_inside_and_final_poke_out_is_outside():
    times = np.array([9.999, 10.0, 19.999, 20.0, 30.0, 40.0, 49.999, 50.0, 60.0])
    index = well_visit_index(times, _ARRIVALS, _DEPARTURES)
    np.testing.assert_array_equal(index, [-1, 0, 0, -1, -1, 1, 1, -1, -1])
    np.testing.assert_array_equal(
        in_well_visit(times, _ARRIVALS, _DEPARTURES), index >= 0
    )


def test_times_need_no_order_and_no_visits_means_no_time_inside():
    times = np.array([45.0, 5.0, 15.0])
    np.testing.assert_array_equal(
        well_visit_index(times, _ARRIVALS, _DEPARTURES), [1, -1, 0]
    )
    assert not in_well_visit(times, np.array([]), np.array([])).any()


def test_refuses_visits_out_of_order_or_of_unequal_length():
    with pytest.raises(ValueError, match="ascending"):
        well_visit_index(np.array([1.0]), _ARRIVALS[::-1], _DEPARTURES[::-1])
    with pytest.raises(ValueError, match="one length"):
        well_visit_index(np.array([1.0]), _ARRIVALS, _DEPARTURES[:1])


def test_equals_the_per_sample_state_of_the_table_builders():
    """The builders' per-sample ``at_well`` is this rule, on a random session."""
    rng = np.random.default_rng(0)
    gaps = rng.uniform(0.5, 6.0, size=80)
    edges = 100.0 + np.cumsum(gaps)
    arrivals, departures = edges[0::2], edges[1::2]
    # Consecutive visits are at different wells (re-pokes at one well are one visit).
    ports = (np.arange(arrivals.size) * 5) % 6
    experiences = pd.DataFrame(
        {
            "experience_id": np.arange(arrivals.size),
            "movement_trial_number": pd.array(
                [pd.NA, *range(arrivals.size - 1)], dtype="Int64"
            ),
            "is_initial_experience": [True] + [False] * (arrivals.size - 1),
            "is_boundary_derived": False,
            "outcome_observed": True,
            "port": ports,
            "patch": ports // 2 + 1,
            "arrival_time": arrivals,
            "departure_time": departures,
            "reward_on_time": np.nan,
            "outcome_known_time": arrivals + 0.1,
            "is_reward": False,
        }
    )
    times = np.sort(
        np.concatenate(
            [rng.uniform(95.0, edges[-1] + 5.0, size=4000), arrivals, departures]
        )
    )
    state = behavioral_location_from_port_experiences(times, experiences)
    inside = in_well_visit(times, arrivals, departures)
    np.testing.assert_array_equal(
        state["occupancy_state"].astype(object).to_numpy() == "at_well", inside
    )
    index = well_visit_index(times, arrivals, departures)
    np.testing.assert_array_equal(
        state["occupancy_well_id"].to_numpy(dtype=float, na_value=np.nan)[inside],
        experiences["port"].to_numpy()[index[inside]],
    )


def test_the_analyzed_visit_time_stops_at_the_cap():
    from continuum_swr_replay.analysis.event_definition.well_visits import (
        analyzed_visit_index,
        in_analyzed_visit_time,
    )

    arrivals, departures = np.array([0.0, 200.0]), np.array([100.0, 230.0])
    times = np.array([-1.0, 0.0, 59.9, 60.0, 60.1, 99.0, 150.0, 210.0, 230.0])
    np.testing.assert_array_equal(
        in_analyzed_visit_time(
            times, arrivals, departures, 60.0, exclusions=NO_EXCLUSIONS
        ),
        [False, True, True, True, False, False, False, True, False],
    )
    np.testing.assert_array_equal(
        analyzed_visit_index(
            times, arrivals, departures, 60.0, exclusions=NO_EXCLUSIONS
        ),
        [-1, 0, 0, 0, -1, -1, -1, 1, -1],
    )
    np.testing.assert_array_equal(
        in_analyzed_visit_time(
            times, arrivals, departures, None, exclusions=NO_EXCLUSIONS
        ),
        in_well_visit(times, arrivals, departures),
    )


# --- a window: by its start in the visit, by its whole span in the exclusions ----


def _camera_gap(start: float, end: float):
    from continuum_swr_replay.analysis.event_definition import analysis_exclusions as ax

    return ax.ActiveExclusions(
        ax.widened(
            pd.DataFrame(
                {"start_time": [start], "end_time": [end], "reason": ["camera_gap"]}
            )
        ),
        ax.active_reasons(None),
    )


def test_a_window_whose_tail_touches_an_exclusion_is_left_out_though_its_start_is_not():
    """The reviewers' case: an 8-sample event [10.000, 10.016] and a camera gap
    from 10.010 s. The per-sample mask keeps its first sample; the window rule
    leaves it out, as the tables' labels do."""
    gap = _camera_gap(10.010, 10.5)
    arrival, departure = np.array([0.0]), np.array([30.0])
    start = np.array([10.000])
    assert in_analyzed_visit_time(start, arrival, departure, exclusions=gap).all()
    assert not window_in_analyzed_visit_time(
        start, np.array([10.016]), arrival, departure, exclusions=gap
    ).any()


def test_a_window_ending_at_an_exclusion_s_start_is_left_out_one_ending_just_before_is_kept():
    gap = _camera_gap(10.010, 10.5)
    arrival, departure = np.array([0.0]), np.array([30.0])
    starts = np.array([10.0, 10.0, 10.5, 10.5 + 1e-9])
    ends = np.array([10.010, 10.010 - 1e-9, 10.6, 10.6])
    assert window_in_analyzed_visit_time(
        starts, ends, arrival, departure, exclusions=gap
    ).tolist() == [False, True, False, True]


def test_a_window_belongs_to_the_visit_and_the_cap_by_its_start():
    arrival, departure = np.array([10.0, 100.0]), np.array([50.0, 200.0])
    # starts before the first visit; starts in it and ends after its final
    # poke-out; starts exactly 60 s after the second visit's first poke-in;
    # starts later than the cap
    starts = np.array([9.99, 49.99, 160.0, 160.0 + 1e-9])
    ends = starts + 0.05
    assert window_in_analyzed_visit_time(
        starts, ends, arrival, departure, exclusions=NO_EXCLUSIONS
    ).tolist() == [False, True, True, False]
    with pytest.raises(ValueError, match="no earlier than"):
        window_in_analyzed_visit_time(
            starts, starts - 1, arrival, departure, exclusions=NO_EXCLUSIONS
        )


def test_the_window_rule_is_the_tables_labels_and_selection():
    """On random windows: window_in_analyzed_visit_time keeps exactly the rows a
    table labeled by exclusion_labels keeps under carries_active, among the
    windows that start in analyzed visit time."""
    from continuum_swr_replay.analysis.event_definition import analysis_exclusions as ax

    rng = np.random.default_rng(0)
    intervals = ax.widened(
        pd.DataFrame(
            {
                "start_time": [5.0, 20.0, 31.0, 40.0],
                "end_time": [6.0, 20.5, 31.0, 44.0],
                "reason": [
                    "noise_n2",
                    "camera_gap",
                    "time_away",
                    "after_last_poke_out",
                ],
            }
        )
    )
    exclusions = ax.ActiveExclusions(intervals, ax.active_reasons(None))
    starts = rng.uniform(0, 50, 2000)
    ends = starts + rng.uniform(0, 0.5, 2000)
    arrival, departure = np.array([0.0]), np.array([50.0])
    starts_in = in_analyzed_visit_time(
        starts, arrival, departure, exclusions=NO_EXCLUSIONS
    )
    labeled = ax.carries_active(ax.exclusion_labels(starts, ends, intervals))
    window = window_in_analyzed_visit_time(
        starts, ends, arrival, departure, exclusions=exclusions
    )
    assert labeled.any() and (~labeled & starts_in).any()
    np.testing.assert_array_equal(window, starts_in & ~labeled)
