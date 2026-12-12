"""The non-local event rule's minimum: 15 ms is 8 samples on the 2 ms decode grid.

The decode's timestamps are near 1.6e9 s, where float64 resolves only about
2.4e-7 s, so the steps between them read 1.99985 ms or 2.0000935 ms and the
median step is 2.0000935 ms. Then 15 ms is 7.49965 samples. The rule counts
samples so that this rounds to 8, as 7.5 does on an exact 2 ms grid
(``docs/known_issues/nonlocal_minimum_duration_rounding.md``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from continuum_swr_replay.analysis.event_definition.immobility import (
    EventDefinitionError,
)
from continuum_swr_replay.analysis.event_definition.nonlocal_event_rule import (
    detect_nonlocal_events,
    get_confident_times,
    minimum_run_samples,
    validate_nonlocal_event_minimum_contract,
)
from continuum_swr_replay.parameters import NON_LOCAL_MINIMUM_DURATION_S

N_TIME = 1_000


def clock_grid(step_s: float, start_s: float = 1.6e9) -> np.ndarray:
    """A grid made as the decode's timestamps are: a large clock value plus
    multiples of the step, in float64."""
    return start_s + step_s * np.arange(N_TIME)


def exact_grid(step_s: float) -> np.ndarray:
    return step_s * np.arange(N_TIME)


def test_the_clock_grid_reads_the_decodes_median_step():
    step = np.median(np.diff(clock_grid(0.002)))
    assert step == pytest.approx(2.0000935e-3, abs=1e-9)
    # without the clock's tolerance, 15 ms rounds to 7 samples here
    assert int(np.floor(0.015 / step + 0.5 + 1e-6)) == 7


@pytest.mark.parametrize("grid", [clock_grid, exact_grid])
@pytest.mark.parametrize(
    ("duration_s", "step_s", "expected"),
    [
        (0.015, 0.002, 8),  # 7.5 samples, half up
        (0.014, 0.002, 7),
        (0.016, 0.002, 8),
        (0.020, 0.002, 10),
        (0.100, 0.002, 50),
        (0.001, 0.002, 1),  # 0.5 samples, half up
        (0.0, 0.002, 1),  # at least one sample
        (0.015, 0.005, 3),
        (0.0125, 0.005, 3),  # 2.5 samples, half up
        (0.012, 0.005, 2),  # 2.4 samples
        (0.015, 0.001, 15),
        (0.0155, 0.001, 16),  # 15.5 samples, half up
    ],
)
def test_minimum_run_samples_against_counts_by_hand(grid, duration_s, step_s, expected):
    assert minimum_run_samples(grid(step_s), duration_s) == expected


@pytest.mark.parametrize("grid", [clock_grid, exact_grid])
def test_a_gap_in_the_time_axis_does_not_change_the_count(grid):
    """The step is the median of the steps: a 10 s gap moves the mean step
    (and (last - first) / (n - 1)) to about 12 ms, where 15 ms would be 1
    sample, but not the median."""
    time = grid(0.002)
    with_gap = np.concatenate([time[:500], time[500:] + 10.0])
    assert np.mean(np.diff(with_gap)) > 0.01
    assert minimum_run_samples(with_gap, 0.015) == 8


@pytest.mark.parametrize(
    ("duration_s", "on_clock_grid", "on_exact_grid"),
    [
        # 7.4990 nominal samples: below the half on both grids
        (0.014998, 7, 7),
        # 7.49975 nominal samples: within the clock's tolerance of the half
        (0.0149995, 8, 7),
        (0.015, 8, 8),
        (0.015002, 8, 8),
    ],
)
def test_the_tolerance_near_a_half_sample(duration_s, on_clock_grid, on_exact_grid):
    """The tolerance is the error that one float64 spacing of the clock
    (2.4e-7 s near 1.6e9 s) in the median step makes in the count: samples x
    spacing / step, about 9e-4 samples for 15 ms on the 2 ms clock grid, plus
    1e-6. A duration within it of a half sample rounds up on that grid; on a
    grid near 0 s the spacing is negligible and only the 1e-6 is left."""
    assert minimum_run_samples(clock_grid(0.002), duration_s) == on_clock_grid
    assert minimum_run_samples(exact_grid(0.002), duration_s) == on_exact_grid


def test_minimum_run_samples_of_fewer_than_two_samples_is_one():
    assert minimum_run_samples(np.array([1.6e9]), 0.015) == 1
    assert minimum_run_samples(np.array([]), 0.015) == 1


def test_minimum_run_samples_refuses_a_grid_with_no_step():
    with pytest.raises(ValueError, match="median timestamp step"):
        minimum_run_samples(np.full(10, 1.6e9), 0.015)


def runs_of(time: np.ndarray, lengths: list[int]) -> xr.DataArray:
    """Probability 0.9 over runs of the given lengths, 20 samples apart."""
    probability = np.zeros(time.size)
    start = 10
    for length in lengths:
        probability[start : start + length] = 0.9
        start += length + 20
    return xr.DataArray(probability, dims="time", coords={"time": time})


@pytest.mark.parametrize("grid", [clock_grid, exact_grid])
def test_on_the_decode_grid_seven_samples_are_not_an_event_and_eight_are(grid):
    time = grid(0.002)
    events = get_confident_times(runs_of(time, [6, 7, 8, 9]))
    assert len(events) == 2
    start = np.searchsorted(time, events["start_time"].to_numpy())
    stop = np.searchsorted(time, events["end_time"].to_numpy())
    assert (stop - start + 1).tolist() == [8, 9]
    # 8 samples span 14 ms between the first and the last
    assert events["duration"].iloc[0] == pytest.approx(0.014, abs=1e-6)


@pytest.mark.parametrize("grid", [clock_grid, exact_grid])
def test_on_a_5_ms_grid_15_ms_is_three_samples(grid):
    time = grid(0.005)
    events = get_confident_times(runs_of(time, [2, 3, 4]))
    start = np.searchsorted(time, events["start_time"].to_numpy())
    stop = np.searchsorted(time, events["end_time"].to_numpy())
    assert (stop - start + 1).tolist() == [3, 4]


def test_the_whole_rule_drops_a_seven_sample_run_on_the_decode_grid():
    time = clock_grid(0.002)
    events, labels = detect_nonlocal_events(
        runs_of(time, [7, 8]), np.zeros(time.size), time
    )
    assert len(events) == 1
    assert labels.to_numpy().max() == 1
    assert int((labels.to_numpy() == 1).sum()) == 8


def labeled_frame(time: np.ndarray, lengths: list[int]) -> pd.DataFrame:
    labels = np.zeros(time.size, dtype=np.int64)
    start = 10
    for label, length in enumerate(lengths, start=1):
        labels[start : start + length] = label
        start += length + 20
    return pd.DataFrame({"non_local_event": labels}, index=pd.Index(time, name="time"))


def test_the_minimum_contract_refuses_a_frame_with_a_seven_sample_label():
    frame = labeled_frame(clock_grid(0.002), [8, 7, 12])
    with pytest.raises(EventDefinitionError, match=r"shorter than .*8 samples"):
        validate_nonlocal_event_minimum_contract(frame)


def test_the_minimum_contract_accepts_labels_of_at_least_eight_samples():
    validate_nonlocal_event_minimum_contract(
        labeled_frame(clock_grid(0.002), [8, 9, 30])
    )
    validate_nonlocal_event_minimum_contract(labeled_frame(clock_grid(0.002), []))


def test_the_minimum_contract_reads_another_minimum():
    frame = labeled_frame(clock_grid(0.002), [7, 12])
    validate_nonlocal_event_minimum_contract(frame, minimum_duration=0.014)
    assert NON_LOCAL_MINIMUM_DURATION_S == 0.015
