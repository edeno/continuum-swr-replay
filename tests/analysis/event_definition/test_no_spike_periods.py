"""No-Spike periods: the non-local events' rule on the No-Spike state."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_definition.no_spike_periods import (
    level_outside_periods,
    no_spike_periods,
)

STEP = 0.002
"""The decode grid's step (s), 500 Hz."""


def _frame() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """200 samples from t = 0, one well visit over [0, 0.3) s. P(No-Spike) is 0.9
    in five runs, 0.5 elsewhere:

    - samples 10-19 (10 samples): kept;
    - samples 30-34 (5 samples): shorter than 7 samples, not a period;
    - samples 50-59: the animal moves at sample 55 (5 cm/s), dropped;
    - samples 80-89: sample 85 is in excluded time, dropped;
    - samples 170-179: starts at 0.34 s, after the visit, dropped.

    MUA is 1 everywhere but 5 inside the runs."""
    time = np.arange(200) * STEP
    probability = np.full(200, 0.5)
    mua = np.ones(200)
    for start, n in ((10, 10), (30, 5), (50, 10), (80, 10), (170, 10)):
        probability[start : start + n] = 0.9
        mua[start : start + n] = 5.0
    speed = np.zeros(200)
    speed[55] = 5.0
    excluded = np.zeros(200, dtype=bool)
    excluded[85] = True
    frame = pd.DataFrame(
        {
            "No-Spike_prob": probability,
            "head_speed": speed,
            "in_excluded_time": excluded,
            "MUA_zscore": mua,
        },
        index=pd.Index(time, name="time"),
    )
    return frame, np.array([0.0]), np.array([0.3])


def test_a_period_is_the_event_rule_on_the_no_spike_state_in_a_visit():
    frame, arrival, departure = _frame()
    periods = no_spike_periods(frame, arrival, departure)
    assert len(periods) == 1
    assert periods.loc[0, "start_time"] == pytest.approx(10 * STEP)
    assert periods.loc[0, "end_time"] == pytest.approx(19 * STEP)
    assert periods.loc[0, "duration"] == pytest.approx(9 * STEP)
    assert list(periods.columns) == ["start_time", "end_time", "duration"]


def test_the_threshold_is_strictly_above():
    frame, arrival, departure = _frame()
    frame.loc[frame.index[10:20], "No-Spike_prob"] = 0.8
    assert no_spike_periods(frame, arrival, departure).empty


@pytest.mark.parametrize(
    ("first_sample", "kept"),
    [(0, True), (145, True), (150, False)],
    ids=["starts_at_the_poke_in", "starts_inside_ends_after", "starts_at_the_poke_out"],
)
def test_a_period_belongs_to_the_visit_it_starts_in(first_sample, kept):
    """One visit from sample 0 to sample 150 (its final poke-out, not in the
    visit). A 10-sample period counts when its first sample is in the visit,
    whether or not it ends there."""
    time = np.arange(200) * STEP
    probability = np.full(200, 0.5)
    probability[first_sample : first_sample + 10] = 0.9
    frame = pd.DataFrame(
        {
            "No-Spike_prob": probability,
            "head_speed": 0.0,
            "in_excluded_time": False,
        },
        index=pd.Index(time, name="time"),
    )

    periods = no_spike_periods(frame, time[[0]], time[[150]])

    assert len(periods) == int(kept)


def _level_frame() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """400 samples, one well visit over the first 100. The signal is 1 on the
    20 samples the level is taken over and 9 on every other sample:

    - samples 0-9 and 90-99: in the visit, immobile, analyzed, in no period (1);
    - samples 10-39: the one No-Spike period (9);
    - samples 40-64: the animal moves (9);
    - samples 65-89: excluded time (9);
    - samples 100-399: after the visit (9).

    Each group of 9s is larger than the 20 samples of 1, so the median is 1 only
    when all four restrictions are applied."""
    time = np.arange(400) * STEP
    probability = np.full(400, 0.5)
    probability[10:40] = 0.9
    speed = np.zeros(400)
    speed[40:65] = 5.0
    excluded = np.zeros(400, dtype=bool)
    excluded[65:90] = True
    signal = np.full(400, 9.0)
    signal[:10] = signal[90:100] = 1.0
    frame = pd.DataFrame(
        {
            "No-Spike_prob": probability,
            "head_speed": speed,
            "in_excluded_time": excluded,
            "MUA_zscore": signal,
        },
        index=pd.Index(time, name="time"),
    )
    return frame, time[[0]], time[[100]]


def test_the_level_outside_periods_is_over_immobile_analyzed_time_in_a_visit():
    frame, arrival, departure = _level_frame()
    periods = no_spike_periods(frame, arrival, departure)
    assert periods[["start_time", "end_time"]].to_numpy().tolist() == [
        [frame.index[10], frame.index[39]]
    ]

    level = level_outside_periods(frame, periods, arrival, departure, "MUA_zscore")

    assert level == 1.0


@pytest.mark.parametrize(
    "lift",
    [
        lambda frame, periods, visit: (frame, periods.iloc[:0], visit),
        lambda frame, periods, visit: (frame.assign(head_speed=0.0), periods, visit),
        lambda frame, periods, visit: (
            frame.assign(in_excluded_time=False),
            periods,
            visit,
        ),
        lambda frame, periods, visit: (frame, periods, (visit[0], frame.index[[-1]])),
    ],
    ids=["no_period", "no_movement", "no_excluded_time", "visit_to_the_end"],
)
def test_each_restriction_of_the_level_removes_samples(lift):
    """With any one of the four restrictions lifted, that group's 9s outnumber
    the 1s and the level is 9."""
    frame, arrival, departure = _level_frame()
    periods = no_spike_periods(frame, arrival, departure)

    frame, periods, (arrival, departure) = lift(frame, periods, (arrival, departure))

    assert (
        level_outside_periods(frame, periods, arrival, departure, "MUA_zscore") == 9.0
    )


def test_a_frame_without_a_column_is_refused():
    frame, arrival, departure = _frame()
    with pytest.raises(ValueError, match="in_excluded_time"):
        no_spike_periods(frame.drop(columns="in_excluded_time"), arrival, departure)
