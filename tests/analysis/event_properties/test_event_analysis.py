"""Unit tests for event analysis utilities.

Tests functions for characterizing detected events: event time extraction
and duration conversion.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_properties.event_analysis import (
    get_event_durations_ms,
    get_event_start_end_times,
)


def _event_start_end_times_reference(data, event_col, group_cols):
    """The pre-delegation implementation, kept to pin the rewrite to it."""
    event_times = (
        data.reset_index(names="time")
        .groupby(group_cols + [event_col])
        .agg(start_time=("time", "min"), end_time=("time", "max"))
        .reset_index()
    )
    event_times = event_times[event_times[event_col] > 0]
    event_times["duration"] = event_times["end_time"] - event_times["start_time"]
    return event_times


def test_event_start_end_times_match_the_reference_implementation():
    """Delegating to intervals_from_labels changes no value, dtype or order.

    Two animals and two epochs on 500 Hz time axes that overlap in time, with
    random event labels (IDs reused across sessions, gaps between IDs). Only
    the index differs: the old one kept the labels of the dropped ID-0 rows.
    """
    rng = np.random.default_rng(0)
    frames = []
    for animal, day, epoch, t0 in [
        ("b", 20200102, "04_r2", 10.0),
        ("a", 20200101, "02_r1", 0.0),
        ("a", 20200101, "04_r2", 5.0),
    ]:
        time = t0 + np.arange(2000) / 500.0
        labels = np.zeros(time.size, dtype=np.int64)
        for event_id in (1, 2, 4, 7):
            start = rng.integers(0, time.size - 60)
            labels[start : start + rng.integers(1, 60)] = event_id
        frames.append(
            pd.DataFrame(
                {"animal": animal, "day": day, "epoch": epoch, "event": labels},
                index=pd.Index(time, name="time"),
            )
        )
    data = pd.concat(frames)
    group_cols = ["animal", "day", "epoch"]

    expected = _event_start_end_times_reference(data, "event", group_cols)
    result = get_event_start_end_times(data, event_col="event")

    assert len(result) > 0
    pd.testing.assert_frame_equal(
        result, expected.reset_index(drop=True), check_exact=True
    )


class TestGetEventStartEndTimes:
    """Test extracting start/end times from event labels."""

    @pytest.fixture
    def labeled_events(self) -> pd.DataFrame:
        """Create labeled event data."""
        time = np.arange(0.0, 1.0, 0.01)  # 100 time points, 10 ms spacing
        # Event 1: indices 10-19 (10 points = 90 ms duration)
        # Event 2: indices 30-44 (15 points = 140 ms duration)
        # Event 3: indices 60-69 (10 points = 90 ms duration)
        event_labels = np.zeros(len(time), dtype=int)
        event_labels[10:20] = 1
        event_labels[30:45] = 2
        event_labels[60:70] = 3

        return pd.DataFrame(
            {
                "animal": ["mouse1"] * len(time),
                "day": [20200101] * len(time),
                "epoch": ["01_r1"] * len(time),
                "event": event_labels,
            },
            index=time,
        )

    def test_label_to_interval_conversion(self, labeled_events):
        """Should correctly convert event labels to start/end times."""
        result = get_event_start_end_times(labeled_events, event_col="event")

        # Should have 3 events
        assert len(result) == 3

        # Check event IDs
        assert set(result["event"]) == {1, 2, 3}

        # Check start times
        assert result[result["event"] == 1]["start_time"].iloc[0] == pytest.approx(0.10)
        assert result[result["event"] == 2]["start_time"].iloc[0] == pytest.approx(0.30)
        assert result[result["event"] == 3]["start_time"].iloc[0] == pytest.approx(0.60)

        # Check end times
        assert result[result["event"] == 1]["end_time"].iloc[0] == pytest.approx(0.19)
        assert result[result["event"] == 2]["end_time"].iloc[0] == pytest.approx(0.44)
        assert result[result["event"] == 3]["end_time"].iloc[0] == pytest.approx(0.69)

    def test_duration_calculation(self, labeled_events):
        """Should correctly calculate event durations."""
        result = get_event_start_end_times(labeled_events, event_col="event")

        # Event 1: 0.19 - 0.10 = 0.09 s
        # Event 2: 0.44 - 0.30 = 0.14 s
        # Event 3: 0.69 - 0.60 = 0.09 s

        assert result[result["event"] == 1]["duration"].iloc[0] == pytest.approx(0.09)
        assert result[result["event"] == 2]["duration"].iloc[0] == pytest.approx(0.14)
        assert result[result["event"] == 3]["duration"].iloc[0] == pytest.approx(0.09)

    def test_non_events_excluded(self, labeled_events):
        """Non-events (event_col == 0) should be excluded."""
        result = get_event_start_end_times(labeled_events, event_col="event")

        # Should not contain event ID 0
        assert 0 not in result["event"].values

    def test_empty_data_returns_empty(self):
        """Empty input should return empty DataFrame with correct columns."""
        data = pd.DataFrame(
            {"animal": [], "day": [], "epoch": [], "event": []}, index=pd.Index([])
        )

        result = get_event_start_end_times(data, event_col="event")

        assert len(result) == 0
        assert "start_time" in result.columns
        assert "end_time" in result.columns
        assert "duration" in result.columns
        assert "event" in result.columns

    def test_only_non_events_returns_empty(self, labeled_events):
        """Data with only event=0 should return empty DataFrame."""
        labeled_events["event"] = 0  # All non-events

        result = get_event_start_end_times(labeled_events, event_col="event")

        assert len(result) == 0
        assert "duration" in result.columns

    def test_missing_event_col_raises_error(self, labeled_events):
        """Missing event column should raise ValueError."""
        with pytest.raises(
            ValueError, match=r"lacks required column\(s\) \['nonexistent'\]"
        ):
            get_event_start_end_times(labeled_events, event_col="nonexistent")

    def test_named_time_index(self, labeled_events):
        """Should handle DataFrames whose index already has a name."""
        # Real ``data_over_time`` frames have index.name == "time", which
        # used to break the previous reset_index/agg pair that hard-coded
        # the column name "index".
        labeled_events.index.name = "time"

        result = get_event_start_end_times(labeled_events, event_col="event")

        assert len(result) == 3
        assert result[result["event"] == 1]["start_time"].iloc[0] == pytest.approx(0.10)
        assert result[result["event"] == 1]["end_time"].iloc[0] == pytest.approx(0.19)

    def test_custom_group_cols(self):
        """Should work with custom grouping columns."""
        time = np.arange(0.0, 0.1, 0.01)
        data = pd.DataFrame(
            {
                "session": ["A"] * len(time),
                "trial": [1] * len(time),
                "event": np.array([0, 0, 1, 1, 1, 0, 0, 2, 2, 0]),
            },
            index=time,
        )

        result = get_event_start_end_times(
            data, event_col="event", group_cols=["session", "trial"]
        )

        # Should have 2 events
        assert len(result) == 2
        assert "session" in result.columns
        assert "trial" in result.columns


class TestGetEventDurationsMs:
    """Test conversion of event durations from seconds to milliseconds."""

    def test_unit_conversion(self):
        """Should correctly convert seconds to milliseconds."""
        event_times = pd.DataFrame(
            {
                "event": [1, 2, 3],
                "start_time": [1.0, 2.0, 3.0],
                "end_time": [1.05, 2.12, 3.08],
                "duration": [0.05, 0.12, 0.08],  # in seconds
            }
        )

        result = get_event_durations_ms(event_times)

        # Check conversion: seconds * 1000 = milliseconds
        assert result.iloc[0] == pytest.approx(50.0)
        assert result.iloc[1] == pytest.approx(120.0)
        assert result.iloc[2] == pytest.approx(80.0)

    def test_missing_duration_column_raises_error(self):
        """Should raise ValueError if duration column is missing."""
        event_times = pd.DataFrame({"event": [1, 2], "start_time": [1.0, 2.0]})

        with pytest.raises(ValueError, match="duration"):
            get_event_durations_ms(event_times)

    def test_empty_dataframe_returns_empty_series(self):
        """Empty DataFrame should return empty Series."""
        event_times = pd.DataFrame({"duration": []})

        result = get_event_durations_ms(event_times)

        assert len(result) == 0
        assert isinstance(result, pd.Series)

    def test_preserves_series_properties(self):
        """Should preserve index and return Series."""
        event_times = pd.DataFrame(
            {"event": [1, 2, 3], "duration": [0.05, 0.12, 0.08]}, index=[10, 20, 30]
        )

        result = get_event_durations_ms(event_times)

        assert isinstance(result, pd.Series)
        # Index should be preserved from DataFrame
        assert list(result.index) == [10, 20, 30]
