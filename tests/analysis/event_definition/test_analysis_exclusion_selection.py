"""The analysis exclusions in the tables and the selection: the builders' labels,
the row and sample selection, the recorded subset, the series setting.

With no run pinned nothing changes: no label column is written, the selection
keeps what it kept, the recorded subset and the series' settings id are as
before. With a run pinned the labels are written, a table without them is
refused, and the active reasons leave the selection. Offline.
"""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay import pinned_runs
from continuum_swr_replay.analysis.event_definition import analysis_exclusions as ax
from continuum_swr_replay.analysis.event_definition import cohort_selection as cs
from continuum_swr_replay.analysis.event_definition.well_visits import (
    analyzed_visit_index,
    in_analyzed_visit_time,
)
from continuum_swr_replay.analysis.event_tables.exclusion_labels import (
    attach_exclusion_labels,
    exclusion_label_columns,
)
from continuum_swr_replay.analysis.replay_models import series_form, series_readings
from continuum_swr_replay.analysis.replay_models.visit_cohort import (
    _in_active_exclusion,
)
from tests.support._swr_inventory_fixtures import (
    use_analysis_only_run,
    write_analysis_only_run,
)

EPOCH = "j1620210706_02_r1_HPC"
KEY = {"animal": "j16", "session_date": 20210706, "epoch": "02_r1"}
INTERVALS = [
    (110.0, 112.0, "lost_tracking_moved"),
    (130.0, 131.0, "noise_n2"),  # reach 0.3 s: [129.7, 131.3]
    (0.0, 101.0, "before_first_poke_in"),  # stored, not active by default
]


def _events() -> pd.DataFrame:
    return pd.DataFrame(
        {
            **KEY,
            "event_id": [1, 2, 3, 4, 5],
            "event_start_s": [100.5, 111.0, 131.2, 150.0, 170.0],
            "event_end_s": [100.6, 111.1, 131.25, 150.1, 170.1],
            "visit_context": ["in_visit"] * 5,
            "time_since_visit_start_s": [1.0, 2.0, 3.0, 4.0, 70.0],
        }
    )


@pytest.fixture
def pinned(tmp_path, monkeypatch):
    use_analysis_only_run(
        monkeypatch, write_analysis_only_run(tmp_path, {EPOCH: INTERVALS})
    )


def test_with_no_run_pinned_no_label_is_written_and_the_selection_is_unchanged():
    events = _events()
    assert exclusion_label_columns() == ()
    assert attach_exclusion_labels(events, "event_start_s", "event_end_s") is events
    kept = cs.select_analyzed_events(events)
    assert kept["event_id"].tolist() == [1, 2, 3, 4]  # the cap only
    assert cs.analyzed_subset() == cs.ANALYZED_SUBSET
    assert cs.analyzed_subset(["time_away"]) == cs.ANALYZED_SUBSET


def test_with_a_run_pinned_the_labels_are_written_and_the_active_reasons_leave(pinned):
    labeled = attach_exclusion_labels(_events(), "event_start_s", "event_end_s")
    assert labeled[ax.LABEL_COLUMN].tolist() == [
        "before_first_poke_in",
        "lost_tracking_moved",
        "noise_n2",
        "",
        "",
    ]
    assert cs.select_analyzed_events(labeled)["event_id"].tolist() == [1, 4]
    assert cs.select_analyzed_events(labeled, active_exclusions=())[
        "event_id"
    ].tolist() == [1, 2, 3, 4]
    assert cs.select_analyzed_events(
        labeled, active_exclusions=["before_first_poke_in"]
    )["event_id"].tolist() == [2, 3, 4]
    with pytest.raises(ValueError, match="ANALYSIS_ONLY_INTERVALS_RUN"):
        cs.select_analyzed_events(_events())
    subset = cs.analyzed_subset()
    assert subset.startswith(cs.ANALYZED_SUBSET)
    assert "lost_tracking_at_first_poke, lost_tracking_moved, camera_gap" in subset


def test_a_malformed_label_is_refused(pinned):
    labeled = _events().assign(**{ax.LABEL_COLUMN: "noise_n2+lost_tracking_moved"})
    with pytest.raises(ValueError, match="malformed"):
        cs.select_analyzed_events(labeled)


def test_the_per_sample_selection_leaves_out_the_active_reasons(pinned):
    times = np.array([100.5, 111.0, 129.8, 140.0])
    arrival, departure = np.array([100.0]), np.array([160.0])
    exclusions = ax.active_epoch_exclusions(EPOCH)
    assert list(
        in_analyzed_visit_time(times, arrival, departure, exclusions=exclusions)
    ) == [True, False, False, True]
    assert in_analyzed_visit_time(
        times, arrival, departure, exclusions=ax.NO_EXCLUSIONS
    ).all()
    assert list(
        analyzed_visit_index(times, arrival, departure, exclusions=exclusions)
    ) == [0, -1, -1, 0]
    with pytest.raises(TypeError):
        in_analyzed_visit_time(times, arrival, departure)  # type: ignore[call-arg]


def test_a_rate_bin_touching_an_active_interval_is_left_out(pinned):
    bins = pd.DataFrame(
        {
            **KEY,
            "bin_start_s": [108.0, 109.9, 112.0, 113.0],
            "bin_end_s": [109.0, 110.9, 113.0, 114.0],
        }
    )
    assert _in_active_exclusion(bins, "bin_start_s", "bin_end_s", None).tolist() == [
        False,
        True,
        True,  # touches the interval's end
        False,
    ]
    assert not _in_active_exclusion(bins, "bin_start_s", "bin_end_s", ()).any()


def test_the_series_setting_parses_and_keeps_the_settings_id_at_its_default():
    assert series_form.exclusion_reasons("default") is None
    assert series_form.exclusion_reasons("none") == ()
    assert series_form.exclusion_reasons("time_away, camera_gap") == (
        "camera_gap",
        "time_away",
    )
    with pytest.raises(ValueError, match="unknown"):
        series_form.exclusion_reasons("handling")
    default = series_form.VisitRateSettings()
    chosen = series_form.VisitRateSettings(analysis_exclusions=("time_away",))
    assert default.analysis_exclusions is None
    assert series_readings.settings_id(default) != series_readings.settings_id(chosen)
    # a copy pickled before the setting existed reads back with the default
    state = dict(default.__dict__)
    del state["analysis_exclusions"]
    old = series_form.VisitRateSettings.__new__(series_form.VisitRateSettings)
    old.__setstate__(state)
    assert old == default
    assert series_readings.settings_id(old) == series_readings.settings_id(default)
    assert pickle.loads(pickle.dumps(chosen)) == chosen


def test_no_run_is_pinned_by_default():
    assert pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN is None
