"""The analysis-only intervals: their stored run, the rule's widening and drop
reasons, and how analyzed time reads them.

What these pin: a run is written and read as the other per-epoch runs (a table
and a record per epoch, a manifest that names its folder, each file's sha256);
excluded time is the artifact mask widened by 0.3 s and each analysis-only
interval widened by its reason's reach (0.3 s for the two noise rules, none for
the behavioral reasons); every dropped event keeps the reason of the interval
it falls in; with no run pinned nothing changes; and a decoder's own frame never
reads them. Offline: every run is written under ``tmp_path``.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay import pinned_runs
from continuum_swr_replay.analysis.event_definition import analyzed_time, swr_source
from continuum_swr_replay.analysis.event_definition.analysis_only_intervals import (
    INTERVAL_COLUMNS,
    AnalysisOnlyRunError,
    empty_intervals,
    epoch_analysis_only_intervals,
    intervals_path,
    make_intervals,
    read_epoch_intervals,
    write_intervals,
)
from continuum_swr_replay.analysis.event_definition.eligibility import (
    ANALYSIS_ONLY_REACH_S,
    ANALYSIS_ONLY_REASONS,
    ARTIFACT_REACH_S,
    DropReason,
    artifact_drop_reasons,
    excluded_time,
    widened_analysis_only,
)
from continuum_swr_replay.analysis.event_definition.swr_source import SwrSourceError
from continuum_swr_replay.tables.io import SWR_SOURCE_ATTR
from tests.support._swr_inventory_fixtures import (
    ANALYSIS_ONLY_RUN_ID,
    use_analysis_only_run,
    use_swr_source,
    write_analysis_only_run,
    write_artifact_run,
    write_swr_inventory,
)

EPOCH = "j1620210706_02_r1_HPC"
TIME = np.round(100.0 + np.arange(5000) / 500.0, 6)
"""A 500 Hz decode grid, 100.000-109.998 s."""
NO_MASK = pd.DataFrame({"start_time": [], "end_time": []}, dtype=float)


def _intervals(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["start_time", "end_time", "reason"])


# ---------------------------------------------------------------- the rule


def test_every_reason_is_a_drop_reason_with_a_reach():
    assert set(ANALYSIS_ONLY_REASONS) <= {reason.value for reason in DropReason}
    assert ANALYSIS_ONLY_REACH_S == {
        "reference_noise": ARTIFACT_REACH_S,
        "same_size_marks": ARTIFACT_REACH_S,
        "camera_gap": 0.0,
        "lost_tracking_at_first_poke": 0.0,
        "lost_tracking_moved": 0.0,
        "excursion": 0.0,
        "before_first_poke_in": 0.0,
        "after_last_poke_out": 0.0,
    }


def test_excluded_time_widens_each_interval_by_its_reasons_reach():
    mask = pd.DataFrame({"start_time": [10.0], "end_time": [11.0]})
    intervals = _intervals(
        [
            (20.0, 21.0, "reference_noise"),
            (30.0, 31.0, "lost_tracking_moved"),
            (11.2, 11.5, "excursion"),  # meets the mask's reach: merged
        ]
    )

    np.testing.assert_allclose(
        excluded_time(mask, intervals).to_numpy(),
        [[9.7, 11.5], [19.7, 21.3], [30.0, 31.0]],
    )
    # none pinned: the mask's excluded time, as before
    pd.testing.assert_frame_equal(excluded_time(mask, None), excluded_time(mask))
    pd.testing.assert_frame_equal(
        excluded_time(mask, intervals.iloc[:0]), excluded_time(mask)
    )
    np.testing.assert_allclose(
        excluded_time(NO_MASK, intervals.iloc[1:2]).to_numpy(), [[30.0, 31.0]]
    )


def test_an_unknown_reason_has_no_reach():
    with pytest.raises(ValueError, match="no reach"):
        widened_analysis_only(_intervals([(0.0, 1.0, "handling")]))


def test_each_event_takes_the_reason_of_the_interval_it_falls_in():
    mask = pd.DataFrame({"start_time": [10.0], "end_time": [11.0]})
    intervals = _intervals(
        [
            (20.0, 21.0, "reference_noise"),
            (30.0, 31.0, "same_size_marks"),
            (40.0, 41.0, "camera_gap"),
            (50.0, 51.0, "lost_tracking_at_first_poke"),
            (60.0, 61.0, "lost_tracking_moved"),
            (70.0, 71.0, "excursion"),
            (0.0, 5.0, "before_first_poke_in"),
            (90.0, 99.0, "after_last_poke_out"),
            (10.5, 12.0, "excursion"),  # under the mask: the mask's reason
            (35.0, 36.0, "reference_noise"),  # both noise rules: REF first
            (35.0, 36.0, "same_size_marks"),
        ]
    )
    events = np.array(
        [
            (20.5, 20.6),  # in a REF block
            (21.2, 21.25),  # within its reach
            (30.5, 30.6),
            (40.5, 40.6),
            (50.5, 50.6),
            (60.5, 60.6),
            (70.5, 70.6),
            (71.1, 71.2),  # past a time-away interval: no reach, kept
            (4.0, 6.0),  # runs out of the time before the first poke-in
            (95.0, 95.1),
            (10.6, 10.7),  # the mask outranks every analysis-only reason
            (11.1, 11.2),  # near the mask outranks the excursion it lies in
            (35.5, 35.6),
            (80.0, 80.1),  # kept
        ]
    )

    reasons = artifact_drop_reasons(
        events[:, 0], events[:, 1], mask, analysis_only=intervals
    )

    assert list(reasons) == [
        "reference_noise",
        "reference_noise",
        "same_size_marks",
        "camera_gap",
        "lost_tracking_at_first_poke",
        "lost_tracking_moved",
        "excursion",
        None,
        "before_first_poke_in",
        "after_last_poke_out",
        "artifact",
        "near_artifact",
        "reference_noise",
        None,
    ]
    # none pinned: the reasons as before
    np.testing.assert_array_equal(
        artifact_drop_reasons(events[:, 0], events[:, 1], mask, analysis_only=None),
        artifact_drop_reasons(events[:, 0], events[:, 1], mask),
    )


# ---------------------------------------------------------------- the run


def test_a_run_is_read_back_as_written(tmp_path, monkeypatch):
    directory = write_analysis_only_run(
        tmp_path,
        {
            EPOCH: [(105.0, 106.0, "camera_gap"), (101.0, 102.0, "excursion")],
            "chimi20200212_02_r1_HPC": [],
        },
    )
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["run_id"] == ANALYSIS_ONLY_RUN_ID

    table = read_epoch_intervals(directory, EPOCH)
    assert list(table.columns) == list(INTERVAL_COLUMNS)
    assert list(table["reason"]) == ["camera_gap", "excursion"]
    assert (table["visit"] == -1).all() and (table["tetrodes"] == "").all()
    assert read_epoch_intervals(directory, "chimi20200212_02_r1_HPC").empty

    read = epoch_analysis_only_intervals(directory, EPOCH)
    np.testing.assert_allclose(
        read[["start_time", "end_time"]].to_numpy(), [[101, 102], [105, 106]]
    )
    assert list(read["reason"]) == ["excursion", "camera_gap"]
    assert epoch_analysis_only_intervals(None, EPOCH).empty


def test_a_malformed_table_is_not_written(tmp_path):
    table = make_intervals({"start_s": [2.0], "end_s": [1.0], "reason": ["excursion"]})
    with pytest.raises(AnalysisOnlyRunError, match="ends before"):
        write_intervals(table, tmp_path / "x.parquet", stamp={})
    unknown = make_intervals({"start_s": [1.0], "end_s": [2.0], "reason": ["other"]})
    with pytest.raises(AnalysisOnlyRunError, match="not known"):
        write_intervals(unknown, tmp_path / "x.parquet", stamp={})
    assert not (tmp_path / "x.parquet").exists()
    assert list(empty_intervals().columns) == list(INTERVAL_COLUMNS)


def test_a_run_that_cannot_serve_an_epoch_is_refused(tmp_path):
    directory = write_analysis_only_run(tmp_path, {EPOCH: [(1.0, 2.0, "camera_gap")]})
    with pytest.raises(AnalysisOnlyRunError, match="not in"):
        read_epoch_intervals(directory, "chimi20200212_02_r1_HPC")

    path = intervals_path(directory, EPOCH)
    write_intervals(
        make_intervals({"start_s": [1.0], "end_s": [3.0], "reason": ["camera_gap"]}),
        path,
        stamp={},
    )
    with pytest.raises(AnalysisOnlyRunError, match="sha256"):
        read_epoch_intervals(directory, EPOCH)

    manifest = json.loads((directory / "manifest.json").read_text())
    manifest["epochs"][EPOCH]["status"] = "failed"
    (directory / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(AnalysisOnlyRunError, match="'failed'"):
        read_epoch_intervals(directory, EPOCH)

    moved = directory.rename(directory.parent / "another")
    with pytest.raises(AnalysisOnlyRunError, match="not the folder"):
        read_epoch_intervals(moved, EPOCH)


# ---------------------------------------------------------------- analyzed time

EVENTS = [
    (100.500, 100.560),  # 1 kept
    (101.000, 101.020),  # 2 in lost tracking
    (103.000, 103.040),  # 3 within 0.3 s of a REF block
    (104.000, 104.030),  # 4 in the artifact mask
    (107.000, 107.050),  # 5 kept
    (108.500, 108.550),  # 6 after the last poke-out
]
ARTIFACTS = [("spk", 104.11, 104.11)]  # the mask [104.01, 104.21]
ANALYSIS_ONLY = [
    (100.9, 101.5, "lost_tracking_moved"),
    (102.0, 102.8, "reference_noise"),  # widened to [101.7, 103.1]
    (108.0, 109.998, "after_last_poke_out"),
]
NON_LOCAL = [
    (100.70, 100.80),  # 1 kept
    (101.10, 101.20),  # 2 in lost tracking
    (105.00, 105.10),  # 3 kept
    (100.95, 101.05),  # 4 overlaps SWR 2, which lost tracking drops: also in it
    (106.00, 106.10),  # 5 kept
]


def _labels(intervals) -> np.ndarray:
    labels = np.zeros(TIME.size, dtype=int)
    for number, (start, end) in enumerate(intervals, start=1):
        labels[(TIME >= start) & (TIME <= end)] = number
    return labels


def _dot() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "SWR_event": 0,
            "head_speed": np.zeros(TIME.size),
            "animal": "j16",
            "day": 20210706,
            "epoch": "02_r1",
            "non_local_event": _labels(NON_LOCAL),
            "Non-Local_Continuous_prob": 0.9,
            "Non-Local_Fragmented_prob": 0.0,
        },
        index=pd.Index(TIME, name="time"),
    )


@pytest.fixture
def source(tmp_path, monkeypatch):
    """An inventory and an artifact run for EPOCH; no analysis-only run yet."""
    use_swr_source(
        monkeypatch,
        write_swr_inventory(tmp_path, {EPOCH: EVENTS}),
        write_artifact_run(tmp_path, {EPOCH: ARTIFACTS}),
    )
    return tmp_path


def _pin(root, monkeypatch, intervals=ANALYSIS_ONLY):
    use_analysis_only_run(
        monkeypatch, write_analysis_only_run(root, {EPOCH: intervals})
    )


def test_with_no_run_pinned_excluded_time_is_the_artifact_masks(source):
    assert pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN is None
    np.testing.assert_allclose(
        analyzed_time.excluded_intervals(EPOCH).to_numpy(), [[103.71, 104.51]]
    )
    assert swr_source.analyzed_source_name() == swr_source.swr_source_name()


def test_a_pinned_run_with_no_interval_changes_nothing_but_the_stamp(
    source, monkeypatch
):
    before = analyzed_time.with_swr_source(_dot())
    drops_before = analyzed_time.artifact_event_drops(_dot())

    _pin(source, monkeypatch, intervals=[])
    after = analyzed_time.with_swr_source(_dot())

    assert after.attrs[SWR_SOURCE_ATTR] == (
        f"{swr_source.swr_source_name()}+analysis_only@{ANALYSIS_ONLY_RUN_ID}"
    )
    after.attrs = before.attrs
    pd.testing.assert_frame_equal(after, before)
    pd.testing.assert_frame_equal(
        analyzed_time.artifact_event_drops(_dot()), drops_before
    )


def test_a_pinned_run_leaves_analyzed_time_with_each_reason(source, monkeypatch):
    _pin(source, monkeypatch)

    np.testing.assert_allclose(
        analyzed_time.excluded_intervals(EPOCH).to_numpy(),
        [[100.9, 101.5], [101.7, 103.1], [103.71, 104.51], [108.0, 109.998]],
    )
    drops = analyzed_time.artifact_event_drops(_dot())

    def _reasons(column):
        rows = drops.loc[drops["event_col"] == column]
        return dict(zip(rows["label"], rows["drop_reason"], strict=True))

    assert _reasons("SWR_event") == {
        1: None,
        2: DropReason.LOST_TRACKING_MOVED,
        3: DropReason.REFERENCE_NOISE,
        4: DropReason.ARTIFACT,
        5: None,
        6: DropReason.AFTER_LAST_POKE_OUT,
    }
    assert _reasons("non_local_event") == {
        1: None,
        2: DropReason.LOST_TRACKING_MOVED,
        3: None,
        4: DropReason.LOST_TRACKING_MOVED,
        5: None,
    }

    out = analyzed_time.with_swr_source(_dot())
    assert sorted(set(out["SWR_event"]) - {0}) == [1, 5]
    assert sorted(set(out["non_local_event"]) - {0}) == [1, 3, 5]
    in_excluded = out[analyzed_time.IN_EXCLUDED_TIME_COLUMN].to_numpy()
    for start, end in [(100.9, 101.5), (101.7, 103.1), (108.0, 109.998)]:
        inside = (TIME >= start) & (TIME <= end)
        assert in_excluded[inside].all()
        assert not out["swr_observed"].to_numpy()[inside].any()
    assert not in_excluded[(TIME > 101.5) & (TIME < 101.7)].any()


def test_a_decoders_own_frame_never_reads_the_run(source, monkeypatch):
    before = analyzed_time.with_swr_source(_dot(), drop_masked_events=False)

    _pin(source, monkeypatch)
    after = analyzed_time.with_swr_source(_dot(), drop_masked_events=False)

    assert after.attrs == before.attrs
    assert after.attrs[SWR_SOURCE_ATTR] == swr_source.swr_source_name()
    pd.testing.assert_frame_equal(after, before)


def test_the_inputs_never_read_the_run(source, monkeypatch):
    mask = swr_source.artifact_intervals(EPOCH)
    _pin(source, monkeypatch)
    pd.testing.assert_frame_equal(swr_source.artifact_intervals(EPOCH), mask)
    assert swr_source.ripple_power_inputs(EPOCH)["artifact_intervals"].equals(mask)
    plain = swr_source.epoch_source(EPOCH, analysis_only=False)
    assert plain.analysis_only.empty
    assert len(swr_source.epoch_source(EPOCH).analysis_only) == len(ANALYSIS_ONLY)


def test_a_pinned_run_that_cannot_serve_the_epoch_stops_the_read(source, monkeypatch):
    use_analysis_only_run(
        monkeypatch,
        write_analysis_only_run(source, {"chimi20200212_02_r1_HPC": []}),
    )
    with pytest.raises(SwrSourceError, match="not in"):
        analyzed_time.excluded_intervals(EPOCH)
