"""The run of analysis-only intervals (``detection.artifacts.analysis_only_run``),
on synthetic epochs: the rules' rows, clipped to the analyzed span, and a day's
tables and records written and gathered. Offline: the readers are replaced."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.detection.artifacts import (
    analysis_only_run as run,
)
from continuum_swr_replay.analysis.event_definition import noise_rules
from continuum_swr_replay.analysis.event_definition import visit_rule_inputs as inputs
from continuum_swr_replay.analysis.event_definition.analysis_exclusions import (
    INTERVAL_COLUMNS,
    read_epoch_intervals,
)
from continuum_swr_replay.data_loaders.tracking import DlcTracking, LedFrames

SPAN = (100.0, 200.0)


def _rows(rows):
    return pd.DataFrame(rows, columns=["start_s", "end_s", "reason"])


def test_rows_are_clipped_to_the_analyzed_span():
    table = _rows(
        [
            (90.0, 99.0, "camera_gap"),  # before the span
            (95.0, 100.0, "camera_gap"),  # only touches it
            (95.0, 105.0, "camera_gap"),  # crosses its start
            (150.0, 160.0, "time_away"),
            (195.0, 230.0, "after_last_poke_out"),
        ]
    )
    out = run.clip_to_span(table, SPAN)
    np.testing.assert_allclose(
        out[["start_s", "end_s"]], [[100, 105], [150, 160], [195, 200]]
    )


def test_camera_gaps_before_the_frame_are_not_masked_and_each_gap_is_one_row():
    # 6e: the video's gap 30 s before the analyzed frame is outside it; the LED
    # and the DeepLabCut frames see the same gap at 150 s once.
    led = np.r_[np.arange(90.0, 150.0, 0.033), np.arange(151.0, 210.0, 0.033)]
    dlc = led + 0.001
    video = np.r_[np.arange(60.0, 70.0, 0.033), np.arange(70.6, 210.0, 0.033)]

    gaps = run.camera_gap_rows([led, dlc, video], SPAN)

    assert len(gaps) == 1
    assert gaps.iloc[0].start_s == pytest.approx(led[led < 150][-1], abs=0.01)
    assert gaps.iloc[0].end_s == pytest.approx(151.001, abs=0.001)


def test_tracking_frames_of_an_led_and_a_dlc_epoch():
    time = np.arange(0.0, 2.0, 0.1)
    led1 = np.column_stack([np.zeros(time.size), np.zeros(time.size)])
    led2 = led1 + [2.0, 0.0]
    led1[5] = np.nan
    frames = LedFrames(time=time, led1=led1, led2=led2)

    t, lost, position = inputs.tracking_frames(frames, None)
    assert lost[5] and lost.sum() == 1
    np.testing.assert_allclose(position[0], [1.0, 0.0])

    dlc = DlcTracking(
        time=time + 0.01,
        position=np.zeros((time.size, 2)),
        likelihoods=np.where(np.arange(time.size)[:, None] == 3, 0.5, 0.99)
        * np.ones((1, 2)),
    )
    t, lost, position = inputs.tracking_frames(frames, dlc)
    np.testing.assert_array_equal(t, dlc.time)
    assert np.flatnonzero(lost).tolist() == [3]


def _experiences(rows):
    return pd.DataFrame(rows, columns=["port", "arrival_time", "departure_time"])


def _bouts(rows, distance_from_port_cm=1.0):
    """Poke bouts with rule 1's head distance from the port point (cm; one
    value, or one per bout): by default real pokes."""
    return pd.DataFrame(rows, columns=["start_time", "end_time", "port"]).assign(
        distance_from_port_cm=distance_from_port_cm
    )


def test_the_present_visits_are_the_caches_and_its_bouts_make_them():
    experiences = _experiences([(0, 110.0, 121.0), (1, 140.0, 141.0)])
    bouts = _bouts(
        [(105.0, 106.0, 2), (110.0, 111.0, 0), (120.0, 121.0, 0), (140.0, 141.0, 1)]
    )
    visits, inside = inputs.present_visits(experiences, bouts)
    assert visits["port"].tolist() == [0, 1]
    assert inside["start_time"].tolist() == [110.0, 120.0, 140.0]

    with pytest.raises(ValueError, match="not the session cache's"):
        inputs.present_visits(experiences, bouts.iloc[[1, 3]])


def test_visits_on_the_recording_clock_one_second_apart_are_refused():
    # Absolute times near 1.6e9 s: a relative tolerance would pass these.
    t0 = 1.6e9
    experiences = _experiences([(0, t0 + 10.0, t0 + 21.0)])
    bouts = _bouts([(t0 + 10.0, t0 + 11.0, 0), (t0 + 20.0, t0 + 21.0, 0)])
    inputs.present_visits(experiences, bouts)
    for shifted in (
        _experiences([(0, t0 + 11.0, t0 + 21.0)]),
        _experiences([(0, t0 + 10.0, t0 + 22.0)]),
    ):
        with pytest.raises(ValueError, match="not the session cache's"):
            inputs.present_visits(shifted, bouts)


def _position(time, head_x, distance_from_well_0):
    distance = np.full((time.size, 6), 500.0)
    distance[:, 0] = distance_from_well_0
    return inputs.EpochPosition(
        time=time,
        head_x=head_x,
        head_y=np.zeros(time.size),
        head_direction=np.zeros(time.size),
        distance_from_wells=distance,
        well_xy=np.array([[0.0, 0.0]] + [[500.0, 500.0]] * 5),
    )


def test_the_visit_rules_on_the_present_visits():
    time = np.round(np.arange(100.0, 200.0, 0.02), 6)
    away = (time >= 125.0) & (time < 130.0)
    head_x = np.where(time < 140.5, 30.0, 0.0)  # 30 cm off at the poke at 140
    position = _position(time, head_x, np.where(away, 80.0, 0.0))
    visits = _experiences([(0, 120.0, 135.0), (0, 140.0, 150.0)])
    bouts = _bouts([(120.0, 121.0, 0), (134.0, 135.0, 0), (140.0, 150.0, 0)])
    stretches = pd.DataFrame(
        {
            "start_s": [139.5, 160.0],
            "end_s": [140.5, 161.0],
            "duration_s": [1.0, 1.0],
            "displacement_cm": [2.0, 50.0],
        }
    )
    gaps = run.camera_gap_rows(
        [np.r_[np.arange(90, 170, 0.033), np.arange(171, 210, 0.033)]], position.span
    )

    out = run.visit_rule_intervals(
        position, visits, bouts, stretches, gaps, is_poke=np.ones(3, dtype=bool)
    )

    by_reason = dict(
        zip(out["reason"], zip(out["start_s"], out["end_s"], strict=True), strict=True)
    )
    assert set(by_reason) == {
        "time_away",
        "lost_tracking_at_first_poke",
        "camera_gap",
        "before_first_poke_in",
        "after_last_poke_out",
    }
    assert by_reason["time_away"] == pytest.approx((125.0, 130.0))
    assert by_reason["lost_tracking_at_first_poke"] == (139.5, 140.5)
    assert by_reason["before_first_poke_in"] == (100.0, 120.0)
    assert by_reason["after_last_poke_out"] == pytest.approx((150.0, time[-1]))


def test_a_visit_whose_head_is_never_at_the_port_is_labeled_whole_with_its_evidence():
    # two visits at port 0; the second one's bouts are all 47 cm from the port
    # point (the tracked head at a wrong spot), the first one's at the port
    time = np.round(np.arange(100.0, 200.0, 0.02), 6)
    position = _position(time, np.zeros(time.size), np.zeros(time.size))
    visits = _experiences([(0, 120.0, 125.0), (0, 140.0, 150.0)])
    bouts = _bouts(
        [(120.0, 121.0, 0), (124.0, 125.0, 0), (140.0, 141.0, 0), (149.0, 150.0, 0)],
        distance_from_port_cm=[1.0, 30.0, 47.5, 47.0],
    )
    no_gaps = run.camera_gap_rows([np.arange(90, 210, 0.033)], position.span)
    no_stretches = pd.DataFrame(
        columns=["start_s", "end_s", "duration_s", "displacement_cm"]
    )

    out = run.visit_rule_intervals(
        position, visits, bouts, no_stretches, no_gaps, is_poke=np.ones(4, bool)
    )
    table = run.epoch_table([out], position.span)

    labeled = table[table["reason"] == "head_never_at_port"]
    assert len(labeled) == 1
    row = labeled.iloc[0]
    assert (row["start_s"], row["end_s"]) == (140.0, 150.0)
    assert row["visit"] == 1
    assert row["first_poke_in_s"] == 140.0
    assert row["head_distance_cm"] == 47.0


def test_the_noise_window_grid_starts_at_the_origin_and_holds_whole_windows():
    edges = run.noise_window_edges(100.25, 97.0, 103.9)
    np.testing.assert_allclose(
        edges, [97.25, 98.25, 99.25, 100.25, 101.25, 102.25, 103.25]
    )


def test_noise_blocks_become_intervals_with_their_evidence():
    blocks = pd.DataFrame(
        [(15.0, 18.0, 14.0, 19.0, 3, 40.0, "17,64", "1,2,3")],
        columns=noise_rules.NOISE_BLOCK_COLUMNS,
    )
    out = run.noise_rows(blocks)
    assert list(out.columns) == list(INTERVAL_COLUMNS)
    assert out["reason"].tolist() == ["noise_n2"]
    np.testing.assert_allclose(out[["start_s", "end_s"]], [[14, 19]])
    assert out["tetrodes"].tolist() == ["1,2,3"]
    assert out["statistic_max"].tolist() == [40.0]


def test_a_days_n2_finds_the_same_size_burst():
    """Four tetrodes of background marks; three carry same-size marks at 40 per
    second for 12 s of the first epoch."""
    rng = np.random.default_rng(20261207)
    spike_times, marks = [], []
    for tetrode in range(4):
        background = np.sort(rng.uniform(0, 160, 2000))
        burst = np.arange(20.0, 32.0, 1 / 40) if tetrode < 3 else np.empty(0)
        times = np.sort(np.r_[background, burst])
        waveforms = np.tile([-50.0, -5.0, -5.0, -5.0], (times.size, 1))
        waveforms[np.isin(times, burst)] = -60.0  # the same size on every channel
        spike_times.append(times)
        marks.append(waveforms)
    references = pd.DataFrame(
        {"sort_group_id": [1, 2, 3, 4], "reference_electrode_id": [17, 17, 17, 64]}
    )
    bounds = {"02_r1": (0.0, 60.0), "04_r2": (100.0, 160.0)}

    noise = run.day_noise_intervals(
        "x_.nwb",
        {"02_r1": (0.5, 59.0), "04_r2": None},
        read_references=lambda nwb: references,
        read_marks=lambda nwb: (spike_times, marks),
        read_bounds=lambda path, name: bounds[name],
        raw_path=lambda nwb: "unused",
    )

    first = noise.blocks["02_r1"]
    assert len(first) == 1
    row = first.iloc[0]
    assert (row.block_start, row.block_end) == pytest.approx((19.5, 32.5))
    assert (row.tetrodes, row.references) == ("1,2,3", "17")
    assert noise.blocks["04_r2"].empty
    assert set(noise.seconds) == {"02_r1", "04_r2"}


def test_a_day_writes_each_epochs_table_and_record(tmp_path, monkeypatch):
    noise = run.DayNoise(
        blocks={
            "02_r1": pd.DataFrame(
                [(150.0, 160.0, 149.0, 161.0, 10, 30.0, "17", "1,2,3")],
                columns=noise_rules.NOISE_BLOCK_COLUMNS,
            ),
            "04_r2": pd.DataFrame(columns=noise_rules.NOISE_BLOCK_COLUMNS),
        },
        seconds={"02_r1": 1.0, "04_r2": 1.0},
    )
    monkeypatch.setattr(run, "day_noise_intervals", lambda *a, **k: noise)

    def fake_epoch(nwb, epoch_name, epoch_id):
        if epoch_name == "04_r2":
            raise RuntimeError("no decode")
        rows = pd.DataFrame(
            {"start_s": [90.0], "end_s": [120.0], "reason": ["before_first_poke_in"]}
        )
        return rows, {"span_s": [100.0, 200.0], "tracking_source": "led"}

    monkeypatch.setattr(run, "epoch_tracking_and_visits", fake_epoch)
    output = tmp_path / "trial1"
    output.mkdir()
    header = run.run_header("trial1", "tests", {"commit": "x"})

    statuses = run.run_day(
        "x20200101_.nwb", {"02_r1": None, "04_r2": None}, output, header
    )
    manifest = run.gather_manifest(output, run.INTERVALS_NAME, header)

    assert statuses == {"x20200101_02_r1_HPC": "ok", "x20200101_04_r2_HPC": "failed"}
    assert run.failed_epochs(manifest) == ["x20200101_04_r2_HPC"]
    table = read_epoch_intervals(output, "x20200101_02_r1_HPC")
    assert table["reason"].tolist() == ["before_first_poke_in", "noise_n2"]
    np.testing.assert_allclose(table[["start_s", "end_s"]], [[100, 120], [149, 161]])
    record = json.loads(
        (output / "x20200101_02_r1_HPC_analysis_only_intervals.json").read_text()
    )
    assert record["n_intervals"] == {"before_first_poke_in": 1, "noise_n2": 1}
    assert not (output / "x20200101_04_r2_HPC_analysis_only_intervals.parquet").exists()


def test_each_day_runs_its_analyzed_epochs():
    register = pd.DataFrame(
        {"status": ["analyzed", "excluded", "analyzed", "analyzed"]},
        index=pd.MultiIndex.from_tuples(
            [
                ("a20200101_.nwb", "02_r1"),
                ("a20200101_.nwb", "04_r2"),
                ("a20200102_.nwb", "02_r1"),
                ("b20200103_.nwb", "*"),
            ],
            names=["nwb_file_name", "epoch"],
        ),
    )
    jobs = run.day_jobs(register, ["a20200101_02_r1_HPC"])
    assert jobs == [("a20200101_.nwb", {"02_r1": None})]


def test_the_visits_end_at_the_setting_and_rule_1_decides_the_pokes():
    # One visit at port 0: a real bout at 120, a far stretch, a turned-around
    # bout at 140 (rule 1 ignores it). With the last nose poke the visit ends
    # at 121 and the far stretch is no excursion (no poke after it); with the
    # final beam break it ends at 141 and the far stretch is time away.
    from continuum_swr_replay import session_cache as sc

    experiences = _experiences([(0, 120.0, 141.0)]).assign(
        final_poke_out_time=141.0, last_nose_poke_out_time=121.0
    )
    bouts = _bouts([(120.0, 121.0, 0), (140.0, 141.0, 0)]).assign(
        is_ignored=[False, True]
    )
    time = np.round(np.arange(100.0, 200.0, 0.02), 6)
    away = (time >= 125.0) & (time < 130.0)
    position = _position(time, np.zeros(time.size), np.where(away, 80.0, 0.0))
    no_gaps = run.camera_gap_rows([np.arange(90, 210, 0.033)], position.span)
    no_stretches = pd.DataFrame(
        columns=["start_s", "end_s", "duration_s", "displacement_cm"]
    )

    reasons = {}
    for end in sc.VISIT_ENDS:
        visits, cached, is_poke = inputs.setting_visits(experiences, bouts, end)
        reasons[end] = run.visit_rule_intervals(
            position, visits, cached, no_stretches, no_gaps, is_poke=is_poke
        )
        assert visits["departure_time"].tolist() == [
            121.0 if end == sc.VISIT_END_LAST_NOSE_POKE else 141.0
        ]
    assert "time_away" not in set(reasons[sc.VISIT_END_LAST_NOSE_POKE]["reason"])
    assert "time_away" in set(reasons[sc.VISIT_END_FINAL_BEAM_BREAK]["reason"])
    assert run.run_header("r", "tests", {})["rules"]["visit_end"] == sc.VISIT_END
