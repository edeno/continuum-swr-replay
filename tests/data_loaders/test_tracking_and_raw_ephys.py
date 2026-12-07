"""The read-only loaders of the camera's frames, the poke bouts and the raw
traces (``data_loaders.tracking``, ``data_loaders.raw_ephys``), on small
synthetic NWB-shaped files written with h5py. Offline: no Spyglass."""

from __future__ import annotations

import h5py
import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.data_loaders import raw_ephys, tracking

FRAMES = np.arange(100.0, 110.0, 1 / 30)


def _position_file(path, series):
    """A raw NWB file's position group: name -> (data, timestamps, description)."""
    with h5py.File(path, "w") as file:
        group = file.create_group(tracking.POSITION_GROUP)
        for name, (data, stamps, description) in series.items():
            node = group.create_group(name)
            node.create_dataset("timestamps", data=stamps)
            node.create_dataset("data", data=data).attrs["conversion"] = 0.005
            node.attrs["description"] = description
    return path


@pytest.mark.parametrize(
    "description, expected",
    [
        ("xloc, yloc", ([0, 1], [])),
        ("xloc, yloc, xloc2, yloc2", ([0, 1], [2, 3])),
        (
            "video_frame_ind, non_repeat_timestamp_labels, xloc, yloc, xloc2, yloc2",
            ([2, 3], [4, 5]),
        ),
    ],
)
def test_the_led_columns_are_read_from_the_description(description, expected):
    n = len(description.split(","))
    assert tracking.led_columns(description, n) == expected


def test_a_layout_that_does_not_name_its_columns_is_refused():
    with pytest.raises(ValueError, match="described"):
        tracking.led_columns("xloc, yloc", 4)
    with pytest.raises(ValueError, match="no xloc"):
        tracking.led_columns("a, b", 2)


def test_a_six_column_series_is_read_past_its_frame_columns(tmp_path):
    n = FRAMES.size
    data = np.column_stack(
        [
            np.arange(n),  # video_frame_ind: not a position
            np.ones(n),  # non_repeat_timestamp_labels
            np.full(n, 100.0),
            np.full(n, 200.0),
            np.full(n, 300.0),
            np.full(n, 400.0),
        ]
    )
    stamps = FRAMES.copy()
    stamps[5] = np.nan
    path = _position_file(
        tmp_path / "a.nwb",
        {
            "series_1": (
                data,
                stamps,
                "video_frame_ind, non_repeat_timestamp_labels, xloc, yloc, xloc2, yloc2",
            ),
            "series_3": (data, FRAMES + 1000.0, "xloc, yloc, xloc2, yloc2"),
        },
    )

    frames = tracking.read_raw_led_frames(path, (101.0, 105.0))

    assert frames.time.min() >= 101.0 and frames.time.max() <= 105.0
    assert np.isfinite(frames.time).all()
    np.testing.assert_allclose(frames.led1, [[50.0, 100.0]] * frames.time.size)
    np.testing.assert_allclose(frames.led2, [[150.0, 200.0]] * frames.time.size)


def test_two_one_led_series_are_the_first_and_second_led(tmp_path):
    n = FRAMES.size
    path = _position_file(
        tmp_path / "b.nwb",
        {
            "led_1_series_1": (np.full((n, 2), 20.0), FRAMES, "xloc, yloc"),
            "led_0_series_1": (np.full((n, 2), 10.0), FRAMES, "xloc, yloc"),
        },
    )
    frames = tracking.read_raw_led_frames(path, (0.0, 1e9))
    np.testing.assert_allclose(frames.led1[0], [5.0, 5.0])  # led_0, first by name
    np.testing.assert_allclose(frames.led2[0], [10.0, 10.0])


def test_no_series_over_the_span_is_refused(tmp_path):
    n = FRAMES.size
    path = _position_file(
        tmp_path / "c.nwb",
        {"s": (np.zeros((n, 4)), FRAMES, "xloc, yloc, xloc2, yloc2")},
    )
    with pytest.raises(ValueError, match="0 position series"):
        tracking.read_raw_led_frames(path, (500.0, 600.0))


def test_the_upstream_rule_rejects_missing_far_apart_and_fast_frames():
    n = FRAMES.size
    led1 = np.column_stack([np.linspace(0, 10, n), np.zeros(n)])
    led2 = led1 + [2.0, 0.0]
    led1[10] = np.nan  # missing
    led2[100] = led1[100] + [9.0, 0.0]  # 9 cm apart
    led1[200:203] += 80.0  # a jump: far faster than 300 cm/s

    rejected = tracking.rejected_led_frames(FRAMES, led1, led2)

    assert rejected[10] and rejected[100] and rejected[200:203].all()
    assert not rejected[30:90].any()


def test_poke_bouts_merge_touching_fragments_and_name_their_well(monkeypatch):
    beam = pd.DataFrame(
        {
            "start_time": [10.0, 11.0, 20.0, 15.0],
            "end_time": [11.0, 12.0, 21.0, 16.0],
        },
        index=pd.MultiIndex.from_tuples(
            [("Poke1", 1), ("Poke1", 2), ("Poke1", 3), ("Poke4", 1)],
            names=["event_name", "event_number"],
        ),
    )
    seen = {}

    def fake(nwb_file_name, pattern, span):
        seen.update(nwb=nwb_file_name, pattern=pattern, span=span)
        return beam

    monkeypatch.setattr(tracking, "_load_dio_event_type", fake)
    bouts = tracking.read_poke_bouts("x_.nwb", (5.0, 30.0))

    assert seen == {"nwb": "x_.nwb", "pattern": "Poke%", "span": (5.0, 30.0)}
    assert bouts.to_dict("list") == {
        "start_time": [10.0, 15.0, 20.0],
        "end_time": [12.0, 16.0, 21.0],
        "port": [0, 3, 0],
    }


def _raw_file(path, rate=1000.0):
    time = np.arange(0.0, 10.0, 1 / rate)
    with h5py.File(path, "w") as file:
        epochs = file.create_group("intervals/epochs")
        epochs.create_dataset("tags", data=np.array([b"02_r1", b"04_r2"]))
        epochs.create_dataset("start_time", data=[1.0, 6.0])
        epochs.create_dataset("stop_time", data=[5.0, 9.5])
        series = file.create_group(raw_ephys.SERIES)
        series.create_dataset("timestamps", data=time)
        data = np.column_stack(
            [np.full(time.size, k, dtype=np.int16) for k in range(3)]
        )
        series.create_dataset("data", data=data).attrs["conversion"] = 1e-6
        series.create_dataset("electrodes", data=[0, 1, 2])
        file.create_dataset(
            "general/extracellular_ephys/electrodes/id", data=[7, 17, 64]
        )
    return path


def test_a_raw_epochs_channels_are_read_between_its_bounds(tmp_path):
    path = _raw_file(tmp_path / "raw.nwb")

    raw = raw_ephys.read_raw_epoch_channels(path, "04_r2", [64, 17])

    assert raw.time[0] == pytest.approx(6.0) and raw.time[-1] < 9.5
    assert raw.time.size == 3500
    assert raw.sampling_frequency == 1000.0 and raw.n_gaps == 0
    assert sorted(raw.traces) == [17, 64]
    assert raw.traces[64].dtype == np.float32
    np.testing.assert_allclose(raw.traces[64], 2.0)
    np.testing.assert_allclose(raw.traces[17], 1.0)


def test_an_epoch_or_electrode_the_file_lacks_is_refused(tmp_path):
    path = _raw_file(tmp_path / "raw.nwb")
    with pytest.raises(ValueError, match="no epoch"):
        raw_ephys.read_raw_epoch_channels(path, "06_r3", [17])
    with pytest.raises(ValueError, match="no column"):
        raw_ephys.read_raw_epoch_channels(path, "02_r1", [99])


def test_the_nominal_rate_ignores_jitter():
    rng = np.random.default_rng(0)
    time = np.arange(300_000) / 30_000 + rng.normal(0, 1e-6, 300_000)
    assert raw_ephys.nominal_rate(np.sort(time)) == 30_000.0
