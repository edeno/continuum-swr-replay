"""The camera's own record of an epoch, read only: raw LED frames, DeepLabCut
likelihoods, camera timestamps and the poke bouts; and the raw epoch's bounds.

The analysis-only intervals of lost tracking, camera gaps and time away from the
well (``analysis.event_definition.visit_rules``) are measured on these, not on
the position the decoders read, which fills lost frames in:

- **Raw LED frames** (:func:`read_raw_led_frames`): the two LEDs' positions per
  camera frame, from the raw NWB file's ``processing/behavior/position``
  series (h5py, mode ``"r"``). The series come in three layouts, told apart
  by their ``description``: two series of ``xloc, yloc``; one of ``xloc, yloc,
  xloc2, yloc2``; and one of ``video_frame_ind, non_repeat_timestamp_labels,
  xloc, yloc, xloc2, yloc2`` (some peanut and senor epochs), whose first two
  columns are not positions (:func:`led_columns`).
- **Rejected LED frames** (:func:`rejected_led_frames`): the frames the
  upstream position pipeline (Spyglass ``IntervalPositionInfo``,
  ``default_decoding`` parameters) sets to NaN and fills in: a LED missing,
  the LEDs :data:`MAX_LED_SEPARATION_CM` or more apart, or a LED faster than
  :data:`MAX_LED_SPEED_CM_S`.
- **DeepLabCut epochs** (:func:`read_dlc_tracking`): the final position and
  the two LEDs' likelihoods, fetched from Spyglass (``PositionOutput``'s
  ``DLCPosV1`` entry, the one ``position.get_position_info`` reads, and
  ``DLCPoseEstimation.BodyPart``), and the video's frame times
  (:func:`read_video_frame_times`).
- **The raw epoch's bounds** (:func:`read_raw_epoch_bounds`): its start and
  stop in the raw NWB file's ``intervals/epochs``, over which the noise rule
  N2 lays its window grid.
- **Poke bouts** (:func:`read_poke_bouts`): the beam breaks of the six ports,
  from Spyglass ``DIOEvents`` (``events._load_dio_event_type``), merged into
  physical bouts (``trials.get_poke_in_poke_out_times``).

Every read is a fetch or a file read: nothing is inserted, populated, deleted
or exported, and no raw file is opened for writing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from continuum_swr_replay.data_loaders.constants import POKE_EVENT_TO_WELL
from continuum_swr_replay.data_loaders.events import _load_dio_event_type
from continuum_swr_replay.data_loaders.trials import get_poke_in_poke_out_times
from continuum_swr_replay.decoding.identifiers import parse_epoch_name

__all__ = [
    "LED_DESCRIPTION_NAMES",
    "MAX_LED_SEPARATION_CM",
    "MAX_LED_SPEED_CM_S",
    "LED_SPEED_SMOOTHING_S",
    "DlcTracking",
    "LedFrames",
    "led_columns",
    "raw_nwb_path",
    "read_dlc_tracking",
    "read_poke_bouts",
    "read_raw_epoch_bounds",
    "read_raw_led_frames",
    "read_video_frame_times",
    "rejected_led_frames",
]

POSITION_GROUP = "processing/behavior/position"
"""Where a raw NWB file keeps its spatial series."""

LED_DESCRIPTION_NAMES = (("xloc", "yloc"), ("xloc2", "yloc2"))
"""The column names of the first and the second LED in a series' description."""

MAX_LED_SEPARATION_CM = 9.0
"""Frames whose LEDs are this far apart or more are rejected: the
``default_decoding`` parameters' ``max_LED_separation`` (cm)."""

MAX_LED_SPEED_CM_S = 300.0
"""Frames where a LED moves faster than this are rejected: the
``default_decoding`` parameters' ``max_plausible_speed`` (cm/s)."""

LED_SPEED_SMOOTHING_S = 0.1
"""The Gaussian smoothing (s) of the LED speed the speed test reads: the
``default_decoding`` parameters' ``speed_smoothing_std_dev``."""


@dataclass(frozen=True)
class LedFrames:
    """An epoch's raw camera frames: their times and the two LEDs' positions."""

    time: NDArray[np.float64]
    """Shape (n_frames,): seconds, finite, as the camera stamped them."""
    led1: NDArray[np.float64]
    """Shape (n_frames, 2): the first LED's x, y (cm); NaN where not seen."""
    led2: NDArray[np.float64]
    """Shape (n_frames, 2): the second LED's x, y (cm); NaN where not seen."""


@dataclass(frozen=True)
class DlcTracking:
    """A DeepLabCut epoch's final position and the two LEDs' likelihoods."""

    time: NDArray[np.float64]
    """Shape (n_frames,): seconds."""
    position: NDArray[np.float64]
    """Shape (n_frames, 2): the final position (cm); NaN where none."""
    likelihoods: NDArray[np.float64]
    """Shape (n_frames, 2): the green and the red LED's likelihood."""


def raw_nwb_path(nwb_file_name: str) -> Path:
    """The raw NWB file's path, from Spyglass's ``Nwbfile`` (a lookup only)."""
    from spyglass.common import Nwbfile

    return Path(Nwbfile.get_abs_path(nwb_file_name))


def read_raw_epoch_bounds(nwb_path: Path, epoch_name: str) -> tuple[float, float]:
    """The epoch's start and stop (s) in the raw NWB file's ``intervals/epochs``,
    found by its tag (``"02_r1"``, say); the file is opened read-only.

    Raises
    ------
    ValueError
        If the file has no epoch of that tag.
    """
    import h5py

    with h5py.File(nwb_path, "r") as file:
        epochs = file["intervals/epochs"]
        tags = [
            tag.decode() if isinstance(tag, bytes) else str(tag)
            for tag in epochs["tags"][:]
        ]
        if epoch_name not in tags:
            raise ValueError(f"no epoch {epoch_name!r} in {nwb_path.name}: {tags}")
        row = tags.index(epoch_name)
        return float(epochs["start_time"][row]), float(epochs["stop_time"][row])


def led_columns(description: str, n_columns: int) -> tuple[list[int], list[int]]:
    """Which columns of a spatial series hold each LED's x and y.

    Parameters
    ----------
    description : str
        The series' ``description``: its column names, comma-separated.
    n_columns : int
        The series' data columns.

    Returns
    -------
    first, second : list of int
        The x and y columns of the first and the second LED; ``second`` is
        empty for a series of one LED (``xloc, yloc``).

    Raises
    ------
    ValueError
        If the description does not name every column, or does not name the
        first LED's ``xloc, yloc``.
    """
    names = [name.strip() for name in description.split(",")]
    if len(names) != n_columns:
        raise ValueError(
            f"a series of {n_columns} columns is described as {description!r}"
        )
    (x1, y1), (x2, y2) = LED_DESCRIPTION_NAMES
    if x1 not in names or y1 not in names:
        raise ValueError(f"no {x1}, {y1} in the series {description!r}")
    first = [names.index(x1), names.index(y1)]
    second = [names.index(x2), names.index(y2)] if x2 in names else []
    return first, second


def read_raw_led_frames(nwb_path: Path, span: tuple[float, float]) -> LedFrames:
    """The raw LED frames of the series that cover an epoch's span.

    The series of ``processing/behavior/position`` whose timestamps overlap
    `span` are the epoch's: one series of both LEDs, or two of one LED each
    (the first by name is the first LED). Frames with a non-finite time are
    left out; positions are the stored values times the series'
    ``conversion`` (m per pixel), in cm.

    Parameters
    ----------
    nwb_path : Path
        The raw NWB file (:func:`raw_nwb_path`), opened read-only.
    span : tuple of float
        The seconds to read; every frame of an overlapping series within them.

    Returns
    -------
    LedFrames

    Raises
    ------
    ValueError
        If no series, or more than two, overlap the span, two series do not
        share their timestamps, or a series' layout is unknown
        (:func:`led_columns`).
    """
    import h5py

    t0, t1 = float(span[0]), float(span[1])
    with h5py.File(nwb_path, "r") as file:
        group = file[POSITION_GROUP]
        series = []
        for name in sorted(group):
            stamps = group[name]["timestamps"]
            first = float(np.nanmin(stamps[:200]))
            last = float(np.nanmax(stamps[-200:]))
            if first < t1 and last > t0:
                series.append(name)
        if not 1 <= len(series) <= 2:
            raise ValueError(
                f"{nwb_path.name}: {len(series)} position series overlap "
                f"[{t0}, {t1}]: {series}"
            )
        parts = []
        times = None
        for name in series:
            data = group[name]["data"]
            stamps = np.asarray(group[name]["timestamps"][:], dtype=np.float64)
            if times is not None and not np.array_equal(times, stamps, equal_nan=True):
                raise ValueError(f"{nwb_path.name}: {series} have other timestamps")
            times = stamps
            description = group[name].attrs.get("description", "")
            if isinstance(description, bytes):
                description = description.decode()
            first, second = led_columns(str(description), data.shape[1])
            values = np.asarray(data[:], dtype=np.float64)
            scale = float(data.attrs["conversion"]) * 100.0
            parts.append(values[:, first] * scale)
            if second:
                parts.append(values[:, second] * scale)
    if len(parts) != 2 or times is None:
        raise ValueError(f"{nwb_path.name}: {series} do not hold two LEDs")
    keep = np.isfinite(times) & (times >= t0) & (times <= t1)
    return LedFrames(time=times[keep], led1=parts[0][keep], led2=parts[1][keep])


def rejected_led_frames(
    time: NDArray[np.float64], led1: NDArray[np.float64], led2: NDArray[np.float64]
) -> NDArray[np.bool_]:
    """The frames the upstream position pipeline rejects and fills in.

    ``IntervalPositionInfo``'s ``default_decoding`` rule on the raw LEDs (cm):
    a frame is rejected when a LED is missing, the LEDs are
    :data:`MAX_LED_SEPARATION_CM` or more apart, or a LED's speed (smoothed by
    :data:`LED_SPEED_SMOOTHING_S`, after the far-apart frames are set to NaN)
    is above :data:`MAX_LED_SPEED_CM_S`.

    Parameters
    ----------
    time : ndarray, shape (n_frames,)
        Seconds, ascending.
    led1, led2 : ndarray, shape (n_frames, 2)
        The LEDs' x, y (cm).

    Returns
    -------
    ndarray of bool, shape (n_frames,)
    """
    from position_tools import get_distance, get_speed

    time = np.asarray(time, dtype=np.float64)
    first = np.asarray(led1, dtype=np.float64).copy()
    second = np.asarray(led2, dtype=np.float64).copy()
    sampling_frequency = 1.0 / np.median(np.diff(time))
    missing = ~(np.isfinite(first).all(axis=1) & np.isfinite(second).all(axis=1))
    with np.errstate(invalid="ignore"):
        apart = get_distance(first, second) >= MAX_LED_SEPARATION_CM
    first[apart] = np.nan
    second[apart] = np.nan
    speeds = [
        get_speed(
            led,
            time,
            sigma=LED_SPEED_SMOOTHING_S,
            sampling_frequency=sampling_frequency,
        )
        for led in (first, second)
    ]
    with np.errstate(invalid="ignore"):
        fast = (speeds[0] > MAX_LED_SPEED_CM_S) | (speeds[1] > MAX_LED_SPEED_CM_S)
    rejected: NDArray[np.bool_] = missing | apart | fast
    return rejected


def read_dlc_tracking(nwb_file_name: str, epoch_name: str) -> DlcTracking | None:
    """A DeepLabCut epoch's final position and LED likelihoods (Spyglass fetch).

    Returns
    -------
    DlcTracking or None
        None when the epoch has no ``DLCPosV1`` entry in ``PositionOutput``:
        its position is the LED pipeline's.

    Raises
    ------
    ValueError
        If the epoch has more than one ``DLCPosV1`` entry, or a LED's frames
        are not the position's.
    """
    from spyglass.position import PositionOutput
    from spyglass.position.v1 import DLCPoseEstimation

    # position.py imports track_linearization, which the leaves of this
    # module's importers must not load (tests/repository/test_lazy_imports.py)
    from continuum_swr_replay.data_loaders.position import dlc_position_merge_ids

    epoch = parse_epoch_name(epoch_name)[0]
    merge_ids = dlc_position_merge_ids(nwb_file_name, epoch)
    if len(merge_ids) == 0:
        return None
    if len(merge_ids) > 1:
        raise ValueError(
            f"{len(merge_ids)} DLCPosV1 entries for {nwb_file_name} {epoch_name}"
        )
    key = (PositionOutput.DLCPosV1 & {"merge_id": merge_ids[0]}).fetch1()
    position = (PositionOutput & {"merge_id": merge_ids[0]}).fetch1_dataframe()
    pose_key = {
        name: key[name]
        for name in (
            "nwb_file_name",
            "epoch",
            "video_file_num",
            "project_name",
            "dlc_model_name",
            "dlc_model_params_name",
        )
    }
    time = position.index.to_numpy(dtype=np.float64)
    likelihoods = []
    for part in ("greenLED", "redLED"):
        led = (
            DLCPoseEstimation.BodyPart & pose_key & {"bodypart": part}
        ).fetch1_dataframe()
        if not np.array_equal(led.index.to_numpy(dtype=np.float64), time):
            raise ValueError(f"{nwb_file_name} {epoch_name}: {part}'s frames differ")
        likelihoods.append(led["likelihood"].to_numpy(dtype=np.float64))
    return DlcTracking(
        time=time,
        position=position[["position_x", "position_y"]].to_numpy(dtype=np.float64),
        likelihoods=np.column_stack(likelihoods),
    )


def read_video_frame_times(
    nwb_file_name: str, epoch_name: str
) -> NDArray[np.float64] | None:
    """The epoch's video frame times: the ``ImageSeries`` Spyglass's
    ``VideoFile`` names, read from the NWB file; None when the epoch has no
    one video file."""
    import pynwb
    from spyglass.common import VideoFile

    epoch = parse_epoch_name(epoch_name)[0]
    files = (VideoFile & {"nwb_file_name": nwb_file_name, "epoch": epoch}).fetch(
        as_dict=True
    )
    if len(files) != 1:
        return None
    with pynwb.NWBHDF5IO(raw_nwb_path(nwb_file_name), "r", load_namespaces=True) as io:
        series = io.read().objects[files[0]["video_file_object_id"]]
        return np.asarray(series.timestamps[:], dtype=np.float64)


def read_poke_bouts(nwb_file_name: str, span: tuple[float, float]) -> pd.DataFrame:
    """The physical poke bouts at the six ports within `span`.

    The ``Poke%`` beam breaks (Spyglass ``DIOEvents``), each port's touching
    fragments merged into one bout (``trials.get_poke_in_poke_out_times``).

    Returns
    -------
    pd.DataFrame
        ``start_time``, ``end_time`` (s) and ``port`` (well 0 to 5), in time
        order, with a fresh index.
    """
    beam_breaks = _load_dio_event_type(nwb_file_name, "Poke%", span).reset_index()
    bouts = get_poke_in_poke_out_times(beam_breaks)
    if len(bouts) == 0:
        return pd.DataFrame(
            {
                "start_time": pd.Series(dtype=np.float64),
                "end_time": pd.Series(dtype=np.float64),
                "port": pd.Series(dtype=np.int64),
            }
        )
    bouts["port"] = bouts["event_name"].map(POKE_EVENT_TO_WELL).astype(np.int64)
    return (
        bouts[["start_time", "end_time", "port"]]
        .sort_values("start_time", kind="stable")
        .reset_index(drop=True)
    )
