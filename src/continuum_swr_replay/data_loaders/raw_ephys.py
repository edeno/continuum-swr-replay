"""Raw voltage traces of single electrodes over a whole raw epoch, read only.

The noise rule REF (``analysis.detection.artifacts.noise_rules``) reads the
reference electrodes' own spike band over every epoch of a day. Those traces
are the raw NWB file's ``acquisition/e-series`` (h5py, mode ``"r"``), between
the epoch's bounds in ``intervals/epochs``; nothing is written.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "RATE_STRIDE",
    "RawChannels",
    "nominal_rate",
    "raw_epoch_bounds",
    "read_raw_epoch_channels",
]

SERIES = "acquisition/e-series"
"""The raw voltage series of a raw NWB file."""

RATE_STRIDE = 65_536
"""Samples per stride over which the nominal rate is measured: single steps
jitter, and the median over strides of their mean step is the rate the file
was recorded at (chimi's raw is at 20 kHz, the other animals' at 30 kHz)."""


@dataclass(frozen=True)
class RawChannels:
    """An epoch's raw samples of some electrodes."""

    time: NDArray[np.float64]
    """Shape (n_samples,): seconds, ascending."""
    sampling_frequency: float
    """The nominal rate (Hz, :func:`nominal_rate`)."""
    traces: dict[int, NDArray[np.float32]]
    """Electrode id -> its raw trace (µV), shape (n_samples,), not referenced."""
    n_gaps: int
    """Steps longer than 1.5 samples (recording gaps)."""


def raw_epoch_bounds(file: object, epoch_name: str) -> tuple[float, float]:
    """The epoch's start and stop (s) in an open raw NWB file's
    ``intervals/epochs``, found by its tag (``"02_r1"``, say)."""
    epochs = file["intervals/epochs"]  # type: ignore[index]
    tags = [
        tag.decode() if isinstance(tag, bytes) else str(tag)
        for tag in epochs["tags"][:]
    ]
    if epoch_name not in tags:
        raise ValueError(f"no epoch {epoch_name!r} in the raw file's epochs: {tags}")
    row = tags.index(epoch_name)
    return float(epochs["start_time"][row]), float(epochs["stop_time"][row])


def nominal_rate(time: NDArray[np.float64]) -> float:
    """The rate (Hz) a raw trace was recorded at: the median over strides of
    :data:`RATE_STRIDE` samples of their mean step, rounded to 1 Hz."""
    stride = min(RATE_STRIDE, max(1, time.size // 2))
    steps = (time[stride::stride] - time[:-stride:stride]) / stride
    return float(np.round(1.0 / np.median(steps)))


def _first_at_or_after(stamps: object, t: float) -> int:
    """The first row of a sorted on-disk array at or after ``t`` (binary search
    on the file, so the whole array is not read)."""
    lo, hi = 0, int(stamps.shape[0])  # type: ignore[attr-defined]
    while lo < hi:
        mid = (lo + hi) // 2
        if stamps[mid] < t:  # type: ignore[index]
            lo = mid + 1
        else:
            hi = mid
    return lo


def read_raw_epoch_channels(
    nwb_path: Path, epoch_name: str, electrode_ids: Iterable[int]
) -> RawChannels:
    """The raw traces of some electrodes over a whole raw epoch.

    Parameters
    ----------
    nwb_path : Path
        The raw NWB file, opened read-only.
    epoch_name : str
        Its epoch tag, such as ``"02_r1"``.
    electrode_ids : iterable of int
        The electrodes to read (their ids in the file's electrode table).

    Returns
    -------
    RawChannels
        Every sample from the epoch's start (included) to its stop (not
        included).

    Raises
    ------
    ValueError
        If the epoch is not in the file, or an electrode has no column.
    """
    import h5py

    with h5py.File(nwb_path, "r") as file:
        start, stop = raw_epoch_bounds(file, epoch_name)
        stamps = file[f"{SERIES}/timestamps"]
        data = file[f"{SERIES}/data"]
        to_uv = float(data.attrs.get("conversion", 1.0)) * 1e6
        ids = file["general/extracellular_ephys/electrodes/id"][:]
        column = {
            int(ids[row]): j for j, row in enumerate(file[f"{SERIES}/electrodes"][:])
        }
        first = _first_at_or_after(stamps, start)
        last = _first_at_or_after(stamps, stop)
        time = np.asarray(stamps[first:last], dtype=np.float64)
        rate = nominal_rate(time)
        traces = {}
        for electrode in electrode_ids:
            if int(electrode) not in column:
                raise ValueError(
                    f"{nwb_path.name}: no column for electrode {electrode}"
                )
            traces[int(electrode)] = (
                np.asarray(data[first:last, column[int(electrode)]], dtype=np.float32)
                * to_uv
            ).astype(np.float32)
    return RawChannels(
        time=time,
        sampling_frequency=rate,
        traces=traces,
        n_gaps=int((np.diff(time) > 1.5 / rate).sum()),
    )
