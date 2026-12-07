"""One epoch's slow- and fast-gamma windows around event starts (Figure 3's
supplement, S3 i and j).

They are made as Figure 2g's windows are (``triggered_analysis.epoch_trigger_windows``):
the gamma run's z-scored power of each band (``gamma_power``;
``Processed-Data/event_gamma/{epoch_id}_gamma_z.parquet``) is put on the
decode frame, whose time grid it must share, and the window of each band around
the start of every immobile non-local event is taken by SWR overlap
(``triggered_analysis.event_start_windows``). ``scripts/event_properties/measure_gamma_trigger_windows.py``
runs :func:`measure` over the epochs; ``epoch_measurements.read_gamma_trigger_windows``
reads what it stored.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.detection.nonlocal_events import get_event_types
from continuum_swr_replay.analysis.event_definition.swr_source import (
    swr_epoch_id_of_session,
)
from continuum_swr_replay.analysis.event_properties.gamma_power import GAMMA_BANDS
from continuum_swr_replay.analysis.event_properties.triggered_analysis import (
    event_start_windows,
    frame_event_counts,
)
from continuum_swr_replay.paths import EVENT_GAMMA_DIR, processed_data_dir
from continuum_swr_replay.runs.io import sha256_file

SIGNALS = tuple(f"{band}_z" for band in GAMMA_BANDS)
"""The gamma run's per-bin columns, and the stored windows' signals."""


def measure(dot: pd.DataFrame, in_visit: np.ndarray) -> tuple[pd.DataFrame, dict]:
    """One epoch's gamma windows around its events' starts
    (``event_start_windows``) and its record: the frame's events by SWR
    overlap and the gamma trace read.

    Raises
    ------
    ValueError
        If the gamma run's time grid is not the decode frame's.
    """
    identifier = swr_epoch_id_of_session(
        *(dot[column].iloc[0] for column in ("animal", "day", "epoch"))
    )
    path = processed_data_dir() / EVENT_GAMMA_DIR / f"{identifier}_gamma_z.parquet"
    trace = pd.read_parquet(path)
    if not np.array_equal(trace["time"].to_numpy(), dot.index.to_numpy()):
        raise ValueError(f"{path}: the time grid is not the decode frame's")
    frame = dot.assign(**{signal: trace[signal].to_numpy() for signal in SIGNALS})
    event_types = get_event_types(dot)
    windows = event_start_windows(frame, event_types, SIGNALS)
    return windows, {
        "status": "ok",
        "n_events": frame_event_counts(event_types),
        "gamma_z_sha256": sha256_file(path),
    }
