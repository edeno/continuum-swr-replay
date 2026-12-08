"""What the visit rules read on a recorded epoch: its visits and poke bouts,
the decode frame's head position, and the camera's lost stretches.

Two readers share them: the session cache's builder, for rule 1 on a fetched
session (``event_tables.visit_end_rule``), and the run of analysis-only
intervals, for rules 2 to 4 on every analyzed epoch
(``detection.artifacts.analysis_only_run``). They moved here from the run on
2026-12-08, so that the table builders do not import the detection package.

Every input is read, never written: the decode frame (the head position, as
the decoders saved it), the session cache's visits and poke bouts (given by
the caller), and the raw LED frames and DeepLabCut position (``data_loaders``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from continuum_swr_replay import session_cache
from continuum_swr_replay.analysis.event_definition import visit_rules
from continuum_swr_replay.analysis.event_definition.analysis_exclusions import (
    TRACKING_MARGIN_S,
)
from continuum_swr_replay.data_loaders import tracking
from continuum_swr_replay.decoding.files import decode_paths
from continuum_swr_replay.paths import processed_data_dir

__all__ = [
    "DIO_MARGIN_S",
    "EpochPosition",
    "POSITION_COLUMNS",
    "present_visits",
    "read_epoch_position",
    "read_lost_stretches",
    "setting_visits",
    "tracking_frames",
]

DIO_MARGIN_S = 5.0
"""Seconds of beam breaks read beyond the analyzed span on each side, so a bout
at its edge is read whole."""

POSITION_COLUMNS = (
    "head_position_x",
    "head_position_y",
    "head_orientation",
    "projected_x_position",
    "projected_y_position",
    "track_segment_id",
)
"""The decode frame's columns the visit rules read."""


def _visits_frame(port_experiences: pd.DataFrame) -> pd.DataFrame:
    """``port``, ``arrival_time``, ``departure_time`` of the port experiences,
    typed, in time order."""
    return (
        port_experiences[["port", "arrival_time", "departure_time"]]
        .astype({"port": np.int64, "arrival_time": float, "departure_time": float})
        .sort_values("arrival_time", kind="stable")
        .reset_index(drop=True)
    )


def present_visits(
    port_experiences: pd.DataFrame, bouts: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The present visits (the session cache's) and the bouts inside them.

    The bouts are the beam breaks from the first visit's arrival to the last
    one's departure; the visits they make (``visit_rules.visits_from_bouts``)
    must be the cache's.

    Returns
    -------
    visits : pd.DataFrame
        ``port``, ``arrival_time``, ``departure_time``, in time order.
    bouts : pd.DataFrame
        ``start_time``, ``end_time``, ``port``, in time order.

    Raises
    ------
    ValueError
        If the bouts make other visits than the cache holds.
    """
    visits = _visits_frame(port_experiences)
    if len(visits):
        first = float(visits["arrival_time"].iloc[0])
        last = float(visits["departure_time"].max())
        inside = (bouts["start_time"] >= first - 1e-6) & (
            bouts["end_time"] <= last + 1e-6
        )
        bouts = bouts.loc[inside].reset_index(drop=True)
    else:
        bouts = bouts.iloc[:0]
    made = visit_rules.visits_from_bouts(bouts)
    # Exactly: the cache's visits are made from these same beam-break times by
    # the same merge (``trials.get_poke_in_poke_out_times``), and a relative
    # tolerance on absolute times near 1.6e9 s would allow hours.
    same = (
        len(made) == len(visits)
        and np.array_equal(made["port"].to_numpy(dtype=np.int64), visits["port"])
        and np.array_equal(
            made["arrival_time"].to_numpy(dtype=float),
            visits["arrival_time"].to_numpy(dtype=float),
        )
        and np.array_equal(
            made["departure_time"].to_numpy(dtype=float),
            visits["departure_time"].to_numpy(dtype=float),
        )
    )
    if not same:
        raise ValueError(
            f"the poke bouts make {len(made)} visits, not the session cache's "
            f"{len(visits)}"
        )
    return visits, bouts


def setting_visits(
    port_experiences: pd.DataFrame,
    poke_bouts: pd.DataFrame,
    visit_end: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, NDArray[np.bool_]]:
    """An entry's visits, each ending at `visit_end` (default the setting
    ``session_cache.VISIT_END``; ``session_cache.with_visit_end``), its poke
    bouts, and which bouts are pokes for that end
    (``session_cache.bout_is_poke``).

    Parameters
    ----------
    port_experiences, poke_bouts : pd.DataFrame
        The session cache entry's (``session_cache.cached_entry``).
    visit_end : str, optional
        One of ``session_cache.VISIT_ENDS``.

    Returns
    -------
    visits : pd.DataFrame
        ``port``, ``arrival_time``, ``departure_time``, in time order.
    bouts : pd.DataFrame
        The entry's poke bouts (``start_time``, ``end_time``, ``port``, ...).
    is_poke : ndarray of bool, shape (n_bouts,)
    """
    visits = _visits_frame(session_cache.with_visit_end(port_experiences, visit_end))
    return visits, poke_bouts, session_cache.bout_is_poke(poke_bouts, visit_end)


@dataclass(frozen=True)
class EpochPosition:
    """The decode frame's head position, the grid the visit rules read."""

    time: NDArray[np.float64]
    head_x: NDArray[np.float64]
    head_y: NDArray[np.float64]
    head_direction: NDArray[np.float64]
    """Radians, the position pipeline's head orientation."""
    distance_from_wells: NDArray[np.float64]
    """Shape (n_time, 6): ``visit_rules.track_distance_from_wells``."""
    well_xy: NDArray[np.float64]
    """Shape (6, 2): the track graph's well nodes (cm)."""

    @property
    def span(self) -> tuple[float, float]:
        """The analyzed span: the decode frame's first and last time."""
        return float(self.time[0]), float(self.time[-1])


def read_epoch_position(epoch_id: str, *, track_graph: Any) -> EpochPosition:
    """The decode frame's head position and the track distance from each well.

    The frame is read as the decoder saved it (``pd.read_pickle``: its
    position columns are the decoder's input, not the analysis read).

    Parameters
    ----------
    epoch_id : str
    track_graph : networkx.Graph
        The task's track graph (the session cache entry's, or the fetched
        session's when the entry is being built).
    """
    path = decode_paths(epoch_id, processed_data_dir()).data_over_time
    frame: Any = pd.read_pickle(path)
    columns = {
        name: frame[name].to_numpy(dtype=np.float64) for name in POSITION_COLUMNS
    }
    time = frame.index.to_numpy(dtype=np.float64)
    del frame
    return EpochPosition(
        time=time,
        head_x=columns["head_position_x"],
        head_y=columns["head_position_y"],
        head_direction=columns["head_orientation"],
        distance_from_wells=visit_rules.track_distance_from_wells(
            track_graph,
            columns["projected_x_position"],
            columns["projected_y_position"],
            columns["track_segment_id"],
        ),
        well_xy=np.array(
            [track_graph.nodes[well]["pos"] for well in range(6)], dtype=float
        ),
    )


def tracking_frames(
    led: tracking.LedFrames, dlc: tracking.DlcTracking | None
) -> tuple[NDArray[np.float64], NDArray[np.bool_], NDArray[np.float64]]:
    """The frames the lost stretches are found on: their times, which are lost,
    and the tracked position at each.

    A DeepLabCut epoch's frames are its own (``visit_rules.dlc_lost_frames``);
    an LED epoch's are the raw LED frames the upstream pipeline rejects
    (``tracking.rejected_led_frames``), at the LEDs' midpoint.

    Returns
    -------
    time : ndarray, shape (n_frames,)
    lost : ndarray of bool, shape (n_frames,)
    position : ndarray, shape (n_frames, 2)
        Cm.
    """
    if dlc is not None:
        return (
            dlc.time,
            visit_rules.dlc_lost_frames(dlc.likelihoods, dlc.position),
            dlc.position,
        )
    lost = tracking.rejected_led_frames(led.time, led.led1, led.led2)
    return led.time, lost, (led.led1 + led.led2) / 2.0


def read_lost_stretches(
    nwb_file_name: str, epoch_name: str, span: tuple[float, float]
) -> tuple[pd.DataFrame, tracking.LedFrames, tracking.DlcTracking | None]:
    """The epoch's lost stretches (``visit_rules.lost_stretches`` of
    :func:`tracking_frames`), from the camera's frames read
    ``analysis_exclusions.TRACKING_MARGIN_S`` beyond `span`, and the frames read."""
    led = tracking.read_raw_led_frames(
        tracking.raw_nwb_path(nwb_file_name),
        (span[0] - TRACKING_MARGIN_S, span[1] + TRACKING_MARGIN_S),
    )
    dlc = tracking.read_dlc_tracking(nwb_file_name, epoch_name)
    frame_time, lost, tracked = tracking_frames(led, dlc)
    return visit_rules.lost_stretches(frame_time, lost, tracked), led, dlc
