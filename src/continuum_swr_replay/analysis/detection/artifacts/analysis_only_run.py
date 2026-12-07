"""The run of analysis-only intervals: the visit, tracking and noise rules on
every analyzed epoch.

For each analyzed epoch the run stores one table of intervals
(``event_definition.analysis_exclusions``): where the rules of
``event_definition.visit_rules`` (on the present visits of the session cache)
and of ``noise_rules`` fire, each with its ``reason`` and the statistic values
that made it fire, clipped to the epoch's analyzed span. Analyzed time reads
the pinned run (``pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN``); the decodes, the
decode masks and the detectors never do. The lead's decision of 2026-12-07.

What it holds, by reason:

- ``lost_tracking_at_first_poke``, ``lost_tracking_moved`` and
  ``camera_gap`` (``visit_rules.tracking_intervals``): the lost stretches of
  the camera's own frames (:func:`tracking_frames`: the LED frames the
  upstream pipeline rejects, or the DeepLabCut frames below its likelihood),
  read :data:`TRACKING_MARGIN_S` beyond the analyzed span; camera gaps of the
  raw LED timestamps and, in a DeepLabCut epoch, of its frames and its video's.
- ``time_away`` (``visit_rules.excursion_intervals``): time away from the well
  inside the visits, on the decode frame's head position.
- ``before_first_poke_in``, ``after_last_poke_out``
  (``visit_rules.outside_task_intervals``): the analyzed span before the first
  poke-in and after the last poke-out of the visits (stored and labeled, not
  active by default).
- ``noise_n2`` (``noise_rules.same_size_mark_blocks``): the N2 blocks, widened
  by the rule's own ``NOISE_WIDENING_S``.

The visits are the session cache's, each ending at the setting's end
(``session_cache.VISIT_END``: by default its last nose poke, rule 1 of
``visit_rules`` applied when the cache was built), and the run records it
(:func:`run_settings`).

Every input is read, never written: the decode frame (the head position, as
the decoders saved it), the session cache's visits, poke bouts and track
graph, the raw LED frames and the raw epoch's bounds from
the raw NWB file, the DeepLabCut position, the marks (``data_loaders``), and
the artifact run's analyzed span (the noise rule's window grid starts there).
"""

from __future__ import annotations

import resource
import time as clock
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from continuum_swr_replay import pinned_runs, session_cache
from continuum_swr_replay.analysis.detection.artifacts import noise_rules
from continuum_swr_replay.analysis.detection.artifacts.features import (
    same_size_marks,
    window_counts,
)
from continuum_swr_replay.analysis.event_definition import visit_rules
from continuum_swr_replay.analysis.event_definition.analysis_exclusions import (
    INTERVALS_NAME,
    OUTPUT_KEY,
    intervals_path,
    make_intervals,
    write_intervals,
)
from continuum_swr_replay.analysis.event_definition.artifact_intervals import (
    read_manifest as read_artifact_manifest,
)
from continuum_swr_replay.data_loaders import tracking
from continuum_swr_replay.data_loaders.spikes import (
    get_hpc_marks,
    get_hpc_tetrode_references,
)
from continuum_swr_replay.decoding.files import data_over_time_suffix
from continuum_swr_replay.decoding.identifiers import format_epoch_identifier
from continuum_swr_replay.paths import artifact_intervals_root, processed_data_dir
from continuum_swr_replay.runs.batch import lost_epoch_record
from continuum_swr_replay.runs.epoch_records import gather_manifest, write_record
from continuum_swr_replay.runs.io import json_ready
from continuum_swr_replay.runs.threads import pool_context
from continuum_swr_replay.session_cache import (
    cached_port_experiences,
    cached_track_graph,
)

__all__ = [
    "DIO_MARGIN_S",
    "TRACKING_MARGIN_S",
    "EpochPosition",
    "clip_to_span",
    "REASON_OF_RULE",
    "day_noise_intervals",
    "epoch_table",
    "noise_rows",
    "noise_window_edges",
    "present_visits",
    "run_settings",
    "tracking_frames",
    "visit_rule_intervals",
]

TRACKING_MARGIN_S = 1.0
"""Seconds of raw LED frames read beyond the analyzed span on each side, so a
lost stretch crossing the span's edge is measured whole (the tracking-rule
vetting's window, 2026-12-07); its interval is then clipped to the span."""

DIO_MARGIN_S = 5.0
"""Seconds of beam breaks read beyond the analyzed span on each side, so a bout
at its edge is read whole."""

REASON_OF_RULE = {"excursion": "time_away", "N2": "noise_n2"}
"""The stored reason of a rule whose own name differs: ``visit_rules``'
``excursion`` is ``time_away``, the noise rule ``N2`` is ``noise_n2``."""

POSITION_COLUMNS = (
    "head_position_x",
    "head_position_y",
    "head_orientation",
    "projected_x_position",
    "projected_y_position",
    "track_segment_id",
)
"""The decode frame's columns the visit rules read."""


def run_settings() -> dict[str, Any]:
    """What every epoch of a run shares: every rule constant, as JSON types.

    Read when called, so a run records the values it ran with; an epoch's
    record made under other settings is run again.
    """
    visit_constants = {
        name.lower(): getattr(visit_rules, name)
        for name in (
            "EXCURSION_DISTANCE_CM",
            "EXCURSION_MIN_DURATION_S",
            "EXCURSION_RETURN_RADIUS_CM",
            "LOST_AT_POKE_MIN_HEAD_DISTANCE_CM",
            "LOST_STRETCH_MIN_DURATION_S",
            "LOST_STRETCH_MIN_DISPLACEMENT_CM",
            "CAMERA_GAP_MIN_S",
            "DLC_LIKELIHOOD_THRESHOLD",
        )
    }
    settings: dict[str, Any] = json_ready(
        {
            "visit_rules": visit_constants,
            "noise_rules": noise_rules.noise_rule_constants(),
            "tracking": {
                "max_led_separation_cm": tracking.MAX_LED_SEPARATION_CM,
                "max_led_speed_cm_s": tracking.MAX_LED_SPEED_CM_S,
                "led_speed_smoothing_s": tracking.LED_SPEED_SMOOTHING_S,
                "tracking_margin_s": TRACKING_MARGIN_S,
            },
            "visits": "the session cache's port experiences and poke bouts, "
            f"{session_cache.VISIT_END_TEXT[session_cache.check_visit_end()]}",
            "visit_end": session_cache.check_visit_end(),
            "artifact_run": pinned_runs.ARTIFACT_INTERVALS_RUN,
        }
    )
    return settings


# ---------------------------------------------------------------- pure parts


def clip_to_span(table: pd.DataFrame, span: tuple[float, float]) -> pd.DataFrame:
    """The rows of an intervals table that share time with `span`, clipped to it.

    A row that only touches the span, or lies outside it, is left out.
    """
    starts = table["start_s"].to_numpy(dtype=np.float64)
    ends = table["end_s"].to_numpy(dtype=np.float64)
    inside = (ends > span[0]) & (starts < span[1])
    out = table.loc[inside].copy()
    out["start_s"] = np.maximum(starts[inside], span[0])
    out["end_s"] = np.minimum(ends[inside], span[1])
    return out.reset_index(drop=True)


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


def camera_gap_rows(
    gap_sources: Sequence[NDArray[np.float64]], span: tuple[float, float]
) -> pd.DataFrame:
    """The camera gaps of every timestamp source, inside `span`, each gap once.

    ``visit_rules.camera_gaps`` of each source, clipped to the span (a gap
    before the analyzed frame is none of the analysis's). Gaps of two sources
    that overlap are one gap (the camera's, stamped twice): one row over their
    union, with the longest one's duration.
    """
    parts = [visit_rules.camera_gaps(times) for times in gap_sources]
    gaps = (
        pd.concat(parts, ignore_index=True)
        if parts
        else visit_rules.camera_gaps(np.zeros(1))
    )
    gaps = clip_to_span(gaps, span).sort_values("start_s", kind="stable")
    rows: list[dict[str, float]] = []
    for gap in gaps.itertuples(index=False):
        if rows and gap.start_s <= rows[-1]["end_s"]:
            rows[-1]["end_s"] = max(rows[-1]["end_s"], float(gap.end_s))
            rows[-1]["duration_s"] = max(rows[-1]["duration_s"], float(gap.duration_s))
            continue
        rows.append(
            {
                "start_s": float(gap.start_s),
                "end_s": float(gap.end_s),
                "duration_s": float(gap.duration_s),
            }
        )
    return pd.DataFrame(rows, columns=["start_s", "end_s", "duration_s"])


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
    visits = (
        port_experiences[["port", "arrival_time", "departure_time"]]
        .astype({"port": np.int64, "arrival_time": float, "departure_time": float})
        .sort_values("arrival_time", kind="stable")
        .reset_index(drop=True)
    )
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
    epoch_id: str, visit_end: str | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, NDArray[np.bool_]]:
    """The epoch's visits and poke bouts from the session cache, each visit
    ending at `visit_end` (default the setting ``session_cache.VISIT_END``),
    and which bouts are pokes for that end (``session_cache.bout_is_poke``).

    Returns
    -------
    visits : pd.DataFrame
        ``port``, ``arrival_time``, ``departure_time``, in time order.
    bouts : pd.DataFrame
        The entry's poke bouts (``start_time``, ``end_time``, ``port``, ...).
    is_poke : ndarray of bool, shape (n_bouts,)
    """
    visits = (
        session_cache.with_visit_end(cached_port_experiences(epoch_id), visit_end)[
            ["port", "arrival_time", "departure_time"]
        ]
        .astype({"port": np.int64, "arrival_time": float, "departure_time": float})
        .sort_values("arrival_time", kind="stable")
        .reset_index(drop=True)
    )
    bouts = session_cache.cached_poke_bouts(epoch_id)
    return visits, bouts, session_cache.bout_is_poke(bouts, visit_end)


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


def visit_rule_intervals(
    position: EpochPosition,
    visits: pd.DataFrame,
    bouts: pd.DataFrame,
    stretches: pd.DataFrame,
    gaps: pd.DataFrame,
    *,
    is_poke: NDArray[np.bool_],
) -> pd.DataFrame:
    """Rules 2 to 4 of ``visit_rules`` on the visits of the setting's end
    (:func:`setting_visits`; rule 1 decides the ends and ``is_poke``, which
    bouts are pokes).

    Returns
    -------
    pd.DataFrame
        ``visit_rules``' masked-interval columns: the time away from the well,
        the lost stretches and camera gaps that are masked, and the tails.
    """
    arrivals = visits["arrival_time"].to_numpy(dtype=float)
    parts = [
        visit_rules.excursion_intervals(
            position.time,
            position.distance_from_wells,
            bouts,
            is_poke,
            visits,
        ),
        visit_rules.tracking_intervals(
            stretches,
            gaps,
            arrivals,
            visit_rules.head_distance_at_pokes(
                position.time,
                position.head_x,
                position.head_y,
                arrivals,
                visits["port"].to_numpy(dtype=np.int64),
                position.well_xy,
            ),
        ),
        visit_rules.outside_task_intervals(*position.span, visits),
    ]
    return pd.concat(
        [part for part in parts if len(part)] or parts[:1], ignore_index=True
    )


def noise_window_edges(origin: float, start: float, stop: float) -> NDArray[np.float64]:
    """The 1-s window grid of the noise rules over a raw epoch: every whole
    window inside ``[start, stop]`` on the grid that starts at `origin` (the
    artifact run's analyzed span start, else the raw epoch's start).

    Returns
    -------
    ndarray, shape (n_windows + 1,)
        The windows' edges (s).
    """
    step = noise_rules.NOISE_WINDOW_S
    first = int(np.ceil((start - origin) / step))
    last = int(np.floor((stop - origin) / step))
    return origin + step * np.arange(first, last + 1, dtype=np.float64)


def noise_rows(blocks: pd.DataFrame) -> pd.DataFrame:
    """An N2 block table as intervals of reason ``noise_n2``: the interval is the
    block widened by the rule's own widening, the evidence its columns."""
    return make_intervals(
        {
            "start_s": blocks["start_time"],
            "end_s": blocks["end_time"],
            "reason": blocks["rule"].map(REASON_OF_RULE),
            "block_start": blocks["block_start"],
            "block_end": blocks["block_end"],
            "n_windows": blocks["n_windows"],
            "statistic_max": blocks["statistic_max"],
            "references": blocks["references"],
            "tetrodes": blocks["tetrodes"],
        }
    )


def epoch_table(
    parts: Iterable[pd.DataFrame], span: tuple[float, float]
) -> pd.DataFrame:
    """One epoch's intervals table: the rules' rows (their reasons as stored,
    :data:`REASON_OF_RULE`), clipped to the analyzed span, in time order."""
    frames = [
        make_intervals(part.assign(reason=part["reason"].replace(REASON_OF_RULE)))
        for part in parts
    ]
    table = pd.concat(frames, ignore_index=True) if frames else make_intervals({})
    table = clip_to_span(make_intervals(table), span)
    return make_intervals(
        table.sort_values(["start_s", "end_s"], kind="stable").reset_index(drop=True)
    )


# ---------------------------------------------------------------- the noise rule


@dataclass
class DayNoise:
    """A day's N2 blocks of its analyzed epochs, and what they cost."""

    blocks: dict[str, pd.DataFrame] = field(default_factory=dict)
    seconds: dict[str, float] = field(default_factory=dict)


def day_noise_intervals(
    nwb_file_name: str,
    day_epochs: Mapping[str, tuple[float, float] | None],
    *,
    read_references: Callable[[str], pd.DataFrame] = get_hpc_tetrode_references,
    read_marks: Callable[[str], tuple[list, list]] = get_hpc_marks,
    read_bounds: Callable[[Path, str], tuple[float, float]] = (
        tracking.read_raw_epoch_bounds
    ),
    raw_path: Callable[[str], Path] = tracking.raw_nwb_path,
) -> DayNoise:
    """N2 on one day's analyzed epochs: the marks read once, counted on each
    epoch's 1-s window grid over its whole raw epoch.

    Parameters
    ----------
    nwb_file_name : str
    day_epochs : mapping
        Each analyzed epoch name -> the artifact run's analyzed span (the
        grid's origin), or None (the grid starts at the raw epoch's start).

    Returns
    -------
    DayNoise
        By epoch name: the N2 blocks (``noise_rules.NOISE_BLOCK_COLUMNS``) and
        the seconds each took.
    """
    references = read_references(nwb_file_name)
    tetrodes = references["sort_group_id"].to_numpy(dtype=np.int64)
    reference_of = references["reference_electrode_id"].to_numpy(dtype=np.int64)
    spike_times, marks = read_marks(nwb_file_name)
    if len(spike_times) != len(tetrodes):
        raise ValueError(
            f"{nwb_file_name}: {len(spike_times)} tetrodes of marks, "
            f"{len(tetrodes)} of references"
        )
    same = [
        times[same_size_marks(waveforms, min_ratio=noise_rules.N2_SAME_SIZE_RATIO)]
        for times, waveforms in zip(spike_times, marks, strict=True)
    ]
    path = raw_path(nwb_file_name)
    out = DayNoise()
    for epoch_name, span in day_epochs.items():
        started = clock.perf_counter()
        start, stop = read_bounds(path, epoch_name)
        edges = noise_window_edges(start if span is None else span[0], start, stop)
        counts = np.array([window_counts(times, edges) for times in same]).reshape(
            len(same), edges.size - 1
        )
        out.blocks[epoch_name] = noise_rules.same_size_mark_blocks(
            edges[:-1], counts, tetrodes, reference_of
        )
        out.seconds[epoch_name] = clock.perf_counter() - started
    return out


# ---------------------------------------------------------------- one day


def read_epoch_position(epoch_id: str, *, track_graph: Any = None) -> EpochPosition:
    """The decode frame's head position and the track distance from each well.

    The frame is read as the decoder saved it (``pd.read_pickle``: its
    position columns are the decoder's input, not the analysis read), and the
    track graph from the session cache unless `track_graph` is given (the
    session cache's builder, before the entry exists).
    """
    path = processed_data_dir() / f"{epoch_id}{data_over_time_suffix()}"
    frame: Any = pd.read_pickle(path)
    columns = {
        name: frame[name].to_numpy(dtype=np.float64) for name in POSITION_COLUMNS
    }
    time = frame.index.to_numpy(dtype=np.float64)
    del frame
    graph = cached_track_graph(epoch_id) if track_graph is None else track_graph
    return EpochPosition(
        time=time,
        head_x=columns["head_position_x"],
        head_y=columns["head_position_y"],
        head_direction=columns["head_orientation"],
        distance_from_wells=visit_rules.track_distance_from_wells(
            graph,
            columns["projected_x_position"],
            columns["projected_y_position"],
            columns["track_segment_id"],
        ),
        well_xy=np.array([graph.nodes[well]["pos"] for well in range(6)], dtype=float),
    )


def read_lost_stretches(
    nwb_file_name: str, epoch_name: str, span: tuple[float, float]
) -> tuple[pd.DataFrame, tracking.LedFrames, tracking.DlcTracking | None]:
    """The epoch's lost stretches (``visit_rules.lost_stretches`` of
    :func:`tracking_frames`), from the camera's frames read
    :data:`TRACKING_MARGIN_S` beyond `span`, and the frames read."""
    led = tracking.read_raw_led_frames(
        tracking.raw_nwb_path(nwb_file_name),
        (span[0] - TRACKING_MARGIN_S, span[1] + TRACKING_MARGIN_S),
    )
    dlc = tracking.read_dlc_tracking(nwb_file_name, epoch_name)
    frame_time, lost, tracked = tracking_frames(led, dlc)
    return visit_rules.lost_stretches(frame_time, lost, tracked), led, dlc


def epoch_tracking_and_visits(
    nwb_file_name: str, epoch_name: str, epoch_id: str
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """One epoch's tracking and visit-rule intervals, and what was read."""
    position = read_epoch_position(epoch_id)
    span = position.span
    stretches, led, dlc = read_lost_stretches(nwb_file_name, epoch_name, span)
    gap_sources = [led.time]
    if dlc is not None:
        gap_sources.append(dlc.time)
        video = tracking.read_video_frame_times(nwb_file_name, epoch_name)
        if video is not None:
            gap_sources.append(video)
    gaps = camera_gap_rows(gap_sources, span)
    visits, bouts, is_poke = setting_visits(epoch_id)
    rows = visit_rule_intervals(
        position, visits, bouts, stretches, gaps, is_poke=is_poke
    )
    facts = {
        "span_s": [span[0], span[1]],
        "tracking_source": "dlc" if dlc is not None else "led",
        "n_frames": int(dlc.time.size if dlc is not None else led.time.size),
        "n_lost_stretches": int(len(stretches)),
        "n_visits": int(len(visits)),
        "n_bouts": int(len(bouts)),
    }
    return rows, facts


def run_day(
    nwb_file_name: str,
    analyzed: Sequence[str],
    day_epochs: Mapping[str, tuple[float, float] | None],
    output_dir: Path,
    header: Mapping[str, Any],
) -> dict[str, str]:
    """Every analyzed epoch of one day: its table and its record, written.

    An epoch that fails is recorded with its error and writes no table; a
    failure of the day's noise rules fails each of its epochs.

    Returns
    -------
    dict
        Each epoch id's status.
    """
    statuses = {}
    try:
        noise: DayNoise | None = day_noise_intervals(
            nwb_file_name, {name: day_epochs.get(name) for name in analyzed}
        )
        noise_error = None
    except Exception as error:  # recorded per epoch
        noise, noise_error = None, error
    for epoch_name in analyzed:
        epoch_id = format_epoch_identifier(nwb_file_name, epoch_name, "HPC")
        path = intervals_path(output_dir, epoch_id)
        started = clock.perf_counter()
        try:
            if noise is None:
                raise RuntimeError(f"the day's noise rules failed: {noise_error!r}")
            rows, facts = epoch_tracking_and_visits(nwb_file_name, epoch_name, epoch_id)
            table = epoch_table(
                [rows, noise_rows(noise.blocks[epoch_name])],
                (facts["span_s"][0], facts["span_s"][1]),
            )
            sha = write_intervals(
                table,
                path,
                stamp={"run_id": output_dir.name, "epoch_id": epoch_id, **facts},
            )
            record = {
                "status": "ok",
                "nwb_file_name": nwb_file_name,
                "epoch_name": epoch_name,
                **facts,
                "n_intervals": table["reason"].value_counts().to_dict(),
                "seconds": table.assign(s=table["end_s"] - table["start_s"])
                .groupby("reason")["s"]
                .sum()
                .to_dict(),
                "wall_clock_s": clock.perf_counter()
                - started
                + noise.seconds.get(epoch_name, 0.0),
                "process_peak_rss_gib": resource.getrusage(
                    resource.RUSAGE_SELF
                ).ru_maxrss
                / 2**20,
                "outputs": {OUTPUT_KEY: {"path": str(path), "sha256": sha}},
            }
        except Exception as error:  # recorded per epoch, and the run exits with it
            path.unlink(missing_ok=True)
            record = {
                "nwb_file_name": nwb_file_name,
                "epoch_name": epoch_name,
                **lost_epoch_record(error),
            }
        write_record(output_dir, epoch_id, INTERVALS_NAME, header, json_ready(record))
        statuses[epoch_id] = record["status"]
    return statuses


def _run_day_job(job: tuple, output_dir: Path, header: Mapping[str, Any]) -> dict:
    nwb_file_name, analyzed, day_epochs = job
    return run_day(nwb_file_name, analyzed, day_epochs, output_dir, header)


def run_header(run_id: str, produced_by: str, provenance: Mapping) -> dict[str, Any]:
    """The run's header: what its records and manifest share."""
    artifact_run = pinned_runs.ARTIFACT_INTERVALS_RUN
    return {
        "produced_by": produced_by,
        "run_id": run_id,
        "settings": run_settings(),
        "inputs": {
            "artifact_intervals_run": {"run_id": artifact_run},
        },
        "provenance": dict(provenance),
    }


def day_jobs(
    register: pd.DataFrame, epoch_ids: Iterable[str]
) -> list[tuple[str, list[str], dict[str, tuple[float, float] | None]]]:
    """One job per NWB file: its analyzed epochs to run, with the artifact run's
    span of each.

    Parameters
    ----------
    register : pd.DataFrame
        ``epoch_register.read_register()``.
    epoch_ids : iterable of str
        The analyzed epochs to run.
    """
    wanted = set(epoch_ids)
    artifact_run = pinned_runs.ARTIFACT_INTERVALS_RUN
    spans: dict[str, Any] = {}
    if artifact_run is not None:
        manifest = read_artifact_manifest(artifact_intervals_root() / artifact_run)
        spans = {
            epoch_id: record.get("span_s")
            for epoch_id, record in manifest["epochs"].items()
        }
    jobs = []
    for nwb_file_name, rows in register.groupby(level="nwb_file_name"):
        names = [name for _, name in rows.index if name != "*"]
        ids = {
            name: format_epoch_identifier(nwb_file_name, name, "HPC") for name in names
        }
        run = [name for name in names if ids[name] in wanted]
        if not run:
            continue
        day = {
            name: (tuple(spans[ids[name]]) if spans.get(ids[name]) else None)
            for name in run
        }
        jobs.append((str(nwb_file_name), run, day))
    return jobs


def build_run(
    output_dir: Path,
    jobs: Sequence[tuple],
    header: Mapping[str, Any],
    n_workers: int,
) -> dict[str, Any]:
    """Run every day job, one process per day, and gather the manifest.

    Returns
    -------
    dict
        The manifest (``runs.epoch_records.gather_manifest``).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    work = partial(_run_day_job, output_dir=output_dir, header=header)
    if n_workers <= 1:
        for job in jobs:
            print(job[0], work(job), flush=True)
    else:
        with pool_context().Pool(n_workers, maxtasksperchild=1) as pool:
            for job, statuses in zip(jobs, pool.imap(work, jobs), strict=True):
                print(job[0], statuses, flush=True)
    return gather_manifest(output_dir, INTERVALS_NAME, header)


def failed_epochs(manifest: Mapping[str, Any]) -> list[str]:
    """The manifest's epochs whose status is not ``ok``."""
    return sorted(
        epoch_id
        for epoch_id, record in manifest["epochs"].items()
        if record.get("status") != "ok"
    )
