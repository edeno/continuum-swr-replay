"""The run of analysis-only intervals: the visit, tracking and noise rules on
every analyzed epoch.

For each analyzed epoch the run stores one table of intervals
(``event_definition.analysis_exclusions``): where the rules of
``event_definition.visit_rules`` (on the present visits of the session cache)
and of ``noise_rules`` fire, each with its ``reason`` and the statistic values
that made it fire, clipped to the epoch's analyzed span. The analyses' selections
read the pinned run (``pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN``) through
``analysis_exclusions``; excluded time (``analyzed_time.excluded_intervals``),
the decodes, the decode masks and the detectors never do. The lead's decision
of 2026-12-07.

What it holds, by reason:

- ``lost_tracking_at_first_poke``, ``lost_tracking_moved`` and
  ``camera_gap`` (``visit_rules.tracking_intervals``): the lost stretches of
  the camera's own frames (:func:`tracking_frames`: the LED frames the
  upstream pipeline rejects, or the DeepLabCut frames below its likelihood),
  read ``analysis_exclusions.TRACKING_MARGIN_S`` beyond the analyzed span; camera gaps of the
  raw LED timestamps and, in a DeepLabCut epoch, of its frames and its video's.
- ``time_away`` (``visit_rules.excursion_intervals``): time away from the well
  inside the visits, on the decode frame's head position.
- ``head_never_at_port`` (``visit_rules.head_never_at_port_intervals``): the
  visits none of whose poke bouts has the tracked head at the port, on the
  session cache's bout statistics (stored and labeled, not active until the
  lead approves the rule).
- ``before_first_poke_in``, ``after_last_poke_out``
  (``visit_rules.outside_task_intervals``): the analyzed span before the first
  poke-in and after the last poke-out of the visits (stored and labeled, not
  active by default).
- ``noise_n2`` (``noise_rules.same_size_mark_blocks``): the N2 blocks, widened
  by the rule's own ``NOISE_WIDENING_S``.

The visits are the session cache's, each ending at the setting's end
(``session_cache.VISIT_END``: by default its last nose poke, the end of the
last bout that the turned-around rule, rule 1 of ``visit_rules``, keeps,
applied when the cache was built), and the run records its rules
(``analysis_rules.intervals_run_rules``, ``rules`` in the run's header: the
visit end, the turned-around rule's constants of the cache entries it read
and every rule constant of its intervals).

Every input is read, never written: the decode frame (the head position, as
the decoders saved it), the session cache's visits, poke bouts and track
graph, the raw LED frames and the raw epoch's bounds from
the raw NWB file, the DeepLabCut position, the marks (``data_loaders``), and
the artifact run's analyzed span (the noise rule's window grid starts there).
"""

from __future__ import annotations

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
from continuum_swr_replay.analysis.detection.artifacts.features import (
    same_size_marks,
    window_counts,
)
from continuum_swr_replay.analysis.event_definition import noise_rules, visit_rules
from continuum_swr_replay.analysis.event_definition.analysis_exclusions import (
    INTERVALS_NAME,
    OUTPUT_KEY,
    intervals_path,
    make_intervals,
    write_intervals,
)
from continuum_swr_replay.analysis.event_definition.analysis_rules import (
    RULES,
    intervals_run_rules,
)
from continuum_swr_replay.analysis.event_definition.artifact_intervals import (
    read_manifest as read_artifact_manifest,
)
from continuum_swr_replay.analysis.event_definition.visit_rule_inputs import (
    EpochPosition,
    read_epoch_position,
    read_lost_stretches,
    setting_visits,
)
from continuum_swr_replay.data_loaders import tracking
from continuum_swr_replay.data_loaders.spikes import (
    get_hpc_marks,
    get_hpc_tetrode_references,
)
from continuum_swr_replay.decoding.identifiers import format_epoch_identifier
from continuum_swr_replay.paths import artifact_intervals_root
from continuum_swr_replay.runs.batch import lost_epoch_record, not_ok, peak_rss_gib
from continuum_swr_replay.runs.epoch_records import gather_manifest, write_record
from continuum_swr_replay.runs.io import json_ready
from continuum_swr_replay.runs.threads import pool_context

__all__ = [
    "clip_to_span",
    "day_noise_intervals",
    "epoch_table",
    "noise_rows",
    "noise_window_edges",
    "visit_rule_intervals",
]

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
    (``visit_rule_inputs.setting_visits``; rule 1 decides the ends and ``is_poke``, which
    bouts are pokes).

    Returns
    -------
    pd.DataFrame
        ``visit_rules``' masked-interval columns: the time away from the well,
        the lost stretches and camera gaps that are masked, the visits whose
        tracked head is never at the port (on ``bouts``' rule-1 distances,
        the session cache's), and the tails.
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
        visit_rules.head_never_at_port_intervals(bouts, visits),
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
            "reason": pd.Series("noise_n2", index=blocks.index, dtype=object),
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
    """One epoch's intervals table: the rules' rows, clipped to the analyzed
    span, in time order."""
    frames = [make_intervals(part) for part in parts]
    table = pd.concat(frames, ignore_index=True) if frames else make_intervals({})
    return (
        clip_to_span(table, span)
        .sort_values(["start_s", "end_s"], kind="stable")
        .reset_index(drop=True)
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


def epoch_tracking_and_visits(
    nwb_file_name: str, epoch_name: str, epoch_id: str
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """One epoch's tracking and visit-rule intervals, and what was read."""
    entry = session_cache.cached_entry(epoch_id)  # read once
    position = read_epoch_position(epoch_id, track_graph=entry["track_graph"])
    span = position.span
    stretches, led, dlc = read_lost_stretches(nwb_file_name, epoch_name, span)
    gap_sources = [led.time]
    if dlc is not None:
        gap_sources.append(dlc.time)
        video = tracking.read_video_frame_times(nwb_file_name, epoch_name)
        if video is not None:
            gap_sources.append(video)
    gaps = camera_gap_rows(gap_sources, span)
    visits, bouts, is_poke = setting_visits(
        entry["port_experiences"], entry["poke_bouts"]
    )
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
    day_epochs: Mapping[str, tuple[float, float] | None],
    output_dir: Path,
    header: Mapping[str, Any],
) -> dict[str, str]:
    """Every epoch of ``day_epochs`` (as :func:`day_noise_intervals` takes
    them): its table and its record, written.

    An epoch that fails is recorded with its error and writes no table; a
    failure of the day's noise rules fails each of its epochs.

    Returns
    -------
    dict
        Each epoch id's status.
    """
    statuses = {}
    try:
        noise: DayNoise | None = day_noise_intervals(nwb_file_name, day_epochs)
        noise_error = None
    except Exception as error:  # recorded per epoch
        noise, noise_error = None, error
    for epoch_name in day_epochs:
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
                "peak_rss_gib": peak_rss_gib(),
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
    nwb_file_name, day_epochs = job
    return run_day(nwb_file_name, day_epochs, output_dir, header)


def run_header(
    run_id: str,
    produced_by: str,
    provenance: Mapping,
    visits_of: Iterable[str] | None = None,
) -> dict[str, Any]:
    """The run's header: what its records and manifest share, with the record
    of its rules (``analysis_rules.intervals_run_rules``; the turned-around
    rule's constants of the cache entries of ``visits_of``, the epochs it
    runs; None: the code's).

    Raises
    ------
    FileNotFoundError
        If an epoch of ``visits_of`` has no session cache entry.
    """
    artifact_run = pinned_runs.ARTIFACT_INTERVALS_RUN
    return {
        "produced_by": produced_by,
        "run_id": run_id,
        RULES: intervals_run_rules(run_id, visits_of=visits_of),
        "inputs": {
            "artifact_intervals_run": {"run_id": artifact_run},
        },
        "provenance": dict(provenance),
    }


def day_jobs(
    register: pd.DataFrame, epoch_ids: Iterable[str]
) -> list[tuple[str, dict[str, tuple[float, float] | None]]]:
    """One job per NWB file: its analyzed epochs to run, each with the artifact
    run's span (None: the run holds none).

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
        jobs.append((str(nwb_file_name), day))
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
    """The manifest's epochs whose status is not ``ok`` (``runs.batch.not_ok``)."""
    return sorted(
        epoch_id for epoch_id, record in manifest["epochs"].items() if not_ok(record)
    )
