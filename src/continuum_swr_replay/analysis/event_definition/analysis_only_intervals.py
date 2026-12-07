"""The run of analysis-only intervals: one table per epoch, and the run's manifest.

Analysis-only intervals take time out of analyzed time
(``analyzed_time.excluded_intervals``) and nothing else: the decodes, the decode
masks, the SWR inventory and every other input read the artifact mask alone
(``artifact_masks``). The lead's decision of 2026-12-07. Each interval has a
``reason`` (``eligibility.ANALYSIS_ONLY_REASONS``: lost tracking, camera gaps,
time away from the well, the epoch's tails before the first poke-in and after
the last poke-out, and the two noise rules REF and N2), and the reader widens it
by its reason's reach (``eligibility.ANALYSIS_ONLY_REACH_S``).

A run folder, ``<root>/<run_id>/`` (``paths.analysis_only_intervals_root``),
holds:

- ``{epoch_id}_analysis_only_intervals.parquet``: the epoch's intervals and
  the statistic values that made each rule fire (:data:`INTERVAL_COLUMNS`),
  one row per interval, clipped to the epoch's analyzed span; no rows for an
  epoch without one. Rows may overlap; a reader takes the union.
- ``{epoch_id}_analysis_only_intervals.json``: the epoch's record
  (``runs.epoch_records``), with its ``status``, its analyzed span
  (``span_s``) and the file's path and sha256 (``outputs.intervals``).
- ``manifest.json``: gathered from the records.

``detection.artifacts.analysis_only_run`` makes a run
(``scripts/detection/run_analysis_only_intervals.py``); ``swr_source`` reads the
pinned one (``pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN``) through
:func:`epoch_analysis_only_intervals`, which serves an epoch only from a
manifest that names the folder, holds the epoch as ``ok`` and records the
sha256 the file still has.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.event_definition.eligibility import (
    ANALYSIS_ONLY_REASONS,
)
from continuum_swr_replay.runs import io as runs_io
from continuum_swr_replay.runs.io import sha256_file
from continuum_swr_replay.tables.io import write_table

__all__ = [
    "INTERVALS_NAME",
    "INTERVAL_COLUMNS",
    "OUTPUT_KEY",
    "AnalysisOnlyRunError",
    "empty_intervals",
    "epoch_analysis_only_intervals",
    "intervals_path",
    "make_intervals",
    "read_epoch_intervals",
    "validate_intervals",
    "write_intervals",
]

INTERVALS_NAME = "analysis_only_intervals"
"""The table's name in a run folder: ``{epoch_id}_{INTERVALS_NAME}.parquet``
and its record ``{epoch_id}_{INTERVALS_NAME}.json``."""

OUTPUT_KEY = "intervals"
"""The file's key in its epoch's record (``outputs.intervals``)."""

INTERVAL_COLUMNS: Mapping[str, str] = {
    "start_s": "float64",
    "end_s": "float64",
    "reason": "object",
    "visit": "int64",
    "max_distance_cm": "float64",
    "far_duration_s": "float64",
    "duration_s": "float64",
    "displacement_cm": "float64",
    "first_poke_in_s": "float64",
    "head_distance_cm": "float64",
    "block_start": "float64",
    "block_end": "float64",
    "n_windows": "float64",
    "statistic_max": "float64",
    "references": "object",
    "tetrodes": "object",
}
"""An intervals table's columns and dtypes, in order.

- ``start_s``, ``end_s``: the interval (seconds), as the rule gives it and
  clipped to the epoch's analyzed span, not widened (the reader widens it).
- ``reason``: one of ``eligibility.ANALYSIS_ONLY_REASONS``.
- The evidence (NaN, -1 or ``""`` where a reason has none):

  - time away (``excursion``, ``visit_rules.excursion_intervals``): ``visit``
    (its row among the epoch's visits), ``max_distance_cm``,
    ``far_duration_s``;
  - lost tracking and camera gaps (``visit_rules.tracking_intervals``):
    ``duration_s`` (as measured, before clipping), ``displacement_cm``,
    ``first_poke_in_s`` and ``head_distance_cm`` (the poke and the head's
    distance from its well there);
  - the tails (``visit_rules.outside_task_intervals``): none;
  - the noise rules (``noise_rules``): ``block_start``, ``block_end`` (the
    block before the rule's own widening), ``n_windows``, ``statistic_max``,
    ``references`` and ``tetrodes`` (comma-joined ids).
"""


class AnalysisOnlyRunError(ValueError):
    """A run of analysis-only intervals cannot serve an epoch: no manifest,
    another run's manifest, an epoch it did not run or that failed, a missing or
    changed file, or a malformed table."""


def intervals_path(run_dir: Path, epoch_id: str) -> Path:
    """``run_dir / {epoch_id}_analysis_only_intervals.parquet``."""
    return runs_io.output_path(epoch_id, Path(run_dir), INTERVALS_NAME)


def empty_intervals() -> pd.DataFrame:
    """An intervals table with no rows, in :data:`INTERVAL_COLUMNS`."""
    return make_intervals({})


_FILL: Mapping[str, Any] = {"visit": -1, "references": "", "tetrodes": ""}


def make_intervals(columns: Mapping[str, Any] | pd.DataFrame) -> pd.DataFrame:
    """An intervals table from some of its columns; the others are empty.

    Parameters
    ----------
    columns : mapping or pd.DataFrame
        Columns of :data:`INTERVAL_COLUMNS` (at least ``start_s``, ``end_s``
        and ``reason`` for a valid table); other columns are dropped.

    Returns
    -------
    pd.DataFrame
        In :data:`INTERVAL_COLUMNS`' order and dtypes: a missing evidence
        column is NaN, ``visit`` -1 and the id lists ``""``.
    """
    frame = pd.DataFrame(columns).reindex(columns=list(INTERVAL_COLUMNS))
    for name, fill in _FILL.items():
        frame[name] = frame[name].fillna(fill)
    return frame.astype(dict(INTERVAL_COLUMNS)).reset_index(drop=True)


def validate_intervals(table: pd.DataFrame, what: str) -> pd.DataFrame:
    """`table` in :data:`INTERVAL_COLUMNS`' order and dtypes, or raise.

    Raises
    ------
    AnalysisOnlyRunError
        If a column is missing, a reason is not one of
        ``eligibility.ANALYSIS_ONLY_REASONS``, a bound is not finite, or an
        interval ends before it starts.
    """
    missing = [name for name in INTERVAL_COLUMNS if name not in table.columns]
    if missing:
        raise AnalysisOnlyRunError(f"{what} lacks the columns {missing}")
    out = table.loc[:, list(INTERVAL_COLUMNS)].astype(dict(INTERVAL_COLUMNS))
    unknown = sorted(set(out["reason"]) - set(ANALYSIS_ONLY_REASONS))
    if unknown:
        raise AnalysisOnlyRunError(f"{what}: reasons {unknown} are not known")
    starts = out["start_s"].to_numpy()
    ends = out["end_s"].to_numpy()
    if not (np.isfinite(starts).all() and np.isfinite(ends).all()):
        raise AnalysisOnlyRunError(f"{what}: an interval bound is not finite")
    if (ends < starts).any():
        raise AnalysisOnlyRunError(f"{what}: an interval ends before it starts")
    return out.reset_index(drop=True)


def write_intervals(
    table: pd.DataFrame, path: Path, *, stamp: Mapping[str, Any]
) -> str:
    """Write one epoch's intervals atomically; return the file's sha256.

    Parameters
    ----------
    table : pd.DataFrame
        Columns :data:`INTERVAL_COLUMNS`; no rows for an epoch without one.
    path : Path
        Usually :func:`intervals_path`.
    stamp : mapping
        Kept as the table's ``attrs`` (in the parquet metadata): the run id,
        epoch id, span and commit.

    Raises
    ------
    AnalysisOnlyRunError
        If the table is malformed (:func:`validate_intervals`); nothing is
        written.
    """
    out = validate_intervals(table, str(path))
    out.attrs = dict(stamp)
    return sha256_file(write_table(out, path))


def read_epoch_intervals(run_dir: Path, epoch_id: str) -> pd.DataFrame:
    """One epoch's intervals, checked against the run's manifest.

    Parameters
    ----------
    run_dir : Path
        A run folder.
    epoch_id : str
        Such as ``"chimi20200225_02_r1_HPC"``.

    Returns
    -------
    pd.DataFrame
        Columns :data:`INTERVAL_COLUMNS`.

    Raises
    ------
    AnalysisOnlyRunError
        If the manifest is missing or another run's, does not hold the epoch,
        or holds it with a status other than ``ok``; if the file is missing (an
        epoch without intervals has an empty file) or its sha256 is not the
        recorded one; or if the table is malformed.
    """
    run_dir = Path(run_dir)
    try:
        manifest = runs_io.read_manifest(run_dir, names_folder=True)
    except ValueError as error:
        raise AnalysisOnlyRunError(f"analysis-only intervals: {error}") from error
    record = manifest["epochs"].get(epoch_id)
    if record is None:
        raise AnalysisOnlyRunError(
            f"{epoch_id} is not in the analysis-only interval run {run_dir.name}"
        )
    if record.get("status") != "ok":
        why = record.get("error") or record.get("reason") or "no reason recorded"
        raise AnalysisOnlyRunError(
            f"{epoch_id} is {record.get('status')!r} in the analysis-only interval "
            f"run {run_dir.name} ({str(why)[:200]})"
        )
    path = intervals_path(run_dir, epoch_id)
    try:
        runs_io.recorded_output(path, record, OUTPUT_KEY)
    except ValueError as error:
        raise AnalysisOnlyRunError(f"{epoch_id}: {error}") from error
    return validate_intervals(pd.read_parquet(path), str(path))


def epoch_analysis_only_intervals(run_dir: Path | None, epoch_id: str) -> pd.DataFrame:
    """The epoch's analysis-only intervals as excluded time reads them.

    Parameters
    ----------
    run_dir : Path or None
        The run folder; None when no run is pinned.
    epoch_id : str

    Returns
    -------
    pd.DataFrame
        ``start_time``, ``end_time`` (seconds, closed, not widened) and
        ``reason``, in time order; no rows when no run is pinned or the epoch
        has none.

    Raises
    ------
    AnalysisOnlyRunError
        If the run cannot serve the epoch (:func:`read_epoch_intervals`).
    """
    table = (
        empty_intervals()
        if run_dir is None
        else read_epoch_intervals(run_dir, epoch_id)
    )
    out = pd.DataFrame(
        {
            "start_time": table["start_s"].to_numpy(dtype=np.float64),
            "end_time": table["end_s"].to_numpy(dtype=np.float64),
            "reason": table["reason"].to_numpy(dtype=object),
        }
    )
    return out.sort_values(["start_time", "end_time"], kind="stable").reset_index(
        drop=True
    )
