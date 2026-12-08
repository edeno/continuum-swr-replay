"""Analysis exclusions: labels, not drops, for the rules the analyses apply.

The lead's decisions of 2026-12-07: the new rules (lost tracking, camera gaps,
time away from the well, same-size-mark noise N2, and the epoch's tails) do not
join excluded time and drop no row when the tables are built. Every event,
event x arm, event x patch and stop row and every time bin keeps its place
and carries the reasons whose intervals its window touches
(:data:`LABEL_COLUMN`, :func:`exclusion_labels`); one selection setting, the
active reasons (:data:`DEFAULT_ACTIVE_REASONS` by default), says which leave
the analyses (``cohort_selection.select_analyzed_events`` for rows,
``well_visits.window_in_analyzed_visit_time`` for any other window,
``well_visits.in_analyzed_visit_time`` for samples). The artifact mask stays
the only hard drop (``analyzed_time.excluded_intervals``).

The labels are analysis-only: the decodes, the decode masks, the SWR inventory
and the other detectors never read them
(``tests/repository/test_analysis_only_intervals_stay_out_of_inputs.py``). The
next re-decode is to take the lost-tracking and noise intervals out of the
encoding model too (the lead's note for later).

This module holds:

- the reasons (:data:`REASONS`, in their fixed order), the default active set
  and each reason's reach (:data:`REACH_S`: N2 by the artifact mask's 0.3 s,
  on top of the rule's own widening; the behavioral reasons none);
- the stored run, one table per analyzed epoch (:data:`INTERVAL_COLUMNS`), its
  writer and its reader, as the other per-epoch runs (a manifest that names
  its folder, each file's sha256); ``detection.artifacts.analysis_only_run``
  makes it (``scripts/detection/run_analysis_only_intervals.py``);
- the settings a run records (:func:`intervals_run_settings`: the visit end and
  every rule constant) and why the pinned run is stale, when its recorded
  settings are not the code's (:func:`intervals_run_staleness`; read by the
  staleness of every output, ``cohort_selection.subset_staleness`` and
  ``cohort_selection.output_staleness``);
- the pinned run's intervals of an epoch, widened (:func:`epoch_exclusions`;
  ``pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN``, None: no interval and no label
  anywhere);
- the one labeling rule: a window carries a reason when it shares any time
  with that reason's widened interval, closed (touching counts), the "wholly
  outside" rule of excluded time (:func:`exclusion_labels`).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from continuum_swr_replay import pinned_runs, session_cache
from continuum_swr_replay.analysis.event_definition import noise_rules, visit_rules
from continuum_swr_replay.analysis.event_definition.eligibility import (
    ARTIFACT_REACH_S,
)
from continuum_swr_replay.data_loaders import tracking
from continuum_swr_replay.intervals import overlaps_intervals
from continuum_swr_replay.paths import analysis_only_intervals_root
from continuum_swr_replay.runs import io as runs_io
from continuum_swr_replay.runs.io import json_ready, sha256_file
from continuum_swr_replay.tables.io import write_table

__all__ = [
    "DEFAULT_ACTIVE_REASONS",
    "INTERVALS_NAME",
    "INTERVAL_COLUMNS",
    "LABEL_COLUMN",
    "LABEL_SEPARATOR",
    "OUTPUT_KEY",
    "REACH_S",
    "REASONS",
    "NO_EXCLUSIONS",
    "TABLE_RUN_ATTR",
    "TRACKING_MARGIN_S",
    "ActiveExclusions",
    "AnalysisOnlyRunError",
    "active_epoch_exclusions",
    "active_labeled",
    "require_labels_when_pinned",
    "active_reasons",
    "analysis_only_run_dir",
    "carries_active",
    "empty_intervals",
    "epoch_exclusions",
    "exclusion_labels",
    "intervals_path",
    "intervals_run_settings",
    "intervals_run_staleness",
    "make_intervals",
    "read_epoch_intervals",
    "stamp_exclusions_run",
    "stored_intervals",
    "table_exclusions_run",
    "table_exclusions_run_staleness",
    "validate_intervals",
    "widened",
    "with_exclusion_labels",
    "write_intervals",
]

REACH_S: Mapping[str, float] = {
    "lost_tracking_at_first_poke": 0.0,
    "lost_tracking_moved": 0.0,
    "camera_gap": 0.0,
    "time_away": 0.0,
    "noise_n2": ARTIFACT_REACH_S,
    "before_first_poke_in": 0.0,
    "after_last_poke_out": 0.0,
}
"""Each reason, in the fixed order of the labels, and the seconds by which its
intervals are widened on each side before a window is tested. N2's blocks
reach as far as the artifact mask (the stored band and the marks ring past
noise as past an artifact), on top of the rule's own widening
(``noise_rules.NOISE_WIDENING_S``); the behavioral reasons are measured edges
of position or of the task, and are not widened (the lead's decision,
2026-12-07)."""

REASONS: tuple[str, ...] = tuple(REACH_S)
"""Every reason a stored interval may have, in the labels' fixed order."""

DEFAULT_ACTIVE_REASONS: tuple[str, ...] = (
    "lost_tracking_at_first_poke",
    "lost_tracking_moved",
    "camera_gap",
    "time_away",
    "noise_n2",
)
"""The reasons that leave the analyses unless a setting says otherwise: every
approved one. The epoch's tails (``before_first_poke_in``,
``after_last_poke_out``) are stored and labeled but not active (the lead,
2026-12-07: out this round)."""

LABEL_COLUMN = "analysis_exclusions"
"""The column of a table that carries each row's reasons."""

LABEL_SEPARATOR = "+"
"""Between two reasons of a label: ``"camera_gap+time_away"``, in
:data:`REASONS`' order; ``""`` for none."""


def active_reasons(reasons: Iterable[str] | None = None) -> tuple[str, ...]:
    """A set of active reasons in :data:`REASONS`' order; None is
    :data:`DEFAULT_ACTIVE_REASONS`, an empty one applies no rule.

    Raises
    ------
    ValueError
        If a reason is not one of :data:`REASONS`.
    """
    chosen = set(DEFAULT_ACTIVE_REASONS if reasons is None else reasons)
    unknown = sorted(chosen - set(REASONS))
    if unknown:
        raise ValueError(f"unknown analysis exclusions {unknown}; known: {REASONS}")
    return tuple(reason for reason in REASONS if reason in chosen)


def widened(intervals: pd.DataFrame) -> pd.DataFrame:
    """Intervals (``start_time``, ``end_time``, ``reason``) widened by each
    reason's reach (:data:`REACH_S`).

    Raises
    ------
    ValueError
        If a reason is not one of :data:`REASONS`.
    """
    reasons = intervals["reason"].astype(str)
    unknown = sorted(set(reasons) - set(REASONS))
    if unknown:
        raise ValueError(f"unknown analysis exclusions {unknown}")
    reach = reasons.map(REACH_S).to_numpy(dtype=np.float64)
    return pd.DataFrame(
        {
            "start_time": intervals["start_time"].to_numpy(dtype=np.float64) - reach,
            "end_time": intervals["end_time"].to_numpy(dtype=np.float64) + reach,
            "reason": reasons.to_numpy(dtype=object),
        }
    )


def exclusion_labels(
    starts: NDArray[np.float64],
    ends: NDArray[np.float64],
    exclusions: pd.DataFrame,
) -> NDArray[np.object_]:
    """Each window's label: the reasons whose widened intervals it touches.

    The one labeling rule of an event, a stop or a time bin: a window
    ``[start, end]`` carries a reason when it shares any time with one of that
    reason's intervals, both closed (touching counts), the "wholly outside"
    rule of excluded time (``intervals.overlaps_intervals``).

    Parameters
    ----------
    starts, ends : ndarray, shape (n_rows,)
        Each window (s); a time bin or a sample is a window with ``start ==
        end``.
    exclusions : pd.DataFrame
        The epoch's widened intervals (:func:`epoch_exclusions`): ``start_time``,
        ``end_time``, ``reason``.

    Returns
    -------
    ndarray of str, shape (n_rows,)
        The reasons joined by :data:`LABEL_SEPARATOR` in :data:`REASONS`'
        order; ``""`` for a window that touches none.
    """
    starts = np.asarray(starts, dtype=np.float64)
    ends = np.asarray(ends, dtype=np.float64)
    parts = [np.full(starts.shape, "", dtype=object)]
    for reason in REASONS:
        rows = exclusions.loc[
            exclusions["reason"] == reason, ["start_time", "end_time"]
        ]
        hit = (
            overlaps_intervals(starts, ends, rows)
            if len(rows) and starts.size
            else np.zeros(starts.shape, dtype=bool)
        )
        parts.append(np.where(hit, reason, ""))
    labels = np.array(
        [
            LABEL_SEPARATOR.join(reason for reason in row if reason)
            for row in zip(*parts, strict=True)
        ],
        dtype=object,
    )
    return labels.reshape(starts.shape)


def carries_active(
    labels: Iterable[str] | pd.Series, active: Sequence[str] | None = None
) -> NDArray[np.bool_]:
    """True for each label that names an active reason (:func:`active_reasons`
    of ``active``; None: the default set)."""
    chosen = set(active_reasons(active))
    out = np.array(
        [
            bool(chosen.intersection(str(label).split(LABEL_SEPARATOR)))
            for label in labels
        ],
        dtype=bool,
    )
    return out


@dataclass(frozen=True)
class ActiveExclusions:
    """One epoch's widened intervals and the reasons that are active: what a
    per-sample selection (``well_visits.in_analyzed_visit_time``) leaves out.

    Build it with :func:`active_epoch_exclusions`; :data:`NO_EXCLUSIONS` is
    the explicit "no rule applied"."""

    intervals: pd.DataFrame
    """``start_time``, ``end_time``, ``reason``, widened (:func:`epoch_exclusions`)."""
    active: tuple[str, ...]
    """The active reasons (:func:`active_reasons`)."""

    @cached_property
    def _active_intervals(self) -> pd.DataFrame:
        """``start_time``, ``end_time`` of the active reasons' intervals,
        filtered once (the reasons checked by :func:`active_reasons`)."""
        chosen = active_reasons(self.active)
        return self.intervals.loc[
            self.intervals["reason"].isin(chosen), ["start_time", "end_time"]
        ]

    def mask(self, times: NDArray[np.float64]) -> NDArray[np.bool_]:
        """True for each time inside an active reason's interval (closed)."""
        return self.window_mask(times, times)

    def window_mask(
        self, starts: NDArray[np.float64], ends: NDArray[np.float64]
    ) -> NDArray[np.bool_]:
        """True for each window ``[start, end]`` that shares any time with an
        active reason's widened interval (both closed): :func:`carries_active`
        of :func:`exclusion_labels`, without making the labels."""
        rows = self._active_intervals
        starts = np.asarray(starts, dtype=np.float64)
        ends = np.asarray(ends, dtype=np.float64)
        if not len(rows) or not starts.size:
            return np.zeros(starts.shape, dtype=bool)
        hit: NDArray[np.bool_] = overlaps_intervals(starts, ends, rows)
        return hit


NO_EXCLUSIONS = ActiveExclusions(
    intervals=pd.DataFrame(
        {
            "start_time": pd.Series(dtype=np.float64),
            "end_time": pd.Series(dtype=np.float64),
            "reason": pd.Series(dtype=object),
        }
    ),
    active=(),
)
"""No analysis exclusion: the per-sample selection leaves out nothing for the
new rules. For a caller that, on purpose, applies none (a check against the
decoder's own time, a sensitivity run with an empty active set)."""


def active_epoch_exclusions(
    epoch_id: str, active: Sequence[str] | None = None
) -> ActiveExclusions:
    """The pinned run's intervals of the epoch (:func:`epoch_exclusions`) with
    the active reasons (None: :data:`DEFAULT_ACTIVE_REASONS`)."""
    return ActiveExclusions(epoch_exclusions(epoch_id), active_reasons(active))


def require_labels_when_pinned(table: pd.DataFrame, what: str) -> None:
    """Refuse a table without :data:`LABEL_COLUMN` while a run is pinned, and
    one whose labels the rule does not write.

    With ``pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN`` None a table without the
    column passes and reads as "no row labeled", so nothing changes; with a run
    pinned the column is required, and a table built before is refused. Where
    the column is present, every label is ``""`` or reasons of :data:`REASONS`
    joined in their order.

    Raises
    ------
    ValueError
        Naming the pin, when a run is pinned and the table has no labels; or
        naming the malformed labels.
    """
    run = pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN
    if run is not None and LABEL_COLUMN not in table.columns:
        raise ValueError(
            f"{what} has no {LABEL_COLUMN!r} column, and "
            f"pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN is {run!r}: rebuild the "
            "canonical tables (one atomic set) with the run pinned"
        )
    if LABEL_COLUMN not in table.columns:
        return
    order = {reason: k for k, reason in enumerate(REASONS)}
    bad = []
    for label in pd.unique(table[LABEL_COLUMN]):
        if not isinstance(label, str):
            bad.append(label)
            continue
        ranks = [order.get(part, -1) for part in label.split(LABEL_SEPARATOR) if label]
        if -1 in ranks or ranks != sorted(set(ranks)):
            bad.append(label)
    if bad:
        raise ValueError(f"{what} has malformed {LABEL_COLUMN} labels {bad[:5]}")


def active_labeled(
    table: pd.DataFrame, active: Sequence[str] | None, what: str
) -> NDArray[np.bool_]:
    """Which rows of `table` carry an active analysis exclusion: the one
    decision of whether the labels act, for every selection path.

    While no run is pinned (``pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN`` None)
    no label acts, whatever a table carries (a table labeled under a run that
    is no longer pinned reads as stale instead,
    :func:`table_exclusions_run_staleness`); with a run pinned the table must
    carry its labels (:func:`require_labels_when_pinned`), and a row is True
    when its label names an active reason (:func:`carries_active`).

    Parameters
    ----------
    table : pd.DataFrame
    active : sequence of str or None
        The active reasons (:func:`active_reasons`; None: the default set).
    what : str
        The table, for a refusal.

    Returns
    -------
    ndarray of bool, shape (len(table),)

    Raises
    ------
    ValueError
        If a reason is unknown, or a run is pinned and the table has no labels
        or malformed ones.
    """
    chosen = active_reasons(active)
    if pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN is None:
        return np.zeros(len(table), dtype=bool)
    require_labels_when_pinned(table, what)
    return carries_active(table[LABEL_COLUMN], chosen)


TABLE_RUN_ATTR = "analysis_exclusions_run"
"""The ``attrs`` key of a canonical table's stamp: the analysis-only intervals
run whose intervals labeled it (:func:`stamp_exclusions_run`, kept in the
parquet file by ``tables.io``); absent for a table built with no run pinned."""


def stamp_exclusions_run(frame: pd.DataFrame, run: str | None) -> pd.DataFrame:
    """Stamp a canonical table (in place, and return it) with the analysis-only
    intervals run its labels came from; None: built with no run pinned.

    Raises
    ------
    ValueError
        If `run` is None and the table carries labels (they came from some
        run, which the stamp must name).
    """
    if run is None:
        if LABEL_COLUMN in frame.columns:
            raise ValueError(
                f"the table carries {LABEL_COLUMN!r} labels; name the analysis-only "
                "intervals run that made them"
            )
        frame.attrs.pop(TABLE_RUN_ATTR, None)
    else:
        frame.attrs[TABLE_RUN_ATTR] = str(run)
    return frame


def table_exclusions_run(attrs: Mapping[str, Any]) -> str | None:
    """The analysis-only intervals run a table's stamp names, or None."""
    run = attrs.get(TABLE_RUN_ATTR)
    return None if run is None else str(run)


def _run_phrase(run: str | None) -> str:
    return (
        "no analysis-only intervals run"
        if run is None
        else f"the analysis-only intervals run {run}"
    )


def table_exclusions_run_staleness(
    attrs: Mapping[str, Any], has_labels: bool, what: str
) -> str | None:
    """Why a canonical table was not labeled by the pinned analysis-only
    intervals run, or None.

    Its stamp (:data:`TABLE_RUN_ATTR`) must name the pin
    (``pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN``, read now); no stamp is no run,
    which only a table without labels can be: one with labels and no stamp was
    labeled by a run it does not record.

    Parameters
    ----------
    attrs : Mapping
        The table's ``attrs`` (``tables.io.read_attrs``).
    has_labels : bool
        Whether the table carries :data:`LABEL_COLUMN`.
    what : str
        The table, for the note.
    """
    pinned = pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN
    built = table_exclusions_run(attrs)
    if built is None and has_labels:
        return (
            f"{what} carries {LABEL_COLUMN} labels but records no analysis-only "
            f"intervals run that made them; the pin is {_run_phrase(pinned)}; "
            "rebuild the tables before citing"
        )
    if built == pinned:
        return None
    return (
        f"{what} was labeled with {_run_phrase(built)}; the pin is "
        f"{_run_phrase(pinned)} (pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN); rebuild "
        "the tables before citing"
    )


def analysis_only_run_dir() -> Path | None:
    """The pinned run's folder, or None while
    ``pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN`` is unset; read when called."""
    run = pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN
    return None if run is None else analysis_only_intervals_root() / run


def epoch_exclusions(epoch_id: str) -> pd.DataFrame:
    """The epoch's intervals from the pinned run, widened by their reasons'
    reach (:func:`widened`).

    Returns
    -------
    pd.DataFrame
        ``start_time``, ``end_time`` (s, closed) and ``reason``, in time order;
        no rows while no run is pinned.

    Raises
    ------
    AnalysisOnlyRunError
        If a run is pinned but cannot serve the epoch.

    Notes
    -----
    Each epoch's table is read once and kept (a copy is returned) while the
    run's manifest and the epoch's file are unchanged (their modification time,
    size and inode): another pin, another data root or a rewritten file is read
    afresh.
    """
    run_dir = analysis_only_run_dir()
    if run_dir is None:
        return widened(stored_intervals(None, epoch_id))
    try:
        stamps = (
            _file_stamp(run_dir / "manifest.json"),
            _file_stamp(intervals_path(run_dir, epoch_id)),
        )
    except OSError:  # the read names what is missing
        return widened(stored_intervals(run_dir, epoch_id))
    return _read_epoch_exclusions(str(run_dir), epoch_id, stamps).copy()


def _file_stamp(path: Path) -> tuple[int, int, int]:
    """A file's modification time (ns), size and inode: what changes when it is
    written again."""
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size, stat.st_ino


@lru_cache(maxsize=1024)
def _read_epoch_exclusions(
    run_dir: str, epoch_id: str, stamps: tuple[tuple[int, int, int], ...]
) -> pd.DataFrame:
    """:func:`epoch_exclusions` of one run folder and epoch, kept by
    :func:`functools.lru_cache` for the files' `stamps` (not read here: they
    make a rewritten file a new key)."""
    return widened(stored_intervals(Path(run_dir), epoch_id))


def with_exclusion_labels(
    table: pd.DataFrame,
    start_column: str,
    end_column: str,
    exclusions_of: Mapping[str, pd.DataFrame],
    epoch_ids: Sequence[str] | pd.Series,
) -> pd.DataFrame:
    """A copy of `table` with :data:`LABEL_COLUMN`: each row's label for the
    window ``[start_column, end_column]`` of its epoch. No row is dropped.

    Parameters
    ----------
    table : pd.DataFrame
    start_column, end_column : str
        The window's columns (s); the same column twice labels an instant.
    exclusions_of : mapping
        Epoch id -> :func:`epoch_exclusions` of it.
    epoch_ids : sequence of str, length len(table)
        Each row's epoch id.
    """
    out = table.copy()
    labels = np.full(len(table), "", dtype=object)
    ids = np.asarray(epoch_ids, dtype=object)
    for epoch_id in pd.unique(ids):
        rows = ids == epoch_id
        labels[rows] = exclusion_labels(
            table.loc[rows, start_column].to_numpy(dtype=np.float64),
            table.loc[rows, end_column].to_numpy(dtype=np.float64),
            exclusions_of[epoch_id],
        )
    out[LABEL_COLUMN] = pd.Series(labels, index=table.index, dtype=object)
    return out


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
- ``reason``: one of ``:data:`REASONS```.
- The evidence (NaN, -1 or ``""`` where a reason has none):

  - time away (``time_away``, ``visit_rules.excursion_intervals``): ``visit``
    (its row among the epoch's visits), ``max_distance_cm``,
    ``far_duration_s``;
  - lost tracking and camera gaps (``visit_rules.tracking_intervals``):
    ``duration_s`` (as measured, before clipping), ``displacement_cm``,
    ``first_poke_in_s`` and ``head_distance_cm`` (the poke and the head's
    distance from its well there);
  - the tails (``visit_rules.outside_task_intervals``): none;
  - the noise rule N2 (``noise_n2``, ``noise_rules.same_size_mark_blocks``):
    ``block_start``, ``block_end`` (the block before the rule's own widening),
    ``n_windows``, ``statistic_max``, ``references`` and ``tetrodes``
    (comma-joined ids).
"""


TRACKING_MARGIN_S = 1.0
"""Seconds of raw LED frames read beyond the analyzed span on each side, so a
lost stretch crossing the span's edge is measured whole (the tracking-rule
vetting's window, 2026-12-07); its interval is then clipped to the span."""

_VISIT_RULE_CONSTANTS = (
    "EXCURSION_DISTANCE_CM",
    "EXCURSION_MIN_DURATION_S",
    "EXCURSION_RETURN_RADIUS_CM",
    "LOST_AT_POKE_MIN_HEAD_DISTANCE_CM",
    "LOST_STRETCH_MIN_DURATION_S",
    "LOST_STRETCH_MIN_DISPLACEMENT_CM",
    "CAMERA_GAP_MIN_S",
    "DLC_LIKELIHOOD_THRESHOLD",
)


def intervals_run_settings() -> dict[str, Any]:
    """What every epoch of a run of analysis-only intervals shares: the visit
    end and every rule constant, as JSON types.

    Read when called, so a run records the values it ran with
    (``detection.artifacts.analysis_only_run`` writes it in the run's header),
    and :func:`intervals_run_staleness` compares a run's record with the
    code's values now.
    """
    settings: dict[str, Any] = json_ready(
        {
            "visit_rules": {
                name.lower(): getattr(visit_rules, name)
                for name in _VISIT_RULE_CONSTANTS
            },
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


_MISSING = object()


def _leaves(value: Any, prefix: str = "") -> dict[str, Any]:
    """A nested mapping's leaves by their dotted key."""
    if not isinstance(value, Mapping):
        return {prefix: value}
    out: dict[str, Any] = {}
    for key, item in value.items():
        out.update(_leaves(item, f"{prefix}.{key}" if prefix else str(key)))
    return out


def intervals_run_staleness() -> str | None:
    """Why the pinned run of analysis-only intervals is stale, or None.

    The run records its settings (:func:`intervals_run_settings`, in its
    manifest's ``settings``): the visit end and every rule constant. A run
    whose record differs from the code's values now, or that records none, was
    made by other rules; every output made from its intervals (the tables'
    labels, the per-sample selections) is stale with it. None while no run is
    pinned. A stale run is reported, not refused, as a finished series run
    whose visit rules are not the code's (the readers mark its values pending).
    """
    run_dir = analysis_only_run_dir()
    if run_dir is None:
        return None
    what = f"the analysis-only intervals run {run_dir.name}"
    try:
        manifest = runs_io.read_manifest(run_dir, names_folder=True)
    except ValueError as error:
        return f"{what} cannot be read ({error})"
    recorded = manifest.get("settings")
    if not isinstance(recorded, Mapping):
        return f"{what} records no settings; rerun it and rebuild the tables"
    current = _leaves(json.loads(json.dumps(intervals_run_settings())))
    stored = _leaves(recorded)
    differ = [
        f"{key}: {stored.get(key, 'not recorded')!r}, now {current.get(key, 'none')!r}"
        for key in sorted(set(current) | set(stored))
        if stored.get(key, _MISSING) != current.get(key, _MISSING)
    ]
    if not differ:
        return None
    return (
        f"{what} was made with other settings than the code's ("
        + "; ".join(differ)
        + "); rerun it and rebuild the tables before citing"
    )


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
        ``:data:`REASONS```, a bound is not finite, or an
        interval ends before it starts.
    """
    missing = [name for name in INTERVAL_COLUMNS if name not in table.columns]
    if missing:
        raise AnalysisOnlyRunError(f"{what} lacks the columns {missing}")
    out = table.loc[:, list(INTERVAL_COLUMNS)].astype(dict(INTERVAL_COLUMNS))
    unknown = sorted(set(out["reason"]) - set(REASONS))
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


def stored_intervals(run_dir: Path | None, epoch_id: str) -> pd.DataFrame:
    """The epoch's stored intervals, as the rules gave them (not widened).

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
