"""Two analysis-only noise rules: a noisy reference electrode (REF) and
same-size marks on many tetrodes (N2).

Both catch noise the artifact detector (``detect.py``) does not see: extra
marks just above the detection threshold with nothing in the LFP, as in the
first 60 s of senor 2020-11-02 epoch 10_r5 (decision records D45, D47, D48).

- **REF** (:func:`reference_noise_blocks`): a tetrode's marks are detected on
  its signal less a reference electrode, so a noisy reference puts marks on
  every tetrode referenced to it. The rule reads the reference's own
  spike-band level in 1-s windows over its median of the day.
- **N2** (:func:`same_size_mark_blocks`): per tetrode and window, the count of
  marks that are the same size on every channel
  (``features.same_size_marks``), less the tetrode's median over the epoch,
  high on enough tetrodes at once.

Both build blocks of 1-s windows the same way (:func:`window_blocks`): a core
of at least :data:`NOISE_CORE_RUN` windows at or above the rule's core level,
extended while the statistic stays at or above its extension level, blocks at
most :data:`NOISE_GAP` windows apart merged; the mask is the block widened by
:data:`NOISE_WIDENING_S` on each side.

**Analysis-only.** The lead decided on 2026-12-06 that these intervals leave the
analyses (time and events) on the coming rebuild, but do not enter the artifact
mask that the decoders, the SWR detectors and the multiunit detector read, and
that no epoch is decoded again. So no function here is called by
``detect.detect_artifacts``, and none of these constants is in
``detect.CONSTANT_NAMES``, which the stored artifact run records.

**Where the numbers come from.** The rules and their values were set by the
noise-rule study of 2026-12-01 (scratch ``noise_rules_cohort/``: ``ref_rule.py``,
``n2_rule.py``, ``common.blocks``), a dated diagnostic over the register epochs
then read; no summary in ``paper/reported/`` holds them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from continuum_swr_replay.intervals import contiguous_true_runs

__all__ = [
    "N2_CORE",
    "N2_EXT",
    "N2_FRAC",
    "N2_MIN_TETRODES",
    "N2_SAME_SIZE_RATIO",
    "NOISE_BLOCK_COLUMNS",
    "NOISE_CONSTANT_NAMES",
    "NOISE_CORE_RUN",
    "NOISE_GAP",
    "NOISE_WIDENING_S",
    "NOISE_WINDOW_S",
    "REF_BAND_HZ",
    "REF_CORE",
    "REF_EXT",
    "REF_FILTER_ORDER",
    "REF_MIN_FILL",
    "n2_tetrodes_needed",
    "noise_rule_constants",
    "reference_day_median",
    "reference_noise_blocks",
    "same_size_mark_blocks",
    "window_blocks",
]

# --- shared by both rules -------------------------------------------------------
NOISE_WINDOW_S = 1.0
"""Window length (s), a definition: the study's grid of 1-s windows, starting at
the epoch's analyzed span (the artifact run's ``span_s`` start) and covering the
whole raw epoch."""
NOISE_CORE_RUN = 5
"""A core is at least 5 windows in a row (D47: "for at least 5 s"). Bursts of 2
to 4 s are not caught; the study counted them for the lead."""
NOISE_GAP = 2
"""Blocks at most 2 windows apart merge, the gap windows included: the same
fill as rule S (``detect.S_GAP``), set by the study."""
NOISE_WIDENING_S = 1.0
"""Each block is widened by 1 s on each side into the mask (the study's
``common.PAD``): the window grid places an edge to within 1 s."""

# --- REF: the reference electrode's own level ----------------------------------
REF_BAND_HZ = (600.0, 6000.0)
"""The spike band (Hz) of the marks' own detection: the spike pipeline's
filter, which the study used."""
REF_FILTER_ORDER = 5
"""Butterworth order of the spike-band filter, zero-phase (the study's)."""
REF_MIN_FILL = 0.9
"""A window holding fewer than 0.9 s of samples (a recording gap) has no level
(the study's)."""
REF_CORE = 2.0
"""Core level: the reference's window level at least 2 times its median of the
day. The study's proposal from the distribution over 1.17 million windows of
every register epoch (diagnostic of 2026-12-01: 99.9th percentile 1.82); the
known case, electrode 17 of senor 2020-11-02 10_r5, reaches 4.7. Accepted by
the lead on 2026-12-01 (D48)."""
REF_EXT = 1.5
"""Extension level: a block runs while the level is at least 1.5 times the day
median (the study's, D48)."""

# --- N2: same-size marks on several tetrodes -----------------------------------
N2_SAME_SIZE_RATIO = 0.6
"""A mark is the same size when its smallest channel magnitude is at least 0.6
of its largest, every channel negative (the study's corrected definition,
``N2_new``; the first one ignored the signs)."""
N2_CORE = 15.0
"""Core level: same-size marks per second above the tetrode's epoch median, on
the k-th most affected tetrode. The lead's choice of 15 (2026-12-01, D47)."""
N2_EXT = N2_CORE / 2
"""Extension level, 7.5: half the core level (the study's ``common.blocks``
default). A block's tetrodes are those whose mean excess over it is above this
level."""
N2_FRAC = 0.15
"""Fraction of an epoch's tetrodes that must carry the excess: the step rule's
(``detect.T_CA1_FRAC``), as D47 asks ("the step rule's number")."""
N2_MIN_TETRODES = 3
"""At least 3 tetrodes, however few the epoch has: the step rule's
(``detect.T_CA1_MIN``)."""

NOISE_CONSTANT_NAMES = (
    "NOISE_WINDOW_S",
    "NOISE_CORE_RUN",
    "NOISE_GAP",
    "NOISE_WIDENING_S",
    "REF_BAND_HZ",
    "REF_FILTER_ORDER",
    "REF_MIN_FILL",
    "REF_CORE",
    "REF_EXT",
    "N2_SAME_SIZE_RATIO",
    "N2_CORE",
    "N2_EXT",
    "N2_FRAC",
    "N2_MIN_TETRODES",
)
"""Every constant the two rules read, in the order above; a run of them records
these values (:func:`noise_rule_constants`)."""


def noise_rule_constants() -> dict[str, float | int | tuple[float, float]]:
    """Every noise-rule constant's current value, by its lower-case name."""
    values = globals()
    return {name.lower(): values[name] for name in NOISE_CONSTANT_NAMES}


NOISE_BLOCK_COLUMNS = [
    "rule",
    "block_start",
    "block_end",
    "start_time",
    "end_time",
    "n_windows",
    "statistic_max",
    "references",
    "tetrodes",
]
"""A noise-rule block table, one row per block, in time order:

- ``rule``: ``"REF"`` or ``"N2"``;
- ``block_start``, ``block_end`` (s): the block's first window's start and its
  last window's end;
- ``start_time``, ``end_time`` (s): the mask, the block widened by
  :data:`NOISE_WIDENING_S` on each side;
- ``n_windows``: the block's windows, gap windows included;
- ``statistic_max``: the largest statistic over the block (REF: level over the
  day median; N2: same-size marks per second above the epoch median on the
  k-th tetrode);
- ``references``: the reference electrode ids (REF: the one that fired; N2: the
  references of the block's tetrodes), comma-joined;
- ``tetrodes``: the tetrodes masked (REF: every tetrode on that reference) or
  that carry the excess (N2: mean excess over the block above
  :data:`N2_EXT`), comma-joined.
"""

_BLOCK_DTYPES = {
    "rule": object,
    "block_start": np.float64,
    "block_end": np.float64,
    "start_time": np.float64,
    "end_time": np.float64,
    "n_windows": np.int64,
    "statistic_max": np.float64,
    "references": object,
    "tetrodes": object,
}


def _block_table(rows: list[dict]) -> pd.DataFrame:
    table = pd.DataFrame(rows, columns=NOISE_BLOCK_COLUMNS).astype(_BLOCK_DTYPES)
    return table.sort_values("block_start", kind="stable").reset_index(drop=True)


def _joined(values: Sequence[int] | NDArray[np.integer]) -> str:
    return ",".join(str(int(value)) for value in values)


def window_blocks(
    statistic: NDArray[np.floating],
    *,
    core: float,
    extension: float,
    core_run: int = NOISE_CORE_RUN,
    gap: int = NOISE_GAP,
) -> NDArray[np.int64]:
    """Blocks of windows: a core run, extended, near blocks merged.

    1. A core is a run of at least `core_run` windows with
       ``statistic >= core``.
    2. A block is the run of windows with ``statistic >= extension`` that holds
       a core.
    3. Blocks at most `gap` windows apart merge, the gap windows included.

    Parameters
    ----------
    statistic : ndarray, shape (n_windows,)
        NaN never fires.
    core, extension : float
        The core and extension levels (``extension <= core``).
    core_run : int
        Windows a core needs.
    gap : int
        Blocks with at most this many windows between them merge.

    Returns
    -------
    ndarray of int, shape (n_blocks, 2)
        Half-open ``[first, stop)`` window indices, in order.
    """
    values = np.asarray(statistic, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        above_core = values >= core
        above_extension = values >= extension
    runs = contiguous_true_runs(above_core)
    cores = runs[(runs[:, 1] - runs[:, 0]) >= core_run]
    if cores.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    in_core = np.zeros(values.size + 1, dtype=np.int64)
    np.add.at(in_core, cores[:, 0], 1)
    np.add.at(in_core, cores[:, 1], -1)
    cores_before = np.r_[0, np.cumsum(np.cumsum(in_core)[:-1] > 0)]
    extended = contiguous_true_runs(above_extension)
    holds_core = (cores_before[extended[:, 1]] - cores_before[extended[:, 0]]) > 0
    blocks = extended[holds_core]
    starts = np.flatnonzero(np.r_[True, (blocks[1:, 0] - blocks[:-1, 1]) > gap])
    merged = np.column_stack(
        [blocks[starts, 0], np.maximum.reduceat(blocks[:, 1], starts)]
    )
    return merged.astype(np.int64)


def reference_day_median(levels: Sequence[NDArray[np.floating]]) -> float:
    """A reference electrode's median spike-band level over its day.

    Parameters
    ----------
    levels : sequence of ndarray, shape (n_windows_e,)
        The reference's window levels (µV) in each epoch of the day that is
        read: every epoch of the epoch register in that NWB file, analyzed or
        excluded, over its whole raw epoch (the study's day). NaN windows are
        left out.

    Returns
    -------
    float
        µV; NaN when no window has a level.
    """
    values = np.concatenate([np.asarray(x, dtype=np.float64) for x in levels])
    finite = values[np.isfinite(values)]
    return float(np.median(finite)) if finite.size else float("nan")


def reference_noise_blocks(
    window_start: NDArray[np.float64],
    level: NDArray[np.floating],
    day_median: NDArray[np.floating],
    reference_ids: Sequence[int] | NDArray[np.integer],
    tetrodes_by_reference: Mapping[int, Sequence[int]],
) -> pd.DataFrame:
    """Rule REF: blocks where a reference electrode's spike band is far above
    its usual level, masked for every tetrode referenced to it.

    The statistic is each window's level over the reference's day median;
    blocks by :func:`window_blocks` at :data:`REF_CORE` and :data:`REF_EXT`.

    Parameters
    ----------
    window_start : ndarray, shape (n_windows,)
        Each 1-s window's start (s), consecutive.
    level : ndarray, shape (n_references, n_windows)
        Each reference's spike-band robust SD per window (µV), from
        ``features.spike_band_window_level``; NaN never fires.
    day_median : ndarray, shape (n_references,)
        Each reference's :func:`reference_day_median` (µV).
    reference_ids : sequence of int, length n_references
        The electrode ids, in the rows' order.
    tetrodes_by_reference : mapping of int to sequence of int
        The tetrodes (sort-group ids) referenced to each electrode.

    Returns
    -------
    pd.DataFrame
        :data:`NOISE_BLOCK_COLUMNS`, rule ``"REF"``, in time order; no rows
        when no reference fires.

    Raises
    ------
    ValueError
        If the shapes disagree.
    """
    start = np.asarray(window_start, dtype=np.float64)
    levels = np.atleast_2d(np.asarray(level, dtype=np.float64))
    medians = np.asarray(day_median, dtype=np.float64)
    ids = [int(x) for x in reference_ids]
    if levels.shape != (len(ids), start.size) or medians.shape != (len(ids),):
        raise ValueError(
            f"level has shape {levels.shape} and day_median {medians.shape}; they "
            f"need ({len(ids)}, {start.size}) and ({len(ids)},)"
        )
    rows = []
    for reference, row, median in zip(ids, levels, medians, strict=True):
        ratio = row / median
        for first, stop in window_blocks(ratio, core=REF_CORE, extension=REF_EXT):
            block_start = start[first]
            block_end = start[stop - 1] + NOISE_WINDOW_S
            rows.append(
                {
                    "rule": "REF",
                    "block_start": block_start,
                    "block_end": block_end,
                    "start_time": block_start - NOISE_WIDENING_S,
                    "end_time": block_end + NOISE_WIDENING_S,
                    "n_windows": stop - first,
                    "statistic_max": np.nanmax(ratio[first:stop]),
                    "references": str(reference),
                    "tetrodes": _joined(tetrodes_by_reference[reference]),
                }
            )
    return _block_table(rows)


def n2_tetrodes_needed(n_tetrodes: int) -> int:
    """Tetrodes N2 needs: ``max(N2_MIN_TETRODES, ceil(N2_FRAC * n))``."""
    return max(N2_MIN_TETRODES, int(np.ceil(N2_FRAC * n_tetrodes - 1e-9)))


def same_size_mark_blocks(
    window_start: NDArray[np.float64],
    same_size_counts: NDArray[np.integer],
    tetrode_ids: Sequence[int] | NDArray[np.integer],
    tetrode_references: Sequence[int] | NDArray[np.integer],
) -> pd.DataFrame:
    """Rule N2: blocks where many tetrodes carry same-size marks at once.

    Per tetrode, the window's count of same-size marks less the tetrode's
    median count over the epoch's windows (the excess); the statistic is the
    k-th largest excess over tetrodes, ``k = n2_tetrodes_needed(n)``; blocks by
    :func:`window_blocks` at :data:`N2_CORE` and :data:`N2_EXT`.

    Parameters
    ----------
    window_start : ndarray, shape (n_windows,)
        Each 1-s window's start (s), consecutive, over the whole epoch read.
    same_size_counts : ndarray of int, shape (n_tetrodes, n_windows)
        Same-size marks per tetrode and window (``features.same_size_marks``
        counted by ``features.window_counts``); every HPC tetrode of the
        epoch, also one with no mark.
    tetrode_ids : sequence of int, length n_tetrodes
        The tetrodes' sort-group ids, in the rows' order.
    tetrode_references : sequence of int, length n_tetrodes
        Each tetrode's reference electrode id.

    Returns
    -------
    pd.DataFrame
        :data:`NOISE_BLOCK_COLUMNS`, rule ``"N2"``, in time order; no rows when
        none fires.

    Raises
    ------
    ValueError
        If the shapes disagree.
    """
    start = np.asarray(window_start, dtype=np.float64)
    counts = np.asarray(same_size_counts, dtype=np.float64)
    ids = np.asarray(tetrode_ids, dtype=np.int64)
    references = np.asarray(tetrode_references, dtype=np.int64)
    if counts.ndim != 2 or counts.shape != (ids.size, start.size):
        raise ValueError(
            f"same_size_counts has shape {counts.shape}; it needs "
            f"({ids.size}, {start.size}), one row per tetrode"
        )
    if references.shape != ids.shape:
        raise ValueError("tetrode_references needs one entry per tetrode")
    k = n2_tetrodes_needed(ids.size)
    if ids.size < k or start.size == 0:
        return _block_table([])
    excess = counts - np.median(counts, axis=1, keepdims=True)
    statistic = -np.sort(-excess, axis=0)[k - 1]
    rows = []
    for first, stop in window_blocks(statistic, core=N2_CORE, extension=N2_EXT):
        carrying = excess[:, first:stop].mean(axis=1) > N2_EXT
        block_start = start[first]
        block_end = start[stop - 1] + NOISE_WINDOW_S
        rows.append(
            {
                "rule": "N2",
                "block_start": block_start,
                "block_end": block_end,
                "start_time": block_start - NOISE_WIDENING_S,
                "end_time": block_end + NOISE_WIDENING_S,
                "n_windows": stop - first,
                "statistic_max": statistic[first:stop].max(),
                "references": _joined(np.unique(references[carrying])),
                "tetrodes": _joined(ids[carrying]),
            }
        )
    return _block_table(rows)
