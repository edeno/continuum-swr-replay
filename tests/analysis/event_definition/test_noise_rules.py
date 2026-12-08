"""The analysis-only noise rule N2 and its features, on small made-up arrays
checked by hand.

N2: same-size marks per tetrode and window less the
tetrode's epoch median; the k-th largest excess, k = max(3, ceil(0.15 n)), core
>= 15 for >= 5 windows, extended while >= 7.5. Offline and deterministic.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from continuum_swr_replay.analysis.detection.artifacts import detect
from continuum_swr_replay.analysis.detection.artifacts.features import (
    same_size_marks,
    window_counts,
)
from continuum_swr_replay.analysis.event_definition import noise_rules
from continuum_swr_replay.analysis.event_definition.noise_rules import (
    n2_tetrodes_needed,
    same_size_mark_blocks,
)
from continuum_swr_replay.intervals import window_blocks

N_WINDOWS = 40
T0 = 1000.0
STARTS = T0 + np.arange(N_WINDOWS, dtype=np.float64)


class TestTheConstants:
    def test_the_values_are_the_studys_and_the_leads(self):
        assert noise_rules.N2_CORE == 15.0
        assert noise_rules.N2_EXT == 7.5
        assert noise_rules.N2_SAME_SIZE_RATIO == 0.6
        assert noise_rules.N2_FRAC == 0.15
        assert noise_rules.N2_MIN_TETRODES == 3
        assert noise_rules.NOISE_CORE_RUN == 5
        assert noise_rules.NOISE_GAP == 2
        assert noise_rules.NOISE_WIDENING_S == 1.0
        assert noise_rules.NOISE_WINDOW_S == 1.0

    def test_every_constant_is_recorded(self):
        recorded = noise_rules.noise_rule_constants()
        assert recorded["n2_core"] == 15.0
        assert len(recorded) == len(noise_rules.NOISE_CONSTANT_NAMES)

    def test_the_artifact_run_neither_calls_nor_records_them(self):
        """The stored artifact run is the unchanged ``detect`` path."""
        assert "noise_rules" not in inspect.getsource(detect)
        names = {name.lower() for name in noise_rules.NOISE_CONSTANT_NAMES}
        assert names.isdisjoint(detect.detector_constants())

    @pytest.mark.parametrize("n", range(1, 101))
    def test_the_tetrodes_needed_are_the_studys(self, n):
        assert n2_tetrodes_needed(n) == max(3, int(np.ceil(0.15 * n)))


def _study_blocks(stat, core, extension, core_run=5, gap=2):
    """The noise-rule study's block builder (``common.blocks``, 2026-12-01), as
    a loop: the reference the vectorized one must match."""
    stat = np.nan_to_num(np.asarray(stat, dtype=float), nan=-np.inf)

    def runs(mask):
        d = np.diff(np.r_[0, mask.astype(int), 0])
        return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True))

    in_core = np.zeros(stat.size, bool)
    for a, b in runs(stat >= core):
        if b - a >= core_run:
            in_core[a:b] = True
    if not in_core.any():
        return []
    out = [(a, b) for a, b in runs(stat >= extension) if in_core[a:b].any()]
    merged = [list(out[0])]
    for a, b in out[1:]:
        if a - merged[-1][1] <= gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [list(x) for x in merged]


class TestWindowBlocks:
    @pytest.mark.parametrize("seed", range(40))
    def test_it_is_the_studys_block_builder(self, seed):
        rng = np.random.default_rng(seed)
        stat = rng.gamma(4.0, 0.6, 400)  # 4 to 13 blocks per draw
        stat[rng.random(400) < 0.03] = np.nan
        assert window_blocks(
            stat, core=2.0, extension=1.5, core_run=5, gap=2
        ).tolist() == _study_blocks(stat, 2.0, 1.5)

    def test_nan_never_fires(self):
        stat = np.r_[np.full(5, np.nan), np.full(5, 3.0)]
        assert window_blocks(
            stat, core=2.0, extension=1.5, core_run=5, gap=2
        ).tolist() == [[5, 10]]
        assert (
            window_blocks(
                np.full(8, np.nan), core=2.0, extension=1.5, core_run=5, gap=2
            ).size
            == 0
        )


N_TETRODES = 22  # k = 4
BASE = 2  # same-size marks per second on a quiet tetrode


def _n2(excess: int, tetrodes: list[int], first: int = 10, n: int = 6, counts=None):
    """N2 blocks with `excess` extra same-size marks per second on `tetrodes`
    for `n` windows from `first`."""
    if counts is None:
        counts = np.full((N_TETRODES, N_WINDOWS), BASE, dtype=np.int64)
    counts = counts.copy()
    counts[np.ix_(tetrodes, range(first, first + n))] += excess
    ids = np.arange(N_TETRODES) + 100
    references = np.where(np.arange(N_TETRODES) < 11, 17, 64)
    return same_size_mark_blocks(STARTS, counts, ids, references)


class TestSameSizeRule:
    def test_k_is_four_of_twenty_two(self):
        assert n2_tetrodes_needed(N_TETRODES) == 4

    def test_a_block_fires_with_its_bounds_and_evidence(self):
        blocks = _n2(20, [0, 1, 2, 12, 13])
        assert len(blocks) == 1
        row = blocks.iloc[0]
        assert row["rule"] == "N2"
        assert (row["block_start"], row["block_end"]) == (T0 + 10, T0 + 16)
        assert (row["start_time"], row["end_time"]) == (T0 + 9, T0 + 17)
        assert row["statistic_max"] == 20.0
        assert row["tetrodes"] == "100,101,102,112,113"
        assert row["references"] == "17,64"

    def test_fewer_than_k_tetrodes_do_not_fire(self):
        assert _n2(500, [0, 1, 2]).empty

    def test_an_excess_just_under_fifteen_does_not_fire(self):
        assert _n2(14, [0, 1, 2, 3]).empty
        assert len(_n2(15, [0, 1, 2, 3])) == 1

    def test_the_excess_is_over_each_tetrodes_epoch_median(self):
        """A tetrode with many same-size marks all epoch does not count."""
        counts = np.full((N_TETRODES, N_WINDOWS), BASE, dtype=np.int64)
        counts[:6] = 40  # all day, as j16's tetrode 20
        assert _n2(0, [], counts=counts).empty
        assert _n2(14, [0, 1, 2, 3], counts=counts).empty

    def test_a_run_of_four_windows_is_too_short(self):
        assert _n2(30, [0, 1, 2, 3], n=4).empty

    def test_blocks_two_windows_apart_merge_and_three_do_not(self):
        tetrodes = [0, 1, 2, 3]
        counts = np.full((N_TETRODES, N_WINDOWS), BASE, dtype=np.int64)
        counts[np.ix_(tetrodes, range(5, 10))] += 20
        merged = _n2(20, tetrodes, first=12, n=5, counts=counts)
        assert merged[["block_start", "block_end"]].to_numpy().tolist() == [
            [T0 + 5, T0 + 17]
        ]
        apart = _n2(20, tetrodes, first=13, n=5, counts=counts)
        assert len(apart) == 2

    def test_real_spike_like_marks_at_a_high_rate_do_not_fire(self):
        """Marks of different sizes on the four channels (a neuron near one
        channel), 200 per second on every tetrode, count nothing."""
        rng = np.random.default_rng(20261206)
        edges = T0 + np.arange(N_WINDOWS + 1, dtype=np.float64)
        counts = []
        for _ in range(N_TETRODES):
            times = rng.uniform(T0, T0 + N_WINDOWS, 200 * N_WINDOWS)
            sizes = -np.sort(rng.uniform(60, 300, (times.size, 4)), axis=1)
            sizes[:, 0] *= 0.4  # the largest channel well above the smallest
            same = same_size_marks(sizes, min_ratio=noise_rules.N2_SAME_SIZE_RATIO)
            counts.append(window_counts(times[same], edges))
        assert np.max(counts) == 0
        assert _n2(0, [], counts=np.array(counts)).empty

    def test_shapes_are_checked(self):
        with pytest.raises(ValueError, match="one row per tetrode"):
            same_size_mark_blocks(STARTS, np.zeros((3, 5)), [1, 2, 3], [17, 17, 17])


class TestFeatures:
    def test_same_size_marks_need_every_channel_negative_and_alike(self):
        marks = np.array(
            [
                [-100.0, -90.0, -70.0, -60.0],  # 0.60: same size
                [-100.0, -90.0, -70.0, -59.0],  # 0.59: not
                [-100.0, 90.0, -70.0, -80.0],  # mixed signs: not (the corrected rule)
                [100.0, 90.0, 80.0, 70.0],  # all positive: not
                [-80.0, -75.0, -70.0, -79.0],  # 0.875: same size
            ]
        )
        assert same_size_marks(marks, min_ratio=0.6).tolist() == [
            True,
            False,
            False,
            False,
            True,
        ]

    def test_three_channel_tetrodes_compare_their_three(self):
        marks = np.array([[-100.0, -70.0, -61.0], [-100.0, -70.0, -50.0]])
        assert same_size_marks(marks, min_ratio=0.6).tolist() == [True, False]

    def test_no_marks(self):
        assert same_size_marks(np.zeros((0, 4)), min_ratio=0.6).size == 0

    def test_window_counts_are_half_open(self):
        edges = np.array([0.0, 1.0, 2.0])
        times = np.array([1.5, 0.0, 0.999, 1.0, 2.0, -0.1])
        assert window_counts(times, edges).tolist() == [2, 2]
