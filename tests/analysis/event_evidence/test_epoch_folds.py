"""Tests for the cross-validation folds of an epoch's decode."""

import numpy as np
import pandas as pd
import pytest
import sklearn

from continuum_swr_replay.analysis.event_evidence import epoch_folds
from continuum_swr_replay.analysis.regression import folds as fo
from tests.support._time_blocks import TIME_BLOCK_MARGIN_BINS, time_blocks


def test_fold_blocks_are_the_given_folds_checked():
    time = np.arange(10) * 0.5
    folds = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
    np.testing.assert_array_equal(epoch_folds.fold_blocks(time, 2, folds), folds)
    for bad in (folds[:-1], np.zeros(10, dtype=int), folds + 1):
        with pytest.raises(ValueError, match="folds must give each of the"):
            epoch_folds.fold_blocks(time, 2, bad)


def test_fold_training_masks_leave_out_the_block_and_its_margin():
    blocks = np.repeat([0, 1, 2], 10)
    is_training = np.ones(30, dtype=bool)
    is_training[25] = False
    masks = epoch_folds.fold_training_masks(is_training, blocks, 3, margin_bins=2)
    expected = np.ones(30, dtype=bool)
    expected[8:22] = False  # block 1 is bins 10-19, two bins either side
    expected[25] = False
    np.testing.assert_array_equal(masks[1], expected)
    # block 0's mask keeps block 1 and 2 beyond the margin
    assert not masks[0][:12].any() and masks[0][12:25].all()


def _convolved_masks(is_training, blocks, n_folds, margin_bins):
    """The masks as ``fold_training_masks`` computed them before it took
    interleaved folds: a convolution of each block's indicator."""
    width = 2 * margin_bins + 1
    return [
        is_training
        & ~(
            np.convolve(
                (blocks == b).astype(np.int64), np.ones(width, np.int64), "same"
            )
            > 0
        )
        for b in range(n_folds)
    ]


@pytest.mark.parametrize("margin_bins", [0, 2, 7])
def test_fold_training_masks_match_the_earlier_convolution(margin_bins):
    rng = np.random.default_rng(0)
    is_training = rng.random(500) < 0.7
    for blocks in (time_blocks(np.arange(500.0), 5), rng.integers(0, 5, 500)):
        for got, expected in zip(
            epoch_folds.fold_training_masks(is_training, blocks, 5, margin_bins),
            _convolved_masks(is_training, blocks, 5, margin_bins),
            strict=True,
        ):
            np.testing.assert_array_equal(got, expected)


def test_no_training_bin_of_an_interleaved_fold_is_within_the_margin_of_it():
    """Folds of many short segments: every training bin a fold keeps is more
    than the margin from each of the fold's bins, and every other training
    bin outside the fold is kept."""
    rng = np.random.default_rng(1)
    lengths = rng.integers(5, 40, 60)
    blocks = np.repeat(rng.integers(0, 4, lengths.size), lengths)
    is_training = rng.random(blocks.size) < 0.8
    margin = 6
    index = np.arange(blocks.size)
    for b, mask in enumerate(
        epoch_folds.fold_training_masks(is_training, blocks, 4, margin)
    ):
        distance = np.abs(index[:, None] - index[blocks == b][None, :]).min(axis=1)
        np.testing.assert_array_equal(mask, is_training & (distance > margin))


def test_margin_in_bins_rounds_seconds_up_to_bins():
    time = 100.0 + np.arange(1000) / 500.0
    assert epoch_folds.margin_in_bins(1.0, time) == 500
    assert epoch_folds.margin_in_bins(0.003, time) == 2


def _trials(lengths_s, classes, bin_s=0.1):
    """A time axis and the segment starts of back-to-back trials."""
    starts = np.r_[0.0, np.cumsum(lengths_s)[:-1]]
    time = np.arange(0.0, float(np.sum(lengths_s)), bin_s)
    return time, starts, np.asarray(classes)


def test_place_sampling_counts_the_folds_training_seconds_at_the_place():
    # two folds of three bins; places 0, 1, 1 | 1, 2, -1 (unknown)
    place = np.array([0, 1, 1, 1, 2, -1])
    blocks = np.array([0, 0, 0, 1, 1, 1])
    is_training = np.array([True, True, True, True, True, False])
    sampling = epoch_folds.place_sampling(
        place, epoch_folds.fold_training_masks(is_training, blocks, 2, 0), blocks, 0.5
    )
    assert sampling.dtype == np.float32
    # fold 0 is fit on bins 3-4 (places 1, 2); fold 1 on bins 0-2 (0, 1, 1)
    np.testing.assert_array_equal(sampling[:5], [0.0, 0.5, 0.5, 1.0, 0.0])
    assert np.isnan(sampling[5])
    # a margin of one bin drops bin 3 from fold 0's fit and bin 2 from fold 1's
    np.testing.assert_array_equal(
        epoch_folds.place_sampling(
            place,
            epoch_folds.fold_training_masks(is_training, blocks, 2, 1),
            blocks,
            0.5,
        )[:5],
        [0.0, 0.0, 0.0, 0.5, 0.0],
    )


def test_trial_folds_sample_a_patch_that_contiguous_blocks_leave_unsampled():
    """Why the folds are made of trials. The animal runs between the wells of
    one patch (places 0-9) for the first fifth of the epoch and of another
    (places 10-19) for the rest. Each contiguous block is fit on the other
    blocks, so the first block's encoding never saw the first patch; trial
    folds, balanced by destination, put first-patch trials in every fold."""
    bin_s = 0.1
    n_trials = 50
    lengths = np.full(n_trials, 10.0)
    classes = np.where(np.arange(n_trials) < 10, 0, 1)  # destination patch
    time, starts, _ = _trials(lengths, classes, bin_s)
    segment = fo.trial_segments(time, starts)
    # within each trial the animal sweeps its patch's ten places
    within = ((time - starts[segment]) / 10.0 * 10).astype(np.int64).clip(0, 9)
    place = within + 10 * classes[segment]
    is_training = np.ones(time.size, dtype=bool)
    first_patch = place < 10

    blocks = time_blocks(time, 5)
    contiguous = epoch_folds.place_sampling(
        place,
        epoch_folds.fold_training_masks(is_training, blocks, 5, TIME_BLOCK_MARGIN_BINS),
        blocks,
        bin_s,
    )
    assert (contiguous[first_patch] == 0).all()

    folds = fo.trial_folds(time, starts, classes, 5)
    margin = epoch_folds.margin_in_bins(epoch_folds.TRIAL_MARGIN_S, time)
    trial = epoch_folds.place_sampling(
        place,
        epoch_folds.fold_training_masks(is_training, folds, 5, margin),
        folds,
        bin_s,
    )
    assert (trial > 0).all()
    # eight first-patch trials outside each fold, about 1 s at each place
    assert trial[first_patch].min() >= 5.0


def test_the_leakage_check_passes_time_blocks_and_trial_folds():
    rng = np.random.default_rng(3)
    time = np.arange(0.0, 300.0, 0.002)
    position = rng.uniform(0, 100, time.size)
    is_training = rng.random(time.size) < 0.9
    blocks = time_blocks(time, 5)
    epoch_folds.check_no_fold_leakage(
        time,
        position,
        epoch_folds.fold_training_masks(is_training, blocks, 5, TIME_BLOCK_MARGIN_BINS),
        blocks,
    )
    starts = np.arange(0.0, 300.0, 7.0)
    folds = fo.trial_folds(time, starts, np.arange(starts.size) % 3, 5)
    margin = epoch_folds.margin_in_bins(epoch_folds.TRIAL_MARGIN_S, time)
    epoch_folds.check_no_fold_leakage(
        time,
        position,
        epoch_folds.fold_training_masks(is_training, folds, 5, margin),
        folds,
    )


def test_the_leakage_check_raises_where_the_library_would_reach_a_fold():
    time = np.arange(100) * 0.002
    position = np.linspace(0, 50, 100)
    is_training = np.ones(100, dtype=bool)
    # interleaved folds with no margin: the library pads a run by one bin, so
    # each run takes spikes from the bin of the other fold before it
    blocks = (np.arange(100) // 10) % 2
    with pytest.raises(ValueError, match="fold 0's encoding would train on"):
        epoch_folds.check_no_fold_leakage(
            time,
            position,
            epoch_folds.fold_training_masks(is_training, blocks, 2, 0),
            blocks,
        )
    # a margin of two bins is enough
    epoch_folds.check_no_fold_leakage(
        time,
        position,
        epoch_folds.fold_training_masks(is_training, blocks, 2, 2),
        blocks,
    )
    # but a gap without a position across the fold and its margin is bridged:
    # the run spans it, and the fold's bins with it
    blocks = np.zeros(100, dtype=np.int64)
    blocks[45:55] = 1
    gap = position.copy()
    gap[43:57] = np.nan
    masks = epoch_folds.fold_training_masks(is_training, blocks, 2, 2)
    with pytest.raises(ValueError, match="fold 1's encoding would train on 10"):
        epoch_folds.check_no_fold_leakage(time, gap, masks, blocks)
    epoch_folds.check_no_fold_leakage(time, position, masks, blocks)


def test_the_header_names_the_fold_design_and_its_margin():
    assert epoch_folds.fold_settings() == {
        "fold_design": "trials",
        "fold_classes": "to_well",
        "margin_s": 1.0,
        "max_segment_s": fo.MAX_SEGMENT_S,
        "min_trial_bin_share": fo.MIN_TRIAL_BIN_SHARE,
        "sklearn_version": sklearn.__version__,
    }


def test_epoch_folds_deal_the_trials_and_the_time_after_them_into_folds():
    """Six trials of 1.5 s, to wells 2 and 3 in turn, from 0.5 s into a 10 s
    epoch, the last ending at 9.5 s: eight segments (the time before the first
    trial, the six trials, the time after the last), none longer than the cap."""
    time = np.arange(0.0, 10.0, 0.002)
    trials = pd.DataFrame(
        {
            # out of order: the folds sort the trials by departure
            "movement_start_time": [2.0, 0.5, 3.5, 5.0, 6.5, 8.0],
            "end_time": [3.5, 2.0, 5.0, 6.5, 8.0, 9.5],
            "to_well": [3, 2, 2, 3, 2, 3],
        }
    )
    folds, margin_bins, counts = epoch_folds.epoch_folds(time, trials)
    starts = np.array([0.0, 0.5, 2.0, 3.5, 5.0, 6.5, 8.0, 9.5])
    classes = np.r_[fo.BEFORE_FIRST_TRIAL, 2, 3, 2, 3, 2, 3, fo.AFTER_LAST_TRIAL]
    np.testing.assert_array_equal(
        folds, fo.trial_folds(time, starts, classes, fo.N_FOLDS)
    )
    assert margin_bins == 500
    assert counts == {
        "n_segments": 8,
        "n_groups": 8,
        "trial_bin_share": pytest.approx(0.9),
    }
