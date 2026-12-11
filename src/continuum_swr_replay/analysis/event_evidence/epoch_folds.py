"""The cross-validation folds of an epoch's decode: whole trials balanced by
destination well, each fold's encoding training bins outside it and its margin,
and the check that no fold's encoding trains on its own bins.

The held-out tetrode score (``tetrode_holdout``) and the restriction decoders
(``nonlocal_restriction``) refit their encodings on these folds; the runners
record the fold design (:func:`fold_settings`) in their headers.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from continuum_swr_replay.analysis.event_evidence.state_evidence.terms import (
    nearest_interior_bins,
    training_spike_bins,
)
from continuum_swr_replay.analysis.regression.folds import (
    MAX_SEGMENT_S,
    MIN_TRIAL_BIN_SHARE,
    N_FOLDS,
    task_segment_starts,
    trial_bin_share,
    trial_folds_and_groups,
)
from continuum_swr_replay.intervals import sample_step

TRIAL_MARGIN_S = 1.0
"""The margin of :func:`epoch_folds`' folds, s: training bins this close to any
bin of a fold are left out of its encodings' fit. A trial fold is many separate
segments, so its scored bins neighbor other folds' training bins many times an
epoch. The margin guarantees that no bin is scored under an encoding fit on its
own fold or on training bins within the margin of any bin of its fold. It does
not keep every event within one fold: an event that spans a change of fold has
its parts scored under different folds' encodings, and a part that lies farther
than the margin from the change may be among the training bins of the encoding
that scores the other part."""


def fold_blocks(time: NDArray, n_folds: int, folds: NDArray) -> NDArray[np.int64]:
    """Each bin's fold: ``folds``, checked.

    Parameters
    ----------
    time : ndarray, shape (n_time,)
        The decode's time axis, s, increasing.
    n_folds : int
    folds : ndarray of int, shape (n_time,)
        Each bin's fold, 0 .. n_folds - 1 (for example :func:`epoch_folds`).

    Returns
    -------
    ndarray of int, shape (n_time,)

    Raises
    ------
    ValueError
        When the folds are not one fold per bin in 0 .. n_folds - 1, each with
        bins.
    """
    time = np.asarray(time, dtype=float)
    blocks = np.asarray(folds, dtype=np.int64)
    if blocks.shape != time.shape or not np.array_equal(
        np.unique(blocks), np.arange(n_folds)
    ):
        raise ValueError(
            f"folds must give each of the {time.size} bins a fold in "
            f"0 .. {n_folds - 1}, each fold with bins"
        )
    return blocks


TRIAL_DESIGN = "trials"
"""The fold design of whole trials balanced by destination well
(:func:`epoch_folds`, with a margin of :data:`TRIAL_MARGIN_S`)."""


def fold_settings() -> dict:
    """The header's record of the fold design: its name, the folds' classes,
    the margin in seconds, the segment cap, the trials' smallest share of the
    bins and the scikit-learn version, whose ``StratifiedGroupKFold`` heuristic
    assigns the folds."""
    import sklearn

    return {
        "fold_design": TRIAL_DESIGN,
        "fold_classes": "to_well",
        "margin_s": TRIAL_MARGIN_S,
        "max_segment_s": MAX_SEGMENT_S,
        "min_trial_bin_share": MIN_TRIAL_BIN_SHARE,
        "sklearn_version": sklearn.__version__,
    }


def epoch_folds(
    time: NDArray, trials: pd.DataFrame
) -> tuple[NDArray[np.int64], int, dict]:
    """Each bin's fold, the margin in bins and the folds' counts.

    The segments are :func:`task_segment_starts`' (each trial from its
    ``movement_start_time`` to the next, of class ``to_well``; the time before
    the first departure inside the axis and after the last trial's
    ``end_time``, each its own class; a departure before the axis is left out),
    cut into pieces of at most ``MAX_SEGMENT_S`` and dealt into
    ``N_FOLDS`` folds balanced by class (``analysis/regression/folds.py``,
    ``trial_folds_and_groups``, whose segments and groups give the counts);
    the margin is :data:`TRIAL_MARGIN_S`.

    Every well with at least ``N_FOLDS`` groups is then sampled in every fold.
    A well with fewer groups is not: its stays are scored with encodings that
    may have no other stay there, which the per-bin ``place_sampling_s``
    (:func:`place_sampling`) and the runner's
    ``immobile_share_place_sampling_0s`` show.

    Parameters
    ----------
    time : ndarray, shape (n_time,)
        The decode's time axis, s.
    trials : pd.DataFrame
        The epoch's trials (``movement_start_time``, ``end_time``,
        ``to_well``). The runners give ``load_data``'s trials (parsed from the
        DIO events), not the session cache's, and each epoch's record keeps
        their digest (``per_event_run.trials_input``).

    Returns
    -------
    folds : ndarray of int, shape (n_time,)
    margin_bins : int
    counts : dict
        ``n_segments`` (the segments holding a bin), ``n_groups`` (their
        pieces after the cap) and ``trial_bin_share`` (the share of the bins
        from the first departure to the last trial's end).
    """
    trials = trials.sort_values("movement_start_time")
    departures = trials["movement_start_time"].to_numpy(dtype=float)
    last_end = float(trials["end_time"].iloc[-1])
    starts, classes = task_segment_starts(
        time, departures, trials["to_well"].to_numpy(), last_end
    )
    folds, segment, group = trial_folds_and_groups(
        time, starts, classes, N_FOLDS, MAX_SEGMENT_S
    )
    counts = {
        "n_segments": int(np.unique(segment).size),
        "n_groups": int(group[-1]) + 1,
        "trial_bin_share": trial_bin_share(time, departures, last_end),
    }
    return folds, margin_in_bins(TRIAL_MARGIN_S, time), counts


def margin_in_bins(margin_s: float, time: NDArray) -> int:
    """``margin_s`` in bins of the time axis (its median bin width), rounded up.

    Parameters
    ----------
    margin_s : float
        s.
    time : ndarray, shape (n_time,)

    Returns
    -------
    int
    """
    bin_s = sample_step(np.asarray(time, dtype=float))
    # the tolerance keeps 1.0 / 0.002 at 500 bins, whatever its last float bit
    return int(np.ceil(margin_s / bin_s - 1e-6))


def fold_training_masks(
    is_training: NDArray, blocks: NDArray, n_folds: int, margin_bins: int
) -> list[NDArray[np.bool_]]:
    """The training bins of each fold's encodings: the decode's, outside the
    fold and more than ``margin_bins`` from every bin of it.

    A fold may be many separate segments (:func:`epoch_folds`): a training bin
    is left out when any bin of the fold lies within ``margin_bins`` of it.

    Parameters
    ----------
    is_training : ndarray of bool, shape (n_time,)
        The decode's training bins.
    blocks : ndarray of int, shape (n_time,)
        Each bin's fold.
    n_folds : int
    margin_bins : int

    Returns
    -------
    list of ndarray of bool, length n_folds, each shape (n_time,)
    """
    is_training = np.asarray(is_training, dtype=bool)
    blocks = np.asarray(blocks)
    n_time = blocks.size
    index = np.arange(n_time)
    # the fold's bins in [t - margin, t + margin], from a running count
    first = np.maximum(index - margin_bins, 0)
    last = np.minimum(index + margin_bins + 1, n_time)
    masks = []
    for b in range(n_folds):
        count = np.r_[0, np.cumsum(blocks == b, dtype=np.int64)]
        near = count[last] - count[first] > 0
        masks.append(is_training & ~near)
    return masks


def check_no_fold_leakage(
    time: NDArray,
    position: NDArray,
    masks: Sequence[NDArray],
    blocks: NDArray,
) -> None:
    """Raise if a fold's encoding would take spikes from a bin of the fold.

    The library trains on runs of training bins, padded by a bin width and
    bridged over bins without a position
    (:func:`~.state_evidence.terms.training_spike_bins`), so the bins it takes
    spikes from can reach past the training mask.

    Parameters
    ----------
    time : ndarray, shape (n_time,)
    position : ndarray, shape (n_time,) or (n_time, n_dims)
        The position the encodings are fit with.
    masks : sequence of ndarray of bool, each shape (n_time,)
        Each fold's training bins (:func:`fold_training_masks`).
    blocks : ndarray of int, shape (n_time,)
        Each bin's fold.

    Raises
    ------
    ValueError
        Naming the fold and how many of its bins its encoding would train on.
    """
    blocks = np.asarray(blocks)
    for b, mask in enumerate(masks):
        leaked = training_spike_bins(time, position, mask) & (blocks == b)
        if leaked.any():
            raise ValueError(
                f"fold {b}'s encoding would train on {int(leaked.sum())} of its own "
                f"bins (first at bin {int(np.argmax(leaked))}): widen the margin"
            )


def animal_place_bins(environment: Any, linear_position: NDArray) -> NDArray[np.int64]:
    """The decoder's real place bin of the animal at each bin
    (:func:`~.state_evidence.terms.nearest_interior_bins`); -1 where the
    position is not finite.

    Parameters
    ----------
    environment : non_local_detector.environment.Environment
        The decoder's, fitted.
    linear_position : ndarray, shape (n_time,)
        cm.

    Returns
    -------
    ndarray of int, shape (n_time,)
        Index into the interior bins, or -1.
    """
    linear_position = np.asarray(linear_position, dtype=float)
    out = np.full(linear_position.size, -1, dtype=np.int64)
    finite = np.isfinite(linear_position)
    out[finite] = nearest_interior_bins(environment, linear_position[finite])
    return out


def place_sampling(
    place_bin: NDArray,
    masks: Sequence[NDArray],
    blocks: NDArray,
    bin_s: float,
) -> NDArray[np.float32]:
    """At each bin, the seconds its fold's encodings were fit on at the
    animal's place.

    The training bins of a fold's encodings are ``masks``
    (:func:`fold_training_masks`: the decode's training bins outside the fold
    and its margin). A bin's value is ``bin_s`` times the number of them whose
    place bin is the bin's own: 0 where the encoding saw no data at the
    animal's place. Computed from the positions and folds alone, not from any
    score.

    Parameters
    ----------
    place_bin : ndarray of int, shape (n_time,)
        The animal's place bin at each bin (:func:`animal_place_bins`), -1
        where unknown.
    masks : sequence of ndarray of bool, one per fold, each shape (n_time,)
        Each fold's training bins (:func:`fold_training_masks`).
    blocks : ndarray of int, shape (n_time,)
        Each bin's fold.
    bin_s : float
        The bin width, s.

    Returns
    -------
    ndarray of float32, shape (n_time,)
        s; NaN where the place is unknown.
    """
    place_bin = np.asarray(place_bin, dtype=np.int64)
    blocks = np.asarray(blocks, dtype=np.int64)
    known = place_bin >= 0
    n_places = int(place_bin.max()) + 1 if known.any() else 1
    occupancy = np.stack(
        [np.bincount(place_bin[mask & known], minlength=n_places) for mask in masks]
    )  # (n_folds, n_places), training bins
    out = np.full(place_bin.size, np.nan, dtype=np.float32)
    out[known] = occupancy[blocks[known], place_bin[known]] * bin_s
    return out
