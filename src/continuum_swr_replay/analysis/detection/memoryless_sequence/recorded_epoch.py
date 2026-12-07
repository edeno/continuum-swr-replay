"""One recorded epoch's memoryless detection, on its saved decode.

``find_epochs`` is the memoryless runner's selection rule
(``scripts/detection/run_memoryless_detection.py``, whose docstring lists the
steps): the selected epochs' HPC decodes under a folder, and why every other
decode there was left out. ``detect_recorded_epoch`` is the runner's epoch up
to its outputs: the inputs and their hashes, the decode frame read through the
SWR source, the marks, the SWR source's observed stretches and files, the
artifact mask on the decode grid, the encoding model, and ``epoch.run_epoch``.
The runner writes the tables and records the epoch.

Where :mod:`.epoch` takes arrays and touches no file, this module reads the
recorded epoch's files.
"""

from __future__ import annotations

import time as clock
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from continuum_swr_replay.analysis.detection.detection_inputs import (
    input_paths,
    load_marks,
)
from continuum_swr_replay.analysis.detection.memoryless_sequence.config import (
    MemorylessSequenceConfig,
)
from continuum_swr_replay.analysis.detection.memoryless_sequence.encoding import (
    epoch_encoding_model,
)
from continuum_swr_replay.analysis.detection.memoryless_sequence.epoch import (
    EpochDetection,
    run_epoch,
)
from continuum_swr_replay.analysis.detection.memoryless_sequence.event_table import (
    SequenceIdentity,
    canonical_swr_intervals,
)
from continuum_swr_replay.analysis.detection.memoryless_sequence.likelihood import (
    decoded_windows,
)
from continuum_swr_replay.analysis.detection.memoryless_sequence.shuffle import (
    ShuffleSeed,
)
from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    dropped_for_excluded_time,
    read_artifact_event_drops,
    read_dot_with_swr_source,
    swr_observed_stretches,
)
from continuum_swr_replay.analysis.event_definition.swr_source import (
    artifact_intervals,
    swr_epoch_id,
    swr_epoch_id_of_session,
    swr_source_files,
    swr_source_name,
)
from continuum_swr_replay.decoding.files import (
    DETECTOR_SUFFIX,
    epoch_identifier_of,
)
from continuum_swr_replay.decoding.identifiers import (
    EpochKey,
    parse_epoch_identifier,
    parse_nwb_filename,
)
from continuum_swr_replay.intervals import interval_mask
from continuum_swr_replay.runs.io import sha256_file

__all__ = [
    "NOT_ANALYZED",
    "NOT_PENDING",
    "RecordedEpoch",
    "detect_recorded_epoch",
    "find_epochs",
]

NOT_ANALYZED = "not an analyzed epoch in the epoch register"
"""Why a decode under ``--root`` is left out when the register does not analyze
its epoch."""
NOT_PENDING = "not a pending epoch in the epoch register"
"""Why a ``--pending-only`` run leaves out a decode under ``--root``."""


def find_epochs(
    animal: str | None,
    root: Path,
    selected: Iterable[tuple[str, str]],
    *,
    include_variants: bool = False,
    left_out: str = NOT_ANALYZED,
) -> tuple[list[str], dict[str, str]]:
    """The selected epochs' HPC decodes, and why every other decode was left out.

    Every selected epoch's canonical decode is listed, whether or not its files
    are under `root`: the runner's ``run_one`` then records a missing one as
    failed. HPC only: this port reads a clusterless encoding model. A decode
    under `root` that is not a selected epoch's canonical one is recorded
    rather than raised, so one stray file cannot stop a run over many epochs.

    Parameters
    ----------
    animal : str or None
        Only this animal's epochs; None for every animal's.
    root : Path
        Where the decodes are.
    selected : Iterable of (str, str)
        ``(nwb_file_name, epoch_name)`` of the epochs this run covers:
        ``epochs_to_run().index``, the register's analyzed epochs or its
        pending ones.
    include_variants : bool, optional
        Also list the selected epochs' decode variants found under `root`.
    left_out : str, optional
        Why a decode of another epoch is left out: ``NOT_ANALYZED``, or
        ``NOT_PENDING`` for a ``--pending-only`` run.

    Returns
    -------
    epochs : list of str
        Sorted.
    skipped : dict of str to str
        Epoch identifier to the reason it was left out.
    """
    keys = {
        (nwb_file_name, epoch_name)
        for nwb_file_name, epoch_name in selected
        if animal is None or parse_nwb_filename(nwb_file_name)[0] == animal
    }
    epochs = {
        swr_epoch_id(nwb_file_name, epoch_name) for nwb_file_name, epoch_name in keys
    }
    skipped = {}
    pattern = f"{animal if animal else ''}*_HPC*{DETECTOR_SUFFIX}"
    for detector in sorted(root.glob(pattern)):
        epoch_id = epoch_identifier_of(detector, DETECTOR_SUFFIX)
        if epoch_id in epochs:
            continue
        try:
            key = parse_epoch_identifier(epoch_id)
        except ValueError as error:
            skipped[epoch_id] = str(error)
            continue
        missing = [
            name
            for name, path in input_paths(epoch_id, root).items()
            if not path.exists()
        ]
        if key.brain_area != "HPC":
            skipped[epoch_id] = f"brain area {key.brain_area}, not HPC"
        elif (key.nwb_file_name, key.epoch_name) not in keys:
            skipped[epoch_id] = left_out
        elif not include_variants:
            skipped[epoch_id] = "a decode variant; pass --include-variants to run it"
        elif missing:
            skipped[epoch_id] = f"missing {', '.join(missing)}"
        else:
            epochs.add(epoch_id)
    return sorted(epochs), skipped


def _one_value(frame: pd.DataFrame, column: str) -> Any:
    values = pd.unique(frame[column])
    if len(values) != 1:
        raise ValueError(
            f"data_over_time holds {len(values)} values of {column!r}, not one."
        )
    return values[0]


class RecordedEpoch(NamedTuple):
    """What :func:`detect_recorded_epoch` computed of one epoch: its detection,
    and what the runner writes and records beside it."""

    key: EpochKey
    """The decode's identifier, parsed."""
    inputs: dict[str, Path]
    """The decode's files (``detection_inputs.input_paths``)."""
    input_sha256: dict[str, str]
    """Each input's sha256."""
    time: NDArray[np.float64]
    """The decode grid, shape (n_time,)."""
    speed: NDArray[np.float64]
    """Head speed on the grid, shape (n_time,)."""
    spike_times: list[NDArray]
    """Per electrode."""
    spike_waveform_features: list[NDArray]
    """Per electrode."""
    swr_observed: NDArray[np.float64]
    """Where the SWR source's detector read a gap-free stored band."""
    swr_files: dict[str, dict[str, str]]
    """The SWR source's files of the epoch (``swr_source_files``)."""
    artifact_mask: pd.DataFrame
    """The epoch's artifact intervals."""
    encoding_model: dict
    """The encoding model the detector decoded with."""
    encoding_record: dict[str, Any]
    """Its rule and settings, as the manifest records them."""
    encoding_s: float
    """Seconds taken to build it."""
    is_missing: NDArray[np.bool_]
    """The decode grid's bins inside the artifact mask."""
    midpoint_s: NDArray
    """Every window's midpoint (``likelihood.decoded_windows``)."""
    missing_windows: NDArray[np.bool_]
    """The windows holding a missing bin."""
    detection: EpochDetection
    """What ``epoch.run_epoch`` returned."""


def detect_recorded_epoch(
    epoch_id: str,
    *,
    root: Path,
    cache_dir: Path,
    run_id: str,
    run_seed: int,
    shuffle: bool,
    n_shuffles: int,
    config: MemorylessSequenceConfig,
    encoding: str,
    marks_loader: Callable[
        [EpochKey, Path, tuple[float, float], str],
        tuple[list[NDArray], list[NDArray]],
    ] = load_marks,
) -> RecordedEpoch:
    """Detect and test one epoch; the runner's ``run_one`` documents the arguments.

    Raises
    ------
    FileNotFoundError
        An input is missing.
    ValueError
        The marks are not the ones the decoder's encoding model was fitted on,
        or the grid, the identifier or ``data_over_time`` is not what the
        detector needs.
    """
    key = parse_epoch_identifier(epoch_id)
    inputs = input_paths(epoch_id, root)
    missing = [name for name, path in inputs.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"{epoch_id}: missing {', '.join(missing)}.")
    input_sha256 = {name: sha256_file(path) for name, path in inputs.items()}

    # SWR labels from the one SWR source, whichever decode variant this is
    data_over_time = read_dot_with_swr_source(inputs["data_over_time"])
    identity = SequenceIdentity(
        animal=str(_one_value(data_over_time, "animal")),
        day=int(_one_value(data_over_time, "day")),
        epoch=str(_one_value(data_over_time, "epoch")),
        brain_area=key.brain_area,
        epoch_id=epoch_id,
        run_id=run_id,
    )
    time = data_over_time.index.to_numpy(dtype=np.float64)
    spike_times, spike_waveform_features = marks_loader(
        key, cache_dir, (float(time[0]), float(time[-1])), input_sha256["detector"]
    )

    speed = data_over_time["head_speed"].to_numpy(dtype=np.float64)
    # where the source's detector read a gap-free stored band
    swr_epoch = swr_epoch_id_of_session(identity.animal, identity.day, identity.epoch)
    swr_observed = swr_observed_stretches(swr_epoch)
    swr_files = swr_source_files(swr_epoch)
    # the one artifact mask, on the decode grid, as the decoders' is_missing
    artifact_mask = artifact_intervals(swr_epoch)
    # the paper's running-only encoding, or the decoder's; the marks are
    # checked against the decoder's model either way
    started = clock.perf_counter()
    encoding_model, encoding_record = epoch_encoding_model(
        encoding,
        inputs["detector"],
        data_over_time,
        spike_times,
        spike_waveform_features,
        key,
        artifact_mask,
    )
    encoding_s = clock.perf_counter() - started
    is_missing = interval_mask(time, artifact_mask)
    midpoint_s, missing_windows = decoded_windows(time, is_missing, config)
    detection = run_epoch(
        time,
        data_over_time["linear_position"].to_numpy(dtype=np.float64),
        speed,
        spike_times,
        spike_waveform_features,
        encoding_model,
        identity,
        swr_intervals=canonical_swr_intervals(
            data_over_time, speed_threshold=config.speed_threshold_cm_per_s
        ),
        swr_observed_intervals=swr_observed,
        swr_definition=swr_source_name(),
        seed=ShuffleSeed(run=run_seed, session=epoch_id) if shuffle else None,
        config=config,
        n_shuffles=n_shuffles,
        is_missing=is_missing,
        artifact_intervals=artifact_mask,
        dropped_events=dropped_for_excluded_time(
            read_artifact_event_drops(inputs["data_over_time"])
        ),
    )
    return RecordedEpoch(
        key,
        inputs,
        input_sha256,
        time,
        speed,
        spike_times,
        spike_waveform_features,
        swr_observed,
        swr_files,
        artifact_mask,
        encoding_model,
        encoding_record,
        encoding_s,
        is_missing,
        midpoint_s,
        missing_windows,
        detection,
    )
