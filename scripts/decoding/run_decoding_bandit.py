"""Main script for running continuum neural decoding on spatial bandit task data.

This script performs continuum (non-local) decoding of neural activity to identify
hippocampal replay events during sharp-wave ripples (SWR). It processes sessions
from the spatial bandit task, fitting non-local detectors to distinguish when neural
activity represents the animal's current location versus distant locations (replay).

Usage
-----
# Decode all sessions for an animal
python run_decoding_bandit.py --animal chimi --brain_area HPC

# Decode specific session
python run_decoding_bandit.py --animal chimi --date 20200212 --epoch 02_r1

# Overwrite existing results
python run_decoding_bandit.py --animal chimi --overwrite

# Write to (and resume from) a staging folder instead of Processed-Data
python run_decoding_bandit.py --animal chimi --save_dir Processed-Data/_staging_redecode_20261003

# Remake the analyzed epochs' frames from the stored decodes on CPU (no cluster,
# no GPU) into a folder, then check them against the stored frames
python run_decoding_bandit.py --remake-frames <out> --jobs 8
python run_decoding_bandit.py --check <out> --jobs 8

Output Files
------------
Saved to ``--save_dir`` (default ``paths.processed_data_dir()``):

{epoch_identifier}_results.nc
    Decoding results as xarray Dataset (posterior distributions, state probabilities)
{epoch_identifier}_detector.pkl
    Fitted detector model (can be reloaded for analysis)
{epoch_identifier}_environment.pkl
    Environment configuration (place bins, track graph)
{epoch_identifier}_{threshold}_data_over_time.pkl
    Aggregated time-series data (decoding + behavioral variables)

The flow of an epoch's decode is here (:func:`decode_epoch`, with the record of
what the runner sets, ``RUNNER``: a ``decoding.fit.DecodeRunner`` naming its
detector classes and arguments, its config, its aggregation and loader, its
file suffix and its log lines). The fit itself is the package's
(``decoding.fit.perform_decoding``); what is here is an epoch's decode around it.

An HPC decode reads the SWR source (``swr_source``): it
refuses to start unless the source names both its Kay inventory and its
artifact run (``hpc_artifact_intervals``, and ``parse_decode_args`` before a
batch), masks MUA detection and ``is_missing`` with the artifact run, leaves
the mask and every inventory event out of encoding (``hpc_decode_masks``),
fits on spike waveform features, refuses a resume decoded under other masks
(``require_saved_decode_masks``) and writes the source's ``SWR_event`` into
``data_over_time`` (``with_swr_source``).

The frame remake (``--remake-frames``, :func:`remake_frames`) makes each
analyzed epoch's ``data_over_time`` again from its stored decode, as a resume
would, but into another folder, in spawned CPU processes, with a manifest; and
``--check`` (:func:`check_frames`) shows that the new frames differ from the
stored ones only in what the event rules make (``docs/reproduce.md``).
"""

from __future__ import annotations

import json
import logging
import os
import resource
import sys
import time
from argparse import ArgumentParser, Namespace
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from non_local_detector.environment import Environment

from continuum_swr_replay import pinned_runs
from continuum_swr_replay.analysis.detection.nonlocal_events import (
    get_data_over_time,
)
from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    DECODE_EVENT_COUNT_COLUMNS,
    DECODE_SWR_COUNT_COLUMNS,
    IN_EXCLUDED_TIME_COLUMN,
    LABEL_COLUMNS,
    with_swr_source,
)
from continuum_swr_replay.analysis.event_definition.decode_masks import (
    hpc_artifact_intervals,
    hpc_decode_masks,
    hpc_ripple_power_inputs,
    require_hpc_decode_sources,
    require_saved_decode_masks,
)
from continuum_swr_replay.data_loaders import (
    get_training_timepoints,
    load_data,
)
from continuum_swr_replay.data_loaders.epoch_register import analyzed_epoch_ids
from continuum_swr_replay.data_types import SessionData
from continuum_swr_replay.decoding.config import (
    NonLocalDecodingConfig,
    nonlocal_detector_classes,
)
from continuum_swr_replay.decoding.files import (
    decode_paths,
    non_local_threshold_percent,
    results_exist,
)
from continuum_swr_replay.decoding.fit import (
    DecodeRunner,
    perform_decoding,
)
from continuum_swr_replay.decoding.identifiers import (
    DEFAULT_SWR_DEFINITION,
    DEFAULT_TRAINING_TYPE,
    decode_identifier,
    format_epoch_identifier,
    parse_epoch_identifier,
)
from continuum_swr_replay.decoding.results import load_results
from continuum_swr_replay.decoding.transitions import (
    NON_STATIONARY_REFUSAL,
    nonlocal_detector_kwargs,
)
from continuum_swr_replay.intervals import minimum_run_samples
from continuum_swr_replay.parameters import (
    DEFAULT_NON_LOCAL_THRESHOLD,
    HSE_MINIMUM_DURATION_SEC,
    HSE_ZSCORE_THRESHOLD,
    NON_LOCAL_MINIMUM_DURATION_S,
)
from continuum_swr_replay.paths import processed_data_dir, repository_root
from continuum_swr_replay.runs.batch import (
    lost_epoch_record,
    release_nwb_files,
    run_batch,
    setup_logger,
)
from continuum_swr_replay.runs.cli import add_common_args
from continuum_swr_replay.runs.epoch_records import (
    MANIFEST,
    epochs_to_run,
    gather_manifest,
    write_record,
)
from continuum_swr_replay.runs.io import requested_analyzed, sha256_file, write_json
from continuum_swr_replay.runs.per_epoch_run import exit_if_failed
from continuum_swr_replay.runs.provenance import provenance_record
from continuum_swr_replay.runs.threads import pin_blas_threads, pool_context
from continuum_swr_replay.tables.io import write_atomically
from continuum_swr_replay.tables.versions import EVENT_RULES_ATTR, EVENT_RULES_VERSION


def save_results_and_model(
    logger: logging.Logger,
    results: xr.Dataset,
    detector: Any,
    env: Environment,
    data_over_time: pd.DataFrame,
    save_folder: Path,
    epoch_identifier: str,
    non_local_threshold: float | None = None,
    *,
    resumed: bool,
    provenance: str,
    decode_masks: str | None = None,
) -> None:
    """Save decoding results, detector model, environment, and derived data.

    Every file goes through ``write_atomically``, so a crash never leaves a
    truncated file that ``results_exist`` would trust on resume.

    A fresh save stamps ``provenance`` (the JSON of the epoch's PROVENANCE log
    line) into ``results.nc`` as ``attrs["provenance"]``, so the record outlives
    the log, which a resume rewrites, and an HPC decode's ``decode_masks``
    (the JSON of its ``DECODE MASKS`` log line) as ``attrs["decode_masks"]``.
    When ``resumed`` is True the results,
    detector and environment were read back from ``save_folder``, and
    ``results`` is still open lazily on its file there, so only
    ``data_over_time`` is written.

    ``data_over_time`` is ``{epoch_identifier}_{threshold}_data_over_time.pkl``,
    the threshold in percent, or ``{epoch_identifier}_data_over_time.pkl`` when
    ``non_local_threshold`` is None; every name is ``decode_paths``'.
    """
    paths = decode_paths(
        epoch_identifier,
        save_folder,
        threshold_percent=None
        if non_local_threshold is None
        else non_local_threshold_percent(non_local_threshold),
    )
    if resumed:
        logger.info("Resumed: saving data_over_time only...")
    else:
        logger.info("Saving results...")
        stamped = results.reset_index("state_bins")
        stamped.attrs["provenance"] = provenance
        if decode_masks is not None:
            stamped.attrs["decode_masks"] = decode_masks
        write_atomically(
            paths.results, lambda path: stamped.to_netcdf(path, engine="h5netcdf")
        )
        write_atomically(paths.detector, detector.save_model)
        write_atomically(paths.environment, env.save_environment)

    write_atomically(paths.data_over_time, data_over_time.to_pickle)


def organize_results(
    runner: DecodeRunner,
    data: SessionData,
    results: xr.Dataset,
    env: Environment,
    nwb_file_name: str,
    epoch_name: str,
    brain_area: str,
    non_local_threshold: float | None = None,
) -> tuple[pd.DataFrame, xr.DataArray]:
    """Organize decoding results and compute derived measures.

    ``runner.aggregate`` gets ``non_local_threshold`` unless it is None.

    For HPC, ``data_over_time`` is then read through the SWR source
    (``analyzed_time.with_swr_source``): ``SWR_event`` holds the configured Kay
    inventory's labels and ``swr_observed`` its coverage, and the stored
    ripples' labels and counts are gone.
    """
    time_diffs = np.diff(results.time.values)
    if len(time_diffs) == 0:
        raise ValueError(
            "Time array must have at least 2 elements to compute sampling frequency"
        )
    if np.any(time_diffs <= 0):
        n_bad = np.sum(time_diffs <= 0)
        bad_indices = np.where(time_diffs <= 0)[0][:5]
        bad_values = time_diffs[bad_indices]
        raise ValueError(
            f"Time array must be strictly increasing with positive differences. "
            f"Found {n_bad}/{len(time_diffs)} non-positive differences. "
            f"First problematic indices: {bad_indices.tolist()}, values: {bad_values.tolist()}"
        )

    median_dt = np.median(time_diffs)
    if median_dt <= 1e-10:
        raise ValueError(
            f"Median time difference too small ({median_dt}), cannot compute sampling frequency"
        )

    sampling_frequency = 1 / median_dt
    threshold = (
        {}
        if non_local_threshold is None
        else {"non_local_threshold": non_local_threshold}
    )
    data_over_time, posterior = runner.aggregate(
        data,
        results,
        env,
        nwb_file_name,
        epoch_name,
        brain_area,
        sampling_frequency=sampling_frequency,
        **threshold,
    )
    # the rules its non-local and MUA labels were made by; the read refuses
    # a frame with another stamp
    data_over_time.attrs[EVENT_RULES_ATTR] = EVENT_RULES_VERSION
    if brain_area == "HPC":
        # SWR_event from the SWR source, so the decode's provenance is the
        # analyses' source: the stored ripples' labels and counts are replaced.
        # The decode keeps every event it decoded; the analyses' read drops
        # the ones the artifact mask reaches, each with its reason. Its labels
        # are checked against the threshold they were made at.
        data_over_time = with_swr_source(
            data_over_time, drop_masked_events=False, **threshold
        )

    return data_over_time, posterior


def load_epoch_data(
    logger: logging.Logger,
    nwb_file_name: str,
    epoch_name: str,
    ripple_detector_name: str,
    brain_area: str,
) -> tuple[Any, SessionData]:
    """An epoch's artifact mask (None unless HPC) and its ``load_data``, as a
    decode reads them: the same for a fresh decode, a resume and a frame remake
    (:func:`remake_epoch_frame`).

    An HPC epoch fails closed, before anything is loaded, unless the SWR source
    names both its Kay inventory and its artifact run
    (``hpc_artifact_intervals``); its mask then masks MUA detection, and
    ``SWR_zscore`` is the inventory's Kay consensus over R-T's tetrodes.
    """
    artifact_mask = None
    if brain_area == "HPC":
        # fail closed, before anything is loaded: an HPC decode's masks and
        # SWR labels need the SWR source's inventory and artifact runs
        artifact_mask = hpc_artifact_intervals(nwb_file_name, epoch_name)
    logger.info("Loading data...")
    data = load_data(
        nwb_file_name,
        epoch_name,
        ripple_detector_name=ripple_detector_name,
        mua_artifact_intervals=(
            None if artifact_mask is None else {"HPC": artifact_mask}
        ),
        # SWR_zscore: the inventory's Kay consensus, R-T's tetrodes, the
        # mask out of its normalization and NaN inside it
        ripple_power=(
            None
            if artifact_mask is None
            else hpc_ripple_power_inputs(nwb_file_name, epoch_name)
        ),
    )
    return artifact_mask, data


def decode_epoch(
    runner: DecodeRunner,
    nwb_file_name: str,
    epoch_name: str,
    log_directory: str = "",
    overwrite: bool = False,
    training_type: str = DEFAULT_TRAINING_TYPE,
    non_stationary: bool = False,
    ripple_detector_name: str = DEFAULT_SWR_DEFINITION,
    brain_area: str = "HPC",
    save_dir: Path | None = None,
    release_nwb: bool = False,
    non_local_threshold: float | None = None,
) -> str | None:
    """Run `runner`'s decode for a single session.

    Results are written to ``save_dir`` (``paths.processed_data_dir()`` when
    None). If they are already there (and
    ``overwrite`` is False), the decode resumes: it logs ``RESUMED from existing
    results in <save_dir>``, reads them back from ``save_dir`` and rewrites only
    ``data_over_time``.

    An HPC decode reads the SWR source (``swr_source``) and refuses to start
    unless it names both its Kay inventory and its artifact run
    (``hpc_artifact_intervals``). Its artifact mask, the one every stage uses,
    masks MUA detection (``load_data``) and is its ``is_missing``; its encoding
    leaves the mask and every inventory event out (``hpc_decode_masks``, logged as
    ``DECODE MASKS`` and stamped into ``results.nc``); and its
    ``data_over_time`` carries the source's ``SWR_event``. An HPC resume
    refuses results whose stamped masks name other runs, or none
    (``require_saved_decode_masks``).

    With ``release_nwb``, the epoch ends, pass or fail, by closing the NWB files
    Spyglass holds open in this process (``release_nwb_files``) and logging
    whether that worked. Only for a process that runs one epoch at a time, as
    ``run_batch``'s GPU workers do: another task in the process could still be
    reading them.

    ``non_local_threshold`` is the NonLocal runner's alone (see
    ``decoding.fit.DecodeRunner``).

    Returns
    -------
    str | None
        ``None`` on success or graceful skip; the ``epoch_identifier``
        on caught exception so ``run_batch`` can aggregate failures.
    """
    if save_dir is None:
        save_dir = processed_data_dir()
    epoch_identifier = decode_identifier(
        format_epoch_identifier(
            nwb_file_name, epoch_name, brain_area, runner.file_suffix
        ),
        ripple_detector_name=ripple_detector_name,
        non_stationary=non_stationary,
        training_type=training_type,
    )

    logger = setup_logger(
        name_logfile=epoch_identifier,
        path_logfile=Path(log_directory) / f"{epoch_identifier}.log",
    )

    try:
        logger.info(runner.start_banner.center(50, "#"))
        provenance = provenance_record(repository_root())
        provenance_json = json.dumps(provenance, sort_keys=True)
        logger.info("PROVENANCE " + provenance_json)
        logger.info(f"Git Hash: {provenance['commit']}")
        if runner.model_line is not None:
            logger.info(runner.model_line)
        logger.info(f"training type: {training_type}")
        logger.info(f"non_stationary: {non_stationary}")
        if non_local_threshold is not None:
            logger.info(f"non_local_threshold: {non_local_threshold}")
        logger.info(f"ripple_detector_name: {ripple_detector_name}")
        logger.info(f"brain_area: {brain_area}")
        logger.info(f"save_dir: {save_dir.resolve()}")
        save_dir.mkdir(parents=True, exist_ok=True)
        artifact_mask, data = load_epoch_data(
            logger, nwb_file_name, epoch_name, ripple_detector_name, brain_area
        )

        if not data["spike_times"]:
            logger.info("No spikes. Skipping...")
            logger.info("Done!")
            return

        if brain_area not in data["spike_times"]:
            logger.warning(f"No spike data available for {brain_area}. Skipping...")
            return

        decode_masks = None
        resumed = results_exist(save_dir, epoch_identifier, overwrite)
        if resumed:
            logger.info(f"RESUMED from existing results in {save_dir.resolve()}")
            results, detector, env = runner.load_saved(
                nwb_file_name,
                epoch_name,
                brain_area,
                non_stationary=non_stationary,
                ripple_detector_name=ripple_detector_name,
                training_type=training_type,
                root=save_dir,
            )
            if artifact_mask is not None:
                # the reused results must come from the configured masks
                require_saved_decode_masks(
                    results.attrs, str(decode_paths(epoch_identifier, save_dir).results)
                )
        else:
            is_missing = None
            if artifact_mask is None:
                is_training = get_training_timepoints(data, training_type=training_type)
            else:
                masks = hpc_decode_masks(
                    nwb_file_name,
                    epoch_name,
                    data["position_info"],
                    artifact_mask,
                    training_type,
                )
                decode_masks = json.dumps(masks.record, sort_keys=True)
                logger.info("DECODE MASKS " + decode_masks)
                is_training, is_missing = masks.is_training, masks.is_missing

            spike_waveform_features = data["spike_waveform_features"].get(
                brain_area, None
            )

            results, detector, env = perform_decoding(
                runner,
                logger,
                data["spike_times"][brain_area],
                spike_waveform_features,
                data["position_info"],
                data["linear_edge_order"],
                data["linear_edge_spacing"],
                data["track_graph"],
                is_training,
                brain_area=brain_area,
                non_stationary=non_stationary,
                is_missing=is_missing,
            )

        logger.info("Organizing results...")
        data_over_time, _ = organize_results(
            runner,
            data,
            results,
            env,
            nwb_file_name,
            epoch_name,
            brain_area,
            non_local_threshold=non_local_threshold,
        )

        save_results_and_model(
            logger,
            results,
            detector,
            env,
            data_over_time,
            save_dir,
            epoch_identifier,
            non_local_threshold,
            resumed=resumed,
            provenance=provenance_json,
            decode_masks=decode_masks,
        )

        logger.info("Done!")
    except Exception as e:
        logger.exception(e)
        return epoch_identifier  # Sentinel: run_batch treats non-None as failure.
    finally:
        if release_nwb:
            logger.info(f"NWB files Spyglass held open closed: {release_nwb_files()}")


def parse_decode_args(
    parser: ArgumentParser, argv: Sequence[str] | None = None
) -> Namespace:
    """Parse a runner's command line, refusing what no decode may run.

    ``--non_stationary`` is refused (``NON_STATIONARY_REFUSAL``), and an HPC
    batch is refused before any cluster starts unless the SWR source names
    both of its runs (``require_hpc_decode_sources``).
    """
    args = parser.parse_args(argv)
    if args.non_stationary:
        parser.error(NON_STATIONARY_REFUSAL)
    if args.brain_area == "HPC":
        try:
            require_hpc_decode_sources()
        except ValueError as error:
            parser.error(str(error))
    return args


RUNNER = DecodeRunner(
    detector_classes=nonlocal_detector_classes(),
    config_class=NonLocalDecodingConfig,
    detector_kwargs=nonlocal_detector_kwargs,
    aggregate=get_data_over_time,
    load_saved=load_results,
    file_suffix="",
    # Persist the per-timebin log-likelihood: the spike-evidence reality
    # analysis reads it.
    hpc_log_likelihood=True,
    start_banner=" START ",
    decoding_label="Decoding",
)
"""The NonLocal 4-state detector's decode (:func:`decode_epoch`)."""


def run_decode(
    nwb_file_name: str,
    epoch_name: str,
    log_directory: str = "",
    overwrite: bool = False,
    training_type: str = DEFAULT_TRAINING_TYPE,
    non_stationary: bool = False,
    non_local_threshold: float = DEFAULT_NON_LOCAL_THRESHOLD,
    ripple_detector_name: str = DEFAULT_SWR_DEFINITION,
    brain_area: str = "HPC",
    save_dir: Path | None = None,
    release_nwb: bool = False,
) -> str | None:
    """Run NonLocal decoding for a single session (:func:`decode_epoch`).

    Writes ``{epoch_identifier}_results.nc``, ``_detector.pkl``,
    ``_environment.pkl`` and ``_{threshold}_data_over_time.pkl`` to
    ``save_dir``, or on a resume ``data_over_time`` alone. An HPC decode keeps
    its per-bin log-likelihood in ``results.nc``.

    Returns
    -------
    str | None
        ``None`` on success or graceful skip; the ``epoch_identifier``
        on caught exception so ``run_batch`` can aggregate failures.
    """
    return decode_epoch(
        RUNNER,
        nwb_file_name,
        epoch_name,
        log_directory=log_directory,
        overwrite=overwrite,
        training_type=training_type,
        non_stationary=non_stationary,
        ripple_detector_name=ripple_detector_name,
        brain_area=brain_area,
        save_dir=save_dir,
        release_nwb=release_nwb,
        non_local_threshold=non_local_threshold,
    )


REMAKE_RECORD_DIR = "frame_remake"
"""The folder under a frame remake's output folder that holds its records, its
``manifest.json``, its epochs' logs and the check's ``check.json``; the frames
themselves sit at the top of the output folder, under their decode names."""

REMAKE_RECORD_NAME = "frame_remake"
"""An epoch's remake record: ``{epoch_id}_frame_remake.json``
(``runs.epoch_records``)."""

REMAKE_CHANGED_COLUMNS = LABEL_COLUMNS
"""The columns whose values a remade frame may change: the non-local and MUA
labels, which the event rules (``EVENT_RULES_VERSION``) make."""

REMAKE_DROPPED_COLUMNS = (*DECODE_SWR_COUNT_COLUMNS, *DECODE_EVENT_COUNT_COLUMNS)
"""The columns a stored frame may hold and a remade one does not: the decode's
event counts, which ``with_swr_source`` now drops from the frame it writes."""

REMAKE_ADDED_COLUMNS = (IN_EXCLUDED_TIME_COLUMN,)
"""The column a remade frame may hold and a stored one not: ``with_swr_source``
adds it, and frames written before it did lack it."""


def _peak_rss_gib() -> float:
    """This process's peak resident set (``ru_maxrss``, KiB on Linux), in GiB."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def _frame_path(epoch_id: str, folder: Path) -> Path:
    """The canonical decode's ``data_over_time`` of `epoch_id` in `folder`."""
    return decode_paths(
        epoch_id,
        folder,
        threshold_percent=non_local_threshold_percent(DEFAULT_NON_LOCAL_THRESHOLD),
    ).data_over_time


def remake_epoch_frame(epoch_id: str, decode_dir: Path, output_dir: Path) -> dict:
    """Remake one epoch's ``data_over_time`` from its stored decode, on CPU.

    The stored ``results.nc`` and detector (whose environment the frame reads)
    are read from `decode_dir` and never written; ``load_data`` is read as a
    decode reads it (:func:`load_epoch_data`) and the frame is made by the
    decode's own :func:`organize_results`, then written atomically to
    `output_dir` under its decode name. Nothing is fitted.

    Returns
    -------
    dict
        The epoch's record: ``status`` ``"ok"``; the SHA-256 of the stored
        ``results.nc`` and detector it read, of the stored frame in
        `decode_dir` (None when there is none) and of the frame written; the
        frame's event-rules stamp and row count; ``wall_clock_s`` and
        ``peak_rss_gib`` (the process's peak, one epoch per process in
        :func:`remake_frames`).

    Raises
    ------
    FileNotFoundError
        If the stored ``results.nc`` or detector is missing.
    ValueError
        If the stored decode was made under other masks than the configured
        SWR source's (``require_saved_decode_masks``), or the epoch has no HPC
        spikes.
    """
    start = time.perf_counter()
    key = parse_epoch_identifier(epoch_id)
    stored = decode_paths(epoch_id, decode_dir)
    missing = [str(p) for p in (stored.results, stored.detector) if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{epoch_id}: no stored decode: missing {missing}")
    old_frame = _frame_path(epoch_id, decode_dir)
    record = {
        "results_sha256": sha256_file(stored.results),
        "detector_sha256": sha256_file(stored.detector),
        "old_frame_sha256": sha256_file(old_frame) if old_frame.is_file() else None,
    }
    logger = setup_logger(
        name_logfile=epoch_id,
        path_logfile=output_dir / REMAKE_RECORD_DIR / "logs" / f"{epoch_id}.log",
    )
    logger.info(f"REMAKE FRAME of {epoch_id} from {decode_dir.resolve()}")
    artifact_mask, data = load_epoch_data(
        logger, key.nwb_file_name, key.epoch_name, DEFAULT_SWR_DEFINITION, "HPC"
    )
    if "HPC" not in data["spike_times"]:
        raise ValueError(f"{epoch_id}: load_data holds no HPC spikes")
    results, _, env = RUNNER.load_saved(
        key.nwb_file_name, key.epoch_name, "HPC", root=decode_dir
    )
    if artifact_mask is not None:
        require_saved_decode_masks(results.attrs, str(stored.results))
    logger.info("Organizing results...")
    data_over_time, _ = organize_results(
        RUNNER,
        data,
        results,
        env,
        key.nwb_file_name,
        key.epoch_name,
        "HPC",
        non_local_threshold=DEFAULT_NON_LOCAL_THRESHOLD,
    )
    results.close()
    new_frame = _frame_path(epoch_id, output_dir)
    write_atomically(new_frame, data_over_time.to_pickle)
    logger.info(f"Wrote {new_frame}")
    return {
        "status": "ok",
        **record,
        "frame_sha256": sha256_file(new_frame),
        "event_rules": data_over_time.attrs.get(EVENT_RULES_ATTR),
        "n_rows": len(data_over_time),
        "wall_clock_s": round(time.perf_counter() - start, 1),
        "peak_rss_gib": round(_peak_rss_gib(), 3),
    }


def _attempt(task: Callable[..., dict], epoch_id: str, *task_args: Any) -> dict:
    """``task(epoch_id, *task_args)``, or the record of its failure: an epoch
    that raises does not stop the run."""
    try:
        return task(epoch_id, *task_args)
    except Exception as error:  # recorded per epoch; the run exits with it
        return lost_epoch_record(error)


def _cpu_only_environment() -> None:
    """Hide every GPU from this process and the workers it starts, and run JAX
    on the CPU, with one BLAS thread per worker unless the shell sets more."""
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    pin_blas_threads()


def _remake_header(decode_dir: Path) -> dict[str, Any]:
    """The run's settings and code: what each epoch's record carries."""
    return {
        "produced_by": "scripts/decoding/run_decoding_bandit.py",
        "settings": {
            "mode": "remake_frames",
            "decode_dir": str(decode_dir.resolve()),
            "brain_area": "HPC",
            "non_local_threshold": DEFAULT_NON_LOCAL_THRESHOLD,
            "event_rules": EVENT_RULES_VERSION,
            "swr_inventory_run": pinned_runs.SWR_INVENTORY_RUN,
            "artifact_intervals_run": pinned_runs.ARTIFACT_INTERVALS_RUN,
        },
        "inputs": {},
        "provenance": provenance_record(repository_root()),
    }


def _run_epochs(
    task: Callable[..., dict], epochs: Sequence[str], task_args: tuple, jobs: int
) -> Iterator[tuple[str, dict]]:
    """Yield each epoch's record as it arrives: ``task(epoch_id, *task_args)``
    in `jobs` worker processes, started by spawning, one epoch per process (so
    a record's ``peak_rss_gib`` is its epoch's alone)."""
    with ProcessPoolExecutor(
        max_workers=jobs, mp_context=pool_context(), max_tasks_per_child=1
    ) as pool:
        futures = {
            pool.submit(_attempt, task, epoch_id, *task_args): epoch_id
            for epoch_id in epochs
        }
        for future in as_completed(futures):
            try:
                record = future.result()
            except Exception as error:  # a worker that died
                record = lost_epoch_record(error)
            yield futures[future], record


def remake_frames(
    output_dir: Path,
    *,
    decode_dir: Path,
    epochs: Sequence[str] | None = None,
    jobs: int = 1,
    in_place: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Remake the analyzed epochs' decode frames from their stored decodes, on
    CPU, into `output_dir` (:func:`remake_epoch_frame`).

    No cluster starts and nothing imports ``dask_cuda``; every process runs JAX
    on the CPU with no GPU visible. An epoch that fails (a missing or
    unreadable decode) is recorded ``failed`` and the run goes on; the run
    then writes its manifest and exits with an error naming the failed epochs.
    An epoch with an ``ok`` record of the same settings is not remade again
    unless `overwrite`.

    Parameters
    ----------
    output_dir : Path
        Where the frames go, under their decode names; the records, the
        manifest and the logs go to ``output_dir / REMAKE_RECORD_DIR``.
    decode_dir : Path
        The stored decodes (``results.nc``, detector, frame), read only.
    epochs : sequence of str, optional
        Epoch ids, such as ``"j1620210712_12_r6_HPC"``; every analyzed epoch by
        default. Each must be analyzed (``runs.io.requested_analyzed``).
    jobs : int
        Worker processes.
    in_place : bool
        Allow `output_dir` to be `decode_dir` or ``paths.processed_data_dir()``:
        the stored frames are then replaced.

    Returns
    -------
    dict
        The manifest (``runs.epoch_records.gather_manifest``).

    Raises
    ------
    ValueError
        If `output_dir` is the stored frames' folder and not `in_place`, or a
        requested epoch is not analyzed.
    SystemExit
        After the manifest is written, if an epoch failed.
    """
    output_dir = Path(output_dir)
    decode_dir = Path(decode_dir)
    real = {decode_dir.resolve(), processed_data_dir().resolve()}
    if output_dir.resolve() in real and not in_place:
        raise ValueError(
            f"{output_dir} holds the stored frames: remake into another folder, "
            "or pass --in-place to replace them"
        )
    _cpu_only_environment()
    selected = requested_analyzed(epochs)
    record_dir = output_dir / REMAKE_RECORD_DIR
    record_dir.mkdir(parents=True, exist_ok=True)
    header = _remake_header(decode_dir)
    to_run = epochs_to_run(record_dir, REMAKE_RECORD_NAME, selected, header, overwrite)
    print(f"{len(to_run)} of {len(selected)} epochs to remake", flush=True)
    failed = {}
    for k, (epoch_id, record) in enumerate(
        _run_epochs(remake_epoch_frame, to_run, (decode_dir, output_dir), jobs),
        start=1,
    ):
        write_record(record_dir, epoch_id, REMAKE_RECORD_NAME, header, record)
        if record["status"] != "ok":
            failed[epoch_id] = record
        shown = {key: v for key, v in record.items() if key != "traceback"}
        print(f"[{k}/{len(to_run)}] {epoch_id}: {shown}", flush=True)
    manifest = gather_manifest(record_dir, REMAKE_RECORD_NAME, header)
    exit_if_failed(failed)
    return manifest


def _differing_rows(old: pd.Series, new: pd.Series) -> int:
    """Rows where two columns differ, a NaN in both counting as equal."""
    a, b = old.to_numpy(), new.to_numpy()
    both_missing = pd.isna(a) & pd.isna(b)
    return int(((a != b) & ~both_missing).sum())


def _events(labels: pd.Series) -> dict[tuple[float, float, int], np.ndarray]:
    """Each event of a label column, keyed by its first and last time and its
    number of rows (so that a renumbering does not change it), with its rows'
    positions."""
    positions = np.flatnonzero(labels.to_numpy() > 0)
    by_label = pd.Series(positions).groupby(labels.to_numpy()[positions])
    time = labels.index.to_numpy()
    return {
        (float(time[rows[0]]), float(time[rows[-1]]), len(rows)): rows
        for rows in (group.to_numpy() for _, group in by_label)
    }


def _longest_run(mask: np.ndarray) -> int:
    """The longest run of True in a boolean array."""
    edges = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return int((ends - starts).max()) if starts.size else 0


def _label_changes(old: pd.DataFrame, new: pd.DataFrame, column: str) -> dict:
    """How the events of a label column changed: the rule only drops events.

    A dropped event's run is what the minimum counts: a non-local event's
    rows, an MUA event's longest run of ``MUA_zscore`` at or above the HSE
    threshold (the detector's above-threshold core, which it extends to the
    mean). Every dropped event's run must be shorter than the minimum on the
    frame's grid (``intervals.minimum_run_samples``), and no remade event may be
    missing from the stored frame.
    """
    stored, remade = _events(old[column]), _events(new[column])
    dropped = [key for key in stored if key not in remade]
    added = [key for key in remade if key not in stored]
    time = old.index.to_numpy()
    if column == "MUA_event":
        minimum = minimum_run_samples(time, HSE_MINIMUM_DURATION_SEC)
        above = old["MUA_zscore"].to_numpy() >= HSE_ZSCORE_THRESHOLD
        runs = [_longest_run(above[stored[key]]) for key in dropped]
    else:
        minimum = minimum_run_samples(time, NON_LOCAL_MINIMUM_DURATION_S)
        runs = [n for _, _, n in dropped]
    counts = pd.Series(runs, dtype=int).value_counts().sort_index()
    return {
        "stored": len(stored),
        "remade": len(remade),
        "dropped": len(dropped),
        "added": len(added),
        "minimum_samples": minimum,
        "dropped_runs": {str(run): int(n) for run, n in counts.items()},
        "too_long": int(sum(run >= minimum for run in runs)),
    }


def compare_frames(old: pd.DataFrame, new: pd.DataFrame) -> dict[str, Any]:
    """How a remade frame differs from the stored one, and whether only as the
    event rules allow.

    Allowed: values (and dtype) change only in ``REMAKE_CHANGED_COLUMNS``,
    columns of ``REMAKE_DROPPED_COLUMNS`` are gone and those of
    ``REMAKE_ADDED_COLUMNS`` new, the attrs differ only in the remade frame's
    event-rules stamp, which must be ``EVENT_RULES_VERSION``. The time index
    must be equal. In each changed label column, the remade events must be
    stored events and every dropped one shorter than the minimum
    (:func:`_label_changes`). A label column's ``differing_rows`` counts the
    renumbered labels after a dropped event too.

    Returns
    -------
    dict
        ``status`` (``"pass"`` or ``"fail"``), ``problems`` (each names the
        column or attr), ``n_rows``, ``columns_only_old``, ``columns_only_new``,
        ``differing_rows`` (rows per shared column whose values differ),
        ``changed_dtypes``, ``events`` (per label column, :func:`_label_changes`),
        ``event_rules``.
    """
    problems = []
    if not old.index.equals(new.index):
        problems.append(
            f"time index differs: {len(old)} rows stored, {len(new)} remade"
        )
    only_old = sorted(set(old.columns) - set(new.columns))
    only_new = sorted(set(new.columns) - set(old.columns))
    problems += [
        f"column {c} only in the stored frame"
        for c in only_old
        if c not in REMAKE_DROPPED_COLUMNS
    ]
    problems += [
        f"column {c} only in the remade frame"
        for c in only_new
        if c not in REMAKE_ADDED_COLUMNS
    ]
    differing, dtypes = {}, {}
    if not problems:
        for column in (c for c in old.columns if c in new.columns):
            n = _differing_rows(old[column], new[column])
            if n:
                differing[column] = n
            if old[column].dtype != new[column].dtype:
                dtypes[column] = [str(old[column].dtype), str(new[column].dtype)]
    problems += [
        f"column {c} differs in {n} rows"
        for c, n in differing.items()
        if c not in REMAKE_CHANGED_COLUMNS
    ]
    problems += [
        f"column {c} dtype {a} -> {b}"
        for c, (a, b) in dtypes.items()
        if c not in REMAKE_CHANGED_COLUMNS
    ]
    events = {}
    if not problems:
        events = {c: _label_changes(old, new, c) for c in REMAKE_CHANGED_COLUMNS}
    for column, change in events.items():
        if change["added"]:
            problems.append(
                f"column {column}: {change['added']} events not in the stored frame"
            )
        if change["too_long"]:
            problems.append(
                f"column {column}: {change['too_long']} dropped events of "
                f"{change['minimum_samples']} or more samples"
            )
    stamp = new.attrs.get(EVENT_RULES_ATTR)
    if stamp != EVENT_RULES_VERSION:
        problems.append(f"attr {EVENT_RULES_ATTR} is {stamp!r}")
    for name in sorted((set(old.attrs) | set(new.attrs)) - {EVENT_RULES_ATTR}):
        if name not in old.attrs or name not in new.attrs:
            problems.append(f"attr {name} only in one frame")
        elif str(old.attrs[name]) != str(new.attrs[name]):
            problems.append(f"attr {name} differs")
    return {
        "status": "fail" if problems else "pass",
        "problems": problems,
        "n_rows": len(new),
        "columns_only_old": only_old,
        "columns_only_new": only_new,
        "differing_rows": differing,
        "changed_dtypes": dtypes,
        "events": events,
        "event_rules": stamp,
    }


def check_epoch_frame(
    epoch_id: str, decode_dir: Path, output_dir: Path, record: dict
) -> dict:
    """:func:`compare_frames` of an epoch's remade frame with its stored one,
    after checking that both files are the ones the remake recorded."""
    old_path = _frame_path(epoch_id, decode_dir)
    new_path = _frame_path(epoch_id, output_dir)
    problems = []
    if not old_path.is_file():
        problems.append(f"no stored frame {old_path}")
    elif sha256_file(old_path) != record["old_frame_sha256"]:
        problems.append("the stored frame changed since the remake")
    if not new_path.is_file():
        problems.append(f"no remade frame {new_path}")
    elif sha256_file(new_path) != record["frame_sha256"]:
        problems.append("the remade frame is not the one the remake recorded")
    if problems:
        return {"status": "fail", "problems": problems}
    return compare_frames(
        read_raw_frame_for_check(old_path), read_raw_frame_for_check(new_path)
    )


def read_raw_frame_for_check(path: Path) -> pd.DataFrame:
    """A ``data_over_time`` frame as stored, NOT through the SWR source or the
    analyzed-time rule (``analyzed_time.with_swr_source``): the remake check
    compares the stored labels of the old and the remade frame themselves.
    Only :func:`check_epoch_frame` calls it; no analysis may
    (``tests/analysis/event_definition/test_swr_source_consumers.py``)."""
    return pd.read_pickle(path)


def check_frames(
    output_dir: Path, *, decode_dir: Path, jobs: int = 1
) -> dict[str, Any]:
    """Check a frame remake against the stored frames: the proof before the
    swap.

    Every epoch of the remake's manifest is checked (:func:`check_epoch_frame`
    in `jobs` worker processes); a failed remake fails its epoch. Writes
    ``check.json`` beside the manifest: per epoch the comparison, and whether
    the remake covers every analyzed epoch (``complete``).

    Raises
    ------
    ValueError
        If `output_dir` is `decode_dir` (an in-place remake left no stored frame
        to compare with).
    SystemExit
        After ``check.json`` is written, if an epoch fails, naming the epoch and
        each column or attr that differs otherwise than the rules allow.
    """
    output_dir = Path(output_dir)
    decode_dir = Path(decode_dir)
    if output_dir.resolve() == decode_dir.resolve():
        raise ValueError("an in-place remake has no stored frame to compare with")
    _cpu_only_environment()
    record_dir = output_dir / REMAKE_RECORD_DIR
    manifest = json.loads((record_dir / MANIFEST).read_text())
    records = manifest["epochs"]
    ok = sorted(e for e, record in records.items() if record["status"] == "ok")
    checks = {
        epoch_id: {"status": "fail", "problems": ["the remake failed"]}
        for epoch_id in records
        if epoch_id not in ok
    }
    for epoch_id, result in _run_epochs(
        check_recorded_epoch, ok, (decode_dir, output_dir, records), jobs
    ):
        checks[epoch_id] = result
        print(f"{epoch_id}: {result}", flush=True)
    failed = {e: c for e, c in checks.items() if c["status"] != "pass"}
    report = {
        "decode_dir": str(decode_dir.resolve()),
        "complete": set(ok) == set(analyzed_epoch_ids()),
        "expected": {
            "changed": list(REMAKE_CHANGED_COLUMNS),
            "dropped": list(REMAKE_DROPPED_COLUMNS),
            "added": list(REMAKE_ADDED_COLUMNS),
            "event_rules": EVENT_RULES_VERSION,
        },
        "epochs": dict(sorted(checks.items())),
    }
    write_json(record_dir / "check.json", report, indent=1, sort_keys=True)
    print(
        f"{len(checks) - len(failed)} of {len(checks)} epochs pass; "
        f"complete: {report['complete']}",
        flush=True,
    )
    if failed:
        raise SystemExit(
            f"{len(failed)} epochs fail the check: "
            + "; ".join(
                f"{e}: {', '.join(c.get('problems', [c.get('error', '')]))}"
                for e, c in sorted(failed.items())
            )
        )
    return report


def check_recorded_epoch(
    epoch_id: str, decode_dir: Path, output_dir: Path, records: dict
) -> dict:
    """:func:`check_epoch_frame` with the epoch's record looked up, so a
    worker is sent the run's records once per epoch, not a closure."""
    return check_epoch_frame(epoch_id, decode_dir, output_dir, records[epoch_id])


def remake_main(argv: Sequence[str]) -> None:
    """The frame remake's command line (``--remake-frames`` or ``--check``)."""
    parser = ArgumentParser(
        prog="run_decoding_bandit.py --remake-frames",
        description="Remake the decode frames from the stored decodes on CPU, "
        "or check a remake against the stored frames.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--remake-frames",
        type=Path,
        metavar="OUT",
        help="remake the frames into OUT (refused when OUT holds the stored "
        "frames, unless --in-place)",
    )
    mode.add_argument(
        "--check",
        type=Path,
        metavar="OUT",
        help="compare the frames remade into OUT with the stored ones",
    )
    parser.add_argument(
        "--decode-dir",
        type=Path,
        default=None,
        help="the stored decodes; default the data folder",
    )
    parser.add_argument(
        "--epochs", nargs="+", help="epoch ids; default every analyzed epoch"
    )
    parser.add_argument("--jobs", type=int, default=1, help="worker processes")
    parser.add_argument("--in-place", action="store_true")
    parser.add_argument(
        "--overwrite", action="store_true", help="remake epochs with an ok record too"
    )
    args = parser.parse_args(argv)
    decode_dir = args.decode_dir or processed_data_dir()
    try:
        if args.check is not None:
            if args.epochs or args.in_place or args.overwrite:
                parser.error("--check takes only --decode-dir and --jobs")
            check_frames(args.check, decode_dir=decode_dir, jobs=args.jobs)
        else:
            remake_frames(
                args.remake_frames,
                decode_dir=decode_dir,
                epochs=args.epochs,
                jobs=args.jobs,
                in_place=args.in_place,
                overwrite=args.overwrite,
            )
    except ValueError as error:
        parser.error(str(error))


def main(argv: Sequence[str] | None = None) -> None:
    """Main entry point for batch decoding analysis.

    With ``--remake-frames`` or ``--check``, the frame remake instead
    (:func:`remake_main`): no cluster, no GPU.
    """
    argv = sys.argv[1:] if argv is None else list(argv)
    if any(arg.split("=")[0] in ("--remake-frames", "--check") for arg in argv):
        remake_main(argv)
        return
    parser = add_common_args(ArgumentParser())
    parser.add_argument(
        "--non_local_threshold", type=float, default=DEFAULT_NON_LOCAL_THRESHOLD
    )
    args = parse_decode_args(parser, argv)

    run_batch(
        run_decode,
        args,
        extra_kwargs={
            "non_local_threshold": args.non_local_threshold,
        },
    )


if __name__ == "__main__":
    main()
