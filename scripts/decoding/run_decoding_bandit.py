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

The flow of an epoch's decode is here (:func:`decode_epoch`). The record of
what the runner sets, ``RUNNER`` (a ``decoding.fit.DecodeRunner`` naming its
detector classes and arguments, its config, its aggregation and loader, its
file suffix and its log lines), the read of an epoch's data and the frame made
from a decode are the package's (``analysis/detection/decode_frame.py``), and
so is the fit (``decoding.fit.perform_decoding``); what is here is an epoch's
decode around them.

An HPC decode reads the SWR source (``swr_source``): it
refuses to start unless the source names both its Kay inventory and its
artifact run (``hpc_artifact_intervals``, and ``parse_decode_args`` before a
batch), masks MUA detection and ``is_missing`` with the artifact run, leaves
the mask and every inventory event out of encoding (``hpc_decode_masks``),
fits on spike waveform features, refuses a resume decoded under other masks
(``require_saved_decode_masks``) and writes the source's ``SWR_event`` into
``data_over_time`` (``with_swr_source``).

The frame remake (``--remake-frames``, ``remake_frames``) makes each
analyzed epoch's ``data_over_time`` again from its stored decode, as a resume
would, but into another folder, in spawned CPU processes, with a manifest; and
``--check`` (``check_frames``) shows that the new frames differ from the
stored ones only in what the event rules make (``docs/reproduce.md``). Both are
the package's (``analysis/detection/frame_remake.py``); here is their command
line (:func:`remake_main`).
"""

from __future__ import annotations

import json
import logging
import sys
from argparse import ArgumentParser, Namespace
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import xarray as xr
from non_local_detector.environment import Environment

from continuum_swr_replay.analysis.detection.decode_frame import (
    RUNNER,
    load_epoch_data,
    organize_results,
)
from continuum_swr_replay.analysis.detection.frame_remake import (
    check_frames,
    remake_frames,
)
from continuum_swr_replay.analysis.event_definition.decode_masks import (
    hpc_decode_masks,
    require_hpc_decode_sources,
    require_saved_decode_masks,
)
from continuum_swr_replay.data_loaders import get_training_timepoints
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
)
from continuum_swr_replay.decoding.transitions import NON_STATIONARY_REFUSAL
from continuum_swr_replay.parameters import DEFAULT_NON_LOCAL_THRESHOLD
from continuum_swr_replay.paths import processed_data_dir, repository_root
from continuum_swr_replay.runs.batch import (
    release_nwb_files,
    run_batch,
    setup_logger,
)
from continuum_swr_replay.runs.cli import add_common_args
from continuum_swr_replay.runs.provenance import provenance_record
from continuum_swr_replay.tables.io import write_atomically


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
