#!/usr/bin/env python
"""Run the four SWR detectors on every epoch's CA1 LFP, from shared inputs.

Kay, Karlsson, Yu and Zugaro, from ``ripple_detection`` at its pinned commit,
each with its own settings (``swr_detectors.DETECTOR_SETTINGS``), on one
epoch's shared inputs: the stored CA1 ripple band and the referenced raw LFP
behind it (``get_ripple_band_inputs``), and the head speed and time span that
``load_data`` uses (``get_epoch_position_info``). Design: Stage 3 of
``docs/design/2026-10-03-full-pipeline-refresh-design.md``.

Per epoch:

1. **Band check.** The raw LFP is re-filtered as ``LFPBandV1.make`` filtered it
   (``band_reproduction_error``). A re-filter that does not reproduce the whole
   stored band within tolerance stops the epoch: it is recorded as failed, with
   the reason and the check's values, and nothing is written. A nonzero
   ``reference_overflow_count`` is recorded, not a stop.
2. **Span and speed.** LFP rows outside the position span are dropped, as
   ``filter_ripple_lfp_time`` drops them, and ``head_speed`` is interpolated
   linearly onto the LFP times.
3. **Artifacts.** The epoch's artifact intervals are the configured artifact
   run's cores (``pinned_runs.ARTIFACT_INTERVALS_RUN``, read once when the
   run starts and recorded in its settings) padded by the one table every
   stage uses (``event_definition.artifact_masks.PADDING_S``: S by 1 s, a step with an LFP
   signature by 0.3 s, a spike-only line by 0.1 s). Their time is the artifact
   mask on the LFP times; with no artifact run configured it is empty. A
   configured run that cannot serve the epoch fails it.
4. **Tetrodes (rule R-T).** ``detection_channels`` applies
   ``ripple_tetrodes.select_ripple_tetrodes`` once, before any detector: a
   CA1 band tetrode whose ripple envelope stays low while the other tetrodes
   ripple (coupling below 1.0, over immobile samples outside the artifact
   mask) is dropped. The band, the raw LFP behind it, the electrode ids, their
   references and their groups are subset to the kept tetrodes, which every
   detector reads and among which Zugaro chooses. The rule fails the epoch
   closed, with its reason (and every tetrode's coupling, once measured)
   recorded, when the band holds two channels of one tetrode, when it would
   drop more than a third of the tetrodes, or when a tetrode's coupling is
   undefined. Reference electrodes are not band channels and are never
   dropped: a kept electrode keeps its own reference. The Kay check names the
   subset among the direct Kay's differences.
5. **Zugaro's channel.** ``best_ripple_channel`` (buzcode's
   ``bz_GetBestRippleChan``) chooses one of the kept CA1 electrodes from their
   referenced raw LFP, and ``zero_phase_bandpass`` filters it. A candidate with
   no finite sample is excluded with that reason, so it costs the others no
   samples. If the channel cannot be chosen or filtered (no channel passes the
   dead-channel guard, say), Zugaro's entry is that error.
6. **Detectors.** ``run_swr_detectors`` runs the four; Kay, Karlsson and Yu read
   the stored band. Each is given its normalization sample less the artifact
   mask's time: every sample for Kay, Karlsson and Zugaro, the immobile ones
   for Yu, whose threshold is then estimated on the masked immobile sample.
   Yu's per-channel z-score before the median still pools every valid sample,
   masked or not, as the package does. The LFP is not NaN-filled. A
   detector's error is recorded and the rest still report: the epoch is
   ``ok`` when all four succeed, ``partial`` when some do, and ``failed``
   when none does.
7. **Event filter.** ``filter_detected_events`` drops every detector's events
   that overlap the artifact mask, counted per detector in the record, and
   renumbers the rest 1..n.
8. **Yu's diagnostics**, recomputed by ``yu_diagnostics`` on the same noise
   sample: the scalars in the manifest, the histogram arrays in the epoch's
   sidecar.
9. **Kay version check** against the canonical Spyglass events
   (``RippleTimesV1``), in two comparisons.

   - ``version_only`` runs Kay at the pinned commit on Spyglass's own inputs
     (``RippleTimesV1.get_ripple_lfps_and_position_info``) with Spyglass's
     stored parameters (``RippleParameters``), so only the package version
     differs. Its events are named ``kay_spyglass_inputs``, so that an event key
     names one event across both comparisons.
   - ``version_and_inputs`` takes the direct Kay inventory, run with
     ``DETECTOR_SETTINGS["kay"]``. The record flags a mismatch between those and
     Spyglass's stored parameters, which then also separates this comparison.

   The canonical events and the version-only events are kept only inside the
   position span, by ``filter_ripple_lfp_time``'s rule, as ``load_data`` keeps
   ``SWR_event``. If Spyglass's own inputs cannot be read, the version-only
   comparison is recorded as that error under ``kay_version_check``, the epoch
   is ``partial`` with that reason, and its inventories and the other
   comparison are still written.

Each epoch writes, under ``Processed-Data/replay_detection_comparison/swr/<run_id>/``:

- ``{epoch_id}_{detector}_events.parquet``: the detector's own event table, with
  all its statistics, for each detector that succeeded;
- ``{epoch_id}_swr_observed.parquet``: where the LFP was observed, one row per
  gap-free stretch, ``scope`` ``"stored_band"`` (the band Kay, Karlsson and Yu
  read) or ``"zugaro"`` (Zugaro's filtered channel, less its filter's edges),
  with ``start_s`` and ``end_s``, the stretch's first and last sample. The
  artifact mask's time is not observed in either scope;
- ``{epoch_id}_kay_version_check.parquet``: ``kay_version_check``'s rows, with a
  ``comparison`` column, ``"version_only"`` or ``"version_and_inputs"``;
- ``{epoch_id}_yu_diagnostics.json``: every field of Yu's threshold
  diagnostics, the histogram arrays included, when Yu's threshold could be
  estimated.

An epoch's other outputs, left by an earlier run, are removed, so the folder
always matches the manifest; a failed epoch keeps none.

``manifest.json`` beside them holds the run's settings (the package commit,
every detector's settings, the Zugaro filter and channel choice) and one record
per epoch: its status and, for an epoch that ran, every detector's outcome, the
provenance, the electrodes and references, Zugaro's channel with every score,
the band check, Yu's diagnostic scalars, the sampling rates, the LFP's units and
conversion, the position span, event counts, the artifact run with the masked
seconds and each detector's dropped events, rule R-T's coupling per tetrode and
dropped electrode groups (``tetrode_selection``), the Kay check's counts, input
hashes, and each output's path and sha256. ``electrode_ids`` and
``reference_ids`` are the kept tetrodes' electrodes and their references, pair
by pair; ``tetrode_selection`` keeps every band electrode's. Only this process
writes it, atomically, after each epoch finishes. A rerun under the same run id
skips the epochs already ``ok`` unless ``--overwrite`` is given, removes the
record of each epoch it redoes before starting it, and refuses settings other
than the ones the manifest was written with. A run holds an exclusive lock on its
folder's ``.lock`` throughout, so a second run under the same run id exits at
once instead of overwriting the first one's records.

The epochs are the epoch register's analyzed ones, or with ``--pending-only``
its pending ones alone, for the incremental update after their populates
(``epochs_to_run``, read against ``get_epoch_info``), narrowed by ``--animal``,
``--date`` and ``--epoch``. An epoch the register does not analyze (no inputs, another task,
and so on: ``docs/epoch_register.md``) never reaches the runner, so the manifest
records none. The epochs run in parallel on a
dask ``LocalCluster`` of ``--n-workers`` processes, one epoch per worker at a
time, each logging to ``logs/{epoch_id}_swr.log`` under the working directory.
An epoch that fails is recorded with its error and the run goes on; the run
then exits non-zero.

Usage:
    python scripts/detection/run_swr_detection.py --animal chimi --date 20200225 \\
        --epoch 02_r1 --n-workers 1
    python scripts/detection/run_swr_detection.py --n-workers 8   # every epoch
"""

import argparse
import functools
import resource
import sys
import time as clock
import traceback
from collections.abc import Callable
from pathlib import Path

import pandas as pd
from dask.distributed import LocalCluster

from continuum_swr_replay.analysis.detection.ripple_tetrodes import (
    COUPLING_CUT,
    LOO_SMOOTHING_SIGMA_S,
    LOO_THRESHOLD_Z,
    MAXIMUM_DROPPED_FRACTION,
    REFERENCE_SPEED_CM_PER_S,
)
from continuum_swr_replay.analysis.detection.swr_detectors import (
    CHANNEL_SELECTION_BAND_HZ,
    CHANNEL_SELECTION_FILTER_ORDER,
    CHANNEL_SELECTION_RMS_WINDOW_S,
    DEAD_CHANNEL_RMS,
    DETECTOR_SETTINGS,
    SETTLING_TOLERANCE,
    ZUGARO_BAND_HZ,
    ZUGARO_FILTER_ORDER,
    ZUGARO_MAXIMUM_DURATION_S,
)
from continuum_swr_replay.analysis.detection.swr_epoch import (
    detect_swr_epoch,
    observation_table,
)
from continuum_swr_replay.analysis.detector_comparison.kay_version import (
    epoch_kay_check,
)
from continuum_swr_replay.analysis.event_definition import swr_source
from continuum_swr_replay.analysis.event_definition.artifact_masks import (
    PADDING_S,
)
from continuum_swr_replay.data_loaders.epoch_register import epochs_to_run
from continuum_swr_replay.data_loaders.lfp import (
    get_ripple_band_inputs,
    get_spyglass_kay_inputs,
    ripple_keys,
)
from continuum_swr_replay.data_loaders.position import get_epoch_position_info
from continuum_swr_replay.parameters import ROOT_DIR
from continuum_swr_replay.paths import swr_inventory_root
from continuum_swr_replay.runs.batch import (
    RunManifest,
    raise_open_file_limit,
    run_epoch_task,
    run_epochs,
    run_lock,
)
from continuum_swr_replay.runs.cli import (
    add_epoch_filters,
    add_run_id_argument,
    filter_epoch_info,
)
from continuum_swr_replay.runs.io import (
    json_ready,
    replace_outputs,
)
from continuum_swr_replay.runs.provenance import produced_by, provenance_record
from continuum_swr_replay.runs.provenance import run_id as run_id_of

PRODUCED_BY = produced_by(__file__)
DESIGN_SPEC = "docs/design/2026-10-03-full-pipeline-refresh-design.md"


def output_paths(identifier: str, output_dir: Path) -> dict[str, Path]:
    """Every file an epoch can write, keyed by detector or table name."""
    paths = swr_source.swr_inventory_paths(identifier, output_dir, DETECTOR_SETTINGS)
    paths["kay_version_check"] = output_dir / f"{identifier}_kay_version_check.parquet"
    paths["yu_diagnostics"] = output_dir / f"{identifier}_yu_diagnostics.json"
    return paths


def canonical_kay_events(nwb_file_name: str, epoch_name: str) -> pd.DataFrame:
    """The canonical Spyglass Kay events: ``RippleTimesV1``'s, read only.

    Restricted by ``ripple_keys``, as ``get_ripple`` reads them; one row of
    ``RippleTimesV1`` must match.
    """
    from spyglass.ripple.v1 import RippleTimesV1

    ripple_key, _ = ripple_keys(nwb_file_name, epoch_name)
    return (RippleTimesV1 & ripple_key).fetch1_dataframe()


def spyglass_kay_inputs(
    nwb_file_name: str, epoch_name: str
) -> tuple[pd.Series, pd.DataFrame, float, dict]:
    """The inputs and parameters ``RippleTimesV1.make`` gave Kay for the
    canonical events, read only, as ``make`` reads them.

    ``get_spyglass_kay_inputs``: ``RippleTimesV1.get_ripple_lfps_and_position_info``'s
    steps on the epoch's full ``RippleTimesV1`` key, with the position read
    from the source its merge entry names, as ``load_data`` reads it (Spyglass's
    own read refuses j1620210710's two entries held in two parts), and that
    key's ``RippleParameters`` row.

    Returns
    -------
    speed : pd.Series
        Head speed in cm/s, interpolated onto the LFP times.
    ripple_lfps : pd.DataFrame, shape (n_time, n_channels)
        The stored ripple band, indexed by time in seconds.
    sampling_frequency : float
        The band's nominal rate in Hz.
    ripple_param_dict : dict
        The stored parameters: ``speed_name``, ``ripple_detection_algorithm``
        and ``ripple_detection_params``.
    """
    return get_spyglass_kay_inputs(nwb_file_name, epoch_name)


def _detect(
    nwb_file_name: str,
    epoch_name: str,
    *,
    run_id: str,
    artifact_dir: Path | None,
    fetch_inputs: Callable,
    fetch_position: Callable,
    fetch_canonical_kay: Callable,
    fetch_spyglass_kay_inputs: Callable,
    fir_filter: Callable | None,
) -> tuple[dict, dict[str, pd.DataFrame | dict]]:
    """One epoch's record, and the outputs to write (none for a failed epoch):
    tables by name, and the Yu sidecar's content.

    The detection (``swr_epoch.detect_swr_epoch``), then the Kay version check
    (``kay_version.epoch_kay_check``), then the tables, stamped with the run.
    """
    record, detected = detect_swr_epoch(
        nwb_file_name,
        epoch_name,
        artifact_dir=artifact_dir,
        fetch_inputs=fetch_inputs,
        fetch_position=fetch_position,
        fir_filter=fir_filter,
    )
    if not detected:  # the epoch stopped, with nothing to write
        return record, {}
    results = detected["results"]
    kay_check = epoch_kay_check(
        record,
        nwb_file_name,
        epoch_name,
        run_id=run_id,
        artifact_dir=artifact_dir,
        span_s=detected["span_s"],
        position_time=detected["position_time"],
        head_speed=detected["head_speed"],
        results=results,
        succeeded=detected["succeeded"],
        channels=detected["channels"],
        fetch_canonical_kay=fetch_canonical_kay,
        fetch_spyglass_kay_inputs=fetch_spyglass_kay_inputs,
    )
    yu = detected["yu"]

    frames = {
        name: events
        for name, events in results.items()
        if isinstance(events, pd.DataFrame)
    }
    frames["swr_observed"] = observation_table(
        detected["time"],
        detected["ripple_band"],
        detected["zugaro_lfp"],
        detected["unobserved"],
    )
    if kay_check is not None:
        frames["kay_version_check"] = kay_check
    stamp = {
        "produced_by": PRODUCED_BY,
        "run_id": run_id,
        "epoch_id": swr_source.swr_epoch_id(nwb_file_name, epoch_name),
        "commit": record["provenance"]["commit"],
    }
    for frame in frames.values():
        frame.attrs = frame.attrs | stamp
    tables: dict[str, pd.DataFrame | dict] = dict(frames)
    if "error" not in yu:
        tables["yu_diagnostics"] = stamp | {"yu_diagnostics": yu}
    return record, tables


def run_epoch(
    nwb_file_name: str,
    epoch_name: str,
    *,
    output_dir: Path,
    fetch_inputs: Callable = get_ripple_band_inputs,
    fetch_position: Callable = get_epoch_position_info,
    fetch_canonical_kay: Callable = canonical_kay_events,
    fetch_spyglass_kay_inputs: Callable = spyglass_kay_inputs,
    fir_filter: Callable | None = None,
    run_id: str | None = None,
    artifact_dir: Path | None = None,
) -> dict:
    """Run the four detectors and the checks on one epoch, and write the outputs.

    Parameters
    ----------
    nwb_file_name, epoch_name : str
        The epoch, such as ``"chimi20200225_.nwb"`` and ``"02_r1"``.
    output_dir : Path
        The run's folder, where the outputs are written.
    fetch_inputs : Callable, optional
        ``(nwb_file_name, epoch_name) -> RippleBandInputs``, as
        ``get_ripple_band_inputs`` returns them.
    fetch_position : Callable, optional
        ``(nwb_file_name, epoch_name) -> PositionInfoDict``, whose
        ``position_info`` gives the span and ``head_speed``.
    fetch_canonical_kay : Callable, optional
        ``(nwb_file_name, epoch_name) -> pd.DataFrame`` of canonical events.
    fetch_spyglass_kay_inputs : Callable, optional
        ``(nwb_file_name, epoch_name) -> (speed, ripple_lfps,
        sampling_frequency, ripple_param_dict)``, as ``spyglass_kay_inputs``
        returns them.
    fir_filter : Callable, optional
        The band check's filter, passed to ``band_reproduction_error``; None
        is Spyglass's own ``FirFilterParameters().filter_data``.
    run_id : str, optional
        Recorded on the Kay check's events; default ``output_dir.name``.
    artifact_dir : Path, optional
        The artifact run folder whose cores, padded by ``PADDING_S``, are the
        epoch's artifact mask; None masks nothing. ``run`` passes the
        SWR source's configured run.

    Returns
    -------
    dict
        The epoch's manifest record, in strict JSON types. ``status`` is
        ``"failed"`` with
        ``reason`` and ``band_check`` when the band check fails, with
        ``reason`` and every detector's error when all four fail, or with
        ``error`` (and ``traceback``) for any other exception; else ``"ok"``
        or ``"partial"``, with every field the module docstring lists.
    """
    started = clock.perf_counter()
    identifier = swr_source.swr_epoch_id(nwb_file_name, epoch_name)
    try:
        record, tables = _detect(
            nwb_file_name,
            epoch_name,
            run_id=output_dir.name if run_id is None else run_id,
            artifact_dir=artifact_dir,
            fetch_inputs=fetch_inputs,
            fetch_position=fetch_position,
            fetch_canonical_kay=fetch_canonical_kay,
            fetch_spyglass_kay_inputs=fetch_spyglass_kay_inputs,
            fir_filter=fir_filter,
        )
        record["outputs"] = replace_outputs(
            output_paths(identifier, output_dir), tables
        )
    except Exception as error:  # recorded; the run goes on
        replace_outputs(output_paths(identifier, output_dir), {})
        record = {
            "status": "failed",
            "error": repr(error),
            "traceback": traceback.format_exc(),
        }
    record["wall_clock_s"] = clock.perf_counter() - started
    # the worker process's peak resident set over its whole life so far, so
    # every epoch it ran before counts too (ru_maxrss is in KiB on Linux)
    record["worker_peak_rss_gib"] = (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    )
    ready: dict = json_ready(record)
    return ready


def summary(record: dict) -> str:
    """One epoch's outcome, as the logs and the console report it."""
    status = record["status"]
    if "n_events" not in record:
        return f"{status}: {record.get('reason') or record.get('error')}"
    events = ", ".join(
        f"{name} {'error' if n is None else n}"
        for name, n in record["n_events"].items()
    )
    band = record["band_check"]
    parts = [
        f"{status}: events {events}",
        f"band check {band['max_abs_difference']} (tolerance {band['tolerance']}, "
        f"{band['reference_overflow_count']} overflows)",
        f"Zugaro channel {record['zugaro_channel']['electrode_id']}",
    ]
    checks = record.get("kay_version_check", {}).get("counts")
    if checks:  # none when neither comparison could run
        parts.append(
            "Kay check "
            + " | ".join(
                f"{comparison}: "
                + ", ".join(
                    f"{detector} {counts['all']}"
                    for detector, counts in detectors.items()
                )
                for comparison, detectors in checks.items()
            )
        )
    if "reason" in record:
        parts.append(record["reason"])
    parts.append(
        f"{record['wall_clock_s']:.0f} s, worker peak RSS "
        f"{record['worker_peak_rss_gib']:.1f} GiB"
    )
    return "; ".join(parts)


def _run_epoch_logged(
    nwb_file_name: str, epoch_name: str, run_epoch_kwargs: dict, log_directory: Path
) -> dict:
    """One dask task: ``run_epoch``, logged to ``logs/{epoch_id}_swr.log``; the
    NWB files Spyglass opened for it are closed when it ends, pass or fail
    (``runs.batch.run_epoch_task``).

    A module function, so dask sends it by reference and it reads ``run_epoch``
    when it runs.
    """
    return run_epoch_task(
        nwb_file_name,
        epoch_name,
        run_epoch_kwargs,
        log_directory,
        tag="swr",
        run_epoch=run_epoch,
        describe=summary,
        epoch_id=swr_source.swr_epoch_id,
        log_provenance=True,
    )


def run_settings(provenance: dict, artifact_run_id: str | None) -> dict:
    """What every epoch of a run shares; a rerun under its run id must match.

    Parameters
    ----------
    provenance : dict
        ``provenance_record``'s, for the ``ripple_detection`` commit.
    artifact_run_id : str or None
        The artifact run whose mask every epoch gets; None for none.
    """
    settings: dict = json_ready(
        {
            "ripple_detection_commit": provenance["ripple_detection_commit"],
            "artifacts": {
                "run_id": artifact_run_id,
                "padding_s": PADDING_S,
            },
            "detectors": DETECTOR_SETTINGS,
            "tetrode_selection": {
                "rule": "R-T",
                "coupling_cut": COUPLING_CUT,
                "loo_threshold_z": LOO_THRESHOLD_Z,
                "loo_smoothing_sigma_s": LOO_SMOOTHING_SIGMA_S,
                "reference_speed_cm_per_s": REFERENCE_SPEED_CM_PER_S,
                "maximum_dropped_fraction": str(MAXIMUM_DROPPED_FRACTION),
            },
            "zugaro": {
                "filter": "Butterworth band-pass, second-order sections, forward "
                "and backward (sosfiltfilt) over each gap-free stretch, padded "
                "(odd) and edge-excluded by its settling length",
                "band_hz": ZUGARO_BAND_HZ,
                "order": ZUGARO_FILTER_ORDER,
                "settling_tolerance": SETTLING_TOLERANCE,
                "maximum_duration_s": ZUGARO_MAXIMUM_DURATION_S,
            },
            "channel_selection": {
                "rule": "buzcode bz_GetBestRippleChan (0969ddf): mean / median "
                "of a centered moving RMS; the highest wins, a tie goes to the "
                "lowest electrode id",
                "band_hz": CHANNEL_SELECTION_BAND_HZ,
                "order": CHANNEL_SELECTION_FILTER_ORDER,
                "rms_window_s": CHANNEL_SELECTION_RMS_WINDOW_S,
                "dead_channel_rms": DEAD_CHANNEL_RMS,
            },
            "speed": "head_speed of get_epoch_position_info, interpolated "
            "linearly onto the LFP times; LFP outside the position span dropped",
        }
    )
    return settings


def build_parser() -> argparse.ArgumentParser:
    """The command line; its defaults are read when it is built."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_epoch_filters(parser)
    parser.add_argument(
        "--pending-only",
        action="store_true",
        help="Run only the epochs the epoch register holds pending a Spyglass "
        "populate, after their populates, instead of its analyzed epochs.",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Redo epochs already written."
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=8,
        help="Dask worker processes, each running one epoch at a time (default 8).",
    )
    add_run_id_argument(
        parser,
        help="The run's folder under --output-root: letters, digits, '.', '_' "
        "and '-'. Defaults to the first 12 characters of git rev-parse HEAD, "
        "with -dirty when tracked files have uncommitted changes.",
    )
    # Where the run folders go: where the paper's SWR source reads them.
    parser.add_argument("--output-root", type=Path, default=swr_inventory_root())
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    # before the cluster starts: its worker processes inherit this limit
    old_soft, new_soft = raise_open_file_limit()
    print(f"open-file soft limit {old_soft} -> {new_soft}", flush=True)
    provenance = provenance_record(ROOT_DIR)
    run_id = run_id_of(provenance, args.run_id)
    output_dir = args.output_root / run_id
    with run_lock(output_dir):
        run(args, provenance, output_dir)


def run(args: argparse.Namespace, provenance: dict, output_dir: Path) -> None:
    """``main``'s run, under the run folder's lock.

    Parameters
    ----------
    args : argparse.Namespace
        ``main``'s arguments.
    provenance : dict
        ``provenance_record``'s, for the settings.
    output_dir : Path
        The run's folder, named for its run id.
    """
    run_id = output_dir.name
    # read once, here: the workers are other processes, and every epoch of the
    # run must be masked by the same artifact run
    artifact_dir = swr_source.artifact_intervals_dir()
    settings = run_settings(
        provenance, None if artifact_dir is None else artifact_dir.name
    )
    selected = epochs_to_run(args.pending_only)
    epochs = list(
        dict.fromkeys(
            filter_epoch_info(
                selected, animal=args.animal, date=args.date, epoch=args.epoch
            ).index
        )
    )
    if not epochs:
        sys.exit("No epochs match --animal, --date and --epoch.")

    manifest_path = output_dir / "manifest.json"
    manifest = RunManifest.resume(
        manifest_path,
        {
            "produced_by": PRODUCED_BY,
            "run_id": run_id,
            "design_spec": DESIGN_SPEC,
            "settings": settings,
        },
    )
    by_identifier = {
        swr_source.swr_epoch_id(nwb_file_name, epoch_name): (nwb_file_name, epoch_name)
        for nwb_file_name, epoch_name in epochs
    }
    to_run = [
        by_identifier[identifier]
        for identifier in manifest.to_redo(by_identifier, args.overwrite)
    ]
    manifest.write()
    print(
        f"{len(to_run)} epochs to run on {args.n_workers} worker processes, each "
        f"logging to {Path.cwd() / 'logs' / '<epoch_id>_swr.log'}",
        flush=True,
    )

    # the cluster is made only when there is an epoch to run
    cluster_factory = functools.partial(
        LocalCluster, n_workers=args.n_workers, processes=True, threads_per_worker=1
    )
    failed = []
    run_epoch_kwargs = {
        "output_dir": output_dir,
        "run_id": run_id,
        "artifact_dir": artifact_dir,
    }
    # the workers only return records: this process alone writes the manifest
    log_directory = Path.cwd() / "logs"
    tasks = {
        swr_source.swr_epoch_id(nwb_file_name, epoch_name): (
            nwb_file_name,
            epoch_name,
            run_epoch_kwargs,
            log_directory,
        )
        for nwb_file_name, epoch_name in to_run
    }
    for number, (identifier, record) in enumerate(
        run_epochs(tasks, _run_epoch_logged, cluster_factory, key_prefix="swr"),
        start=1,
    ):
        manifest.records[identifier] = record
        print(f"[{number}/{len(to_run)}] {identifier}: {summary(record)}", flush=True)
        if record["status"] == "failed":
            failed.append(identifier)
        manifest.write()
    print(f"manifest -> {manifest_path}", flush=True)
    if failed:
        sys.exit(
            f"{len(failed)} epochs failed: {', '.join(failed)}; see {manifest_path}"
        )


if __name__ == "__main__":
    main()
