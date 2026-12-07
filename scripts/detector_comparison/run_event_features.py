#!/usr/bin/env python
"""Event features of every compared event, one epoch per task.

Reads the comparison runner's stored tables (``run_inventory_comparison.py``,
``--inventory-run-id``) and the memoryless run its manifest names, and reads
every compared event of the nine inventories on the decode grid by one rule.
No baseline windows are drawn: the lead dropped the baseline comparison from
this stage (2026-10-18), since windows matched on duration and location but
not on spike count measured engagement more than evidence. Design:
``docs/design/replay_detection_comparison/04-event-features.md``.

Per epoch:

1. **Decode.** The epoch is refused, and writes nothing, unless the decode's
   sha256 is the one the comparison run recorded for it. The frame is read
   through the SWR source, and its grid must step by the comparison's
   ``DECODE_SAMPLE_S`` (the median step; ``inventory_run.speed_trace``).
2. **Memberships.** The pairwise memberships are rebuilt from
   the stored tables and the frame's still time (``rebuild_matches``); the
   epoch fails unless they reproduce the stored ``directional`` and ``cells``
   exactly. The populations follow (``population_rows``).
3. **Marks.** The decode's marks (``decode_marks``, from the memoryless
   runner's cache), refused unless every mark of the encoding model is among
   them (``check_marks_match_encoding``). When the memoryless run observed
   the epoch, the epoch is refused, and writes nothing, unless the decode's
   detector, the decode and the marks have the sha256 that run recorded.
4. **Evidence.** The spike evidence is computed on every row of the compared
   events (``epoch_row_evidence``), the rows a scored interval holds; every
   scored interval's rows are checked to be among them.
5. **Features** of every compared event: rows, engagement, LFP and MUA
   (``interval_features``), evidence (``interval_evidence``), the stop holding
   the onset (``stop_context``), the state-space posterior (``ss_features``),
   the memoryless windows (``ms_features``) and the neighbor gaps.
6. **Rejection stages** of every state-space event against each memoryless
   cohort (``rejection_stages``).

An epoch the memoryless run has no record for has every ``ms_*`` feature
missing, its memberships against the memoryless inventories ``unknown`` (as
stored) and every rejection stage ``unknown``.

Each epoch writes, under
``Processed-Data/replay_detection_comparison/event_features/<run_id>/`` (the
run id is the first 12 characters of the commit, with ``-dirty`` when tracked
files have uncommitted changes), one set of
``{epoch_id}_<table>.parquet``, one per table of ``feature_run.TABLE_DTYPES``:
``features`` (``feature_run.FEATURE_DTYPES``), ``pair_membership`` (the rebuilt
``event_matches``) and ``rejection``. Every table is made before any is
written, and a failed epoch keeps none. ``manifest.json`` beside them holds the
run's settings (the input runs, the stop table, the grid and evidence rules,
tracking confidence recorded as unavailable) and one record per epoch:
its status, the decode's and the marks' sha256, the counts, the outputs, its
wall clock, the share of it spent computing the evidence, and the worker's
peak RSS. Only the main process writes it, atomically, after each epoch. A
rerun skips the epochs already ``ok`` unless ``--overwrite`` is given, and
refuses settings other than the ones the manifest was written with. A run
whose SWR source (its SWR and artifact runs, and the source's name) is not the
one the comparison read is refused before any epoch, and so is a comparison of
a Carey run made by another rule than the current one
(``swr_detectors.carey_rule_problem``); the rule is recorded in the settings.

The epochs are the epoch register's analyzed ones, narrowed by ``--animal``,
``--date`` and ``--epoch``, or the one ``--epoch-id``, run on a dask
``LocalCluster`` of ``--n-workers`` processes, one epoch at a time each, each
logging to ``logs/{epoch_id}_event_features.log`` under the working directory.
The device is the environment's: ``JAX_PLATFORMS`` (``cpu`` when unset, set so in
``main``) and ``CUDA_VISIBLE_DEVICES``. The BLAS and OpenMP thread counts are 1 in every
worker (dask's nanny sets them; this process sets them too when unset); JAX's
CPU threads follow the process's CPU affinity, so pin the run with
``taskset``.

The memoryless detector is a documented adaptation whose clusterless null was
not separately validated; the lead dropped the Phase 2 pilot checks (2026-10-28).

Usage:
    JAX_PLATFORMS=cpu taskset -c 56-71 python scripts/detector_comparison/run_event_features.py \\
        --inventory-run-id afeb897d850f --epoch-id chimi20200225_02_r1_HPC \\
        --n-workers 1
"""

import os

from continuum_swr_replay.runs.threads import pin_blas_threads

pin_blas_threads()

import argparse  # noqa: E402
import functools  # noqa: E402
import inspect  # noqa: E402
import logging  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time as clock  # noqa: E402
import traceback  # noqa: E402
from collections.abc import Mapping  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

from dask.distributed import LocalCluster  # noqa: E402

from continuum_swr_replay import pinned_runs  # noqa: E402
from continuum_swr_replay.analysis.constants import REMOTE_CM  # noqa: E402
from continuum_swr_replay.analysis.detection.detection_inputs import (  # noqa: E402
    MARKS_RULE,
)
from continuum_swr_replay.analysis.detection.swr_detectors import (  # noqa: E402
    carey_rule_problem,
)
from continuum_swr_replay.analysis.detector_comparison import (  # noqa: E402
    inventory_run,
)
from continuum_swr_replay.analysis.detector_comparison.evidence import (  # noqa: E402
    BLOCK_ROWS,
)
from continuum_swr_replay.analysis.detector_comparison.feature_epoch import (  # noqa: E402
    EpochRefused,
    epoch_tables,
)
from continuum_swr_replay.analysis.detector_comparison.feature_run import (  # noqa: E402
    output_paths,
)
from continuum_swr_replay.analysis.detector_comparison.features import (  # noqa: E402
    DURATION_STRATA_S,
    DURATION_STRATUM_LABELS,
)
from continuum_swr_replay.analysis.detector_comparison.recount import (  # noqa: E402
    FRAGMENT_GAPS_S,
)
from continuum_swr_replay.analysis.detector_comparison.selection import (  # noqa: E402
    REJECTION_COHORTS,
)
from continuum_swr_replay.analysis.event_definition import (  # noqa: E402
    swr_source,
)
from continuum_swr_replay.decoding.identifiers import (  # noqa: E402
    parse_epoch_identifier,
)
from continuum_swr_replay.parameters import (  # noqa: E402
    DECODE_SAMPLE_S,
    DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC,
    DEFAULT_NON_LOCAL_THRESHOLD,
)
from continuum_swr_replay.paths import (  # noqa: E402
    event_features_root,
    inventory_comparison_root,
    memoryless_root,
    processed_data_dir,
    repository_root,
    table_path,
)
from continuum_swr_replay.runs.batch import (  # noqa: E402
    RunManifest,
    raise_open_file_limit,
    run_epoch_logged,
    run_epochs_on_cluster,
    run_lock,
)
from continuum_swr_replay.runs.cli import (  # noqa: E402
    add_epoch_filters,
    add_run_id_argument,
    select_analyzed_epochs,
)
from continuum_swr_replay.runs.device import default_jax_platforms  # noqa: E402
from continuum_swr_replay.runs.io import (  # noqa: E402
    json_ready,
    ok_epochs,
    read_manifest,
    replace_outputs,
    sha256_file,
)
from continuum_swr_replay.runs.provenance import (  # noqa: E402
    produced_by,
    provenance_record,
)
from continuum_swr_replay.runs.provenance import (  # noqa: E402
    run_id as run_id_of,
)

PRODUCED_BY = produced_by(__file__)
DESIGN_SPEC = "docs/design/replay_detection_comparison/04-event-features.md"

GRID_RULE = (
    "every interval is read on the decode grid: its rows are the samples t with "
    "event_start_s <= t <= event_end_s, and row k holds the spikes with "
    "t_k <= s < t_{k+1}; the grid's last sample holds no such span and is never "
    "a row, so an interval holding only it has no row"
)
TRACKING_CONFIDENCE = (
    "unavailable: the decode frame carries no tracking confidence, so no "
    "feature reads one"
)
EVIDENCE_LIKELIHOOD = (
    "predict_clusterless_kde_log_likelihood, is_local=False, on the decode's "
    "saved encoding model; the rows of the compared events"
)


def run_epoch(
    nwb_file_name: str,
    epoch_name: str,
    *,
    output_dir: Path,
    inventory_dir: Path,
    memoryless_dir: Path,
    decode_sha256: Mapping[str, str],
    stop_table: Path,
    provenance: Mapping[str, Any],
) -> dict:
    """Read one epoch's features and write its tables.

    Parameters
    ----------
    nwb_file_name, epoch_name : str
        The epoch, such as ``"chimi20200225_.nwb"`` and ``"02_r1"``.
    output_dir : Path
        The run's folder.
    inventory_dir, memoryless_dir : Path
        The comparison run's folder and the memoryless run's.
    decode_sha256 : mapping
        Epoch id -> the decode's sha256 the comparison recorded, for its
        ``ok`` epochs.
    stop_table : Path
        The stop table.
    provenance : mapping
        ``provenance_record``'s, whose ``commit`` stamps the tables.

    Returns
    -------
    dict
        The epoch's manifest record, in strict JSON types: ``status`` ``"ok"``,
        or ``"failed"`` with a ``reason`` (the decode is not the comparison's,
        the comparison has no ``ok`` record of the epoch, or the inputs are
        not the memoryless run's) or the ``error`` and its ``traceback``,
        with the decode's ``path`` and ``sha256`` once read. A failed epoch's
        outputs are removed.
    """
    started = clock.perf_counter()
    identifier = swr_source.swr_epoch_id(nwb_file_name, epoch_name)
    stamp = {
        "produced_by": PRODUCED_BY,
        "run_id": output_dir.name,
        "epoch_id": identifier,
        "commit": str(provenance["commit"]),
    }
    record: dict[str, Any] = {}
    try:
        if identifier not in decode_sha256:
            raise EpochRefused(
                f"Comparison run {inventory_dir.name} has no ok record of the epoch."
            )
        path = inventory_run.decode_path(identifier)
        record["decode"] = {"path": str(path), "sha256": sha256_file(path)}
        if record["decode"]["sha256"] != decode_sha256[identifier]:
            raise EpochRefused(
                f"The decode's sha256 {record['decode']['sha256'][:12]} is not the "
                f"{decode_sha256[identifier][:12]} comparison run "
                f"{inventory_dir.name} recorded: its tables are not of this decode."
            )
        found, tables = epoch_tables(
            identifier,
            inventory_dir=inventory_dir,
            memoryless_dir=memoryless_dir,
            stop_table=stop_table,
            decode_sha256=record["decode"]["sha256"],
        )
        record |= {"status": "ok", **found}
        record["outputs"] = replace_outputs(
            output_paths(identifier, output_dir),
            inventory_run.stamped_tables(tables, stamp),
        )
    except EpochRefused as refused:
        replace_outputs(output_paths(identifier, output_dir), {})
        record = _failed(record, reason=str(refused))
    except Exception as error:  # recorded; the run goes on
        replace_outputs(output_paths(identifier, output_dir), {})
        record = _failed(record, error=repr(error), traceback=traceback.format_exc())
    record["provenance"] = dict(provenance)
    record["wall_clock_s"] = clock.perf_counter() - started
    if "likelihood_s" in record:
        record["likelihood_share"] = record["likelihood_s"] / record["wall_clock_s"]
    # the worker's peak resident set over its life so far (KiB on Linux)
    record["worker_peak_rss_gib"] = (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    )
    ready: dict = json_ready(record)
    return ready


def _failed(record: Mapping[str, Any], **why: str) -> dict[str, Any]:
    """A failed epoch's record: the decode it read, if any, and why it failed;
    nothing of the ok record it may have nearly been."""
    kept = {name: record[name] for name in ("decode",) if name in record}
    return {**kept, "status": "failed", **why}


def summary(record: dict) -> str:
    """One epoch's outcome, as the logs and the console report it."""
    if record["status"] != "ok":
        return f"{record['status']}: {record.get('reason') or record.get('error')}"
    counts = record["counts"]
    unscorable = counts["unscorable"] or "none"
    return (
        f"ok: events {counts['events']}; unscorable {unscorable}; "
        f"{record['wall_clock_s']:.0f} s, "
        f"{100 * record['likelihood_share']:.0f} % in the likelihood, worker "
        f"peak RSS {record['worker_peak_rss_gib']:.1f} GiB"
    )


def _run_epoch_logged(
    nwb_file_name: str, epoch_name: str, run_epoch_kwargs: dict, log_directory: Path
) -> dict:
    """One dask task: ``run_epoch``, logged to
    ``logs/{epoch_id}_event_features.log``.

    When the epoch ends, pass or fail, the NWB files Spyglass opened for it
    (a marks cache miss reads Spyglass) are closed (``release_nwb_files``).
    """
    identifier = swr_source.swr_epoch_id(nwb_file_name, epoch_name)
    log_name = f"{identifier}_event_features"
    record = run_epoch_logged(
        lambda log: run_epoch(nwb_file_name, epoch_name, **run_epoch_kwargs),
        log_name=log_name,
        log_path=log_directory / f"{log_name}.log",
        start=f"{identifier}: run {run_epoch_kwargs['output_dir']}",
        describe=summary,
        log_provenance=True,
    )
    if record["status"] != "failed":
        logging.getLogger(log_name).info(
            "likelihood %.1f s of %.1f s (%.1f %%)",
            record["likelihood_s"],
            record["wall_clock_s"],
            100 * record["likelihood_share"],
        )
    return record


def run_settings(inventory_run_id: str, inventory: Mapping[str, Any]) -> dict:
    """What every epoch of a run shares; a rerun under its run id must match.

    Parameters
    ----------
    inventory_run_id : str
    inventory : mapping
        The comparison run's manifest.
    """
    from non_local_detector.likelihoods.clusterless_kde import (
        predict_clusterless_kde_log_likelihood,
    )

    block_size = (
        inspect.signature(predict_clusterless_kde_log_likelihood)
        .parameters["block_size"]
        .default
    )
    settings: dict = json_ready(
        {
            "input_runs": {
                "inventory": inventory_run_id,
                **inventory["settings"]["input_runs"],
            },
            "swr_source": swr_source.swr_source_name(),
            # the Carey rule of the comparison's Carey run, checked when the run
            # starts; readers of this run compare it with the current rule
            "carey_rule": inventory["settings"]["carey_rule"],
            # relative, so a worktree whose Processed-Data links to the same
            # folder records the same settings
            "stop_table": {
                "path": str(table_path("stop_table").relative_to(processed_data_dir())),
                "sha256": sha256_file(table_path("stop_table")),
            },
            "decode": inventory_run.decode_path("{epoch_id}").name
            + ", read through the SWR source; its sha256 the comparison's",
            "marks_rule": MARKS_RULE,
            "grid": {
                "rule": GRID_RULE,
                "sample_interval_s": DECODE_SAMPLE_S,
            },
            "evidence": {
                "likelihood": EVIDENCE_LIKELIHOOD,
                "remote_cm": REMOTE_CM,
                "block_rows": BLOCK_ROWS,
                # encoding_inputs passes none, so the library's default is used
                "library_block_size": block_size,
            },
            "speed": {
                "threshold_cm_per_s": DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC,
                "max_gap_s": inventory_run.MAX_GAP_S,
            },
            "non_local_threshold": DEFAULT_NON_LOCAL_THRESHOLD,
            "near_s": max(FRAGMENT_GAPS_S),
            "duration_strata": {
                "bounds_s": DURATION_STRATA_S,
                "labels": DURATION_STRATUM_LABELS,
            },
            "rejection_cohorts": REJECTION_COHORTS,
            "tracking_confidence": TRACKING_CONFIDENCE,
            "jax_platforms": os.environ.get("JAX_PLATFORMS"),
            "peak_rss": "worker_peak_rss_gib: the worker's peak so far, cumulative "
            "over the epochs it ran before",
        }
    )
    return settings


def main(argv: list[str] | None = None) -> None:
    # the environment's device, the CPU when unset; the workers inherit it
    default_jax_platforms("cpu")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_run_id_argument(
        parser,
        "--inventory-run-id",
        required=True,
        help="The comparison run folder's name, such as afeb897d850f.",
    )
    add_epoch_filters(parser, epoch_id=True)
    parser.add_argument(
        "--n-workers",
        type=int,
        default=1,
        help="Dask worker processes, each running one epoch at a time (default 1).",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Redo epochs already written."
    )
    args = parser.parse_args(argv)
    if args.epoch_id is not None and any(
        value is not None for value in (args.animal, args.date, args.epoch)
    ):
        parser.error("--epoch-id names one epoch; drop --animal, --date and --epoch.")

    # before the cluster starts: its worker processes inherit this limit
    raise_open_file_limit()
    provenance = provenance_record(repository_root())
    run_id = run_id_of(provenance, None)
    output_dir = event_features_root() / run_id
    with run_lock(output_dir):
        run(args, provenance, output_dir)


def run(args: argparse.Namespace, provenance: dict, output_dir: Path) -> None:
    """``main``'s run, under the run folder's lock."""
    # where the comparison runs are
    inventory_dir = inventory_comparison_root() / args.inventory_run_id
    inventory_manifest = inventory_dir / "manifest.json"
    if not inventory_manifest.exists():
        sys.exit(f"--inventory-run-id: no run manifest at {inventory_manifest}.")
    inventory = read_manifest(inventory_dir)
    input_runs = inventory["settings"]["input_runs"]
    current = {
        "swr": pinned_runs.SWR_INVENTORY_RUN,
        "artifacts": pinned_runs.ARTIFACT_INTERVALS_RUN,
    }
    if {name: input_runs[name] for name in current} != current:
        sys.exit(
            f"Comparison run {args.inventory_run_id} read SWR run "
            f"{input_runs['swr']} and artifact run {input_runs['artifacts']}; the "
            f"SWR source is {current['swr']} and {current['artifacts']}."
        )
    carey_problem = carey_rule_problem(inventory["settings"].get("carey_rule", {}))
    if carey_problem is not None:
        sys.exit(
            f"Comparison run {args.inventory_run_id} read a Carey run made by another "
            f"rule: {carey_problem}"
        )
    if inventory["settings"]["swr_source"] != swr_source.swr_source_name():
        sys.exit(
            f"Comparison run {args.inventory_run_id} read SWR source "
            f"{inventory['settings']['swr_source']}; the SWR source is "
            f"{swr_source.swr_source_name()}."
        )
    memoryless_dir = memoryless_root() / input_runs["memoryless"]
    if not (memoryless_dir / "manifest.json").exists():
        sys.exit(f"No memoryless run manifest at {memoryless_dir}.")
    settings = run_settings(args.inventory_run_id, inventory)
    epochs = select_analyzed_epochs(args)
    if not epochs:
        sys.exit("No analyzed epochs match --animal, --date and --epoch.")

    manifest_path = output_dir / "manifest.json"
    manifest = RunManifest.resume(
        manifest_path,
        {
            "produced_by": PRODUCED_BY,
            "run_id": output_dir.name,
            "design_spec": DESIGN_SPEC,
            "settings": settings,
        },
        hint="Commit, and run under the new commit.",
    )
    # the workers only return records: this process alone writes the manifest
    run_epochs_on_cluster(
        manifest,
        {
            identifier: (key.nwb_file_name, key.epoch_name)
            for identifier, key in zip(
                epochs, map(parse_epoch_identifier, epochs), strict=True
            )
        },
        overwrite=args.overwrite,
        n_workers=args.n_workers,
        cluster_factory=functools.partial(
            LocalCluster, n_workers=args.n_workers, processes=True, threads_per_worker=1
        ),
        task=_run_epoch_logged,
        run_epoch_kwargs={
            "output_dir": output_dir,
            "inventory_dir": inventory_dir,
            "memoryless_dir": memoryless_dir,
            "decode_sha256": {
                identifier: inventory["epochs"][identifier]["decode"]["sha256"]
                for identifier in ok_epochs(inventory)
            },
            "stop_table": table_path("stop_table"),
            "provenance": provenance,
        },
        log_tag="event_features",
        key_prefix="event-features",
        describe=summary,
    )


if __name__ == "__main__":
    main()
