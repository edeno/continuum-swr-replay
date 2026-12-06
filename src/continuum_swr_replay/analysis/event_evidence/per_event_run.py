"""What the per-event runners share: their arguments, the canonical event table,
their input records, an epoch's decode inputs, the CPU and GPU worker pools,
and the epoch loop that writes each epoch's record and gathers the run's
manifest (``runs.epoch_records``).

Used by ``measure_event_participation.py``, ``score_event_likelihood_advantage.py``,
``score_tetrode_holdout.py``, ``score_nonlocal_restriction.py``,
``measure_bin_facts.py``, ``sum_nonlocal_restriction_windows.py`` and
``detect_heldout_events.py`` (``scripts/event_evidence/``) and
``scripts/event_properties/measure_content_place_rate.py``. Importing it sets
no log format: each script's ``main`` and each spawned worker call
:func:`configure_logging`.
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from continuum_swr_replay.data_loaders.epoch_register import analyzed_epoch_ids
from continuum_swr_replay.decoding.files import DecodePaths, decode_paths
from continuum_swr_replay.paths import (
    EVENT_BIN_FACTS_DIR,
    EVENT_NONLOCAL_RESTRICTION_DIR,
    EVENT_PARTICIPATION_DIR,
    PARTICIPATION_NAME,
    processed_data_dir,
    replay_content_dir,
    table_path,
)
from continuum_swr_replay.runs.batch import lost_epoch_record
from continuum_swr_replay.runs.epoch_records import (
    MANIFEST,
    epochs_to_run,
    gather_manifest,
    read_record,
    write_record,
)
from continuum_swr_replay.runs.io import (
    array_sha256,
    files_sha256,
    ok_table_paths,
    remove_unanalyzed_epoch_files,
    requested_analyzed,
    sha256_file,
)

WINDOW_EVENT_COLUMNS = ["event_id", "event_start_s", "event_end_s"]
"""The event table's columns ``state_evidence.windows.epoch_windows`` reads."""


def configure_logging() -> None:
    """The runners' log format, set first in each runner's ``main`` and in
    each worker that :func:`cpu_pool` and :func:`gpu_pool` spawn."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


def event_table_path(data_dir: Path) -> Path:
    """The canonical event table under the processed-data root ``data_dir``."""
    return table_path(
        "event_table", data_dir / replay_content_dir().relative_to(processed_data_dir())
    )


def file_input(path: Path) -> dict[str, str]:
    """A file as a run's input: its digest and where it was read."""
    return {"sha256": sha256_file(path), "path": str(path)}


TRIAL_FOLD_COLUMNS = ["movement_start_time", "end_time", "to_well"]
"""The trials' columns ``tetrode_holdout.epoch_folds`` makes the folds from."""


def trials_input(trials: pd.DataFrame) -> dict[str, Any]:
    """The trials the folds were made from, as a per-epoch input: the SHA-256
    of :data:`TRIAL_FOLD_COLUMNS`, and the number of trials.

    The trials are sorted by ``movement_start_time``, as
    ``tetrode_holdout.epoch_folds`` sorts them, and the three columns, in that
    order, are hashed as little-endian float64 bytes, one row per trial, so the
    digest does not depend on the frame's index, its column order or pandas'
    text formatting.

    Parameters
    ----------
    trials : pd.DataFrame
        The epoch's trials, with at least :data:`TRIAL_FOLD_COLUMNS`.

    Returns
    -------
    dict
        ``sha256`` and ``n_trials``.
    """
    ordered = trials.sort_values("movement_start_time", kind="stable")
    return {
        "sha256": array_sha256(ordered[TRIAL_FOLD_COLUMNS].to_numpy(dtype=float)),
        "n_trials": len(ordered),
    }


def run_input(run_dir: Path) -> dict[str, str]:
    """A run folder as an input: its manifest's digest and where it is."""
    return {"sha256": sha256_file(run_dir / MANIFEST), "path": str(run_dir)}


def restriction_bin_columns(path: Path, columns: Sequence[str]) -> list[str]:
    """``columns`` of a restriction run's per-bin table and the score columns
    of every other model the table holds
    (``nonlocal_restriction.table_score_columns``): the fourth model's
    (``swr_allowed``) with the three's."""
    import pyarrow.parquet as pq

    from continuum_swr_replay.analysis.event_evidence.nonlocal_restriction import (
        table_score_columns,
    )

    extra = [
        column
        for column in table_score_columns(pq.read_schema(path).names)
        if column not in columns
    ]
    return [*columns, *extra]


def participation_input(data_dir: Path) -> dict[str, str]:
    """The participation tables under ``data_dir`` as a run's input: the
    digest of the tables of the participation run's ``ok`` records, and their
    folder."""
    participation_dir = data_dir / EVENT_PARTICIPATION_DIR
    return {
        "sha256": files_sha256(ok_table_paths(participation_dir, PARTICIPATION_NAME)),
        "path": str(participation_dir),
    }


def decode_time(epoch_id: str, data_dir: Path) -> np.ndarray:
    """The epoch's decode frame's time axis, s, shape (n_time,)."""
    from continuum_swr_replay.analysis.event_definition.analyzed_time import (
        read_dot_with_swr_source,
    )

    frame = read_dot_with_swr_source(decode_paths(epoch_id, data_dir).data_over_time)
    return frame.index.to_numpy(dtype=float)


def add_run_arguments(parser: argparse.ArgumentParser) -> None:
    """The arguments every per-event runner takes."""
    parser.add_argument("--epochs", nargs="+", help="epoch ids; default every epoch")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--shards",
        type=int,
        nargs="+",
        help="run only the epochs (sorted) whose position modulo --n-shards is "
        "one of these: a host's share of a run split across hosts",
    )
    parser.add_argument("--n-shards", type=int, default=1)
    parser.add_argument(
        "--gather", action="store_true", help="only write the manifest from the records"
    )


def select_epochs(
    requested: Sequence[str] | None, shards: Sequence[int] | None, n_shards: int
) -> list[str]:
    """The epochs a run makes: the epoch register's analyzed epochs (or the
    ``requested`` ones of them, ``--epochs``), those of ``shards`` (all when
    None), in sorted order.

    Raises
    ------
    ValueError
        If a requested epoch is not analyzed.
    """
    return [
        epoch_id
        for i, epoch_id in enumerate(requested_analyzed(requested))
        if shards is None or i % n_shards in shards
    ]


def gather(output: Path, name: str, header: Mapping[str, Any]) -> dict[str, Any]:
    """The end of a run of every analyzed epoch: when each of them has an
    ``ok`` record (a complete run), remove the files of epochs outside the
    cohort (``runs.io.remove_unanalyzed_epoch_files``, named in the log); then
    gather the manifest from the records (``runs.epoch_records.gather_manifest``).
    A run with a failed epoch removes nothing."""
    if all(
        (read_record(output, epoch_id, name) or {}).get("status") == "ok"
        for epoch_id in analyzed_epoch_ids()
    ):
        remove_unanalyzed_epoch_files(output, f"*_{name}.json")
    return gather_manifest(output, name, header)


def add_cpu_arguments(parser: argparse.ArgumentParser, workers: int) -> None:
    """``--workers`` (default ``workers``), the argument of :func:`cpu_pool`."""
    parser.add_argument("--workers", type=int, default=workers)


def cpu_pool(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    """:func:`run`'s ``max_workers`` and ``pool_options`` for ``args.workers``
    worker processes, started by spawning, each with the log format
    (:func:`configure_logging`)."""
    return args.workers, {
        "mp_context": multiprocessing.get_context("spawn"),
        "initializer": configure_logging,
    }


def add_restriction_dir_argument(parser: argparse.ArgumentParser) -> None:
    """``--restriction-dir``, the restriction run a runner reads
    (:func:`restriction_run_dir`)."""
    parser.add_argument(
        "--restriction-dir",
        type=Path,
        default=None,
        help="the restriction run to read; default the one under --data-dir",
    )


def restriction_run_dir(args: argparse.Namespace, data_dir: Path) -> Path:
    """``--restriction-dir``, or by default the restriction run under
    ``data_dir``."""
    return args.restriction_dir or data_dir / EVENT_NONLOCAL_RESTRICTION_DIR


def add_bin_facts_dir_argument(parser: argparse.ArgumentParser) -> None:
    """``--bin-facts-dir``, the per-bin facts run a runner reads
    (:func:`bin_facts_run_dir`)."""
    parser.add_argument(
        "--bin-facts-dir",
        type=Path,
        default=None,
        help="the per-bin facts run to read; default the canonical one under "
        "--data-dir",
    )


def bin_facts_run_dir(args: argparse.Namespace, data_dir: Path) -> Path:
    """``--bin-facts-dir``, or by default the canonical per-bin facts run under
    ``data_dir``."""
    return args.bin_facts_dir or data_dir / EVENT_BIN_FACTS_DIR


def use_gpu(queue: multiprocessing.Queue, mem_fraction: float) -> None:
    """Worker initializer: run JAX on the next card from ``queue``.

    Cards are assigned, several workers to a card, so the card is set here
    rather than claimed (``configure_jax_gpu`` allows one process per card).
    It sets the log format first (:func:`configure_logging`).
    """
    from continuum_swr_replay.runs.device import point_jax_at, query_gpus

    configure_logging()

    index = queue.get()
    point_jax_at({c.index: c for c in query_gpus()}[index], mem_fraction)


def add_gpu_arguments(parser: argparse.ArgumentParser) -> None:
    """``--gpus`` and ``--workers-per-gpu``, the arguments of :func:`gpu_pool`."""
    parser.add_argument("--gpus", type=int, nargs="+", help="the cards to use")
    parser.add_argument("--workers-per-gpu", type=int, default=1)


def gpu_pool(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> tuple[int, dict[str, Any]]:
    """:func:`run`'s ``max_workers`` and ``pool_options`` for ``args.gpus``,
    ``args.workers_per_gpu`` workers to a card, each allowed that share of its
    memory (:func:`use_gpu`); a parser error without ``--gpus``."""
    if not args.gpus:
        parser.error("--gpus is required")
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    for gpu in args.gpus:
        for _ in range(args.workers_per_gpu):
            queue.put(gpu)
    return len(args.gpus) * args.workers_per_gpu, {
        "mp_context": context,
        "initializer": use_gpu,
        "initargs": (queue, round(0.9 / args.workers_per_gpu, 3)),
    }


@dataclass(frozen=True)
class EpochInputs:
    """An epoch's decode frame, its spikes and masks, and its decoder."""

    paths: DecodePaths
    frame: pd.DataFrame
    """The decode frame, read through the SWR source."""
    time: np.ndarray
    """Its time axis, s, shape (n_time,)."""
    loaded: dict
    """``load_marks_and_training_mask``'s spikes, marks and masks."""
    detector: Any
    """The epoch's saved decoder, or None when it was not asked for."""


def epoch_inputs(
    epoch_id: str, data_dir: Path, *, trials: bool = False, detector: bool = True
) -> EpochInputs:
    """Read an epoch's decode frame, spikes, masks and detector; with
    ``trials``, also its trials (``loaded["trials"]``), in the same load;
    without ``detector``, no detector.

    Raises
    ------
    ValueError
        If the loader's time axis is not the decode's.
    """
    from continuum_swr_replay.analysis.event_definition.analyzed_time import (
        read_dot_with_swr_source,
    )
    from continuum_swr_replay.analysis.event_evidence.state_evidence.terms import (
        load_detector,
        load_marks_and_training_mask,
    )

    paths = decode_paths(epoch_id, data_dir)
    frame = read_dot_with_swr_source(paths.data_over_time)
    time = frame.index.to_numpy(dtype=float)
    loaded = load_marks_and_training_mask(epoch_id, trials=trials)
    if not np.array_equal(loaded["time"], time):
        raise ValueError("the loader's time axis is not the decode's")
    return EpochInputs(
        paths,
        frame,
        time,
        loaded,
        load_detector(epoch_id, data_dir) if detector else None,
    )


def run(
    *,
    epochs: Sequence[str],
    task: Callable[..., dict],
    task_args: tuple,
    output: Path,
    name: str,
    header: Mapping[str, Any],
    overwrite: bool,
    max_workers: int,
    pool_options: Mapping[str, Any] | None = None,
) -> None:
    """Run ``task(epoch_id, *task_args)`` for each epoch without an ``ok``
    record of this run, write each record as it arrives, then gather the
    manifest (after a run of every analyzed epoch, :func:`gather`, which
    removes files only when every epoch is ``ok``); exit with an error if an
    epoch failed.
    """
    output.mkdir(parents=True, exist_ok=True)
    to_run = epochs_to_run(output, name, epochs, header, overwrite)
    logging.info(f"{len(to_run)} of {len(epochs)} epochs to run")
    failed = []
    with ProcessPoolExecutor(max_workers=max_workers, **(pool_options or {})) as pool:
        futures = {
            pool.submit(task, epoch_id, *task_args): epoch_id for epoch_id in to_run
        }
        for k, future in enumerate(as_completed(futures), start=1):
            epoch_id = futures[future]
            try:
                record = future.result()
            except Exception as error:  # recorded per epoch
                record = lost_epoch_record(error)
            write_record(output, epoch_id, name, header, record)
            if record["status"] != "ok":
                failed.append(epoch_id)
            shown = {k: v for k, v in record.items() if k != "traceback"}
            logging.info(f"[{k}/{len(to_run)}] {epoch_id}: {shown}")
    if set(epochs) == set(analyzed_epoch_ids()):
        gather(output, name, header)
    else:
        gather_manifest(output, name, header)
    if failed:
        raise SystemExit(f"{len(failed)} epochs failed: {failed[:5]}")
