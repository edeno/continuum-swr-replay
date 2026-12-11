"""The frame remake: an epoch's decode frame made again from its stored decode,
and the check of a remake against the stored frames.

The remake (:func:`remake_frames`, ``--remake-frames`` of
``scripts/decoding/run_decoding_bandit.py``) makes each analyzed epoch's
``data_over_time`` again from its stored decode, as a resume would (the
decode's own ``decode_frame.load_epoch_data`` and
``decode_frame.organize_results``), but into another folder, in spawned CPU
processes, with a manifest; and the check (:func:`check_frames`, ``--check``)
shows that the new frames differ from the stored ones only in what the event
rules make (``docs/reproduce.md``).
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from continuum_swr_replay import pinned_runs
from continuum_swr_replay.analysis.detection.decode_frame import (
    RUNNER,
    load_epoch_data,
    organize_results,
)
from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    DECODE_EVENT_COUNT_COLUMNS,
    DECODE_SWR_COUNT_COLUMNS,
    IN_EXCLUDED_TIME_COLUMN,
    LABEL_COLUMNS,
    NORMALIZED_COLUMNS,
    normalized_outside_mask,
)
from continuum_swr_replay.analysis.event_definition.decode_masks import (
    require_saved_decode_masks,
)
from continuum_swr_replay.analysis.event_definition.immobility import is_still
from continuum_swr_replay.data_loaders.epoch_register import analyzed_epoch_ids
from continuum_swr_replay.decoding.files import (
    decode_paths,
    non_local_threshold_percent,
)
from continuum_swr_replay.decoding.identifiers import (
    DEFAULT_SWR_DEFINITION,
    parse_epoch_identifier,
)
from continuum_swr_replay.intervals import contiguous_true_runs, minimum_run_samples
from continuum_swr_replay.parameters import (
    DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC,
    DEFAULT_NON_LOCAL_THRESHOLD,
    HSE_MINIMUM_DURATION_SEC,
    HSE_ZSCORE_THRESHOLD,
    NON_LOCAL_MINIMUM_DURATION_S,
)
from continuum_swr_replay.paths import processed_data_dir, repository_root
from continuum_swr_replay.runs.batch import (
    lost_epoch_record,
    peak_rss_gib,
    setup_logger,
)
from continuum_swr_replay.runs.epoch_records import (
    epochs_to_run,
    gather_manifest,
    write_record,
)
from continuum_swr_replay.runs.io import (
    ok_epochs,
    requested_analyzed,
    sha256_file,
    write_json,
)
from continuum_swr_replay.runs.per_epoch_run import attempt, exit_if_failed
from continuum_swr_replay.runs.provenance import provenance_record
from continuum_swr_replay.runs.staleness import read_output_manifest
from continuum_swr_replay.runs.threads import pin_blas_threads, pool_context
from continuum_swr_replay.tables.io import write_atomically
from continuum_swr_replay.tables.versions import EVENT_RULES_ATTR, EVENT_RULES_VERSION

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


NORMALIZED_TOLERANCE = 1e-9
"""The largest difference of a normalized column (a z-score, cm/s) that is
rounding: the stored theta power is z-scored twice, the remade once more."""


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
    decode reads it (``decode_frame.load_epoch_data``) and the frame is made by
    the decode's own ``decode_frame.organize_results``, then written atomically to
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
        "peak_rss_gib": round(peak_rss_gib(), 3),
    }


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
    task: Callable[[str], dict],
    epochs: Sequence[str],
    jobs: int,
    *,
    max_tasks_per_child: int | None,
) -> Iterator[tuple[str, dict]]:
    """Yield each epoch's record as it arrives: ``task(epoch_id)``, or the
    record of its failure (``runs.per_epoch_run.attempt``), in `jobs` worker
    processes, started by spawning. With ``max_tasks_per_child`` 1 each epoch
    has its own process, so a record's ``peak_rss_gib`` is its epoch's alone;
    None reuses the processes, each of which imports once."""
    with ProcessPoolExecutor(
        max_workers=jobs,
        mp_context=pool_context(),
        max_tasks_per_child=max_tasks_per_child,
    ) as pool:
        futures = {
            pool.submit(attempt, task, epoch_id): epoch_id for epoch_id in epochs
        }
        for future in as_completed(futures):
            try:
                record, failure = future.result()
            except Exception as error:  # a worker that died
                record, failure = None, lost_epoch_record(error)
            yield futures[future], failure or record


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
        _run_epochs(
            partial(remake_epoch_frame, decode_dir=decode_dir, output_dir=output_dir),
            to_run,
            jobs,
            max_tasks_per_child=1,
        ),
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


def _event_run(frame: pd.DataFrame, column: str, rows: np.ndarray) -> int:
    """The samples of an event that the minimum counts: a non-local event's
    rows, an MUA event's longest run of ``MUA_zscore`` at or above the HSE
    threshold (the detector's above-threshold core, which it extends to the
    mean)."""
    if column != "MUA_event":
        return len(rows)
    above = frame["MUA_zscore"].to_numpy()[rows] >= HSE_ZSCORE_THRESHOLD
    return int(np.diff(contiguous_true_runs(above)).max(initial=0))


def _admitted_at_the_limit(frame: pd.DataFrame, rows: np.ndarray) -> bool:
    """Whether the speed rule admits an event that the rule before it (every
    speed strictly below the limit) did not: every sample is still and one is
    at the limit."""
    speed = frame["head_speed"].to_numpy(dtype=float)[rows]
    return bool(
        is_still(speed).all()
        and (speed == DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC).any()
    )


def _label_changes(old: pd.DataFrame, new: pd.DataFrame, column: str) -> dict:
    """How the events of a label column changed: the event rules drop the
    events shorter than the minimum, and the speed rule admits those that
    reach the limit and do not pass it (:func:`_admitted_at_the_limit`).

    ``too_long``: the dropped events whose run (:func:`_event_run`) is not
    shorter than the minimum on the frame's grid
    (``intervals.minimum_run_samples``); ``too_short``: the remade events whose
    run is; ``added``: the remade events the stored frame does not hold, and
    ``added_unexplained`` those the speed rule does not explain.
    """
    stored, remade = _events(old[column]), _events(new[column])
    dropped = [key for key in stored if key not in remade]
    added = [key for key in remade if key not in stored]
    minimum = minimum_run_samples(
        old.index.to_numpy(),
        HSE_MINIMUM_DURATION_SEC
        if column == "MUA_event"
        else NON_LOCAL_MINIMUM_DURATION_S,
    )
    runs = [_event_run(old, column, stored[key]) for key in dropped]
    counts = pd.Series(runs, dtype=int).value_counts().sort_index()
    return {
        "stored": len(stored),
        "remade": len(remade),
        "dropped": len(dropped),
        "added": len(added),
        "added_unexplained": sum(
            not _admitted_at_the_limit(new, remade[key]) for key in added
        ),
        "minimum_samples": minimum,
        "dropped_runs": {str(run): int(n) for run, n in counts.items()},
        "too_long": int(sum(run >= minimum for run in runs)),
        "too_short": sum(
            _event_run(new, column, rows) < minimum for rows in remade.values()
        ),
    }


def _stored_as_normalized_now(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """The stored frame with its ``NORMALIZED_COLUMNS`` taken again without the
    artifact mask (``analyzed_time.normalized_outside_mask``), as every reader
    takes them and a remade frame holds them, where the remade frame's are those
    values to ``NORMALIZED_TOLERANCE``; a column that is not keeps the stored
    values, so the comparison names it."""
    columns = [c for c in NORMALIZED_COLUMNS if c in old.columns and c in new.columns]
    if not any(_differing_rows(old[c], new[c]) for c in columns):
        return old
    out, expected = old.copy(deep=False), normalized_outside_mask(old)
    for c in columns:
        if np.allclose(
            expected[c], new[c], rtol=0.0, atol=NORMALIZED_TOLERANCE, equal_nan=True
        ):
            out[c] = new[c]
    return out


def compare_frames(old: pd.DataFrame, new: pd.DataFrame) -> dict[str, Any]:
    """How a remade frame differs from the stored one, and whether only as the
    event rules allow.

    Allowed: values (and dtype) change only in ``REMAKE_CHANGED_COLUMNS``,
    columns of ``REMAKE_DROPPED_COLUMNS`` are gone and those of
    ``REMAKE_ADDED_COLUMNS`` new, the attrs differ only in the remade frame's
    event-rules stamp, which must be ``EVENT_RULES_VERSION``. The time index
    must be equal. The columns normalized over the epoch
    (``analyzed_time.NORMALIZED_COLUMNS``) are compared as a reader takes them,
    without the artifact mask (:func:`_stored_as_normalized_now`). In each
    changed label column, every remade event must be a stored one, or one the
    speed rule now admits, and at least as long as the minimum, and every
    dropped one shorter than it (:func:`_label_changes`). A label column's
    ``differing_rows`` counts the renumbered labels after a dropped event too.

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
        old = _stored_as_normalized_now(old, new)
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
        if change["added_unexplained"]:
            problems.append(
                f"column {column}: {change['added_unexplained']} events not in the "
                "stored frame"
            )
        if change["too_short"]:
            problems.append(
                f"column {column}: {change['too_short']} remade events shorter than "
                f"{change['minimum_samples']} samples"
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
    epoch_id: str, *, decode_dir: Path, output_dir: Path, records: dict
) -> dict:
    """:func:`compare_frames` of an epoch's remade frame with its stored one,
    after checking that both files are the ones the remake recorded (the
    epoch's record in `records`, the manifest's epochs)."""
    record = records[epoch_id]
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
    manifest = read_output_manifest(record_dir)
    records = manifest["epochs"]
    ok = ok_epochs(manifest)
    checks = {
        epoch_id: {"status": "fail", "problems": ["the remake failed"]}
        for epoch_id in records
        if epoch_id not in ok
    }
    check = partial(
        check_epoch_frame,
        decode_dir=decode_dir,
        output_dir=output_dir,
        records=records,
    )
    for epoch_id, result in _run_epochs(check, ok, jobs, max_tasks_per_child=None):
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
