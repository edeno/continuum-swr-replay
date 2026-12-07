"""The bookkeeping of a model series' run that needs nothing of the models:
its pieces, where their outputs are, their claims and status, the loop that
runs a stage's pieces (:func:`run_pieces`), the device a worker computes on and
the options of a stage command. The series' runner
(``analysis/replay_models/series_runner.py``: the plan, the families, the
stages) builds on it; it reads no model.

A run is one folder (``series_runner.run_folder``). The work is cut into
pieces (:class:`Piece`), each one stage of one animal, kind, model or unit of
the fit. A piece writes its outputs, each with a ``.provenance.json`` sidecar
(``runs.fit_provenance``), and then its status,
``pieces/<stage>/<piece>.json`` (:func:`status_path`; ``ok`` or ``failed``
with the error, its time, the process's peak memory and the device). A
worker takes a piece by making its claim file (``claims/<stage>/<piece>``,
made only if absent, :func:`claim_path`), so many workers can run one stage
at once. A piece reads only a source piece that is ok, finished before it
started and unchanged (:func:`require_source`).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import resource
import time
import traceback
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from continuum_swr_replay.data_loaders.epoch_register import (
    Status,
    read_register,
    register_entry,
)
from continuum_swr_replay.decoding.identifiers import nwb_file_name
from continuum_swr_replay.paths import repository_root
from continuum_swr_replay.runs.device import process_is_alive
from continuum_swr_replay.runs.fit_provenance import fit_provenance_path
from continuum_swr_replay.runs.io import json_ready, sha256_file, write_json
from continuum_swr_replay.runs.threads import BLAS_THREAD_VARIABLES
from continuum_swr_replay.tables.io import write_atomically

#: The flag that allows the real response, at every command that runs a piece.
ALLOW_REAL = "--allow-real-response"


def truth_path(run_dir: Path, animal: str) -> Path:
    """The planted truth of a simulated response, per animal."""
    return Path(run_dir) / "truth" / f"{safe(animal)}.parquet"


def write_pickle(path: Path, value: object) -> None:
    """Pickle ``value`` at ``path``, atomically: the mPFC series' cohorts and
    held-out full fits only, until its own change to the store without
    pickles (``docs/design/2026-12-06-stored-fits-without-pickles.md``). The
    rate and content series store no pickle (``replay_models.series_io``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomically(path, lambda temporary: pd.to_pickle(value, temporary))


def safe(text: str) -> str:
    """A name made safe for a file name: every character but letters, digits,
    ``.``, ``_`` and ``-`` replaced by ``_``."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", text)


# --- The plan's sessions --------------------------------------------------------------


def analyzed_sessions(
    keys: Iterable[tuple[str, str, str]],
) -> tuple[list[tuple[str, str, str]], dict[str, list[list[str]]]]:
    """The sessions of `keys` that the epoch register analyzes, and the others
    by their register reason.

    The tables may hold a session the register has since excluded (they are
    rebuilt as one set later); a run never fits it, and its plan says so.

    Parameters
    ----------
    keys : iterable of (animal, session_date, epoch)

    Returns
    -------
    analyzed : list of (animal, session_date, epoch)
        Sorted.
    not_analyzed : dict of str to list of list of str
        Reason -> the sessions left out for it, sorted.

    Raises
    ------
    EpochRegisterError
        If the register has no entry for a session.
    """
    register = read_register()
    analyzed, not_analyzed = [], {}
    for key in sorted(keys):
        entry = register_entry(nwb_file_name(key[0], key[1]), key[2], register)
        if entry.status is Status.ANALYZED:
            analyzed.append(tuple(key))
        else:
            not_analyzed.setdefault(entry.reason.value, []).append(list(key))
    return analyzed, not_analyzed


#: The start of the keys, in a family's tables' ``source`` (and so in its
#: plans'), of the epochs the register analyzes that have no row in one of
#: its tables (``visit_tables.analyzed_without_rows``); a plan prints each.
WITHOUT_ROWS = "analyzed_epochs_without_"


def spread_sessions(
    keys: Sequence[tuple[str, str, str]], per_animal: int
) -> list[tuple[str, str, str]]:
    """``per_animal`` sessions of each animal, spread evenly over its
    sessions in sorted order (all of an animal with fewer)."""
    out = []
    for animal in sorted({key[0] for key in keys}):
        own = sorted(key for key in keys if key[0] == animal)
        if len(own) <= per_animal:
            out += own
            continue
        picks = np.unique(np.round(np.linspace(0, len(own) - 1, per_animal)))
        out += [own[int(i)] for i in picks]
    return out


def plan_path(run_dir: Path) -> Path:
    return Path(run_dir) / "run.json"


#: The fields of a plan that may differ when the same plan is written again.
_WRITE_TIMES = ("created_at", "commit", "code", "hashed_at", "mtime")


def without_times(record: object) -> object:
    if isinstance(record, dict):
        return {k: without_times(v) for k, v in record.items() if k not in _WRITE_TIMES}
    return record


# --- The code a run runs --------------------------------------------------------------


def code_state(repo: Path | None = None) -> dict:
    """The code this process runs: ``commit`` (``git rev-parse HEAD``) and
    ``dirty`` (a tracked file differs from the commit, or an untracked file
    is under ``src/`` or ``scripts/``, where it can change how the code
    runs), of ``repo``, the checkout (``paths.repository_root()``) when None."""
    from continuum_swr_replay.runs.provenance import git, git_commit, git_dirty

    if repo is None:
        repo = repository_root()

    untracked = git(
        repo, "ls-files", "--others", "--exclude-standard", "--", "src", "scripts"
    )
    return {
        "commit": git_commit(repo),
        "dirty": git_dirty(repo) or bool(untracked.strip()),
    }


#: The stages that only read what a run stored (its cohorts, fits and scores)
#: and make no fit: a run of the real response may run them at a later clean
#: commit than its plan's, so that a new reading does not force a refit (the
#: lead, 2026-12-03). Each piece's provenance records the commit that made it.
#: ``plain`` fits the rule: it reads the stored cohort files and makes no fit.
STAGES_OF_STORED_OUTPUTS: tuple[str, ...] = (
    "read",
    "plain",
    "rates",
    "summarize",
    "checks",
    "checks_summary",
    "heldout_summary",
)


# --- The pieces -----------------------------------------------------------------------

#: The stages, in the order they run, and what one piece of each is.
STAGES: dict[str, str] = {
    "cohort": "an animal: its cohort rows of every kind of the run",
    "plain": "a recording day: the observed responses around its events and "
    "matched control windows",
    "fit": "an animal, kind and model: the fit at each unit of the run",
    "read": "an animal, kind, model and unit: the unit tables of the fit",
    "rates": "an animal and rate kind: the plain rates and the event rule's drop",
    "summarize": "the whole run: the readings over animals and over days",
    "heldout": "an animal and rate kind: a compared model's full-data animal fit "
    "that the plan does not hold; or an animal, rate kind, unit and fold: the "
    "held-out scores",
    "heldout_summary": "the whole run: the held-out gains and their summary",
    "checks": "an animal, rate kind, model and unit: the goodness-of-fit tables",
    "checks_summary": "the whole run: the goodness-of-fit tables of every piece",
}


@dataclass(frozen=True)
class Piece:
    """One stage of one animal, kind, model, unit of the fit or fold of the
    held-out comparison (None where the stage has no such part; the fold is
    in the name, ``fold<k>``, only when set)."""

    stage: str
    animal: str | None = None
    kind: str | None = None
    model: str | None = None
    fit_by: str | None = None
    fold: int | None = None

    @property
    def name(self) -> str:
        parts = [self.animal, self.kind, self.model, self.fit_by]
        named = [safe(p) for p in parts if p is not None]
        if self.fold is not None:
            named.append(f"fold{self.fold}")
        return "__".join(named) if named else "all"


# --- Where the outputs are ------------------------------------------------------------


#: The end of a stored fit's header file (``replay_models.series_io.save_fit``).
FIT_HEADER = ".fit.json"
#: The end of a stored cohort's header file (``series_io.save_cohort``).
COHORT_HEADER = ".cohort.json"


def _stored_stem(header: Path) -> str | None:
    """The stem of a fit's or a cohort's header file; None for another file."""
    name = Path(header).name
    for end in (FIT_HEADER, COHORT_HEADER):
        if name.endswith(end):
            return name.removesuffix(end)
    return None


def part_path(header: Path, part: str) -> Path:
    """A part of the fit or cohort whose header is ``header``:
    ``<stem>.<part>`` beside it.

    Raises
    ------
    ValueError
        If ``header`` is not a fit's or a cohort's header, or ``part`` is empty.
    """
    stem = _stored_stem(header)
    if stem is None or not part:
        raise ValueError(f"{header}: no stored part {part!r}")
    return Path(header).with_name(f"{stem}.{part}")


def cohort_path(run_dir: Path, animal: str, kind: str) -> Path:
    """An animal's stored cohort of a kind: its header file."""
    return Path(run_dir) / "cohorts" / f"{safe(animal)}__{kind}{COHORT_HEADER}"


def fit_path(run_dir: Path, animal: str, kind: str, model: str, fit_by: str) -> Path:
    """A stored fit at a unit: its header file."""
    name = f"{safe(animal)}__{kind}__{safe(model)}__{fit_by}{FIT_HEADER}"
    return Path(run_dir) / "fits" / name


def animal_fit_path(path: Path, fit_by: str) -> Path:
    """The header file of the animal fit beside a day or session fit's
    header ``path`` (:func:`fit_path`): ``__<fit_by>`` replaced by
    ``__animal``.

    Raises
    ------
    ValueError
        If ``path`` is not a fit header of ``fit_by``.
    """
    path = Path(path)
    end = f"__{fit_by}{FIT_HEADER}"
    if not path.name.endswith(end):
        raise ValueError(f"{path} is not the header of a fit by {fit_by}")
    return path.with_name(path.name.removesuffix(end) + f"__animal{FIT_HEADER}")


def _stage_folder(stage: str, tag: str) -> str:
    return f"{stage}__{tag}" if tag else stage


def status_path(run_dir: Path, piece: Piece, tag: str = "") -> Path:
    """A piece's status file; ``tag`` names the settings of a stage that can
    run with several (the held-out comparison's)."""
    return (
        Path(run_dir)
        / "pieces"
        / _stage_folder(piece.stage, tag)
        / f"{piece.name}.json"
    )


def claim_path(run_dir: Path, piece: Piece, tag: str = "") -> Path:
    return Path(run_dir) / "claims" / _stage_folder(piece.stage, tag) / piece.name


def claim_alive(path: Path) -> bool:
    """Whether a claim may still be held: it names another host (which
    cannot be checked from here) or a live process of this host. A claim of
    this host whose process is gone, one that does not name a host and a
    process, and one removed meanwhile are not."""
    try:
        parts = Path(path).read_text().split()
    except FileNotFoundError:  # its piece finished meanwhile
        return False
    if len(parts) != 2 or not parts[1].isdigit():
        return False
    return parts[0] != os.uname().nodename or process_is_alive(int(parts[1]))


def clear_claims(
    run_dir: Path, stage: str, tag: str = "", stale_only: bool = False
) -> list[str]:
    """Remove a stage's claims, and return the pieces whose claims were
    removed.

    Parameters
    ----------
    stale_only : bool
        Remove only the claims of processes that are gone: a claim names its
        host and process id; a claim of this host whose process is not alive
        is removed, a claim of another host (which cannot be checked from
        here) or of a live process is kept. False removes every claim: call
        it only when no worker of the stage runs.
    """
    folder = Path(run_dir) / "claims" / _stage_folder(stage, tag)
    if not folder.exists():
        return []
    removed = []
    for claim in sorted(folder.iterdir()):
        if stale_only and claim_alive(claim):
            continue
        claim.unlink()
        removed.append(claim.name)
    return removed


#: The columns every reading and summary table carries, so that a table
#: copied out of its run folder still says what it is.
LABEL_COLUMNS: tuple[str, ...] = ("response", "run_id")


def without_labels(table: pd.DataFrame) -> pd.DataFrame:
    """A stored table without :data:`LABEL_COLUMNS`, for a function that reads
    a table by its contract."""
    return table.drop(columns=[c for c in LABEL_COLUMNS if c in table])


# --- Running pieces -------------------------------------------------------------------

#: This process's device record (:func:`setup_device`).
_DEVICE: dict = {}


#: The piece this process runs now (:func:`run_pieces`): its run folder,
#: piece, tag, start and the outputs it has written so far.
_CURRENT: dict = {}


def device_record() -> dict:
    """This process's device record (:func:`setup_device`), empty before it ran."""
    return dict(_DEVICE)


def current_piece() -> dict:
    """The piece this process runs now (:func:`run_pieces`): its run folder,
    piece, tag, start, status record and the outputs it has written so far;
    empty outside a piece."""
    return dict(_CURRENT)


def setup_device(
    device: str, gpu: int | None, mem_fraction: float, workers_per_gpu: int = 1
) -> dict:
    """Put this process's JAX on the CPU or on one GPU, before any fit, and
    check that it is there.

    On the CPU: ``JAX_PLATFORMS`` is set to cpu whatever it was (and JAX's
    ``jax_platforms`` config with it); the process computes on the CPUs it is
    allowed (pin it with ``taskset`` and set ``OMP_NUM_THREADS`` and the others
    to the same count before it starts: ``launch_series.py`` does). On a
    GPU: one card, ``runs.device.configure_jax_gpu`` (the card ``gpu``, or a
    free one; ``XLA_PYTHON_CLIENT_PREALLOCATE`` false and a memory fraction),
    as one of ``workers_per_gpu`` workers that share the card (one claim slot
    each; 1 claims the whole card). The record holds ``workers_per_card`` (1
    on the CPU) and ``allocator`` (``XLA_PYTHON_CLIENT_ALLOCATOR``, or
    ``"default"``).

    Returns
    -------
    dict
        The device record each piece's status and provenance carry, with
        ``backend`` (``jax.default_backend()``) and ``jax_device`` (the device
        JAX computes on).

    Raises
    ------
    SystemExit
        If JAX's backend is not the one asked for.
    """
    import jax

    from continuum_swr_replay.runs.device import configure_jax_gpu

    if device == "cpu":
        os.environ["JAX_PLATFORMS"] = "cpu"
        jax.config.update("jax_platforms", "cpu")
        record = {"jax_backend": "cpu"}
    else:
        os.environ["JAX_PLATFORMS"] = "cuda"
        jax.config.update("jax_platforms", "cuda")
        record = configure_jax_gpu(
            gpu=gpu, mem_fraction=mem_fraction, slots=workers_per_gpu
        )
    backend = jax.default_backend()
    if backend != device:
        raise SystemExit(
            f"--device {device} was asked for, but JAX computes on the {backend!r} "
            "backend"
        )
    record |= {
        "backend": backend,
        "jax_device": str(jax.devices()[0]),
        "cpus": sorted(os.sched_getaffinity(0)),
        "threads": {name: os.environ.get(name) for name in BLAS_THREAD_VARIABLES},
        "host": os.uname().nodename,
        "workers_per_card": workers_per_gpu if device == "gpu" else 1,
        "allocator": os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR", "default"),
    }
    _DEVICE.clear()
    _DEVICE.update(record)
    return record


def _gpu_peak_bytes() -> int | None:
    if _DEVICE.get("jax_backend") != "gpu":
        return None
    import jax

    stats = jax.devices()[0].memory_stats() or {}
    return stats.get("peak_bytes_in_use")


def _file_record(path: Path) -> dict:
    stat = Path(path).stat()
    return {
        "path": str(path),
        "bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": sha256_file(path),
    }


def _write_status(record: Mapping) -> None:
    write_json(
        status_path(_CURRENT["run_dir"], _CURRENT["piece"], _CURRENT["tag"]),
        json_ready(record),
        indent=2,
    )


def record_output(path: Path) -> None:
    """Add a file to the outputs of the piece this process runs, in its status
    at once, so that a rerun removes it even if the piece stops later."""
    if not _CURRENT:
        return
    _CURRENT["outputs"].append(_file_record(path))
    _write_status({**_CURRENT["record"], "outputs": _CURRENT["outputs"]})


def records_path(path: Path) -> Path:
    """The records' file of an mPFC fit pickled at ``path``
    (``mpfc.io.save_day_fit``): ``<path stem>.records.jsonl`` beside it."""
    path = Path(path)
    return path.with_name(f"{path.stem}.records.jsonl")


def _owned_files(output: str) -> list[Path]:
    """An output and the files owned with it: its provenance sidecar, and for
    a fit's or a cohort's header (read as JSON) every file named in its
    ``parts`` (``{name: {"file": <name beside the header>, ...}}``); for an
    mPFC pickle, its records. A file the header does not name is not owned."""
    path = Path(output)
    if _stored_stem(path) is not None:
        try:
            header = json.loads(path.read_text())
            entries = header["parts"].values() if isinstance(header, dict) else []
            parts = [path.with_name(entry["file"]) for entry in entries]
        except (OSError, ValueError, KeyError, TypeError):
            parts = []  # no header to read: only the sidecar goes with it
    else:
        parts = [records_path(path)]
    return [path, fit_provenance_path(path), *parts]


def remove_outputs(status: Mapping) -> list[str]:
    """Remove the outputs a piece's status records (each by its name, with the
    files written beside it); returns the files removed."""
    removed = []
    for entry in status.get("outputs", []):
        output = entry if isinstance(entry, str) else entry["path"]
        for path in _owned_files(output):
            if path.exists():
                path.unlink()
                removed.append(str(path))
    return removed


def piece_status(run_dir: Path, piece: Piece, tag: str = "") -> dict | None:
    path = status_path(run_dir, piece, tag)
    return json.loads(path.read_text()) if path.exists() else None


def finished(
    run_dir: Path, piece: Piece, tag: str = "", before: str | None = None
) -> bool:
    """Whether a piece has the status ``ok`` (with ``before``, an ISO time:
    and finished at or after it, so a piece run again since is finished)."""
    status = piece_status(run_dir, piece, tag)
    return (
        status is not None
        and status.get("status") == "ok"
        and (before is None or status["finished"] >= before)
    )


class SourceNotReady(RuntimeError):
    """A piece's source piece is not finished, failed, finished after the
    piece started, or its output is not the file its status recorded."""


def require_source(
    run_dir: Path,
    source: Piece,
    path: Path | None = None,
    *,
    tag: str = "",
    started: str | None = None,
) -> dict:
    """Refuse a source piece that a piece reads unless it is ``ok``, finished
    before the reading piece started, and (with ``path``) its output is the
    file its status recorded (the same size and time; the digest is in the
    status).

    Parameters
    ----------
    source : Piece
    path : Path, optional
        The source's output the piece reads.
    started : str, optional
        The reading piece's start (ISO); default the piece this process runs.

    Returns
    -------
    dict
        The source's status.

    Raises
    ------
    SourceNotReady
        With a message that names the source piece.
    """
    name = f"{_stage_folder(source.stage, tag)}/{source.name}"
    status = piece_status(run_dir, source, tag)
    if status is None:
        raise SourceNotReady(f"the source piece {name} has not run")
    if status.get("status") != "ok":
        raise SourceNotReady(
            f"the source piece {name} is {status.get('status')!r}: "
            f"{status.get('error', '')}"
        )
    started = started or _CURRENT.get("started")
    if started is not None and status["finished"] > started:
        raise SourceNotReady(
            f"the source piece {name} finished at {status['finished']}, after this "
            f"piece started at {started}"
        )
    if path is not None:
        recorded = {
            e["path"]: e for e in status.get("outputs", []) if isinstance(e, dict)
        }
        entry = recorded.get(str(path))
        stat = Path(path).stat() if Path(path).exists() else None
        if (
            entry is None
            or stat is None
            or (stat.st_size, stat.st_mtime_ns) != (entry["bytes"], entry["mtime_ns"])
        ):
            raise SourceNotReady(
                f"{path} is not the file its source piece {name} recorded"
            )
    return status


def _claim(run_dir: Path, piece: Piece, tag: str) -> bool:
    path = claim_path(run_dir, piece, tag)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(handle, f"{os.uname().nodename} {os.getpid()}\n".encode())
    os.close(handle)
    return True


#: :func:`_dependency`'s answer for a piece still to run or running.
_WAIT = object()


def _dependency(
    run_dir: Path,
    parent: Piece,
    planned: Sequence[Piece],
    queued: Sequence[Piece],
    tag: str,
    before: str | None,
) -> object:
    """Whether a piece can run as to one piece it depends on: None when that
    piece is ok, :data:`_WAIT` while it is still to run in this worker
    (``queued``) or runs in a live worker, else why it cannot (the piece then
    fails with it)."""
    name = f"{_stage_folder(parent.stage, tag)}/{parent.name}"
    if parent not in planned:
        return f"it depends on {name}, which is not planned"
    if finished(run_dir, parent, tag, before):
        return None
    if parent in queued:
        return _WAIT
    claim = claim_path(run_dir, parent, tag)
    if claim_alive(claim):
        return _WAIT
    if finished(run_dir, parent, tag, before):  # finished meanwhile
        return None
    status = piece_status(run_dir, parent, tag) or {}
    if status.get("status") == "failed":
        return f"it depends on {name}, which failed: {status.get('error', '')}"
    if claim.exists():
        return f"it depends on {name}, whose worker is gone (its claim is stale)"
    return f"it depends on {name}, which has not run"


def _next_piece(
    pending: Sequence[Piece], affinity: Callable | None, last: Piece | None
) -> Piece:
    """The free piece a worker takes next: with an affinity, the first of the
    same key as the piece it ran last; else the first."""
    if affinity is not None and last is not None:
        return next((p for p in pending if affinity(p) == affinity(last)), pending[0])
    return pending[0]


#: The seconds a worker waits before it looks again at the pieces a piece
#: depends on that another worker runs (:func:`run_pieces`).
DEPENDENCY_POLL_S = 5.0


def run_pieces(
    run_dir: Path,
    plan: object,
    planned: Sequence[Piece],
    work: Callable[[object, Piece], Sequence[Path]],
    *,
    depends_on: Callable[[object, Piece, str], Sequence[Piece]],
    affinity: Callable[[Piece], object] | None,
    code: Mapping,
    only: Sequence[str] = (),
    overwrite: bool = False,
    overwrite_before: str | None = None,
    tag: str = "",
    options: Mapping | None = None,
) -> dict[str, int]:
    """Run each piece of ``planned`` (one stage's) that is not finished and
    that no other worker holds; record each piece's status.

    A piece first removes the outputs its last status records
    (:func:`remove_outputs`), so that no output of an earlier run is left to
    be read; its status records each output as it is written, with its size
    and digest (:func:`record_output`), the code (:func:`code_state`), the
    response and the device.

    A piece that depends on others of the stage (``depends_on``) runs only when they are ok: while one is still to run in this worker or
    runs in a live worker (:func:`claim_alive`) it waits (the worker takes
    the other pieces meanwhile, and looks again every
    :data:`DEPENDENCY_POLL_S` seconds when none is left); when one failed,
    is not planned, has not run with no worker holding it, or its worker is
    gone, the piece fails, naming it. With an ``affinity``, a worker takes
    next the free piece of the same key as the one it ran last.

    Parameters
    ----------
    run_dir : Path
    plan : object
        The run's plan (``series_runner.Plan``), given to ``work`` and
        ``depends_on``; its ``response`` is recorded in each status.
    planned : sequence of Piece
        The stage's planned pieces (``series_runner.pieces``).
    work : callable
        (plan, piece) -> the outputs it wrote.
    depends_on : callable
        (plan, piece, tag) -> the pieces that must be ``ok`` before it runs.
    affinity : callable or None
        piece -> a key; a worker takes next a piece of the key it ran last.
    code : mapping
        The code the pieces run (:func:`code_state`), recorded in each status.
    only : sequence of str
        Piece names to run (empty: every piece).
    overwrite : bool
        Run again the pieces finished before ``overwrite_before`` (default:
        this call's start), once: a piece another worker ran again since is
        finished.
    overwrite_before : str, optional
        An ISO time (UTC); the launcher gives its start, so that the workers
        of one launch run each piece once.
    tag : str
        The settings of a stage that can run with several (its status and
        claims are kept apart by it; a family's own pieces read it).
    options : mapping, optional
        The stage's options that change what a piece stores (the fit stage's
        ``collinearity``), recorded in each piece's status (``options``).

    Returns
    -------
    dict
        The pieces ``ok``, ``failed``, ``skipped`` (finished) and ``held``
        (another worker's), in this call.
    """
    out = {"ok": 0, "failed": 0, "skipped": 0, "held": 0}
    before = None
    if overwrite:
        before = overwrite_before or datetime.now(UTC).isoformat()
    pending = [p for p in planned if not only or p.name in only]
    waiting, last, progressed = [], None, False
    while pending:
        piece = _next_piece(pending, affinity, last)
        pending.remove(piece)
        if finished(run_dir, piece, tag, before):
            out["skipped"] += 1
        else:
            blocked = None
            for parent in depends_on(plan, piece, tag):
                blocked = _dependency(
                    run_dir, parent, planned, pending + waiting, tag, before
                )
                if blocked is not None:
                    break
            if blocked is _WAIT:
                waiting.append(piece)
            elif not _claim(run_dir, piece, tag):
                out["held"] += 1
            elif finished(run_dir, piece, tag, before):  # finished while we claimed it
                claim_path(run_dir, piece, tag).unlink(missing_ok=True)
                out["skipped"] += 1
            else:
                run = (
                    work
                    if blocked is None
                    else partial(_refuse, f"the piece {piece.name} {blocked}")
                )
                out[_run_piece(run_dir, plan, piece, run, tag, code, options)] += 1
                last, progressed = piece, True
        if not pending and waiting:
            if not progressed:
                time.sleep(DEPENDENCY_POLL_S)
            pending, waiting, progressed = waiting, [], False
    return out


def _refuse(message: str, plan: object, piece: Piece) -> None:
    raise SourceNotReady(message)


def _run_piece(
    run_dir: Path,
    plan: object,
    piece: Piece,
    work: Callable[[object, Piece], Sequence[Path]],
    tag: str,
    code: Mapping,
    options: Mapping | None,
) -> str:
    """Run one claimed piece and record its status; returns ``"ok"`` or
    ``"failed"``."""
    stage = piece.stage
    old = piece_status(run_dir, piece, tag) or {}
    removed = remove_outputs(old)
    started = datetime.now(UTC).isoformat()
    clock = time.perf_counter()
    record = {
        "piece": dataclasses.asdict(piece),
        "name": piece.name,
        "tag": tag,
        "status": "running",
        "started": started,
        "removed_before_start": removed,
        "code": code,
        "commit": code["commit"],
        "response": plan.response,
        "options": dict(options or {}),
    }
    _CURRENT.clear()
    _CURRENT.update(
        run_dir=run_dir,
        piece=piece,
        tag=tag,
        started=started,
        outputs=[],
        record=record,
    )
    _write_status({**record, "outputs": []})
    try:
        print(f"[{stage}] {piece.name} ...", flush=True)
        work(plan, piece)
        record |= {"status": "ok"}
    except Exception as error:  # a failed piece is recorded; the others run
        record |= {
            "status": "failed",
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
        }
        print(f"[{stage}] {piece.name} FAILED: {record['error']}", flush=True)
    finally:
        record |= {
            "outputs": _CURRENT["outputs"],
            "finished": datetime.now(UTC).isoformat(),
            "seconds": time.perf_counter() - clock,
            "process_max_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / 1e6,
            "gpu_peak_bytes": _gpu_peak_bytes(),
            "device": dict(_DEVICE),
        }
        _write_status(record)
        _CURRENT.clear()
        claim_path(run_dir, piece, tag).unlink(missing_ok=True)
    return record["status"]


# --- The command line every stage shares ----------------------------------------------


def stage_parser(description: str, stages: Sequence[str]) -> argparse.ArgumentParser:
    """The options of a command that runs the pieces of one stage."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("stage", choices=list(stages))
    parser.add_argument("--run-dir", type=Path, required=True, help="The run folder.")
    parser.add_argument(
        "--piece", nargs="*", default=[], help="Run only these pieces (by name)."
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Run finished pieces again (once)."
    )
    parser.add_argument(
        "--overwrite-before",
        default=None,
        help="With --overwrite: rerun the pieces finished before this ISO time "
        "(the launcher's start); default this command's start.",
    )
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument(
        "--gpu",
        type=int,
        default=None,
        help="With --device gpu: the card (nvidia-smi index); default a free card.",
    )
    parser.add_argument(
        "--mem-fraction",
        type=float,
        default=0.5,
        help="With --device gpu: the share of the card JAX may take.",
    )
    parser.add_argument(
        "--workers-per-gpu",
        type=int,
        default=1,
        help="With --device gpu: the workers that share the card (one claim slot "
        "each; launch_series.py sets it).",
    )
    parser.add_argument(
        ALLOW_REAL,
        action="store_true",
        help="Allow a run whose response is the real event starts.",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="A summary stage: summarize the pieces that are ok when some planned "
        "piece is not (the tables and provenance say partial).",
    )
    return parser


def exit_on_failure(counts: Mapping[str, int]) -> None:
    """End a stage command with exit status 1 when a piece failed, so that a
    driver stops before the next stage."""
    if counts["failed"]:
        raise SystemExit(1)
