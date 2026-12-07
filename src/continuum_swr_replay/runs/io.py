"""How a run writes its files: atomically, as strict JSON, and with their hashes;
and how a reader finds a run's epochs.

The runners' per-epoch outputs, manifests, canonical tables, stored fits and
caches are written through ``tables.io.write_atomically`` (the one atomic
write, below this package so ``tables.io.write_table`` shares it), so a crash
or a kill never leaves a half-written file under its final name, and a reader
that trusts any file that exists (a resume, a cache) never reads one.
:func:`replace_outputs` writes one epoch's files as a set. The summary CSVs
and the figures that scripts write (``to_csv``, ``savefig``) are plain writes,
not atomic. Records go through :func:`json_ready` before
:func:`write_json`, which refuses NaN and infinity.

A run folder holds ``manifest.json`` (:func:`read_manifest`) with a record of
each epoch; only the epochs it marks ``ok`` are read (:func:`ok_epochs`), and
each epoch's table is ``{identifier}_{name}.parquet`` (:func:`output_path`,
:func:`ok_table_paths`).

The module is named ``io`` like the standard-library module on purpose: the
interpreter loads ``io`` at startup, so a tool run from inside this directory
still gets the standard one, and ``<package>.io`` is a common name for a
package's file handling (``tests/repository/test_package_dir_shadows_no_stdlib.py``
exempts the modules the interpreter preloads).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import shutil
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from continuum_swr_replay.data_loaders.epoch_register import (
    analyzed_epoch_ids,
    coverage_refusal,
    files_by_epoch,
)
from continuum_swr_replay.paths import (
    PROCESSED_DATA_DIR_ENV,
    processed_data_dir,
    repository_root,
)
from continuum_swr_replay.tables.io import write_atomically, write_table

__all__ = [
    "DATA_ROOT_MARK",
    "analyzed_decodes",
    "analyzed_run_epochs",
    "array_sha256",
    "file_record",
    "files_record",
    "files_sha256",
    "is_nonempty_file",
    "json_ready",
    "ok_epochs",
    "ok_table_paths",
    "read_complete_run",
    "output_path",
    "read_manifest",
    "recorded_output",
    "rel",
    "remove_unanalyzed_epoch_files",
    "replace_outputs",
    "requested_analyzed",
    "sha256_file",
    "write_json",
]


def sha256_file(path: str | Path, *, chunk_bytes: int = 1 << 20) -> str:
    """Return the hex sha256 of a file, read in chunks (no whole-file load)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def files_sha256(paths: Iterable[str | Path]) -> str:
    """One hex sha256 over a set of files: each file's name, then its sha256.

    The files are taken in sorted path order, so the digest does not depend on
    the order given. It changes when a file's bytes or name change, or a file
    is added or removed; the folders the files sit in do not enter it.
    """
    digest = hashlib.sha256()
    for path in sorted(Path(path) for path in paths):
        digest.update(path.name.encode())
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


DATA_ROOT_MARK = f"${PROCESSED_DATA_DIR_ENV}"
"""How a shown path starts when it lies under the data root
(``paths.processed_data_dir``) and not under the folder it is shown from: the
rest of the path is relative to the data root."""


def rel(path: Path) -> str:
    """``path`` as a builder names an input in a value's ``source``, and as a
    figure's record and a stale input's reason name it: relative to the
    repository when it is under it, else relative to the data root after
    :data:`DATA_ROOT_MARK` (``$CSR_PROCESSED_DATA_DIR/...``) when it is under
    that (:func:`_shown`)."""
    return _shown(Path(path), repository_root())


def _relative(path: Path, root: Path) -> str | None:
    """``path`` relative to ``root`` when it is under it, before or after
    symlinks are followed (a worktree's ``Processed-Data`` is often a link);
    else None."""
    for candidate, base in (
        (path.absolute(), root.absolute()),
        (path.resolve(), root.resolve()),
    ):
        if candidate.is_relative_to(base):
            return str(candidate.relative_to(base))
    return None


def _shown(path: Path, root: Path) -> str:
    """``path`` relative to ``root`` when it is under it; else relative to the
    data root after :data:`DATA_ROOT_MARK` when it is under that; else as
    given."""
    shown = _relative(path, root)
    if shown is not None:
        return shown
    data = _relative(path, processed_data_dir())
    if data is None:
        return str(path)
    return DATA_ROOT_MARK if data == "." else f"{DATA_ROOT_MARK}/{data}"


def file_record(path: Path, root: Path) -> dict[str, Any]:
    """An input file's path (relative to ``root`` when under it) and sha256."""
    return {"path": _shown(path, root), "sha256": sha256_file(path)}


def files_record(
    name: str, paths: Iterable[Path], root: Path, note: str = ""
) -> dict[str, Any]:
    """Many input files as one record: their count and one sha256 over each
    file's name and sha256, in sorted order (``runs.io.files_sha256``)."""
    paths = sorted(paths)
    folder = _shown(paths[0].parent, root) if paths else ""
    record: dict[str, Any] = {
        "path": f"{folder}/{name}",
        "n_files": len(paths),
        "sha256": files_sha256(paths),
    }
    if note:
        record["note"] = note
    return record


def array_sha256(values: NDArray) -> str:
    """The sha256 of an array's float64 bytes, in C order."""
    return hashlib.sha256(
        np.ascontiguousarray(values, dtype=np.float64).data
    ).hexdigest()


def json_ready(value: Any) -> Any:
    """``value`` in strict JSON types, for a manifest or a record.

    Mappings (``MappingProxyType`` included) become dicts with string keys;
    arrays, lists and tuples become lists; numpy scalars become Python ones;
    and a non-finite float becomes None. Anything else is returned as it is.
    """
    if isinstance(value, Mapping):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, list | tuple | np.ndarray):
        return [json_ready(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(
    path: Path,
    content: object,
    *,
    indent: int | None = None,
    default: Callable[[Any], Any] | None = None,
    sort_keys: bool = False,
    final_newline: bool = False,
) -> None:
    """Write `content` as strict JSON (no NaN or infinity), atomically.

    Parameters
    ----------
    path : Path
        The file; its folder is created if missing.
    content : object
        JSON-ready (:func:`json_ready`).
    indent : int, optional
        ``json.dumps``' indent; None (the default) writes one line.
    default : callable, optional
        ``json.dumps``' ``default``, for an object JSON cannot hold; None
        (the default) refuses one. The state-evidence runner passes ``str``.
    sort_keys : bool, optional
        ``json.dumps``' ``sort_keys``.
    final_newline : bool, optional
        End the file with a newline.

    Raises
    ------
    ValueError
        If `content` holds a non-finite float.
    TypeError
        If `content` holds an object JSON cannot hold and `default` is None.
    """
    text = json.dumps(
        content, indent=indent, allow_nan=False, default=default, sort_keys=sort_keys
    ) + ("\n" if final_newline else "")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomically(path, lambda temporary: temporary.write_text(text))


def replace_outputs(
    paths: Mapping[str, Path], outputs: Mapping[str, pd.DataFrame | Mapping]
) -> dict[str, dict[str, str]]:
    """Write an epoch's outputs and remove its others; on a failure, remove all.

    The folder then matches the manifest: an output not made this time keeps
    no file from an earlier run, and a write that fails (or is interrupted)
    removes every one of `paths` before re-raising, so no part set is left.

    Parameters
    ----------
    paths : Mapping[str, Path]
        Every file the epoch can write, by output name.
    outputs : Mapping[str, pd.DataFrame | Mapping]
        By name in `paths`: a table, written as parquet with its ``attrs``
        (``tables.io.write_table``), or any other content, written as strict
        JSON (``write_json``).

    Returns
    -------
    dict[str, dict[str, str]]
        Each written file's ``path`` and ``sha256``, by name.

    Raises
    ------
    ValueError
        If `outputs` names an output not in `paths` (a misspelt name would
        otherwise drop that output without a word); nothing is written or
        removed.
    """
    unknown = sorted(set(outputs) - set(paths))
    if unknown:
        raise ValueError(
            f"replace_outputs: outputs {unknown} are not among the epoch's files "
            f"{sorted(paths)}; name each output as its output_paths entry does"
        )
    written = {}
    try:
        for name, path in paths.items():
            if name not in outputs:
                path.unlink(missing_ok=True)
                continue
            content = outputs[name]
            if isinstance(content, pd.DataFrame):
                write_table(content, path)
            else:
                write_json(path, content)
            written[name] = {"path": str(path), "sha256": sha256_file(path)}
    except BaseException:
        for path in paths.values():
            path.unlink(missing_ok=True)
        raise
    return written


def is_nonempty_file(path: Path) -> bool:
    """Return whether an artifact component was completely materialized.

    Parameters
    ----------
    path : Path
        Component to test.

    Returns
    -------
    bool
        True when the path is a regular file of non-zero size.
    """
    return path.is_file() and path.stat().st_size > 0


def output_path(identifier: str, output_dir: Path, name: str) -> Path:
    """Where an epoch's table `name` is in the run folder `output_dir`."""
    return output_dir / f"{identifier}_{name}.parquet"


def read_manifest(run_dir: Path, *, names_folder: bool = False) -> dict:
    """The run's ``manifest.json``, with its record of each epoch.

    Parameters
    ----------
    run_dir : Path
        The run folder.
    names_folder : bool, optional
        Also require the manifest's ``run_id`` to be the folder's name, so a
        folder copied or renamed from another run is not read as this one. A
        runner whose run id names its folder records it; the state-evidence
        run records none.

    Raises
    ------
    ValueError
        If the run has no manifest, it cannot be read as JSON, it holds no
        ``epochs`` record, or (with `names_folder`) it names another run.
    """
    path = run_dir / "manifest.json"
    try:
        manifest = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"no readable run manifest at {path}: {error}") from error
    if not isinstance(manifest, dict) or not isinstance(manifest.get("epochs"), dict):
        raise ValueError(f"no readable run manifest at {path}: no epochs record")
    if names_folder and manifest.get("run_id") != run_dir.name:
        raise ValueError(
            f"{path} is run {manifest.get('run_id')!r}, not the folder's "
            f"{run_dir.name!r}"
        )
    return manifest


def recorded_output(path: Path, record: Mapping, name: str) -> str:
    """Check a run's output file against its epoch's manifest record; return its
    sha256.

    Parameters
    ----------
    path : Path
        The file.
    record : Mapping
        The epoch's manifest record, whose ``outputs[name]["sha256"]`` is the
        file's sha256 when the runner wrote it.
    name : str
        The output's name in the record.

    Raises
    ------
    ValueError
        If the file is missing, or its sha256 is not the recorded one (an
        output recorded without a sha256 is a mismatch).
    """
    if not path.exists():
        raise ValueError(f"{path.name} is missing from {path.parent}")
    output = (record.get("outputs") or {}).get(name)
    expected = output.get("sha256") if isinstance(output, Mapping) else None
    sha = sha256_file(path)
    if sha != expected:
        raise ValueError(
            f"{path.name} has sha256 {sha[:12]}, not the {str(expected)[:12]} the "
            "manifest recorded"
        )
    return sha


def ok_epochs(manifest: Mapping) -> list[str]:
    """The epochs the run's manifest marks ``ok``, sorted: the only epochs of a
    run that are read. A failed epoch's tables, or tables a manifest does not
    know, may still be in the run folder."""
    return sorted(i for i, r in manifest["epochs"].items() if r["status"] == "ok")


def requested_analyzed(requested: Iterable[str] | None = None) -> list[str]:
    """The epoch register's analyzed epochs, or the ``requested`` ones of them
    (a partial run's ``--epochs``), sorted.

    Raises
    ------
    ValueError
        If a requested epoch is not analyzed.
    """
    analyzed = analyzed_epoch_ids()
    if not requested:
        return analyzed
    requested = set(requested)
    if other := sorted(requested - set(analyzed)):
        raise ValueError(f"not analyzed epochs: {other}")
    return [epoch_id for epoch_id in analyzed if epoch_id in requested]


def analyzed_run_epochs(
    manifest: Mapping, source: str, requested: Iterable[str] | None = None
) -> list[str]:
    """The epochs a writer makes from an upstream run: the epoch register's
    analyzed epochs (or the ``requested`` ones of them), each of which the
    upstream run's manifest must mark ``ok``.

    Parameters
    ----------
    manifest : Mapping
        The upstream run's manifest (:func:`read_manifest`).
    source : str
        The upstream run, for the message.
    requested : iterable of str, optional
        A partial run's epochs (``--epochs``).

    Raises
    ------
    ValueError
        If a requested epoch is not analyzed, or the upstream run does not mark
        an analyzed epoch ok.
    """
    analyzed = requested_analyzed(requested)
    records = manifest["epochs"]
    not_ok = [
        epoch_id
        for epoch_id in analyzed
        if records.get(epoch_id, {}).get("status") != "ok"
    ]
    if not_ok:
        raise ValueError(
            f"{source} does not mark {len(not_ok)} analyzed epochs ok: {not_ok[:3]}"
        )
    return analyzed


def analyzed_decodes(
    run: Path, requested: Iterable[str] | None = None
) -> list[tuple[str, str]]:
    """The epochs a writer makes from the event features run ``run``
    (:func:`analyzed_run_epochs`), each with the SHA-256 of the decode frame
    the run recorded for it."""
    manifest = read_manifest(run)
    return [
        (epoch_id, manifest["epochs"][epoch_id]["decode"]["sha256"])
        for epoch_id in analyzed_run_epochs(manifest, str(run), requested)
    ]


def ok_table_paths(run_dir: Path, name: str) -> list[Path]:
    """Table ``name`` of each epoch the run's manifest marks ``ok``, in the
    order of :func:`ok_epochs`; an empty list when it marks none.

    Raises
    ------
    ValueError
        If the run has no readable manifest (:func:`read_manifest`).
    """
    return [
        output_path(identifier, run_dir, name)
        for identifier in ok_epochs(read_manifest(run_dir))
    ]


def read_complete_run(
    run_dir: Path,
    name: str,
    expected: Iterable[str] | None = None,
    *,
    draft: bool = False,
) -> pd.DataFrame:
    """Table ``name`` of every epoch of a run whose manifest marks each one ok.

    Parameters
    ----------
    run_dir : Path
    name : str
    expected : iterable of str, optional
        The epochs the run must hold, no more and no fewer (the analyzed
        epochs, for a reader that reports on the cohort).
    draft : bool, optional
        The draft reading (a figure's ``--draft``): the run's epochs outside
        ``expected`` are left out instead of refused; each of ``expected``
        must still be held and ok.

    Raises
    ------
    ValueError
        If the run has no readable manifest, its manifest marks an epoch other
        than ok, it marks none, or its epochs are not ``expected``
        (``epoch_register.coverage_refusal``'s message).
    """
    manifest = read_manifest(run_dir)
    read = [
        epoch_id
        for epoch_id in manifest["epochs"]
        if not draft or epoch_id in set(expected)
    ]
    failed = sorted(set(read) - set(ok_epochs(manifest)))
    if failed:
        raise ValueError(f"{len(failed)} epochs of {run_dir} are not ok: {failed[:3]}")
    if expected is not None:
        reason = coverage_refusal(
            manifest["epochs"], str(run_dir), expected, ignore_outside=draft
        )
        if reason is not None:
            raise ValueError(reason)
    paths = ok_table_paths(run_dir, name)
    if draft:
        paths = [
            output_path(epoch_id, run_dir, name)
            for epoch_id in ok_epochs(manifest)
            if epoch_id in set(read)
        ]
    if not paths:
        raise ValueError(f"the manifest of {run_dir} marks no epoch")
    return pd.concat(map(pd.read_parquet, paths), ignore_index=True)


def remove_unanalyzed_epoch_files(folder: Path, pattern: str) -> list[str]:
    """Remove from a per-epoch output's folder everything of the epochs the
    register does not analyze, and name them in the log: the end of a complete
    run of a writer, so the folder holds the analyzed epochs' files only.

    Parameters
    ----------
    folder : Path
        The output's folder.
    pattern : str
        The glob of one file per epoch, whose ``*`` is the epoch id
        (``epoch_register.files_by_epoch``), such as ``"*.parquet"``,
        ``"*_events.parquet"`` or ``"*/metrics.parquet"``. Every entry of
        `folder` named for an epoch it finds outside the cohort (the epoch id,
        then ``_`` or ``.``, or the epoch's own folder) is removed.

    Returns
    -------
    list of str
        The epochs removed, sorted.
    """
    analyzed = set(analyzed_epoch_ids())
    other = sorted(set(files_by_epoch(folder, pattern)) - analyzed)
    entries = sorted(folder.iterdir()) if other else []
    for epoch_id in other:
        for path in entries:
            if path.name != epoch_id and not path.name.startswith(
                (f"{epoch_id}_", f"{epoch_id}.")
            ):
                continue
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
    if other:
        logging.getLogger(__name__).warning(
            "removed the files of %d epochs outside the cohort from %s: %s",
            len(other),
            folder,
            ", ".join(other),
        )
    return other
