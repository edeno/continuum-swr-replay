"""Whether an output was made from the current inputs.

An output records the SHA-256 of each input it read: a measurement run in its
``manifest.json`` (:func:`recorded_sha256`), a PFC bundle or session table in
its provenance record under the names :func:`table_hashes` gives. A reader
hashes the current inputs and counts the records that name another digest
(:func:`stale_counts`). A fitted model's sidecar is read by
``runs.fit_provenance``.

The functions here read and compare; the summary builders write the pending
notes from what they return.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from continuum_swr_replay.runs.io import sha256_file

__all__ = [
    "read_output_manifest",
    "recorded_sha256",
    "stale_counts",
    "table_hashes",
]


def read_output_manifest(folder: Path) -> dict:
    """The ``manifest.json`` a measurement wrote in ``folder``, as recorded.

    Unlike ``runs.io.read_manifest`` it asks for no per-epoch record: a
    measurement over the whole cohort (a bootstrap, a reference) keeps none.
    """
    return json.loads((folder / "manifest.json").read_text())


def recorded_sha256(manifest: Mapping[str, Any], name: str) -> str | None:
    """The SHA-256 a manifest records for input ``name``, or None.

    A manifest records it under ``name`` or ``inputs.<name>``, as
    ``{"sha256": ...}``.
    """
    return (manifest.get(name) or manifest.get("inputs", {}).get(name) or {}).get(
        "sha256"
    )


def stale_counts(
    records: Iterable[Mapping[str, Any]], current: Mapping[str, str]
) -> dict[str, int]:
    """For each input of ``current``, how many ``records`` record another SHA-256.

    Parameters
    ----------
    records : iterable of Mapping
        Each output's record: input name -> the SHA-256 it was made from. A
        record without the name counts as another digest.
    current : Mapping of str to str
        Input name -> the current file's SHA-256 (:func:`table_hashes`).

    Returns
    -------
    dict of str to int
        Input name -> the number of records that differ, in ``current``'s order.
    """
    records = list(records)
    return {
        name: sum(record.get(name) != sha for record in records)
        for name, sha in current.items()
    }


def table_hashes(event_table: Path, stop_table: Path) -> dict[str, str]:
    """The SHA-256 of the canonical event and stop tables, under the names a
    PFC bundle's or session table's provenance records them by."""
    return {
        "canonical_event_table_sha256": sha256_file(event_table),
        "stop_table_sha256": sha256_file(stop_table),
    }
