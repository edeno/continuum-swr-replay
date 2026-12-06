"""Whether an output was made from the current inputs.

A measurement run records the SHA-256 of each input it read in its
``manifest.json`` (:func:`read_output_manifest`, :func:`recorded_sha256`). A
reader hashes the current input and compares. A fitted model's sidecar is read
by ``runs.fit_provenance``. Why an output is stale for one of its inputs is
:func:`input_staleness` (for the canonical event table,
:func:`event_table_staleness`; for a run it read, :func:`run_staleness`).

The functions here read; the summary builders write the pending notes from
what they return.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from continuum_swr_replay.paths import repository_root
from continuum_swr_replay.runs.epoch_records import MANIFEST
from continuum_swr_replay.runs.io import file_record, rel

__all__ = [
    "event_table_staleness",
    "input_staleness",
    "read_output_manifest",
    "recorded_sha256",
    "run_staleness",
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


def input_staleness(
    manifest: dict, name: str, current_sha256: str, what: str, adjective: str, noun: str
) -> str | None:
    """Why an output is stale for one of its inputs, or None.

    ``manifest`` records the input's SHA-256 under ``name`` or ``inputs.<name>``
    (``runs.staleness.recorded_sha256``); an output recording none cannot be
    tied to the current input and is treated as stale.
    """
    recorded = recorded_sha256(manifest, name)
    if recorded is None:
        return f"{what} records no {adjective} SHA-256; rerun it before citing"
    if recorded != current_sha256:
        return (
            f"{what} was made from another {noun} than the current one "
            f"(sha256 {recorded[:12]}, current {current_sha256[:12]}); rerun it "
            "before citing"
        )
    return None


def event_table_staleness(manifest: dict, current_sha256: str, what: str) -> str | None:
    """Why an output made from the canonical event table is stale, or None."""
    return input_staleness(
        manifest, "event_table", current_sha256, what, "event-table", "event table"
    )


def run_staleness(manifest: dict, folder: Path, name: str, run_dir: Path) -> str | None:
    """Why the output in ``folder`` (its ``manifest``) is stale for the run
    ``name`` in ``run_dir`` that it read, or None: it records no digest of that
    run's manifest, or another than the current one."""
    return input_staleness(
        manifest,
        name,
        file_record(run_dir / MANIFEST, repository_root())["sha256"],
        rel(folder),
        f"{name} run",
        f"{name} run",
    )
