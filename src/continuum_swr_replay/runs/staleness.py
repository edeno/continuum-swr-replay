"""Whether an output was made from the current inputs.

A measurement run records the SHA-256 of each input it read in its
``manifest.json`` (:func:`read_output_manifest`, :func:`recorded_sha256`). A
reader hashes the current input and compares. A fitted model's sidecar is read
by ``runs.fit_provenance``.

The functions here read; the summary builders write the pending notes from
what they return.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

__all__ = [
    "read_output_manifest",
    "recorded_sha256",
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
