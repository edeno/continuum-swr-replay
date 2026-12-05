"""The files the behavior summary reads, and whether the fits among them are
current: :func:`fit_staleness` reads a fit's provenance sidecar.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from continuum_swr_replay.paths import (
    CONTENT_SERIES_RUN,
    RATE_SERIES_RUN,
    content_series_root,
    rate_series_root,
    series_heldout_dir,
)
from continuum_swr_replay.reported.values import (
    rel,
)
from continuum_swr_replay.runs.fit_provenance import (
    check_fit_provenance,
    fit_provenance_path,
    recorded_input_paths,
)


@dataclass(frozen=True)
class BehaviorInputs:
    """The files the behavior summary reads: the rate series run, its
    held-out stage, the content series run and its held-out stage."""

    rate_run: Path
    rate_heldout: Path
    content_run: Path
    content_heldout: Path


def default_inputs() -> BehaviorInputs:
    return BehaviorInputs(
        rate_run=rate_series_root() / RATE_SERIES_RUN,
        rate_heldout=series_heldout_dir("rate"),
        content_run=content_series_root() / CONTENT_SERIES_RUN,
        content_heldout=series_heldout_dir("content"),
    )


def fit_staleness(*artifacts: Path) -> str | None:
    """Why the values read from fitted ``artifacts`` are pending, or None.

    A fit's provenance sidecar records the SHA-256 of each table and upstream
    fit it read. A fit with no sidecar, one that records no input, or one that
    records other inputs than the current ones, cannot be tied to the current
    data.
    """
    notes = []
    for artifact in artifacts:
        sidecar = fit_provenance_path(artifact)
        if not sidecar.exists():
            notes.append(
                f"{rel(artifact)} has no provenance record; refit before citing"
            )
            continue
        inputs = recorded_input_paths(artifact)
        if not inputs:
            notes.append(
                f"{rel(artifact)} records no input it was fit on; refit before citing"
            )
            continue
        stale = check_fit_provenance(artifact, inputs)
        if stale:
            notes.append(
                f"{rel(artifact)} was fit on other inputs than the current ones "
                f"({', '.join(stale)}); refit before citing"
            )
    return "; ".join(notes) or None
