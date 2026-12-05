"""The files the mpfc summary reads: the pinned mPFC series run and the
held-out stage of its cross-validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from continuum_swr_replay.paths import mpfc_series_run_dir, series_heldout_dir


@dataclass(frozen=True)
class MpfcInputs:
    """The files the mpfc summary reads."""

    series_run: Path
    series_heldout: Path


def default_inputs() -> MpfcInputs:
    return MpfcInputs(
        series_run=mpfc_series_run_dir(),
        series_heldout=series_heldout_dir("mpfc"),
    )
