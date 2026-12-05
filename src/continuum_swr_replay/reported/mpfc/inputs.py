"""The files the mpfc summary reads: the pinned mPFC series run and the
held-out stage of its cross-validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from continuum_swr_replay.paths import (
    MPFC_SERIES_HELDOUT,
    mpfc_series_root,
    mpfc_series_run_dir,
)


@dataclass(frozen=True)
class MpfcInputs:
    """The files the mpfc summary reads."""

    series_run: Path
    series_heldout: Path


def default_inputs() -> MpfcInputs:
    return MpfcInputs(
        series_run=mpfc_series_run_dir(),
        series_heldout=mpfc_series_root()
        / MPFC_SERIES_HELDOUT[0]
        / "heldout"
        / MPFC_SERIES_HELDOUT[1],
    )
