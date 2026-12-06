"""The files the mpfc summary reads: the pinned mPFC series run and the
held-out stage of its cross-validation (``run_reader.pinned_folders``)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from continuum_swr_replay.analysis.replay_models.mpfc.run_reader import pinned_folders


@dataclass(frozen=True)
class MpfcInputs:
    """The files the mpfc summary reads."""

    series_run: Path
    series_heldout: Path


def default_inputs() -> MpfcInputs:
    series_run, series_heldout = pinned_folders()
    return MpfcInputs(series_run=series_run, series_heldout=series_heldout)
