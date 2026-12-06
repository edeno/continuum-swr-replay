"""The files the mpfc summary reads by default: the pinned mPFC series run and
the held-out stage of its cross-validation."""

from __future__ import annotations

from continuum_swr_replay import paths, pinned_runs
from continuum_swr_replay.reported.mpfc.inputs import default_inputs


def test_the_default_inputs_are_the_pinned_runs(processed_data_root):
    inputs = default_inputs()
    run, settings = pinned_runs.MPFC_SERIES_HELDOUT

    assert inputs.series_run == paths.mpfc_series_root() / pinned_runs.MPFC_SERIES_RUN
    assert inputs.series_heldout == (
        paths.mpfc_series_root() / run / "heldout" / settings
    )
