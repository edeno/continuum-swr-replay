"""The epochs a per-epoch runner measures (``per_epoch_run.epochs_to_measure``)."""

from __future__ import annotations

from continuum_swr_replay import pinned_runs
from continuum_swr_replay.runs import per_epoch_run
from tests.support._analyzed_epochs import analyze


def test_the_epochs_are_the_pinned_features_runs_when_called(
    processed_data_root, monkeypatch
):
    """The event features run is read from ``pinned_runs`` at the call, so a pin
    replaced after the import is the run whose decodes are taken."""
    monkeypatch.setattr(pinned_runs, "STATE_SPACE_FEATURES_RUN", "patched_run")
    analyze(monkeypatch, ["e1"])
    read = []
    monkeypatch.setattr(
        per_epoch_run,
        "analyzed_decodes",
        lambda run, requested: read.append(run) or [("e1", "d")],
    )

    assert per_epoch_run.epochs_to_measure(["e1"], "the table") == [("e1", "d")]
    assert [run.name for run in read] == ["patched_run"]
