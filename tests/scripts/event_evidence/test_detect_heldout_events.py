"""The held-out event runner's driver: the epochs it runs and the inputs its
header records. One epoch's tables and checks are tested beside
``heldout_events_epoch`` (``tests/analysis/event_evidence/test_heldout_events_epoch.py``)."""

from __future__ import annotations

from continuum_swr_replay.paths import (
    EVENT_BIN_FACTS_DIR,
    EVENT_NONLOCAL_RESTRICTION_HELDOUT_EVENTS_DIR,
)
from scripts.event_evidence import detect_heldout_events as runner
from tests.support._analyzed_epochs import analyze

EPOCH = "j1620210706_02_r1_HPC"


def test_main_runs_the_analyzed_epochs_and_records_its_inputs(tmp_path, monkeypatch):
    ran = {}
    analyze(monkeypatch, [EPOCH])
    monkeypatch.setattr(runner, "event_table_path", lambda data_dir: tmp_path / "e")
    monkeypatch.setattr(runner, "file_input", lambda path: {"sha256": "a", "path": "e"})
    monkeypatch.setattr(runner, "run_input", lambda run_dir: {"sha256": run_dir.name})
    monkeypatch.setattr(runner, "provenance_record", lambda root: {})
    monkeypatch.setattr(runner, "run", lambda **kwargs: ran.update(kwargs))
    runner.main(["--data-dir", str(tmp_path), "--restriction-dir", "fold_fit"])
    assert ran["epochs"] == [EPOCH]
    assert ran["output"] == tmp_path / EVENT_NONLOCAL_RESTRICTION_HELDOUT_EVENTS_DIR
    assert ran["header"]["inputs"] == {
        "event_table": {"sha256": "a", "path": "e"},
        "nonlocal_restriction": {"sha256": "fold_fit"},
        "bin_facts": {"sha256": EVENT_BIN_FACTS_DIR},
    }
