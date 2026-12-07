"""The restriction-window runner's driver: the header's inputs and note, and the
checks that stop a run before any epoch. One epoch is tested beside
``restriction_windows`` (``tests/analysis/event_evidence/test_restriction_windows_epoch.py``)."""

import pytest

from continuum_swr_replay.analysis.event_evidence import restriction_windows as rw
from continuum_swr_replay.paths import (
    EVENT_NONLOCAL_RESTRICTION_DIR,
    EVENT_TETRODE_HOLDOUT_DIR,
)
from scripts.event_evidence import sum_nonlocal_restriction_windows as runner
from tests.support._analyzed_epochs import analyze

EPOCH = "wilbur20210329_02_r1_HPC"


def _main_header(
    tmp_path,
    monkeypatch,
    holdout_inputs: dict,
    event_table: str = "a",
    holdout_settings: dict | None = None,
    argv: tuple[str, ...] = (),
) -> dict | None:
    """Run ``main`` with its inputs' digests and the held-out tetrode run's
    manifest replaced (its settings by default those of a run on folds of
    whole trials); return the header it ran the epochs under, or None when
    it ran none. Participation tables have digest ``"b"``."""
    ran = {}
    manifests = {
        EVENT_TETRODE_HOLDOUT_DIR: {
            "settings": (
                {"n_folds": 5, "fold_design": "trials"}
                if holdout_settings is None
                else holdout_settings
            ),
            "inputs": holdout_inputs,
            "epochs": {EPOCH: {"status": "ok"}},
        },
        EVENT_NONLOCAL_RESTRICTION_DIR: {"epochs": {EPOCH: {"status": "ok"}}},
    }
    monkeypatch.setattr(runner, "event_table_path", lambda data_dir: tmp_path / "e")
    monkeypatch.setattr(
        runner, "file_input", lambda path: {"sha256": event_table, "path": "e"}
    )
    monkeypatch.setattr(
        runner, "participation_input", lambda data_dir: {"sha256": "b", "path": "p"}
    )
    monkeypatch.setattr(runner, "run_input", lambda run_dir: {"sha256": run_dir.name})
    monkeypatch.setattr(runner, "provenance_record", lambda root: {})
    monkeypatch.setattr(runner, "read_manifest", lambda folder: manifests[folder.name])
    monkeypatch.setattr(runner, "run", lambda **kwargs: ran.update(kwargs))
    monkeypatch.setattr(runner, "gather", lambda *args: ran.update(gather=1))
    analyze(monkeypatch, [EPOCH])
    runner.main(["--data-dir", str(tmp_path), *argv])
    assert ran["epochs"] == [EPOCH]
    return ran["header"]


def test_the_held_out_tetrode_runs_event_table_adds_no_note(tmp_path, monkeypatch):
    """The run on the held-out tetrode run's own event table keeps the header
    it had, so its records resume."""
    header = _main_header(
        tmp_path,
        monkeypatch,
        {"event_table": {"sha256": "a"}, "event_participation": {"sha256": "b"}},
    )
    assert set(header["settings"]) == {"contrasts"}


def test_another_event_table_runs_with_a_note_of_both_digests(
    tmp_path, monkeypatch, caplog
):
    header = _main_header(
        tmp_path,
        monkeypatch,
        {"event_table": {"sha256": "z"}, "event_participation": {"sha256": "b"}},
    )
    note = header["settings"][rw.EVENT_TABLE_NOTE]
    assert note["event_table_sha256"] == "a"
    assert note["tetrode_holdout_event_table_sha256"] == "z"
    assert "not the one the held-out tetrode run read" in note["note"]
    assert "will be pending" in caplog.text


def test_other_participation_tables_stop_the_run(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="event_participation"):
        _main_header(
            tmp_path,
            monkeypatch,
            {"event_table": {"sha256": "a"}, "event_participation": {"sha256": "c"}},
        )
    # with another event table as well: still stopped
    with pytest.raises(ValueError, match="event_participation"):
        _main_header(
            tmp_path,
            monkeypatch,
            {"event_table": {"sha256": "z"}, "event_participation": {"sha256": "c"}},
        )


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"n_folds": 5, "margin_bins": 2}, "fold_design None, not 'trials'"),
        (
            {"n_folds": 5, "fold_design": "contiguous"},
            "fold_design 'contiguous', not 'trials'",
        ),
    ],
    ids=["no fold design", "another design"],
)
@pytest.mark.parametrize("argv", [(), ("--gather",)], ids=["run", "gather"])
def test_a_held_out_tetrode_run_not_on_trial_folds_stops_the_run(
    tmp_path, monkeypatch, settings, message, argv
):
    """The window spike counts come from the held-out tetrode run: a run of
    an older fold design (none recorded, or another) is refused before any
    epoch runs and before a gather."""
    with pytest.raises(ValueError, match=message):
        _main_header(
            tmp_path,
            monkeypatch,
            {"event_table": {"sha256": "a"}, "event_participation": {"sha256": "b"}},
            holdout_settings=settings,
            argv=argv,
        )
