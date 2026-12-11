"""The rule for a failed epoch in the runners that write one table per epoch
from the canonical event table (``runs.per_epoch_run``): an epoch whose
measure raises is recorded, the other epochs are written, the manifest is
written with the failed epoch's record, no file is removed, and the run exits
with an error naming the epoch. The measures are stubbed; they are tested in
``tests/analysis/event_properties``."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytest

from continuum_swr_replay import pinned_runs
from continuum_swr_replay.analysis.event_definition.analysis_rules import (
    analysis_rules,
)
from continuum_swr_replay.analysis.event_properties import content_along_arms
from continuum_swr_replay.paths import (
    CONTENT_ALONG_ARMS_DIR,
    CONTENT_MASS_ALONG_ARMS_DIR,
    EVENT_SPEED_DIR,
    EVENT_START_REST_THETA_DIR,
    RIPPLE_CLASS_STRUCTURE_DIR,
    processed_data_dir,
    replay_content_dir,
    table_path,
)
from scripts.event_properties import measure_content_along_arms as along
from scripts.event_properties import measure_content_mass_along_arms as mass
from scripts.event_properties import measure_event_speed as speed
from scripts.event_properties import measure_event_start_and_rest_theta as theta
from scripts.event_properties import measure_ripple_class_structure as structure
from tests.support._analyzed_epochs import analyze

GOOD, BAD = "j1620210706_02_r1_HPC", "j1620210706_04_r2_HPC"

EVENTS = pd.DataFrame(
    {
        "animal": "j16",
        "session_date": 20210706,
        "epoch": ["02_r1", "04_r2"],
        "event_id": pd.Series([1, 2], dtype="uint64"),
        "non_local_event": [1, 1],
        "event_start_s": [0.2, 0.4],
        "event_end_s": [0.25, 0.45],
        "visit_context": "in_visit",
        "time_since_visit_start_s": 1.0,
    }
)


def _pool(*args, mp_context=None, **kwargs):
    """The runners' process pool, replaced by threads."""
    return ThreadPoolExecutor(*args, **kwargs)


def _measure(job):
    """One epoch's table; the second epoch raises."""
    identifier = job[0]
    if identifier == BAD:
        raise ValueError(f"{identifier}: simulated failure")
    return pd.DataFrame({"event_id": [1], "epoch_id": [identifier]})


# (module, argv, output folder, whether it writes a manifest)
RUNNERS = {
    "speed": (speed, [], EVENT_SPEED_DIR, True),
    "theta": (theta, [], EVENT_START_REST_THETA_DIR, True),
    "along": (along, [], CONTENT_ALONG_ARMS_DIR, True),
    "mass": (mass, [], CONTENT_MASS_ALONG_ARMS_DIR, True),
    "structure": (
        structure,
        ["measure"],
        f"{RIPPLE_CLASS_STRUCTURE_DIR}/criterion",
        False,
    ),
}


def _reader(module):
    """Where a runner reads its events and epochs: the content-along-arms
    runners through ``content_along_arms.sequence_bins_by_epoch``."""
    return content_along_arms if module in (along, mass) else module


@pytest.fixture(params=sorted(RUNNERS))
def runner(request, processed_data_root, monkeypatch):
    module, argv, folder, has_manifest = RUNNERS[request.param]
    for name in ("event_table", "event_sequence_table"):
        path = table_path(name, replay_content_dir())
        path.parent.mkdir(parents=True, exist_ok=True)
        if name == "event_table":
            EVENTS.to_parquet(path)
        else:
            EVENTS[["animal", "session_date", "epoch", "event_id"]].assign(
                time=0.2
            ).to_parquet(path)
    reader = _reader(module)
    monkeypatch.setattr(
        reader,
        "read_swr_table",
        lambda path, columns=None: pd.read_parquet(path, columns=columns),
    )
    monkeypatch.setattr(
        reader, "epochs_to_measure", lambda *args: [(GOOD, "d"), (BAD, "d")]
    )
    monkeypatch.setattr(module, "measure_epoch", _measure)
    monkeypatch.setattr(module, "ProcessPoolExecutor", _pool)
    if module is theta:
        monkeypatch.setattr(module, "session_cache_record", lambda ids: list(ids))
        # the stub entries hold no rules: the record of the code's
        monkeypatch.setattr(
            module, "analysis_rules", lambda visits_of: analysis_rules()
        )
    analyze(monkeypatch, [GOOD, BAD])
    output = processed_data_dir() / folder
    output.mkdir(parents=True)
    # a file of an epoch outside the cohort, which only a complete run removes
    (output / "other20200101_02_r1_HPC.parquet").write_text("")
    return module, argv, output, has_manifest


def test_a_failed_epoch_is_recorded_the_rest_written_and_the_run_exits(runner):
    module, argv, output, has_manifest = runner

    with pytest.raises(SystemExit, match=f"1 epochs failed: {BAD}"):
        module.main(argv)

    assert (output / f"{GOOD}.parquet").exists()
    assert not (output / f"{BAD}.parquet").exists()
    assert (output / "other20200101_02_r1_HPC.parquet").exists()
    if has_manifest:
        manifest = json.loads((output / "manifest.json").read_text())
        assert manifest["epochs"] == [GOOD]
        assert manifest["n_epochs"] == 1
        assert manifest["failed"][BAD]["status"] == "failed"
        assert "simulated failure" in manifest["failed"][BAD]["error"]


def test_a_complete_run_removes_the_files_of_epochs_outside_the_cohort(
    runner, monkeypatch
):
    module, argv, output, has_manifest = runner
    monkeypatch.setattr(
        _reader(module), "epochs_to_measure", lambda *args: [(GOOD, "d")]
    )

    module.main(argv)

    assert (output / f"{GOOD}.parquet").exists()
    assert not (output / "other20200101_02_r1_HPC.parquet").exists()
    if has_manifest:
        manifest = json.loads((output / "manifest.json").read_text())
        assert "failed" not in manifest


def test_the_manifest_records_the_pinned_features_run_when_called(runner, monkeypatch):
    """The event features run is read from ``pinned_runs`` at the call, so a pin
    replaced after the import is the run the manifest records."""
    module, argv, output, has_manifest = runner
    if not has_manifest:
        pytest.skip("this step writes no manifest")
    monkeypatch.setattr(
        _reader(module), "epochs_to_measure", lambda *args: [(GOOD, "d")]
    )
    monkeypatch.setattr(pinned_runs, "STATE_SPACE_FEATURES_RUN", "patched_run")

    module.main(argv)

    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["event_features_run"] == "patched_run"
