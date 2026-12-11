"""The counts runners' rule for a failed epoch (``epoch_counts_run.run``): the
other epochs are counted and written, the manifest records the failed epoch in
``failed``, and the run exits with an error naming it."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_definition.analysis_rules import (
    analysis_rules,
)
from continuum_swr_replay.analysis.event_tables import epoch_counts_run as epoch_counts

GOOD, BAD = "j1620210706_02_r1_HPC", "j1620210706_04_r2_HPC"


def _epoch(job, measure, with_visits=False):
    identifier, _ = job
    if identifier == BAD:
        raise ValueError(f"{identifier}: simulated failure")
    return pd.DataFrame({"epoch_id": [identifier], "n": [1]}), {"n_bins": 1}


def _measure(dot, in_visit):  # never called: ``_epoch`` is stubbed
    raise AssertionError


@pytest.fixture
def stubbed(tmp_path, monkeypatch):
    monkeypatch.setattr(epoch_counts, "_epoch", _epoch)
    monkeypatch.setattr(epoch_counts, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(
        epoch_counts, "session_cache_record", lambda identifiers: list(identifiers)
    )
    # the stub entries hold no rules: the record of the code's
    monkeypatch.setattr(
        epoch_counts, "analysis_rules", lambda visits_of: analysis_rules()
    )
    return tmp_path / "out"


def _run(output, jobs, monkeypatch):
    monkeypatch.setattr(epoch_counts, "analyzed_decodes", lambda run, epochs: jobs)
    epoch_counts.run(
        ["--event-features-run", "run1", "--output-dir", str(output)],
        description="counts",
        produced_by="runner",
        output_name="counts",
        measure=_measure,
        counted={"by": "nothing"},
    )


def test_a_failed_epoch_is_recorded_the_rest_counted_and_the_run_exits(
    stubbed, monkeypatch
):
    with pytest.raises(SystemExit, match=f"1 epochs failed: {BAD}"):
        _run(stubbed, [(GOOD, "d"), (BAD, "d")], monkeypatch)

    table = pd.read_parquet(stubbed / "counts.parquet")
    assert table["epoch_id"].tolist() == [GOOD]
    manifest = json.loads((stubbed / "manifest.json").read_text())
    assert manifest["n_epochs"] == 1
    assert list(manifest["epochs"]) == [GOOD]
    assert manifest["session_cache"] == [GOOD]
    assert manifest["failed"][BAD]["status"] == "failed"
    assert "simulated failure" in manifest["failed"][BAD]["error"]


def test_a_run_whose_epochs_are_all_ok_records_no_failure(stubbed, monkeypatch):
    _run(stubbed, [(GOOD, "d")], monkeypatch)

    manifest = json.loads((stubbed / "manifest.json").read_text())
    assert "failed" not in manifest
    assert manifest["epochs"] == {GOOD: {"n_bins": 1}}
