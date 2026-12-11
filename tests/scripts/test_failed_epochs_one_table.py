"""The rule for a failed epoch in the runners that write one table over every
epoch (``runs.per_epoch_run``): an epoch whose measure raises is recorded in
the manifest's ``failed``, the other epochs are written, and the run exits
with an error naming it. The measures are stubbed; they are tested beside
their analysis modules and in each runner's own test file."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_definition.analysis_rules import (
    analysis_rules,
)
from continuum_swr_replay.paths import (
    BRAIN_STATE_REFERENCE_DIR,
    DECODER_QUALITY_DIR,
    EVENT_RULE_SWEEP_DIR,
    EXPOSURE_IN_VISITS_DIR,
    processed_data_dir,
)
from scripts.decoding import measure_decoder_quality as quality
from scripts.detector_comparison import measure_exposure_in_well_visits as exposure
from scripts.event_properties import measure_brain_state_reference as brain_state
from scripts.event_properties import sweep_event_rule as sweep
from tests.support._analyzed_epochs import analyze

GOOD, BAD = "j1620210706_02_r1_HPC", "j1620210706_04_r2_HPC"
JOBS = [(GOOD, "d"), (BAD, "d")]


def _raises_for_bad(identifier: str) -> None:
    if identifier == BAD:
        raise ValueError(f"{identifier}: simulated failure")


def _row(job):
    _raises_for_bad(job[0])
    return {
        "epoch_id": job[0],
        "decode_sha256": "d",
        "exposure_s": 2.0,
        "exposure_in_visit_s": 1.0,
    }


def _counts(job):
    _raises_for_bad(job[0])
    return pd.DataFrame({"epoch_id": [job[0]], "n_events": [1]})


def _quality(path):
    identifier = Path(path).name.split("_80_")[0]
    _raises_for_bad(identifier)
    return (
        pd.DataFrame({"epoch_id": [identifier], "decode_sha256": ["d"]}),
        pd.DataFrame({"epoch_id": [identifier]}),
    )


def _brain_state(monkeypatch):
    monkeypatch.setattr(brain_state, "analyzed_decodes", lambda run: JOBS)
    monkeypatch.setattr(brain_state, "_epoch", _row)
    return brain_state, ["--event-features-run", "run1"], BRAIN_STATE_REFERENCE_DIR


def _exposure(monkeypatch):
    monkeypatch.setattr(
        exposure,
        "read_manifest",
        lambda run: {"settings": {"input_runs": {"inventory": "inv1"}}},
    )
    monkeypatch.setattr(exposure, "analyzed_decodes", lambda run: JOBS)
    monkeypatch.setattr(exposure, "_epoch", _row)
    return exposure, ["--event-features-run", "run1"], EXPOSURE_IN_VISITS_DIR


def _sweep(monkeypatch):
    monkeypatch.setattr(sweep, "analyzed_decodes", lambda run, epochs: JOBS)
    monkeypatch.setattr(sweep, "_epoch", _counts)
    monkeypatch.setattr(sweep, "read_swr_table", lambda path: pd.DataFrame())
    monkeypatch.setattr(sweep, "select_analyzed_events", lambda table: table)
    monkeypatch.setattr(sweep, "check_rule_counts", lambda table, events: None)
    monkeypatch.setattr(sweep, "sha256_file", lambda path: "t")
    return sweep, ["--event-features-run", "run1"], EVENT_RULE_SWEEP_DIR


def _decoder_quality(monkeypatch):
    monkeypatch.setattr(
        quality,
        "analyzed_decode_files",
        lambda root, suffix, require_all: [
            Path(f"{identifier}_80_data_over_time.pkl") for identifier, _ in JOBS
        ],
    )
    monkeypatch.setattr(quality, "measure_epoch", _quality)
    return quality, [], DECODER_QUALITY_DIR


RUNNERS = {
    "brain_state": _brain_state,
    "exposure": _exposure,
    "sweep": _sweep,
    "decoder_quality": _decoder_quality,
}


@pytest.mark.parametrize("name", sorted(RUNNERS))
def test_a_failed_epoch_is_recorded_the_rest_written_and_the_run_exits(
    name, processed_data_root, monkeypatch
):
    module, argv, folder = RUNNERS[name](monkeypatch)
    monkeypatch.setattr(module, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(module, "session_cache_record", lambda ids: sorted(ids))
    # the stub entries hold no rules: the record of the code's
    monkeypatch.setattr(module, "analysis_rules", lambda visits_of: analysis_rules())
    analyze(monkeypatch, [GOOD, BAD])

    with pytest.raises(SystemExit, match=f"1 epochs failed: {BAD}"):
        module.main(argv)

    output = processed_data_dir() / folder
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["n_epochs"] == 1
    assert manifest["session_cache"] == [GOOD]
    assert manifest["failed"][BAD]["status"] == "failed"
    assert "simulated failure" in manifest["failed"][BAD]["error"]
    (table,) = [
        pd.read_parquet(path)
        for path in output.glob("*.parquet")
        if path.name != "calibration.parquet"
    ]
    assert table["epoch_id"].tolist() == [GOOD]
