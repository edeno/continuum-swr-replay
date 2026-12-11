"""The ripple class-structure analysis reads only what its inputs' runs mark done."""

from __future__ import annotations

import argparse
import json

import pandas as pd
import pytest

import scripts.event_properties.measure_ripple_class_structure as structure
from continuum_swr_replay import pinned_runs
from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    stamp_swr_source,
)
from continuum_swr_replay.analysis.event_evidence.spike_evidence import (
    SPIKE_EVIDENCE_METRICS,
)
from continuum_swr_replay.paths import (
    event_features_root,
    event_spike_evidence_dir,
    replay_content_dir,
    table_path,
)
from continuum_swr_replay.pinned_runs import STATE_SPACE_FEATURES_RUN
from continuum_swr_replay.runs.io import files_sha256, output_path
from continuum_swr_replay.tables.io import write_table
from tests.support._analyzed_epochs import analyze


def _features(event_id: int, ripple_z_max: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "event_key": [f"state_space:e:{event_id}"],
            "detector": "state_space",
            "ripple_z_max": ripple_z_max,
            "ripple_z_mean": 1.0,
            "n_spikes": 7,
        }
    )


def _lay_out_inputs() -> None:
    """One event of epoch ``e1`` that starts inside a well visit; the features
    run marks ``e1`` ok and ``e2`` failed, and ``e2`` left a features table
    behind holding the same event. A second event, on the track between two
    visits, has no criterion, features or evidence row: it is not read."""
    event_table = table_path("event_table", replay_content_dir())
    event_table.parent.mkdir(parents=True)
    write_table(
        stamp_swr_source(
            pd.DataFrame(
                {
                    "event_id": pd.Series([5, 6], dtype="uint64"),
                    "visit_context": ["in_visit", "track_center"],
                    "time_since_visit_start_s": [1.0, float("nan")],
                    "whole_event_speed_eligible": True,
                    "ripple_power_z": 1.0,
                    "is_swr": False,
                    "event_start_s": [1.0, 3.0],
                    "event_end_s": [1.2, 3.2],
                    "mean_abs_ahead_behind_cm": 10.0,
                }
            )
        ),
        event_table,
    )
    criterion = structure.out_dir() / "criterion"
    criterion.mkdir(parents=True)
    pd.DataFrame(
        {
            "event_id": pd.Series([5], dtype="uint64"),
            "epoch_id": "e1",
            "decode_sha256": "d",
            "ripple_z_max": 2.0,
            "ripple_z_mean": 1.0,
            "ripple_z_criterion": 1.5,
            "rows_hold_swr": False,
        }
    ).to_parquet(criterion / "e1.parquet")
    run = event_features_root() / STATE_SPACE_FEATURES_RUN
    run.mkdir(parents=True)
    epochs = {"e1": {"status": "ok"}, "e2": {"status": "failed"}}
    (run / "manifest.json").write_text(json.dumps({"epochs": epochs}))
    _features(5, 2.0).to_parquet(output_path("e1", run, "features"))
    _features(5, 9.0).to_parquet(output_path("e2", run, "features"))
    evidence = event_spike_evidence_dir() / "e1"
    evidence.mkdir(parents=True)
    pd.DataFrame(
        {
            "epoch_id": ["e1"],
            "start_time": 1.0,
            "end_time": 1.2,
            "dll_per_spike": 0.3,
            "group": "nonSWR",
        }
    ).to_parquet(evidence / SPIKE_EVIDENCE_METRICS)


def test_load_events_reads_the_features_of_the_ok_epochs_only(processed_data_root):
    _lay_out_inputs()

    events, record = structure.load_events()

    run = event_features_root() / STATE_SPACE_FEATURES_RUN
    assert events["features_z_max"].tolist() == [2.0]
    assert events["n_spikes"].tolist() == [7]
    assert events["dll_per_spike"].tolist() == [0.3]
    assert record["inputs"]["event_features_run"] == {
        "run": STATE_SPACE_FEATURES_RUN,
        "n_files": 1,
        "sha256": files_sha256([output_path("e1", run, "features")]),
    }
    assert record["checks"]["peak_differs_from_features_run"] == 0
    assert events["event_id"].tolist() == [5]
    assert record["checks"]["n_events"] == 1
    counts = record["checks"]["visit_context_counts"]
    assert counts["in_visit"] == 1 and counts["track_center"] == 1


def test_load_events_reads_the_pinned_features_run_when_called(
    processed_data_root, monkeypatch
):
    """The event features run is read from ``pinned_runs`` at the call, so a pin
    replaced after the import is the run read and recorded."""
    _lay_out_inputs()
    run = event_features_root() / STATE_SPACE_FEATURES_RUN
    run.rename(run.with_name("patched_run"))
    monkeypatch.setattr(pinned_runs, "STATE_SPACE_FEATURES_RUN", "patched_run")

    events, record = structure.load_events()

    assert events["features_z_max"].tolist() == [2.0]
    assert record["inputs"]["event_features_run"]["run"] == "patched_run"


def test_measure_refuses_a_features_run_without_an_epochs_record(
    processed_data_root, monkeypatch
):
    run = event_features_root() / STATE_SPACE_FEATURES_RUN
    run.mkdir(parents=True)
    (run / "manifest.json").write_text(json.dumps({"settings": {}}))
    events = pd.DataFrame(
        {"animal": ["j16"], "session_date": [20210706], "epoch": ["02_r1"]}
    )
    monkeypatch.setattr(structure, "read_swr_table", lambda path: events)
    analyze(monkeypatch, ["j1620210706_02_r1_HPC"])

    with pytest.raises(ValueError, match="no readable run manifest"):
        structure.run_measure(argparse.Namespace(epochs=None, n_workers=1))
