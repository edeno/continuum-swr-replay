"""Reading which inputs an output was made from: a manifest's recorded digest,
why an output is stale for the event table, and the count of records that name another digest than the current file's."""

from __future__ import annotations

import json

import pytest

from continuum_swr_replay.runs.staleness import (
    event_table_staleness,
    read_output_manifest,
    recorded_sha256,
)

CURRENT = "a" * 64


def test_recorded_sha256_reads_the_top_level_then_inputs():
    assert recorded_sha256({"event_table": {"sha256": "a"}}, "event_table") == "a"
    assert (
        recorded_sha256({"inputs": {"event_table": {"sha256": "b"}}}, "event_table")
        == "b"
    )
    # the top-level record wins over inputs
    both = {"event_table": {"sha256": "a"}, "inputs": {"event_table": {"sha256": "b"}}}
    assert recorded_sha256(both, "event_table") == "a"


def test_recorded_sha256_is_none_when_nothing_is_recorded():
    assert recorded_sha256({}, "event_table") is None
    assert recorded_sha256({"inputs": {}}, "event_table") is None
    assert recorded_sha256({"inputs": {"event_table": {}}}, "event_table") is None
    assert recorded_sha256({"event_table": {"sha256": "a"}}, "spike_evidence") is None


def test_read_output_manifest_needs_no_epochs_record(tmp_path):
    record = {"event_table": {"sha256": "a"}, "n_epochs": 3}
    (tmp_path / "manifest.json").write_text(json.dumps(record))
    assert read_output_manifest(tmp_path) == record


@pytest.mark.parametrize(
    "manifest",
    [
        {"event_table": {"path": "x", "sha256": CURRENT}},
        {"inputs": {"event_table": {"path": "x", "sha256": CURRENT}}},
    ],
)
def test_a_manifest_recording_the_current_table_is_fresh(manifest):
    assert event_table_staleness(manifest, CURRENT, "out") is None


def test_a_manifest_recording_another_table_is_stale():
    note = event_table_staleness(
        {"event_table": {"sha256": "b" * 64}}, CURRENT, "Processed-Data/out"
    )
    assert "Processed-Data/out was made from another event table" in note
    assert "bbbbbbbbbbbb" in note and "aaaaaaaaaaaa" in note


def test_a_manifest_recording_no_table_is_stale():
    note = event_table_staleness({"epochs": {}}, CURRENT, "event_gamma")
    assert note == "event_gamma records no event-table SHA-256; rerun it before citing"
