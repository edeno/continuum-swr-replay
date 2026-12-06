"""Reading which inputs an output was made from: a manifest's recorded digest,
and the count of records that name another digest than the current file's."""

from __future__ import annotations

import json

from continuum_swr_replay.runs.staleness import (
    read_output_manifest,
    recorded_sha256,
)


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
