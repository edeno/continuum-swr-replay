"""The spike-evidence driver records, per epoch, the events the CPU rebuild left
out (``event_spike_evidence_left_out.csv``).

The epoch's metrics and context come from ``analyze_session`` on the synthetic
stand-ins of ``tests/analysis/event_evidence/test_spike_evidence_underflow.py``.
"""

from __future__ import annotations

import pandas as pd
import pytest

import scripts.event_evidence.analyze_event_spike_evidence as spike_evidence
from continuum_swr_replay.analysis.event_evidence.state_evidence import (
    UNDERFLOW_OCCUPANCY_FLOOR,
)
from tests.analysis.event_evidence.test_spike_evidence_underflow import (  # noqa: F401
    EPOCH_ID,
    ZONE,
    session,
)
from tests.support._analyzed_epochs import analyze as register_analyzing


def test_the_run_records_how_many_events_each_epoch_left_out(
    session,  # noqa: F811
    monkeypatch,
    tmp_path,
):
    analyze, state, _ = session
    metrics, context = analyze()
    monkeypatch.setattr(
        spike_evidence, "analyze_session", lambda *_a, **_k: (metrics, context)
    )
    register_analyzing(monkeypatch, [EPOCH_ID])
    out = tmp_path / "out"
    spike_evidence.main(["--epoch-identifier", EPOCH_ID, "--output-dir", str(out)])

    left_out = pd.read_csv(out / "event_spike_evidence_left_out.csv")
    assert left_out.to_dict("records") == [
        {
            "epoch_id": EPOCH_ID,
            "floor": UNDERFLOW_OCCUPANCY_FLOOR,
            "n_underflowed_bins": ZONE.size,
            "n_events": 4,
            "n_events_left_out": 1,
            "n_events_map_in_flagged_bins": 1,
        }
    ]


def test_a_failed_epoch_is_reported_and_the_run_exits_with_an_error(
    session,  # noqa: F811
    monkeypatch,
    tmp_path,
):
    """The other epochs are analyzed and written; then the run exits with an
    error naming the failed epoch."""
    analyze, state, _ = session
    metrics, context = analyze()
    other = "aa20200101_04_r2_HPC"

    def analyze_session(epoch_id, *args, **kwargs):
        if epoch_id == other:
            raise RuntimeError("simulated failure")
        return metrics, context

    monkeypatch.setattr(spike_evidence, "analyze_session", analyze_session)
    register_analyzing(monkeypatch, [EPOCH_ID, other])
    out = tmp_path / "out"

    with pytest.raises(SystemExit, match=f"1 epochs failed: {other}"):
        spike_evidence.main(
            ["--epoch-identifiers", f"{EPOCH_ID},{other}", "--output-dir", str(out)]
        )

    left_out = pd.read_csv(out / "event_spike_evidence_left_out.csv")
    assert left_out["epoch_id"].tolist() == [EPOCH_ID]
