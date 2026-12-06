"""Direct scientific consumers must fail closed on malformed event labels."""

from __future__ import annotations

import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_definition.immobility import (
    EventDefinitionError,
)
from continuum_swr_replay.analysis.event_evidence import spike_evidence_epoch
from continuum_swr_replay.data_loaders.epoch_register import analyzed_epoch_ids
from scripts.event_evidence import analyze_event_spike_evidence


def _noncontiguous_dot() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "animal": "a",
            "day": 1,
            "epoch": "01_r1",
            "non_local_event": [1, 0, 1],
            "SWR_event": 0,
            "MUA_event": 0,
            "Non-Local_Continuous_prob": [0.9, 0.1, 0.9],
            "Non-Local_Fragmented_prob": 0.0,
        },
        index=[0.0, 0.1, 0.2],
    )


def test_spike_evidence_main_propagates_event_contract_error(monkeypatch, tmp_path):
    monkeypatch.setattr(
        analyze_event_spike_evidence,
        "analyze_session",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            EventDefinitionError("stale event labels")
        ),
    )
    # an analyzed epoch: a requested epoch outside the register is refused first
    epoch = analyzed_epoch_ids()[0]
    with pytest.raises(EventDefinitionError, match="stale event labels"):
        analyze_event_spike_evidence.main(
            ["--epoch-identifier", epoch, "--output-dir", str(tmp_path)]
        )

    assert list(tmp_path.iterdir()) == []


def test_spike_evidence_validates_dot_before_encoding_load(monkeypatch, tmp_path):
    # The frame as the SWR source hands it over (stubbed: no inventory here).
    monkeypatch.setattr(
        spike_evidence_epoch,
        "read_dot_with_swr_source",
        lambda _path, **_kwargs: _noncontiguous_dot(),
    )
    monkeypatch.setattr(
        spike_evidence_epoch,
        "load_encoding",
        lambda _epoch_id: pytest.fail("encoding loaded before event validation"),
    )

    with pytest.raises(EventDefinitionError, match="noncontiguous"):
        spike_evidence_epoch.analyze_session(
            "a_01_r1_HPC",
            tmp_path,
            n_sample=1,
        )
