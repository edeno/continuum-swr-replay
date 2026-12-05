"""The epochs of an event table, as the per-event runs hold them."""

import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_definition.swr_source import (
    event_epoch_ids,
    event_table_epochs,
)
from continuum_swr_replay.data_loaders import epoch_register

EVENTS = pd.DataFrame(
    {
        "animal": ["chimi", "chimi", "wilbur"],
        "session_date": [20200212, 20200212, 20210329],
        "epoch": ["02_r1", "02_r1", "04_r2"],
    }
)


def test_event_epoch_ids_name_each_rows_epoch():
    assert event_epoch_ids(EVENTS).tolist() == [
        "chimi20200212_02_r1_HPC",
        "chimi20200212_02_r1_HPC",
        "wilbur20210329_04_r2_HPC",
    ]


def test_the_event_tables_epochs_are_the_analyzed_ones_no_more_no_fewer(monkeypatch):
    analyzed = ["chimi20200212_02_r1_HPC", "wilbur20210329_04_r2_HPC"]
    monkeypatch.setattr(epoch_register, "analyzed_epoch_ids", lambda: analyzed)
    assert event_table_epochs(EVENTS, "events") == analyzed

    # an analyzed epoch without events is refused, and an event outside the cohort
    monkeypatch.setattr(
        epoch_register,
        "analyzed_epoch_ids",
        lambda: [*analyzed, "wilbur20210329_06_r3_HPC"],
    )
    with pytest.raises(
        ValueError, match=r"events holds 2 epochs, not the 3 analyzed ones: 1 analyzed"
    ):
        event_table_epochs(EVENTS, "events")
    monkeypatch.setattr(epoch_register, "analyzed_epoch_ids", lambda: analyzed[:1])
    with pytest.raises(
        ValueError, match=r"1 epochs outside the cohort \(wilbur20210329_04_r2_HPC\)"
    ):
        event_table_epochs(EVENTS, "events")
