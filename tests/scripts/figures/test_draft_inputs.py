"""The event inputs of a figure and of a marked draft render
(``scripts/figures/_draft_inputs.py``)."""

from __future__ import annotations

import pandas as pd
import pytest

from continuum_swr_replay.data_loaders import epoch_register
from scripts.figures._draft_inputs import (
    draft_record,
    events_in_epochs,
    figure_events,
    refuse_stale,
)

ANALYZED = ["chimi20200212_02_r1_HPC", "chimi20200212_04_r2_HPC"]


def _events():
    return pd.DataFrame(
        {
            "animal": ["chimi", "chimi", "j16"],
            "session_date": [20200212, 20200212, 20210706],
            "epoch": ["02_r1", "04_r2", "02_r1"],
            "visit_context": ["in_visit"] * 3,
        }
    )


def test_the_events_of_the_named_epochs_are_kept():
    kept = events_in_epochs(_events(), ["chimi20200212_04_r2_HPC"])
    assert list(kept.index) == [1]


def test_without_draft_an_event_table_with_other_epochs_is_refused(monkeypatch):
    monkeypatch.setattr(epoch_register, "analyzed_epoch_ids", lambda: ANALYZED)
    with pytest.raises(
        ValueError,
        match=r"events holds 3 epochs, not the 2 analyzed ones: 1 epochs outside "
        r"the cohort \(j1620210706_02_r1_HPC\)",
    ):
        figure_events(_events(), "events", draft=False)
    assert list(figure_events(_events().iloc[:2], "events", False).index) == [0, 1]


def test_a_draft_keeps_the_events_of_the_analyzed_epochs(monkeypatch):
    monkeypatch.setattr(epoch_register, "analyzed_epoch_ids", lambda: ANALYZED)
    import scripts.figures._draft_inputs as draft_inputs

    monkeypatch.setattr(draft_inputs, "analyzed_epoch_ids", lambda: ANALYZED)
    assert list(figure_events(_events(), "events", draft=True).index) == [0, 1]


def test_the_record_holds_the_marks_sentence_and_the_epochs():
    assert draft_record(["b_HPC", "a_HPC"]) == {
        "draft": "Draft: event inputs made before the table rebuild "
        "(the 2 analyzed epochs)",
        "epochs_read": ["a_HPC", "b_HPC"],
        "stale": [],
    }
    assert draft_record(["a_HPC"], ["x is stale"])["stale"] == ["x is stale"]


def test_a_stale_input_is_refused_without_draft_and_returned_with_it():
    assert refuse_stale([None, None], draft=False) == []
    with pytest.raises(ValueError, match="x is stale; y is stale .*--draft"):
        refuse_stale(["x is stale", None, "y is stale"], draft=False)
    assert refuse_stale(["x is stale", None], draft=True) == ["x is stale"]
