"""The reading of a figure's stored inputs, in full or as a marked draft
(``visualization/draft_inputs.py``)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from continuum_swr_replay.data_loaders import epoch_register
from continuum_swr_replay.visualization import draft_inputs
from continuum_swr_replay.visualization.draft_inputs import (
    DraftReading,
    events_in_epochs,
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


@pytest.fixture
def analyzed(monkeypatch):
    monkeypatch.setattr(epoch_register, "analyzed_epoch_ids", lambda: ANALYZED)
    monkeypatch.setattr(draft_inputs, "analyzed_epoch_ids", lambda: ANALYZED)


def test_the_events_of_the_named_epochs_are_kept():
    kept = events_in_epochs(_events(), ["chimi20200212_04_r2_HPC"])
    assert list(kept.index) == [1]


def test_in_full_an_event_table_with_other_epochs_is_refused(analyzed):
    with pytest.raises(
        ValueError,
        match=r"events holds 3 epochs, not the 2 analyzed ones: 1 epochs outside "
        r"the cohort \(j1620210706_02_r1_HPC\)",
    ):
        DraftReading().events(_events(), "events")
    assert list(DraftReading().events(_events().iloc[:2], "events").index) == [0, 1]


def test_a_draft_keeps_the_events_of_the_analyzed_epochs(analyzed):
    assert list(DraftReading(True).events(_events(), "events").index) == [0, 1]


def test_a_stale_input_is_refused_in_full_and_kept_by_a_draft():
    DraftReading().stale(None, None)
    with pytest.raises(ValueError, match="x is stale; y is stale .*--draft"):
        DraftReading().stale("x is stale", None, "y is stale")
    reading = DraftReading(True)
    reading.stale("x is stale", None)
    reading.stale("y is stale")
    assert reading.stale_reasons == ["x is stale", "y is stale"]


def test_a_draft_draws_its_mark_and_records_its_sentence_epochs_and_reasons(
    analyzed,
):
    from continuum_swr_replay.visualization.figure_utilities import figure_record

    fig, _ = plt.subplots()
    DraftReading().finish(fig)
    assert not fig.texts
    record = figure_record(
        "figure03", "scripts/figures/x.py", [], reading=DraftReading()
    )
    assert record["draft"] is False and "stale" not in record
    assert record["details"] == {}
    reading = DraftReading(True)
    reading.stale("x is stale")
    reading.finish(fig)
    sentence = (
        "Draft: event inputs made before the table rebuild (the 2 analyzed epochs)"
    )
    record = figure_record(
        "figure03", "scripts/figures/x.py", [], reading=reading, details={"a": 1}
    )
    assert record["draft"] is True and record["stale"] == ["x is stale"]
    assert record["details"] == {
        "draft_note": sentence,
        "epochs_read": ANALYZED,
        "a": 1,
    }
    (mark,) = [t for t in fig.texts if t.get_gid() == "draft mark"]
    assert mark.get_text() == sentence
    plt.close(fig)
