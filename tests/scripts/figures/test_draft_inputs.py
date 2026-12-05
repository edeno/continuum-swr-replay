"""The event inputs of a marked draft render (``scripts/figures/_draft_inputs.py``)."""

from __future__ import annotations

import pandas as pd
import pytest

from scripts.figures._draft_inputs import (
    draft_record,
    epoch_files,
    event_epoch_ids,
    events_in_epochs,
)


def _events():
    return pd.DataFrame(
        {
            "animal": ["chimi", "chimi", "j16"],
            "session_date": [20200212, 20200212, 20210706],
            "epoch": ["02_r1", "04_r2", "02_r1"],
        }
    )


def test_each_event_has_its_epochs_identifier():
    assert list(event_epoch_ids(_events())) == [
        "chimi20200212_02_r1_HPC",
        "chimi20200212_04_r2_HPC",
        "j1620210706_02_r1_HPC",
    ]


def test_the_events_of_the_named_epochs_are_kept():
    kept = events_in_epochs(_events(), ["chimi20200212_04_r2_HPC"])
    assert list(kept.index) == [1]


def test_the_folder_of_links_holds_the_named_epochs_only(tmp_path):
    for name in ("a_HPC", "b_HPC", "c_HPC"):
        pd.DataFrame({"x": [name]}).to_parquet(tmp_path / f"{name}.parquet")
    with epoch_files(tmp_path, ["a_HPC", "c_HPC"]) as linked:
        names = sorted(p.name for p in linked.glob("*.parquet"))
        read = pd.read_parquet(linked / "c_HPC.parquet")["x"].tolist()
    assert names == ["a_HPC.parquet", "c_HPC.parquet"] and read == ["c_HPC"]
    assert not linked.exists()
    assert sorted(p.name for p in tmp_path.glob("*.parquet")) == [
        "a_HPC.parquet",
        "b_HPC.parquet",
        "c_HPC.parquet",
    ]


def test_an_epoch_without_a_file_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="d_HPC"):
        with epoch_files(tmp_path, ["d_HPC"]):
            pass


def test_the_record_holds_the_marks_sentence_and_the_epochs():
    assert draft_record(["b_HPC", "a_HPC"], 238) == {
        "draft": "Draft: event inputs made before the table rebuild "
        "(2 epochs; the cohort is 238)",
        "epochs_read": ["a_HPC", "b_HPC"],
    }
