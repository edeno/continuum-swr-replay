"""The content series' cohort that the other series read (``content_cohort``):
small hand cases."""

from __future__ import annotations

import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models import content_cohort as cc

KEY = ("a1", "20200101", "02_r1")


def _rows(starts: list[float]) -> pd.DataFrame:
    """Two rows per event (enough for the step), one event per start."""
    return pd.DataFrame(
        {
            cc.UNIT: [f"e{i}" for i, _ in enumerate(starts) for _ in range(2)],
            cc.EVENT_START: [t for t in starts for _ in range(2)],
        }
    )


def _listed(starts: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "event_start_s": starts,
            "reason": "no at-risk time",
            "in_default_set": True,
        }
    )


def test_the_listed_starts_leave_out_their_events_and_count_them():
    kept, counts = cc.leave_out_not_at_risk(
        {KEY: _rows([1.0, 2.0, 3.0])}, {KEY: _listed([2.0])}
    )
    assert kept[KEY][cc.UNIT].unique().tolist() == ["e0", "e2"]
    assert counts["a1/20200101/02_r1"]["events"] == 1


def test_two_listed_starts_matching_one_event_are_refused():
    # the two starts are within the design's tolerance of one event
    gap = cc.TIME_TOLERANCE_S / 2
    with pytest.raises(ValueError, match="same event"):
        cc.leave_out_not_at_risk(
            {KEY: _rows([1.0, 2.0])}, {KEY: _listed([2.0, 2.0 + gap])}
        )


def test_a_repeated_listed_start_is_refused():
    with pytest.raises(ValueError, match="listed more than once"):
        cc.leave_out_not_at_risk({KEY: _rows([1.0, 2.0])}, {KEY: _listed([2.0, 2.0])})


def test_session_rows_split_by_session_in_sorted_order() -> None:
    rows = pd.DataFrame(
        {
            "animal": ["b", "a", "a"],
            "session_date": ["2", "1", "1"],
            "epoch": ["02_r1", "04_r2", "02_r1"],
            cc.UNIT: ["x", "y", "z"],
        }
    )
    sessions = cc.session_rows(rows)
    assert list(sessions) == [
        ("a", "1", "02_r1"),
        ("a", "1", "04_r2"),
        ("b", "2", "02_r1"),
    ]
    assert sessions[("a", "1", "04_r2")][cc.UNIT].tolist() == ["y"]
