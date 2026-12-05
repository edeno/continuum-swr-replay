"""The bookkeeping of a model series' run (``runs/series_pieces.py``)."""

from __future__ import annotations

from continuum_swr_replay.runs.series_pieces import spread_sessions


def test_sessions_spread_over_each_animal() -> None:
    keys = [("a", f"{d}", "02_r1") for d in range(10)] + [("b", "1", "02_r1")]
    picked = spread_sessions(keys, 3)
    assert picked == [
        ("a", "0", "02_r1"),
        ("a", "4", "02_r1"),
        ("a", "9", "02_r1"),
        ("b", "1", "02_r1"),
    ]
