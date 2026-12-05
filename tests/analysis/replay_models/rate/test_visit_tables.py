"""The visit rate and content series' input tables (``rate/visit_tables.py``)."""

from __future__ import annotations

from continuum_swr_replay.analysis.replay_models.rate.visit_tables import (
    spread_sessions,
)


def test_sessions_spread_over_each_animal() -> None:
    keys = [("a", f"{d}", "02_r1") for d in range(10)] + [("b", "1", "02_r1")]
    picked = spread_sessions(keys, 3)
    assert picked == [
        ("a", "0", "02_r1"),
        ("a", "4", "02_r1"),
        ("a", "9", "02_r1"),
        ("b", "1", "02_r1"),
    ]
