"""The forward draw on the decode grid (``forward_draw.draw_events``): where a
start can lie relative to the steps. Every number is a simulation number."""

from __future__ import annotations

import numpy as np

from continuum_swr_replay.analysis.replay_models.rate.forward_draw import (
    Planted,
    draw_events,
    lognormal_duration,
)
from continuum_swr_replay.parameters import DECODE_SAMPLE_S

#: The design's tolerance (``visit_design``): a start closer than this after
#: a piece's start has no at-risk time before it.
TOLERANCE_S = 1e-5


def test_no_start_lies_within_the_tolerance_after_a_piece_start():
    """Two pieces at epoch-second times, the second starting 4 microseconds
    before a grid point: the first sample of a piece that can start an event
    has a whole sample interval inside the piece before it, so no start lies
    less than one sample after a piece's start (a start 4 microseconds after
    it would have no at-risk time in the design)."""
    origin = 1625688000.0
    dt = DECODE_SAMPLE_S
    edges = [(0.0, 0.06), (50 * dt - 4e-6, 0.2), (0.3 + 3e-4, 0.4)]
    left = np.concatenate([np.arange(a, b - 1e-9, 0.015) + origin for a, b in edges])
    right = np.concatenate(
        [
            np.minimum(np.arange(a, b - 1e-9, 0.015) + 0.015, b) + origin
            for a, b in edges
        ]
    )
    piece_left = np.array([a for a, _ in edges]) + origin
    planted = Planted(log_rate={"SWR": np.log(150.0), "No SWR": np.log(150.0)})
    nearest = np.inf
    for seed in range(200):
        events, _ = draw_events(
            np.random.default_rng(seed),
            left,
            right,
            planted,
            lognormal_duration(0.004, 0.1, floor_s=dt),
        )
        starts = np.array([e[0] for e in events])
        after = starts[:, None] - piece_left[None, :]
        after = np.where(after >= 0, after, np.inf).min(axis=1)
        nearest = min(nearest, after.min())
    assert nearest >= dt - TOLERANCE_S
