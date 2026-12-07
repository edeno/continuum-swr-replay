"""Small event tables the tests of Figure 3 and of its panels share."""

from __future__ import annotations

import numpy as np
import pandas as pd


def figure03_events(n: int = 400) -> pd.DataFrame:
    """Events of both kinds, of two animals with two epochs each, whose
    durations pass the duration axis and whose speeds pass the speed axis, as
    the real ones do."""
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "animal": np.where(np.arange(n) < n // 2, "a", "b"),
            "session_date": "d1",
            "epoch": np.where(np.arange(n) % 4 < 2, "e1", "e2"),
            "is_swr": np.arange(n) % 2 == 0,
            "event_duration_s": np.r_[rng.uniform(0.02, 0.3, n - 2), 0.45, 0.6],
            "spatial_extent_cm": rng.uniform(0, 220, n),
            "map_line_fit_speed_cm_s": np.r_[
                np.zeros(4), rng.lognormal(6, 2, n - 4)
            ].clip(0, 9e4),
        }
    )


def figure03_state_events():
    """Made-up events with each one's mean state probabilities."""
    events = figure03_events(n=800)
    rng = np.random.default_rng(1)
    return events.assign(
        continuous_prob_mean=rng.uniform(0.5, 0.9, len(events)),
        fragmented_prob_mean=rng.uniform(0.0, 0.3, len(events)),
    )
