"""Small event tables that the tests of the event properties, of their
summary values and of the event figures share."""

from __future__ import annotations

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.event_properties import event_statistics as stats


def hpd_events() -> pd.DataFrame:
    """Animal a: epoch 1 no-SWR 10, 20, 300 cm and SWR 400; epoch 2 no-SWR 30
    and SWR 20, 300. Animal b: one epoch, no-SWR 300, 400 and SWR 10, NaN."""
    return pd.DataFrame(
        {
            "animal": ["a"] * 7 + ["b"] * 4,
            "session_date": [1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1],
            "epoch": "02_r1",
            "is_swr": [False, False, False, True, False, True, True,
                       False, False, True, True],
            "hpd_coverage_cm": [10.0, 20.0, 300.0, 400.0, 30.0, 20.0, 300.0,
                                300.0, 400.0, 10.0, np.nan],
        }
    )  # fmt: skip


def distance_events() -> pd.DataFrame:
    """:func:`hpd_events` with its values as the content's distance."""
    return hpd_events().rename(columns={"hpd_coverage_cm": stats.DISTANCE_COLUMN})


def stored_window_rows() -> pd.DataFrame:
    """Stored windows of two animals: a's events 1 and 2 (no SWR) and 3 (SWR)
    in one epoch, b's event 1 (no SWR); and a No-Spike window of each."""
    from continuum_swr_replay.analysis.event_properties.triggered_analysis import (
        NO_SPIKE_KIND,
        NO_SPIKE_SIGNAL,
        TRIGGERED_SIGNALS,
    )

    rows = []
    for animal, kind, label, values in (
        ("a", "no_overlap", 1, [1.0, 2.0, 3.0]),
        ("a", "no_overlap", 2, [3.0, 4.0, 5.0]),
        ("a", "overlap", 3, [9.0, 9.0, 9.0]),
        ("b", "no_overlap", 1, [5.0, 6.0, 7.0]),
        ("b", "overlap", 2, [1.0, 1.0, 1.0]),
    ):
        for signal in TRIGGERED_SIGNALS:
            rows.append((animal, kind, signal, label, *values))
    rows.append(("a", NO_SPIKE_KIND, NO_SPIKE_SIGNAL, 0, 2.0, 0.0, -2.0))
    rows.append(("b", NO_SPIKE_KIND, NO_SPIKE_SIGNAL, 0, 4.0, 2.0, 0.0))
    table = pd.DataFrame(
        rows,
        columns=[
            "animal", "kind", "signal", "non_local_event",
            "lag-001", "lag+000", "lag+001",
        ],
    )  # fmt: skip
    return table.assign(session_date=1, epoch="02_r1")
