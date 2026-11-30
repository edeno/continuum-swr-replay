"""The drop of the rate before leaving that the event rule alone gives
(``rate/event_rule_drop.py``).

Every number here is a design count of made-up bins and durations; no event
count is read.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr
from continuum_swr_replay.analysis.replay_models.rate.event_rule_drop import (
    ROOM_END,
    ROOM_START,
    bin_rooms,
    event_durations,
    expected_drop,
    lost_share,
)


def test_the_lost_share_by_hand() -> None:
    """A bin whose room to the limit runs from 0.2 s down to 0.1 s: an event
    of 0.05 s always ends in time, one of 0.15 s is lost from half the bin,
    one of 0.3 s from all of it; the mean over the three is 1/2. A bin with
    10 s of room loses nothing."""
    share = lost_share(
        np.array([0.2, 10.0]), np.array([0.1, 9.9]), np.array([0.05, 0.15, 0.3])
    )
    assert share == pytest.approx([0.5, 0.0])


def test_the_lost_share_equals_the_mean_over_durations() -> None:
    """The closed form equals the mean over the durations of each duration's
    lost share (the form the design counts were first made with)."""
    rng = np.random.default_rng(0)
    width = rng.uniform(0.001, 0.015, 500)
    r_end = rng.uniform(0.0, 0.6, 500)
    r_start = r_end + width
    durations = rng.gamma(2.0, 0.05, 200)
    loop = np.mean([np.clip(d - r_end, 0.0, width) / width for d in durations], axis=0)
    assert lost_share(r_start, r_end, durations) == pytest.approx(loop, abs=1e-12)


def test_the_expected_drop_by_hand() -> None:
    """In each cell of the leaving clock the drop is log(1 - the at-risk
    weighted lost share); a cell with no bin has none."""
    rows = pd.DataFrame(
        {
            vr.LEAVING: [0.05, 0.05, 2.0],
            vr.EXPOSURE: [0.01, 0.03, 0.015],
            ROOM_START: [0.2, 0.2, 10.0],
            ROOM_END: [0.1, 0.1, 9.9],
        }
    )
    # shares 0.5 (both bins of the first cell) and 0
    durations = np.array([0.05, 0.15, 0.3])
    out = expected_drop(rows, durations, edges=np.array([0.0, 0.1, 1.0, np.inf]))
    assert list(out["bins"]) == [2, 0, 1]
    assert out["at_risk_s"].to_numpy() == pytest.approx([0.04, 0.0, 0.015])
    assert out["log_rate_drop"].iloc[0] == pytest.approx(np.log(0.5))
    assert np.isnan(out["log_rate_drop"].iloc[1])
    assert out["log_rate_drop"].iloc[2] == pytest.approx(0.0)


def test_the_default_cells_are_the_leaving_curves_grid() -> None:
    """With no edges given, the cells are those of the leaving clock
    (``visit_rate.clock_cells``), so the drop joins the fitted leaving curve
    on its points; a bin beyond the clock's range is in the last cell."""
    settings = vr.VisitRateSettings()
    points, edges = vr.clock_cells(vr.LEAVING, settings)
    rows = pd.DataFrame(
        {
            vr.LEAVING: [points[0], edges[-1] + 5.0],
            vr.EXPOSURE: [0.015, 0.015],
            ROOM_START: [1.0, 1.0],
            ROOM_END: [0.985, 0.985],
        }
    )
    out = expected_drop(rows, np.array([0.1]), settings=settings)
    assert out["point"].to_numpy() == pytest.approx(points)
    assert out["bins"].iloc[0] == 1 and out["bins"].iloc[-1] == 1


def test_the_rooms_end_at_the_stop_or_at_excluded_time() -> None:
    """A bin's limit is its stop's end or the start of the next excluded
    time, whichever comes first."""
    rows = pd.DataFrame(
        {
            "stop_id": [1, 1, 2],
            "bin_start_s": [10.0, 10.015, 20.0],
            "bin_end_s": [10.015, 10.03, 20.015],
        }
    )
    stops = pd.DataFrame({"stop_id": [1, 2], "stop_end": [12.0, 25.0]})
    excluded = pd.DataFrame({"start_time": [5.0, 21.0], "end_time": [6.0, 22.0]})
    rooms = bin_rooms(rows, stops, excluded)
    assert rooms[ROOM_START].to_numpy() == pytest.approx([2.0, 1.985, 1.0])
    assert rooms[ROOM_END].to_numpy() == pytest.approx([1.985, 1.97, 0.985])
    no_excluded = bin_rooms(rows, stops, excluded.iloc[:0])
    assert no_excluded[ROOM_END].iloc[2] == pytest.approx(4.985)


def test_the_durations_are_of_the_kinds_analyzed_events() -> None:
    """The durations are end less start of the events of the kind that
    start inside a visit (``in_visit`` or ``spans_visit_end``)."""
    events = pd.DataFrame(
        {
            "is_swr": [True, True, False, True],
            "visit_context": ["in_visit", "spans_visit_end", "in_visit", "on_track"],
            "event_start_s": [1.0, 2.0, 3.0, 4.0],
            "event_end_s": [1.1, 2.3, 3.05, 4.2],
        }
    )
    assert event_durations(events, "SWR") == pytest.approx([0.1, 0.3])
    assert event_durations(events, "No SWR") == pytest.approx([0.05])
