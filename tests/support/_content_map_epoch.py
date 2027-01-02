"""One small epoch for the content maps (``map_frame.epoch_frame`` and
``scripts/replay_models/content/draw_content_maps.py``): five visits, the
events in them and their content-mass rows, on the track of
``_figure03_tables.spider_track``."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tests.support._port_experience_fixtures import PORT_EXPERIENCE_COLUMNS

PORTS = [0, 1, 2, 3, 0]
"""The visits' wells: two in patch 1, a switch to patch 2, back to patch 1."""
REWARDED = [True, False, True, False, True]
"""Each visit's reward, its pump at 1 s after arrival."""


def epoch_visits() -> pd.DataFrame:
    """The five visits, 10 s apart, each 8 s long, as port experiences."""
    arrival = 10.0 * np.arange(len(PORTS))
    visits = pd.DataFrame(
        {
            "experience_id": np.arange(len(PORTS)),
            "movement_trial_number": pd.array([pd.NA, 0, 1, 2, 3], dtype="Int64"),
            "is_initial_experience": [True] + [False] * 4,
            "is_boundary_derived": False,
            "outcome_observed": True,
            "port": PORTS,
            "patch": [1 + p // 2 for p in PORTS],
            "arrival_time": arrival,
            "departure_time": arrival + 8.0,
            "reward_on_time": np.where(REWARDED, arrival + 1.0, np.nan),
            "is_reward": REWARDED,
        }
    )
    visits["outcome_known_time"] = arrival + 1.0
    return visits[[*PORT_EXPERIENCE_COLUMNS]]


def epoch_events(on_track: bool = True) -> pd.DataFrame:
    """Two events per visit after the first, a No SWR one 1.5 s and an SWR
    one 3 s after arrival (after the pump's onset); with ``on_track``, an
    event on the track as well, which no map reads."""
    visit = np.repeat(np.arange(1, len(PORTS)), 2)
    start = 10.0 * visit + np.tile([1.5, 3.0], len(PORTS) - 1)
    table = pd.DataFrame(
        {
            "event_id": pd.Series(np.arange(1, visit.size + 1), dtype="uint64"),
            "animal": "j16",
            "session_date": 20210706,
            "epoch": "02_r1",
            "is_swr": np.tile([False, True], len(PORTS) - 1),
            "event_start_s": start,
            "event_end_s": start + 0.1,
            "event_duration_s": 0.1,
            "time_since_visit_start_s": start - 10.0 * visit,
            "time_until_visit_end_s": 10.0 * visit + 8.0 - start,
            "is_rewarded_outcome": np.asarray(REWARDED, float)[visit],
            "well_visit_id": pd.array(visit, dtype="Int64"),
            "occupancy_well_arm": np.asarray(PORTS)[visit],
            "visit_context": "in_visit",
        }
    )
    if not on_track:
        return table
    track = table.iloc[[0]].assign(
        event_id=pd.Series([99], dtype="uint64"),
        event_start_s=9.0,
        event_end_s=9.1,
        visit_context="track_center",
    )
    return pd.concat([table, track], ignore_index=True)


#: The decode samples of each event, 0.1 s from its first sample to its last
#: on the 2 ms grid of the tests' decode frames (``np.arange(0.0, 50.0,
#: 0.002)``): 0.1 / 0.002 + 1.
SAMPLES_PER_EVENT = 51


def epoch_mass(events: pd.DataFrame) -> pd.DataFrame:
    """Each event's content, one time bin per decode sample, two thirds of
    each in place bin 2 of 10 of its own arm and one third in place bin 5 of
    10 of arm 7: 34 and 17 of its :data:`SAMPLES_PER_EVENT` time bins."""
    own, trunk = 2 * SAMPLES_PER_EVENT / 3, SAMPLES_PER_EVENT / 3
    rows = []
    for event_id, arm in zip(
        events["event_id"], events["occupancy_well_arm"], strict=True
    ):
        rows += [(event_id, own, arm, 2, 10), (event_id, trunk, 7, 5, 10)]
    return pd.DataFrame(
        rows, columns=["event_id", "weight", "arm", "place_bin", "n_place_bins"]
    )


def epoch_head(time: np.ndarray) -> np.ndarray:
    """A head position at every time, shape (n_time, 2): near well 0."""
    return np.tile([177.0, 50.0], (time.size, 1))
