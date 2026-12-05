"""The hand-built session of the well-visit design tests.

One session, in 0.1 s bins, with two visits (port experiences):
visit 0 at well 1 from 10.0 to 13.0 s, its omission known at 10.25 s, and
visit 1 at well 2 from 20.0 to 24.0 s, its reward known at 21.05 s (first
poke-in to final poke-out), and excluded time from 22.0 to 22.2 s. The animal
is immobile in five stops:

====  ============  ==================================  ====================
stop  span (s)      where                               analyzed in-visit s
====  ============  ==================================  ====================
0     9.5 - 10.5    starts before visit 0's poke-in     0.5 (10.0 - 10.5)
1     11.0 - 12.0   inside visit 0                      1.0
2     12.5 - 13.3   crosses visit 0's final poke-out    0.5 (12.5 - 13.0)
3     15.0 - 16.0   on the track, between the visits    0.0
4     20.0 - 23.5   inside visit 1, its last stop,      3.3 (less 22.0 - 22.2)
                    ends 0.5 s before the poke-out
====  ============  ==================================  ====================

Events (start - end, kind, label):

- 10.2 - 10.3 No SWR, in_visit (in stop 0's in-visit part)
- 11.25 - 11.45 SWR, in_visit
- 11.55 - 11.6 No SWR, in_visit (covers half of the bin 11.5 - 11.6)
- 12.9 - 13.1 SWR, spans_visit_end (crosses the final poke-out)
- 15.2 - 15.3 SWR, track_leaf_arm (outside the visits)
- 20.3 - 20.35 SWR, in_visit
- 20.5 - 20.7 SWR, in_visit (starts on a bin edge)

``tests/analysis/replay_models/test_visit_design.py`` tests the design on it;
the rate tests and the collinearity gate's script test use it too.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "BIN_S",
    "EXCLUDED",
    "SESSION",
    "VISITS",
    "hand_events",
    "hand_port_experiences",
    "hand_stop_table",
]

BIN_S = 0.1
SESSION = {"animal": "rat", "session_date": "20200101", "epoch": "02_r1"}
VISITS = np.array([[10.0, 13.0], [20.0, 24.0]])
EXCLUDED = pd.DataFrame({"start_time": [22.0], "end_time": [22.2]}).assign(**SESSION)


def hand_stop_table() -> pd.DataFrame:
    """The five stops."""
    return pd.DataFrame(
        {
            "stop_id": [100, 101, 102, 103, 104],
            "stop_start": [9.5, 11.0, 12.5, 15.0, 20.0],
            "stop_end": [10.5, 12.0, 13.3, 16.0, 23.5],
            "visit_context": [
                "spans_visit_start",
                "in_visit",
                "spans_visit_end",
                "track_leaf_arm",
                "in_visit",
            ],
            "overlapping_visit_id": pd.array([0, 0, 0, pd.NA, 1], dtype="Int64"),
            "visit_first_poke_in_s": [10.0, 10.0, 10.0, np.nan, 20.0],
            "visit_last_poke_out_s": [13.0, 13.0, 13.0, np.nan, 24.0],
            "in_visit_immobile_s": [0.5, 1.0, 0.5, 0.0, 3.3],
            "visit_stretch_index": pd.array([0, 1, 2, pd.NA, 0], dtype="Int64"),
        }
    ).assign(**SESSION)


def hand_port_experiences() -> pd.DataFrame:
    """The two visits: an omission at well 1, then a reward at well 2."""
    return pd.DataFrame(
        {
            "experience_id": [0, 1],
            "movement_trial_number": pd.array([pd.NA, 1], dtype="Int64"),
            "is_initial_experience": [True, False],
            "is_boundary_derived": [False, False],
            "outcome_observed": [True, True],
            "port": [1, 2],
            "patch": [1, 2],
            "arrival_time": VISITS[:, 0],
            "departure_time": VISITS[:, 1],
            "reward_on_time": [np.nan, 21.05],
            "outcome_known_time": [10.25, 21.05],
            "is_reward": [False, True],
        }
    )


def hand_events() -> pd.DataFrame:
    """The seven events."""
    rows = [
        (10.2, 10.3, False, "in_visit", 0),
        (11.25, 11.45, True, "in_visit", 0),
        (11.55, 11.6, False, "in_visit", 0),
        (12.9, 13.1, True, "spans_visit_end", 0),
        (15.2, 15.3, True, "track_leaf_arm", None),
        (20.3, 20.35, True, "in_visit", 1),
        (20.5, 20.7, True, "in_visit", 1),
    ]
    events = pd.DataFrame(
        rows,
        columns=["event_start_s", "event_end_s", "is_swr", "visit_context", "visit"],
    )
    visit = events["visit"].to_numpy(dtype=float)
    inside = ~np.isnan(visit)
    index = np.where(inside, visit, 0).astype(int)
    start = events["event_start_s"].to_numpy()
    events["well_visit_id"] = pd.array(events["visit"], dtype="Int64")
    events["time_since_visit_start_s"] = np.where(
        inside, start - VISITS[index, 0], np.nan
    )
    events["time_until_visit_end_s"] = np.where(
        inside, VISITS[index, 1] - start, np.nan
    )
    return events.drop(columns="visit").assign(**SESSION)
