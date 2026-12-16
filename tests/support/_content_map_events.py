"""Events in the common frame of the content maps, made by hand
(``analysis/replay_models/content/map_frame.py``, ``map_values.MapEvents``)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.replay_models.content.map_frame import (
    OTHER_LEAF_ROLES,
    ROLES,
)
from continuum_swr_replay.analysis.replay_models.content.map_values import (
    MapEvents,
    map_events,
)

#: The arms of the nine roles for an event at well 0 having left patch 3, and
#: at well 2 having left patch 1 (the track of ``_figure03_tables.spider_track``).
ARMS_AT_WELL_0 = [6, 0, 1, 8, 5, 4, 7, 2, 3]
ARMS_AT_WELL_2 = [7, 2, 3, 6, 1, 0, 8, 4, 5]


def frame_events(arms, wells, lefts, swr, animal="a", epoch="e") -> pd.DataFrame:
    """The columns of ``map_frame.epoch_frame`` that place the events in the
    frame: each role's arm, the patch left, one visit since every other well."""
    n = len(wells)
    return pd.DataFrame(
        {
            "animal": animal, "epoch_id": epoch, "is_swr": swr, "left_patch": lefts,
            "left_patch_beside_well": True, "well": wells,
            **{f"arm_{role}": np.asarray(arms)[:, j] for j, role in enumerate(ROLES)},
            **{f"since_{leaf}": np.ones(n, int) for leaf in OTHER_LEAF_ROLES},
        }
    )  # fmt: skip


def four_events() -> MapEvents:
    """Two No SWR and two SWR events of one animal, at wells 0 and 2, each with
    its content time, 1, on its own arm's segment 3 of 20; the events at well 2
    are in the epoch's last patch (no next switch)."""
    events = frame_events(
        [ARMS_AT_WELL_0, ARMS_AT_WELL_2] * 2, [0, 2, 0, 2], [3, 1, 3, 1],
        [False, False, True, True],
    ).assign(
        patch=[1, 2, 1, 2], next_patch=[2, -1, 2, -1], visits_until_patch_switch=[0, -1, 0, -1],
        visits_since_patch_switch=[0, 1, 0, 1], time_since_visit_start_s=[1.0, 3.0, 1.0, 3.0],
        time_until_visit_end_s=[0.2, 4.0, 0.2, 4.0], content_time_bins=1.0,
        after_reward=[True, False, True, False], visit_rewarded=[True, False, True, False],
    )  # fmt: skip
    content = np.zeros((4, 9, 20), dtype=np.float32)
    content[:, ROLES.index("leaf_current"), 3] = 1
    return map_events(events, content, np.zeros((4, 2)))
