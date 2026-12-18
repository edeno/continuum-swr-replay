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

#: The arms of the nine roles for an event at well 0 having left patch 3 (the
#: patch next to well 0), at well 0 having left patch 2 (the patch next to its
#: other well), and at well 2 having left patch 1 (the track of
#: ``_figure03_tables.spider_track``).
ARMS_AT_WELL_0 = [6, 0, 1, 8, 5, 4, 7, 2, 3]
ARMS_AT_WELL_0_LEFT_2 = [6, 0, 1, 7, 2, 3, 8, 5, 4]
ARMS_AT_WELL_2 = [7, 2, 3, 6, 1, 0, 8, 4, 5]


def frame_events(arms, wells, lefts, swr, animal="a", epoch="e") -> pd.DataFrame:
    """The columns of ``map_frame.epoch_frame`` that place the events in the
    frame: each role's arm, the patch left, one visit since every other well."""
    n = len(wells)
    return pd.DataFrame(
        {
            "event_id": np.arange(1, n + 1), "animal": animal, "epoch_id": epoch,
            "is_swr": swr, "left_patch": lefts,
            "left_patch_beside_well": True, "well": wells,
            **{f"arm_{role}": np.asarray(arms)[:, j] for j, role in enumerate(ROLES)},
            **{f"since_{leaf}": np.ones(n, int) for leaf in OTHER_LEAF_ROLES},
        }
    )  # fmt: skip


def four_event_table() -> pd.DataFrame:
    """Two No SWR and two SWR events of one animal: at well 0 on the last
    visit before a move to patch 2 (the first visit in patch 1, rewarded, 1 s
    after arrival and 0.2 s before leaving), and at well 2 on the second visit
    in the epoch's last patch (no next switch; unrewarded; 3 s after arrival,
    4 s before leaving)."""
    return frame_events(
        [ARMS_AT_WELL_0, ARMS_AT_WELL_2] * 2, [0, 2, 0, 2], [3, 1, 3, 1],
        [False, False, True, True],
    ).assign(
        patch=[1, 2, 1, 2], next_patch=[2, -1, 2, -1], visits_until_patch_switch=[0, -1, 0, -1],
        visits_since_patch_switch=[0, 1, 0, 1], time_since_visit_start_s=[1.0, 3.0, 1.0, 3.0],
        time_until_visit_end_s=[0.2, 4.0, 0.2, 4.0], content_time_bins=1.0,
        after_reward=[True, False, True, False], visit_rewarded=[True, False, True, False],
    )  # fmt: skip


def own_arm_content(n_events: int) -> np.ndarray:
    """Each event's content time, 1, on its own arm's segment 3 of 20, shape
    (n_events, 9, 20)."""
    content = np.zeros((n_events, 9, 20), dtype=np.float32)
    content[:, ROLES.index("leaf_current"), 3] = 1
    return content


def four_events() -> MapEvents:
    """:func:`four_event_table` in the frame, with :func:`own_arm_content`."""
    return map_events(four_event_table(), own_arm_content(4), np.zeros((4, 2)))


def strip_columns(n_segments: int = 20, blocks=None) -> dict:
    """Made-up stored maps of every column of a strip's blocks (by default
    Figure 5a's, ``content_map_panels.STRIP_BLOCKS``), by (page, stored
    title): each column's value on the current well's arm its place in the
    strip, k / 10, for both kinds; No SWR's animal at (k, 0), SWR's mark
    missing."""
    from continuum_swr_replay.visualization.content_map_panels import STRIP_BLOCKS

    columns, k = {}, 0
    for block in STRIP_BLOCKS if blocks is None else blocks:
        for stored, _ in block.columns:
            logs = np.zeros((2, 9, n_segments))
            logs[:, ROLES.index("leaf_current")] = k / 10
            marks = np.full((2, 3, 2), np.nan)
            marks[0, 0] = (k, 0.0)
            columns[block.page, stored] = (logs, marks)
            k += 1
    return columns
