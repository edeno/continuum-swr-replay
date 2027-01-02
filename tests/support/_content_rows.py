"""Made-up content-series rows and a made-up decoded posterior over the
stretch of ``tests/support/_covariate_rows.py``, for the content covariate
diagram of the supplement to Figure 5.

Each rewarded visit of the stretch holds four events (an SWR event at 2 and
at 4 s after its poke-in, a No SWR event at 3 and at 6 s), each with nine
rows, one per arm, in the columns of ``content_cohort.content_rows``: each
arm's place (``content_cohort.assign_places``), and the history columns as
the models by place have them, on the far-well rows only (0 elsewhere; the
recency count, the visits since plus 1, on every leaf row). An event's content is on one arm (share 1), except the second SWR
event of a visit, split 0.6 and 0.4 between two arms. The posterior puts its mass at the
animal's position, and on the event's arm during each event.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.replay_models import content_cohort as cc
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.data_loaders.constants import (
    LEAF_ARMS,
    WELL_PATCH_MAPPING,
)
from continuum_swr_replay.visualization import content_covariate_diagram as ccd
from continuum_swr_replay.visualization import rate_covariate_diagram as diagram
from tests.support._covariate_rows import (
    EDGE_ORDER,
    EVENT_S,
    NO_SWR_STARTS_S,
    SPACING_CM,
    SWR_STARTS_S,
    track_graph,
)

#: Each event's arm (share 1), by its place in its visit (0 to 3), and the
#: second arm of the split event.
EVENT_ARMS = (0, 6, 4, 8)
SPLIT_ARM = 1


def content_rows(stretch) -> pd.DataFrame:
    """Nine rows per event for the rewarded visits of ``stretch``."""
    visits = stretch.visits.reset_index(drop=True)
    wells = visits["well"].to_numpy(dtype=int)
    starts = sorted(
        [(s, "SWR") for s in SWR_STARTS_S] + [(s, "No SWR") for s in NO_SWR_STARTS_S]
    )
    rows = []
    for i, visit in visits.iterrows():
        if visit["rewarded"] != 1:
            continue
        previous = wells[i - 1] if i > 0 else -1
        places = cc.assign_places(np.arange(9), np.full(9, wells[i]))
        for place, (offset, kind) in enumerate(starts):
            event_id = int(visit[rate_models.UNIT]) * 10 + place
            for arm in range(9):
                if arm == wells[i]:
                    role = "current"
                elif arm == previous:
                    role = "previous"
                elif arm in LEAF_ARMS:
                    role = "other_leaf"
                else:
                    role = "trunk"
                share = float(arm == EVENT_ARMS[place])
                if place == 2:
                    share = {EVENT_ARMS[place]: 0.6, SPLIT_ARM: 0.4}.get(arm, 0.0)
                leaf = arm in LEAF_ARMS
                place_of = places[arm]
                far = place_of == cc.REFERENCE_PLACE
                earlier = [j for j in range(i) if wells[j] == arm]
                row = {
                    "animal": visit["animal"],
                    "session_date": visit["session_date"],
                    "epoch": visit["epoch"],
                    cc.KIND: kind,
                    cc.UNIT: event_id,
                    cc.VISIT: float(visit[rate_models.UNIT]),
                    cc.ARM: arm,
                    cc.ROLE: role,
                    cc.PLACE: place_of,
                    cc.FAR_VISITED: float(far and bool(earlier)),
                    cc.WELL_VISITED: float(leaf and bool(earlier)),
                    cc.RESPONSE: share,
                    cc.ARRIVAL: offset,
                    cc.LEAVING: float(visit["duration_s"]) - offset,
                    cc.ARM_REWARD_LAGS[0]: (
                        0.0
                        if not (far and earlier)
                        else (0.5 if visits.loc[earlier[-1], "rewarded"] else -0.5)
                    ),
                    cc.LEFT_PATCH: float(
                        leaf and i >= 7 and WELL_PATCH_MAPPING[arm] == 2
                    ),
                    cc.OTH: float(role == "other_leaf"),
                    cc.VALUE_ARM: 0.1 * arm if leaf else 0.0,
                    cc.UNCERT_ARM: 0.01 * arm if leaf else 0.0,
                    cc.SINCE_VISIT: (
                        np.log(np.clip(i - earlier[-1] + 1 if earlier else 200, 1, 200))
                        if leaf
                        else 0.0
                    ),
                }
                for k, column in enumerate(cc.ARM_VISIT_LAGS, start=1):
                    row[column] = float(far and len(earlier) >= k)
                rows.append(row)
    return pd.DataFrame(rows)


def posterior(behavior, stretch) -> ccd.Posterior:
    """A made-up posterior on 5 cm bins every 0.01 s: a narrow bump at the
    animal's position, moved to the middle of the event's arm (the arm of
    share 1, or of share 0.6) during each event."""
    arms = diagram.arm_ranges(track_graph(), EDGE_ORDER, SPACING_CM).set_index("arm")
    centers = np.arange(2.5, float(arms["end_cm"].max()), 5.0)
    position = behavior.position
    time = position.index.to_numpy()
    where = position["linear_position"].to_numpy().copy()
    for visit in stretch.visits.itertuples():
        if visit.rewarded != 1:
            continue
        starts = sorted([*SWR_STARTS_S, *NO_SWR_STARTS_S])
        for place, offset in enumerate(starts):
            arm = arms.loc[EVENT_ARMS[place]]
            during = (time >= visit.start_s + offset) & (
                time < visit.start_s + offset + EVENT_S
            )
            where[during] = (arm["start_cm"] + arm["end_cm"]) / 2
    probability = np.exp(-0.5 * ((centers[None, :] - where[:, None]) / 5.0) ** 2)
    probability /= probability.sum(axis=1, keepdims=True)
    return ccd.Posterior(time=time, position=centers, probability=probability)
