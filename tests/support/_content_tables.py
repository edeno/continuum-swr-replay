"""Small canonical content tables: the arm and the patch table contracts' tests
build their inputs here.

(The simulated sessions of the retired content ladders' tests were here until
2026-12-05.)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from continuum_swr_replay.data_loaders.constants import (
    ALL_ARMS,
    TRACK_SEGMENT_TO_PATCH,
    WELL_ARMS,
)


def canonical_arm_table(
    *,
    n_events: int = 4,
    fraction_scale: float = 1.0,
    undecoded_event: str | None = None,
    partial_event: str | None = None,
    crossing_event: str | None = None,
) -> pd.DataFrame:
    """A minimal table satisfying the canonical arm contract.

    ``fraction_scale`` rescales every event's fractions (1.0 is the contract).
    ``undecoded_event`` leaves one event's fraction missing on every candidate,
    as an event with no real-arm bins; ``partial_event`` leaves it missing on
    one candidate only, which the contract forbids. ``crossing_event`` starts
    inside its visit and crosses the final poke-out: ``mixed``,
    ``spans_visit_end``, no whole-window well, and the visit's well as its
    current arm.
    """
    rows = []
    for index in range(n_events):
        event = f"e{index}"
        current = index % len(WELL_ARMS)
        other = (current + 1) % len(WELL_ARMS)
        counts = np.zeros(len(ALL_ARMS))
        counts[current] = 6.0
        counts[other] = 2.0
        fractions = counts / counts.sum() * fraction_scale
        for arm in ALL_ARMS:
            fraction = fractions[arm]
            if event == undecoded_event or (
                event == partial_event and arm == len(ALL_ARMS) - 1
            ):
                fraction = np.nan
            rows.append(
                {
                    "animal": "chimi",
                    "session_date": "20200212",
                    "epoch": "02_r1",
                    "event_id": event,
                    "candidate_arm": arm,
                    "arm_count_hard": counts[arm],
                    "arm_fraction": fraction,
                    **_location(current, crossing=event == crossing_event),
                    "occupancy_well_arm": current,
                    "is_current_arm": float(arm == current),
                    "visit_recency_trials_event_leaf_centered": float(arm),
                    "is_candidate_arm_never_visited": 0.0,
                }
            )
    return pd.DataFrame(rows)


def _location(well: int, *, crossing: bool) -> dict[str, object]:
    """The whole-window location of an event at ``well``, or crossing the
    final poke-out of a visit there."""
    if crossing:
        return {
            "occupancy_state": "mixed",
            "visit_context": "spans_visit_end",
            "time_since_visit_start_s": 1.0,
            "at_well": False,
            "occupancy_well_id": np.nan,
        }
    return {
        "occupancy_state": "at_well",
        "visit_context": "in_visit",
        "time_since_visit_start_s": 1.0,
        "at_well": True,
        "occupancy_well_id": well,
    }


def canonical_patch_table(
    *, n_events: int = 4, crossing_event: str | None = None
) -> pd.DataFrame:
    """A minimal table satisfying the canonical patch contract.

    ``crossing_event`` is as in :func:`canonical_arm_table`.
    """
    patches = sorted(set(TRACK_SEGMENT_TO_PATCH.values()))
    rows = []
    for index in range(n_events):
        current_arm = index % len(WELL_ARMS)
        current_patch = TRACK_SEGMENT_TO_PATCH[current_arm]
        counts = dict.fromkeys(patches, 0.0)
        counts[current_patch] = 5.0
        counts[patches[(patches.index(current_patch) + 1) % len(patches)]] = 3.0
        total = sum(counts.values())
        for patch in patches:
            rows.append(
                {
                    "animal": "chimi",
                    "session_date": "20200212",
                    "epoch": "02_r1",
                    "event_id": f"e{index}",
                    "patch": patch,
                    "patch_count_hard": counts[patch],
                    "patch_fraction": counts[patch] / total,
                    **_location(current_arm, crossing=f"e{index}" == crossing_event),
                    "occupancy_well_arm": current_arm,
                    "is_current_patch": float(patch == current_patch),
                    "visit_recency_trials_patch": float(patch),
                    "is_patch_never_visited": 0.0,
                }
            )
    return pd.DataFrame(rows)
