"""The event-patch table refuses event ids that are not unique across sessions.

Moved from ``tests/analysis/replay_models/choice/test_id_uniqueness_preconditions.py``
when the choice suite was retired (2026-12-05): ``build_event_patch_table``
groups by ``event_id``, which fuses sessions when the ids are session-local.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_tables.arm_patch_tables import (
    build_event_patch_table,
)


def _two_session_event_arm_table_colliding_event_ids() -> pd.DataFrame:
    """Two sessions, both using event_id=1 — what session-local IDs look like."""
    rows = []
    for animal, day in (("a", 20200101), ("b", 20200202)):
        for arm in range(9):
            rows.append(
                {
                    "animal": animal,
                    "session_date": day,
                    "epoch": "02_r1",
                    "event_id": 1,  # collision across sessions
                    "stop_id": 1,
                    "candidate_arm": arm,
                    "arm_fraction": 1.0 / 9,
                    "visit_recency_trials": 0.0,
                    "reward_count_candidate_arm_last10_known_trials": 0.0,
                    "reward_fraction_candidate_arm_last10_visits": 0.0,
                    "distance_to_candidate_arm_cm": 0.0,
                    "is_same_patch_as_current": 0,
                    "current_patch": 1,
                }
            )
    return pd.DataFrame(rows)


class TestBuildEventPatchTablePrecondition:
    def test_session_local_event_ids_raise(self):
        # Two sessions, both reusing event_id=1. Without the
        # precondition, the per-(event_id, patch) groupby silently
        # fuses across sessions and the merges to event_table
        # produce a Cartesian product (a tiny repro produced 48 rows
        # instead of 6).
        eat = _two_session_event_arm_table_colliding_event_ids()
        # Add an arm_count_hard column the patch table aggregates.
        eat["arm_count_hard"] = 1.0
        eat["is_same_patch_as_current"] = 0
        eat["visit_recency_trials"] = 0.0
        eat["reward_count_candidate_arm_last10_known_trials"] = 0.0
        et = (
            eat[["animal", "session_date", "epoch", "event_id"]]
            .drop_duplicates()
            .assign(
                last_rewarded_arm=np.nan,
                prev_patch=np.nan,
                is_after_switch=0,
            )
        )
        with pytest.raises(ValueError, match="globally unique across sessions"):
            build_event_patch_table(et, eat)
