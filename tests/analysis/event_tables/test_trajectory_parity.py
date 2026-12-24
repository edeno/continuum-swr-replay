"""The shared trajectory columns are in the event table's schema.

(Until 2026-12-05 this file also checked that the ContFrag tables built the
same shared columns as the non-local ones; the ContFrag tables were retired.)
"""

from __future__ import annotations

from continuum_swr_replay.analysis.event_tables._common import (
    _EVENT_TABLE_COLUMNS,
)
from continuum_swr_replay.analysis.event_tables.trajectory import (
    SHARED_TRAJECTORY_COLUMNS,
)


def test_shared_columns_in_the_event_table_schema():
    nl_cols = set(_EVENT_TABLE_COLUMNS)
    for col in SHARED_TRAJECTORY_COLUMNS:
        assert col in nl_cols, f"shared col {col} missing from Non-Local schema"
