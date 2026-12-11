"""Records of the analysis rules for the tests' stored outputs
(``event_definition.analysis_rules``)."""

from __future__ import annotations

import pandas as pd

from continuum_swr_replay.analysis.event_definition.analysis_rules import (
    analysis_rules,
)
from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    stamp_table_rules,
)


def with_current_rules(frame: pd.DataFrame) -> pd.DataFrame:
    """`frame` stamped (in place) with the code's record of a table's rules
    now, as a table built now is."""
    return stamp_table_rules(frame, analysis_rules(selects=False))
