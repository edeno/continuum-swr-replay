"""One epoch's event-feature tables: the row bookkeeping.

The tables end to end, through the runner, are in
``tests/integration/test_run_event_features.py``.
"""

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.detector_comparison import feature_epoch


def test_a_row_of_a_scored_interval_not_requested_is_refused():
    rows = np.zeros(10, dtype=bool)
    rows[2:6] = True
    intervals = pd.DataFrame({"first_row": [2, 4], "n_rows": [3, 3]})

    with pytest.raises(RuntimeError, match="1 rows of scored intervals"):
        feature_epoch._require_requested(rows, intervals)
    feature_epoch._require_requested(rows, intervals.iloc[:1])
    # an interval with no row asks for none
    feature_epoch._require_requested(
        rows, pd.DataFrame({"first_row": [9], "n_rows": [0]})
    )
