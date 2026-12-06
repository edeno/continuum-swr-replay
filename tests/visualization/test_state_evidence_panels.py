"""The state-evidence run's diagnostic figures: their error bars."""

import numpy as np

from continuum_swr_replay.visualization.state_evidence_panels import _error_bars


def test_points_without_an_interval_get_no_bar():
    estimate = np.array([1.0, 2.0, 3.0])
    has, (below, above) = _error_bars(
        estimate, np.array([0.5, np.nan, 2.0]), np.array([1.5, np.nan, 4.0])
    )

    assert has.tolist() == [True, False, True]
    assert below.tolist() == [0.5, 1.0] and above.tolist() == [0.5, 1.0]
