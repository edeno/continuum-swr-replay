"""What the two detection-comparison reports share: a detector's label."""

from continuum_swr_replay.analysis.detector_comparison.report_inputs import label
from continuum_swr_replay.analysis.detector_comparison.schema import (
    MEMORYLESS,
    MEMORYLESS_CRITERIA,
    STATE_SPACE,
)


def test_a_pending_detectors_label_carries_the_dagger():
    assert label(MEMORYLESS) == f"{MEMORYLESS}†"
    assert label(MEMORYLESS_CRITERIA) == f"{MEMORYLESS_CRITERIA}†"
    assert label(STATE_SPACE) == STATE_SPACE
