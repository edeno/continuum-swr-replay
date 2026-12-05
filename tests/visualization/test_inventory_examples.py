"""The detection comparison colors detectors by the paper's families."""

from __future__ import annotations

from continuum_swr_replay.analysis.detector_comparison import inventory_run
from continuum_swr_replay.visualization import inventory_examples


def test_detector_colors_follow_the_paper_families():
    """Every SWR definition shares COLORS["SWR"]; MUA, state-space and the two
    memoryless inventories each take their own family color."""
    from continuum_swr_replay.visualization.palettes import COLORS

    colors = {d: inventory_examples.detector_color(d) for d in inventory_run.DETECTORS}
    assert {colors[d] for d in inventory_run.SWR_DEFINITIONS} == {COLORS["SWR"]}
    assert colors["mua"] == COLORS["MUA"]
    assert colors["state_space"] == COLORS["Non-Local"]
    assert colors["memoryless"] == colors["memoryless_criteria"]
    assert colors["memoryless"] not in COLORS.values()
