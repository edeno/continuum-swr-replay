"""The detection comparison's colors: a detector's events and the animal's position.

Figure 2 and the event features report
(``scripts/detector_comparison/report_event_features.py``) color a detector's
events by its family (:func:`detector_color`); the evidence drawings draw the
animal's position in :data:`ANIMAL_POSITION_COLOR`.
"""

from continuum_swr_replay.analysis.detector_comparison import inventory_run
from continuum_swr_replay.visualization.figure_utilities import WONG
from continuum_swr_replay.visualization.palettes import COLORS

__all__ = [
    "ANIMAL_POSITION_COLOR",
    "MEMORYLESS_COLOR",
    "detector_color",
]

ANIMAL_POSITION_COLOR = "magenta"
"""The animal's position over a posterior, as in Figure 1."""
MEMORYLESS_COLOR = WONG[5]
"""The memoryless inventories: Wong blue, which no ``COLORS`` entry uses."""


def detector_color(detector: str) -> str:
    """The paper's color for a detector's events: ``COLORS`` by family.

    Every SWR definition takes ``COLORS["SWR"]``, ``mua`` ``COLORS["MUA"]`` and
    ``state_space`` ``COLORS["Non-Local"]``; both memoryless inventories take
    :data:`MEMORYLESS_COLOR`. The bars' rows name the detector.
    """
    if detector in inventory_run.SWR_DEFINITIONS:
        return str(COLORS["SWR"])
    if detector == "mua":
        return str(COLORS["MUA"])
    if detector == "state_space":
        return str(COLORS["Non-Local"])
    return str(MEMORYLESS_COLOR)
