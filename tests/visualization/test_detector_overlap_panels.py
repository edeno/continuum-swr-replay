"""Figure 2's and its supplement's panels of how the events overlap SWRs and
the other detectors' events (``visualization/detector_overlap_panels.py``)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from continuum_swr_replay.analysis.event_properties.event_statistics import (
    overlap_class_animal_shares,
    overlap_class_statistics,
)
from continuum_swr_replay.reported.formatting import format_number
from continuum_swr_replay.visualization import (
    detector_overlap_panels,
)
from continuum_swr_replay.visualization.palettes import OVERLAP_CLASSES
from tests.support._figure02_tables import figure02_events
from tests.support._paper_style import paper_style  # noqa: F401


def test_the_event_overlap_panel_prints_the_digits_of_the_events_summary():
    """Panel d: the bars are the mean over animals of the animals' dots, their
    percents rounded by the summary's rule (a half rounds away from zero: 12.5
    % is 13), the title gives the count of every event, and each animal is one
    dot per bar."""
    from continuum_swr_replay.reported.events.cohort import event_cohort_values
    from continuum_swr_replay.reported.formatting import formatted

    events = figure02_events()
    animals = overlap_class_animal_shares(events)
    fig, ax = plt.subplots()
    detector_overlap_panels.draw_events_bars(
        ax,
        overlap_class_statistics(events),
        animals,
        percent_text=lambda share: format_number(share, "pctnum"),
    )
    assert [t.get_text() for t in ax.texts] == ["13%", "25%", "63%"]
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert labels == ["No SWR", "Partly in SWR", "Inside SWR"]  # bottom to top
    assert ax.get_title(loc="right") == "Non-local events (n = 8)"
    assert all(len(dots.get_offsets()) == len(animals) for dots in ax.collections)
    widths = [bar.get_width() for bar in ax.patches]  # top to bottom
    np.testing.assert_allclose(
        widths, 100 * animals[list(OVERLAP_CLASSES)].mean().to_numpy()
    )
    cohort = {v.key: v for v in event_cohort_values(events, "s")}
    assert formatted(cohort["non_swr_fraction_animal_mean"]) == "63 %"
    plt.close(fig)
