"""Figure 2h, tetrode participation (``visualization/participation_panels.py``)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba

from continuum_swr_replay.visualization import (
    heldout_gain_panels,
    participation_panels,
)
from continuum_swr_replay.visualization.palettes import COLORS
from tests.support._figure02_tables import PARTICIPATION, figure02_participation
from tests.support._paper_style import paper_style  # noqa: F401


def test_the_participation_panel_joins_each_animals_rest_to_its_events():
    """Panel h: for no-SWR then SWR events, one line per animal from its
    Local-rest controls to its events, the controls in the Local state's color
    and the events in their class's, in percent."""
    fig, ax = plt.subplots()
    participation_panels.draw_participation(ax, figure02_participation())
    for group, color in heldout_gain_panels.GROUP_COLORS.items():
        rest_x, event_x = participation_panels.REST_EVENT_X[group]
        for x, kind, dot_color in (
            (rest_x, "control", COLORS["Local"]),
            (event_x, "event", color),
        ):
            (dots,) = [
                c for c in ax.collections
                if isinstance(c, matplotlib.collections.PathCollection)
                and np.allclose(c.get_offsets()[:, 0], x)
            ]  # fmt: skip
            np.testing.assert_allclose(
                dots.get_offsets()[:, 1], 100 * np.asarray(PARTICIPATION[(group, kind)])
            )
            np.testing.assert_allclose(dots.get_facecolor()[0], to_rgba(dot_color))
        pairs = [
            line for line in ax.lines
            if np.allclose(line.get_xdata(), (rest_x, event_x))
        ]  # fmt: skip
        assert len(pairs) == 5
    assert ax.get_ylabel() == "Tetrodes active (%)"
    assert [t.get_text() for t in ax.get_xticklabels()] == [
        "Matched\nlocal\nrest", "No\nSWR", "Matched\nlocal\nrest", "SWR",
    ]  # fmt: skip
    plt.close(fig)
