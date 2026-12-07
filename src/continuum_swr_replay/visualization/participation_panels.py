"""Tetrode participation, Local rest against events: Figure 2h
(:func:`draw_participation`, of ``participation.participation_statistics``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from continuum_swr_replay.visualization.heldout_gain_panels import (
    GROUP_COLORS,
    animal_values,
)
from continuum_swr_replay.visualization.palettes import ANIMAL_LINE_COLOR, COLORS
from continuum_swr_replay.visualization.panel_layout import (
    TICK_LABEL_SHIFT_PT,
    shift_text,
)
from continuum_swr_replay.visualization.publication_style import SMALL_SIZE

REST_EVENT_X = {"no SWR": (0.0, 1.0), "SWR": (2.4, 3.4)}
"""Panel h: each group's Local-rest and event positions on the x axis."""


def draw_participation(ax: Axes, statistics: pd.DataFrame) -> None:
    """Panel h, the participation panel: tetrode participation, Local rest against
    events, one line per animal from its length-matched Local-rest controls to
    its events, for no-SWR and SWR events (``statistics``:
    ``events_figure_inputs.read_participation``)."""
    for group, color in GROUP_COLORS.items():
        x = REST_EVENT_X[group]
        rest, event = (
            animal_values(statistics.loc[(group, kind)], "participation_animals", 100)
            for kind in ("control", "event")
        )
        for animal in event.index.intersection(rest.index):  # paired by animal
            ax.plot(x, (rest[animal], event[animal]), color=ANIMAL_LINE_COLOR, lw=0.5,
                    zorder=1)  # fmt: skip
        ax.scatter(np.full(rest.size, x[0]), rest, s=6, color=COLORS["Local"], lw=0,
                   zorder=2)  # fmt: skip
        ax.scatter(np.full(event.size, x[1]), event, s=6, color=color, lw=0,
                   zorder=2)  # fmt: skip
    ax.set_ylabel("Tetrodes active (%)")
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100])
    ax.set_xlim(-0.5, 3.9)
    ticks = [x for pair in REST_EVENT_X.values() for x in pair]
    # horizontal, on short lines, so that they do not hang into the next row;
    # "matched": each rest window has its event's duration, so the two rest
    # columns differ as the two kinds of event differ in duration
    rest = "Matched\nlocal\nrest"
    ax.set_xticks(ticks, [rest, "No\nSWR", rest, "SWR"])
    for k, label in enumerate(ax.get_xticklabels()):
        shift_text(label, TICK_LABEL_SHIFT_PT * (1 if k % 2 else -1))
    ax.set_title("Participation", fontsize=SMALL_SIZE, pad=3)
