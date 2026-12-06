"""Distribution panels: a cumulative distribution drawn for each group of events,
a thin line per animal and the mean over the animals in bold.

Figure 4c (the distance of the content) and Supplementary Figure S3b (the
transport speed) draw their curves with :func:`draw_cumulative_by_animal`.
"""

from __future__ import annotations

import pandas as pd
from matplotlib.axes import Axes

from continuum_swr_replay.analysis.shared_statistics import animal_mean
from continuum_swr_replay.visualization.heldout_gain_panels import GROUP_COLORS


def draw_cumulative_by_animal(ax: Axes, distribution: pd.DataFrame) -> None:
    """For each group of :data:`GROUP_COLORS`, the percent of its events at or
    below each bin's high edge: a thin line per animal and their mean in bold,
    in the group's color.

    Parameters
    ----------
    ax : Axes
    distribution : pd.DataFrame
        One row per animal, group and bin, with ``animal``, ``group``,
        ``bin_high`` and ``percent`` (``event_statistics.property_distribution``).
    """
    for group, color in GROUP_COLORS.items():
        mine = distribution[distribution["group"] == group]
        within = mine.pivot(
            index="bin_high", columns="animal", values="percent"
        ).cumsum()
        edges = within.index.to_numpy()
        ax.plot(edges, within.to_numpy(), color=color, lw=0.5, alpha=0.5)
        cumulative = within.melt(
            var_name="animal", value_name="cumulative", ignore_index=False
        ).reset_index()
        mean = animal_mean(cumulative, "bin_high", "cumulative")
        ax.plot(edges, mean.to_numpy(), color=color, lw=1.2)
