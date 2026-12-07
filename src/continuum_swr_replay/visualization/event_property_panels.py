"""The event figures' panels of the events' properties, each kind's: Figure 3a
to d (the distributions of duration, spatial extent and replay speed, with the
animals' medians and their key, the cumulative speed and the state
composition) and Supplementary Figure S3b (the transport-slope speed).

The histograms read :data:`HISTOGRAMS` (each panel's column, label, scale, bin
edges and ticks); each kind's percent per bin is the mean over animals of each
animal's (``event_statistics.property_distribution``). Nothing else is
computed here: the statistics are ``analysis/event_properties``' functions'.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from continuum_swr_replay.analysis.event_properties.event_statistics import (
    TRANSPORT_SPEED_BIN_EDGES_CM_S,
    animal_class_medians,
    class_medians,
    property_distribution,
)
from continuum_swr_replay.analysis.shared_statistics import animal_mean
from continuum_swr_replay.visualization.distribution_panels import (
    draw_cumulative_by_animal,
)
from continuum_swr_replay.visualization.heldout_gain_panels import GROUP_NAMES
from continuum_swr_replay.visualization.palettes import (
    EVENT_KINDS,
    REFERENCE_COLOR,
)
from continuum_swr_replay.visualization.publication_style import (
    SMALL_SIZE,
)
from continuum_swr_replay.visualization.series_figure_standards import (
    RIGHT,
)

# Panels a, b, c: (column, x label, scale, bin edges, x ticks). A tick at an
# end of the axis that starts with ≤ or ≥ says its bin also holds the events
# beyond the axis; an end without one holds none (``draw_histogram`` checks).
HISTOGRAMS = {
    "duration": (
        "event_duration_s", "Duration (ms)", 1e3,
        np.arange(0, 401, 8), {0: "0", 200: "200", 400: "≥400"},
    ),
    "extent": (
        "spatial_extent_cm", "Spatial extent (cm)", 1.0,
        np.linspace(0, 240, 41), {0: "0", 100: "100", 200: "200"},
    ),
    "speed": (
        "map_line_fit_speed_cm_s", "Replay speed (cm/s)", 1.0,
        np.arange(0, 1501, 50),
        {0: "0", 500: "500", 1000: "1000", 1500: "≥1500"},
    ),
}  # fmt: skip


def draw_histogram(ax, events: pd.DataFrame, key: str) -> None:
    """A property's distribution for each kind, % of the kind's events per bin
    (the mean over animals of each animal's percent, itself the mean over its
    epochs: ``event_statistics.property_distribution``), with each kind's
    median (triangle: the mean of the animals' medians) and, under it, each
    animal's (ticks).

    The events beyond an end of the axis are counted in its end bin, whose tick
    then says so (≤ or ≥). An event beyond an end that is not marked raises, and
    so does an event without a value: the caption's n is every event.
    """
    column, label, scale, edges, ticks = HISTOGRAMS[key]
    if events[column].isna().any():
        raise ValueError(f"{label}: an event has no value")
    medians = class_medians(events, column)
    animals = animal_class_medians(events, column)
    marked_below = ticks.get(edges[0], "").startswith("≤")
    marked_above = ticks.get(edges[-1], "").startswith("≥")
    top = 0.0
    values = scale * events[column]
    below, above = (values < edges[0]).any(), (values > edges[-1]).any()
    if (below and not marked_below) or (above and not marked_above):
        raise ValueError(f"{label}: an event lies beyond the axis, unmarked")
    percent = _mean_percent(
        events.assign(**{column: values.clip(edges[0], edges[-1])}), column, edges
    )
    for name, color in EVENT_KINDS.values():
        share = percent[name].to_numpy()
        ax.stairs(share, edges, color=color, fill=True, alpha=0.25, lw=0)
        ax.stairs(share, edges, color=color, lw=0.8)
        top = max(top, share.max())
    for (_, color), word in zip(EVENT_KINDS.values(), ("non_swr", "swr"), strict=True):
        ax.plot(
            scale * medians[f"median_{word}"], top * 1.19, marker="v", ms=3.5,
            color=color, lw=0,
        )  # fmt: skip
        ax.vlines(scale * animals[word], top * 1.04, top * 1.12, color=color, lw=0.6)
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(0, top * 1.26)
    ax.set_xlabel(label)
    ax.set_xticks(list(ticks), list(ticks.values()))


#: The key of the marks above a, b and c's histograms (``draw_histogram``:
#: the triangle is the mean over the animals of each animal's median, the
#: ticks each animal's median), written once, in the strip of the kinds'
#: legend at the figure's right, where it covers no data.
MEDIAN_KEY = (("v", "mean of the animals' medians"), ("|", "each animal's median"))


#: The ``gid`` of :data:`MEDIAN_KEY`'s legend (``panel_export`` saves it
#: apart from the panels).
MEDIAN_KEY_GID = "median key"


#: The least gap (pt) between the kinds' legend and :data:`MEDIAN_KEY`.
MEDIAN_KEY_GAP_PT = 8.0


def median_key(fig, kinds) -> None:
    """:data:`MEDIAN_KEY` in the reference gray, right aligned at the
    panels' right edge, centered on the height of the kinds' legend
    ``kinds``; the kinds' legend, its numbers of events making it long, moved
    left along its row as far as it must be to stay
    :data:`MEDIAN_KEY_GAP_PT` from the key (its height and its gap to the
    panels kept)."""
    handles = [
        Line2D([], [], ls="none", marker=marker, ms=3.5, mew=0.8 if marker == "|" else 0,
               color=REFERENCE_COLOR)
        for marker, _ in MEDIAN_KEY
    ]  # fmt: skip
    to_figure = fig.transFigure.inverted()
    box = kinds.get_window_extent().transformed(to_figure)
    key = fig.legend(
        handles, [label for _, label in MEDIAN_KEY], loc="center right",
        bbox_to_anchor=(RIGHT, (box.y0 + box.y1) / 2), ncol=2, frameon=False,
        fontsize=SMALL_SIZE, handlelength=0.8, handletextpad=0.4,
        columnspacing=1.0, borderaxespad=0.0, borderpad=0.0,
    )  # fmt: skip
    key.set_gid(MEDIAN_KEY_GID)
    fig.draw_without_rendering()
    key_left = key.get_window_extent().transformed(to_figure).x0
    over = box.x1 + MEDIAN_KEY_GAP_PT / 72 / fig.get_figwidth() - key_left
    if over > 0:
        anchor = kinds.get_bbox_to_anchor().transformed(to_figure)
        kinds.set_bbox_to_anchor((anchor.x0 - over, anchor.y0), fig.transFigure)


def _mean_percent(events: pd.DataFrame, column: str, edges) -> pd.DataFrame:
    """Each kind's percent of its events in each bin, the mean over animals of
    each animal's (``event_statistics.property_distribution``): one column per
    kind's name, one row per bin in the order of ``edges``."""
    distribution = property_distribution(events, column, np.asarray(edges))
    return pd.DataFrame(
        {
            name: animal_mean(
                distribution[distribution["group"] == group], "bin_low", "percent"
            ).to_numpy()
            for group, name in GROUP_NAMES.items()
        }
    )


def draw_cumulative(ax, events: pd.DataFrame, key: str) -> None:
    """The share of each kind's events at or below each value, on the
    histogram's axis: the mean over animals of each animal's share (the mean
    over its epochs), from bins a 300th of the axis wide. What a curve lacks
    of 100 % at the end of the axis is the share of events beyond it (the
    histogram's end bin)."""
    column, label, scale, edges, ticks = HISTOGRAMS[key]
    if events[column].isna().any():
        raise ValueError(f"{label}: an event has no value")
    grid = np.linspace(edges[0], edges[-1], 301)
    # an event below the axis counts from its start; one above it in no bin
    percent = _mean_percent(
        events.assign(**{column: (scale * events[column]).clip(lower=edges[0])}),
        column,
        grid,
    )
    for name, color in EVENT_KINDS.values():
        ax.plot(grid[1:], percent[name].cumsum(), color=color, lw=0.8)
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100])
    ax.set_xlabel(label)
    ax.set_xticks(list(ticks), list(ticks.values()))


def draw_state_composition(ax, statistics: pd.DataFrame) -> None:
    """Panel d: the mean probability of the Continuous and of the Fragmented
    state over an event's time bins (not time classified into a state; the two
    do not sum to 100, the rest being the Local and No-Spike states).

    Bars are the animals' mean, dots the animals
    (``event_statistics.state_composition_statistics``).
    """
    for g, (is_swr, (_, color)) in enumerate(EVENT_KINDS.items()):
        row = statistics.loc["SWR" if is_swr else "no SWR"]  # the statistic's names
        for x, state in enumerate(("continuous", "fragmented")):
            position = x + (g - 0.5) * 0.36
            ax.bar(position, 100 * row[f"{state}_animal_mean"], width=0.34, color=color)
            animals = 100 * row[f"{state}_animals"]
            ax.scatter(
                position + np.linspace(-0.08, 0.08, len(animals)), animals, s=3,
                color="k", lw=0, zorder=3,
            )  # fmt: skip
    ax.set_xticks([0, 1], ["Continuous", "Fragmented"], rotation=30, ha="right")
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel("Mean state\nprobability (%)")


SPEED_TICKS_CM_S = (0, 500, 1000)


def draw_transport_speed(ax: Axes, distribution: pd.DataFrame) -> None:
    """Panel b, the speed panel: for no-SWR and SWR events, the percent of the
    class's events (with a speed) whose transport-slope speed is at most each
    speed, a thin line per animal and their mean in bold in the class's color
    (``distribution``: ``events_figure_inputs.read_supp_figure03_inputs``' ``speed``)."""
    draw_cumulative_by_animal(ax, distribution)
    ax.set_xlim(TRANSPORT_SPEED_BIN_EDGES_CM_S[0], TRANSPORT_SPEED_BIN_EDGES_CM_S[-1])
    ax.set_xticks(SPEED_TICKS_CM_S)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100])
    ax.set_xlabel("Speed (cm/s)")
    ax.set_ylabel("Cumulative %\nof events")
    ax.set_title("Distribution's speed", fontsize=SMALL_SIZE)
