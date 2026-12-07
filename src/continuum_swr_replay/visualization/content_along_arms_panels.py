"""Where the events' content lies on the track: Figure 3e to g (Figure 4a to c,
a figure of its own, from 2026-12-04 until the lead gave each respect in
which the text compares the kinds one figure, 2026-12-06).

Each event's content time is its position distribution at each time bin (the
posterior of the two non-local states over the place bins) summed over its
time bins (``scripts/event_properties/measure_content_mass_along_arms.py``),
placed on the arms (``content_along_arms``): the track drawn once per kind,
each arm's segments colored by the kind's content density against what
content spread evenly over the track would give (:func:`draw_density_tracks`,
:func:`label_track`); content time per cm from the center out to the
junctions and on to the wells (:func:`draw_profiles`); and the distance of the
content from the animal (:func:`draw_content_distance`); :func:`draw_track_row`
lays the three out as Figure 3's second row. Supplementary Figure S3's panels
of where the content lies are here too: the shares of content time at a
remote and at the animal's own well (:func:`draw_well_shares`, S3c), a share
per class and kind (:func:`draw_kind_class_bars`, S3d to g) and the remote-well
share by spatial extent (:func:`draw_remote_well_by_extent`, S3h). Nothing is
computed here: the densities, shares and distributions are
``analysis/event_properties``' functions' outputs.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.ticker import NullLocator

from continuum_swr_replay.analysis.constants import REMOTE_CM
from continuum_swr_replay.analysis.event_properties.content_along_arms import (
    EXTENT_BIN_EDGES_CM,
    N_SEGMENTS,
)
from continuum_swr_replay.analysis.event_properties.event_statistics import (
    AT_WELL_CM,
    DISTANCE_BIN_EDGES_CM,
    NEAR_CM,
)
from continuum_swr_replay.visualization.distribution_panels import (
    draw_cumulative_by_animal,
)
from continuum_swr_replay.visualization.heldout_gain_panels import (
    REFERENCE_COLOR,
    name_groups,
)
from continuum_swr_replay.visualization.palettes import ANIMAL_LINE_COLOR, EVENT_KINDS
from continuum_swr_replay.visualization.publication_style import SMALL_SIZE
from continuum_swr_replay.visualization.series_figure_standards import (
    LEFT,
    RIGHT,
    set_title,
)

# Half the width of an arm drawn in the track panel, track units (cm).
ARM_HALF_WIDTH_CM = 9.0
# The track panel: the color scale's limit, log2 of a kind's density over even content's,
# and its tick labels: a segment beyond an end is drawn in the end's color.
DENSITY_LIMIT_LOG2 = 2
DENSITY_TICK_LABELS = ("≤¼×", "even", "≥4×")
# The arms panel: the top of the y axis (% of content time per cm), above every
# animal's curve, so that the shares written in the panel clear them.
PROFILE_TOP_PERCENT_PER_CM = 4.0
# The arms panel: the height of the bars that mark the zones by the center, a patch
# junction and a well along the x axis, as a part of the axes' height.
ZONE_BAR_HEIGHT = 0.03
# The arms panel: the bars' name, written once over the well's bar.
ZONE_LABEL = f"within {AT_WELL_CM:g} cm"
# The track panel: the color of content sparser than even content, for either kind.
C_BELOW_EVEN = "#6e6e6e"


def _keep_side(
    polygon: np.ndarray, point: np.ndarray, toward: np.ndarray
) -> np.ndarray:
    """The part of a convex polygon on the side of the line through ``point``
    that ``toward`` (the line's normal) points to."""
    side = (polygon - point) @ toward
    kept = []
    for i in range(len(polygon)):
        j = (i + 1) % len(polygon)
        if side[i] >= 0:
            kept.append(polygon[i])
        if (side[i] >= 0) != (side[j] >= 0):
            crossing = side[i] / (side[i] - side[j])
            kept.append(polygon[i] + crossing * (polygon[j] - polygon[i]))
    return np.asarray(kept).reshape(-1, 2)


def track_bands(
    track_graph, edge_order, values: pd.Series
) -> tuple[list[np.ndarray], np.ndarray]:
    """Each arm segment as a band ``ARM_HALF_WIDTH_CM`` to each side of its arm,
    and its value.

    Where arms meet, a band ends on the lines halfway between its arm and each
    neighbor, so the bands of a junction fit together: none lies over another
    and no segment is hidden.

    Parameters
    ----------
    track_graph : networkx.Graph
        Nodes with ``pos`` (cm), edges with ``edge_id`` (the arm).
    edge_order : sequence of (node, node)
        The arms, each from its first node (segment 0) to its second.
    values : pd.Series
        One value per segment, indexed by ``arm`` and ``segment``.

    Returns
    -------
    polygons : list of NDArray, each shape (n_corners, 2)
        One per arm and segment, in the order of ``edge_order``.
    shown : NDArray, shape (n_arms * N_SEGMENTS,)
        Each polygon's value.
    """
    position = {
        node: np.asarray(track_graph.nodes[node]["pos"], dtype=float)
        for node in track_graph
    }
    polygons, shown = [], []
    for first, second in edge_order:
        arm = track_graph.edges[first, second]["edge_id"]
        along = position[second] - position[first]
        unit = along / np.hypot(*along)
        normal = np.array([-unit[1], unit[0]]) * ARM_HALF_WIDTH_CM
        # At each end: nearer this arm than each other arm that leaves the node.
        cuts = []
        for node, outward in ((first, unit), (second, -unit)):
            for other in track_graph.neighbors(node):
                if other not in (first, second):
                    toward = position[other] - position[node]
                    cuts.append((position[node], outward - toward / np.hypot(*toward)))
        for segment in range(N_SEGMENTS):
            a = position[first] + along * segment / N_SEGMENTS
            b = position[first] + along * (segment + 1) / N_SEGMENTS
            polygon = np.array([a + normal, b + normal, b - normal, a - normal])
            for point, toward in cuts:
                polygon = _keep_side(polygon, point, toward)
            if len(polygon) < 3:
                raise ValueError(
                    f"arm {arm}'s segment {segment} has no room to be drawn"
                )
            polygons.append(polygon)
            shown.append(values[(arm, segment)])
    return polygons, np.asarray(shown, dtype=float)


def draw_density_tracks(axes, track_graph, edge_order, against_even: pd.Series) -> None:
    """The track once per kind (``axes``: no SWR, then SWR), each segment colored
    by log2 of the kind's content density over even content's
    (``content_along_arms.log2_density_against_even``): gray where sparser than
    even, the kind's color where denser. The scale saturates at
    ``DENSITY_LIMIT_LOG2``, and its end labels say so."""
    limit = DENSITY_LIMIT_LOG2
    for ax, (is_swr, (name, color)) in zip(axes, EVENT_KINDS.items(), strict=True):
        polygons, values = track_bands(
            track_graph, edge_order, against_even.loc[is_swr]
        )
        # Filled bands, not thick lines: the journal caps line width.
        bands = PolyCollection(
            polygons,
            array=np.clip(values, -limit, limit),
            cmap=LinearSegmentedColormap.from_list(
                name, [C_BELOW_EVEN, "#f4f4f4", color]
            ),
            norm=TwoSlopeNorm(0.0, -limit, limit),
            linewidths=0,
        )
        ax.add_collection(bands)
        ax.autoscale_view()
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(name, fontsize=SMALL_SIZE, color=color, pad=2)
        bar = plt.colorbar(
            bands, ax=ax, orientation="horizontal", shrink=0.6, aspect=14, pad=0.03,
            ticks=[-limit, 0, limit],
        )  # fmt: skip
        bar.ax.set_xticklabels(DENSITY_TICK_LABELS)
        bar.ax.tick_params(length=2)
        bar.outline.set_linewidth(0.5)


def label_track(ax, track_graph) -> None:
    """Name the track's places on a drawn track: its center, a junction and a
    well, the ends of the arms panel's axis (:func:`draw_profiles`).

    No name lies over a band and none needs a line. The well's name is beside
    the end of its arm. The junction's and the center's sit in the notch where
    two arms part: the junction's with a corner at the notch, the center's
    under it, as far down as its width needs to clear the two arms. The
    junction named is the topmost and the well its right one. The figure is
    drawn once here, to measure the center's name.
    """
    position = {
        node: np.asarray(track_graph.nodes[node]["pos"], dtype=float)
        for node in track_graph
    }
    is_well = {node: track_graph.degree(node) == 1 for node in track_graph}
    junctions = [
        node
        for node in track_graph
        if not is_well[node] and any(is_well[n] for n in track_graph.neighbors(node))
    ]
    (center,) = [n for n in track_graph if not is_well[n] and n not in junctions]
    junction = max(junctions, key=lambda node: position[node][1])
    well = max(
        (n for n in track_graph.neighbors(junction) if is_well[n]),
        key=lambda node: position[node][0],
    )
    half = ARM_HALF_WIDTH_CM
    gap = 2.0  # cm between a name and the nearest band

    def notch(node, first, second):
        """Where the bands of two arms that leave ``node`` part, the unit vector
        from the node into the opening between them, and half its angle."""
        toward = [
            (position[other] - position[node])
            / np.hypot(*(position[other] - position[node]))
            for other in (first, second)
        ]
        opening = toward[0] + toward[1]
        sine = abs(toward[0][0] * toward[1][1] - toward[0][1] * toward[1][0])
        half_angle = 0.5 * np.arccos(np.clip(toward[0] @ toward[1], -1, 1))
        return (
            position[node] + opening * half / sine,
            opening / np.hypot(*opening),
            half_angle,
        )

    style = {"color": "0.3", "fontsize": SMALL_SIZE}
    ax.annotate(
        "well", position[well], position[well] + [half + gap, 0], ha="left",
        va="center", **style,
    )  # fmt: skip
    # The junction: a corner of its name at the notch between its trunk arm and
    # the named well's arm, the name running into the opening.
    tip, into, _ = notch(junction, center, well)
    ax.annotate(
        "junction", position[junction], tip + gap * into,
        ha="left" if into[0] > 0 else "right",
        va="top" if into[1] < 0 else "bottom", **style,
    )  # fmt: skip
    # The center: under the notch between the two arms that leave it downward.
    lower = sorted(track_graph.neighbors(center), key=lambda n: position[n][1])[:2]
    tip, into, half_angle = notch(center, *lower)
    name = ax.annotate(
        "center", position[center], tip, ha="center",
        va="top" if into[1] < 0 else "bottom", **style,
    )  # fmt: skip
    ax.figure.draw_without_rendering()
    extent = name.get_window_extent().transformed(ax.transData.inverted())
    name.set_position(
        tip
        + (0.5 * extent.width / np.tan(half_angle) + gap / np.sin(half_angle)) * into
    )


def draw_profiles(
    ax,
    profiles: pd.DataFrame,
    shares: pd.DataFrame,
    even: dict,
    animal_profiles: pd.DataFrame | None = None,
    *,
    percent_text: Callable[[float], str],
) -> None:
    """Content time per cm along the trunk arms (center to junction) and the
    leaf arms (junction to well), each kind; and what content spread evenly
    over the track would give (``even``: ``content_along_arms.even_content``),
    a flat line. The parts of the arms within ``AT_WELL_CM`` of the center, of a
    patch junction and of a well are marked by a bar along the x axis, over the
    name of each place,
    and each kind's share of content time at a well is written under the
    heading "At a well", with even content's, in the room above the curves.
    With
    ``animal_profiles`` (the profiles of each animal), a thin line per animal
    under each kind's. ``percent_text`` writes a share (a fraction) as the
    number before the percent sign (the figure script's, as Figure 2's)."""
    x = (np.arange(N_SEGMENTS) + 0.5) / N_SEGMENTS
    even_percent = 100 * even["density_per_cm"]
    ax.axhline(even_percent, color="0.5", lw=0.6, ls=(0, (4, 2)), zorder=0, gid="even")
    ax.annotate(
        "even", (0.03, even_percent), xycoords=ax.get_yaxis_transform(),
        xytext=(0, -1.5), textcoords="offset points", ha="left", va="top",
        color="0.4", fontsize=SMALL_SIZE,
    )  # fmt: skip
    trunk, leaf = even["trunk_arm_fraction"], even["leaf_arm_fraction"]
    for low, high in ((0, trunk), (1 - trunk, 1 + leaf), (2 - leaf, 2)):
        ax.axvspan(
            low, high, ymin=0, ymax=ZONE_BAR_HEIGHT, color="0.55", lw=0, gid="zone"
        )
    # the bars named once, over the well's: what the zones are
    ax.text(
        2 - leaf / 2, ZONE_BAR_HEIGHT + 0.02, ZONE_LABEL, color="0.4",
        transform=ax.get_xaxis_transform(), ha="right", va="bottom",
        fontsize=SMALL_SIZE, gid="zone label",
    )  # fmt: skip
    ax.text(
        0.03, 0.97, "At a well:", transform=ax.transAxes, color="0.25",
        ha="left", va="top", fontsize=SMALL_SIZE,
    )  # fmt: skip
    ax.text(
        0.03, 0.70, f"even: {percent_text(even['at_well_fraction'])}%",
        transform=ax.transAxes, color="0.4", ha="left", va="top",
        fontsize=SMALL_SIZE,
    )  # fmt: skip
    for is_swr, (name, color) in EVENT_KINDS.items():
        trunk = profiles.loc[(is_swr, "trunk"), "density_per_cm"].to_numpy()
        leaf = profiles.loc[(is_swr, "leaf"), "density_per_cm"].to_numpy()
        if animal_profiles is not None:
            for _, own in animal_profiles.loc[is_swr].groupby("animal"):
                for offset, arm_type in ((0, "trunk"), (1, "leaf")):
                    values = own.xs(arm_type, level="arm_type")["density_per_cm"]
                    ax.plot(
                        offset + x, 100 * values.to_numpy(), color=color, lw=0.5,
                        alpha=0.45, gid="animal",
                    )  # fmt: skip
        ax.plot(x, 100 * trunk, color=color)
        ax.plot(1 + x, 100 * leaf, color=color)
        ax.text(
            0.03, 0.88 - 0.09 * is_swr,
            f"{name}: {percent_text(shares.loc[is_swr, 'at_well'])}%",
            transform=ax.transAxes, color=color, ha="left", va="top",
            fontsize=SMALL_SIZE,
        )  # fmt: skip
    ax.set_yscale("log")
    ax.set_yticks([0.1, 0.2, 0.5, 1], ["0.1", "0.2", "0.5", "1"])
    # room above the curves for the shares at a well
    ax.set_ylim(top=PROFILE_TOP_PERCENT_PER_CM)
    ax.axvline(1, color="0.8", lw=0.5, zorder=0)
    ax.set_xticks([0, 1, 2], ["center", "junction", "well"])
    ax.set_xlim(0, 2)
    for x_mid, name in ((0.5, "trunk arms"), (1.5, "leaf arms")):
        ax.text(
            x_mid, -0.17, name, transform=ax.get_xaxis_transform(), ha="center",
            va="top", fontsize=SMALL_SIZE, color="0.35",
        )  # fmt: skip
    ax.set_ylabel("% content time per cm")
    set_title(ax, "Content time along the arms")


DISTANCE_XLABEL = "Distance (cm)"
"""The distance panel's x label, under its title (:data:`DISTANCE_TITLE`):
each event's mean over its bins of the distance along the track of the
decoded place from the animal's."""
DISTANCE_TITLE = "Distance of the content\nfrom the animal"
"""The distance panel's title: what the distance is (the lead, 2026-12-04)."""
DISTANCE_YLABEL = "Cumulative %\nof events"
"""The distance panel's y label: the curve is cumulative, the percent of a
class's events whose content lies at most as far from the animal as the x
value."""
DISTANCE_TICKS_CM = (5, 20, 100)


def draw_content_distance(ax: Axes, distribution: pd.DataFrame) -> None:
    """The distance panel: for no-SWR and SWR events, the percent of the
    class's events whose content lies within each distance of the animal (the
    distribution's bins summed up to each bin's high edge) on a log axis, a
    thin line per animal and their mean in bold in the class's color, the
    classes named in their colors, and dotted lines at 20 cm (near) and
    100 cm (remote), each named along it, where the heights are the
    shares under 20 cm and under 100 cm (``distribution``: ``event_statistics.content_distance_distribution``)."""
    draw_cumulative_by_animal(ax, distribution)
    for cut in (NEAR_CM, REMOTE_CM):
        ax.axvline(cut, color=REFERENCE_COLOR, lw=0.6, ls=":", zorder=1)
        # each line named along it, on its left, above the curves there
        ax.annotate(
            f"{cut:g} cm", (cut, 0.62), xycoords=ax.get_xaxis_transform(),
            xytext=(-1.5, 0), textcoords="offset points", ha="right", va="center",
            rotation=90, color=REFERENCE_COLOR, fontsize=SMALL_SIZE,
            gid="distance cut",
        )  # fmt: skip
    name_groups(ax, 0.02, 1.0, 0.1, "left")
    ax.set_xscale("log")
    ax.set_xlim(DISTANCE_BIN_EDGES_CM[0], DISTANCE_BIN_EDGES_CM[-1])
    ax.set_xticks(DISTANCE_TICKS_CM, [f"{t:g}" for t in DISTANCE_TICKS_CM])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100])
    ax.set_xlabel(DISTANCE_XLABEL)
    ax.set_ylabel(DISTANCE_YLABEL)
    set_title(ax, DISTANCE_TITLE)


#: The second row: e (two tracks) :data:`TRACK_COLUMN_IN` wide (in; the width
#: it had at the former 6.5 in page, as wide as f and g together there: the
#: tracks keep their size, and the full width's added room goes to f and g),
#: f the wider of f and g; the gaps (shares of a panel's width).
TRACK_COLUMN_IN, TRACK_WSPACE = 2.705, 0.15


F_G_WIDTHS, F_G_WSPACE = (1.5, 1.0), 0.6


def draw_track_row(
    fig: Figure,
    events: Mapping,
    top: float,
    bottom: float,
    percent_text: Callable[[float], str],
) -> dict[str, list[Axes]]:
    """Panels e to g between the figure fractions ``top`` and ``bottom``: e, the track once per kind under one title, as
    wide as f and g together; f, the arms (each share written by
    ``percent_text``, :func:`draw_profiles`); g, the distance. Returns each
    letter's axes."""
    # the columns' widths with the gap between them (a share of their mean)
    columns_in = (RIGHT - LEFT) * fig.get_figwidth() / (1 + TRACK_WSPACE / 2)
    grid = fig.add_gridspec(
        1, 2, left=LEFT, right=RIGHT, top=top, bottom=bottom,
        width_ratios=(TRACK_COLUMN_IN, columns_in - TRACK_COLUMN_IN),
        wspace=TRACK_WSPACE,
    )  # fmt: skip
    ax_frame = fig.add_subplot(grid[0])
    ax_frame.axis("off")
    set_title(ax_frame, "Content time per cm, against even")
    tracks_grid = grid[0].subgridspec(1, 2, wspace=0.1)
    ax_tracks = [fig.add_subplot(tracks_grid[0]), fig.add_subplot(tracks_grid[1])]
    draw_density_tracks(
        ax_tracks, events["track_graph"], events["edge_order"], events["against_even"]
    )
    label_track(ax_tracks[0], events["track_graph"])
    f_g_grid = grid[1].subgridspec(1, 2, width_ratios=F_G_WIDTHS, wspace=F_G_WSPACE)
    ax_f = fig.add_subplot(f_g_grid[0])
    draw_profiles(
        ax_f, events["profiles"], events["place_shares"], events["even"],
        events["animal_profiles"],
        percent_text=percent_text,
    )  # fmt: skip
    ax_g = fig.add_subplot(f_g_grid[1])
    draw_content_distance(ax_g, events["distance"])
    return {"e": [ax_frame, *ax_tracks], "f": [ax_f], "g": [ax_g]}


WELL_PLACES = (("remote_well", "remote well"), ("own_well", "own well"))
"""Panel c's two places and their names under the axis."""


def draw_well_shares(
    ax: Axes, shares: pd.DataFrame, intervals: pd.DataFrame | None = None
) -> None:
    """Panel c: each animal's share of no-SWR and of SWR content time at a
    remote well and at its own well, the two kinds joined by a line per animal,
    and the animals' mean as a bar (``shares``: ``events_figure_inputs.read_supp_figure03_inputs``'
    ``places``, indexed by ``is_swr`` and ``animal``); with ``intervals``
    (``content_along_arms.place_share_intervals``), the mean's 95 % interval
    as a line beside the dots."""
    for k, (column, _) in enumerate(WELL_PLACES):
        # one row per animal; columns no-SWR, SWR (the order of EVENT_KINDS)
        by_kind = 100 * shares[column].unstack("is_swr").to_numpy()
        x = 2.6 * k + np.arange(2)
        ax.plot(x, by_kind.T, color=ANIMAL_LINE_COLOR, lw=0.5, zorder=1)
        for i, (_, color) in enumerate(EVENT_KINDS.values()):
            ax.scatter(
                np.full(len(by_kind), x[i]), by_kind[:, i], s=9, color=color,
                edgecolors="black", linewidths=0.5, zorder=2,
            )  # fmt: skip
            if intervals is not None:
                row = intervals.loc[(("non_swr", "swr")[i], column)]
                side = x[i] + (-0.42 if i == 0 else 0.42)
                ax.plot(
                    [side, side], [100 * row["ci_low"], 100 * row["ci_high"]],
                    color=color, lw=0.8, zorder=3, gid="interval",
                )  # fmt: skip
            mean = by_kind[:, i].mean()
            ax.plot(
                [x[i] - 0.3, x[i] + 0.3], [mean, mean], color=color, lw=1.5, zorder=3
            )
    ax.set_xticks([0.5, 3.1], [name for _, name in WELL_PLACES])
    ax.set_xlim(-0.7, 4.3)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Content time (%)")
    ax.set_title("At a well", fontsize=SMALL_SIZE)


def draw_remote_well_by_extent(ax: Axes, by_extent: pd.DataFrame) -> None:
    """Panel h: the mean share of an event's content time at a remote well in
    each spatial-extent class, a thin line per animal and their mean in bold in
    the kind's color (``by_extent``: ``events_figure_inputs.read_supp_figure03_inputs``' ``by_extent``)."""
    n_classes = len(EXTENT_BIN_EDGES_CM) - 1
    for is_swr, (_, color) in EVENT_KINDS.items():
        by_animal = (
            100 * by_extent.loc[is_swr, "remote_well"].unstack("animal")
        ).reindex(range(n_classes))
        ax.plot(by_animal.index, by_animal.to_numpy(), color=color, lw=0.5, alpha=0.5)
        ax.plot(by_animal.index, by_animal.mean(axis=1), color=color, lw=1.2)
    edges = EXTENT_BIN_EDGES_CM
    labels = [f"<{edges[1]:g}"]
    labels += [
        f"{low:g}–{high:g}" for low, high in zip(edges[1:-2], edges[2:-1], strict=True)
    ]
    labels += [f"≥{edges[-2]:g}"]
    ax.set_xticks(range(n_classes), labels)
    ax.set_xlim(-0.3, n_classes - 0.7)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Event's spatial extent (cm)")
    ax.set_ylabel("Of the event, at a\nremote well (%)")
    ax.set_title("Remote well, by extent", fontsize=SMALL_SIZE)


def draw_kind_class_bars(
    ax: Axes,
    shares: pd.DataFrame,
    labels: Sequence[str],
    title: str,
    ylabel: str,
    groups: Sequence[str] = (),
) -> None:
    """A share per class and kind: bars the animals' mean, dots the animals
    (``shares``: one column per class, in the order drawn, indexed by
    ``is_swr`` and ``animal``). ``groups`` names the first and the second half
    of the classes under their labels, with a line between the halves."""
    classes = list(shares.columns)
    for g, (is_swr, (_, color)) in enumerate(EVENT_KINDS.items()):
        mine = 100 * shares.loc[is_swr]
        for x, name in enumerate(classes):
            position = x + (g - 0.5) * 0.36
            ax.bar(position, mine[name].mean(), width=0.34, color=color)
            ax.scatter(
                position + np.linspace(-0.08, 0.08, len(mine)), mine[name], s=3,
                color="k", lw=0, zorder=3,
            )  # fmt: skip
    half = len(classes) / 2
    for k, name in enumerate(groups):
        ax.text(
            (k + 0.5) * half - 0.5, -0.2, name, transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=SMALL_SIZE, color="0.35",
        )  # fmt: skip
    if groups:
        ax.axvline(half - 0.5, color="0.8", lw=0.5, zorder=0)
    ax.set_xticks(range(len(classes)), labels)
    ax.set_xlim(-0.55, len(classes) - 0.45)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=SMALL_SIZE)
