"""The drawing of the content maps (``analysis.replay_models.content.map_values``):
the common frame's track colored by a page's values, the kinds in rows and the
page's steps in columns, each map the same size; and the diagram of the frame
itself (:func:`draw_frame_diagram`), which leads the pages.

Working views for the lab: they keep their own style (:data:`MAP_STYLE`),
applied with ``matplotlib.rc_context`` by the caller. Figure 5's blocks of
small maps, one in each of its panels (:func:`draw_map_block`,
:func:`draw_small_map`, with the frame's key, :func:`draw_frame_key`), and
S5s's strip of the recency page (:func:`draw_map_strip`), are drawn in the
paper's style.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple

import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection, PatchCollection, PolyCollection
from matplotlib.colorbar import Colorbar
from matplotlib.colors import Colormap, LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure

from continuum_swr_replay.analysis.event_properties.content_along_arms import (
    CENTER_NODE,
)
from continuum_swr_replay.analysis.replay_models.content.map_frame import (
    FRAME_NODES,
    OTHER_LEAF_ROLES,
    PATCH_OF_ARM,
    ROLE_ENDS,
    ROLES,
    WELL_CM,
    WellRoles,
    arms_by_role,
    track_roles,
)
from continuum_swr_replay.analysis.replay_models.content.map_values import (
    KINDS,
    Cell,
    MapPage,
    Page,
    RecencyPage,
    animal_mark,
    animals_with_events,
    strict_roles,
)
from continuum_swr_replay.data_loaders.constants import LEAF_ARMS
from continuum_swr_replay.visualization.palettes import COLORS

if TYPE_CHECKING:
    import networkx as nx

__all__ = [
    "MAP_STYLE",
    "RECENCY_BLOCK",
    "STRIP_BLOCKS",
    "StripBlock",
    "draw_animal_page",
    "draw_frame_diagram",
    "draw_map_strip",
    "draw_page",
    "draw_small_map",
    "frame_examples",
    "draw_track",
    "label_frame",
    "mark_animal",
    "small_map_half_extent",
    "strip_size_cm",
]

#: The maps' style.
MAP_STYLE: dict = {
    "font.family": "Arial",
    "font.size": 6,
    "axes.titlesize": 7,
    "axes.labelsize": 7,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
}

#: The color scales' half-ranges (log2): against even, the kinds against each
#: other, a contrast's change, against the same arm in another patch.
LIM, DLIM, CLIM, PLIM = 3.0, 2.0, 1.5, 2.0
ROW_NAMES = ("No SWR", "SWR", "SWR over No SWR")
#: A map's width on the page (cm), and the half-extent of the frame it shows.
PANEL_CM, X_CM, Y_CM = 3.46, 128, 110
LEFT_CM, TOP_CM, BOTTOM_CM, MIN_WIDTH_CM = 0.7, 1.8, 1.9, 9.5
WIDTH_PT = 3.5
LEVEL = plt.get_cmap("RdBu_r").with_extremes(bad="0.9")
KIND = LinearSegmentedColormap.from_list(
    "kinds", [COLORS["No SWR"], "#f4f4f4", COLORS["SWR"]]
).with_extremes(bad="0.9")
CHANGE = plt.get_cmap("PuOr_r").with_extremes(bad="0.9")
LEVEL_LABEL = "content time per cm, relative to\ncontent spread evenly over the track"
PLACE_LABEL = (
    "content on the arm, relative to the same arm\nwhen its patch is not the animal's"
)
KIND_BAR = "SWR over No SWR"
_WELL_OF_LEAF = {leaf: leaf.replace("leaf", "well") for leaf in OTHER_LEAF_ROLES}


def draw_track(
    ax: Axes,
    values: np.ndarray,
    cmap: Colormap,
    vmin: float,
    vmax: float,
    width_pt: float = 5.0,
) -> LineCollection:
    """Color each segment of the frame's track by ``values``, shape (9,
    n_segments); a segment without a value takes the colormap's color for
    missing values. Returns the track's collection."""
    n_segments = values.shape[1]
    lines: list[np.ndarray] = []
    colors: list[float] = []
    for r, role in enumerate(ROLES):
        a, b = ROLE_ENDS[role]
        f = np.arange(n_segments + 1) / n_segments
        pts = a + f[:, None] * (b - a)
        lines += [pts[i : i + 2] for i in range(n_segments)]
        colors += list(values[r])
    clipped = np.clip(np.asarray(colors, float), vmin, vmax)
    coll = LineCollection(
        lines,
        array=clipped,
        cmap=cmap,
        clim=(vmin, vmax),
        linewidths=width_pt,
        capstyle="butt",
    )
    ax.add_collection(coll)
    # the junctions, where the butt ends leave a notch: the mean of the ends that meet there
    xy, ends = _junction_values(values)
    c = np.clip(ends, vmin, vmax)
    ax.scatter(
        xy[:, 0],
        xy[:, 1],
        c=c,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        s=(width_pt * 0.95) ** 2,
        linewidths=0,
        zorder=2.5,
        plotnonfinite=True,
    )
    ax.set_aspect("equal")
    ax.set_xlim(-112, 112)
    ax.set_ylim(-100, 100)
    ax.axis("off")
    return coll


def label_frame(
    ax: Axes,
    size: float = 6,
    current_dx: float = -9,
    upper_left: str = "patch\njust left",
    upper_right: str = "third\npatch",
    lower_left: str = "current\nwell",
    lower_right: str = "other well\nof the patch",
) -> None:
    """Name the parts of the frame, outside the track."""
    for node, offset, text, ha, va in (
        ("well_current", (current_dx, 2), lower_left, "right", "center"),
        ("well_sibling", (7, 2), lower_right, "left", "center"),
        ("junction_left", (-14, 12), upper_left, "right", "bottom"),
        ("junction_third", (14, 12), upper_right, "left", "bottom"),
    ):
        x, y = FRAME_NODES[node] + offset
        ax.text(x, y, text, ha=ha, va=va, linespacing=1.0, fontsize=size, color="0.25")


def mark_animal(ax: Axes, xy: np.ndarray, size: float = 1.4, lw: float = 0.5) -> None:
    """The animal over the events of ``xy``, shape (n, 2): its median position
    and the middle 95% of its positions in x and in y, as an outline."""
    median, lo, hi = animal_mark(xy)
    ax.plot(*median, marker="o", ms=size, color="magenta", zorder=4)
    ax.add_patch(
        plt.Rectangle(lo, *(hi - lo), fill=False, ec="magenta", lw=lw, zorder=4)
    )


def _colorbar(
    fig: Figure,
    rect: Sequence[float],
    mappable: ScalarMappable,
    lim: float,
    label: str,
) -> Colorbar:
    """A horizontal bar for a log2 scale of ``-lim`` to ``lim``, its ticks read as ratios."""
    ticks = np.arange(-np.floor(lim), np.floor(lim) + 1)
    # values beyond the ends are drawn at the end colors: the arrows say so
    cb = fig.colorbar(
        mappable,
        cax=fig.add_axes((rect[0], rect[1], rect[2], rect[3])),
        orientation="horizontal",
        ticks=ticks,
        extend="both",
    )
    cb.ax.set_xticklabels(
        [f"1/{2 ** -int(t)}" if t < 0 else f"{2 ** int(t)}" for t in ticks]
    )
    cb.set_label(label)
    return cb


def _layout(n_columns: int, heading: str, corner: str) -> tuple[Figure, np.ndarray]:
    """Three rows of maps of one size, the kinds' names at the left."""
    panel_h = PANEL_CM * Y_CM / X_CM
    width = max(LEFT_CM + n_columns * PANEL_CM + 0.1, MIN_WIDTH_CM)
    height = TOP_CM + 3 * panel_h + BOTTOM_CM
    x0 = LEFT_CM + (width - LEFT_CM - 0.1 - n_columns * PANEL_CM) / 2
    fig = plt.figure(figsize=(width / 2.54, height / 2.54))
    axes = np.empty((3, n_columns), object)
    for r in range(3):
        for c in range(n_columns):
            box = (
                (x0 + c * PANEL_CM) / width,
                (BOTTOM_CM + (2 - r) * panel_h) / height,
                PANEL_CM / width,
                panel_h / height,
            )
            axes[r, c] = fig.add_axes(box)
        y = (BOTTOM_CM + (2.5 - r) * panel_h) / height
        fig.text(
            (x0 - 0.1) / width,
            y,
            ROW_NAMES[r],
            rotation=90,
            ha="right",
            va="center",
            fontsize=7,
        )
    fig.text(
        0.15 / width,
        1 - 0.15 / height,
        heading,
        ha="left",
        va="top",
        fontsize=7,
        fontweight="bold",
    )
    fig.text(
        1 - 0.15 / width,
        1 - 0.15 / height,
        corner,
        ha="right",
        va="top",
        fontsize=5.5,
        color="0.3",
    )
    return fig, axes


def _draw(ax: Axes, values: np.ndarray, cmap: Colormap, lim: float) -> LineCollection:
    mappable = draw_track(ax, values, cmap, -lim, lim, width_pt=WIDTH_PT)
    ax.set_xlim(-X_CM, X_CM)
    ax.set_ylim(-Y_CM, Y_CM)
    return mappable


def _write(
    ax: Axes, xy: Sequence[float] | np.ndarray, text: str, size: float = 4.5
) -> None:
    ax.text(
        xy[0], xy[1], text, ha="center", va="center", fontsize=size, linespacing=1.0
    )


def _count_text(counts: np.ndarray, n_animals: int, unit: str = "\nevents") -> str:
    """The number of events of each animal's ``counts``, shape (n_animals,),
    and of the animals with one (``map_values.animals_with_events``) when not
    all of the ``n_animals`` have one: the flag of a mean over fewer animals."""
    with_events = animals_with_events(counts)
    return f"{counts.sum():,}{unit}" + (
        "" if with_events in (0, n_animals) else f"\n{with_events} animals"
    )


def _kind_column(
    column: np.ndarray,
    logs: dict[bool, np.ndarray],
    marks: dict[bool, np.ndarray] | None,
    counts: dict[bool, str] | None,
    cmap: Colormap,
    lim: float,
) -> tuple[LineCollection, LineCollection]:
    """One step: each kind's map (log2 values) with the animal, and SWR over No SWR."""
    for swr in KINDS:
        level = _draw(column[int(swr)], logs[swr], cmap, lim)
        if marks is not None and len(marks[swr]):
            mark_animal(column[int(swr)], marks[swr])
        if counts is not None:
            _write(column[int(swr)], (0, 86), counts[swr], size=5)
    with np.errstate(invalid="ignore"):  # no content of either kind: no ratio
        ratio = logs[True] - logs[False]
    kinds = _draw(column[2], ratio, KIND, DLIM)
    return level, kinds


def _scale(page: MapPage, c: int) -> tuple[Colormap, float, str | None]:
    """A column's colormap, half-range and bar label."""
    return {
        "level": (LEVEL, LIM, LEVEL_LABEL),
        "place": (CHANGE, PLIM, PLACE_LABEL),
        "change": (CHANGE, CLIM, page.ratio_label),
    }[page.styles[c]]


Bar = tuple[ScalarMappable, float, str | None]


def _finish(
    fig: Figure,
    axes: np.ndarray,
    titles: Sequence[str],
    bars: Sequence[Bar],
    upper: Sequence[str],
) -> None:
    for ax, title in zip(axes[0], titles, strict=False):
        ax.set_title(title, fontsize=6.5, pad=3)
    names = dict(
        zip(
            ("upper_left", "upper_right", "lower_left", "lower_right"),
            upper,
            strict=False,
        )
    )
    label_frame(axes[2, 0], size=5, current_dx=-12 if len(upper) == 2 else -19, **names)
    w, height = 0.86 / len(bars), fig.get_figheight() * 2.54
    for i, (mappable, lim, label) in enumerate(bars):
        rect = [0.07 + i * w + 0.08 * w, 1.15 / height, 0.84 * w, 0.2 / height]
        bar = _colorbar(fig, rect, mappable, lim, label or "")
        bar.ax.tick_params(labelsize=5.5, length=2)
        bar.ax.xaxis.label.set_fontsize(7 if len(bars) < 3 else 6)


def _draw_recency_page(page: RecencyPage, note: str, n_animals: int) -> Figure:
    """Draw the page of the visits since each other well was last visited:
    each leaf arm's count of events at its well, and the current well (the
    arms of one map come from different events, so no animal's spread)."""
    fig, axes = _layout(len(page.titles), page.heading, note)
    bars: list[Bar] = []
    for c, logs in enumerate(page.logs):
        for swr in KINDS:
            ax = axes[int(swr), c]
            for leaf, counts in zip(
                OTHER_LEAF_ROLES, page.leaf_counts[c][swr], strict=True
            ):
                node = FRAME_NODES[_WELL_OF_LEAF[leaf]]
                text = _count_text(counts, n_animals, unit="")
                # above a well at the top, below the others, clear of the arm
                away = 12 + 5 * text.count("\n")
                _write(ax, node + (0, away if node[1] > 50 else -away - 1), text)
        level, kinds = _kind_column(axes[:, c], logs, None, None, LEVEL, LIM)
        for ax in axes[:2, c]:
            ax.plot(
                *FRAME_NODES["well_current"],
                marker="o",
                ms=1.6,
                color="magenta",
                zorder=4,
            )
        bars = [(level, LIM, LEVEL_LABEL), (kinds, DLIM, KIND_BAR)]
    _finish(fig, axes, page.titles, bars, page.upper)
    return fig


def draw_page(page: Page, note: str, n_animals: int) -> Figure:
    """Draw one page: the kinds in rows, the page's steps in columns.

    Parameters
    ----------
    page : MapPage or RecencyPage
    note : str
        The corner note (``map_values.frame_note``), unless the page has its
        own.
    n_animals : int
        Every animal: a count of events names its animals when fewer have one.

    Raises
    ------
    ValueError
        If the page's layout is not one of ``MapPage.layout``'s.
    """
    if isinstance(page, RecencyPage):
        return _draw_recency_page(page, note, n_animals)
    fig, axes = _layout(len(page.titles), page.heading, page.corner or note)
    bars: list[Bar] = []
    if page.layout in ("steps", "across_switch"):
        for c, cells in enumerate(page.columns):
            cmap, lim, label = _scale(page, c)
            logs = {swr: cells[swr].log for swr in KINDS}
            counts = {swr: _count_text(cells[swr].counts, n_animals) for swr in KINDS}
            level, kinds = _kind_column(
                axes[:, c], logs, page.marks[c], counts, cmap, lim
            )
            if page.dots is not None:
                for swr in KINDS:
                    for slot, share in zip(*page.dots[c][swr], strict=True):
                        axes[int(swr), c].scatter(
                            *FRAME_NODES[ROLES[slot].replace("leaf", "well")],
                            s=9 * share,
                            color="magenta",
                            linewidths=0,
                            zorder=4,
                        )
        bars = [(level, lim, label), (kinds, DLIM, KIND_BAR)]
        if page.layout == "across_switch":
            after = page.upper_after
            if after is not None and after != page.upper:
                # the upper left patch changes its name at the move
                label_frame(
                    axes[2, 4],
                    size=5,
                    current_dx=-12,
                    upper_left=after[0],
                    upper_right=after[1],
                )
            x = (
                axes[0, 3].get_position().x1 + axes[0, 4].get_position().x0
            ) / 2  # the switch, between the two halves
            fig.add_artist(
                plt.Line2D(
                    [x, x],
                    [axes[2, 0].get_position().y0, axes[0, 0].get_position().y1 + 0.05],
                    color="0.5",
                    lw=0.5,
                    ls=(0, (3, 2)),
                )
            )
    elif page.layout == "contrast":
        for c in range(2):
            cells = page.columns[c]
            logs = {swr: cells[swr].log for swr in KINDS}
            counts = {swr: _count_text(cells[swr].counts, n_animals) for swr in KINDS}
            level, kinds = _kind_column(
                axes[:, c], logs, page.marks[c], counts, LEVEL, LIM
            )
        change = {swr: page.columns[2][swr].log for swr in KINDS}
        step, _ = _kind_column(axes[:, 2], change, None, None, CHANGE, CLIM)
        _write(axes[2, 2], (0, 84), "SWR change\nover No SWR\nchange")
        bars = [
            (level, LIM, LEVEL_LABEL),
            (step, CLIM, page.ratio_label),
            (kinds, DLIM, KIND_BAR),
        ]
    else:
        raise ValueError(f"unknown page layout {page.layout!r}")
    _finish(fig, axes, page.titles, bars, page.upper)
    return fig


def animal_page_title(page: MapPage, c: int) -> str:
    """The title of column ``c`` on its page animal by animal."""
    title = page.titles[c] + (
        " (events: the smaller set)" if page.styles[c] == "change" else ""
    )
    return title.replace("\n", " ")


def draw_animal_page(
    page: MapPage, c: int, animals: Sequence[str], note: str
) -> Figure:
    """Draw column ``c`` of a page animal by animal: the kinds in rows, the
    animals and their mean in columns."""
    title = animal_page_title(page, c)
    heading = f"{page.animal_heading}\n{title[0].upper()}{title[1:]}, animal by animal"
    cmap, lim, label = _scale(page, c)
    cells: dict[bool, Cell] = page.columns[c]
    fig, axes = _layout(len(animals) + 1, heading, page.corner or note)
    for a in range(len(animals) + 1):
        mean = a == len(animals)
        logs = {
            swr: cells[swr].log if mean else cells[swr].by_animal[a] for swr in KINDS
        }
        # one animal's count names no animals
        counts = {
            swr: _count_text(cells[swr].counts, len(animals))
            if mean
            else _count_text(cells[swr].counts[a : a + 1], 1)
            for swr in KINDS
        }
        level, kinds = _kind_column(axes[:, a], logs, None, counts, cmap, lim)
    _finish(
        fig,
        axes,
        [*animals, "mean of\nanimals"],
        [(level, lim, label), (kinds, DLIM, KIND_BAR)],
        page.animal_uppers[c],
    )
    return fig


#: The frame diagram: each physical patch's color, and the color of a pair of
#: neighboring wells that a frame draws apart.
PATCH_COLORS: dict[int, str] = {1: "#0072B2", 2: "#E69F00", 3: "#009E73"}
APART_COLOR = "#D55E00"
DIAGRAM_CM = (17.3, 17.5)
_NEIGHBOR = {"color": "0.45", "lw": 0.8, "ls": (0, (2, 2))}
_NOT_AN_IMAGE = "not an image of the track:\nthe two other patches are exchanged"


def frame_examples(roles: Mapping[int, WellRoles]) -> list[tuple[int, int]]:
    """The diagram's three events, each (current well, patch just left): at
    the first well, having left the patch next to it; at the same well, having
    left the patch next to the other well of its patch; and at that other
    well, having left the patch next to it (``roles``:
    ``map_frame.track_roles``' second output)."""
    well = LEAF_ARMS[0]
    sibling = roles[well].sibling
    return [
        (well, int(PATCH_OF_ARM[roles[well].beside_well[0]])),
        (well, int(PATCH_OF_ARM[roles[well].beside_sibling[0]])),
        (sibling, int(PATCH_OF_ARM[roles[sibling].beside_well[0]])),
    ]


def _name_arms(
    ax: Axes, center: np.ndarray, arms: Mapping[int, tuple[np.ndarray, np.ndarray]]
) -> None:
    """Draw each arm (its id to its first and second node's place) in its
    patch's color, a leaf arm's id past its well and a trunk arm's beside it."""
    for arm, (first, second) in arms.items():
        color = PATCH_COLORS[int(PATCH_OF_ARM[arm])]
        ax.plot(*np.array([first, second]).T, color=color, lw=5, solid_capstyle="butt")
        if arm in LEAF_ARMS:
            out = (second - center) / np.hypot(*(second - center))
            at, size, weight = second + 17 * out, 9.0, "bold"
        else:
            along = (second - first) / np.hypot(*(second - first))
            at = (first + second) / 2 + 16 * np.array([-along[1], along[0]])
            size, weight = 7.5, "normal"
        ax.text(
            *at,
            str(arm),
            ha="center",
            va="center",
            fontsize=size,
            fontweight=weight,
            color=color,
        )
    ax.set_aspect("equal")
    ax.axis("off")


def _draw_real_track(
    ax: Axes,
    positions: Mapping[int, np.ndarray],
    arms: Mapping[int, tuple[int, int]],
    neighbors: Sequence[tuple[int, int]],
    well: int,
    left_patch: int,
) -> None:
    """The track as its graph has it, the animal at ``well`` and the patch
    just left named."""
    center = positions[CENTER_NODE]
    _name_arms(
        ax, center, {a: (positions[i], positions[j]) for a, (i, j) in arms.items()}
    )
    for a, b in neighbors:
        ax.plot(*np.array([positions[a], positions[b]]).T, **_NEIGHBOR)
    ax.plot(*positions[well], "o", color="magenta", ms=5, zorder=5)
    junction = next(
        j
        for a, (_, j) in arms.items()
        if a not in LEAF_ARMS and PATCH_OF_ARM[a] == left_patch
    )
    out = (positions[junction] - center) / np.hypot(*(positions[junction] - center))
    ax.text(
        *(positions[junction] + 62 * out),
        "patch\njust left",
        ha="center",
        va="center",
        fontsize=7,
        color=PATCH_COLORS[left_patch],
        linespacing=1.0,
    )
    ax.set_xlim(center[0] - 150, center[0] + 150)
    ax.set_ylim(center[1] - 150, center[1] + 150)


def _draw_placed_track(
    ax: Axes,
    arm_of_role: np.ndarray,
    positions: Mapping[int, np.ndarray],
    neighbors: Sequence[tuple[int, int]],
    upper: tuple[str, str],
    name_roles: bool,
) -> str:
    """The frame's track with the arm of each role (``arm_of_role``, shape
    (9,)); returns what the drawing is of the real track: a rotation of it, a
    rotation and a mirror image, or neither."""
    _name_arms(
        ax,
        np.zeros(2),
        {
            int(arm): ROLE_ENDS[role]
            for arm, role in zip(arm_of_role, ROLES, strict=True)
        },
    )
    placed = {
        int(arm): ROLE_ENDS[role][1]
        for arm, role in zip(arm_of_role, ROLES, strict=True)
        if arm in LEAF_ARMS
    }
    image = True
    for a, b in neighbors:
        # the drawn wells are WELL_CM from the center and 60 degrees apart:
        # neighbors on the drawn ring are WELL_CM apart
        together = bool(np.hypot(*(placed[a] - placed[b])) < 1.01 * WELL_CM)
        image &= together
        style = (
            _NEIGHBOR if together else {**_NEIGHBOR, "color": APART_COLOR, "lw": 1.1}
        )
        ax.plot(*np.array([placed[a], placed[b]]).T, zorder=3, **style)
    ax.plot(*FRAME_NODES["well_current"], "o", color="magenta", ms=5, zorder=5)
    if name_roles:
        for node, text in (
            ("well_current", "current\nwell"),
            ("well_sibling", "other well\nof the patch"),
            ("well_left_near", "near"),
            ("well_left_far", "far"),
            ("well_third_near", "near"),
            ("well_third_far", "far"),
        ):
            p = FRAME_NODES[node]
            if text == "near":  # below the well's id, clear of it
                at = p * (1 + 17 / np.hypot(*p)) + (0, -20)
            else:
                at = p * (1 + (44 if "\n" in text else 38) / np.hypot(*p))
            ax.text(
                *at,
                text,
                ha="center",
                va="center",
                fontsize=6,
                color="0.3",
                linespacing=1.0,
            )
    for x, text in zip((-135, 135), upper, strict=True):
        ax.text(
            x,
            132,
            text,
            ha="center",
            va="center",
            fontsize=6.5,
            color="0.2",
            linespacing=1.0,
        )
    ax.set_xlim(-180, 180)
    ax.set_ylim(-160, 160)
    if not image:
        return _NOT_AN_IMAGE
    real = np.array([positions[w] - positions[CENTER_NODE] for w in LEAF_ARMS])
    drawn = np.array([placed[w] for w in LEAF_ARMS])
    fit, *_ = np.linalg.lstsq(real, drawn, rcond=None)
    return (
        "the track, rotated"
        if np.linalg.det(fit) > 0
        else "the track, rotated and mirrored"
    )


def draw_frame_diagram(graph: nx.Graph, track_name: str) -> Figure:
    """Draw how the two frames place the arms: three events
    (:func:`frame_examples`) in rows, each on the track itself, in the frame
    by history and in the strict frame, the arms in their physical patch's
    color and named by their ids.

    The wells of different patches that are neighbors around the track are
    joined by a dashed line, in :data:`APART_COLOR` where a frame draws them
    apart; under each frame, whether its drawing is the track rotated, the
    track rotated and mirrored, or no image of it.

    Parameters
    ----------
    graph : networkx.Graph
        A track graph (``map_frame.track_roles``).
    track_name : str
        The name of the track drawn, for the first column's heading.

    Returns
    -------
    Figure
    """
    positions, roles = track_roles(graph)
    arms = {
        int(arm): (a, b) if b in LEAF_ARMS or a == CENTER_NODE else (b, a)
        for a, b, arm in graph.edges(data="edge_id")
    }
    # each well's neighbor around the track in another patch
    neighbors = sorted({tuple(sorted((w, roles[w].beside_well[1]))) for w in LEAF_ARMS})
    fig, axes = plt.subplots(3, 3, figsize=(DIAGRAM_CM[0] / 2.54, DIAGRAM_CM[1] / 2.54))
    fig.subplots_adjust(
        left=0.02, right=0.98, top=0.86, bottom=0.07, wspace=0.05, hspace=0.32
    )
    headings = (
        f"The track\n({track_name})",
        "Frame by history\n(the pages' default)",
        "Strict frame",
    )
    for ax, heading in zip(axes[0], headings, strict=True):
        ax.set_title(heading, fontsize=8.5, fontweight="bold", pad=24)
    for row, (well, left_patch) in enumerate(frame_examples(roles)):
        by_history, beside = arms_by_role(
            np.array([well]), np.array([left_patch]), roles
        )
        strict = by_history[0, strict_roles(np.array([True]), beside)[0]]
        _draw_real_track(axes[row, 0], positions, arms, neighbors, well, left_patch)
        axes[row, 0].text(
            0.5,
            1.02,
            f"Animal at well {well}, just left patch {left_patch}\n(the patch next "
            f"to its {'current well' if beside[0] else 'other well'})",
            transform=axes[row, 0].transAxes,
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
        frames = (
            (by_history[0], ("patch\njust left", "third\npatch")),
            (strict, ("next to\ncurrent well", "next to\nother well")),
        )
        for ax, (arm_of_role, upper) in zip(axes[row, 1:], frames, strict=True):
            note = _draw_placed_track(
                ax, arm_of_role, positions, neighbors, upper, name_roles=row == 0
            )
            ax.text(
                0.5,
                -0.02,
                note,
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=7,
                color=APART_COLOR if note == _NOT_AN_IMAGE else "0.2",
                linespacing=1.1,
            )
    fig.text(
        0.5,
        0.985,
        "The content maps' common frame: each arm is placed by its role for the event",
        ha="center",
        va="top",
        fontsize=10,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.012,
        "Colors: the physical patches (1 blue, 2 orange, 3 green). Bold numbers: wells "
        "(a leaf arm has its well's id); small numbers: trunk arms.\nMagenta: the animal. "
        "Dashed: wells of different patches that are neighbors around the track (gray: "
        "still neighbors in the drawing; red: drawn apart).",
        ha="center",
        va="bottom",
        fontsize=6.5,
        color="0.2",
        linespacing=1.2,
    )
    return fig


def _junction_values(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The frame's four junctions (the center and the three patch junctions),
    shape (4, 2), and each one's value, shape (4,): the mean of the ends of
    ``values``, shape (9, n_segments), that meet there (NaN where none is
    finite)."""
    joins = (
        (np.zeros(2), [values[0, 0], values[3, 0], values[6, 0]]),
        (FRAME_NODES["junction_current"], [values[0, -1], values[1, 0], values[2, 0]]),
        (FRAME_NODES["junction_left"], [values[3, -1], values[4, 0], values[5, 0]]),
        (FRAME_NODES["junction_third"], [values[6, -1], values[7, 0], values[8, 0]]),
    )
    xy = np.array([p for p, _ in joins])
    ends = np.array(
        [np.nanmean(v) if np.isfinite(v).any() else np.nan for _, v in joins]
    )
    return xy, ends


#: The paper figure's small maps: a map's width (cm), the drawn track's width
#: (frame cm, drawn to scale as an area, not a line), the gray outline around
#: it (pt, each side, so that a pale arm stays visible on white) and its gray,
#: and the animal's dot (pt across) with its white edge (pt).
SMALL_MAP_CM = 1.33
TRACK_CM = 11.0
OUTLINE_PT, OUTLINE_GRAY = 0.3, "0.45"
ANIMAL_DOT_PT, ANIMAL_EDGE_PT = 3.0, 0.3


def small_map_half_extent() -> np.ndarray:
    """The half-width and half-height (frame cm) of a small map, shape (2,):
    the drawn track to its edges, so that the map is cropped to the track."""
    ends = np.array([end for pair in ROLE_ENDS.values() for end in pair])
    half: np.ndarray = np.abs(ends).max(axis=0) + TRACK_CM / 2
    return half


def _arm_quads(n_segments: int, half_width: float, extend: float) -> np.ndarray:
    """Each role's arm cut into ``n_segments`` quadrilaterals ``2 *
    half_width`` wide (frame cm), the arm's two ends pushed out by
    ``extend``: shape (9 * n_segments, 4, 2), the roles in :data:`ROLES`
    order, each from its first node."""
    quads = []
    for role in ROLES:
        a, b = ROLE_ENDS[role]
        along = (b - a) / np.hypot(*(b - a))
        across = np.array([-along[1], along[0]]) * half_width
        start, end = a - extend * along, b + extend * along
        f = np.arange(n_segments + 1) / n_segments
        pts = start + f[:, None] * (end - start)
        quads += [
            [pts[i] + across, pts[i + 1] + across, pts[i + 1] - across, pts[i] - across]
            for i in range(n_segments)
        ]
    return np.array(quads)


def draw_small_map(
    ax: Axes,
    values: np.ndarray,
    animal: np.ndarray | None,
    width_cm: float = SMALL_MAP_CM,
    cmap: Colormap = LEVEL,
    lim: float = LIM,
) -> PolyCollection:
    """One small map of the paper figure: the frame's track drawn to scale as
    an area (:data:`TRACK_CM` wide), cropped to it, each segment colored by
    ``values`` (log2, shape (9, n_segments); clipped to ``-lim`` to ``lim``;
    a segment without a value in the colormap's color for missing values),
    the junctions colored as :func:`draw_track` colors them, a gray outline
    of :data:`OUTLINE_PT` around the track and, at ``animal`` (frame cm,
    shape (2,); None: no mark), the animal's magenta dot
    (:data:`ANIMAL_DOT_PT` across, a white edge). ``width_cm`` is the map's
    width on the page, which sets the outline's width in frame cm. Returns the
    track's collection (its colors, for a color bar)."""
    half = small_map_half_extent()
    outline = OUTLINE_PT / (width_cm / 2.54 * 72) * 2 * half[0]
    n_segments = values.shape[1]
    norm = Normalize(-lim, lim)
    junctions, ends = _junction_values(values)
    ax.add_collection(
        PolyCollection(
            _arm_quads(1, TRACK_CM / 2 + outline, outline),
            facecolors=OUTLINE_GRAY,
            linewidths=0,
            zorder=1,
            clip_on=False,
        )
    )
    ax.add_collection(
        PatchCollection(
            [plt.Circle(xy, TRACK_CM / 2 + outline) for xy in junctions],
            facecolors=OUTLINE_GRAY,
            linewidths=0,
            zorder=1,
            clip_on=False,
        )
    )
    track = PolyCollection(
        _arm_quads(n_segments, TRACK_CM / 2, 0.0),
        array=np.clip(values.ravel(), -lim, lim),
        cmap=cmap,
        norm=norm,
        edgecolors="face",
        linewidths=0.2,  # the face's own color: no seam between segments
        zorder=2,
        clip_on=False,
    )
    ax.add_collection(track)
    ax.add_collection(
        PatchCollection(
            [plt.Circle(xy, TRACK_CM / 2) for xy in junctions],
            array=np.clip(ends, -lim, lim),
            cmap=cmap,
            norm=norm,
            linewidths=0,
            zorder=2.5,
            clip_on=False,
        )
    )
    if animal is not None:
        ax.plot(
            *animal,
            marker="o",
            ms=ANIMAL_DOT_PT,
            color="magenta",
            mec="white",
            mew=ANIMAL_EDGE_PT,
            ls="none",
            zorder=4,
            clip_on=False,
            gid="animal",
        )
    ax.set_xlim(-half[0], half[0])
    ax.set_ylim(-half[1], half[1])
    ax.set_aspect("equal")
    ax.axis("off")
    return track


class StripBlock(NamedTuple):
    """One block of small maps (:func:`draw_map_block`; a strip's,
    :func:`draw_map_strip`): its heading, the stored page it
    draws (``map_values.content_map_pages``' names), its columns as (the
    stored column's title, the title drawn). With ``current_well_dot`` the magenta dot is the frame's
    current well (``map_frame.FRAME_NODES["well_current"]``), for a page that
    stores no animal mark, in place of the animal's median position."""

    heading: str
    page: str
    columns: tuple[tuple[str, str], ...]
    current_well_dot: bool = False


#: The blocks of Figure 5c, 5b and 5a (one strip above the panels, Figure 5a,
#: until 2026-12-19): the time since arrival, the time until leaving, and the
#: visits after a patch switch, each column by its stored title. The page
#: across a switch (``map_values._across_switch_page``) also holds the visits
#: before the move, which the block leaves out (the lead, 2026-12-18): in them
#: the frame's upper left patch is the one moved to next, not the one just
#: left, so every map is in the frame the key names.
STRIP_BLOCKS: tuple[StripBlock, ...] = (
    StripBlock(
        "Since arrival",
        "since_arrival",
        (
            ("under 2 s\nafter arrival", "under 2 s"),
            ("over 5 s\nafter arrival", "over 5 s"),
        ),
    ),
    StripBlock(
        "Until leaving",
        "until_leaving",
        (
            ("over 3 s\nbefore leaving", "over 3 s"),
            ("under 0.5 s\nbefore leaving", "under 0.5 s"),
        ),
    ),
    StripBlock(
        "After a patch switch",
        "across_switch",
        (
            ("first visit\nafter the move", "first visit"),
            ("1 visit\nafter the first", "1 later"),
            ("2 visits\nafter the first", "2 later"),
            ("3 to 5 visits\nafter the first", "3 to 5 later"),
        ),
    ),
)
#: Figure 5d's and S5s's block: the page of the visits since each other well was last
#: visited (``map_values.RecencyPage``), each of its five columns by its stored
#: title. Each leaf arm of another well is its map over the events at which
#: that arm's own well was last visited the column's number of visits ago, so
#: the arms of one map come from different events; the current well's arm and
#: the trunk arms have no such count. The page keeps no animal's mark: the dot
#: is the current well.
RECENCY_BLOCK = StripBlock(
    "Visits since the arm's well was last visited",
    "recent_visits",
    tuple(
        (f"{label} since\nthe arm's well was visited", drawn)
        for label, drawn in (
            ("1 visit", "1"),
            ("2 or 3 visits", "2 or 3"),
            ("4 to 7 visits", "4 to 7"),
            ("8 to 15 visits", "8 to 15"),
            ("16 or more visits", "16 or more"),
        )
    ),
    current_well_dot=True,
)
#: The strip's maps' segments per arm (of the stored 20, or 10 across a switch).
STRIP_SEGMENTS = 5
#: The strip's spacing (cm): between maps, between blocks, between the two
#: rows of maps; the frame's key's width
#: and how far its top stands above the maps' (its parts' names clear of the
#: rows' names).
MAP_GAP_CM, BLOCK_GAP_CM, MAP_ROW_GAP_CM = 0.06, 1.0, 0.06
KEY_CM, KEY_RISE_CM = 1.6, 0.2
#: The strip's texts above the maps (pt from the maps' top to the text's
#: bottom): the columns' titles, the blocks' headings; between them a rule
#: over the block's maps (pt above the maps' top; its width, pt, and gray),
#: so that each block reads as one group.
TITLE_RISE_PT, HEADING_RISE_PT = 1.5, 10.5
RULE_RISE_PT, RULE_PT, RULE_GRAY = 9.0, 0.5, "0.4"
#: The color bar under the key: its height (cm), its gap below the key's
#: drawing (cm), its label.
BAR_HEIGHT_CM, BAR_DROP_CM = 0.12, 0.38
STRIP_BAR_LABEL = "content per cm,\nrelative to even"
_KINDS_NAMED = ("No SWR", "SWR")


def strip_size_cm(blocks: Sequence[StripBlock]) -> tuple[float, float]:
    """The width (cm) of ``blocks``' maps and their gaps in a strip
    (:func:`draw_map_strip`), and the height (cm) of the two rows of maps."""
    n = sum(len(block.columns) for block in blocks)
    n_gaps = sum(len(block.columns) - 1 for block in blocks)
    width = n * SMALL_MAP_CM + n_gaps * MAP_GAP_CM + (len(blocks) - 1) * BLOCK_GAP_CM
    half = small_map_half_extent()
    height = 2 * SMALL_MAP_CM * half[1] / half[0] + MAP_ROW_GAP_CM
    return width, height


def _above(
    ax: Axes,
    x: float,
    rise_pt: float,
    text: str,
    dx_pt: float = 0.0,
    ha: str = "center",
    **style: object,
) -> None:
    """``text`` at figure fraction ``x`` (``dx_pt`` from it, aligned by
    ``ha``), its bottom ``rise_pt`` above ``ax``'s top: a text of the strip,
    held by a map's axes."""
    ax.annotate(
        text,
        xy=(x, 1.0),
        xycoords=("figure fraction", "axes fraction"),
        xytext=(dx_pt, rise_pt),
        textcoords="offset points",
        ha=ha,
        va="bottom",
        linespacing=1.0,
        annotation_clip=False,
        **style,  # type: ignore[arg-type]
    )


def draw_map_block(
    fig: Figure,
    columns: Mapping[tuple[str, str], tuple[np.ndarray, np.ndarray]],
    block: StripBlock,
    left_in: float,
    top_in: float,
    map_cm: float = SMALL_MAP_CM,
    titles: Sequence[str] | None = None,
    kinds_size: float | None = None,
) -> tuple[list[Axes], PolyCollection]:
    """One block of small maps (:func:`draw_small_map`,
    :data:`STRIP_SEGMENTS` segments an arm, ``map_values.coarser_log``): its
    columns side by side :data:`MAP_GAP_CM` apart, each two maps, No SWR over
    SWR (:data:`MAP_ROW_GAP_CM` apart). The animal's dot is its median
    position over the column's events (``map_values.animal_mark``), or the
    current well in a block with ``current_well_dot``.

    Parameters
    ----------
    fig : Figure
    columns : mapping of (str, str) to (np.ndarray, np.ndarray)
        By (page, stored title), the column's maps, shape (2, 9,
        n_segments), log2 against even, and its animal marks, shape (2, 3,
        2) (``map_outputs.StoredMaps.column``).
    block : StripBlock
    left_in, top_in : float
        The first map's left edge from the figure's left, and the maps' top
        below the figure's top (in).
    map_cm : float, optional
        A map's width (cm).
    titles : sequence of str, optional
        Each column's title, written above its No SWR map
        (:data:`TITLE_RISE_PT`); none by default.
    kinds_size : float, optional
        Name the kinds left of the first column, in their colors, at this
        font size (pt); not named by default.

    Returns
    -------
    maps : list of Axes
        Every map's axes (labeled ``<page>|<stored title>|<kind>``), a column
        after the other, No SWR then SWR.
    track : PolyCollection
        A map's colored track, for the color bar.
    """
    from continuum_swr_replay.analysis.replay_models.content.map_values import (
        coarser_log,
    )
    from continuum_swr_replay.visualization.publication_style import SMALL_SIZE

    width_in, height_in = fig.get_size_inches()
    half = small_map_half_extent()
    map_w = map_cm / 2.54
    map_h = map_w * half[1] / half[0]
    maps: list[Axes] = []
    track = None
    for c, (stored, _) in enumerate(block.columns):
        logs, marks = columns[block.page, stored]
        x = left_in + c * (map_w + MAP_GAP_CM / 2.54)
        for k, kind in enumerate(_KINDS_NAMED):
            top = top_in + k * (map_h + MAP_ROW_GAP_CM / 2.54)
            ax = fig.add_axes(
                (
                    x / width_in,
                    1 - (top + map_h) / height_in,
                    map_w / width_in,
                    map_h / height_in,
                ),
                label=f"{block.page}|{stored}|{kind}",
            )
            median = marks[k][0]
            if block.current_well_dot:
                dot = FRAME_NODES["well_current"]
            else:
                dot = median if np.isfinite(median).all() else None
            track = draw_small_map(
                ax, coarser_log(logs[k], STRIP_SEGMENTS), dot, map_cm
            )
            maps.append(ax)
        if titles is not None:
            maps[-2].annotate(
                titles[c],
                xy=(0.5, 1.0),
                xycoords="axes fraction",
                xytext=(0, TITLE_RISE_PT),
                textcoords="offset points",
                ha="center",
                va="bottom",
                linespacing=1.0,
                fontsize=SMALL_SIZE,
                annotation_clip=False,
            )
    if track is None:
        raise ValueError("the block has no map")
    if kinds_size is not None:
        for k, kind in enumerate(_KINDS_NAMED):
            maps[k].annotate(
                kind,
                xy=(0.0, 0.5),
                xycoords="axes fraction",
                xytext=(-2, 0),
                textcoords="offset points",
                rotation=90,
                ha="right",
                va="center",
                fontsize=kinds_size,
                color=COLORS[kind],
                annotation_clip=False,
            )
    return maps, track


def draw_frame_key(
    fig: Figure,
    track: PolyCollection,
    left_in: float,
    top_in: float,
    key_cm: float = KEY_CM,
    lower_right: str = "other\nwell of\nthe patch",
) -> list[Axes]:
    """The maps' key: the frame drawn larger in gray (``key_cm`` wide, its
    left edge ``left_in`` from the figure's left, its top ``top_in`` below
    the figure's top), its parts named (:func:`label_frame`; ``lower_right``
    the name of the patch's other well), and under it
    (:data:`BAR_DROP_CM`) the color bar of ``track`` (a map's colored track),
    from 1/8 to 8 of the even share. Returns the key's axes and the color
    bar's."""
    from continuum_swr_replay.visualization.publication_style import SMALL_SIZE

    width_in, height_in = fig.get_size_inches()
    half = small_map_half_extent()
    key_w = key_cm / 2.54
    key_h = key_w * half[1] / half[0]

    def box(left: float, top: float, w: float, h: float) -> tuple[float, ...]:
        """A box (in from the left and from the top) in figure fractions."""
        return (left / width_in, 1 - (top + h) / height_in, w / width_in, h / height_in)

    key = fig.add_axes(box(left_in, top_in, key_w, key_h), label="key")
    draw_small_map(
        key, np.full((len(ROLES), 1), np.nan), FRAME_NODES["well_current"], key_cm
    )
    label_frame(key, size=SMALL_SIZE, lower_right=lower_right)
    bar_top = top_in + key_h + BAR_DROP_CM / 2.54
    bar = fig.add_axes(
        box(left_in + 0.1 * key_w, bar_top, 0.8 * key_w, BAR_HEIGHT_CM / 2.54),
        label="color bar",
    )
    cb = fig.colorbar(
        track, cax=bar, orientation="horizontal", ticks=[-LIM, 0, LIM], extend="both"
    )
    cb.ax.set_xticklabels([f"1/{2 ** int(LIM)}", "1", f"{2 ** int(LIM)}"])
    cb.set_label(STRIP_BAR_LABEL, fontsize=SMALL_SIZE, labelpad=1)
    cb.ax.tick_params(labelsize=SMALL_SIZE, length=2, width=0.5, pad=1)
    cb.outline.set_linewidth(0.5)
    return [key, bar]


def draw_map_strip(
    fig: Figure,
    columns: Mapping[tuple[str, str], tuple[np.ndarray, np.ndarray]],
    top_in: float,
    right_in: float,
    key_left_in: float,
    blocks: Sequence[StripBlock],
) -> list[Axes]:
    """S5s: ``blocks``' small maps (:func:`draw_map_block`) in two rows, No
    SWR over SWR, named at the left in the kinds' colors; each column's
    title, each block's heading above a rule over its maps; at the left the
    frame drawn larger, its parts named, and the color bar under it
    (:func:`draw_frame_key`).

    Parameters
    ----------
    fig : Figure
    columns : mapping of (str, str) to (np.ndarray, np.ndarray)
        By (page, stored title), the column's maps and its animal marks
        (:func:`draw_map_block`).
    top_in : float
        The maps' top, below the figure's top (in).
    right_in : float
        The last map's right edge, from the figure's left (in).
    key_left_in : float
        The key's left edge, from the figure's left (in).
    blocks : sequence of StripBlock
        The blocks drawn, left to right.

    Returns
    -------
    list of Axes
        The key's, the color bar's and every map's (labeled
        ``<page>|<stored title>|<kind>``), in that order.
    """
    from continuum_swr_replay.visualization.publication_style import LABEL_SIZE

    width_in = fig.get_figwidth()
    map_w = SMALL_MAP_CM / 2.54
    maps: list[Axes] = []
    track = None
    x = right_in - strip_size_cm(blocks)[0] / 2.54
    for b, block in enumerate(blocks):
        drawn, track = draw_map_block(
            fig,
            columns,
            block,
            x,
            top_in,
            titles=[title for _, title in block.columns],
            kinds_size=None if b else LABEL_SIZE,
        )
        maps += drawn
        first = drawn[0]
        last_left = x + (len(block.columns) - 1) * (map_w + MAP_GAP_CM / 2.54)
        _above(
            first,
            (x + last_left + map_w) / 2 / width_in,
            HEADING_RISE_PT,
            block.heading,
            fontsize=LABEL_SIZE,
        )
        fig.add_artist(
            plt.Line2D(
                [x / width_in, (last_left + map_w) / width_in],
                [1.0, 1.0],
                transform=mtransforms.blended_transform_factory(
                    fig.transFigure,
                    first.transAxes
                    + mtransforms.ScaledTranslation(
                        0, RULE_RISE_PT / 72, fig.dpi_scale_trans
                    ),
                ),
                color=RULE_GRAY,
                lw=RULE_PT,
                gid=f"{block.page}|rule",
            )
        )
        x = last_left + map_w + BLOCK_GAP_CM / 2.54
    if track is None:
        raise ValueError("the strip has no map")
    key = draw_frame_key(fig, track, key_left_in, top_in - KEY_RISE_CM / 2.54)
    return [*key, *maps]
