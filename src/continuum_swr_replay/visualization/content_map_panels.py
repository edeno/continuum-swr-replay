"""The drawing of the content maps (``analysis.replay_models.content.map_values``):
the common frame's track colored by a page's values, the kinds in rows and the
page's steps in columns, each map the same size.

Working views for the lab, not paper figures: they keep their own style
(:data:`MAP_STYLE`), applied with ``matplotlib.rc_context`` by the caller.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colorbar import Colorbar
from matplotlib.colors import Colormap, LinearSegmentedColormap
from matplotlib.figure import Figure

from continuum_swr_replay.analysis.replay_models.content.map_frame import (
    FRAME_NODES,
    OTHER_LEAF_ROLES,
    ROLE_ENDS,
    ROLES,
)
from continuum_swr_replay.analysis.replay_models.content.map_values import (
    KINDS,
    Cell,
    MapPage,
    Page,
    RecencyPage,
    animals_with_events,
)
from continuum_swr_replay.visualization.palettes import COLORS

__all__ = [
    "MAP_STYLE",
    "draw_animal_page",
    "draw_page",
    "draw_track",
    "label_frame",
    "mark_animal",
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
    joins = {
        "center": (np.zeros(2), [values[0, 0], values[3, 0], values[6, 0]]),
        "current": (
            FRAME_NODES["junction_current"],
            [values[0, -1], values[1, 0], values[2, 0]],
        ),
        "left": (
            FRAME_NODES["junction_left"],
            [values[3, -1], values[4, 0], values[5, 0]],
        ),
        "third": (
            FRAME_NODES["junction_third"],
            [values[6, -1], values[7, 0], values[8, 0]],
        ),
    }
    xy = np.array([p for p, _ in joins.values()])
    c = np.clip(
        [np.nanmean(v) if np.isfinite(v).any() else np.nan for _, v in joins.values()],
        vmin,
        vmax,
    )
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
    kw: dict[str, Any] = {"fontsize": size, "color": "0.25"}
    x, y = FRAME_NODES["well_current"] + (current_dx, 2)
    ax.text(
        x,
        y,
        lower_left,
        ha="right",
        va="center",
        linespacing=1.0,
        **kw,
    )
    x, y = FRAME_NODES["well_sibling"] + (7, 2)
    ax.text(
        x,
        y,
        lower_right,
        ha="left",
        va="center",
        linespacing=1.0,
        **kw,
    )
    x, y = FRAME_NODES["junction_left"] + (-14, 12)
    ax.text(
        x,
        y,
        upper_left,
        ha="right",
        va="bottom",
        linespacing=1.0,
        **kw,
    )
    x, y = FRAME_NODES["junction_third"] + (14, 12)
    ax.text(
        x,
        y,
        upper_right,
        ha="left",
        va="bottom",
        linespacing=1.0,
        **kw,
    )


def mark_animal(ax: Axes, xy: np.ndarray, size: float = 1.4, lw: float = 0.5) -> None:
    """The animal over the events of ``xy``, shape (n, 2): its median position
    and the middle 95% of its positions in x and in y, as an outline."""
    lo, hi = np.percentile(xy, [2.5, 97.5], axis=0)
    ax.plot(*np.median(xy, axis=0), marker="o", ms=size, color="magenta", zorder=4)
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
        counts = {
            swr: _count_text(
                cells[swr].counts if mean else cells[swr].counts[a : a + 1],
                len(animals),
            )
            for swr in KINDS
        }
        if not mean:
            counts = {
                swr: text.replace("\n1 animals", "") for swr, text in counts.items()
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
