"""Lines and groups named on a panel itself, in place of a legend, for a talk.

The lead's slide standard (2026-12-07): "label lines and groups directly
instead of using a legend". In a presentation render (``panel_export``) each
panel whose groups a legend tells apart by color (the figure's kinds' legend
the panel needs, or a legend of one of its axes) gets each group's name in
the group's color (darkened for text by ``presentation_style
.enforce_contrast``, as every text) beside its drawing (:func:`label_groups`):

- a line: right of the axes, at the height where the group's thickest line
  ends (its last point inside the view);
- an area (a filled band): right of the axes, at the middle of the band's
  right end;
- markers or bars: right of the axes, at the middle of the group's rightmost
  markers or bars.

The groups are read from the legend: each entry's name (a kinds' entry
without its count, which goes to the manifest's description) and its
handle's color and line style; a data artist of the panel is the group's
when its color is the handle's (and, for a line handle, its line style).
A group named on an axis of the panel (a tick label) is not labeled; a group
no artist of the panel draws is not labeled. The labels are pushed apart
down the right edge so that they keep a line's height apart, and the
panel's axes legend is hidden (the shared legend's PNG is still written).
The labels are placed in the panel's rightmost axes that draws the group.
A catalog entry can turn the labels off or place one by hand
(``panel_catalog.PanelEntry.labels``), put a short sample line before each
name, a line group's own (its color, dash and width), else a solid line of the
group's color, where lines cross or a name sits away from its group
(``PanelEntry.marks``), and break a long name onto two
lines (``PanelEntry.breaks``).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from matplotlib import rcParams
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection, PolyCollection
from matplotlib.colors import to_rgba
from matplotlib.font_manager import FontProperties
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.text import Annotation
from matplotlib.transforms import Affine2D, ScaledTranslation

from continuum_swr_replay.visualization.presentation_style import (
    DATA_CONTRAST,
    darkened,
)

__all__ = ["DIRECT_LABEL_GID", "Group", "broken", "groups_of", "label_groups"]

DIRECT_LABEL_GID = "direct label"
"""The ``gid`` of every direct label (``<gid>|<name>``)."""
LABEL_PAD_PT = 4.0
"""The gap (pt) between the axes' right edge and a label."""
MARK_EM = 1.6
"""A sample mark's length, in the label's font size."""
MARK_GAP_EM = 0.3
"""The gap between a sample mark and its name, in the label's font size."""
_COUNT = re.compile(r"\s*\(n = [\d,]+ [a-z ]+\)\s*$")


@dataclass(frozen=True)
class Group:
    """A legend entry: its name, its handle's color and line style (None for
    a patch)."""

    name: str
    color: tuple[float, float, float, float] | None
    """None for a neutral (gray or black) line handle: the group is told by
    its line style alone (Figure 4b's rewarded and unrewarded lines of both
    kinds)."""
    linestyle: object = None
    shade: tuple[float, float, float, float] | None = None
    """A neutral handle's own color: a line of exactly this color is the
    group's before any line of its style (Figure 1e's gray No-Spike line)."""


def groups_of(legend: Legend) -> list[Group]:
    """The legend's entries as groups: each name without a count (``"No SWR
    (n = 36,710 events)"`` is ``"No SWR"``), its handle's color and, for a
    line handle, its line style."""
    groups = []
    for handle, text in zip(legend.legend_handles, legend.get_texts(), strict=True):
        name = _COUNT.sub("", text.get_text()).strip()
        if isinstance(handle, Line2D):
            color = to_rgba(handle.get_color())
            neutral = max(color[:3]) - min(color[:3]) < 0.06
            groups.append(
                Group(
                    name,
                    None if neutral else color,
                    handle.get_linestyle(),
                    color if neutral else None,
                )
            )
        elif isinstance(handle, Patch):
            face = to_rgba(handle.get_facecolor())
            alpha = handle.get_alpha()
            groups.append(Group(name, (*face[:3], 1.0 if alpha is None else alpha)))
    return groups


def _same(a: Sequence[float], b: Sequence[float] | None) -> bool:
    """Whether color ``a`` is ``b``, or ``b`` darkened for contrast as
    ``presentation_style.enforce_contrast`` darkens data (an example file's
    labels are placed after the figure's colors were darkened)."""
    if b is None:
        return True
    return _close(a, b) or _close(a, _darker(tuple(float(v) for v in b[:3])))


@lru_cache(maxsize=256)
def _darker(color: tuple[float, ...]) -> tuple[float, ...]:
    """``color`` darkened at the data floor, computed once per color: a
    panel of thousands of lines (Figure 1d's raster) compares each with it."""
    return darkened((*color, 1.0), DATA_CONTRAST)


def _close(a: Sequence[float], b: Sequence[float]) -> bool:
    return bool(np.allclose(np.asarray(a)[:3], np.asarray(b)[:3], atol=0.02))


def _named(name: str, axes: Sequence[Axes]) -> bool:
    """Whether a tick label, a title or a note of ``axes`` names ``name``
    (is it, or starts with it and a space: "No SWR events")."""
    texts = [
        " ".join(t.get_text().split())
        for ax in axes
        for t in (
            *ax.get_xticklabels(),
            *ax.get_yticklabels(),
            ax.title,
            ax._left_title,
            ax._right_title,
            *(t for t in ax.texts if not str(t.get_gid()).startswith(DIRECT_LABEL_GID)),
        )
        if t.get_visible()
    ]
    return any(t == name or t.startswith(f"{name} ") for t in texts)


MIDDLE = "middle"
""":func:`_anchor`'s answer for a group drawn as a span over the axes'
height (an ``axvspan``, Figure 1e's non-local shading): its label goes at the
axes' middle."""


class _LineEnd(float):
    """A label's height at the end of its group's line (:func:`_anchor`)."""


def _anchor(ax: Axes, group: Group) -> float | str | None:
    """The data height in ``ax`` where ``group``'s label goes, or None when
    ``ax`` draws nothing of the group: a line's end, an area's right end, the
    rightmost markers or bars (see the module's notes)."""
    x0, x1 = sorted(ax.get_xlim())
    lines = [
        line
        for line in ax.lines
        if line.get_visible()
        and line.get_transform() is ax.transData
        and _same(to_rgba(line.get_color()), group.color)
        and (group.linestyle is None or line.get_linestyle() == group.linestyle)
        and line.get_linestyle() not in ("None", "", " ")
    ]
    if group.shade is not None:
        exact = [
            line for line in lines if _same(to_rgba(line.get_color()), group.shade)
        ]
        lines = exact or lines
    if lines:
        line = max(lines, key=lambda line: line.get_linewidth())
        x = np.asarray(line.get_xdata(), dtype=float)
        y = np.asarray(line.get_ydata(), dtype=float)
        keep = np.isfinite(x) & np.isfinite(y) & (x >= x0) & (x <= x1)
        if keep.any():
            return _LineEnd(y[keep][np.argmax(x[keep])])
    for collection in ax.collections:
        if not collection.get_visible() or not len(collection.get_facecolors()):
            continue
        faces = np.unique(np.round(collection.get_facecolors(), 4), axis=0)
        if group.color is None or not any(_same(face, group.color) for face in faces):
            continue
        if isinstance(collection, PolyCollection) and collection.get_paths():
            points = np.concatenate([p.vertices for p in collection.get_paths()])
            points = points[np.isfinite(points).all(axis=1)]
            if len(points):
                right = points[np.isclose(points[:, 0], points[:, 0].max())]
                return float(np.mean([right[:, 1].min(), right[:, 1].max()]))
        if isinstance(collection, PathCollection):
            offsets = np.asarray(collection.get_offsets(), dtype=float)
            if len(offsets):
                right = offsets[np.isclose(offsets[:, 0], offsets[:, 0].max())]
                return float(right[:, 1].mean())
    if group.color is None:
        return None
    bars = [
        p
        for p in ax.patches
        if isinstance(p, Rectangle)
        and p.get_visible()
        and _same(to_rgba(p.get_facecolor()), group.color)
    ]
    data = [p for p in bars if p.get_data_transform() is ax.transData]
    if data:
        bar = max(data, key=lambda p: p.get_x() + p.get_width())
        return float(bar.get_y() + bar.get_height() / 2)
    return MIDDLE if bars else None


def label_groups(
    axes: Sequence[Axes],
    groups: Sequence[Group],
    places: Mapping[str, float] | None = None,
    marks: bool = False,
    breaks: Sequence[str] = (),
) -> list[Annotation]:
    """Name each of ``groups`` beside its drawing in the panel of ``axes``
    (see the module's notes): ``places`` gives a label's height by hand, in
    the axes' fraction of the rightmost axes; with ``marks`` each label
    starts with a sample line (:func:`_sample`); a name in ``breaks`` is
    shown on two lines (:func:`broken`). Returns the labels added; the
    figure is drawn afterward."""
    places = places or {}
    # the labels' size in points (a presentation render's scale applied once:
    # the annotation is given the rc value, not this number)
    size = FontProperties(size=rcParams["axes.labelsize"]).get_size_in_points()
    lines: dict[int, Line2D] = {}
    by_right = sorted(axes, key=lambda ax: (ax.bbox.x1, ax.bbox.y1), reverse=True)
    labels: list[Annotation] = []
    for group in groups:
        if _named(group.name, axes):
            continue
        for ax in by_right:
            if _right_of(ax, axes):
                continue  # a label there would run into the next axes
            y = places.get(group.name, _anchor(ax, group))
            if y is None:
                continue
            fraction = group.name in places or y == MIDDLE
            line = _sample(ax, group, isinstance(y, _LineEnd)) if marks else None
            pad = LABEL_PAD_PT + (
                (MARK_EM + MARK_GAP_EM) * size if line is not None else 0.0
            )
            label = ax.annotate(
                broken(group.name) if group.name in breaks else group.name,
                (1.0, 0.5 if y == MIDDLE else y),
                xycoords=ax.transAxes if fraction else ax.get_yaxis_transform(),
                xytext=(pad, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=rcParams["axes.labelsize"],
                color="0.15" if group.color is None else group.color[:3],
                annotation_clip=False,
                gid=f"{DIRECT_LABEL_GID}|{group.name}"
                + ("|line" if isinstance(y, _LineEnd) else ""),
            )
            labels.append(label)
            if line is not None:
                lines[id(label)] = line
            break
    if labels:
        _push_apart(labels)
        _in_kind_order(labels, [g.name for g in groups])
    for label in labels:
        if id(label) in lines:
            _add_mark(label, lines[id(label)], size)
    return labels


def broken(name: str) -> str:
    """``name`` on two lines, broken at the space nearest its middle (Figure
    7a's "SWR without a non-local event", which widens its panel)."""
    spaces = [k for k, c in enumerate(name) if c == " "]
    if not spaces:
        return name
    k = min(spaces, key=lambda k: abs(k - len(name) / 2))
    return f"{name[:k]}\n{name[k + 1 :]}"


def _name_of(label: Annotation) -> str:
    """The group's name of ``label`` (its gid's), whatever its line breaks."""
    return str(label.get_gid()).split("|")[1]


def _sample(ax: Axes, group: Group, at_line: bool) -> Line2D | None:
    """What ``group``'s sample mark copies: the line whose end
    :func:`_anchor` placed its label at, or, beside markers, bars or an area
    or at a line of no width, a solid line of the group's color at the paper's
    data width; None for a neutral group not at a drawn line."""
    solid = (
        None
        if group.color is None
        else Line2D([], [], color=group.color, linewidth=rcParams["lines.linewidth"])
    )
    if not at_line:
        return solid
    lines = [
        line
        for line in ax.lines
        if line.get_visible()
        and line.get_transform() is ax.transData
        and _same(to_rgba(line.get_color()), group.color)
        and (group.linestyle is None or line.get_linestyle() == group.linestyle)
        and line.get_linestyle() not in ("None", "", " ")
    ]
    if group.shade is not None:
        exact = [
            line for line in lines if _same(to_rgba(line.get_color()), group.shade)
        ]
        lines = exact or lines
    line = max(lines, key=lambda line: line.get_linewidth()) if lines else None
    # a line of no width (a histogram's outline is its patch's): the solid line
    return line if line is not None and line.get_linewidth() > 0 else solid


def _add_mark(label: Annotation, line: Line2D, size: float) -> None:
    """A short sample of ``line`` (its color darkened as data, dash and
    width) before ``label``'s name, at the label's height, moving with the
    label's anchor; its gid is the label's with ``|mark``."""
    ax = label.axes
    fig = ax.figure  # type: ignore[union-attr]
    x0, y = label.xyann
    start = x0 - (MARK_EM + MARK_GAP_EM) * size
    anchor = ScaledTranslation(*label.xy, label.xycoords)  # type: ignore[arg-type]
    mark = Line2D(
        [start, start + MARK_EM * size],
        [y, y],
        transform=Affine2D().scale(1 / 72) + fig.dpi_scale_trans + anchor,  # type: ignore[union-attr]
        color=darkened((*to_rgba(line.get_color())[:3], 1.0), DATA_CONTRAST),
        linestyle=line.get_linestyle(),
        linewidth=line.get_linewidth(),
        dash_capstyle="butt",
        solid_capstyle="butt",
        clip_on=False,
        gid=f"{label.get_gid()}|mark",
    )
    ax.add_artist(mark)  # type: ignore[union-attr]


def _in_kind_order(labels: list[Annotation], names: Sequence[str]) -> None:
    """Labels that sit beside markers or bars (no line or area of theirs
    ends at their height: Figure 4d's held-out gains) take the legend's
    order down the edge (No SWR, then SWR), in the places they were pushed
    to; labels at their own lines keep their heights."""
    if len({id(label.axes) for label in labels}) > 1 or any(
        str(label.get_gid()).endswith("|line") for label in labels
    ):
        return
    renderer = labels[0].figure.canvas.get_renderer()  # type: ignore[union-attr]
    heights = {id(label): label.get_window_extent(renderer).y0 for label in labels}
    places = [
        (label.xy, label.xyann)
        for label in sorted(labels, key=lambda label: -heights[id(label)])
    ]
    order = sorted(labels, key=lambda label: names.index(_name_of(label)))
    for label, (xy, xyann) in zip(order, places, strict=True):
        label.xy, label.xyann = xy, xyann


def _right_of(ax: Axes, axes: Sequence[Axes]) -> bool:
    """Whether another of ``axes`` stands right of ``ax`` at its heights."""
    return any(
        other is not ax
        and other.bbox.x0 >= ax.bbox.x1 - 1
        and min(other.bbox.y1, ax.bbox.y1) > max(other.bbox.y0, ax.bbox.y0)
        for other in axes
    )


LABEL_GAP_PT = 3.0
"""The least gap (pt) between two labels, or a label and another text right
of the axes (Figure 6c's "chance"), down the edge."""


def _push_apart(labels: list[Annotation]) -> None:
    """Move ``labels`` (each at its axes' right edge) apart down the edges,
    keeping their order by height, so that each keeps :data:`LABEL_GAP_PT`
    from the one above and from its axes' other texts right of the edge,
    which stay."""
    fig = labels[0].figure
    renderer = fig.canvas.get_renderer()  # type: ignore[union-attr]
    fig.draw_without_rendering()  # type: ignore[union-attr]
    points = fig.dpi / 72  # type: ignore[union-attr]
    gap = LABEL_GAP_PT * points
    ours = {id(label) for label in labels}
    fixed = [
        t.get_window_extent(renderer)
        for ax in {id(label.axes): label.axes for label in labels}.values()
        for t in ax.texts  # type: ignore[union-attr]
        if id(t) not in ours and t.get_visible() and t.get_text().strip()
        and t.get_window_extent(renderer).x1 > ax.bbox.x1  # type: ignore[union-attr]
    ]  # fmt: skip
    boxes = [label.get_window_extent(renderer) for label in labels]
    order = np.argsort([-0.5 * (b.y0 + b.y1) for b in boxes])
    placed: list = []
    for k in order:
        label, box = labels[k], boxes[k]
        for _ in range(len(fixed) + len(labels)):
            above = [
                b
                for b in [*placed, *fixed]
                if b.x0 < box.x1 and b.x1 > box.x0
                and b.y0 - gap < box.y1 and b.y1 + gap > box.y0
            ]  # fmt: skip
            if not above:
                break
            shift = (box.y1 - min(b.y0 for b in above) + gap) / points
            x, y = label.xyann
            label.xyann = (x, y - shift)
            box = label.get_window_extent(renderer)
        placed.append(box)


def every_label(artists: Sequence[Artist]) -> list[Annotation]:
    """The direct labels among ``artists``' axes' texts."""
    return [
        t
        for ax in artists
        if isinstance(ax, Axes)
        for t in ax.texts
        if str(t.get_gid()).startswith(DIRECT_LABEL_GID)
    ]
