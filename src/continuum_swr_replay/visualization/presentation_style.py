"""A paper figure drawn for a talk: its text and lines larger relative to its
panels.

A paper panel has 6 to 7 pt text on a panel 5 to 17 cm wide; cropped and
enlarged on a slide, its text and lines stay small for a wide panel. The
presentation style draws the figure through the same code with every font
size multiplied by one scale (:func:`use_presentation_style`, installed before
the figure is drawn, so the layout, which places the panels by what they draw,
makes room for the larger text) and, once it is drawn, every line, spine,
tick and marker made thicker by the same scale (:func:`thicken_lines`, after
the layout, so that the paper's identification of a line by its width, as
``series_figure_standards.animal_lines``, still holds while drawing).

Every figure is made ``scale`` times taller (``Figure.__init__``'s height):
the figures lay their rows out in shares of the figure's height, so every
vertical distance, the rows' gaps among them, grows with the text, and the
text grows only against the panels' widths, which the full-width fit keeps.
Text that no longer fits side by side runs into another, and the placement
check (``publication_style.check_placement``) refuses the figure, naming what
collides. The journal's limits on text size and line width do not apply to a
presentation render (``publication_style.check_journal_limits`` and
``check_full_width`` skip them in this mode only); a paper render, without
the style, is unchanged.

The style is process-wide: a figure script installs it once, after reading its
options, and nothing removes it.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
from matplotlib import rcParams
from matplotlib.collections import Collection, PathCollection
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.text import Text

__all__ = [
    "AXIS_WIDTH_RATIO",
    "DATA_CONTRAST",
    "MARKER_RATIO",
    "NEUTRAL_TEXT_CONTRAST",
    "TEXT_CONTRAST",
    "THIN_CONTRAST",
    "MARKER_RANGE_PT",
    "TICK_RC_KEYS",
    "is_line_marker",
    "contrast",
    "darkened",
    "enforce_contrast",
    "heading_place",
    "presentation_scale",
    "text_background",
    "text_contrast",
    "thicken_lines",
    "use_presentation_style",
]

_scale: float | None = None
_height: float | None = None

AXIS_WIDTH_RATIO = 0.6
"""The axes' spines and tick marks thicken by the scale times this: the
paper's 0.6 pt axes against 0.9 pt data lines would be 1.8 against 2.7 pt on
a slide (the scale times the enlargement about 3); at 0.6 they are about
1.1 pt, thinner than every data line (the slide spec: 1 to 1.5 pt)."""
MARKER_RATIO = 1.6
"""Markers grow by the scale times this: the paper's dots of 1.7 to 2.5 pt
(an animal's dot, a scatter's) would be 5 to 7.5 pt on a slide (scale times
enlargement about 3), under the spec's 8 to 12 pt; at 1.6 they are 8 to
12 pt."""
MARKER_RANGE_PT = (3.0, 3.6)
"""A marker's size before the scale is held within this (pt), so that on a
slide (scale times enlargement about 3) it is 8 to 12 pt; a line-shaped
marker (a raster's tick, ``is_line_marker``) keeps its size."""


def is_line_marker(marker: Any) -> bool:
    """Whether a marker is a line (a raster's tick, ``"|"``, ``"_"``, a tick
    marker), not a dot."""
    return marker in ("|", "_", *range(12))


def _marker_size(size: float) -> float:
    """A dot marker's size before the scale (:data:`MARKER_RANGE_PT`)."""
    low, high = MARKER_RANGE_PT
    return float(np.clip(size * MARKER_RATIO, low, high)) if size > 0 else size


TEXT_CONTRAST = 4.5
"""The least WCAG contrast of a text against white (WCAG AA)."""
NEUTRAL_TEXT_CONTRAST = 7.0
"""The least contrast of a gray text: projectors wash out color, so a gray
note costs nothing to make dark gray (WCAG AAA)."""
DATA_CONTRAST = 3.0
"""The least contrast of an opaque data line, marker or bar."""
THIN_CONTRAST = 1.5
"""The least contrast of a translucent line (an animal's thin line) blended
over white: lighter than the main line but visible on a projector."""

TICK_RC_KEYS = (
    "xtick.major.width",
    "ytick.major.width",
    "xtick.minor.width",
    "ytick.minor.width",
    "xtick.major.size",
    "ytick.major.size",
    "xtick.minor.size",
    "ytick.minor.size",
)
"""The ticks' widths and lengths (pt), scaled when the style is installed: a
tick is drawn as a marker, which :func:`thicken_lines` leaves alone."""


def presentation_scale() -> float | None:
    """The scale of the presentation style installed in this process, or None
    for a paper render."""
    return _scale


def heading_place(x: float, y: float) -> tuple[float, float]:
    """Where a heading drawn at ``(x, y)`` in its axes' fraction (above the
    axes, ``y`` over 1) goes so that it stands from the axes' top and middle
    as far, against its text, as in the paper: unchanged in a paper render;
    in a presentation render, ``y``'s height above the top times the scale
    over the height factor (the text grew by the scale, the axes by the
    height factor) and ``x``'s distance from the middle times the scale (the
    axes are as wide as in the paper)."""
    if _scale is None or _height is None:
        return x, y
    return 0.5 + (x - 0.5) * _scale, 1.0 + (y - 1.0) * _scale / _height


def use_presentation_style(scale: float, height: float | None = None) -> None:
    """Multiply every font size set from now on by ``scale`` (each
    ``FontProperties.set_size``, through which every text, tick label, title
    and legend takes its size, including the sizes of
    ``set_publication_style``), and the ticks' widths and lengths
    (:data:`TICK_RC_KEYS`), and every figure's height by ``height`` (by
    default ``scale``; a smaller height packs a tall panel's rows closer, so
    that a column of examples, placed by its height on a slide, shows its
    text larger). Install it once, before the figure is drawn.

    Raises
    ------
    ValueError
        If ``scale`` is not positive, or a style is already installed.
    """
    global _scale, _height
    if not scale > 0:
        raise ValueError(f"The presentation scale must be positive, not {scale}.")
    if _scale is not None:
        raise ValueError("The presentation style is already installed.")
    _scale = float(scale)
    taller = scale if height is None else height
    _height = float(taller)
    set_size = FontProperties.set_size

    def scaled_set_size(self: FontProperties, size: float | str | None) -> None:
        set_size(self, size)
        self._size *= scale  # type: ignore[attr-defined]

    FontProperties.set_size = scaled_set_size  # type: ignore[method-assign]
    init = Figure.__init__

    def taller_init(self: Figure, *args: Any, **kwargs: Any) -> None:
        if "figsize" in kwargs and kwargs["figsize"] is not None:
            width, height = kwargs["figsize"]
            kwargs["figsize"] = (width, height * taller)
        elif args and args[0] is not None:
            width, height = args[0]
            args = ((width, height * taller), *args[1:])
        init(self, *args, **kwargs)

    Figure.__init__ = taller_init  # type: ignore[method-assign]
    for key in TICK_RC_KEYS:
        ratio = AXIS_WIDTH_RATIO if key.endswith("width") else 1.0
        rcParams[key] = float(rcParams[key]) * scale * ratio


def thicken_lines(fig: Figure, scale: float) -> None:
    """Thicken what ``fig`` draws for a talk, after it is drawn and laid out (a
    width changes no layout): an axes whose data lines are all thinner than
    the paper's data line (``lines.linewidth``) first has them widened
    together until its thickest is that; then every line and edge ``scale``
    times, the axes'
    spines ``scale`` times :data:`AXIS_WIDTH_RATIO` (thinner than the data,
    as the tick marks, which :func:`use_presentation_style` scaled), and every
    marker ``scale`` times :data:`MARKER_RATIO` (a scatter's areas by its
    square)."""
    ticks = {
        id(line)
        for ax in fig.axes
        for axis in (ax.xaxis, ax.yaxis)
        for line in axis.get_ticklines(minor=False) + axis.get_ticklines(minor=True)
    }
    spines = {id(spine) for ax in fig.axes for spine in ax.spines.values()}
    # an axes whose data lines are all thinner than the style's line (a
    # histogram's outline, lines joining an animal's dots) has them brought
    # up together, so that its thickest is the style's: the data stay the
    # thickest lines of the panel
    floor = float(rcParams["lines.linewidth"])  # the paper's data line
    for ax in fig.axes:
        lines = [
            line
            for line in ax.lines
            if line.get_visible()
            and line.get_transform() == ax.transData
            and line.get_linestyle() not in ("None", "", " ")
            and line.get_linewidth() > 0
        ]
        thickest = max((line.get_linewidth() for line in lines), default=0.0)
        if 0 < thickest < floor:
            for line in lines:
                line.set_linewidth(line.get_linewidth() * floor / thickest)
    for line in fig.findobj(Line2D):
        if id(line) in ticks:
            continue
        line.set_linewidth(line.get_linewidth() * scale)
        if is_line_marker(line.get_marker()):
            line.set_markersize(line.get_markersize() * scale)
        else:
            line.set_markersize(_marker_size(line.get_markersize()) * scale)
        line.set_markeredgewidth(line.get_markeredgewidth() * scale)
    for collection in fig.findobj(Collection):
        collection.set_linewidth(np.asarray(collection.get_linewidth()) * scale)
        if isinstance(collection, PathCollection):
            sizes = np.asarray(collection.get_sizes(), dtype=float)
            if _line_paths(collection):
                collection.set_sizes(sizes * scale**2)
            else:
                diameters = [_marker_size(float(np.sqrt(v))) for v in sizes]
                collection.set_sizes((np.asarray(diameters) * scale) ** 2)
    axis_width = float(rcParams["axes.linewidth"])  # the paper's axes
    for patch in fig.findobj(Patch):
        if id(patch) in spines:
            # every spine as thin as the paper's axes (a schematic's frame
            # drawn thicker would be thicker than the data on a slide)
            width = min(patch.get_linewidth(), axis_width)
            patch.set_linewidth(width * scale * AXIS_WIDTH_RATIO)
        else:
            patch.set_linewidth(patch.get_linewidth() * scale)


def _line_paths(collection: PathCollection) -> bool:
    """Whether a scatter's markers are lines (each path of two points: a
    raster drawn with ``marker="|"``)."""
    paths = collection.get_paths()
    return bool(paths) and all(len(path.vertices) <= 2 for path in paths)


def relative_luminance(color: Any) -> float:
    """WCAG 2 relative luminance of a matplotlib color, its alpha blended
    over white."""
    r, g, b, a = to_rgba(color)
    rgb = np.array([r, g, b]) * a + (1 - a)
    linear = np.where(rgb <= 0.03928, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return float(linear @ [0.2126, 0.7152, 0.0722])


def contrast(color: Any, background: Any = "white") -> float:
    """WCAG 2 contrast ratio of ``color`` (blended over white) against
    ``background`` (white by default)."""
    pair = sorted([relative_luminance(color), relative_luminance(background)])
    return (pair[1] + 0.05) / (pair[0] + 0.05)


def text_background(text: Text) -> tuple[float, float, float, float] | None:
    """The color of the image cell under ``text``'s anchor when the text is
    placed in its axes' data over an image (a heatmap's value, Supplementary
    Figure S1b), else None: the text is on the white background."""
    ax = text.axes
    if ax is None or text.get_transform() is not ax.transData:
        return None
    x, y = ax.transData.transform(text.get_position())
    for image in reversed(ax.images):
        if not image.get_visible():
            continue
        event = SimpleNamespace(x=x, y=y, inaxes=ax)
        value = image.get_cursor_data(event)  # type: ignore[arg-type]
        if value is not None and np.ma.count(value):
            return tuple(float(v) for v in image.to_rgba(value))  # type: ignore[return-value]
    return None


def text_contrast(text: Text) -> float:
    """``text``'s contrast against what it is drawn on (:func:`text_background`)."""
    return contrast(text.get_color(), text_background(text) or "white")


def darkened(color: Any, target: float) -> tuple[float, float, float, float]:
    """``color`` made darker along its hue (its channels scaled down together)
    until its contrast against white is at least ``target`` (or nearly black,
    when its alpha keeps it lighter); unchanged when it already is."""
    r, g, b, a = to_rgba(color)
    rgb = np.array([r, g, b])
    # at most 200 steps (0.97 ** 200 is 0.002, black): a translucent color
    # blended over white may never reach the target, and scaling a tiny
    # channel by 0.97 rounds back to itself, so an open loop never ends
    for _ in range(200):
        if contrast((*rgb, a)) >= target:
            break
        rgb = rgb * 0.97
    return (*(float(v) for v in rgb), a)


def _is_gray(color: Any) -> bool:
    r, g, b, _ = to_rgba(color)
    return max(r, g, b) - min(r, g, b) < 0.06


def _data_lines(ax: Any) -> list[Line2D]:
    return [
        line
        for line in ax.lines
        if line.get_visible() and line.get_transform() == ax.transData
    ]


def enforce_contrast(fig: Figure) -> None:
    """Darken, along the same hue, every text and main data color of ``fig``
        below its contrast floor against the white background (a text on an image's
    cell, a heatmap's value, keeps the color drawn for the cell): a text
        :data:`TEXT_CONTRAST` (a gray text :data:`NEUTRAL_TEXT_CONTRAST`, so that
        gray notes become dark gray); an opaque data line, marker, scatter or bar
        :data:`DATA_CONTRAST`. A translucent line (an animal's thin line) keeps
        its alpha unless, blended over white, it falls under
        :data:`THIN_CONTRAST`, then its color is darkened until it passes. The
        project's palette is not changed: only this figure's artists. Call it
        once, after the figure is drawn, in presentation mode."""
    for text in fig.findobj(Text):
        if text_background(text) is not None:
            continue  # on an image's cell: its color was chosen for the cell
        if text.get_visible() and text.get_text().strip():
            color = text.get_color()
            target = NEUTRAL_TEXT_CONTRAST if _is_gray(color) else TEXT_CONTRAST
            text.set_color(darkened(color, target))
    for ax in fig.axes:
        for line in _data_lines(ax):
            alpha = line.get_alpha()
            if alpha is None or alpha >= 0.9:
                line.set_color(darkened(line.get_color(), DATA_CONTRAST))
                for side in ("face", "edge"):
                    get = getattr(line, f"get_marker{side}color")
                    if to_rgba(get())[3] > 0:
                        getattr(line, f"set_marker{side}color")(
                            darkened(get(), DATA_CONTRAST)
                        )
            else:
                r, g, b, _ = darkened(
                    (*to_rgba(line.get_color())[:3], alpha), THIN_CONTRAST
                )
                line.set_color((r, g, b))
        for collection in ax.collections:
            if isinstance(collection, PathCollection):
                faces = collection.get_facecolors()
                if len(faces) and np.all(faces[:, 3] >= 0.9):
                    collection.set_facecolors(
                        [darkened(face, DATA_CONTRAST) for face in faces]
                    )
        for patch in ax.patches:
            if not isinstance(patch, Rectangle):
                continue  # a bar is a rectangle; a schematic's shape is not data
            face = to_rgba(patch.get_facecolor())
            if face[3] >= 0.9 and contrast(face) > 1.05:
                patch.set_facecolor(darkened(face, DATA_CONTRAST))
