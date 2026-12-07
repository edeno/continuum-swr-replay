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

from typing import Any

import numpy as np
from matplotlib import rcParams
from matplotlib.collections import Collection, PathCollection
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

__all__ = [
    "TICK_RC_KEYS",
    "presentation_scale",
    "thicken_lines",
    "use_presentation_style",
]

_scale: float | None = None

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


def use_presentation_style(scale: float) -> None:
    """Multiply every font size set from now on by ``scale`` (each
    ``FontProperties.set_size``, through which every text, tick label, title
    and legend takes its size, including the sizes of
    ``set_publication_style``), and the ticks' widths and lengths
    (:data:`TICK_RC_KEYS`). Install it once, before the figure is drawn.

    Raises
    ------
    ValueError
        If ``scale`` is not positive, or a style is already installed.
    """
    global _scale
    if not scale > 0:
        raise ValueError(f"The presentation scale must be positive, not {scale}.")
    if _scale is not None:
        raise ValueError("The presentation style is already installed.")
    _scale = float(scale)
    set_size = FontProperties.set_size

    def scaled_set_size(self: FontProperties, size: float | str | None) -> None:
        set_size(self, size)
        self._size *= scale  # type: ignore[attr-defined]

    FontProperties.set_size = scaled_set_size  # type: ignore[method-assign]
    init = Figure.__init__

    def taller_init(self: Figure, *args: Any, **kwargs: Any) -> None:
        if "figsize" in kwargs and kwargs["figsize"] is not None:
            width, height = kwargs["figsize"]
            kwargs["figsize"] = (width, height * scale)
        elif args and args[0] is not None:
            width, height = args[0]
            args = ((width, height * scale), *args[1:])
        init(self, *args, **kwargs)

    Figure.__init__ = taller_init  # type: ignore[method-assign]
    for key in TICK_RC_KEYS:
        rcParams[key] = float(rcParams[key]) * scale


def thicken_lines(fig: Figure, scale: float) -> None:
    """Multiply the width of every line, spine, edge and marker ``fig`` draws
    by ``scale`` (a scatter's marker areas by ``scale`` squared). Call it once,
    after the figure is drawn and laid out: a width changes no layout. Tick
    marks are left alone (:func:`use_presentation_style` scaled them)."""
    ticks = {
        id(line)
        for ax in fig.axes
        for axis in (ax.xaxis, ax.yaxis)
        for line in axis.get_ticklines(minor=False) + axis.get_ticklines(minor=True)
    }
    for line in fig.findobj(Line2D):
        if id(line) in ticks:
            continue
        line.set_linewidth(line.get_linewidth() * scale)
        line.set_markersize(line.get_markersize() * scale)
        line.set_markeredgewidth(line.get_markeredgewidth() * scale)
    for collection in fig.findobj(Collection):
        collection.set_linewidth(np.asarray(collection.get_linewidth()) * scale)
        if isinstance(collection, PathCollection):
            collection.set_sizes(np.asarray(collection.get_sizes()) * scale**2)
    for patch in fig.findobj(Patch):
        patch.set_linewidth(patch.get_linewidth() * scale)
