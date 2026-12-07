"""Where an exported panel sits on a slide, and whether it meets the slide spec.

The lead's spec (2026-12-07), measured at the size the panel appears on a 16:9
slide (13.333 x 7.5 in): every text at least 16 pt, tick labels 16 to 20 pt,
axis and direct labels 18 to 24 pt; data lines 2 to 4 pt and thicker than the
axes, whose lines and ticks are 1 to 1.5 pt; markers 8 to 12 pt; text at a
WCAG contrast of 4.5:1 against white (3:1 for text of 18 pt or more), data
at 3:1.

A panel is placed in one of two boxes (:data:`BOXES`): ``full`` (12.3 x
6.0 in) or ``half`` (6.0 x 6.0 in), by :func:`placement` (a panel at least
:data:`FULL_ASPECT` times as wide as tall goes full), unless its catalog
entry names one. Its enlargement is the placed size over its size as drawn
(:func:`enlargement`); every size it shows on the slide is a drawn size
times that. :func:`measure` reads the sizes from a panel's artists, and
:func:`spec_failures` names what misses the spec.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.text import Text

from continuum_swr_replay.visualization.presentation_style import (
    contrast,
    is_line_marker,
    text_contrast,
)
from continuum_swr_replay.visualization.publication_style import drawn_texts

__all__ = [
    "BOXES",
    "FULL_ASPECT",
    "SIZE_KEYS",
    "TARGET_ENLARGED_SCALE",
    "choose_render",
    "placed_smaller",
    "enlargement",
    "measure",
    "placement",
    "spec_failures",
]

BOXES = {"full": (12.3, 6.0), "half": (6.0, 6.0), "tall": (6.0, 7.0)}
"""The largest width and height (in) of a panel on a 13.333 x 7.5 in slide
(``"tall"``: a file alone on a slide, used only where it brings the file to
the spec, :func:`choose_render`)."""
FULL_ASPECT = 2.2
"""A panel at least this many times as wide as tall is placed ``full``."""
TARGET_ENLARGED_SCALE = 3.0
"""The presentation scale times the enlargement that puts the paper's 6 pt
ticks at 18 pt and 7 pt labels at 21 pt on the slide (2.7 to 3.3 meet the
spec)."""

SIZE_KEYS = (
    "text_min_pt",
    "tick_min_pt",
    "tick_max_pt",
    "label_min_pt",
    "label_max_pt",
    "line_main_pt",
    "line_thin_pt",
    "axis_line_pt",
    "tick_width_pt",
    "errorbar_pt",
    "marker_min_pt",
    "marker_max_pt",
)
"""The sizes :func:`measure` reads (pt), each multiplied by the enlargement."""


def placement(width_in: float, height_in: float) -> str:
    """``"full"`` for a panel at least :data:`FULL_ASPECT` times as wide as
    tall, else ``"half"``."""
    return "full" if width_in >= FULL_ASPECT * height_in else "half"


def enlargement(width_in: float, height_in: float, where: str) -> float:
    """How many times larger a panel drawn ``width_in`` x ``height_in`` is on
    the slide in its box ``where``: as large as the box allows."""
    box_w, box_h = BOXES[where]
    return min(box_w / width_in, box_h / height_in)


def _drawn_lines(ax: Axes) -> list[Line2D]:
    return [
        line
        for line in ax.lines
        if line.get_visible()
        and line.get_transform() == ax.transData
        and line.get_linestyle() not in ("None", "", " ")
        and line.get_linewidth() > 0
    ]


def _markers(ax: Axes) -> list[float]:
    sizes = [
        line.get_markersize()
        for line in ax.lines
        if line.get_visible()
        and line.get_marker() not in (None, "None", "", " ")
        and not is_line_marker(line.get_marker())
        and line.get_markersize() > 0
    ]
    for collection in ax.collections:
        paths = collection.get_paths() if isinstance(collection, PathCollection) else []
        lines = bool(paths) and all(len(path.vertices) <= 2 for path in paths)
        if (
            isinstance(collection, PathCollection)
            and collection.get_visible()
            and not lines
        ):
            sizes += [float(np.sqrt(size)) for size in collection.get_sizes()]
    return sizes


def measure(fig: Figure, artists: Sequence[Artist], scale: float) -> dict[str, Any]:
    """The sizes (pt, times ``scale``, the panel's enlargement) and the
    lowest contrasts of what the visible ``artists`` draw: texts (tick labels
    apart), data lines (the thickest, the main line, and the thinnest),
    spines, tick marks, error bars and markers. Call it with only the panel
    visible: the texts are those a draw of ``fig`` paints. A size with
    nothing to measure is None."""
    axes = [a for a in artists if isinstance(a, Axes)]
    tick_ids = {
        id(t) for ax in axes for t in [*ax.get_xticklabels(), *ax.get_yticklabels()]
    }
    texts: list[Text] = drawn_texts(fig)
    ticks = [t.get_fontsize() for t in texts if id(t) in tick_ids]
    labels = [t.get_fontsize() for t in texts if id(t) not in tick_ids]
    lines = [line for ax in axes for line in _drawn_lines(ax)]
    widths = [line.get_linewidth() for line in lines]
    main = max(widths, default=None)
    main_lines = [line for line in lines if main and line.get_linewidth() == main]
    spines = [
        s.get_linewidth() for ax in axes for s in ax.spines.values() if s.get_visible()
    ]
    tick_widths = [
        line.get_markeredgewidth()
        for ax in axes
        for axis in (ax.xaxis, ax.yaxis)
        for line in axis.get_ticklines()
        if line.get_visible()
    ]
    bars = [
        float(w)
        for ax in axes
        for c in ax.collections
        if isinstance(c, LineCollection) and c.get_visible()
        for w in np.atleast_1d(c.get_linewidths())
    ]
    markers = [size for ax in axes for size in _markers(ax)]

    def times(values: Sequence[float], pick: Any) -> float | None:
        return round(float(pick(values)) * scale, 2) if len(values) else None

    data_colors = [line.get_color() for line in main_lines]
    return {
        "text_min_pt": times(ticks + labels, min),
        "tick_min_pt": times(ticks, min),
        "tick_max_pt": times(ticks, max),
        "label_min_pt": times(labels, min),
        "label_max_pt": times(labels, max),
        "line_main_pt": times(widths, max),
        "line_thin_pt": times(widths, min) if len(set(widths)) > 1 else None,
        "axis_line_pt": times(spines, max),
        "tick_width_pt": times(tick_widths, max),
        "errorbar_pt": times(bars, max),
        "marker_min_pt": times(markers, min),
        "marker_max_pt": times(markers, max),
        "text_contrast_min": round(
            min((text_contrast(t) for t in texts), default=0), 2
        ),
        "data_contrast_min": round(
            min((contrast(c) for c in data_colors), default=0), 2
        )
        if data_colors
        else None,
    }


def spec_failures(sizes: dict[str, Any]) -> list[str]:
    """What of ``sizes`` (:func:`measure`'s, at the placed size) misses the
    slide spec, in words; empty when the panel meets it."""
    failures = []

    def check(key: str, low: float | None, high: float | None, what: str) -> None:
        value = sizes.get(key)
        if value is None:
            return
        if (low is not None and value < low - 0.05) or (
            high is not None and value > high + 0.05
        ):
            failures.append(f"{what} {value:g} pt")

    check("text_min_pt", 16, None, "smallest text")
    check("tick_min_pt", 16, None, "smallest tick label")
    check("tick_max_pt", None, 20, "largest tick label")
    check("label_min_pt", 16, None, "smallest label")
    check("label_max_pt", None, 24, "largest label")
    check("line_main_pt", 2, 4, "main data line")
    check("axis_line_pt", 1, 1.5, "axis line")
    check("tick_width_pt", 1, 1.5, "tick mark")
    check("marker_min_pt", 8, None, "smallest marker")
    check("marker_max_pt", None, 12, "largest marker")
    main, axis = sizes.get("line_main_pt"), sizes.get("axis_line_pt")
    if main is not None and axis is not None and main <= axis:
        failures.append("data line not thicker than the axes")
    if (sizes.get("text_contrast_min") or 99) < 4.5:
        failures.append(f"text contrast {sizes['text_contrast_min']}:1")
    data = sizes.get("data_contrast_min")
    if data is not None and data < 3:
        failures.append(f"data contrast {data}:1")
    return failures


def choose_render(candidates: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Of one panel's rows from renders at several presentation scales (the
    manifests' rows: ``presentation_scale``, ``enlargement``, the sizes),
    the one to put on a slide: among those that meet the spec, else among
    all, the one whose scale times enlargement is nearest
    :data:`TARGET_ENLARGED_SCALE`; a row whose scale times enlargement is
    over the target is placed smaller (:func:`placed_smaller`), so that a
    small panel does not need text smaller than the paper's, and a row whose
    only miss is a data line over 4 pt is placed as much smaller as brings
    the line to 4 pt when that meets the spec."""
    meeting = [row for row in candidates if row.get("meets_slide_spec")]
    pool = meeting or list(candidates)

    def distance(row: dict[str, Any]) -> float:
        return abs(
            float(row["presentation_scale"]) * row["enlargement"]
            - TARGET_ENLARGED_SCALE
        )

    if not meeting:
        # a tall file alone on a slide (an example's column) may stand up to
        # the slide's height, where that brings it to the spec
        tall = [row for row in map(placed_tall, candidates) if row["meets_slide_spec"]]
        if tall:
            return dict(min(tall, key=distance))
    best = dict(min(pool, key=distance))
    product = float(best["presentation_scale"]) * best["enlargement"]
    if product > TARGET_ENLARGED_SCALE * 1.1:
        best = placed_smaller(best, TARGET_ENLARGED_SCALE / product)
    line = best.get("line_main_pt")
    if not best["meets_slide_spec"] and line is not None and line > 4.05:
        # a panel whose data line the paper draws thick (Figure 2j's): placed
        # as much smaller as brings the line to 4 pt, if the rest still meets
        smaller = placed_smaller(best, 4.0 / line)
        if smaller["meets_slide_spec"]:
            best = smaller
    return best


def placed_tall(row: dict[str, Any]) -> dict[str, Any]:
    """``row`` (a half placement) placed in the :data:`BOXES` ``"tall"`` box
    as large as it allows, its spec checked there; ``row`` itself when it is
    not half placed or would not grow."""
    if row.get("placement") != "half":
        return dict(row)
    box_w, box_h = BOXES["tall"]
    factor = min(box_w / row["placed_width_in"], box_h / row["placed_height_in"])
    if factor <= 1.0:
        return dict(row)
    return {**placed_smaller(row, factor), "placement": "tall"}


def placed_smaller(row: dict[str, Any], factor: float) -> dict[str, Any]:
    """``row`` placed ``factor`` times its size on the slide: its placed size,
    enlargement and sizes scaled, its resolution divided, the spec checked
    again."""
    row = dict(row)
    for key in ("placed_width_in", "placed_height_in", "enlargement", *SIZE_KEYS):
        if row.get(key) is not None:
            row[key] = round(row[key] * factor, 3 if key == "enlargement" else 2)
    row["dpi"] = round(row["dpi"] / factor)
    failures = spec_failures(row)
    row["meets_slide_spec"] = not failures
    row["fails"] = "; ".join(failures)
    return row
