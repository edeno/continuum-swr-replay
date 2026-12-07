"""A panel shown in steps on slides: its frame first, then its data.

The lead's slide standard (2026-12-07): "build complex figures in steps: show
the axes and setup first, then add the data". :func:`build_steps` splits what
a panel's axes draw into steps, each a list of artists the step adds; the
panel export (``panel_export``) saves one PNG per step from the one render,
by switching the artists' visibility, all with the panel's crop and pixel
size, the last equal to the full panel.

Step 1 is the frame: the axes, ticks, labels, titles, notes and reference
marks (lines and spans placed against the axes, such as a zero line, a
threshold or a shaded period, drawn with a blended transform), with no data.
A data artist is a line, a collection, a bar or an image drawn in the axes'
data coordinates, or a direct label (``direct_labels``). The data then come
in steps by one of three orders (the catalog's ``build``):

- ``None`` (the default): one event kind at a time, No SWR then SWR (an
  artist is a kind's when its color is the kind's, along its hue, so that a
  color darkened for contrast still matches), each kind's thin lines (an
  animal's line: translucent and thinner than the kind's thickest) before
  the rest of the kind, with its direct label; then every other data artist
  with the other labels;
- ``"axes"``: one axes at a time in reading order (top to bottom, then left
  to right);
- ``"rows"``: one axes at a time from top to bottom (a dense example whose
  rows are stacked, Figure 2a's).

A step that would add nothing is left out; a panel with one step of data has
two steps.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.collections import Collection
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Annotation, Text

from continuum_swr_replay.visualization.direct_labels import DIRECT_LABEL_GID
from continuum_swr_replay.visualization.palettes import EVENT_KINDS

__all__ = ["build_steps", "data_artists", "in_data"]


def data_artists(ax: Axes) -> list[Artist]:
    """What ``ax`` draws as data (see the module's notes), visible now."""
    found: list[Artist] = [
        artist
        for artist in (*ax.lines, *ax.collections, *ax.patches, *ax.images)
        if artist.get_visible() and in_data(artist, ax)
    ]
    found += [
        t
        for t in (*ax.texts, *ax.lines)
        if t.get_visible() and str(t.get_gid()).startswith(DIRECT_LABEL_GID)
    ]  # the direct labels and their sample marks
    found += [
        t
        for t in ax.texts
        if t.get_visible()
        and isinstance(t, Annotation)
        and t.xycoords == "data"
        and not str(t.get_gid()).startswith(DIRECT_LABEL_GID)
    ]  # a value written at a data point (Supplementary Figure S1a's "1.2×")
    return found


def in_data(artist: Artist, ax: Axes) -> bool:
    """Whether ``artist`` is drawn in ``ax``'s data coordinates (a scatter by
    its offsets, a patch by its data transform), not against the axes (an
    ``axhline``'s or ``axvspan``'s blended transform, which compares equal to
    the data transform with ``==``)."""
    if isinstance(artist, Patch):
        return artist.get_data_transform() is ax.transData
    if isinstance(artist, Collection) and artist.get_offset_transform() is ax.transData:
        return len(artist.get_offsets()) > 0
    return artist.get_transform() is ax.transData


def _color(artist: Artist) -> tuple[float, ...] | None:
    if isinstance(artist, Line2D):
        return to_rgba(artist.get_color())
    if hasattr(artist, "get_gid") and str(artist.get_gid()).startswith(
        DIRECT_LABEL_GID
    ):
        return to_rgba(artist.get_color())  # type: ignore[attr-defined]
    faces = getattr(artist, "get_facecolor", lambda: None)()
    faces = np.atleast_2d(faces) if faces is not None else np.empty((0, 4))
    if len(faces) and faces[0][3] > 0:
        return tuple(faces[0])
    edges = getattr(artist, "get_edgecolor", lambda: None)()
    edges = np.atleast_2d(edges) if edges is not None else np.empty((0, 4))
    return tuple(edges[0]) if len(edges) else None


def _hue(color: Sequence[float]) -> np.ndarray | None:
    rgb = np.asarray(color[:3], dtype=float)
    if rgb.max() - rgb.min() < 0.06:
        return None  # gray: no kind's
    return rgb / rgb.max()


def _kind_of(artist: Artist) -> str | None:
    color = _color(artist)
    hue = None if color is None else _hue(color)
    if hue is None:
        return None
    for name, kind_color in EVENT_KINDS.values():
        kind_hue = _hue(to_rgba(kind_color))
        if kind_hue is not None and np.allclose(hue, kind_hue, atol=0.06):
            return name
    return None


def _reading_order(axes: Sequence[Axes], rows_only: bool) -> list[Axes]:
    if rows_only:
        return sorted(axes, key=lambda ax: -ax.bbox.y1)
    return sorted(axes, key=lambda ax: (-round(ax.bbox.y1), ax.bbox.x0))


def _name(ax: Axes) -> str:
    rows = ", ".join(t.get_text() for t in ax.get_yticklabels() if t.get_text().strip())
    words = rows if any(c.isalpha() for c in rows) else ""  # named rows
    text = ax.get_title() or ax.get_ylabel() or (words and f"the rows {words}")
    text = text or ax.get_xlabel()
    return " ".join(text.split()) or "the next cell"


def build_steps(
    axes: Sequence[Axes], order: str | None = None
) -> list[tuple[str, list[Artist]]]:
    """The steps of a panel of ``axes``: each the words a speaker could say
    for it and the artists it adds (step 1 adds none: the frame). See the
    module's notes for ``order``."""
    steps: list[tuple[str, list[Artist]]] = [
        ("The axes, their labels and reference marks, without data.", [])
    ]
    if order in ("axes", "rows"):
        for ax in _reading_order(axes, order == "rows"):
            artists = data_artists(ax)
            if artists:
                steps.append((f"Adds {_name(ax)}.", artists))
        return steps
    every = [artist for ax in axes for artist in data_artists(ax)]
    for name, _ in EVENT_KINDS.values():
        mine = [a for a in every if _kind_of(a) == name]
        widths = [a.get_linewidth() for a in mine if isinstance(a, Line2D)]
        thickest = max(widths, default=0.0)
        thin = [
            a
            for a in mine
            if isinstance(a, Line2D)
            and (a.get_alpha() or 1.0) < 0.9
            and a.get_linewidth() < thickest
        ]
        rest = [a for a in mine if a not in thin]
        if thin:
            steps.append((f"{name} events: each animal's line.", thin))
        if rest:
            steps.append((f"{name} events{': the summary' if thin else ''}.", rest))
    shown = {id(a) for _, artists in steps for a in artists}
    others = [a for a in every if id(a) not in shown]
    labels = [a for a in others if str(a.get_gid()).startswith(DIRECT_LABEL_GID)]
    if others and len(labels) == len(others):
        names = ", ".join(
            " ".join(a.get_text().split())  # type: ignore[attr-defined]
            for a in labels
            if isinstance(a, Text)
        )
        steps.append((f"Names the lines: {names}.", others))
    elif others:
        steps.append(
            ("The data." if len(steps) == 1 else "The rest of the data.", others)
        )
    return steps
