"""The paper figures' style and the checks a figure passes before it is saved.

The type sizes and the matplotlib style every paper figure is drawn with
(:func:`set_publication_style`), Cell Press's limits on a figure's size, text
and lines (:func:`check_journal_limits`), the journal's full page width that
every paper figure is saved at (:data:`FULL_WIDTH_CM`,
:func:`check_full_width`), the check that no text comes too close to another
and no panel runs into another, with a warning of a data line through a
text's letters (:func:`check_placement`), with the drawn extents and texts it
rests on, and the mark of a draft render (:func:`draw_draft_mark`).
"""

import re
import warnings
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, AnnotationBbox
from matplotlib.path import Path
from matplotlib.text import Text
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D, Bbox

from continuum_swr_replay.visualization.presentation_style import presentation_scale

__all__ = [
    "check_full_width",
    "check_journal_limits",
    "check_placement",
    "crowded_texts",
    "draft_note",
    "draw_draft_mark",
    "drawn_extent",
    "drawn_texts",
    "overlapping_panels",
    "saved_extent_in",
    "saved_size_cm",
    "set_publication_style",
    "texts_on_lines",
    "TextGap",
    "DRAFT_MARK_COLOR",
    "DRAFT_MARK_GAP_PT",
    "FULL_WIDTH_CM",
    "FULL_WIDTH_IN",
    "FULL_WIDTH_RANGE_CM",
    "LABEL_SIZE",
    "LINE_WIDTH_LIMITS_PT",
    "MAX_FIGURE_SIZE_CM",
    "NUMBER_GAP_PT",
    "PANEL_LETTER_GID",
    "PANEL_LETTER_SIZE",
    "SMALL_SIZE",
    "TEXT_GAP_PT",
    "TEXT_OVERLAP_PT",
    "TEXT_SIZE_LIMITS_PT",
]

# Cell Press asks for text of about 6-8 pt at print size.
LABEL_SIZE = 7
SMALL_SIZE = 6
PANEL_LETTER_SIZE = 8


def set_publication_style() -> None:
    """The paper figures' matplotlib style: Cell Press text sizes, thin axes and
    ticks, no top or right spines, and no layout engine (the figures place
    their own axes)."""
    plt.rcParams.update(
        {
            "font.size": SMALL_SIZE,
            "axes.labelsize": LABEL_SIZE,
            "axes.titlesize": LABEL_SIZE,
            "xtick.labelsize": SMALL_SIZE,
            "ytick.labelsize": SMALL_SIZE,
            "legend.fontsize": SMALL_SIZE,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.minor.width": 0.5,
            "ytick.minor.width": 0.5,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "lines.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.constrained_layout.use": False,
        }
    )


MAX_FIGURE_SIZE_CM = (17.4, 20.0)
"""Cell Press's widest and tallest figure: a full page width, and a page's height
less room for the legend."""
TEXT_SIZE_LIMITS_PT = (6.0, 8.0)
"""Cell Press's smallest and largest text in a figure at its printed size."""
LINE_WIDTH_LIMITS_PT = (0.5, 1.5)
"""Cell Press's thinnest and thickest line."""
FULL_WIDTH_RANGE_CM = (17.2, MAX_FIGURE_SIZE_CM[0])
"""The saved width of a figure at the journal's full page width: from a
millimeter under the page width up to it (the lead, 2026-12-05: "they don't
have to be exactly that wide but it does help")."""
FULL_WIDTH_CM = 17.3
"""The saved width a full-width figure is fitted to
(``panel_layout.fit_full_width``), in the middle of
:data:`FULL_WIDTH_RANGE_CM`."""
FULL_WIDTH_IN = FULL_WIDTH_CM / 2.54
""":data:`FULL_WIDTH_CM` in inches: the width a full-width figure is first
made at, before its saved width is fitted."""


def saved_extent_in(fig: Figure) -> Bbox:
    """The box (in) of everything ``fig`` draws: what
    ``figure_utilities.save_figure`` crops it to, before the saving margin.
    The figure is drawn."""
    fig.draw_without_rendering()
    return fig.get_tightbbox()


def saved_size_cm(fig: Figure) -> tuple[float, float]:
    """The width and height (cm) of ``fig`` as ``figure_utilities.save_figure``
    saves it: cropped to what it draws (:func:`saved_extent_in`), with the
    saving margin. The figure is drawn."""
    saved = saved_extent_in(fig)
    margin = 2 * float(plt.rcParams["savefig.pad_inches"])
    return ((saved.width + margin) * 2.54, (saved.height + margin) * 2.54)


def check_journal_limits(fig: Figure) -> None:
    """Stop rather than save a figure outside Cell Press's figure guidelines.

    Checks the size of the figure as it is saved (cropped to what it draws,
    with the saving margin), the size of every text and the width of every
    line, axis spine and tick. Panel letters, fonts and colors are not
    checked here.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The finished figure.

    Raises
    ------
    ValueError
        If the saved figure is wider or taller than :data:`MAX_FIGURE_SIZE_CM`,
        a text is outside :data:`TEXT_SIZE_LIMITS_PT`, or a line is outside
        :data:`LINE_WIDTH_LIMITS_PT`.
    """
    _check_saved_figure(fig, full_width=False)


def check_full_width(fig: Figure) -> None:
    """Stop rather than save a full-width figure outside Cell Press's figure
    guidelines (:func:`check_journal_limits`) or whose saved width is not
    within :data:`FULL_WIDTH_RANGE_CM`, both from one measurement of its saved
    size.

    Raises
    ------
    ValueError
        Naming each problem, the saved width among them.
    """
    _check_saved_figure(fig, full_width=True)


def _check_saved_figure(fig: Figure, full_width: bool) -> None:
    """:func:`check_journal_limits`, and with ``full_width`` the full width
    (:func:`check_full_width`), from one measurement of the saved size. A
    presentation render (``presentation_style.presentation_scale``, a figure
    drawn for a talk, never saved under ``paper/``) is not held to them."""
    if presentation_scale() is not None:
        warnings.warn(
            "A presentation render: the journal's limits are not checked.",
            stacklevel=3,
        )
        return
    problems = []

    size_cm = saved_size_cm(fig)
    if size_cm[0] > MAX_FIGURE_SIZE_CM[0] or size_cm[1] > MAX_FIGURE_SIZE_CM[1]:
        problems.append(
            f"saved size {size_cm[0]:.2f} x {size_cm[1]:.2f} cm is over "
            f"{MAX_FIGURE_SIZE_CM[0]} x {MAX_FIGURE_SIZE_CM[1]} cm"
        )

    low, high = TEXT_SIZE_LIMITS_PT
    for text in fig.findobj(Text):
        if text.get_visible() and text.get_text().strip():
            if not low <= text.get_fontsize() <= high:
                problems.append(
                    f"text {text.get_text()!r} is {text.get_fontsize():g} pt"
                )

    low, high = LINE_WIDTH_LIMITS_PT
    widths: list[tuple[str, float]] = []
    for line in fig.findobj(Line2D):
        drawn = line.get_linestyle() not in ("None", "", " ")
        if line.get_visible() and drawn and np.size(line.get_xdata()):
            widths.append((f"line {line.get_label()!r}", line.get_linewidth()))
    for collection in fig.findobj(LineCollection):
        if collection.get_visible() and len(collection.get_segments()):
            widths += [
                ("line collection", float(width))
                for width in np.atleast_1d(collection.get_linewidths())
            ]
    for ax in fig.axes:
        widths += [
            (f"{name} spine", spine.get_linewidth())
            for name, spine in ax.spines.items()
            if spine.get_visible()
        ]
    problems += [
        f"{what} is {width:g} pt wide"
        for what, width in widths
        if width > 0 and not low <= width <= high
    ]

    if (
        full_width
        and not FULL_WIDTH_RANGE_CM[0] <= size_cm[0] <= FULL_WIDTH_RANGE_CM[1]
    ):
        problems.append(
            f"saved width {size_cm[0]:.2f} cm is not the journal's full width "
            f"({FULL_WIDTH_RANGE_CM[0]} to {FULL_WIDTH_RANGE_CM[1]} cm)"
        )
    if problems:
        raise ValueError(
            "The figure is outside Cell Press's figure guidelines: "
            + "; ".join(sorted(set(problems)))
        )


def drawn_extent(fig: Figure, axes: Sequence[Axes]) -> Bbox:
    """Bounding box of everything ``axes`` draw (labels included), in figure fractions."""
    return Bbox.union([ax.get_tightbbox() for ax in axes]).transformed(
        fig.transFigure.inverted()
    )


def drawn_texts(fig: Figure) -> list[Text]:
    """The text artists a draw of ``fig`` paints, in drawing order.

    Not every text a figure holds is drawn: a tick label whose tick lies outside
    the view is not. This draws the figure and keeps each text whose own draw
    is called and paints something: visible, not blank, at a finite place. The
    texts are recorded where ``Text.draw`` runs, not where the renderer is
    handed a string, because a text with a line break is handed over line by
    line without its artist.
    """
    renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
    drawn: dict[int, Text] = {}
    draw = Text.draw

    def record(text: Text, renderer: Any) -> None:
        draw(text, renderer)
        if text.get_visible() and text.get_text().strip():
            if np.all(np.isfinite(text.get_window_extent(renderer).extents)):
                drawn.setdefault(id(text), text)

    Text.draw = record  # type: ignore[method-assign]
    try:
        fig.draw(renderer)
    finally:
        Text.draw = draw  # type: ignore[method-assign]
    return list(drawn.values())


def _line_outlines(text: Text) -> list[np.ndarray]:
    """The four corners of each line's own rectangle, in display pixels.

    Each line is the rectangle ``Text.draw`` paints it in (from matplotlib's
    layout of the text, ``Text._get_layout``): its width, its height with the
    room below the baseline, turned by the text's angle. The lines of a text
    together fill its window extent; a slanted text's lines are slanted, not
    the upright box around them, and the empty corners beside a short line of
    a text of several lines are no part of it. An empty line (zero width)
    draws nothing and gives no rectangle. Corners in the order bottom-left,
    bottom-right, top-right, top-left of the line.
    """
    renderer = text.figure.canvas.get_renderer()  # type: ignore[union-attr]
    _, lines, descent = text._get_layout(renderer)  # type: ignore[attr-defined]
    x, y = text._get_xy_display()  # type: ignore[attr-defined]
    angle = np.deg2rad(text.get_rotation())
    along = np.array([np.cos(angle), np.sin(angle)])
    up = np.array([-np.sin(angle), np.cos(angle)])
    outlines = []
    for _, (width, height), dx, dy in lines:
        if width == 0:
            continue
        corner = np.array([x + dx, y + dy]) - descent * up  # bottom left
        outlines.append(
            np.array(
                [
                    corner,
                    corner + width * along,
                    corner + width * along + height * up,
                    corner + height * up,
                ]
            )
        )
    return outlines


def _separations(first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
    """How far apart two lines' rectangles (:func:`_line_outlines`) lie along
    their lines and across them, in their units: the widest separation along
    the normals of the rectangles' ends (along a line of text) and of their
    tops and bottoms (across the lines); negative when they overlap that way."""
    along, across = [], []
    for corners in (first, second):
        for k, side in enumerate(np.roll(corners, -1, axis=0) - corners):
            normal = np.array([-side[1], side[0]]) / np.hypot(*side)
            a, b = first @ normal, second @ normal
            # sides 0 and 2 run along the line: their normals cross the lines
            (across if k % 2 == 0 else along).append(
                max(a.min(), b.min()) - min(a.max(), b.max())
            )
    return float(max(along)), float(max(across))


TEXT_OVERLAP_PT = 0.5
"""Two texts overlap when their rectangles do by more than this, in points: a
text's rectangle has a little room around its letters. Texts one above the
other, and texts laid out together on purpose, are held to this only
(:func:`crowded_texts`)."""
TEXT_GAP_PT = 2.0
"""The least room between two texts side by side on a line, in points
(:func:`crowded_texts`): about a space between words at the figures' 6 pt
(1.9 pt in DejaVu Sans, 1.7 pt in Arial). A text's rectangle ends at its
first and last letters, so two texts closer than a space read as one phrase
(Figure 2b's titles "No SWR, trajectory" and "No SWR, stationary" did at
1.8 pt)."""
NUMBER_GAP_PT = 0.5
"""The least room between two numbers side by side, such as tick labels, in
points (:func:`crowded_texts`): a number is read on its own, so it needs no
space between words, but two numbers that nearly touch read as one
("0.3×1×")."""
PANEL_LETTER_GID = "panel letter"
"""The ``gid`` of a panel letter (``panel_layout.place_letters``), whose
distance from its panel is set by convention 10."""


class TextGap(NamedTuple):
    """Two drawn texts and the room between their rectangles."""

    first: Text
    second: Text
    gap_pt: float
    """Points; negative when the rectangles overlap."""


def _layout_groups(fig: Figure) -> dict[int, int]:
    """By text, the legend or packed box (an ``OffsetBox`` tree) that lays it
    out, as one number per legend or box: such a layout spaces its own
    texts."""
    groups: dict[int, int] = {}
    boxes = fig.findobj(
        lambda a: isinstance(a, (Legend, AnchoredOffsetbox, AnnotationBbox))
    )
    for box in boxes:
        for text in box.findobj(Text):
            groups.setdefault(id(text), id(box))
    return groups


_NUMBER = re.compile(r"[-\u2212+]?[\d.,]+\s*[%\u00d7]?")
"""A text that is a number, as a tick label is (``\u2212`` is the minus sign
matplotlib draws)."""


def crowded_texts(fig: Figure, strict: bool = True) -> list[TextGap]:
    """Each pair of drawn texts of ``fig`` that run into each other.

    Each line of a text is its own rectangle (:func:`_line_outlines`). Two
    lines side by side (their rectangles overlapping, by more than
    :data:`TEXT_OVERLAP_PT`, across the lines) need :data:`TEXT_GAP_PT`
    between them along the line, or they read as one phrase; two numbers (tick
    labels), which are read one by one, need :data:`NUMBER_GAP_PT`. Lines one above
    the other need only not overlap (by more than :data:`TEXT_OVERLAP_PT`): a
    rectangle already holds the room above and below its letters. So do texts
    that are close on purpose: two texts of one legend or one packed box
    (``HPacker`` words of one label), and a panel letter (its distance from its
    panel is convention 10's).

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The finished figure; it is drawn.
    strict : bool, optional
        False: the check before 2026-12-05, for the figures whose labels are
        not yet apart (Figure 7, Supplementary Figure S2): texts of one line
        only, held only to not overlapping (by more than
        :data:`TEXT_OVERLAP_PT`).

    Returns
    -------
    gaps : list of TextGap
        The two texts of each pair, in drawing order, and the least room
        between two of their lines (along the line for lines side by side).
    """
    texts = [text for text in drawn_texts(fig) if strict or "\n" not in text.get_text()]
    groups = _layout_groups(fig)
    outlines = [_line_outlines(text) for text in texts]
    pt = fig.dpi / 72.0
    # Only texts whose upright boxes come within the gap can be crowded.
    corners = [np.concatenate(lines) for lines in outlines]
    low = np.array([c.min(axis=0) for c in corners]).reshape(-1, 2)
    high = np.array([c.max(axis=0) for c in corners]).reshape(-1, 2)
    reach = TEXT_GAP_PT * pt
    near = np.all(
        (low[:, None] - reach < high[None]) & (low[None] - reach < high[:, None]),
        axis=-1,
    )
    gaps = []
    for i, j in zip(*np.nonzero(np.triu(near, k=1)), strict=True):
        first, second = texts[i], texts[j]
        if (
            not strict
            or groups.get(id(first), -1) == groups.get(id(second), -2)
            or PANEL_LETTER_GID in (first.get_gid(), second.get_gid())
        ):
            least = -TEXT_OVERLAP_PT  # close on purpose: only no overlap
        elif _NUMBER.fullmatch(first.get_text()) and _NUMBER.fullmatch(
            second.get_text()
        ):
            least = NUMBER_GAP_PT
        else:
            least = TEXT_GAP_PT
        crowded = []
        for a in outlines[i]:
            for b in outlines[j]:
                along, across = (s / pt for s in _separations(a, b))
                if max(along, across) < -TEXT_OVERLAP_PT or (
                    across < -TEXT_OVERLAP_PT and along < least
                ):
                    crowded.append(max(along, across))
        if crowded:
            gaps.append(TextGap(first, second, min(crowded)))
    return gaps


def _data_lines(ax: Axes) -> list[Line2D]:
    """The drawn lines of ``ax`` that are data: lines placed in its data
    coordinates, not reference lines across the axes (``axhline``,
    ``axvline``), spines, grid lines or ticks."""
    return [
        line
        for line in ax.lines
        if line.get_visible()
        and line.get_linestyle() not in ("None", "", " ")
        and line.get_transform() == ax.transData
    ]


def _glyphs(text: Text) -> list[Path]:
    """The outlines of the letters of each line of ``text``, in display
    pixels, where ``Text.draw`` paints them (``Text._get_layout``)."""
    renderer = text.figure.canvas.get_renderer()  # type: ignore[union-attr]
    _, lines, _ = text._get_layout(renderer)  # type: ignore[attr-defined]
    x, y = text._get_xy_display()  # type: ignore[attr-defined]
    scale = text.figure.dpi / 72.0  # type: ignore[union-attr]
    return [
        Affine2D()
        .scale(scale)
        .rotate_deg(text.get_rotation())
        .translate(x + dx, y + dy)
        .transform_path(TextPath((0, 0), line, prop=text.get_fontproperties()))
        for line, _, dx, dy in lines
        if line.strip()
    ]


def texts_on_lines(fig: Figure) -> list[tuple[Text, Line2D]]:
    """Each text of an axes (its notes and its legend's entries) whose letters
    a data line of the same axes (:func:`_data_lines`) crosses, inside the
    axes' frame, where the line is drawn.

    The line is tested against the outlines of the letters themselves
    (:func:`_glyphs`), not the text's rectangle, whose room above short
    letters and below the baseline a curve may pass through untouched.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The finished figure; it is drawn.

    Returns
    -------
    pairs : list of (Text, Line2D)
    """
    drawn = {id(text) for text in drawn_texts(fig)}
    pairs = []
    for ax in fig.axes:
        paths = [
            (line, line.get_transform().transform_path(line.get_path()))
            for line in _data_lines(ax)
        ]
        legend = ax.get_legend()
        texts = [*ax.texts, *(legend.get_texts() if legend is not None else [])]
        frame = ax.get_window_extent()
        for text in texts:
            inside = Bbox.intersection(text.get_window_extent(), frame)
            if id(text) not in drawn or inside is None:
                continue
            glyphs = _glyphs(text)
            pairs += [
                (text, line)
                for line, path in paths
                if path.intersects_bbox(inside, filled=False)
                and any(glyph.intersects_path(path, filled=False) for glyph in glyphs)
            ]
    return pairs


def overlapping_panels(
    fig: Figure, panels: Mapping[str, Sequence[Axes]]
) -> list[tuple[str, str]]:
    """Each pair of panels whose drawings (labels included) overlap.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The finished figure, already drawn.
    panels : Mapping[str, Sequence[Axes]]
        Each panel's name and its axes.

    Returns
    -------
    pairs : list of (str, str)
        The names of each pair whose :func:`drawn_extent` boxes overlap.
    """
    extents = {name: drawn_extent(fig, axes) for name, axes in panels.items()}
    names = list(extents)
    return [
        (names[i], names[j])
        for i in range(len(names))
        for j in range(i + 1, len(names))
        if extents[names[i]].overlaps(extents[names[j]])
    ]


def _panel_of(text: Text, panels: Mapping[str, Sequence[Axes]]) -> str:
    """The panel a text belongs to: the one holding the axes that draw it (its
    tick labels and axis labels included); else the nearest panel letter above
    and left of it (a letter heads its panel's top left); else the panel whose
    drawing lies nearest it."""
    owner = text.axes or next(
        (
            ax
            for ax in text.figure.axes  # type: ignore[union-attr]
            if any(drawn is text for drawn in ax.findobj(Text))
        ),
        None,
    )
    for name, axes in panels.items():
        if owner is not None and owner in axes:
            return name
    box = text.get_window_extent()
    x, y = 0.5 * (box.x0 + box.x1), 0.5 * (box.y0 + box.y1)
    letters = [
        (np.hypot(x - letter.x0, letter.y0 - y), other.get_text())
        for other in text.figure.texts  # type: ignore[union-attr]
        if other.get_gid() == PANEL_LETTER_GID
        for letter in [other.get_window_extent()]
        if letter.x0 <= x and letter.y0 >= y
    ]
    if letters:
        return min(letters)[1]

    def distance(axes: Sequence[Axes]) -> float:
        drawn = Bbox.union([ax.get_tightbbox() for ax in axes])
        return float(
            np.hypot(
                max(drawn.x0 - x, 0.0, x - drawn.x1),
                max(drawn.y0 - y, 0.0, y - drawn.y1),
            )
        )

    return min(panels, key=lambda name: distance(panels[name]))


def check_placement(
    fig: Figure, panels: Mapping[str, Sequence[Axes]], strict: bool = True
) -> None:
    """Stop rather than save a figure in which a text runs into another
    (:func:`crowded_texts`) or a panel's drawing into another panel's, and
    warn of each text whose letters a data line of its axes crosses
    (:func:`texts_on_lines`). The figure is left drawn.

    A line through a label is warned of, not refused: a label inside dense
    data (Figure 5b's "even") may have no place off every line, and moving it
    out of the data is a choice of design, not of spacing.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The finished figure.
    panels : Mapping[str, Sequence[Axes]]
        Each panel's name and its axes.
    strict : bool, optional
        False keeps the check before 2026-12-05 (``crowded_texts``' ``strict``,
        no warning of lines), for the figures whose labels are not yet apart.

    Raises
    ------
    ValueError
        Naming each pair of crowded texts with the panel each belongs to and
        the room between them (pt), and each pair of overlapping panels
        (:func:`overlapping_panels`).

    Warns
    -----
    UserWarning
        Naming each text a data line crosses and its panel.
    """

    if presentation_scale() is not None:
        # The lead's decision of 2026-12-07, for the presentation mode only: a
        # panel shown alone on a slide is checked alone. The figure's panels are
        # saved one by one with the others hidden, and each is checked there
        # (``panel_export``, ``crowded_texts`` on that panel's artists).
        return

    def where(text: Text) -> str:
        return f"panel {_panel_of(text, panels)}" if panels else "no panel"

    problems = []
    for gap in crowded_texts(fig, strict):
        first, second = where(gap.first), where(gap.second)
        places = first if first == second else f"{first}, {second}"
        problems.append(
            f"the texts {gap.first.get_text()!r} and {gap.second.get_text()!r} "
            f"({places}) are {gap.gap_pt:.1f} pt apart"
        )
    problems += [
        f"panels {first} and {second} overlap"
        for first, second in overlapping_panels(fig, panels)
    ]
    if problems:
        raise ValueError(
            "The figure's parts run into each other: " + "; ".join(problems)
        )
    if strict:
        crossed = {id(text): text for text, _ in texts_on_lines(fig)}
        if crossed:
            warnings.warn(
                "A data line crosses the letters of: "
                + "; ".join(
                    f"{text.get_text()!r} ({where(text)})" for text in crossed.values()
                ),
                stacklevel=2,
            )


DRAFT_MARK_GAP_PT = 4.0
"""The gap (pt) between the lowest point a figure draws and the top of its
draft mark (:func:`draw_draft_mark`)."""
DRAFT_MARK_COLOR = "0.5"
"""The draft mark's gray."""


def draft_note(n_epochs: int) -> str:
    """The sentence a draft render carries and records: its event inputs were
    made before the canonical tables' rebuild, and it reads the epoch
    register's ``n_epochs`` analyzed epochs of them."""
    return (
        "Draft: event inputs made before the table rebuild "
        f"(the {n_epochs} analyzed epochs)"
    )


def draw_draft_mark(fig: Figure, note: str) -> Text:
    """Write ``note`` small and gray under everything ``fig`` draws, centered,
    :data:`DRAFT_MARK_GAP_PT` below its lowest point: inside the saved page
    (which is cropped to what the figure draws) and off the panels. Call it
    last.

    Returns
    -------
    matplotlib.text.Text
        The mark, ``gid`` ``"draft mark"``.
    """
    fig.draw_without_rendering()
    lowest = fig.get_tightbbox().y0 / fig.get_figheight()
    return fig.text(
        0.5,
        lowest - DRAFT_MARK_GAP_PT / 72 / fig.get_figheight(),
        note,
        ha="center",
        va="top",
        fontsize=SMALL_SIZE,
        color=DRAFT_MARK_COLOR,
        gid="draft mark",
    )
