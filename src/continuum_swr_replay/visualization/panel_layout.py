"""Where the panels of a multi-panel figure and their letters sit.

A figure states its layout once, as rows of panels, each panel with the left
and right edges it spans (:func:`panel_spans`); the panels' axes are fitted
between those edges (:func:`fit_panel`), and the letters' rows and columns
follow from the same rows (:func:`letter_layout`, :func:`place_letters`).

The letters follow convention 10 of ``docs/development.md``: the letters of a
row sit at one height, their bottom edge :data:`LETTER_GAP_PT` above the
highest of the row's drawn tops, and the letters of a column at one left edge,
:data:`LETTER_LEFT_PT` left of the leftmost of the column's drawn extents, the
same distances in points in every figure. Every extent is measured on the drawn figure (``drawn_extent``), so
the figure must be drawn (``fig.draw_without_rendering()``) before a letter is
placed.

The small placement helpers the panels share are here too: :func:`shift_text`
moves a text sideways by points, :func:`draw_heading` and
:func:`center_heading` put a heading over a panel (Figure 2j and k), and
:data:`TICK_LABEL_SHIFT_PT` and :data:`STACKED_YLABEL_Y` are two distances
several panels use.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal
from weakref import WeakKeyDictionary

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.text import Annotation, Text
from matplotlib.transforms import Bbox, ScaledTranslation

from continuum_swr_replay.visualization.publication_style import (
    FULL_WIDTH_IN,
    PANEL_LETTER_GID,
    PANEL_LETTER_SIZE,
    SMALL_SIZE,
    drawn_extent,
    saved_extent_in,
)

__all__ = [
    "LETTERED_PANELS",
    "PANEL_EXAMPLES",
    "add_panel_axes",
    "add_panel_examples",
    "FIT_PASSES",
    "FIT_TOLERANCE_PT",
    "WIDTH_FIT_PASSES",
    "WIDTH_FIT_TOLERANCE_IN",
    "fit_full_width",
    "LETTER_GAP_PT",
    "LETTER_LEFT_PT",
    "fit_panel",
    "letter_layout",
    "panel_spans",
    "place_letters",
]

FIT_PASSES = 30
"""The most passes :func:`fit_panel` makes: what a panel draws beside its
frames can change as the frames move, so the frames settle over a few passes.
A label placed in its axes' coordinates can halve the remaining movement in
each pass, and how far the first pass is off depends on the font (the
supplement of Figure 2 needs 7 passes in Arial and 11 in DejaVu Sans, the
font of a machine without Arial), so the limit leaves room."""
FIT_TOLERANCE_PT = 0.01
"""The frames have settled when no frame edge moves by more than this in a
pass, in points."""

Edge = str | float
"""A panel's left or right edge in a layout: a column's name or a figure
fraction."""


def panel_spans(
    rows: Sequence[Sequence[tuple[str, Edge, Edge]]],
    edges: Mapping[str, float],
    gap: float = 0.0,
) -> dict[str, tuple[float, float]]:
    """Each panel's left and right edges, from a layout's rows.

    A row is its panels left to right, each ``(panel, left, right)``. A named
    left edge is that column's edge; a named right edge is ``gap`` before that
    column's edge, so the panel ends a gap before the panel that starts there;
    a number is the edge itself.

    Parameters
    ----------
    rows : sequence of sequence of (str, str or float, str or float)
    edges : Mapping[str, float]
        Each column's left edge (figure width).
    gap : float, optional
        Figure width.

    Returns
    -------
    dict[str, tuple[float, float]]
        Each panel's left and right edges (figure width), in the layout's order.
    """

    def edge(value: Edge, before: float) -> float:
        return edges[value] - before if isinstance(value, str) else float(value)

    return {
        panel: (edge(left, 0.0), edge(right, gap))
        for row in rows
        for panel, left, right in row
    }


def letter_layout(
    rows: Sequence[Sequence[tuple[str, Edge, Edge]]], letters: Mapping[str, str]
) -> tuple[list[str], dict[Edge, str]]:
    """The letters' rows and columns, from a layout's rows (:func:`panel_spans`).

    Parameters
    ----------
    rows : sequence of sequence of (str, str or float, str or float)
    letters : Mapping[str, str]
        Each panel's letter.

    Returns
    -------
    rows : list of str
        The letters of each row, left to right.
    columns : dict
        By left edge, the letters of the panels that start there, top to bottom.
    """
    columns: dict[Edge, str] = {}
    for row in rows:
        for panel, left, _ in row:
            columns[left] = columns.get(left, "") + letters[panel]
    return ["".join(letters[panel] for panel, _, _ in row) for row in rows], columns


def _beside_frame(ax: Axes, renderer: Any) -> tuple[float, float]:
    """How far what ``ax`` draws reaches left and right of its frame, in display
    pixels.

    Its axes (tick labels and labels) and every other artist it holds count,
    except what sits wholly above the frame (titles, headings, keys), which may
    reach over the space between panels.
    """
    frame = ax.get_window_extent(renderer)
    boxes = [frame]
    if ax.axison:
        boxes += [axis.get_tightbbox(renderer) for axis in (ax.xaxis, ax.yaxis)]
    for artist in ax.get_default_bbox_extra_artists():
        box = artist.get_tightbbox(renderer)
        if box is not None and box.width > 0 and box.height > 0 and box.y0 < frame.y1:
            boxes.append(box)
    drawn = Bbox.union([box for box in boxes if box is not None])
    return frame.x0 - drawn.x0, drawn.x1 - frame.x1


def fit_panel(
    fig: Figure,
    columns: Sequence[Sequence[Axes]],
    left: float,
    right: float,
    *,
    weights: Sequence[float] | None = None,
    gap: float = 0.0,
    between: Literal["frames", "drawings"] = "frames",
) -> None:
    """Place a panel's columns of axes so that what they draw spans ``left``
    to ``right``.

    The columns stand side by side, left to right; the axes of a column share
    its frame's left edge and width, and keep their heights. Each column takes
    the room its axes draw beside their frames (their tick labels, axis labels
    and the texts beside them, not the titles and keys above them), measured on
    the drawn figure, and the frames share the rest in proportion to
    ``weights``. Between two columns is ``gap``: with ``between="frames"`` a
    share of the frames' mean width (as matplotlib's ``wspace``), from one
    frame to the next, the inner columns' labels sitting in it; with
    ``between="drawings"`` a figure width, from one column's drawing to the
    next's. What a column draws can change as its frame moves (a label placed
    in its axes' coordinates), so the frames are placed again until no edge
    moves by more than :data:`FIT_TOLERANCE_PT`, at most :data:`FIT_PASSES`
    times.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    columns : sequence of sequence of Axes
        The panel's columns, left to right, each its axes.
    left, right : float
        Where the panel's drawing starts and ends (figure width).
    weights : sequence of float, optional
        The frames' widths, in proportion; equal when not given.
    gap : float, optional
    between : {"frames", "drawings"}, optional

    Raises
    ------
    ValueError
        If the frames have not settled after :data:`FIT_PASSES` passes.
    """
    weights = [1.0] * len(columns) if weights is None else list(weights)
    share = [weight / sum(weights) for weight in weights]
    n = len(columns)
    figure_width = fig.get_figwidth() * fig.dpi
    tolerance = FIT_TOLERANCE_PT * fig.dpi / 72 / figure_width
    for _ in range(FIT_PASSES):
        fig.draw_without_rendering()
        renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
        pads = [
            [max(pad) / figure_width for pad in zip(*sides, strict=True)]
            for sides in (
                [_beside_frame(ax, renderer) for ax in col] for col in columns
            )
        ]
        if between == "drawings":
            spaces = [
                after + gap + before
                for (_, after), (before, _) in zip(pads, pads[1:], strict=False)
            ]
            frames = right - left - pads[0][0] - pads[-1][1] - sum(spaces)
        else:
            frames = (right - left - pads[0][0] - pads[-1][1]) / (1 + gap * (n - 1) / n)
            spaces = [gap * frames / n] * (n - 1)
        x = left + pads[0][0]
        moved = 0.0
        for k, column in enumerate(columns):
            width = frames * share[k]
            for ax in column:
                box = ax.get_position()
                moved = max(moved, abs(box.x0 - x), abs(box.x1 - (x + width)))
                ax.set_position((x, box.y0, width, box.height))
            x += width + (spaces[k] if k < n - 1 else 0.0)
        if moved <= tolerance:
            return
    raise ValueError(
        f"The panel's frames did not settle in {FIT_PASSES} passes: the last moved "
        f"an edge by {moved * figure_width * 72 / fig.dpi:.3g} pt"
    )


LETTER_GAP_PT = 1.0
"""How far a row's letters stand above the highest of its panels' drawn tops:
from that top to the letters' bottom edge (points), in every figure."""
LETTER_LEFT_PT = 2.0
"""How far a column's letters stand left of the leftmost of its panels' drawn
extents: from that edge to the letters' left edge (points), in every figure."""


LETTERED_PANELS: WeakKeyDictionary[Figure, dict[str, list[Axes]]] = WeakKeyDictionary()
"""By figure, each letter's axes as :func:`place_letters` was given them: the
one record of which axes make each lettered panel, read by
``panel_export`` to save each panel on its own."""


PANEL_EXAMPLES: WeakKeyDictionary[Figure, dict[str, list[list[Axes]]]] = (
    WeakKeyDictionary()
)
"""By figure, the panels that are a row of examples: each example's axes, top
to bottom (``panel_export`` saves each example on its own in a presentation
render)."""


def add_panel_examples(
    fig: Figure, letter: str, examples: Sequence[Sequence[Axes]]
) -> None:
    """Name the lettered panel ``letter`` of ``fig`` a row of examples, each
    its axes top to bottom, the same rows in each (:data:`PANEL_EXAMPLES`).
    Nothing is drawn or moved."""
    PANEL_EXAMPLES.setdefault(fig, {})[letter] = [list(axes) for axes in examples]


def add_panel_axes(fig: Figure, panels: Mapping[str, Sequence[Axes]]) -> None:
    """Add axes to lettered panels of ``fig`` in :data:`LETTERED_PANELS`
    without changing where their letters sit: for a panel whose letter is
    placed by some of its axes only (Figure 2a by its track, 2b by its first
    example), the rest of what it draws. Call it after :func:`place_letters`."""
    for name, axes in panels.items():
        LETTERED_PANELS[fig][name] += [
            ax for ax in axes if ax not in LETTERED_PANELS[fig][name]
        ]


def place_letters(
    fig: Figure,
    panels: Mapping[str, Sequence[Axes]],
    rows: Sequence[str] = (),
    columns: Sequence[str] = (),
    *,
    heights: Mapping[str, Sequence[Axes]] | None = None,
    ceiling: float = 1.0,
) -> dict[str, Text]:
    """Write each panel's letter, aligned by row and by column (convention 10).

    The letters of a row (each string of ``rows``, such as ``"cdef"``) have
    their bottom edge :data:`LETTER_GAP_PT` above the highest of their panels'
    drawn tops; the letters of a column (each string of ``columns``, such as
    ``"dh"``) have their left edge :data:`LETTER_LEFT_PT` left of the leftmost
    of their panels' drawn extents. A letter stays on the page: its top no
    higher than ``ceiling`` (the figure's top), its left edge no further left
    than the figure's left edge. A letter in no row or no column is placed by its own
    panel. The figure must already be drawn.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    panels : Mapping[str, Sequence[Axes]]
        Each letter's axes; the letters are written in this order.
    rows, columns : sequence of str
        The letters that share a height, and the letters that share a left
        edge.
    heights : Mapping[str, Sequence[Axes]], optional
        By letter, which of its panel's axes set its row's height in place of
        the panel's whole drawn extent (none: the panel does not count, as
        when a legend above it would lift the row's letters away from the
        others).
    ceiling : float, optional
        The highest a letter's top may stand (figure height): by default the
        figure's top. A figure at the journal's full height names its highest
        drawn top, so that no letter adds to its height.

    Returns
    -------
    dict[str, matplotlib.text.Text]
        Each letter's text, in the order of ``panels``; ``panels`` is kept in
        :data:`LETTERED_PANELS`.
    """
    LETTERED_PANELS.setdefault(fig, {}).update(
        {name: list(axes) for name, axes in panels.items()}
    )
    heights = heights or {}
    width_in, height_in = fig.get_size_inches()
    gap = LETTER_GAP_PT / 72 / height_in
    left_of = LETTER_LEFT_PT / 72 / width_in
    extents = {name: drawn_extent(fig, axes) for name, axes in panels.items()}
    rows = [*rows, *(name for name in panels if not any(name in r for r in rows))]
    columns = [
        *columns,
        *(name for name in panels if not any(name in c for c in columns)),
    ]
    texts = {
        name: fig.text(
            0.0,
            0.0,
            name,
            fontsize=PANEL_LETTER_SIZE,
            fontweight="bold",
            ha="left",
            va="bottom",
            gid=PANEL_LETTER_GID,
        )
        for name in panels
    }
    renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
    letter_height = max(
        text.get_window_extent(renderer).height for text in texts.values()
    ) / (height_in * fig.dpi)
    for row in rows:
        tops = [
            drawn_extent(fig, axes).y1
            for axes in (heights.get(name, panels[name]) for name in row)
            if len(axes) > 0
        ]
        y = min(max(tops) + gap, ceiling - letter_height)
        for name in row:
            texts[name].set_y(y)
    for column in columns:
        x = max(min(extents[name].x0 for name in column) - left_of, 0.0)
        for name in column:
            texts[name].set_x(x)
    return texts


WIDTH_FIT_PASSES = 12
"""The most passes :func:`fit_full_width` makes; each takes the saved width
most of the way to its target (the panels, not the text, widen)."""
WIDTH_FIT_TOLERANCE_IN = 0.002
"""The saved width is fitted when it is within this of the target (in)."""


def _saved_width_in(fig: Figure) -> float:
    """The width (in) ``fig`` will be saved at once its letters are placed:
    from the leftmost point it draws, less the letters' distance
    (:data:`LETTER_LEFT_PT`; a letter stays on the page), to the rightmost,
    with the saving margin (``publication_style.saved_extent_in``)."""
    box = saved_extent_in(fig)
    left = min(box.x0, max(box.x0 - LETTER_LEFT_PT / 72, 0.0))
    return box.x1 - left + 2 * float(plt.rcParams["savefig.pad_inches"])


def fit_full_width(
    fig: Figure,
    target_in: float = FULL_WIDTH_IN,
    relayout: Callable[[], None] | None = None,
) -> float:
    """Widen or narrow ``fig`` until it will be saved ``target_in`` wide (by
    default the journal's full width, ``publication_style.FULL_WIDTH_IN``).

    The figure's width changes and every axes keeps its place as a share of
    it, so the added width goes to the panels (and their gaps) in proportion,
    and the text keeps its size. Call it after the panels are drawn and
    before the letters are placed (:func:`place_letters`), whose distance it
    counts, and before anything else is placed by the figure's drawn extent
    (the kinds' legend, a draft mark). The height does not change. The figure
    is left drawn at its new width.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    target_in : float, optional
        The saved width (in).
    relayout : callable, optional
        Run after each change of width, before the width is measured again,
        for a figure that places some of its panels by their drawn extents.

    Returns
    -------
    float
        The figure's new width (in).

    Raises
    ------
    ValueError
        If the saved width does not settle within :data:`WIDTH_FIT_PASSES`.
    """
    for _ in range(WIDTH_FIT_PASSES):
        if relayout is not None:
            relayout()
        off = target_in - _saved_width_in(fig)
        if abs(off) <= WIDTH_FIT_TOLERANCE_IN:
            return fig.get_figwidth()
        fig.set_figwidth(fig.get_figwidth() + off)
    raise ValueError(
        f"The figure's saved width did not settle at {target_in:.3f} in within "
        f"{WIDTH_FIT_PASSES} passes."
    )


TICK_LABEL_SHIFT_PT = 1.5
"""How far apart (pt, each) panels h and k move the tick labels of a pair
whose labels would nearly touch."""


HEADING_OFFSET_PT = 10
"""How far above its axes' top a panel's heading sits (points), clear of the
axes' titles."""


def shift_text(text: Text, dx_pt: float) -> None:
    """Move ``text`` ``dx_pt`` points sideways (negative: left), at any width
    of its axes."""
    offset = ScaledTranslation(dx_pt / 72, 0, text.figure.dpi_scale_trans)
    text.set_transform(text.get_transform() + offset)


def draw_heading(ax: Axes, text: str) -> Annotation:
    """A panel's heading, :data:`HEADING_OFFSET_PT` above ``ax``'s top; it is
    centered over the panel once the panel's axes are placed
    (:func:`center_heading`)."""
    return ax.annotate(
        text, (0.0, 1.0), xycoords="axes fraction",
        xytext=(0, HEADING_OFFSET_PT), textcoords="offset points",
        ha="left", va="bottom", fontsize=SMALL_SIZE + 1,
    )  # fmt: skip


def center_heading(heading: Annotation, left: float, right: float) -> None:
    """Center a panel's heading (:func:`draw_heading`) between ``left`` and
    ``right`` (figure coordinates). The heading stays in its axes' coordinates:
    a text in figure coordinates moves when the figure is saved cropped to its
    ink."""
    box = heading.axes.get_position()
    heading.xy = (((left + right) / 2 - box.x0) / box.width, 1.0)
    heading.set_ha("center")


#: Where the y label of the top axis of two stacked axes is centered, as a
#: share of that axis' height: above the middle, clear of the end of the
#: bottom axis' label (panels f and h).
STACKED_YLABEL_Y = 0.62
