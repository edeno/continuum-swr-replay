"""Each panel of a paper figure saved as its own PNG, for a talk.

A figure script given ``--panels-dir DIR`` (:func:`add_panel_options`) saves
the figure as it always does and then, from the same drawn figure, one PNG per
lettered panel into ``DIR`` (:class:`PanelExport`). Without the option nothing
changes.

Which axes make each panel is what the figure gave ``panel_layout.place_letters``
(``panel_layout.LETTERED_PANELS``). Everything else the figure draws is one of
three things (:func:`figure_parts`): a panel letter or the draft mark, which
are never exported; a part several panels share, named by its ``gid`` in the
figure's catalog (the kinds' legend, ``series_figure_standards.KIND_LEGEND_GID``),
saved as its own PNG and listed beside the panels that need it; or an artist
of one panel (a twin axes, a heading drawn on the figure) whose middle lies in
that panel's drawing, saved with it. Anything else stops the export.

A panel is saved alone: every other artist is hidden, the letters among them,
and the file is cropped to what the panel draws (its axes with their labels,
ticks, titles, legends and notes, :func:`drawn_box`) with
:data:`PANEL_PAD_PT` around it. :func:`neighbors_in_crop` checks by geometry
that no other part's drawing reaches into the panel's drawing (so that what
the crop holds of the page is the panel's alone, the others hidden or not),
and :func:`clipped_by_crop` that the panel's drawing lies wholly inside the
crop; either stops the export.

With ``--presentation SCALE`` (``presentation_style``) the figure is drawn for
a talk, and, by the lead's decision of 2026-12-07 for the presentation mode
only, its placement is checked panel by panel: a panel shown alone on a slide
is checked alone. ``publication_style.check_placement`` defers to the export,
which checks each panel's texts with every other artist hidden
(``crowded_texts``) and does not export, but lists (``refused_<label>.json``),
a panel whose own texts collide; a panel may then reach into its neighbor's
room, which its PNG does not show. Each panel is placed on a 13.333 x 7.5 in
slide (``slide_spec``), saved at that size's resolution with the PNG's dpi set
to it, and its sizes there are measured into the manifest with whether it
meets the slide spec; a panel that is a row of examples
(``panel_layout.PANEL_EXAMPLES``) is also saved one example per file. The paper
mode is unchanged.

Names (:func:`file_name`) follow one pattern, lower case but for the ``S`` of
a supplement, ASCII, no spaces, sortable: ``fig03_c_<slug>.png``,
``figS4-p2_b_<slug>.png`` (the page when a figure has more than one),
``fig05_legend_event-kinds.png``. The slugs and the one-sentence descriptions
are the figure's catalog's (``panel_catalog``). ``manifest.csv`` and
``manifest.json`` in ``DIR`` list every file written there, one row each
(:data:`MANIFEST_COLUMNS`); a figure exported again replaces its rows.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import logging
import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.axes._base import _TransformedBoundsLocator
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.transforms import Bbox, offset_copy
from PIL import Image

from continuum_swr_replay import pinned_runs
from continuum_swr_replay.paths import repository_root
from continuum_swr_replay.runs.provenance import described_commit, produced_by
from continuum_swr_replay.visualization.builds import build_steps
from continuum_swr_replay.visualization.direct_labels import (
    DIRECT_LABEL_GID,
    Group,
    every_label,
    groups_of,
    label_groups,
)
from continuum_swr_replay.visualization.panel_catalog import (
    PAGES,
    CatalogPage,
    PanelEntry,
)
from continuum_swr_replay.visualization.panel_layout import (
    LETTERED_PANELS,
    PANEL_EXAMPLES,
)
from continuum_swr_replay.visualization.presentation_style import (
    TEXT_CONTRAST,
    darkened,
    enforce_contrast,
    thicken_lines,
    use_presentation_style,
)
from continuum_swr_replay.visualization.publication_style import (
    PANEL_LETTER_GID,
    crowded_texts,
    drawn_texts,
)
from continuum_swr_replay.visualization.slide_spec import (
    SIZE_KEYS,
    choose_render,
    enlargement,
    measure,
    placement,
    spec_failures,
)

__all__ = [
    "DRAFT_MARK_GID",
    "MANIFEST_COLUMNS",
    "MAX_LONG_SIDE_PX",
    "PANEL_DPI",
    "panel_dpi",
    "PANEL_PAD_PT",
    "FigureParts",
    "PanelExport",
    "PanelRefused",
    "add_panel_options",
    "clipped_by_crop",
    "chosen_factors",
    "collect_slide_panels",
    "drawn_box",
    "figure_parts",
    "file_name",
    "hidden_texts",
    "ink_at_edge",
    "neighbors_in_crop",
    "pins_in_record",
    "read_slide_choices",
    "record_slide_choices",
]

PANEL_DPI = 1600
"""The highest resolution of an exported PNG (dots per inch of the figure as
drawn; ``--panels-dpi``): the smallest panel of the paper's figures, about
1.05 in at its longest side (Supplementary Figure S2c), is then about 1,700 px
long. A panel is saved at this resolution unless that makes its long side
longer than :data:`MAX_LONG_SIDE_PX` (:func:`panel_dpi`)."""
SLIDE_DPI = 300
"""The least resolution of a presentation panel at its placed size on the
slide (its PNG's dpi, by which a slide program inserts it at that size)."""
SLIDE_MIN_PX = {"full": 2400, "half": 1600}
"""The least pixels of a presentation panel: a full panel's width, a half
panel's long side."""
MAX_LONG_SIDE_PX = 4000
"""The longest side of an exported PNG (pixels): a full-width panel (about
6.6 in) at :data:`PANEL_DPI` would be over 10,000 px long and, with an image
in it (a decoded posterior), tens of megabytes; at 4,000 px it is about 600
dpi, twice a 1,920 px wide slide's resolution."""


def panel_dpi(long_side_in: float, highest: float = PANEL_DPI) -> float:
    """The resolution of a panel whose crop is ``long_side_in`` inches at its
    longest side: ``highest``, or less where that would make the PNG longer
    than :data:`MAX_LONG_SIDE_PX`."""
    return min(highest, MAX_LONG_SIDE_PX / long_side_in)


PANEL_PAD_PT = 4.0
"""The white margin around a panel's drawing in its PNG (points): the other
parts are hidden, so the margin is blank even where a neighbor stood; and it
holds the few pixels by which a text drawn at the PNG's resolution can reach
past its extent measured at the figure's."""
DRAFT_MARK_GID = "draft mark"
"""The ``gid`` of the draft mark (``publication_style.draw_draft_mark``),
never exported."""
_NEVER_EXPORTED = (PANEL_LETTER_GID, DRAFT_MARK_GID)

MANIFEST_COLUMNS = (
    "file",
    "figure",
    "page",
    "panel",
    "slug",
    "description",
    "needs",
    "script",
    "git_commit",
    "date",
    "pinned_runs",
    "draft",
    "presentation_scale",
    "presentation_height",
    "dpi",
    "width_px",
    "height_px",
    "placement",
    "enlargement",
    "placed_width_in",
    "placed_height_in",
    *SIZE_KEYS,
    "text_contrast_min",
    "data_contrast_min",
    "meets_slide_spec",
    "fails",
    "direct_labels",
)
"""The manifest's columns: the file; the figure (``"Figure 5"``, ``"Figure
S4"``) and its page (1 for a figure of one page); the panel's letter, or the
shared part's role (``legend``); the slug and the description; the shared
parts' files the panel needs (``;``-separated); the script; the commit of the
render; the date of the export; the pinned runs the figure's record names
(:func:`pins_in_record`, ``;``-separated); whether the render was a draft
(``--draft``); the presentation scale (empty for a paper render) and height
factor (``--presentation-height``, empty when it is the scale); the
resolution and the pixel size; in presentation mode the placement, the
measured sizes and contrasts, whether the panel meets the slide spec and
what misses it, and the names its direct labels show (``direct_labels``)."""


def add_panel_options(parser: argparse.ArgumentParser) -> None:
    """The panel export's options of a figure script: ``--panels-dir``,
    ``--panels-transparent``, ``--panels-dpi`` and ``--presentation``."""
    group = parser.add_argument_group("panels for a talk")
    group.add_argument(
        "--panels-dir",
        type=Path,
        default=None,
        help="Also save each lettered panel as its own PNG, without its letter, "
        "into this folder, with manifest.csv and manifest.json "
        "(default: none is saved).",
    )
    group.add_argument(
        "--panels-transparent",
        action="store_true",
        help="Save the panels' PNGs with a transparent background (default: white).",
    )
    group.add_argument(
        "--panels-dpi",
        type=int,
        default=PANEL_DPI,
        help=f"The panels' highest resolution (default: {PANEL_DPI}; a "
        f"panel's long side is at most {MAX_LONG_SIDE_PX} px).",
    )
    group.add_argument(
        "--presentation",
        type=float,
        default=None,
        metavar="SCALE",
        help="Draw the figure for a talk: every text and line SCALE times "
        "larger relative to the panels (for example 1.3), the journal's limits "
        "not checked. Needs --output-dir outside paper/ "
        "(default: the paper's style).",
    )
    group.add_argument(
        "--presentation-height",
        type=float,
        default=None,
        metavar="HEIGHT",
        help="With --presentation: every figure HEIGHT times taller in place of "
        "SCALE times (for example 1.3 with SCALE 2.0, so that a tall column of "
        "examples, placed by its height on a slide, shows its text larger) "
        "(default: SCALE).",
    )


def drawn_box(artists: Sequence[Artist]) -> Bbox:
    """What ``artists`` draw together, labels included, in display pixels
    (each one's ``get_tightbbox``). An axes' ``get_tightbbox`` leaves out
    the part of an axis label longer than the axis (matplotlib collapses it
    for layout), so each axis' whole extent is added. The figure is drawn."""
    boxes = [artist.get_tightbbox() for artist in artists]
    boxes += [
        axis.get_tightbbox(for_layout_only=False)
        for artist in artists
        if isinstance(artist, Axes) and artist.axison
        for axis in (artist.xaxis, artist.yaxis)
    ]
    return Bbox.union([box for box in boxes if box is not None and box.width > 0])


@dataclass
class FigureParts:
    """What a drawn figure holds, for its panels' export (:func:`figure_parts`)."""

    panels: dict[str, list[Artist]]
    """Each letter's artists: its axes and the figure's artists that belong to
    it."""
    shared: dict[str, Artist]
    """Each shared part, by its ``gid``."""
    hidden: list[Artist] = field(default_factory=list)
    """The letters and the draft mark."""

    def everything(self) -> list[Artist]:
        """Every part, the hidden ones too."""
        return [
            *(a for artists in self.panels.values() for a in artists),
            *self.shared.values(),
            *self.hidden,
        ]


def _figure_artists(fig: Figure) -> list[Artist]:
    """The figure's own visible artists other than its axes."""
    return [
        artist
        for artist in (
            *fig.texts,
            *fig.legends,
            *fig.artists,
            *fig.patches,
            *fig.lines,
            *fig.images,
        )
        if artist.get_visible()
    ]


def figure_parts(fig: Figure, shared_gids: Sequence[str] = ()) -> FigureParts:
    """Sort what ``fig`` draws into its lettered panels, its shared parts (the
    artists whose ``gid`` is one of ``shared_gids``) and the artists never
    exported (the letters and the draft mark). Any other axes or figure
    artist belongs to the panel whose drawing holds its middle. The figure is
    drawn.

    Raises
    ------
    ValueError
        If the figure's letters were not placed by ``place_letters``, or an
        artist belongs to no panel, or to two.
    """
    if fig not in LETTERED_PANELS:
        raise ValueError(
            "The figure has no lettered panels: its letters were not placed by "
            "panel_layout.place_letters."
        )
    fig.draw_without_rendering()
    panels: dict[str, list[Artist]] = {
        letter: list(axes) for letter, axes in LETTERED_PANELS[fig].items()
    }
    lettered = {id(ax) for axes in panels.values() for ax in axes}
    extents = {letter: drawn_box(artists) for letter, artists in panels.items()}
    parts = FigureParts(panels, {})
    others = [ax for ax in fig.axes if id(ax) not in lettered and ax.get_visible()]
    for artist in [*others, *_figure_artists(fig)]:
        gid = artist.get_gid()
        if gid in _NEVER_EXPORTED:
            parts.hidden.append(artist)
            continue
        if gid in shared_gids:
            parts.shared[gid] = artist
            continue
        box = artist.get_tightbbox()
        if box is None or box.width <= 0 or box.height <= 0:
            continue  # draws nothing
        x, y = 0.5 * (box.x0 + box.x1), 0.5 * (box.y0 + box.y1)
        holders = [
            letter for letter, extent in extents.items() if extent.contains(x, y)
        ]
        if len(holders) != 1:
            raise ValueError(
                f"{_describe(artist)} belongs to {len(holders)} panels "
                f"({', '.join(holders) or 'none'}): name it by a gid in the "
                "figure's catalog (panel_catalog) as a shared part"
            )
        panels[holders[0]].append(artist)
    return parts


def _describe(artist: Artist) -> str:
    """An artist's kind, gid and text, for a message."""
    text = getattr(artist, "get_text", lambda: "")()
    label = f" {text!r}" if isinstance(text, str) and text else ""
    return f"the {type(artist).__name__}{label} (gid {artist.get_gid()!r})"


def neighbors_in_crop(crop: Bbox, others: Mapping[str, Bbox]) -> list[str]:
    """The names of the parts of ``others`` whose drawing lies partly inside
    ``crop`` (an overlap of positive area; display pixels)."""
    inside = []
    for name, other in others.items():
        width = min(crop.x1, other.x1) - max(crop.x0, other.x0)
        height = min(crop.y1, other.y1) - max(crop.y0, other.y0)
        if width > 0 and height > 0:
            inside.append(name)
    return inside


def clipped_by_crop(fig: Figure, crop: Bbox, tolerance_px: float = 0.5) -> bool:
    """Whether what ``fig`` draws now (its visible artists) reaches outside
    ``crop`` (display pixels) by more than ``tolerance_px``."""
    fig.draw_without_rendering()
    ink = fig.get_tightbbox().transformed(fig.dpi_scale_trans)
    return bool(
        ink.x0 < crop.x0 - tolerance_px
        or ink.y0 < crop.y0 - tolerance_px
        or ink.x1 > crop.x1 + tolerance_px
        or ink.y1 > crop.y1 + tolerance_px
    )


def ink_at_edge(image: Image.Image, edge_px: int = 2) -> bool:
    """Whether a saved panel has a not fully transparent, not white pixel in
    its outer ``edge_px`` rows and columns: its margin
    (:data:`PANEL_PAD_PT`) is blank unless the crop cut the drawing."""
    pixels = np.asarray(image.convert("RGBA")).astype(int)
    edge = np.concatenate(
        [
            pixels[:edge_px].reshape(-1, 4),
            pixels[-edge_px:].reshape(-1, 4),
            pixels[:, :edge_px].reshape(-1, 4),
            pixels[:, -edge_px:].reshape(-1, 4),
        ]
    )
    return bool(np.any((edge[:, 3] > 0) & (edge[:, :3].min(axis=1) < 250)))


def hidden_texts(fig: Figure, crop: Bbox, tolerance_px: float = 0.5) -> list[str]:
    """The texts ``fig`` draws now (its visible artists) that are not wholly
    shown in ``crop`` (display pixels), each with why: a text reaching
    outside the crop; a clipped text reaching outside its clip box or clip
    path; a text of an axes under the frame of another visible axes drawn
    after it (whose face covers it). :func:`clipped_by_crop` compares only the
    whole drawing with the crop, and ``crowded_texts`` only texts with texts;
    this finds a text cut where it stands, and two numeric tick labels of
    neighboring axes that read as one number."""
    texts = drawn_texts(fig)
    renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
    order = {
        id(ax): k
        for k, ax in enumerate(sorted(fig.axes, key=lambda ax: ax.get_zorder()))
    }
    covers = [
        ax
        for ax in fig.axes
        if ax.get_visible()
        and ax.patch.get_visible()
        and to_rgba(ax.patch.get_facecolor())[3] > 0
    ]

    def outside(box: Bbox, frame: Bbox) -> bool:
        return bool(
            box.x0 < frame.x0 - tolerance_px
            or box.y0 < frame.y0 - tolerance_px
            or box.x1 > frame.x1 + tolerance_px
            or box.y1 > frame.y1 + tolerance_px
        )

    found = []
    for text in texts:
        box = text.get_window_extent(renderer)
        why = []
        if outside(box, crop):
            why.append("outside the crop")
        if text.get_clip_on():
            clip = text.get_clip_box()
            path = text.get_clip_path()
            if path is not None:
                extent = path.get_fully_transformed_path().get_extents()
                clip = extent if clip is None else Bbox.intersection(clip, extent)
            if clip is not None and outside(box, clip):
                why.append("outside its clip box")
        own = text.axes
        if own is not None and id(own) in order:
            for ax in covers:
                width = min(box.x1, ax.bbox.x1) - max(box.x0, ax.bbox.x0)
                height = min(box.y1, ax.bbox.y1) - max(box.y0, ax.bbox.y0)
                if (
                    ax is not own
                    and order[id(ax)] > order[id(own)]
                    and width > tolerance_px
                    and height > tolerance_px
                ):
                    why.append("under a later axes' frame")
                    break
        if why:
            found.append(f"{text.get_text()!r} {' and '.join(why)}")
    found += _numbers_run_together(texts, renderer)
    return found


_NUMBER = re.compile(r"[−-]?\d+([.,]\d+)?[×%]?")


def _numbers_run_together(texts: Sequence[Any], renderer: Any) -> list[str]:
    """Two numeric tick labels on one line, of one axes or of two, closer
    than a digit's width (Figure 6a's "0.5" of one cell and "0" of the next
    read as "0.50"; Supplementary Figure S1c's "10" and "100" of one axis as
    "10100"), and two word tick labels of one axes as close (Figure 5c's
    "SWR" and "Ratio," read as one phrase), in words."""
    owner = {
        id(t): ax
        for text in texts[:1]
        for ax in text.figure.axes
        for t in (*ax.get_xticklabels(), *ax.get_yticklabels())
    }
    # a slanted label's box is not its letters' line (Figure 3d's)
    ticks = [t for t in texts if id(t) in owner and t.get_rotation() % 180 == 0]
    boxes = [t.get_window_extent(renderer) for t in ticks]
    found = []
    for i, (a, box_a) in enumerate(zip(ticks, boxes, strict=True)):
        for b, box_b in zip(ticks[i + 1 :], boxes[i + 1 :], strict=True):
            numbers = all(_NUMBER.fullmatch(t.get_text().strip()) for t in (a, b))
            if not numbers and owner[id(a)] is not owner[id(b)]:
                continue  # words of two axes
            overlap = min(box_a.y1, box_b.y1) - max(box_a.y0, box_b.y0)
            gap = max(box_b.x0 - box_a.x1, box_a.x0 - box_b.x1)
            digit = 0.6 * a.get_fontsize() * a.figure.dpi / 72
            if overlap > 0.5 * min(box_a.height, box_b.height) and gap < digit:
                found.append(
                    f"{a.get_text()!r} and {b.get_text()!r} read as one "
                    + ("number" if numbers else "phrase")
                )
    return found


class PanelRefused(ValueError):
    """A panel the export does not save: a presentation render lists it
    (``refused_<label>.json``), a paper render stops."""


@contextmanager
def _only_visible(
    fig: Figure, keep: Sequence[Artist], every: Sequence[Artist]
) -> Iterator[None]:
    """Hide every artist of ``every`` not in ``keep``, and restore them."""
    kept = {id(artist) for artist in keep}
    hidden = [a for a in every if id(a) not in kept and a.get_visible()]
    for artist in hidden:
        artist.set_visible(False)
    try:
        yield
    finally:
        for artist in hidden:
            artist.set_visible(True)


def file_name(label: str, panel: str, slug: str) -> str:
    """``<label>_<panel>_<slug>.png`` (``fig03_c_event-rate.png``).

    Raises
    ------
    ValueError
        If a part breaks the pattern: the label ``figNN`` or ``figSN`` with
        ``-pN`` for a page, the panel a lower-case letter or a role
        (``legend``, ``colorbar``), the slug lower-case words of ASCII letters
        and digits joined by ``-``.
    """
    name = f"{label}_{panel}_{slug}.png"
    if not (
        re.fullmatch(r"fig(\d\d|S\d)(-p\d)?", label)
        and re.fullmatch(r"[a-z](-\d+of\d+)?|legend|colorbar|key", panel)
        and re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", slug)
    ):
        raise ValueError(f"{name!r} does not follow the panels' name pattern")
    return name


def pins_in_record(record: Mapping[str, Any] | None) -> list[str]:
    """The pins of ``pinned_runs`` whose runs a figure's record names: a pin
    whose run folder (each part of a held-out pin) appears in the record as a
    whole path part or value."""
    if record is None:
        return []
    text = json.dumps(record)

    def named(value: str) -> bool:
        return re.search(rf"(?<![\w.-]){re.escape(value)}(?![\w.-])", text) is not None

    found = []
    for pin in pinned_runs.__all__:
        value = getattr(pinned_runs, pin)
        values = value if isinstance(value, tuple) else (value,)
        if value is not None and all(named(str(v)) for v in values):
            found.append(pin)
    return found


def _figure_title(name: str) -> str:
    """``"Figure 5"`` or ``"Figure S4"`` for a figure's saved name."""
    number = int(re.search(r"figure(\d+)", name).group(1))  # type: ignore[union-attr]
    return f"Figure {'S' if name.startswith('supp_') else ''}{number}"


class PanelExport:
    """A figure script's export of its panels (:func:`add_panel_options`).

    Made from the script's options right after they are read, before the
    figure is drawn: with ``--presentation`` it installs the presentation
    style then. Then :meth:`export` saves each drawn page's panels.

    Parameters
    ----------
    args : argparse.Namespace
        The script's options, with :func:`add_panel_options`' and
        ``output_dir``.
    script : str or Path
        The script's ``__file__``.

    Raises
    ------
    ValueError
        With ``--presentation``, if the figure would be saved under the
        repository's ``paper/``.
    """

    def __init__(self, args: argparse.Namespace, script: str | Path) -> None:
        self.directory: Path | None = args.panels_dir
        self.transparent: bool = args.panels_transparent
        self.dpi: int = args.panels_dpi
        self.script = produced_by(script)
        self.scale: float | None = args.presentation
        self.height: float | None = getattr(args, "presentation_height", None)
        if self.height is not None and self.scale is None:
            raise ValueError("--presentation-height needs --presentation.")
        self.refused: list[dict[str, str]] = []
        self.groups: dict[str, list[Group]] = {}
        """Each panel's groups named by direct labels (presentation mode)."""
        """The panels a presentation render did not export, and why."""
        if self.scale is not None:
            paper = (repository_root() / "paper").resolve()
            output = Path(args.output_dir).resolve()
            if output == paper or paper in output.parents:
                raise ValueError(
                    "A presentation render is not saved under paper/: give "
                    "--output-dir another folder."
                )
            use_presentation_style(self.scale, self.height)

    def export(
        self, fig: Figure, name: str, record: Mapping[str, Any] | None = None
    ) -> list[Path]:
        """Save each panel and shared part of the page ``fig``, saved as
        ``name`` (``"figure05"``, ``"supp_figure04_page2"``), into the panels'
        folder, and its rows in the manifests. ``record`` is the figure's
        record (``figure_utilities.figure_record``): its commit, draft and
        runs go into the manifest. Nothing is done without ``--panels-dir``.

        Returns
        -------
        list of Path
            The files written.

        Raises
        ------
        ValueError
            If the page has no catalog entry or its letters are not the
            catalog's, an artist belongs to no part, another part's drawing
            lies in a crop, or a crop cuts its part's drawing.
        """
        if self.directory is None:
            return []
        self.refused = []
        if name not in PAGES:
            raise ValueError(f"{name} has no entry in panel_catalog.PAGES")
        page = PAGES[name]
        if self.scale is not None:
            self.groups = _label_panels(fig, page)
            thicken_lines(fig, self.scale)
            enforce_contrast(fig)
        parts = figure_parts(fig, list(page.shared))
        _check_catalog(name, page, parts)
        self.directory.mkdir(parents=True, exist_ok=True)
        boxes = {letter: drawn_box(artists) for letter, artists in parts.panels.items()}
        boxes |= {gid: drawn_box([artist]) for gid, artist in parts.shared.items()}
        shared_files = {
            gid: file_name(page.label, entry.role, entry.slug)
            for gid, entry in page.shared.items()
        }
        rows = []
        written = []
        builds: list[dict[str, Any]] = []
        every = [*fig.axes, *_figure_artists(fig), *parts.hidden]
        for key, keep in [
            *parts.panels.items(),
            *((gid, [artist]) for gid, artist in parts.shared.items()),
        ]:
            if key in parts.panels:
                entry = page.panels[key]
                file = file_name(page.label, key, entry.slug)
                needs = [
                    shared_files[g]
                    for g, e in page.shared.items()
                    if key in e.needed_by
                ]
                panel = key
            else:
                entry = page.shared[key]
                file, needs, panel = shared_files[key], [], entry.role
            box = boxes[key]
            others = {other: b for other, b in boxes.items() if other != key}
            if self.scale is not None:
                # presentation mode (the lead's decision of 2026-12-07): the
                # panel is checked alone, its neighbors hidden; a panel whose
                # own texts collide is not exported but listed
                crowded = self._crowded_alone(fig, keep, every)
                if crowded:
                    self.refused.append({"file": file, "collisions": crowded})
                    logging.warning(f"{name}: {file} not exported: {crowded}")
                    continue
                intruders = []
            else:
                intruders = neighbors_in_crop(box, others)
            if intruders:
                raise ValueError(
                    f"{name}: the drawing of {key} runs into the drawing of "
                    + ", ".join(intruders)
                )
            where = getattr(entry, "placement", None)
            try:
                path, extra = self._save(fig, name, keep, every, box, file, where)
            except PanelRefused as refusal:
                if self.scale is None:
                    raise
                self.refused.append({"file": file, "collisions": str(refusal)})
                logging.warning(str(refusal))
                continue
            render = extra.pop("_render")
            if self.scale is not None and key in parts.panels:
                builds += self._save_builds(fig, keep, every, file, entry, render)
            width, height = extra.pop("width_px"), extra.pop("height_px")
            dpi = extra.pop("dpi")
            written.append(path)
            rows.append(
                {
                    "file": file,
                    "figure": _figure_title(name),
                    "page": page.page,
                    "panel": panel,
                    "slug": entry.slug,
                    "description": entry.description
                    + (_kind_counts(page, key, parts) if self.scale else ""),
                    "needs": ";".join(needs),
                    "script": self.script,
                    "git_commit": (record or {}).get("git_commit", described_commit()),
                    "date": datetime.date.today().isoformat(),
                    "pinned_runs": ";".join(pins_in_record(record)),
                    "draft": bool((record or {}).get("draft", False)),
                    "presentation_scale": "" if self.scale is None else self.scale,
                    "presentation_height": self.height or "",
                    "direct_labels": ";".join(LABELED.get((id(fig), key), [])),
                    "dpi": round(dpi),
                    "width_px": width,
                    "height_px": height,
                    **extra,
                }
            )
        if self.scale is not None:
            rows += self._export_examples(fig, name, page, parts, every, record, builds)
            written += [self.directory / row["file"] for row in rows[len(written) :]]
        fig.canvas.draw_idle()
        _write_manifest(self.directory, page.label, rows)
        if self.scale is not None:
            _write_manifest(
                self.directory / "builds", page.label, builds, BUILD_COLUMNS
            )
        if self.scale is not None:
            refused = self.directory / f"refused_{page.label}.json"
            refused.write_text(json.dumps(self.refused, indent=2) + "\n")
        logging.info(f"Saved {len(written)} panels of {name} to {self.directory}")
        return written

    @staticmethod
    def _crowded_alone(
        fig: Figure, keep: Sequence[Artist], every: Sequence[Artist]
    ) -> str:
        """The presentation mode's placement check of one panel: the texts of
        ``keep`` that run into each other (``publication_style.crowded_texts``)
        with every other artist hidden, in words; empty when none do."""
        with _only_visible(fig, keep, every):
            gaps = crowded_texts(fig)
        return "; ".join(
            f"{g.first.get_text()!r} and {g.second.get_text()!r} "
            f"{g.gap_pt:.1f} pt apart"
            for g in gaps
            if PANEL_LETTER_GID not in (g.first.get_gid(), g.second.get_gid())
        )

    def _save(
        self,
        fig: Figure,
        name: str,
        keep: Sequence[Artist],
        every: Sequence[Artist],
        box: Bbox,
        file: str,
        where: str | None,
    ) -> tuple[Path, dict[str, Any]]:
        """Save what ``keep`` draws (its drawn ``box``), every other artist of
        ``every`` hidden, as ``file``, after the crop's checks; return the
        path and the manifest's columns of resolution, size and, for a
        presentation render, placement and measured sizes."""
        crop = box.padded(PANEL_PAD_PT * fig.dpi / 72)
        width_in, height_in = crop.width / fig.dpi, crop.height / fig.dpi
        extra: dict[str, Any] = {}
        placed_dpi = None
        if self.scale is None:
            dpi = panel_dpi(max(width_in, height_in), self.dpi)
        else:
            where = where or placement(width_in, height_in)
            scale = enlargement(width_in, height_in, where)
            placed_w, placed_h = width_in * scale, height_in * scale
            placed_dpi = max(
                SLIDE_DPI,
                SLIDE_MIN_PX[where]
                / (placed_w if where == "full" else max(placed_w, placed_h)),
            )
            dpi = placed_dpi * scale
            extra |= {
                "placement": where,
                "enlargement": round(scale, 3),
                "placed_width_in": round(placed_w, 2),
                "placed_height_in": round(placed_h, 2),
            }
        path = self.directory / file  # type: ignore[operator]
        with _only_visible(fig, keep, every):
            if clipped_by_crop(fig, crop):
                raise ValueError(f"{name}: the crop of {file} cuts its drawing")
            cut = hidden_texts(fig, crop)
            if cut:
                raise PanelRefused(
                    f"{name}: {file} hides part of a text: " + "; ".join(cut)
                )
            if self.scale is not None:
                extra |= measure(fig, keep, extra["enlargement"])
            fig.savefig(
                path,
                dpi=dpi,
                bbox_inches=Bbox(np.asarray(crop.get_points()) / fig.dpi),
                facecolor="none" if self.transparent else "white",
                transparent=self.transparent,
            )
        with Image.open(path) as image:
            image.load()
            if ink_at_edge(image):
                raise ValueError(f"{name}: {file} has ink at its edge: cut")
            extra |= {"width_px": image.size[0], "height_px": image.size[1], "dpi": dpi}
            extra["_render"] = (crop, dpi, placed_dpi, image.size)
            if placed_dpi is not None:
                # inserted on a slide at its placed size
                image.save(path, dpi=(placed_dpi, placed_dpi))
                extra["dpi"] = placed_dpi
        if self.scale is not None:
            failures = spec_failures(extra)
            extra |= {
                "meets_slide_spec": not failures,
                "fails": "; ".join(failures),
            }
        return path, extra

    def _save_builds(
        self,
        fig: Figure,
        keep: Sequence[Artist],
        every: Sequence[Artist],
        file: str,
        entry: PanelEntry,
        render: tuple[Bbox, float, float | None, tuple[int, int]],
    ) -> list[dict[str, Any]]:
        """Save the panel ``file`` in steps (``builds.build_steps``, in the
        order of the catalog's ``build``) into the panels' ``builds/``
        folder, each with the panel's crop, resolution and pixel size (from
        ``render``: the crop, the render's dpi, the placed dpi and the size),
        the last equal to the panel; return their manifest rows."""
        if entry.build == "off":
            return []
        axes = [a for a in keep if isinstance(a, Axes)]
        steps = build_steps(axes, entry.build)
        if len(steps) < 2:
            return []
        crop, dpi, placed_dpi, size = render
        folder = self.directory / "builds"  # type: ignore[operator]
        folder.mkdir(exist_ok=True)
        data = [artist for _, artists in steps for artist in artists]
        rows = []
        with _only_visible(fig, keep, every):
            for artist in data:
                artist.set_visible(False)
            try:
                for k, (words, artists) in enumerate(steps, start=1):
                    for artist in artists:
                        artist.set_visible(True)
                    name = file.replace(".png", f"_build{k}of{len(steps)}.png")
                    fig.savefig(
                        folder / name,
                        dpi=dpi,
                        bbox_inches=Bbox(np.asarray(crop.get_points()) / fig.dpi),
                        facecolor="none" if self.transparent else "white",
                        transparent=self.transparent,
                    )
                    with Image.open(folder / name) as image:
                        image.load()
                        if image.size != size:
                            raise ValueError(
                                f"{name} is {image.size} px, its panel {size}"
                            )
                        if placed_dpi is not None:
                            image.save(folder / name, dpi=(placed_dpi, placed_dpi))
                    rows.append(
                        {
                            "file": name,
                            "panel_file": file,
                            "step": k,
                            "steps": len(steps),
                            "adds": words,
                        }
                    )
            finally:
                for artist in data:
                    artist.set_visible(True)
        return rows

    def _export_examples(
        self,
        fig: Figure,
        name: str,
        page: CatalogPage,
        parts: FigureParts,
        every: Sequence[Artist],
        record: Mapping[str, Any] | None,
        builds: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """One file per example of a panel of examples
        (``panel_layout.PANEL_EXAMPLES``), each with the labels the paper
        shows once for the row made visible on it (:func:`shared_labels`),
        checked alone for crowded texts (``publication_style.crowded_texts``), and
        its build steps (its rows top to bottom) into ``builds``."""
        rows = []
        for letter, columns in PANEL_EXAMPLES.get(fig, {}).items():
            entry = page.panels[letter]
            if len(entry.examples) != len(columns):
                raise ValueError(
                    f"{name}: panel {letter} draws {len(columns)} examples, the "
                    f"catalog names {len(entry.examples)}"
                )
            for k, (column, slug) in enumerate(
                zip(columns, entry.examples, strict=True)
            ):
                file = file_name(page.label, f"{letter}-{k + 1}of{len(columns)}", slug)
                with (
                    shared_labels(columns, k),
                    group_headings(columns, k),
                    _example_labels(
                        column, self.groups.get(letter, []), page.panels[letter]
                    ),
                ):
                    fig.draw_without_rendering()
                    crowded = self._crowded_alone(fig, column, every)
                    if crowded:
                        self.refused.append({"file": file, "collisions": crowded})
                        logging.warning(f"{name}: {file} not exported: {crowded}")
                        continue
                    try:
                        _, extra = self._save(
                            fig, name, column, every, drawn_box(column), file, None
                        )
                        render = extra.pop("_render")
                        # an example's build: its rows top to bottom
                        builds += self._save_builds(
                            fig, column, every, file, replace(entry, build="rows"), render
                        ) if entry.build != "off" else []  # fmt: skip
                    except PanelRefused as refusal:
                        self.refused.append({"file": file, "collisions": str(refusal)})
                        logging.warning(str(refusal))
                        continue
                extra["dpi"] = round(extra["dpi"])
                rows.append(
                    {
                        "file": file,
                        "figure": _figure_title(name),
                        "page": page.page,
                        "panel": f"{letter}-{k + 1}of{len(columns)}",
                        "slug": slug,
                        "description": f"Example {k + 1} of {len(columns)} of panel "
                        f"{letter}: {entry.description}",
                        "needs": "",
                        "script": self.script,
                        "git_commit": (record or {}).get(
                            "git_commit", described_commit()
                        ),
                        "date": datetime.date.today().isoformat(),
                        "pinned_runs": ";".join(pins_in_record(record)),
                        "draft": bool((record or {}).get("draft", False)),
                        "presentation_scale": self.scale,
                        "presentation_height": self.height or "",
                        **extra,
                    }
                )
        return rows


@contextmanager
def shared_labels(columns: Sequence[Sequence[Axes]], k: int) -> Iterator[None]:
    """Show on example ``k`` of a row of examples (``columns``, each the
    example's axes top to bottom, one per row) what the paper shows once for
    the row: each row's y label and y tick labels as the first example's, and
    the x label of the bottom row as the example that has one (a label the
    drawing code placed keeps its place and alignment in its axes), an inset
    key of the first example's axes (a track strip) moved to the example, and
    hide a legend drawn under the example; restored on leaving."""
    undo = []
    first = columns[0]
    for ax, ref in zip(columns[k], first, strict=True):
        if ref.get_ylabel() and not ax.get_ylabel():
            label = ref.yaxis.label
            # the label's own font: a size given anew would be scaled again
            ax.set_ylabel(
                label.get_text(),
                fontproperties=label.get_fontproperties(),
                color=label.get_color(),
                labelpad=ref.yaxis.labelpad,
            )
            # its alignment as the first example's (Figure 2b's labels rise
            # from, center on or hang from their rows' places)
            ax.yaxis.label.set(
                ha=label.get_ha(), va=label.get_va(), rotation=label.get_rotation()
            )
            ax.yaxis.label._multialignment = label._multialignment  # no getter
            if not ref.yaxis._autolabelpos:  # placed by the drawing code
                ax.yaxis.set_label_coords(*label.get_position())
            undo.append(lambda ax=ax: ax.set_ylabel(""))
        for child in list(ref.child_axes) if k else []:
            # an inset key on the first example (Figure 2b's track strip and
            # its position scale) moves to this example, and back
            locator = child.get_axes_locator()
            bounds = getattr(locator, "_bounds", None)
            if bounds is None or not child.get_visible():
                continue
            child.set_axes_locator(_TransformedBoundsLocator(bounds, ax.transAxes))
            ref.child_axes.remove(child)
            ax.child_axes.append(child)

            def back(child=child, ax=ax, ref=ref, locator=locator) -> None:
                ax.child_axes.remove(child)
                ref.child_axes.append(child)
                child.set_axes_locator(locator)

            undo.append(back)
        shown = any(t.get_visible() for t in ref.yaxis.get_ticklabels())
        if shown and ax.yaxis.get_tick_params().get("labelleft") is False:
            ax.tick_params(labelleft=True)
            undo.append(lambda ax=ax: ax.tick_params(labelleft=False))
        words = [t for t in ref.get_yticklabels() if t.get_text()]
        if k and words and not len(ax.get_yticks()) and ax.get_ylim() == ref.get_ylim():
            # rows named once, on the first example (Supplementary Figure
            # S1a's event rows): their names on this example too
            ax.set_yticks(
                ref.get_yticks(), [t.get_text() for t in ref.get_yticklabels()]
            )
            for new, old in zip(
                ax.get_yticklabels(), ref.get_yticklabels(), strict=True
            ):
                new.set_fontproperties(old.get_fontproperties())
                new.set_color(old.get_color())
            tick = ref.yaxis.get_major_ticks()[0]
            ax.tick_params(
                axis="y", length=tick.tick1line.get_markersize(), pad=tick.get_pad()
            )
            undo.append(lambda ax=ax: ax.set_yticks([]))
    # a legend drawn under one example names the lines of all: on a file of
    # one example it would set the file's width; the lines are named on the
    # example itself (direct labels)
    for ax in columns[k]:
        legend = ax.get_legend()
        if legend is not None and legend.get_visible():
            legend.set_visible(False)
            undo.append(lambda legend=legend: legend.set_visible(True))
    bottom = columns[k][-1]
    source = next((c[-1] for c in columns if c[-1].get_xlabel()), None)
    if source is not None and not bottom.get_xlabel():
        label = source.xaxis.label
        bottom.set_xlabel(
            label.get_text(),
            fontproperties=label.get_fontproperties(),
            color=label.get_color(),
        )
        undo.append(lambda: bottom.set_xlabel(""))
    try:
        yield
    finally:
        for step in undo:
            step()


@contextmanager
def group_headings(columns: Sequence[Sequence[Axes]], k: int) -> Iterator[None]:
    """Show on example ``k`` of a row of examples the heading the paper draws
    once over a run of examples (a text and its rule above the top axes,
    wider than one example: Supplementary Figure S1a's "Both detectors
    report"), over this example alone, the rule as wide as its axes, at the
    heights the paper gives them; restored on leaving."""
    top = columns[k][0]
    fig = top.figure
    renderer = fig.canvas.get_renderer()  # type: ignore[union-attr]
    points = 72 / fig.dpi  # type: ignore[union-attr]
    middle = 0.5 * (top.bbox.x0 + top.bbox.x1)
    added: list[Artist] = []
    hidden: list[Artist] = []
    for column in columns:
        ref = column[0]
        boxes = {
            id(a): a.get_window_extent(renderer)
            for a in [*ref.texts, *ref.lines]
            if a.get_visible() and a.get_transform() != ref.transData
        }
        # a rule over several examples, above the axes, over this example
        rules = [
            line
            for line in ref.lines
            if id(line) in boxes
            and boxes[id(line)].width > 1.5 * ref.bbox.width
            and boxes[id(line)].y0 >= ref.bbox.y1
            and boxes[id(line)].x0 <= middle <= boxes[id(line)].x1
        ]
        for rule in rules:
            box = boxes[id(rule)]
            # the heading above the rule, centered over it
            headings = [
                t
                for t in ref.texts
                if id(t) in boxes
                and boxes[id(t)].y0 >= box.y0
                and box.x0 <= 0.5 * (boxes[id(t)].x0 + boxes[id(t)].x1) <= box.x1
                and abs(0.5 * (boxes[id(t)].x0 + boxes[id(t)].x1) - 0.5 * (box.x0 + box.x1))
                < 0.1 * box.width
            ]  # fmt: skip
            for artist in [rule, *headings]:
                b = boxes[id(artist)]
                above = (0.5 * (b.y0 + b.y1) - top.bbox.y1) * points
                place = offset_copy(top.transAxes, fig=fig, y=above, units="points")
                if isinstance(artist, Text):
                    added.append(
                        top.text(
                            0.5,
                            1.0,
                            artist.get_text(),
                            transform=place,
                            fontproperties=artist.get_fontproperties(),
                            color=artist.get_color(),
                            ha="center",
                            va="center",
                        )
                    )
                else:
                    added += top.plot(
                        [0, 1],
                        [1.0, 1.0],
                        transform=place,
                        color=artist.get_color(),
                        linewidth=artist.get_linewidth(),
                        clip_on=False,
                    )
                if ref is top:
                    artist.set_visible(False)
                    hidden.append(artist)
    try:
        yield
    finally:
        for artist in added:
            artist.remove()
        for artist in hidden:
            artist.set_visible(True)


def _label_panels(fig: Figure, page: CatalogPage) -> dict[str, list[Group]]:
    """Name each panel's groups on the panel (``direct_labels``), in place of
    the legends that tell them apart: the kinds' legend a panel needs and
    its axes' legends, which are hidden (a catalog entry's ``labels`` turns
    this off or places a label by hand). Returns each panel's groups."""
    shared = {legend.get_gid(): legend for legend in fig.legends}
    found = {}
    for letter, axes in LETTERED_PANELS[fig].items():
        entry = page.panels[letter]
        if entry.labels == "off":
            continue
        groups = [
            group
            for gid, part in page.shared.items()
            if letter in part.needed_by and gid in shared
            for group in groups_of(shared[gid])
        ]
        for ax in LETTERED_PANELS[fig].get(entry.legend_of or "", []):
            if ax.get_legend() is not None:
                groups += groups_of(ax.get_legend())
        for ax in axes:
            legend = ax.get_legend()
            if legend is not None and legend.get_visible():
                entries = groups_of(legend)
                if all(group.color is None for group in entries):
                    # line styles of every kind (Figure 4b's rewarded and
                    # unrewarded): the legend's sample lines, once above the
                    # cells, read for all of them; a label beside one cell
                    # would read as that cell's
                    continue
                groups += entries
                legend.set_visible(False)
        places = entry.labels if isinstance(entry.labels, Mapping) else None
        labels = label_groups(axes, groups, places, entry.marks, entry.breaks)
        found[letter] = groups
        LABELED[id(fig), letter] = [label.get_text() for label in labels]
    return found


LABELED: dict[tuple[int, str], list[str]] = {}
"""The names each panel's direct labels show, by figure and letter."""


@contextmanager
def _example_labels(
    column: Sequence[Axes], groups: Sequence[Group], entry: PanelEntry
) -> Iterator[None]:
    """On one example's file, its own direct labels: the panel's (placed on
    its rightmost example) hidden, ``groups`` named on this example, darkened
    for text as the figure's texts were; restored on leaving."""
    fig = column[0].figure
    panel = [*every_label(fig.axes), *_marks(fig)]
    for label in panel:
        label.set_visible(False)
    places = entry.labels if isinstance(entry.labels, Mapping) else None
    added = label_groups(column, groups, places, entry.marks, entry.breaks)
    for label in added:
        label.set_color(darkened(label.get_color(), TEXT_CONTRAST))
    marks = [mark for mark in _marks(fig) if mark.get_visible()]
    try:
        yield
    finally:
        for artist in [*added, *marks]:
            artist.remove()
        for label in panel:
            label.set_visible(True)


def _marks(fig: Figure) -> list[Line2D]:
    """The sample marks of ``fig``'s direct labels (``direct_labels``)."""
    return [
        line
        for ax in fig.axes
        for line in ax.lines
        if str(line.get_gid()).startswith(DIRECT_LABEL_GID)
    ]


def _kind_counts(page: CatalogPage, letter: str, parts: FigureParts) -> str:
    """The counts of the shared legends a panel needs (" No SWR (n = 36,710
    events); SWR (n = 29,787 events)."), for its description: a slide names
    the kinds without them."""
    texts = [
        "; ".join(t.get_text() for t in parts.shared[gid].get_texts())
        for gid, part in page.shared.items()
        if letter in part.needed_by
        and gid in parts.shared
        and hasattr(parts.shared[gid], "get_texts")
    ]
    return "".join(f" {text}." for text in texts)


BUILD_COLUMNS = ("file", "panel_file", "step", "steps", "adds")
"""The builds' manifest's columns: the step's file, its panel's file, its
number, the number of steps, and what it adds, in words a speaker could say."""


def _check_catalog(name: str, page: CatalogPage, parts: FigureParts) -> None:
    """Refuse a page whose letters or shared parts are not its catalog's."""
    problems = []
    if set(parts.panels) != set(page.panels):
        problems.append(
            f"letters drawn {sorted(parts.panels)}, in the catalog {sorted(page.panels)}"
        )
    if set(parts.shared) != set(page.shared):
        problems.append(
            f"shared parts drawn {sorted(parts.shared)}, in the catalog "
            f"{sorted(page.shared)}"
        )
    if problems:
        raise ValueError(f"{name}: " + "; ".join(problems))


def _write_manifest(
    directory: Path,
    label: str,
    rows: list[dict[str, Any]],
    columns: Sequence[str] = MANIFEST_COLUMNS,
) -> None:
    """Replace the page's rows (its files start with ``label_``) in
    ``manifest.json`` and ``manifest.csv`` of ``directory``, every row sorted
    by file."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "manifest.json"
    kept = []
    if path.is_file():
        kept = [
            row
            for row in json.loads(path.read_text())
            if not row["file"].startswith(f"{label}_")
        ]
    every = sorted([*kept, *rows], key=lambda row: row["file"])
    path.write_text(json.dumps(every, indent=2) + "\n")
    with open(directory / "manifest.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(every)


SLIDE_CHOICES = Path(__file__).with_name("slide_choices.json")
"""The catalog's record of each slide panel's chosen render: by figure label
(``fig04``) and file, its ``scale`` (``--presentation``), ``height``
(``--presentation-height``, None for the scale) and whether it met the slide
spec there. Written by a full search (:func:`record_slide_choices`); a rerun
draws only the factors it names (:func:`chosen_factors`)."""

Choices = dict[str, dict[str, dict[str, Any]]]


def read_slide_choices(path: Path = SLIDE_CHOICES) -> Choices:
    """The recorded choices (:data:`SLIDE_CHOICES`), empty if none."""
    return json.loads(Path(path).read_text()) if Path(path).is_file() else {}


def _factor(row: Mapping[str, Any]) -> tuple[float, float | None]:
    """A manifest row's or a choice's (scale, height factor)."""
    scale = row.get("presentation_scale", row.get("scale"))
    height = row.get("presentation_height", row.get("height"))
    return float(scale), None if height in (None, "") else float(height)


def chosen_factors(choices: Choices, label: str) -> list[tuple[float, float | None]]:
    """The (scale, height factor) renders of figure ``label`` (``fig04``)
    that its recorded choices use, each once."""
    factors = {_factor(choice) for choice in choices.get(label, {}).values()}
    return sorted(factors, key=lambda f: (f[0], f[1] or 0.0))


def _label(file: str) -> str:
    return file.split("_")[0]


def collect_slide_panels(
    source: Path,
    output: Path,
    builds: Path | None = None,
    choices: Choices | None = None,
    search: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Gather into ``output`` each panel's PNG from the presentation render
    that suits it best, from the renders of ``source`` (each a panels folder
    with its ``manifest.json``, at any depth), with the PNG's dpi set to its
    placed size, and write the manifests there; and into ``builds`` (by
    default ``output/builds``) the build steps of the chosen render of each
    panel, with the same dpi, and their manifests. Returns the rows.

    Without ``choices``, or for a figure label in ``search``, the best render
    is searched among every render of the panel (``slide_spec.choose_render``).
    Otherwise it is the render ``choices`` records for the panel
    (:data:`SLIDE_CHOICES`), placed as the search places it.

    Raises
    ------
    ValueError
        Naming every panel of a figure not searched that has no recorded
        choice, was not exported at its recorded factor (its render refused
        it or did not run), or met the slide spec there when recorded and no
        longer does.
    """
    builds = Path(output) / "builds" if builds is None else Path(builds)
    candidates: dict[str, list[dict[str, Any]]] = {}
    for manifest in sorted(Path(source).rglob("manifest.json")):
        if manifest.parent.name == "builds":
            continue
        for row in json.loads(manifest.read_text()):
            if row.get("presentation_scale") not in (None, ""):
                row["source"] = str(manifest.parent / row["file"])
                candidates.setdefault(row["file"], []).append(row)
    picked, errors = _pick_renders(candidates, choices, set(search))
    if errors:
        raise ValueError(
            "slide panels not at their recorded factor (rerun the full "
            "search when a layout changed):\n  " + "\n  ".join(errors)
        )
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    steps: list[dict[str, Any]] = []
    for file, row in sorted(picked.items()):
        chosen = Path(row.pop("source"))
        with Image.open(chosen) as image:
            image.save(output / file, dpi=(row["dpi"], row["dpi"]))
        rows.append(row)
        steps_manifest = chosen.parent / "builds" / "manifest.json"
        if steps_manifest.is_file():
            for step in json.loads(steps_manifest.read_text()):
                if step["panel_file"] != file:
                    continue
                builds.mkdir(parents=True, exist_ok=True)
                with Image.open(chosen.parent / "builds" / step["file"]) as image:
                    image.save(builds / step["file"], dpi=(row["dpi"], row["dpi"]))
                steps.append(step)
    if steps:
        _write_manifest(builds, "", steps, BUILD_COLUMNS)
    (output / "manifest.json").write_text(json.dumps(rows, indent=2) + "\n")
    with open(output / "manifest.csv", "w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=MANIFEST_COLUMNS, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)
    return rows


def _pick_renders(
    candidates: Mapping[str, list[dict[str, Any]]],
    choices: Choices | None,
    search: set[str],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Each panel's chosen row (:func:`collect_slide_panels`) and the
    reasons a recorded choice failed."""
    picked: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for file, group in sorted(candidates.items()):
        label = _label(file)
        if choices is None or label in search:
            picked[file] = choose_render(group)
            continue
        choice = choices.get(label, {}).get(file)
        if choice is None:
            errors.append(f"{file}: no recorded factor")
            continue
        factor = _factor(choice)
        at = f"x{factor[0]}" + ("" if factor[1] is None else f" height {factor[1]}")
        same = [row for row in group if _factor(row) == factor]
        if not same:
            errors.append(f"{file}: not exported at its recorded {at}")
            continue
        row = choose_render(same[:1])
        if choice.get("meets_slide_spec") and not row["meets_slide_spec"]:
            errors.append(
                f"{file}: at its recorded {at} misses the spec: {row['fails']}"
            )
            continue
        picked[file] = row
    labels = {_label(file) for file in candidates} - search
    for label in sorted(labels) if choices is not None else []:
        for file in sorted(set(choices.get(label, {})) - set(candidates)):
            errors.append(f"{file}: exported at no render (recorded in the choices)")
    return picked, errors


def record_slide_choices(
    rows: Sequence[Mapping[str, Any]],
    labels: Sequence[str],
    path: Path = SLIDE_CHOICES,
) -> list[str]:
    """Write into ``path`` the chosen render of each of ``rows`` (a full
    search's collected rows) of the figures ``labels``, replacing those
    figures' records and keeping the others'. Returns what changed, a line
    per panel."""
    old = read_slide_choices(path)
    new = {label: value for label, value in old.items() if label not in labels}
    for row in rows:
        label = _label(row["file"])
        if label in labels:
            scale, height = _factor(row)
            new.setdefault(label, {})[row["file"]] = {
                "scale": scale,
                "height": height,
                "meets_slide_spec": bool(row["meets_slide_spec"]),
            }
    changes = []
    for label in labels:
        before, after = old.get(label, {}), new.get(label, {})
        for file in sorted(set(before) | set(after)):
            if before.get(file) != after.get(file):
                changes.append(f"{file}: {before.get(file)} -> {after.get(file)}")
    ordered = {
        label: dict(sorted(value.items())) for label, value in sorted(new.items())
    }
    Path(path).write_text(json.dumps(ordered, indent=1) + "\n")
    return changes
