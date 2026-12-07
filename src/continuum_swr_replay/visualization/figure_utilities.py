"""Figure utilities for creating publication-quality scientific figures.

This module provides utilities for creating figures optimized for different
contexts (papers, presentations) following best practices from Tufte, Gelman,
and Heer.

Functions
---------
set_figure_defaults
    Configure matplotlib for paper or presentation figures
save_figure
    Save figure in multiple formats with proper DPI
save_checked
    Check a publication figure's size, save it and write its record
figure_record
    The one record of what a figure was drawn from (``<figure>.provenance.json``)
input_record
    One input's entry in that record
write_figure_record
    Write that record beside the figure
cm_to_inch
    Convert centimeters to inches
label_panels
    Add a, b, c, d labels to multi-panel figures

Constants
---------
MM_TO_INCHES : float
    Conversion factor from millimeters to inches
ONE_COLUMN, TWO_COLUMN : float
    Standard column widths for journal papers
WONG, OKABE_ITO : list
    Colorblind-friendly color palettes

See Also
--------
continuum_swr_replay.parameters : Global configuration constants

Notes
-----
Typography Standards (Papers):
- Minimum font size: 7pt (Nature/Science requirement)
- Axis labels: 7pt
- Tick labels: 5-6pt
- Panel letters: 8pt bold

Typography Standards (Presentations):
- Body text: 16-24pt
- Titles: 32-48pt
- Axis labels: 20-24pt
- Tick labels: 16-18pt

Always use constrained_layout=True to prevent element overlaps.

Examples
--------
Paper figure:

>>> from continuum_swr_replay.visualization.figure_utilities import (
...     set_figure_defaults, save_figure, WONG
... )
>>> import matplotlib.pyplot as plt
>>>
>>> set_figure_defaults(context="paper")
>>> fig, ax = plt.subplots(figsize=(3.5, 2.5), dpi=450,
...                        constrained_layout=True)
>>> ax.plot(x, y, color=WONG[1], linewidth=1.5)
>>> ax.set_xlabel('Time (s)', fontsize=7)
>>> save_figure(fig, "figure_1")

Presentation figure:

>>> set_figure_defaults(context="presentation")
>>> fig, ax = plt.subplots(figsize=(10, 5.625), dpi=150,
...                        constrained_layout=True)
>>> ax.plot(x, y, color=WONG[1], linewidth=4)
>>> ax.set_xlabel('Time (s)', fontsize=24, fontweight='bold')
>>> save_figure(fig, "slide_figure")

"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import matplotlib as mpl
import numpy as np
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.typing import ColorType

from continuum_swr_replay.paths import figure_dir, repository_root
from continuum_swr_replay.runs.fit_provenance import fit_provenance_path
from continuum_swr_replay.runs.io import (
    file_record,
    rel,
    sha256_file,
    write_json,
)
from continuum_swr_replay.runs.provenance import described_commit, produced_by
from continuum_swr_replay.visualization.publication_style import (
    check_full_width,
)

if TYPE_CHECKING:
    from continuum_swr_replay.visualization.draft_inputs import DraftReading

# ==============================================================================
# Dimension Constants
# ==============================================================================

MM_TO_INCHES: float = 1.0 / 25.4
"""Conversion factor from millimeters to inches."""

# Journal paper dimensions (Nature/Science standards)
ONE_COLUMN: float = 89.0 * MM_TO_INCHES  # ~3.5 inches
"""Single column width for journal papers (89mm = 3.5 inches)."""

ONE_AND_HALF_COLUMN: float = 140.0 * MM_TO_INCHES  # ~5.5 inches
"""1.5 column width for journal papers (140mm = 5.5 inches)."""

TWO_COLUMN: float = 178.0 * MM_TO_INCHES  # ~7.0 inches
"""Full page width for journal papers (178mm = 7.0 inches)."""

PAGE_HEIGHT: float = 247.0 * MM_TO_INCHES  # ~9.7 inches
"""Maximum page height for journal papers (247mm = 9.7 inches)."""

GOLDEN_RATIO: float = (np.sqrt(5) - 1.0) / 2.0
"""Golden ratio for aesthetically pleasing aspect ratios (~0.618)."""


# ==============================================================================
# Standard Panel Sizes (Nature Journal Requirements)
# ==============================================================================
# Nature requires figures to fit within specific column widths.
# These pre-defined sizes ensure consistent, publication-ready figures.

# Single panel sizes (width, height) in inches
PANEL_SINGLE: tuple[float, float] = (ONE_COLUMN, ONE_COLUMN * GOLDEN_RATIO)
"""Single panel for one-column figures (3.5" × 2.16").

Use for simple plots: single histogram, line plot, scatter plot.
"""


def get_figure_size(
    nrows: int = 1,
    ncols: int = 1,
    *,
    base_width: float | None = None,
    aspect_ratio: float | None = None,
    max_height: float | None = None,
) -> tuple[float, float]:
    """Calculate optimal figure size for a grid of panels.

    Automatically selects appropriate width based on number of columns
    and constrains height to page limits.

    Parameters
    ----------
    nrows : int
        Number of rows of panels
    ncols : int
        Number of columns of panels
    base_width : float, optional
        Base width in inches. If None, automatically selects:
        - 1 column: ONE_COLUMN (3.5")
        - 2 columns: ONE_AND_HALF_COLUMN (5.5")
        - 3+ columns: TWO_COLUMN (7.0")
    aspect_ratio : float, optional
        Height/width ratio per panel. Default is GOLDEN_RATIO (~0.618).
    max_height : float, optional
        Maximum figure height. Default is PAGE_HEIGHT (~9.7").

    Returns
    -------
    tuple[float, float]
        Figure size (width, height) in inches

    Examples
    --------
    >>> get_figure_size(1, 1)  # Single panel
    (3.50, 2.16)

    >>> get_figure_size(2, 2)  # 2x2 grid
    (5.51, 3.40)

    >>> get_figure_size(4, 1)  # 4 stacked panels
    (3.50, 8.66)

    >>> get_figure_size(1, 5)  # 5 panels in a row
    (7.01, 0.87)

    """
    if aspect_ratio is None:
        aspect_ratio = GOLDEN_RATIO

    if max_height is None:
        max_height = PAGE_HEIGHT

    # Auto-select width based on columns
    if base_width is None:
        if ncols == 1:
            base_width = ONE_COLUMN
        elif ncols == 2:
            base_width = ONE_AND_HALF_COLUMN
        else:
            base_width = TWO_COLUMN

    # Calculate panel dimensions
    panel_width = base_width / ncols
    panel_height = panel_width * aspect_ratio

    # Calculate total figure size
    width = base_width
    height = panel_height * nrows

    # Constrain to maximum height
    if height > max_height:
        height = max_height

    return (width, height)


# ==============================================================================
# File Format Constants
# ==============================================================================

VALID_FORMATS: frozenset[str] = frozenset(
    ["pdf", "png", "svg", "eps", "jpg", "jpeg", "tif", "tiff"]
)
"""Valid output formats for save_figure().

Supported matplotlib backends for publication-quality outputs:
- pdf: Vector format, preferred for papers (infinite resolution)
- png: Raster format, good for presentations and web
- svg: Vector format, editable in Illustrator/Inkscape
- eps: Vector format, legacy LaTeX/PostScript
- jpg/jpeg: Raster format, compressed (use for photos only)
- tif/tiff: Raster format, uncompressed (large files)
"""

# ==============================================================================
# Color Palettes (Colorblind-Friendly)
# ==============================================================================

WONG: list[str] = [
    "#000000",  # Black
    "#E69F00",  # Orange
    "#56B4E9",  # Sky Blue
    "#009E73",  # Bluish Green
    "#F0E442",  # Yellow
    "#0072B2",  # Blue
    "#D55E00",  # Vermillion
    "#CC79A7",  # Reddish Purple
]
"""Wong colorblind-friendly palette (8 colors).

Most commonly used palette. Works for deuteranopia, protanopia, and
tritanopia. Also works in grayscale.

References
----------
Bang Wong (2011). "Points of view: Color blindness." Nature Methods 8(6):441.
https://doi.org/10.1038/nmeth.1618

The palette values are verified against the article and widely-used
implementations in R (ggplot2), Python (matplotlib, seaborn), and other
scientific visualization libraries.
"""

OKABE_ITO: list[str] = [
    "#E69F00",  # Orange
    "#56B4E9",  # Sky Blue
    "#009E73",  # Bluish Green
    "#F0E442",  # Yellow
    "#0072B2",  # Blue
    "#D55E00",  # Vermillion
    "#CC79A7",  # Reddish Purple
    "#999999",  # Gray
]
"""Okabe-Ito colorblind-friendly palette (8 colors).

Alternative to Wong palette. Excellent for deuteranopia and protanopia.
Uses gray instead of black, providing slightly softer contrast.

References
----------
Okabe, M. & Ito, K. (2008). "Color Universal Design (CUD): How to Make
Figures and Presentations that are Friendly to Colorblind People."
https://jfly.uni-koeln.de/color/

The palette values are verified against the Color Universal Design
Organization (CUDO) and widely-used implementations in scientific
visualization libraries worldwide.
"""

# ==============================================================================
# Typography Constants
# ==============================================================================

# Paper figure typography (minimum sizes per Nature/Science)
PAPER_FONT_MIN: int = 7  # Minimum for readability
PAPER_AXIS_LABEL: int = 7
PAPER_TICK_LABEL: int = 6
PAPER_LEGEND: int = 5

# Presentation figure typography (visible from 30+ feet)
PRES_BODY: int = 20
PRES_TITLE: int = 32
PRES_AXIS_LABEL: int = 24
PRES_TICK_LABEL: int = 18
PRES_LEGEND: int = 20

# ==============================================================================
# Style Configuration
# ==============================================================================


def set_figure_defaults(
    context: Literal["paper", "presentation", "presentation_dark"] = "paper",
) -> None:
    """Configure matplotlib for publication-quality figures.

    Sets typography, colors, line widths, and layout parameters optimized
    for different output contexts.

    Parameters
    ----------
    context : {"paper", "presentation", "presentation_dark"}
        Output context:
        - "paper": Journal publications (Nature/Science standards)
        - "presentation": Light background slides (distance viewing)
        - "presentation_dark": Dark background slides (high contrast)

    Notes
    -----
    Paper context:
    - Minimum 7pt fonts (Nature/Science requirement)
    - Fine lines (1.5pt)
    - High DPI (450) for print quality
    - Editable fonts (pdf.fonttype: 42)

    Presentation contexts:
    - Large fonts (20-32pt) for distance viewing
    - Bold lines (3-5pt) for visibility
    - Lower DPI (150) for screen display
    - High contrast colors

    Always use constrained_layout=True when creating figures to prevent
    label/legend overlaps.

    Examples
    --------
    Paper figure:

    >>> set_figure_defaults("paper")
    >>> fig, ax = plt.subplots(figsize=(3.5, 2.5), dpi=450,
    ...                        constrained_layout=True)
    >>> ax.plot(x, y, linewidth=1.5)  # Fine line for print

    Presentation:

    >>> set_figure_defaults("presentation")
    >>> fig, ax = plt.subplots(figsize=(10, 5.625), dpi=150,
    ...                        constrained_layout=True)
    >>> ax.plot(x, y, linewidth=4)  # Bold line for visibility

    """
    # Reset to matplotlib defaults first to prevent stale settings
    mpl.rcParams.update(mpl.rcParamsDefault)

    if context == "paper":
        rc_params = {
            # Fonts (editable in Illustrator)
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": PAPER_FONT_MIN,
            # Axes
            "axes.labelsize": PAPER_AXIS_LABEL,
            "axes.labelcolor": "#222222",
            "axes.linewidth": 0.8,
            "axes.labelpad": 4.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            # Ticks
            "xtick.labelsize": PAPER_TICK_LABEL,
            "ytick.labelsize": PAPER_TICK_LABEL,
            "xtick.major.size": 5,
            "ytick.major.size": 5,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.bottom": True,
            "ytick.left": True,
            # Lines and markers
            "lines.linewidth": 1.5,
            "lines.markersize": 4,
            # Legend
            "legend.fontsize": PAPER_LEGEND,
            "legend.frameon": False,
            # Text
            "text.color": "#222222",
            "text.usetex": False,
            # Figure
            "figure.dpi": 450,
            "figure.constrained_layout.use": True,
            "savefig.dpi": 450,
            "savefig.bbox": "tight",
        }
        sns.set_theme(style="white", context="paper", rc=rc_params)

    elif context == "presentation":
        rc_params = {
            # Fonts (large for distance viewing)
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": PRES_BODY,
            "font.weight": "bold",
            # Axes
            "axes.labelsize": PRES_AXIS_LABEL,
            "axes.labelweight": "bold",
            "axes.titlesize": PRES_TITLE,
            "axes.titleweight": "bold",
            "axes.labelcolor": "#222222",
            "axes.linewidth": 2,
            "axes.labelpad": 10.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            # Ticks
            "xtick.labelsize": PRES_TICK_LABEL,
            "ytick.labelsize": PRES_TICK_LABEL,
            "xtick.major.size": 8,
            "ytick.major.size": 8,
            "xtick.major.width": 2,
            "ytick.major.width": 2,
            # Lines and markers (bold for visibility)
            "lines.linewidth": 4,
            "lines.markersize": 10,
            # Legend
            "legend.fontsize": PRES_LEGEND,
            "legend.frameon": False,
            # Text
            "text.color": "#222222",
            "text.usetex": False,
            # Figure
            "figure.dpi": 150,
            "figure.constrained_layout.use": True,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
        sns.set_theme(style="white", context="talk", rc=rc_params)

    elif context == "presentation_dark":
        rc_params = {
            # Fonts
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": PRES_BODY,
            "font.weight": "bold",
            # Axes (white on dark)
            "axes.labelsize": PRES_AXIS_LABEL,
            "axes.labelweight": "bold",
            "axes.titlesize": PRES_TITLE,
            "axes.titleweight": "bold",
            "axes.labelcolor": "white",
            "axes.edgecolor": "white",
            "axes.linewidth": 2,
            "axes.labelpad": 10.0,
            "axes.facecolor": "#1a1a1a",
            "axes.spines.top": False,
            "axes.spines.right": False,
            # Ticks (white)
            "xtick.labelsize": PRES_TICK_LABEL,
            "ytick.labelsize": PRES_TICK_LABEL,
            "xtick.color": "white",
            "ytick.color": "white",
            "xtick.major.size": 8,
            "ytick.major.size": 8,
            "xtick.major.width": 2,
            "ytick.major.width": 2,
            # Lines and markers
            "lines.linewidth": 4,
            "lines.markersize": 10,
            # Legend
            "legend.fontsize": PRES_LEGEND,
            "legend.frameon": False,
            # Text (white)
            "text.color": "white",
            "text.usetex": False,
            # Figure (dark background)
            "figure.facecolor": "#1a1a1a",
            "figure.edgecolor": "#1a1a1a",
            "figure.dpi": 150,
            "figure.constrained_layout.use": True,
            "savefig.facecolor": "#1a1a1a",
            "savefig.edgecolor": "#1a1a1a",
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
        sns.set_theme(style="dark", context="talk", rc=rc_params)

    else:
        raise ValueError(
            f"Unknown context: {context}. "
            f"Must be 'paper', 'presentation', or 'presentation_dark'"
        )


def save_figure(
    fig: Figure,
    figure_name: str,
    *,
    base_dir: str | Path | None = None,
    facecolor: ColorType | None = None,
    transparent: bool | None = None,
    dpi: int | None = None,
    formats: list[str] | None = None,
) -> None:
    """Save `fig` in multiple formats with proper DPI settings.

    Saves both vector (PDF) and raster (PNG) formats by default. Useful for
    submissions that require both formats. Every format is cropped to the
    figure's tight bounding box (``bbox_inches="tight"``).

    Parameters
    ----------
    fig : Figure
        The figure to save. It need not be pyplot's current figure.
    figure_name : str
        Base filename (without extension). Can include directory path relative
        to base_dir.
    base_dir : str, Path, or None, optional
        Base directory for saving figures. If None, uses ``paths.figure_dir()``,
        read when called. Accepts both string paths and Path objects.
    facecolor : ColorType, optional
        Background color. If None, uses the figure's facecolor.
        Accepts any matplotlib color: name, hex string, RGB(A) tuple, etc.
        Use "#1a1a1a" for dark backgrounds.
    transparent : bool or None, optional
        Whether to use transparent background. If None (default), automatically
        detects based on facecolor: transparent=False for dark backgrounds,
        transparent=True for light backgrounds. This prevents dark backgrounds
        from disappearing when placed on dark slides/backgrounds.
    dpi : int, optional
        DPI for raster formats. If None, uses context default
        (450 for paper, 150 for presentations).
    formats : list of str, optional
        Output formats. Default is ["pdf", "png"].
        Valid options: "pdf", "png", "svg", "eps", "jpg", "jpeg", "tif", "tiff"

    Notes
    -----
    PDF uses vector graphics (infinite resolution) - preferred for papers.
    PNG uses raster graphics - useful for presentations and web.

    File naming with base_dir:
    - base_dir=None, figure_name="fig1" → figure_dir()/fig1.pdf, figure_dir()/fig1.png
    - base_dir="/tmp", figure_name="fig1" → /tmp/fig1.pdf, /tmp/fig1.png
    - base_dir=None, figure_name="subfolder/fig1" → figure_dir()/subfolder/fig1.pdf

    Examples
    --------
    Save to default figure_dir():

    >>> save_figure(fig, "figure_1")  # Creates figure_dir()/figure_1.pdf and .png

    Save to custom directory:

    >>> save_figure(fig, "figure_1", base_dir="/path/to/output")

    Dark background figure (auto-detects transparency):

    >>> save_figure(fig, "dark_fig", facecolor="#1a1a1a")  # Auto: transparent=False

    Explicitly control transparency:

    >>> save_figure(fig, "dark_fig", facecolor="#1a1a1a", transparent=False)

    Custom formats:

    >>> save_figure(fig, "fig", formats=["pdf", "svg", "png"])

    """
    if formats is None:
        formats = ["pdf", "png"]

    invalid_formats = [fmt for fmt in formats if fmt not in VALID_FORMATS]
    if invalid_formats:
        valid_list = ", ".join(sorted(VALID_FORMATS))
        raise ValueError(
            f"Invalid format(s): {', '.join(invalid_formats)}. "
            f"Valid formats are: {valid_list}"
        )

    if not fig.get_axes():
        raise ValueError(
            "Cannot save empty figure with no axes. "
            "Add content using fig.add_subplot() or plt.subplots() first."
        )

    if dpi is None:
        dpi_setting = mpl.rcParams.get("savefig.dpi", 300)
        if dpi_setting == "figure":
            dpi = int(fig.dpi)
        else:
            dpi = int(dpi_setting)

    if facecolor is None:
        facecolor = fig.get_facecolor()

    if transparent is None:
        rgba = mpl.colors.to_rgba(facecolor)
        # Calculate luminance using ITU-R BT.601 weighted average
        # https://en.wikipedia.org/wiki/Relative_luminance
        luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
        # Dark backgrounds should not be transparent to prevent disappearing on dark slides
        transparent = luminance >= 0.5

    if base_dir is None:
        base_directory = figure_dir()
    else:
        base_directory = Path(base_dir)

    output_path = base_directory / figure_name

    if output_path.parent != Path("."):
        output_path.parent.mkdir(parents=True, exist_ok=True)

    for fmt in formats:
        output_file = output_path.with_suffix(f".{fmt}")
        fig.savefig(
            output_file,
            format=fmt,
            dpi=dpi,
            bbox_inches="tight",
            facecolor=facecolor,
            transparent=transparent,
        )
        # Redraw after each save, as pyplot.savefig does. A layout engine
        # (constrained layout) moves the axes a little on every draw, so
        # without this the second format would come out different.
        fig.canvas.draw_idle()


def save_checked(
    fig: Figure, name: str, output_dir: Path, record: dict | None = None
) -> None:
    """Save a publication figure: check ``fig`` against the journal's limits
    and full width (``publication_style.check_full_width``, one measurement
    for both), save it as ``name`` in ``output_dir``
    (:func:`save_figure`) and, with ``record``, write the record of what it
    read beside it (``<name>.provenance.json``)."""
    check_full_width(fig)
    logging.info(f"Saving to {output_dir}...")
    save_figure(fig, name, base_dir=output_dir)
    if record is not None:
        write_figure_record(record, output_dir)


RECORD_KEYS = ("figure", "produced_by", "git_commit", "draft", "inputs", "details")
"""The keys of every figure's record (:func:`figure_record`), in order; a
draft's record has ``stale`` after ``draft``."""


def input_record(path: Path | Mapping[str, Any]) -> dict[str, Any]:
    """One input's entry in a figure's record (:func:`figure_record`).

    A file is ``runs.io.file_record`` (its path and sha256), with the commit
    its stage ran at (``git_hash``) when it has a provenance sidecar
    (``runs.fit_provenance.fit_provenance_path``: a series run's tables). A
    folder is its path and the sha256 of its ``manifest.json``
    (``manifest_sha256``; None when it has none): its files are not hashed. A
    mapping is an entry made already (``runs.io.files_record``, a set of
    files), kept as it is. Every path is ``runs.io.rel``'s: relative to the
    repository, or to the data root after ``runs.io.DATA_ROOT_MARK``.

    Raises
    ------
    ValueError
        If the entry's path is absolute (under neither root).
    """
    if isinstance(path, Mapping):
        entry = dict(path)
    elif Path(path).is_file():
        entry = file_record(Path(path), repository_root())
        sidecar = fit_provenance_path(path)
        if sidecar.is_file():
            entry["git_hash"] = json.loads(sidecar.read_text())["git_hash"]
    else:
        manifest = Path(path) / "manifest.json"
        entry = {
            "path": rel(Path(path)),
            "manifest_sha256": sha256_file(manifest) if manifest.is_file() else None,
        }
    if Path(entry["path"]).is_absolute():
        raise ValueError(
            f"a figure's record names no absolute path: {entry['path']} is under "
            "neither the repository nor the data root"
        )
    return entry


def figure_record(
    figure: str,
    script: str | Path,
    inputs: Iterable[Path | Mapping[str, Any]],
    *,
    reading: DraftReading | None = None,
    details: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """What a figure was drawn from, to save beside it
    (:func:`write_figure_record`): the one schema of every figure's record.

    Call it before the figure's files are saved: the commit is read then, and
    a figure saved over its committed files would make the checkout dirty.

    Parameters
    ----------
    figure : str
        The figure's name (``"figure02"``, ``"supp_figure04"``), its folder's
        and its files'.
    script : str or Path
        The script's ``__file__``.
    inputs : iterable of Path or mapping
        What the figure read, each made an entry by :func:`input_record`.
    reading : DraftReading, optional
        The figure's reading of its event inputs
        (``draft_inputs.DraftReading``); a draft's record holds why its inputs
        are stale and, in ``details``, the mark's sentence and the epochs read.
    details : mapping, optional
        What else the figure records (the runs it read, the example drawn,
        the simulation's settings), as the figure has it.

    Returns
    -------
    dict
        ``figure``; ``produced_by`` (``runs.provenance.produced_by``);
        ``git_commit`` (``runs.provenance.described_commit``: the commit,
        ``-dirty`` when a tracked file differed); ``draft`` (True or False)
        and, for a draft, ``stale`` (the reasons, empty when none);
        ``inputs`` (the entries, in the order given); ``details``.
    """
    draft = reading is not None and reading.draft
    record: dict[str, Any] = {
        "figure": figure,
        "produced_by": produced_by(script),
        "git_commit": described_commit(),
        "draft": draft,
    }
    if draft:
        record["stale"] = list(reading.stale_reasons)
    record["inputs"] = [input_record(path) for path in inputs]
    record["details"] = {
        **(reading.details() if draft else {}),
        **(details or {}),
    }
    return record


def write_figure_record(record: Mapping[str, Any], output_dir: Path) -> Path:
    """Write ``record`` (:func:`figure_record`) beside its figure, as
    ``<figure>.provenance.json`` in ``output_dir``; return the file."""
    path = Path(output_dir) / f"{record['figure']}.provenance.json"
    write_json(path, dict(record), indent=2, final_newline=True)
    return path


# ==============================================================================
# Figure Sizing Utilities
# ==============================================================================


def cm_to_inch(cm: float) -> float:
    """Convert centimeters to inches.

    Parameters
    ----------
    cm : float
        Length in centimeters

    Returns
    -------
    float
        Length in inches

    Examples
    --------
    >>> cm_to_inch(10)
    3.937007874015748

    """
    return cm / 2.54


# ==============================================================================
# Panel Labeling
# ==============================================================================


def label_panels(
    axes: list[Axes] | np.ndarray,
    *,
    labels: list[str] | None = None,
    xpos: float = -0.12,
    ypos: float = 1.05,
    fontsize: int = 8,
    fontweight: str = "bold",
) -> None:
    r"""Add a, b, c, d labels to multi-panel figures.

    Automatically labels panels in reading order (left-to-right, top-to-bottom).

    Parameters
    ----------
    axes : list of Axes or ndarray
        Axes to label. Can be from plt.subplots() or subplot_mosaic().
        For mosaic: use list(axes.values())
    labels : list of str, optional
        Custom labels. If None, uses lowercase letters a, b, c, ...
    xpos : float, default=-0.12
        X position in axes coordinates (0-1). Negative places outside plot.
    ypos : float, default=1.05
        Y position in axes coordinates. >1 places above plot.
    fontsize : int, default=8
        Font size for labels
    fontweight : str, default="bold"
        Font weight ("normal", "bold", etc.)

    Notes
    -----
    Position in axes coordinates:
    - (0, 0) = bottom-left corner of axes
    - (1, 1) = top-right corner of axes
    - Negative x = left of axes
    - y > 1 = above axes

    Typical positions:
    - Upper left outside: xpos=-0.12, ypos=1.05
    - Upper left inside: xpos=0.02, ypos=0.98
    - Lower left: xpos=-0.12, ypos=-0.15

    Examples
    --------
    Regular subplots:

    >>> fig, axes = plt.subplots(2, 2)
    >>> label_panels(axes.flatten())  # Labels: a, b, c, d

    subplot_mosaic:

    >>> layout = "AB\\nCD"
    >>> fig, axes = plt.subplot_mosaic(layout)
    >>> label_panels(list(axes.values()))  # Convert dict to list

    Custom labels:

    >>> label_panels(axes.flatten(), labels=['A1', 'A2', 'B1', 'B2'])

    """
    if isinstance(axes, np.ndarray):
        axes = axes.flatten()

    if labels is None:
        import string

        labels = list(string.ascii_lowercase[: len(axes)])

    if len(labels) != len(axes):
        raise ValueError(
            f"Label count mismatch: got {len(labels)} labels for {len(axes)} axes. "
            f"Provide exactly one label per axis."
        )

    for ax, label in zip(axes, labels, strict=True):
        ax.text(
            xpos,
            ypos,
            label,
            transform=ax.transAxes,
            fontsize=fontsize,
            fontweight=fontweight,
            va="top",
            ha="right",
        )


# ==============================================================================
# Validation Utilities
# ==============================================================================


# ==============================================================================
# Public API
# ==============================================================================

__all__ = [
    # Constants - Dimensions
    "MM_TO_INCHES",
    "ONE_COLUMN",
    "ONE_AND_HALF_COLUMN",
    "TWO_COLUMN",
    "PAGE_HEIGHT",
    "GOLDEN_RATIO",
    # Constants - Panel Sizes (Nature Journal)
    "PANEL_SINGLE",
    # Constants - Formats
    "VALID_FORMATS",
    # Constants - Color Palettes
    "WONG",
    "OKABE_ITO",
    # Constants - Font Sizes (Paper)
    "PAPER_FONT_MIN",
    "PAPER_AXIS_LABEL",
    "PAPER_TICK_LABEL",
    "PAPER_LEGEND",
    # Constants - Font Sizes (Presentation)
    "PRES_BODY",
    "PRES_TITLE",
    "PRES_AXIS_LABEL",
    "PRES_TICK_LABEL",
    "PRES_LEGEND",
    # Functions - Configuration
    "set_figure_defaults",
    # Functions - Saving
    "save_figure",
    # Functions - Utilities
    "cm_to_inch",
    "get_figure_size",
    "label_panels",
]
