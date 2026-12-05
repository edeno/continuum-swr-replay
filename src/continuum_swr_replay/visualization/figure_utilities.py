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
figure_size_from_panels
    Calculate optimal figure size from panel dimensions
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

import logging
import warnings
from pathlib import Path
from typing import Literal

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.typing import ColorType

from continuum_swr_replay.parameters import FIGURE_DIR
from continuum_swr_replay.runs.io import write_json
from continuum_swr_replay.visualization.publication_style import (
    check_full_width,
    check_journal_limits,
)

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

# Presentation dimensions (16:9 aspect ratio)
SLIDE_WIDTH: float = 10.0  # inches
"""Standard slide width for 16:9 presentations."""

SLIDE_HEIGHT: float = 5.625  # inches (10 / 16 * 9)
"""Standard slide height for 16:9 presentations."""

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

PANEL_SINGLE_SQUARE: tuple[float, float] = (ONE_COLUMN, ONE_COLUMN)
"""Square single panel (3.5" × 3.5").

Use for: heatmaps, 2D histograms, correlation matrices.
"""

PANEL_SINGLE_TALL: tuple[float, float] = (ONE_COLUMN, ONE_COLUMN * 1.2)
"""Tall single panel (3.5" × 4.2").

Use for: stacked subplots, multi-row comparisons.
"""

PANEL_WIDE: tuple[float, float] = (TWO_COLUMN, TWO_COLUMN * GOLDEN_RATIO * 0.5)
"""Wide panel spanning full page (7.0" × 2.16").

Use for: time series, triggered averages, rasters.
"""

PANEL_HALF: tuple[float, float] = (ONE_COLUMN * 0.5, ONE_COLUMN * 0.5 * GOLDEN_RATIO)
"""Half-width panel for dense multi-panel figures (1.75" × 1.08").

Use for: small multiples, grid layouts with many panels.
"""

# Multi-panel figure sizes
FIGURE_TWO_PANEL_HORIZONTAL: tuple[float, float] = (
    TWO_COLUMN,
    ONE_COLUMN * GOLDEN_RATIO,
)
"""Two panels side-by-side (7.0" × 2.16").

Use for: paired comparisons, before/after, two conditions.
"""

FIGURE_TWO_PANEL_VERTICAL: tuple[float, float] = (
    ONE_COLUMN,
    ONE_COLUMN * GOLDEN_RATIO * 2,
)
"""Two panels stacked vertically (3.5" × 4.33").

Use for: related metrics shown together, cause/effect.
"""

FIGURE_THREE_PANEL_HORIZONTAL: tuple[float, float] = (
    TWO_COLUMN,
    TWO_COLUMN / 3 * GOLDEN_RATIO,
)
"""Three panels in a row (7.0" × 1.44").

Use for: three conditions, three time points, three groups.
"""

FIGURE_FOUR_PANEL_GRID: tuple[float, float] = (
    TWO_COLUMN,
    TWO_COLUMN * GOLDEN_RATIO,
)
"""2×2 grid of panels (7.0" × 4.33").

Use for: comparing 4 conditions/groups, factorial designs.
"""

FIGURE_SIX_PANEL_GRID: tuple[float, float] = (
    TWO_COLUMN,
    TWO_COLUMN,
)
"""2×3 or 3×2 grid of panels (7.0" × 7.0").

Use for: comparing 6 conditions, multi-animal comparisons.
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
PAPER_PANEL_LABEL: int = 8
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
        Base directory for saving figures. If None, uses FIGURE_DIR from
        parameters. Accepts both string paths and Path objects.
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
    - base_dir=None, figure_name="fig1" → FIGURE_DIR/fig1.pdf, FIGURE_DIR/fig1.png
    - base_dir="/tmp", figure_name="fig1" → /tmp/fig1.pdf, /tmp/fig1.png
    - base_dir=None, figure_name="subfolder/fig1" → FIGURE_DIR/subfolder/fig1.pdf

    Examples
    --------
    Save to default FIGURE_DIR:

    >>> save_figure(fig, "figure_1")  # Creates FIGURE_DIR/figure_1.pdf and .png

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
        base_directory = FIGURE_DIR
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
    and full width (``publication_style.check_journal_limits``,
    ``check_full_width``), save it as ``name`` in ``output_dir``
    (:func:`save_figure`) and, with ``record``, write the record of what it
    read beside it (``<name>.provenance.json``)."""
    check_journal_limits(fig)
    check_full_width(fig)
    logging.info(f"Saving to {output_dir}...")
    save_figure(fig, name, base_dir=output_dir)
    if record is not None:
        write_json(
            output_dir / f"{name}.provenance.json",
            record,
            indent=2,
            final_newline=True,
        )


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


def figure_size_from_panels(
    nrows: int = 1,
    ncols: int = 1,
    *,
    panel_width_cm: float = 4.5,
    panel_height_cm: float | None = None,
    wspace_cm: float = 0.8,
    hspace_cm: float = 0.8,
    left_margin_cm: float = 0.5,
    right_margin_cm: float = 0.5,
    top_margin_cm: float = 0.5,
    bottom_margin_cm: float = 0.5,
) -> tuple[float, float]:
    """Calculate optimal figure size from panel dimensions.

    Useful for creating multi-panel figures where you want to control
    individual panel sizes rather than overall figure size.

    Parameters
    ----------
    nrows : int, default=1
        Number of rows
    ncols : int, default=1
        Number of columns
    panel_width_cm : float, default=4.5
        Width of each panel in cm
    panel_height_cm : float, optional
        Height of each panel in cm. If None, uses panel_width_cm * GOLDEN_RATIO
    wspace_cm : float, default=0.8
        Horizontal spacing between panels in cm
    hspace_cm : float, default=0.8
        Vertical spacing between panels in cm
    left_margin_cm : float, default=0.5
        Left margin in cm
    right_margin_cm : float, default=0.5
        Right margin in cm
    top_margin_cm : float, default=0.5
        Top margin in cm
    bottom_margin_cm : float, default=0.5
        Bottom margin in cm

    Returns
    -------
    tuple of float
        Figure size (width, height) in inches

    Examples
    --------
    2x2 grid with default spacing:

    >>> figsize = figure_size_from_panels(nrows=2, ncols=2)
    >>> fig, axes = plt.subplots(2, 2, figsize=figsize)

    Custom panel dimensions:

    >>> figsize = figure_size_from_panels(
    ...     nrows=1, ncols=3,
    ...     panel_width_cm=5.0,
    ...     panel_height_cm=3.0,
    ...     wspace_cm=1.0
    ... )

    """
    if panel_height_cm is None:
        panel_height_cm = panel_width_cm * GOLDEN_RATIO

    total_width_cm = (
        left_margin_cm
        + (ncols * panel_width_cm)
        + ((ncols - 1) * wspace_cm)
        + right_margin_cm
    )

    total_height_cm = (
        bottom_margin_cm
        + (nrows * panel_height_cm)
        + ((nrows - 1) * hspace_cm)
        + top_margin_cm
    )

    width_inches = cm_to_inch(total_width_cm)
    height_inches = cm_to_inch(total_height_cm)

    return (width_inches, height_inches)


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


def validate_figure_quality(context: str | None = None) -> bool:
    """Check current figure for common quality issues.

    Validates:
    - Font sizes meet minimum requirements
    - No layout warnings
    - DPI appropriate for context
    - Constrained layout enabled

    Parameters
    ----------
    context : {"paper", "presentation"} | None, optional
        Which font/DPI thresholds to validate against. When ``None``
        (default), the context is inferred from ``fig.dpi``: ≥ 300 →
        ``"paper"``, otherwise ``"presentation"``.

        Note: on Retina-class macOS backends matplotlib reports
        ``fig.dpi = 2 × requested_dpi`` even when the user asked for
        ``dpi=150``. Pass ``context="presentation"`` explicitly to
        avoid being routed to the (stricter) paper thresholds in
        that case.

    Returns
    -------
    bool
        True if figure passes all checks

    Examples
    --------
    >>> fig, ax = plt.subplots(figsize=(3.5, 2.5), dpi=450,
    ...                        constrained_layout=True)
    >>> ax.plot(x, y)
    >>> if validate_figure_quality(context="paper"):
    ...     save_figure(fig, "figure_1")

    """
    fig = plt.gcf()
    passed = True

    if fig.dpi < 150:
        warnings.warn(
            f"Low DPI ({fig.dpi}). Use 450 for papers, 150 for presentations.",
            stacklevel=2,
        )
        passed = False

    layout_engine = fig.get_layout_engine()
    if layout_engine is None or not hasattr(layout_engine, "execute"):
        warnings.warn(
            "constrained_layout not enabled. "
            "Use constrained_layout=True to prevent overlaps.",
            stacklevel=2,
        )
        passed = False

    if context is None:
        # Heuristic fallback. Retina-class backends double the
        # reported DPI, so a 150-dpi presentation figure shows up as
        # 300 here. We can't fully disambiguate without explicit
        # context; the user-facing ``context`` keyword is the
        # reliable knob.
        is_paper = fig.dpi >= 300
    else:
        if context not in ("paper", "presentation"):
            raise ValueError(
                f"context must be 'paper' or 'presentation', got {context!r}"
            )
        is_paper = context == "paper"

    min_axis_label = PAPER_AXIS_LABEL if is_paper else PRES_AXIS_LABEL
    min_tick_label = PAPER_TICK_LABEL if is_paper else PRES_TICK_LABEL
    context_name = "paper" if is_paper else "presentation"

    for ax in fig.get_axes():
        if ax.xaxis.label.get_text():
            xlabel_size = float(ax.xaxis.label.get_fontsize())
            if xlabel_size < min_axis_label:
                warnings.warn(
                    f"X-axis label too small ({xlabel_size}pt < {min_axis_label}pt "
                    f"minimum for {context_name}). Use ax.set_xlabel(..., fontsize={min_axis_label}).",
                    stacklevel=2,
                )
                passed = False

        if ax.yaxis.label.get_text():
            ylabel_size = float(ax.yaxis.label.get_fontsize())
            if ylabel_size < min_axis_label:
                warnings.warn(
                    f"Y-axis label too small ({ylabel_size}pt < {min_axis_label}pt "
                    f"minimum for {context_name}). Use ax.set_ylabel(..., fontsize={min_axis_label}).",
                    stacklevel=2,
                )
                passed = False

        x_tick_labels = ax.xaxis.get_ticklabels()
        if x_tick_labels:
            x_tick_size = float(x_tick_labels[0].get_fontsize())
            if x_tick_size < min_tick_label:
                warnings.warn(
                    f"X-axis tick labels too small ({x_tick_size}pt < {min_tick_label}pt "
                    f"minimum for {context_name}). Use ax.tick_params(axis='x', labelsize={min_tick_label}).",
                    stacklevel=2,
                )
                passed = False

        y_tick_labels = ax.yaxis.get_ticklabels()
        if y_tick_labels:
            y_tick_size = float(y_tick_labels[0].get_fontsize())
            if y_tick_size < min_tick_label:
                warnings.warn(
                    f"Y-axis tick labels too small ({y_tick_size}pt < {min_tick_label}pt "
                    f"minimum for {context_name}). Use ax.tick_params(axis='y', labelsize={min_tick_label}).",
                    stacklevel=2,
                )
                passed = False

    return passed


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
    "SLIDE_WIDTH",
    "SLIDE_HEIGHT",
    # Constants - Panel Sizes (Nature Journal)
    "PANEL_SINGLE",
    "PANEL_SINGLE_SQUARE",
    "PANEL_SINGLE_TALL",
    "PANEL_WIDE",
    "PANEL_HALF",
    "FIGURE_TWO_PANEL_HORIZONTAL",
    "FIGURE_TWO_PANEL_VERTICAL",
    "FIGURE_THREE_PANEL_HORIZONTAL",
    "FIGURE_FOUR_PANEL_GRID",
    "FIGURE_SIX_PANEL_GRID",
    # Constants - Formats
    "VALID_FORMATS",
    # Constants - Color Palettes
    "WONG",
    "OKABE_ITO",
    # Constants - Font Sizes (Paper)
    "PAPER_FONT_MIN",
    "PAPER_AXIS_LABEL",
    "PAPER_TICK_LABEL",
    "PAPER_PANEL_LABEL",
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
    "figure_size_from_panels",
    "get_figure_size",
    "label_panels",
    "validate_figure_quality",
]
