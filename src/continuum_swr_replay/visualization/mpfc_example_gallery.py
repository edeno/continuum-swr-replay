"""The gallery of candidate example units of Figure 7
(``scripts/figures/generate_figure07.py --gallery-dir``): a page per pattern
(``example_cells.ALL_PATTERNS``), its candidates drawn exactly as panel a (the
example columns of ``mpfc_series_panels``), labeled by animal, date, unit id,
spikes and events. An aid for choosing the examples; not committed.

:func:`gallery_pages` draws the pages, :func:`save_gallery_pages` writes them
(a PDF and a PNG per page). The table of the candidates, each marked whether
the figure draws it, is ``example_cells.mark_in_figure``. Nothing here reads a
run or a file.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from continuum_swr_replay.analysis.replay_models.mpfc import (
    example_cells as ex,
)
from continuum_swr_replay.visualization.mpfc_series_panels import (
    BOTTOM_IN,
    EXAMPLE_ROWS,
    LEFT,
    RIGHT,
    TOP_IN,
    Example,
    draw_example,
    draw_legend,
    example_axes,
    stack_height,
)

__all__ = ["TITLE_IN", "WIDTH", "example_title", "gallery_pages", "save_gallery_pages"]

#: A page's width (in) and the room (in) above its columns for their titles.
WIDTH = 6.5
TITLE_IN = 0.42


def example_title(example: Example) -> str:
    return f"{example.animal} {example.session_date}\nunit {example.cell_id}"


def gallery_pages(examples: Sequence[Example]) -> list[Figure]:
    """The gallery: a page per pattern, its candidates drawn as panel a."""
    pages = []
    pieces = []
    for pattern in ex.ALL_PATTERNS:
        mine = [e for e in examples if e.pattern == pattern]
        for start in range(0, len(mine), ex.PER_PATTERN):
            pieces.append((pattern, start, mine[start : start + ex.PER_PATTERN]))
    for pattern, start, mine in pieces:
        row_a = TITLE_IN + stack_height()
        height = TOP_IN + 0.3 + row_a + BOTTOM_IN + 0.2
        fig = plt.figure(figsize=(WIDTH, height), layout="none")
        grid = fig.add_gridspec(
            2, 1, left=LEFT, right=RIGHT, top=1 - (TOP_IN + 0.3) / height,
            bottom=(BOTTOM_IN + 0.2) / height, hspace=0,
            height_ratios=[TITLE_IN, row_a - TITLE_IN],
        )  # fmt: skip
        columns = example_axes(fig, grid[1], ex.PER_PATTERN)
        for k, axes in enumerate(columns):
            if k >= len(mine):
                for ax in axes.values():
                    ax.set_visible(False)
                continue
            draw_example(
                axes,
                mine[k],
                f"{example_title(mine[k])}\nrank {start + k + 1}",
                k == 0,
            )
            axes[EXAMPLE_ROWS[-1]].set_xlabel("Time from event start (ms)")
        # the legend above the examples' titles, then the page's title above it
        kinds = list(mine[0].rasters)
        draw_legend(
            fig,
            {kind: sum(len(e.rasters[kind].events) for e in mine) for kind in kinds},
        )
        fig.suptitle(
            f"Candidates: {pattern} (draft; rank by the rule of example_cells)",
            y=1 - 0.05 / height,
            va="top",
            fontsize=8,
        )
        pages.append(fig)
    return pages


def save_gallery_pages(pages: Sequence[Figure], gallery_dir: Path, name: str) -> None:
    """``pages`` (:func:`gallery_pages`) as one PDF ``name.pdf`` and a PNG
    each (``name_page<k>.png``, 200 dpi) in ``gallery_dir``, which is made;
    the pages are closed."""
    gallery_dir.mkdir(parents=True, exist_ok=True)
    with PdfPages(gallery_dir / f"{name}.pdf") as pdf:
        for k, page in enumerate(pages, start=1):
            pdf.savefig(page)
            page.savefig(gallery_dir / f"{name}_page{k}.png", dpi=200)
            plt.close(page)
