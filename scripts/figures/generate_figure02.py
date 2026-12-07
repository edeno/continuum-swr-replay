#!/usr/bin/env python
"""Generate Figure 2: non-local events and SWRs are partly overlapping inventories.

The decoder of Figure 1 on the recordings: how its non-local events relate to
sharp-wave ripples (SWRs, Kay's detector, the SWR source), and whether the
events outside SWRs are events of the population whose spikes point to the
decoded place. Each panel's question, and the analysis function it draws:

    a — the decode over a run and the rest after it, with the 2D track
        (the example session's decode).
    b — six examples: an event inside, starting before and ending after its
        SWR, two with no SWR, and an SWR with Local content (``events_figure_inputs.overlap_example_windows``).
    c — what the SWRs contain (``nonlocal_comparison.other_detector_statistics``).
    d — how the non-local events overlap SWRs
        (``event_statistics.overlap_class_statistics``).
    e — for every SWR definition, MUA and the Widloski detector, c's and d's
        questions (``nonlocal_comparison.nonlocal_events_overlapped``).
    f — event bounds against their SWR's
        (``event_statistics.boundary_offset_distribution``).
    g — ripple power, MUA, theta power and speed around event starts
        (``triggered_analysis.stored_triggered_curves``,
        ``event_statistics.reference_medians``).
    h — are the events population events? (``participation.participation_statistics``)
    i — where non-local time sits in ripple power
        (``nonlocal_by_signal.animal_nonlocal_shares``,
        ``state_by_signal.state_distribution``).
    j — do the spikes of a left-out tetrode point to the decoded place?
        (``tetrode_holdout.holdout_statistics``)
    k — does the decoder need non-local states outside SWRs?
        (``restriction_totals.restriction_figure_statistics``)

Every event panel is over the events that start inside a well visit. What the
figure reads, and its tests, are in ``docs/figure-pipeline.md``; each panel's
values and questions in ``reported/questions.py``.

The figure follows the standards of the paper's figures
(``docs/figure-pipeline.md``): it is saved at the journal's full width
(``panel_layout.fit_full_width``, the panels placed by what they draw placed
again at each width; ``publication_style.check_full_width``); the two kinds
are named once, above the panels, with their numbers of selected events
(``series_figure_standards.draw_kind_legend``, ``events_in_table``), and no
panel names them again; ``figure02.provenance.json``
(``figure_utilities.figure_record``) records the commit, each input read with
the sha256 of its file or of its folder's manifest and, in its details, the
example session (``events_figure_inputs.figure02_inputs``).

Usage
-----
    python scripts/figures/generate_figure02.py
    python scripts/figures/generate_figure02.py --draft

``--draft`` renders a marked draft, as Figure 3's: the stored
per-epoch inputs (the trigger windows, the counts by signal, the held-out
tetrode and event runs, the participation run, the event features run) hold
242 epochs while the epoch register analyzes 238, which the script refuses
without it. A draft reads the events of the analyzed epochs and those epochs'
part of each input only, reads a stale run instead of refusing it, carries
the draft's mark, and records the mark's sentence, the epochs read and why a
run is stale.
"""

from __future__ import annotations

import argparse
import logging
import string
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec

import continuum_swr_replay.visualization.figure_utilities as figure_utilities
from continuum_swr_replay.parameters import (
    EXAMPLE_EPOCH,
    EXAMPLE_NWB_FILE,
)
from continuum_swr_replay.reported.formatting import format_number
from continuum_swr_replay.visualization.detector_overlap_panels import (
    draw_detector_overlap,
    draw_events_bars,
    draw_offsets,
    draw_swr_bars,
)
from continuum_swr_replay.visualization.draft_inputs import (
    DRAFT_HELP,
    DraftReading,
)
from continuum_swr_replay.visualization.events_figure_inputs import (
    read_figure02_inputs,
)
from continuum_swr_replay.visualization.example_event_panels import (
    draw_examples,
    draw_overview,
)
from continuum_swr_replay.visualization.figure_utilities import (
    figure_record,
    save_checked,
)
from continuum_swr_replay.visualization.heldout_gain_panels import (
    draw_decoder_need,
    draw_left_out_fit,
)
from continuum_swr_replay.visualization.panel_export import (
    PanelExport,
    add_panel_options,
)
from continuum_swr_replay.visualization.panel_layout import (
    add_panel_axes,
    add_panel_examples,
    center_heading,
    fit_full_width,
    fit_panel,
    letter_layout,
    panel_spans,
    place_letters,
    shift_text,
)
from continuum_swr_replay.visualization.participation_panels import draw_participation
from continuum_swr_replay.visualization.publication_style import (
    FULL_WIDTH_IN,
    check_placement,
    drawn_extent,
    set_publication_style,
)
from continuum_swr_replay.visualization.series_figure_standards import (
    draw_kind_legend,
)
from continuum_swr_replay.visualization.signal_share_panels import (
    draw_share_by_power,
)
from continuum_swr_replay.visualization.triggered_panels import draw_triggered

# ---------------------------------------------------------------------------
# Data choices
# ---------------------------------------------------------------------------

EXAMPLE_TITLE_SHIFT_PT = {"No SWR, trajectory": -3.0, "No SWR, stationary": -1.0}
"""Panel b's titles wider than their columns, moved sideways (pt) so that no
two touch."""
EXAMPLE_LABEL_PLACES = (
    (0.0, "left"),
    (0.41, "center"),
    (0.31, "center"),
    (0.44, "right"),
)
"""Panel b's row labels, ripple to states, longer than their short rows: each
at a height of its row (axes fraction), the label's start there (``"left"``,
the label rising from it), its middle or its end (``"right"``, the label
hanging from it), so that the four stack down the column apart."""

# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

# Inches. The figure is made ``publication_style.FULL_WIDTH_IN`` wide and its
# saved width fitted to the journal's full width (``panel_layout.fit_full_width``);
# its panels take HEIGHT, and the kinds' legend the room above them.
HEIGHT = 7.76
KIND_LEGEND_ROOM_IN = 0.2
BOTTOM_RIGHT = 0.995
"""Where the last panel of each bottom row ends (figure width): the figure is
saved cropped to its ink, so the edge is the page's."""
TOP_LAYOUT = (
    (("overview", "left", None),),
    (("examples", "left", None),),
    (
        ("swr_content", "left", None),
        ("event_overlap", "event_overlap", None),
        ("detector_overlap", "detector_overlap", None),
        ("boundary_offsets", "boundary_offsets", None),
    ),
)
"""The first three rows, top to bottom, their panels left to right, each with
the column its drawing starts at (``left`` is the figure's left column); their
widths are set by their grids (:func:`generate_figure`), not by edges."""
BOTTOM_LAYOUT = (
    (
        ("event_traces", "left", "detector_overlap"),
        ("participation", "detector_overlap", "boundary_offsets"),
        ("nonlocal_ripple_power", "boundary_offsets", BOTTOM_RIGHT),
    ),
    (
        ("left_out", "left", "detector_overlap"),
        ("decoder_comparison", "detector_overlap", BOTTOM_RIGHT),
    ),
)
"""The bottom rows, left to right, each panel with the left and right edges it
spans (``panel_layout.panel_spans``): a panel starts at a column (the left
edge of the third row's panel of that name, or the figure's left column) and
ends :data:`COLUMN_GAP` before the next panel's column, the last of a row at
:data:`BOTTOM_RIGHT`."""
LAYOUT = (*TOP_LAYOUT, *BOTTOM_LAYOUT)
"""The figure's rows, top to bottom. Read in this order the panels are in the
order the text cites them, so their letters follow from it: the one place the
panels' order is set."""
PANELS = tuple(panel for row in LAYOUT for panel, _, _ in row)
"""The panels in the order the text cites them."""
LETTERS = dict(zip(PANELS, string.ascii_lowercase, strict=False))
"""Each panel's letter, by its position."""
_letter_rows, _letter_columns = letter_layout(LAYOUT, LETTERS)
LETTER_ROWS = tuple(_letter_rows)
"""The letters that share a height (convention 10): each row's."""
LETTER_COLUMNS = tuple(_letter_columns.values())
"""The letters that share a left edge (convention 10): the panels that start
at one column."""
OUTER_HEIGHTS = (1.85, 1.88, 1.02, 1.12, 1.23)
"""The rows' heights, in proportion."""
OUTER_HSPACE = 0.72
OVERVIEW_GAP = 0.02
"""Panel a: the space between the track drawing and the labels of the example
beside it (figure width)."""
COLUMN_GAP = 0.03
"""The bottom rows: the space between a panel's drawing and the column where
the next panel of its row starts (figure width)."""
TRACES_WSPACE = 0.32
"""Panel g: the gap between its two columns of strips, as a share of a strip's
width."""
TRACES_CENTER = 1 + TRACES_WSPACE / 2
"""The middle of panel g, in the left column's axes coordinates: where the
legend and the x label are centered."""
LEFT_OUT_WIDTHS = (1.25, 1.0)
"""Panel j's drawing and axis frames' widths, in proportion (``fit_panel``)."""
DECODER_AXES_WIDTHS = (1.1, 0.8, 0.85)
"""Panel k's frame widths, in proportion: its drawing, the full minus the
SWR-only decoder by time (inside and outside SWRs), and that difference outside
SWRs in and outside the held-out events (``fit_panel``)."""
DECODER_AXES_GAP = 0.012
"""Panels j and k: the space between one axes' drawing and the next (figure
width)."""

# ---------------------------------------------------------------------------
# Drawing, in panel order
# ---------------------------------------------------------------------------


def fit_track_to_height(fig: Figure, ax_track: Axes, left: float) -> None:
    """Size the track's equal-aspect axes to fill its row's height, at ``left``."""
    box = ax_track.get_position(original=True)
    x0, x1 = ax_track.get_xlim()
    y0, y1 = ax_track.get_ylim()
    fig_w, fig_h = fig.get_size_inches()
    width = box.height * fig_h / fig_w * abs(x1 - x0) / abs(y1 - y0)
    ax_track.set_position([left, box.y0, width, box.height])


def space_examples(columns: Sequence[Sequence[Axes]]) -> None:
    """Panel b's titles and row labels apart (:data:`EXAMPLE_TITLE_SHIFT_PT`,
    :data:`EXAMPLE_LABEL_PLACES`); ``columns``:
    ``example_event_panels.draw_examples``'s."""
    for column in columns:
        title = column[0].title
        shift_text(title, EXAMPLE_TITLE_SHIFT_PT.get(title.get_text(), 0.0))
    for ax, (y, end) in zip(columns[0], EXAMPLE_LABEL_PLACES, strict=True):
        ax.yaxis.label.set(y=y, ha=end, multialignment="center")


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------


def generate_figure(inputs: dict) -> Figure:
    """Build the figure from ``events_figure_inputs.read_figure02_inputs``: the panels drawn in their
    grids, the bottom rows placed by :data:`LAYOUT`, the saved width fitted to
    the journal's full width (``panel_layout.fit_full_width``, the panels
    placed again at each width), the letters placed by its rows and columns,
    the kinds named above the panels with their numbers of events
    (``series_figure_standards.draw_kind_legend``)."""
    session = inputs["session"]
    # the panels as tall as without the legend, the legend's room above them
    height = HEIGHT + KIND_LEGEND_ROOM_IN
    fig = plt.figure(figsize=(FULL_WIDTH_IN, height))
    outer = GridSpec(
        len(LAYOUT),
        1,
        figure=fig,
        height_ratios=OUTER_HEIGHTS,
        hspace=OUTER_HSPACE,
        left=0.1,
        right=0.99,
        top=1 - (KIND_LEGEND_ROOM_IN + 0.015 * HEIGHT) / height,
        bottom=0.085 * HEIGHT / height,
    )
    max_pos = float(np.ceil(session["data"]["position_info"].linear_position.max()))
    ax_a, decode_axes = draw_overview(
        fig, outer[0], session, inputs["overview"], max_pos
    )
    examples = draw_examples(fig, outer[1], session, inputs["examples"], max_pos)
    space_examples(examples)
    ax_b = examples[0][0]
    row3 = outer[2].subgridspec(1, 4, width_ratios=[1.1, 1.1, 1.4, 1.15], wspace=0.7)
    ax_c = fig.add_subplot(row3[0])
    draw_swr_bars(
        ax_c,
        *inputs["swr_content"],
        percent_text=lambda share: format_number(share, "pctnum"),
    )
    ax_d = fig.add_subplot(row3[1])
    draw_events_bars(
        ax_d,
        *inputs["event_overlap"],
        percent_text=lambda share: format_number(share, "pctnum"),
    )
    detectors = row3[2].subgridspec(1, 2, wspace=0.3)
    ax_e = fig.add_subplot(detectors[0])
    ax_e2 = fig.add_subplot(detectors[1])
    draw_detector_overlap(ax_e, ax_e2, *inputs["detector_overlap"])
    offsets_grid = row3[3].subgridspec(2, 1, hspace=0.35)
    ax_f1 = fig.add_subplot(offsets_grid[0])
    ax_f2 = fig.add_subplot(offsets_grid[1], sharex=ax_f1)
    draw_offsets(ax_f1, ax_f2, inputs["boundary_offsets"])
    cells = {}
    # the grids set the bottom panels' heights; fit_panel then places them across
    for k, row in enumerate(BOTTOM_LAYOUT, start=len(TOP_LAYOUT)):
        grid = outer[k].subgridspec(1, len(row))
        cells.update(zip((panel for panel, _, _ in row), grid, strict=True))
    triggered = cells["event_traces"].subgridspec(2, 2, hspace=0.3)
    ax_ripple = fig.add_subplot(triggered[0, 0])
    triggered_axes = [
        ax_ripple,
        *(
            fig.add_subplot(triggered[r, c], sharex=ax_ripple)
            for r, c in ((0, 1), (1, 0), (1, 1))
        ),
    ]
    draw_triggered(triggered_axes, *inputs["event_traces"], center=TRACES_CENTER)
    left_out_grid = cells["left_out"].subgridspec(1, 2)
    ax_left_out_drawing = fig.add_subplot(left_out_grid[0])
    ax_left_out = fig.add_subplot(left_out_grid[1])
    headings = {
        "left_out": draw_left_out_fit(
            ax_left_out_drawing, ax_left_out, inputs["left_out"]
        )
    }
    ax_participation = fig.add_subplot(cells["participation"])
    draw_participation(ax_participation, inputs["participation"])
    power_grid = cells["nonlocal_ripple_power"].subgridspec(
        2, 1, height_ratios=[1.5, 1.6], hspace=0.3
    )
    ax_spread = fig.add_subplot(power_grid[0])
    ax_share = fig.add_subplot(power_grid[1], sharex=ax_spread)
    draw_share_by_power(
        ax_spread,
        ax_share,
        *inputs["nonlocal_ripple_power"],
        percent_text=lambda share: format_number(share, "pctnum"),
    )
    decoder_grid = cells["decoder_comparison"].subgridspec(1, 3)
    ax_decoder_drawing, ax_time, ax_outside = (
        fig.add_subplot(decoder_grid[k]) for k in range(3)
    )
    headings["decoder_comparison"] = draw_decoder_need(
        ax_decoder_drawing, ax_time, ax_outside, inputs["decoder_comparison"]
    )
    panels = {
        "overview": [ax_a],
        "examples": [ax_b],
        "swr_content": [ax_c],
        "event_overlap": [ax_d],
        "detector_overlap": [ax_e, ax_e2],
        "boundary_offsets": [ax_f1, ax_f2],
        "event_traces": triggered_axes,
        "participation": [ax_participation],
        "nonlocal_ripple_power": [ax_spread, ax_share],
        "left_out": [ax_left_out_drawing, ax_left_out],
        "decoder_comparison": [ax_decoder_drawing, ax_time, ax_outside],
    }

    def place_panels() -> None:
        """Panel a's track and decode, and the bottom rows, placed by what the
        figure's grid draws at its width."""
        fig.draw_without_rendering()
        renderer = fig.canvas.get_renderer()
        # panel a's track starts where the drawing of the figure's left column
        # (panels b and c) does
        x_left = (
            min(
                ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted()).x0
                for ax in (ax_b, ax_c)
            )
            - 0.004
        )
        # the columns of the bottom rows (BOTTOM_LAYOUT): where the drawings of the
        # third row's panels start
        starts = {
            "left": x_left + 0.004,
            "detector_overlap": drawn_extent(fig, panels["detector_overlap"]).x0,
            "boundary_offsets": drawn_extent(fig, panels["boundary_offsets"]).x0,
        }
        columns = {
            "event_traces": [triggered_axes[::2], triggered_axes[1::2]],
            "participation": [[ax_participation]],
            "nonlocal_ripple_power": [[ax_spread, ax_share]],
            "left_out": [[ax] for ax in panels["left_out"]],
            "decoder_comparison": [[ax] for ax in panels["decoder_comparison"]],
        }
        fits = {
            "event_traces": {"gap": TRACES_WSPACE},
            "left_out": {
                "weights": LEFT_OUT_WIDTHS, "gap": DECODER_AXES_GAP, "between": "drawings",
            },
            "decoder_comparison": {
                "weights": DECODER_AXES_WIDTHS, "gap": DECODER_AXES_GAP,
                "between": "drawings",
            },
        }  # fmt: skip
        for panel, (left, right) in panel_spans(
            BOTTOM_LAYOUT, starts, COLUMN_GAP
        ).items():
            fit_panel(fig, columns[panel], left, right, **fits.get(panel, {}))
            if panel in headings:
                center_heading(headings[panel], left, right)
        fit_track_to_height(fig, ax_a, x_left)
        # panel a's example fills the space the track drawing leaves: its labels
        # start a gap after the drawing, and its right edge stays
        fig.draw_without_rendering()
        to_figure = fig.transFigure.inverted()
        labels = max(
            ax.get_position().x0 - ax.get_tightbbox(renderer).transformed(to_figure).x0
            for ax in decode_axes
        )
        decode_left = drawn_extent(fig, [ax_a]).x1 + OVERVIEW_GAP + labels
        for ax in decode_axes:
            box = ax.get_position()
            ax.set_position((decode_left, box.y0, box.x1 - decode_left, box.height))

    # the saved width is the journal's full width: the panels take the room,
    # placed again at each width
    fit_full_width(fig, relayout=place_panels)
    lettered = {LETTERS[panel]: panels[panel] for panel in PANELS}
    place_letters(
        fig,
        lettered,
        rows=LETTER_ROWS,
        columns=LETTER_COLUMNS,
        heights={
            # panel a's letter stands above its decode, not above the track
            # drawing
            LETTERS["overview"]: decode_axes[:1],
            # the legend drawn above the traces' axes would lift the row's
            # letters away from the row's other panels
            LETTERS["event_traces"]: [],
        },
    )
    check_placement(fig, lettered)
    # the rest of what panels a and b draw, for their export on their own
    add_panel_axes(
        fig,
        {
            LETTERS["overview"]: decode_axes,
            LETTERS["examples"]: [ax for column in examples for ax in column],
        },
    )
    add_panel_examples(fig, LETTERS["examples"], examples)
    draw_kind_legend(fig, inputs["events_by_kind"])
    return fig


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        datefmt="%d-%b-%y %H:%M:%S",
    )
    figure_utilities.set_figure_defaults(context="paper")
    set_publication_style()
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("paper/figures/figure02")
    )
    parser.add_argument("--nwb-file-name", type=str, default=EXAMPLE_NWB_FILE)
    parser.add_argument("--epoch-name", type=str, default=EXAMPLE_EPOCH)
    parser.add_argument("--draft", action="store_true", help=DRAFT_HELP)
    parser.add_argument("--show", action="store_true")
    add_panel_options(parser)
    args = parser.parse_args(argv)
    exporter = PanelExport(args, __file__)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    reading = DraftReading(args.draft)
    inputs = read_figure02_inputs(LETTERS, args.nwb_file_name, args.epoch_name, reading)
    # the commit is read before the figure's own files are overwritten
    record = figure_record(
        "figure02",
        __file__,
        inputs["record"]["inputs"],
        reading=reading,
        details=inputs["record"]["details"],
    )
    fig = generate_figure(inputs)
    reading.finish(fig)
    save_checked(fig, "figure02", args.output_dir, record)
    exporter.export(fig, "figure02", record)
    if args.show:
        plt.show()
    else:
        plt.close("all")
    logging.info("Done.")


if __name__ == "__main__":
    main()
