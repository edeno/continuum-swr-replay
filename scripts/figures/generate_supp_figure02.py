#!/usr/bin/env python
"""Generate Supplementary Figure S2, the supplement to Figure 2, its panels in
the order the text cites them, in six rows: the decoder on these recordings
(a to e), the count is robust (f, g), the held-out tests (h to j), the animals
agree and the posterior's spread (k, l), a fourth decoder (m), and how the
detectors agree (n). Each panel's
question, and the analysis function it draws:

    a — do the decoder's states mean what they claim, by held-out spikes?
        (``state_evidence.calibration_statistics``)
    b — MUA around the start of No-Spike periods
        (``triggered_analysis.stored_no_spike_trace``).
    c — how the immobile time is spread over non-local probability
        (``nonlocal_probability.animal_probability_distribution``).
    d — how far the decoded place is from the animal by Local probability
        (``quality_metrics.animal_distance_by_local_probability``).
    e — the share of time in each decoder state while the animal moves and
        while it is still at a well (``quality_metrics.animal_state_fractions``).
    f — the share of events with no SWR at other settings of the event rule and
        the SWR detector (``rule_sweep.sweep_statistics``).
    g — each event's start and end against its SWR's
        (``event_statistics.boundary_timing_statistics``).
    h — where non-local time sits in MUA (``nonlocal_by_signal.animal_nonlocal_shares``).
    i — Figure 2j's first comparison by bins with and without a spike
        (``tetrode_holdout.holdout_statistics``).
    j — Figure 2k's gain outside SWRs, away from the SWRs
        (``restriction_totals.outside_swr_subset_statistics``).
    k — Figure 2g's traces, animal by animal
        (``triggered_analysis.stored_animal_window_medians``).
    l — how concentrated the decoded position is, no-SWR against SWR events
        (``event_statistics.hpd_distribution``).
    m — Figure 2k against a fourth decoder, SWR-allowed
        (``restriction_totals.swr_allowed_statistics``).
    n — Figure 2e for every pair of detectors: the share of each detector's
        events that each other detector's events overlap
        (``agreement_matrix.agreement_matrix``).

Every event panel is over the events that start inside a well visit. What the
figure reads, and its tests, are in ``docs/figure-pipeline.md``; each panel's
values and questions in ``reported/questions.py``.

Usage
-----
    python scripts/figures/generate_supp_figure02.py
    python scripts/figures/generate_supp_figure02.py --draft

``--draft`` renders a marked draft, as Figure 2's (``generate_figure02.py``):
the stored inputs were made before the canonical tables' rebuild and hold
epochs outside the cohort, which the script refuses without it. A draft reads
the events of the analyzed epochs and those epochs' part of each input
(``visualization/draft_inputs.py``), carries the draft's mark, and records the
mark's sentence, the epochs read and why a stored input is stale in its
provenance file. One input is a summary over its epochs and cannot be read in
part (panel a's calibration bins): a draft draws it as stored and records the
epochs it holds as a reason.
"""

import argparse
import logging
import string
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

import continuum_swr_replay.visualization.figure_utilities as figure_utilities
from continuum_swr_replay.analysis.event_properties.triggered_analysis import (
    TRIGGERED_SIGNALS,
)
from continuum_swr_replay.reported.formatting import format_number
from continuum_swr_replay.visualization.decoder_quality_panels import (
    draw_decoded_distance,
    draw_hpd,
    draw_nonlocal_probability,
    draw_state_calibration,
    draw_state_fractions,
)
from continuum_swr_replay.visualization.detector_overlap_panels import (
    draw_boundary_timing,
    draw_detector_agreement,
)
from continuum_swr_replay.visualization.draft_inputs import (
    DRAFT_HELP,
    DraftReading,
)
from continuum_swr_replay.visualization.events_figure_inputs import (
    read_supp_figure02_inputs,
)
from continuum_swr_replay.visualization.figure_utilities import save_figure
from continuum_swr_replay.visualization.heldout_gain_panels import (
    draw_four_decoders,
    draw_left_out_split,
    draw_outside_swr_series,
)
from continuum_swr_replay.visualization.panel_export import (
    PanelExport,
    add_panel_options,
)
from continuum_swr_replay.visualization.panel_layout import (
    fit_full_width,
    fit_panel,
    letter_layout,
    panel_spans,
    place_letters,
)
from continuum_swr_replay.visualization.publication_style import (
    FULL_WIDTH_IN,
    check_full_width,
    check_journal_limits,
    check_placement,
    set_publication_style,
)
from continuum_swr_replay.visualization.rule_sweep_panels import draw_rule_sweep
from continuum_swr_replay.visualization.series_figure_standards import (
    draw_kind_legend,
)
from continuum_swr_replay.visualization.signal_share_panels import (
    draw_nonlocal_mua,
)
from continuum_swr_replay.visualization.triggered_panels import (
    draw_event_traces,
    draw_no_spike_mua,
)

# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

# Inches: the full page width, six rows (the module's docstring).
HEIGHT = 7.7


COLUMNS = {
    "a": -0.0036, "b": 0.322, "c": 0.570, "d": 0.774,
    "a2": 0.252, "a3": 0.446, "a4": 0.622, "a5": 0.828,
}  # fmt: skip
"""Where the drawings of the panels of each letter column start (figure width;
convention 10): the rows' first panels (``a``, at the figure's edge: it is
saved cropped to its ink), three columns the later rows' panels share (``b``,
``c``, ``d``), and the first row's second to fifth panels (``a2`` to ``a5``),
five panels that share no column with the rows below."""
LAYOUT = (
    (
        (0.8525, 0.925),
        (
            ("state_calibration", "a", 0.232),
            ("no_spike_mua", "a2", 0.430),
            ("nonlocal_probability", "a3", 0.606),
            ("decoded_distance", "a4", 0.808),
            ("state_fractions", "a5", 0.9935),
        ),
    ),
    (
        (0.6673, 0.7693),
        (
            ("rule_sweep", "a", 0.53),
            ("boundary_timing", "c", 0.9871),
        ),
    ),
    (
        (0.4758, 0.5654),
        (
            ("nonlocal_mua", "a", 0.2971),
            ("left_out_split", "b", 0.545),
            ("outside_distance", "c", 0.98),
        ),
    ),
    (
        (0.338, 0.3927),
        (
            ("event_traces", "a", 0.7226),
            ("hpd", "d", 0.9878),
        ),
    ),
    (
        (0.1945, 0.2541),
        (("four_decoders", "a", 0.98),),
    ),
    (
        (0.0116, 0.113),
        (("detector_agreement", "a", 0.98),),
    ),
)
"""The figure's rows, top to bottom: each row's frames' bottom and top (figure
height), then its panels left to right, each with the column where its drawing
starts (:data:`COLUMNS`) and where it ends (figure width), as
``panel_layout.panel_spans`` reads them. Read in this order the panels are in
the order the text cites them, so their letters follow from it."""
PANELS = tuple(panel for _, row in LAYOUT for panel, _, _ in row)
"""The panels in the order the text cites them."""
LETTERS = dict(zip(PANELS, string.ascii_lowercase, strict=False))
PANEL_GRIDS = {
    "boundary_timing": (1, 2),
    "nonlocal_mua": (2, 1),
    "rule_sweep": (2, 3),
    "event_traces": (1, len(TRIGGERED_SIGNALS)),
    "four_decoders": (1, 3),
}
"""The panels drawn on several axes in their frame: rows and columns."""
PANEL_ROW_SHARES = {"rule_sweep": (2.2, 1), "nonlocal_mua": (1.2, 1)}
"""The heights of a stacked panel's rows, as shares (equal when not named)."""
ROW_GAP = 0.1
"""The gap between a stacked panel's rows, as a share of its frame's height."""
PANEL_COLUMN_SHARES = {
    "boundary_timing": (1.15, 1.0),
    "four_decoders": (0.7, 1.6, 0.35),
}
"""The widths of a panel's columns, as shares (equal when not named): the
timing panel's drawing and bars, and the fourth-decoder panel's three axes."""
PANEL_COLUMN_GAPS = {
    "rule_sweep": 0.375,
    "boundary_timing": 0.0619,
    "event_traces": 0.75,
    "four_decoders": 0.7059,
}
"""The gap between a panel's columns of axes, as a share of their mean width
(``panel_layout.fit_panel``)."""

# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------


def _n_axes(panel: str) -> int:
    rows, columns = PANEL_GRIDS.get(panel, (1, 1))
    return rows * columns


def panel_axes(fig: Figure, panel: str) -> list[Axes]:
    """A panel's axes of a figure :func:`generate_figure` made, row by row
    (several for a panel of :data:`PANEL_GRIDS`)."""
    start = sum(_n_axes(p) for p in PANELS[: PANELS.index(panel)])
    return fig.axes[start : start + _n_axes(panel)]


def generate_figure(inputs: dict) -> Figure:
    """Build the figure from ``events_figure_inputs.read_supp_figure02_inputs``, the panels in :data:`PANELS`'
    order and laid out by :data:`LAYOUT`."""
    heights = {panel: span for span, row in LAYOUT for panel, _, _ in row}
    spans = panel_spans([row for _, row in LAYOUT], COLUMNS)
    fig = plt.figure(figsize=(FULL_WIDTH_IN, HEIGHT))
    axes = {}
    columns = {}
    for panel in PANELS:  # the axes in the panels' order (panel_axes)
        (bottom, top), (left, right) = heights[panel], spans[panel]
        rows, n_columns = PANEL_GRIDS.get(panel, (1, 1))
        shares = np.asarray(PANEL_ROW_SHARES.get(panel, (1,) * rows), dtype=float)
        frame_heights = (
            (top - bottom) * (1 - ROW_GAP * (rows - 1)) * shares / shares.sum()
        )
        tops = (
            top
            - np.concatenate([[0.0], np.cumsum(frame_heights[:-1])])
            - np.arange(rows) * ROW_GAP * (top - bottom)
        )
        axes[panel] = [
            fig.add_axes(
                (left, tops[r] - frame_heights[r], right - left, frame_heights[r])
            )
            for r in range(rows)
            for _ in range(n_columns)
        ]
        columns[panel] = [axes[panel][c::n_columns] for c in range(n_columns)]

    def fit(panel: str) -> None:
        fit_panel(
            fig,
            columns[panel],
            *spans[panel],
            weights=PANEL_COLUMN_SHARES.get(panel),
            gap=PANEL_COLUMN_GAPS.get(panel, 0.0),
        )

    # placed once before they are drawn, so that a panel that places a text
    # by its axes' positions sees their proportions, then again on what they
    # draw. An empty frame's default tick labels need not settle (a label at
    # the frame's edge comes and goes with its width); the second fit must.
    for panel in PANELS:
        try:
            fit(panel)
        except ValueError:
            pass
    draw_state_calibration(axes["state_calibration"][0], inputs["state_calibration"])
    draw_no_spike_mua(axes["no_spike_mua"][0], inputs["no_spike_mua"])
    draw_nonlocal_probability(
        axes["nonlocal_probability"][0], inputs["nonlocal_probability"]
    )
    draw_decoded_distance(axes["decoded_distance"][0], *inputs["decoded_distance"])
    draw_state_fractions(axes["state_fractions"][0], inputs["state_fractions"])
    draw_rule_sweep(axes["rule_sweep"], inputs["rule_sweep"])
    draw_boundary_timing(
        *axes["boundary_timing"],
        inputs["boundary_timing"],
        percent_text=lambda share: format_number(share, "pctnum"),
    )
    draw_nonlocal_mua(
        *axes["nonlocal_mua"],
        *inputs["nonlocal_mua"],
        percent_text=lambda share: format_number(share, "pctnum"),
    )
    draw_left_out_split(axes["left_out_split"][0], inputs["left_out_split"])
    draw_outside_swr_series(axes["outside_distance"][0], *inputs["outside_distance"])
    draw_event_traces(axes["event_traces"], inputs["event_traces"])
    draw_hpd(axes["hpd"][0], inputs["hpd"])
    draw_four_decoders(axes["four_decoders"], inputs["four_decoders"])
    draw_detector_agreement(axes["detector_agreement"][0], inputs["detector_agreement"])

    def fit_panels() -> None:
        for panel in PANELS:
            fit(panel)

    fit_panels()
    # the saved width is the journal's full width: the panels are fitted
    # again at each width, before the letters are placed
    fit_full_width(fig, relayout=fit_panels)
    fig.draw_without_rendering()
    panels = {LETTERS[panel]: panel_list for panel, panel_list in axes.items()}
    letter_rows, letter_columns = letter_layout([row for _, row in LAYOUT], LETTERS)
    place_letters(
        fig,
        panels,
        rows=letter_rows,
        columns=list(letter_columns.values()),
    )
    check_placement(fig, panels)
    draw_kind_legend(fig, inputs["events_by_kind"])
    return fig


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("paper/figures/supp_figure02")
    )
    parser.add_argument("--draft", action="store_true", help=DRAFT_HELP)
    add_panel_options(parser)
    args = parser.parse_args(argv)
    exporter = PanelExport(args, __file__)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        datefmt="%d-%b-%y %H:%M:%S",
    )
    figure_utilities.set_figure_defaults(context="paper")
    set_publication_style()
    reading = DraftReading(args.draft)
    inputs = read_supp_figure02_inputs(LETTERS, reading)
    # the commit is read before the figure's own files are overwritten
    record = figure_utilities.figure_record(
        "supp_figure02", __file__, inputs["record"], reading=reading
    )
    fig = generate_figure(inputs)
    reading.finish(fig)
    check_journal_limits(fig)
    check_full_width(fig)
    logging.info(f"Saving to {args.output_dir}...")
    save_figure(fig, "supp_figure02", base_dir=args.output_dir)
    figure_utilities.write_figure_record(record, args.output_dir)
    exporter.export(fig, "supp_figure02", record)
    plt.close("all")


if __name__ == "__main__":
    main()
