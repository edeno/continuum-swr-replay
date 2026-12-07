#!/usr/bin/env python
"""Generate Figure 1: the switching state-space model for non-local detection.

The figure explains the model and then shows it at work on simulated data:

    a: the four discrete states (Local, No-Spike, and the two non-local states,
       Continuous and Fragmented) and the transitions between them
    b: how each state scores the same spikes — the likelihood of the spikes over
       position, the positions each state allows, and the evidence that results,
       in three scenarios
    c: how the represented position moves within each state
    d: a simulated run — raster, decoded position, state probabilities,
       non-local probability, speed
    e: one example of each kind of simulated spiking in d, at a millisecond
       scale — raster, decoded position, the four state probabilities

The narrative is: what the states are -> how they score spikes -> how their
positions move -> what the model reports over a run -> what each state looks
like inside an event.

Panels a-c are schematics drawn from illustrative curves, not from a fit. Panels
d and e are one simulated run and its decode,
``analysis.detection.simulated_run.simulate_and_decode``; this script only
chooses what to show of it and draws it.

The figure is saved at the journal's full width (17.2 to 17.4 cm;
``panel_layout.fit_full_width``, ``publication_style.check_full_width``), as
every paper figure is, and beside it ``figure01.provenance.json``
(``figure_utilities.figure_record``): the commit it was drawn at and, in its
details, the simulated run's settings (:data:`SIMULATION`).

Usage:
    python scripts/figures/generate_figure01.py
    python scripts/figures/generate_figure01.py --output-dir paper/figures/figure01
"""

import argparse
import os
from collections.abc import Sequence
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from continuum_swr_replay.analysis.detection.simulated_run import (
    DecodedSimulation,
    simulate_and_decode,
)
from continuum_swr_replay.visualization.figure_utilities import (
    figure_record,
    save_figure,
    set_figure_defaults,
    write_figure_record,
)
from continuum_swr_replay.visualization.panel_export import (
    PanelExport,
    add_panel_options,
)
from continuum_swr_replay.visualization.panel_layout import (
    add_panel_examples,
    fit_full_width,
    place_letters,
)
from continuum_swr_replay.visualization.publication_style import (
    FULL_WIDTH_IN,
    check_full_width,
    check_placement,
    drawn_extent,
    set_publication_style,
)
from continuum_swr_replay.visualization.simulated_run_panels import (
    DATA_LEFT,
    DATA_RIGHT,
    axes_added,
    choose_state_examples,
    plot_simulated_run,
    plot_state_examples,
    posterior_color_limit,
    space_rows_evenly,
)
from continuum_swr_replay.visualization.state_model_diagrams import (
    STATE_DIAGRAM_HEIGHT,
    plot_position_transitions,
    plot_spike_scoring,
    plot_state_diagram,
)

# The panels are drawn by ``visualization.state_model_diagrams`` (a to c) and
# ``visualization.simulated_run_panels`` (d and e); this script places them.

# Inches. The figure saves at about 19.9 cm tall: within the 20 cm height Cell
# Press recommends so that the legend fits on the page. It is made
# ``FULL_WIDTH_IN`` wide and its saved width fitted to the journal's full width.
FIGURE_HEIGHT = 7.8

SIMULATION = {"n_neurons": 30, "seed": 0}
"""The simulated run panels d and e draw: its number of place cells and the
seed of its random generator (``simulated_run.simulate_and_decode``'s
arguments), recorded beside the figure."""


# ═══════════════════════════════════════════════════════════════════════════
# Main Figure Assembly
# ═══════════════════════════════════════════════════════════════════════════


def place_state_diagram(fig: Figure, ax_a: Axes, axes_d: Sequence[Axes]) -> None:
    """Panel a at its height, as wide as the state diagram's shape
    (:data:`STATE_DIAGRAM_HEIGHT`) makes it at the figure's width, starting at
    the left edge of panel d's labels."""
    fig.draw_without_rendering()
    box = ax_a.get_position(original=True)
    width = box.height * fig.get_figheight() / STATE_DIAGRAM_HEIGHT / fig.get_figwidth()
    ax_a.set_position((drawn_extent(fig, axes_d).x0, box.y0, width, box.height))
    fig.draw_without_rendering()


def generate_figure(sim: DecodedSimulation) -> Figure:
    """Generate complete Figure 1.

    Parameters
    ----------
    sim : DecodedSimulation
        The default simulated run and its decode (``simulate_and_decode()``):
        the labels of panels d and e are placed for it.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Its saved width fitted to the journal's full width
        (``panel_layout.fit_full_width``); its texts and panels run into no
        other (``check_placement``).
    """
    examples = choose_state_examples(sim)
    # the scale of the non-local posterior inside the non-local events
    posterior_vmax = posterior_color_limit(
        sim.non_local_posterior, sim.time, sim.non_local_events
    )

    # The rows are placed by hand below, from what each one draws, so the
    # automatic layout the paper defaults switch on must be off.
    fig = plt.figure(figsize=(FULL_WIDTH_IN, FIGURE_HEIGHT), dpi=450, layout="none")

    # Provisional vertical positions; the rows are re-spaced below.
    gs_bc = fig.add_gridspec(
        1,
        2,
        left=0.326,
        right=0.955,
        top=0.93,
        bottom=0.755,
        width_ratios=[2.5, 1.45],
        wspace=0.194,
    )
    gs_d = fig.add_gridspec(
        1, 1, left=DATA_LEFT, right=DATA_RIGHT, top=0.66, bottom=0.36
    )
    gs_e = fig.add_gridspec(
        1, 1, left=DATA_LEFT, right=DATA_RIGHT, top=0.30, bottom=0.055
    )
    axes_b = axes_added(fig, lambda: plot_spike_scoring(fig, gs_bc[0]))
    axes_c = axes_added(fig, lambda: plot_position_transitions(fig, gs_bc[1]))
    axes_d = axes_added(
        fig, lambda: plot_simulated_run(fig, gs_d[0], sim, examples, posterior_vmax)
    )
    axes_e = axes_added(
        fig, lambda: plot_state_examples(fig, gs_e[0], sim, examples, posterior_vmax)
    )
    fig.align_ylabels([*axes_d, *axes_e[:3]])
    fig.draw_without_rendering()

    # Panel a is as tall as panel b's drawing (the top of its plots to the bottom
    # of its axis label) and starts at the left edge of panel d's labels.
    top = axes_b[0].get_position().y1
    bottom = drawn_extent(fig, axes_b).y0
    ax_a = fig.add_axes((0.0, bottom, 1.0, top - bottom))
    plot_state_diagram(ax_a)
    place_state_diagram(fig, ax_a, axes_d)

    # Equal gaps between the rows, measured from one row's drawing to the next's.
    rows = [[ax_a, *axes_b, *axes_c], axes_d, axes_e]
    space_rows_evenly(fig, rows)
    # the saved width is the journal's full width: the panels take the room,
    # panel a keeps its shape
    fit_full_width(fig, relayout=lambda: place_state_diagram(fig, ax_a, axes_d))

    # Panel letters: a, d and e share a left edge; a, b and c share a top edge.
    # The figure is at the journal's full height: no letter adds to it.
    panels = {"a": [ax_a], "b": axes_b, "c": axes_c, "d": axes_d, "e": axes_e}
    place_letters(
        fig,
        panels,
        rows=["abc"],
        columns=["ade"],
        ceiling=drawn_extent(fig, rows[0]).y1,
    )
    check_placement(fig, panels)
    # e is a row of examples, each its three axes (top to bottom)
    add_panel_examples(fig, "e", [axes_e[k : k + 3] for k in range(0, len(axes_e), 3)])

    return fig


def main(argv: Sequence[str] | None = None) -> None:
    set_figure_defaults(context="paper")
    set_publication_style()
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("paper/figures/figure01"),
    )
    parser.add_argument("--dpi", type=int, default=450)
    parser.add_argument("--show", action="store_true")

    add_panel_options(parser)
    args = parser.parse_args(argv)
    exporter = PanelExport(args, __file__)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("Simulating and decoding (EM)...")
    fig = generate_figure(simulate_and_decode(**SIMULATION))
    # the commit is read before the figure's own files are overwritten
    record = figure_record("figure01", __file__, [], details={"simulation": SIMULATION})

    print(f"Saving to {args.output_dir}...")
    check_full_width(fig)
    save_figure(fig, "figure01", base_dir=args.output_dir, dpi=args.dpi)
    write_figure_record(record, args.output_dir)
    exporter.export(fig, "figure01", record)

    if args.show:
        plt.show()
    else:
        plt.close("all")

    print("Done.")


if __name__ == "__main__":
    main()
