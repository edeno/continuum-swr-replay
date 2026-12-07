#!/usr/bin/env python
"""Supplementary Figure S1, the supplement to Figure 1: a sliding-window
sequence detector on the same run.

Figure 1 shows how the switching state-space model works on a simulated run.
This figure runs the published sliding-window sequence detector (Widloski &
Foster; ``analysis.detection.memoryless_sequence``) beside it, on replays whose
shape is known:

    a: seven simulated events at a millisecond scale — raster, each detector's
       decoded position, and three rows of events: what was simulated, what the
       sliding-window detector reports, what the state-space model reports
    b: the share of injected replays each detector reports, by how far the
       replay travels and how long it lasts
    c: the share of replays whose onset or offset error is beyond each size
    d: each detector's position error against the replay's speed

The narrative is: the sliding-window detector asks whether the decoded position
moves far enough for long enough, so it declines a replay that is short in
path, held still or scattered, and it reports the ones it finds too long; the
state-space model asks where the spikes point, and reports each.

Panel a is one recording and its two decodes,
``memoryless_sequence.comparison_simulation.simulate_and_decode``: Figure 1's
run with four replays drawn in, its model and event rule, and the sliding-window
detector at its published
settings, reading the same place fields. Panels b-d read the aggregates of
``scripts/detection/sweep_memoryless_detection.py``, which wrote replays of
chosen path length, duration and distance from the animal one at a
time into that run; re-run the sweep to change them. The timing panels read
them through ``memoryless_sequence.sweep_statistics``, which the detection
summary reports from.

The figure's numbers are reported values (``continuum_swr_replay.reported.detection``):
the sweep's from its CSV, the labeled recording's from the JSON this script
writes (:data:`RECORDING_NUMBERS_PATH`,
``memoryless_sequence.recording_statistics.recording_numbers``). What the
panels' titles say about an event is read from the data, and where the figure
commits to a verdict the script checks it and stops rather than draw a figure
that contradicts itself (:func:`check_recording_claims`,
``sweep_statistics.check_summary_claims``).

The figure is saved at the journal's full width (17.2 to 17.4 cm;
``panel_layout.fit_full_width``, ``publication_style.check_full_width``), as
every paper figure is, and beside it ``supp_figure01.provenance.json``
(``figure_utilities.figure_record``): the commit it was drawn at, the sweep
summary's sha256 and, in its details, the simulated recording's settings (its
place cells, the seed of the run and of the sliding window's shuffles, the
sliding window's settings; :func:`figure_details`).

Usage:
    python scripts/figures/generate_supp_figure01.py
"""

import argparse
import inspect
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from continuum_swr_replay.analysis.detection.memoryless_sequence import (
    sweep_statistics,
)
from continuum_swr_replay.analysis.detection.memoryless_sequence.comparison_claims import (
    check_caption_settings,
    check_recording_claims,
    simulated_events,
    write_recording_numbers,
)
from continuum_swr_replay.analysis.detection.memoryless_sequence.comparison_simulation import (
    CONFIG,
    N_NEURONS,
    simulate_and_decode,
)
from continuum_swr_replay.analysis.detection.memoryless_sequence.recording_statistics import (
    recording_numbers,
)
from continuum_swr_replay.analysis.detection.memoryless_sequence.sweep import (
    SHUFFLE_RUN_SEED,
)
from continuum_swr_replay.analysis.detection.simulated_run import simulate_run
from continuum_swr_replay.runs.device import default_jax_platforms
from continuum_swr_replay.runs.provenance import produced_by
from continuum_swr_replay.visualization.figure_utilities import (
    figure_record,
    save_figure,
    set_figure_defaults,
    write_figure_record,
)
from continuum_swr_replay.visualization.memoryless_comparison_panels import (
    plot_examples,
    plot_sweep,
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
    set_publication_style,
)
from continuum_swr_replay.visualization.simulated_run_panels import (
    axes_added,
    posterior_color_limit,
    space_rows_evenly,
)

SUMMARY_PATH = Path("paper/reported/inputs/detection/detection_sweep_summary.csv")
"""Aggregates of the replay sweep, drawn in panels b-d."""

RECORDING_NUMBERS_PATH = Path(
    "paper/reported/inputs/detection/memoryless_comparison_recording.json"
)
"""The numbers reported about the one labeled recording (panel a)
(``recording_statistics.recording_numbers``), which this script writes; the
detection summary reads them."""

# the journal's full width, in DejaVu Sans too (the font of a machine without
# Arial, whose letters are wider).
FIGURE_HEIGHT = 5.9
# The data axes of the panels that span the figure, in figure fractions: wider
# margins than Figure 1's, for the event rows' names.
DATA_LEFT, DATA_RIGHT = 0.12, 0.975
# The sweep's row needs less room on its left than the examples' row, whose
# first column carries the event rows' names.
SWEEP_LEFT = 0.085


# ═══════════════════════════════════════════════════════════════════════════
# Main Figure Assembly
# ═══════════════════════════════════════════════════════════════════════════


def make_figure(summary: pd.DataFrame, decoded: dict) -> Figure:
    """Draw the figure from the sweep's summary and the labeled recording.

    Parameters
    ----------
    summary : pd.DataFrame
        The replay sweep's aggregates (:data:`SUMMARY_PATH`).
    decoded : dict
        ``comparison_simulation.simulate_and_decode``'s, at ``N_NEURONS`` and
        ``CONFIG``.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Its saved width fitted to the journal's full width
        (``panel_layout.fit_full_width``); its texts and panels run into no
        other (``check_placement``).
    """
    check_recording_claims(decoded, CONFIG)
    state_space_vmax = posterior_color_limit(
        decoded["state_space_posterior"],
        decoded["time"],
        decoded["state_space_intervals"],
    )
    sliding_vmax = posterior_color_limit(
        decoded["posterior"], decoded["midpoint_s"], simulated_events(decoded)
    )

    # The rows are placed by hand below, from what each one draws, so the
    # automatic layout the paper defaults switch on must be off.
    fig = plt.figure(figsize=(FULL_WIDTH_IN, FIGURE_HEIGHT), dpi=450, layout="none")

    # Provisional vertical positions; the rows are re-spaced below.
    gs_examples = fig.add_gridspec(
        1, 1, left=DATA_LEFT, right=DATA_RIGHT, top=0.90, bottom=0.42
    )
    gs_sweep = fig.add_gridspec(
        1, 1, left=SWEEP_LEFT, right=DATA_RIGHT, top=0.30, bottom=0.07
    )
    axes_examples = axes_added(
        fig,
        lambda: plot_examples(
            fig, gs_examples[0], decoded, sliding_vmax, state_space_vmax
        ),
    )
    axes_sweep = axes_added(fig, lambda: plot_sweep(fig, gs_sweep[0], summary))
    n_axes = 4  # an example's axes
    fig.align_ylabels(axes_examples[:n_axes])
    fig.draw_without_rendering()

    space_rows_evenly(fig, [axes_examples, axes_sweep])
    # the saved width is the journal's full width: the panels take the room
    fit_full_width(fig)

    # Panel letters: a and b share a left edge; the letters of the sweep's row
    # share its top edge. The two grids are one panel, as are onset and offset.
    panels = {
        "a": axes_examples,
        "b": axes_sweep[:3],
        "c": axes_sweep[3:5],
        "d": axes_sweep[5:],
    }
    place_letters(fig, panels, rows=["bcd"], columns=["ab"])
    check_placement(fig, panels)
    # a is a row of examples, each its four axes (top to bottom)
    add_panel_examples(
        fig,
        "a",
        [axes_examples[k : k + n_axes] for k in range(0, len(axes_examples), n_axes)],
    )
    return fig


def figure_details() -> dict:
    """What the figure's record holds beside the sweep summary it read
    (``figure_utilities.figure_record``): the simulated recording's settings
    (its place cells, the seed of the run, which ``comparison_simulation``
    draws at ``simulate_run``'s default, the seed of the sliding window's
    shuffles and the sliding window's settings)."""
    return {
        "simulation": {
            "n_neurons": N_NEURONS,
            "seed": inspect.signature(simulate_run).parameters["seed"].default,
            "shuffle_seed": SHUFFLE_RUN_SEED,
            "sliding_window": asdict(CONFIG),
        },
    }


def main(argv: Sequence[str] | None = None) -> None:
    # the CPU unless JAX_PLATFORMS names another
    set_figure_defaults(context="paper")
    set_publication_style()
    default_jax_platforms("cpu")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--summary", type=Path, default=SUMMARY_PATH)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("paper/figures/supp_figure01"),
    )
    parser.add_argument(
        "--recording-numbers", type=Path, default=RECORDING_NUMBERS_PATH
    )
    add_panel_options(parser)
    args = parser.parse_args(argv)
    exporter = PanelExport(args, __file__)

    if not args.summary.exists():
        raise FileNotFoundError(
            f"No summary at {args.summary}. Run "
            "`python scripts/detection/sweep_memoryless_detection.py` first."
        )
    summary = pd.read_csv(args.summary)
    # the commit is read before the figure's own files are overwritten
    record = figure_record(
        "supp_figure01", __file__, [args.summary], details=figure_details()
    )
    check_caption_settings(CONFIG)
    sweep_statistics.check_summary_claims(summary)
    decoded = simulate_and_decode(N_NEURONS, CONFIG)
    fig = make_figure(summary, decoded)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    check_full_width(fig)
    save_figure(fig, "supp_figure01", base_dir=args.output_dir)
    write_figure_record(record, args.output_dir)
    exporter.export(fig, "supp_figure01", record)
    plt.close(fig)
    write_recording_numbers(
        recording_numbers(decoded),
        N_NEURONS,
        args.recording_numbers,
        produced_by(__file__),
    )
    print(
        f"saved to {args.output_dir}; the recording's numbers to "
        f"{args.recording_numbers}"
    )


if __name__ == "__main__":
    main()
