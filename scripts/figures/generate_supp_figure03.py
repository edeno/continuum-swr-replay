#!/usr/bin/env python
"""Generate Supplementary Figure S3, the supplement to Figure 3: example events
of each kind, how fast their position distribution moves, which of their
content is at a well far from the animal and in which patch, how many wells an
event represents and how many patches it spans, where its content starts and
ends, and slow and fast gamma during them.

The immobile non-local events of the canonical event table that start inside
a well visit (``cohort_selection.select_visit_context``), split by whether
they overlap an SWR. The panels follow the text of Figure 3.

a — Six example events of the example session (``events_figure_inputs.SUPP_FIGURE03_EXAMPLES``,
    ``parameters.EXAMPLE_EPOCH``), three with no SWR whose content stays at one
    remote place and three with an SWR whose content extends, each a column as
    in Figure 2b (``visualization.example_event_panels.draw_examples``): the
    ripple trace with the SWR threshold and the SWRs, the tetrodes' spikes with
    the event shaded, the decoded position with the animal's (magenta) and the
    linearized track, and the state probabilities.

b — How fast the position distribution moves, no-SWR against SWR events: each
    event's transport-slope speed (``event_speed.transport_slope_speed``; the
    event-speed run, ``scripts/event_properties/measure_event_speed.py``), the
    slope, at least 0, of the earth mover's distance on the track between the
    Continuous-state position distributions of two of its time bins against
    their lag, over lags of 10 to 20 ms. Figure 3c draws the speed of the MAP
    position; this one reads the whole distribution and sets aside the
    bin-to-bin difference that does not grow with the lag. The percent of a
    class's events at or below each speed (the bins of
    ``event_statistics.TRANSPORT_SPEED_BIN_EDGES_CM_S`` summed), a thin line
    per animal and their mean in bold
    (``event_statistics.property_distribution`` of the transport-slope speed), over the events that
    have a speed: one too short for three lags, or with too few time bins that
    are mostly Continuous, has none.

c — The share of each kind's content time at a well, apart for the wells far
    from the animal (remote) and the animal's own: every one of these events
    happens with the animal at a well, so content at "a well" (Figure 3f) could
    be content at the animal's. Each animal's share for no-SWR and for SWR
    events, joined by a line, and the animals' mean (a bar)
    (``content_along_arms.content_place_shares`` of the content-mass run, the
    events summary's ``*_content_remote_well_fraction`` and
    ``*_content_own_well_fraction``; a well is within 20 cm, far is more than
    20 cm from the animal along the track), with the mean's 95 % interval as a
    line beside the dots (``content_along_arms.place_share_intervals``).

d — Whether an event represents one location: the share of each kind's events
    that represent no well, one well, and two or more, where an event
    represents a well when at least a tenth of its content time
    (``content_along_arms.WELL_CONTENT_SHARE``) is within 20 cm of it; bars the
    animals' mean, dots the animals (``content_along_arms.well_count_shares``).

e — Which patch the content is in: the share of each kind's content time in
    the animal's own patch (the patch of the well it is at) and in the other
    two, which lie beyond the center junction, at the wells and off them; bars
    the animals' mean, dots the animals
    (``content_along_arms.patch_content_shares``). Content spread evenly over
    the track would put a third in the animal's patch.

f — How much of the track an event spans: the share of each kind's events
    whose content is in one patch, in two and in all three, a patch counting
    when it holds at least a tenth of the event's content time
    (``content_along_arms.event_patch_counts``, ``patch_count_shares``).

g — Where content starts and where it ends: the share of each kind's events
    whose content at the first time bin, and at the last, is near the animal
    (within 20 cm) and at a remote well (``content_along_arms.event_start_end``,
    ``start_end_shares``; the decode's most probable place at that time bin).

h — Whether the events whose content stays in one place are the ones at a
    remote well: the mean share of an event's content time at a remote well, by
    the event's spatial extent (the classes of
    ``content_along_arms.EXTENT_BIN_EDGES_CM``; Figure 3b draws the extent), a
    thin line per animal and their mean in bold
    (``content_along_arms.remote_well_share_by_extent``: event, then epoch,
    then animal).

i, j — Whether the two kinds differ in the local field potential: for each
    band of ``gamma_power.GAMMA_BANDS`` (i, slow gamma; j, fast gamma), the
    band's z-scored power around event starts, each kind, drawn as Figure 2g
    draws ripple power and theta: the line is the mean over animals of each
    animal's median (the median over its epochs of the epoch's median over its
    events), the band the same of the quartiles
    (``triggered_analysis.stored_triggered_curves`` of the windows
    ``scripts/event_properties/measure_gamma_trigger_windows.py`` stores, made
    as Figure 2g's are: a window that touches excluded time is left out). The dashed
    lines are the band's level in quiet rest inside a well visit (gray) and
    while running (black) (``event_statistics.reference_medians``). The events
    summary's ``<band>_animals_*`` counts compare each animal's level over
    whole events with windows of the events' length
    (``paper/reported/events.json``); no panel draws those.

Usage
-----
    python scripts/figures/generate_supp_figure03.py
    python scripts/figures/generate_supp_figure03.py --draft

``--draft`` renders a marked draft, as Figure 3's (``generate_figure03.py``):
the stored per-epoch event inputs were made before the canonical tables'
rebuild and hold epochs outside the cohort, which the script refuses without
it. A draft reads the events of the analyzed epochs and those epochs' part of
each input only (``visualization/draft_inputs.py``), carries the draft's
mark, and records the mark's sentence, the epochs read and why an input is
stale in ``supp_figure03.provenance.json`` (``figure_utilities.figure_record``),
beside the commit that drew it and each input read with its sha256 or its
manifest's (``events_figure_inputs.SUPP_FIGURE03_INPUTS``).

The figure follows the standards of Figures 3 to 6 (``docs/figure-pipeline.md``):
it is saved at the journal's full width (``panel_layout.fit_full_width``,
``publication_style.check_full_width``), and the two kinds are named once, in
the strip above the panels, with their numbers of events in the event table
(``series_figure_standards.draw_kind_legend``, ``events_in_table``).
"""

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import continuum_swr_replay.visualization.figure_utilities as figure_utilities
from continuum_swr_replay.visualization.content_along_arms_panels import (
    draw_kind_class_bars,
    draw_remote_well_by_extent,
    draw_well_shares,
)
from continuum_swr_replay.visualization.draft_inputs import (
    DRAFT_HELP,
    DraftReading,
)
from continuum_swr_replay.visualization.event_property_panels import (
    draw_transport_speed,
)
from continuum_swr_replay.visualization.events_figure_inputs import (
    read_supp_figure03_inputs,
)
from continuum_swr_replay.visualization.example_event_panels import draw_examples
from continuum_swr_replay.visualization.figure_utilities import (
    figure_record,
    save_checked,
)
from continuum_swr_replay.visualization.palettes import (
    REFERENCE_COLOR,
)
from continuum_swr_replay.visualization.panel_export import (
    PanelExport,
    add_panel_options,
)
from continuum_swr_replay.visualization.panel_layout import (
    add_panel_axes,
    fit_full_width,
    place_letters,
)
from continuum_swr_replay.visualization.publication_style import (
    FULL_WIDTH_IN,
    SMALL_SIZE,
    check_placement,
    set_publication_style,
)
from continuum_swr_replay.visualization.series_figure_standards import (
    draw_kind_legend,
)
from continuum_swr_replay.visualization.triggered_panels import SIGNALS, draw_gamma

# Inches. The figure is made ``FULL_WIDTH_IN`` wide and its saved width fitted
# to the journal's full width; the journal's page is 20 cm tall with the saving
# margin, and the kinds' legend takes the room above the panels.
HEIGHT = 7.6
KIND_LEGEND_ROOM_IN = 0.26


# Panels d to g, each a share per class and kind: the input of
# ``events_figure_inputs.read_supp_figure03_inputs``, then
# ``content_along_arms_panels.draw_kind_class_bars``' labels, title, y label and
# group names.
CLASS_PANELS = {
    "d": ("well_counts", ["none", "one", "two\nor more"],
          "Wells an event represents", "Events (%)", ()),
    "e": ("patch_content", ["wells", "other", "wells", "other"],
          "Content by patch", "Content time (%)", ("own patch", "other patches")),
    "f": ("patch_counts", ["one", "two", "three"],
          "Patches an event spans", "Events (%)", ()),
    "g": ("start_end", ["starts", "ends", "starts", "ends"],
          "Where content starts and ends", "Events (%)",
          ("near the animal", "at a remote well")),
}  # fmt: skip


def generate_figure(inputs: dict):
    """Build the figure from ``events_figure_inputs.read_supp_figure03_inputs``: the panels, the saved width
    fitted to the journal's full width (``panel_layout.fit_full_width``), the
    letters, the kinds named above the panels with their numbers of events
    (``series_figure_standards.draw_kind_legend``)."""
    fig = plt.figure(figsize=(FULL_WIDTH_IN, HEIGHT))
    outer = fig.add_gridspec(
        4, 1, height_ratios=[1.5, 1.0, 1.0, 1.0], hspace=0.62,
        left=0.09, right=0.99, top=0.975 - KIND_LEGEND_ROOM_IN / HEIGHT,
        bottom=0.055,
    )  # fmt: skip
    session = inputs["session"]
    max_pos = float(np.ceil(session["data"]["position_info"].linear_position.max()))
    examples = draw_examples(fig, outer[0], session, inputs["examples"], max_pos)
    ax_a = examples[0][0]
    rows = [outer[k].subgridspec(1, 3, wspace=0.5) for k in (1, 2, 3)]
    ax_b, ax_c, ax_d, ax_e, ax_f, ax_g, ax_h, ax_i, ax_j = (
        fig.add_subplot(row[k]) for row in rows for k in range(3)
    )
    draw_transport_speed(ax_b, inputs["speed"])
    draw_well_shares(ax_c, inputs["places"], inputs["place_intervals"])
    for ax, (key, *how) in zip(
        (ax_d, ax_e, ax_f, ax_g), CLASS_PANELS.values(), strict=True
    ):
        draw_kind_class_bars(ax, inputs[key], *how)
    draw_remote_well_by_extent(ax_h, inputs["by_extent"])
    draw_gamma((ax_i, ax_j), inputs["gamma"], inputs["gamma_levels"])
    # the dashed lines' names, in the fast-gamma panel, where the two levels
    # are apart (in slow gamma they nearly coincide)
    for regime, color in (("rest", REFERENCE_COLOR), ("running", "k")):
        ax_j.annotate(
            "quiet rest" if regime == "rest" else regime,
            (0.03, inputs["gamma_levels"].loc[SIGNALS[1][0], regime]),
            xycoords=ax_j.get_yaxis_transform(), xytext=(0, 1),
            textcoords="offset points", ha="left", va="bottom", color=color,
            fontsize=SMALL_SIZE,
        )  # fmt: skip
    # the saved width is the journal's full width: the panels take the room
    fit_full_width(fig)
    panels = {
        "a": [ax_a], "b": [ax_b], "c": [ax_c], "d": [ax_d], "e": [ax_e],
        "f": [ax_f], "g": [ax_g], "h": [ax_h], "i": [ax_i], "j": [ax_j],
    }  # fmt: skip
    place_letters(
        fig, panels, rows=["a", "bcd", "efg", "hij"], columns=["abeh", "cfi", "dgj"]
    )
    check_placement(fig, panels)
    # the rest of what panel a draws, for its export on its own
    add_panel_axes(fig, {"a": [ax for column in examples for ax in column]})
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
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("paper/figures/supp_figure03")
    )
    parser.add_argument("--draft", action="store_true", help=DRAFT_HELP)
    add_panel_options(parser)
    args = parser.parse_args(argv)
    exporter = PanelExport(args, __file__)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reading = DraftReading(args.draft)
    inputs = read_supp_figure03_inputs(reading)
    # the commit is read before the figure's own files are overwritten
    record = figure_record(
        "supp_figure03",
        __file__,
        inputs["record"]["inputs"],
        reading=reading,
        details=inputs["record"]["details"],
    )
    fig = generate_figure(inputs)
    reading.finish(fig)
    save_checked(fig, "supp_figure03", args.output_dir, record)
    exporter.export(fig, "supp_figure03", record)
    plt.close("all")


if __name__ == "__main__":
    main()
