#!/usr/bin/env python
"""Generate Figure 4: where the content of SWR and No SWR events lies on the
track.

The immobile non-local events of the canonical event table that start inside
a well visit (selected once, where the table is read, by
``cohort_selection.select_visit_context``), split by whether they overlap an
SWR. The two kinds are drawn apart in their colors (``palettes.COLORS``),
named once in the strip above the panels with their numbers of events in the
event table, as Figure 3 counts them (``series_figure_standards.events_in_table``);
a thin line per animal and the mean over the animals. Content is on arms, the
track segments; the wells are their end points. The lead split the content
figure in two (2026-12-04: a figure is at most 6.5 x 8 in): this figure is
its first row (Figure 4a to c before); how the content changes over a visit
and with experience is Figure 5 (``generate_figure05.py``).

    a — Where each kind's content is: its content time per cm along every
        arm, drawn on the track once per kind, against what content spread
        evenly over the track would give
        (``content_along_arms.log2_density_against_even``). The track names
        its center, a junction and a well, the ends of b's axis.
    b — Content time per cm from the center out to the junctions (trunk arms)
        and from the junctions out to the wells (leaf arms), against what
        content spread evenly over the track would give (the dashed line;
        ``content_along_arms.even_content``), the animals' mean and each
        animal's under it (thin lines), the parts of the arms within
        ``AT_WELL_CM`` (20 cm) of the center, of a patch junction and of a
        well marked by a gray bar along the axis, named once ("within 20
        cm"), and each kind's share of content time within ``AT_WELL_CM`` of a
        well (the summary's ``*_content_at_well_fraction``,
        ``content_along_arms.content_place_shares``,
        ``place_share_statistics``).
    c — Distance of the content from the animal. Each event's distance is the
        mean over its bins of the absolute distance (cm along the track) of
        the decoded place from the animal's (``mean_abs_ahead_behind_cm`` of
        the canonical event table). Its cumulative distribution on a log axis,
        the percent of a class's events whose content lies within each
        distance (the bins of ``event_statistics.DISTANCE_BIN_EDGES_CM``
        summed), a thin line per animal and their mean in bold
        (``event_statistics.content_distance_distribution``), with dotted
        lines at 20 cm (near) and 100 cm (remote, ``constants.REMOTE_CM``),
        each labeled: the heights there are the shares under 20 cm and under
        100 cm. The events summary reports each class's share under 20 cm, 20
        to 100 cm and 100 cm or more
        (``event_statistics.content_distance_band_statistics``; the
        ``content_distance_*`` values, tagged 4c).

Panels a and b place every event's content time on the arms: its position
distribution at each time bin, summed over its time bins
(``measure_content_mass_along_arms.py``;
``Processed-Data/content_mass_along_arms``), not each time bin's one most
probable place; they draw ``content_along_arms.content_density_along_arms``,
each epoch of an animal weighted the same and each animal the same (the
drawing: ``visualization/content_along_arms_panels.py``; a's content starts
:data:`A_LEFT_IN` from the figure's left edge, and b and c take the room this
frees, :func:`align_track_panel`). The animal is at a well in every one of
these events, so c answers what a and b leave open: whether the content at
wells is at the animal's own. Nothing is fitted here.

Usage
-----
    python scripts/figures/generate_figure04.py
    python scripts/figures/generate_figure04.py --draft

``--draft`` renders a marked draft, as Figure 3's (``generate_figure03.py``):
the stored ``content_mass_along_arms/`` output holds 242 epochs while the
epoch register analyzes 238; a draft reads the events of the analyzed epochs
and those epochs' files only and carries the draft's mark. The figure saves
beside itself what it read (``figure04.provenance.json``: the event table's
sha256, the content-mass folder, the track's epoch, and a draft's sentence
and epochs).
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

import continuum_swr_replay.visualization.figure_utilities as figure_utilities
from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    read_swr_table,
)
from continuum_swr_replay.analysis.event_properties.content_along_arms import (
    content_density_along_arms,
    content_place_shares,
    even_content,
    leaf_and_trunk_profiles,
    log2_density_against_even,
    place_share_statistics,
)
from continuum_swr_replay.analysis.event_properties.event_statistics import (
    AT_WELL_CM,
    content_distance_distribution,
)
from continuum_swr_replay.data_loaders.epoch_register import analyzed_epoch_files
from continuum_swr_replay.decoding.files import decode_paths
from continuum_swr_replay.paths import processed_data_dir
from continuum_swr_replay.reported.events.content import content_mass_along_arms
from continuum_swr_replay.reported.inputs import default_inputs, output_staleness
from continuum_swr_replay.runs.io import sha256_file, write_json
from continuum_swr_replay.runs.provenance import described_commit, produced_by
from continuum_swr_replay.visualization.content_along_arms_panels import (
    N_SEGMENTS,
    draw_content_distance,
    draw_density_tracks,
    draw_profiles,
    label_track,
)
from continuum_swr_replay.visualization.figure_utilities import save_figure
from continuum_swr_replay.visualization.panel_layout import (
    fit_full_width,
    place_letters,
)
from continuum_swr_replay.visualization.publication_style import (
    check_full_width,
    check_journal_limits,
    check_placement,
    draw_draft_mark,
    set_publication_style,
)
from continuum_swr_replay.visualization.series_figure_standards import (
    BOTTOM,
    LEFT,
    RIGHT,
    WIDTH,
    draw_kind_legend,
    events_in_table,
    set_title,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.figures._draft_inputs import (  # noqa: E402
    DRAFT_HELP,
    draft_record,
    figure_events,
    refuse_stale,
)

figure_utilities.set_figure_defaults(context="paper")
set_publication_style()

# The track drawn in panel a: one epoch's track graph (every epoch's arms run
# the same way, ``content_along_arms.check_arm_orientation``).
TRACK_EPOCH = "wilbur20210329_02_r1_HPC"


def read_event_inputs(draft: bool = False) -> dict:
    """The panels' inputs: the events' content time at each place, their
    content's distance from the animal and the track drawn in a, each
    kind's number of events in the event table (the legend's), and what was
    read (``"record"``).

    Without ``draft``, the event table and the content-mass folder must hold
    the epoch register's analyzed epochs (``_draft_inputs.figure_events``,
    ``epoch_register.analyzed_epoch_files``) and the content-mass run must
    be made from the current event table (``reported.inputs.output_staleness``,
    as the events summary checks it); with it, the events of those epochs and
    their content-mass files only, and the draft's record in ``"draft"``.
    """
    inputs = default_inputs()
    events = figure_events(
        read_swr_table(inputs.event_table), str(inputs.event_table), draft
    )
    folder = inputs.content_mass_along_arms
    mass_paths = analyzed_epoch_files(folder, draft=draft)
    # the content-mass run's manifest, as the events summary checks it
    stale = refuse_stale(
        [
            output_staleness(
                folder,
                event_table_sha256=sha256_file(inputs.event_table),
                subset=False,
            )
        ],
        draft,
    )
    along = content_mass_along_arms(events, list(mass_paths.values()))
    draft_inputs = {"draft": draft_record(list(mass_paths), stale)} if draft else {}
    # panel c: the selected events, as the events summary reads them
    distance = content_distance_distribution(events)
    density = content_density_along_arms(along, N_SEGMENTS)
    even = even_content(along, AT_WELL_CM)
    env = pd.read_pickle(decode_paths(TRACK_EPOCH, processed_data_dir()).environment)
    record = {
        "event_table": {
            "path": Path(inputs.event_table).name,
            "sha256": sha256_file(inputs.event_table),
        },
        "content_mass_along_arms": Path(folder).name,
        "track_epoch": TRACK_EPOCH,
    }
    return draft_inputs | {
        "record": record,
        "events_by_kind": events_in_table(events),
        "distance": distance,
        "place_shares": place_share_statistics(content_place_shares(along))["means"],
        "profiles": leaf_and_trunk_profiles(density),
        "animal_profiles": leaf_and_trunk_profiles(
            content_density_along_arms(along, N_SEGMENTS, by_animal=True)
        ),
        "even": even,
        "against_even": log2_density_against_even(density, even["density_per_cm"]),
        "track_graph": env.track_graph,
        "edge_order": [tuple(edge) for edge in env.edge_order],
    }


#: The figure's one row (in): the room above it (the kinds' legend, the
#: titles, the letters), its axes' height (b and c as tall as a's tracks are
#: wide: the row has the page's width to itself) and the room under it (b's
#: names of the arms, c's two-line x label).
TOP_ROOM, ROW_HEIGHT = 0.75, 1.5
#: The row: a (two tracks) :data:`TRACK_COLUMN_IN` wide (in; the width it had
#: at the former 6.5 in page, as wide as b and c together there: the tracks
#: keep their size, and the full width's added room goes to b and c), b the
#: wider of b and c; the gaps (shares of a panel's width).
TRACK_COLUMN_IN, TRACK_WSPACE = 2.705, 0.15
B_C_WIDTHS, B_C_WSPACE = (1.5, 1.0), 0.6
#: Where a's drawn content starts (in from the figure's left edge): room for
#: its letter at the letters' distance (``panel_layout.LETTER_LEFT_PT``).
A_LEFT_IN = 0.2

# The panel letters as they sit in the figure: one row.
LETTER_ROWS = ("abc",)
LETTER_COLUMNS = ()


def draw_track_row(
    fig: Figure, events: Mapping, top: float, bottom: float
) -> dict[str, list[Axes]]:
    """Panels a to c between the figure fractions ``top`` and ``bottom``: a, the track once per kind under one title, as
    wide as b and c together; b, the arms; c, the distance. Returns each
    letter's axes."""
    # the columns' widths with the gap between them (a share of their mean)
    columns_in = (RIGHT - LEFT) * fig.get_figwidth() / (1 + TRACK_WSPACE / 2)
    grid = fig.add_gridspec(
        1, 2, left=LEFT, right=RIGHT, top=top, bottom=bottom,
        width_ratios=(TRACK_COLUMN_IN, columns_in - TRACK_COLUMN_IN),
        wspace=TRACK_WSPACE,
    )  # fmt: skip
    ax_frame = fig.add_subplot(grid[0])
    ax_frame.axis("off")
    set_title(ax_frame, "Content time per cm, against even")
    tracks_grid = grid[0].subgridspec(1, 2, wspace=0.1)
    ax_tracks = [fig.add_subplot(tracks_grid[0]), fig.add_subplot(tracks_grid[1])]
    draw_density_tracks(
        ax_tracks, events["track_graph"], events["edge_order"], events["against_even"]
    )
    label_track(ax_tracks[0], events["track_graph"])
    b_c_grid = grid[1].subgridspec(1, 2, width_ratios=B_C_WIDTHS, wspace=B_C_WSPACE)
    ax_b = fig.add_subplot(b_c_grid[0])
    draw_profiles(
        ax_b, events["profiles"], events["place_shares"], events["even"],
        events["animal_profiles"],
    )  # fmt: skip
    ax_c = fig.add_subplot(b_c_grid[1])
    draw_content_distance(ax_c, events["distance"])
    return {"a": [ax_frame, *ax_tracks], "b": [ax_b], "c": [ax_c]}


#: The gap (in) kept between panel a's drawn content and b's y label.
A_B_GAP_IN = 0.25


def _extent(fig: Figure, artists) -> mtransforms.Bbox:
    """The union, in figure fractions, of the drawn extents of ``artists``."""
    renderer = fig.canvas.get_renderer()
    boxes = [a.get_tightbbox(renderer) for a in artists]
    return mtransforms.Bbox.union([b for b in boxes if b is not None]).transformed(
        fig.transFigure.inverted()
    )


def align_track_panel(
    fig: Figure, track: Mapping[str, list[Axes]], left: float
) -> None:
    """Panel a's drawn content (the two tracks with equal axes, their kinds'
    names, color bars and the title over them) moved so that it starts at
    ``left`` (figure fraction), under its letter, and b and c widened into the room this frees, b's y
    label :data:`A_B_GAP_IN` from a's content and c's right edge where it
    was; nothing drawn changes, the tracks keep their aspect."""
    frame, *tracks = track["a"]
    (ax_b,), (ax_c,) = track["b"], track["c"]
    bars = [ax for ax in fig.axes if ax.get_label() == "<colorbar>"]
    fig.draw_without_rendering()
    content = _extent(fig, [*tracks, *bars])
    dx = left - content.x0
    for ax in (*tracks, *bars):
        box = ax.get_position(original=False)
        ax.set_position(box.translated(dx, 0), which="both")
    moved = mtransforms.Bbox.from_extents(
        content.x0 + dx, frame.get_position().y0, content.x1 + dx,
        frame.get_position().y1,
    )  # fmt: skip
    frame.set_position(moved)
    fig.draw_without_rendering()
    a_right = _extent(fig, [frame, *tracks, *bars]).x1
    box_b, box_c = ax_b.get_position(), ax_c.get_position()
    b_label = _extent(fig, [ax_b.yaxis]).x0
    b_x0 = a_right + A_B_GAP_IN / fig.get_figwidth() + (box_b.x0 - b_label)
    inner = box_c.x0 - box_b.x1
    room = box_c.x1 - b_x0 - inner
    width_b = room * box_b.width / (box_b.width + box_c.width)
    ax_b.set_position([b_x0, box_b.y0, width_b, box_b.height])
    ax_c.set_position([b_x0 + width_b + inner, box_c.y0, room - width_b, box_c.height])


def generate_figure(events: Mapping) -> Figure:
    """Draw the figure from :func:`read_event_inputs`: the one row, a's
    content from :data:`A_LEFT_IN`, its saved width fitted to the journal's
    full width (``panel_layout.fit_full_width``, a's content placed again
    at each width), its letters placed, its placement checked, the kinds
    named above it and, for a draft (``events["draft"]``), the draft's mark
    under everything (``publication_style.draw_draft_mark``).

    Raises
    ------
    ValueError
        If a text runs into another or a panel into another
        (``check_placement``).
    """
    height = TOP_ROOM + ROW_HEIGHT + BOTTOM
    fig = plt.figure(figsize=(WIDTH, height), layout="none")
    top = 1 - TOP_ROOM / height
    track = draw_track_row(fig, events, top, BOTTOM / height)
    fit_full_width(
        fig,
        relayout=lambda: align_track_panel(fig, track, A_LEFT_IN / fig.get_figwidth()),
    )
    fig.draw_without_rendering()
    place_letters(fig, track, LETTER_ROWS, LETTER_COLUMNS)
    check_placement(fig, track)
    draw_kind_legend(fig, events["events_by_kind"])
    if "draft" in events:
        draw_draft_mark(fig, events["draft"]["draft"])
    return fig


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("paper/figures/figure04")
    )
    parser.add_argument("--draft", action="store_true", help=DRAFT_HELP)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    inputs = read_event_inputs(args.draft)
    # the commit is read before the figure's own files are overwritten
    record = {
        "produced_by": produced_by(__file__),
        "git_commit": described_commit(),
        **inputs["record"],
        **inputs.get("draft", {}),
    }
    fig = generate_figure(inputs)
    check_journal_limits(fig)
    check_full_width(fig)
    logging.info(f"Saving to {args.output_dir}...")
    save_figure(fig, "figure04", base_dir=args.output_dir)
    write_json(
        args.output_dir / "figure04.provenance.json",
        record,
        indent=2,
        final_newline=True,
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
