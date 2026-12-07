#!/usr/bin/env python
"""Generate Figure 3: what a single SWR or No SWR event is, its form and
where its content lies.

The first of the four respects in which the text compares the two kinds (the
lead, 2026-12-06: a figure for each respect): what a single event is. The
immobile non-local events of the canonical event table that start inside
a well visit (from the first poke-in at a well to the final poke-out; selected
once, where the table is read, by ``cohort_selection.select_visit_context``),
split by whether they overlap an SWR (Kay's detector, the SWR source). The
starting hypothesis is that the two are different kinds of event, so every
panel draws them separately and none pools them; the legend above the panels
names the kinds with their numbers of events in the event table
(``series_figure_standards.draw_kind_legend``, ``events_in_table``), the
events of every panel: both rows read the one selection, and the figure
refuses inputs whose numbers of events differ (:func:`generate_figure`).
Nothing is fitted here. The first row was Figure 3a to d and the second
Figure 4a to c until 2026-12-06; when the events occur in a visit (Figure 3e
to h until then) is Figure 4 (``generate_figure04.py``).

    The event's form
        a — Duration.
        b — Spatial extent of the decoded content.
        c — Replay speed, twice on one axis: the distribution, and under it
            the share of events at or below each speed. An event's speed is
            the MAP line-fit speed: the slope, at least 0, of the track
            distance from its first decoded position against time
            (``event_speed.map_line_fit_speed``; the event-speed run,
            ``scripts/event_properties/measure_event_speed.py``). A position
            that stays put has a speed of 0, the first bin.
        d — The mean probability of the Non-Local Continuous and of the Non-Local
            Fragmented state over an event's time bins (each event weighted
            alike); bars the animals' mean, dots the animals
            (``event_statistics.state_composition_statistics``).
    Where its content lies (content is on arms, the track segments; the
    wells are their end points)
        e — Where each kind's content is: its content time per cm along every
            arm, drawn on the track once per kind, against what content spread
            evenly over the track would give
            (``content_along_arms.log2_density_against_even``). The track names
            its center, a junction and a well, the ends of f's axis.
        f — Content time per cm from the center out to the junctions (trunk arms)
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
        g — Distance of the content from the animal. Each event's distance is the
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
            ``content_distance_*`` values, tagged 3g).

The first row follows the text (the lead, 2026-12-04): duration, extent and
speed, then the state probabilities, which explain the far mode of b and the
fastest events of c (its end bin): the events with Fragmented time. The second
row answers what the first leaves open: a No SWR event more often represents
one place (b), and e and f show which (the ends of the arms at the wells),
g how far from the animal. c's
speed is not the median
of the smoothed MAP speed over the event's bins (``replay_speed_median_cm_s``
of the event table): a position that moves one 2 cm place bin in one 2 ms time
bin has a speed of 1,000 cm/s, which the smoothing spreads over the bins around
it as 319, 232 and 89 cm/s, and an event's median took those values; on
simulated replays it returned about 0 for ones drawn at 20 to 150 cm/s. The
speed of the position distribution, the transport-slope speed, is the
supplement's (``generate_supp_figure03.py``). The number of arms the decoded
position touches is not drawn: it restates b in arms, and an arm counts when
one time bin's position is on it. Its values stay in the events summary.
Ripple power, MUA, theta and head speed around the events are Figure 2's, and
slow and fast gamma during them are the supplement's.

Panels a, b and c mark each class's median (triangle;
``event_statistics.class_medians``, the mean of the animals' medians; the
distributions are the mean over animals of each animal's), the events summary's
``<property>_median_*`` values (``paper/reported/events.json``), and under it
each animal's median (ticks; ``event_statistics.animal_class_medians``), the
medians the summary's ``<property>_animals_in_direction`` counts compare; the
two marks keyed once, in the legend strip at the right (:data:`MEDIAN_KEY`).
The triangle marks the median the text reports: the mean over animals of each
animal's median. The cumulative curve beside panel c has no 50 % line, because
its crossing of 50 % is the median of the animals' mean distribution, a
different number.

Panels e and f place every event's content time on the arms: its position
distribution at each time bin, summed over its time bins
(``measure_content_mass_along_arms.py``;
``Processed-Data/content_mass_along_arms``), not each time bin's one most
probable place; they draw ``content_along_arms.content_density_along_arms``,
each epoch of an animal weighted the same and each animal the same (the
drawing: ``visualization/content_along_arms_panels.py``; e's content starts
:data:`TRACK_LEFT_IN` from the figure's left edge, and f and g take the room
this frees, :func:`align_track_panel`). The animal is at a well in every one of
these events, so g answers what e and f leave open: whether the content at
wells is at the animal's own.

Usage
-----
    python scripts/figures/generate_figure03.py
    python scripts/figures/generate_figure03.py --draft

``--draft`` renders a marked draft: the stored ``event_speed/`` and
``content_mass_along_arms/`` outputs were made before the canonical tables'
rebuild and hold 242 epochs while the epoch register analyzes 238, which the
script refuses without it. A draft reads the events of the register's
analyzed epochs and those epochs' files only
(``visualization/draft_inputs.py``: ``DraftReading``), carries the mark
``publication_style.draw_draft_mark`` draws under everything, and records the
mark's sentence and the epochs read in its provenance file. The figure saves
beside itself what it read (``figure03.provenance.json``: the event table's
sha256, the content-mass and the speed folders, the track's epoch, and a
draft's sentence and epochs).
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

import continuum_swr_replay.visualization.figure_utilities as figure_utilities
from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    read_swr_table,
)
from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    output_staleness,
    select_visit_context,
)
from continuum_swr_replay.analysis.event_properties.content_along_arms import (
    content_density_along_arms,
    content_place_shares,
    even_content,
    leaf_and_trunk_profiles,
    log2_density_against_even,
    place_share_statistics,
)
from continuum_swr_replay.analysis.event_properties.content_runs import (
    content_mass_along_arms,
)
from continuum_swr_replay.analysis.event_properties.event_speed import (
    with_event_speed,
)
from continuum_swr_replay.analysis.event_properties.event_statistics import (
    AT_WELL_CM,
    animal_class_medians,
    class_medians,
    content_distance_distribution,
    property_distribution,
    state_composition_statistics,
)
from continuum_swr_replay.analysis.shared_statistics import animal_mean
from continuum_swr_replay.decoding.files import decode_paths
from continuum_swr_replay.paths import default_inputs, processed_data_dir
from continuum_swr_replay.reported.formatting import format_number
from continuum_swr_replay.runs.io import sha256_file
from continuum_swr_replay.runs.provenance import described_commit, produced_by
from continuum_swr_replay.visualization.content_along_arms_panels import (
    N_SEGMENTS,
    draw_content_distance,
    draw_density_tracks,
    draw_profiles,
    label_track,
)
from continuum_swr_replay.visualization.draft_inputs import (
    DRAFT_HELP,
    DraftReading,
)
from continuum_swr_replay.visualization.figure_utilities import save_checked
from continuum_swr_replay.visualization.heldout_gain_panels import GROUP_NAMES
from continuum_swr_replay.visualization.palettes import EVENT_KINDS, REFERENCE_COLOR
from continuum_swr_replay.visualization.panel_layout import (
    fit_full_width,
    place_letters,
)
from continuum_swr_replay.visualization.publication_style import (
    SMALL_SIZE,
    check_placement,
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

# Panels a, b, c: (column, x label, scale, bin edges, x ticks). A tick at an
# end of the axis that starts with ≤ or ≥ says its bin also holds the events
# beyond the axis; an end without one holds none (``draw_histogram`` checks).
HISTOGRAMS = {
    "duration": (
        "event_duration_s", "Duration (ms)", 1e3,
        np.arange(0, 401, 8), {0: "0", 200: "200", 400: "≥400"},
    ),
    "extent": (
        "spatial_extent_cm", "Spatial extent (cm)", 1.0,
        np.linspace(0, 240, 41), {0: "0", 100: "100", 200: "200"},
    ),
    "speed": (
        "map_line_fit_speed_cm_s", "Replay speed (cm/s)", 1.0,
        np.arange(0, 1501, 50),
        {0: "0", 500: "500", 1000: "1000", 1500: "≥1500"},
    ),
}  # fmt: skip


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def read_inputs(reading: DraftReading | None = None) -> dict:
    """The events that start inside a well visit and their speeds (panels a
    to d), read by ``reading`` (``draft_inputs.DraftReading``; in full by
    default).

    In full, the event table and the speed folder must hold the epoch
    register's analyzed epochs and the speed run must be current
    (``cohort_selection.output_staleness``, as the events summary checks it);
    a draft reads the events of those epochs and their speed files only, and
    keeps why the run is stale, if it is.
    """
    reading = reading or DraftReading()
    inputs = default_inputs()
    events = select_visit_context(
        reading.events(read_swr_table(inputs.event_table), str(inputs.event_table))
    )
    speed_paths = reading.files(inputs.event_speed)
    # the speed run's manifest, as the events summary checks it
    reading.stale(
        output_staleness(
            inputs.event_speed, event_table_sha256=sha256_file(inputs.event_table)
        )
    )
    return {"events": with_event_speed(events, speed_paths)}


# The track drawn in panel e: one epoch's track graph (every epoch's arms run
# the same way, ``content_along_arms.check_arm_orientation``).
TRACK_EPOCH = "wilbur20210329_02_r1_HPC"


def read_content_inputs(reading: DraftReading | None = None) -> dict:
    """Panels e to g's inputs, over the events that start inside a well visit:
    the events' content time at each place, their content's distance from the
    animal and the track drawn in e, each kind's number of events in the event
    table (the legend's), and what was read (``"record"``); read by
    ``reading`` (``draft_inputs.DraftReading``; in full by default).

    In full, the event table and the content-mass folder must hold the epoch
    register's analyzed epochs and the content-mass run must be made from the
    current event table (``cohort_selection.output_staleness``, as the events
    summary checks it); a draft reads the events of those epochs and their
    content-mass files only, and keeps why the run is stale, if it is.
    """
    reading = reading or DraftReading()
    inputs = default_inputs()
    events = select_visit_context(
        reading.events(read_swr_table(inputs.event_table), str(inputs.event_table))
    )
    folder = inputs.content_mass_along_arms
    mass_paths = reading.files(folder)
    event_table_sha256 = sha256_file(inputs.event_table)
    # the content-mass run's manifest, as the events summary checks it
    reading.stale(
        output_staleness(folder, event_table_sha256=event_table_sha256, subset=False)
    )
    along = content_mass_along_arms(events, mass_paths)
    # panel g: the selected events, as the events summary reads them
    distance = content_distance_distribution(events)
    density = content_density_along_arms(along, N_SEGMENTS)
    even = even_content(along, AT_WELL_CM)
    env = pd.read_pickle(decode_paths(TRACK_EPOCH, processed_data_dir()).environment)
    record = {
        "event_table": {
            "path": Path(inputs.event_table).name,
            "sha256": event_table_sha256,
        },
        "content_mass_along_arms": Path(folder).name,
        "track_epoch": TRACK_EPOCH,
    }
    return {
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


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------


def draw_histogram(ax, events: pd.DataFrame, key: str) -> None:
    """A property's distribution for each kind, % of the kind's events per bin
    (the mean over animals of each animal's percent, itself the mean over its
    epochs: ``event_statistics.property_distribution``), with each kind's
    median (triangle: the mean of the animals' medians) and, under it, each
    animal's (ticks).

    The events beyond an end of the axis are counted in its end bin, whose tick
    then says so (≤ or ≥). An event beyond an end that is not marked raises, and
    so does an event without a value: the caption's n is every event.
    """
    column, label, scale, edges, ticks = HISTOGRAMS[key]
    if events[column].isna().any():
        raise ValueError(f"{label}: an event has no value")
    medians = class_medians(events, column)
    animals = animal_class_medians(events, column)
    marked_below = ticks.get(edges[0], "").startswith("≤")
    marked_above = ticks.get(edges[-1], "").startswith("≥")
    top = 0.0
    values = scale * events[column]
    below, above = (values < edges[0]).any(), (values > edges[-1]).any()
    if (below and not marked_below) or (above and not marked_above):
        raise ValueError(f"{label}: an event lies beyond the axis, unmarked")
    percent = _mean_percent(
        events.assign(**{column: values.clip(edges[0], edges[-1])}), column, edges
    )
    for name, color in EVENT_KINDS.values():
        share = percent[name].to_numpy()
        ax.stairs(share, edges, color=color, fill=True, alpha=0.25, lw=0)
        ax.stairs(share, edges, color=color, lw=0.8)
        top = max(top, share.max())
    for (_, color), word in zip(EVENT_KINDS.values(), ("non_swr", "swr"), strict=True):
        ax.plot(
            scale * medians[f"median_{word}"], top * 1.19, marker="v", ms=3.5,
            color=color, lw=0,
        )  # fmt: skip
        ax.vlines(scale * animals[word], top * 1.04, top * 1.12, color=color, lw=0.6)
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(0, top * 1.26)
    ax.set_xlabel(label)
    ax.set_xticks(list(ticks), list(ticks.values()))


#: The key of the marks above a, b and c's histograms (``draw_histogram``:
#: the triangle is the mean over the animals of each animal's median, the
#: ticks each animal's median), written once, in the strip of the kinds'
#: legend at the figure's right, where it covers no data.
MEDIAN_KEY = (("v", "mean of the animals' medians"), ("|", "each animal's median"))


#: The least gap (pt) between the kinds' legend and :data:`MEDIAN_KEY`.
MEDIAN_KEY_GAP_PT = 8.0


def median_key(fig, kinds) -> None:
    """:data:`MEDIAN_KEY` in the reference gray, right aligned at the
    panels' right edge, centered on the height of the kinds' legend
    ``kinds``; the kinds' legend, its numbers of events making it long, moved
    left along its row as far as it must be to stay
    :data:`MEDIAN_KEY_GAP_PT` from the key (its height and its gap to the
    panels kept)."""
    handles = [
        Line2D([], [], ls="none", marker=marker, ms=3.5, mew=0.8 if marker == "|" else 0,
               color=REFERENCE_COLOR)
        for marker, _ in MEDIAN_KEY
    ]  # fmt: skip
    to_figure = fig.transFigure.inverted()
    box = kinds.get_window_extent().transformed(to_figure)
    key = fig.legend(
        handles, [label for _, label in MEDIAN_KEY], loc="center right",
        bbox_to_anchor=(RIGHT, (box.y0 + box.y1) / 2), ncol=2, frameon=False,
        fontsize=SMALL_SIZE, handlelength=0.8, handletextpad=0.4,
        columnspacing=1.0, borderaxespad=0.0, borderpad=0.0,
    )  # fmt: skip
    fig.draw_without_rendering()
    key_left = key.get_window_extent().transformed(to_figure).x0
    over = box.x1 + MEDIAN_KEY_GAP_PT / 72 / fig.get_figwidth() - key_left
    if over > 0:
        anchor = kinds.get_bbox_to_anchor().transformed(to_figure)
        kinds.set_bbox_to_anchor((anchor.x0 - over, anchor.y0), fig.transFigure)


def _mean_percent(events: pd.DataFrame, column: str, edges) -> pd.DataFrame:
    """Each kind's percent of its events in each bin, the mean over animals of
    each animal's (``event_statistics.property_distribution``): one column per
    kind's name, one row per bin in the order of ``edges``."""
    distribution = property_distribution(events, column, np.asarray(edges))
    return pd.DataFrame(
        {
            name: animal_mean(
                distribution[distribution["group"] == group], "bin_low", "percent"
            ).to_numpy()
            for group, name in GROUP_NAMES.items()
        }
    )


def draw_cumulative(ax, events: pd.DataFrame, key: str) -> None:
    """The share of each kind's events at or below each value, on the
    histogram's axis: the mean over animals of each animal's share (the mean
    over its epochs), from bins a 300th of the axis wide. What a curve lacks
    of 100 % at the end of the axis is the share of events beyond it (the
    histogram's end bin)."""
    column, label, scale, edges, ticks = HISTOGRAMS[key]
    if events[column].isna().any():
        raise ValueError(f"{label}: an event has no value")
    grid = np.linspace(edges[0], edges[-1], 301)
    # an event below the axis counts from its start; one above it in no bin
    percent = _mean_percent(
        events.assign(**{column: (scale * events[column]).clip(lower=edges[0])}),
        column,
        grid,
    )
    for name, color in EVENT_KINDS.values():
        ax.plot(grid[1:], percent[name].cumsum(), color=color, lw=0.8)
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100])
    ax.set_xlabel(label)
    ax.set_xticks(list(ticks), list(ticks.values()))


def draw_state_composition(ax, statistics: pd.DataFrame) -> None:
    """Panel d: the mean probability of the Continuous and of the Fragmented
    state over an event's time bins (not time classified into a state; the two
    do not sum to 100, the rest being the Local and No-Spike states).

    Bars are the animals' mean, dots the animals
    (``event_statistics.state_composition_statistics``).
    """
    for g, (is_swr, (_, color)) in enumerate(EVENT_KINDS.items()):
        row = statistics.loc["SWR" if is_swr else "no SWR"]  # the statistic's names
        for x, state in enumerate(("continuous", "fragmented")):
            position = x + (g - 0.5) * 0.36
            ax.bar(position, 100 * row[f"{state}_animal_mean"], width=0.34, color=color)
            animals = 100 * row[f"{state}_animals"]
            ax.scatter(
                position + np.linspace(-0.08, 0.08, len(animals)), animals, s=3,
                color="k", lw=0, zorder=3,
            )  # fmt: skip
    ax.set_xticks([0, 1], ["Continuous", "Fragmented"], rotation=30, ha="right")
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel("Mean state\nprobability (%)")


def draw_track_row(
    fig: Figure, events: Mapping, top: float, bottom: float
) -> dict[str, list[Axes]]:
    """Panels e to g between the figure fractions ``top`` and ``bottom``: e, the track once per kind under one title, as
    wide as f and g together; f, the arms; g, the distance. Returns each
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
    f_g_grid = grid[1].subgridspec(1, 2, width_ratios=F_G_WIDTHS, wspace=F_G_WSPACE)
    ax_f = fig.add_subplot(f_g_grid[0])
    draw_profiles(
        ax_f, events["profiles"], events["place_shares"], events["even"],
        events["animal_profiles"],
        percent_text=lambda share: format_number(share, "pctnum"),
    )  # fmt: skip
    ax_g = fig.add_subplot(f_g_grid[1])
    draw_content_distance(ax_g, events["distance"])
    return {"e": [ax_frame, *ax_tracks], "f": [ax_f], "g": [ax_g]}


#: The gap (in) kept between panel e's drawn content and f's y label.
E_F_GAP_IN = 0.25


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
    """Panel e's drawn content (the two tracks with equal axes, their kinds'
    names, color bars and the title over them) moved so that it starts at
    ``left`` (figure fraction), under its letter, and f and g widened into the room this frees, f's y
    label :data:`E_F_GAP_IN` from e's content and g's right edge where it
    was; nothing drawn changes, the tracks keep their aspect."""
    frame, *tracks = track["e"]
    (ax_f,), (ax_g,) = track["f"], track["g"]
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
    e_right = _extent(fig, [frame, *tracks, *bars]).x1
    box_f, box_g = ax_f.get_position(), ax_g.get_position()
    f_label = _extent(fig, [ax_f.yaxis]).x0
    f_x0 = e_right + E_F_GAP_IN / fig.get_figwidth() + (box_f.x0 - f_label)
    inner = box_g.x0 - box_f.x1
    room = box_g.x1 - f_x0 - inner
    width_f = room * box_f.width / (box_f.width + box_g.width)
    ax_f.set_position([f_x0, box_f.y0, width_f, box_f.height])
    ax_g.set_position([f_x0 + width_f + inner, box_g.y0, room - width_f, box_g.height])


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

#: The room (in) above the first row: its letters, and the kinds' legend
#: above them (``series_figure_standards.draw_kind_legend``).
TOP_ROOM = 0.44
#: The heights (in) of the first row's axes, of the gap between the rows
#: (a to d's x labels, d's slanted state names, e's title and the kinds'
#: names over its tracks, the second row's letters) and of the second row's
#: axes (f and g as tall as e's tracks are wide).
UPPER_HEIGHT, ROW_GAP, TRACK_HEIGHT = 1.2, 0.8, 1.5
#: The first row's panels' widths (two stacked axes in c, four bars in d) and
#: their gap (a share of a panel's width).
UPPER_WIDTHS, UPPER_GAP = (1.1, 1.0, 1.3, 0.72), 0.72
#: The second row: e (two tracks) :data:`TRACK_COLUMN_IN` wide (in; the width
#: it had at the former 6.5 in page, as wide as f and g together there: the
#: tracks keep their size, and the full width's added room goes to f and g),
#: f the wider of f and g; the gaps (shares of a panel's width).
TRACK_COLUMN_IN, TRACK_WSPACE = 2.705, 0.15
F_G_WIDTHS, F_G_WSPACE = (1.5, 1.0), 0.6
#: Where e's drawn content starts (in from the figure's left edge): room for
#: its letter at the letters' distance (``panel_layout.LETTER_LEFT_PT``).
TRACK_LEFT_IN = 0.2

# The panel letters as they sit in the figure: the letters of a row share a
# height, the letters of a column a left edge.
LETTER_ROWS = ("abcd", "efg")
LETTER_COLUMNS = ("ae",)


def generate_figure(inputs: Mapping, content: Mapping) -> Figure:
    """Build Figure 3 from :func:`read_inputs` (panels a to d) and
    :func:`read_content_inputs` (e to g): the first row, the track row under
    it (e's content from :data:`TRACK_LEFT_IN`), its saved width fitted to
    the journal's full width (``panel_layout.fit_full_width``, e's content
    placed again at each width), its letters placed, its placement checked
    and the kinds named above the panels.

    Raises
    ------
    ValueError
        If the two rows' inputs do not count the same events of each kind
        (the legend's numbers are every panel's), or if a text runs into
        another or a panel into another (``check_placement``).
    """
    events = inputs["events"]
    events_by_kind = events_in_table(events)
    if events_by_kind != content["events_by_kind"]:
        raise ValueError(
            f"Figure 3: panels a to d read {events_by_kind} events and panels "
            f"e to g {content['events_by_kind']}; one selection is drawn"
        )
    height = TOP_ROOM + UPPER_HEIGHT + ROW_GAP + TRACK_HEIGHT + BOTTOM
    fig = plt.figure(figsize=(WIDTH, height), layout="none")
    top = 1 - TOP_ROOM / height
    upper = fig.add_gridspec(
        1, 4, left=LEFT, right=RIGHT, top=top, bottom=top - UPPER_HEIGHT / height,
        width_ratios=UPPER_WIDTHS, wspace=UPPER_GAP,
    )  # fmt: skip
    ax_a, ax_b = (fig.add_subplot(upper[0, i]) for i in range(2))
    c_grid = upper[0, 2].subgridspec(2, 1, hspace=0.25)
    ax_c = fig.add_subplot(c_grid[0])
    ax_c_cumulative = fig.add_subplot(c_grid[1], sharex=ax_c)
    ax_d = fig.add_subplot(upper[0, 3])
    draw_state_composition(ax_d, state_composition_statistics(events))
    for ax, key in ((ax_a, "duration"), (ax_b, "extent"), (ax_c, "speed")):
        draw_histogram(ax, events, key)
    draw_cumulative(ax_c_cumulative, events, "speed")
    ax_c.set_xlabel("")
    ax_c.tick_params(labelbottom=False)
    for ax in (ax_a, ax_b, ax_c):
        ax.set_ylabel("% events")
    ax_c_cumulative.set_ylabel("% events\nat or below")

    track = draw_track_row(
        fig, content, (BOTTOM + TRACK_HEIGHT) / height, BOTTOM / height
    )
    fit_full_width(
        fig,
        relayout=lambda: align_track_panel(
            fig, track, TRACK_LEFT_IN / fig.get_figwidth()
        ),
    )
    panels_by_letter = {
        "a": [ax_a], "b": [ax_b], "c": [ax_c, ax_c_cumulative], "d": [ax_d],
        **track,
    }  # fmt: skip
    place_letters(fig, panels_by_letter, LETTER_ROWS, LETTER_COLUMNS)
    check_placement(fig, panels_by_letter)
    median_key(fig, draw_kind_legend(fig, events_by_kind))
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
        "--output-dir", type=Path, default=Path("paper/figures/figure03")
    )
    parser.add_argument("--draft", action="store_true", help=DRAFT_HELP)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reading = DraftReading(args.draft)
    inputs = read_inputs(reading)
    content = read_content_inputs(reading)
    # the commit is read before the figure's own files are overwritten
    record = {
        "produced_by": produced_by(__file__),
        "git_commit": described_commit(),
        **content["record"],
        "event_speed": Path(default_inputs().event_speed).name,
    }
    fig = generate_figure(inputs, content)
    reading.finish(fig, record)
    save_checked(fig, "figure03", args.output_dir, record)
    if args.show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
