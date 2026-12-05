#!/usr/bin/env python
"""Generate Figure 4: what SWR and No SWR events represent, where their
content lies on the track and how it follows the visit.

The lead regrouped Figures 3 to 5 by subject (2026-12-04): this figure holds
where the content lies on the track (Figure 3e to g before) and what the
content is at the wells over a visit (Figure 5a, b, d and g before). The two
kinds are drawn apart in their colors (``palettes.COLORS``), named once above
the panels with each kind's number of events in the fits of the content
model with every term (``joint``, the animal fits); a thin line or a dot per
animal and the mean over the animals. Content is on arms, the track segments;
the wells are their end points.

    Where on the track the content is (the immobile non-local events of the
    canonical event table that start inside a well visit, selected once,
    where the table is read, by ``cohort_selection.select_visit_context``)
        a — Where each kind's content is: its content time per cm along every
            arm, drawn on the track once per kind, against what content spread
            evenly over the track would give
            (``content_along_arms.log2_density_against_even``). The track
            names its center, a junction and a well, the ends of b's axis.
        b — Content time per cm from the center out to the junctions (trunk
            arms) and from the junctions out to the wells (leaf arms), against
            what content spread evenly over the track would give (the dashed
            line; ``content_along_arms.even_content``), the animals' mean and
            each animal's under it (thin lines), the 20 cm next to the center,
            to a patch junction and to a well marked by a bar along the axis,
            and each kind's share of content time within ``AT_WELL_CM`` of a
            well (the summary's ``*_content_at_well_fraction``,
            ``content_along_arms.content_place_shares``,
            ``place_share_statistics``).
        c — How far the content lies from the animal. Each event's distance
            is the mean over its bins of the absolute distance (cm along the
            track) of the decoded place from the animal's
            (``mean_abs_ahead_behind_cm`` of the canonical event table). Its
            cumulative distribution on a log axis, the percent of a class's
            events whose content lies within each distance (the bins of
            ``event_statistics.DISTANCE_BIN_EDGES_CM`` summed), a thin line
            per animal and their mean in bold
            (``event_statistics.content_distance_distribution``), with dotted
            lines at 20 cm (near) and 100 cm (remote, ``constants.REMOTE_CM``):
            the heights there are the shares under 20 cm and under 100 cm.
            The events summary reports each class's share under 20 cm, 20 to
            100 cm and 100 cm or more
            (``event_statistics.content_distance_band_statistics``; the
            ``content_distance_*`` values, tagged 4c).

    What the content is at the wells over a visit (the content series run,
    ``docs/content_series.md``; a draft run, none of its values reported)
        d — where the content is: for each kind a pair of cells, the time
            since arrival (0 to 8 s) and the time until leaving (3 s to 0, no
            y axis of its own), the six classes stacked to one: the mean over
            the animals of each animal's mean share of content on the class
            over the cell's events, an event without the class counting 0
            (``plain_shares.stacked_class_shares``; every event, rewarded or
            not); no animal's line, no model, no chance line; the classes
            named in one legend at the right, the top band first.
        e — each class with every animal and the even share, the data alone
            (no model line: the lead, 2026-12-04): three groups (the arm of
            the current well, the arm of the previous well, the arms of wells
            in the other patches), each a pair of cells as d's; the share of
            content on the class (``share_<class>``: the mean over the cell's
            events that have the class; the other patches' arms together), a
            thin line per animal and the mean over the animals thick, both
            kinds overlaid; the even share of the class dashed, its mean number of
            arms over nine (``plain_shares.mean_class_arms``), named "even" at
            each new level; the first second after arrival shaded ("few
            events", named once); each group's title in the class's color of
            d; one y axis from 0 to at least 0.75.
        f — the current well's arm, the model (``joint``, animal fits): two
            cells on one odds axis labeled once ("Odds ratio of content";
            0.25 to 16, the leaving curve's range), each title the contrast in
            plain words (``content_series_panels.SUMMARY_TITLES``): its level
            against the reference arms, the other wells' arms
            (``role_current``); the current well's arm against another well's
            arm by the time until leaving, 3 s to 0, the model's curve (the
            current role's level plus the current arm's leaving curve, with
            no reward and the other curves at their means:
            ``current_arm_clock_curves``, as S5l draws it), each animal thin,
            the mean and its simultaneous band (the reported
            ``leaving_quarter_s_vs_2_s`` is this curve at 0.25 s over 2 s
            before leaving). The coefficient cells of f, g and h are for No
            SWR, SWR and their ratio, SWR over No SWR
            (``rate_series_panels.draw_values``; the ratio's tick label
            "Ratio, SWR to No SWR"). The times and "at the events' times" are
            left to the caption.
        g — the arms visited recently, the model (the lead, 2026-12-04: the
            previous arm's suppression is part of the recency effect; the
            previous well's arm is the most recently visited other arm, 2
            trials in the model's count, every other visited arm 3 or more):
            first the previous well's arm's level against the reference arms
            (``role_previous``; dots as f's, on its own odds axis, 0.25 to 4),
            then the model's recency curve, the effect of the trials since an
            arm's well was last visited on the odds of content on that other
            well's arm (the visited ones only, decision C11;
            ``recency_curves``, the term
            ``s(log_trials_since_last_visit):oth_visited=1`` of ``joint``,
            animal fits), as odds against the curve's mean over the unit's
            visited other-leaf rows (the curve sums to zero there), both
            kinds overlaid, each animal thin, the mean and its simultaneous
            band, 0 to 20 trials, where the curve rises (the stored grid runs
            from 2 to 200; the curve is flat after, and 2 holds no row), on
            its own log axis from 0.4 to 2.5
            (``content_series_panels.draw_recency_model``). The two cells keep
            their own axes: the level is against the other wells' arms' role,
            the curve against its own mean over the visited ones. The observed
            share by the same count, with the model's fitted share, and the
            curve of SWR over No SWR are S5n.
        h — reward, the model (the lead, 2026-12-04: reward its own letter):
            the current well's arm after the reward against no reward yet, at
            the events' times (``rew_at_event_times``, ``rew:cur`` and its
            curve, per raw unit: ``rew`` is 1 from a rewarded visit's pump
            onset on, 0 on an unrewarded visit and before the pump onset), on
            its own odds axis, 0.25 to 4.
        i — prediction of held-out events, across the figure's width: the
            gain of the terms d to h test (the lead, 2026-12-04), in the order
            the text makes its claims, the arm role, the time since arrival,
            the time until leaving, the arms not visited recently, the reward
            on this visit (``content_series_panels.FIGURE4_HELDOUT_ENTRIES``),
            drawn as the supplement's full panel S5p draws every entry
            (``content_series_panels.draw_heldout_entries``, on its axis),
            from the run's held-out stage.

Panels a and b place every event's content time on the arms: its position
distribution at each time bin, summed over its time bins
(``measure_content_mass_along_arms.py``;
``Processed-Data/content_mass_along_arms``), not each time bin's one most
probable place; they draw ``content_along_arms.content_density_along_arms``,
each epoch of an animal weighted the same and each animal the same (the
drawing: ``visualization/content_along_arms_panels.py``; a's content starts
at the left edge of the other rows' y labels, under its letter, and b and c
take the room this frees, :func:`align_track_panel`). The animal is at a
well in every one of these events, so c answers what a and b leave open:
whether the content at wells is at the animal's own. The kinds' numbers above
the panels are those of the content fits (d to g), not of a to c's events.

In d and e the cells nearest a clock's zero are merged, for each kind, until
they hold ``plain_shares.FIRST_CELL_SHARE`` (5 %) of the line's events in the
drawn range (``content_series_panels.merged_share_tables``; nothing is
excluded) and drawn flat over their span. The classes of arm
(``plain_shares.ARM_CLASSES``) hold the nine arms, one arm in one class, each
in its color (``palettes.ARM_CLASS_COLORS``). In the observed panels the y
axis spans the mean lines (``rate_series_panels.observed_axis``); an animal's
line that leaves it is marked at the axis' edge. Every x axis of d to g is
linear. Nothing is fitted here.

The reward data by class of arm and the held-out gains (Figure 5c and h
before) are the supplement's (S5o, S5p); the overlap of successive events and
the previous event's arm are Figure 5's. The content run is
:data:`paths.CONTENT_SERIES_RUN` (``--content-run-dir``; the ``rates`` stage's
tables from ``--rates-dir``, by default the run's). The figure saves beside
itself the content run's tables it read (``figure04.provenance.json``).

Usage
-----
    python scripts/figures/generate_figure04.py
    python scripts/figures/generate_figure04.py --content-run-dir <a content series run>
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

import continuum_swr_replay.visualization.figure_utilities as figure_utilities
from continuum_swr_replay import paths
from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    read_swr_table,
)
from continuum_swr_replay.analysis.event_definition.cohort_selection import (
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
from continuum_swr_replay.analysis.event_properties.event_statistics import (
    AT_WELL_CM,
    content_distance_distribution,
)
from continuum_swr_replay.data_loaders.epoch_register import analyzed_epoch_ids
from continuum_swr_replay.decoding.files import decode_paths
from continuum_swr_replay.paths import processed_data_dir
from continuum_swr_replay.reported.events.content import content_mass_along_arms
from continuum_swr_replay.reported.inputs import default_inputs
from continuum_swr_replay.runs.io import write_json
from continuum_swr_replay.runs.provenance import produced_by
from continuum_swr_replay.visualization.content_along_arms_panels import (
    N_SEGMENTS,
    draw_content_distance,
    draw_density_tracks,
    draw_profiles,
    label_track,
)
from continuum_swr_replay.visualization.content_series_panels import (
    CLASS_CELLS,
    CURRENT_ARM_CURVES,
    FIGURE4_HELDOUT_ENTRIES,
    OBSERVED_SHARES,
    RECENCY_CURVES,
    RECENT_CELLS,
    REWARD_MODEL_CELL,
    STACK_CELLS,
    SUMMARY_CELLS,
    draw_classes,
    draw_heldout_entries,
    draw_leaving_curve,
    draw_recency_model,
    draw_reward_model,
    draw_roles,
    draw_where,
    events_in_fits,
    heldout_files_record,
    merged_share_tables,
    over_animals,
    pairs,
    read_heldout,
)
from continuum_swr_replay.visualization.figure_utilities import save_figure
from continuum_swr_replay.visualization.panel_layout import place_letters
from continuum_swr_replay.visualization.publication_style import (
    SMALL_SIZE,
    check_journal_limits,
    check_placement,
    set_publication_style,
)
from continuum_swr_replay.visualization.rate_series_panels import (
    JOINT,
    LEFT,
    RIGHT,
    TOP,
    draw_kind_legend,
    figure_record,
    grid_figure,
    read_summaries,
    summaries_record,
    values_over_animals,
)

figure_utilities.set_figure_defaults(context="paper")
set_publication_style()

# The track drawn in panel a: one epoch's track graph (every epoch's arms run
# the same way, ``content_along_arms.check_arm_orientation``).
TRACK_EPOCH = "wilbur20210329_02_r1_HPC"


def read_event_inputs() -> dict:
    """Panels a to c's inputs: the events' content time at each place, their
    content's distance from the animal and the track drawn in a."""
    inputs = default_inputs()
    events = select_visit_context(read_swr_table(inputs.event_table))
    n_epochs = len(analyzed_epoch_ids())
    along, _ = content_mass_along_arms(events, inputs.content_mass_along_arms, n_epochs)
    # panel c: the selected events, as the events summary reads them
    distance = content_distance_distribution(events)
    density = content_density_along_arms(along, N_SEGMENTS)
    even = even_content(along, AT_WELL_CM)
    env = pd.read_pickle(decode_paths(TRACK_EPOCH, processed_data_dir()).environment)
    return {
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


TABLES = (
    "units",
    "values",
    values_over_animals(JOINT),
    CURRENT_ARM_CURVES,
    over_animals(CURRENT_ARM_CURVES),
    RECENCY_CURVES,
    over_animals(RECENCY_CURVES),
)
"""The summary tables of the content run (``units`` for each kind's number of
events; the current arm's curves for f's third cell; the recency curve
for g)."""

RATE_TABLES = (OBSERVED_SHARES, over_animals(OBSERVED_SHARES))
"""The ``rates`` stage's summary tables (``--rates-dir``)."""


def read_content_inputs(
    run_dir: Path | None = None, rates_dir: Path | None = None
) -> dict[str, pd.DataFrame]:
    """The summary tables :data:`TABLES` of the content run ``run_dir`` (by
    default ``paths.content_series_root() / paths.CONTENT_SERIES_RUN``),
    :data:`RATE_TABLES` from ``rates_dir``'s ``summaries/`` (by default the
    same run) and the run's held-out gains."""
    if run_dir is None:
        run_dir = paths.content_series_root() / paths.CONTENT_SERIES_RUN
    return (
        read_summaries(run_dir, TABLES)
        | read_summaries(rates_dir or run_dir, RATE_TABLES)
        | read_heldout(run_dir)
    )


LAYOUT = (
    (*STACK_CELLS, None),
    CLASS_CELLS,
    (*SUMMARY_CELLS, *RECENT_CELLS, REWARD_MODEL_CELL),
    ("heldout",),
)
"""The rows under the track row, each its cells left to right: d, a pair of
clocks per kind (the empty cell at the row's end holds the classes' legend);
e, a pair of clocks per class; f, the model's three cells on the current
well's arm, then g, the arms visited recently (two cells), and h, reward
(one cell); i,
the held-out gains of the terms the text tests, across the width."""

JOINED = (STACK_CELLS, CLASS_CELLS, SUMMARY_CELLS, RECENT_CELLS)
"""The cells that make one lettered panel (h, the reward cell, is one
cell)."""

CLOSE = (*pairs(STACK_CELLS), *pairs(CLASS_CELLS), SUMMARY_CELLS)
"""The cells that sit close on one y axis (``rate_series_panels.JOINED_GAP``):
f's three; g's two have their own y axes (:data:`G_INNER_GAP`)."""

#: The heights (in) of the track row's axes and of the gap under it (b's
#: names of the arms, c's two-line x label, d's kind titles), of the lower
#: rows' axes and of the gaps after them (after d, its two-line clock labels
#: and e's class titles; after e, its labels and f's two-line titles).
TRACK_HEIGHT, TRACK_GAP = 1.15, 0.8
AXES_HEIGHT = 0.62
ROW_GAPS = {0: 0.72, 1: 0.78, 2: 0.8}
#: i's axes height (in), for its symmetric log axis' tick labels.
HELDOUT_HEIGHT = 0.7
#: The lower rows' cells' relative widths: a clock since arrival (8 s) wider
#: than until leaving (3 s); d's legend in the empty cell at its end; f's four
#: model cells and g's two.
_CLOCK_WIDTHS = (1.45, 1.0)
ROW_WIDTHS = {
    0: _CLOCK_WIDTHS * 2 + (1.75,),
    1: _CLOCK_WIDTHS * 3,
    2: (1.0, 1.0, 1.05, 0.9, 1.05),
}
#: The gaps between groups of cells (shares of a cell's width): d's two
#: kinds; e's classes; between f, g and h (room for g's and h's y labels);
#: g's two cells (room for the recency curve's own y label).
D_GAP, E_GAP, F_G_GAP, G_INNER_GAP = 0.45, 0.4, 0.8, 0.85
#: The gap between f's two cells (one y axis): room between their titles.
F_INNER_GAP = 0.28
#: The gap between the two cells of d's and e's pairs of clocks (a share of
#: a cell's width): room between one cell's last tick label and the next's
#: first.
PAIR_INNER_GAP = 0.22
#: The track row: a (two tracks) as wide as b and c together, b the wider of
#: those two; the gaps (shares of a panel's width).
TRACK_WIDTHS, TRACK_WSPACE = (1.0, 1.0), 0.15
B_C_WIDTHS, B_C_WSPACE = (1.5, 1.0), 0.6

# The panel letters as they sit in the figure: the letters of a row share a
# height, the letters of a column a left edge.
LETTER_ROWS = ("abc", "d", "e", "fgh", "i")
LETTER_COLUMNS = ("adefi",)


def draw_track_row(
    fig: Figure, events: Mapping, top: float, bottom: float
) -> dict[str, list[Axes]]:
    """Panels a to c in the room above the lower rows (figure fractions
    ``top`` to ``bottom``): a, the track once per kind under one title, as
    wide as b and c together; b, the arms; c, the distance. Returns each
    letter's axes."""
    grid = fig.add_gridspec(
        1, 2, left=LEFT, right=RIGHT, top=top, bottom=bottom,
        width_ratios=TRACK_WIDTHS, wspace=TRACK_WSPACE,
    )  # fmt: skip
    ax_frame = fig.add_subplot(grid[0])
    ax_frame.axis("off")
    ax_frame.set_title("Content time per cm, against even", fontsize=SMALL_SIZE, pad=8)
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
    ``left`` (figure fraction: the left edge of the other rows' y labels),
    under its letter, and b and c widened into the room this frees, b's y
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


def generate_figure(events: Mapping, tables: Mapping[str, pd.DataFrame]) -> Figure:
    """Draw the figure from :func:`read_event_inputs` (a to c) and
    :func:`read_content_inputs`' tables (d to g; the shares read in merged
    first cells, ``content_series_panels.merged_share_tables``): the lower
    rows laid out by :data:`LAYOUT`, the track row above them, the kinds named
    above the panels, its letters placed and its placement checked.

    Raises
    ------
    ValueError
        If a text runs into another or a panel into another
        (``check_placement``), or a table lacks a line a panel draws.
    """
    tables = merged_share_tables(tables)
    fig, axes = grid_figure(
        LAYOUT,
        above=TRACK_HEIGHT + TRACK_GAP,
        axes_height=AXES_HEIGHT,
        column_gaps={0: D_GAP, 1: E_GAP, 2: F_G_GAP},
        row_gaps=ROW_GAPS,
        pair_gaps={
            (STACK_CELLS[-1], None): D_GAP,
            RECENT_CELLS: G_INNER_GAP,
            SUMMARY_CELLS: F_INNER_GAP,
            **dict.fromkeys((*pairs(STACK_CELLS), *pairs(CLASS_CELLS)), PAIR_INNER_GAP),
        },
        cell_widths=ROW_WIDTHS,
        joined=CLOSE,
        row_heights={3: HELDOUT_HEIGHT},
    )
    height = fig.get_figheight()
    top = 1 - TOP / height
    track = draw_track_row(fig, events, top, top - TRACK_HEIGHT / height)
    draw_where(axes, tables)
    draw_classes(axes, tables)
    draw_roles(axes, tables)
    draw_leaving_curve(axes["leaving_curve"], tables)
    draw_reward_model(axes, tables)
    draw_recency_model(axes["recency"], tables)
    draw_heldout_entries(
        axes["heldout"], tables, FIGURE4_HELDOUT_ENTRIES, group_ends=()
    )
    draw_kind_legend(fig, events_in_fits(tables["units"], JOINT))
    fig.draw_without_rendering()
    # a's content from the left edge of the lower rows' y labels
    align_track_panel(fig, track, _extent(fig, [axes[STACK_CELLS[0]].yaxis]).x0)
    fig.draw_without_rendering()
    letters = {
        **track,
        "d": [axes[name] for name in STACK_CELLS],
        "e": [axes[name] for name in CLASS_CELLS],
        "f": [axes[name] for name in SUMMARY_CELLS],
        "g": [axes[name] for name in RECENT_CELLS],
        "h": [axes[REWARD_MODEL_CELL]],
        "i": [axes["heldout"]],
    }
    place_letters(fig, letters, LETTER_ROWS, LETTER_COLUMNS)
    check_placement(fig, letters)
    return fig


def panel_axes(fig: Figure, panel: str) -> Axes:
    """A lower-row cell's axes of a figure :func:`generate_figure` made, by
    its name in :data:`LAYOUT` (``grid_figure`` adds them first)."""
    names = [name for row in LAYOUT for name in row if name is not None]
    return fig.axes[names.index(panel)]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--content-run-dir",
        type=Path,
        default=None,
        help="The content series run of panels d to h "
        "(default: paths.CONTENT_SERIES_RUN).",
    )
    parser.add_argument(
        "--rates-dir",
        type=Path,
        default=None,
        help="A folder whose summaries/ hold the rates stage's tables "
        "(default: the content run's own).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("paper/figures/figure04")
    )
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = args.content_run_dir or (
        paths.content_series_root() / paths.CONTENT_SERIES_RUN
    )
    rates_dir = args.rates_dir or run_dir
    tables = read_content_inputs(run_dir, rates_dir)
    fig = generate_figure(read_event_inputs(), tables)
    check_journal_limits(fig)
    logging.info(f"Saving to {args.output_dir}...")
    save_figure(fig, "figure04", base_dir=args.output_dir)
    record = figure_record(run_dir, TABLES, produced_by(__file__))
    record["content_series_run"] = record.pop("rate_series_run")
    record["rates"] = {
        "folder": str(rates_dir) if args.rates_dir else run_dir.name,
        "tables": summaries_record(rates_dir, RATE_TABLES),
    }
    record["heldout"] = heldout_files_record(run_dir)
    write_json(
        args.output_dir / "figure04.provenance.json",
        record,
        indent=2,
        final_newline=True,
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
