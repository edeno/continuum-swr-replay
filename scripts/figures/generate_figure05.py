#!/usr/bin/env python
"""Generate Figure 5: how the content of SWR and No SWR events at the wells
changes over a visit and with experience.

The lead split the content figure in two (2026-12-04: a figure is at most
6.5 x 8 in, and no row was to be removed): where the content lies on the
track is in Figure 3 (``generate_figure03.py``, its panels e to g); this figure holds the content
series' panels (Figure 4d to i before, lettered a to f), each row given the
height it lacked; the panels after a patch switch were added on 2026-12-13,
every row made lower so that the eight panels fit the journal's height
(:data:`AXES_HEIGHT`), and placed after d (the lead, 2026-12-13: the panels
lettered a to h in the order a, b, c, d, the two after a switch, reward,
the held-out gains). The two kinds are drawn apart in their colors
(``palettes.COLORS``), named once in the strip above the panels with their
numbers of events in the fits of the model with every term (``joint``, animal
fits; the content run's ``units`` table, ``events_in_fits``); a thin
line or a dot per animal and the mean over the animals. Content is on arms,
the track segments; the wells are their end points.

    What the content is at the wells over a visit (the content series run,
    ``docs/content_series.md``)
        a — where the content is on the track, a strip of small maps
            (the lead, 2026-12-18, in place of the stacked shares by class
            of arm): the track in the content maps' common frame
            (``content.map_frame``; the frame by history, each epoch weighted
            the same), each segment colored by the content per cm against
            content spread evenly over the track, log2 (``map_values.against_even``:
            the mean over the animals of each animal's share; the color bar
            from 1/8 to 8), five segments an arm (the stored 20 or 10 joined,
            ``map_values.coarser_log``); No SWR above, SWR below, named at the
            left in the kinds' colors; three blocks (``content_map_panels.STRIP_BLOCKS``):
            the time since arrival (under 2 s, over 5 s), the time until
            leaving (over 3 s, 1.5 to 3 s, 0.5 to 1.5 s, under 0.5 s) and the
            visits around a patch switch (3 to 5 visits before the last
            before the move, the last, the first after it, 3 to 5 visits
            after the first; a dashed line at the switch), where the upper
            left patch is the other patch of the move, the one moved to next
            before the switch and the one just left after it, each half's
            line says which (``map_values._across_switch_page``); a magenta
            dot, the animal's median position over the column's events
            (``map_values.animal_mark``; the outline of the middle 95 % of its
            positions, drawn on the lab's pages, is smaller than the dot at
            this size and left out); at the left the frame drawn larger in
            gray with its parts named and the color bar under it. Read from
            the stored content maps (``--content-maps-dir``, by default
            ``content_maps/`` under the data root;
            ``scripts/replay_models/content/draw_content_maps.py``) through
            ``map_outputs.read_content_maps``, which refuses them unless they
            are complete and current; the maps are not computed here.
        b — each class with every animal and the even share, the data alone
            (no model line: the lead, 2026-12-04): three groups (the arm of
            the current well, the other well's arm of this patch, the four
            well arms of the other patches), each a pair of cells, the time
            since arrival (0 to 8 s) and the time until leaving (3 s to 0, no
            y axis of its own); the
            share of content on the class (``share_<class>``: the mean over
            the cell's events; the other patches' well arms together), a
            thin line per animal and the mean over the animals thick, both
            kinds overlaid; the even share of the class dashed, its mean number of
            arms over nine (``plain_shares.mean_class_arms``), named "even" at
            each new level (right of the first group's cell until leaving,
            on the line; in the last group's cell since arrival, above the
            line at its right end); the first second after arrival shaded ("few
            events", named once); each group's title in the class's color
            (``palettes.ARM_CLASS_COLORS``); one y axis from 0 to at least 0.75.
        c — the current well's arm, the model (``joint``, animal fits): two
            cells on one odds axis labeled once ("Odds ratio of content";
            0.25 to 16, the leaving curve's range), each title the contrast in
            plain words (``content_series_panels.SUMMARY_TITLES``): its level
            against the same arm when its well lies in another patch (the
            model gives each arm its own level, ``arm:session``;
            ``place_current``); the current well's arm against them by the
            time until leaving, 3 s to 0, the model's curve (the current
            place's level plus its leaving curve, at the unit's typical event
            and the other curves at their means: ``place_clock_curves`` on
            the current place, as S5l draws it), each animal thin, the mean
            and its simultaneous band (the reported
            ``leaving_quarter_s_vs_2_s:current`` is this curve at 0.25 s over
            2 s before leaving). The value cells of c, d, f and g are for No
            SWR, SWR and their ratio, SWR over No SWR, drawn as every value
            cell of the figures (``series_figure_standards.draw_value_cell``: the
            same width, label pattern and reference line; the ratio's tick
            label "Ratio, SWR to No SWR"). The times and "at the events' times" are
            left to the caption.
        d — the places visited recently, the model (the lead, 2026-12-04:
            the suppression of the arms visited recently is one effect):
            first two value cells on one y axis, the levels of the two other
            places of the current patch, each against the same arm in
            another patch: the
            other well's arm of this patch (``place_near_well``: the previous
            well's arm when the animal stays in its patch) and its trunk arm
            (``place_near_trunk``), on c's odds axis (0.25 to 16) with no y
            label (labeled once, at c; the lead, 2026-12-13, in place of the
            previous well's arm, which the models by place have no level of);
            then the model's recency curve, the effect of the visits since an
            arm's well was last visited (one per well visit, as e's counts;
            the model's count less 1, so 1 is the well visited just before
            the current one, ``content.design.visits_since_last_visit``) on
            the odds of content on that well
            arm of another patch (the visited ones only, decision C11;
            ``recency_curves``, the recency term of ``joint``, animal fits),
            as odds against the curve's mean over the unit's visited far-well
            rows (the curve sums to zero there), both kinds overlaid, each
            animal thin, the mean and its simultaneous band, 0 to 20 visits,
            where the curve rose in draft 5 (the stored grid runs from 1 to
            199 visits since; a point with no row in an animal fit is not
            drawn), on its
            own log axis from 0.4 to 2.5
            (``content_series_panels.draw_recency_model``). The levels and the
            curve keep their own axes: the levels are against the reference
            arms, the curve against its own mean over the visited ones. The observed
            share by the same count, with the model's fitted share, and the
            curve of SWR over No SWR are S5n.
    After a patch switch (the lead, 2026-12-13, as Figure 4c and 4e for the
    rate)
        e — the data: for b's three classes a pair of cells, the visits until
            the next patch switch (20 to 0, reversed) and the visits since the
            last one (0 to 20; ``series_figure_standards.patch_count_axis``,
            Figure 4c's axis), the share of content on the class at each
            count (``plain_shares.observed_count_shares``: an event counts
            where its count applies, ``series_form.curve_applies``, the rate
            series' rule; the ``rates`` stage's ``observed_count_shares`` and
            its summary), a thin line per animal and the mean thick, both
            kinds overlaid, the first visit after a switch (0 visits since)
            a point on each kind's mean, the class's even share dashed, b's
            titles in the classes' colors; one y axis of its own (not b's),
            labeled once, from 0 to just above the mean lines
            (``series_figure_standards.observed_axis``, about 0.55; an
            animal's line above it marked at its edge).
        f — the model: the step on the first visit in a new patch against
            the other visits, on each of its five places (``first_visit:<s>``
            of ``joint:first-visit``, the joint model with the steps in place
            of the patch-switch curves, animal fits): the arm of the current
            well, the other well's arm and the trunk arm of the new patch,
            the trunk arms of the other patches, the well arms of the patch
            just left; value cells close in a row on one odds axis (0.4 to
            10, holding every animal's value), titled in plain words under
            the panel's title.

    Reward and the prediction of held-out events
        g — reward, the model (the lead, 2026-12-04: reward its own letter):
            the current well's arm after the reward against no reward yet, at
            the events' times (``rew_at_event_times:current``,
            ``rew:current`` and its curve, per raw unit: ``rew`` is 1 from a rewarded visit's pump
            onset on, 0 on an unrewarded visit and before the pump onset), on
            its own odds axis, 0.25 to 4.
        h — prediction of held-out events, across the figure's width: the
            gain of the terms the other panels test (the lead, 2026-12-04), in the order
            the text makes its claims, the place, the time since arrival,
            the time until leaving, the recent visits and the patch switch, the reward
            on this visit (``content.comparison.FIGURE5_HELDOUT_ENTRIES``),
            drawn as the supplement's full panel S5p draws every entry
            (``content_series_panels.draw_heldout_entries``, on its axis),
            from the run's held-out stage, with a third column after SWR
            (the lead, 2026-12-13): SWR minus No SWR, each animal's SWR gain
            less its No SWR gain (``series_comparison.kind_difference_gains``),
            a dark gray dot per animal and the summary's row of
            ``declared_tests.DIFFERENCE`` with its interval in black, as a
            value cell draws its ratio column; a difference, not a ratio,
            the gains being in nats; named in h's key ("SWR minus No SWR",
            ``draw_term_gains``' ``difference``).

In b the cells nearest a clock's zero are merged, for each kind, until
they hold ``plain_shares.FIRST_CELL_SHARE`` (5 %) of the line's events in the
drawn range (``content_series_panels.merged_share_tables``; nothing is
excluded) and drawn flat over their span. The classes of arm
(``plain_shares.ARM_CLASSES``, the content model's places,
``content_cohort.assign_places``) hold the nine arms, one arm in one class,
each in its color (``palettes.ARM_CLASS_COLORS``). In the observed panels the y
axis spans the mean lines (``series_figure_standards.observed_axis``); an animal's
line that leaves it is marked at the axis' edge. Every x axis of a to e is
linear. Nothing is fitted in a, b and e.

The stacked shares by class of arm that panel a drew until 2026-12-18
(``content_series_panels.draw_where``) are kept in the code and drawn by no
figure.

The reward data by class of arm and every held-out entry are the
supplement's (S5o, S5p); the overlap of successive events and the previous
event's arm are Figure 6's. The content run is
:data:`pinned_runs.CONTENT_SERIES_RUN` (``--content-run-dir``; the ``rates`` stage's
tables from ``--rates-dir``, by default the run's). The figure saves beside
itself the content run's tables and the content maps it read
(``figure05.provenance.json``, ``figure_utilities.figure_record``).

Usage
-----
    python scripts/figures/generate_figure05.py
    python scripts/figures/generate_figure05.py --content-run-dir <a content series run>
    python scripts/figures/generate_figure05.py --content-maps-dir <a content maps folder>
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

import continuum_swr_replay.visualization.figure_utilities as figure_utilities
from continuum_swr_replay.analysis.replay_models.content.comparison import (
    FIGURE5_HELDOUT_ENTRIES,
)
from continuum_swr_replay.analysis.replay_models.content.map_outputs import (
    StoredMaps,
    drawn_values_file,
    read_content_maps,
)
from continuum_swr_replay.analysis.replay_models.content.models import (
    FIRST_VISIT_MODEL,
)
from continuum_swr_replay.analysis.replay_models.series_run_reader import (
    heldout_paths,
    read_heldout,
    read_summaries,
    series_run,
    summary_paths,
)
from continuum_swr_replay.paths import (
    CONTENT_MAPS_DIR,
    processed_data_dir,
    replay_content_dir,
    table_path,
)
from continuum_swr_replay.runs.io import rel
from continuum_swr_replay.visualization.content_map_panels import (
    STRIP_BLOCKS,
    draw_map_strip,
    strip_size_cm,
)
from continuum_swr_replay.visualization.content_series_panels import (
    CLASS_CELLS,
    COUNT_SHARES,
    FIRST_VISIT_CELLS,
    NEAR_CELLS,
    OBSERVED_SHARES,
    PLACE_CURVES,
    RECENCY_CURVES,
    RECENT_CELLS,
    REWARD_MODEL_CELL,
    SUMMARY_CELLS,
    SWITCH_CELLS,
    draw_classes,
    draw_first_visit_places,
    draw_heldout_entries,
    draw_leaving_curve,
    draw_places,
    draw_recency_model,
    draw_reward_model,
    draw_switch_shares,
    events_in_fits,
    merged_share_tables,
    pairs,
)
from continuum_swr_replay.visualization.figure_utilities import save_checked
from continuum_swr_replay.visualization.panel_layout import fit_full_width
from continuum_swr_replay.visualization.publication_style import (
    set_publication_style,
)
from continuum_swr_replay.visualization.series_figure_standards import (
    JOINT,
    RIGHT,
    ROW_WIDTH_IN,
    VALUE_CELL_WIDTH_IN,
    draw_kind_legend,
    grid_figure,
    letter_panels,
    over_animals,
    values_over_animals,
)

TABLES = (
    "units",
    "values",
    values_over_animals(JOINT),
    values_over_animals(FIRST_VISIT_MODEL),
    PLACE_CURVES,
    over_animals(PLACE_CURVES),
    RECENCY_CURVES,
    over_animals(RECENCY_CURVES),
)
"""The summary tables of the content run (``units`` for each kind's number of
events in the fits; the places' curves for c's second cell; the
recency curve for d; the values of the model with the first-visit steps for
f)."""

RATE_TABLES = (
    OBSERVED_SHARES,
    over_animals(OBSERVED_SHARES),
    COUNT_SHARES,
    over_animals(COUNT_SHARES),
)
"""The ``rates`` stage's summary tables (``--rates-dir``)."""


def read_content_inputs(
    run_dir: Path, rates_dir: Path | None, heldout: Path
) -> dict[str, pd.DataFrame]:
    """The summary tables :data:`TABLES` of the content run ``run_dir``
    (``series_run_reader.series_run``), :data:`RATE_TABLES` from
    ``rates_dir``'s ``summaries/`` (None: the same run) and the held-out
    gains of the stage ``heldout``."""
    return (
        read_summaries(run_dir, TABLES)
        | read_summaries(rates_dir or run_dir, RATE_TABLES)
        | read_heldout(heldout)
    )


LAYOUT = (
    CLASS_CELLS,
    (*SUMMARY_CELLS, *RECENT_CELLS),
    SWITCH_CELLS,
    FIRST_VISIT_CELLS,
    (REWARD_MODEL_CELL, "heldout"),
)
"""The rows under panel a's strip of maps (:func:`draw_strip`), each its cells
left to right (the lead, 2026-12-13: the panels after a patch switch before
reward and the held-out gains): b, a pair of clocks per class; c, the current well's arm (two cells), then
d, the places visited recently (three cells); e, a pair of visit counts
around a patch switch per class, as b; f, the first-visit step on each of
its five places, filling the row; g, reward (one cell), then h, the
held-out gains of the terms the text tests, filling the row (as Figure 4's
model row)."""

CLOSE = (
    *pairs(CLASS_CELLS),
    SUMMARY_CELLS,
    NEAR_CELLS,
    *pairs(SWITCH_CELLS),
    FIRST_VISIT_CELLS,
)
"""The cells that sit close on one y axis (``series_figure_standards.JOINED_GAP``):
c's two and d's two value cells, e's pairs and f's five value cells; d's
recency curve has its own y axis (:data:`D_INNER_GAP`)."""

#: The axes height (in) of every row, and the gaps after the rows (after b,
#: its labels and c's and d's two-line titles; after c and d, their two-line x labels and
#: e's class titles; after e, its two-line count labels and f's title above
#: its cells' two-line titles; after f, its value cells' three-line labels
#: and g's two-line title). Each gap is the text it holds and about 0.15 in
#: between the rows' texts (room for the next row's letter); the axes take
#: the rest of the journal's 20 cm height (the lead, 2026-12-13: all eight
#: panels in one figure; the rows were 0.95 in, as Figures 4 and 6 have them,
#: before e and f were added).
AXES_HEIGHT = 0.515
ROW_GAPS = {0: 0.77, 1: 0.70, 2: 0.95, 3: 0.70}
#: Panel a's strip of maps (``content_map_panels.draw_map_strip``), from the
#: figure's top (in): the room for the kinds' legend above the strip's
#: headings (``series_figure_standards.draw_kind_legend``), the strip's texts
#: above its maps (its headings, a part's line, the columns' titles), then
#: the maps (``content_map_panels.strip_size_cm``), and the gap from the maps
#: to b's axes (b's class titles, b's letter above them). The key's left edge
#: (in): its parts' names reach about as far left as b's y label, so that a's
#: letter stands over b's and the strip does not widen the figure.
LEGEND_ROOM_IN, STRIP_TEXT_IN, STRIP_TO_B_IN, KEY_LEFT_IN = 0.24, 0.36, 0.26, 0.26
MAPS_TOP_IN = LEGEND_ROOM_IN + STRIP_TEXT_IN
STRIP_ROOM_IN = MAPS_TOP_IN + strip_size_cm()[1] / 2.54 + STRIP_TO_B_IN
#: The rows' cells' relative widths: a clock since arrival (8 s) wider than
#: until leaving (3 s). The model
#: rows' widths and gaps are in inches (each row is 5.8175 in wide), so that
#: the value cells are ``series_figure_standards.VALUE_CELL_WIDTH_IN`` wide.
_CLOCK_WIDTHS = (1.45, 1.0)
#: The gaps between groups of cells (shares of a cell's width in rows b and
#: e; inches in the model rows): b's and e's classes;
#: between c and d (d's first cell has tick labels and no y label); d's value
#: cells and its recency curve (room for the curve's own y label); c's two
#: cells and d's two value cells (one y axis each: room between their
#: titles); between g and h (room for h's y label).
B_GAP = 0.4
C_D_GAP, D_INNER_GAP, C_INNER_GAP, NEAR_INNER_GAP, G_H_GAP = (
    0.42,
    0.56,
    0.14,
    0.14,
    0.75,
)
#: c's leaving curve's width (in); d's recency curve takes the row's rest.
LEAVING_WIDTH_IN = 0.8
ROW_WIDTHS = {
    0: _CLOCK_WIDTHS * 3,
    1: (
        VALUE_CELL_WIDTH_IN,
        LEAVING_WIDTH_IN,
        VALUE_CELL_WIDTH_IN,
        VALUE_CELL_WIDTH_IN,
        ROW_WIDTH_IN
        - 3 * VALUE_CELL_WIDTH_IN
        - LEAVING_WIDTH_IN
        - C_INNER_GAP
        - C_D_GAP
        - NEAR_INNER_GAP
        - D_INNER_GAP,
    ),
    2: (1.0,) * len(SWITCH_CELLS),
    3: (VALUE_CELL_WIDTH_IN,) * len(FIRST_VISIT_CELLS),
    4: (VALUE_CELL_WIDTH_IN, ROW_WIDTH_IN - VALUE_CELL_WIDTH_IN - G_H_GAP),
}
#: The gap (in) between f's value cells: its five cells fill the row.
F_INNER_GAP = (ROW_WIDTH_IN - len(FIRST_VISIT_CELLS) * VALUE_CELL_WIDTH_IN) / (
    len(FIRST_VISIT_CELLS) - 1
)
#: The gap between the two cells of b's pairs of clocks (a share of a cell's
#: width): room between one cell's last tick label and the next's
#: first.
PAIR_INNER_GAP = 0.22


def strip_columns(
    maps: StoredMaps,
) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    """The stored maps a's strip draws, by (page, stored title)
    (``content_map_panels.STRIP_BLOCKS``), read by name."""
    return {
        (block.page, stored): maps.column(block.page, stored)
        for block in STRIP_BLOCKS
        for stored, _ in block.columns
    }


def draw_strip(
    fig: Figure, columns: Mapping[tuple[str, str], tuple[np.ndarray, np.ndarray]]
) -> list[Axes]:
    """Panel a in the room above the rows: the strip of maps, its maps' top
    :data:`MAPS_TOP_IN` below the figure's top, its last map's right edge at
    the rows' right edge; its axes."""
    return draw_map_strip(
        fig,
        columns,
        top_in=MAPS_TOP_IN,
        right_in=RIGHT * fig.get_figwidth(),
        key_left_in=KEY_LEFT_IN,
    )


def generate_figure(
    tables: Mapping[str, pd.DataFrame],
    columns: Mapping[tuple[str, str], tuple[np.ndarray, np.ndarray]],
) -> Figure:
    """Draw the figure from :func:`read_content_inputs`' tables (the shares
    read in merged first cells, ``content_series_panels.merged_share_tables``)
    and a's stored maps (:func:`strip_columns`): a's strip above the rows laid
    out by :data:`LAYOUT`, its letters placed, its placement checked and the
    kinds named above the panels.

    Raises
    ------
    ValueError
        If a text runs into another or a panel into another
        (``check_placement``), a table lacks a line a panel draws, or a map
        of the strip is missing.
    """
    tables = merged_share_tables(tables)
    fig, axes = grid_figure(
        LAYOUT,
        above=STRIP_ROOM_IN,
        axes_height=AXES_HEIGHT,
        column_gaps={0: B_GAP, 2: B_GAP},
        row_gaps=ROW_GAPS,
        pair_gaps={
            (SUMMARY_CELLS[-1], RECENT_CELLS[0]): C_D_GAP,
            NEAR_CELLS: NEAR_INNER_GAP,
            RECENT_CELLS[1:]: D_INNER_GAP,
            SUMMARY_CELLS: C_INNER_GAP,
            (REWARD_MODEL_CELL, "heldout"): G_H_GAP,
            **dict.fromkeys(
                (*pairs(CLASS_CELLS), *pairs(SWITCH_CELLS)),
                PAIR_INNER_GAP,
            ),
            **dict.fromkeys(
                zip(FIRST_VISIT_CELLS[:-1], FIRST_VISIT_CELLS[1:], strict=True),
                F_INNER_GAP,
            ),
        },
        cell_widths=ROW_WIDTHS,
        joined=CLOSE,
        top=0.0,
    )
    draw_classes(axes, tables)
    draw_places(axes, tables)
    draw_leaving_curve(axes["leaving_curve"], tables)
    draw_reward_model(axes, tables)
    draw_recency_model(axes["recency"], tables)
    draw_heldout_entries(
        axes["heldout"], tables, FIGURE5_HELDOUT_ENTRIES, group_ends=(), difference=True
    )
    draw_switch_shares(axes, tables)
    draw_first_visit_places(axes, tables)
    strip = draw_strip(fig, columns)
    fit_full_width(fig)
    letter_panels(
        fig,
        axes,
        LAYOUT,
        first=[strip],
        # a's letter beside the strip's headings, at the key's height
        heights={"a": strip[:1]},
        joined=(
            CLASS_CELLS,
            SUMMARY_CELLS,
            RECENT_CELLS,
            SWITCH_CELLS,
            FIRST_VISIT_CELLS,
        ),
    )
    draw_kind_legend(fig, events_in_fits(tables["units"], JOINT))
    return fig


def panel_axes(fig: Figure, panel: str) -> Axes:
    """A cell's axes of a figure :func:`generate_figure` made, by its name in
    :data:`LAYOUT` (``grid_figure`` adds them first, before a's strip)."""
    names = [name for row in LAYOUT for name in row if name is not None]
    return fig.axes[names.index(panel)]


def main(argv: Sequence[str] | None = None) -> None:
    figure_utilities.set_figure_defaults(context="paper")
    set_publication_style()
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--content-run-dir",
        type=Path,
        default=None,
        help="The content series run of the panels "
        "(default: pinned_runs.CONTENT_SERIES_RUN).",
    )
    parser.add_argument(
        "--rates-dir",
        type=Path,
        default=None,
        help="A folder whose summaries/ hold the rates stage's tables "
        "(default: the content run's own).",
    )
    parser.add_argument(
        "--content-maps-dir",
        type=Path,
        default=None,
        help="The content maps of panel a "
        "(default: content_maps/ under the data root; "
        "scripts/replay_models/content/draw_content_maps.py).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("paper/figures/figure05")
    )
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir, heldout = series_run("content", args.content_run_dir)
    rates_dir = args.rates_dir or run_dir
    maps_dir = args.content_maps_dir or processed_data_dir() / CONTENT_MAPS_DIR
    maps = read_content_maps(maps_dir, table_path("event_table", replay_content_dir()))
    fig = generate_figure(
        read_content_inputs(run_dir, rates_dir, heldout), strip_columns(maps)
    )
    record = figure_utilities.figure_record(
        "figure05",
        __file__,
        [
            *summary_paths(run_dir, TABLES, require_provenance=True),
            *summary_paths(rates_dir, RATE_TABLES),
            *heldout_paths(heldout, ["gains", "gain_summary"]),
            maps_dir,
            maps_dir / drawn_values_file("history", "epochs"),
        ],
        details={
            "content_series_run": run_dir.name,
            "rates": rel(rates_dir),
            "heldout": {"run": heldout.parents[1].name, "settings": heldout.name},
            "content_maps": rel(maps_dir),
        },
    )
    save_checked(fig, "figure05", args.output_dir, record)
    plt.close(fig)


if __name__ == "__main__":
    main()
