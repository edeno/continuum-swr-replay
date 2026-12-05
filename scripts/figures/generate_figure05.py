#!/usr/bin/env python
"""Generate Figure 5: how the content of SWR and No SWR events at the wells
changes over a visit and with experience.

The lead split the content figure in two (2026-12-04: a figure is at most
6.5 x 8 in, and no row was to be removed): where the content lies on the
track is Figure 4 (``generate_figure04.py``); this figure holds the content
series' panels (Figure 4d to i before, lettered a to f), each row given the
height it lacked. The two kinds are drawn apart in their colors
(``palettes.COLORS``), named once in the strip above the panels with their
numbers of events in the fits of the model with every term (``joint``, animal
fits; the content run's ``units`` table, ``events_in_fits``); a thin
line or a dot per animal and the mean over the animals. Content is on arms,
the track segments; the wells are their end points.

    What the content is at the wells over a visit (the content series run,
    ``docs/content_series.md``; a draft run, none of its values reported)
        a — where the content is: for each kind a pair of cells, the time
            since arrival (0 to 8 s) and the time until leaving (3 s to 0, no
            y axis of its own), the six classes stacked to one: the mean over
            the animals of each animal's mean share of content on the class
            over the cell's events, an event without the class counting 0
            (``plain_shares.stacked_class_shares``; every event, rewarded or
            not); no animal's line, no model, no chance line; the classes
            named in one legend at the right, the top band first.
        b — each class with every animal and the even share, the data alone
            (no model line: the lead, 2026-12-04): three groups (the arm of
            the current well, the arm of the previous well, the arms of wells
            in the other patches), each a pair of cells as a's; the share of
            content on the class (``share_<class>``: the mean over the cell's
            events that have the class; the other patches' arms together), a
            thin line per animal and the mean over the animals thick, both
            kinds overlaid; the even share of the class dashed, its mean number of
            arms over nine (``plain_shares.mean_class_arms``), named "even" at
            each new level; the first second after arrival shaded ("few
            events", named once); each group's title in the class's color of
            a; one y axis from 0 to at least 0.75.
        c — the current well's arm, the model (``joint``, animal fits): two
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
            before leaving). The value cells of c, d and e are for No
            SWR, SWR and their ratio, SWR over No SWR, drawn as every value
            cell of the figures (``series_figure_standards.draw_value_cell``: the
            same width, label pattern and reference line; the ratio's tick
            label "Ratio, SWR to No SWR"). The times and "at the events' times" are
            left to the caption.
        d — the arms visited recently, the model (the lead, 2026-12-04: the
            previous arm's suppression is part of the recency effect; the
            previous well's arm is the most recently visited other arm, 2
            trials in the model's count, every other visited arm 3 or more):
            first the previous well's arm's level against the reference arms
            (``role_previous``; dots as c's, on an odds axis of its own with
            c's limits, 0.25 to 16, and no y label: the same quantity against
            the same reference arms as c's, labeled once, at c),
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
        e — reward, the model (the lead, 2026-12-04: reward its own letter):
            the current well's arm after the reward against no reward yet, at
            the events' times (``rew_at_event_times``, ``rew:cur`` and its
            curve, per raw unit: ``rew`` is 1 from a rewarded visit's pump
            onset on, 0 on an unrewarded visit and before the pump onset), on
            its own odds axis, 0.25 to 4.
        f — prediction of held-out events, across the figure's width: the
            gain of the terms a to e test (the lead, 2026-12-04), in the order
            the text makes its claims, the arm role, the time since arrival,
            the time until leaving, the arms not visited recently, the reward
            on this visit (``content_series_comparison.FIGURE5_HELDOUT_ENTRIES``),
            drawn as the supplement's full panel S5p draws every entry
            (``content_series_panels.draw_heldout_entries``, on its axis),
            from the run's held-out stage.

In a and b the cells nearest a clock's zero are merged, for each kind, until
they hold ``plain_shares.FIRST_CELL_SHARE`` (5 %) of the line's events in the
drawn range (``content_series_panels.merged_share_tables``; nothing is
excluded) and drawn flat over their span. The classes of arm
(``plain_shares.ARM_CLASSES``) hold the nine arms, one arm in one class, each
in its color (``palettes.ARM_CLASS_COLORS``). In the observed panels the y
axis spans the mean lines (``series_figure_standards.observed_axis``); an animal's
line that leaves it is marked at the axis' edge. Every x axis of a to d is
linear. Nothing is fitted here.

The reward data by class of arm and every held-out entry are the
supplement's (S5o, S5p); the overlap of successive events and the previous
event's arm are Figure 6's. The content run is
:data:`paths.CONTENT_SERIES_RUN` (``--content-run-dir``; the ``rates`` stage's
tables from ``--rates-dir``, by default the run's). The figure saves beside
itself the content run's tables it read (``figure05.provenance.json``).

Usage
-----
    python scripts/figures/generate_figure05.py
    python scripts/figures/generate_figure05.py --content-run-dir <a content series run>
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

import continuum_swr_replay.visualization.figure_utilities as figure_utilities
from continuum_swr_replay import paths
from continuum_swr_replay.analysis.replay_models.content.content_series_comparison import (
    FIGURE5_HELDOUT_ENTRIES,
)
from continuum_swr_replay.analysis.replay_models.series_comparison import (
    only_heldout_dir,
)
from continuum_swr_replay.analysis.replay_models.series_run_reader import (
    figure_record,
    heldout_files_record,
    rates_record,
    read_heldout,
    read_summaries,
)
from continuum_swr_replay.runs.io import write_json
from continuum_swr_replay.runs.provenance import produced_by
from continuum_swr_replay.visualization.content_series_panels import (
    CLASS_CELLS,
    CURRENT_ARM_CURVES,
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
    merged_share_tables,
    pairs,
)
from continuum_swr_replay.visualization.figure_utilities import save_figure
from continuum_swr_replay.visualization.panel_layout import fit_full_width
from continuum_swr_replay.visualization.publication_style import (
    check_full_width,
    check_journal_limits,
    set_publication_style,
)
from continuum_swr_replay.visualization.series_figure_standards import (
    JOINT,
    ROW_WIDTH_IN,
    VALUE_CELL_WIDTH_IN,
    draw_kind_legend,
    grid_figure,
    letter_panels,
    over_animals,
    values_over_animals,
)

figure_utilities.set_figure_defaults(context="paper")
set_publication_style()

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
events in the fits; the current arm's curves for c's second cell; the
recency curve for d)."""

RATE_TABLES = (OBSERVED_SHARES, over_animals(OBSERVED_SHARES))
"""The ``rates`` stage's summary tables (``--rates-dir``)."""


def read_content_inputs(
    run_dir: Path | None = None,
    rates_dir: Path | None = None,
    heldout: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """The summary tables :data:`TABLES` of the content run ``run_dir`` (by
    default ``paths.content_series_run_dir()``),
    :data:`RATE_TABLES` from ``rates_dir``'s ``summaries/`` (by default the
    same run) and the held-out gains of the stage ``heldout`` (by default the
    pinned one, ``paths.series_heldout_dir("content")``)."""
    if run_dir is None:
        run_dir = paths.content_series_run_dir()
    return (
        read_summaries(run_dir, TABLES)
        | read_summaries(rates_dir or run_dir, RATE_TABLES)
        | read_heldout(heldout or paths.series_heldout_dir("content"))
    )


LAYOUT = (
    (*STACK_CELLS, None),
    CLASS_CELLS,
    (*SUMMARY_CELLS, *RECENT_CELLS),
    (REWARD_MODEL_CELL, "heldout"),
)
"""The rows, each its cells left to right: a, a pair of clocks per kind (the
empty cell at the row's end holds the classes' legend); b, a pair of clocks
per class; c, the current well's arm (two cells), then d, the arms visited
recently (two cells); e, reward (one cell), then f, the held-out gains of
the terms the text tests, filling the row (as Figure 3's model row)."""

CLOSE = (*pairs(STACK_CELLS), *pairs(CLASS_CELLS), SUMMARY_CELLS)
"""The cells that sit close on one y axis (``series_figure_standards.JOINED_GAP``):
c's two; d's two have their own y axes (:data:`D_INNER_GAP`)."""

#: The axes height (in) of every row, as Figures 3 and 6 have them, and the
#: gaps after the rows (after a, its two-line clock labels and b's class
#: titles; after b, its labels and c's and d's two-line titles; after c and
#: d, their two-line x labels and e's two-line title).
AXES_HEIGHT = 0.95
ROW_GAPS = {0: 0.72, 1: 0.86, 2: 0.82}
#: The room (in) above the first row: its titles and letters, and the kinds'
#: legend above them (``series_figure_standards.draw_kind_legend``).
TOP_ROOM = 0.62
#: The rows' cells' relative widths: a clock since arrival (8 s) wider than
#: until leaving (3 s); a's legend in the empty cell at its end. The model
#: rows' widths and gaps are in inches (each row is 5.8175 in wide), so that
#: the value cells are ``series_figure_standards.VALUE_CELL_WIDTH_IN`` wide.
_CLOCK_WIDTHS = (1.45, 1.0)
#: The gaps between groups of cells (shares of a cell's width in rows a and
#: b; inches in rows c to f): a's two kinds; b's classes; between c and d (d's
#: first cell has tick labels and no y label); d's two cells (room for the
#: recency curve's own y label); c's two cells (one y axis: room between
#: their titles); between e and f (room for f's y label).
A_GAP, B_GAP = 0.45, 0.4
C_D_GAP, D_INNER_GAP, C_INNER_GAP, E_F_GAP = 0.6, 0.62, 0.2, 0.75
#: c's leaving curve's width (in).
LEAVING_WIDTH_IN = 1.0
ROW_WIDTHS = {
    0: _CLOCK_WIDTHS * 2 + (1.75,),
    1: _CLOCK_WIDTHS * 3,
    2: (
        VALUE_CELL_WIDTH_IN,
        LEAVING_WIDTH_IN,
        VALUE_CELL_WIDTH_IN,
        ROW_WIDTH_IN
        - 2 * VALUE_CELL_WIDTH_IN
        - LEAVING_WIDTH_IN
        - C_INNER_GAP
        - C_D_GAP
        - D_INNER_GAP,
    ),
    3: (VALUE_CELL_WIDTH_IN, ROW_WIDTH_IN - VALUE_CELL_WIDTH_IN - E_F_GAP),
}
#: The gap between the two cells of a's and b's pairs of clocks (a share of
#: a cell's width): room between one cell's last tick label and the next's
#: first.
PAIR_INNER_GAP = 0.22


def generate_figure(tables: Mapping[str, pd.DataFrame]) -> Figure:
    """Draw the figure from :func:`read_content_inputs`' tables (the shares
    read in merged first cells, ``content_series_panels.merged_share_tables``):
    the rows laid out by :data:`LAYOUT`, its letters placed, its placement
    checked and the kinds named above the panels.

    Raises
    ------
    ValueError
        If a text runs into another or a panel into another
        (``check_placement``), or a table lacks a line a panel draws.
    """
    tables = merged_share_tables(tables)
    fig, axes = grid_figure(
        LAYOUT,
        axes_height=AXES_HEIGHT,
        column_gaps={0: A_GAP, 1: B_GAP},
        row_gaps=ROW_GAPS,
        pair_gaps={
            (STACK_CELLS[-1], None): A_GAP,
            (SUMMARY_CELLS[-1], RECENT_CELLS[0]): C_D_GAP,
            RECENT_CELLS: D_INNER_GAP,
            SUMMARY_CELLS: C_INNER_GAP,
            (REWARD_MODEL_CELL, "heldout"): E_F_GAP,
            **dict.fromkeys((*pairs(STACK_CELLS), *pairs(CLASS_CELLS)), PAIR_INNER_GAP),
        },
        cell_widths=ROW_WIDTHS,
        joined=CLOSE,
        top=TOP_ROOM,
    )
    draw_where(axes, tables)
    draw_classes(axes, tables)
    draw_roles(axes, tables)
    draw_leaving_curve(axes["leaving_curve"], tables)
    draw_reward_model(axes, tables)
    draw_recency_model(axes["recency"], tables)
    draw_heldout_entries(
        axes["heldout"], tables, FIGURE5_HELDOUT_ENTRIES, group_ends=()
    )
    fit_full_width(fig)
    letter_panels(
        fig,
        axes,
        LAYOUT,
        joined=(STACK_CELLS, CLASS_CELLS, SUMMARY_CELLS, RECENT_CELLS),
    )
    draw_kind_legend(fig, events_in_fits(tables["units"], JOINT))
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
        help="The content series run of the panels "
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
        "--output-dir", type=Path, default=Path("paper/figures/figure05")
    )
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = args.content_run_dir or paths.content_series_run_dir()
    rates_dir = args.rates_dir or run_dir
    heldout = (
        only_heldout_dir(run_dir)
        if args.content_run_dir
        else paths.series_heldout_dir("content")
    )
    fig = generate_figure(read_content_inputs(run_dir, rates_dir, heldout))
    check_journal_limits(fig)
    check_full_width(fig)
    logging.info(f"Saving to {args.output_dir}...")
    save_figure(fig, "figure05", base_dir=args.output_dir)
    record = figure_record(
        run_dir, TABLES, produced_by(__file__), run_key="content_series_run"
    )
    record["rates"] = rates_record(args.rates_dir, run_dir, RATE_TABLES)
    record["heldout"] = heldout_files_record(heldout)
    write_json(
        args.output_dir / "figure05.provenance.json",
        record,
        indent=2,
        final_newline=True,
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
