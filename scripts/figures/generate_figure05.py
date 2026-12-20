#!/usr/bin/env python
"""Generate Figure 5: how the content of SWR and No SWR events at the wells
changes over a visit and with experience.

One panel for each effect (the lead, 2026-12-19, "lets use this version for
this figure": the prototype with one band for each effect, the bands in the
order of how much the two kinds differ, the recency in place of the place
levels and reward). Each panel is a band across the page under its heading
and a rule, and reads left to right the same way: where the content is on
the track (small maps), the data, the model, and the model's gain in the
prediction of held-out events. The two kinds are drawn apart in their colors
(``palettes.COLORS``), named once above the panels with their numbers of
events in the fits of the model with every term (``joint``, animal fits; the
content run's ``units`` table, ``events_in_fits``); a thin line or a dot per
animal and the mean over the animals. Content is on arms, the track
segments; the wells are their end points.

The maps (the lead, 2026-12-18, in place of the stacked shares by class of
arm): the track in the content maps' common frame (``content.map_frame``; the
frame by history, each epoch weighted the same), each segment colored by the
content per cm against content spread evenly over the track, log2
(``map_values.against_even``: the mean over the animals of each animal's
share; the color bar from 1/8 to 8), five segments an arm (the stored 20 or
10 joined, ``map_values.coarser_log``); No SWR above, SWR below, named at the
left in the kinds' colors; a magenta dot, the animal's median position over
the column's events (``map_values.animal_mark``), or the current well where
the page stores no mark (d). Read from the stored content maps
(``--content-maps-dir``, by default ``content_maps/`` under the data root;
``scripts/replay_models/content/draw_content_maps.py``) through
``map_outputs.read_content_maps``, which refuses them unless they are complete
and current; the maps are not computed here. The frame drawn larger in gray
with its parts named, and the color bar under it, are at the left of a
(``content_map_panels.draw_frame_key``).

The held-out cell of each panel (``content_series_panels.draw_heldout_entry``;
``content.comparison.FIGURE5_HELDOUT_ENTRIES``): the gain of the panel's term
for No SWR, for SWR, and SWR minus No SWR (each animal's SWR gain less its No
SWR gain, ``series_comparison.kind_difference_gains``; "Diff.", named above
the panels beside the kinds), a dot per animal, the mean over the animals and
its interval, on the held-out axis every figure shares, from the run's
held-out stage.

    a — after a patch switch. The maps of the first visit after the move and
        of 1, 2 and 3 to 5 visits after the first (the stored page's visits
        before the move are not drawn: the lead, 2026-12-18;
        ``map_values._across_switch_page``), so that in every map the upper
        left patch is the one the animal last left. The data: for three
        classes of arm (the arm of the current well, the other well's arm of
        this patch, the four well arms of the other patches) the share of
        content on the class by the visits since the last patch switch, 0 to
        20 (``plain_shares.observed_count_shares``: an event counts where
        its count applies, ``series_form.curve_applies``; the ``rates``
        stage's table and its summary), a thin line per animal and the mean
        thick, the first visit after a switch a point on each kind's mean,
        the class's even share dashed (its mean number of arms over nine,
        ``plain_shares.mean_class_arms``), each cell titled in the class's
        color (``palettes.ARM_CLASS_COLORS``); one y axis from 0 to just
        above the mean lines (``series_figure_standards.observed_axis``).
        Under them the model: the step on the first visit in a new patch
        against the other visits, on each of its five places
        (``first_visit:<s>`` of ``joint:first-visit``, the joint model with
        the steps in place of the patch-switch curves, animal fits): the arm
        of the current well, the other well's arm and the trunk arm of the
        new patch, the trunk arms of the other patches, the well arms of the
        patch just left; value cells close in a row on one odds axis (0.4 to
        10), for No SWR, SWR and their ratio
        (``series_figure_standards.draw_value_cell``). Held out: the step
        (``content.comparison.FIRST_VISIT_STEP``: the model with the steps
        against the model without the patch-switch curves).
    b — the time until leaving. The maps over 3 s and under 0.5 s before
        leaving. The data: the share of content on each of a's three classes
        by the time until leaving, 3 s to 0 (``share_<class>``: the mean
        over the cell's events), one y axis from 0 to at least 0.75. The
        model: the odds of content on the arm of the current well against
        the same arm when its well lies in another patch (the model gives
        each arm its own level, ``arm:session``) by the time until leaving
        (the current place's level plus its leaving curve, at the unit's
        typical event and the other curves at their means:
        ``place_clock_curves``, as S5l), each animal thin, the mean and its
        simultaneous band, on an odds axis from 0.25 to 16 (the reported
        ``leaving_quarter_s_vs_2_s:current`` is this curve at 0.25 s over
        2 s before leaving). Held out: the time until leaving.
    c — the time since arrival, as b: the maps under 2 s and over 5 s after
        arrival; the data, 0 to 8 s, the first second shaded ("few events");
        the model's curve by the time since arrival on b's odds axis (as
        S5k). Held out: the time since arrival.
    d — the visits since an arm's well was last visited. The maps of 1, 2 or
        3, 4 to 7, 8 to 15 and 16 or more visits since: each leaf arm of
        another well is drawn over the events at which that arm's own well
        was last visited the column's number of visits ago
        (``map_values.RecencyPage``), so the arms of one map come from
        different events; the trunk arms and the current well's arm have no
        such count and are gray. The data: the observed share of an event's
        content on one well arm of another patch whose well was visited
        before (decision C11; the rows the recency curve acts on), by the visits since that well's last visit (one per
        well visit; the model's count less 1, so 1 is the well visited just
        before the current one, ``content.design.visits_since_last_visit``),
        in cells of 5 to 20 visits (``plain_shares.observed_recency_shares``).
        The model: the recency curve on the odds of content on a visited
        well arm of another patch (``recency_curves``, the recency term of
        ``joint``, animal fits), as odds against the curve's mean over the
        unit's visited far-well rows (the curve sums to zero there), 0 to 20
        visits, on its own log axis from 0.4 to 2.5 (a point with no row in
        an animal fit is not drawn). Held out: the recent visits and the
        patch switch together (one comparison, decision C12), so its gain
        holds a's patch-switch curves too.

The data cells' nearest cells to a clock's zero are merged, for each kind,
until they hold ``plain_shares.FIRST_CELL_SHARE`` (5 %) of the line's events
in the drawn range (``content_series_panels.merged_share_tables``; nothing is
excluded) and drawn flat over their span. The classes of arm
(``plain_shares.ARM_CLASSES``, the content model's places,
``content_cohort.assign_places``) hold the nine arms, one arm in one class.
In the observed cells the y axis spans the mean lines; an animal's line that
leaves it is cut at the axis' edge, with no mark. Every x axis of the data is linear.
Nothing is fitted in the maps or the data.

Three standards differ in this figure, each for the bands' room: the five
value cells of a are :data:`STEP_CELL_IN` wide, not
``series_figure_standards.VALUE_CELL_WIDTH_IN``, beside a's held-out cell;
a held-out cell names its three columns under its axis and the difference in
the key above the panels; a clock's label is on one line.

What left this figure on 2026-12-19 is the supplement's fourth page (S5t to
S5v): the shares around a patch switch with the visits until the next one,
the places' levels (the current well's arm, the other well's arm and the
trunk arm of its patch) and the reward effect. The stacked shares by class of
arm are S5r; the reward data by class of arm and every held-out entry are
S5o and S5p; the overlap of successive events and the previous event's arm
are Figure 6's. The content run is :data:`pinned_runs.CONTENT_SERIES_RUN`
(``--content-run-dir``; the ``rates`` stage's tables from ``--rates-dir``, by
default the run's). The figure saves beside itself the content run's tables
and the content maps it read (``figure05.provenance.json``,
``figure_utilities.figure_record``).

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
from typing import NamedTuple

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
    MAP_GAP_CM,
    MAP_ROW_GAP_CM,
    RECENCY_BLOCK,
    RULE_GRAY,
    RULE_PT,
    STRIP_BLOCKS,
    StripBlock,
    draw_frame_key,
    draw_map_block,
    small_map_half_extent,
)
from continuum_swr_replay.visualization.content_series_panels import (
    B_GROUPS,
    CLOCKS,
    COUNT_SHARES,
    DIFFERENCE_NOTE,
    FIRST_VISIT_CELLS,
    OBSERVED_SHARES,
    PLACE_CURVES,
    RECENCY_CURVES,
    RECENCY_DATA_TITLE,
    RECENCY_MODEL_AXIS,
    RECENCY_SHARES,
    draw_class_counts,
    draw_class_shares,
    draw_clock_model,
    draw_first_visit_places,
    draw_heldout_entry,
    draw_recency,
    draw_recency_model,
    events_in_fits,
    merged_share_tables,
)
from continuum_swr_replay.visualization.figure_utilities import save_checked
from continuum_swr_replay.visualization.panel_layout import (
    LETTER_GAP_PT,
    fit_full_width,
    place_letters,
)
from continuum_swr_replay.visualization.publication_style import (
    LABEL_SIZE,
    SMALL_SIZE,
    check_placement,
    set_publication_style,
)
from continuum_swr_replay.visualization.series_figure_standards import (
    DIFFERENCE_COLOR,
    JOINT,
    WIDTH,
    draw_kind_legend,
    over_animals,
    values_over_animals,
)

TABLES = (
    "units",
    "values",
    values_over_animals(FIRST_VISIT_MODEL),
    PLACE_CURVES,
    over_animals(PLACE_CURVES),
    RECENCY_CURVES,
    over_animals(RECENCY_CURVES),
)
"""The summary tables of the content run (``units`` for each kind's number of
events in the fits; the values of the model with the first-visit steps for
a; the places' curves for b's and c's model cells; the recency curve for
d)."""

RATE_TABLES = (
    OBSERVED_SHARES,
    over_animals(OBSERVED_SHARES),
    COUNT_SHARES,
    over_animals(COUNT_SHARES),
    RECENCY_SHARES,
    over_animals(RECENCY_SHARES),
)
"""The ``rates`` stage's summary tables (``--rates-dir``): the shares by the
visit clocks (b, c), by the visits since a patch switch (a) and by the visits
since an arm's last visit (d)."""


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


class Band(NamedTuple):
    """One lettered panel, a band across the page: its heading, the block of
    maps it draws (``content_map_panels.StripBlock``) and its held-out entry
    (a label and a comparison of ``content.comparison.FIGURE5_HELDOUT_ENTRIES``)."""

    heading: str
    block: StripBlock
    heldout: tuple[str, str]


_BLOCKS = {block.page: block for block in (*STRIP_BLOCKS, RECENCY_BLOCK)}
BANDS: dict[str, Band] = {
    name: Band(heading, _BLOCKS[page], entry)
    for (name, heading, page), entry in zip(
        (
            ("switch", "After a patch switch", "across_switch"),
            ("leaving", "Until leaving", "until_leaving"),
            ("arrival", "Since arrival", "since_arrival"),
            ("recency", "Visits since an arm's well was last visited", "recent_visits"),
        ),
        FIGURE5_HELDOUT_ENTRIES,
        strict=True,
    )
}
"""The panels a to d, by name, in the order of how much the two kinds differ
(the lead, 2026-12-19)."""

#: The cells of the bands, by name: a band's data cells (one for each class
#: of ``content_series_panels.B_GROUPS``), its model cell and its held-out
#: cell; a's model cells are ``content_series_panels.FIRST_VISIT_CELLS``.
DATA_CELLS = {
    "switch": tuple(f"switch_{stem}" for _, stem, _ in B_GROUPS),
    **{
        clock: tuple(f"class_{stem}_{clock}" for _, stem, _ in B_GROUPS)
        for clock in CLOCKS
    },
    "recency": ("recency_data",),
}
MODEL_CELLS = {
    "leaving": "model_leaving",
    "arrival": "model_arrival",
    "recency": "recency",
}
HELDOUT_CELLS = {name: f"heldout_{name}" for name in BANDS}

#: A map's width (cm) and, from it, the two rows of maps' height (in), which
#: is every band's axes height. The maps are smaller than S5s's
#: (``content_map_panels.SMALL_MAP_CM``) so that four bands fit the page.
MAP_CM = 1.09
MAP_IN = MAP_CM / 2.54
MAPS_HEIGHT_IN = (
    2 * MAP_IN * small_map_half_extent()[1] / small_map_half_extent()[0]
    + MAP_ROW_GAP_CM / 2.54
)
#: The room above the first band for the kinds' legend, and the right edge
#: of every band (in from the figure's left).
LEGEND_ROOM_IN, RIGHT_IN = 0.30, 6.76
#: A band from its top (in): its heading and rule; the titles above its
#: cells; under its cells, the tick labels and an x label on one line, or on
#: two (d's count).
HEAD_IN, TITLES_IN, BELOW_IN, BELOW_TWO_LINES_IN = 0.18, 0.23, 0.33, 0.38
#: The rule's left end (the letters stand :data:`panel_layout.LETTER_LEFT_PT`
#: left of it) and how far right of it a heading starts (pt), clear of the
#: letter.
RULE_LEFT_IN, HEADING_DX_PT = 0.05, 15.0
#: a's second line, the first-visit steps (in): the room for its title and
#: its cells' two-line titles, the cells' height, the room for their
#: three-line group labels; the first cell's left edge, a cell's width and
#: the gap between cells. The cells are narrower than
#: ``series_figure_standards.VALUE_CELL_WIDTH_IN`` (1.1 in), which with a's
#: held-out cell would not fit the page's width.
STEP_TITLES_IN, STEP_HEIGHT_IN, STEP_BELOW_IN = 0.40, 0.52, 0.42
STEP_LEFT_IN, STEP_CELL_IN, STEP_GAP_IN = 0.62, 0.92, 0.10
#: The columns (in from the figure's left): the maps' left edge (a's stand
#: right of the key); the gap from a band's last map to its first data cell
#: (the y axis' labels); the model cells and the held-out cells, each at one
#: left edge and width in every band.
MAPS_LEFT_IN, SWITCH_MAPS_LEFT_IN, MAPS_TO_DATA_IN = 0.36, 1.58, 0.50
MODEL_LEFT_IN, MODEL_WIDTH_IN = 4.86, 0.66
HELDOUT_LEFT_IN, HELDOUT_WIDTH_IN = 6.00, 0.76
#: The data cells' widths (in) and the gap between them: a's take the room
#: b's and c's model cells take; d's one cell stands further from the maps
#: (its y label is on two lines).
DATA_WIDTH_IN = {"switch": 0.86, "leaving": 0.76, "arrival": 0.76, "recency": 1.0}
DATA_GAP_IN, RECENCY_DATA_DX_IN = 0.12, 0.12
#: The key at a's left (in): its left edge, how far its top stands above the
#: maps' top, and its width (cm).
KEY_LEFT_IN, KEY_RISE_IN, KEY_CM = 0.44, 0.02, 1.25


def band_tops() -> tuple[dict[str, float], float]:
    """Each band's top below the figure's top (in), by name, with a's second
    line as ``"steps"``, and the figure's height (in)."""
    tops, y = {}, LEGEND_ROOM_IN
    for name in BANDS:
        tops[name] = y
        below = BELOW_TWO_LINES_IN if name == "recency" else BELOW_IN
        y += HEAD_IN + TITLES_IN + MAPS_HEIGHT_IN + below
        if name == "switch":
            tops["steps"] = y
            y += STEP_TITLES_IN + STEP_HEIGHT_IN + STEP_BELOW_IN
    return tops, y


def strip_columns(
    maps: StoredMaps,
) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    """The stored maps the bands draw, by (page, stored title) (each band's
    block, :data:`BANDS`), read by name."""
    return {
        (band.block.page, stored): maps.column(band.block.page, stored)
        for band in BANDS.values()
        for stored, _ in band.block.columns
    }


def generate_figure(
    tables: Mapping[str, pd.DataFrame],
    columns: Mapping[tuple[str, str], tuple[np.ndarray, np.ndarray]],
) -> Figure:
    """Draw the figure from :func:`read_content_inputs`' tables (the shares
    read in merged first cells, ``content_series_panels.merged_share_tables``)
    and the bands' stored maps (:func:`strip_columns`): the four bands of
    :data:`BANDS`, each under its heading and rule, lettered at the rule's
    left, the placement checked and the kinds named above the panels. Every
    axes carries its cell's name as its label (:func:`panel_axes`).

    Raises
    ------
    ValueError
        If a text runs into another or a panel into another
        (``check_placement``), a table lacks a line a panel draws, or a map
        of a band is missing.
    """
    tables = merged_share_tables(tables)
    tops, height = band_tops()
    fig = plt.figure(figsize=(WIDTH, height), layout="none")

    def add(name: str, left: float, top: float, w: float, h: float) -> Axes:
        """An axes named ``name`` at a box in inches from the left and top."""
        box = (left / WIDTH, 1 - (top + h) / height, w / WIDTH, h / height)
        return fig.add_axes(box, label=name)

    panels: dict[str, list[Axes]] = {}
    rules: dict[str, list[Axes]] = {}
    for letter, (name, band) in zip("abcd", BANDS.items(), strict=True):
        top = tops[name]
        rule = add(
            f"{name}|rule", RULE_LEFT_IN, top + HEAD_IN, RIGHT_IN - RULE_LEFT_IN, 0.01
        )
        rule.axis("off")
        rule.plot(
            [0, 1], [0, 0], transform=rule.transAxes, color=RULE_GRAY, lw=RULE_PT,
            clip_on=False,
        )  # fmt: skip
        # the heading beside the letter: outside the rule's drawn extent, so
        # that the letter stands at its height, not above it
        rule.annotate(
            band.heading, (0.0, 0.0), xycoords="axes fraction",
            xytext=(HEADING_DX_PT, LETTER_GAP_PT), textcoords="offset points",
            ha="left", va="bottom", fontsize=LABEL_SIZE, fontweight="bold",
            annotation_clip=False, gid=f"{name}|heading",
        ).set_in_layout(False)  # fmt: skip
        cells_top = top + HEAD_IN + TITLES_IN
        maps_left = SWITCH_MAPS_LEFT_IN if name == "switch" else MAPS_LEFT_IN
        maps, track = draw_map_block(
            fig, columns, band.block, maps_left, cells_top, MAP_CM,
            titles=[title for _, title in band.block.columns], kinds_size=SMALL_SIZE,
        )  # fmt: skip
        maps_right = (
            maps_left
            + len(band.block.columns) * (MAP_IN + MAP_GAP_CM / 2.54)
            - MAP_GAP_CM / 2.54
        )
        width = DATA_WIDTH_IN[name]
        left = maps_right + MAPS_TO_DATA_IN + RECENCY_DATA_DX_IN * (name == "recency")
        data = [
            add(
                cell, left + c * (width + DATA_GAP_IN), cells_top, width, MAPS_HEIGHT_IN
            )
            for c, cell in enumerate(DATA_CELLS[name])
        ]
        heldout = add(
            HELDOUT_CELLS[name], HELDOUT_LEFT_IN,
            cells_top if name != "switch" else tops["steps"] + STEP_TITLES_IN,
            HELDOUT_WIDTH_IN,
            MAPS_HEIGHT_IN if name != "switch" else STEP_HEIGHT_IN,
        )  # fmt: skip
        draw_heldout_entry(heldout, tables, band.heldout)
        panels[letter] = [rule, *maps, *data, heldout]
        rules[letter] = [rule]
        if name == "switch":
            draw_class_counts(data, tables)
            steps = {
                cell: add(
                    cell, STEP_LEFT_IN + c * (STEP_CELL_IN + STEP_GAP_IN),
                    tops["steps"] + STEP_TITLES_IN, STEP_CELL_IN, STEP_HEIGHT_IN,
                )
                for c, cell in enumerate(FIRST_VISIT_CELLS)
            }  # fmt: skip
            draw_first_visit_places(steps, tables)
            key = draw_frame_key(
                fig, track, KEY_LEFT_IN, cells_top - KEY_RISE_IN, KEY_CM,
                lower_right="other well\nof the patch",
            )  # fmt: skip
            panels[letter] += [*steps.values(), *key]
            continue
        model = add(
            MODEL_CELLS[name], MODEL_LEFT_IN, cells_top, MODEL_WIDTH_IN, MAPS_HEIGHT_IN
        )
        panels[letter].append(model)
        if name == "recency":
            draw_recency(data[0], tables, RECENCY_MODEL_AXIS, RECENCY_DATA_TITLE)
            draw_recency_model(model, tables)
        else:
            draw_class_shares(data, tables, name)
            draw_clock_model(model, tables, name)
    fit_full_width(fig)
    place_letters(fig, panels, list(panels), ["".join(panels)], heights=rules)
    check_placement(fig, panels)
    draw_kind_legend(
        fig,
        events_in_fits(tables["units"], JOINT),
        also=[
            (
                plt.Line2D(
                    [], [], ls="", marker="o", ms=2.5, mew=0, color=DIFFERENCE_COLOR
                ),
                DIFFERENCE_NOTE,
            )
        ],
    )
    return fig


def panel_axes(fig: Figure, panel: str) -> Axes:
    """A cell's axes of a figure :func:`generate_figure` made, by its name
    (:data:`DATA_CELLS`, :data:`MODEL_CELLS`, :data:`HELDOUT_CELLS`,
    ``content_series_panels.FIRST_VISIT_CELLS``; a map by
    ``<page>|<stored title>|<kind>``; ``key``, ``color bar``)."""
    (ax,) = [ax for ax in fig.axes if ax.get_label() == panel]
    return ax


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
