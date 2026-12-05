#!/usr/bin/env python
"""Generate Figure 6: from one event to the next, how SWR and No SWR events at
the wells follow the events before them in the visit.

This figure holds the rate after a past event and the kind of the next event
(the rate series), and what successive events represent (the content
series); it was Figure 5 until the lead split the content figure in two
(2026-12-04), its letters unchanged. The two kinds are drawn in their colors
(``palettes.COLORS``), named once in the strip above the panels with their
numbers of events in the rate series' rows (``plain_rates``,
``series_figure_standards.events_by_kind``), as before the split. Color always names the kind of the event whose rate, odds or
content a curve or a dot draws; the kind of a past event is said in words (a's
titles) or by a line style (b). A thin line or a dot per animal and the mean
over the animals; a model's reading on a log axis, with the simultaneous 95 %
band over the animals (a curve) or the 95 % interval over the animals (a
coefficient). Nothing is fitted here.

    a — the rate after a past event, from the rate series run (the model with
        every term, ``joint``, animal fits; ``docs/rate_series.md``), by the
        time since the past event's end (0 to 0.5 s; the stored curves run to
        4.5 s, flat past 0.5 s), two close cells on one ratio axis labeled
        once (``rate_series_panels.draw_after_pair``): after a SWR event, the
        SWR rate (the SWR model's same-kind history curve) and the No SWR
        rate (the No SWR model's other-kind curve); after a No SWR event, the
        No SWR rate (same kind) and the SWR rate (other kind).
    b — the kind of the next event: the odds that an event is a SWR event
        (the kind model) after a SWR event (dark gray, solid) and after a No
        SWR event (gray, dashed), against no past event, each curve named in
        the panel (``rate_series_panels.PAST_KIND_STYLES``). The kind model is fit apart from the two rate models,
        so its curves estimate the ratio of a's two curves of each cell; they
        agree with it within their bands, not exactly.
    c — what successive events represent, the data, from the content series
        run (``docs/content_series.md``): the overlap of an event's content
        with the previous event of its kind in the visit (the sum over arms
        of the product of the two events' shares), less chance (the same
        overlap over pairs of events of different visits of the session at
        the same well: ``content_series_checks.event_dependence``'s
        reference), by the time from the previous event's end to this
        event's start in cells of 0.25 s, 0 to 2 s (past 2 s each animal has
        15 to 45 pairs per cell) (``content_series_checks.successive_overlap``),
        the two kinds overlaid, a thin line per animal and the mean, the
        dashed line at 0 named "chance".
    d — the model (``joint:prev``): the odds ratio for an arm that held all of
        the visit's previous event's content against an arm that held none of
        it, for the previous event of the same kind (left) and of the other
        kind (right) (``prev_self_arm``, ``prev_other_arm``, per raw unit;
        ``values__over_animals__animal__joint:prev``), two close cells on one
        odds axis, drawn as every value cell
        (``series_figure_standards.draw_value_cell``).
    e — prediction of held-out data by the terms a to d test (the lead,
        2026-12-04): the rate models' clustering of a kind and the other
        kind's events (``rate_series_comparison.FIGURE6_HELDOUT_TERMS``,
        held-out visits; ``rate_series_panels.draw_heldout``) and the content
        model's previous event (``content_series_comparison.FIGURE6_HELDOUT_ENTRIES``,
        held-out events; ``draw_heldout_entries``), each family in its own
        cell under its name, the two close on one symmetric log axis
        (``series_figure_standards.HELDOUT_AXIS``, every held-out panel's: linear
        within 0.001 nats per event of zero, log beyond), labeled once.
        The supplements draw every term (S4p, S5p).

Both runs are drafts and none of their values is reported. The rate run is
:data:`paths.RATE_SERIES_RUN` (``--rate-run-dir``), the content run
:data:`paths.CONTENT_SERIES_RUN` (``--content-run-dir``; its ``rates`` stage's
tables from ``--rates-dir``, by default the content run's). The figure refuses
a run that was not read whole, or a summary that is not over every animal
drawn beside it (``series_run_reader.check_complete``,
``check_drawn_summary``), and saves beside itself what it read
(``figure06.provenance.json``). The rate's reward history and its drift over
the session are the supplement S4's.

Usage
-----
    python scripts/figures/generate_figure06.py
    python scripts/figures/generate_figure06.py --rate-run-dir <a rate series run> --content-run-dir <a content series run>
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
from continuum_swr_replay.analysis.replay_models.content import (
    content_series as cs,
)
from continuum_swr_replay.analysis.replay_models.content.content_series_comparison import (
    FIGURE6_HELDOUT_ENTRIES,
)
from continuum_swr_replay.analysis.replay_models.rate.rate_series_comparison import (
    FIGURE6_HELDOUT_TERMS,
    read_rate_heldout,
)
from continuum_swr_replay.analysis.replay_models.series_comparison import (
    only_heldout_dir,
)
from continuum_swr_replay.analysis.replay_models.series_run_reader import (
    figure_record,
    heldout_files_record,
    heldout_record,
    rates_record,
    read_heldout,
    read_summaries,
    summaries_record,
)
from continuum_swr_replay.runs.io import write_json
from continuum_swr_replay.runs.provenance import produced_by
from continuum_swr_replay.visualization.content_series_panels import (
    draw_heldout_entries,
    draw_kinds_over_cells,
    name_time_once,
)
from continuum_swr_replay.visualization.figure_utilities import save_figure
from continuum_swr_replay.visualization.palettes import REFERENCE_COLOR
from continuum_swr_replay.visualization.panel_layout import fit_full_width
from continuum_swr_replay.visualization.publication_style import (
    SMALL_SIZE,
    check_full_width,
    check_journal_limits,
    set_publication_style,
)
from continuum_swr_replay.visualization.rate_series_panels import (
    draw_after_pair,
    draw_heldout,
    draw_next_kind,
)
from continuum_swr_replay.visualization.series_figure_standards import (
    ROW_WIDTH_IN,
    VALUE_CELL_WIDTH_IN,
    cell_axes,
    draw_kind_legend,
    draw_value_cell,
    events_by_kind,
    grid_figure,
    letter_panels,
    linear_axis,
    over_animals,
    set_title,
    share_left_y_axis,
    values_over_animals,
)

figure_utilities.set_figure_defaults(context="paper")
set_publication_style()

PREVIOUS_EVENT = "joint:prev"
"""The alternative full model with the previous event's columns (d)."""

#: Panel a's cells: after a SWR event, after a No SWR event.
_A_CELLS = ("after_swr", "after_no_swr")
#: Panel d's cells: the previous event of the same kind, of the other kind.
_D_CELLS = ("previous_same", "previous_other")

#: Panel e's cells: the rate models' held-out gains, the content model's.
_E_CELLS = ("heldout_rate", "heldout_content")

LAYOUT = ((*_A_CELLS, "next_kind"), ("successive", *_D_CELLS), _E_CELLS)
"""The figure's rows, each its cells left to right: a's two cells and b;
c and d's two cells. The panels are lettered in reading order."""

JOINED = (_A_CELLS, _D_CELLS, _E_CELLS)
"""The cells that make one lettered panel; each pair sits close on one y axis
(``series_figure_standards.JOINED_GAP``)."""

#: Panel c's table (the content run's ``rates`` stage).
SUCCESSIVE = "successive_overlap"

RATE_TABLES = ("plain_rates", "history_curves", over_animals("history_curves"))

"""The summary tables of the rate run (``plain_rates`` for each kind's number
of events in the series' rows, the legend's, and the run's animals)."""

CONTENT_TABLES = ("units", "values", values_over_animals(PREVIOUS_EVENT))
"""The summary tables of the content run that d reads."""

CONTENT_RATE_TABLES = (SUCCESSIVE, over_animals(SUCCESSIVE))
"""The content run's ``rates`` stage's tables (``--rates-dir``)."""


def read_inputs(
    rate_run_dir: Path | None = None,
    content_run_dir: Path | None = None,
    rates_dir: Path | None = None,
    rate_heldout: Path | None = None,
    content_heldout: Path | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """The rate run's tables :data:`RATE_TABLES` (by default
    ``paths.RATE_SERIES_RUN``'s) and the content run's :data:`CONTENT_TABLES`
    (by default ``paths.CONTENT_SERIES_RUN``'s) with
    :data:`CONTENT_RATE_TABLES` from ``rates_dir``'s ``summaries/`` (by
    default the content run's), and each run's held-out gains of panel e
    (``rate_series_comparison.FIGURE6_HELDOUT_TERMS`` from the rate run's
    held-out stage ``rate_heldout``, by default the pinned one, whose run
    must have the same fits; ``content_series_comparison.FIGURE6_HELDOUT_ENTRIES``
    from the content run's held-out stage ``content_heldout``, by default the
    pinned one), as two mappings: both runs hold a table named
    ``values``."""
    if rate_run_dir is None:
        rate_run_dir = paths.rate_series_run_dir()
    if content_run_dir is None:
        content_run_dir = paths.content_series_run_dir()
    rate = read_summaries(rate_run_dir, RATE_TABLES) | read_rate_heldout(
        rate_run_dir,
        rate_heldout or paths.series_heldout_dir("rate"),
        FIGURE6_HELDOUT_TERMS,
    )
    content = (
        read_summaries(content_run_dir, CONTENT_TABLES)
        | read_summaries(rates_dir or content_run_dir, CONTENT_RATE_TABLES)
        | read_heldout(content_heldout or paths.series_heldout_dir("content"))
    )
    return rate, content


def draw_previous_event(
    axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]
) -> None:
    """Panel d: the model's odds ratio for an arm that held all of the
    visit's previous event's content, against an arm that held none of it,
    for the previous event of the same kind (left) and of the other kind
    (right) (``joint:prev``); one y axis, labeled once."""
    for name, estimand, title in (
        ("previous_same", cs.PREV_SELF, "Arm of the previous\nevent, same kind"),
        ("previous_other", cs.PREV_OTHER, "Arm of the previous\nevent, other kind"),
    ):
        draw_value_cell(
            axes[name], tables, estimand, PREVIOUS_EVENT, PREVIOUS_ODDS, "content",
            title,
        )  # fmt: skip
    share_left_y_axis(axes["previous_other"])  # one y axis, labeled once


#: Panel d's odds axis: its limits and ticks.
PREVIOUS_ODDS = (0.4, 2.5, [0.5, 1, 2])
#: Panel c's y label: the overlap above chance, the reference line at 0
#: named "chance" (the lead, 2026-12-04).
SUCCESSIVE_LABEL = "Overlap with the previous\nevent, above chance"

#: Panel c's x axis: its end (s) and tick step. Past 2 s each animal has 15 to
#: 45 pairs in a cell.
SUCCESSIVE_AXIS = (2.0, 0.5)


def draw_successive(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel c: the overlap of an event's content with the previous event of
    its kind in the visit, less chance (the overlap of pairs of events of
    different visits of the session at the same well), by the time from the
    previous event's end to this event's start
    (``content_series_checks.successive_overlap``), the two kinds overlaid, a
    thin line per animal and the mean, the dashed line at 0, named
    "chance" right of the axes' end, where no line runs."""
    animals, summary = tables[SUCCESSIVE], tables[over_animals(SUCCESSIVE)]
    draw_kinds_over_cells(ax, animals, summary, "difference", "difference", SUCCESSIVE)
    ax.axhline(0, color=REFERENCE_COLOR, ls="--", lw=0.6)
    ax.annotate(
        "chance", (1.0, 0.0), xycoords=ax.get_yaxis_transform(), xytext=(2, 0),
        textcoords="offset points", ha="left", va="center", color=REFERENCE_COLOR,
        fontsize=SMALL_SIZE, annotation_clip=False,
    )  # fmt: skip
    linear_axis(ax, *SUCCESSIVE_AXIS, "Time from the previous\nevent's end (s)")
    ax.set_ylabel(SUCCESSIVE_LABEL)
    set_title(ax, "Successive events\nof a kind")


def panel_axes(fig: Figure, panel: str) -> Axes:
    """A cell's axes of a figure :func:`generate_figure` made."""
    return cell_axes(fig, LAYOUT, panel)


#: Each row's axes height and the gap between the rows (in).
AXES_HEIGHT, ROW_GAP = 1.1, 0.85
#: The room (in) above the rows: the titles and letters, and the kinds'
#: legend above them (``series_figure_standards.draw_kind_legend``).
TOP_ROOM = 0.62
#: The rows' cells' relative widths: a's two cells and b; c and d's two
#: cells (in inches: the row is 5.8175 in wide, so that d's value cells are
#: ``series_figure_standards.VALUE_CELL_WIDTH_IN`` wide); e's two cells.
#: The gap between a row's panels (a share of a cell's width; inches in the
#: second row): room for b's and d's y labels.
PANEL_GAP = 0.85
C_D_GAP, D_INNER_GAP = 0.9, 0.15
ROW_WIDTHS = {
    0: (1.0, 1.0, 1.2),
    1: (
        ROW_WIDTH_IN - 2 * VALUE_CELL_WIDTH_IN - C_D_GAP - D_INNER_GAP,
        VALUE_CELL_WIDTH_IN,
        VALUE_CELL_WIDTH_IN,
    ),
    2: (2.0, 1.0),
}


#: Panel e's two cells' titles: each family's held-out title
#: (``series_figure_standards.HELDOUT_TITLES``) under the family's name, since one
#: panel holds both families and the standard titles alone do not say which.
FAMILY_TITLES = {
    "rate": "Rate of events:\nprediction of held-out visits",
    "content": "Content:\nprediction of held-out events",
}


def draw_heldout_pair(
    cells: Sequence[Axes],
    rate: Mapping[str, pd.DataFrame],
    content: Mapping[str, pd.DataFrame],
) -> None:
    """Panel e: the rate models' held-out gains of
    ``FIGURE6_HELDOUT_TERMS`` (``rate_series_panels.draw_heldout``) and the
    content model's of ``FIGURE6_HELDOUT_ENTRIES``
    (``content_series_panels.draw_heldout_entries``), two close cells on the
    held-out axis every figure shares, labeled once, each cell under its
    family's name and held-out title (:data:`FAMILY_TITLES`)."""
    rate_cell, content_cell = cells
    draw_heldout(rate_cell, rate, FIGURE6_HELDOUT_TERMS)
    draw_heldout_entries(content_cell, content, FIGURE6_HELDOUT_ENTRIES, ())
    share_left_y_axis(content_cell)
    for cell, family in zip(cells, FAMILY_TITLES, strict=True):
        set_title(cell, FAMILY_TITLES[family])


def generate_figure(
    rate: Mapping[str, pd.DataFrame], content: Mapping[str, pd.DataFrame]
) -> Figure:
    """Draw the figure from :func:`read_inputs`' two mappings, laid out by
    :data:`LAYOUT`, the kinds named above the panels, its letters placed and
    its placement checked.

    Raises
    ------
    ValueError
        If a text runs into another or a panel into another
        (``check_placement``), or a table lacks a line a panel draws.
    """
    fig, axes = grid_figure(
        LAYOUT,
        axes_height=AXES_HEIGHT,
        row_gap=ROW_GAP,
        column_gaps={0: PANEL_GAP},
        cell_widths=ROW_WIDTHS,
        joined=JOINED,
        pair_gaps={("successive", _D_CELLS[0]): C_D_GAP, _D_CELLS: D_INNER_GAP},
        top=TOP_ROOM,
    )
    draw_after_pair([axes[name] for name in _A_CELLS], rate)
    name_time_once(*(axes[name] for name in _A_CELLS))
    draw_next_kind(axes["next_kind"], rate)
    draw_successive(axes["successive"], content)
    draw_previous_event(axes, content)
    draw_heldout_pair([axes[name] for name in _E_CELLS], rate, content)
    fit_full_width(fig)
    letter_panels(fig, axes, LAYOUT, joined=JOINED)
    draw_kind_legend(fig, events_by_kind(rate["plain_rates"]))
    return fig


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--rate-run-dir",
        type=Path,
        default=None,
        help="The rate series run of panels a, b and e, with its one held-out stage (default: paths.RATE_SERIES_RUN).",
    )
    parser.add_argument(
        "--content-run-dir",
        type=Path,
        default=None,
        help="The content series run of panels c, d and e "
        "(default: paths.CONTENT_SERIES_RUN).",
    )
    parser.add_argument(
        "--rates-dir",
        type=Path,
        default=None,
        help="A folder whose summaries/ hold panel c's table "
        "(default: the content run's own).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("paper/figures/figure06")
    )
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rate_run = args.rate_run_dir or paths.rate_series_run_dir()
    content_run = args.content_run_dir or paths.content_series_run_dir()
    rates_dir = args.rates_dir or content_run
    rate_heldout = (
        only_heldout_dir(rate_run)
        if args.rate_run_dir
        else paths.series_heldout_dir("rate")
    )
    content_heldout = (
        only_heldout_dir(content_run)
        if args.content_run_dir
        else paths.series_heldout_dir("content")
    )
    fig = generate_figure(
        *read_inputs(rate_run, content_run, rates_dir, rate_heldout, content_heldout)
    )
    check_journal_limits(fig)
    check_full_width(fig)
    logging.info(f"Saving to {args.output_dir}...")
    save_figure(fig, "figure06", base_dir=args.output_dir)
    record = figure_record(rate_run, RATE_TABLES, produced_by(__file__))
    record["content_series_run"] = content_run.name
    record["content_tables"] = summaries_record(content_run, CONTENT_TABLES)
    record["content_rates"] = rates_record(
        args.rates_dir, content_run, CONTENT_RATE_TABLES
    )
    record["heldout"] = heldout_record(rate_heldout)
    record["content_heldout"] = heldout_files_record(content_heldout)
    write_json(
        args.output_dir / "figure06.provenance.json",
        record,
        indent=2,
        final_newline=True,
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
