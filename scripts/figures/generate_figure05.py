#!/usr/bin/env python
"""Generate Figure 5: from one event to the next, how SWR and No SWR events at
the wells follow the events before them in the visit.

The lead regrouped Figures 3 to 5 by subject (2026-12-04): this figure holds
the rate after a past event and the kind of the next event (Figure 4e to g
before), and what successive events represent (Figure 5e and f before). The
two kinds are drawn in their colors (``palettes.COLORS``), named once above
the panels with each kind's number of events in the rate series' rows
(``plain_rates``); the content panels' events are those of the content fits.
A thin line or a dot per animal and the mean over the animals; a model's
reading on a log axis, with the simultaneous 95 % band over the animals (a
curve) or the 95 % interval over the animals (a coefficient). Nothing is
fitted here.

    a — the rate after a past event, from the rate series run (the model with
        every term, ``joint``, animal fits; ``docs/rate_series.md``), by the
        time since the past event's end (0 to 0.5 s; the stored curves run to
        4.5 s, flat past 0.5 s), two close cells on one ratio axis labeled
        once (``rate_series_panels.draw_after_pair``): after a SWR event, the
        SWR rate (the SWR model's same-kind history curve) and the No SWR
        rate (the No SWR model's other-kind curve); after a No SWR event, the
        No SWR rate (same kind) and the SWR rate (other kind).
    b — the kind of the next event: the odds that an event is a SWR event
        (the kind model) after a SWR event and after a No SWR event, against
        no past event. The kind model is fit apart from the two rate models,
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
        dashed line at 0.
    d — the model (``joint:prev``): the odds ratio for an arm that held all of
        the visit's previous event's content against an arm that held none of
        it, for the previous event of the same kind (left) and of the other
        kind (right) (``prev_self_arm``, ``prev_other_arm``, per raw unit;
        ``values__over_animals__animal__joint:prev``), two close cells on one
        odds axis.

Both runs are drafts and none of their values is reported. The rate run is
:data:`paths.RATE_SERIES_RUN` (``--rate-run-dir``), the content run
:data:`paths.CONTENT_SERIES_RUN` (``--content-run-dir``; its ``rates`` stage's
tables from ``--rates-dir``, by default the content run's). The figure refuses
a run that was not read whole, or a summary that is not over every animal
drawn beside it (``rate_series_panels.check_complete``,
``check_drawn_summary``), and saves beside itself what it read
(``figure05.provenance.json``). The rate's reward history, its drift over the
session and the held-out gains are the supplement S4's; the content's held-out
gains are S5's.

Usage
-----
    python scripts/figures/generate_figure05.py
    python scripts/figures/generate_figure05.py --rate-run-dir <a rate series run> --content-run-dir <a content series run>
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
from continuum_swr_replay.runs.io import write_json
from continuum_swr_replay.runs.provenance import produced_by
from continuum_swr_replay.visualization.content_series_panels import (
    draw_kinds_over_cells,
    name_time_once,
    over_animals,
)
from continuum_swr_replay.visualization.figure_utilities import save_figure
from continuum_swr_replay.visualization.palettes import REFERENCE_COLOR
from continuum_swr_replay.visualization.publication_style import (
    check_journal_limits,
    set_publication_style,
)
from continuum_swr_replay.visualization.rate_series_panels import (
    cell_axes,
    draw_after_pair,
    draw_kind_legend,
    draw_next_kind,
    draw_values,
    events_by_kind,
    figure_record,
    grid_figure,
    letter_panels,
    linear_axis,
    ratio_axis,
    read_summaries,
    set_title,
    summaries_record,
    two_line_groups,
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

LAYOUT = ((*_A_CELLS, "next_kind"), ("successive", *_D_CELLS))
"""The figure's rows, each its cells left to right: a's two cells and b;
c and d's two cells. The panels are lettered in reading order."""

JOINED = (_A_CELLS, _D_CELLS)
"""The cells that make one lettered panel; each pair sits close on one y axis
(``rate_series_panels.JOINED_GAP``)."""

#: Panel c's table (the content run's ``rates`` stage).
SUCCESSIVE = "successive_overlap"

RATE_TABLES = ("plain_rates", "history_curves", over_animals("history_curves"))
"""The summary tables of the rate run (``plain_rates`` for each kind's number
of events in the legend)."""

CONTENT_TABLES = ("units", "values", values_over_animals(PREVIOUS_EVENT))
"""The summary tables of the content run that d reads."""

CONTENT_RATE_TABLES = (SUCCESSIVE, over_animals(SUCCESSIVE))
"""The content run's ``rates`` stage's tables (``--rates-dir``)."""


def read_inputs(
    rate_run_dir: Path | None = None,
    content_run_dir: Path | None = None,
    rates_dir: Path | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """The rate run's tables :data:`RATE_TABLES` (by default
    ``paths.RATE_SERIES_RUN``'s) and the content run's :data:`CONTENT_TABLES`
    (by default ``paths.CONTENT_SERIES_RUN``'s) with
    :data:`CONTENT_RATE_TABLES` from ``rates_dir``'s ``summaries/`` (by
    default the content run's), as two mappings: both runs hold a table named
    ``values``."""
    if rate_run_dir is None:
        rate_run_dir = paths.rate_series_root() / paths.RATE_SERIES_RUN
    if content_run_dir is None:
        content_run_dir = paths.content_series_root() / paths.CONTENT_SERIES_RUN
    rate = read_summaries(rate_run_dir, RATE_TABLES)
    content = read_summaries(content_run_dir, CONTENT_TABLES) | read_summaries(
        rates_dir or content_run_dir, CONTENT_RATE_TABLES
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
        ("previous_same", cs.PREV_SELF, "Previous event,\nsame kind"),
        ("previous_other", cs.PREV_OTHER, "Previous event,\nother kind"),
    ):
        ax = axes[name]
        draw_values(ax, tables, estimand, "per_raw_unit", PREVIOUS_EVENT)
        two_line_groups(ax)
        ratio_axis(
            ax, 0.4, 2.5, [0.5, 1, 2],
            "Odds ratio,\narm of the\nprevious event",
        )  # fmt: skip
        set_title(ax, title)
    axes["previous_other"].set_ylabel("")
    axes["previous_other"].tick_params(labelleft=False)  # one y axis, labeled once


#: Panel c's x axis: its end (s) and tick step. Past 2 s each animal has 15 to
#: 45 pairs in a cell.
SUCCESSIVE_AXIS = (2.0, 0.5)


def draw_successive(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel c: the overlap of an event's content with the previous event of
    its kind in the visit, less chance (the overlap of pairs of events of
    different visits of the session at the same well), by the time from the
    previous event's end to this event's start
    (``content_series_checks.successive_overlap``), the two kinds overlaid, a
    thin line per animal and the mean, the dashed line at 0."""
    animals, summary = tables[SUCCESSIVE], tables[over_animals(SUCCESSIVE)]
    draw_kinds_over_cells(ax, animals, summary, "difference", "difference", SUCCESSIVE)
    ax.axhline(0, color=REFERENCE_COLOR, ls="--", lw=0.6)
    linear_axis(ax, *SUCCESSIVE_AXIS, "Time from the previous\nevent's end (s)")
    ax.set_ylabel("Overlap with the\nprevious event,\nless chance")
    set_title(ax, "Successive events\nof a kind")


def panel_axes(fig: Figure, panel: str) -> Axes:
    """A cell's axes of a figure :func:`generate_figure` made."""
    return cell_axes(fig, LAYOUT, panel)


#: Each row's axes height and the gap between the rows (in): a short figure,
#: about 4 in.
AXES_HEIGHT, ROW_GAP = 1.1, 0.85
#: The room (in) above the rows: the kinds' legend, titles and letters, the
#: legend as near the panels as in Figure 4.
TOP_ROOM = 0.51
#: The rows' cells' relative widths: a's two cells and b; c and d's two
#: cells.
ROW_WIDTHS = {0: (1.0, 1.0, 1.2), 1: (1.3, 1.0, 1.0)}
#: The gap between a row's panels (a share of a cell's width): room for b's
#: and d's y labels.
PANEL_GAP = 0.85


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
        column_gaps={0: PANEL_GAP, 1: PANEL_GAP},
        cell_widths=ROW_WIDTHS,
        joined=JOINED,
        top=TOP_ROOM,
    )
    draw_after_pair([axes[name] for name in _A_CELLS], rate)
    name_time_once(*(axes[name] for name in _A_CELLS))
    draw_next_kind(axes["next_kind"], rate)
    draw_successive(axes["successive"], content)
    draw_previous_event(axes, content)
    draw_kind_legend(fig, events_by_kind(rate["plain_rates"]))
    letter_panels(fig, axes, LAYOUT, joined=JOINED)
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
        help="The rate series run of panels a and b (default: paths.RATE_SERIES_RUN).",
    )
    parser.add_argument(
        "--content-run-dir",
        type=Path,
        default=None,
        help="The content series run of panels c and d "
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
        "--output-dir", type=Path, default=Path("paper/figures/figure05")
    )
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rate_run = args.rate_run_dir or paths.rate_series_root() / paths.RATE_SERIES_RUN
    content_run = args.content_run_dir or (
        paths.content_series_root() / paths.CONTENT_SERIES_RUN
    )
    rates_dir = args.rates_dir or content_run
    fig = generate_figure(*read_inputs(rate_run, content_run, rates_dir))
    check_journal_limits(fig)
    logging.info(f"Saving to {args.output_dir}...")
    save_figure(fig, "figure05", base_dir=args.output_dir)
    record = figure_record(rate_run, RATE_TABLES, produced_by(__file__))
    content = figure_record(content_run, CONTENT_TABLES, produced_by(__file__))
    record["content_series_run"] = content["rate_series_run"]
    record["content_tables"] = content["tables"]
    record["content_rates"] = {
        "folder": str(rates_dir) if args.rates_dir else content_run.name,
        "tables": summaries_record(rates_dir, CONTENT_RATE_TABLES),
    }
    write_json(
        args.output_dir / "figure05.provenance.json",
        record,
        indent=2,
        final_newline=True,
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
