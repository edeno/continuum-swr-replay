#!/usr/bin/env python
"""Generate Figure 6: from one event to the next, how SWR and No SWR events at
the wells follow the events before them in the visit.

This figure holds example visits (a), the rate after a past event and the
kind of the next event (the rate series), and what successive events
represent (the content series); it was Figure 5 until the lead split the content figure in two
(2026-12-04), its letters unchanged. Since 2026-12-17 (the lead's approval of
the redrawn figure) it is drawn around the four pairings of kinds: the
earlier event's kind is the column of b, c and d ("After a SWR event",
"After a No SWR event") and e's group, and color names the kind of the
event whose rate, odds or content is drawn (``palettes.COLORS``; c's odds,
of the next event's kind, are near black), the kinds named once in the strip
above the panels with their numbers of events in the rate series' rows
(``plain_rates``, ``series_figure_standards.events_by_kind``). A thin line
or a dot per animal and the mean over the animals; a model's reading on a
log axis, with the simultaneous 95 % band over the animals (a curve) or the
95 % interval over the animals (a coefficient). Nothing is fitted here; the
drawings are ``visualization/event_to_event_panels.py``'s and, a's,
``visualization/example_visits.py``'s. Panel a was added on 2026-12-17 (the
lead), the other panels' letters moving one on.

    a — example visits, one row each, the full width: two visits chosen by a
        stated rule (``example_visits.EXAMPLE_VISIT_RULE``: a visit's run of
        at least 6 successive events, at least 2 of each kind, at most 0.5 s
        from one's end to the next's start, cut to its first 10, every event
        clearly decoded (at least 0.75 of its decoded probability within
        20 cm, along the linearized track, of each time bin's most likely
        position, ``example_visits.event_clarity``, read from every
        candidate's decode); each animal's best run by events, then changes
        of kind, then the earliest session and visit; the two best animals)
        among the content run's cohort rows of both kinds. Each row is a strip over the whole visit
        (time since arrival, a tick at each event's start in its kind's
        color, the run shaded), the run's events side by side, each as wide
        as its duration, showing the decoded position (the posterior summed
        over Local and the two non-local states, as Figure 2a) with the
        animal's position, a bar of its kind above it and the time from the
        previous event's end written between the cells (ms), and under each
        cell the track seen from above, each arm shaded by the event's share
        of content on it (the content series' response), the animal's well
        marked (``example_visits.draw_example_visit``). The visits, the
        rule, the numbers of candidates before and after the clarity
        criterion and the chosen runs' clarity are in the figure's record,
        not in the panel.
    b — the rate after a past event, from the rate series run (the model with
        every term, ``joint``, animal fits; ``docs/rate_series.md``), by the
        time since the past event's end (0 to 0.5 s; the stored curves run to
        4.5 s, flat past 0.5 s), a 2 x 2 grid of the four pairings on one
        ratio axis labeled once (``event_to_event_panels.draw_after_grid``):
        the rows the drawn kind (SWR above No SWR), the columns the past
        kind; each cell is the drawn kind's model's history curve of the
        same kind (the diagonal) or of the other kind, named in the cell
        ("SWR after No SWR", over "same kind" or "other kind").
    c — the kind of the next event: the odds that an event is a SWR event
        (the kind model), against no past event, one near-black curve per
        cell, after a SWR event and after a No SWR event
        (``draw_next_kind_pair``), the reading of the odds noted in the right
        cell. The kind model is fit apart from the two rate models, so each
        cell's curve estimates the ratio of the two curves of b's column;
        they agree within their bands, not exactly.
    d — what successive events represent, the data, from the content series
        run (``docs/content_series.md``): the overlap of an event's content
        with the previous event in its visit of the column's kind (the sum
        over arms of the product of the two events' shares; the previous
        event is the content model's, the visit's most recent earlier event
        of that kind), less chance (the same overlap over pairs of an event
        of the drawn kind and an event of the column's kind of different
        visits of the session at the same well), by the time from the
        previous event's end to this event's start in cells of 0.25 s, 0 to
        2 s (past 2 s each animal has 15 to 45 pairs per cell)
        (``content.checks.successive_overlap``, ``draw_overlap_pair``), both
        drawn kinds in each cell, a thin line per animal and the mean, the
        dashed line at 0 named "chance".
    e — the model (``joint:prev``): the odds ratio for an arm that held all of
        the previous event's content against an arm that held none of it,
        for the four pairings on one odds axis (``draw_previous_pairings``):
        grouped by the previous event's kind, within a group SWR then No SWR
        events, the same kind's term (``prev_self_arm``) or the other kind's
        (``prev_other_arm``), per raw unit
        (``values__over_animals__animal__joint:prev``), a dot per animal and
        the mean with its interval, titled "Arms the previous event
        represented". It is not a standard value cell: it has no ratio
        group.
    f — prediction of held-out data by the terms b to e test (the lead,
        2026-12-04): the rate models' clustering of a kind and the other
        kind's events (``rate.comparison.FIGURE6_HELDOUT_TERMS``,
        held-out visits; ``rate_series_panels.draw_heldout``) and the content
        model's two terms of e, the arms the previous event of the same kind
        and of the other kind represented, each with the other in both models
        (``content.comparison.FIGURE6_HELDOUT_ENTRIES``, held-out events;
        ``draw_heldout_entries``; since 2026-12-17, the lead; the two together
        before, which S5p still draws), labeled "Same kind" and "Other kind"
        and named together under them by e's title, each family in its own
        cell under its name, the two close on one symmetric log axis
        (``series_figure_standards.HELDOUT_AXIS``, every held-out panel's: linear
        within 0.001 nats per event of zero, log beyond), labeled once.
        The supplements draw every term (S4p, S5p).

The rate run is
:data:`pinned_runs.RATE_SERIES_RUN` (``--rate-run-dir``), the content run
:data:`pinned_runs.CONTENT_SERIES_RUN` (``--content-run-dir``; its ``rates`` stage's
tables from ``--rates-dir``, by default the content run's); a's decodes are
the epochs' decode files (``example_visits.read_example_visits``: the
posterior from ``results.nc``, named in the record and not hashed, the
animal's position from the decode frame, the track from the decode
environment; the clarity criterion reads every candidate's epoch's
``results.nc`` and environment, named in the record, and the chosen visits'
frame and environment are hashed). No database is read. The figure refuses
a run that was not read whole, or a summary that is not over every animal
drawn beside it (``series_run_reader.check_complete``,
``check_drawn_summary``), and saves beside itself what it read
(``figure06.provenance.json``, ``figure_utilities.figure_record``). The rate's reward history and its drift over
the session are the supplement S4's.

Usage
-----
    python scripts/figures/generate_figure06.py
    python scripts/figures/generate_figure06.py --rate-run-dir <a rate series run> --content-run-dir <a content series run>
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

import continuum_swr_replay.visualization.figure_utilities as figure_utilities
from continuum_swr_replay.analysis.replay_models.rate.comparison import (
    FIGURE6_HELDOUT_TERMS,
    read_rate_heldout,
)
from continuum_swr_replay.analysis.replay_models.series_run_reader import (
    heldout_paths,
    read_heldout,
    read_summaries,
    series_run,
    summary_paths,
)
from continuum_swr_replay.runs.io import rel
from continuum_swr_replay.visualization.event_to_event_panels import (
    PREVIOUS_EVENT,
    SUCCESSIVE,
    draw_after_grid,
    draw_heldout_pair,
    draw_next_kind_pair,
    draw_overlap_pair,
    draw_previous_pairings,
)
from continuum_swr_replay.visualization.example_visits import (
    EXAMPLE_VISIT_RULE,
    VISIT_ROW_IN,
    ExampleVisit,
    VisitDecode,
    draw_example_visit,
    read_example_visits,
)
from continuum_swr_replay.visualization.figure_utilities import (
    figure_record,
    save_checked,
)
from continuum_swr_replay.visualization.panel_layout import fit_full_width
from continuum_swr_replay.visualization.publication_style import set_publication_style
from continuum_swr_replay.visualization.rate_series_panels import KIND_ORDER
from continuum_swr_replay.visualization.series_figure_standards import (
    JOINED_GAP,
    ROW_WIDTH_IN,
    cell_axes,
    draw_kind_legend,
    events_by_kind,
    grid_figure,
    letter_panels,
    over_animals,
    values_over_animals,
)

_KEYS = {"SWR": "swr", "No SWR": "no_swr"}


def _after(past: str) -> str:
    return f"after_{_KEYS[past]}"


#: Panel b's cells, by (the drawn kind, the past kind): its rows the drawn
#: kind, its columns the past kind (``rate_series_panels.KIND_ORDER``).
B_CELLS = {
    (kind, past): f"rate_{_KEYS[kind]}_{_after(past)}"
    for kind in KIND_ORDER
    for past in KIND_ORDER
}
#: Panels c's and d's cells, one per past kind (b's columns), and f's.
C_CELLS = tuple(f"next_kind_{_after(past)}" for past in KIND_ORDER)
D_CELLS = tuple(f"overlap_{_after(past)}" for past in KIND_ORDER)
F_CELLS = ("heldout_rate", "heldout_content")
_TOP, _BOTTOM = ([B_CELLS[kind, past] for past in KIND_ORDER] for kind in KIND_ORDER)

#: Panel a's cells, one example visit each (``example_visits``), top to
#: bottom.
VISIT_CELLS = tuple(f"visit_{k + 1}" for k in range(EXAMPLE_VISIT_RULE.n_visits))

LAYOUT = (
    *((cell,) for cell in VISIT_CELLS),
    (*_TOP, *C_CELLS),
    (*_BOTTOM, None),
    (*D_CELLS, "previous_event"),
    F_CELLS,
)
"""The figure's rows, each its cells left to right: a's example visits, one
row each, the full width; b's top row (SWR events) and c, c's cells reaching
down over b's second row (No SWR events); d and e; f. The panels are lettered
in reading order."""

JOINED = (VISIT_CELLS, tuple(B_CELLS.values()), C_CELLS, D_CELLS, F_CELLS)
"""The cells that make one lettered panel; neighbors sit close
(``series_figure_standards.JOINED_GAP``), a's and b's in rows."""

RATE_TABLES = ("plain_rates", "history_curves", over_animals("history_curves"))
"""The summary tables of the rate run (``plain_rates`` for each kind's number
of events in the series' rows, the legend's, and the run's animals)."""

CONTENT_TABLES = ("units", "values", values_over_animals(PREVIOUS_EVENT))
"""The summary tables of the content run that e reads."""

CONTENT_RATE_TABLES = (SUCCESSIVE, over_animals(SUCCESSIVE))
"""The content run's ``rates`` stage's tables (``--rates-dir``)."""


def read_inputs(
    rate_run_dir: Path,
    content_run_dir: Path,
    rates_dir: Path | None,
    rate_heldout: Path,
    content_heldout: Path,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """The rate run's tables :data:`RATE_TABLES` and the content run's
    :data:`CONTENT_TABLES` (``series_run_reader.series_run``) with
    :data:`CONTENT_RATE_TABLES` from ``rates_dir``'s ``summaries/`` (None:
    the content run's), and each run's held-out gains of panel f
    (``rate.comparison.FIGURE6_HELDOUT_TERMS`` from the rate run's
    held-out stage ``rate_heldout``, whose run must have the same fits;
    ``content.comparison.FIGURE6_HELDOUT_ENTRIES`` from the content
    run's held-out stage ``content_heldout``), as two mappings: both runs
    hold a table named ``values``."""
    rate = read_summaries(rate_run_dir, RATE_TABLES) | read_rate_heldout(
        rate_run_dir, rate_heldout, FIGURE6_HELDOUT_TERMS
    )
    content = (
        read_summaries(content_run_dir, CONTENT_TABLES)
        | read_summaries(rates_dir or content_run_dir, CONTENT_RATE_TABLES)
        | read_heldout(content_heldout)
    )
    return rate, content


def panel_axes(fig: Figure, panel: str) -> Axes:
    """A cell's axes of a figure :func:`generate_figure` made."""
    return cell_axes(fig, LAYOUT, panel)


#: The gap (in) between a's visits, and under a: b's and c's titles and
#: their letters.
VISIT_GAP_IN, UNDER_A_IN = 0.1, 0.42
#: The share of their heights the rows under a keep, all alike, so that the
#: figure stays within the page's height.
ROW_SCALE = 0.66
#: The rows' axes heights (in): a's visits (``example_visits.VISIT_ROW_IN``),
#: b's two rows (c spans both and the gap between them), d and e, f; the gap
#: after each row (in): between a's visits, under a, between b's rows (their
#: x tick labels shown once, under the second), under b and c (their time
#: labels and d's titles), under d and e (e's two-line tick labels and group
#: names, f's two-line titles).
ROW_HEIGHTS = dict.fromkeys(range(len(VISIT_CELLS)), VISIT_ROW_IN) | {
    len(VISIT_CELLS) + r: ROW_SCALE * height
    for r, height in enumerate((0.78, 0.78, 1.15, 1.0))
}
ROW_GAPS = {
    **dict.fromkeys(range(len(VISIT_CELLS) - 1), VISIT_GAP_IN),
    len(VISIT_CELLS) - 1: UNDER_A_IN,
    **{len(VISIT_CELLS) + r: gap for r, gap in enumerate((0.14, 0.75, 0.85))},
}
#: The room (in) above the rows: a's letter, and the kinds' legend above it
#: (``series_figure_standards.draw_kind_legend``).
TOP_ROOM = 0.42
#: The widths (in) of b's and d's cells and the gap between b and c (and
#: between d and e: e sits under c): room for c's y label.
B_CELL_IN, BC_GAP_IN = 1.55, 0.95
#: Each of c's cells' width (in): the rest of the row.
C_CELL_IN = (ROW_WIDTH_IN - 2 * B_CELL_IN - 2 * JOINED_GAP - BC_GAP_IN) / 2
#: The rows' cells' widths: a's visits the whole row; in inches for b, c, d
#: and e, so that b's, d's and e's cells sit under the cells above them (a
#: row's cells and gaps sum to ``ROW_WIDTH_IN``; an empty cell under c fills
#: its two cells and their gap); f's relative.
_FIRST = len(VISIT_CELLS)
CELL_WIDTHS = {
    **dict.fromkeys(range(_FIRST), (ROW_WIDTH_IN,)),
    _FIRST: (B_CELL_IN, B_CELL_IN, C_CELL_IN, C_CELL_IN),
    _FIRST + 1: (B_CELL_IN, B_CELL_IN, 2 * C_CELL_IN + JOINED_GAP),
    _FIRST + 2: (B_CELL_IN, B_CELL_IN, 2 * C_CELL_IN + JOINED_GAP),
    _FIRST + 3: (2.0, 1.0),
}


def generate_figure(
    rate: Mapping[str, pd.DataFrame],
    content: Mapping[str, pd.DataFrame],
    visits: Sequence[tuple[ExampleVisit, VisitDecode]],
) -> Figure:
    """Draw the figure from :func:`read_inputs`' two mappings and the example
    visits with their decodes (``example_visits.read_example_visits``, one
    per cell of :data:`VISIT_CELLS`), laid out by :data:`LAYOUT`, the kinds
    named above the panels, its letters placed and its placement checked.

    Raises
    ------
    ValueError
        If a text runs into another or a panel into another
        (``check_placement``), or a table lacks a line a panel draws.
    """
    fig, axes = grid_figure(
        LAYOUT,
        row_heights=ROW_HEIGHTS,
        row_gaps=ROW_GAPS,
        column_gaps=dict.fromkeys(range(_FIRST, _FIRST + 3), BC_GAP_IN),
        cell_widths=CELL_WIDTHS,
        joined=JOINED,
        top=TOP_ROOM,
        spans=dict.fromkeys(C_CELLS, 2),
    )
    for k, (name, (visit, decode)) in enumerate(zip(VISIT_CELLS, visits, strict=True)):
        draw_example_visit(
            axes[name], visit, decode, name=f"Visit {k + 1}", key=k == len(visits) - 1
        )
    draw_after_grid({key: axes[name] for key, name in B_CELLS.items()}, rate)
    draw_next_kind_pair([axes[name] for name in C_CELLS], rate)
    draw_overlap_pair([axes[name] for name in D_CELLS], content)
    draw_previous_pairings(axes["previous_event"], content)
    draw_heldout_pair([axes[name] for name in F_CELLS], rate, content)
    fit_full_width(fig)
    letter_panels(fig, axes, LAYOUT, joined=JOINED)
    draw_kind_legend(fig, events_by_kind(rate["plain_rates"]))
    return fig


def main(argv: Sequence[str] | None = None) -> None:
    figure_utilities.set_figure_defaults(context="paper")
    set_publication_style()
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--rate-run-dir",
        type=Path,
        default=None,
        help="The rate series run of panels b, c and f, with its one held-out stage "
        "(default: pinned_runs.RATE_SERIES_RUN).",
    )
    parser.add_argument(
        "--content-run-dir",
        type=Path,
        default=None,
        help="The content series run of panels a, d, e and f "
        "(default: pinned_runs.CONTENT_SERIES_RUN).",
    )
    parser.add_argument(
        "--rates-dir",
        type=Path,
        default=None,
        help="A folder whose summaries/ hold panel d's table "
        "(default: the content run's own).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("paper/figures/figure06")
    )
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rate_run, rate_heldout = series_run("rate", args.rate_run_dir)
    content_run, content_heldout = series_run("content", args.content_run_dir)
    rates_dir = args.rates_dir or content_run
    visits, visit_inputs, visit_details = read_example_visits(content_run)
    fig = generate_figure(
        *read_inputs(rate_run, content_run, rates_dir, rate_heldout, content_heldout),
        visits,
    )
    record = figure_record(
        "figure06",
        __file__,
        [
            *summary_paths(rate_run, RATE_TABLES, require_provenance=True),
            *summary_paths(content_run, CONTENT_TABLES),
            *summary_paths(rates_dir, CONTENT_RATE_TABLES),
            *heldout_paths(rate_heldout, ["scores"], require_provenance=True),
            *heldout_paths(content_heldout, ["gains", "gain_summary"]),
            *visit_inputs,
        ],
        details={
            "rate_series_run": rate_run.name,
            "content_series_run": content_run.name,
            "content_rates": rel(rates_dir),
            "heldout": {
                "run": rate_heldout.parents[1].name,
                "settings": rate_heldout.name,
            },
            "content_heldout": {
                "run": content_heldout.parents[1].name,
                "settings": content_heldout.name,
            },
            "example_visits": visit_details,
        },
    )
    save_checked(fig, "figure06", args.output_dir, record)
    plt.close(fig)


if __name__ == "__main__":
    main()
