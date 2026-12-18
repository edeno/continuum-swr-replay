#!/usr/bin/env python
"""Generate Figure 6: from one event to the next, how SWR and No SWR events at
the wells follow the events before them in the visit.

This figure holds an example visit (a), the rate after a past event and the
kind of the next event (the rate series), and what successive events
represent (the content series); it was Figure 5 until the lead split the content figure in two
(2026-12-04), its letters unchanged. Since 2026-12-17 (the lead's approval of
the redrawn figure) it is drawn around the four pairings of kinds: the
earlier event's kind is the column of b, c and e ("After SWR", "After No
SWR") and f's group, and color names the kind of the
event whose rate, odds or content is drawn (``palettes.COLORS``; c's odds,
of the next event's kind, are near black), the kinds named once in the strip
above the panels with their numbers of events in the rate series' rows
(``plain_rates``, ``series_figure_standards.events_by_kind``). A thin line
or a dot per animal and the mean over the animals; a model's reading on a
log axis, with the simultaneous 95 % band over the animals (a curve) or the
95 % interval over the animals (a coefficient). Nothing is fitted here; the
drawings are ``visualization/event_to_event_panels.py``'s and, a's,
``visualization/example_visits.py``'s. Panel a was added on 2026-12-17 (the
lead), the other panels' letters moving one on; the same day (the lead: "lets
do two row arrangement") the panels under a became a row per question, the
rate's (when: b, c and d, its held-out gains) above the content's (what: e,
f and g, its held-out gains), each held-out family in its own panel.

    a — an example visit, the full width, in one band: the visit chosen by a
        stated rule (``example_visits.EXAMPLE_VISIT_RULE``: a visit of 6 to 12 events, at least 2 of each kind (a), with at least 3
        gaps of at most 0.15 s from an event's end to the next's start (b),
        its No SWR events repeating the most recent earlier No SWR event's
        content (at least 2, and at least half, of those after one overlap it
        by at least 0.5; c) and its SWR events not (at least 2 after an
        earlier SWR event, at least 0.8 of them overlapping it by less than
        0.1; d), the overlap of two events the sum over arms of the product
        of their shares of content, all read from the cohort rows; then,
        read from the decode of each visit that passes a to d, every event
        clearly decoded (at least 0.70 of its decoded probability within 20
        cm, along the linearized track, of each time bin's most likely
        position, ``example_visits.event_clarity``; e) and away from the
        animal (at most 0.15 of its decoded probability, averaged over its
        time bins, within 30 cm of the animal's place on the track seen
        from above, ``example_visits.event_near_animal``; f); visits ranked
        by their events, then the earliest session and visit; the best) among the
        content run's cohort rows of both kinds. A strip over the whole
        visit (time since arrival, every event a block from its start to its
        end in its kind's color) and under it one small track per event of
        the visit, in order: the track seen from above, the event's decoded
        position on it (the posterior summed over Local and the two
        non-local states, as Figure 2a, averaged over the event's time
        bins, each place bin a dot at its place on the track, wider than
        the bin), the animal's position as a magenta dot, a bar of the
        event's kind above and a leader from the event's block
        (``example_visits.draw_example_visit``). The visit, the rule, the
        number of visits after each criterion, and the visit's counts of
        short gaps, repeats and avoided content and its events' clarity and
        share near the animal are in the figure's record, not in the panel.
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
    d — prediction of held-out visits by the terms b tests (the lead,
        2026-12-04): the rate models' clustering of a kind and the other
        kind's events (``rate.comparison.FIGURE6_HELDOUT_TERMS``, their
        names in S4p; labeled "Same kind" and "Other kind" here,
        ``event_to_event_panels.HELDOUT_TICKS``;
        ``draw_rate_heldout``), on the symmetric log axis every held-out
        panel shares (``series_figure_standards.HELDOUT_AXIS``: linear
        within 0.001 nats per event of zero, log beyond), spanning b's two
        rows.
    e — what successive events represent, the data, from the content series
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
    f — the model (``joint:prev``): the odds ratio for an arm that held all of
        the previous event's content against an arm that held none of it,
        for the four pairings on one odds axis (``draw_previous_pairings``):
        grouped by the previous event's kind, within a group SWR then No SWR
        events, the same kind's term (``prev_self_arm``) or the other kind's
        (``prev_other_arm``), per raw unit
        (``values__over_animals__animal__joint:prev``), a dot per animal and
        the mean with its interval, titled "Arms the previous event
        represented". It is not a standard value cell: it has no ratio
        group.
    g — prediction of held-out events by f's two terms: the content model's
        arms the previous event of the same kind and of the other kind
        represented, each with the other in both models
        (``content.comparison.PREVIOUS_EVENT_TERM_ENTRIES``;
        ``draw_content_heldout``; since 2026-12-17, the lead; the two
        together before, which S5p still draws), labeled "Same kind" and
        "Other kind", on d's held-out axis, under f's row.
        The supplements draw every term (S4p, S5p).

The rate run is
:data:`pinned_runs.RATE_SERIES_RUN` (``--rate-run-dir``), the content run
:data:`pinned_runs.CONTENT_SERIES_RUN` (``--content-run-dir``; its ``rates`` stage's
tables from ``--rates-dir``, by default the content run's); a's decode is
the epoch's decode files (``example_visits.read_example_visit``: the
posterior from ``results.nc``, named in the record and not hashed, the
animal's position from the decode frame, the track from the decode
environment, over the visit's events; criteria e and f read the
``results.nc``, environment and decode frame of the epoch of every visit
that passes a to d, named in the record, and the chosen visit's frame and
environment are hashed). No database is read. The figure refuses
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
from continuum_swr_replay.visualization.content_series_panels import KIND_KEYS
from continuum_swr_replay.visualization.event_to_event_panels import (
    PREVIOUS_EVENT,
    SUCCESSIVE,
    draw_after_grid,
    draw_content_heldout,
    draw_next_kind_pair,
    draw_overlap_pair,
    draw_previous_pairings,
    draw_rate_heldout,
)
from continuum_swr_replay.visualization.example_visits import (
    VISIT_ROW_IN,
    VisitDecode,
    draw_example_visit,
    read_example_visit,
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


def _after(past: str) -> str:
    return f"after_{KIND_KEYS[past]}"


#: Panel b's cells, by (the drawn kind, the past kind): its rows the drawn
#: kind, its columns the past kind (``rate_series_panels.KIND_ORDER``).
B_CELLS = {
    (kind, past): f"rate_{KIND_KEYS[kind]}_{_after(past)}"
    for kind in KIND_ORDER
    for past in KIND_ORDER
}
#: Panels c's and e's cells, one per past kind (b's columns).
C_CELLS = tuple(f"next_kind_{_after(past)}" for past in KIND_ORDER)
E_CELLS = tuple(f"overlap_{_after(past)}" for past in KIND_ORDER)
#: Panels d's and g's cells: the rate's and the content's held-out gains.
RATE_HELDOUT, CONTENT_HELDOUT = "heldout_rate", "heldout_content"
_TOP, _BOTTOM = ([B_CELLS[kind, past] for past in KIND_ORDER] for kind in KIND_ORDER)

#: Panel a's cell, the example visit (``example_visits``).
VISIT_CELL = "visit"

LAYOUT = (
    (VISIT_CELL,),
    (*_TOP, *C_CELLS, RATE_HELDOUT),
    (*_BOTTOM, None),
    (*E_CELLS, "previous_event", CONTENT_HELDOUT),
)
"""The figure's rows, each its cells left to right: a's example visit, the
full width; the rate's row (when), b's top row (SWR events), c and d, c's
and d's cells reaching down over b's second row (No SWR events); the
content's row (what), e, f and g, each under the panel of the rate's row in
its column. The panels are lettered in reading order."""

JOINED = (tuple(B_CELLS.values()), C_CELLS, E_CELLS)
"""The cells that make one lettered panel; neighbors sit close
(``series_figure_standards.JOINED_GAP``), b's in rows."""

RATE_TABLES = ("plain_rates", "history_curves", over_animals("history_curves"))
"""The summary tables of the rate run (``plain_rates`` for each kind's number
of events in the series' rows, the legend's, and the run's animals)."""

CONTENT_TABLES = ("units", "values", values_over_animals(PREVIOUS_EVENT))
"""The summary tables of the content run that f reads."""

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
    the content run's), and each run's held-out gains of panels d and g
    (``rate.comparison.FIGURE6_HELDOUT_TERMS`` from the rate run's
    held-out stage ``rate_heldout``, whose run must have the same fits;
    ``content.comparison.PREVIOUS_EVENT_TERM_ENTRIES`` from the content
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


#: The gap (in) under a: b's, c's and d's titles and their letters.
UNDER_A_IN = 0.42
#: The share of their heights the rows under a keep, all alike, so that the
#: figure stays within the page's height.
ROW_SCALE = 0.66
#: The rows' axes heights (in): a's visit (``example_visits.VISIT_ROW_IN``),
#: b's two rows (c and d span both and the gap between them), e, f and g; the
#: gap after each row (in): under a, between b's rows (their x tick labels
#: shown once, under the second), under the rate's row (b's and c's time
#: labels, d's two-line tick labels, and e's, f's and g's titles).
ROW_HEIGHTS = {0: VISIT_ROW_IN} | {
    1 + r: ROW_SCALE * height for r, height in enumerate((0.78, 0.78, 1.15))
}
ROW_GAPS = {0: UNDER_A_IN, 1: 0.14, 2: 0.75}
#: The room (in) above the rows: a's letter, and the kinds' legend above it
#: (``series_figure_standards.draw_kind_legend``).
TOP_ROOM = 0.42
#: The widths (in) of b's and e's cells and of each of c's cells (f spans
#: both and the gap between them); the gap (in) between the first two panels
#: of a row (c's and f's y labels, and e's "chance" right of its cells) and
#: between the last two (d's and g's y labels).
B_CELL_IN, C_CELL_IN = 1.05, 0.70
BC_GAP_IN, CD_GAP_IN = 0.87, 0.78
#: The width (in) of d's and g's cells: the rest of the row.
HELDOUT_CELL_IN = (
    ROW_WIDTH_IN
    - 2 * B_CELL_IN
    - 2 * C_CELL_IN
    - 2 * JOINED_GAP
    - BC_GAP_IN
    - CD_GAP_IN
)
#: The rows' cells' widths (in): a's visit the whole row; under it, b's, c's
#: and d's, then e's, f's and g's, each under the cells above it (a row's
#: cells and gaps sum to ``ROW_WIDTH_IN``; an empty cell under c and d fills
#: their place in b's second row).
_F_IN = 2 * C_CELL_IN + JOINED_GAP
CELL_WIDTHS = {
    0: (ROW_WIDTH_IN,),
    1: (B_CELL_IN, B_CELL_IN, C_CELL_IN, C_CELL_IN, HELDOUT_CELL_IN),
    2: (B_CELL_IN, B_CELL_IN, _F_IN + CD_GAP_IN + HELDOUT_CELL_IN),
    3: (B_CELL_IN, B_CELL_IN, _F_IN, HELDOUT_CELL_IN),
}
#: The gaps between the last two panels of the rate's and the content's rows.
PAIR_GAPS = {
    (C_CELLS[-1], RATE_HELDOUT): CD_GAP_IN,
    ("previous_event", CONTENT_HELDOUT): CD_GAP_IN,
}


def generate_figure(
    rate: Mapping[str, pd.DataFrame],
    content: Mapping[str, pd.DataFrame],
    visit: pd.DataFrame,
    decode: VisitDecode,
) -> Figure:
    """Draw the figure from :func:`read_inputs`' two mappings and the example
    visit's events with its decode (``example_visits.read_example_visit``),
    laid out by :data:`LAYOUT`, the kinds named above the panels, its
    letters placed and its placement checked.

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
        column_gaps=dict.fromkeys(range(1, 4), BC_GAP_IN),
        pair_gaps=PAIR_GAPS,
        cell_widths=CELL_WIDTHS,
        joined=JOINED,
        top=TOP_ROOM,
        spans=dict.fromkeys((*C_CELLS, RATE_HELDOUT), 2),
    )
    draw_example_visit(axes[VISIT_CELL], visit, decode)
    draw_after_grid({key: axes[name] for key, name in B_CELLS.items()}, rate)
    draw_next_kind_pair([axes[name] for name in C_CELLS], rate)
    draw_rate_heldout(axes[RATE_HELDOUT], rate)
    draw_overlap_pair([axes[name] for name in E_CELLS], content)
    draw_previous_pairings(axes["previous_event"], content)
    draw_content_heldout(axes[CONTENT_HELDOUT], content)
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
        help="The rate series run of panels b, c and d, with its one held-out stage "
        "(default: pinned_runs.RATE_SERIES_RUN).",
    )
    parser.add_argument(
        "--content-run-dir",
        type=Path,
        default=None,
        help="The content series run of panels a, e, f and g "
        "(default: pinned_runs.CONTENT_SERIES_RUN).",
    )
    parser.add_argument(
        "--rates-dir",
        type=Path,
        default=None,
        help="A folder whose summaries/ hold panel e's table "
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
    visit, decode, visit_inputs, visit_details = read_example_visit(content_run)
    fig = generate_figure(
        *read_inputs(rate_run, content_run, rates_dir, rate_heldout, content_heldout),
        visit,
        decode,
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
            "example_visit": visit_details,
        },
    )
    save_checked(fig, "figure06", args.output_dir, record)
    plt.close(fig)


if __name__ == "__main__":
    main()
