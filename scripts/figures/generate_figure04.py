#!/usr/bin/env python
"""Generate Figure 4: when SWR and No SWR events occur in a visit to a well.

The second of the four respects in which the text compares the two kinds
(the lead, 2026-12-06: a figure for each respect): the conditions under which
they occur. Every panel reads the rate series run (``docs/rate_series.md``),
so the legend above the panels
names the kinds with their numbers of events in the series' rows (at risk, in
a well visit; ``series_figure_standards.events_by_kind``), as Figure 6's. The
two kinds are drawn apart in their colors and none pools them. The panels
were Figure 3e to h until 2026-12-06; what a single event is, with where its
content lies, is Figure 3 (``generate_figure03.py``).

    The data
        a — the rate over a visit: each kind's observed events per second over
            every visit together (``plain_rates.ALL_VISITS``), the two kinds
            overlaid, a thin line per animal and the mean thick, in two joined
            cells on one y axis labeled once, without titles (the x labels
            name the clocks): by the time since arrival (cells of 0.5 s, 0 to
            8 s) and by the time until leaving (cells of 0.25 s, 3 s to 0)
            (``rate_series_panels.draw_visit_rates``); the marks of an
            animal's line above the axis keyed once, above a
            (``rate_series_panels.off_axis_key``).
        b — reward, the data: two cells close on one y axis (No SWR, SWR),
            rewarded (a rewarded visit from its pump onset on) solid and
            unrewarded (an omission) dashed, a thin line per animal of each
            state (dashed for the unrewarded visits; the project's standard,
            the lead, 2026-12-05) and the mean over the animals that have a
            rate, an animal's line above the axis marked at its edge; the
            time of a rewarded
            visit before its pump onset is not drawn. After about 2 s the
            unrewarded lines rest on the few unrewarded visits that last that
            long (an unrewarded visit's median length is under about 1 s;
            under one in ten lasts beyond 2 s; the density images of S4 show
            it).
        c — the move to a new patch, the data: each kind's observed events
            per second by the visits until the switch out of a patch
            (counting down to 0, its last visit) and since the switch into
            the next (0, its first visit, the visit e's step marks), every
            bin of a visit and every reward state together
            (``plain_rates.observed_count_rates``), the two kinds overlaid,
            a thin line per animal and the mean thick, in two joined cells
            on linear count axes to 20 visits and one y axis spanning every
            animal's line (the lead, 2026-12-13), drawn as a
            (``rate_series_panels.draw_patch_count_rates``; the lead,
            2026-12-13).
    The model, each model below its data (the lead, 2026-12-13)
        d — reward, the model: the reward effect at the events' times
            (``rew_at_event_times``, the model with every term, animal fits:
            the rows of the reported ``rate_reward_at_events_joint_animal_*``
            values), a dot per animal and the mean with its 95 % interval, for
            No SWR, SWR and their ratio, SWR over No SWR, as a rate ratio on a
            log axis, drawn as every value cell
            (``series_figure_standards.draw_value_cell``).
        e — the move to a new patch, the model: the step on the first visit
            after a patch switch against every other visit, in the model with
            every term with that step in place of the curve over the visits
            since the switch (``models.FIRST_VISIT_MODEL``, animal fits: the
            rows of the reported ``rate_patch_first_visit_animal_*`` values),
            drawn as d (``rate_series_panels.draw_first_visit``).
        f — prediction of held-out visits: the gain of the terms a to e test
            (the lead, 2026-12-04), in the order the text makes its claims, the
            time since arrival, the time until leaving, the reward on this visit,
            then the curve over the visits since a patch switch, added last to
            the model with every other term (the lead, 2026-12-13;
            ``rate.comparison.FIGURE4_HELDOUT_TERMS``), drawn as the
            supplement's full panel S4p draws every term
            (``rate_series_panels.draw_heldout``, on its axis): in nats per
            held-out event, No SWR then SWR, a dot per animal and the mean
            over the animals with its interval, from the run's held-out
            stage.

The observed rates of a to c are each animal's events of a kind over its
at-risk seconds in each cell of a visit clock, nothing adjusted, as the run's
``rates`` stage stores them (``plain_rates.observed_rates``; no threshold, a
cell with at-risk time and no event a rate of 0; the lead's decision D51); the
y axis spans the mean lines (``series_figure_standards.observed_axis``), an
animal's line that leaves it marked at the axis' edge. The model's leaving
curve, the reward on earlier visits, the drift over the session and the
held-out gains of every term are the supplement's
(``generate_supp_figure04.py``); the rate after a past event and the kind of
the next event are Figure 6's.

The rate run is :data:`pinned_runs.RATE_SERIES_RUN` (``--rate-run-dir``; the
``rates`` stage's tables from ``--rates-dir``, by default the run's; f's
held-out stage :data:`pinned_runs.RATE_SERIES_HELDOUT`, or the named run's one
stage, refused when its fits are not the run's). The
figure refuses a run that was not read whole, or a summary that is not over
every animal drawn beside it (``series_run_reader.check_complete``,
``check_drawn_summary``), and saves beside itself the rate run's tables it
read (``figure04.provenance.json``, ``figure_utilities.figure_record``). It reads no per-epoch event input, so it
has no ``--draft`` option.

Usage
-----
    python scripts/figures/generate_figure04.py
    python scripts/figures/generate_figure04.py --rate-run-dir <a rate series run>
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import continuum_swr_replay.visualization.figure_utilities as figure_utilities
from continuum_swr_replay.analysis.replay_models.rate.comparison import (
    FIGURE4_HELDOUT_TERMS,
    read_rate_heldout,
)
from continuum_swr_replay.analysis.replay_models.rate.models import FIRST_VISIT_MODEL
from continuum_swr_replay.analysis.replay_models.series_run_reader import (
    heldout_paths,
    read_summaries,
    series_run,
    summary_paths,
)
from continuum_swr_replay.runs.io import rel
from continuum_swr_replay.visualization.content_series_panels import (
    name_time_once,
)
from continuum_swr_replay.visualization.figure_utilities import (
    figure_record,
    save_checked,
)
from continuum_swr_replay.visualization.panel_layout import (
    fit_full_width,
    place_letters,
)
from continuum_swr_replay.visualization.publication_style import (
    check_placement,
    set_publication_style,
)
from continuum_swr_replay.visualization.rate_series_panels import (
    KEY_ABOVE_PT,
    OBSERVED_TABLES,
    draw_first_visit,
    draw_heldout,
    draw_patch_count_rates,
    draw_rates,
    draw_reward_events,
    draw_visit_rates,
    off_axis_key,
)
from continuum_swr_replay.visualization.series_figure_standards import (
    JOINT,
    ROW_WIDTH_IN,
    VALUE_CELL_WIDTH_IN,
    draw_kind_legend,
    events_by_kind,
    grid_figure,
    values_over_animals,
)

RATE_TABLES = (
    "values",
    values_over_animals(JOINT),
    values_over_animals(FIRST_VISIT_MODEL),
    "plain_rates",
)
"""The summary tables of the rate run that panels d and e read, and ``plain_rates``
for the legend's numbers of events and the run's animals, which f's held-out
gains must cover."""


def read_rate_inputs(
    run_dir: Path, rates_dir: Path | None, heldout: Path
) -> dict[str, pd.DataFrame]:
    """The summary tables :data:`RATE_TABLES` of the rate series run
    ``run_dir`` (``series_run_reader.series_run``), the observed rates of
    panels a to c (``rate_series_panels.OBSERVED_TABLES``) from
    ``rates_dir``'s ``summaries/`` (None: the run's) and panel f's held-out
    gains (``rate.comparison.FIGURE4_HELDOUT_TERMS``) from the
    held-out stage ``heldout``, whose run must have the same fits as
    ``run_dir``."""
    return (
        read_summaries(run_dir, RATE_TABLES)
        | read_summaries(rates_dir or run_dir, OBSERVED_TABLES)
        | read_rate_heldout(run_dir, heldout, FIGURE4_HELDOUT_TERMS)
    )


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

#: The data row: a's two clocks, b's two kinds by reward and c's two counts
#: of visits around a patch switch, left to right, sharing the figure's width
#: (the lead, 2026-12-04; c since 2026-12-13).
DATA_ROW = (
    "arrival_rates", "leaving_rates", "no_swr_rates", "swr_rates",
    "until_switch_rates", "since_switch_rates",
)  # fmt: skip
#: The model row, each model below its data (the lead, 2026-12-13): d, the
#: reward rate ratio at the events' times, e, the step on the first visit
#: after a patch switch, then f, the held-out gains of the terms of both.
MODEL_ROW = ("reward_events", "first_visit", "heldout")
#: The cells of one lettered panel, joined (a: the two clocks on one y axis;
#: b: the two kinds on one y axis, series_figure_standards.JOINED_GAP; c: the
#: two counts on one y axis).
JOINED = (
    ("arrival_rates", "leaving_rates"),
    ("no_swr_rates", "swr_rates"),
    ("until_switch_rates", "since_switch_rates"),
)
#: The data row's cells' widths: a clock since arrival (8 s) wider than
#: until leaving (3 s), as Figure 5a's pairs; b's two cells; c's two counts,
#: each to 20 visits (``series_figure_standards.PATCH_COUNT_END``). The model
#: row's widths and its gaps are in inches: d and e the value cells' width
#: (``series_figure_standards.VALUE_CELL_WIDTH_IN``), each gap room for the
#: next panel's two-line y label, f the rest of the row.
DATA_WIDTHS = (1.3, 0.85, 1.0, 1.0, 1.0, 1.0)
MODEL_CELL_GAP = 0.75
MODEL_WIDTHS = (
    VALUE_CELL_WIDTH_IN,
    VALUE_CELL_WIDTH_IN,
    ROW_WIDTH_IN - 2 * VALUE_CELL_WIDTH_IN - 2 * MODEL_CELL_GAP,
)
#: The gap between a's (and c's) two cells (a share of a cell's width): room
#: between one cell's last tick label and the next's first, as Figure 5a's
#: pairs.
CLOCK_PAIR_GAP = 0.15
#: The gap between b's two cells: room between the last tick label of one and
#: the first of the next.
KIND_PAIR_GAP = 0.18
#: The room (in) above the data row: b's titles and the keys above a and b,
#: the letters, and the kinds' legend above them
#: (``series_figure_standards.draw_kind_legend``).
TOP_ROOM = 0.75
#: The height (in) of every axes.
AXES_HEIGHT = 1.08
#: The gap above the model row (in: a's and c's two-line axis labels and d's
#: and e's two-line titles).
MODEL_GAP = 0.75

# The panel letters as they sit in the figure: the letters of a row share a
# height, the letters of a column a left edge.
LETTER_ROWS = ("abc", "def")
LETTER_COLUMNS = ("ad",)


def generate_figure(rates: Mapping[str, pd.DataFrame]):
    """Build Figure 4 from :func:`read_rate_inputs`: the data and the model
    rows laid out by ``series_figure_standards.grid_figure``, its saved width
    fitted to the journal's full width (``panel_layout.fit_full_width``), its
    letters placed, its placement checked and the kinds named above the
    panels with their numbers of events in the series' rows."""
    fig, axes = grid_figure(
        (DATA_ROW, MODEL_ROW),
        axes_height=AXES_HEIGHT, row_gaps={0: MODEL_GAP},
        joined=JOINED, cell_widths={0: DATA_WIDTHS, 1: MODEL_WIDTHS},
        pair_gaps={
            JOINED[0]: CLOCK_PAIR_GAP, JOINED[1]: KIND_PAIR_GAP,
            JOINED[2]: CLOCK_PAIR_GAP,
            MODEL_ROW[:2]: MODEL_CELL_GAP, MODEL_ROW[1:]: MODEL_CELL_GAP,
        },
        top=TOP_ROOM,
    )  # fmt: skip
    visit = [axes[name] for name in JOINED[0]]
    draw_visit_rates(visit, rates)
    # the off-axis marks' key once, above a, at the height of b's key
    off_axis_key(visit[0], KEY_ABOVE_PT)
    draw_rates(axes, rates)
    name_time_once(*(axes[name] for name in JOINED[1]))
    draw_patch_count_rates([axes[name] for name in JOINED[2]], rates)
    draw_reward_events(axes["reward_events"], rates)
    draw_first_visit(axes["first_visit"], rates)
    draw_heldout(axes["heldout"], rates, FIGURE4_HELDOUT_TERMS)

    fit_full_width(fig)
    panels_by_letter = {
        "a": visit, "b": [axes[name] for name in JOINED[1]],
        "c": [axes[name] for name in JOINED[2]],
        "d": [axes["reward_events"]], "e": [axes["first_visit"]],
        "f": [axes["heldout"]],
    }  # fmt: skip
    place_letters(fig, panels_by_letter, LETTER_ROWS, LETTER_COLUMNS)
    check_placement(fig, panels_by_letter)
    draw_kind_legend(fig, events_by_kind(rates["plain_rates"]))
    return fig


def panel_axes(fig, panel: str):
    """A cell's axes of a figure :func:`generate_figure` made, by its name in
    :data:`DATA_ROW` or :data:`MODEL_ROW` (``grid_figure`` adds them
    first)."""
    return fig.axes[(*DATA_ROW, *MODEL_ROW).index(panel)]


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
        "--output-dir", type=Path, default=Path("paper/figures/figure04")
    )
    parser.add_argument(
        "--rate-run-dir",
        type=Path,
        default=None,
        help="The rate series run of the panels, with its one held-out stage (default: pinned_runs.RATE_SERIES_RUN).",
    )
    parser.add_argument(
        "--rates-dir",
        type=Path,
        default=None,
        help="A folder whose summaries/ hold panels a to c's observed rates "
        "(default: the rate run's own).",
    )
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir, heldout = series_run("rate", args.rate_run_dir)
    rates_dir = args.rates_dir or run_dir
    fig = generate_figure(read_rate_inputs(run_dir, rates_dir, heldout))
    record = figure_record(
        "figure04",
        __file__,
        [
            *summary_paths(run_dir, RATE_TABLES, require_provenance=True),
            *summary_paths(rates_dir, OBSERVED_TABLES),
            *heldout_paths(heldout, ["scores"], require_provenance=True),
        ],
        details={
            "rate_series_run": run_dir.name,
            "rates": rel(rates_dir),
            "heldout": {"run": heldout.parents[1].name, "settings": heldout.name},
        },
    )
    save_checked(fig, "figure04", args.output_dir, record)
    if args.show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
