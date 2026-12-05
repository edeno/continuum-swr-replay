#!/usr/bin/env python
"""Generate Figure 3: what SWR and No SWR events are, and when they occur at
the wells.

The immobile non-local events of the canonical event table that start inside
a well visit (from the first poke-in at a well to the final poke-out; selected
once, where the table is read, by ``cohort_selection.select_visit_context``),
split by whether they overlap an SWR (Kay's detector, the SWR source). The
starting hypothesis is that the two are different kinds of event, so every
panel draws them separately and none pools them; the legend above the panels
names the kinds with their numbers of events in the event table, the events
of a to d (``series_figure_standards.draw_kind_legend``, ``events_in_table``). The lead regrouped
Figures 3 to 5 by subject (2026-12-04): this figure holds the single event
(Figure 3a to d before) and when the events occur in a visit (Figure 4a to d
before); where the content lies is Figure 4 now (``generate_figure04.py``).

    The single event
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
    When they occur in a visit (the rate series run, ``docs/rate_series.md``;
    a draft run, none of its values reported)
        e — the rate over a visit: each kind's observed events per second over
            every visit together (``plain_rates.ALL_VISITS``), the two kinds
            overlaid, a thin line per animal and the mean thick, in two joined
            cells on one y axis labeled once, without titles (the x labels
            name the clocks): by the time since arrival (cells of 0.5 s, 0 to
            8 s) and by the time until leaving (cells of 0.25 s, 3 s to 0)
            (``rate_series_panels.draw_visit_rates``); the marks of an
            animal's line above the axis keyed once, above e
            (``rate_series_panels.off_axis_key``).
        f — reward, the data: two cells close on one y axis (No SWR, SWR),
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
        g — reward, the model: the reward effect at the events' times
            (``rew_at_event_times``, the model with every term, animal fits:
            the rows of the reported ``rate_reward_at_events_joint_animal_*``
            values), a dot per animal and the mean with its 95 % interval, for
            No SWR, SWR and their ratio, SWR over No SWR, as a rate ratio on a
            log axis, drawn as every value cell
            (``series_figure_standards.draw_value_cell``).
        h — prediction of held-out visits, beside g (the two model summaries
            in one row, the data's e and f in the row above): the
            gain of the terms e to g test (the lead, 2026-12-04), in the order
            the text makes its claims, the time course of a visit, before
            leaving, the reward on this visit
            (``rate_series_comparison.FIGURE3_HELDOUT_TERMS``), drawn as the
            supplement's full panel S4p draws every term
            (``rate_series_panels.draw_heldout``, on its axis): in nats per
            held-out event, No SWR then SWR, a dot per animal and the mean
            over the animals with its interval, from the run's held-out
            stage.

The observed rates of e and f are each animal's events of a kind over its
at-risk seconds in each cell of a visit clock, nothing adjusted, as the run's
``rates`` stage stores them (``plain_rates.observed_rates``; no threshold, a
cell with at-risk time and no event a rate of 0; the lead's decision D51); the
y axis spans the mean lines (``series_figure_standards.observed_axis``), an
animal's line that leaves it marked at the axis' edge. The rate panels'
events are those of the series' rows (at risk, in a well visit), so their
numbers are not the legend's. The model's leaving curve, the reward on earlier
visits, the drift over the session and the held-out gains, Figure 4d's second
cell and 4h to j before, are the supplement's (``generate_supp_figure04.py``);
the rate after a past event and the kind of the next event are Figure 6's.

The panels follow the text (the lead, 2026-12-04): duration, extent and
speed, then the state probabilities, which explain the far mode of b and the
fastest events of c (its end bin): the events with Fragmented time. c's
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

The rate run is :data:`paths.RATE_SERIES_RUN` (``--rate-run-dir``; the
``rates`` stage's tables from ``--rates-dir``, by default the run's; h's
held-out stage :data:`paths.RATE_SERIES_HELDOUT`, or the named run's one
stage, refused when its fits are not the run's). The
figure refuses a run that was not read whole, or a summary that is not over
every animal drawn beside it (``series_run_reader.check_complete``,
``check_drawn_summary``), and saves beside itself the rate run's tables it
read (``figure03.provenance.json``).

Usage
-----
    python scripts/figures/generate_figure03.py
    python scripts/figures/generate_figure03.py --rate-run-dir <a rate series run>
    python scripts/figures/generate_figure03.py --draft

``--draft`` renders a marked draft: the stored ``event_speed/`` output was
made before the canonical tables' rebuild and holds 242 epochs while the
epoch register analyzes 238, which the script refuses without it. A draft
reads the events of the register's analyzed epochs and those epochs' speed
files only (``scripts/figures/_draft_inputs.py``,
``epoch_register.analyzed_epoch_files``), carries the mark
``publication_style.draw_draft_mark`` draws under everything, and records the
mark's sentence and the epochs read in its provenance file.
"""

from __future__ import annotations

import argparse
import logging
import sys
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import continuum_swr_replay.visualization.figure_utilities as figure_utilities
from continuum_swr_replay import paths
from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    read_swr_table,
)
from continuum_swr_replay.analysis.event_properties.event_speed import (
    with_event_speed,
)
from continuum_swr_replay.analysis.event_properties.event_statistics import (
    animal_class_medians,
    class_medians,
    property_distribution,
    state_composition_statistics,
)
from continuum_swr_replay.analysis.replay_models.rate.rate_series_comparison import (
    FIGURE3_HELDOUT_TERMS,
    read_rate_heldout,
)
from continuum_swr_replay.analysis.replay_models.series_comparison import (
    only_heldout_dir,
)
from continuum_swr_replay.analysis.replay_models.series_run_reader import (
    figure_record,
    heldout_record,
    rates_record,
    read_summaries,
)
from continuum_swr_replay.data_loaders.epoch_register import analyzed_epoch_files
from continuum_swr_replay.reported.inputs import default_inputs, output_staleness
from continuum_swr_replay.runs.io import sha256_file, write_json
from continuum_swr_replay.runs.provenance import produced_by
from continuum_swr_replay.visualization.content_series_panels import (
    name_time_once,
)
from continuum_swr_replay.visualization.figure_utilities import save_figure
from continuum_swr_replay.visualization.heldout_gain_panels import GROUP_NAMES
from continuum_swr_replay.visualization.palettes import EVENT_KINDS, REFERENCE_COLOR
from continuum_swr_replay.visualization.panel_layout import (
    fit_full_width,
    place_letters,
)
from continuum_swr_replay.visualization.publication_style import (
    SMALL_SIZE,
    check_full_width,
    check_journal_limits,
    check_placement,
    draw_draft_mark,
    set_publication_style,
)
from continuum_swr_replay.visualization.rate_series_panels import (
    KEY_ABOVE_PT,
    OBSERVED_TABLES,
    draw_heldout,
    draw_rates,
    draw_reward_events,
    draw_visit_rates,
    off_axis_key,
)
from continuum_swr_replay.visualization.series_figure_standards import (
    JOINT,
    LEFT,
    RIGHT,
    ROW_WIDTH_IN,
    VALUE_CELL_WIDTH_IN,
    draw_kind_legend,
    events_in_table,
    grid_figure,
    values_over_animals,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.figures._draft_inputs import (  # noqa: E402
    DRAFT_HELP,
    draft_record,
    figure_events,
    refuse_stale,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%d-%b-%y %H:%M:%S"
)
figure_utilities.set_figure_defaults(context="paper")
set_publication_style()
warnings.filterwarnings("ignore")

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


def read_inputs(draft: bool = False) -> dict:
    """The events and their speeds (panels a to d).

    Without ``draft``, the event table and the speed folder must hold the
    epoch register's analyzed epochs (``_draft_inputs.figure_events``,
    ``epoch_register.analyzed_epoch_files``) and the speed run must be
    current (``reported.inputs.output_staleness``, as the events summary
    checks it); with it, the events of those epochs and their speed files
    only, and the draft's record (``"draft"``: the mark's sentence, the
    epochs read and why the run is stale, if it is).
    """
    inputs = default_inputs()
    events = figure_events(
        read_swr_table(inputs.event_table), str(inputs.event_table), draft
    )
    speed_paths = analyzed_epoch_files(inputs.event_speed, draft=draft)
    # the speed run's manifest, as the events summary checks it
    stale = refuse_stale(
        [
            output_staleness(
                inputs.event_speed,
                event_table_sha256=sha256_file(inputs.event_table),
            )
        ],
        draft,
    )
    events = with_event_speed(events, list(speed_paths.values()))
    if not draft:
        return {"events": events}
    return {"events": events, "draft": draft_record(list(speed_paths), stale)}


RATE_TABLES = ("values", values_over_animals(JOINT), "plain_rates")
"""The summary tables of the rate run that panel g reads, and ``plain_rates``
for the run's animals, which h's held-out gains must cover."""


def read_rate_inputs(
    run_dir: Path | None = None,
    rates_dir: Path | None = None,
    heldout: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """The summary tables :data:`RATE_TABLES` of the rate series run
    ``run_dir`` (by default the pinned run, ``paths.rate_series_root() /
    paths.RATE_SERIES_RUN``), the observed rates of panels e and f
    (``rate_series_panels.OBSERVED_TABLES``) from ``rates_dir``'s
    ``summaries/`` (by default the run's) and panel h's held-out gains
    (``rate_series_comparison.FIGURE3_HELDOUT_TERMS``) from the held-out
    stage ``heldout`` (by default ``paths.series_heldout_dir("rate")``), whose run must
    have the same fits as ``run_dir``."""
    if run_dir is None:
        run_dir = paths.rate_series_run_dir()
    return (
        read_summaries(run_dir, RATE_TABLES)
        | read_summaries(rates_dir or run_dir, OBSERVED_TABLES)
        | read_rate_heldout(
            run_dir, heldout or paths.series_heldout_dir("rate"), FIGURE3_HELDOUT_TERMS
        )
    )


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
    fig.draw_without_rendering()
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
    mean = distribution.groupby(["group", "bin_low"])["percent"].mean()
    return pd.DataFrame(
        {name: mean[group].sort_index().to_numpy()
         for group, name in GROUP_NAMES.items()}
    )  # fmt: skip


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
    ax.axhline(50, color="0.8", lw=0.5)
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
    """Panel b: the mean probability of the Continuous and of the Fragmented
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


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

#: The data row: e's two clocks and f's two kinds, left to right, sharing
#: the figure's width (the lead, 2026-12-04).
DATA_ROW = ("arrival_rates", "leaving_rates", "no_swr_rates", "swr_rates")
#: The model row: g, the reward rate ratio at the events' times, then h, the
#: held-out gains, filling the rest of the row: the two model summaries
#: together.
MODEL_ROW = ("reward_events", "heldout")
#: The cells of one lettered panel, joined (e: the two clocks on one y axis;
#: f: the two kinds on one y axis, series_figure_standards.JOINED_GAP).
JOINED = (("arrival_rates", "leaving_rates"), ("no_swr_rates", "swr_rates"))
#: The data row's cells' widths: a clock since arrival (8 s) wider than
#: until leaving (3 s), as Figure 5a's pairs; f's two cells. The model row's
#: widths and its gap are in inches: g the value cells' width
#: (``series_figure_standards.VALUE_CELL_WIDTH_IN``), the gap room for h's
#: two-line y label, h the rest of the row.
DATA_WIDTHS = (1.3, 0.85, 1.15, 1.15)
G_H_GAP = 0.75
MODEL_WIDTHS = (VALUE_CELL_WIDTH_IN, ROW_WIDTH_IN - VALUE_CELL_WIDTH_IN - G_H_GAP)
#: The gap between e's two cells (a share of a cell's width): room between
#: one cell's last tick label and the next's first, as Figure 5a's pairs.
CLOCK_PAIR_GAP = 0.15
#: The gap between f's two cells: room between the last tick label of one
#: and the first of the next.
KIND_PAIR_GAP = 0.18
#: The room (in) above the upper row: titles and letters, and the kinds'
#: legend above them (``series_figure_standards.draw_kind_legend``).
TOP_ROOM = 0.44
#: The heights (in) of the upper row's axes, of the gap between the rows
#: (a to d's x labels, d's slanted state names, e and f's titles) and of the
#: lower row's axes.
UPPER_HEIGHT, ROW_GAP, LOWER_HEIGHT = 1.2, 0.76, 1.08
#: The gap above the model row (in: e's two-line clock labels and g's
#: two-line title); g's and h's axes are as high as e's and f's.
MODEL_GAP = 0.75
#: The upper row's panels' widths (two stacked axes in c, four bars in d) and
#: their gap (a share of a panel's width).
UPPER_WIDTHS, UPPER_GAP = (1.1, 1.0, 1.3, 0.72), 0.72

# The panel letters as they sit in the figure: the letters of a row share a
# height, the letters of a column a left edge.
LETTER_ROWS = ("abcd", "ef", "gh")
LETTER_COLUMNS = ("aeg",)


def generate_figure(inputs: dict, rates: Mapping[str, pd.DataFrame]):
    """Build Figure 3 from :func:`read_inputs` (panels a to d) and
    :func:`read_rate_inputs` (e to h): the data and the model rows laid out by
    ``series_figure_standards.grid_figure``, the upper row in the room above it,
    its saved width fitted to the journal's full width
    (``panel_layout.fit_full_width``), its letters placed and its placement
    checked, the kinds named above the panels and, for a draft
    (``inputs["draft"]``), the draft's mark under everything
    (``publication_style.draw_draft_mark``)."""
    events = inputs["events"]
    fig, axes = grid_figure(
        (DATA_ROW, MODEL_ROW), above=UPPER_HEIGHT + ROW_GAP,
        axes_height=LOWER_HEIGHT, row_gaps={0: MODEL_GAP},
        joined=JOINED, cell_widths={0: DATA_WIDTHS, 1: MODEL_WIDTHS},
        pair_gaps={
            JOINED[0]: CLOCK_PAIR_GAP, JOINED[1]: KIND_PAIR_GAP,
            MODEL_ROW: G_H_GAP,
        },
        top=TOP_ROOM,
    )  # fmt: skip
    height = fig.get_figheight()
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

    visit = [axes[name] for name in JOINED[0]]
    draw_visit_rates(visit, rates)
    # the off-axis marks' key once, above e, at the height of f's key
    off_axis_key(visit[0], KEY_ABOVE_PT)
    draw_rates(axes, rates)
    name_time_once(*(axes[name] for name in JOINED[1]))
    draw_reward_events(axes["reward_events"], rates)
    draw_heldout(axes["heldout"], rates, FIGURE3_HELDOUT_TERMS)

    fit_full_width(fig)
    fig.draw_without_rendering()
    panels_by_letter = {
        "a": [ax_a], "b": [ax_b], "c": [ax_c, ax_c_cumulative], "d": [ax_d],
        "e": visit, "f": [axes[name] for name in JOINED[1]],
        "g": [axes["reward_events"]], "h": [axes["heldout"]],
    }  # fmt: skip
    place_letters(fig, panels_by_letter, LETTER_ROWS, LETTER_COLUMNS)
    check_placement(fig, panels_by_letter)
    median_key(fig, draw_kind_legend(fig, events_in_table(events)))
    if "draft" in inputs:
        draw_draft_mark(fig, inputs["draft"]["draft"])
    return fig


def panel_axes(fig, panel: str):
    """A lower-row cell's axes of a figure :func:`generate_figure` made, by
    its name in :data:`DATA_ROW` or :data:`MODEL_ROW` (``grid_figure`` adds
    them first)."""
    return fig.axes[(*DATA_ROW, *MODEL_ROW).index(panel)]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("paper/figures/figure03")
    )
    parser.add_argument(
        "--rate-run-dir",
        type=Path,
        default=None,
        help="The rate series run of panels e to h, with its one held-out stage (default: paths.RATE_SERIES_RUN).",
    )
    parser.add_argument(
        "--rates-dir",
        type=Path,
        default=None,
        help="A folder whose summaries/ hold panels e and f's observed rates "
        "(default: the rate run's own).",
    )
    parser.add_argument("--draft", action="store_true", help=DRAFT_HELP)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = args.rate_run_dir or paths.rate_series_run_dir()
    rates_dir = args.rates_dir or run_dir
    heldout = (
        only_heldout_dir(run_dir)
        if args.rate_run_dir
        else paths.series_heldout_dir("rate")
    )
    inputs = read_inputs(args.draft)
    fig = generate_figure(inputs, read_rate_inputs(run_dir, rates_dir, heldout))
    check_journal_limits(fig)
    check_full_width(fig)
    logging.info(f"Saving to {args.output_dir}...")
    save_figure(fig, "figure03", base_dir=args.output_dir)
    record = figure_record(run_dir, RATE_TABLES, produced_by(__file__))
    record["rates"] = rates_record(args.rates_dir, run_dir, OBSERVED_TABLES)
    record["heldout"] = heldout_record(heldout)
    record |= inputs.get("draft", {})
    write_json(
        args.output_dir / "figure03.provenance.json",
        record,
        indent=2,
        final_newline=True,
    )
    if args.show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
