#!/usr/bin/env python
"""Generate Figure 5: what SWR and No SWR events at the wells represent, from
the stored summaries of a content series run (``docs/content_series.md``).
A draft: the run is a draft run and none of its values is reported.

Drawn as Figure 4 is (``generate_figure04.py``, ``rate_series_panels``): No
SWR and SWR events in their colors (``palettes.COLORS``), named once above the
panels with each kind's number of events in the fits of the model with every
term (``joint``, the animal fits); a thin line or a dot per animal and the
mean over the animals; a model's reading drawn as an odds ratio on a log axis
(``exp`` of the stored log odds ratio of an arm's share within the event),
with the simultaneous 95 % band over the animals for a curve and the 95 %
interval over the animals for a coefficient. Classes of arm never share an
axis: each has its cells, the two kinds overlaid in their colors, so that SWR
and No SWR compare directly (the lead, on the first draft: lightness did not
tell the classes apart). Every x axis is linear (the lead, 2026-12-02:
"show me everything linear"): the time since arrival from 0 to 10 s and the
time until leaving from 5 s to 0 (``rate_series_panels.visit_time_axis``),
the trials since an arm's last visit from 0 to 100; the observed cells are of
equal width on them (``series_form.observed_cells``,
``plain_shares.RECENCY_CELLS``), each point its cell's middle, the open last
cell not drawn. Nothing is fitted or computed here. The figure refuses a run, or a ``rates`` table, that was not read whole
(``rate_series_panels.read_summaries``).

One question per panel, in the lead's order (2026-12-02, "do your figure
panel order"):

    a — Figure 4 showed that reward raises the SWR rate: does reward change
        what the events are about? The observed share of an event's content
        on each class of b and c, in their order and with their titles (the
        arm of the current well, the arm of the previous well, the arms of
        wells in the other patches: :data:`SHARE_CLASSES`), a pair of cells
        each, by the time since arrival, from 0 to 8 s (past 8 s an
        animal has a few SWR events in a cell or none), state rewarded or
        unrewarded (a rewarded visit from its pump onset on, an omission;
        ``series_form.STATES``), rewarded solid and unrewarded dashed on the
        same axes, one cell per kind, a pair's cells close and the pairs
        apart, one y axis for the six cells that holds every line (the lead,
        2026-12-02: compared things on one plot, the scales the same; a data
        panel before the models). Both states drawn alike, a
        thin line per animal and the mean (the lead: consistent in showing
        the animals). This panel's cells are of 1 s
        (``observed_shares_by_second``, ``plain_shares.WIDE_ARRIVAL_CELL_S``):
        the unrewarded visits hold few events per 0.5 s cell. A cell where
        an animal has no event of the state is a gap in its line. Nothing
        fitted, no threshold. The content-weighted rates that were this
        panel are the supplement's panel j.
    b — the observed share of an event's content by the time since arrival,
        one cell per class: the current arm, the previous arm (the well of
        the trial before) and the well arms of the other two patches
        (summed: three or four arms, so not per arm); the three do not sum
        to one (the trunks and the same patch's other well arm are not
        shown). No SWR and SWR in each, each animal's mean over its events in
        a cell thin, over every cell where it has an event with the class,
        and the mean over the animals that have one thick
        (``observed_shares``, ``summarize_observed_shares``; the run's
        ``rates`` stage; no threshold, as Figure 4a, b), so the lines run
        to the arrival point; b and c share one y axis and each panel's
        cells one x axis. The first cells after arrival hold one or a few
        events per animal and swing between 0 and 1. Every event, rewarded
        or not (the reward split is a's). The other well arm of the current
        patch is not drawn: it is the previous arm on most visits.
    c — the same by the time until leaving, the poke-out at the right
        ("leaves"), the lines running to the last cell before it. In the
        last tenth of a second few events start, SWR events fewer than No
        SWR events, and the lines there swing widely (the text may relate
        the cutoff to theta sequences starting as the animal leaves).
    d — the model's levels (``joint``, animal fits): the odds that an
        event's content is on the current arm (left) and on the previous arm
        (right), against another well arm (``role_current``,
        ``role_previous``; ``values``, ``values__over_animals__animal__joint``;
        an animal's level is the mean of its day copies), for No SWR, SWR and
        SWR over No SWR (``rate_series_panels.draw_values``; the groups named
        unrotated on two lines, ``content_series_panels.two_line_groups``).
    e — another well arm, per arm, nothing fitted: the share of an event's
        content on one other leaf arm whose well was visited before (the
        lead's decision C11: visited arms only), by the trials since that
        well's last visit, in cells of 5 trials to 100
        (``plain_shares.observed_recency_shares``,
        ``summarize_observed_recency_shares``: no threshold), both kinds
        overlaid, a thin line per animal and the mean thick, on a linear
        axis (the open cell beyond 100 trials, about 5 % of the rows, not
        drawn).
    f — the previous event of the visit (``joint:prev``): the odds ratio
        for an arm that held all of the visit's previous event's content
        against an arm that held none of it, for the previous event of the
        same kind (left) and of the other kind (right) (``prev_self_arm``,
        ``prev_other_arm``, per raw unit;
        ``values__over_animals__animal__joint:prev``).
    g — prediction of held-out events, across the figure's width (the lead,
        2026-12-02: the cross validation lives in the main figure): each
        entry's gain in nats per held-out event (5 folds of blocks of 5
        visits), No SWR then SWR, one dot per animal (the animal fit's gain,
        ``heldout/<settings>/summary/gains.parquet``) and the mean over the
        animals with its interval (``gain_summary.parquet``;
        ``rate_series_panels.draw_term_gains``), in three groups
        (:data:`HELDOUT_ENTRIES`), each entry one stored comparison:

        - Arm role: ``C1 against C0`` (``step``);
        - Since arrival: ``C2 against C1`` (``step``);
        - Until leaving: ``C5 against C4`` (``step``);
        - Reward on this visit: ``C4 against C2`` (``group``: the level and
          the curve);
        - Arms not visited recently: the ``group`` comparison of decision
          C12 (the recency curve, the uncertainty slope and the patch switch
          together, ``joint`` against it without the three) when the summary
          has it; drawn empty, with its label, until then (the draft run has
          none); the three apart are in the supplement (S5i);
        - Value: ``joint against joint without Q-value`` (``adjusted``);
        - Reward history: ``joint against joint without Q-history``
          (``adjusted``);
        - Slow changes: ``joint against joint without the slow curves``
          (``group``);
        - Previous event: ``joint:prev against joint`` (``group``);
        - Event length: ``joint:len against joint`` (``group``).

        The y axis is a symmetric log axis, linear within 0.001 nats per
        event of zero (:data:`GAIN_LINEAR`; its tick labels at -0.001, 0 and
        0.001, the linear range's edges), so a gain inside that range is
        drawn to scale and one beyond it compressed; the zero line dashed.
        The title says "partial held-out stage" when the summary is marked
        partial (a day unit not scored); the animal units drawn are every
        animal's.

The model's clocks on the current arm and the share by event length (the
second draft's e and f) are the supplement's g and h.

The run is :data:`paths.CONTENT_SERIES_RUN` (``--run-dir``); the ``rates``
stage's tables are read from ``--rates-dir`` (by default the same run: a run
made before the stage existed has none, and its tables are made from its
stored cohorts by the stage's functions, ``read_content_series.rate_tables``).
The figure saves beside itself what it read (``figure05.provenance.json``).

Usage
-----
    python scripts/figures/generate_figure05.py
    python scripts/figures/generate_figure05.py --rates-dir <folder with summaries/>
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import continuum_swr_replay.visualization.figure_utilities as figure_utilities  # noqa: E402
from continuum_swr_replay import paths  # noqa: E402
from continuum_swr_replay.analysis.replay_models.content import (  # noqa: E402
    content_series as cs,
)
from continuum_swr_replay.analysis.replay_models.content.plain_shares import (  # noqa: E402
    RECENCY_CELLS,
)
from continuum_swr_replay.runs.io import write_json  # noqa: E402
from continuum_swr_replay.runs.provenance import produced_by  # noqa: E402
from continuum_swr_replay.visualization.content_series_panels import (  # noqa: E402
    HELDOUT_GAINS,
    HELDOUT_SUMMARY,
    NOT_VISITED_RECENTLY,
    OBSERVED_SHARES,
    RECENCY_SHARES,
    draw_observed_shares,
    draw_recency_shares,
    events_in_fits,
    not_visited_recently,
    over_animals,
    read_heldout,
    two_line_groups,
)
from continuum_swr_replay.visualization.figure_utilities import (  # noqa: E402
    save_figure,
)
from continuum_swr_replay.visualization.palettes import (  # noqa: E402
    REFERENCE_COLOR,
)
from continuum_swr_replay.visualization.publication_style import (  # noqa: E402
    SMALL_SIZE,
    check_journal_limits,
    set_publication_style,
)
from continuum_swr_replay.visualization.rate_series_panels import (  # noqa: E402
    BY_ANIMAL,
    JOINT,
    KINDS,
    MEAN_LW,
    cell_axes,
    draw_kind_legend,
    draw_term_gains,
    draw_values,
    figure_record,
    grid_figure,
    letter_panels,
    linear_axis,
    ratio_axis,
    read_summaries,
    set_title,
    summaries_record,
    values_over_animals,
    visit_time_axis,
)

figure_utilities.set_figure_defaults(context="paper")
set_publication_style()

PREVIOUS_EVENT = "joint:prev"
"""The alternative full model with the previous event's columns (g)."""

LAYOUT = (
    # a: a pair of cells (No SWR, SWR) for each class of b and c, in order
    (
        "share_no_swr_current",
        "share_swr_current",
        "share_no_swr_previous",
        "share_swr_previous",
        "share_no_swr_other",
        "share_swr_other",
    ),
    (
        "arrival_current",
        "arrival_previous",
        "arrival_leaf_other_patches",
        "leaving_current",
        "leaving_previous",
        "leaving_leaf_other_patches",
    ),
    ("role_current", "role_previous", "recency"),
    # f is two cells of a three-cell row: three groups need no more width
    ("previous_same", "previous_other", None),
    ("heldout",),
)
"""The figure's rows, each its cells left to right; the panels are lettered
in reading order, the cells of :data:`JOINED` one panel. A panel is moved by
moving its cells here."""

JOINED = (
    LAYOUT[0],
    LAYOUT[1][:3],
    LAYOUT[1][3:],
    ("role_current", "role_previous"),
    ("previous_same", "previous_other"),
)
"""The cells that make one lettered panel."""

CLOSE = (
    LAYOUT[0][:2],
    LAYOUT[0][2:4],
    LAYOUT[0][4:],
    *JOINED[1:],
)
"""The cells that sit close (``rate_series_panels.JOINED_GAP``): each
panel's, and a's three pairs apart."""

#: Panel a's shares: the time since arrival in cells of 1 s (the rates
#: stage's ``observed_shares_by_second``).
BY_SECOND = "observed_shares_by_second"

TABLES = (
    "units",
    "values",
    values_over_animals(JOINT),
    values_over_animals(PREVIOUS_EVENT),
)
"""The summary tables of the run (``units`` for each kind's number of events)."""

RATE_TABLES = (
    OBSERVED_SHARES,
    over_animals(OBSERVED_SHARES),
    RECENCY_SHARES,
    over_animals(RECENCY_SHARES),
    BY_SECOND,
    over_animals(BY_SECOND),
)
"""The ``rates`` stage's summary tables (``--rates-dir``)."""

#: Panels a and b's classes, each over every event, one to a cell, and the
#: cells' titles.
SHARE_CLASSES = {
    "current": "Arm of the\ncurrent well",
    "previous": "Arm of the\nprevious well",
    "leaf_other_patches": "Arms of wells in\nthe other patches",
}
"""The classes of rows a, b and c, in order, and their titles, the same in
the three rows (``plain_shares.arm_classes``): the arm that leads to the
current well; the arm of the previous well (the well of the trial before);
the arms that lead to the wells of the other two patches, less the
previous well's arm when it lies there (so three or four arms). Content is
on arms, the track segments to the wells. They do not sum to one: the
trunk arms and the other arm of the current patch are not shown."""


def read_inputs(
    run_dir: Path | None = None, rates_dir: Path | None = None
) -> dict[str, pd.DataFrame]:
    """The summary tables :data:`TABLES` of the run ``run_dir`` (by default
    the pinned run, ``paths.content_series_root() / paths.CONTENT_SERIES_RUN``),
    :data:`RATE_TABLES` from ``rates_dir``'s ``summaries/`` (by default the
    same run) and the run's held-out gains and their summary
    (``content_series_panels.read_heldout``; a partial stage is drawn and
    named so)."""
    if run_dir is None:
        run_dir = paths.content_series_root() / paths.CONTENT_SERIES_RUN
    return (
        read_summaries(run_dir, TABLES)
        | read_summaries(rates_dir or run_dir, RATE_TABLES)
        | read_heldout(run_dir)
    )


#: The room above the highest drawn share or rate, as a share of it.
HEADROOM = 1.05


def share_axis(cells: Sequence[Axes]) -> None:
    """One y axis from 0 for ``cells``, to just above their highest line."""
    top = HEADROOM * max(max(line.get_ydata()) for ax in cells for line in ax.lines)
    for ax in cells:
        ax.set_ylim(0, top)


def draw_shares(
    axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame], axis: str
) -> list[Axes]:
    """Panel b (``axis`` ``"arrival"``) or c (``"leaving"``): one cell per
    class of :data:`SHARE_CLASSES`, both kinds overlaid in their colors, on
    the clock's linear axis (no threshold: the lines run to the arrival and
    the leaving point); the cells returned."""
    cells = []
    for klass, title in SHARE_CLASSES.items():
        ax = axes[f"{axis}_{klass}"]
        for kind in KINDS:
            draw_observed_shares(ax, tables, kind, axis, [(klass, "all")], tinted=False)
        set_title(ax, title)
        visit_time_axis(ax, axis)
        cells.append(ax)
    # the clock named once, under the panel's middle cell
    for ax in (cells[0], cells[2]):
        ax.set_xlabel("")
    if axis == "leaving":
        # the reversed axis: the poke-out is at the right
        cells[2].annotate(
            "leaves \u2192", (1.0, 0.0), xycoords="axes fraction",
            xytext=(0, -LEAVES_BELOW_PT), textcoords="offset points",
            ha="right", va="top", fontsize=SMALL_SIZE, color=REFERENCE_COLOR,
        )  # fmt: skip
    return cells


#: How far (pt) below the axis the reversed axis' "leaves" cue sits: under
#: the tick labels.
LEAVES_BELOW_PT = 14

#: Panel a's reward states and their line styles (``plain_shares.STATES``:
#: rewarded from the pump onset on, an omission): the same axes for both.
REWARD_STYLES = {"rewarded": "-", "unrewarded": "--"}
#: Panel a's pairs of cells: the class of arm, its cells' stem and its title.
REWARD_PAIRS = (
    ("current", "current", SHARE_CLASSES["current"].replace("\n", " ")),
    ("previous", "previous", SHARE_CLASSES["previous"].replace("\n", " ")),
    ("leaf_other_patches", "other", SHARE_CLASSES["leaf_other_patches"]),
)
#: Panel a's time axis: its end (s) and tick step. Past 8 s an animal has a
#: few SWR events in a cell or none.
REWARD_AXIS = (8.0, 2.0)
#: How far (pt) above its cells' tops a pair's title sits: above their titles.
PAIR_TITLE_PT = 16


def draw_reward_shares(
    axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]
) -> None:
    """Panel a: for each class of :data:`SHARE_CLASSES`, in b's order, a
    pair of cells (No SWR, SWR) close together under the class's title: the
    observed share of an event's content on the class by the time since
    arrival in cells of 1 s (:data:`BY_SECOND`; the unrewarded visits hold
    few events per 0.5 s cell), rewarded solid and unrewarded dashed on the
    same axes, each animal thin (a gap where it has no share) and the mean
    thick, both states alike; one y axis from 0 for the six cells that holds
    every line drawn within the time axis, labeled at the first cell only;
    the states named once."""
    end = REWARD_AXIS[0]
    cells = []
    fig = axes["share_no_swr_current"].figure
    for klass, stem, title in REWARD_PAIRS:
        pair = []
        for kind, key in zip(KINDS, ("no_swr", "swr"), strict=True):
            ax = axes[f"share_{key}_{stem}"]
            draw_observed_shares(
                ax, tables, kind, "arrival",
                [(klass, state) for state in REWARD_STYLES], tinted=False,
                table=BY_SECOND,
            )  # fmt: skip
            linear_axis(ax, *REWARD_AXIS, "Time since arrival (s)")
            set_title(ax, f"{kind} events")
            pair.append(ax)
        pair[1].set_xlabel("")
        left, right = pair[0].get_position(), pair[1].get_position()
        above = mtransforms.ScaledTranslation(
            0, PAIR_TITLE_PT / 72, fig.dpi_scale_trans
        )
        fig.text(
            (left.x0 + right.x1) / 2, left.y1, title,
            transform=fig.transFigure + above, ha="center", va="bottom",
            fontsize=SMALL_SIZE, fontweight="bold", gid=f"{stem}|pair title",
        )  # fmt: skip
        cells += pair
    # one scale for the six cells, holding every line within the time axis
    top = max(
        np.nanmax(
            np.where(np.asarray(line.get_xdata()) <= end, line.get_ydata(), np.nan)
        )
        for ax in cells
        for line in ax.lines
    )
    for ax in cells:
        ax.set_ylim(0, HEADROOM * top)
    for ax in cells[1:]:
        ax.tick_params(labelleft=False)
    cells[0].set_ylabel("Share of content")
    handles = [
        Line2D([], [], color=REFERENCE_COLOR, ls=style, lw=MEAN_LW)
        for style in REWARD_STYLES.values()
    ]
    axes["share_no_swr_current"].legend(
        handles,
        ["Rewarded", "Unrewarded"],
        loc="upper left",
        frameon=False,
        fontsize=SMALL_SIZE,
        handlelength=1.6,
        borderaxespad=0.2,
    )


def draw_roles(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel d: the current arm's and the previous arm's level against
    another well arm, No SWR, SWR and SWR over No SWR."""
    for name, estimand, title in (
        ("role_current", "role_current", "Current arm"),
        ("role_previous", "role_previous", "Previous arm"),
    ):
        ax = axes[name]
        draw_values(ax, tables, estimand, "per_raw_unit", JOINT)
        two_line_groups(ax)
        ratio_axis(ax, 0.4, 4, [0.5, 1, 2, 4], "Odds ratio vs\nanother well arm")
        set_title(ax, title)
    axes["role_previous"].set_ylabel("")
    axes["role_previous"].tick_params(labelleft=False)  # one y axis, labeled once


#: Panel e's x axis: its end (trials, the last closed cell's end,
#: ``plain_shares.RECENCY_CELLS``) and tick step.
RECENCY_AXIS = (RECENCY_CELLS[0], 20.0)


def draw_recency(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel e: the observed share on a visited other well arm, per arm, by
    the trials since its last visit, both kinds overlaid, on a linear axis
    to the last closed cell (:data:`RECENCY_AXIS`)."""
    for kind in KINDS:
        draw_recency_shares(ax, tables, kind)
    linear_axis(ax, *RECENCY_AXIS, "Trials since the arm's last visit")
    share_axis([ax])
    ax.set_ylabel("Share of content\non the arm")
    set_title(ax, "Another well arm")


def draw_previous_event(
    axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]
) -> None:
    """Panel g: an arm that held the visit's previous event, of the same
    kind and of the other kind (``joint:prev``)."""
    for name, estimand, title in (
        ("previous_same", cs.PREV_SELF, "Previous event of the same kind"),
        ("previous_other", cs.PREV_OTHER, "Previous event of the other kind"),
    ):
        ax = axes[name]
        draw_values(ax, tables, estimand, "per_raw_unit", PREVIOUS_EVENT)
        two_line_groups(ax)
        ratio_axis(
            ax, 0.4, 2.5, [0.5, 1, 2],
            "Odds ratio, arm that held the\nprevious event's content",
        )  # fmt: skip
        set_title(ax, title)
    axes["previous_other"].set_ylabel("")
    axes["previous_other"].tick_params(labelleft=False)  # one y axis, labeled once


#: Panel g's entries, in their groups (:data:`HELDOUT_GROUP_ENDS`): each
#: label and the stored comparison it reads, one marker per animal and kind.
#: "Arms not visited recently" (decision C12) reads the group comparison
#: ``content_series_panels.not_visited_recently`` finds; without it the
#: entry is drawn empty, with its label.
HELDOUT_ENTRIES = (
    ("Arm role", "C1 against C0"),
    ("Since arrival", "C2 against C1"),
    ("Until leaving", "C5 against C4"),
    ("Reward on this visit", "C4 against C2"),
    (NOT_VISITED_RECENTLY[0], None),
    ("Value", "joint against joint without Q-value"),
    ("Reward history", "joint against joint without Q-history"),
    ("Slow changes", "joint against joint without the slow curves"),
    ("Previous event", "joint:prev against joint"),
    ("Event length", "joint:len against joint"),
)
#: The entries after which a group ends.
HELDOUT_GROUP_ENDS = (3, 7)
#: Panel g's axis: linear within 0.001 nats per event of zero (its tick
#: labels at the linear range's edges, -0.001 and 0.001, and at 0), log
#: beyond; its limits and ticks.
GAIN_LINEAR, GAIN_LIMITS = 0.001, (-0.01, 0.2)
GAIN_TICKS = (-0.01, -0.001, 0, 0.001, 0.01, 0.1)


def heldout_terms(summary: pd.DataFrame) -> tuple:
    """:data:`HELDOUT_ENTRIES` as ``draw_term_gains`` reads them: each
    comparison filled; "Arms not visited recently" the C12 group when the
    summary has it, else no comparison (an empty entry)."""
    group = not_visited_recently(summary)
    return tuple(
        (label, ((comparison or group, False),) if (comparison or group) else ())
        for label, comparison in HELDOUT_ENTRIES
    )


def draw_heldout(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel g: each entry's held-out gain, No SWR then SWR, a dot per
    animal and the mean over the animals with its interval
    (``rate_series_panels.draw_term_gains``), in its groups."""
    gains, summary = tables[HELDOUT_GAINS], tables[HELDOUT_SUMMARY]
    gains = gains[gains["fit_by"] == BY_ANIMAL]
    summary = summary[summary["fit_by"] == BY_ANIMAL]
    (planned,) = gains["animals_planned"].unique()
    draw_term_gains(
        ax, gains, summary, heldout_terms(summary), planned.split(","),
        linear=GAIN_LINEAR, limits=GAIN_LIMITS, ticks=GAIN_TICKS,
        group_ends=HELDOUT_GROUP_ENDS,
    )  # fmt: skip
    ax.set_ylabel("Held-out gain\n(nats per event)")
    partial = " (partial held-out stage)" if summary["partial"].any() else ""
    set_title(ax, "Prediction of held-out events" + partial)


def draw_panels(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Every panel of :data:`LAYOUT`."""
    draw_shares(axes, tables, "arrival")
    draw_shares(axes, tables, "leaving")
    # b and c share one y axis, labeled at the first cell only
    cells = [axes[name] for name in LAYOUT[1]]
    share_axis(cells)
    for ax in cells[1:]:
        ax.set_ylabel("")
        ax.tick_params(labelleft=False)
    draw_reward_shares(axes, tables)
    draw_roles(axes, tables)
    draw_recency(axes["recency"], tables)
    draw_previous_event(axes, tables)
    draw_heldout(axes["heldout"], tables)


def panel_axes(fig: Figure, panel: str) -> Axes:
    """A cell's axes of a figure :func:`generate_figure` made."""
    return cell_axes(fig, LAYOUT, panel)


#: Each row's axes height and the gap between rows (in): four rows fill the
#: page, the gaps room for a two-line tick label, an x label and a title.
AXES_HEIGHT, ROW_GAP = 0.8, 0.65
#: The gap between b and c (a share of a cell's width): a panel's cells sit
#: close (``rate_series_panels.JOINED_GAP``), the panels clearly apart.
SHARES_GAP = 0.45
#: The gap between a's two pairs (a share of a cell's width): room for the
#: second pair's y label.
PAIRS_GAP = 0.6


def generate_figure(tables: Mapping[str, pd.DataFrame]) -> Figure:
    """Draw the figure from :func:`read_inputs`'s tables, laid out by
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
        column_gaps={0: PAIRS_GAP, 1: SHARES_GAP},
        joined=CLOSE,
    )
    draw_panels(axes, tables)
    draw_kind_legend(fig, events_in_fits(tables["units"], JOINT))
    letter_panels(fig, axes, LAYOUT, joined=JOINED)
    return fig


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="The content series run (default: paths.CONTENT_SERIES_RUN).",
    )
    parser.add_argument(
        "--rates-dir",
        type=Path,
        default=None,
        help="A folder whose summaries/ hold the rates stage's tables "
        "(default: the run's own).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("paper/figures/figure05")
    )
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = args.run_dir or paths.content_series_root() / paths.CONTENT_SERIES_RUN
    rates_dir = args.rates_dir or run_dir
    fig = generate_figure(read_inputs(run_dir, rates_dir))
    check_journal_limits(fig)
    logging.info(f"Saving to {args.output_dir}...")
    save_figure(fig, "figure05", base_dir=args.output_dir)
    record = figure_record(run_dir, TABLES, produced_by(__file__))
    record["content_series_run"] = record.pop("rate_series_run")
    record["rates"] = {
        "folder": str(rates_dir) if args.rates_dir else run_dir.name,
        "tables": summaries_record(rates_dir, RATE_TABLES),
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
