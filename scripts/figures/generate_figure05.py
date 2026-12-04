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
with the 95 % interval over the animals for a coefficient. Every x axis is
linear (the lead, 2026-12-02: "show me everything linear"): the time since
arrival from 0 to 8 s and the time until leaving from 3 s to 0
(``rate_series_panels.visit_time_axis``), the trials since an arm's last
visit from 0 to 50; the observed cells are of equal width on them
(``series_form.observed_cells``, ``plain_shares.RECENCY_CELLS``), each point
its cell's middle, the open last cell not drawn, and a line runs to the
axis' end (the cells go on past it, clipped there). Nothing is fitted.

The first cells of a clock are merged (the lead, 2026-12-04: the first second
after arrival holds 13 of about 29,800 SWR events, so an animal's line there
rested on 0 to 4 events): in every panel that draws shares over a clock (a,
b, c), for each kind and reward state, the cells nearest the clock's zero are
merged into one until it holds ``plain_shares.FIRST_CELL_SHARE`` (5 %) of
the line's events in the drawn range, summed over the animals
(``plain_shares.first_cell_ends``, ``merge_first_cells``: an animal's value
there is the mean over its events there; nothing is excluded), the model's
fitted shares in the data's cells, and the summary over the animals made
again by the stage's own function (``summarize_observed_shares``;
:func:`merged_share_tables`). The merged cell is drawn flat over its span
from the clock's zero (``content_series_panels.flat_first``), the other
cells at their middles. In draft 5 the first cell runs 0 to 1.5 s after
arrival for No SWR and 0 to 2 s for SWR, 0 to 0.25 s and 0 to 0.5 s before
leaving.

The classes of arm (``plain_shares.ARM_CLASSES``) hold the nine arms, one arm
in one class: the arm of the current well, the other well arm and the trunk
arm of the current patch, the arm of the previous well (the well of the
trial before), the arms of wells in the other patches (the arms that lead to
the other two patches' wells, less the previous well's arm when it lies
there: three or four arms) and their trunk arms; each in its color
(``palettes.ARM_CLASS_COLORS``). Content is on arms, the track segments.

    a — where the content is: for each kind a pair of cells, the time since
        arrival (0 to 8 s) and the time until leaving (3 s to 0, no y axis
        of its own), the six classes stacked to one: the mean over the
        animals of each animal's mean share of content on the class over the
        cell's events, an event without the class counting 0
        (``plain_shares.stacked_class_shares``; every event, rewarded or
        not); no animal's line, no model, no chance line; the classes named
        in one legend at the right, the top band first.
    b — each class with every animal, the model and the even share: three
        groups (the arm of the current well, the arm of the previous well,
        the arms of wells in the other patches), each a pair of cells as a's;
        the share of content on the class (``share_<class>``: the mean over
        the cell's events that have the class; the other patches' arms
        together), a thin line per animal and the mean over the animals
        thick, both kinds overlaid; the model's fitted share over the animals
        thin and dark (``fitted_shares``, the ``read`` stage's); the even
        share of the class dashed, its mean number of arms over nine
        (``plain_shares.mean_class_arms``: 1/9 for one arm, about 0.43 for
        the other patches' arms), named "even"; the first second after
        arrival shaded ("few events", named once); a short bar in the
        class's a color above each group's title; one y axis from 0 to at
        least 0.75 (an animal's line above it marked where it leaves).
    c — reward, the data: for each class of b a pair of cells (No SWR, SWR),
        the share of content on the class (as b, its even share dashed) by
        the time since arrival, 0 to 8 s, rewarded (a rewarded visit from its
        pump onset on) solid and unrewarded (an omission) dashed on the same
        axes, a thin line per animal and the mean in both states, and the
        model's fitted share of each state thin and gray; cells of 1 s
        (``observed_shares_by_second``, ``plain_shares.WIDE_ARRIVAL_CELL_S``:
        the unrewarded visits hold few events per 0.5 s cell), the first
        merged for each state by the rule above; a cell where an animal has
        no event of the state is a gap in its line; the first second shaded
        as b's; one y axis for the six cells from 0 to just above the means
        (an animal's excursion marked). Each cell named by its kind, the time
        axis named once under the first pair and the states once under the
        panel's right end. After about 2 s the unrewarded lines rest on the
        few unrewarded visits that last that long (an unrewarded visit's
        median length is under about 1 s).
    d — the model's summaries in one row (``joint``, animal fits; the lead,
        2026-12-04): the odds that content is on the arm of the current well
        and on the arm of the previous well against another well arm
        (``role_current``, ``role_previous``; an animal's level is the mean
        of its day copies), the two on one odds axis; the odds on the arm of
        the current well in the last 0.25 s before leaving over the same
        odds 2 s before (``leaving_quarter_s_vs_2_s``: the leaving curve's
        contrast at the two times, the level canceling; its times named once
        in ``content_series_statistics.LEAVING_CONTRAST_TIMES_S``); the
        reward effect on the arm of the current well at the events' times
        (``rew_at_event_times``, per raw unit); each for No SWR, SWR and SWR
        over No SWR (``rate_series_panels.draw_values``; the groups on two
        lines, ``two_line_groups``). The model's curves by the visit clocks
        are the supplement's (S5k to m), and the previous well's arm over
        the visit, the data, is S5e.
    e — after a previous event, the data: the overlap of an event's content
        with the previous event of its kind in the visit (the sum over arms
        of the product of the two events' shares), less chance (the same
        overlap over pairs of events of different visits of the session at
        the same well: ``content_series_checks.event_dependence``'s
        reference), by the time from the previous event's end to this
        event's start in cells of 0.25 s, 0 to 2 s (past 2 s each animal has
        15 to 45 pairs per cell) (``content_series_checks.successive_overlap``),
        the two kinds overlaid, a thin line per animal and the mean, the
        dashed line at 0.
    f — after a previous event, the model (``joint:prev``): the odds ratio for an arm
        that held all of the visit's previous event's content against an
        arm that held none of it, for the previous event of the same kind
        (left) and of the other kind (right) (``prev_self_arm``,
        ``prev_other_arm``, per raw unit;
        ``values__over_animals__animal__joint:prev``).
    g — the longer history: the share of an event's content on one other
        leaf arm whose well was visited before (the lead's decision C11:
        visited arms only), by the trials since that well's last visit, 0 to
        50 trials, in cells of 5 trials
        (``plain_shares.observed_recency_shares``,
        ``summarize_observed_recency_shares``: no threshold), both kinds
        overlaid, a thin line per animal and the mean thick, and the model's
        fitted share thin in a darker shade of each kind
        (``fitted_recency_shares``) when the run has it.
    h — prediction of held-out events, across the figure's width (the lead,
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
          C12 (the recency curve and the patch switch together, ``joint``
          against it without the two; the uncertainty slope left the joint
          model on 2026-12-03); drawn empty, with its label, when the summary
          does not have it with that question (a run made before 2026-12-03
          holds the group of three terms under the same name,
          ``content_series_panels.stored_terms``); the two apart are in the
          supplement (S5i);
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
from continuum_swr_replay.analysis.replay_models.content import (  # noqa: E402
    content_series_statistics as css,
)
from continuum_swr_replay.analysis.replay_models.content import (  # noqa: E402
    plain_shares as ps,
)
from continuum_swr_replay.analysis.replay_models.content.plain_shares import (  # noqa: E402
    ARM_CLASSES,
)
from continuum_swr_replay.analysis.replay_models.series_readings import (  # noqa: E402
    REWARD_AT_EVENT_TIMES,
)
from continuum_swr_replay.data_loaders.constants import ALL_ARMS  # noqa: E402
from continuum_swr_replay.runs.io import write_json  # noqa: E402
from continuum_swr_replay.runs.provenance import produced_by  # noqa: E402
from continuum_swr_replay.visualization.content_series_panels import (  # noqa: E402
    CURVE_ODDS,
    FITTED_RECENCY,
    FITTED_SHARES,
    HELDOUT_GAINS,
    HELDOUT_SUMMARY,
    MODEL_LW,
    NOT_VISITED_RECENTLY,
    OBSERVED_SHARES,
    ODDS_LABEL,
    RECENCY_SHARES,
    REWARD_ODDS_LABEL,
    center_label,
    draw_even_share,
    draw_fitted_recency_shares,
    draw_fitted_shares,
    draw_kinds_over_cells,
    draw_observed_shares,
    draw_recency_shares,
    draw_reward_pair,
    events_in_fits,
    flat_first,
    over_animals,
    pair_title,
    read_heldout,
    stored_terms,
)
from continuum_swr_replay.visualization.figure_utilities import (  # noqa: E402
    save_figure,
)
from continuum_swr_replay.visualization.palettes import (  # noqa: E402
    ARM_CLASS_COLORS,
    REFERENCE_COLOR,
)
from continuum_swr_replay.visualization.publication_style import (  # noqa: E402
    SMALL_SIZE,
    check_journal_limits,
    set_publication_style,
)
from continuum_swr_replay.visualization.rate_series_panels import (  # noqa: E402  # noqa: E402
    BY_ANIMAL,
    JOINT,
    KINDS,
    MEAN_LW,
    SUMMARIES,
    VISIT_AXES,
    cell_axes,
    draw_kind_legend,
    draw_term_gains,
    draw_values,
    figure_record,
    grid_figure,
    letter_panels,
    linear_axis,
    observed_axis,
    ratio_axis,
    read_summaries,
    set_title,
    summaries_record,
    two_line_groups,
    values_over_animals,
    visit_time_axis,
)

figure_utilities.set_figure_defaults(context="paper")
set_publication_style()

PREVIOUS_EVENT = "joint:prev"
"""The alternative full model with the previous event's columns (h)."""

#: The kinds' keys in the cells' names.
_KIND_KEYS = {"No SWR": "no_swr", "SWR": "swr"}
#: The visit clocks, in each pair's order: the time since arrival, then the
#: time until leaving.
CLOCKS = ("arrival", "leaving")
_A_CELLS = tuple(
    f"stack_{key}_{clock}" for key in _KIND_KEYS.values() for clock in CLOCKS
)
_B_CELLS = tuple(
    f"class_{stem}_{clock}"
    for stem in ("current", "previous", "other")
    for clock in CLOCKS
)
_C_CELLS = tuple(
    f"share_{kind}_{stem}"
    for stem in ("current", "previous", "other")
    for kind in ("no_swr", "swr")
)
_D_CELLS = ("role_current", "role_previous", "leaving_level", "reward_level")
_F_CELLS = ("previous_same", "previous_other")


def _pairs(cells: tuple) -> tuple:
    """``cells`` two by two."""
    return tuple(cells[k : k + 2] for k in range(0, len(cells), 2))


def figure_layout() -> tuple[tuple, tuple, tuple]:
    """The figure's rows (each its cells left to right), the cells of each
    lettered panel and the cells that sit close on one y axis
    (``rate_series_panels.JOINED_GAP``).

    Top to bottom (the lead, 2026-12-04, from the drafts): a, where the
    content is, a pair of clocks per kind (the empty cell at the row's end
    holds the classes' legend); b, each of three classes with every animal,
    the model and the even share, a pair of clocks per class; c, reward, as
    before; d, the model's summaries in one row (the two role levels, the
    leaving contrast, the reward effect at the events' times); e, f and g,
    successive events, the previous event's model and the longer history; h
    the held-out gains across the width. The panels are lettered in reading
    order."""
    rows = (
        (*_A_CELLS, None),
        _B_CELLS,
        _C_CELLS,
        _D_CELLS,
        ("successive", *_F_CELLS, "recency"),
        ("heldout",),
    )
    joined = (_A_CELLS, _B_CELLS, _C_CELLS, _D_CELLS, _F_CELLS)
    close = (
        *_pairs(_A_CELLS),
        *_pairs(_B_CELLS),
        *_pairs(_C_CELLS),
        _D_CELLS[:2],
        _F_CELLS,
    )
    return rows, joined, close


LAYOUT, JOINED, CLOSE = figure_layout()
"""The figure's rows, its lettered panels and its close cells
(:func:`figure_layout`)."""


#: Panel c's shares: the time since arrival in cells of 1 s (the rates
#: stage's ``observed_shares_by_second``).
BY_SECOND = "observed_shares_by_second"
#: Panel e's table (the rates stage's).
SUCCESSIVE = "successive_overlap"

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
    SUCCESSIVE,
    over_animals(SUCCESSIVE),
)
"""The ``rates`` stage's summary tables (``--rates-dir``)."""

SHARE_CLASSES = {
    "current": "Arm of the\ncurrent well",
    "previous": "Arm of the\nprevious well",
    "leaf_other_patches": "Arms of wells in\nthe other patches",
}
"""The classes of b and c, in order, and their titles, the same in every
panel (``plain_shares.arm_classes``): the arm that leads to the current well;
the arm of the previous well (the well of the trial before); the arms that
lead to the wells of the other two patches, less the previous well's arm when
it lies there (so three or four arms). Content is on arms, the track segments
to the wells."""

#: Each class's name in a's legend (``plain_shares.ARM_CLASSES``): the three
#: of :data:`SHARE_CLASSES` in its words, the other three named here.
CLASS_NAMES = {
    "current": "Arm of the current well",
    "other_leaf_current_patch": "Other well arm, same patch",
    "trunk_current_patch": "Trunk arm, same patch",
    "previous": "Arm of the previous well",
    "leaf_other_patches": "Arms of wells in\nthe other patches",
    "trunk_other_patches": "Trunk arms, other patches",
}


def read_inputs(
    run_dir: Path | None = None, rates_dir: Path | None = None
) -> dict[str, pd.DataFrame]:
    """The summary tables :data:`TABLES` of the run ``run_dir`` (by default
    the pinned run, ``paths.content_series_root() / paths.CONTENT_SERIES_RUN``),
    the fitted shares when the run has them, :data:`RATE_TABLES` from
    ``rates_dir``'s ``summaries/`` (by default the same run) and the run's
    held-out gains and their summary (``content_series_panels.read_heldout``;
    a partial stage is drawn and named so)."""
    if run_dir is None:
        run_dir = paths.content_series_root() / paths.CONTENT_SERIES_RUN
    optional = [
        name
        for names in (FITTED_TABLES, FITTED_RECENCY_TABLES)
        if all((Path(run_dir) / SUMMARIES / f"{n}.parquet").is_file() for n in names)
        for name in names
    ]
    return (
        read_summaries(run_dir, (*TABLES, *optional))
        | read_summaries(rates_dir or run_dir, RATE_TABLES)
        | read_heldout(run_dir)
    )


#: The model's fitted shares b and c draw beside the data (the ``read``
#: stage's, ``read_content_series.fitted_share_tables``; the lead,
#: 2026-12-03), read when the run has them, and the fitted line's color.
FITTED_BY_SECOND = f"{FITTED_SHARES}_by_second"
FITTED_TABLES = tuple(
    name for t in (FITTED_SHARES, FITTED_BY_SECOND) for name in (t, over_animals(t))
)
MODEL_COLOR = "#555555"
#: How much of the kind's color g's model line keeps (the rest black): a
#: darker shade of the kind, so that g's two kinds stay apart while the
#: model reads as model (thin).
MODEL_SHADE = 0.6


def model_shade(color: str) -> str:
    """The kind's ``color`` darkened for its model line (:data:`MODEL_SHADE`)."""
    from matplotlib.colors import to_hex, to_rgb

    return to_hex(tuple(MODEL_SHADE * c for c in to_rgb(color)))


#: Panel g's fitted share (a run read before it was made has none: g draws
#: the data alone).
FITTED_RECENCY_TABLES = (FITTED_RECENCY, over_animals(FITTED_RECENCY))


def has_fitted(tables: Mapping[str, pd.DataFrame]) -> bool:
    """Whether the run's summaries hold the fitted shares (:data:`FITTED_TABLES`)."""
    return all(name in tables for name in FITTED_TABLES)


#: The room above the highest mean drawn on an observed panel's axis, as a
#: share of it (``rate_series_panels.observed_axis``).
HEADROOM = 1.05

#: Each shares table's drawn range on each clock (s): the clocks' axes
#: (``rate_series_panels.VISIT_AXES``), and c's.
SHARE_RANGES = {
    OBSERVED_SHARES: {clock: VISIT_AXES[clock][0] for clock in CLOCKS},
    BY_SECOND: {"arrival": 8.0},
}
#: Each fitted table's observed table: its cells are merged as the data's.
_FITTED_OF = {FITTED_SHARES: OBSERVED_SHARES, FITTED_BY_SECOND: BY_SECOND}


def merged_share_tables(tables: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """``tables`` with the shares over a clock read in merged first cells
    (``plain_shares.first_cell_ends``, ``merge_first_cells``: for each kind
    and state the cells nearest the clock's zero merged until they hold
    ``plain_shares.FIRST_CELL_SHARE`` of the events in the drawn range,
    :data:`SHARE_RANGES`; nothing is excluded), each animal's table and its
    summary over the animals (``plain_shares.summarize_observed_shares``, the
    stage's own summary), the fitted shares in the data's cells; and the
    ends of the merged cells (``"first_cell_ends"``, each table's)."""
    out = dict(tables)
    ends = {}
    for name, ranges in SHARE_RANGES.items():
        table = tables[name]
        ends[name] = pd.concat(
            [
                ps.first_cell_ends(table[table["axis"] == clock], end)
                for clock, end in ranges.items()
            ],
            ignore_index=True,
        ).assign(table=name)
    for name in (*SHARE_RANGES, *(_FITTED_OF if has_fitted(tables) else ())):
        merged = ps.merge_first_cells(tables[name], ends[_FITTED_OF.get(name, name)])
        out[name] = merged
        out[over_animals(name)] = ps.summarize_observed_shares(merged)
    out["first_cell_ends"] = pd.concat(ends.values(), ignore_index=True)
    return out


#: The share a's and b's cells draw: the class's summed share
#: (``plain_shares.observed_shares``' ``share_<class>``).
SHARE = "share"
#: The y label of a class's share.
SHARE_LABEL = "Share of content"
#: Panel b's y axis: from 0 to this at least (the arms of wells in the other
#: patches hold about half of the content near arrival).
B_TOP = 0.75
#: The first second after arrival, shaded in b and c: few events start there.
FEW_EVENTS_S = 1.0
FEW_EVENTS_COLOR = "#e8e8e8"
#: Each clock's x label in a and b's narrow cells (on two lines).
CLOCK_LABELS = {"arrival": "Since\narrival (s)", "leaving": "Until\nleaving (s)"}
#: How far (pt) above its cells' tops a group title of a and b sits, and the
#: class's bar above b's titles.
GROUP_TITLE_PT, BAR_PT, BAR_IN, BAR_HEIGHT_PT = 3.0, 11.5, 0.7, 2.5


def even_class_share(tables: Mapping[str, pd.DataFrame], klass: str) -> float:
    """The share of a class if content were spread evenly over the nine arms:
    its mean number of arms over the events that have it
    (``plain_shares.mean_class_arms``, every event of both kinds, on the
    arrival clock) over nine: 1/9 for one arm, about 0.43 for the arms of
    wells in the other patches (3 or 4)."""
    table = tables[OBSERVED_SHARES]
    rows = table[(table["state"] == "all") & (table["axis"] == "arrival")]
    return ps.mean_class_arms(rows, klass) / len(ALL_ARMS)


def clock_cell(ax: Axes, clock: str, joined_left: bool) -> None:
    """A cell of a pair of clocks (a, b): the clock's linear axis
    (``rate_series_panels.visit_time_axis``) labeled on two lines; the time
    until leaving, joined to the time since arrival at its left, without a
    y axis of its own."""
    visit_time_axis(ax, clock)
    ax.set_xlabel(CLOCK_LABELS[clock])
    if joined_left:
        ax.spines["left"].set_visible(False)
        ax.tick_params(left=False, labelleft=False)
        ax.set_ylabel("")


def shade_few_events(ax: Axes, note: bool = False) -> None:
    """The first second after arrival shaded light gray (``gid`` ``"few
    events"``), with ``note`` the words "few events" beside it, at the top."""
    ax.axvspan(
        0, FEW_EVENTS_S, color=FEW_EVENTS_COLOR, lw=0, zorder=0, gid="few events"
    )
    if note:
        ax.text(
            FEW_EVENTS_S, 0.97, " few events", transform=ax.get_xaxis_transform(),
            ha="left", va="top", fontsize=SMALL_SIZE, color=REFERENCE_COLOR,
            gid="few events|label",
        )  # fmt: skip


def draw_where(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel a: for each kind a pair of cells (the time since arrival, the
    time until leaving), the six classes of arm stacked to one
    (``plain_shares.stacked_class_shares``: the mean over the animals of each
    animal's mean share of content on the class over the cell's events, an
    event without the class counting 0; every event, merged first cells drawn
    flat), in :data:`palettes.ARM_CLASS_COLORS`, parted by white lines; no
    animal's line, no model; the kinds named over their pairs, the classes in
    one legend at the right, top band first."""
    stacked = ps.stacked_class_shares(tables[OBSERVED_SHARES])
    for kind, key in _KIND_KEYS.items():
        cells = [axes[f"stack_{key}_{clock}"] for clock in CLOCKS]
        for ax, clock in zip(cells, CLOCKS, strict=True):
            rows = stacked[
                (stacked["kind"] == kind)
                & (stacked["state"] == "all")
                & (stacked["axis"] == clock)
                & np.isfinite(stacked["point"].to_numpy(dtype=float))
            ].sort_values("point")
            if rows.empty:
                raise ValueError(f"No cell of {kind} events on the {clock} clock.")
            x = flat_first(rows, f"share_{ARM_CLASSES[0]}")[0]
            areas = ax.stackplot(
                x,
                [flat_first(rows, f"share_{c}")[1] for c in ARM_CLASS_COLORS],
                colors=list(ARM_CLASS_COLORS.values()),
                edgecolor="white",
                lw=0.5,
            )
            for area, klass in zip(areas, ARM_CLASS_COLORS, strict=True):
                area.set_gid(f"{kind}|{klass}|{clock}|stacked")
            ax.set_ylim(0, 1)
            clock_cell(ax, clock, joined_left=clock == "leaving")
        pair_title(
            cells, f"{kind} events", f"{kind}|group title", GROUP_TITLE_PT, False
        )
        if kind != "No SWR":
            cells[0].tick_params(labelleft=False)
    axes[_A_CELLS[0]].set_ylabel(SHARE_LABEL)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=ARM_CLASS_COLORS[c])
        for c in reversed(ARM_CLASS_COLORS)
    ]
    axes[_A_CELLS[-1]].legend(
        handles, [CLASS_NAMES[c] for c in reversed(ARM_CLASS_COLORS)],
        loc="center left", bbox_to_anchor=(1.12, 0.5), frameon=False,
        fontsize=SMALL_SIZE, handlelength=1.0, handletextpad=0.5,
        labelspacing=0.35, borderaxespad=0.0,
    )  # fmt: skip


#: b's groups: the class, its cells' stem and its title (one line).
B_GROUPS = (
    ("current", "current", "Arm of the current well"),
    ("previous", "previous", "Arm of the previous well"),
    ("leaf_other_patches", "other", "Arms of wells in the other patches (3 or 4 arms)"),
)


def draw_class_bar(cells: Sequence[Axes], color: str, gid: str) -> None:
    """A short bar (:data:`BAR_IN` long, :data:`BAR_HEIGHT_PT` high) in the
    class's ``color`` centered over ``cells``, above their group title: it
    links the class to a's band."""
    fig = cells[0].figure
    left, right = cells[0].get_position(), cells[-1].get_position()
    width = BAR_IN / fig.get_figwidth()
    above = mtransforms.ScaledTranslation(0, BAR_PT / 72, fig.dpi_scale_trans)
    cells[0].add_patch(
        plt.Rectangle(
            ((left.x0 + right.x1 - width) / 2, left.y1), width,
            BAR_HEIGHT_PT / 72 / fig.get_figheight(),
            transform=fig.transFigure + above, color=color, lw=0, clip_on=False,
            gid=gid,
        )
    )  # fmt: skip


def draw_classes(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel b: for each class of :data:`B_GROUPS`, a pair of cells (the
    time since arrival, the time until leaving), the share of content on the
    class (``share_<class>``: the mean over the cell's events that have the
    class; the arms of wells in the other patches together), a thin line per
    animal and the mean over the animals thick, both kinds overlaid in their
    colors, the model's fitted share thin and dark; merged first cells drawn
    flat; the even share of the class dashed (:func:`even_class_share`),
    named "even"; the first second after arrival shaded, "few events" named
    once; the class's bar in its a color over its title; one y axis from 0
    to at least :data:`B_TOP`, labeled once."""
    fitted = has_fitted(tables)
    every = []
    for g, (klass, stem, title) in enumerate(B_GROUPS):
        cells = [axes[f"class_{stem}_{clock}"] for clock in CLOCKS]
        even = even_class_share(tables, klass)
        for ax, clock in zip(cells, CLOCKS, strict=True):
            for kind in KINDS:
                draw_observed_shares(
                    ax, tables, kind, clock, [(klass, "all")], tinted=False,
                    value=SHARE, flat=True,
                )  # fmt: skip
                if fitted:
                    draw_fitted_shares(
                        ax, tables, kind, clock, [(klass, "all")], table=FITTED_SHARES,
                        value=SHARE, color=MODEL_COLOR, styles={"all": "-"}, flat=True,
                    )  # fmt: skip
            draw_even_share(ax, label=clock == "arrival", level=even)
            clock_cell(ax, clock, joined_left=clock == "leaving")
        shade_few_events(cells[0], note=g == 0)
        pair_title(cells, title, f"{stem}|group title", GROUP_TITLE_PT, False)
        draw_class_bar(cells, ARM_CLASS_COLORS[klass], f"{stem}|class bar")
        if g:
            cells[0].tick_params(labelleft=False)
        every += cells
    observed_axis(every, HEADROOM, at_least=B_TOP)
    every[0].set_ylabel(SHARE_LABEL)
    name_model(axes["class_previous_leaving"], fitted)


def name_model(ax: Axes, fitted: bool) -> None:
    """b's key, in the previous well's arm's leaving cell (its shares lie
    low): the observed mean (thick) and the model's fitted share (thin,
    dark); or, for a run without the fitted shares, a note there."""
    if not fitted:
        ax.text(
            0.98, 0.95, "Model: not\nin this run", transform=ax.transAxes,
            ha="right", va="top", fontsize=SMALL_SIZE, color=REFERENCE_COLOR,
            gid="model not in this run",
        )  # fmt: skip
        return
    handles = [
        Line2D([], [], color=REFERENCE_COLOR, lw=MEAN_LW),
        Line2D([], [], color=MODEL_COLOR, lw=MODEL_LW),
    ]
    ax.legend(
        handles, ["Data", "Model"], loc="upper right", frameon=False,
        fontsize=SMALL_SIZE, handlelength=1.6, handletextpad=0.4,
        borderaxespad=0.2,
    )  # fmt: skip


#: Panel c's reward states and their line styles (``plain_shares.STATES``:
#: rewarded from the pump onset on, an omission): the same axes for both.
REWARD_STYLES = {"rewarded": "-", "unrewarded": "--"}
#: Panel c's pairs of cells: the class of arm, its cells' stem and its title.
REWARD_PAIRS = (
    ("current", "current", SHARE_CLASSES["current"]),
    ("previous", "previous", SHARE_CLASSES["previous"]),
    ("leaf_other_patches", "other", SHARE_CLASSES["leaf_other_patches"]),
)
#: Panel c's time axis: its end (s) and tick step. Past 8 s an animal has a
#: few SWR events in a cell or none.
REWARD_AXIS = (8.0, 2.0)


def draw_reward_shares(
    axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]
) -> None:
    """Panel c: for each class of :data:`SHARE_CLASSES`, in b's order, a
    pair of cells (No SWR, SWR) close together under the class's title
    (``content_series_panels.draw_reward_pair``; each cell named by its kind
    alone, a time tick every 4 s): the observed share of an event's content
    on the class (:data:`SHARE`, as b; the class's even share dashed) by the
    time since arrival in cells of 1 s (:data:`BY_SECOND`; the unrewarded
    visits hold few events per 0.5 s cell; merged first cells drawn flat),
    rewarded solid and unrewarded dashed on the same axes, each animal thin
    (a gap where it has no share) and the mean thick, both states alike; the
    first second shaded as b's; one y axis from 0 for the six cells that
    holds the means drawn within the time axis (an animal's line that leaves
    it marked), labeled at the first cell only; the time axis named once,
    under the panel's middle, and the states named once, under the axis at
    the panel's right end, off the data."""
    cells = []
    fitted = has_fitted(tables)
    for klass, stem, title in REWARD_PAIRS:
        pair = [axes[f"share_{key}_{stem}"] for key in ("no_swr", "swr")]
        draw_reward_pair(
            pair, tables, klass, title, stem, table=BY_SECOND, value=SHARE,
            styles=tuple(REWARD_STYLES), axis=(REWARD_AXIS[0], 4.0),
            cell_title="{kind}", even=even_class_share(tables, klass), flat=True,
        )  # fmt: skip
        if fitted:
            for ax, kind in zip(pair, KINDS, strict=True):
                draw_fitted_shares(
                    ax, tables, kind, "arrival",
                    [(klass, state) for state in REWARD_STYLES],
                    table=FITTED_BY_SECOND, value=SHARE, color=MODEL_COLOR,
                    styles=REWARD_STYLES, flat=True,
                )  # fmt: skip
        for ax in pair:
            shade_few_events(ax)
        cells += pair
    # one scale for the cells, to just above their means within the time
    # axis; an animal's line that leaves it is marked
    observed_axis(cells, HEADROOM)
    for ax in cells[1:]:
        ax.tick_params(labelleft=False)
    cells[0].set_ylabel(SHARE_LABEL)
    # the time axis named once, under the first pair (the key under the others)
    for ax in cells:
        ax.set_xlabel("")
    cells[0].set_xlabel("Time since arrival (s)")
    center_label(cells[0], cells[0], cells[1])
    right = cells[-1].get_position()
    handles = [
        Line2D([], [], color=REFERENCE_COLOR, ls=style, lw=MEAN_LW)
        for style in REWARD_STYLES.values()
    ]
    labels = ["Rewarded", "Unrewarded"]
    if fitted:
        handles.append(Line2D([], [], color=MODEL_COLOR, lw=MODEL_LW))
        labels.append("Model")
    fig = cells[0].figure
    below = mtransforms.ScaledTranslation(0, -KEY_BELOW_PT / 72, fig.dpi_scale_trans)
    cells[-1].legend(
        handles,
        labels,
        loc="upper right",
        bbox_to_anchor=(right.x1, right.y0),
        bbox_transform=fig.transFigure + below,
        ncol=len(handles),
        frameon=False,
        fontsize=SMALL_SIZE,
        handlelength=1.6,
        handletextpad=0.4,
        columnspacing=1.0,
        borderaxespad=0.0,
    )


#: How far (pt) below c's axes its states' key and its time label sit:
#: under the tick labels.
KEY_BELOW_PT = 12


def draw_reward_model(
    axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]
) -> None:
    """d's last cell: the model's reward effect on the arm of the current
    well at the events' times, a dot per animal (``rew_at_event_times``), on
    the curves' odds axis (``content_series_panels.CURVE_ODDS``; the curve by
    the time since arrival is the supplement's, S5l)."""
    ax = axes["reward_level"]
    draw_values(ax, tables, REWARD_AT_EVENT_TIMES, "per_raw_unit", JOINT)
    two_line_groups(ax)
    ratio_axis(ax, *CURVE_ODDS, REWARD_ODDS_LABEL)
    set_title(ax, "Reward, at the\nevents' times")


def draw_roles(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """d's first two cells: the current well's arm's and the previous well's
    arm's level against another well arm, No SWR, SWR and SWR over No SWR,
    on one odds axis labeled once (the curve of the current arm by the time
    since arrival is the supplement's, S5k)."""
    for name, estimand, title in (
        ("role_current", "role_current", SHARE_CLASSES["current"]),
        ("role_previous", "role_previous", SHARE_CLASSES["previous"]),
    ):
        ax = axes[name]
        draw_values(ax, tables, estimand, "per_raw_unit", JOINT)
        two_line_groups(ax)
        ratio_axis(ax, *CURVE_ODDS, "")
        set_title(ax, title)
    axes["role_current"].set_ylabel(ODDS_LABEL)
    axes["role_previous"].tick_params(labelleft=False)  # one y axis, labeled once


#: Panel g's x axis: its end (trials) and tick step. The cells run to 100
#: trials (``plain_shares.RECENCY_CELLS``); past 50 an animal has fewer rows
#: per cell and the lines are flat.
RECENCY_AXIS = (50.0, 10.0)


def draw_recency(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel g: the observed share on a visited other well arm, per arm, by
    the trials since its last visit, both kinds overlaid, on a linear axis
    (:data:`RECENCY_AXIS`), and the model's fitted share in the same cells,
    thin in a darker shade of each kind (the lead, 2026-12-03),
    when the run has it."""
    fitted = all(name in tables for name in FITTED_RECENCY_TABLES)
    for kind in KINDS:
        draw_recency_shares(ax, tables, kind)
        if fitted:
            draw_fitted_recency_shares(ax, tables, kind, model_shade(KINDS[kind]))
    linear_axis(ax, *RECENCY_AXIS, "Trials since the\narm's last visit")
    observed_axis([ax], HEADROOM)
    ax.set_ylabel("Share of content\non the arm")
    set_title(ax, "Another well arm")


#: d's leaving cell's title: the leaving contrast's two times, from where they are
#: named (``content_series_statistics.LEAVING_CONTRAST_TIMES_S``).
LEAVING_TITLE = "Last {:g} s vs\n{:g} s before leaving".format(
    *css.LEAVING_CONTRAST_TIMES_S
)


def draw_leaving_level(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """d's third cell, in the form of its role levels: the current arm's odds
    against another well arm in the last 0.25 s before leaving over the same
    odds 2 s before (``leaving_quarter_s_vs_2_s``, the model with every
    term, animal fits), No SWR, SWR and SWR over No SWR, a dot per animal
    and the mean with its interval, on the roles' odds axis (the lead, 2026-12-03:
    "add the panel")."""
    draw_values(ax, tables, css.LEAVING_CONTRAST, "per_raw_unit", JOINT)
    two_line_groups(ax)
    ratio_axis(ax, *CURVE_ODDS, "Odds ratio")
    set_title(ax, LEAVING_TITLE)


def draw_previous_event(
    axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]
) -> None:
    """Panel f: the model's odds ratio for an arm that held all of the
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
            "Odds ratio, arm of the\nprevious event",
        )  # fmt: skip
        set_title(ax, title)
    axes["previous_other"].set_ylabel("")
    axes["previous_other"].tick_params(labelleft=False)  # one y axis, labeled once


#: Panel e's x axis: its end (s) and tick step. Past 2 s each animal has 15 to
#: 45 pairs in a cell.
SUCCESSIVE_AXIS = (2.0, 0.5)


def draw_successive(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel e: the overlap of an event's content with the previous event of
    its kind in the visit, less chance (the overlap of pairs of events of
    different visits of the session at the same well), by the time from the
    previous event's end to this event's start
    (``content_series_checks.successive_overlap``), the two kinds overlaid, a
    thin line per animal and the mean, the dashed line at 0."""
    animals, summary = tables[SUCCESSIVE], tables[over_animals(SUCCESSIVE)]
    draw_kinds_over_cells(ax, animals, summary, "difference", "difference", SUCCESSIVE)
    ax.axhline(0, color=REFERENCE_COLOR, ls="--", lw=0.6)
    linear_axis(ax, *SUCCESSIVE_AXIS, "Time from the previous\nevent's end (s)")
    ax.set_ylabel("Content overlap with the\nprevious event, less chance")
    set_title(ax, "Successive events\nof a kind")


#: Panel h's entries, in their groups (:data:`HELDOUT_GROUP_ENDS`): each
#: label and the stored comparison it reads, one marker per animal and kind;
#: an entry whose comparison the summary does not hold with the series'
#: question is drawn empty, with its label
#: (``content_series_panels.stored_terms``): "Arms not visited recently"
#: (decision C12) in a run made before its group lost the uncertainty slope.
HELDOUT_ENTRIES = (
    ("Arm role", "C1 against C0"),
    ("Since arrival", "C2 against C1"),
    ("Until leaving", "C5 against C4"),
    ("Reward on this visit", "C4 against C2"),
    NOT_VISITED_RECENTLY,
    ("Value", "joint against joint without Q-value"),
    ("Reward history", "joint against joint without Q-history"),
    ("Slow changes", "joint against joint without the slow curves"),
    ("Previous event", "joint:prev against joint"),
    ("Event length", "joint:len against joint"),
)
#: The entries after which a group ends.
HELDOUT_GROUP_ENDS = (3, 7)
#: Panel h's axis: linear within 0.001 nats per event of zero (its tick
#: labels at the linear range's edges, -0.001 and 0.001, and at 0), log
#: beyond; its limits and ticks.
GAIN_LINEAR, GAIN_LIMITS = 0.001, (-0.01, 0.2)
GAIN_TICKS = (-0.01, -0.001, 0, 0.001, 0.01, 0.1)


def heldout_terms(summary: pd.DataFrame) -> tuple:
    """:data:`HELDOUT_ENTRIES` as ``draw_term_gains`` reads them: each
    comparison filled, an entry the summary does not hold empty
    (``content_series_panels.stored_terms``)."""
    return stored_terms(
        summary, tuple((label, ((c, False),)) for label, c in HELDOUT_ENTRIES)
    )


def draw_heldout(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel h: each entry's held-out gain, No SWR then SWR, a dot per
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
    """Every panel of :data:`LAYOUT`, from :func:`merged_share_tables`'
    tables."""
    draw_where(axes, tables)
    draw_classes(axes, tables)
    draw_reward_shares(axes, tables)
    draw_roles(axes, tables)
    draw_leaving_level(axes["leaving_level"], tables)
    draw_reward_model(axes, tables)
    draw_successive(axes["successive"], tables)
    draw_previous_event(axes, tables)
    draw_recency(axes["recency"], tables)
    draw_heldout(axes["heldout"], tables)


def panel_axes(fig: Figure, panel: str) -> Axes:
    """A cell's axes of a figure :func:`generate_figure` made."""
    return cell_axes(fig, LAYOUT, panel)


#: Each row's axes height (in), and the gap (in) after each row: six rows
#: in the page's height (``publication_style.MAX_FIGURE_SIZE_CM``); after a,
#: its two-line clock labels, b's bars and titles; after b, its labels and
#: c's pairs' titles over its cells' titles; after c, its key and d's
#: two-line titles; after d, its two-line group labels and e's titles;
#: after e, its two-line labels and h's title.
AXES_HEIGHT = 0.6
ROW_GAPS = {0: 0.7, 1: 0.86, 2: 0.56, 3: 0.58, 4: 0.56}
#: The rows' cells' relative widths: a clock since arrival (8 s) wider than
#: until leaving (3 s); a's legend in the empty cell at its end; c's six
#: cells; d's four model cells (three points each); e, f's two cells and g.
_CLOCK_WIDTHS = (1.45, 1.0)
ROW_WIDTHS = {
    0: _CLOCK_WIDTHS * 2 + (1.75,),
    1: _CLOCK_WIDTHS * 3,
    2: (1.0,) * 6,
    3: (1.0,) * 4,
    4: (1.25, 1.0, 1.0, 1.25),
}
#: The gaps between groups of cells (shares of a cell's width): a's two
#: kinds; b's classes; c's pairs; d's role levels and its other two cells
#: (room for their y labels); e and f close (room for f's y label), f and g
#: an ordinary panel gap (room for g's y label).
A_GAP, B_GAP, PAIRS_GAP = 0.45, 0.4, 0.6
D_GAP = 0.75
E_F_GAP, F_G_GAP = 0.85, 1.1
#: The gap between the two cells of each of c's pairs, and of a's and b's
#: pairs of clocks (a share of a cell's width): room between one cell's last
#: tick label and the next's first.
PAIR_INNER_GAP = 0.22


def generate_figure(tables: Mapping[str, pd.DataFrame]) -> Figure:
    """Draw the figure from :func:`read_inputs`'s tables (the shares read
    in merged first cells, :func:`merged_share_tables`), laid out by
    :data:`LAYOUT`, the kinds named above the panels, its letters placed and
    its placement checked.

    Raises
    ------
    ValueError
        If a text runs into another or a panel into another
        (``check_placement``), or a table lacks a line a panel draws.
    """
    rows, joined, close = LAYOUT, JOINED, CLOSE
    tables = merged_share_tables(tables)
    fig, axes = grid_figure(
        rows,
        axes_height=AXES_HEIGHT,
        column_gaps={0: A_GAP, 1: B_GAP, 2: PAIRS_GAP, 3: D_GAP},
        row_gaps=ROW_GAPS,
        pair_gaps={
            (_A_CELLS[-1], None): A_GAP,
            ("successive", _F_CELLS[0]): E_F_GAP,
            (_F_CELLS[-1], "recency"): F_G_GAP,
            **dict.fromkeys(
                (*_pairs(_A_CELLS), *_pairs(_B_CELLS), *_pairs(_C_CELLS)),
                PAIR_INNER_GAP,
            ),
        },
        cell_widths=ROW_WIDTHS,
        joined=close,
    )
    draw_panels(axes, tables)
    draw_kind_legend(fig, events_in_fits(tables["units"], JOINT))
    letter_panels(fig, axes, rows, joined=joined)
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
