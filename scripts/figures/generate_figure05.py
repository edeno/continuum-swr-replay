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

The panels follow six steps, the same as Figure 4's, so that the text reads
each figure left to right (the lead, 2026-12-02, "okay reorder"): across the
visit, the data then the model; reward, the data then the model; before
leaving; after a previous event; the longer history; the held-out summary.
The classes of arm, their titles the same in every panel
(:data:`SHARE_CLASSES`): the arm of the current well, the arm of the
previous well, the arms of wells in the other patches (``plain_shares``'s
``current``, ``previous``, ``leaf_other_patches``: the arms that lead to the
other two patches' wells, less the previous well's arm when it lies there,
so three or four arms). Content is on arms, the track segments that lead to
the wells. The classes shown do not sum to one: the trunk arms and the other
arm of the current patch are not shown.

    a — across the visit, the data: the observed share of an event's content
        per arm of each class (each event's share on the class divided by
        the class's arms for that event: the current arm 1, the previous arm
        1, the arms of wells in the other patches 3 or 4;
        ``share_per_arm_<class>``, the lead, 2026-12-03) by the time since
        arrival, 0 to 8 s, cells of 0.5 s (``observed_shares``,
        ``summarize_observed_shares``; every event, rewarded or not), the
        two kinds overlaid in each cell, a thin line per animal over its
        cells with a share and the mean thick; no threshold; the dashed line
        at the even share, 1/9 (content spread evenly over the nine arms),
        named once ("even"). a and e share one y axis, each labeled at its
        first cell.
    b — across the visit, the model (``joint``, animal fits): first the
        odds that an event's content is on the arm of the current well
        against another well arm by the time since arrival
        (``current_arm_clock_curves``, the level plus the clock's curve;
        each animal, the mean and its simultaneous band, as d's curve; a run
        without that table has the cell's axes, title and a note; the lead,
        2026-12-03), then the odds that content is on the arm of the current
        well and on the arm of the previous well against another well arm
        (``role_current``, ``role_previous``; an animal's level is the mean
        of its day copies), for No SWR, SWR and SWR over No SWR
        (``rate_series_panels.draw_values``; the groups on two lines,
        ``two_line_groups``), the three cells on one odds axis. The previous
        well's arm over the visit, the data (``plain_shares
        .previous_arm_ratio``), was panel c until the lead moved it to the
        supplement (S5e, 2026-12-03).
    c — reward, the data: for each class a pair of cells (No SWR, SWR), the
        observed share per arm (as a, its even share dashed) by the time
        since arrival, 0 to 8 s, rewarded (a
        rewarded visit from its pump onset on) solid and unrewarded (an
        omission) dashed on the same axes, a thin line per animal and the
        mean in both states; cells of 1 s (``observed_shares_by_second``,
        ``plain_shares.WIDE_ARRIVAL_CELL_S``: the unrewarded visits hold few
        events per 0.5 s cell); a cell where an animal has no event of the
        state is a gap in its line; one y axis for the six cells that holds
        every line (the scales the same). Nothing fitted. After about 2 s the
        unrewarded lines rest on the few unrewarded visits that last that
        long (an unrewarded visit's median length is under about 1 s).
    d — reward, the model: the reward effect on the arm of the current well
        (``joint``): the stored reward-effect curve (``reward_effect_curves``,
        ``rew:cur`` plus the curve) by the time since arrival, the two kinds
        overlaid (y limits fixed, a mean curve off the axis marked at its
        edge), and the effect at the events' times (``rew_at_event_times``,
        per raw unit), a dot per animal (the supplement's panel c before).
    e — before leaving: the observed share per arm by the time until
        leaving, 3 s to 0 (the poke-out at the right, "leaves"), cells of
        0.25 s, the classes, kinds and even share as a. In the last tenth of a second few events start, SWR
        events fewer than No SWR events, and the lines there swing widely.
    f — after a previous event, the data: the overlap of an event's content
        with the previous event of its kind in the visit (the sum over arms
        of the product of the two events' shares), less chance (the same
        overlap over pairs of events of different visits of the session at
        the same well: ``content_series_checks.event_dependence``'s
        reference), by the time from the previous event's end to this
        event's start in cells of 0.25 s, 0 to 2 s (past 2 s each animal has
        15 to 45 pairs per cell) (``content_series_checks.successive_overlap``),
        the two kinds overlaid, a thin line per animal and the mean, the
        dashed line at 0.
    g — after a previous event, the model (``joint:prev``): the odds ratio for an arm
        that held all of the visit's previous event's content against an
        arm that held none of it, for the previous event of the same kind
        (left) and of the other kind (right) (``prev_self_arm``,
        ``prev_other_arm``, per raw unit;
        ``values__over_animals__animal__joint:prev``).
    h — the longer history, nothing fitted: the share of an event's content
        on one other leaf arm whose well was visited before (the lead's
        decision C11: visited arms only), by the trials since that well's
        last visit, 0 to 50 trials, in cells of 5 trials
        (``plain_shares.observed_recency_shares``,
        ``summarize_observed_recency_shares``: no threshold), both kinds
        overlaid, a thin line per animal and the mean thick.
    i — prediction of held-out events, across the figure's width (the lead,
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
second draft's e and f) are the supplement's f and g.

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
from typing import NamedTuple

import matplotlib.pyplot as plt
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
from continuum_swr_replay.analysis.replay_models.series_readings import (  # noqa: E402
    REWARD_AT_EVENT_TIMES,
)
from continuum_swr_replay.runs.io import write_json  # noqa: E402
from continuum_swr_replay.runs.provenance import produced_by  # noqa: E402
from continuum_swr_replay.visualization.content_series_panels import (  # noqa: E402
    HELDOUT_GAINS,
    HELDOUT_SUMMARY,
    NOT_VISITED_RECENTLY,
    OBSERVED_SHARES,
    RECENCY_SHARES,
    draw_even_share,
    draw_kinds_over_cells,
    draw_observed_shares,
    draw_recency_shares,
    draw_reward_pair,
    events_in_fits,
    over_animals,
    read_heldout,
    stored_terms,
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
    SUMMARIES,
    cell_axes,
    draw_both_kinds,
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
from continuum_swr_replay.visualization.rate_series_panels import (  # noqa: E402
    over_animals as curve_over_animals,
)

figure_utilities.set_figure_defaults(context="paper")
set_publication_style()

PREVIOUS_EVENT = "joint:prev"
"""The alternative full model with the previous event's columns (g)."""

LAYOUT = (
    (
        "arrival_current",
        "arrival_previous",
        "arrival_leaf_other_patches",
        "current_curve",
        "role_current",
        "role_previous",
    ),
    (
        "share_no_swr_current",
        "share_swr_current",
        "share_no_swr_previous",
        "share_swr_previous",
        "share_no_swr_other",
        "share_swr_other",
    ),
    (
        "reward_curve",
        "reward_level",
        "leaving_current",
        "leaving_previous",
        "leaving_leaf_other_patches",
    ),
    ("successive", "previous_same", "previous_other", "recency"),
    ("heldout",),
)
"""The figure's rows, each its cells left to right, in the order of the six
steps of Figure 4 (across the visit, the data then the model; reward, the
data then the model; before leaving; after a previous event; the longer
history; the held-out summary; the lead, 2026-12-02); the panels are
lettered in reading order, the cells of :data:`JOINED` one panel."""

JOINED = (
    LAYOUT[0][:3],
    LAYOUT[0][3:6],
    LAYOUT[1],
    LAYOUT[2][:2],
    LAYOUT[2][2:],
    LAYOUT[3][1:3],
)
"""The cells that make one lettered panel."""

CLOSE = (
    LAYOUT[0][:3],
    LAYOUT[0][3:6],
    LAYOUT[1][:2],
    LAYOUT[1][2:4],
    LAYOUT[1][4:],
    LAYOUT[2][:2],
    LAYOUT[2][2:],
    LAYOUT[3][1:3],
)
"""The cells that sit close on one y axis (``rate_series_panels.JOINED_GAP``):
each panel's (b's curve and its two level cells on the curve's odds axis,
d's curve and its dots on theirs), c's three pairs apart."""

#: The reward row's layouts, for the lead to choose from (2026-12-03: "Can
#: we do the same data and model pairing as the first row?"): ``"present"``,
#: the layout of :data:`LAYOUT` (c's six cells on their own row, d beside e);
#: ``"A"``, c's six cells narrower with d beside them, e beside f on the row
#: below, g and h on the next; ``"B"``, c's current-arm and other-patches
#: pairs with d beside them (the previous well's arm's pair is the
#: supplement's, ``generate_supp_figure05.py --reward-row B``), the rows
#: below as in ``"A"``. The letters are those of the reading order in each.
REWARD_ROWS = ("present", "A", "B")
#: The layout drawn (:data:`REWARD_ROWS`; ``--reward-row``): the present one
#: until the lead chooses.
REWARD_ROW = "present"

_C_CELLS = {
    stem: (f"share_no_swr_{stem}", f"share_swr_{stem}")
    for stem in ("current", "previous", "other")
}
_D_CELLS = ("reward_curve", "reward_level")
_E_CELLS = ("leaving_current", "leaving_previous", "leaving_leaf_other_patches")
_G_CELLS = ("previous_same", "previous_other")


class Layout(NamedTuple):
    """One layout of the figure: its rows (as :data:`LAYOUT`), the cells of
    each lettered panel (:data:`JOINED`), the cells that sit close
    (:data:`CLOSE`), the reward data's pairs (:data:`REWARD_PAIRS`) and
    ``grid_figure``'s other settings."""

    rows: tuple
    joined: tuple
    close: tuple
    pairs: tuple
    grid: dict


def figure_layout(reward_row: str = REWARD_ROW) -> Layout:
    """The layout of ``reward_row`` (:data:`REWARD_ROWS`).

    Raises
    ------
    ValueError
        If ``reward_row`` is not one of :data:`REWARD_ROWS`.
    """
    if reward_row not in REWARD_ROWS:
        raise ValueError(f"reward_row must be one of {REWARD_ROWS}: {reward_row!r}")
    first_gap = {("arrival_leaf_other_patches", "current_curve"): A_B_GAP}
    if reward_row == "present":
        return Layout(
            LAYOUT, JOINED, CLOSE, REWARD_PAIRS,
            {
                "column_gaps": {0: PANELS_GAP, 1: PAIRS_GAP, 3: PANELS_GAP},
                "row_gaps": {0: ROW_GAP + PAIR_TITLES_IN},
                "pair_gaps": first_gap,
                "cell_widths": {0: FIRST_ROW_WIDTHS},
            },
        )  # fmt: skip
    stems = ("current", "previous", "other") if reward_row == "A" else (
        "current", "other"
    )  # fmt: skip
    c_cells = tuple(cell for stem in stems for cell in _C_CELLS[stem])
    rows = (
        LAYOUT[0],
        (*c_cells, *_D_CELLS),
        (*_E_CELLS, "successive"),
        (*_G_CELLS, "recency"),
        ("heldout",),
    )
    pairs = tuple(p for p in REWARD_PAIRS if p[1] in stems)
    widths = REWARD_ROW_WIDTHS[reward_row]
    return Layout(
        rows,
        (LAYOUT[0][:3], LAYOUT[0][3:6], c_cells, _D_CELLS, _E_CELLS, _G_CELLS),
        (
            LAYOUT[0][:3], LAYOUT[0][3:6],
            *(_C_CELLS[stem] for stem in stems),
            _D_CELLS, _E_CELLS, _G_CELLS,
        ),
        pairs,
        {
            "column_gaps": {0: PANELS_GAP, 1: PAIRS_GAP, 2: PANELS_GAP, 3: PANELS_GAP},
            "row_gaps": {0: ROW_GAP + PAIR_TITLES_IN},
            "pair_gaps": {**first_gap, (c_cells[-1], "reward_curve"): C_D_GAP},
            "cell_widths": {0: FIRST_ROW_WIDTHS, 1: widths},
        },
    )  # fmt: skip


#: Panel c's shares: the time since arrival in cells of 1 s (the rates
#: stage's ``observed_shares_by_second``).
BY_SECOND = "observed_shares_by_second"
#: Panel e's table (the rates stage's).
SUCCESSIVE = "successive_overlap"

TABLES = (
    "units",
    "values",
    values_over_animals(JOINT),
    "reward_effect_curves",
    curve_over_animals("reward_effect_curves"),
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


#: Panel b's curve: the model's odds that content is on the arm of the
#: current well against another well arm by a visit clock (the level plus
#: the clock's curve), each unit's and over the animals, and the column
#: naming the clock. A run made before it was stored has none: the cell is
#: drawn empty with a note.
CURRENT_ARM_CURVES, CLOCK = "current_arm_clock_curves", "axis"


def read_inputs(
    run_dir: Path | None = None, rates_dir: Path | None = None
) -> dict[str, pd.DataFrame]:
    """The summary tables :data:`TABLES` of the run ``run_dir`` (by default
    the pinned run, ``paths.content_series_root() / paths.CONTENT_SERIES_RUN``),
    :data:`CURRENT_ARM_CURVES` when the run has it, :data:`RATE_TABLES` from
    ``rates_dir``'s ``summaries/`` (by default the same run) and the run's
    held-out gains and their summary (``content_series_panels.read_heldout``;
    a partial stage is drawn and named so)."""
    if run_dir is None:
        run_dir = paths.content_series_root() / paths.CONTENT_SERIES_RUN
    curves = (CURRENT_ARM_CURVES, curve_over_animals(CURRENT_ARM_CURVES))
    stored = all(
        (Path(run_dir) / SUMMARIES / f"{name}.parquet").is_file() for name in curves
    )
    return (
        read_summaries(run_dir, (*TABLES, *(curves if stored else ())))
        | read_summaries(rates_dir or run_dir, RATE_TABLES)
        | read_heldout(run_dir)
    )


#: The room above the highest mean drawn on an observed panel's axis, as a
#: share of it (``rate_series_panels.observed_axis``).
HEADROOM = 1.05


def draw_shares(
    axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame], axis: str
) -> list[Axes]:
    """Panel a (``axis`` ``"arrival"``) or e (``"leaving"``): one cell per
    class of :data:`SHARE_CLASSES`, the share per arm (:data:`SHARE`), both
    kinds overlaid in their colors, on the clock's linear axis (no
    threshold: the lines run to the arrival and the leaving point), the even
    share dashed, named in a's middle cell; the cells returned."""
    cells = []
    for klass, title in SHARE_CLASSES.items():
        ax = axes[f"{axis}_{klass}"]
        for kind in KINDS:
            draw_observed_shares(
                ax, tables, kind, axis, [(klass, "all")], tinted=False, value=SHARE
            )
        # named once, in a's middle cell: its lines lie below the even share
        draw_even_share(ax, label=axis == "arrival" and len(cells) == 1)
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

#: The shares a, d and f draw: per arm of the class
#: (``plain_shares.observed_shares``' ``share_per_arm_<class>``), so that the
#: classes of one arm and of three or four compare on one scale, against the
#: even share (the lead, 2026-12-03).
SHARE = "share_per_arm"
#: The y label of a share per arm.
SHARE_LABEL = "Share of content\nper arm"

#: Panel c's reward states and their line styles (``plain_shares.STATES``:
#: rewarded from the pump onset on, an omission): the same axes for both.
REWARD_STYLES = {"rewarded": "-", "unrewarded": "--"}
#: Panel c's pairs of cells: the class of arm, its cells' stem and its title.
REWARD_PAIRS = (
    ("current", "current", SHARE_CLASSES["current"].replace("\n", " ")),
    ("previous", "previous", SHARE_CLASSES["previous"].replace("\n", " ")),
    ("leaf_other_patches", "other", SHARE_CLASSES["leaf_other_patches"]),
)
#: Panel c's time axis: its end (s) and tick step. Past 8 s an animal has a
#: few SWR events in a cell or none.
REWARD_AXIS = (8.0, 2.0)


def draw_reward_shares(
    axes: Mapping[str, Axes],
    tables: Mapping[str, pd.DataFrame],
    pairs: Sequence[tuple[str, str, str]] = REWARD_PAIRS,
    cell_title: str = "{kind} events",
    axis: tuple[float, float] = REWARD_AXIS,
) -> None:
    """Panel c: for each class of ``pairs`` (by default :data:`SHARE_CLASSES`,
    in a's order), a pair of cells (No SWR, SWR) close together under the
    class's title (``content_series_panels.draw_reward_pair``): the observed
    share of an event's content per arm of the class (:data:`SHARE`; the even
    share dashed) by the time since arrival in cells of 1 s
    (:data:`BY_SECOND`; the unrewarded visits hold few events per 0.5 s
    cell), rewarded solid and unrewarded dashed on the same axes, each
    animal thin (a gap where it has no share) and the mean thick, both
    states alike; one y axis from 0 for the cells that holds the means drawn
    within the time axis (an animal's line that leaves it marked), labeled
    at the first cell only; the states named once, in the SWR cell of the
    previous well's arm (its shares lie low), or of the other patches' arms
    when the previous well's arm is not drawn."""
    cells = []
    for klass, stem, title in pairs:
        pair = [axes[f"share_{key}_{stem}"] for key in ("no_swr", "swr")]
        draw_reward_pair(
            pair, tables, klass, title, stem, table=BY_SECOND, value=SHARE,
            styles=tuple(REWARD_STYLES), axis=axis, cell_title=cell_title,
        )  # fmt: skip
        cells += pair
    # one scale for the cells, to just above their means within the time
    # axis; an animal's line that leaves it is marked
    observed_axis(cells, HEADROOM)
    for ax in cells[1:]:
        ax.tick_params(labelleft=False)
    cells[0].set_ylabel(SHARE_LABEL)
    handles = [
        Line2D([], [], color=REFERENCE_COLOR, ls=style, lw=MEAN_LW)
        for style in REWARD_STYLES.values()
    ]
    stems = [stem for _, stem, _ in pairs]
    key_cell = "share_swr_previous" if "previous" in stems else "share_swr_other"
    axes[key_cell].legend(
        handles,
        ["Rewarded", "Unrewarded"],
        loc="upper left",
        frameon=False,
        fontsize=SMALL_SIZE,
        handlelength=1.6 if key_cell == "share_swr_previous" else 1.2,
        handletextpad=0.4,
        borderaxespad=0.2,
    )


def draw_reward_model(
    axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]
) -> None:
    """Panel d, in b's form: the model's reward effect on the arm of the
    current well, first the stored reward-effect curve by the time since
    arrival, the two kinds overlaid (as Figure 4 draws its curves: y limits
    fixed, a mean curve off the axis marked at its edge), then the effect
    at the events' times, a dot per animal (``rew_at_event_times``; the
    supplement's panel c before), the dots on the curve's odds axis, the y
    label once."""
    ax = axes["reward_curve"]
    draw_both_kinds(ax, tables, "reward_effect_curves", "time_since_arrival_s")
    visit_time_axis(ax, "arrival")
    ratio_axis(
        ax,
        0.25,
        4,
        [0.25, 0.5, 1, 2, 4],
        "Odds ratio\n(rewarded vs not)",
    )
    set_title(ax, "Reward, model:\narm of the current well")
    ax = axes["reward_level"]
    draw_values(ax, tables, REWARD_AT_EVENT_TIMES, "per_raw_unit", JOINT)
    two_line_groups(ax)
    ratio_axis(ax, 0.25, 4, [0.25, 0.5, 1, 2, 4], "")
    ax.tick_params(labelleft=False)  # the curve's y axis, labeled once
    set_title(ax, "At the\nevents' times")


#: Panel b's odds axis: the curve's limits and ticks, and the label, once.
CURVE_ODDS = (0.25, 4, [0.25, 0.5, 1, 2, 4])
ODDS_LABEL = "Odds ratio vs\nanother well arm"


def draw_current_curve(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel b's first cell: the model's odds that content is on the arm of
    the current well against another well arm by the time since arrival
    (:data:`CURRENT_ARM_CURVES` on the arrival clock; the model with every
    term, animal fits), both kinds overlaid, a thin line per animal, the
    mean and its simultaneous band (``draw_both_kinds``, as d's curve), on a
    log axis with the line at 1, a mean that leaves it marked at its edge;
    without the table (a run made before it was stored), the axes and the
    title with a note."""
    if CURRENT_ARM_CURVES in tables:
        draw_both_kinds(ax, tables, CURRENT_ARM_CURVES, "point", **{CLOCK: cs.ARRIVAL})
    else:
        ax.text(
            0.5, 0.8, "Not in\nthis run",
            transform=ax.transAxes, ha="center", va="center", fontsize=SMALL_SIZE,
            color=REFERENCE_COLOR, gid="not in this run",
        )  # fmt: skip
    visit_time_axis(ax, "arrival")
    ratio_axis(ax, *CURVE_ODDS, ODDS_LABEL)
    set_title(ax, "Model: current arm,\nover the visit")


def draw_roles(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel b: the curve of the current well's arm (:func:`draw_current_curve`),
    then the current well's arm's and the previous well's arm's level against
    another well arm, No SWR, SWR and SWR over No SWR, on their own y axis
    (the curve's labeled once, for the panel)."""
    draw_current_curve(axes["current_curve"], tables)
    for name, estimand, title in (
        ("role_current", "role_current", SHARE_CLASSES["current"]),
        ("role_previous", "role_previous", SHARE_CLASSES["previous"]),
    ):
        ax = axes[name]
        draw_values(ax, tables, estimand, "per_raw_unit", JOINT)
        two_line_groups(ax)
        # the curve's y axis, labeled once at the curve (the ranges are close)
        ratio_axis(ax, *CURVE_ODDS, "")
        ax.tick_params(labelleft=False)
        set_title(ax, title)
    axes["role_previous"].tick_params(labelleft=False)  # one y axis, labeled once


#: Panel h's x axis: its end (trials) and tick step. The cells run to 100
#: trials (``plain_shares.RECENCY_CELLS``); past 50 an animal has fewer rows
#: per cell and the lines are flat.
RECENCY_AXIS = (50.0, 10.0)


def draw_recency(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel h: the observed share on a visited other well arm, per arm, by
    the trials since its last visit, both kinds overlaid, on a linear axis
    (:data:`RECENCY_AXIS`)."""
    for kind in KINDS:
        draw_recency_shares(ax, tables, kind)
    linear_axis(ax, *RECENCY_AXIS, "Trials since the\narm's last visit")
    observed_axis([ax], HEADROOM)
    ax.set_ylabel("Share of content\non the arm")
    set_title(ax, "Another well arm")


def draw_previous_event(
    axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]
) -> None:
    """Panel g: the model's odds ratio for an arm that held all of the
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


#: Panel f's x axis: its end (s) and tick step. Past 2 s each animal has 15 to
#: 45 pairs in a cell.
SUCCESSIVE_AXIS = (2.0, 0.5)


def draw_successive(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel f: the overlap of an event's content with the previous event of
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


#: Panel i's entries, in their groups (:data:`HELDOUT_GROUP_ENDS`): each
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
#: Panel i's axis: linear within 0.001 nats per event of zero (its tick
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
    """Panel i: each entry's held-out gain, No SWR then SWR, a dot per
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


def draw_panels(
    axes: Mapping[str, Axes],
    tables: Mapping[str, pd.DataFrame],
    pairs: Sequence[tuple[str, str, str]] = REWARD_PAIRS,
    narrow: bool = False,
) -> None:
    """Every panel of a layout (:func:`figure_layout`), c's pairs ``pairs``;
    with ``narrow`` (variant A's narrow cells) c's cells name the kind alone
    and their time axis has a tick every 4 s."""
    cell_title = "{kind}" if narrow else "{kind} events"
    draw_shares(axes, tables, "arrival")
    draw_shares(axes, tables, "leaving")
    # a and e on one scale, each labeled at its first cell only
    a, e = ([axes[n] for n in names] for names in (LAYOUT[0][:3], _E_CELLS))
    observed_axis(a + e, HEADROOM)
    for ax in a[1:] + e[1:]:
        ax.set_ylabel("")
        ax.tick_params(labelleft=False)
    for ax in (a[0], e[0]):
        ax.set_ylabel(SHARE_LABEL)
    draw_reward_shares(
        axes,
        tables,
        pairs,
        cell_title,
        (REWARD_AXIS[0], 4.0) if narrow else REWARD_AXIS,
    )
    draw_reward_model(axes, tables)
    draw_roles(axes, tables)
    draw_recency(axes["recency"], tables)
    draw_successive(axes["successive"], tables)
    draw_previous_event(axes, tables)
    draw_heldout(axes["heldout"], tables)


def panel_axes(fig: Figure, panel: str, reward_row: str = REWARD_ROW) -> Axes:
    """A cell's axes of a figure :func:`generate_figure` made with
    ``reward_row``."""
    return cell_axes(fig, figure_layout(reward_row).rows, panel)


#: Each row's axes height and the gap between rows (in): five rows fill the
#: page, the gaps room for a two-line tick label, an x label, a title and c's
#: pairs' titles.
AXES_HEIGHT, ROW_GAP = 0.74, 0.72
#: The gap between the panels of the first row, a and b (a share of a cell's
#: width): a panel's cells sit close (``rate_series_panels.JOINED_GAP``), the
#: panels clearly apart, with room for b's y label.
PANELS_GAP = 0.9
#: The gap between a and b's curve (a share of a cell's width): room for
#: b's two-line y label and its tick labels.
A_B_GAP = 1.0
#: The first row's cells' relative widths: a's three clocks, b's curve and
#: its two level cells (three groups each).
FIRST_ROW_WIDTHS = (0.85, 0.85, 0.85, 1.0, 1.15, 1.15)
#: The room (in) the pair titles of d take above its cells' titles: added to
#: the gap above c's row, so the rows look evenly spaced.
PAIR_TITLES_IN = 0.2
#: Variants A and B (:data:`REWARD_ROWS`): the gap between c and d's curve
#: (a share of a cell's width; room for d's two-line y label and its ticks)
#: and the reward row's cells' relative widths (c's cells, d's curve and
#: its dots).
C_D_GAP = 1.0
REWARD_ROW_WIDTHS = {
    "A": (0.6,) * 6 + (1.05, 1.25),
    "B": (0.8,) * 4 + (1.1, 1.25),
}
#: The gap between c's three pairs (a share of a cell's width).
PAIRS_GAP = 0.6


def generate_figure(
    tables: Mapping[str, pd.DataFrame], reward_row: str = REWARD_ROW
) -> Figure:
    """Draw the figure from :func:`read_inputs`'s tables, laid out by
    :func:`figure_layout` (``reward_row``; :data:`LAYOUT` by default), the
    kinds named above the panels, its letters placed and its placement
    checked.

    Raises
    ------
    ValueError
        If a text runs into another or a panel into another
        (``check_placement``), or a table lacks a line a panel draws.
    """
    layout = figure_layout(reward_row)
    fig, axes = grid_figure(
        layout.rows,
        axes_height=AXES_HEIGHT,
        row_gap=ROW_GAP,
        joined=layout.close,
        **layout.grid,
    )
    draw_panels(axes, tables, layout.pairs, narrow=reward_row == "A")
    if reward_row != "present":  # beside c, d's x label clears its dots' labels
        axes["reward_curve"].set_xlabel("Time since\narrival (s)")
    draw_kind_legend(fig, events_in_fits(tables["units"], JOINT))
    letter_panels(fig, axes, layout.rows, joined=layout.joined)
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
    parser.add_argument(
        "--reward-row",
        choices=REWARD_ROWS,
        default=REWARD_ROW,
        help="The reward row's layout (default: the present one).",
    )
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = args.run_dir or paths.content_series_root() / paths.CONTENT_SERIES_RUN
    rates_dir = args.rates_dir or run_dir
    fig = generate_figure(read_inputs(run_dir, rates_dir), args.reward_row)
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
