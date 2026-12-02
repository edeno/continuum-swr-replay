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
tell the classes apart). Every time axis runs over the cells drawn on it
(``content_series_panels.cell_time_axis``). Nothing is fitted or computed
here. The figure refuses a run, or a ``rates`` table, that was not read whole
(``rate_series_panels.read_summaries``).

One question per panel, in the lead's order (2026-12-02, "do your figure
panel order"):

    a — more SWR events after reward: about what? Content-weighted rates
        (``content_weighted_rates``, ``summarize_content_weighted_rates``):
        events per at-risk second weighted by each event's share of content,
        by the time since arrival, in four cells: No SWR about the current
        arm, No SWR about the remote arms (every other arm), SWR about the
        current arm, SWR about the remote arms; rewarded (from the pump
        onset) solid and unrewarded dashed, a thin line per animal and the
        mean thick. One log y axis for the four cells (equal ratios are equal
        heights: reward raising SWR content about the current arm and about
        the remote arms by a similar factor reads as a similar gap) from
        :data:`RATE_FLOOR`; a cell whose mean is zero has no point on it,
        and each kind's x axis starts at the first cell where one of its
        means reaches the floor. In each cell of the clock a kind's two
        contents add up to Figure 4a, b's observed rate. The four cells share
        one x range, from the first cell where either kind has a positive
        mean. Under each cell, a strip of its kind's at-risk seconds in each
        cell and reward state in the animal with the least (each animal's
        stored ``at_risk_s``), the rule's minimum
        (``plain_rates.MIN_AT_RISK_S``) dotted
        (``rate_series_panels.count_strip``): a line ends where its step
        falls below the dotted line.
    b — the observed share of an event's content by the time since arrival,
        one cell per class: the current arm, the previous arm (the well of
        the trial before) and the well arms of the other two patches
        (summed: three or four arms, so not per arm); the three do not sum
        to one (the trunks and the same patch's other well arm are not
        shown). No SWR and SWR in each, each animal's mean over its events in
        a cell thin and the mean over the animals thick, at the cells where
        every animal has at least ``plain_shares.MIN_EVENTS`` events with the
        class (``observed_shares``, ``summarize_observed_shares``; the run's
        ``rates`` stage; the rule of Figure 4a, b); b and c share one y axis
        and each panel's cells one x axis, over every cell where each animal
        has an event of either kind. Under each cell, a strip of its class's
        events (``events_with_<class>``) in the animal with the fewest, the
        rule's minimum dotted (``rate_series_panels.count_strip``; b's and
        c's strips on one scale): a line ends where its step falls below the
        dotted line, and the strip runs on where no line is drawn. Every
        event, rewarded or not: on unrewarded visits few cells have enough
        events in every animal, so the reward split is a's. The other well
        arm of the current patch is not drawn: it is the previous arm on most
        visits, so few cells have it in every animal.
    c — the same by the time until leaving, the poke-out at the right
        ("leaves"). The SWR lines stop farther from the poke-out than the No
        SWR lines: few SWR events start in the last half second (the strip),
        so the every-animal rule leaves those cells without a SWR share. The
        rule is kept; the panel's x axis runs to the last cell where every
        animal has an event of either kind, so the strips show where and
        why each line ends.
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
        well's last visit, in the recency curve's cells
        (``plain_shares.observed_recency_shares``,
        ``summarize_observed_recency_shares``: at least
        ``plain_shares.MIN_EVENTS`` rows per animal in a cell), both kinds
        overlaid, a thin line per animal and the mean thick, on a log axis;
        under it a strip of the rows (an event and an arm) of each kind in
        each cell in the animal with the fewest, the rule's minimum dotted.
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
import matplotlib.ticker as mticker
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
    MIN_EVENTS,
)
from continuum_swr_replay.analysis.replay_models.rate.plain_rates import (  # noqa: E402
    MIN_AT_RISK_S,
)
from continuum_swr_replay.runs.io import write_json  # noqa: E402
from continuum_swr_replay.runs.provenance import produced_by  # noqa: E402
from continuum_swr_replay.visualization.content_series_panels import (  # noqa: E402
    CONTENT_RATES,
    HELDOUT_GAINS,
    HELDOUT_SUMMARY,
    NOT_VISITED_RECENTLY,
    OBSERVED_SHARES,
    RECENCY_SHARES,
    STATE_STYLES,
    cell_time_axis,
    count_lines,
    draw_content_rates,
    draw_observed_shares,
    draw_recency_shares,
    events_in_fits,
    not_visited_recently,
    over_animals,
    read_heldout,
    summaries_record,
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
    STRIP_LABEL_PAD,
    STRIP_ROOM,
    cell_axes,
    count_strip,
    draw_kind_legend,
    draw_term_gains,
    draw_values,
    figure_record,
    grid_figure,
    letter_panels,
    match_strips,
    ratio_axis,
    read_summaries,
    set_title,
    values_over_animals,
)

figure_utilities.set_figure_defaults(context="paper")
set_publication_style()

PREVIOUS_EVENT = "joint:prev"
"""The alternative full model with the previous event's columns (g)."""

LAYOUT = (
    (
        "rates_no_swr_current",
        "rates_no_swr_remote",
        "rates_swr_current",
        "rates_swr_remote",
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
    ("previous_same", "previous_other"),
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
    CONTENT_RATES,
    over_animals(CONTENT_RATES),
    RECENCY_SHARES,
    over_animals(RECENCY_SHARES),
)
"""The ``rates`` stage's summary tables (``--rates-dir``)."""

#: Panels a and b's classes, each over every event, one to a cell, and the
#: cells' titles.
SHARE_CLASSES = {
    "current": "Current arm",
    "previous": "Previous arm",
    "leaf_other_patches": "Well arms,\nother patches",
}

#: Panel c's states.
RATE_STATES = ("rewarded", "unrewarded")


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


#: The count rules' minimums and their strips' labels: the events of a
#: share (``plain_shares.MIN_EVENTS``), the at-risk seconds of a rate
#: (``plain_rates.MIN_AT_RISK_S``).
#: The strips' y labels, short to fit their height: the count in the animal
#: with the fewest (the docstring and the caption say so in full).
EVENTS_LABEL = ROWS_LABEL = "Fewest"
AT_RISK_LABEL = "Least (s)"


def draw_shares(
    axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame], axis: str
) -> list[Axes]:
    """Panel b (``axis`` ``"arrival"``) or c (``"leaving"``): one cell per
    class of :data:`SHARE_CLASSES`, both kinds overlaid in their colors, the
    cells on one x axis over every cell with an event of either kind (the
    lines drawn where every animal has ``MIN_EVENTS`` events with the
    class), and under each cell, its class's events in the animal with the
    fewest, with the rule's minimum dotted (``rate_series_panels.count_strip``;
    the strips returned)."""
    label = "Time since arrival (s)" if axis == "arrival" else "Time until leaving (s)"
    # the cells where every animal has an event of the kind (either kind):
    # the strips show them, the lines where every animal has MIN_EVENTS
    animals = tables[OBSERVED_SHARES]
    animals = animals[
        (animals["axis"] == axis)
        & (animals["state"] == "all")
        & np.isfinite(animals["point"].to_numpy(dtype=float))
    ]
    fewest = animals.groupby(["kind", "cell"]).agg(
        events=("events", "min"), point=("point", "first"),
        cell_start_s=("cell_start_s", "first"), cell_end_s=("cell_end_s", "first"),
    )  # fmt: skip
    cells, spans = [], [cell_span(fewest[fewest["events"] > 0])]
    for klass, title in SHARE_CLASSES.items():
        ax = axes[f"{axis}_{klass}"]
        spans += [
            draw_observed_shares(ax, tables, kind, axis, [(klass, "all")], tinted=False)
            for kind in KINDS
        ]
        set_title(ax, title)
        cells.append(ax)
    span = (min(s[0] for s in spans), max(s[1] for s in spans))
    for ax in cells:
        cell_time_axis(ax, span, label, invert=axis == "leaving")
    share_axis(cells)
    cells[0].set_ylabel("Share of content")
    for ax in cells[1:]:
        ax.tick_params(labelleft=False)
    # the clock named once, under the panel's middle cell, below the strips
    for ax in (cells[0], cells[2]):
        ax.set_xlabel("")
    strips = [
        count_strip(
            ax,
            count_lines(
                tables[OBSERVED_SHARES], f"events_with_{klass}", axis=axis, state="all"
            ),
            EVENTS_LABEL,
            MIN_EVENTS,
            f"{MIN_EVENTS}",
        )  # fmt: skip
        for ax, klass in zip(cells, SHARE_CLASSES, strict=True)
    ]
    if axis == "leaving":
        # the reversed axis: the poke-out is at the right
        cells[2].annotate(
            "leaves \u2192", (1.0, 0.0), xycoords="axes fraction",
            xytext=(0, -STRIP_LABEL_PAD - 9), textcoords="offset points",
            ha="right", va="top", fontsize=SMALL_SIZE, color=REFERENCE_COLOR,
        )  # fmt: skip
    return strips


def cell_span(rows: pd.DataFrame) -> tuple[float, float]:
    """The span (s) of a summary's cells ``rows``: the first one's start (its
    point, if it starts at 0) to the last one's end."""
    first = rows.loc[rows["cell_start_s"].idxmin()]
    start = first["cell_start_s"] if first["cell_start_s"] > 0 else first["point"]
    return float(start), float(rows["cell_end_s"].max())


#: Panel a's log y axis: its lower limit (events per second). A cell whose
#: mean rate is below it before the rise after arrival is left off the x
#: axis.
RATE_FLOOR = 0.01
#: Panel a's room above its highest line (a factor on the log axis), for the
#: key.
RATE_HEADROOM = 2.0


def draw_rates(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel a: four cells, each kind's content-weighted rate about the
    current arm and about the remote arms, rewarded and unrewarded, by the
    time since arrival, on one log y axis for the four cells (equal ratios
    are equal heights) from :data:`RATE_FLOOR`; each kind's x axis from the
    first cell where one of its means reaches the floor; the states named in
    the first cell."""
    summary = tables[over_animals(CONTENT_RATES)]
    rows = summary[
        (summary["axis"] == "arrival")
        & (summary["grouping"] == "two_way")
        & summary["state"].isin(RATE_STATES)
        & (summary["estimate"] > 0)
    ]
    start = float(rows["cell_start_s"].min())
    cells, tops, spans = [], [], []
    for kind, stem in zip(KINDS, ("no_swr", "swr"), strict=True):
        for content, name in (("current", "current arm"), ("remote", "remote arms")):
            ax = axes[f"rates_{stem}_{content}"]
            spans.append(
                draw_content_rates(
                    ax, tables, kind, "arrival", "two_way",
                    [(content, state) for state in RATE_STATES], tinted=False,
                )
            )  # fmt: skip
            set_title(ax, f"{kind}, {name}")
            cells.append(ax)
            tops += [max(line.get_ydata()) for line in ax.lines]
    # one x range for the four cells, from the first cell where either kind
    # has a positive mean
    span = (max(start, min(s[0] for s in spans)), max(s[1] for s in spans))
    for ax in cells:
        cell_time_axis(ax, span, "Time since arrival (s)")
    for ax in cells:
        ax.set_yscale("log")
        ax.set_ylim(RATE_FLOOR, RATE_HEADROOM * max(tops))
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_locator(mticker.NullLocator())
    for ax in cells[1:]:
        ax.tick_params(labelleft=False)
    # under each cell, its kind's at-risk seconds in each cell and reward
    # state in the animal with the least, the rule's minimum dotted
    lines = count_lines(
        tables[CONTENT_RATES], "at_risk_s", STATE_STYLES, axis="arrival",
        grouping="two_way", content="current",
    )  # fmt: skip
    strips = [
        count_strip(
            axes[f"rates_{stem}_{content}"],
            [line for line in lines if line[4].startswith(f"{kind}|")],
            AT_RISK_LABEL,
            MIN_AT_RISK_S,
            f"{MIN_AT_RISK_S:g} s",
        )  # fmt: skip
        for kind, stem in zip(KINDS, ("no_swr", "swr"), strict=True)
        for content in ("current", "remote")
    ]
    match_strips(strips)
    axes["rates_no_swr_current"].set_ylabel(
        "Events per second,\nweighted by content share", fontsize=SMALL_SIZE
    )
    handles = [
        Line2D([], [], color=REFERENCE_COLOR, ls=style, lw=MEAN_LW)
        for style in ("-", "--")
    ]
    axes["rates_no_swr_current"].legend(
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


def draw_recency(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel e: the observed share on a visited other well arm, per arm, by
    the trials since its last visit, both kinds overlaid, on a log axis over
    the drawn cells."""
    spans = [draw_recency_shares(ax, tables, kind) for kind in KINDS]
    span = (min(s[0] for s in spans), max(s[1] for s in spans))
    cell_time_axis(ax, span, "Trials since the arm's last visit")
    share_axis([ax])
    count_strip(
        ax, count_lines(tables[RECENCY_SHARES], "rows"), ROWS_LABEL, MIN_EVENTS,
        f"{MIN_EVENTS}",
    )  # fmt: skip
    ax.xaxis.labelpad = STRIP_LABEL_PAD + 2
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
    # b's and c's strips on one scale, labeled at b's first cell only
    match_strips(
        draw_shares(axes, tables, "arrival") + draw_shares(axes, tables, "leaving")
    )
    # b and c share one y axis, labeled at the first cell only
    cells = [axes[name] for name in LAYOUT[1]]
    share_axis(cells)
    for ax in cells[1:]:
        ax.set_ylabel("")
        ax.tick_params(labelleft=False)
    draw_rates(axes, tables)
    draw_roles(axes, tables)
    draw_recency(axes["recency"], tables)
    draw_previous_event(axes, tables)
    draw_heldout(axes["heldout"], tables)


def panel_axes(fig: Figure, panel: str) -> Axes:
    """A cell's axes of a figure :func:`generate_figure` made."""
    return cell_axes(fig, LAYOUT, panel)


#: Each row's axes height and the gap between rows (in): four rows fill the
#: page, the gaps room for a two-line tick label, an x label and a title.
AXES_HEIGHT, ROW_GAP = 0.62, 0.6
#: The second row's gap between its cells (a share of a cell's width): its six
#: cells share one y axis, labeled at the first only.
SHARES_GAP = 0.3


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
        column_gaps={1: SHARES_GAP},
        extra_gaps={0: STRIP_ROOM, 1: STRIP_ROOM, 2: STRIP_ROOM},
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
