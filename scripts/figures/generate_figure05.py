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

    a — the observed share of an event's content by the time since arrival,
        one cell per class: the current arm, the previous arm (the well of
        the trial before) and the well arms of the other two patches
        (summed: three or four arms, so not per arm); No SWR and SWR in each,
        each animal's mean over its events in a cell thin and the mean over
        the animals thick, at the cells where every animal has at least
        ``plain_shares.MIN_EVENTS`` events with the class
        (``observed_shares``, ``summarize_observed_shares``; the run's
        ``rates`` stage); one y axis for the panel. Every event, rewarded or
        not: on unrewarded visits few cells have that many events in every
        animal (at most three on either clock in the draft run), so the
        reward split is drawn in c, not here. The other well arm of the
        current patch is not drawn: it is the previous arm on most visits,
        so few cells have it in every animal.
    b — the same by the time until leaving.
    c — content-weighted rates (``content_weighted_rates``,
        ``summarize_content_weighted_rates``): events per at-risk second, by
        the time since arrival, in four cells: No SWR about the current arm,
        No SWR about the remote arms (every other arm), SWR about the current
        arm, SWR about the remote arms; rewarded (from the pump onset) solid
        and unrewarded dashed, a thin line per animal and the mean thick; the
        y axis from 0, one within a kind. In each cell of the clock a kind's
        two contents add up to Figure 4a, b's observed rate.
    d — the model's levels (``joint``, animal fits): the odds that an
        event's content is on the current arm (left) and on the previous arm
        (right), against another well arm (``role_current``,
        ``role_previous``; ``values``, ``values__over_animals__animal__joint``;
        an animal's level is the mean of its day copies), for No SWR, SWR and
        SWR over No SWR (``rate_series_panels.draw_values``; the groups named
        unrotated on two lines, ``content_series_panels.two_line_groups``).
    e — the model's clocks on the current arm (``clock_curves``, ``joint``):
        the time since arrival (left) and until leaving (right), each curve
        relative to its own mean, as Figure 4 draws its curves, but each
        kind's curve only over the span of that kind's cells in panel a or b
        (``content_series_panels.shares_span``: every animal with at least
        ``plain_shares.MIN_EVENTS`` events). Figure 4 has no such rule (its
        curves run over the whole axis); the span is the one panels a and b
        already use, so no threshold is new. Outside it the curves rest on
        few events and their bands widen without bound.
    f — event length: the observed share on the current arm by the event's
        length (``observed_shares`` on the length axis, every event), model
        free: the length-adjusted model's length terms (``joint:len``) have
        no stored reading. The previous arm's share by length, a second line
        per kind, was tried and left out: its names ran into panel g.
    g — the previous event of the visit (``joint:prev``): the odds of an arm
        that held all of the visit's previous event of the same kind (left)
        and of the other kind (right) against an arm that held none
        (``prev_self_arm``, ``prev_other_arm``, per raw unit;
        ``values__over_animals__animal__joint:prev``).
    h — prediction of held-out events, across the figure's width (the lead,
        2026-12-02: the cross validation lives in the main figure): each
        term's gain in nats per held-out event (5 folds of blocks of 5
        visits), No SWR then SWR, a dot per animal (the animal fit's gain,
        ``heldout/<settings>/summary/gains.parquet``) and the mean over the
        animals with its interval (``gain_summary.parquet``;
        ``rate_series_panels.draw_term_gains``). Open dots: the term alone,
        against its parent (the summary's rows of ``reading`` "step" for the
        base steps, "group" for the reward level and curve together, C4
        against C2, and "alone" for each question); filled dots: the term
        with every other term in the model (``reading`` "adjusted", joint
        against joint without the question; "group" for the previous event
        and the length, ``joint:prev`` and ``joint:len`` against
        ``joint``). The y axis is a symmetric log axis, linear within 0.001
        nats per event of zero (:data:`GAIN_LINEAR`; its tick labels at
        -0.001, 0 and 0.001, the linear range's edges), so a gain inside
        that range is drawn to scale and one beyond it compressed. The title
        says "partial held-out stage" when the summary is marked partial (a
        day unit not scored); the animal units drawn are every animal's.
        The recency and uncertainty panel, being decided, is not in the
        figure.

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
from continuum_swr_replay.runs.io import write_json  # noqa: E402
from continuum_swr_replay.runs.provenance import produced_by  # noqa: E402
from continuum_swr_replay.visualization.content_series_panels import (  # noqa: E402
    CONTENT_RATES,
    OBSERVED_SHARES,
    cell_time_axis,
    draw_content_rates,
    draw_observed_shares,
    events_in_fits,
    over_animals,
    shares_span,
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
    cell_axes,
    draw_both_kinds,
    draw_kind_legend,
    draw_term_gains,
    draw_values,
    figure_record,
    grid_figure,
    letter_panels,
    log_time_axis,
    ratio_axis,
    read_summaries,
    set_title,
    values_over_animals,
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
        "leaving_current",
        "leaving_previous",
        "leaving_leaf_other_patches",
    ),
    (
        "rates_no_swr_current",
        "rates_no_swr_remote",
        "rates_swr_current",
        "rates_swr_remote",
    ),
    ("role_current", "role_previous", "clock_arrival", "clock_leaving"),
    ("length", "previous_same", "previous_other"),
    ("heldout",),
)
"""The figure's rows, each its cells left to right; the panels are lettered
in reading order, the cells of :data:`JOINED` one panel. A panel is moved by
moving its cells here."""

JOINED = (
    LAYOUT[0][:3],
    LAYOUT[0][3:],
    LAYOUT[1],
    ("role_current", "role_previous"),
    ("clock_arrival", "clock_leaving"),
    ("previous_same", "previous_other"),
)
"""The cells that make one lettered panel."""

TABLES = (
    "units",
    "values",
    values_over_animals(JOINT),
    values_over_animals(PREVIOUS_EVENT),
    "clock_curves",
    curve_over_animals("clock_curves"),
)
"""The summary tables of the run (``units`` for each kind's number of events)."""

RATE_TABLES = (
    OBSERVED_SHARES,
    over_animals(OBSERVED_SHARES),
    CONTENT_RATES,
    over_animals(CONTENT_RATES),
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

#: Panel f's length axis (s).
LENGTH_AXIS = (0.01, 0.5, [0.01, 0.03, 0.1, 0.3])
#: Panel e's odds ratio axis (limits and ticks), as d's.
CLOCK_RATIO = (0.4, 4, [0.5, 1, 2, 4])


def read_inputs(
    run_dir: Path | None = None, rates_dir: Path | None = None
) -> dict[str, pd.DataFrame]:
    """The summary tables :data:`TABLES` of the run ``run_dir`` (by default
    the pinned run, ``paths.content_series_root() / paths.CONTENT_SERIES_RUN``),
    :data:`RATE_TABLES` from ``rates_dir``'s ``summaries/`` (by default the
    same run) and the run's held-out gains and their summary
    (:func:`heldout_dir`; a partial stage is drawn and named so)."""
    if run_dir is None:
        run_dir = paths.content_series_root() / paths.CONTENT_SERIES_RUN
    folder = heldout_dir(run_dir) / "summary"
    return (
        read_summaries(run_dir, TABLES)
        | read_summaries(rates_dir or run_dir, RATE_TABLES)
        | {
            HELDOUT_GAINS: pd.read_parquet(folder / "gains.parquet"),
            HELDOUT_SUMMARY: pd.read_parquet(folder / "gain_summary.parquet"),
        }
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
) -> None:
    """Panel a (``axis`` ``"arrival"``) or b (``"leaving"``): one cell per
    class of :data:`SHARE_CLASSES`, both kinds overlaid in their colors,
    each cell's x axis over its drawn cells, one y axis from 0 for the
    panel."""
    label = "Time since arrival (s)" if axis == "arrival" else "Time until leaving (s)"
    cells = []
    for klass, title in SHARE_CLASSES.items():
        ax = axes[f"{axis}_{klass}"]
        spans = [
            draw_observed_shares(ax, tables, kind, axis, [(klass, "all")], tinted=False)
            for kind in KINDS
        ]
        span = (min(s[0] for s in spans), max(s[1] for s in spans))
        cell_time_axis(ax, span, label, invert=axis == "leaving")
        set_title(ax, title)
        cells.append(ax)
    share_axis(cells)
    cells[0].set_ylabel("Share of content")
    for ax in cells[1:]:
        ax.tick_params(labelleft=False)
    # the clock named once, under the panel's middle cell
    for ax in (cells[0], cells[2]):
        ax.set_xlabel("")


def draw_rates(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel c: four cells, each kind's content-weighted rate about the
    current arm and about the remote arms, rewarded and unrewarded, by the
    time since arrival over the drawn cells; one y axis from 0 within a kind;
    the states named in the first cell."""
    for kind, stem in zip(KINDS, ("no_swr", "swr"), strict=True):
        cells = []
        for content, name in (("current", "current arm"), ("remote", "remote arms")):
            ax = axes[f"rates_{stem}_{content}"]
            span = draw_content_rates(
                ax, tables, kind, "arrival", "two_way",
                [(content, state) for state in RATE_STATES], tinted=False,
            )  # fmt: skip
            cell_time_axis(ax, span, "Time since arrival (s)")
            set_title(ax, f"{kind}, {name}")
            cells.append(ax)
        share_axis(cells)
        cells[1].tick_params(labelleft=False)
    axes["rates_no_swr_current"].set_ylabel("Events per second")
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


def draw_clocks(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel e: the current arm's arrival and leaving curves, each kind's
    drawn only over the span of its kind's cells in panel a or b
    (``content_series_panels.shares_span``)."""
    for name, clock, axis, label in (
        ("clock_arrival", cs.ARRIVAL, "arrival", "Time since arrival (s)"),
        ("clock_leaving", cs.LEAVING, "leaving", "Time until leaving (s)"),
    ):  # fmt: skip
        ax = axes[name]
        spans = {kind: shares_span(tables, kind, axis) for kind in KINDS}
        draw_both_kinds(ax, tables, "clock_curves", "point", x_ranges=spans, axis=clock)
        low = min(span[0] for span in spans.values())
        high = max(span[1] for span in spans.values())
        cell_time_axis(ax, (low, high), label, invert=clock == cs.LEAVING)
        ratio_axis(ax, *CLOCK_RATIO, "Odds ratio,\ncurrent arm")
        set_title(ax, "Current arm, model")
    axes["clock_leaving"].set_ylabel("")


def draw_length(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel f: the observed share on the current arm by the event's length,
    each kind, model-free. (The previous arm's share, a second line per kind,
    was tried and dropped: its names at the lines' ends run into panel g.)"""
    for kind in KINDS:
        draw_observed_shares(ax, tables, kind, "length", [("current", "all")])
    log_time_axis(ax, *LENGTH_AXIS, "Event length (s)")
    share_axis([ax])
    ax.set_ylabel("Share of content\non the current arm")


def draw_previous_event(
    axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]
) -> None:
    """Panel g: an arm that held the visit's previous event, of the same
    kind and of the other kind (``joint:prev``)."""
    for name, estimand, title in (
        ("previous_same", cs.PREV_SELF, "After the same kind"),
        ("previous_other", cs.PREV_OTHER, "After the other kind"),
    ):
        ax = axes[name]
        draw_values(ax, tables, estimand, "per_raw_unit", PREVIOUS_EVENT)
        two_line_groups(ax)
        ratio_axis(ax, 0.4, 2.5, [0.5, 1, 2], "Odds ratio, arm with\nall vs none of it")
        set_title(ax, title)
    axes["previous_other"].set_ylabel("")


#: Panel h's terms: each label and its comparisons, each with whether its
#: dots are open: open, the term alone against its parent (the gain
#: summary's ``reading`` "step", "alone" or "group" against a smaller model);
#: filled, the term with every other term of the model (``reading``
#: "adjusted", or "group" against ``joint``).
HELDOUT_TERMS = (
    ("Arm role", (("C1 against C0", True),)),
    ("Since arrival", (("C2 against C1", True),)),
    ("Reward, this visit", (("C4 against C2", True),)),
    ("Until leaving", (("C5 against C4", True),)),
    ("Familiarity", (("C6 against C5", True),)),
    *(
        (
            label,
            (
                (f"{q} against {parent}", True),
                (f"joint against joint without {q}", False),
            ),
        )
        for label, q, parent in (
            ("Reward history", "Q-history", "C6"),
            ("Value", "Q-value", "C6"),
            ("Recency", "Q-recency", "C6"),
            ("Drift", "Q-drift", "C6"),
            ("Uncertainty", "Q-uncertainty", "Q-drift"),
            ("Patch switch", "Q-patch-switch", "C6"),
            ("Rule change", "Q-rule-change", "C6"),
        )
    ),
    ("Previous event", (("joint:prev against joint", False),)),
    ("Event length", (("joint:len against joint", False),)),
)
#: Panel h's axis: linear within 0.001 nats per event of zero (its tick
#: labels at the linear range's edges, -0.001 and 0.001, and at 0), log
#: beyond; its limits and ticks.
GAIN_LINEAR, GAIN_LIMITS = 0.001, (-0.01, 0.2)
GAIN_TICKS = (-0.01, -0.001, 0, 0.001, 0.01, 0.1)
#: Panel h's tables.
HELDOUT_GAINS, HELDOUT_SUMMARY = "heldout_gains", "heldout_gain_summary"


def heldout_dir(run_dir: Path) -> Path:
    """The run's one held-out settings folder (``heldout/<settings>``).

    Raises
    ------
    FileNotFoundError
        If the run has no held-out stage, or more than one setting.
    """
    folders = sorted(p for p in (Path(run_dir) / "heldout").glob("*") if p.is_dir())
    if len(folders) != 1:
        raise FileNotFoundError(
            f"The run {Path(run_dir).name!r} has {len(folders)} held-out settings "
            f"({[p.name for p in folders]}); panel h reads one."
        )
    return folders[0]


def draw_heldout(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel h: each term's held-out gain, alone (open) and with every other
    term (filled), No SWR then SWR, a dot per animal and the mean over the
    animals with its interval (``rate_series_panels.draw_term_gains``), the
    two readings named in a key."""
    gains, summary = tables[HELDOUT_GAINS], tables[HELDOUT_SUMMARY]
    gains = gains[gains["fit_by"] == BY_ANIMAL]
    summary = summary[summary["fit_by"] == BY_ANIMAL]
    (planned,) = gains["animals_planned"].unique()
    draw_term_gains(
        ax, gains, summary, HELDOUT_TERMS, planned.split(","),
        linear=GAIN_LINEAR, limits=GAIN_LIMITS, ticks=GAIN_TICKS,
    )  # fmt: skip
    ax.set_ylabel("Held-out gain\n(nats per event)")
    handles = [
        Line2D([], [], ls="none", marker="o", ms=3, mfc="none", mec=REFERENCE_COLOR),
        Line2D([], [], ls="none", marker="o", ms=3, mfc=REFERENCE_COLOR, mew=0),
    ]
    # the key above the axes at the right, the title at the left: neither
    # over the dots
    ax.legend(
        handles, ["Alone (against its parent)", "With every other term"],
        loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False,
        fontsize=SMALL_SIZE, ncol=2, handletextpad=0.2, columnspacing=1.0,
        borderaxespad=0.1,
    )  # fmt: skip
    partial = " (partial held-out stage)" if summary["partial"].any() else ""
    ax.set_title(
        "Prediction of held-out events" + partial, fontsize=SMALL_SIZE, pad=3,
        loc="left",
    )  # fmt: skip


def draw_panels(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Every panel of :data:`LAYOUT`."""
    draw_shares(axes, tables, "arrival")
    draw_shares(axes, tables, "leaving")
    # a and b share one y axis, labeled at the first cell only
    cells = [axes[name] for name in LAYOUT[0]]
    share_axis(cells)
    for ax in cells[1:]:
        ax.set_ylabel("")
        ax.tick_params(labelleft=False)
    draw_rates(axes, tables)
    draw_roles(axes, tables)
    draw_clocks(axes, tables)
    draw_length(axes["length"], tables)
    draw_previous_event(axes, tables)
    draw_heldout(axes["heldout"], tables)


def panel_axes(fig: Figure, panel: str) -> Axes:
    """A cell's axes of a figure :func:`generate_figure` made."""
    return cell_axes(fig, LAYOUT, panel)


#: Each row's axes height and the gap between rows (in): four rows fill the
#: page, the gaps room for a two-line tick label, an x label and a title.
AXES_HEIGHT, ROW_GAP = 0.9, 0.6
#: The first row's gap between its cells (a share of a cell's width): its six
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
        LAYOUT, axes_height=AXES_HEIGHT, row_gap=ROW_GAP, column_gaps={0: SHARES_GAP}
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
