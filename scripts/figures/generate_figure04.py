#!/usr/bin/env python
"""Generate Figure 4: what the rate of SWR and No SWR events follows at the
wells, from the stored summaries of a rate series run (``docs/rate_series.md``).

Every panel is read from the model with every term (``joint``), fit per animal,
and drawn as a rate ratio on a log axis: No SWR and SWR events overlaid, a thin
line for each animal, the mean over the animals and its 95 % band over the
animals. Nothing is fitted here. The kinds are named once, above the panels,
with each kind's number of events in the series' rows (``plain_rates``).

    a — reward on this visit (rewarded over unrewarded): for No SWR, SWR, and
        SWR over No SWR (each animal's SWR value less its No SWR value), a dot
        per animal and the summary over the animals with its 95 % interval.
    b — the time course of a visit, by the time since arrival.
    c — before leaving, by the time until leaving, with the drop that the event
        rule alone gives (dashed; the mean over the animals of the centered
        drop, ``event_rule_drop.drop_over_animals``).
    d — reward on earlier visits, by visits back.
    e — over the session, by the visit number.
    f — after an event of the same kind, by the time since it.
    g — after an event of the other kind, by the time since it.
    h — the kind of the next event: the odds that an event is a SWR event (the
        kind model) after a No SWR event and after a SWR event.

The run is :data:`paths.RATE_SERIES_RUN`; the figure saves beside itself what
it read (``figure04.provenance.json``). The change of the time course with
reward, value, uncertainty, the rule change and the stay in a patch are the
supplement's (``generate_supp_figure04.py``).

Usage
-----
    python scripts/figures/generate_figure04.py
    python scripts/figures/generate_figure04.py --output-dir paper/figures/figure04
"""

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
from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr
from continuum_swr_replay.analysis.replay_models.rate.event_rule_drop import (
    drop_over_animals,
)
from continuum_swr_replay.runs.io import write_json
from continuum_swr_replay.runs.provenance import produced_by
from continuum_swr_replay.visualization.figure_utilities import save_figure
from continuum_swr_replay.visualization.palettes import REFERENCE_COLOR
from continuum_swr_replay.visualization.publication_style import (
    SMALL_SIZE,
    check_journal_limits,
    set_publication_style,
)
from continuum_swr_replay.visualization.rate_series_panels import (
    JOINT,
    KIND_MODEL,
    KINDS,
    cell_axes,
    draw_both_kinds,
    draw_curve,
    draw_kind_legend,
    draw_values,
    events_by_kind,
    figure_record,
    grid_figure,
    letter_panels,
    log_time_axis,
    name_kinds,
    over_animals,
    rate_ratio,
    ratio_axis,
    read_summaries,
    set_title,
    values_over_animals,
)

figure_utilities.set_figure_defaults(context="paper")
set_publication_style()

LAYOUT = (
    ("reward", "arrival", "leaving", "reward_history"),
    ("drift", "same_kind", "other_kind", "next_kind"),
)
"""The figure's rows, each its panels left to right; the panels are lettered
in reading order. A panel is added by naming it in a row and in :data:`DRAW`."""

TABLES = (
    "plain_rates",
    "values",
    values_over_animals(JOINT),
    "clock_curves",
    over_animals("clock_curves"),
    "event_rule_drop",
    "lag_curves",
    over_animals("lag_curves"),
    "drift_curves",
    over_animals("drift_curves"),
    "history_curves",
    over_animals("history_curves"),
)
"""The summary tables of the run that the figure reads (``plain_rates`` for
each kind's number of events in the legend)."""

#: The dash and width of the drop that the event rule alone gives, as Figure
#: 3f's line of even content.
DROP_DASH, DROP_LW = (0, (4, 2)), 0.6

#: The time axis of the event history panels (s) and its ticks, and their
#: ratio axis and its ticks.
HISTORY_TIME = (0.004, 5, [0.01, 0.1, 1])
HISTORY_RATIO = (0.3, 9, [0.5, 1, 2, 4, 8])


def read_inputs(run_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    """The summary tables :data:`TABLES` of the run ``run_dir`` (by default
    the pinned run, ``paths.rate_series_root() / paths.RATE_SERIES_RUN``)."""
    if run_dir is None:
        run_dir = paths.rate_series_root() / paths.RATE_SERIES_RUN
    return read_summaries(run_dir, TABLES)


def draw_reward(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    draw_values(ax, tables, vr.REWARD_KEY, "per_raw_unit", JOINT)
    ratio_axis(ax, 0.6, 3.2, [0.75, 1, 1.5, 2, 3])
    set_title(ax, "Reward on this visit\n(rewarded over unrewarded)")


def draw_arrival(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    draw_both_kinds(ax, tables, "clock_curves", "point", term=vr.ARRIVAL_TERM)
    log_time_axis(ax, 0.1, 20, [0.1, 1, 10], "Time since arrival (s)")
    ratio_axis(ax, 0.02, 8, [0.03, 0.1, 0.3, 1, 3])
    set_title(ax, "Time course of a visit")


def draw_leaving(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """The leaving curve of each kind and, dashed, the drop that the event
    rule alone gives, named at its end."""
    draw_both_kinds(ax, tables, "clock_curves", "point", term=vr.LEAVING_TERM)
    for kind, color in KINDS.items():
        drop = drop_over_animals(tables["event_rule_drop"], kind)
        ax.plot(
            drop.index,
            rate_ratio(drop),
            color=color,
            lw=DROP_LW,
            ls=DROP_DASH,
            gid=f"{kind}|event rule",
        )
    # named in the panel's empty lower left corner, as Figure 3f names its
    # line of even content in the panel
    ax.text(
        0.03,
        0.04,
        "Dashed: event rule alone",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        color=REFERENCE_COLOR,
        fontsize=SMALL_SIZE,
    )
    log_time_axis(ax, 0.01, 3, [0.01, 0.1, 1], "Time until leaving (s)")
    ax.invert_xaxis()
    ratio_axis(ax, 0.03, 3, [0.03, 0.1, 0.3, 1, 3])
    set_title(ax, "Before leaving")


def draw_reward_history(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    draw_both_kinds(ax, tables, "lag_curves", "lag")
    ax.set_xticks([1, 2, 4, 6, 8, 10])
    ax.set_xlabel("Visits back")
    ratio_axis(ax, 0.78, 1.12, [0.8, 0.9, 1, 1.1])
    set_title(ax, "Reward on earlier visits\n(rewarded over unrewarded)")


def draw_drift(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    draw_both_kinds(ax, tables, "drift_curves", "point")
    ax.set_xlim(0, 200)
    ax.set_xlabel("Visit number in the session")
    ratio_axis(ax, 0.45, 2.2, [0.5, 0.75, 1, 1.5, 2])
    set_title(ax, "Over the session")


def draw_history(ax: Axes, tables: Mapping[str, pd.DataFrame], past: str) -> None:
    """After an event of the ``past`` kind (``"same"`` or ``"other"``)."""
    draw_both_kinds(ax, tables, "history_curves", "lag_s", past_kind=past)
    log_time_axis(ax, *HISTORY_TIME, f"Time since a past event\nof the {past} kind (s)")
    ratio_axis(ax, *HISTORY_RATIO)
    set_title(ax, f"After an event of the {past} kind")


def draw_next_kind(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """The kind model's odds of a SWR event after an event of each kind, in
    the past event's color."""
    for past, color in KINDS.items():
        draw_curve(
            ax, tables, "history_curves", "lag_s", KIND_MODEL, color, past_kind=past
        )
    log_time_axis(ax, *HISTORY_TIME, "Time since a past event (s)")
    ratio_axis(ax, *HISTORY_RATIO, "Odds ratio of\na SWR event")
    set_title(ax, "Kind of the next event")
    name_kinds(ax, {kind: f"After {kind}" for kind in KINDS}, 0.5, 0.22)


DRAW = {
    "reward": draw_reward,
    "arrival": draw_arrival,
    "leaving": draw_leaving,
    "reward_history": draw_reward_history,
    "drift": draw_drift,
    "same_kind": lambda ax, tables: draw_history(ax, tables, "same"),
    "other_kind": lambda ax, tables: draw_history(ax, tables, "other"),
    "next_kind": draw_next_kind,
}
"""Each panel's drawing."""


def panel_axes(fig: Figure, panel: str) -> Axes:
    """A panel's axes of a figure :func:`generate_figure` made."""
    return cell_axes(fig, LAYOUT, panel)


def generate_figure(tables: Mapping[str, pd.DataFrame]) -> Figure:
    """Draw the figure from :func:`read_inputs`'s tables, laid out by
    :data:`LAYOUT`, the kinds named above the panels, its letters placed and
    its placement checked.

    Raises
    ------
    ValueError
        If a text runs into another or a panel into another
        (``check_placement``), or a table lacks a curve a panel draws.
    """
    fig, axes = grid_figure(LAYOUT)
    for panel, draw in DRAW.items():
        draw(axes[panel], tables)
    draw_kind_legend(fig, events_by_kind(tables["plain_rates"]))
    letter_panels(fig, axes, LAYOUT)
    return fig


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("paper/figures/figure04")
    )
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    run_dir = paths.rate_series_root() / paths.RATE_SERIES_RUN
    fig = generate_figure(read_inputs(run_dir))
    check_journal_limits(fig)
    logging.info(f"Saving to {args.output_dir}...")
    save_figure(fig, "figure04", base_dir=args.output_dir)
    write_json(
        args.output_dir / "figure04.provenance.json",
        figure_record(run_dir, TABLES, produced_by(__file__)),
        indent=2,
        final_newline=True,
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
