#!/usr/bin/env python
"""Generate Figure 4: what the rate of SWR and No SWR events follows at the
wells, from the stored summaries of a rate series run (``docs/rate_series.md``).

Every panel is read from the model with every term (``joint``), fit per animal,
and drawn as a rate ratio on a log axis: No SWR and SWR events overlaid, a thin
line for each animal, the mean over the animals and its simultaneous 95 % band
over the animals (``low`` to ``high`` of the summary, simultaneous over the
curve's points, not pointwise). Nothing is fitted here. The figure refuses a
run that was not read whole, or a summary that is not over every animal drawn
beside it (``rate_series_panels.check_complete``, ``check_drawn_summary``).
Where a mean curve leaves its axis, a triangle on the axis' edge in the kind's
color marks it (``rate_series_panels.mark_off_axis``); a band or an animal's
line may run past the axis unmarked. The kinds are named once, above the panels,
with each kind's number of events in the series' rows (``plain_rates``).

    a — reward on this visit (rewarded over unrewarded), by the time since
        arrival: the reward effect curve (``reward_effect_curves``; the lead's
        decision D50). Under the x axis, a bar in each kind's color marks
        where the curve rests on events of that kind with and without reward
        in every animal (``rate_series_panels.mark_support``); outside it the
        curve rests on the other animals, the time course and the penalty
        (the SWR curve before about 1.4 s). The single reward level, an
        average of the log ratio over the unit's bins, is the supplement's
        panel a; no claim rests on it.
    b — the time course of a visit, by the time since arrival (the axis from
        the mean curves' decades, not below 0.001).
    c — before leaving, by the time until leaving, with the drop that the event
        rule alone gives (dashed; the mean over the animals of the centered
        drop, ``event_rule_drop.drop_over_animals``).
    d — reward on earlier visits, by visits back.
    e — over the session, by the visit number, to visit 180
        (:data:`DRIFT_LAST_VISIT`): the curves run to 300, but from visit 190
        on four of the five animals have 10 or fewer visits per point.
    f — after a SWR event, by the time since its end: the SWR rate (the SWR
        model's same-kind history curve) and the No SWR rate (the No SWR
        model's other-kind curve).
    g — after a No SWR event: the No SWR rate (same kind) and the SWR rate
        (other kind).
    h — the kind of the next event: the odds that an event is a SWR event (the
        kind model) after a SWR event and after a No SWR event, against no
        past event. The kind model is fit apart from the two rate models, so
        its curves estimate the ratio of the two curves of f and of g; they
        agree with it within their bands, not exactly.

The run is :data:`paths.RATE_SERIES_RUN`; the figure saves beside itself what
it read (``figure04.provenance.json``). The change of the time course with
reward, value, uncertainty, the rule change and the stay in a patch are the
supplement's (``generate_supp_figure04.py``), as are the single reward level
and the wells.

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
    KIND_MODEL,
    KINDS,
    cell_axes,
    decade_ratio_axis,
    draw_both_kinds,
    draw_curve,
    draw_kind_legend,
    events_by_kind,
    figure_record,
    grid_figure,
    letter_panels,
    log_time_axis,
    mark_support,
    name_kinds,
    over_animals,
    rate_ratio,
    ratio_axis,
    read_summaries,
    set_title,
)

figure_utilities.set_figure_defaults(context="paper")
set_publication_style()

LAYOUT = (
    ("reward", "arrival", "leaving", "reward_history"),
    ("drift", "after_swr", "after_no_swr", "next_kind"),
)
"""The figure's rows, each its panels left to right; the panels are lettered
in reading order. A panel is added by naming it in a row and in :data:`DRAW`."""

TABLES = (
    "plain_rates",
    "reward_effect_curves",
    over_animals("reward_effect_curves"),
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


#: The lowest ratio of panels a and b's axes: the SWR curve of b falls far
#: below it in the first moments of a visit, where it is marked at the axis'
#: edge.
ARRIVAL_FLOOR = 1e-3


def draw_reward(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """The reward effect curve of each kind on panel b's time axis, a decade
    axis from the mean curves, and under the x axis where each kind's curve
    rests on events of that kind with and without reward in every animal
    (``mark_support``: at least one event in each reward state, ``rew`` 1 and
    ``rew`` 0, in each animal at the point's cell)."""
    draw_both_kinds(ax, tables, "reward_effect_curves", "time_since_arrival_s")
    log_time_axis(ax, 0.1, 20, [0.1, 1, 10], "Time since arrival (s)")
    decade_ratio_axis(ax, floor=ARRIVAL_FLOOR)
    mark_support(ax, tables, "reward_effect_curves", "time_since_arrival_s")
    set_title(ax, "Reward on this visit\n(rewarded over unrewarded)")


def draw_arrival(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """The arrival curve of each kind, on a decade axis from the mean curves
    (not below :data:`ARRIVAL_FLOOR`)."""
    draw_both_kinds(ax, tables, "clock_curves", "point", term=vr.ARRIVAL_TERM)
    log_time_axis(ax, 0.1, 20, [0.1, 1, 10], "Time since arrival (s)")
    decade_ratio_axis(ax, floor=ARRIVAL_FLOOR)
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
    # named in the room above the curves, as Figure 3f names its line of even
    # content in the panel
    ax.text(
        0.98,
        0.98,
        "Dashed: event\nrule alone",
        transform=ax.transAxes,
        ha="right",
        va="top",
        color=REFERENCE_COLOR,
        fontsize=SMALL_SIZE,
    )
    log_time_axis(ax, 0.01, 3, [0.01, 0.1, 1], "Time until leaving (s)")
    ax.invert_xaxis()
    decade_ratio_axis(ax)
    set_title(ax, "Before leaving")


def draw_reward_history(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    draw_both_kinds(ax, tables, "lag_curves", "lag")
    ax.set_xticks([1, 2, 4, 6, 8, 10])
    ax.set_xlabel("Visits back")
    ratio_axis(ax, 0.78, 1.12, [0.8, 0.9, 1, 1.1])
    set_title(ax, "Reward on earlier visits\n(rewarded over unrewarded)")


#: The last visit number panel e shows. The curves run to visit 300 (the
#: drift's range), but beyond 180 they rest on few visits (``drift_curves``'
#: ``visits_<state>`` counts of real-draft3, each point's cell from it to the
#: next point): from visit 190 on, four of the five animals have 10 or fewer
#: visits per point, and from 210 on only one animal has any (20 or fewer).
DRIFT_LAST_VISIT = 180


def draw_drift(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """The drift curve of each kind, to visit :data:`DRIFT_LAST_VISIT`."""
    draw_both_kinds(ax, tables, "drift_curves", "point")
    ax.set_xlim(0, DRIFT_LAST_VISIT)
    ax.set_xticks([0, 60, 120, 180])
    ax.set_xlabel("Visit number in the session")
    ratio_axis(ax, 0.45, 2.2, [0.5, 0.75, 1, 1.5, 2])
    set_title(ax, "Over the session")


HISTORY_XLABEL = "Time since the past\nevent's end (s)"
"""The x label of the event history panels: the lag runs from a past event's
end to the bin's first at-risk instant (``docs/rate_series.md``, "The event
history")."""

NEXT_KIND_LABEL = "Odds ratio of a SWR event\n(vs no past event)"
"""Panel h's y label: the odds against those with no past event within the
history's reach."""

KIND_ORDER = ("SWR", "No SWR")
"""The past kinds in panel order: f after a SWR event, g after a No SWR event,
and h's curves in the same order."""


def draw_after(ax: Axes, tables: Mapping[str, pd.DataFrame], past: str) -> None:
    """After a past event of the kind ``past``: the rate of each kind, its own
    model's history curve of the past kind (the same-kind curve of ``past``'s
    model, the other-kind curve of the other model), No SWR then SWR."""
    for kind, color in KINDS.items():
        draw_curve(
            ax,
            tables,
            "history_curves",
            "lag_s",
            kind,
            color,
            past_kind="same" if kind == past else "other",
        )
    log_time_axis(ax, *HISTORY_TIME, HISTORY_XLABEL)
    ratio_axis(ax, *HISTORY_RATIO)
    set_title(ax, f"After a {past} event")


def draw_next_kind(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """The kind model's odds of a SWR event after a SWR event and after a No
    SWR event, against no past event, in the past event's color, named in the
    panel in that order. The kind model is a separate fit, so its curves
    estimate the ratio of the two curves of f and of g and agree with it
    within their bands, not exactly."""
    for past in KIND_ORDER:
        draw_curve(
            ax,
            tables,
            "history_curves",
            "lag_s",
            KIND_MODEL,
            KINDS[past],
            past_kind=past,
        )
    log_time_axis(ax, *HISTORY_TIME, HISTORY_XLABEL)
    ratio_axis(ax, *HISTORY_RATIO, NEXT_KIND_LABEL)
    set_title(ax, "Kind of the next event")
    name_kinds(ax, {past: f"After {past}" for past in KIND_ORDER}, 0.42, 0.98)


DRAW = {
    "reward": draw_reward,
    "arrival": draw_arrival,
    "leaving": draw_leaving,
    "reward_history": draw_reward_history,
    "drift": draw_drift,
    "after_swr": lambda ax, tables: draw_after(ax, tables, "SWR"),
    "after_no_swr": lambda ax, tables: draw_after(ax, tables, "No SWR"),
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
