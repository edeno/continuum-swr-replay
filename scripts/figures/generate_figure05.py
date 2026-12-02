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
interval over the animals for a coefficient. A class of arm is drawn in a
tint of its kind's color (``content_series_panels.CLASS_TINTS``). Nothing is
fitted or computed here. The figure refuses a run, or a ``rates`` table, that
was not read whole (``rate_series_panels.read_summaries``).

    a — the observed share of an event's content by the time since arrival,
        No SWR (left) and SWR (right): the current arm, the previous arm (the
        well of the trial before) and the well arms of the other two patches
        (summed: three or four arms, so not per arm), each animal's mean over
        its events in a cell thin and the mean over the animals thick, at the
        cells where every animal has at least ``plain_shares.MIN_EVENTS``
        events with the class (``observed_shares``,
        ``summarize_observed_shares``; the run's ``rates`` stage). Every
        event, rewarded or not: on unrewarded visits few cells have that many
        events in every animal (at most three on either clock in the draft
        run), so the reward split is drawn in c, not here. The other well arm
        of the current patch is not drawn: it is the previous arm on most
        visits, so few cells have it in every animal.
    b — the same by the time until leaving.
    c — content-weighted rates (``content_weighted_rates``,
        ``summarize_content_weighted_rates``): events per at-risk second
        about the current arm and about the remote arms (every other arm),
        rewarded (from the pump onset) solid and unrewarded dashed, by the
        time since arrival, No SWR then SWR, on one y axis from 0. In each
        cell the two contents add up to Figure 4a, b's observed rate.
    d — the model's levels (``joint``, animal fits): the odds that an
        event's content is on the current arm (left) and on the previous arm
        (right), against another well arm (``role_current``,
        ``role_previous``; ``values``, ``values__over_animals__animal__joint``;
        an animal's level is the mean of its day copies), for No SWR, SWR and
        SWR over No SWR (``rate_series_panels.draw_values``).
    e — the model's clocks on the current arm (``clock_curves``, ``joint``):
        the time since arrival (left) and until leaving (right), each curve
        relative to its own mean, as Figure 4 draws its curves.
    f — event length: the observed share on the current arm by the event's
        length (``observed_shares`` on the length axis, every event). The
        length-adjusted model's length terms (``joint:len``) have no stored
        reading, so the panel is the observed share, with nothing modeled.
    g — the previous event of the visit (``joint:prev``): the odds of an arm
        that held all of the visit's previous event of the same kind (left)
        and of the other kind (right) against an arm that held none
        (``prev_self_arm``, ``prev_other_arm``, per raw unit;
        ``values__over_animals__animal__joint:prev``).
    h — left empty: the recency and uncertainty panel, being decided.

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
    draw_class_key,
    draw_content_rates,
    draw_observed_shares,
    events_in_fits,
    over_animals,
    summaries_record,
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
    JOINT,
    KINDS,
    MEAN_LW,
    cell_axes,
    decade_ratio_axis,
    draw_both_kinds,
    draw_kind_legend,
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
    ("arrival_no_swr", "arrival_swr", "leaving_no_swr", "leaving_swr"),
    ("rates_no_swr", "rates_swr", "role_current", "role_previous"),
    ("clock_arrival", "clock_leaving", "length"),
    ("previous_same", "previous_other", "open_slot"),
)
"""The figure's rows, each its cells left to right; the panels are lettered
in reading order, the cells of :data:`JOINED` one panel. A panel is moved by
moving its cells here."""

JOINED = (
    ("arrival_no_swr", "arrival_swr"),
    ("leaving_no_swr", "leaving_swr"),
    ("rates_no_swr", "rates_swr"),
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

#: Panels a and b's classes, each over every event.
SHARE_CLASSES = ("current", "previous", "leaf_other_patches")

#: Panel c's contents and states.
RATE_LINES = tuple(
    (content, state)
    for content in ("current", "remote")
    for state in ("rewarded", "unrewarded")
)

#: The time axes (s, limits and ticks) of the time since arrival and until
#: leaving, as Figure 4's; the observed shares' axes are shorter: no cell
#: within 1 s of arrival or 0.1 s of leaving has enough events in every
#: animal.
ARRIVAL_AXIS = (0.1, 20, [0.1, 1, 10])
LEAVING_AXIS = (0.01, 3, [0.01, 0.1, 1])
SHARE_ARRIVAL_AXIS = (1, 20, [1, 2, 5, 10, 20])
SHARE_LEAVING_AXIS = (0.1, 3, [0.1, 0.3, 1, 3])
#: The classes named in the key under the kinds' strip.
KEY_CLASSES = ("current", "previous", "leaf_other_patches", "remote")
#: The room (in) above the rows for the key.
KEY_ROOM = 0.15
#: Panel f's length axis (s).
LENGTH_AXIS = (0.01, 0.5, [0.01, 0.03, 0.1, 0.3])
#: The lowest odds ratio of e's axes: the arrival curve falls far below it
#: in the first moments of a visit, where it is marked at the axis' edge.
CLOCK_FLOOR = 1e-2


def read_inputs(
    run_dir: Path | None = None, rates_dir: Path | None = None
) -> dict[str, pd.DataFrame]:
    """The summary tables :data:`TABLES` of the run ``run_dir`` (by default
    the pinned run, ``paths.content_series_root() / paths.CONTENT_SERIES_RUN``)
    and :data:`RATE_TABLES` from ``rates_dir``'s ``summaries/`` (by default
    the same run)."""
    if run_dir is None:
        run_dir = paths.content_series_root() / paths.CONTENT_SERIES_RUN
    return read_summaries(run_dir, TABLES) | read_summaries(
        rates_dir or run_dir, RATE_TABLES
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
    """Panel a (``axis`` ``"arrival"``) or b (``"leaving"``): each kind's
    observed shares on :data:`SHARE_CLASSES`, one y axis from 0 for both."""
    low, high, ticks = SHARE_ARRIVAL_AXIS if axis == "arrival" else SHARE_LEAVING_AXIS
    label = "Time since arrival (s)" if axis == "arrival" else "Time until leaving (s)"
    cells = [axes[f"{axis}_{k}"] for k in ("no_swr", "swr")]
    for ax, kind in zip(cells, KINDS, strict=True):
        draw_observed_shares(
            ax, tables, kind, axis, [(c, "all") for c in SHARE_CLASSES]
        )
        log_time_axis(ax, low, high, ticks, label)
        if axis == "leaving":
            ax.invert_xaxis()
        set_title(ax, f"{kind} events")
    share_axis(cells)
    cells[0].set_ylabel("Share of content")
    cells[1].tick_params(labelleft=False)


def draw_rates(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel c: each kind's content-weighted rates about the current arm and
    the remote arms, rewarded and unrewarded, on one y axis from 0; the
    states named in the No SWR cell's upper left (the contents in the key)."""
    cells = [axes["rates_no_swr"], axes["rates_swr"]]
    for ax, kind in zip(cells, KINDS, strict=True):
        draw_content_rates(ax, tables, kind, "arrival", "two_way", RATE_LINES)
        log_time_axis(ax, *ARRIVAL_AXIS, "Time since arrival (s)")
        set_title(ax, f"{kind} events")
    share_axis(cells)
    cells[0].set_ylabel("Events per second")
    cells[1].tick_params(labelleft=False)
    handles = [
        Line2D([], [], color=REFERENCE_COLOR, ls=style, lw=MEAN_LW)
        for style in ("-", "--")
    ]
    cells[0].legend(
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
        ratio_axis(ax, 0.4, 4, [0.5, 1, 2, 4], "Odds ratio vs\nanother well arm")
        set_title(ax, title)
    axes["role_previous"].set_ylabel("")


def draw_clocks(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel e: the current arm's arrival and leaving curves, each kind."""
    for name, clock, time_axis, label in (
        ("clock_arrival", cs.ARRIVAL, ARRIVAL_AXIS, "Time since arrival (s)"),
        ("clock_leaving", cs.LEAVING, LEAVING_AXIS, "Time until leaving (s)"),
    ):
        ax = axes[name]
        draw_both_kinds(ax, tables, "clock_curves", "point", axis=clock)
        log_time_axis(ax, *time_axis, label)
        if clock == cs.LEAVING:
            ax.invert_xaxis()
        decade_ratio_axis(ax, floor=CLOCK_FLOOR, label="Odds ratio,\ncurrent arm")
        set_title(ax, "Current arm, model")
    axes["clock_leaving"].set_ylabel("")


def draw_length(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel f: the observed share on the current arm by the event's length,
    each kind."""
    for kind in KINDS:
        draw_observed_shares(ax, tables, kind, "length", [("current", "all")])
    log_time_axis(ax, *LENGTH_AXIS, "Event length (s)")
    share_axis([ax])
    ax.set_ylabel("Share of content\non the current arm")
    set_title(ax, "Event length")


def draw_previous_event(
    axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]
) -> None:
    """Panel g: an arm that held the visit's previous event, of the same
    kind and of the other kind (``joint:prev``)."""
    for name, estimand, title in (
        ("previous_same", cs.PREV_SELF, "After an event\nof the same kind"),
        ("previous_other", cs.PREV_OTHER, "After an event\nof the other kind"),
    ):
        ax = axes[name]
        draw_values(ax, tables, estimand, "per_raw_unit", PREVIOUS_EVENT)
        ratio_axis(ax, 0.4, 2.5, [0.5, 1, 2], "Odds ratio, arm with\nall vs none of it")
        set_title(ax, title)
    axes["previous_other"].set_ylabel("")


def draw_open_slot(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel h: left empty (its frame and ticks hidden) for the recency and
    uncertainty panel."""
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])


def draw_panels(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Every panel of :data:`LAYOUT`."""
    draw_shares(axes, tables, "arrival")
    draw_shares(axes, tables, "leaving")
    draw_rates(axes, tables)
    draw_roles(axes, tables)
    draw_clocks(axes, tables)
    draw_length(axes["length"], tables)
    draw_previous_event(axes, tables)
    draw_open_slot(axes["open_slot"], tables)


def panel_axes(fig: Figure, panel: str) -> Axes:
    """A cell's axes of a figure :func:`generate_figure` made."""
    return cell_axes(fig, LAYOUT, panel)


#: Each row's axes height (in), below Figure 4's so that four rows fit the
#: page.
AXES_HEIGHT = 1.0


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
    fig, axes = grid_figure(LAYOUT, above=KEY_ROOM, axes_height=AXES_HEIGHT)
    draw_panels(axes, tables)
    draw_kind_legend(fig, events_in_fits(tables["units"], JOINT))
    draw_class_key(fig, KEY_CLASSES)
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
