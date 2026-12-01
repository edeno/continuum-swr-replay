#!/usr/bin/env python
"""Generate Supplementary Figure S4, the supplement to Figure 4: the other
effects on the rate of SWR and No SWR events at the wells, from the stored
summaries of the rate series run Figure 4 reads.

Drawn as Figure 4 is (``generate_figure04.py``): rate ratios on log axes, No
SWR and SWR events overlaid, a thin line for each animal, the mean over the
animals and its simultaneous 95 % band over the animals (simultaneous over the
curve's points, not pointwise); for a coefficient, a dot per animal (No SWR,
SWR, and each animal's SWR value less its No SWR value) and the summary over
the animals with its 95 % interval. A mean curve that leaves its axis is
marked by a triangle on the axis' edge in the kind's color; a band or an
animal's line may run past the axis unmarked. The kinds are named above the
panels with their numbers of events. Nothing is fitted here.

Panels a and b draw what each covariate of the models is, on real visits: the
model's own covariate columns over one stretch of one session, read from the
run's stored cohort rows (``<run>/cohorts/<animal>__swr.pkl`` and
``__no_swr.pkl``) and drawn by ``rate_covariate_diagram``. The stretch is
chosen by stated criteria (``rate_covariate_diagram.choose_stretch``), the
animals read in order until the first that holds the preferred kind of stretch.

    a — the covariates over the stretch, one track each, on the time in each
        visit (the runs between visits drawn short): the visits (well, patch,
        pump onset or none), the event starts of both kinds, the reward on
        this visit, the two clocks, value, uncertainty, the visit number, the
        visits since a patch switch, the trials since a rule change (dashed
        before the session's first real change, where its curve does not
        apply), and the reward on the earlier visits of the stretch's last
        visit. A schematic of the track gives the wells' patches.
    b — one rewarded visit of the stretch enlarged, with the event history of
        one moment: the time since each past event's end of each kind, up to
        the 5 s the model reaches back.

The summary panels follow:

    c — reward on this visit, from the model (rewarded over unrewarded, the
        model with every term), by the time since arrival: the reward effect
        curve that was Figure 4a before the lead's decision D51. Figure 4a and
        b draw the observed rates, with nothing adjusted; the claim that the
        reward effect holds with the other terms in the model rests on this
        panel. Under the x axis, a bar in each kind's color marks where the
        curve rests on events of that kind with and without reward in every
        animal (``rate_series_panels.mark_support``); outside it the curve
        rests on the other animals, the time course and the penalty.
    d — the time course of a visit, from the model, by the time since arrival
        (the axis from the mean curves' decades, not below 0.001), which was
        Figure 4b.
    e — value, per SD of value over the visits (the value-only model,
        ``Q-value``).
    f — uncertainty, per SD of uncertainty over the visits (the model with
        every term).
    g — after a rule change, by the trials since it (the model with every
        term).
    h — during a stay in a patch, by the visits since the patch switch (the
        model with every term).
    i — the wells (the model with every term): each animal's level of each
        well, as the rate ratio against the mean of its wells (``exp`` of
        ``well_level_<well>``), a thin line with a marker per well, No SWR's
        wells then SWR's side by side. No summary over the animals: the docs do not establish that a
        well number is the same place in every animal's rig
        (``docs/rate_series.md``, "The well").

The figure saves beside itself what it read
(``supp_figure04.provenance.json``).

Usage
-----
    python scripts/figures/generate_supp_figure04.py
"""

import argparse
import json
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
from continuum_swr_replay.runs.fit_provenance import fit_provenance_path
from continuum_swr_replay.runs.io import sha256_file, write_json
from continuum_swr_replay.runs.provenance import produced_by
from continuum_swr_replay.visualization import rate_covariate_diagram as diagram
from continuum_swr_replay.visualization.figure_utilities import save_figure
from continuum_swr_replay.visualization.publication_style import (
    check_journal_limits,
    set_publication_style,
)
from continuum_swr_replay.visualization.rate_series_panels import (
    JOINT,
    cell_axes,
    decade_ratio_axis,
    draw_both_kinds,
    draw_kind_legend,
    draw_values,
    draw_wells,
    events_by_kind,
    figure_record,
    grid_figure,
    letter_panels,
    log_time_axis,
    mark_support,
    over_animals,
    ratio_axis,
    read_summaries,
    set_title,
    values_over_animals,
)

figure_utilities.set_figure_defaults(context="paper")
set_publication_style()

VALUE_ONLY = "Q-value"
"""The value-only model, whose value panel b draws."""

RULE_CHANGE = "count_effect_curves_trials_since_block_change"
PATCH_STAY = "count_effect_curves_visits_since_patch_entry"

LAYOUT = (
    ("reward", "arrival", "value", "uncertainty"),
    ("rule_change", "patch_stay", "wells", None),
)
"""The figure's rows, each its panels left to right, a row of four and a row
of three, left-aligned (None is an empty cell, so every panel has one
width); the panels are lettered in reading order. A panel is added by naming
it in a row and in :data:`DRAW`."""

TABLES = (
    "plain_rates",
    "reward_effect_curves",
    over_animals("reward_effect_curves"),
    "clock_curves",
    over_animals("clock_curves"),
    "values",
    values_over_animals(VALUE_ONLY),
    values_over_animals(JOINT),
    RULE_CHANGE,
    over_animals(RULE_CHANGE),
    PATCH_STAY,
    over_animals(PATCH_STAY),
)
"""The summary tables of the run that the figure reads."""

COHORTS = "cohorts"
"""The folder of a run that holds the cohort rows."""

#: Panels a and b's place (in): the room above the summary rows that they
#: take, their top below the figure's top, the left edge of panel a's tracks
#: (the labels left of it), panel a's width, the gap to panel b and its width.
DIAGRAM_ABOVE = 3.05
DIAGRAM_TOP, DIAGRAM_LEFT = 0.4, 1.3
DIAGRAM_A_WIDTH, DIAGRAM_GAP, DIAGRAM_B_WIDTH = 3.5, 0.35, 1.25


def read_inputs(run_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    """The summary tables :data:`TABLES` of the run ``run_dir`` (by default
    the pinned run, ``paths.rate_series_root() / paths.RATE_SERIES_RUN``)."""
    if run_dir is None:
        run_dir = paths.rate_series_root() / paths.RATE_SERIES_RUN
    return read_summaries(run_dir, TABLES)


def _cohort(run_dir: Path, animal: str, kind: str) -> Path:
    return Path(run_dir) / COHORTS / f"{animal}__{kind}.pkl"


def read_stretch(run_dir: Path | None = None) -> tuple[diagram.Stretch, list[Path]]:
    """The stretch panels a and b draw, from the run's cohort rows, and the
    cohort files read.

    The animals are read in name order. In each, :func:`choose_stretch
    <continuum_swr_replay.visualization.rate_covariate_diagram.choose_stretch>`
    finds its first qualifying stretch; the first animal whose stretch has one
    rule change gives the stretch, so later animals are not read. With none,
    the first animal's qualifying stretch is taken.

    Raises
    ------
    FileNotFoundError
        If the run has no cohort rows.
    ValueError
        If no animal has a qualifying stretch.
    """
    if run_dir is None:
        run_dir = paths.rate_series_root() / paths.RATE_SERIES_RUN
    animals = sorted(
        p.name.removesuffix("__swr.pkl")
        for p in (Path(run_dir) / COHORTS).glob("*__swr.pkl")
    )
    if not animals:
        raise FileNotFoundError(f"no cohort rows in {Path(run_dir) / COHORTS}")
    read: list[Path] = []
    fallback = None
    for animal in animals:
        files = [_cohort(run_dir, animal, kind) for kind in ("swr", "no_swr")]
        read += files
        swr, no_swr = (pd.read_pickle(f)["cohort"] for f in files)
        visits = pd.concat(
            [diagram.visit_table(swr[k].rows, no_swr[k].rows) for k in swr]
        )
        try:
            window = diagram.choose_stretch(visits)
        except ValueError:
            continue
        key = tuple(window.iloc[0][list(diagram.SESSION_KEY)])
        stretch = diagram.stretch_of(swr[key].rows, no_swr[key].rows, window)
        if diagram.one_rule_change(window):
            return stretch, read
        if fallback is None:
            fallback = stretch
    if fallback is None:
        raise ValueError(f"no animal of {run_dir} has a qualifying stretch")
    return fallback, read


def draw_diagram(fig: Figure, stretch: diagram.Stretch) -> list[list]:
    """Panels a and b in the room above the summary rows; their axes."""
    a_axes, b_axes, history_ax, map_ax = diagram.figure_axes(
        fig, DIAGRAM_TOP, DIAGRAM_LEFT, DIAGRAM_A_WIDTH, DIAGRAM_GAP, DIAGRAM_B_WIDTH
    )
    diagram.draw_stretch(a_axes, stretch)
    diagram.draw_track_map(map_ax)
    diagram.draw_inside_visit(
        b_axes, history_ax, stretch, diagram.choose_visit(stretch)
    )
    return [[*a_axes.values(), map_ax], [*b_axes.values(), history_ax]]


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
    set_title(ax, "Reward on this visit, model\n(rewarded over unrewarded)")


def draw_arrival(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """The arrival curve of each kind, on a decade axis from the mean curves
    (not below :data:`ARRIVAL_FLOOR`)."""
    draw_both_kinds(ax, tables, "clock_curves", "point", term=vr.ARRIVAL_TERM)
    log_time_axis(ax, 0.1, 20, [0.1, 1, 10], "Time since arrival (s)")
    decade_ratio_axis(ax, floor=ARRIVAL_FLOOR)
    set_title(ax, "Time course of a visit\n(model)")


def draw_value(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    draw_values(ax, tables, vr.VALUE, "per_visit_sd", VALUE_ONLY)
    ratio_axis(ax, 0.82, 1.12, [0.85, 0.9, 1, 1.1], "Rate ratio\nper SD of value")
    set_title(ax, "Value\n(value-only model)")


def draw_uncertainty(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    draw_values(ax, tables, vr.UNCERTAINTY, "per_visit_sd", JOINT)
    ratio_axis(ax, 0.82, 1.15, [0.85, 0.9, 1, 1.1], "Rate ratio\nper SD of uncertainty")
    set_title(ax, "Uncertainty\n(model with every term)")


def draw_rule_change(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    draw_both_kinds(ax, tables, RULE_CHANGE, "trials_since_block_change")
    ax.set_xlabel("Trials since a rule change")
    ratio_axis(ax, 0.5, 2, [0.5, 0.75, 1, 1.5, 2])
    set_title(ax, "After a rule change")


def draw_patch_stay(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    draw_both_kinds(ax, tables, PATCH_STAY, "visits_since_patch_entry")
    ax.set_xlabel("Visits since a patch switch")
    ratio_axis(ax, 0.4, 2.2, [0.5, 0.75, 1, 1.5, 2])
    set_title(ax, "During a stay in a patch")


def draw_well_levels(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    draw_wells(ax, tables, JOINT)
    ratio_axis(ax, 0.7, 1.5, [0.75, 1, 1.25], "Rate ratio\nvs mean of the wells")
    set_title(ax, "Wells")


DRAW = {
    "reward": draw_reward,
    "arrival": draw_arrival,
    "value": draw_value,
    "uncertainty": draw_uncertainty,
    "rule_change": draw_rule_change,
    "patch_stay": draw_patch_stay,
    "wells": draw_well_levels,
}
"""Each panel's drawing."""


def diagram_axes(fig: Figure, name: str) -> Axes:
    """An axes of panels a and b by its label (``a|<track>``, ``a|map``,
    ``b|<track>``, ``b|history``)."""
    (ax,) = [ax for ax in fig.axes if ax.get_label() == name]
    return ax


def panel_axes(fig: Figure, panel: str) -> Axes:
    """A panel's axes of a figure :func:`generate_figure` made."""
    return cell_axes(fig, LAYOUT, panel)


def generate_figure(
    tables: Mapping[str, pd.DataFrame], stretch: diagram.Stretch
) -> Figure:
    """Draw the figure from :func:`read_inputs`'s tables and
    :func:`read_stretch`'s stretch: panels a and b above the summary panels,
    laid out by :data:`LAYOUT`, the kinds named above the panels, its letters
    placed and its placement checked.

    Raises
    ------
    ValueError
        If a text runs into another or a panel into another
        (``check_placement``), or a table lacks a curve a panel draws.
    """
    fig, axes = grid_figure(LAYOUT, above=DIAGRAM_ABOVE)
    for panel, draw in DRAW.items():
        draw(axes[panel], tables)
    first = draw_diagram(fig, stretch)
    draw_kind_legend(fig, events_by_kind(tables["plain_rates"]))
    letter_panels(fig, axes, LAYOUT, first=first)
    return fig


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("paper/figures/supp_figure04")
    )
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    run_dir = paths.rate_series_root() / paths.RATE_SERIES_RUN
    stretch, cohorts = read_stretch(run_dir)
    fig = generate_figure(read_inputs(run_dir), stretch)
    check_journal_limits(fig)
    logging.info(f"Saving to {args.output_dir}...")
    save_figure(fig, "supp_figure04", base_dir=args.output_dir)
    record = figure_record(run_dir, TABLES, produced_by(__file__))
    record["stretch"] = stretch.record()
    record["cohorts"] = {
        path.name: {
            "sha256": sha256_file(path),
            "git_hash": json.loads(fit_provenance_path(path).read_text())["git_hash"],
        }
        for path in cohorts
    }
    write_json(
        args.output_dir / "supp_figure04.provenance.json",
        record,
        indent=2,
        final_newline=True,
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
