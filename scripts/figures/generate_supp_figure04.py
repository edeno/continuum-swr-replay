#!/usr/bin/env python
"""Generate Supplementary Figure S4, the supplement to Figure 4: the other
effects on the rate of SWR and No SWR events at the wells, from the stored
summaries of the rate series run Figure 4 reads.

Drawn as Figure 4 is (``generate_figure04.py``): rate ratios on log axes, SWR
and No SWR events overlaid, a thin line for each animal, the mean over the
animals and its 95 % band over the animals, each animal fit's coefficient with
its 95 % interval and the value over the animals. Nothing is fitted here.

    a — the change of the time course of a visit with reward (the model with
        every term).
    b — value, per SD of value over the visits (the value-only model,
        ``Q-value``).
    c — uncertainty, per SD of uncertainty over the visits (the model with
        every term).
    d — after a rule change, by the trials since it (the model with every
        term).
    e — during a stay in a patch, by the visits since the patch switch (the
        model with every term).

The key has a cell of its own. The figure saves beside itself what it read
(``supp_figure04.provenance.json``).

Usage
-----
    python scripts/figures/generate_supp_figure04.py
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
from continuum_swr_replay.runs.io import write_json
from continuum_swr_replay.runs.provenance import produced_by
from continuum_swr_replay.visualization.figure_utilities import save_figure
from continuum_swr_replay.visualization.publication_style import (
    check_journal_limits,
    set_publication_style,
)
from continuum_swr_replay.visualization.rate_series_panels import (
    JOINT,
    KEY,
    cell_axes,
    draw_both_kinds,
    draw_key,
    draw_values,
    figure_record,
    grid_figure,
    letter_panels,
    log_time_axis,
    over_animals,
    ratio_axis,
    read_summaries,
    values_over_animals,
)

figure_utilities.set_figure_defaults(context="paper")
set_publication_style()

VALUE_ONLY = "Q-value"
"""The value-only model, whose value panel b draws."""

RULE_CHANGE = "count_effect_curves_trials_since_block_change"
PATCH_STAY = "count_effect_curves_visits_since_patch_entry"

LAYOUT = (
    ("reward_time_course", "value", "uncertainty"),
    ("rule_change", "patch_stay", KEY),
)
"""The figure's rows, each three cells left to right; the panels are lettered
in reading order, the key's cell left out."""

TABLES = (
    "values",
    values_over_animals(VALUE_ONLY),
    values_over_animals(JOINT),
    "reward_effect_curves",
    over_animals("reward_effect_curves"),
    RULE_CHANGE,
    over_animals(RULE_CHANGE),
    PATCH_STAY,
    over_animals(PATCH_STAY),
)
"""The summary tables of the run that the figure reads."""


def read_inputs(run_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    """The summary tables :data:`TABLES` of the run ``run_dir`` (by default
    the pinned run, ``paths.rate_series_root() / paths.RATE_SERIES_RUN``)."""
    if run_dir is None:
        run_dir = paths.rate_series_root() / paths.RATE_SERIES_RUN
    return read_summaries(run_dir, TABLES)


def draw_reward_time_course(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    draw_both_kinds(ax, tables, "reward_effect_curves", "time_since_arrival_s")
    log_time_axis(ax, 0.1, 20, [0.1, 1, 10], "time since arrival (s)")
    ratio_axis(ax, 0.2, 6, [0.3, 1, 3])
    ax.set_title("Change of the time course\nwith reward")


def draw_value(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    draw_values(ax, tables, vr.VALUE, "per_visit_sd", VALUE_ONLY)
    ratio_axis(ax, 0.82, 1.12, [0.85, 0.9, 1, 1.1], "rate ratio\nper SD of value")
    ax.set_title("Value\n(value-only model)")


def draw_uncertainty(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    draw_values(ax, tables, vr.UNCERTAINTY, "per_visit_sd", JOINT)
    ratio_axis(ax, 0.82, 1.15, [0.85, 0.9, 1, 1.1], "rate ratio\nper SD of uncertainty")
    ax.set_title("Uncertainty\n(model with every term)")


def draw_rule_change(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    draw_both_kinds(ax, tables, RULE_CHANGE, "trials_since_block_change")
    ax.set_xlabel("trials since a rule change")
    ratio_axis(ax, 0.5, 2, [0.5, 0.75, 1, 1.5, 2])
    ax.set_title("After a rule change")


def draw_patch_stay(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    draw_both_kinds(ax, tables, PATCH_STAY, "visits_since_patch_entry")
    ax.set_xlabel("visits since a patch switch")
    ratio_axis(ax, 0.4, 2.2, [0.5, 0.75, 1, 1.5, 2])
    ax.set_title("During a stay in a patch")


DRAW = {
    "reward_time_course": draw_reward_time_course,
    "value": draw_value,
    "uncertainty": draw_uncertainty,
    "rule_change": draw_rule_change,
    "patch_stay": draw_patch_stay,
}
"""Each panel's drawing."""


def panel_axes(fig: Figure, panel: str) -> Axes:
    """A panel's axes of a figure :func:`generate_figure` made."""
    return cell_axes(fig, LAYOUT, panel)


def generate_figure(tables: Mapping[str, pd.DataFrame]) -> Figure:
    """Draw the figure from :func:`read_inputs`'s tables, laid out by
    :data:`LAYOUT`, its letters placed and its placement checked.

    Raises
    ------
    ValueError
        If a text runs into another or a panel into another
        (``check_placement``), or a table lacks a curve a panel draws.
    """
    fig, axes = grid_figure(LAYOUT)
    for panel, draw in DRAW.items():
        draw(axes[panel], tables)
    draw_key(axes[KEY], int(tables[values_over_animals(JOINT)]["n_animals"].max()))
    letter_panels(fig, axes, LAYOUT)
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
    fig = generate_figure(read_inputs(run_dir))
    check_journal_limits(fig)
    logging.info(f"Saving to {args.output_dir}...")
    save_figure(fig, "supp_figure04", base_dir=args.output_dir)
    write_json(
        args.output_dir / "supp_figure04.provenance.json",
        figure_record(run_dir, TABLES, produced_by(__file__)),
        indent=2,
        final_newline=True,
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
