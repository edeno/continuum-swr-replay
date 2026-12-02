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

Panel a draws what each covariate of the models is, on real visits: the
model's own covariate columns over one stretch of one session, read from the
run's stored cohort rows (``<run>/cohorts/<animal>__swr.pkl`` and
``__no_swr.pkl``) and drawn by ``rate_covariate_diagram``, under the animal's
behavior over the same time. The stretch is chosen by stated criteria
(``rate_covariate_diagram.choose_stretch``), the animals read in order until
the first that holds the preferred kind of stretch.

    a — on one real time axis, from top to bottom: the animal's linearized
        position on the track (magenta points, one per 0.02 s, over each
        arm's range as a light band in its patch's tint, the patches named
        at the right), keyed by the linearized track as a
        strip at its left (each arm a segment in its color, the wells and
        junctions circles) and by the 2D track over the session's head
        positions at the panel's left (the arms in the strip's colors, the
        wells numbered), and the well visits (the model's wells, each a gray
        box with its well's number, each visit shaded below as a light
        column), its speed (from the epoch's decode frame,
        ``<epoch>_80_data_over_time.pkl``, and the track from its decode
        environment); the beam breaks at the wells and the
        reward pump onsets (the lab's DIO events, read from Spyglass); the
        decoder's non-local probability (Continuous plus Fragmented, with the
        event rule's 0.8) and the ripple power (z, with the SWR detector's
        threshold), both from the decode frame, each 2 ms trace reduced to its
        maximum in 20 ms windows; then the model's covariates: the event
        starts of both kinds, the reward on this visit, the two clocks, value, uncertainty, the visit
        number, the visits since a patch switch and the trials since a rule
        change (written at each visit; nothing before the session's first
        change, where the count does not apply), and the reward on the ten
        earlier visits of each visit.

The summary panels follow:

    b — reward on this visit, from the model (rewarded over unrewarded, the
        model with every term), by the time since arrival: the reward effect
        curve that was Figure 4a before the lead's decision D51. Figure 4a and
        b draw the observed rates, with nothing adjusted; the claim that the
        reward effect holds with the other terms in the model rests on this
        panel. Under the x axis, a bar in each kind's color marks where the
        curve rests on events of that kind with and without reward in every
        animal (``rate_series_panels.mark_support``); outside it the curve
        rests on the other animals, the time course and the penalty.
    c — the time course of a visit, from the model, by the time since arrival
        (the axis from the mean curves' decades, not below 0.001), which was
        Figure 4b.
    d — value, per SD of value over the visits (the value-only model,
        ``Q-value``).
    e — uncertainty, per SD of uncertainty over the visits (the model with
        every term).
    f — after a rule change, by the trials since it (the model with every
        term).
    g — during a stay in a patch, by the visits since the patch switch (the
        model with every term).
    h — the wells (the model with every term): each animal's level of each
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
"""The value-only model, whose value panel d draws."""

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

#: Panel a's place (in): the room above the summary rows that it takes, its
#: top below the figure's top, the left edge of its tracks (the labels left of
#: it) and their width (the margin right of it holds the tracks' notes).
DIAGRAM_ABOVE = 3.865
DIAGRAM_TOP, DIAGRAM_LEFT, DIAGRAM_WIDTH = 0.4, 1.3, 4.7
#: The summary rows' axes height (in), below the rate series' default so the
#: figure stays within the page height with panel a above it.
SUMMARY_AXES_HEIGHT = 1.05


def read_inputs(run_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    """The summary tables :data:`TABLES` of the run ``run_dir`` (by default
    the pinned run, ``paths.rate_series_root() / paths.RATE_SERIES_RUN``)."""
    if run_dir is None:
        run_dir = paths.rate_series_root() / paths.RATE_SERIES_RUN
    return read_summaries(run_dir, TABLES)


def _cohort(run_dir: Path, animal: str, kind: str) -> Path:
    return Path(run_dir) / COHORTS / f"{animal}__{kind}.pkl"


def read_stretch(run_dir: Path | None = None) -> tuple[diagram.Stretch, list[Path]]:
    """The stretch panel a draws, from the run's cohort rows, and the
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


def read_behavior(stretch: diagram.Stretch) -> tuple[diagram.Behavior, dict]:
    """The animal's behavior over the stretch's time window, and a record of
    what was read.

    The position (``linear_position``, cm), speed (``head_speed``, cm/s),
    the session's head in the room (``head_position_x``, ``head_position_y``),
    the non-local states' probabilities and the ripple power
    (``rate_covariate_diagram.DECODE_COLUMNS``) are the epoch's decode frame's, the arms' places on the linearized track
    its decode environment's (``decode_paths``, under
    ``paths.processed_data_dir()``); the beam breaks and the pump onsets are
    the session's DIO events (``data_loaders.events.load_dios``, which only
    reads the lab's Spyglass database), each beam break's well from its
    channel (``POKE_EVENT_TO_WELL``, ``PUMP_EVENT_TO_WELL``).

    Raises
    ------
    FileNotFoundError
        If the epoch's decode frame or environment is missing.
    """
    from continuum_swr_replay.data_loaders.constants import (
        POKE_EVENT_TO_WELL,
        PUMP_EVENT_TO_WELL,
    )
    from continuum_swr_replay.data_loaders.events import load_dios
    from continuum_swr_replay.data_loaders.trials import get_poke_in_poke_out_times
    from continuum_swr_replay.decoding.files import decode_paths
    from continuum_swr_replay.decoding.identifiers import format_epoch_identifier

    first = stretch.visits.iloc[0]
    nwb_file_name = f"{first['animal']}{first['session_date']}_.nwb"
    identifier = format_epoch_identifier(nwb_file_name, str(first["epoch"]), "HPC")
    files = decode_paths(identifier, paths.processed_data_dir())
    lo, hi = diagram.time_window(stretch)
    frame = pd.read_pickle(files.data_over_time)
    position = frame.loc[lo:hi, ["linear_position", "head_speed"]]
    decode_columns = [c for columns in diagram.DECODE_COLUMNS.values() for c in columns]
    decode = frame.loc[lo:hi, decode_columns]
    head_position = frame[["head_position_x", "head_position_y"]]
    environment = pd.read_pickle(files.environment)
    dios = load_dios(nwb_file_name, (lo, hi))
    pokes = get_poke_in_poke_out_times(dios["beam_breaks"].reset_index())
    pokes = pokes.assign(well=pokes["event_name"].map(POKE_EVENT_TO_WELL))
    pumps = dios["pump_events"].reset_index()
    pumps = pumps.assign(well=pumps["event_name"].map(PUMP_EVENT_TO_WELL))
    behavior = diagram.Behavior(
        position=position,
        pokes=pokes[["start_time", "end_time", "well"]].reset_index(drop=True),
        pumps=pumps[["start_time", "well"]].reset_index(drop=True),
        track_graph=environment.track_graph,
        edge_order=environment.edge_order,
        edge_spacing=environment.edge_spacing,
        head_position=head_position,
        decode=decode,
    )
    record = {
        "window_s": [lo, hi],
        "decode_frame": {
            "path": files.data_over_time.name,
            "sha256": sha256_file(files.data_over_time),
        },
        "decode_environment": {
            "path": files.environment.name,
            "sha256": sha256_file(files.environment),
        },
        "dio": {
            "nwb_file_name": nwb_file_name,
            "n_pokes": len(behavior.pokes),
            "n_pumps": len(behavior.pumps),
        },
    }
    return behavior, record


def draw_diagram(
    fig: Figure, stretch: diagram.Stretch, behavior: diagram.Behavior
) -> list[Axes]:
    """Panel a in the room above the summary rows; its axes."""
    axes = diagram.figure_axes(fig, DIAGRAM_TOP, DIAGRAM_LEFT, DIAGRAM_WIDTH)
    diagram.draw_stretch(axes, stretch, behavior)
    return list(axes.values())


#: The lowest ratio of the reward and arrival panels' axes: the arrival
#: panel's SWR curve falls far below it in the first moments of a visit, where
#: it is marked at the axis' edge.
ARRIVAL_FLOOR = 1e-3


def draw_reward(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """The reward effect curve of each kind on the arrival panel's time axis,
    a decade axis from the mean curves, and under the x axis where each kind's curve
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
    """An axes of panel a by its label (``a|<track>``, a track of
    ``rate_covariate_diagram.TRACKS``)."""
    (ax,) = [ax for ax in fig.axes if ax.get_label() == name]
    return ax


def panel_axes(fig: Figure, panel: str) -> Axes:
    """A panel's axes of a figure :func:`generate_figure` made."""
    return cell_axes(fig, LAYOUT, panel)


def generate_figure(
    tables: Mapping[str, pd.DataFrame],
    stretch: diagram.Stretch,
    behavior: diagram.Behavior,
) -> Figure:
    """Draw the figure from :func:`read_inputs`'s tables,
    :func:`read_stretch`'s stretch and :func:`read_behavior`'s behavior over
    it: panel a above the summary panels,
    laid out by :data:`LAYOUT`, the kinds named above the panels, its letters
    placed and its placement checked.

    Raises
    ------
    ValueError
        If a text runs into another or a panel into another
        (``check_placement``), or a table lacks a curve a panel draws.
    """
    fig, axes = grid_figure(
        LAYOUT, above=DIAGRAM_ABOVE, axes_height=SUMMARY_AXES_HEIGHT
    )
    for panel, draw in DRAW.items():
        draw(axes[panel], tables)
    first = draw_diagram(fig, stretch, behavior)
    draw_kind_legend(fig, events_by_kind(tables["plain_rates"]))
    letter_panels(fig, axes, LAYOUT, first=[first])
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
    behavior, behavior_record = read_behavior(stretch)
    fig = generate_figure(read_inputs(run_dir), stretch, behavior)
    check_journal_limits(fig)
    logging.info(f"Saving to {args.output_dir}...")
    save_figure(fig, "supp_figure04", base_dir=args.output_dir)
    record = figure_record(run_dir, TABLES, produced_by(__file__))
    record["stretch"] = stretch.record()
    record["behavior"] = behavior_record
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
