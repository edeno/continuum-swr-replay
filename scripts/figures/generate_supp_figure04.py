#!/usr/bin/env python
"""Generate Supplementary Figure S4, the supplement to Figure 4: the other
effects on the rate of SWR and No SWR events at the wells, from the stored
summaries of the rate series run Figures 3 and 5 read.

Drawn as the rate panels of Figures 3 and 5 are: rate ratios on log axes, No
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
        (the ratio axis from the mean curves' decades, not below 0.001),
        which was Figure 4b. Both panels' time axes are linear, 0 to 10 s
        (the lead, 2026-12-02), the curves at their stored points joined.
    d — value, per SD of value over the visits (the value-only model,
        ``Q-value``).
    e — uncertainty, per SD of uncertainty over the visits, in the joint
        model with the uncertainty slope (``joint:unc``: the uncertainty left
        the joint model, the lead's decision of 2026-12-03); a run without
        that variant (made before 2026-12-03) has its axes and title and a
        note in place of the dots.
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
    i — prediction of held-out visits by the variants of the joint model
        (``rate_series_comparison.SUPPLEMENT_HELDOUT_TERMS``): the gain of
        each variant against ``joint`` (the uncertainty slope,
        ``joint:unc``; the value as a smooth in place of its straight line,
        ``joint:value-smooth``; the slope on the log evidence count,
        ``joint:evidence``), in nats per held-out event, No SWR then SWR, a
        dot per animal and the mean over the animals with its interval, on
        panel p's axis and from its held-out stage
        (``rate_series_panels.heldout_tables``, ``draw_term_gains``); a variant the stage did not
        score (a run made before 2026-12-03) keeps its place and label with
        nothing drawn.

A second page (``supp_figure04_page2``) shows the events themselves, the
way spike rasters are drawn (the lead, 2026-12-02: "put them in the
supplement for now"; Mallory et al. 2025 draw replay counts by trial and
time this way), from the run's ``rates`` stage (``event_rasters``):

    j — every visit of every animal aligned to arrival, kinds in their own
        cells (No SWR, SWR): the rewarded visits above the unrewarded ones,
        each block sorted by the visit's length and pooled into 200
        row-bins of equal numbers of visits, the time in cells of 0.25 s; a
        pixel is the starts of the kind in the cell over the row-bin's
        visits still at the well at the cell's start, per second
        (``raster_density__arrival``, ``event_rasters.pool_density``), gray
        where no visit is at risk, white to the kind's color (one scale per
        kind, to its 99th percentile, the color bars under l); the row-bins'
        mean visit length a thin line (the leaving edge). Under each, the
        observed rate over the animals (rewarded solid, unrewarded dashed;
        ``observed_rates__over_animals__animal``). The unrewarded visits are
        short (median under about 1 s; under one in ten lasts beyond 2 s).
    k — the same aligned to leaving, 3 s to 0 (the line: the arrival edge).
    l — one session, by the time since arrival, kinds in their own cells: a
        row per visit (rewarded above unrewarded, each by length), a short
        line at each start, the time after the visit's end gray, a light
        mark at each pump onset (``raster_visits``, ``raster_events``). The
        session by a stated rule (``event_rasters.choose_example_session``):
        the middle animal by visits, its session nearest its medians.

A third page (``supp_figure04_page3``) holds the rate panels that no main
figure draws since the lead regrouped Figures 3 to 5 by subject (2026-12-04;
Figure 4d's model cell and 4h to j before), drawn by
``rate_series_panels``' functions as the main figure drew them:

    m — before leaving, the model: the leaving curve of each kind and,
        dashed, the drop that the event rule alone gives (the mean over the
        animals of the centered drop, ``event_rule_drop.drop_over_animals``).
    n — reward on earlier visits, by visits back.
    o — over the session, by the visit number, to visit 180.
    p — prediction of held-out visits across the page's width: each term's
        gain (``rate_series_comparison.HELDOUT_TERMS``), in nats per held-out
        event, No SWR then SWR, a dot per animal and the mean over the
        animals with its interval, read from the run's held-out stage.

The figure saves beside itself what it read
(``supp_figure04.provenance.json``; the third page's under ``page3``). With ``--run-dir`` it is drawn from that
run and its one held-out stage, as Figures 3 and 5 are.

Usage
-----
    python scripts/figures/generate_supp_figure04.py
    python scripts/figures/generate_supp_figure04.py --run-dir <a rate series run>
"""

import argparse
import json
import logging
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import continuum_swr_replay.visualization.figure_utilities as figure_utilities
from continuum_swr_replay import paths
from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr
from continuum_swr_replay.analysis.replay_models.rate.event_rasters import (
    choose_example_session,
)
from continuum_swr_replay.analysis.replay_models.rate.rate_series_comparison import (
    HELDOUT_TERMS,
    SUPPLEMENT_HELDOUT_TERMS,
)
from continuum_swr_replay.runs.fit_provenance import fit_provenance_path
from continuum_swr_replay.runs.io import sha256_file, write_json
from continuum_swr_replay.runs.provenance import produced_by
from continuum_swr_replay.visualization import raster_panels as rp
from continuum_swr_replay.visualization import rate_covariate_diagram as diagram
from continuum_swr_replay.visualization.figure_utilities import save_figure
from continuum_swr_replay.visualization.palettes import REFERENCE_COLOR
from continuum_swr_replay.visualization.panel_layout import place_letters
from continuum_swr_replay.visualization.publication_style import (
    SMALL_SIZE,
    check_journal_limits,
    check_placement,
    set_publication_style,
)
from continuum_swr_replay.visualization.rate_series_panels import (
    BY_ANIMAL,
    GAIN_LIMITS,
    GAIN_LINEAR,
    GAIN_TICKS,
    HELDOUT_GAINS,
    HELDOUT_SUMMARY,
    JOINT,
    KINDS,
    LEFT,
    RIGHT,
    SUMMARIES,
    VALUE_GROUPS,
    cell_axes,
    check_same_fits,
    decade_ratio_axis,
    draw_both_kinds,
    draw_drift,
    draw_kind_legend,
    draw_leaving,
    draw_reward_history,
    draw_term_gains,
    draw_values,
    draw_wells,
    events_by_kind,
    figure_record,
    grid_figure,
    heldout_tables,
    letter_panels,
    mark_support,
    only_heldout_dir,
    over_animals,
    ratio_axis,
    read_heldout_scores,
    read_summaries,
    set_title,
    summaries_record,
    two_line_groups,
    values_over_animals,
    visit_time_axis,
)
from continuum_swr_replay.visualization.rate_series_panels import (
    draw_heldout as draw_terms_heldout,
)
from scripts.figures._covariate_stretch import read_stretch  # noqa: E402

figure_utilities.set_figure_defaults(context="paper")
set_publication_style()

VALUE_ONLY = "Q-value"
"""The value-only model, whose value panel d draws."""

UNCERTAINTY_MODEL = "joint:unc"
"""The joint model with the uncertainty slope (``visit_rate.VARIANTS``),
whose uncertainty panel e draws."""

RULE_CHANGE = "count_effect_curves_trials_since_block_change"
PATCH_STAY = "count_effect_curves_visits_since_patch_entry"

LAYOUT = (
    ("reward", "arrival", "value", "uncertainty"),
    ("rule_change", "patch_stay", "wells", "heldout"),
)
"""The figure's rows, each its panels left to right, two rows of four
across the full width (no empty cell); the panels are lettered in reading
order. A panel is added by naming it in a row and in :data:`DRAW`."""

RASTER_TABLES = (
    "raster_density__arrival",
    "raster_density__leaving",
    "raster_visits",
    "raster_events",
    over_animals("observed_rates"),
)
"""The second page's tables, of the run's ``rates`` stage (or of the folder
``--rates-dir`` names)."""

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

#: Panel a's place (in): the room above the summary rows that it takes, its
#: top below the figure's top, the left edge of its tracks (the labels left of
#: it) and their width (the margin right of it holds the tracks' notes).
DIAGRAM_ABOVE = 3.865
DIAGRAM_TOP, DIAGRAM_LEFT, DIAGRAM_WIDTH = 0.4, 1.3, 4.7
#: The summary rows' axes height (in), below the rate series' default so the
#: figure stays within the page height with panel a above it.
SUMMARY_AXES_HEIGHT = 1.05


def heldout_dir() -> Path:
    """The pinned held-out stage (:data:`paths.RATE_SERIES_HELDOUT`), whose
    gains of the variants panel i draws and whose terms' gains panel p draws."""
    run, settings = paths.RATE_SERIES_HELDOUT
    return paths.rate_series_root() / run / "heldout" / settings


def read_inputs(
    run_dir: Path | None = None, heldout: Path | None = None
) -> dict[str, pd.DataFrame]:
    """The summary tables :data:`TABLES` of the run ``run_dir`` (by default
    the pinned run, ``paths.rate_series_root() / paths.RATE_SERIES_RUN``),
    the values of :data:`UNCERTAINTY_MODEL` when the run has them (a run
    made before 2026-12-03 has not), and panel i's gains of
    ``SUPPLEMENT_HELDOUT_TERMS`` from the held-out stage ``heldout`` (by
    default the pinned one, :func:`heldout_dir`), whose run must
    have the same fits as ``run_dir`` (``check_same_fits``)."""
    if run_dir is None:
        run_dir = paths.rate_series_root() / paths.RATE_SERIES_RUN
    if heldout is None:
        heldout = heldout_dir()
    uncertainty = values_over_animals(UNCERTAINTY_MODEL)
    stored = (Path(run_dir) / SUMMARIES / f"{uncertainty}.parquet").is_file()
    tables = read_summaries(run_dir, (*TABLES, *([uncertainty] if stored else [])))
    heldout_run = Path(heldout).parents[1]
    check_same_fits(run_dir, heldout_run)
    plan = json.loads((heldout_run / "run.json").read_text())
    scores = read_heldout_scores(heldout)
    return tables | heldout_tables(
        scores, plan["n_draws"], plan["seed"], SUPPLEMENT_HELDOUT_TERMS
    )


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
    from continuum_swr_replay.analysis.event_definition.analyzed_time import (
        read_dot_with_swr_source,
    )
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
    # through the SWR source: the SWRs drawn are the analyses', not the
    # decode's stored ripple labels
    frame = read_dot_with_swr_source(files.data_over_time)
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
    visit_time_axis(ax, "arrival")
    decade_ratio_axis(ax, floor=ARRIVAL_FLOOR)
    mark_support(ax, tables, "reward_effect_curves", "time_since_arrival_s")
    set_title(ax, "Reward on this visit, model\n(rewarded over unrewarded)")


def draw_arrival(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """The arrival curve of each kind, on a decade axis from the mean curves
    (not below :data:`ARRIVAL_FLOOR`)."""
    draw_both_kinds(ax, tables, "clock_curves", "point", term=vr.ARRIVAL_TERM)
    visit_time_axis(ax, "arrival")
    decade_ratio_axis(ax, floor=ARRIVAL_FLOOR)
    set_title(ax, "Time course of a visit\n(model)")


def draw_value(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    draw_values(ax, tables, vr.VALUE, "per_visit_sd", VALUE_ONLY)
    two_line_groups(ax)
    ratio_axis(ax, 0.82, 1.12, [0.85, 0.9, 1, 1.1], "Rate ratio\nper SD of value")
    set_title(ax, "Value\n(value-only model)")


def draw_uncertainty(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel e: the uncertainty slope of :data:`UNCERTAINTY_MODEL`; without
    its values (a run made before 2026-12-03), the axes, the groups and the
    title with a note in place of the dots."""
    if values_over_animals(UNCERTAINTY_MODEL) in tables:
        draw_values(ax, tables, vr.UNCERTAINTY, "per_visit_sd", UNCERTAINTY_MODEL)
    else:
        ax.set_xticks(
            range(len(VALUE_GROUPS)),
            [label for *_, label in VALUE_GROUPS],
            rotation=30,
            ha="right",
        )
        ax.set_xlim(-0.5, len(VALUE_GROUPS) - 0.4)
        not_in_run(ax, f"no {UNCERTAINTY_MODEL} fit")
    two_line_groups(ax)
    ratio_axis(ax, 0.82, 1.15, [0.85, 0.9, 1, 1.1], "Rate ratio\nper SD of uncertainty")
    set_title(ax, "Uncertainty\n(joint model with it)")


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


def not_in_run(ax: Axes, what: str) -> None:
    """The note of a panel whose model the run does not hold, above its
    reference line (``gid`` ``"not in this run"``)."""
    ax.text(
        0.5, 0.8, f"Not in this run\n({what})", transform=ax.transAxes,
        ha="center", va="center", fontsize=SMALL_SIZE, color=REFERENCE_COLOR,
        gid="not in this run",
    )  # fmt: skip


#: The rotation of panel i's term labels (deg): three labels side by side do
#: not fit the cell's width, and at a steeper slant the longest label makes
#: the page taller than the journal's limit.
TERM_ROTATION = 20


def draw_heldout(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel i: each variant's held-out gain against ``joint``
    (``SUPPLEMENT_HELDOUT_TERMS``), No SWR then SWR, a dot per animal and
    the mean over the animals with its interval, on panel p's axis; a
    variant with no gain stored is an empty entry with its label."""
    gains, summary = tables[HELDOUT_GAINS], tables[HELDOUT_SUMMARY]
    stored = set(gains["comparison"])
    (planned,) = tables["plain_rates"]["animals_planned"].unique()
    draw_term_gains(
        ax, gains[gains["fit_by"] == BY_ANIMAL],
        summary[summary["fit_by"] == BY_ANIMAL],
        tuple((label, c if c in stored else ()) for label, c in SUPPLEMENT_HELDOUT_TERMS),
        sorted(planned.split(",")),
        linear=GAIN_LINEAR, limits=GAIN_LIMITS, ticks=GAIN_TICKS,
    )  # fmt: skip
    # each label on one line, slanted from its tick, so that none runs into
    # the next (as the content supplement's panel of every term)
    ax.set_xticklabels(
        [label for label, _ in SUPPLEMENT_HELDOUT_TERMS], rotation=TERM_ROTATION,
        ha="right", rotation_mode="anchor",
    )  # fmt: skip
    if not stored:
        not_in_run(ax, "no variant scored")
    ax.set_ylabel("Held-out gain\n(nats per event)")
    set_title(ax, "Variants against\nthe joint model")


DRAW = {
    "reward": draw_reward,
    "arrival": draw_arrival,
    "value": draw_value,
    "uncertainty": draw_uncertainty,
    "rule_change": draw_rule_change,
    "patch_stay": draw_patch_stay,
    "wells": draw_well_levels,
    "heldout": draw_heldout,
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


#: The second page's height (in), its rows' heights (in: the densities, the
#: rates under them, the gap between i, j and k, the session raster), the
#: gap between a panel's rows and the color bars' height (in).
PAGE2_HEIGHT = 7.1
PAGE2_ROWS = (2.5, 0.75, 0.62, 2.2)
PAGE2_HSPACE, BAR_HEIGHT = 0.1, 0.07


def generate_raster_figure(tables: Mapping[str, pd.DataFrame]) -> Figure:
    """The second page: panels j (arrival density) and k (leaving density),
    each kind's color bar above its own image column, the rates under them,
    and l (one session) across the page's width; letters from j, its
    placement checked.

    Raises
    ------
    ValueError
        If a text runs into another or a panel into another
        (``check_placement``).
    """
    fig = plt.figure(figsize=(6.5, PAGE2_HEIGHT), layout="none")
    outer = fig.add_gridspec(
        len(PAGE2_ROWS), 2, height_ratios=PAGE2_ROWS, left=LEFT, right=RIGHT,
        top=0.93, bottom=0.07, hspace=PAGE2_HSPACE, wspace=0.28,
    )  # fmt: skip
    densities = {
        clock: tables[f"raster_density__{clock}"] for clock in ("arrival", "leaving")
    }
    summary = tables[over_animals("observed_rates")]
    panels = {}
    for col, (letter, clock) in enumerate((("j", "arrival"), ("k", "leaving"))):
        top = outer[0, col].subgridspec(1, 2, wspace=0.08)
        low = outer[1, col].subgridspec(1, 2, wspace=0.08)
        axes = []
        for k, kind in enumerate(KINDS):
            ax = fig.add_subplot(top[k])
            image = rp.draw_density(
                ax, densities[clock], kind, rp.density_vmax(densities, kind),
                label_blocks=(k == 0 and clock == "arrival"),
            )  # fmt: skip
            ax.set_xlabel("")
            ax.tick_params(labelbottom=False)
            # the kind's color bar directly above its image, its unit the label
            height = BAR_HEIGHT / ax.get_position().height / PAGE2_HEIGHT
            cax = ax.inset_axes([0.0, 1.06, 1.0, height])
            bar = fig.colorbar(image, cax=cax, orientation="horizontal")
            cax.xaxis.set_ticks_position("top")
            cax.xaxis.set_label_position("top")
            bar.set_label(
                f"{kind}: events per s\nper visit at risk", fontsize=SMALL_SIZE
            )
            bar.ax.tick_params(labelsize=SMALL_SIZE, pad=1)
            under = fig.add_subplot(low[k], sharex=ax)
            rp.draw_observed_rate(under, summary, kind, clock)
            if k:
                under.tick_params(labelleft=False)
                under.set_xlabel("")
            axes += [ax, under, cax]
        axes[0].set_ylabel("Visits, by length")
        axes[1].set_ylabel("Events\nper second")
        panels[letter] = axes
        lows = axes[1::3]
        top_rate = max(max(line.get_ydata()) for a in lows for line in a.lines)
        for a in lows:
            a.set_ylim(0, 1.05 * top_rate)
    visits = tables["raster_visits"].drop_duplicates(
        ["animal", "session_date", "epoch", "visit"]
    )
    events = tables["raster_events"]
    key = choose_example_session(visits, events)
    keys = ["animal", "session_date", "epoch"]
    one = visits[(visits[keys] == pd.Series(key, index=keys)).all(axis=1)]
    one_events = events[(events[keys] == pd.Series(key, index=keys)).all(axis=1)]
    # k across the page: its two cells wide, room at the right for the blocks
    session = outer[3, :].subgridspec(1, 3, width_ratios=[1, 1, 0.22], wspace=0.06)
    axes = []
    for k, kind in enumerate(KINDS):
        ax = fig.add_subplot(session[k])
        rp.draw_session_raster(ax, one, one_events, kind, label_blocks=k == 1)
        ax.set_title(kind, fontsize=SMALL_SIZE)
        axes.append(ax)
    axes[0].set_ylabel(f"Visits of one session\n({key[0]} {key[1]} {key[2]})")
    panels["l"] = axes
    fig.draw_without_rendering()
    place_letters(fig, panels, ["jk", "l"], ["jl"])
    check_placement(fig, panels)
    return fig


# --- The third page: m to p --------------------------------------------------

PAGE3_LAYOUT = (("leaving", "reward_history", "drift"), ("heldout_terms",))
"""The third page's rows (the lead, 2026-12-04: the rate panels no main
figure draws since the figures were regrouped by subject, Figure 4d's model
cell and 4h to j before), lettered from m in reading order."""

PAGE3_TABLES = (
    "plain_rates",
    "clock_curves",
    over_animals("clock_curves"),
    "event_rule_drop",
    "lag_curves",
    over_animals("lag_curves"),
    "drift_curves",
    over_animals("drift_curves"),
)
"""The summary tables of the run the third page reads."""

#: The third page's axes height and row gap (in): room under m to o for
#: their two-line labels and above p for its title.
PAGE3_AXES_HEIGHT, PAGE3_ROW_GAP = 1.05, 0.85


def read_page3_inputs(
    run_dir: Path | None = None, heldout: Path | None = None
) -> dict[str, pd.DataFrame]:
    """The third page's tables: :data:`PAGE3_TABLES` of the run ``run_dir``
    (by default ``paths.RATE_SERIES_RUN``) and the held-out gains of
    ``HELDOUT_TERMS`` from the held-out stage ``heldout`` (by default
    :func:`heldout_dir`), whose run must have the same fits as ``run_dir``."""
    if run_dir is None:
        run_dir = paths.rate_series_root() / paths.RATE_SERIES_RUN
    if heldout is None:
        heldout = heldout_dir()
    heldout_run = Path(heldout).parents[1]
    check_same_fits(run_dir, heldout_run)
    plan = json.loads((heldout_run / "run.json").read_text())
    scores = read_heldout_scores(heldout)
    return read_summaries(run_dir, PAGE3_TABLES) | heldout_tables(
        scores, plan["n_draws"], plan["seed"], HELDOUT_TERMS
    )


def generate_page3_figure(tables: Mapping[str, pd.DataFrame]) -> Figure:
    """The third page: m, the model's leaving curve with the drop the event
    rule alone gives; n, the reward on earlier visits; o, the change over the
    session; p, the held-out gains of each term across the page's width;
    the kinds named above, letters from m, the placement checked.

    Raises
    ------
    ValueError
        If a text runs into another or a panel into another
        (``check_placement``), or a table lacks a curve a panel draws.
    """
    fig, axes = grid_figure(
        PAGE3_LAYOUT, axes_height=PAGE3_AXES_HEIGHT, row_gap=PAGE3_ROW_GAP
    )
    draw_leaving(axes["leaving"], tables)
    set_title(axes["leaving"], "Before leaving, model")
    draw_reward_history(axes["reward_history"], tables)
    draw_drift(axes["drift"], tables)
    draw_terms_heldout(axes["heldout_terms"], tables)
    draw_kind_legend(fig, events_by_kind(tables["plain_rates"]))
    letter_panels(fig, axes, PAGE3_LAYOUT, start="m")
    return fig


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("paper/figures/supp_figure04")
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="The rate series run, drawn with its one held-out stage "
        "(default: paths.RATE_SERIES_RUN and paths.RATE_SERIES_HELDOUT).",
    )
    parser.add_argument(
        "--rates-dir",
        type=Path,
        default=None,
        help="A folder whose summaries/ hold the second page's tables "
        "(default: the run's own).",
    )
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    run_dir = args.run_dir or paths.rate_series_root() / paths.RATE_SERIES_RUN
    heldout = only_heldout_dir(run_dir) if args.run_dir else heldout_dir()
    stretch, cohorts = read_stretch(run_dir)
    behavior, behavior_record = read_behavior(stretch)
    tables = read_inputs(run_dir, heldout)
    fig = generate_figure(tables, stretch, behavior)
    check_journal_limits(fig)
    logging.info(f"Saving to {args.output_dir}...")
    save_figure(fig, "supp_figure04", base_dir=args.output_dir)
    uncertainty = values_over_animals(UNCERTAINTY_MODEL)
    read = (*TABLES, *([uncertainty] if uncertainty in tables else []))
    record = figure_record(run_dir, read, produced_by(__file__))
    scores = heldout / "summary" / "scores.parquet"
    record["heldout"] = {
        "run": heldout.parents[1].name,
        "settings": heldout.name,
        "scores": {
            "sha256": sha256_file(scores),
            "git_hash": json.loads(fit_provenance_path(scores).read_text())["git_hash"],
        },
        "comparisons": sorted(set(tables[HELDOUT_GAINS]["comparison"])),
    }
    record["stretch"] = stretch.record()
    record["behavior"] = behavior_record
    record["cohorts"] = {
        path.name: {
            "sha256": sha256_file(path),
            "git_hash": json.loads(fit_provenance_path(path).read_text())["git_hash"],
        }
        for path in cohorts
    }
    page3_tables = read_page3_inputs(run_dir, heldout)
    page3 = generate_page3_figure(page3_tables)
    check_journal_limits(page3)
    save_figure(page3, "supp_figure04_page3", base_dir=args.output_dir)
    plt.close(page3)
    record["page3"] = {
        "tables": summaries_record(run_dir, PAGE3_TABLES),
        "comparisons": sorted(set(page3_tables[HELDOUT_GAINS]["comparison"])),
    }
    rates_dir = args.rates_dir or run_dir
    page2 = generate_raster_figure(read_summaries(rates_dir, RASTER_TABLES))
    check_journal_limits(page2)
    save_figure(page2, "supp_figure04_page2", base_dir=args.output_dir)
    plt.close(page2)
    record["rates"] = {
        "folder": str(rates_dir) if args.rates_dir else run_dir.name,
        "tables": summaries_record(rates_dir, RASTER_TABLES),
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
