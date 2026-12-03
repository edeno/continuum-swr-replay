#!/usr/bin/env python
"""Generate Figure 4: what the rate of SWR and No SWR events follows at the
wells, from the stored summaries of a rate series run (``docs/rate_series.md``).

The panels follow six steps, the same as Figure 5's, so that the text reads
each figure left to right (the lead, 2026-12-02): across the visit; reward,
the data then the model; before leaving; after a past event; the longer
history; the held-out summary. The observed panels (a, b, d's first cell)
are each animal's events of a kind over its at-risk seconds in each cell of a
visit clock, nothing adjusted, as the run's ``rates`` stage stores them
(``plain_rates.observed_rates``: cells of 0.5 s on the time since arrival,
0.25 s on the time until leaving; no threshold, a cell with at-risk time and
no event a rate of 0; the lead's decision D51). The model panels are read
from the model with every term (``joint``), fit per animal, drawn as a rate
ratio on a log axis: No SWR and SWR overlaid, a thin line for each animal,
the mean over the animals and its simultaneous 95 % band over the animals
(``low`` to ``high`` of the summary, simultaneous over the curve's points,
not pointwise). Nothing is fitted here. The figure refuses a run that was not
read whole, or a summary that is not over every animal drawn beside it
(``rate_series_panels.check_complete``, ``check_drawn_summary``). Where a mean
curve leaves its axis, a triangle on the axis' edge in the kind's color marks
it (``rate_series_panels.mark_off_axis``); a band or an animal's line may run
past the axis unmarked. The kinds are named once, above the panels, with each
kind's number of events in the series' rows (``plain_rates``).

Every x axis is linear: the time since arrival from 0 to 8 s, the time until
leaving from 3 s to 0 (``rate_series_panels.visit_time_axis``), the time
since a past event's end from 0 to :data:`HISTORY_END_S`; a model curve is
drawn at its stored points, joined, and the axis' limits cut it.

    a — across the visit: each kind's observed rate over every visit
        together (``plain_rates.ALL_VISITS``), the two kinds on one axis, a
        thin line per animal and the mean thick, from 0.
    b — reward, the data: two cells close on one y axis (No SWR, SWR),
        rewarded (a rewarded visit from its pump onset on) solid and
        unrewarded (an omission) dashed, a thin line per animal and the mean
        over the animals that have a rate; the time of a rewarded visit
        before its pump onset is not drawn. After about 2 s the unrewarded
        lines rest on the few unrewarded visits that last that long (an
        unrewarded visit's median length is under about 1 s; under one in
        ten lasts beyond 2 s; the supplement's density images show it).
    c — reward, the model: the reward effect at the events' times
        (``rew_at_event_times``, the model with every term, animal fits: the
        rows of the reported ``rate_reward_at_events_joint_animal_*``
        values), a dot per animal and the mean with its 95 % interval, for
        No SWR, SWR and SWR over No SWR (``rate_series_panels.draw_values``,
        as Figure 5's level panels).
    d — before leaving: the observed rate over every visit by the time until
        leaving (first cell, the two kinds overlaid), and the model's
        leaving curve with the drop that the event rule alone gives (dashed;
        the mean over the animals of the centered drop,
        ``event_rule_drop.drop_over_animals``).
    e — after a SWR event, by the time since its end: the SWR rate (the SWR
        model's same-kind history curve) and the No SWR rate (the No SWR
        model's other-kind curve).
    f — after a No SWR event: the No SWR rate (same kind) and the SWR rate
        (other kind).
    g — the kind of the next event: the odds that an event is a SWR event (the
        kind model) after a SWR event and after a No SWR event, against no
        past event. The kind model is fit apart from the two rate models, so
        its curves estimate the ratio of the two curves of e and of f; they
        agree with it within their bands, not exactly.
    h — reward on earlier visits, by visits back.
    i — over the session, by the visit number, to visit 180
        (:data:`DRIFT_LAST_VISIT`): the curves run to 300, but from visit 190
        on four of the five animals have 10 or fewer visits per point.
    j — prediction of held-out visits, across the figure's width: each term's
        gain in held-out prediction, in nats per held-out event, from every
        held-out visit (5 folds of blocks of 5 consecutive visits; the curves'
        penalties held at the full fit's values), the terms in the order of
        the steps (``rate_series_comparison.HELDOUT_TERMS``). For each term,
        No SWR then SWR: a dot per animal (the animal fit's gain,
        ``rate_series_comparison.heldout_gains``) and the mean over the
        animals with its 95 % interval (``gain_summary``), on a symmetric log
        axis, linear within 0.01 of zero. The reward on this visit is B3
        against B1 (the reward step and its change with the time since
        arrival together); the slow changes are the three slow curves
        together, alone. The uncertainty is not among the terms (the lead's
        decision of 2026-12-03: it left the joint model); its gain, as the
        variant ``joint:unc`` against ``joint``, is in the supplement (S4i)
        with the other variants'. One animal's negative gain for the reward on this visit
        (chimi, SWR) comes from one visit of 18 minutes at one well (the
        lead's decision D52: the long stays are kept).

The run is :data:`paths.RATE_SERIES_RUN`; panel j reads the held-out stage
:data:`paths.RATE_SERIES_HELDOUT`, a draft of the same fits (refused when its
run's fits differ, ``rate_series_panels.check_same_fits``). The figure saves
beside itself what it read (``figure04.provenance.json``). The model's reward effect curve and
time course of a visit, and the change of the rate with value, uncertainty,
the rule change, the stay in a patch and the well, and the held-out gains of
the variants of the joint model, are the supplement's
(``generate_supp_figure04.py``).

Usage
-----
    python scripts/figures/generate_figure04.py
    python scripts/figures/generate_figure04.py --output-dir paper/figures/figure04
"""

import argparse
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

import continuum_swr_replay.visualization.figure_utilities as figure_utilities
from continuum_swr_replay import paths
from continuum_swr_replay.analysis.replay_models.rate import (
    rate_series_comparison as rsc,
)
from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr
from continuum_swr_replay.analysis.replay_models.rate.event_rule_drop import (
    drop_over_animals,
)
from continuum_swr_replay.analysis.replay_models.rate.plain_rates import ALL_VISITS
from continuum_swr_replay.analysis.replay_models.rate.rate_series_comparison import (
    HELDOUT_TERMS,
)
from continuum_swr_replay.analysis.replay_models.series_readings import (
    REWARD_AT_EVENT_TIMES,
)
from continuum_swr_replay.runs.fit_provenance import fit_provenance_path
from continuum_swr_replay.runs.io import sha256_file, write_json
from continuum_swr_replay.runs.provenance import produced_by
from continuum_swr_replay.visualization.figure_utilities import save_figure
from continuum_swr_replay.visualization.palettes import REFERENCE_COLOR
from continuum_swr_replay.visualization.publication_style import (
    SMALL_SIZE,
    check_journal_limits,
    set_publication_style,
)
from continuum_swr_replay.visualization.rate_series_panels import (
    ANIMAL_ALPHA,
    ANIMAL_LW,
    BY_ANIMAL,
    JOINT,
    KIND_MODEL,
    KINDS,
    MEAN_LW,
    cell_axes,
    check_finite,
    check_same_fits,
    decade_ratio_axis,
    draw_both_kinds,
    draw_curve,
    draw_kind_legend,
    draw_term_gains,
    draw_values,
    events_by_kind,
    figure_record,
    grid_figure,
    letter_panels,
    name_kinds,
    over_animals,
    rate_ratio,
    ratio_axis,
    read_heldout_scores,
    read_summaries,
    set_title,
    summaries_record,
    two_line_groups,
    values_over_animals,
    visit_time_axis,
)

figure_utilities.set_figure_defaults(context="paper")
set_publication_style()

LAYOUT = (
    ("all_rates", "no_swr_rates", "swr_rates", "reward_events"),
    ("leaving_observed", "leaving", "after_swr", "after_no_swr"),
    # g closes step 4 on the next row (its odds axis needs a cell's width);
    # the row's three panels share its full width
    ("next_kind", "reward_history", "drift"),
    ("heldout",),
)
"""The figure's rows, each its cells left to right, in the order of the six
steps (across the visit; reward, the data then the model; before leaving;
after a past event; the longer history; the held-out summary; the lead,
2026-12-02); the panels are lettered in reading order, the cells of
:data:`JOINED` one panel."""

JOINED = (("no_swr_rates", "swr_rates"), ("leaving_observed", "leaving"))
"""The cells that make one lettered panel."""

CLOSE = (("no_swr_rates", "swr_rates"),)
"""The cells that sit close on one y axis (``rate_series_panels.JOINED_GAP``);
d's two cells have their own y axes (events per second, a rate ratio)."""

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

OBSERVED_TABLES = ("observed_rates", over_animals("observed_rates"))
"""Panels a and b's tables, of the run's ``rates`` stage (or of the folder
``--rates-dir`` names)."""

#: The dash and width of the drop that the event rule alone gives, as Figure
#: 3f's line of even content.
DROP_DASH, DROP_LW = (0, (4, 2)), 0.6

#: The end (s) of the event history panels' linear time axis: the curves'
#: structure lies within half a second of the past event's end; the stored
#: curves run to 4.5 s, flat past 0.5 s.
HISTORY_END_S = 0.5
#: Their ratio axis and its ticks.
HISTORY_RATIO = (0.3, 9, [0.5, 1, 2, 4, 8])


#: The tables of panel j that :func:`heldout_tables` adds.
HELDOUT_GAINS, HELDOUT_SUMMARY = "heldout_gains", "heldout_gain_summary"


def heldout_dir() -> Path:
    """The pinned held-out stage's settings folder
    (:data:`paths.RATE_SERIES_HELDOUT`)."""
    run, settings = paths.RATE_SERIES_HELDOUT
    return paths.rate_series_root() / run / "heldout" / settings


def heldout_tables(
    scores: pd.DataFrame,
    n_draws: int,
    seed: int,
    terms: Sequence[tuple[str, str]] | None = None,
) -> dict[str, pd.DataFrame]:
    """The gains of the comparisons of ``terms`` (by default
    :data:`HELDOUT_TERMS`) whose two models the scores hold, in each animal
    unit (``rate_series_comparison.heldout_gains``) and over the animals
    (``gain_summary``). A comparison of a model the run did not score (a
    variant of the joint model in a run made before 2026-12-03) has no row:
    panel j refuses its term, the supplement's held-out panel draws it
    empty.

    Parameters
    ----------
    scores : pd.DataFrame
        The held-out scores (``rate_series_panels.read_heldout_scores``); the
        day units are left out.
    n_draws, seed : int
        The held-out run's (``run.json``), for ``gain_summary``.
    terms : sequence of (str, str), optional
        Each term's label and comparison.

    Returns
    -------
    dict[str, pd.DataFrame]
        :data:`HELDOUT_GAINS` and :data:`HELDOUT_SUMMARY` (with no row when
        no comparison's models are scored).

    Raises
    ------
    ValueError
        If a term's comparison is not one of the series'.
    """
    terms = HELDOUT_TERMS if terms is None else terms
    declared = {c.name: c for c in rsc.COMPARISONS}
    unknown = [name for _, name in terms if name not in declared]
    if unknown:
        raise ValueError(
            f"The figure names comparisons the series does not have: {unknown}"
        )
    animal = scores[scores["fit_by"] == BY_ANIMAL]
    scored = set(animal["model"])
    comparisons = [
        declared[name]
        for _, name in terms
        if {declared[name].model, declared[name].against} <= scored
    ]
    if not comparisons:
        empty = pd.DataFrame(columns=["comparison", "fit_by", "kind"])
        return {HELDOUT_GAINS: empty, HELDOUT_SUMMARY: empty}
    gains = rsc.heldout_gains(animal, comparisons)
    summary = rsc.gain_summary(gains, n_draws=n_draws, seed=seed)
    return {HELDOUT_GAINS: gains, HELDOUT_SUMMARY: summary}


def read_inputs(
    run_dir: Path | None = None,
    heldout: Path | None = None,
    rates_dir: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """The summary tables :data:`TABLES` of the run ``run_dir`` (by default
    the pinned run, ``paths.rate_series_root() / paths.RATE_SERIES_RUN``),
    :data:`OBSERVED_TABLES` from ``rates_dir``'s ``summaries/`` (by default
    the run's) and panel j's tables (:func:`heldout_tables`) from the
    held-out stage ``heldout`` (by default :func:`heldout_dir`), whose run
    must have the same fits as ``run_dir`` (``check_same_fits``)."""
    if run_dir is None:
        run_dir = paths.rate_series_root() / paths.RATE_SERIES_RUN
    if heldout is None:
        heldout = heldout_dir()
    tables = read_summaries(run_dir, TABLES) | read_summaries(
        rates_dir or run_dir, OBSERVED_TABLES
    )
    heldout_run = Path(heldout).parents[1]
    check_same_fits(run_dir, heldout_run)
    plan = json.loads((heldout_run / "run.json").read_text())
    scores = read_heldout_scores(heldout)
    return tables | heldout_tables(scores, plan["n_draws"], plan["seed"])


#: The reward states panels a and b draw and their line styles: rewarded
#: solid, unrewarded dashed (``plain_rates.OBSERVED_STATES``).
STATE_STYLES = {"rewarded": "-", "unrewarded": "--"}

#: The room above the highest drawn rate, as a share of it.
RATE_HEADROOM = 1.08


def draw_observed_rates(
    ax: Axes,
    rates: pd.DataFrame,
    summary: pd.DataFrame,
    kind: str,
    axis: str = "arrival",
    styles: Mapping[str, str] = STATE_STYLES,
) -> None:
    """One kind's observed events per second by a visit clock (the rows of
    ``axis``; each point its cell's middle), each state of ``styles`` in its
    style and the kind's color: each animal's rate thin over its cells with
    a rate and the mean over the animals that have one thick, at every cell
    where one does; the clock's linear axis.

    Parameters
    ----------
    ax : Axes
    rates, summary : pd.DataFrame
        ``plain_rates.observed_rates`` and ``summarize_observed_rates``.
    kind : str
        ``"No SWR"`` or ``"SWR"``.

    Raises
    ------
    ValueError
        If a state has no cell with a mean, or a drawn rate is not finite.

    Notes
    -----
    The lines carry ``gid`` ``"<kind>|<state>|<animal>"`` and
    ``"<kind>|<state>|mean"``.
    """
    color = KINDS[kind]
    for state, style in styles.items():
        over = summary[
            (summary["kind"] == kind)
            & (summary["state"] == state)
            & (summary["axis"] == axis)
        ]
        over = over[np.isfinite(over["estimate"].to_numpy(dtype=float))]
        if over.empty:
            raise ValueError(f"No cell has a mean {state} {kind} rate to draw.")
        over = over.sort_values("cell")
        drawn = rates[
            (rates["kind"] == kind)
            & (rates["state"] == state)
            & (rates["axis"] == axis)
            & rates["cell"].isin(over["cell"])
            & np.isfinite(rates["rate"].to_numpy(dtype=float))
        ]
        check_finite(drawn, ["rate"], "observed rates")
        for animal, rows in drawn.groupby("animal"):
            rows = rows.sort_values("cell")
            ax.plot(
                rows["point"],
                rows["rate"],
                ls=style,
                color=color,
                lw=ANIMAL_LW,
                alpha=ANIMAL_ALPHA,
                gid=f"{kind}|{state}|{animal}",
            )
        ax.plot(
            over["point"],
            over["estimate"],
            ls=style,
            color=color,
            lw=MEAN_LW,
            gid=f"{kind}|{state}|mean",
        )
    visit_time_axis(ax, axis)
    ax.set_ylabel("Events per second")
    set_title(ax, f"{kind} events")


#: Panels a and d's state: every visit together (``plain_rates.ALL_VISITS``).
ALL_STYLE = {ALL_VISITS: "-"}


def draw_all_rates(
    ax: Axes, tables: Mapping[str, pd.DataFrame], axis: str, title: str
) -> None:
    """Panel a (``axis`` ``"arrival"``) or d's first cell (``"leaving"``):
    each kind's observed events per second over every visit together, the
    two kinds overlaid, a thin line per animal and the mean thick, on a
    linear y axis from 0."""
    rates = tables["observed_rates"]
    summary = tables[over_animals("observed_rates")]
    for kind in KINDS:
        draw_observed_rates(ax, rates, summary, kind, axis, ALL_STYLE)
    ax.set_ylim(0, RATE_HEADROOM * max(max(line.get_ydata()) for line in ax.lines))
    set_title(ax, title)


def draw_reward_events(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel c: the model's reward effect at the events' times
    (``rew_at_event_times``, the model with every term, animal fits; the rows
    the reported ``rate_reward_at_events_joint_animal_*`` values are read
    from): a dot per animal, the mean and its 95 % interval, for No SWR, SWR
    and SWR over No SWR, as a rate ratio on a log axis
    (``rate_series_panels.draw_values``, as Figure 5's level panels)."""
    draw_values(ax, tables, REWARD_AT_EVENT_TIMES, "per_raw_unit", JOINT)
    two_line_groups(ax)
    ratio_axis(ax, 0.5, 4, [0.5, 1, 2, 4], "Rate ratio\n(rewarded vs not)")
    set_title(ax, "Reward, model:\nat the events' times")


def draw_rates(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel b's two cells (:data:`RATE_PANELS`) from the stored observed
    rates, close on one y axis from 0 labeled once, the reward states named
    in its SWR cell, in its empty upper left."""
    rates = tables["observed_rates"]
    summary = tables[over_animals("observed_rates")]
    for panel, kind in RATE_PANELS.items():
        draw_observed_rates(axes[panel], rates, summary, kind)
    top = RATE_HEADROOM * max(
        max(line.get_ydata()) for panel in RATE_PANELS for line in axes[panel].lines
    )
    for panel in RATE_PANELS:
        axes[panel].set_ylim(0, top)
    axes["swr_rates"].tick_params(labelleft=False)
    axes["swr_rates"].set_ylabel("")
    handles = [
        Line2D([], [], color=REFERENCE_COLOR, ls=style, lw=MEAN_LW)
        for style in STATE_STYLES.values()
    ]
    axes["swr_rates"].legend(
        handles,
        [state.capitalize() for state in STATE_STYLES],
        loc="upper left",
        frameon=False,
        fontsize=SMALL_SIZE,
        handlelength=2.0,
    )


#: Panel b's cells and the kind each draws.
RATE_PANELS = {"no_swr_rates": "No SWR", "swr_rates": "SWR"}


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
    visit_time_axis(ax, "leaving")
    decade_ratio_axis(ax)
    set_title(ax, "Model")


def draw_reward_history(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    draw_both_kinds(ax, tables, "lag_curves", "lag")
    ax.set_xticks([1, 2, 4, 6, 8, 10])
    ax.set_xlabel("Visits back")
    ratio_axis(ax, 0.78, 1.12, [0.8, 0.9, 1, 1.1])
    set_title(ax, "Reward on earlier visits\n(rewarded over unrewarded)")


#: The last visit number panel i shows. The curves run to visit 300 (the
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
"""Panel g's y label: the odds against those with no past event within the
history's reach."""

KIND_ORDER = ("SWR", "No SWR")
"""The past kinds in panel order: f after a SWR event, g after a No SWR event,
and h's curves in the same order."""


def history_time_axis(ax: Axes) -> None:
    """The event history panels' linear time axis, from the past event's end
    to :data:`HISTORY_END_S`."""
    ax.set_xlim(0, HISTORY_END_S)
    ax.set_xticks(np.arange(0, HISTORY_END_S + 1e-9, 0.1))
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax.set_xlabel(HISTORY_XLABEL)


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
    history_time_axis(ax)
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
    history_time_axis(ax)
    ratio_axis(ax, *HISTORY_RATIO, NEXT_KIND_LABEL)
    set_title(ax, "Kind of the next event")
    name_kinds(ax, {past: f"After {past}" for past in KIND_ORDER}, 0.42, 0.98)


#: Panel j's y axis: the symmetric log axis' linear part (nats per event),
#: its limits and its ticks.
GAIN_LINEAR, GAIN_LIMITS = 0.01, (-0.04, 0.5)
GAIN_TICKS = (-0.03, -0.01, 0, 0.01, 0.03, 0.1, 0.3)


def _heldout_animals(tables: Mapping[str, pd.DataFrame]) -> list[str]:
    """The run's animals: the planned animals of its summaries."""
    (planned,) = tables["plain_rates"]["animals_planned"].unique()
    return sorted(planned.split(","))


def draw_heldout(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel j: each term of :data:`HELDOUT_TERMS`, No SWR then SWR, a dot per
    animal at its gain per held-out event in the kind's color and the mean
    over the animals with its interval in black
    (``rate_series_panels.draw_term_gains``), on a symmetric log axis.

    Raises
    ------
    ValueError
        As ``draw_term_gains``.
    """
    gains = tables[HELDOUT_GAINS]
    summary = tables[HELDOUT_SUMMARY]
    draw_term_gains(
        ax,
        gains[gains["fit_by"] == BY_ANIMAL],
        summary[summary["fit_by"] == BY_ANIMAL],
        HELDOUT_TERMS,
        _heldout_animals(tables),
        linear=GAIN_LINEAR,
        limits=GAIN_LIMITS,
        ticks=GAIN_TICKS,
    )
    set_title(ax, "Prediction of held-out visits")


DRAW = {
    "all_rates": lambda ax, tables: draw_all_rates(
        ax, tables, "arrival", "Every visit"
    ),
    "reward_events": draw_reward_events,
    "leaving_observed": lambda ax, tables: draw_all_rates(
        ax, tables, "leaving", "Before leaving"
    ),
    "leaving": draw_leaving,
    "reward_history": draw_reward_history,
    "drift": draw_drift,
    "after_swr": lambda ax, tables: draw_after(ax, tables, "SWR"),
    "after_no_swr": lambda ax, tables: draw_after(ax, tables, "No SWR"),
    "next_kind": draw_next_kind,
    "heldout": draw_heldout,
}
"""Each panel's drawing but b's (:func:`draw_rates`)."""


def panel_axes(fig: Figure, panel: str) -> Axes:
    """A panel's axes of a figure :func:`generate_figure` made."""
    return cell_axes(fig, LAYOUT, panel)


#: Each row's axes height and the gap between rows (in): four rows within the
#: journal's height.
AXES_HEIGHT, ROW_GAP = 1.08, 0.8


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
    fig, axes = grid_figure(
        LAYOUT, axes_height=AXES_HEIGHT, row_gap=ROW_GAP, joined=CLOSE
    )
    draw_rates(axes, tables)
    for panel, draw in DRAW.items():
        draw(axes[panel], tables)
    draw_kind_legend(fig, events_by_kind(tables["plain_rates"]))
    letter_panels(fig, axes, LAYOUT, joined=JOINED)
    return fig


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("paper/figures/figure04")
    )
    parser.add_argument(
        "--rates-dir",
        type=Path,
        default=None,
        help="A folder whose summaries/ hold panels a and b's observed rates "
        "(default: the run's own).",
    )
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    run_dir = paths.rate_series_root() / paths.RATE_SERIES_RUN
    heldout = heldout_dir()
    rates_dir = args.rates_dir or run_dir
    fig = generate_figure(read_inputs(run_dir, heldout, rates_dir))
    check_journal_limits(fig)
    logging.info(f"Saving to {args.output_dir}...")
    save_figure(fig, "figure04", base_dir=args.output_dir)
    scores = heldout / "summary" / "scores.parquet"
    record = figure_record(run_dir, TABLES, produced_by(__file__))
    record["rates"] = {
        "folder": str(rates_dir) if args.rates_dir else run_dir.name,
        "tables": summaries_record(rates_dir, OBSERVED_TABLES),
    }
    record["heldout"] = {
        "run": heldout.parents[1].name,
        "settings": heldout.name,
        "scores": {
            "sha256": sha256_file(scores),
            "git_hash": json.loads(fit_provenance_path(scores).read_text())["git_hash"],
        },
    }
    write_json(
        args.output_dir / "figure04.provenance.json",
        record,
        indent=2,
        final_newline=True,
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
