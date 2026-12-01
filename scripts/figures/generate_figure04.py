#!/usr/bin/env python
"""Generate Figure 4: what the rate of SWR and No SWR events follows at the
wells, from the stored summaries of a rate series run (``docs/rate_series.md``).

Panels a and b are observed rates, with nothing adjusted: each animal's
events of a kind over its at-risk seconds in each cell of the time since
arrival, by reward state, from the counts the run stores beside its reward
effect curves (``plain_rates.observed_rates``; the lead's decision D51). The
claim that the reward effect holds with the other terms in the model rests on
the supplement's panel a, the model's reward effect curve.

The other panels are read from the model with every term (``joint``), fit per
animal, and drawn as a rate ratio on a log axis: No SWR and SWR events
overlaid, a thin line for each animal, the mean over the animals and its
simultaneous 95 % band over the animals (``low`` to ``high`` of the summary,
simultaneous over the curve's points, not pointwise). Nothing is fitted here.
The figure refuses a run that was not read whole, or a summary that is not
over every animal drawn beside it (``rate_series_panels.check_complete``,
``check_drawn_summary``). Where a mean curve leaves its axis, a triangle on the
axis' edge in the kind's color marks it (``rate_series_panels.mark_off_axis``);
a band or an animal's line may run past the axis unmarked. The kinds are named
once, above the panels, with each kind's number of events in the series' rows
(``plain_rates``).

    a — No SWR events, b — SWR events: events per second by the time since
        arrival, rewarded (a rewarded visit from its pump onset on) solid and
        unrewarded (an omission) dashed, in the kind's color; a thin line for
        each animal and the mean over the animals, thick, at the cells where
        every animal has at least ``plain_rates.MIN_AT_RISK_S`` at-risk
        seconds of the state (``summarize_observed_rates``). The last cell,
        open-ended, is left out; the time of a rewarded visit before its pump
        onset is not drawn. The two panels share their y axis, from 0.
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
    i — prediction of held-out visits, across the figure's width: each term's
        gain in held-out prediction, in nats per held-out event, from every
        held-out visit (5 folds of blocks of 5 consecutive visits; the curves'
        penalties held at the full fit's values), the terms in the order of
        :data:`HELDOUT_TERMS`. For each term, No SWR then SWR: a dot per
        animal (the animal fit's gain, ``rate_series_comparison.heldout_gains``)
        and the mean over the animals with its 95 % interval
        (``gain_summary``), on a symmetric log axis, linear within 0.01 of
        zero. The reward on this visit is B3 against B1 (the reward step and
        its change with the time since arrival together); the slow changes
        are the three slow curves together, alone; the uncertainty is read
        adjusted, in the joint model. One animal's negative gain for the
        reward on this visit (chimi, SWR) comes from one visit of 18 minutes
        at one well (the lead's decision D52: the long stays are kept).

The run is :data:`paths.RATE_SERIES_RUN`; panel i reads the held-out stage
:data:`paths.RATE_SERIES_HELDOUT`, a draft of the same fits (refused when its
run's fits differ, ``rate_series_panels.check_same_fits``). The figure saves
beside itself what it read (``figure04.provenance.json``). The model's reward effect curve and
time course of a visit, and the change of the rate with value, uncertainty,
the rule change, the stay in a patch and the well, are the supplement's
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
from continuum_swr_replay.analysis.replay_models.rate.plain_rates import (
    observed_rates,
    summarize_observed_rates,
)
from continuum_swr_replay.runs.fit_provenance import fit_provenance_path
from continuum_swr_replay.runs.io import sha256_file, write_json
from continuum_swr_replay.runs.provenance import produced_by
from continuum_swr_replay.visualization.figure_utilities import save_figure
from continuum_swr_replay.visualization.heldout_gain_panels import (
    MEAN_OFFSET,
    draw_animal_gain,
    draw_zero_line,
)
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
    KIND_MODEL,
    KINDS,
    MEAN_LW,
    cell_axes,
    check_drawn_summary,
    check_finite,
    check_same_fits,
    decade_ratio_axis,
    draw_both_kinds,
    draw_curve,
    draw_kind_legend,
    events_by_kind,
    figure_record,
    grid_figure,
    letter_panels,
    log_time_axis,
    name_kinds,
    over_animals,
    rate_ratio,
    ratio_axis,
    read_heldout_scores,
    read_summaries,
    set_title,
)

figure_utilities.set_figure_defaults(context="paper")
set_publication_style()

LAYOUT = (
    ("no_swr_rates", "swr_rates", "leaving", "reward_history"),
    ("drift", "after_swr", "after_no_swr", "next_kind"),
    ("heldout",),
)
"""The figure's rows, each its panels left to right; the panels are lettered
in reading order. A panel is added by naming it in a row and in :data:`DRAW`."""

TABLES = (
    "plain_rates",
    "reward_effect_curves",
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
each kind's number of events in the legend, ``reward_effect_curves`` for the
counts of the observed rates)."""

#: The dash and width of the drop that the event rule alone gives, as Figure
#: 3f's line of even content.
DROP_DASH, DROP_LW = (0, (4, 2)), 0.6

#: The time axis of the event history panels (s) and its ticks, and their
#: ratio axis and its ticks.
HISTORY_TIME = (0.004, 5, [0.01, 0.1, 1])
HISTORY_RATIO = (0.3, 9, [0.5, 1, 2, 4, 8])


HELDOUT_TERMS: tuple[tuple[str, str], ...] = (
    ("Time course of a visit", "B1 against B0"),
    ("Reward on this visit", "B3 against B1"),
    ("Before leaving", "B4 against B3"),
    ("Clustering, same kind", "B5 against B4"),
    ("Other kind's events", "B6 against B5"),
    ("Wells", "B7 against B6"),
    ("Slow changes, group", "B7 with the slow curves against B7"),
    ("Reward history", "Q-history against B7"),
    ("Value", "Q-value against B7"),
    ("Uncertainty", "joint against joint without Q-uncertainty"),
)
"""Panel i's terms, left to right: each term's label and the comparison of
``rate_series_comparison.COMPARISONS`` whose gain it draws. The slow changes
are the group's ``alone`` form; the uncertainty its adjusted reading."""

#: The tables of panel i that :func:`heldout_tables` adds.
HELDOUT_GAINS, HELDOUT_SUMMARY = "heldout_gains", "heldout_gain_summary"


def heldout_dir() -> Path:
    """The pinned held-out stage's settings folder
    (:data:`paths.RATE_SERIES_HELDOUT`)."""
    run, settings = paths.RATE_SERIES_HELDOUT
    return paths.rate_series_root() / run / "heldout" / settings


def heldout_tables(
    scores: pd.DataFrame, n_draws: int, seed: int
) -> dict[str, pd.DataFrame]:
    """The gains of :data:`HELDOUT_TERMS`' comparisons in each animal unit
    (``rate_series_comparison.heldout_gains``) and over the animals
    (``gain_summary``).

    Parameters
    ----------
    scores : pd.DataFrame
        The held-out scores (``rate_series_panels.read_heldout_scores``); the
        day units are left out.
    n_draws, seed : int
        The held-out run's (``run.json``), for ``gain_summary``.

    Returns
    -------
    dict[str, pd.DataFrame]
        :data:`HELDOUT_GAINS` and :data:`HELDOUT_SUMMARY`.

    Raises
    ------
    ValueError
        If a term's comparison is not one of the series'.
    """
    declared = {c.name: c for c in rsc.COMPARISONS}
    unknown = [name for _, name in HELDOUT_TERMS if name not in declared]
    if unknown:
        raise ValueError(
            f"Panel i names comparisons the series does not have: {unknown}"
        )
    comparisons = [declared[name] for _, name in HELDOUT_TERMS]
    gains = rsc.heldout_gains(scores[scores["fit_by"] == BY_ANIMAL], comparisons)
    summary = rsc.gain_summary(gains, n_draws=n_draws, seed=seed)
    return {HELDOUT_GAINS: gains, HELDOUT_SUMMARY: summary}


def read_inputs(
    run_dir: Path | None = None, heldout: Path | None = None
) -> dict[str, pd.DataFrame]:
    """The summary tables :data:`TABLES` of the run ``run_dir`` (by default
    the pinned run, ``paths.rate_series_root() / paths.RATE_SERIES_RUN``) and
    panel i's tables (:func:`heldout_tables`) from the held-out stage
    ``heldout`` (by default :func:`heldout_dir`), whose run must have the same
    fits as ``run_dir`` (``check_same_fits``)."""
    if run_dir is None:
        run_dir = paths.rate_series_root() / paths.RATE_SERIES_RUN
    if heldout is None:
        heldout = heldout_dir()
    tables = read_summaries(run_dir, TABLES)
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
    ax: Axes, rates: pd.DataFrame, summary: pd.DataFrame, kind: str
) -> None:
    """One kind's observed events per second by the time since arrival, each
    state of :data:`STATE_STYLES` in its style and the kind's color: each
    animal's rate thin and the mean over the animals thick, at the cells where
    the mean is given (every animal has a rate).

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
    for state, style in STATE_STYLES.items():
        over = summary[(summary["kind"] == kind) & (summary["state"] == state)]
        over = over[np.isfinite(over["estimate"].to_numpy(dtype=float))]
        if over.empty:
            raise ValueError(f"No cell has a mean {state} {kind} rate to draw.")
        over = over.sort_values("cell")
        drawn = rates[
            (rates["kind"] == kind)
            & (rates["state"] == state)
            & rates["cell"].isin(over["cell"])
        ]
        check_finite(drawn, ["rate"], "observed rates")
        for animal, rows in drawn.groupby("animal"):
            rows = rows.sort_values("cell")
            ax.plot(
                rows["time_since_arrival_s"],
                rows["rate"],
                ls=style,
                color=color,
                lw=ANIMAL_LW,
                alpha=ANIMAL_ALPHA,
                gid=f"{kind}|{state}|{animal}",
            )
        ax.plot(
            over["time_since_arrival_s"],
            over["estimate"],
            ls=style,
            color=color,
            lw=MEAN_LW,
            gid=f"{kind}|{state}|mean",
        )
    log_time_axis(ax, 0.1, 20, [0.1, 1, 10], "Time since arrival (s)")
    ax.set_ylabel("Events per second")
    set_title(ax, f"{kind} events")


def draw_rates(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Panels a and b (:data:`RATE_PANELS`) from the observed rates of the
    run's counts, on one y axis from 0, the reward states named in panel b,
    in its empty upper left."""
    rates = observed_rates(tables["reward_effect_curves"])
    summary = summarize_observed_rates(rates)
    for panel, kind in RATE_PANELS.items():
        draw_observed_rates(axes[panel], rates, summary, kind)
    top = RATE_HEADROOM * max(
        max(line.get_ydata()) for panel in RATE_PANELS for line in axes[panel].lines
    )
    for panel in RATE_PANELS:
        axes[panel].set_ylim(0, top)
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


#: Panels a and b and the kind each draws.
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


#: Panel i's y axis: the symmetric log axis' linear part (nats per event),
#: its limits and its ticks.
GAIN_LINEAR, GAIN_LIMITS = 0.01, (-0.04, 0.5)
GAIN_TICKS = (-0.03, -0.01, 0, 0.01, 0.03, 0.1, 0.3)

#: Panel i's x positions: a term's first kind at ``term * TERM_STEP``, the
#: next kind ``KIND_STEP`` to its right (each kind's mean ``MEAN_OFFSET``
#: right of its dots).
TERM_STEP, KIND_STEP = 2.6, 1.0


def _heldout_animals(tables: Mapping[str, pd.DataFrame]) -> list[str]:
    """The run's animals: the planned animals of its summaries."""
    (planned,) = tables["plain_rates"]["animals_planned"].unique()
    return sorted(planned.split(","))


def draw_heldout(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel i: each term of :data:`HELDOUT_TERMS`, No SWR then SWR, a dot per
    animal at its gain per held-out event in the kind's color and the mean
    over the animals with its interval in black
    (``heldout_gain_panels.draw_animal_gain``).

    The dots carry ``gid`` ``"<label>|<kind>|animals"`` and the mean's error
    bar ``"<label>|<kind>|over animals"``.

    Raises
    ------
    ValueError
        If the gains lack a term's comparison, a kind lacks an animal of the
        run (or has another), a gain is not finite, the summary has not one
        row of a term and kind, it is not over the animals drawn or not
        finite (``check_drawn_summary``), or a value is outside the axis.
    """
    gains = tables[HELDOUT_GAINS]
    gains = gains[gains["fit_by"] == BY_ANIMAL]
    summary = tables[HELDOUT_SUMMARY]
    summary = summary[summary["fit_by"] == BY_ANIMAL]
    animals = _heldout_animals(tables)
    low, high = GAIN_LIMITS
    for j, (label, comparison) in enumerate(HELDOUT_TERMS):
        if not (gains["comparison"] == comparison).any():
            raise ValueError(f"The held-out gains have no comparison {comparison!r}.")
        for k, kind in enumerate(KINDS):
            rows = gains[(gains["comparison"] == comparison) & (gains["kind"] == kind)]
            if sorted(rows["animal"]) != animals:
                raise ValueError(
                    f"The gains of {comparison!r} ({kind}) are of the animals "
                    f"{sorted(rows['animal'])}, not the run's {animals}."
                )
            check_finite(rows, ["gain_per_event"], HELDOUT_GAINS)
            over = summary[
                (summary["comparison"] == comparison) & (summary["kind"] == kind)
            ]
            if len(over) != 1:
                raise ValueError(
                    f"{len(over)} summary rows of {comparison!r} ({kind}); expected one."
                )
            check_drawn_summary(over, len(rows), HELDOUT_SUMMARY, HELDOUT_GAINS)
            row = over.iloc[0]
            values = [*rows["gain_per_event"], row["low"], row["high"]]
            if min(values) < low or max(values) > high:
                raise ValueError(
                    f"A gain of {comparison!r} ({kind}) is outside the axis "
                    f"{GAIN_LIMITS}: {min(values):.3g} to {max(values):.3g}."
                )
            rows = rows.sort_values("animal")
            mark = pd.Series(
                {
                    "animals": rows["gain_per_event"].to_numpy(dtype=float),
                    "animal_names": list(rows["animal"]),
                    "estimate": float(row["estimate"]),
                    "ci_low": float(row["low"]),
                    "ci_high": float(row["high"]),
                }
            )
            n_collections = len(ax.collections)
            draw_animal_gain(
                ax, j * TERM_STEP + k * KIND_STEP, mark, KINDS[kind], spread=True
            )
            ax.collections[n_collections].set_gid(f"{label}|{kind}|animals")
            ax.containers[-1].lines[0].set_gid(f"{label}|{kind}|over animals")
    draw_zero_line(ax)
    ax.set_yscale("symlog", linthresh=GAIN_LINEAR, linscale=1.0)
    ax.set_ylim(*GAIN_LIMITS)
    ax.yaxis.set_major_locator(mticker.FixedLocator(GAIN_TICKS))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    centers = [
        j * TERM_STEP + (KIND_STEP + MEAN_OFFSET) / 2 for j in range(len(HELDOUT_TERMS))
    ]
    ax.set_xticks(centers, [_two_lines(label) for label, _ in HELDOUT_TERMS])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, centers[-1] + (KIND_STEP + MEAN_OFFSET) / 2 + 0.6)
    ax.set_ylabel("Gain in held-out prediction\n(nats per event)")
    set_title(ax, "Prediction of held-out visits")


def _two_lines(label: str) -> str:
    """A term's label on two lines at its middle space (one word stays on
    one line), so that the labels sit side by side unrotated."""
    words = label.split(" ")
    if len(words) == 1:
        return label
    lengths = [len(" ".join(words[:n])) for n in range(1, len(words))]
    cut = 1 + int(np.argmin([abs(2 * n - len(label)) for n in lengths]))
    return " ".join(words[:cut]) + "\n" + " ".join(words[cut:])


DRAW = {
    "leaving": draw_leaving,
    "reward_history": draw_reward_history,
    "drift": draw_drift,
    "after_swr": lambda ax, tables: draw_after(ax, tables, "SWR"),
    "after_no_swr": lambda ax, tables: draw_after(ax, tables, "No SWR"),
    "next_kind": draw_next_kind,
    "heldout": draw_heldout,
}
"""Each panel's drawing but a and b's (:func:`draw_rates`)."""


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
    draw_rates(axes, tables)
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
    heldout = heldout_dir()
    fig = generate_figure(read_inputs(run_dir, heldout))
    check_journal_limits(fig)
    logging.info(f"Saving to {args.output_dir}...")
    save_figure(fig, "figure04", base_dir=args.output_dir)
    scores = heldout / "summary" / "scores.parquet"
    record = figure_record(run_dir, TABLES, produced_by(__file__))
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
