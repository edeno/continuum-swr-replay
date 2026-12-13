"""What Figures 4 and 6 and the supplement S4 draw from the stored summaries
of a rate series run (``docs/rate_series.md``); Figure 3 drew Figure 4's
from 2026-12-04 until the lead gave each respect in which the text compares
the kinds one figure (2026-12-06). The rate panels
that no main figure draws now (the model's leaving curve, the reward on
earlier visits, the drift over the session, the held-out gains:
:func:`draw_leaving` (S4m: :func:`draw_leaving_before`), :func:`draw_reward_history`, :func:`draw_drift`,
:func:`draw_heldout`) are the supplement's third page, S4m to p. The
supplement's first page draws its panels b to i here too: the reward effect
and the arrival curves (:func:`draw_reward`, :func:`draw_arrival`), the value
and the uncertainty (:func:`draw_value`, :func:`draw_uncertainty`), the rule
change and the stay in a patch (:func:`draw_rule_change`,
:func:`draw_patch_stay`), the wells (:func:`draw_well_levels`) and the
variants' held-out gains (:func:`draw_variants_heldout`).

Nothing is fitted here: every curve, band, value and interval is a row of the
run's ``summaries/`` tables (``read_rate_series.py summarize``), read by
``analysis/replay_models/series_run_reader.py`` and drawn with the standards
every series figure shares (``series_figure_standards``). Under the reward
effect curve, a bar in each kind's color marks where the curve rests on events
of that kind with and without reward in every animal (:func:`mark_support`, a
display of the stored counts). The well levels are drawn per animal only
(:func:`draw_wells`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import matplotlib.ticker as mticker
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation

from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.analysis.replay_models.rate.comparison import (
    HELDOUT_TERMS,
    SUPPLEMENT_HELDOUT_TERMS,
)
from continuum_swr_replay.analysis.replay_models.rate.event_rule_drop import (
    drop_over_animals,
)
from continuum_swr_replay.analysis.replay_models.rate.plain_rates import ALL_VISITS
from continuum_swr_replay.analysis.replay_models.rate.summaries import (
    WELL_LEVEL_ESTIMANDS,
)
from continuum_swr_replay.analysis.replay_models.series_readings import (
    REWARD_AT_EVENT_TIMES,
    count_effect_table,
    ratio_from_log,
)
from continuum_swr_replay.analysis.replay_models.series_run_reader import (
    BY_ANIMAL,
    HELDOUT_GAINS,
    HELDOUT_SUMMARY,
)
from continuum_swr_replay.analysis.replay_models.visit_covariates import (
    SINCE_PATCH_SWITCH,
    SINCE_RULE_CHANGE,
    UNTIL_PATCH_SWITCH,
)
from continuum_swr_replay.columns import require_columns
from continuum_swr_replay.visualization.palettes import (
    REFERENCE_COLOR,
    readable_text_color,
)
from continuum_swr_replay.visualization.publication_style import SMALL_SIZE
from continuum_swr_replay.visualization.series_figure_standards import (
    ANIMAL_ALPHA,
    ANIMAL_LW,
    ANIMAL_OFF_AXIS_MARKER_SIZE,
    HELDOUT_TITLES,
    JOINT,
    KINDS,
    MEAN_LW,
    STATE_STYLES,
    check_finite,
    decade_ratio_axis,
    draw_both_kinds,
    draw_curve,
    draw_term_gains,
    draw_value_cell,
    draw_values,
    linear_axis,
    not_in_run,
    observed_axis,
    over_animals,
    planned_animals,
    ratio_axis,
    select,
    set_title,
    share_left_y_axis,
    state_key_handles,
    two_line_groups,
    value_group_ticks,
    values_over_animals,
    visit_time_axis,
)

__all__ = [
    "KIND_MODEL",
    "draw_wells",
    "mark_support",
    "supported_points",
]


KIND_MODEL = "SWR given an event"
"""The kind model's ``kind``: the odds that an event is a SWR event
(``rate.fit.KIND_GIVEN_AN_EVENT``)."""


#: The event counts' column prefix of each kind on the kind model's rows of
#: the reward effect curves (``event_kind_model``: a row there is an event).
EVENT_COUNTS = {"No SWR": "no_swr_events", "SWR": "swr_events"}


#: The reward states of the counts on each side of the reward effect: the
#: rows with ``rew`` 1 (a rewarded visit from its pump onset on) and those with
#: ``rew`` 0 (a visit with no reward, and a rewarded visit before its pump
#: onset) (``series_form.STATES``).
REWARDED_STATES = ("rewarded_after_pump",)


UNREWARDED_STATES = ("omission", "rewarded_before_pump")


#: Where the support bars sit: each kind's distance below the x axis (pt), No
#: SWR nearer the axis, and their width (pt); the x tick labels' pad (pt) that
#: clears them.
SUPPORT_OFFSET_PT = {"No SWR": 4.0, "SWR": 6.0}


SUPPORT_LW = 1.5


SUPPORT_TICK_PAD = 7.5


def supported_points(
    table: pd.DataFrame,
    point: str,
    kind: str,
    animals: Iterable[str],
    model: str = JOINT,
) -> np.ndarray:
    """The points of a reward effect curve where every animal has at least one
    event of ``kind`` with reward and one without.

    The counts are those of the point's cell in the kind model's animal fits
    (``KIND_MODEL``: only its rows count events), ``<prefix>_<state>`` with
    the prefix of :data:`EVENT_COUNTS`: with reward, the rows of
    :data:`REWARDED_STATES`; without, the sum over :data:`UNREWARDED_STATES`.
    A display of stored counts, not a statistic.

    Parameters
    ----------
    table : pd.DataFrame
        The reward effect curves (``reward_effect_curves``).
    point : str
        Its point column.
    kind : str
        ``"SWR"`` or ``"No SWR"``.
    animals : iterable of str
        The animals whose curves are drawn.
    model : str, optional

    Returns
    -------
    np.ndarray
        The supported points, sorted.

    Raises
    ------
    ValueError
        If the counts are not of exactly the animals drawn, or a count is not
        finite.
    """
    rows = select(table, KIND_MODEL, model, fit_by=BY_ANIMAL)
    drawn, counted = set(animals), set(rows["animal"])
    if drawn != counted:
        raise ValueError(
            f"The event counts of the reward effect are of the animals "
            f"{sorted(counted)}, the curves of {sorted(drawn)}: the counts lack "
            f"{sorted(drawn - counted)}."
        )
    prefix = EVENT_COUNTS[kind]
    columns = [f"{prefix}_{s}" for s in REWARDED_STATES + UNREWARDED_STATES]
    require_columns(rows, columns, "The reward effect curves")
    check_finite(rows, columns, "reward_effect_curves counts")
    with_reward = rows[[f"{prefix}_{s}" for s in REWARDED_STATES]].sum(axis=1)
    without = rows[[f"{prefix}_{s}" for s in UNREWARDED_STATES]].sum(axis=1)
    both = (with_reward > 0) & (without > 0)
    every_animal = both.groupby(rows[point]).all()
    return np.sort(every_animal.index[every_animal.to_numpy()].to_numpy(dtype=float))


def _runs(points: np.ndarray, grid: np.ndarray, ax: Axes) -> list[tuple[float, float]]:
    """The stretches of the x axis that the supported ``points`` of ``grid``
    cover: each point reaches halfway to its neighbors on the axis' scale (the
    grid's ends half a step out), and neighbors that are both supported join."""
    scale = ax.xaxis.get_transform()
    u = scale.transform(grid.reshape(-1, 1)).ravel()
    mid = (u[1:] + u[:-1]) / 2
    edges = np.r_[u[0] - (mid[0] - u[0]), mid, u[-1] + (u[-1] - mid[-1])]
    edges = scale.inverted().transform(edges.reshape(-1, 1)).ravel()
    on = np.isin(grid, points)
    starts = np.flatnonzero(np.diff(np.r_[0, on.astype(int)]) == 1)
    ends = np.flatnonzero(np.diff(np.r_[on.astype(int), 0]) == -1) + 1
    return [(edges[a], edges[b]) for a, b in zip(starts, ends, strict=True)]


def mark_support(
    ax: Axes,
    tables: Mapping[str, pd.DataFrame],
    name: str,
    point: str,
    model: str = JOINT,
) -> list[Line2D]:
    """Mark under the x axis, for each kind, where its reward effect curve
    rests on events of that kind with and without reward in every animal
    (:func:`supported_points`): a thin bar in the kind's color, No SWR nearer
    the axis, along the stretches those points cover (:func:`_runs`). Outside
    the bars the curve is drawn all the same: there it rests on the other
    animals, on the rows' time course and on the penalty. Call it after the
    curves are drawn and the x axis is set.

    Returns
    -------
    list[Line2D]
        The bars, ``gid`` ``"<kind>|support"``, not clipped.
    """
    table = tables[name]
    bars = []
    for kind, color in KINDS.items():
        animals = select(table, kind, model, fit_by=BY_ANIMAL)["animal"].unique()
        grid = np.sort(
            select(table, KIND_MODEL, model, fit_by=BY_ANIMAL)[point].unique()
        )
        points = supported_points(table, point, kind, animals, model)
        below = mtransforms.ScaledTranslation(
            0, -SUPPORT_OFFSET_PT[kind] / 72, ax.figure.dpi_scale_trans
        )
        where = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
        left, right = sorted(ax.get_xlim())
        for low, high in _runs(points, grid, ax):
            # the bars are not clipped: cut to the axis' limits by hand
            low, high = max(low, left), min(high, right)
            if low >= high:
                continue
            (bar,) = ax.plot(
                [low, high],
                [0, 0],
                color=color,
                lw=SUPPORT_LW,
                solid_capstyle="butt",
                transform=where + below,
                clip_on=False,
                gid=f"{kind}|support",
            )
            bars.append(bar)
    ax.tick_params(axis="x", pad=SUPPORT_TICK_PAD)
    return bars


#: Where each kind's wells start on the x axis: the kinds side by side, No
#: SWR's wells at 0 to 5 and SWR's at 6.5 to 11.5.
WELL_GROUP_X = {"No SWR": 0.0, "SWR": 6.5}


WELL_MARKER_SIZE = 2.0


def draw_wells(
    ax: Axes, tables: Mapping[str, pd.DataFrame], model: str = JOINT
) -> None:
    """Each animal's well levels as rate ratios against the mean of its wells
    (``exp`` of ``well_level_<well>``, per raw unit, ``WELL_LEVEL_ESTIMANDS``):
    a thin line with a marker per well, for each kind in its color, the kinds
    side by side (:data:`WELL_GROUP_X`) and named above their wells. No
    summary over the animals: the docs do not establish that a well number is
    the same place in every animal's rig (``docs/rate_series.md``, "The
    well").

    ``tables`` holds ``"values"``. The lines carry ``gid`` ``"<kind>|<animal>"``.

    Raises
    ------
    ValueError
        If an animal planned has no level, or a level is missing or not finite.
    """
    values = tables["values"]
    planned = set(",".join(values["animals_planned"].unique()).split(","))
    wells = np.array(sorted(WELL_LEVEL_ESTIMANDS), dtype=float)
    ticks, labels = [], []
    for kind, color in KINDS.items():
        rows = values[
            (values["kind"] == kind)
            & (values["model"] == model)
            & (values["fit_by"] == BY_ANIMAL)
            & (values["scale"] == "per_raw_unit")
            & values["estimand_id"].isin(list(WELL_LEVEL_ESTIMANDS.values()))
        ]
        levels = rows.pivot(index="animal", columns="estimand_id", values="estimate")
        levels = levels.reindex(columns=list(WELL_LEVEL_ESTIMANDS.values()))
        missing = sorted(planned - set(levels.index))
        if missing:
            raise ValueError(
                f"The {kind} well levels of model {model!r} lack the animals {missing}."
            )
        check_finite(levels, list(levels.columns), "values")
        x = wells + WELL_GROUP_X[kind]
        for animal, level in levels.iterrows():
            ax.plot(
                x,
                ratio_from_log(level),
                color=color,
                lw=ANIMAL_LW,
                alpha=ANIMAL_ALPHA,
                marker="o",
                ms=WELL_MARKER_SIZE,
                mew=0,
                gid=f"{kind}|{animal}",
            )
        ax.text(
            x.mean(),
            0.98,
            kind,
            transform=mtransforms.blended_transform_factory(ax.transData, ax.transAxes),
            ha="center",
            va="top",
            fontsize=SMALL_SIZE,
            color=readable_text_color(color),
        )
        ticks += list(x)
        labels += [f"{w:g}" for w in wells]
    ax.set_xticks(ticks, labels)
    ax.set_xlim(-0.6, WELL_GROUP_X["SWR"] + wells[-1] + 0.6)
    ax.set_xlabel("Well")


# ---------------------------------------------------------------------------
# The rate series' panels of Figures 4 and 6 and of the supplement S4
# ---------------------------------------------------------------------------

#: The observed rates' tables, of a run's ``rates`` stage (or of the folder a
#: figure's ``--rates-dir`` names).
OBSERVED_TABLES = (
    "observed_rates",
    over_animals("observed_rates"),
    "observed_count_rates",
    over_animals("observed_count_rates"),
)


#: The room above the highest mean rate drawn, as a share of it.
RATE_HEADROOM = 1.08


#: The dash and width of the drop that the event rule alone gives, as Figure
#: 4b's line of even content.
DROP_DASH, DROP_LW = (0, (4, 2)), 0.6


#: The end (s) of the event history panels' linear time axis: the curves'
#: structure lies within half a second of the past event's end; the stored
#: curves run to 4.5 s, flat past 0.5 s.
HISTORY_END_S = 0.5


#: Their ratio axis and its ticks.
HISTORY_RATIO = (0.3, 9, [0.5, 1, 2, 4, 8])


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
    a rate and the mean over the animals that have one thick, at every cell where
    one does; the clock's linear axis.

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


#: The visit rate panel's state: every visit together
#: (``plain_rates.ALL_VISITS``).
ALL_STYLE = {ALL_VISITS: "-"}


#: The visit rate panel's cells' clocks: no titles, the x labels name the
#: clocks (the lead, 2026-12-04).
VISIT_RATE_CELLS = ("arrival", "leaving")


#: The key of the marks of an animal's line that leaves an observed panel's
#: axis (``series_figure_standards.mark_lines_off_axis``), written once in a
#: figure (:func:`off_axis_key`).
OFF_AXIS_KEY = "an animal's line above the axis"


def off_axis_key(ax: Axes, above_pt: float) -> None:
    """The one-line key of the marks of an animal's line that leaves an
    observed panel's axis (:data:`OFF_AXIS_KEY`, its triangle in the
    reference gray), left aligned at ``ax``'s left edge, ``above_pt`` points
    above its top."""
    handle = Line2D(
        [], [], ls="none", marker="^", ms=ANIMAL_OFF_AXIS_MARKER_SIZE + 0.8,
        mew=0, color=REFERENCE_COLOR,
    )  # fmt: skip
    fig = ax.figure
    above = mtransforms.ScaledTranslation(0, above_pt / 72, fig.dpi_scale_trans)
    key = ax.legend(
        [handle], [OFF_AXIS_KEY], loc="lower left", bbox_to_anchor=(0, 1),
        bbox_transform=ax.transAxes + above, frameon=False, fontsize=SMALL_SIZE,
        handlelength=0.8, handletextpad=0.4, borderaxespad=0.0, borderpad=0.0,
    )  # fmt: skip
    key.set_gid("off axis key")


def draw_visit_rates(axes: Sequence[Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Figure 4a: each kind's observed events per second over every visit
    together, the two kinds overlaid, a thin line per animal and the mean
    thick, in two joined cells (:data:`VISIT_RATE_CELLS`): by the time since
    arrival, then by the time until leaving, on one linear y axis from 0 to
    just above the means of both (``observed_axis``: an animal's line that
    leaves it marked), labeled once; the leaving cell has no y axis of its
    own, as Figure 5a's pairs of clocks."""
    rates = tables["observed_rates"]
    summary = tables[over_animals("observed_rates")]
    for ax, axis in zip(axes, VISIT_RATE_CELLS, strict=True):
        for kind in KINDS:
            draw_observed_rates(ax, rates, summary, kind, axis, ALL_STYLE)
        ax.set_title("")
    observed_axis(axes, RATE_HEADROOM)
    share_left_y_axis(axes[1], hide_spine=True)


#: The patch switch panel's two joined cells, in reading order: the visits
#: until the switch out of a patch (counting down to 0, the last visit
#: before it, at the right), then the visits since the switch into the next
#: (0 its first visit); each count -> its axis' label (the lead, 2026-12-13).
PATCH_COUNT_CELLS: dict[str, str] = {
    UNTIL_PATCH_SWITCH: "Visits until\na patch switch",
    SINCE_PATCH_SWITCH: "Visits since\na patch switch",
}

#: The end and the tick step of the patch switch panel's linear count axes:
#: every animal has a rate at each count to 20 (the author's choice of how far
#: to draw; the counts run on, thinly, past 100 visits).
PATCH_COUNT_END, PATCH_COUNT_STEP = 20, 5


def draw_patch_count_rates(
    axes: Sequence[Axes], tables: Mapping[str, pd.DataFrame]
) -> None:
    """Figure 4c: each kind's observed events per second by the visits until
    and since a patch switch (``plain_rates.observed_count_rates``: every bin
    of a visit and every reward state together), the two kinds overlaid, a
    thin line per animal and the mean thick, in two joined cells
    (:data:`PATCH_COUNT_CELLS`) on linear count axes and one y axis, labeled
    once, as Figure 4a's two clocks. The y axis spans every animal's line, not
    only the means (the lead, 2026-12-13: two animals' No SWR lines lie above
    the means' range at almost every count, so they are drawn whole).

    Raises
    ------
    ValueError
        If a count has no value with a mean, or a drawn rate is not finite.

    Notes
    -----
    The lines carry ``gid`` ``"<kind>|<count>|<animal>"`` and
    ``"<kind>|<count>|mean"``.
    """
    rates = tables["observed_count_rates"]
    summary = tables[over_animals("observed_count_rates")]
    shown = rates["n"].to_numpy(dtype=float) <= PATCH_COUNT_END
    highest = np.nanmax(rates.loc[shown, "rate"].to_numpy(dtype=float))
    for ax, (count, label) in zip(axes, PATCH_COUNT_CELLS.items(), strict=True):
        for kind, color in KINDS.items():
            over = summary[(summary["kind"] == kind) & (summary["count"] == count)]
            over = over[np.isfinite(over["estimate"].to_numpy(dtype=float))]
            if over.empty:
                raise ValueError(f"No visit count has a mean {kind} rate by {count}.")
            drawn = rates[
                (rates["kind"] == kind)
                & (rates["count"] == count)
                & np.isfinite(rates["rate"].to_numpy(dtype=float))
            ]
            check_finite(drawn, ["rate"], "observed rates")
            for animal, rows in drawn.groupby("animal"):
                rows = rows.sort_values("n")
                ax.plot(
                    rows["n"], rows["rate"], color=color, lw=ANIMAL_LW,
                    alpha=ANIMAL_ALPHA, gid=f"{kind}|{count}|{animal}",
                )  # fmt: skip
            over = over.sort_values("n")
            ax.plot(
                over["n"], over["estimate"], color=color, lw=MEAN_LW,
                gid=f"{kind}|{count}|mean",
            )  # fmt: skip
        linear_axis(
            ax, PATCH_COUNT_END, PATCH_COUNT_STEP, label,
            invert=count == UNTIL_PATCH_SWITCH,
        )  # fmt: skip
    observed_axis(axes, RATE_HEADROOM, at_least=RATE_HEADROOM * highest)
    axes[0].set_ylabel("Events per second")
    share_left_y_axis(axes[1], hide_spine=True)


#: The reward panel's cells and the kind each draws.
RATE_PANELS = {"no_swr_rates": "No SWR", "swr_rates": "SWR"}


def draw_rates(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """The reward panel's two cells (:data:`RATE_PANELS`) from the stored
    observed rates, close on one y axis from 0 to just above the means
    (``series_figure_standards.observed_axis``) labeled once, the reward states
    named in one row centered above the two cells' titles (the axis is the
    means' range: no corner of the cells is free of lines). Each state has a
    thin line per animal, the unrewarded ones dashed, as every state a panel
    draws (the lead, 2026-12-05: "the standard of the project"), each marked
    where it leaves the axis."""
    rates = tables["observed_rates"]
    summary = tables[over_animals("observed_rates")]
    for panel, kind in RATE_PANELS.items():
        draw_observed_rates(axes[panel], rates, summary, kind)
    observed_axis([axes[panel] for panel in RATE_PANELS], RATE_HEADROOM)
    share_left_y_axis(axes["swr_rates"])
    handles = state_key_handles()
    left, right = (axes[panel].get_position() for panel in RATE_PANELS)
    fig = axes["no_swr_rates"].figure
    above = mtransforms.ScaledTranslation(0, KEY_ABOVE_PT / 72, fig.dpi_scale_trans)
    axes["no_swr_rates"].legend(
        handles,
        [state.capitalize() for state in STATE_STYLES],
        loc="lower center",
        bbox_to_anchor=((left.x0 + right.x1) / 2, left.y1),
        bbox_transform=fig.transFigure + above,
        ncol=len(handles),
        frameon=False,
        fontsize=SMALL_SIZE,
        handlelength=2.0,
        borderaxespad=0.0,
        columnspacing=1.2,
    )


#: How far (pt) above the reward cells' tops their states' key sits: above
#: the cells' titles.
KEY_ABOVE_PT = 13


#: The reward cell's rate ratio axis: its limits and ticks.
REWARD_RATE_RATIO = (0.5, 4, [0.5, 1, 2, 4])


def draw_reward_events(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """The model's reward effect at the events' times
    (``rew_at_event_times``, the model with every term, animal fits; the rows
    the reported ``rate_reward_at_events_joint_animal_*`` values are read
    from): a dot per animal, the mean and its 95 % interval, for No SWR, SWR
    and SWR over No SWR, as a rate ratio on a log axis
    (``series_figure_standards.draw_values``, as Figure 5c's level panels)."""
    draw_value_cell(
        ax, tables, REWARD_AT_EVENT_TIMES, JOINT, REWARD_RATE_RATIO, "rate",
        "Rewarded vs\nunrewarded visits",
    )  # fmt: skip


#: The axis of Figure 4e: limits and ticks of the rate ratio (the animals'
#: values of the rebuild's run lie from 0.6 to 1.4).
FIRST_VISIT_RATE_RATIO = (0.5, 2, [0.5, 1, 2])


def draw_first_visit(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """The model's step on the first visit after a patch switch, against every
    other visit (``models.FIRST_VISIT``, in the joint model with that step in
    place of the curve over the visits since the switch,
    ``models.FIRST_VISIT_MODEL``, animal fits: the rows the reported
    ``rate_patch_first_visit_animal_*`` values are read from): a dot per
    animal, the mean and its 95 % interval, for No SWR, SWR and SWR over No
    SWR, as a rate ratio on a log axis, drawn as Figure 4d's value cell
    (``series_figure_standards.draw_value_cell``; the lead, 2026-12-13)."""
    draw_value_cell(
        ax, tables, rate_models.FIRST_VISIT, rate_models.FIRST_VISIT_MODEL,
        FIRST_VISIT_RATE_RATIO, "rate", "First visit in a new\npatch vs other visits",
    )  # fmt: skip


def draw_leaving(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """The leaving curve of each kind and, dashed, the drop that the event
    rule alone gives, named at its end."""
    draw_both_kinds(ax, tables, "clock_curves", "point", term=rate_models.LEAVING_TERM)
    for kind, color in KINDS.items():
        drop = drop_over_animals(tables["event_rule_drop"], kind)
        ax.plot(
            drop.index,
            ratio_from_log(drop),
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


def draw_leaving_before(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """:func:`draw_leaving` under the title of S4m, "Before leaving, model"."""
    draw_leaving(ax, tables)
    set_title(ax, "Before leaving, model")


def draw_reward_history(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    draw_both_kinds(ax, tables, "lag_curves", "lag")
    ax.set_xticks([1, 2, 4, 6, 8, 10])
    ax.set_xlabel("Visits back")
    ratio_axis(ax, 0.78, 1.12, [0.8, 0.9, 1, 1.1])
    set_title(ax, "Reward on earlier visits\n(rewarded over unrewarded)")


#: The last visit number the drift panel shows. The curves run to visit 300
#: (the drift's range), but beyond 180 they rest on few visits
#: (``drift_curves``' ``visits_<state>`` counts of real-draft3, each point's
#: cell from it to the next point): from visit 190 on, four of the five
#: animals have 10 or fewer visits per point, and from 210 on only one animal
#: has any (20 or fewer).
DRIFT_LAST_VISIT = 180


def draw_drift(
    ax: Axes,
    tables: Mapping[str, pd.DataFrame],
    xlabel: str = "Visit number in the session",
    axis: tuple[float, float, Sequence[float]] = (0.45, 2.2, [0.5, 0.75, 1, 1.5, 2]),
    ylabel: str = "Rate ratio",
    title: str = "Over the session",
    **where: object,
) -> None:
    """The drift curve of each kind, to visit :data:`DRIFT_LAST_VISIT`, on
    the ratio axis ``axis`` (its limits and ticks, :func:`ratio_axis`); the
    labels and title by default the rate series' (the content series' S5d
    gives its own, and ``where`` its place)."""
    draw_both_kinds(ax, tables, "drift_curves", "point", **where)
    ax.set_xlim(0, DRIFT_LAST_VISIT)
    ax.set_xticks([0, 60, 120, 180])
    ax.set_xlabel(xlabel)
    ratio_axis(ax, *axis, ylabel)
    set_title(ax, title)


HISTORY_XLABEL = "Time since the past\nevent's end (s)"
"""The x label of the event history panels: the lag runs from a past event's
end to the bin's first at-risk instant (``docs/rate_series.md``, "The event
history")."""


NEXT_KIND_LABEL = "Odds ratio of a SWR event\n(vs no past event)"
"""The next kind panel's y label: the odds against those with no past event
within the history's reach."""


KIND_ORDER = ("SWR", "No SWR")
"""The past kinds in panel order: after a SWR event, after a No SWR event,
and the next kind panel's curves in the same order."""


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


def draw_after_pair(axes: Sequence[Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Figure 6a: :func:`draw_after` after a SWR event, then after a No SWR
    event (:data:`KIND_ORDER`), two close cells on the one ratio axis
    (:data:`HISTORY_RATIO`), labeled once, at the first cell."""
    for ax, past in zip(axes, KIND_ORDER, strict=True):
        draw_after(ax, tables, past)
    share_left_y_axis(axes[1])


#: The next kind panel's curves: each past kind's color and line style. The
#: figures' colors name the kind of the event whose rate (or odds) a curve
#: draws (Figure 6a); this panel's two curves are both the odds of a SWR
#: event, after a past event of each kind, so they are drawn in neutral
#: grays, the past kind told by the line style and named at each curve (the
#: lead, 2026-12-04: color must not mean the past event's kind in one panel
#: and the drawn event's kind in the next).
PAST_KIND_STYLES = {"SWR": ("#222222", "-"), "No SWR": ("#7a7a7a", "--")}


def draw_next_kind(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """The kind model's odds of a SWR event after a SWR event and after a No
    SWR event, against no past event, in :data:`PAST_KIND_STYLES` (neutral
    grays, two line styles), each curve named at its start ("after a SWR
    event", "after a No SWR event"). The kind model is a separate fit, so
    its curves estimate the ratio of the two curves of each
    :func:`draw_after` cell and agree with it within their bands, not
    exactly."""
    for past in KIND_ORDER:
        color, style = PAST_KIND_STYLES[past]
        draw_curve(
            ax, tables, "history_curves", "lag_s", KIND_MODEL, color, ls=style,
            past_kind=past,
        )  # fmt: skip
    history_time_axis(ax)
    ratio_axis(ax, *HISTORY_RATIO, NEXT_KIND_LABEL)
    set_title(ax, "Kind of the next event")
    handles = [
        Line2D([], [], color=color, ls=style, lw=MEAN_LW)
        for color, style in PAST_KIND_STYLES.values()
    ]
    ax.legend(
        handles, [f"after a {past} event" for past in PAST_KIND_STYLES],
        loc="upper right", frameon=False, fontsize=SMALL_SIZE, handlelength=2.0,
        borderaxespad=0.2,
    )  # fmt: skip


def heldout_animals(tables: Mapping[str, pd.DataFrame]) -> list[str]:
    """The run's animals: the planned animals of its summaries."""
    return planned_animals(tables["plain_rates"])


def draw_heldout(
    ax: Axes,
    tables: Mapping[str, pd.DataFrame],
    terms: Sequence[tuple[str, str]] = HELDOUT_TERMS,
) -> None:
    """Each term of ``terms`` (by default :data:`HELDOUT_TERMS`, S4p; a
    figure's subset, ``rate.comparison.FIGURE4_HELDOUT_TERMS``,
    ``FIGURE6_HELDOUT_TERMS``), No SWR then SWR, a dot per animal at its
    gain per held-out event in the kind's color and the mean over the
    animals with its interval in black (:func:`draw_term_gains`), on the
    held-out axis every figure shares, under the rate family's title
    (:data:`HELDOUT_TITLES`).

    Raises
    ------
    ValueError
        As ``draw_term_gains``.
    """
    draw_term_gains(
        ax,
        tables[HELDOUT_GAINS],
        tables[HELDOUT_SUMMARY],
        terms,
        heldout_animals(tables),
    )
    set_title(ax, HELDOUT_TITLES["rate"])


# --- The supplement S4's first page: panels b to i ------------------------

VALUE_ONLY = "Q-value"
"""The value-only model, whose value panel d draws."""


RULE_CHANGE = count_effect_table(SINCE_RULE_CHANGE)
PATCH_STAY = count_effect_table(SINCE_PATCH_SWITCH)


#: The lowest ratio of the reward and arrival panels' axes: the arrival
#: panel's SWR curve falls far below it in the first moments of a visit, where
#: it is marked at the axis' edge.
ARRIVAL_FLOOR = 1e-3


REWARD_TITLE_RAISE_PT = 1.0
"""How far up (pt) panel b's title moves, above its axis' top tick label."""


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
    # wider than its axes: above the axis' top tick label
    ax.title.set_transform(
        ax.title.get_transform()
        + ScaledTranslation(0, REWARD_TITLE_RAISE_PT / 72, ax.figure.dpi_scale_trans)
    )


def draw_arrival(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """The arrival curve of each kind, on a decade axis from the mean curves
    (not below :data:`ARRIVAL_FLOOR`)."""
    draw_both_kinds(ax, tables, "clock_curves", "point", term=rate_models.ARRIVAL_TERM)
    visit_time_axis(ax, "arrival")
    decade_ratio_axis(ax, floor=ARRIVAL_FLOOR)
    set_title(ax, "Time course of a visit\n(model)")


def draw_value(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    draw_value_cell(
        ax, tables, rate_models.VALUE, VALUE_ONLY, (0.82, 1.12, [0.85, 0.9, 1, 1.1]), "rate",
        "Value\n(value-only model)", scale="per_visit_sd",
        ylabel="Rate ratio\nper SD of value",
    )  # fmt: skip


def draw_uncertainty(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel e: the uncertainty slope of ``rate.models.UNCERTAINTY_MODEL``; without
    its values (a run made before 2026-12-03), the axes, the groups and the
    title with a note in place of the dots."""
    if values_over_animals(rate_models.UNCERTAINTY_MODEL) in tables:
        draw_values(
            ax,
            tables,
            rate_models.UNCERTAINTY,
            "per_visit_sd",
            rate_models.UNCERTAINTY_MODEL,
        )
    else:
        value_group_ticks(ax)
        not_in_run(ax, f"no {rate_models.UNCERTAINTY_MODEL} fit")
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


#: The rotation of panel i's term labels (deg): three labels side by side do
#: not fit the cell's width, and at a steeper slant the longest label makes
#: the page taller than the journal's limit.
TERM_ROTATION = 20


def draw_variants_heldout(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel i: each variant's held-out gain against ``joint``
    (``SUPPLEMENT_HELDOUT_TERMS``), No SWR then SWR, a dot per animal and
    the mean over the animals with its interval, on panel p's axis; a
    variant with no gain stored is an empty entry with its label."""
    gains, summary = tables[HELDOUT_GAINS], tables[HELDOUT_SUMMARY]
    stored = set(gains["comparison"])
    draw_term_gains(
        ax, gains, summary,
        tuple((label, c if c in stored else ()) for label, c in SUPPLEMENT_HELDOUT_TERMS),
        heldout_animals(tables),
    )  # fmt: skip
    # each label on one line, slanted from its tick, so that none runs into
    # the next (as the content supplement's panel of every term)
    ax.set_xticklabels(
        [label for label, _ in SUPPLEMENT_HELDOUT_TERMS], rotation=TERM_ROTATION,
        ha="right", rotation_mode="anchor",
    )  # fmt: skip
    if not stored:
        not_in_run(ax, "no variant scored")
    set_title(ax, "Variants against\nthe joint model")
