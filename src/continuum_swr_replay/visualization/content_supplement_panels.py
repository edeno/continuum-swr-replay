"""The panels of the supplement to Figure 5 (``generate_supp_figure05.py``)
past its panel a, drawn from the stored summaries of a content series run:
the second page, S5b to j (the stacked class rates, the reward history and
familiarity, the slow changes, the previous arm's ratio, the calibration,
the current arm's clocks, the share by event length, each term's held-out
gain alone and with every other term, the content-weighted rates), and the
third page's model curves and value cells, S5k to n and q (o and p are
``content_series_panels.draw_reward_shares`` and ``draw_heldout_entries``).

Each drawing reads the tables the script's ``read_summary_inputs`` gives and
draws with ``content_series_panels``, ``rate_series_panels.draw_drift`` and
the standards every series figure shares (``series_figure_standards``);
nothing is fitted here. :data:`SPLIT_TERMS` declares the terms and the
readings of the held-out panel S5i.
"""

from __future__ import annotations

from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from continuum_swr_replay.analysis.replay_models import (
    content_cohort as cc,
)
from continuum_swr_replay.analysis.replay_models.content.plain_shares import (
    LENGTH_CELLS,
)
from continuum_swr_replay.analysis.replay_models.series_readings import (
    count_effect_table,
)
from continuum_swr_replay.analysis.replay_models.series_run_reader import (
    BY_ANIMAL,
    HELDOUT_GAINS,
    HELDOUT_SUMMARY,
)
from continuum_swr_replay.analysis.replay_models.visit_covariates import (
    SINCE_PATCH_SWITCH,
    SINCE_RULE_CHANGE,
)
from continuum_swr_replay.visualization.content_series_panels import (
    CLASS_LABELS,
    CLOCK,
    CURRENT_PLACE,
    LEAVING_ODDS,
    NOT_VISITED_RECENTLY,
    PLACE,
    PLACE_CURVES,
    RECENCY_CURVES,
    REWARD_CURVES,
    draw_content_rates,
    draw_current_curve,
    draw_kinds_over_cells,
    draw_model_difference,
    draw_observed_shares,
    draw_recency,
    draw_reward_curve,
    draw_stacked_rates,
    label_points,
    leaves_cue,
    name_time_once,
    pair_title,
    stored_terms,
    supported_curve,
)
from continuum_swr_replay.visualization.palettes import REFERENCE_COLOR
from continuum_swr_replay.visualization.publication_style import (
    SMALL_SIZE,
)
from continuum_swr_replay.visualization.rate_series_panels import (
    draw_drift,
)
from continuum_swr_replay.visualization.series_figure_standards import (
    ANIMAL_ALPHA,
    ANIMAL_LW,
    CLOCK_LABELS,
    JOINT,
    KINDS,
    animal_fits,
    check_finite,
    draw_both_kinds,
    draw_term_gains,
    draw_value_cell,
    fixed_ticks,
    linear_axis,
    observed_axis,
    over_animals,
    planned_animals,
    ratio_axis,
    set_title,
    share_left_y_axis,
    state_key_handles,
    visit_time_axis,
)

PATCH_SWITCH = count_effect_table(SINCE_PATCH_SWITCH)

#: The current arm's place and the leaf arms of the patch just left, as a
#: curve table's ``place`` names them (``content_cohort.PLACES``,
#: ``content_cohort.LEFT_PATCH``): S5d and g draw the curves of the current
#: arm, and the patch switch's on the patch just left.
ON_CURRENT = {PLACE: CURRENT_PLACE}
ON_LEFT_PATCH = {PLACE: cc.LEFT_PATCH}

RULE_CHANGE = count_effect_table(SINCE_RULE_CHANGE)

#: The third page's panels k, l and m: the model's curves of the current arm
#: by the time since arrival and by the time until leaving, and of the
#: reward effect, each with its curve of SWR over No SWR (Figure 5b's and
#: d's first cells before the lead's move, 2026-12-03).
CURRENT_CELLS = ("current_curve", "current_difference")

LEAVING_CELLS = ("leaving_curve", "leaving_difference")

REWARD_CELLS = ("reward_curve", "reward_difference")

#: Panel n, below k: the observed recency share with the model's fitted
#: share (Figure 4g until the lead made 4g the model's recency curve,
#: 2026-12-04), and the model curve's SWR over No SWR (too wide to sit with
#: the curve in Figure 5d's cell).
RECENCY_CELLS = ("recency_data", "recency_difference")

#: Appended after n when the lead regrouped the figures by subject
#: (2026-12-04): o, reward, the data, by class of arm (Figure 5c before;
#: ``content_series_panels.draw_reward_shares``), and p, the held-out gains
#: (Figure 5h before; ``draw_heldout_entries``), across the page's width.
#: Panel q's cells and the model each reads: value alone on the base model
#: (``Q-value``) and with every other term (``joint``), as the behavior
#: summary's ``content_series_value_*`` values.
VALUE_ALONE = "Q-value"

VALUE_CELLS = {"value_alone": VALUE_ALONE, "value_joint": JOINT}

VALUE_TITLES = {"value_alone": "Value alone", "value_joint": "With all terms"}

VALUE_PANEL_TITLE = "Arm of a well of value 1 vs value 0"

#: Panel q's odds axis: its limits and ticks (each animal's ratio of SWR to
#: No SWR reaches about 5 with every other term, draft 5).
VALUE_ODDS = (0.25, 8, [0.25, 0.5, 1, 2, 4, 8])

#: Panel n's x axis (trials: the end, as Figure 5d's, and the tick step,
#: wider for the narrow cells).
RECENCY_AXIS = (50.0, 25.0)

#: Panel e's table (the rates stage's) and the room above its highest
#: drawn value, as a share of it (as in Figure 5).
PREVIOUS_RATIO, RATIO_HEADROOM = "previous_arm_ratio", 1.05

#: Panel h's linear length axis (s): its end (the last closed cell's,
#: ``plain_shares.LENGTH_CELLS``) and tick step.
LENGTH_AXIS = (LENGTH_CELLS[0], 0.1)

#: Panel g's odds ratio axis (limits and ticks).
CLOCK_RATIO = (0.4, 4, [0.5, 1, 2, 4])

#: Panel b's classes, in the order stacked from the bottom.
STACKED_CLASSES = (
    "current",
    "trunk_current_patch",
    "previous",
    "other_leaf_current_patch",
    "leaf_other_patches",
    "trunk_other_patches",
)

#: The table of panel g.
CALIBRATION = "calibration"

#: Panel f's linear axes (share): end and tick step.
CALIBRATION_AXIS = (1.0, 0.5)
#: The slant (deg) of the held-out panel's term labels (:func:`draw_split`;
#: the room they take below its axis is the script's ``SPLIT_LABELS_IN``).
SPLIT_LABEL_ROTATION = 40


def draw_stacked(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel b: each kind's stacked class rates on rewarded visits, one y
    axis from 0, each band of the SWR cell named at its last point, in the
    order of the stack, in the empty cell to its right (in the text's color:
    the names are both kinds' bands)."""
    cells = [axes["rates_no_swr"], axes["rates_swr"]]
    for ax, kind in zip(cells, KINDS, strict=True):
        means = draw_stacked_rates(
            ax, tables, kind, "arrival", "rewarded", STACKED_CLASSES
        )
        visit_time_axis(ax, "arrival")
        set_title(ax, f"{kind}, rewarded")
    top = 1.08 * max(ax.get_ylim()[1] for ax in cells)
    for ax in cells:
        ax.set_ylim(0, top)
    last = means.iloc[-1]
    middles = last.cumsum() - last / 2
    label_points(
        cells[1],
        [
            (means.index[-1], middles[c], CLASS_LABELS[c].replace("\n", " "),
             plt.rcParams["text.color"])
            for c in STACKED_CLASSES
        ],
    )  # fmt: skip
    cells[0].set_ylabel("Events per second")
    cells[1].tick_params(labelleft=False)
    cells[1].set_xlabel("")  # the clock named once, under the first cell


def draw_history(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel c: the reward history and the familiarity curves."""
    for name, table, title, low, high, ticks, label in (
        ("reward_history", "lag_curves", "Reward on earlier visits",
         0.8, 1.3, [0.8, 0.9, 1, 1.1, 1.2], "Odds ratio\n(rewarded vs not)"),
        ("familiarity", "familiarity_curves", "Earlier visit exists\n(well arms, other patches)",
         0.4, 1.6, [0.5, 0.75, 1, 1.5], "Odds ratio\n(visited vs not)"),
    ):  # fmt: skip
        ax = axes[name]
        draw_both_kinds(ax, tables, table, "lag")
        ax.set_xticks([1, 4, 7, 10])
        ax.set_xlabel("Visits back")
        ratio_axis(ax, low, high, ticks, label)
        set_title(ax, title)


def draw_slow(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel d: the drift on the current arm, the stay after a patch switch on
    the leaf arms of the patch just left, and the current arm after a rule
    change (each a curve by place, :data:`ON_CURRENT`, :data:`ON_LEFT_PATCH`)."""
    draw_drift(
        axes["drift"], tables, "Visit number", (0.5, 2.5, [0.5, 1, 2]), "Odds ratio",
        "Current arm,\nover the session", **ON_CURRENT,
    )  # fmt: skip
    ax = axes["patch_switch"]
    draw_both_kinds(
        ax, tables, PATCH_SWITCH, "visits_since_patch_entry", **ON_LEFT_PATCH
    )
    ax.set_xlabel("Visits since a patch switch")
    ratio_axis(ax, 0.5, 2, [0.5, 1, 2], "")
    set_title(ax, "Arms of the\npatch just left")
    ax = axes["rule_change"]
    draw_both_kinds(ax, tables, RULE_CHANGE, "trials_since_block_change", **ON_CURRENT)
    ax.set_xlabel("Trials since a rule change")
    ratio_axis(ax, 0.5, 2, [0.5, 1, 2], "")
    set_title(ax, "Current arm,\nafter a rule change")


def draw_calibration(
    axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]
) -> None:
    """Panel f: each animal's observed against predicted share, by kind."""
    table = tables[CALIBRATION]
    rows = table[
        (table["model"] == JOINT)
        & (table["fit_by"] == BY_ANIMAL)
        & (table["rows"] == "all")
        & (table["why_no_value"] == "")
    ]
    high, step = CALIBRATION_AXIS
    for name, kind in (("calibration_no_swr", "No SWR"), ("calibration_swr", "SWR")):
        ax = axes[name]
        mine = rows[rows["kind"] == kind]
        check_finite(mine, ["observed", "predicted"], CALIBRATION)
        if mine.empty:
            raise ValueError(f"The calibration has no {kind} row of {JOINT}.")
        for animal, cells in mine.groupby("animal"):
            cells = cells.sort_values("predicted")
            ax.plot(
                cells["predicted"], cells["observed"], color=KINDS[kind],
                lw=ANIMAL_LW, alpha=ANIMAL_ALPHA, marker="o", ms=1.5, mew=0,
                gid=f"{kind}|{animal}",
            )  # fmt: skip
        ax.plot([0, high], [0, high], color=REFERENCE_COLOR, lw=0.6, ls="--")
        # linear, both axes alike (the identity line stays the diagonal)
        linear_axis(ax, high, step, "Predicted share")
        ax.set_ylim(0, high)
        ax.set_yticks(ax.get_xticks())
        set_title(ax, f"{kind} events")
    axes["calibration_no_swr"].set_ylabel("Observed share")
    axes["calibration_swr"].tick_params(labelleft=False)  # one y axis


def draw_clocks(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel g: the current arm's arrival and leaving curves (Figure 5e of
    the second draft), over the range the stored curves give (as Figure 4's
    curves; y limits fixed, a mean curve off the axis marked at its edge)."""
    for name, clock, axis in (
        ("clock_arrival", cc.ARRIVAL, "arrival"),
        ("clock_leaving", cc.LEAVING, "leaving"),
    ):
        ax = axes[name]
        draw_both_kinds(ax, tables, "clock_curves", "point", axis=clock, **ON_CURRENT)
        visit_time_axis(ax, axis)
        ratio_axis(ax, *CLOCK_RATIO, "Odds ratio,\ncurrent arm")
        set_title(ax, "Current arm, model")
    axes["clock_leaving"].set_ylabel("")


#: The room above panel h's highest mean, as a share of it.
LENGTH_HEADROOM = 1.05


def draw_length(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel h: the observed share on the current arm by the event's length,
    each kind, model-free (Figure 5f of the second draft)."""
    for kind in KINDS:
        draw_observed_shares(ax, tables, kind, "length", [("current", "all")])
    linear_axis(ax, *LENGTH_AXIS, "Event length (s)")
    observed_axis([ax], LENGTH_HEADROOM)
    ax.set_ylabel("Share on the\ncurrent arm")


#: Panel j's states, its log y axis' lower limit (events per second; a cell
#: whose rate is 0 is not drawn on it) and the room above its highest line
#: (a factor), for the key. On a linear axis the SWR current-arm cells (about
#: 0.1 per second) leave reward's doubling a hairline gap; on the log axis
#: equal ratios are equal heights.
RATE_STATES = ("rewarded", "unrewarded")


RATE_FLOOR, RATE_HEADROOM = 0.005, 3.0


def draw_weighted_rates(
    axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]
) -> None:
    """Panel j (Figure 5a of the seventh draft): four cells close together,
    each kind's rate of content about the current arm and about the remote
    arms (``content_weighted_rates``: the events' summed share on the class
    per at-risk second), rewarded and unrewarded, by the time since arrival,
    on one log y axis from :data:`RATE_FLOOR`, labeled once; the states
    named in the first cell."""
    cells = []
    for kind, stem in zip(KINDS, ("no_swr", "swr"), strict=True):
        for content, name in (("current", "current arm"), ("remote", "remote arms")):
            ax = axes[f"weighted_{stem}_{content}"]
            draw_content_rates(
                ax, tables, kind, "arrival", "two_way",
                [(content, state) for state in RATE_STATES], tinted=False,
            )  # fmt: skip
            set_title(ax, f"{kind}, {name}")
            cells.append(ax)
    for ax in cells:
        visit_time_axis(ax, "arrival")
        ax.set_yscale("log", nonpositive="mask")  # a zero rate not drawn
        fixed_ticks(ax.yaxis, [0.01, 0.1, 1])
    # from the floor to the means (a factor above them: room for the key)
    observed_axis(cells, RATE_HEADROOM, low=RATE_FLOOR)
    for ax in cells[1:]:
        ax.tick_params(labelleft=False)
        ax.set_xlabel("")
    cells[0].set_ylabel("Rate of content\nabout the arm class\n(events per second)")
    handles = state_key_handles()
    cells[0].legend(
        handles,
        ["Rewarded", "Unrewarded"],
        # in the corner the animals' curves leave empty, off their rise
        loc="lower right",
        frameon=False,
        fontsize=SMALL_SIZE,
        handlelength=1.6,
        borderaxespad=0.2,
    )


def draw_moved(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Panels g and h."""
    draw_clocks(axes, tables)
    draw_length(axes["length"], tables)


#: Panel i's terms: each label and its comparisons, each with whether its
#: dots are open: open, the term alone against its parent (the gain
#: summary's ``reading`` "step", "group" for the reward level and curve, C4
#: against C2, or "alone"); filled, the term with every other term of the
#: model (``reading`` "adjusted", or "group" against ``joint``; a variant of
#: the joint model against it). The models by place (the lead, 2026-12-11)
#: make familiarity a question of its own (Q-familiarity, the parent of
#: Q-history) and the recency curve and the patch-switch curves one question
#: (Q-recency-and-switch, whose adjusted reading is the group of the arms not
#: visited recently, decision C12); the value's adjusted reading is without
#: the surprise, which reads the value. The uncertainty is not in the joint
#: model (the lead, 2026-12-03): its filled readings are the variants
#: ``joint:unc`` and ``joint:unc-visited`` against ``joint``; the other
#: variants (``joint:value-smooth``, ``joint:evidence``, and since 2026-12-11
#: ``joint:first-visit``, a rival of ``joint``, not nested, and
#: ``joint:before-switch``) are at the end. A comparison the summary does not
#: hold is left out (:func:`split_terms`).
#: The uncertainty's entries' labels.
UNCERTAINTY = "Uncertainty"
UNCERTAINTY_VISITED = "Uncertainty, visited arms"
SPLIT_TERMS = (
    ("Place", (("C1 against C0", True),)),
    ("Since arrival", (("C2 against C1", True),)),
    ("Reward on this visit", (("C4 against C2", True),)),
    ("Until leaving", (("C5 against C4", True),)),
    *(
        (
            label,
            (
                (f"{q} against {parent}", True),
                (f"joint against joint without {q}", False),
            ),
        )
        for label, q, parent in (
            ("Familiarity", "Q-familiarity", "C6"),
            ("Reward history", "Q-history", "Q-familiarity"),
        )
    ),
    (
        "Value",
        (
            ("Q-value against C6", True),
            ("joint without Q-surprise against joint without Q-value", False),
        ),
    ),
    (
        "Drift",
        (("Q-drift against C6", True), ("joint against joint without Q-drift", False)),
    ),
    (
        UNCERTAINTY,
        (("Q-uncertainty against Q-drift", True), ("joint:unc against joint", False)),
    ),
    (UNCERTAINTY_VISITED, (("joint:unc-visited against joint", False),)),
    (
        "Rule change",
        (
            ("Q-rule-change against C6", True),
            ("joint against joint without Q-rule-change", False),
        ),
    ),
    (
        NOT_VISITED_RECENTLY[0],
        (
            ("Q-recency-and-switch against C6", True),
            (NOT_VISITED_RECENTLY[1], False),
        ),
    ),
    ("Previous event", (("joint:prev against joint", False),)),
    ("Value as a smooth", (("joint:value-smooth against joint", False),)),
    ("Evidence count", (("joint:evidence against joint", False),)),
    ("First visit, as a step", (("joint:first-visit against joint", False),)),
    ("Before a switch", (("joint:before-switch against joint", False),)),
)


def split_terms(summary: pd.DataFrame) -> tuple:
    """:data:`SPLIT_TERMS` with the comparisons ``summary`` holds
    (``content_series_panels.stored_terms``): an entry with none is drawn
    empty, with its label."""
    return stored_terms(summary, SPLIT_TERMS)


def draw_split(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel i: every question term's held-out gain alone (open) and with
    every other term (filled), No SWR then SWR, a dot per animal and the
    mean over the animals with its interval, the two readings named in a
    key above the axes."""
    ax = axes["heldout_split"]
    gains, summary = (
        animal_fits(tables[HELDOUT_GAINS]),
        animal_fits(tables[HELDOUT_SUMMARY]),
    )
    draw_term_gains(
        ax, gains, summary, split_terms(summary), planned_animals(gains),
    )  # fmt: skip
    # seventeen entries: each label on one line, slanted, so that none runs
    # into the next
    ax.set_xticklabels(
        [label for label, _ in SPLIT_TERMS], rotation=SPLIT_LABEL_ROTATION,
        ha="right", rotation_mode="anchor",
    )  # fmt: skip
    handles = [
        Line2D([], [], ls="none", marker="o", ms=3, mfc="none", mec=REFERENCE_COLOR),
        Line2D([], [], ls="none", marker="o", ms=3, mfc=REFERENCE_COLOR, mew=0),
    ]
    ax.legend(
        handles, ["Alone (against its parent)", "With every other term"],
        loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False,
        fontsize=SMALL_SIZE, ncol=2, handletextpad=0.2, columnspacing=1.0,
        borderaxespad=0.1,
    )  # fmt: skip
    # the run's mark "partial" is for its day units, which are not drawn; an
    # animal unit without its value is refused by draw_term_gains
    ax.set_title(
        "Prediction of held-out events, each term", fontsize=SMALL_SIZE,
        pad=3, loc="left",
    )  # fmt: skip


#: Panel e's y axis floor: a value below it is marked at the axis' edge.
RATIO_FLOOR = 0.05


#: Panel e's x axis: its end (s) and tick step.
RATIO_AXIS = (8.0, 2.0)


def draw_previous_ratio(
    axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]
) -> None:
    """Panel e (Figure 5c until the lead moved it here, 2026-12-03; drawn as
    it was there): the share on the arm of the previous well against the share
    per arm on another well arm, by the time since arrival, the two kinds
    overlaid, a thin line per animal and the mean, on a log axis with the
    dashed line at 1 (``plain_shares.previous_arm_ratio``); the y axis holds
    every drawn value down to :data:`RATIO_FLOOR`, a value below it marked
    by a triangle at the axis' edge in the kind's color."""
    ax = axes["previous_ratio"]
    animals, summary = tables[PREVIOUS_RATIO], tables[over_animals(PREVIOUS_RATIO)]
    draw_kinds_over_cells(ax, animals, summary, "ratio", "ratio", PREVIOUS_RATIO)
    end = RATIO_AXIS[0]
    values = [
        y
        for line in ax.lines
        for x, y in zip(line.get_xdata(), line.get_ydata(), strict=True)
        if np.isfinite(y) and x <= end and y > 0
    ]
    ax.set_yscale("log", nonpositive="mask")
    ax.set_ylim(RATIO_FLOOR, RATIO_HEADROOM * max(values))
    for line in list(ax.lines):
        x = np.asarray(line.get_xdata(), dtype=float)
        y = np.asarray(line.get_ydata(), dtype=float)
        low = np.isfinite(y) & (y < RATIO_FLOOR) & (x <= end)
        if low.any():
            ax.plot(
                x[low], np.full(low.sum(), RATIO_FLOOR), marker="v", ls="none",
                ms=3, color=line.get_color(), clip_on=False,
                gid=f"{line.get_gid()}|below the floor",
            )  # fmt: skip
    ax.axhline(1, color=REFERENCE_COLOR, ls="--", lw=0.6)
    fixed_ticks(ax.yaxis, [0.1, 0.3, 1, 3])
    linear_axis(ax, *RATIO_AXIS, CLOCK_LABELS["arrival"])
    ax.set_ylabel("Share relative to\nanother well arm")
    set_title(ax, "Arm of the previous well,\nover the visit")


def draw_curves(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Panels k, l and m: each curve, then its curve of SWR over No SWR, the
    two cells close on one odds axis, the y label once at the curve and the
    time named once under the two; l on the reversed time until leaving, its
    time named under the curve and the "leaves" cue under the difference."""
    draw_current_curve(axes["current_curve"], tables)
    draw_model_difference(
        axes["current_difference"], tables, PLACE_CURVES, "point",
        **{CLOCK: cc.ARRIVAL}, **ON_CURRENT,
    )  # fmt: skip
    draw_current_curve(axes["leaving_curve"], tables, "leaving", LEAVING_ODDS)
    draw_model_difference(
        axes["leaving_difference"], tables, PLACE_CURVES, "point",
        "leaving", LEAVING_ODDS, **{CLOCK: cc.LEAVING}, **ON_CURRENT,
    )  # fmt: skip
    draw_reward_curve(axes["reward_curve"], tables)
    draw_model_difference(
        axes["reward_difference"], tables, REWARD_CURVES, "time_since_arrival_s",
        **ON_CURRENT,
    )  # fmt: skip
    draw_recency_panel(axes, tables)
    for curve, difference in (CURRENT_CELLS, REWARD_CELLS):
        name_time_once(axes[curve], axes[difference])
    # l: the time named under its curve, the reversed axis' cue under its
    # difference (the poke-out at the right), so the two do not meet
    curve, difference = (axes[name] for name in LEAVING_CELLS)
    difference.set_xlabel("")
    leaves_cue(difference)


def draw_recency_panel(
    axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]
) -> None:
    """Panel n: the observed share on a visited other well arm by the trials
    since its well's last visit, with the model's fitted share
    (``content_series_panels.draw_recency``, Figure 4g until 2026-12-04), on
    a linear axis to 50 trials; then the model's recency curve of SWR over No
    SWR (the stored difference of :data:`RECENCY_CURVES`), on its own odds
    axis (the curve's odds are against its mean over the unit's visited
    far-well rows, where it sums to zero), drawn from the first point with
    rows (``content_series_panels.supported_curve``), the model's curve
    itself being Figure 5d."""
    data, difference = (axes[name] for name in RECENCY_CELLS)
    draw_recency(data, tables, RECENCY_AXIS)
    linear_axis(difference, *RECENCY_AXIS, "Trials since the\narm's last visit")
    draw_model_difference(
        difference,
        supported_curve(tables, RECENCY_CURVES, "point"),
        RECENCY_CURVES,
        "point",
        None,
    )
    difference.tick_params(labelleft=True)
    difference.set_ylabel("Odds ratio")
    set_title(difference, "Model ratio,\nSWR to No SWR")


#: How far (pt) above q's cells' titles its panel title sits.
VALUE_TITLE_PT = 14


def draw_value(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel q: ``value_arm`` per raw unit, value alone (``Q-value``) then
    with every other term (``joint``), each a value cell
    (``series_figure_standards.draw_value_cell``) on :data:`VALUE_ODDS`, the two
    on one y axis labeled once, the contrast over both."""
    cells = [axes[name] for name in VALUE_CELLS]
    for ax, (name, model) in zip(cells, VALUE_CELLS.items(), strict=True):
        draw_value_cell(
            ax, tables, "value_arm", model, VALUE_ODDS, "content", VALUE_TITLES[name]
        )
    share_left_y_axis(cells[1])
    pair_title(cells, VALUE_PANEL_TITLE, "value|panel title", VALUE_TITLE_PT, False)
