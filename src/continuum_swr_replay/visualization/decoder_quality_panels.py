"""The panels of whether the decode is trustworthy: Supplementary Figure S2a, c,
d, e and l.

The states calibrated by held-out spikes (:func:`draw_state_calibration`), the
immobile time over non-local probability (:func:`draw_nonlocal_probability`),
the decoded place's distance from the animal against the Local probability
(:func:`draw_decoded_distance`), the time in each state moving and still
(:func:`draw_state_fractions`, of ``quality_metrics.animal_state_fractions``)
and the posterior's spread (:func:`draw_hpd`). Nothing is computed here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

from continuum_swr_replay.analysis.decode_quality.nonlocal_probability import HIGH_CUT
from continuum_swr_replay.analysis.decode_quality.quality_metrics import (
    MOVEMENT_STATES,
    STATE_PROBABILITY_COLUMNS,
)
from continuum_swr_replay.analysis.event_evidence.state_evidence.summary import (
    probability_bin_center,
)
from continuum_swr_replay.analysis.event_properties.event_statistics import (
    HPD_BIN_EDGES_CM,
    HPD_TIGHT_CM,
)
from continuum_swr_replay.analysis.shared_statistics import animal_mean
from continuum_swr_replay.visualization.heldout_gain_panels import (
    GROUP_COLORS,
    NEUTRAL_DOTS,
    REFERENCE_COLOR,
)
from continuum_swr_replay.visualization.palettes import (
    ANIMAL_LINE_COLOR,
    readable_text_color,
)
from continuum_swr_replay.visualization.publication_style import SMALL_SIZE
from continuum_swr_replay.visualization.simulated_run_panels import STATE_COLORS

CALIBRATION_DODGE = 0.025
"""How far apart the states' points sit at each probability bin (x units)."""


CALIBRATION_COLORS = {
    "Local": STATE_COLORS["Local"],
    "Non-Local Continuous": STATE_COLORS["Continuous"],
    "Non-Local Fragmented": STATE_COLORS["Fragmented"],
}
"""The calibration panel's states (``state_evidence.IN_VISIT_CALIBRATION_METRICS``),
in the decoder figures' state colors."""


CALIBRATION_YLABEL = "State's place over a\nmismatched place\n(nats/spike)"
"""The calibration panel's y label."""


STATE_FRACTION_STATES = {
    "Local": STATE_COLORS["Local"],
    "No-Spike": STATE_COLORS["No-Spike"],
    "Cont.": STATE_COLORS["Continuous"],
    "Frag.": STATE_COLORS["Fragmented"],
}
"""The state-fractions panel's states, in ``quality_metrics.STATE_PROBABILITY_COLUMNS``'
order, each with its name under the axis (Continuous and Fragmented shortened;
panel a names them in full in the same colors) and the decoder figures' color."""


STATE_FRACTION_LABELS = {"moving": "moving", "immobile": "still, at a well"}
"""The state-fractions panel's name of each of ``quality_metrics.MOVEMENT_STATES``."""


STATE_FRACTION_OFFSETS = (-0.2, 0.2)
"""Where each movement state's dots sit about a state's place on the x axis."""


HPD_TICKS_CM = (10, 25, 50, 100, 400)


HPD_XLABEL = "95 % HPD length (cm)"
"""The posterior-spread panel's x label: each event's mean over its bins of the
length of track that holds 95 % of the decoded probability (on one line, clear
of the next row's titles; the mean over the bins is in the caption)."""


HPD_YLABEL = "% of events"


def draw_state_calibration(ax: Axes, bins: pd.DataFrame) -> None:
    """The calibration panel: for Local, Continuous and Fragmented, on one
    axis, the held-out evidence per spike for the state's place over a
    mismatched place against the state's probability, the animals' mean with
    its 95 % interval at each probability bin's center (the states a little
    apart so that the intervals show), each state named at its line's end in
    its color, and a dashed line at zero (``bins``: ``events_figure_inputs.read_supp_figure02_inputs``'
    ``state_calibration``). Random 10-bin immobile windows that start inside a
    well visit, grouped by the state's probability: for Local, the held-out
    tetrodes' spikes at the animal's place over mismatched places; for
    Continuous and Fragmented, the place decoded from one half of the tetrodes
    scored on the other half over mismatched places (a window in which the
    scored half never spiked has no value). No-Spike is not drawn: a confident
    No-Spike label forces both halves silent, so it is no test. The probability
    bins come from the decode with every tetrode, only the remote place is held
    out by the tetrode split, and the encodings are fit on running time in other
    time blocks."""
    ends = []
    for k, (state, color) in enumerate(CALIBRATION_COLORS.items()):
        mine = bins[bins["state"] == state]
        estimate = mine["animal_estimate"].to_numpy()
        centers = mine["pbin"].map(probability_bin_center).to_numpy()
        x = centers + (k - 1) * CALIBRATION_DODGE
        ax.errorbar(
            x, estimate,
            yerr=[estimate - mine["animal_ci_lo"], mine["animal_ci_hi"] - estimate],
            color=color, marker="o", ms=2.5, lw=1.0, capsize=0,
        )  # fmt: skip
        ends.append((estimate[-1], state, color))
    # each state named at its line's end, the names at least a line apart
    # (points), from the highest down
    ax.autoscale_view()
    to_points = 72 / ax.figure.dpi
    offsets, previous = {}, None
    for y, state, _ in sorted(ends, reverse=True):
        y_pt = ax.transData.transform((0, y))[1] * to_points
        placed = y_pt if previous is None else min(y_pt, previous - SMALL_SIZE * 1.15)
        offsets[state], previous = placed - y_pt, placed
    for y, state, color in ends:
        ax.annotate(
            state.removeprefix("Non-Local "), (1.0, y),
            xytext=(2, offsets[state]), textcoords="offset points", ha="left",
            va="center", fontsize=SMALL_SIZE, color=readable_text_color(color),
            annotation_clip=False,
        )  # fmt: skip
    ax.plot([0, 1], [0, 0], color=REFERENCE_COLOR, lw=0.6, ls="--", zorder=1)
    ax.set_xlim(0, 1.3)  # room for the states' names inside the axis
    ax.spines["bottom"].set_bounds(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xlabel("State probability")
    ax.set_ylabel(CALIBRATION_YLABEL)
    ax.set_title("Decoder states, held out", fontsize=SMALL_SIZE, pad=3)


def draw_nonlocal_probability(ax: Axes, distribution: pd.DataFrame) -> None:
    """The non-local probability panel: how the immobile time inside the well
    visits is spread over the decoder's non-local probability, the percent of
    the time per bin of 0.02 on a log axis, a thin line per animal and their
    mean in bold (``shared_statistics.animal_mean``), with the event rule's cut (0.8) dotted and named "used"
    (``distribution``: ``events_figure_inputs.read_supp_figure02_inputs``' ``nonlocal_probability``,
    ``nonlocal_probability.animal_probability_distribution``)."""
    by_animal = distribution.pivot(index="bin_low", columns="animal", values="percent")
    high = distribution.groupby("bin_low")["bin_high"].first()
    center = (by_animal.index.to_numpy() + high.to_numpy()) / 2
    ax.plot(center, by_animal.to_numpy(), color=ANIMAL_LINE_COLOR, lw=0.5)
    ax.plot(
        center, animal_mean(distribution, "bin_low", "percent").to_numpy(),
        color="black", lw=1.2,
    )  # fmt: skip
    ax.set_yscale("log")
    ax.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.axvline(HIGH_CUT, color=REFERENCE_COLOR, lw=0.6, ls=":", zorder=1)
    ax.text(
        HIGH_CUT, 0.98, "used ", transform=ax.get_xaxis_transform(), ha="right",
        va="top", fontsize=SMALL_SIZE, color=REFERENCE_COLOR,
    )  # fmt: skip
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_xlabel("Non-local probability")
    ax.set_ylabel("% of time")
    ax.set_title("Non-local probability,\nimmobile time", fontsize=SMALL_SIZE, pad=3)


def draw_decoded_distance(
    ax: Axes, by_animal: pd.DataFrame, statistics: pd.DataFrame
) -> None:
    """The decoded-place panel: how far the decoded place (the maximum of the
    position estimate conditional on the non-local states) is from the animal
    against the Local probability, over all analyzed time, a thin line per
    animal (the median over its sessions of each session's median) and the mean
    over animals in bold (``by_animal``, ``statistics``: ``events_figure_inputs.read_supp_figure02_inputs``'
    ``decoded_distance``, ``quality_metrics.animal_distance_by_local_probability``)."""
    centers = by_animal.index.to_numpy()
    ax.plot(centers, by_animal.to_numpy(), color=ANIMAL_LINE_COLOR, lw=0.5)
    ax.plot(centers, statistics["animal_mean"].to_numpy(), color="black", lw=1.2)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    # a log axis: the lowest bin of one animal is far above every other value
    ax.set_yscale("log")
    ax.set_yticks([3, 10, 30, 100], ["3", "10", "30", "100"])
    ax.minorticks_off()
    ax.set_xlabel("Local probability")
    ax.set_ylabel("Distance from\nthe animal (cm)")
    ax.set_title(
        "Decoded place against\nthe animal's place", fontsize=SMALL_SIZE, pad=3
    )


def draw_state_fractions(ax: Axes, animals: pd.DataFrame) -> None:
    """The state-fractions panel: for each decoder state, the percent of time
    in it while the animal moves (faster than 4 cm/s, all analyzed time; filled
    dots) and while it is still inside a well visit (open dots), a dot per
    animal and the mean over animals as a bar, each state named under the axis
    in its color and the two kinds of dot named above it, where a title would be (``animals``: ``events_figure_inputs.read_supp_figure02_inputs``' ``state_fractions``,
    ``quality_metrics.animal_state_fractions``)."""
    for k, (column, color) in enumerate(
        zip(STATE_PROBABILITY_COLUMNS, STATE_FRACTION_STATES.values(), strict=True)
    ):
        for movement, offset in zip(
            MOVEMENT_STATES, STATE_FRACTION_OFFSETS, strict=True
        ):
            values = 100.0 * animals[(movement, column)].to_numpy()
            x = np.full(len(values), k + offset)
            ax.plot(
                x, values, "o", ms=2.5, mew=0.6, color=color,
                mfc=color if movement == "moving" else "white", clip_on=False,
            )  # fmt: skip
            ax.plot(
                [k + offset - 0.14, k + offset + 0.14], [values.mean()] * 2,
                color="black", lw=1.2, solid_capstyle="butt",
            )  # fmt: skip
    ax.set_xlim(-0.5, len(STATE_FRACTION_STATES) - 0.5)
    ax.set_xticks(
        range(len(STATE_FRACTION_STATES)), list(STATE_FRACTION_STATES), rotation=90
    )
    for label, color in zip(
        ax.get_xticklabels(), STATE_FRACTION_STATES.values(), strict=True
    ):
        label.set_color(readable_text_color(color))
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel("% of time")
    ax.legend(
        handles=[
            Line2D([], [], ls="", marker="o", ms=2.5, mew=0.6, color=NEUTRAL_DOTS,
                   mfc=NEUTRAL_DOTS if movement == "moving" else "white", label=label)
            for movement, label in STATE_FRACTION_LABELS.items()
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=SMALL_SIZE, handletextpad=0.1,
        borderaxespad=0.0, borderpad=0.0, labelspacing=0.2,
    )  # fmt: skip


def draw_hpd(ax: Axes, distribution: pd.DataFrame) -> None:
    """The posterior-spread panel: for no-SWR and SWR events, the percent of
    the class's events in each HPD coverage bin on a log axis, a thin line per
    animal and their mean in bold (``shared_statistics.animal_mean``) in the class's color, the classes named in
    their colors, and a dotted line at the tight cut
    (``distribution``: ``events_figure_inputs.read_supp_figure02_inputs``' ``hpd``)."""
    for group, color in GROUP_COLORS.items():
        mine = distribution[distribution["group"] == group]
        by_animal = mine.pivot(index="bin_low", columns="animal", values="percent")
        high = mine.groupby("bin_low")["bin_high"].first()
        center = np.sqrt(by_animal.index.to_numpy() * high.to_numpy())
        ax.plot(center, by_animal.to_numpy(), color=color, lw=0.5, alpha=0.5)
        ax.plot(
            center, animal_mean(mine, "bin_low", "percent").to_numpy(), color=color,
            lw=1.2,
        )  # fmt: skip
    ax.axvline(HPD_TIGHT_CM, color=REFERENCE_COLOR, lw=0.6, ls=":", zorder=1)
    ax.text(
        HPD_TIGHT_CM / 1.08, 0.98, f"{HPD_TIGHT_CM:g} cm",
        transform=ax.get_xaxis_transform(), ha="right", va="top",
        fontsize=SMALL_SIZE, color=REFERENCE_COLOR,
    )  # fmt: skip
    # the kinds are named once, in the legend at the top of the figure
    low, high = HPD_BIN_EDGES_CM[0], HPD_BIN_EDGES_CM[-1]
    ax.set_xscale("log")
    ax.set_xlim(low, high)
    ax.set_xticks(HPD_TICKS_CM, [f"{t:g}" for t in HPD_TICKS_CM])
    ax.xaxis.set_minor_locator(NullLocator())
    top = distribution.groupby(["group", "bin_low"])["percent"].max().max()
    ax.set_ylim(0, 1.35 * top)  # room for the names above the lines
    ax.set_xlabel(HPD_XLABEL)
    ax.set_ylabel(HPD_YLABEL)
    ax.set_title("Posterior spread", fontsize=SMALL_SIZE, pad=3)
