"""The event rule's sensitivity: Supplementary Figure S2f
(:func:`draw_rule_sweep`, of ``rule_sweep.sweep_statistics``), the share of
events with no SWR and the events at other settings of the rule and of the SWR
detector.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator

from continuum_swr_replay.analysis.event_properties.rule_sweep import RULE
from continuum_swr_replay.parameters import DECODE_SAMPLE_S
from continuum_swr_replay.visualization.heldout_gain_panels import (
    REFERENCE_COLOR,
    animal_values,
)
from continuum_swr_replay.visualization.panel_layout import STACKED_YLABEL_Y
from continuum_swr_replay.visualization.publication_style import SMALL_SIZE

SWEEP_SCALES = {
    "probability_threshold": 1.0,
    "minimum_samples": 1000 * DECODE_SAMPLE_S,
    "swr_threshold_z": 1.0,
}
"""What each setting's value is multiplied by on the sweep panel's x axis: the
minimum run length in samples is drawn as the shortest event it keeps, in ms
(n samples of 2 ms; the rule's 8 samples, its 15 ms, is a shortest event of
16 ms)."""


SWEEP_TICKS = {
    "probability_threshold": (0.5, 0.8, 0.95),
    "minimum_samples": (16, 50, 100),
    "swr_threshold_z": (0, 2, 4, 6),
}
"""The sweep panel's x ticks, in its drawn units: the value used and the ends."""


SWEEP_XLABELS = {
    "probability_threshold": "Non-local\nprobability",
    "minimum_samples": "Minimum\nduration (ms)",
    "swr_threshold_z": "SWR\nthreshold (z)",
}
"""The sweep panel's x label of each swept setting."""


def draw_rule_sweep(axes: Sequence[Axes], sweep: pd.DataFrame) -> None:
    """The sweep panel: on the top row, the share of events with no SWR at each
    value of each swept setting (one axis each, sharing the y axis), a thin
    line per animal and their mean over animals in bold with its dots, and on every
    axis the value the paper uses dotted and marked "used"; on the bottom row,
    under each, the events detected at each value (thousands, summed over the
    epochs; flat on the SWR threshold's axis, which relabels the rule's
    events). The first two columns are settings of the event rule, under one
    heading; the third is the SWR detector's threshold (``sweep``:
    ``events_figure_inputs.read_supp_figure02_inputs``' ``rule_sweep``)."""
    n = len(SWEEP_XLABELS)
    shares, counts = axes[:n], axes[n:]
    for ax, ax_count, (setting, xlabel) in zip(
        shares, counts, SWEEP_XLABELS.items(), strict=True
    ):
        mine = sweep[sweep["setting"] == setting]
        x = SWEEP_SCALES[setting] * mine["value"].to_numpy()
        used = SWEEP_SCALES[setting] * RULE[setting]
        animals = pd.DataFrame(
            [animal_values(row, "animals") for _, row in mine.iterrows()]
        )
        ax.plot(x, 100 * animals.to_numpy(), color="k", lw=0.5, alpha=0.5)
        ax.plot(x, 100 * mine["no_swr_fraction_animal_mean"].to_numpy(), color="k", lw=1.0,
                marker="o", ms=2)  # fmt: skip
        ax_count.plot(x, mine["n_events"].to_numpy() / 1000, color="k", lw=1.0,
                      marker="o", ms=2)  # fmt: skip
        for a in (ax, ax_count):
            a.axvline(used, color=REFERENCE_COLOR, lw=0.6, ls=":", zorder=1)
        ax_count.sharex(ax)
        ax.tick_params(labelbottom=False)
        ax_count.set_xticks(SWEEP_TICKS[setting])
        ax_count.set_xlabel(xlabel)
        if ax is not shares[0]:
            ax.sharey(shares[0])
            ax.tick_params(labelleft=False)
            ax_count.sharey(counts[0])
            ax_count.tick_params(labelleft=False)
    shares[0].set_ylim(0, 100)
    shares[0].set_yticks([0, 50, 100])
    shares[0].set_ylabel("No SWR (%)")
    counts[0].set_ylim(0, 1.15 * sweep["n_events"].max() / 1000)
    counts[0].yaxis.set_major_locator(MaxNLocator(2))
    counts[0].set_ylabel("Events\n(1000s)")
    # one left edge for the two rows' labels, left of the wider row's tick
    # labels; the top row's label sits above the end of the bottom row's
    fig = shares[0].figure
    fig.align_ylabels([shares[0], counts[0]])
    shares[0].yaxis.label.set_y(STACKED_YLABEL_Y)
    counts[0].yaxis.label.set_y(0.3)
    for ax, setting in zip(shares, SWEEP_XLABELS, strict=True):
        ax.text(
            SWEEP_SCALES[setting] * RULE[setting], 3, " used", fontsize=SMALL_SIZE,
            color=REFERENCE_COLOR, ha="left", va="bottom",
        )  # fmt: skip
    # one heading over the event rule's two axes, another over the detector's
    first, second = shares[0].get_position(), shares[1].get_position()
    for ax, heading, x in (
        (
            shares[0],
            "Event rule",
            ((first.x0 + second.x1) / 2 - first.x0) / first.width,
        ),
        (shares[2], "SWR detector", 0.5),
    ):
        ax.annotate(
            heading, (x, 1.0), xycoords="axes fraction", xytext=(0, 3),
            textcoords="offset points", ha="center", va="bottom", fontsize=SMALL_SIZE,
        )  # fmt: skip
