#!/usr/bin/env python
"""Generate Figure 1: the switching state-space model for non-local detection.

The figure explains the model and then shows it at work on simulated data:

    a: the four discrete states (Local, No-Spike, and the two non-local states,
       Continuous and Fragmented) and the transitions between them
    b: how each state scores the same spikes — the likelihood of the spikes over
       position, the positions each state allows, and the evidence that results,
       in three scenarios
    c: how the represented position moves within each state
    d: a simulated run — raster, decoded position, state probabilities,
       non-local probability, speed
    e: one example of each kind of simulated spiking in d, at a millisecond
       scale — raster, decoded position, the four state probabilities

The narrative is: what the states are -> how they score spikes -> how their
positions move -> what the model reports over a run -> what each state looks
like inside an event.

Panels a-c are schematics drawn from illustrative curves, not from a fit. Panels
d and e are one simulated run and its decode,
``analysis.detection.simulated_run.simulate_and_decode``; this script only
chooses what to show of it and draws it.

The figure is saved at the journal's full width (17.2 to 17.4 cm;
``panel_layout.fit_full_width``, ``publication_style.check_full_width``), as
every paper figure is, and beside it ``figure01.provenance.json``: the commit
it was drawn at and the simulated run's settings (:data:`SIMULATION`).

Usage:
    python scripts/figures/generate_figure01.py
    python scripts/figures/generate_figure01.py --output-dir paper/figures/figure01
"""

import argparse
import os
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.gridspec import SubplotSpec
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea

from continuum_swr_replay.analysis.detection.simulated_run import (
    DecodedSimulation,
    simulate_and_decode,
)
from continuum_swr_replay.parameters import (
    DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC,
    DEFAULT_NON_LOCAL_THRESHOLD,
)
from continuum_swr_replay.runs.io import write_json
from continuum_swr_replay.runs.provenance import described_commit, produced_by
from continuum_swr_replay.visualization.figure_utilities import (
    save_figure,
    set_figure_defaults,
)
from continuum_swr_replay.visualization.palettes import (
    COLORS,
    REFERENCE_COLOR,
    readable_text_color,
    text_color_on,
)
from continuum_swr_replay.visualization.panel_layout import (
    fit_full_width,
    place_letters,
)
from continuum_swr_replay.visualization.publication_style import (
    FULL_WIDTH_IN,
    LABEL_SIZE,
    SMALL_SIZE,
    check_full_width,
    check_journal_limits,
    check_placement,
    drawn_extent,
    set_publication_style,
)
from continuum_swr_replay.visualization.simulated_run_panels import (
    ANIMAL_POS_COLOR,
    DATA_LEFT,
    DATA_RIGHT,
    NON_LOCAL_COLOR,
    NON_LOCAL_SHADE,
    NON_LOCAL_SHADE_ALPHA,
    STATE_COLORS,
    axes_added,
    example_badge,
    plot_posterior,
    plot_raster,
    posterior_color_limit,
    space_rows_evenly,
)

set_figure_defaults(context="paper")
set_publication_style()
warnings.filterwarnings("ignore")

LOCAL_COLOR, NO_SPIKE_COLOR, CONTINUOUS_COLOR, FRAGMENTED_COLOR = STATE_COLORS.values()

# Panel e's Local example is taken from the pause that holds the first pattern:
# it starts and ends this long before the pattern does.
LOCAL_EXAMPLE_LEAD_S = (1.25, 0.85)
# Panel d's flags for the Local example and the first pattern are about 1 s
# apart, so each is moved this far away from the other.
EXAMPLE_FLAG_SPREAD_S = 0.4
# Panel d's threshold label starts this long after the first non-local event.
THRESHOLD_LABEL_LAG_S = 1.2

# Inches. The figure saves at about 19.9 cm tall: within the 20 cm height Cell
# Press recommends so that the legend fits on the page. It is made
# ``FULL_WIDTH_IN`` wide and its saved width fitted to the journal's full width.
FIGURE_HEIGHT = 7.8
# A state diagram spans 1 unit across and this many up (see ``plot_state_diagram``).
STATE_DIAGRAM_HEIGHT = 1.155

SIMULATION = {"n_neurons": 30, "seed": 0}
"""The simulated run panels d and e draw: its number of place cells and the
seed of its random generator (``simulated_run.simulate_and_decode``'s
arguments), recorded beside the figure."""


def _colored_yticks(
    ax: Axes, ticks: Sequence[float], labels: Sequence[str], colors: Sequence[str]
) -> None:
    """Label the y axis with names in their own colors, without tick marks."""
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=SMALL_SIZE)
    ax.tick_params(axis="y", length=0, pad=2)
    for label, color in zip(ax.get_yticklabels(), colors, strict=True):
        label.set_color(readable_text_color(color))


# ═══════════════════════════════════════════════════════════════════════════
# Panel a — the discrete states
# ═══════════════════════════════════════════════════════════════════════════


def plot_state_diagram(ax: Axes) -> None:
    """Draw the four states, the non-local group and the transitions.

    Every pair of states is joined by a two-way arrow and every state has a
    self-loop. No probability is written: the transitions are learned from each
    recording, under the prior of ``decoding.transitions``.

    The data limits span 1 across and ``STATE_DIAGRAM_HEIGHT`` up with an equal
    aspect, so an axes of that shape is filled exactly.
    """
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.135, -0.135 + STATE_DIAGRAM_HEIGHT)
    ax.set_aspect("equal")
    ax.axis("off")

    centers = {
        "Local": (0.23, 0.80),
        "No-Spike": (0.77, 0.80),
        "Continuous": (0.23, 0.24),
        "Fragmented": (0.77, 0.24),
    }
    radius = 0.19  # wide enough for "Continuous" and "Fragmented" at 6 pt

    for facecolor, edgecolor, alpha in (
        (NON_LOCAL_COLOR, "none", NON_LOCAL_SHADE_ALPHA),
        ("none", NON_LOCAL_COLOR, 1.0),
    ):
        ax.add_patch(
            mpatches.FancyBboxPatch(
                # low enough to hold the self-loops under the two states
                (0.01, -0.035),
                0.98,
                0.515,
                boxstyle="round,pad=0,rounding_size=0.04",
                facecolor=facecolor,
                edgecolor=edgecolor,
                linewidth=0.8,
                alpha=alpha,
            )
        )
    ax.text(
        0.5,
        -0.095,
        "Non-local",
        color=NON_LOCAL_COLOR,
        fontsize=LABEL_SIZE,
        fontweight="bold",
        ha="center",
        va="center",
    )

    names = list(centers)
    for i, from_state in enumerate(names):
        for to_state in names[i + 1 :]:
            start = np.array(centers[from_state])
            end = np.array(centers[to_state])
            unit = (end - start) / np.hypot(*(end - start))
            # Each end close to its state, with none of the patch's default
            # shortening, so that the short arrows between neighbors keep a
            # shaft between their two heads.
            ax.add_patch(
                mpatches.FancyArrowPatch(
                    start + unit * radius * 1.08,
                    end - unit * radius * 1.08,
                    arrowstyle="<->,head_length=2.2,head_width=1.5",
                    shrinkA=0,
                    shrinkB=0,
                    mutation_scale=1,
                    linewidth=0.7,
                    color=REFERENCE_COLOR,
                    zorder=3,
                )
            )

    for name, (cx, cy) in centers.items():
        ax.add_patch(
            mpatches.Circle(
                (cx, cy),
                radius,
                facecolor=STATE_COLORS[name],
                edgecolor="black",
                linewidth=0.7,
                zorder=5,
            )
        )
        ax.text(
            cx,
            cy,
            name,
            color=text_color_on(STATE_COLORS[name]),
            fontsize=SMALL_SIZE,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=6,
        )
        # Self-loop on the outer corner, away from the cross-state arrows.
        side = -1 if cx < 0.5 else 1
        vert = 1 if cy > 0.5 else -1
        ax.add_patch(
            mpatches.FancyArrowPatch(
                (cx + side * radius * 0.55, cy + vert * radius * 0.75),
                (cx - side * radius * 0.12, cy + vert * radius * 1.06),
                connectionstyle=f"arc3,rad={0.9 * side * vert}",
                arrowstyle="->,head_length=2.2,head_width=1.5",
                mutation_scale=1,
                linewidth=0.7,
                color="#444444",
                zorder=7,
                clip_on=False,
            )
        )


# ═══════════════════════════════════════════════════════════════════════════
# Panel b — how each state scores the spikes
# ═══════════════════════════════════════════════════════════════════════════


def plot_spike_scoring(fig: Figure, slot: SubplotSpec) -> None:
    """Three scenarios: the same kind of evidence, scored by each state.

    Each scenario stacks the likelihood of the observed spikes over position,
    the positions each state allows (Local: a narrow band at the animal;
    Non-local: the whole track), and the relative evidence for Local, Non-local
    and No-Spike. The first two scenarios share one likelihood and differ only
    in where the animal is.

    The curves are illustrative. The evidence is computed from them the way the
    model does: a state's evidence is the likelihood averaged over the positions
    the state allows (the Local kernel is normalized, so it acts as a prior over
    position centered on the animal), and No-Spike's is a single number. The
    three are scaled to sum to 1. The No-Spike values are chosen by hand: small
    when spikes are observed, large when none are.
    """
    x = np.linspace(0, 1, 400)
    place_field = np.exp(-0.5 * ((x - 0.35) / 0.09) ** 2)
    local_kernel_std = 0.045
    # (title, animal position, likelihood of the spikes over position,
    #  likelihood of the spikes under No-Spike)
    scenarios = [
        ("Spikes match the\nanimal's position", 0.35, 0.02 + place_field, 1e-3),
        ("Spikes match\nanother position", 0.78, 0.02 + place_field, 1e-3),
        ("No spikes", 0.35, 0.10 + 0.06 * np.cos(2 * np.pi * x), 1.0),
    ]
    evidence_colors = [LOCAL_COLOR, NON_LOCAL_COLOR, NO_SPIKE_COLOR]
    gs = slot.subgridspec(
        3, 3, height_ratios=[1.0, 0.36, 0.62], hspace=0.5, wspace=0.14
    )

    for col, (title, animal, likelihood, no_spike_likelihood) in enumerate(scenarios):
        kernel = np.exp(-0.5 * ((x - animal) / local_kernel_std) ** 2)
        kernel /= kernel.sum()
        evidence = np.array(
            [(kernel * likelihood).sum(), likelihood.mean(), no_spike_likelihood]
        )
        evidence /= evidence.sum()

        ax = fig.add_subplot(gs[0, col])
        ax.fill_between(x, likelihood, color="#bbbbbb", linewidth=0)
        ax.plot(x, likelihood, color="#333333", linewidth=0.9)
        ax.axvline(animal, color=ANIMAL_POS_COLOR, linewidth=0.9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.12)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_title(title, fontsize=SMALL_SIZE, pad=3, linespacing=0.95)
        if col == 0:
            ax.set_ylabel("Likelihood\nof spikes", fontsize=SMALL_SIZE, labelpad=3)
            ax.text(
                animal + 0.04,
                1.06,
                "animal",
                color=ANIMAL_POS_COLOR,
                fontsize=SMALL_SIZE,
                ha="left",
                va="center",
            )

        ax_allowed = fig.add_subplot(gs[1, col])
        strips = [kernel / kernel.max(), np.full_like(x, 0.55)]
        for row, (strip, color) in enumerate(
            zip(strips, (LOCAL_COLOR, NON_LOCAL_COLOR), strict=True)
        ):
            bottom = 1 - row - 0.82
            ax_allowed.imshow(
                strip[None, :],
                cmap=LinearSegmentedColormap.from_list("strip", ["white", color]),
                vmin=0,
                vmax=1,
                aspect="auto",
                extent=(0, 1, bottom, 1 - row),
            )
            ax_allowed.add_patch(
                mpatches.Rectangle(
                    (0, bottom), 1, 0.82, fill=False, edgecolor=color, linewidth=0.5
                )
            )
        ax_allowed.axvline(animal, color=ANIMAL_POS_COLOR, linewidth=0.9)
        ax_allowed.set_xlim(0, 1)
        ax_allowed.set_ylim(-0.9, 1.05)
        ax_allowed.set_xticks([])
        ax_allowed.set_yticks([])
        for spine in ax_allowed.spines.values():
            spine.set_visible(False)
        ax_allowed.set_xlabel("Position", fontsize=SMALL_SIZE, labelpad=1)
        if col == 0:
            _colored_yticks(
                ax_allowed,
                [0.59, -0.41],
                ["Local", "Non-local"],
                (LOCAL_COLOR, NON_LOCAL_COLOR),
            )
            ax_allowed.text(
                0.0,
                1.12,
                "Positions each state allows",
                fontsize=SMALL_SIZE,
                ha="left",
                va="bottom",
                clip_on=False,
            )

        ax_evidence = fig.add_subplot(gs[2, col])
        ax_evidence.barh([2, 1, 0], evidence, color=evidence_colors, height=0.72)
        favored = int(np.argmax(evidence))
        ax_evidence.text(
            evidence[favored] + 0.03,
            2 - favored,
            "favored",
            fontsize=SMALL_SIZE,
            va="center",
            ha="left",
            color=readable_text_color(evidence_colors[favored]),
            fontweight="bold",
        )
        ax_evidence.set_xlim(0, 1.45)
        ax_evidence.set_ylim(-0.6, 2.6)
        ax_evidence.set_xticks([0, 1])
        ax_evidence.tick_params(axis="x", pad=1)
        ax_evidence.set_yticks([])
        ax_evidence.spines["bottom"].set_bounds(0, 1)
        if col == 1:
            ax_evidence.set_xlabel(
                "Relative evidence for each state", fontsize=SMALL_SIZE, labelpad=1
            )
        if col == 0:
            _colored_yticks(
                ax_evidence,
                [2, 1, 0],
                ["Local", "Non-local", "No-Spike"],
                evidence_colors,
            )


# ═══════════════════════════════════════════════════════════════════════════
# Panel c — how the represented position moves within each state
# ═══════════════════════════════════════════════════════════════════════════


def plot_position_transitions(fig: Figure, slot: SubplotSpec) -> None:
    """Position-to-position transition of each state, in panel a's 2 x 2 layout.

    - Local: the next position is at the animal, whatever the current one. In the
      detector the Local transition is uniform and the likelihood kernel pins it
      to the animal (``base.initialize_continuous_state_transition``); the panel
      draws the combined effect, a band at the animal's position.
    - No-Spike: the state has no position.
    - Continuous: a Gaussian random walk, so the next position is nearby.
    - Fragmented: uniform, so the next position is anywhere.
    """
    gs = slot.subgridspec(2, 3, width_ratios=[1, 1, 0.08], hspace=0.4, wspace=0.16)
    n_bins = 50
    bins = np.arange(n_bins)
    animal_bin = 0.68 * n_bins

    # (n_bins, n_bins): row = position now, column = position next
    # Each row is scaled by the whole Gaussian's mass, not by the part that falls
    # on the track, so the band is the same at the track's ends as in its middle.
    random_walk_std = 5.0
    random_walk = np.exp(
        -0.5 * ((bins[None, :] - bins[:, None]) / random_walk_std) ** 2
    ) / (random_walk_std * np.sqrt(2 * np.pi))
    uniform = np.full((n_bins, n_bins), 1 / n_bins)
    at_animal = np.exp(-0.5 * ((bins[None, :] - animal_bin) / 3.5) ** 2) * np.ones(
        (n_bins, 1)
    )
    at_animal /= at_animal.sum(axis=1, keepdims=True)

    cells = [
        ("Local", LOCAL_COLOR, at_animal, "follow the animal"),
        ("No-Spike", NO_SPIKE_COLOR, None, "no position"),
        ("Continuous", CONTINUOUS_COLOR, random_walk, "move nearby"),
        ("Fragmented", FRAGMENTED_COLOR, uniform, "move anywhere"),
    ]
    vmax = max(t.max() for _, _, t, _ in cells if t is not None)
    image = None
    for k, (name, color, transition, rule) in enumerate(cells):
        ax = fig.add_subplot(gs[k // 2, k % 2])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
        ax.set_anchor("N" if k < 2 else "S")
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor(color)
            spine.set_linewidth(1.2)
        if transition is None:
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            for spine in ax.spines.values():
                spine.set_linewidth(1.0)
                spine.set_linestyle((0, (2, 2)))
        else:
            image = ax.imshow(
                transition.T,
                origin="lower",
                cmap="magma",
                vmin=0,
                vmax=vmax,
                interpolation="nearest",
            )
        if name == "Local":
            ax.plot(
                [1.0, 1.09],
                [animal_bin / n_bins] * 2,
                color=ANIMAL_POS_COLOR,
                linewidth=1.2,
                transform=ax.transAxes,
                clip_on=False,
                solid_capstyle="butt",
            )
        ax.set_title(
            f"{name}\n{rule}",
            fontsize=SMALL_SIZE,
            color=readable_text_color(color),
            pad=2,
            linespacing=0.95,
        )
        if name == "Continuous":
            ax.set_xlabel("Position now", fontsize=SMALL_SIZE, labelpad=2)
            ax.set_ylabel("Position next", fontsize=SMALL_SIZE, labelpad=2)

    colorbar = fig.colorbar(image, cax=fig.add_subplot(gs[:, 2]))
    colorbar.set_ticks([0, vmax])
    colorbar.set_ticklabels(["0", "max"])
    colorbar.ax.tick_params(pad=1)
    colorbar.set_label("Transition probability", fontsize=SMALL_SIZE, labelpad=-4)
    colorbar.outline.set_linewidth(0.5)


# ═══════════════════════════════════════════════════════════════════════════
# Panels d and e — the simulation and its decode
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class Example:
    """One column of panel e and its numbered flag in panel d."""

    state: str
    spiking: str  # what the simulated spikes do
    color: str
    pattern: tuple[float, float] | None  # s; when the simulated pattern occurs
    window: tuple[float, float]  # s; the time shown
    flag_shift: float = 0.0  # s; how far panel d's flag sits from where it points

    @property
    def origin(self) -> float:
        """Time zero of the column, in s: the pattern's start, else the window's."""
        return self.pattern[0] if self.pattern is not None else self.window[0]

    @property
    def flag_time(self) -> float:
        """Where panel d's flag points, in s."""
        return float(np.mean(self.pattern if self.pattern is not None else self.window))


def choose_examples(sim: DecodedSimulation) -> list[Example]:
    """Panel e's columns, in time order: one per pattern, after a Local window.

    The Local window is taken from the pause that holds the first pattern, before
    that pattern starts. The two Continuous examples differ in what the spikes
    represent: a sweep along the track, and a remote place held still.
    """

    def around(pattern: tuple[float, float]) -> tuple[float, float]:
        pad = 0.6 * (pattern[1] - pattern[0]) + 0.03
        return (pattern[0] - pad, pattern[1] + pad)

    sweep, scatter, stationary, silence = (
        sim.patterns[name] for name in ("sweep", "fragmented", "stationary", "silence")
    )
    local_window = (
        sweep[0] - LOCAL_EXAMPLE_LEAD_S[0],
        sweep[0] - LOCAL_EXAMPLE_LEAD_S[1],
    )
    in_window = (sim.time >= local_window[0]) & (sim.time <= local_window[1])
    if not (sim.speed[in_window] < DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC).all():
        raise ValueError(
            f"the Local example window {local_window} s is not within a pause: "
            "the simulated behavior has changed"
        )
    return [
        Example(
            "Local",
            "spikes at the\nanimal's position",
            LOCAL_COLOR,
            None,
            local_window,
            flag_shift=-EXAMPLE_FLAG_SPREAD_S,
        ),
        Example(
            "Continuous",
            "spikes sweep\nalong the track",
            CONTINUOUS_COLOR,
            sweep,
            around(sweep),
            flag_shift=EXAMPLE_FLAG_SPREAD_S,
        ),
        Example(
            "Fragmented",
            "spikes at\nscattered positions",
            FRAGMENTED_COLOR,
            scatter,
            around(scatter),
        ),
        Example(
            "Continuous",
            "spikes stay at\nanother position",
            CONTINUOUS_COLOR,
            stationary,
            around(stationary),
        ),
        Example("No-Spike", "no spikes\n", NO_SPIKE_COLOR, silence, around(silence)),
    ]


def _next_time_at_track_start(sim: DecodedSimulation, after: float) -> float:
    """Middle of the animal's first visit to the track's start after ``after``, in s."""
    at_start = (sim.time > after) & (sim.position <= sim.position.min() + 1.0)
    first = int(np.flatnonzero(at_start)[0])
    last = first + int(np.argmin(at_start[first:]))  # the visit's end
    return float(sim.time[(first + last) // 2])


def plot_simulated_run(
    fig: Figure,
    slot: SubplotSpec,
    sim: DecodedSimulation,
    examples: list[Example],
    posterior_vmax: float,
) -> None:
    """Panel d: raster, decoded position, state probabilities, non-local
    probability and speed.

    The raster is sorted by place-field position and sits directly above the
    decoded position, so the spikes can be read against the decode. Numbered
    flags mark the examples of panel e.
    """
    gs = slot.subgridspec(5, 1, height_ratios=[0.8, 0.8, 0.5, 0.5, 0.48], hspace=0.24)
    ax_raster = fig.add_subplot(gs[0])
    ax_posterior = fig.add_subplot(gs[1], sharex=ax_raster)
    ax_states = fig.add_subplot(gs[2], sharex=ax_raster)
    ax_non_local = fig.add_subplot(gs[3], sharex=ax_raster)
    ax_speed = fig.add_subplot(gs[4], sharex=ax_raster)

    plot_raster(ax_raster, sim.sorted_spikes, linewidth=0.5, rasterized=True)
    ax_raster.set_ylabel("Neuron, by\nfield position", fontsize=LABEL_SIZE, labelpad=3)
    for k, example in enumerate(examples):
        ax_raster.annotate(
            str(k + 1),
            xy=(example.flag_time, 1.0),
            xytext=(example.flag_time + example.flag_shift, 1.2),
            xycoords=ax_raster.get_xaxis_transform(),
            textcoords=ax_raster.get_xaxis_transform(),
            fontsize=SMALL_SIZE,
            fontweight="bold",
            color=text_color_on(example.color),
            ha="center",
            va="center",
            annotation_clip=False,
            bbox=example_badge(example.color),
            arrowprops={
                "arrowstyle": "-",
                "color": example.color,
                "linewidth": 0.8,
                "shrinkA": 0,
                "shrinkB": 0,
            },
        )

    plot_posterior(
        ax_posterior,
        sim.posterior,
        sim.position_bins,
        sim.time,
        sim.position,
        vmax=posterior_vmax,
        linewidth=0.6,
        dashes=(2.5, 3.5),
    )
    ax_posterior.set_ylabel("Decoded\nposition (cm)", fontsize=LABEL_SIZE, labelpad=3)
    # Labeled where the animal first turns at the track's start: the space above
    # that turn is empty.
    ax_posterior.text(
        _next_time_at_track_start(sim, examples[1].window[1]),
        0.62 * sim.position_bins.max(),
        "animal's\nposition",
        fontsize=SMALL_SIZE,
        color=ANIMAL_POS_COLOR,
        ha="center",
        va="center",
        linespacing=0.95,
    )

    # The states' probabilities sum to one at every time: stacked, each state's
    # band is its share.
    ax_states.stackplot(
        sim.time,
        sim.state_probabilities.T,
        colors=[
            STATE_COLORS[state.removeprefix("Non-Local ")] for state in sim.state_names
        ],
        linewidth=0,
        rasterized=True,
    )
    ax_states.set_ylim(0, 1)
    ax_states.set_yticks([0, 1])
    ax_states.set_ylabel("State\nprob.", fontsize=LABEL_SIZE, labelpad=3)

    for start, end in sim.non_local_events:
        ax_non_local.axvspan(start, end, **NON_LOCAL_SHADE)
    ax_non_local.plot(
        sim.time, sim.non_local_probability, color=NON_LOCAL_COLOR, linewidth=1.0
    )
    ax_non_local.axhline(
        DEFAULT_NON_LOCAL_THRESHOLD,
        color=REFERENCE_COLOR,
        linestyle="--",
        linewidth=0.6,
    )
    ax_non_local.text(
        sim.non_local_events[0][1] + THRESHOLD_LABEL_LAG_S,
        DEFAULT_NON_LOCAL_THRESHOLD - 0.06,
        f"event threshold, {DEFAULT_NON_LOCAL_THRESHOLD:g}",
        fontsize=SMALL_SIZE,
        color=REFERENCE_COLOR,
        ha="left",
        va="top",
    )
    ax_non_local.set_ylim(0, 1.05)
    ax_non_local.set_yticks([0, 1])
    ax_non_local.set_ylabel("Non-local\nprob.", fontsize=LABEL_SIZE, labelpad=3)
    definition = HPacker(
        children=[
            TextArea(text, textprops={"fontsize": SMALL_SIZE, "color": color})
            for text, color in (
                ("P(non-local) = ", NON_LOCAL_COLOR),
                ("P(Continuous)", CONTINUOUS_COLOR),
                (" + ", NON_LOCAL_COLOR),
                ("P(Fragmented)", FRAGMENTED_COLOR),
            )
        ],
        align="baseline",
        pad=0,
        sep=1.0,
    )
    ax_non_local.add_artist(
        AnchoredOffsetbox(
            loc="center right",
            child=definition,
            pad=0.0,
            frameon=False,
            bbox_to_anchor=(1.0, 0.42),
            bbox_transform=ax_non_local.transAxes,
            borderpad=0.0,
        )
    )

    ax_speed.fill_between(sim.time, sim.speed, color=COLORS["All Events"], linewidth=0)
    ax_speed.axhline(
        DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC,
        color="black",
        linewidth=0.5,
        linestyle=":",
    )
    # Labeled in the pause that holds the last example.
    ax_speed.text(
        examples[-1].flag_time,
        DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC + 3,
        f"{DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC:g} cm/s",
        fontsize=SMALL_SIZE,
        ha="center",
        va="bottom",
    )
    ax_speed.set_ylim(0, None)
    ax_speed.set_ylabel("Speed\n(cm/s)", fontsize=LABEL_SIZE, labelpad=3)
    ax_speed.set_xlabel("Time (s)", fontsize=LABEL_SIZE, labelpad=2)

    # The run is shown until the animal is back at the track's start after the
    # last example; the pauses after that hold no example.
    overview_end = _next_time_at_track_start(sim, examples[-1].window[1])
    axes = (ax_raster, ax_posterior, ax_states, ax_non_local, ax_speed)
    for ax in axes:
        ax.set_xlim(sim.time[0], overview_end)
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)


def plot_examples(
    fig: Figure,
    slot: SubplotSpec,
    sim: DecodedSimulation,
    examples: list[Example],
    posterior_vmax: float,
) -> None:
    """Panel e: raster, decoded position and state probabilities per example.

    Each column is one example on its own millisecond axis, with zero at the
    start of the simulated pattern (the start of the window for Local). A bar
    above the raster marks when the simulated pattern occurs; shading marks the
    non-local events (``sim.non_local_events``); the legend under the last
    column names the shading and the states' lines.
    """
    gs = slot.subgridspec(
        3, len(examples), height_ratios=[1.0, 1.0, 0.75], hspace=0.14, wspace=0.2
    )
    for k, example in enumerate(examples):
        start, end = example.window

        def to_ms(time_s, origin: float = example.origin):
            """Seconds of the run to the column's milliseconds."""
            return (time_s - origin) * 1e3

        rows = slice(*np.searchsorted(sim.time, [start, end]))
        time_ms = to_ms(sim.time[rows])
        ax_raster = fig.add_subplot(gs[0, k])
        ax_posterior = fig.add_subplot(gs[1, k], sharex=ax_raster)
        ax_states = fig.add_subplot(gs[2, k], sharex=ax_raster)
        axes = (ax_raster, ax_posterior, ax_states)

        plot_raster(
            ax_raster,
            [
                to_ms(spikes[(spikes >= start) & (spikes <= end)])
                for spikes in sim.sorted_spikes
            ],
            linewidth=0.6,
        )
        if example.pattern is not None:
            ax_raster.plot(
                [0, to_ms(example.pattern[1])],
                [1.05, 1.05],
                color=example.color,
                linewidth=1.5,
                solid_capstyle="butt",
                transform=ax_raster.get_xaxis_transform(),
                clip_on=False,
            )
        ax_raster.text(
            0.5,
            1.47,
            example.state,
            transform=ax_raster.transAxes,
            fontsize=LABEL_SIZE,
            fontweight="bold",
            color=readable_text_color(example.color),
            ha="center",
            va="center",
        )
        ax_raster.text(
            0.5,
            1.39,
            example.spiking,
            transform=ax_raster.transAxes,
            fontsize=SMALL_SIZE,
            color="#444444",
            ha="center",
            va="top",
            linespacing=1.0,
        )
        ax_raster.text(
            0.03,
            1.47,
            str(k + 1),
            transform=ax_raster.transAxes,
            fontsize=SMALL_SIZE,
            fontweight="bold",
            color=text_color_on(example.color),
            ha="center",
            va="center",
            bbox=example_badge(example.color),
        )

        plot_posterior(
            ax_posterior,
            sim.posterior[rows],
            sim.position_bins,
            time_ms,
            sim.position[rows],
            vmax=posterior_vmax,
            linewidth=0.8,
        )

        for i, state in enumerate(sim.state_names):
            name = state.removeprefix("Non-Local ")
            ax_states.plot(
                time_ms,
                sim.state_probabilities[rows, i],
                color=STATE_COLORS[name],
                linewidth=1.0,
                label=name,
            )
        ax_states.set_ylim(0, 1.05)
        ax_states.set_yticks([0, 1])
        ax_states.set_xlabel("Time (ms)", fontsize=LABEL_SIZE, labelpad=2)

        for nl_start, nl_end in sim.non_local_events:
            if nl_end > start and nl_start < end:
                for ax in axes:
                    ax.axvspan(
                        to_ms(nl_start), to_ms(nl_end), **NON_LOCAL_SHADE, zorder=0
                    )
        for ax in axes:
            ax.set_xlim(to_ms(start), to_ms(end))
            if k > 0:
                ax.tick_params(labelleft=False)
        ax_raster.tick_params(labelbottom=False)
        ax_posterior.tick_params(labelbottom=False)

        if k == 0:
            ax_raster.set_ylabel("Neuron", fontsize=LABEL_SIZE, labelpad=3)
            ax_posterior.set_ylabel(
                "Decoded\nposition (cm)", fontsize=LABEL_SIZE, labelpad=3
            )
            ax_states.set_ylabel("State\nprob.", fontsize=LABEL_SIZE, labelpad=3)
        if k == len(examples) - 1:
            # The shading, then the four states.
            state_lines, state_names = ax_states.get_legend_handles_labels()
            ax_states.legend(
                [
                    mpatches.Patch(
                        facecolor=NON_LOCAL_COLOR,
                        alpha=2 * NON_LOCAL_SHADE_ALPHA,
                        linewidth=0,
                    ),
                    *state_lines,
                ],
                ["non-local event", *state_names],
                fontsize=SMALL_SIZE,
                frameon=False,
                ncol=5,
                handlelength=1.0,
                columnspacing=0.8,
                loc="upper right",
                bbox_to_anchor=(1.0, -0.72),
                borderaxespad=0,
            )


# ═══════════════════════════════════════════════════════════════════════════
# Main Figure Assembly
# ═══════════════════════════════════════════════════════════════════════════


def place_state_diagram(fig: Figure, ax_a: Axes, axes_d: Sequence[Axes]) -> None:
    """Panel a at its height, as wide as the state diagram's shape
    (:data:`STATE_DIAGRAM_HEIGHT`) makes it at the figure's width, starting at
    the left edge of panel d's labels."""
    fig.draw_without_rendering()
    box = ax_a.get_position(original=True)
    width = box.height * fig.get_figheight() / STATE_DIAGRAM_HEIGHT / fig.get_figwidth()
    ax_a.set_position((drawn_extent(fig, axes_d).x0, box.y0, width, box.height))
    fig.draw_without_rendering()


def generate_figure(sim: DecodedSimulation) -> Figure:
    """Generate complete Figure 1.

    Parameters
    ----------
    sim : DecodedSimulation
        The default simulated run and its decode (``simulate_and_decode()``):
        the labels of panels d and e are placed for it.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Its saved width fitted to the journal's full width
        (``panel_layout.fit_full_width``); its texts and panels run into no
        other (``check_placement``).
    """
    examples = choose_examples(sim)
    # the scale of the non-local posterior inside the non-local events
    posterior_vmax = posterior_color_limit(
        sim.non_local_posterior, sim.time, sim.non_local_events
    )

    # The rows are placed by hand below, from what each one draws, so the
    # automatic layout the paper defaults switch on must be off.
    fig = plt.figure(figsize=(FULL_WIDTH_IN, FIGURE_HEIGHT), dpi=450, layout="none")

    # Provisional vertical positions; the rows are re-spaced below.
    gs_bc = fig.add_gridspec(
        1,
        2,
        left=0.326,
        right=0.955,
        top=0.93,
        bottom=0.755,
        width_ratios=[2.5, 1.45],
        wspace=0.194,
    )
    gs_d = fig.add_gridspec(
        1, 1, left=DATA_LEFT, right=DATA_RIGHT, top=0.66, bottom=0.36
    )
    gs_e = fig.add_gridspec(
        1, 1, left=DATA_LEFT, right=DATA_RIGHT, top=0.30, bottom=0.055
    )
    axes_b = axes_added(fig, lambda: plot_spike_scoring(fig, gs_bc[0]))
    axes_c = axes_added(fig, lambda: plot_position_transitions(fig, gs_bc[1]))
    axes_d = axes_added(
        fig, lambda: plot_simulated_run(fig, gs_d[0], sim, examples, posterior_vmax)
    )
    axes_e = axes_added(
        fig, lambda: plot_examples(fig, gs_e[0], sim, examples, posterior_vmax)
    )
    fig.align_ylabels([*axes_d, *axes_e[:3]])
    fig.draw_without_rendering()

    # Panel a is as tall as panel b's drawing (the top of its plots to the bottom
    # of its axis label) and starts at the left edge of panel d's labels.
    top = axes_b[0].get_position().y1
    bottom = drawn_extent(fig, axes_b).y0
    ax_a = fig.add_axes((0.0, bottom, 1.0, top - bottom))
    plot_state_diagram(ax_a)
    place_state_diagram(fig, ax_a, axes_d)

    # Equal gaps between the rows, measured from one row's drawing to the next's.
    rows = [[ax_a, *axes_b, *axes_c], axes_d, axes_e]
    space_rows_evenly(fig, rows)
    # the saved width is the journal's full width: the panels take the room,
    # panel a keeps its shape
    fit_full_width(fig, relayout=lambda: place_state_diagram(fig, ax_a, axes_d))

    # Panel letters: a, d and e share a left edge; a, b and c share a top edge.
    # The figure is at the journal's full height: no letter adds to it.
    panels = {"a": [ax_a], "b": axes_b, "c": axes_c, "d": axes_d, "e": axes_e}
    place_letters(
        fig,
        panels,
        rows=["abc"],
        columns=["ade"],
        ceiling=drawn_extent(fig, rows[0]).y1,
    )
    check_placement(fig, panels)

    return fig


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("paper/figures/figure01"),
    )
    parser.add_argument("--dpi", type=int, default=450)
    parser.add_argument("--show", action="store_true")

    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # the commit is read before the figure's own files are overwritten
    record = {
        "produced_by": produced_by(__file__),
        "git_commit": described_commit(),
        "simulation": SIMULATION,
    }
    print("Simulating and decoding (EM)...")
    fig = generate_figure(simulate_and_decode(**SIMULATION))

    print(f"Saving to {args.output_dir}...")
    check_journal_limits(fig)
    check_full_width(fig)
    save_figure(fig, "figure01", base_dir=args.output_dir, dpi=args.dpi)
    write_json(
        args.output_dir / "figure01.provenance.json",
        record,
        indent=2,
        final_newline=True,
    )

    if args.show:
        plt.show()
    else:
        plt.close("all")

    print("Done.")


if __name__ == "__main__":
    main()
