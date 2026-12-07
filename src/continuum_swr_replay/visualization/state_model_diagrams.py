"""The schematics of Figure 1's panels a to c: what the switching model is.

Figure 1 (``scripts/figures/generate_figure01.py``) explains the model before it
shows it at work. Each drawing here is a schematic from illustrative curves, not
a fit, and is drawn from the same colors (``simulated_run_panels.STATE_COLORS``)
as the panels of the simulated run:

- :func:`plot_state_diagram`: the four discrete states and the transitions
  between them (panel a);
- :func:`plot_spike_scoring`: how each state scores the same spikes, in three
  scenarios (panel b);
- :func:`plot_position_transitions`: how the represented position moves within
  each state (panel c).
"""

from collections.abc import Sequence

import matplotlib.patches as mpatches
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.gridspec import SubplotSpec

from continuum_swr_replay.visualization.palettes import (
    REFERENCE_COLOR,
    readable_text_color,
    text_color_on,
)
from continuum_swr_replay.visualization.publication_style import (
    LABEL_SIZE,
    SMALL_SIZE,
)
from continuum_swr_replay.visualization.simulated_run_panels import (
    ANIMAL_POS_COLOR,
    CONTINUOUS_COLOR,
    FRAGMENTED_COLOR,
    LOCAL_COLOR,
    NO_SPIKE_COLOR,
    NON_LOCAL_COLOR,
    NON_LOCAL_SHADE_ALPHA,
    STATE_COLORS,
)

# A state diagram spans 1 unit across and this many up (see ``plot_state_diagram``).
STATE_DIAGRAM_HEIGHT = 1.155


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
