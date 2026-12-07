"""What the figures of the simulated run share, and Figure 1's panels d and e.

Figure 1 (``scripts/figures/generate_figure01.py``) and the memoryless
comparison (``scripts/figures/generate_supp_figure01.py``) draw the same
simulated run (``analysis.detection.simulated_run``) and read as one pair, so
the state colors, the decoded-position panel and the rows spaced from what
they draw are defined once, here; the type sizes and the checks every paper
figure passes are in ``visualization.publication_style``.

Figure 1's own panels of the run are here too: :func:`plot_simulated_run` (panel
d, the run), :func:`plot_state_examples` (panel e, one column per kind of
simulated spiking) and :func:`choose_state_examples`, which picks those columns
(:class:`StateExample`). The memoryless comparison's columns are its own
(``comparison_claims.Example``, drawn by ``memoryless_comparison_panels``): they
show detectors against simulated events, not states.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import matplotlib.patches as mpatches
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import SubplotSpec
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
from matplotlib.transforms import Bbox

from continuum_swr_replay.analysis.event_definition.immobility import is_still
from continuum_swr_replay.parameters import (
    DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC,
    DEFAULT_NON_LOCAL_THRESHOLD,
)
from continuum_swr_replay.visualization.figure_utilities import WONG
from continuum_swr_replay.visualization.palettes import (
    COLORS,
    REFERENCE_COLOR,
    readable_text_color,
    text_color_on,
)
from continuum_swr_replay.visualization.publication_style import (
    LABEL_SIZE,
    SMALL_SIZE,
)

if TYPE_CHECKING:
    from continuum_swr_replay.analysis.detection.simulated_run import (
        DecodedSimulation,
    )
from continuum_swr_replay.visualization.publication_style import drawn_extent

__all__ = [
    "StateExample",
    "axes_added",
    "choose_state_examples",
    "example_badge",
    "plot_posterior",
    "plot_raster",
    "plot_simulated_run",
    "plot_state_examples",
    "posterior_color_limit",
    "space_rows_evenly",
    "ANIMAL_POS_COLOR",
    "CONTINUOUS_COLOR",
    "DATA_LEFT",
    "DATA_RIGHT",
    "FRAGMENTED_COLOR",
    "LOCAL_COLOR",
    "NO_SPIKE_COLOR",
    "NON_LOCAL_COLOR",
    "NON_LOCAL_SHADE",
    "NON_LOCAL_SHADE_ALPHA",
    "STATE_COLORS",
]

# Keyed by the figures' name for each state: the detector's name without its
# "Non-Local " prefix. Local and No-Spike are the palette's (``COLORS``), as in
# every other figure. The palette has no color for the two non-local states
# (Continuous and Fragmented): its colors for them equal Non-Local and SWR.
STATE_COLORS = {
    "Local": COLORS["Local"],
    "No-Spike": COLORS["No-Spike"],
    "Continuous": WONG[1],
    "Fragmented": WONG[6],
}
LOCAL_COLOR, NO_SPIKE_COLOR, CONTINUOUS_COLOR, FRAGMENTED_COLOR = STATE_COLORS.values()
NON_LOCAL_COLOR = COLORS["Non-Local"]
NON_LOCAL_SHADE_ALPHA = 0.13
# The shading of a non-local event.
NON_LOCAL_SHADE = {
    "color": NON_LOCAL_COLOR,
    "alpha": NON_LOCAL_SHADE_ALPHA,
    "linewidth": 0,
}
ANIMAL_POS_COLOR = "magenta"

# The data axes of the panels that span the figure, in figure fractions.
DATA_LEFT, DATA_RIGHT = 0.095, 0.985
# Space shown beyond each end of the track in the decoded-position plots.
POSITION_MARGIN_CM = 8.0


def example_badge(color: str) -> dict:
    """The ``bbox`` of a numbered example flag."""
    return {"boxstyle": "circle,pad=0.18", "facecolor": color, "edgecolor": "none"}


def plot_raster(
    ax: Axes,
    spikes: Sequence[np.ndarray],
    *,
    linewidth: float,
    rasterized: bool = False,
) -> None:
    """Spikes of each cell on its own row, the cells numbered from 1.

    Parameters
    ----------
    ax : Axes
    spikes : sequence of np.ndarray
        Each cell's spike times, in the units of the x axis.
    linewidth : float
        Of a spike's tick, in points.
    rasterized : bool, optional
        Draw the ticks as an image, for a raster of many spikes.
    """
    n_neurons = len(spikes)
    ax.eventplot(
        spikes,
        lineoffsets=np.arange(1, n_neurons + 1),
        linelengths=0.85,
        colors="black",
        linewidths=linewidth,
        **({"rasterized": True} if rasterized else {}),
    )
    ax.set_ylim(0.3, n_neurons + 0.7)
    ax.set_yticks([1, n_neurons])


def plot_posterior(
    ax: Axes,
    posterior: np.ndarray,
    position_bins: np.ndarray,
    time: np.ndarray,
    animal_position: np.ndarray,
    *,
    vmax: float,
    linewidth: float,
    dashes: tuple[float, float] | None = None,
) -> None:
    """Posterior over position with the animal's position on top.

    Parameters
    ----------
    ax : Axes
    posterior : np.ndarray, shape (n_time, n_position)
    position_bins : np.ndarray, shape (n_position,)
        Bin centers, in cm, evenly spaced.
    time : np.ndarray, shape (n_time,)
        The x coordinate of each row, on an even grid.
    animal_position : np.ndarray, shape (n_animal,) or (n_time,)
        The animal's position, in cm, drawn against ``time`` when it has one
        value per row.
    vmax : float
        Top of the color scale.
    linewidth : float
        Of the animal's position, in points.
    dashes : tuple of float, optional
        Dash pattern of the animal's position; solid when None.
    """
    time_step = time[1] - time[0]
    bin_size = position_bins[1] - position_bins[0]
    # Every decoded bin is given to the renderer, which averages the bins that
    # share a pixel ("antialiased"); none is dropped.
    ax.imshow(
        posterior.T,
        origin="lower",
        aspect="auto",
        extent=(
            time[0] - time_step / 2,
            time[-1] + time_step / 2,
            position_bins[0] - bin_size / 2,
            position_bins[-1] + bin_size / 2,
        ),
        cmap="bone_r",
        vmin=0,
        vmax=vmax,
        interpolation="antialiased",
        rasterized=True,
    )
    (line,) = ax.plot(
        time, animal_position, color=ANIMAL_POS_COLOR, linewidth=linewidth
    )
    if dashes:
        line.set_dashes(dashes)
    # Room beyond the track's ends: the animal pauses at an end, and its position
    # would otherwise lie on the edge of the axes and be clipped.
    ax.set_ylim(
        position_bins[0] - POSITION_MARGIN_CM,
        position_bins[-1] + POSITION_MARGIN_CM,
    )


def posterior_color_limit(posterior: np.ndarray, time: np.ndarray, events) -> float:
    """Top of a decoded-position color scale: the posterior's 99th percentile
    inside ``events``.

    Outside an event the posterior sits on the animal and is more concentrated;
    it would set a scale on which an event is faint, so on this scale it
    saturates.

    Parameters
    ----------
    posterior : ndarray, shape (n_time, n_position)
    time : ndarray, shape (n_time,)
        The posterior's time axis, in seconds.
    events : iterable of (float, float)
        Start and end of each event, in seconds; both ends are inside it.
    """
    inside = np.zeros(time.size, dtype=bool)
    for start, end in events:
        inside |= (time >= start) & (time <= end)
    return float(np.percentile(posterior[inside], 99))


def axes_added(fig: Figure, draw: Callable[[], None]) -> list[Axes]:
    """Run ``draw`` and return the axes it added to ``fig``, in order."""
    before = set(fig.axes)
    draw()
    return [ax for ax in fig.axes if ax not in before]


def shift_vertically(axes: Sequence[Axes], dy: float) -> None:
    """Move ``axes`` up by ``dy``, a figure fraction."""
    for ax in axes:
        box = ax.get_position(original=True)
        ax.set_position([box.x0, box.y0 + dy, box.width, box.height])


def space_rows_evenly(
    fig: Figure, rows: Sequence[Sequence[Axes]], margin: float = 0.012
) -> list[Bbox]:
    """Move rows of axes so the gaps between what they draw are equal.

    The first row's drawing ends ``margin`` below the figure's top and the last
    row's ``margin`` above its bottom; the figure must already be drawn.

    Parameters
    ----------
    fig : Figure
    rows : sequence of sequences of Axes
        Top row first.
    margin : float, optional
        A figure fraction.

    Returns
    -------
    list of Bbox
        Each row's drawn extent after the move, in figure fractions.
    """
    extents = [drawn_extent(fig, row) for row in rows]
    gap = (1 - 2 * margin - sum(extent.height for extent in extents)) / (len(rows) - 1)
    row_top = 1 - margin
    for row, extent in zip(rows, extents, strict=True):
        shift_vertically(row, row_top - extent.y1)
        row_top -= extent.height + gap
    fig.draw_without_rendering()
    return [drawn_extent(fig, row) for row in rows]


# Panel e's Local example is taken from the pause that holds the first pattern:
# it starts and ends this long before the pattern does.
LOCAL_EXAMPLE_LEAD_S = (1.25, 0.85)
# Panel d's flags for the Local example and the first pattern are about 1 s
# apart, so each is moved this far away from the other.
EXAMPLE_FLAG_SPREAD_S = 0.4
# Panel d's threshold label starts this long after the first non-local event.
THRESHOLD_LABEL_LAG_S = 1.2


@dataclass(frozen=True)
class StateExample:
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


def choose_state_examples(sim: DecodedSimulation) -> list[StateExample]:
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
    if not is_still(
        sim.speed[in_window], DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC
    ).all():
        raise ValueError(
            f"the Local example window {local_window} s is not within a pause: "
            "the simulated behavior has changed"
        )
    return [
        StateExample(
            "Local",
            "spikes at the\nanimal's position",
            LOCAL_COLOR,
            None,
            local_window,
            flag_shift=-EXAMPLE_FLAG_SPREAD_S,
        ),
        StateExample(
            "Continuous",
            "spikes sweep\nalong the track",
            CONTINUOUS_COLOR,
            sweep,
            around(sweep),
            flag_shift=EXAMPLE_FLAG_SPREAD_S,
        ),
        StateExample(
            "Fragmented",
            "spikes at\nscattered positions",
            FRAGMENTED_COLOR,
            scatter,
            around(scatter),
        ),
        StateExample(
            "Continuous",
            "spikes stay at\nanother position",
            CONTINUOUS_COLOR,
            stationary,
            around(stationary),
        ),
        StateExample(
            "No-Spike", "no spikes\n", NO_SPIKE_COLOR, silence, around(silence)
        ),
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
    examples: list[StateExample],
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
    ax_raster.set_ylabel(
        "Neuron, by\nfield position", fontsize=LABEL_SIZE, labelpad=3, y=0.56
    )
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
    ax_posterior.set_ylabel(
        "Decoded\nposition (cm)", fontsize=LABEL_SIZE, labelpad=3, y=0.44
    )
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
    ax_speed.set_ylabel("Speed\n(cm/s)", fontsize=LABEL_SIZE, labelpad=3, y=0.45)
    ax_speed.set_xlabel("Time (s)", fontsize=LABEL_SIZE, labelpad=2)

    # The run is shown until the animal is back at the track's start after the
    # last example; the pauses after that hold no example.
    overview_end = _next_time_at_track_start(sim, examples[-1].window[1])
    axes = (ax_raster, ax_posterior, ax_states, ax_non_local, ax_speed)
    for ax in axes:
        ax.set_xlim(sim.time[0], overview_end)
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)


def plot_state_examples(
    fig: Figure,
    slot: SubplotSpec,
    sim: DecodedSimulation,
    examples: list[StateExample],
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
