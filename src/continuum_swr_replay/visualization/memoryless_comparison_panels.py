"""The drawings of the memoryless comparison figure (Supplementary Figure S1).

``scripts/figures/generate_supp_figure01.py`` lays out the figure and calls
these. Panel a is :func:`plot_examples` (seven simulated events, each detector's
decode and three rows of events, :func:`plot_event_rows`); panels b to d are
:func:`plot_sweep` (:func:`plot_detection`, :func:`plot_edge_error`,
:func:`plot_position_error`). The two detectors' names and colors, and the rows of
the event axes, are defined here. What the panels commit to (the examples, their
headings, the checks) is in
``analysis.detection.memoryless_sequence.comparison_claims``; the decoded
position and the raster are drawn by ``visualization.simulated_run_panels``,
which Figure 1 shares.
"""

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import SubplotSpec
from matplotlib.transforms import offset_copy

from continuum_swr_replay.analysis.detection.memoryless_sequence import (
    sweep_statistics,
    sweep_summaries,
)
from continuum_swr_replay.analysis.detection.memoryless_sequence.comparison_claims import (
    EXAMPLE_GROUPS,
    EXAMPLES,
    simulated_events,
    sliding_events,
)
from continuum_swr_replay.analysis.detection.memoryless_sequence.recording_statistics import (
    duration_ratios,
    reported_overlapping,
)
from continuum_swr_replay.analysis.detection.memoryless_sequence.sweep import (
    overlaps,
)
from continuum_swr_replay.visualization.palettes import REFERENCE_COLOR
from continuum_swr_replay.visualization.presentation_style import presentation_scale
from continuum_swr_replay.visualization.publication_style import (
    LABEL_SIZE,
    SMALL_SIZE,
)
from continuum_swr_replay.visualization.simulated_run_panels import (
    NON_LOCAL_COLOR,
    plot_posterior,
    plot_raster,
)

SLIDING = "Sliding window"
STATE_SPACE = "State space"
"""One name each. Neither says "our": a figure names a method, not a side."""

# The state-space model's events are Figure 1's non-local events, so they keep
# that color. The sliding window's is no state's color, nor the animal's.
SIMULATED_COLOR = "#222222"
SLIDING_COLOR = "#6a3d9a"
STATE_SPACE_COLOR = NON_LOCAL_COLOR
# Rows of the event axes, top to bottom.
EVENT_ROWS = (
    ("Simulated", SIMULATED_COLOR),
    (SLIDING, SLIDING_COLOR),
    (STATE_SPACE, STATE_SPACE_COLOR),
)

# Inches. The figure is made ``FULL_WIDTH_IN`` wide and its saved width fitted to


def plot_event_rows(
    ax: Axes,
    decoded: dict,
    *,
    scale: float,
    origin: float,
    labels: bool,
) -> None:
    """Three rows of bars: what was simulated and what each detector reports.

    ``scale`` and ``origin`` put the events, in seconds, on the axes' x
    coordinate: ``(time - origin) * scale``.
    """
    rows = (
        simulated_events(decoded),
        sliding_events(decoded),
        decoded["state_space_intervals"],
    )
    for row, (events, (_, color)) in enumerate(zip(rows, EVENT_ROWS, strict=True)):
        y = len(rows) - 1 - row
        ax.broken_barh(
            [
                ((start - origin) * scale, (end - start) * scale)
                for start, end in events
            ],
            (y - 0.3, 0.6),
            facecolors=color,
            # an outline, so that a brief event keeps a visible width
            edgecolors=color,
            linewidth=0.6,
        )
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_yticks([])
    if labels:
        ax.set_yticks(range(len(rows) - 1, -1, -1))
        ax.set_yticklabels([name for name, _ in EVENT_ROWS])
        ax.tick_params(axis="y", length=0, pad=2)
        for label, (_, color) in zip(ax.get_yticklabels(), EVENT_ROWS, strict=True):
            label.set_color(color)
    ax.spines["left"].set_visible(False)


def plot_examples(
    fig: Figure,
    slot: SubplotSpec,
    decoded: dict,
    sliding_vmax: float,
    state_space_vmax: float,
) -> None:
    """Panel a: raster, each detector's decoded position, and the events.

    Each column is one example on its own millisecond axis, zero at the start
    of the simulated event. The sliding-window detector's decode is its
    posterior in each window, drawn at the window's midpoint; the state-space
    model's is its posterior in each decode bin.
    """
    gs = slot.subgridspec(
        4,
        len(EXAMPLES),
        height_ratios=[1.0, 1.0, 1.0, 0.5],
        hspace=0.16,
        wspace=0.14,
    )
    time, midpoint_s = decoded["time"], decoded["midpoint_s"]
    # the headings' heights above the rasters grow with a talk's text (1 in
    # the paper)
    grow = presentation_scale() or 1.0
    animal_at_midpoint = np.interp(midpoint_s, time, decoded["position"])
    rasters: list[Axes] = []
    for k, example in enumerate(EXAMPLES):
        event_start, event_end = decoded["event_times"][example.event]
        # room for the sliding window's reports of the event
        runs = decoded["candidates"].runs
        bounds = [
            (event_start, event_end),
            *[
                (midpoint_s[runs[i, 0]], midpoint_s[runs[i, 1]])
                for i in reported_overlapping(decoded, example.event)
            ],
        ]
        pad = 0.6 * (event_end - event_start) + 0.03
        start = min(a for a, _ in bounds) - pad
        end = max(b for _, b in bounds) + pad

        def to_ms(time_s, origin: float = event_start):
            """Seconds of the run to the column's milliseconds."""
            return (time_s - origin) * 1e3

        ax_raster = fig.add_subplot(gs[0, k])
        ax_sliding = fig.add_subplot(gs[1, k], sharex=ax_raster)
        ax_state_space = fig.add_subplot(gs[2, k], sharex=ax_raster)
        ax_events = fig.add_subplot(gs[3, k], sharex=ax_raster)
        axes = (ax_raster, ax_sliding, ax_state_space, ax_events)

        plot_raster(
            ax_raster,
            [
                to_ms(spikes[(spikes >= start) & (spikes <= end)])
                for spikes in decoded["spike_times"]
            ],
            linewidth=0.6,
        )
        # The title and what was simulated, a fixed distance above the raster
        # whatever its height.
        for above_pt, text, color, bold in (
            (16, example.name, SIMULATED_COLOR, True),
            (7, example.simulated, "#444444", False),
        ):
            ax_raster.text(
                0.5,
                1.0,
                text,
                transform=offset_copy(
                    ax_raster.transAxes, fig=fig, y=above_pt * grow, units="points"
                ),
                fontsize=LABEL_SIZE if bold else SMALL_SIZE,
                fontweight="bold" if bold else "normal",
                color=color,
                ha="center",
                va="center",
            )
        rasters.append(ax_raster)

        windows = slice(*np.searchsorted(midpoint_s, [start, end]))
        plot_posterior(
            ax_sliding,
            decoded["posterior"][windows],
            decoded["place_bin_centers_cm"],
            to_ms(midpoint_s[windows]),
            animal_at_midpoint[windows],
            vmax=sliding_vmax,
            linewidth=0.8,
        )
        rows = slice(*np.searchsorted(time, [start, end]))
        plot_posterior(
            ax_state_space,
            decoded["state_space_posterior"][rows],
            decoded["state_space_position_bins"],
            to_ms(time[rows]),
            decoded["position"][rows],
            vmax=state_space_vmax,
            linewidth=0.8,
        )
        plot_event_rows(
            ax_events, decoded, scale=1e3, origin=event_start, labels=k == 0
        )
        # beside each report, how long it is against the simulated event
        reports = (sliding_events(decoded), decoded["state_space_intervals"])
        for ratio, events, y, color in zip(
            duration_ratios(decoded, example.event),
            reports,
            (1, 0),
            (SLIDING_COLOR, STATE_SPACE_COLOR),
            strict=True,
        ):
            if np.isfinite(ratio):
                last = max(
                    end
                    for start_, end in events
                    if overlaps((start_, end), (event_start, event_end))
                )
                ax_events.annotate(
                    f"{ratio:.1f}×",
                    (to_ms(last), y),
                    xytext=(2, 0),
                    textcoords="offset points",
                    fontsize=SMALL_SIZE,
                    color=color,
                    ha="left",
                    va="center",
                )
        ax_events.set_xlabel("Time (ms)", fontsize=LABEL_SIZE, labelpad=2)

        for ax in axes:
            ax.set_xlim(to_ms(start), to_ms(end))
        for ax in axes[:-1]:
            ax.tick_params(labelbottom=False)
            if k > 0:
                ax.tick_params(labelleft=False)
        if k == 0:
            ax_raster.set_ylabel("Neuron", fontsize=LABEL_SIZE, labelpad=3)
            ax_sliding.set_ylabel(
                f"{SLIDING.replace(' ', chr(10))} (cm)",
                fontsize=LABEL_SIZE,
                labelpad=3,
                color=SLIDING_COLOR,
            )
            ax_state_space.set_ylabel(
                f"{STATE_SPACE.replace(' ', chr(10))} (cm)",
                fontsize=LABEL_SIZE,
                labelpad=3,
                color=STATE_SPACE_COLOR,
            )

    # A heading over each run of columns, with a rule as wide as the columns it
    # covers.
    groups = [example.group for example in EXAMPLES]
    for group, heading in EXAMPLE_GROUPS.items():
        columns = [k for k, name in enumerate(groups) if name == group]
        first, last = rasters[columns[0]], rasters[columns[-1]]
        left, right = first.get_position().x0, last.get_position().x1
        # the columns' span on the first one's own x axis, where 1 is its width
        span = (right - left) / first.get_position().width
        first.plot(
            [0, span],
            [1.0, 1.0],
            color=SIMULATED_COLOR,
            linewidth=0.6,
            transform=offset_copy(
                first.transAxes, fig=fig, y=27 * grow, units="points"
            ),
            clip_on=False,
        )
        first.text(
            span / 2,
            1.0,
            heading,
            transform=offset_copy(
                first.transAxes, fig=fig, y=34 * grow, units="points"
            ),
            fontsize=LABEL_SIZE,
            color=SIMULATED_COLOR,
            ha="center",
            va="center",
        )


# ═══════════════════════════════════════════════════════════════════════════
# Panels b-d — the sweep
# ═══════════════════════════════════════════════════════════════════════════


def plot_detection(ax: Axes, grid: pd.DataFrame, title: str, color: str, show_y: bool):
    """Percent of the swept replays a detector reported, path by duration."""
    image = ax.imshow(
        100 * grid.to_numpy(),
        vmin=0,
        vmax=100,
        cmap="magma",
        aspect="auto",
        origin="lower",
        interpolation="nearest",
    )
    ax.set_xticks(range(grid.shape[1]))
    ax.set_xticklabels([f"{1000 * c:.0f}" for c in grid.columns])
    ax.set_yticks(range(grid.shape[0]))
    ax.set_yticklabels([f"{r:.0f}" for r in grid.index])
    ax.set_xlabel("Duration (ms)", fontsize=LABEL_SIZE, labelpad=2)
    if show_y:
        ax.set_ylabel("Path length (cm)", fontsize=LABEL_SIZE, labelpad=3)
    else:
        ax.tick_params(labelleft=False)
    ax.set_title(title, fontsize=SMALL_SIZE, color=color, pad=3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)
    for row in range(grid.shape[0]):
        for column in range(grid.shape[1]):
            percent = 100 * grid.iat[row, column]
            ax.text(
                column,
                row,
                f"{percent:.0f}",
                ha="center",
                va="center",
                fontsize=SMALL_SIZE,
                color="white" if percent < 55 else "black",
            )
    return image


def plot_edge_error(ax: Axes, summary: pd.DataFrame, edge: str) -> None:
    """How far off each detector's onset or offset is, for replays both report.

    The share of replays whose absolute error, against the replay's own first
    or last spike, is beyond each size: a curve's height at 50% is its median,
    and its right end is its tail.
    """
    shares = sweep_statistics.sweep_timing_exceedance(summary)
    # a log axis has no zero: the curves start at the smallest size above it
    shares = shares[shares.index > 0]
    ax.axvline(
        sweep_summaries.LARGE_TIMING_ERROR_MS,
        color=REFERENCE_COLOR,
        linewidth=0.6,
        linestyle=":",
    )
    for detector, color, label in (
        ("sliding", SLIDING_COLOR, SLIDING),
        ("state_space", STATE_SPACE_COLOR, STATE_SPACE),
    ):
        ax.step(
            shares.index.to_numpy(),
            100 * shares[f"{detector}_{edge}"].to_numpy(),
            where="post",
            color=color,
            linewidth=1.0,
            label=label,
        )
    ax.set_xscale("log")
    ax.set_xlim(shares.index[0], shares.index[-1])
    # 1000 ms is the axis's end; unlabeled, it leaves room for the next panel
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", ""])
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100])
    ax.tick_params(which="minor", length=1)
    # on two lines: the two parts' labels would meet on one
    ax.set_xlabel(
        f"{'Onset' if edge == 'start' else 'Offset'}\nerror (ms)",
        fontsize=LABEL_SIZE,
        labelpad=2,
    )


def plot_position_error(ax: Axes, summary: pd.DataFrame) -> None:
    """How far each detector's decoded position is from the replay's true
    position, against the replay's speed, for replays both detectors report.

    Each point is the median, over the replays of a speed bin, of a report's
    own median distance.
    """
    by_speed = sweep_statistics.sweep_position_by_speed(summary)
    labels = [
        f">{low:g}" if np.isinf(high) else f"{low:g}–{high:g}"
        for low, high in by_speed["upper_m_per_s"].items()
    ]
    x = np.arange(len(by_speed))
    for detector, color in (
        ("sliding", SLIDING_COLOR),
        ("state_space", STATE_SPACE_COLOR),
    ):
        ax.plot(
            x,
            by_speed[f"{detector}_position_error_cm"].to_numpy(),
            color=color,
            linewidth=1.0,
            marker="o",
            markersize=2.5,
        )
    ax.set_xticks(x, labels, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_ylim(0, None)
    ax.set_xlabel("Replay speed (m/s)", fontsize=LABEL_SIZE, labelpad=2)
    ax.set_ylabel("Position\nerror (cm)", fontsize=LABEL_SIZE, labelpad=3)


SWEEP_WIDTHS = (0.91, 0.91, 0.035, 0.5, 1.9)
"""The widths of the sweep row's parts: b's two grids, its color bar, the gap
before c and d, and c with d."""
PRESENTATION_SWEEP_WIDTHS = (1.15, 1.15, 0.035, 0.12, 2.3)
"""In a talk's render the grids and c's cells take room from the gap and from
d, so that their numeric tick labels stay a digit apart as the text grows."""


def sweep_widths() -> tuple[float, ...]:
    """:data:`SWEEP_WIDTHS`, or in a presentation render
    :data:`PRESENTATION_SWEEP_WIDTHS`."""
    return SWEEP_WIDTHS if presentation_scale() is None else PRESENTATION_SWEEP_WIDTHS


TIMING_WIDTHS = (2.0, 1.0)
"""The widths of c (onset and offset) and d in the sweep row's last part."""
PRESENTATION_TIMING_WIDTHS = (3.4, 1.0)


def timing_widths() -> tuple[float, ...]:
    """:data:`TIMING_WIDTHS`, or in a presentation render
    :data:`PRESENTATION_TIMING_WIDTHS`."""
    return TIMING_WIDTHS if presentation_scale() is None else PRESENTATION_TIMING_WIDTHS


def plot_sweep(fig: Figure, slot: SubplotSpec, summary: pd.DataFrame) -> None:
    """Panels b-d: detection by path and duration, how far off onset and offset
    are, and how far off the decoded position is."""
    gs = slot.subgridspec(1, 5, width_ratios=sweep_widths(), wspace=0.11)
    ax_sliding = fig.add_subplot(gs[0])
    ax_state_space = fig.add_subplot(gs[1])
    image = plot_detection(
        ax_sliding,
        sweep_statistics.detection_grid(summary, "sliding_matches"),
        SLIDING,
        SLIDING_COLOR,
        show_y=True,
    )
    plot_detection(
        ax_state_space,
        sweep_statistics.detection_grid(summary, "state_space_matches"),
        STATE_SPACE,
        STATE_SPACE_COLOR,
        show_y=False,
    )
    colorbar = fig.colorbar(image, cax=fig.add_subplot(gs[2]))
    colorbar.set_ticks([0, 50, 100])
    colorbar.ax.tick_params(pad=1)
    colorbar.set_label("Replays reported (%)", fontsize=SMALL_SIZE, labelpad=2)
    colorbar.outline.set_linewidth(0.5)

    # onset and offset are one panel in two parts: they share a y axis and a letter
    right = gs[4].subgridspec(1, 2, width_ratios=timing_widths(), wspace=0.62)
    timing = right[0].subgridspec(1, 2, wspace=0.25)
    ax_onset = fig.add_subplot(timing[0])
    ax_offset = fig.add_subplot(timing[1])
    plot_position_error(fig.add_subplot(right[1]), summary)
    plot_edge_error(ax_onset, summary, "start")
    plot_edge_error(ax_offset, summary, "end")
    ax_onset.set_ylabel(
        "Replays with a\nlarger error (%)", fontsize=LABEL_SIZE, labelpad=3
    )
    ax_offset.tick_params(labelleft=False)
    # The curves are named once, above the two parts and centered over them, in
    # the colors of the two detection grids. No space inside a part is wide
    # enough for a name without it lying on a curve or leaving the part.
    onset_box, offset_box = ax_onset.get_position(), ax_offset.get_position()
    ax_onset.legend(
        loc="lower center",
        bbox_to_anchor=((offset_box.x1 - onset_box.x0) / onset_box.width / 2, 1.0),
        ncol=2,
        frameon=False,
        fontsize=SMALL_SIZE,
        handlelength=1.0,
        handletextpad=0.4,
        columnspacing=0.8,
        borderaxespad=0.2,
    )
