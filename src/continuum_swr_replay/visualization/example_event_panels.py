"""An example event drawn as a column: ripple trace, spike raster, decode, states.

Figure 2 (panel b) and Figure 3's supplement draw example events the same way:
one column per event over a window around its center, with the ripple consensus
trace and the SWR threshold, the HPC tetrodes' spikes, the decoded position
(the posterior summed over the states that have one, ``bone_r``) with the
animal's position in magenta and the linearized track as the y key, and the
stacked state probabilities. :func:`draw_examples` draws a row of them from an
example session (:data:`SESSION_INPUTS`); the parts are used by Figure 2's
overview panel too (:func:`draw_overview`, panel a: the decode over a run and
the rest after it, with the 2D track).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import SubplotSpec
from non_local_detector.environment import Environment

from continuum_swr_replay.analysis.event_definition.immobility import is_still
from continuum_swr_replay.analysis.event_definition.nonlocal_event_rule import (
    nonlocal_state_probability,
)
from continuum_swr_replay.analysis.event_properties.class_or_continuum import (
    KAY_ZSCORE_THRESHOLD,
)
from continuum_swr_replay.intervals import contiguous_true_runs
from continuum_swr_replay.parameters import (
    DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC,
    DEFAULT_NON_LOCAL_THRESHOLD,
)
from continuum_swr_replay.visualization.palettes import COLORS, readable_text_color
from continuum_swr_replay.visualization.panel_layout import shift_text
from continuum_swr_replay.visualization.plots import (
    plot_linear_track_graph_strip,
    plot_ripple_consensus_trace_zscore,
    plot_spike_times,
    plot_track_graph_2d,
)
from continuum_swr_replay.visualization.publication_style import (
    LABEL_SIZE,
    LINE_WIDTH_LIMITS_PT,
    SMALL_SIZE,
)
from continuum_swr_replay.visualization.simulated_run_panels import ANIMAL_POS_COLOR

SESSION_INPUTS = ("data", "results", "detector", "env")
"""An example session's inputs: its data, and the decode's results, detector
and environment (``example_session.read_example_decode``)."""

EXAMPLE_HALF_WINDOW_S = 0.2
"""Half the window drawn around each example's center (s)."""

TRACK_EDGE_LINEWIDTH = LINE_WIDTH_LIMITS_PT[1]
"""The track strip's line width, inside the journal's limits."""

C_LOCAL = COLORS["Local"]
C_NOSPIKE = COLORS["No-Spike"]
C_NL = COLORS["Non-Local"]
C_SWR = COLORS["SWR"]


POSTERIOR_RECORD = (
    "acausal_posterior summed over Local, Non-Local Continuous and Non-Local Fragmented"
)
"""How a figure's record names :func:`summed_posterior`."""


def summed_posterior(window: xr.Dataset, env: Environment) -> np.ndarray:
    """Posterior over position summed over the states with one, (n_time, n_bins)."""
    post = window.acausal_posterior
    states = post.state.values
    total = sum(
        post.isel(state_bins=np.flatnonzero(states == s)).to_numpy()
        for s in ("Local", "Non-Local Continuous", "Non-Local Fragmented")
    )
    total[:, ~env.is_track_interior_] = np.nan
    return total


def posterior_window(
    results: xr.Dataset, env: Environment, start: float, end: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The decode's posterior from ``start`` to ``end`` (s, both included):
    its times, shape ``(n_time,)``, the place bins' centers (cm on the
    linearized track), shape ``(n_bins,)``, and the posterior summed over
    the states with a position (:func:`summed_posterior`), shape
    ``(n_time, n_bins)``."""
    window = results.sel(time=slice(start, end))
    return (
        window.time.to_numpy(),
        np.asarray(env.place_bin_centers_).ravel(),
        summed_posterior(window, env),
    )


def draw_posterior(
    ax: Axes,
    data: dict,
    results: xr.Dataset,
    env: Environment,
    sl: slice,
    t_offset: float,
    max_pos: float,
) -> None:
    """The decoded position (bone_r) with the animal's position (magenta dots)."""
    window = results.sel(time=sl)
    cmap = plt.get_cmap("bone_r").copy()
    cmap.set_bad("#e6e6e6")
    centers = env.place_bin_centers_
    t = window.time.values - t_offset
    ax.imshow(
        summed_posterior(window, env).T,
        aspect="auto",
        origin="lower",
        extent=[t[0], t[-1], centers[0], centers[-1]],
        cmap=cmap,
        vmin=0,
        vmax=0.1,
        interpolation="none",
        rasterized=True,
    )
    position = data["position_info"].loc[sl]
    ax.scatter(
        position.index - t_offset,
        position.linear_position,
        color=ANIMAL_POS_COLOR,
        s=0.4,
        lw=0,
        rasterized=True,
    )
    ax.set_ylim(0, max_pos)


def draw_state_stack(ax: Axes, results: xr.Dataset, sl: slice, t_offset: float) -> None:
    """Stacked state probabilities: Non-local (both states), Local, No-Spike."""
    sp = results.acausal_state_probabilities.sel(time=sl)
    ax.stackplot(
        sp.time.values - t_offset,
        nonlocal_state_probability(sp).to_numpy(),
        sp.sel(states="Local").to_numpy(),
        sp.sel(states="No-Spike").to_numpy(),
        colors=[C_NL, C_LOCAL, C_NOSPIKE],
        lw=0,
        rasterized=True,
    )
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 1])


def add_track_strip(ax: Axes, data: dict, max_pos: float) -> Axes:
    """The linearized track as the posterior's y key, flush to its left."""
    strip = ax.inset_axes([-0.075, 0.0, 0.07, 1.0])
    plot_linear_track_graph_strip(
        data["track_graph"],
        data["linear_edge_order"],
        data["linear_edge_spacing"],
        ax=strip,
        max_position=max_pos,
        edge_linewidth=TRACK_EDGE_LINEWIDTH,
    )
    strip.set_ylabel("")
    ax.tick_params(labelleft=False, left=False)
    return strip


def draw_examples(
    fig: Figure, spec: SubplotSpec, session: dict, windows: dict, max_pos: float
) -> list[tuple[Axes, Axes, Axes, Axes]]:
    """One column per example (ripple, raster, decode, states); returns each
    column's four axes, top to bottom. ``windows``: each example's title and
    its (start, end) in seconds."""
    data, results, detector, env = (session[name] for name in SESSION_INPUTS)
    n = len(windows)
    gs = spec.subgridspec(
        4, n, hspace=0.08, wspace=0.14, height_ratios=[0.5, 0.85, 1.1, 0.5]
    )
    columns = []
    for j, (title, (start, end)) in enumerate(windows.items()):
        ax_rip, ax_raster, ax_post, ax_states = column = tuple(
            fig.add_subplot(gs[r, j]) for r in range(4)
        )
        columns.append(column)
        center = (start + end) / 2
        sl = slice(center - EXAMPLE_HALF_WINDOW_S, center + EXAMPLE_HALF_WINDOW_S)
        plot_ripple_consensus_trace_zscore(data, sl, ax_rip)
        # the SWR threshold as panel a draws it, under the trace
        ax_rip.axhline(KAY_ZSCORE_THRESHOLD, color=C_SWR, lw=0.5, ls="--", zorder=-1)
        plot_spike_times(data, sl, detector, env, results, ax_raster)
        draw_posterior(ax_post, data, results, env, sl, center, max_pos)
        draw_state_stack(ax_states, results, sl, center)
        for ax in (ax_rip, ax_raster):
            ax.set_xlim(sl.start, sl.stop)
            ax.tick_params(labelbottom=False)
        for ax in (ax_post, ax_states):
            ax.set_xlim(-EXAMPLE_HALF_WINDOW_S, EXAMPLE_HALF_WINDOW_S)
        ax_rip.set_title(title, fontsize=LABEL_SIZE, pad=3)
        ax_rip.set_ylim(-2, 8)
        ax_rip.set_yticks([0, 5])
        ax_post.tick_params(labelbottom=False, labelleft=False)
        ax_post.set_yticks([0, max_pos])
        ax_states.set_xticks([-0.1, 0, 0.1], ["-0.1", "0", "0.1"])
        ax_states.set_xlabel("Time from event center (s)" if j == n // 2 else "")
        if j == 0:
            for ax, label in zip(
                column,
                ("Ripple\n(z)", "Tetrode", "Decoded\npos. (cm)", "State\nprob."),
                strict=True,
            ):
                ax.set_ylabel(label)
        else:
            for ax in (ax_rip, ax_raster, ax_states):
                ax.set_ylabel("")
                ax.tick_params(labelleft=False)
    add_track_strip(columns[0][2], data, max_pos)
    for ax in columns[0]:
        ax.yaxis.set_label_coords(-0.42, 0.5)
    return columns


OVERVIEW_START_S = 1617036555.9
OVERVIEW_DURATION_S = 12.6
"""Panel a: a run and the rest after it in the example session (start and
duration, s)."""


TRACK_LINEWIDTH = LINE_WIDTH_LIMITS_PT[0]
"""The track plotters' line widths, inside the journal's limits."""


C_LOCAL = COLORS["Local"]


C_NOSPIKE = COLORS["No-Spike"]


C_NL = COLORS["Non-Local"]


C_SWR = COLORS["SWR"]


C_QUIET = COLORS["All Events"]


STRIP_LABEL_SHIFT_PT = 2.5
"""Panel a: how far left (pt) the ripple, state and speed strips' labels move
from their place, to clear the speed axis's tick label "50"."""


THRESHOLD_LABEL_SHIFT_PT = 1.5
"""Panel a: how far right (pt) the "SWR threshold" label moves, off the
ripple trace's peak under its first letter."""


def spans(mask: np.ndarray, t: np.ndarray) -> list[tuple[float, float]]:
    """(first, last) time of each run of True in ``mask``."""
    return [(t[a], t[b - 1]) for a, b in contiguous_true_runs(mask)]


def label_reward_well(ax: Axes, track_graph) -> None:
    """Name the wells once: label the top-left well (a degree-1 node) as a
    reward well; the other well dots, here and on the decode's axis, match it."""
    wells = [
        track_graph.nodes[n]["pos"]
        for n in track_graph.nodes
        if track_graph.degree(n) == 1
    ]
    x, y = min(wells, key=lambda pos: (-round(pos[1]), pos[0]))
    ax.annotate(
        "Reward well", (x, y), xytext=(-5, 0), textcoords="offset points",
        ha="right", va="center", fontsize=SMALL_SIZE,
    )  # fmt: skip


def draw_overview(
    fig: Figure,
    spec: SubplotSpec,
    session: dict,
    session_events: pd.DataFrame,
    max_pos: float,
) -> tuple[Axes, list[Axes]]:
    """Panel a: the 2D track, then the decode over a run and the rest after it:
    the decoded position with the animal's, lanes of the immobile (analyzed)
    time, the Local, non-local and No-Spike stretches and the SWRs (the counted
    non-local events shaded), the ripple trace with the SWR threshold, the
    state probabilities and the speed (returned: the track's axes and the
    example's five axes, top to bottom)."""
    data, results, env = session["data"], session["results"], session["env"]
    start, dur = OVERVIEW_START_S, OVERVIEW_DURATION_S
    sl = slice(start, start + dur)
    gs = spec.subgridspec(1, 2, width_ratios=[1.6, 5.0], wspace=0.3)
    ax_track = fig.add_subplot(gs[0])
    plot_track_graph_2d(
        data["track_graph"],
        data["position_info"],
        ax=ax_track,
        edge_order=data["linear_edge_order"],
        occupancy_linewidth=TRACK_LINEWIDTH,
    )
    label_reward_well(ax_track, data["track_graph"])
    rows = gs[1].subgridspec(
        5, 1, height_ratios=[1.2, 1.45, 0.42, 0.42, 0.42], hspace=0.14
    )
    ax_pos, ax_lane, ax_rip, ax_st, ax_sp = (fig.add_subplot(rows[i]) for i in range(5))
    draw_posterior(ax_pos, data, results, env, sl, start, max_pos)
    strip = add_track_strip(ax_pos, data, max_pos)
    # the range's ends anchored inward, so neither reaches past the axis onto
    # the lanes' first name below or the panel above
    bottom, top = strip.get_yticklabels()
    bottom.set_va("bottom")
    top.set_va("top")
    ax_pos.text(
        0.48, 0.45, "animal's position", transform=ax_pos.transAxes,
        color=ANIMAL_POS_COLOR, fontsize=SMALL_SIZE, ha="left", va="top",
    )  # fmt: skip

    position = data["position_info"].loc[sl]
    t_pos = position.index.to_numpy() - start
    probabilities = results.acausal_state_probabilities.sel(time=sl)
    t_dec = probabilities.time.values - start
    lanes = {"Immobile": 4, "Local": 3, "Non-local": 2, "No-Spike": 1, "SWR": 0}
    fills = {
        "Immobile": C_QUIET,
        "Local": C_LOCAL,
        "Non-local": C_NL,
        "No-Spike": C_NOSPIKE,
        "SWR": C_SWR,
    }

    def lane(name: str, s0: float, e0: float) -> None:
        ax_lane.barh(
            lanes[name],
            max(e0 - s0, 0.03),
            left=s0,
            height=0.72,
            color=fills[name],
            lw=0,
        )

    speed = position["head_speed"].to_numpy()
    for s0, e0 in spans(
        is_still(speed, DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC), t_pos
    ):
        lane("Immobile", s0, e0)
    for state in ("Local", "No-Spike"):
        state_probability = probabilities.sel(states=state).to_numpy()
        for s0, e0 in spans(state_probability > DEFAULT_NON_LOCAL_THRESHOLD, t_dec):
            lane(state, s0, e0)
    in_window = session_events[
        (session_events["event_end_s"] > start)
        & (session_events["event_start_s"] < start + dur)
    ]
    for row in in_window.itertuples():
        s0, e0 = row.event_start_s - start, row.event_end_s - start
        lane("Non-local", s0, e0)
        ax_pos.axvspan(s0, e0, color=C_NL, alpha=0.25, lw=0)
    ripples = data["ripple_times"]
    for s0, e0 in zip(ripples["start_time"], ripples["end_time"], strict=True):
        if e0 > start and s0 < start + dur:
            lane("SWR", s0 - start, e0 - start)
    ax_lane.set_ylim(-0.5, 4.5)
    ax_lane.set_yticks(list(lanes.values()), list(lanes))
    for label, name in zip(ax_lane.get_yticklabels(), lanes, strict=True):
        label.set_color("k" if name == "Immobile" else readable_text_color(fills[name]))
    ax_lane.tick_params(axis="both", length=0)
    ax_lane.spines[["left", "bottom"]].set_visible(False)

    ripple = data["zscored_ripple_consensus_trace"].loc[sl]
    ripple = ripple.iloc[:, 0] if ripple.ndim > 1 else ripple
    ax_rip.plot(ripple.index - start, ripple.to_numpy(), color="k", lw=0.5)
    ax_rip.axhline(KAY_ZSCORE_THRESHOLD, color=C_SWR, lw=0.5, ls="--")
    threshold = ax_rip.text(
        1.0, KAY_ZSCORE_THRESHOLD, "SWR threshold", transform=ax_rip.get_yaxis_transform(),
        ha="right", va="bottom", fontsize=SMALL_SIZE, color=C_SWR,
    )  # fmt: skip
    # off the trace's peak at the left of its first letter
    shift_text(threshold, THRESHOLD_LABEL_SHIFT_PT)
    ax_rip.set_ylim(-2, 8)
    draw_state_stack(ax_st, results, sl, start)
    # the thin strips name one tick each: two labels on a strip touch the
    # neighboring strips' labels
    ax_rip.set_yticks([0, 5], ["", "5"])
    ax_st.set_yticks([0, 1], ["", "1"])
    ax_sp.fill_between(t_pos, speed, color=C_QUIET, lw=0)
    ax_sp.axhline(DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC, color="k", ls=":", lw=0.5)
    ax_sp.text(
        dur, DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC + 2,
        f"{DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC:g} cm/s",
        ha="right", va="bottom", fontsize=SMALL_SIZE,
    )  # fmt: skip
    ax_sp.set_xlabel("Time (s)")
    for ax, label, x in (
        (ax_pos, "Decoded\nposition (cm)", -0.15),
        (ax_rip, "Ripple (z)", -0.05),
        (ax_st, "State prob.", -0.05),
        (ax_sp, "Speed (cm/s)", -0.05),
    ):
        ax.set_ylabel(label, rotation=0, ha="right", va="center")
        ax.yaxis.set_label_coords(x, 0.5)
    # the strips' labels, right-aligned, clear the speed axis's widest tick label
    for ax in (ax_rip, ax_st, ax_sp):
        shift_text(ax.yaxis.label, -STRIP_LABEL_SHIFT_PT)
    for ax in (ax_pos, ax_lane, ax_rip, ax_st, ax_sp):
        ax.set_xlim(0, dur)
    for ax in (ax_pos, ax_lane, ax_rip, ax_st):
        ax.tick_params(labelbottom=False)
    return ax_track, [ax_pos, ax_lane, ax_rip, ax_st, ax_sp]
