"""Static matplotlib panels for decodes and the track.

Each function draws into an existing Axes and returns nothing. Time is in
seconds, position in cm.

Functions
---------
plot_ripple_consensus_trace_zscore
    Plot z-scored ripple consensus trace with detected events
plot_spike_times
    Plot spike raster sorted by place field peak
plot_linear_track_graph_strip
    Draw the linearized track as a colored strip beside a posterior
plot_track_graph_2d
    Draw the 2D track graph with the animal's positions
plot_graph_as_1D
    Plot track graph as 1D linearized representation
intervals_to_timebins
    Mark the time bins inside a set of intervals
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

if TYPE_CHECKING:
    import networkx as nx
    from matplotlib.axes import Axes
    from numpy.typing import NDArray

from continuum_swr_replay.analysis.event_definition.nonlocal_event_rule import (
    nonlocal_state_probability,
)
from continuum_swr_replay.parameters import DEFAULT_NON_LOCAL_THRESHOLD
from continuum_swr_replay.visualization.palettes import COLORS


def intervals_to_timebins(
    intervals: pd.DataFrame,
    time_idx: NDArray[np.floating],
    *,
    start_col: str = "start_time",
    end_col: str = "end_time",
    value_col: str | None = None,
    fill_value: Any = np.nan,
) -> NDArray:
    """Project per-interval values onto a per-timebin axis.

    For every timepoint in ``time_idx``, find the interval (row of
    ``intervals``) that contains it and return the corresponding
    value. Timebins outside every interval return ``fill_value`` (or
    ``False`` when ``value_col`` is ``None``). Intervals are treated
    as closed: ``start <= t <= end``.

    Parameters
    ----------
    intervals : pd.DataFrame
        Interval table with ``start_col`` / ``end_col`` columns. When
        ``value_col`` is given it must be present too. Non-overlapping
        intervals are expected (events / stops / trials are all
        non-overlapping by construction); behavior with overlapping
        intervals is "closest-start wins".
    time_idx : np.ndarray, shape (n_time,)
        Time values to label. Does not need to be sorted.
    start_col, end_col : str
        Column names for interval bounds.
    value_col : str, optional
        Column to carry onto the timebin axis. ``None`` returns a
        boolean membership mask (the legacy ``_intervals_to_mask``
        behavior).
    fill_value : any
        Value for timebins outside every interval (only used when
        ``value_col`` is given).

    Returns
    -------
    np.ndarray, shape (n_time,)
        Boolean mask if ``value_col is None``; else a value array
        whose dtype matches ``intervals[value_col]`` (promoted as
        needed to hold ``fill_value``).

    Notes
    -----
    Uses ``searchsorted`` on a sorted copy of the intervals — O(N log
    N) up-front plus O(T log N) per query — rather than the naive
    broadcast ``any(axis=0)`` pattern that materializes an
    ``(N, T)`` boolean matrix. On a full session (T ≈ 1.8M, N ≈ 1000)
    the broadcast form would be ~2 GB; this stays linear.
    """
    if intervals.empty:
        if value_col is None:
            return np.zeros(len(time_idx), dtype=bool)
        return np.full(len(time_idx), fill_value)

    order = np.argsort(intervals[start_col].to_numpy())
    starts = intervals[start_col].to_numpy()[order]
    ends = intervals[end_col].to_numpy()[order]
    time_arr = np.asarray(time_idx)

    idx = np.searchsorted(starts, time_arr, side="right") - 1
    clipped = np.clip(idx, 0, starts.size - 1)
    in_interval = (idx >= 0) & (time_arr <= ends[clipped])

    if value_col is None:
        return in_interval

    values = intervals[value_col].to_numpy()[order]
    # ``np.where`` promotes the output dtype to accommodate
    # ``fill_value`` (e.g., int values + NaN fill → float64).
    return np.where(in_interval, values[clipped], fill_value)


def _intervals_to_mask(
    intervals: pd.DataFrame,
    time_idx: NDArray[np.floating],
) -> NDArray[np.bool_]:
    """Boolean shortcut for :func:`intervals_to_timebins`.

    Backward-compatible wrapper around the generalized helper. Kept
    so existing call sites (e.g., ``plot_spike_times``) don't change.
    """
    return intervals_to_timebins(intervals, time_idx, value_col=None).astype(bool)


def plot_ripple_consensus_trace_zscore(
    data: dict[str, Any], time_slice: slice, ax: Axes, plot_thresholds: bool = False
) -> None:
    """Plot ripple consensus trace z-score.

    Parameters
    ----------
    data : dict
        Data dictionary containing ripple data
    time_slice : slice
        Time slice to plot
    ax : matplotlib.axes.Axes
        Axes to plot on
    plot_thresholds : bool, optional
        Whether to plot threshold lines, by default False

    """
    ripple_consensus_trace = data["zscored_ripple_consensus_trace"].loc[time_slice]

    max_consensus = max(int(np.ceil(ripple_consensus_trace.max())), 5)
    min_consensus = min(int(np.ceil(ripple_consensus_trace.min())), -1)

    # Compute ripple active periods from ripple_times
    time_idx = ripple_consensus_trace.index.to_numpy()
    ripple_times = data.get("ripple_times", pd.DataFrame())
    ripple_is_active = _intervals_to_mask(ripple_times, time_idx)

    ax.fill_between(
        ripple_consensus_trace.index,
        np.ones_like(ripple_consensus_trace.index) * max_consensus,
        where=ripple_is_active,
        color=COLORS["SWR"],
        zorder=-2,
        alpha=0.6,
        step="pre",
        rasterized=True,
    )
    ax.fill_between(
        ripple_consensus_trace.index,
        ripple_consensus_trace.values.squeeze(),
        color="black",
        rasterized=True,
    )
    ax.set_ylim((min_consensus, max_consensus))
    ax.set_yticks((min_consensus, max_consensus))
    ax.set_ylabel("SWR\n[Std]")

    if plot_thresholds:
        ax.axhline(2, color="gray", linestyle="--", linewidth=1, zorder=10)


def plot_spike_times(
    data: dict[str, Any],
    time_slice: slice,
    detector: Any,
    env: Any,
    results: xr.Dataset,
    ax: Axes,
    data_type: str = "clusterless",
    brain_area: str = "HPC",
) -> None:
    """Plot spike raster with non-local events highlighted.

    Parameters
    ----------
    data : dict
        Data dictionary from load_data(). Uses ``spike_times`` key which is
        a dict[str, list[np.ndarray]] keyed by brain area.
    time_slice : slice
        Time slice to plot
    detector : Detector
        Fitted detector object
    env : Environment
        Environment object with place field information
    results : xr.Dataset
        Decoding results
    ax : matplotlib.axes.Axes
        Axes to plot on
    data_type : str, optional
        Type of spike data ("clusterless" or "sorted"), by default "clusterless"
    brain_area : str, optional
        Brain area to plot spikes from, by default "HPC"

    """
    spike_times_dict = data.get("spike_times", {})
    if isinstance(spike_times_dict, dict):
        spike_times = spike_times_dict.get(brain_area, [])
    else:
        spike_times = spike_times_dict
    n_neurons = len(spike_times)
    acausal_state_probabilities = results.sel(
        time=time_slice
    ).acausal_state_probabilities
    non_local_probabilities = nonlocal_state_probability(acausal_state_probabilities)
    is_non_local = (
        non_local_probabilities > DEFAULT_NON_LOCAL_THRESHOLD
    ).values.squeeze()
    try:
        place_fields = detector.encoding_model_[("", 0)]["place_fields"]
        neuron_sort_ind = np.argsort(
            env.place_bin_centers_[np.nanargmax(place_fields, axis=1)].squeeze()
        )
        cell_label = "Neuron"
    except KeyError:
        neuron_sort_ind = np.arange(len(spike_times))
        cell_label = "Elec."
    new_spike_times = [
        spike_times[neuron_id][
            np.logical_and(
                spike_times[neuron_id] >= time_slice.start,
                spike_times[neuron_id] <= time_slice.stop,
            )
        ]
        for neuron_id in neuron_sort_ind
    ]
    ax.eventplot(
        new_spike_times,
        color="black",
        rasterized=True,
        linelengths=0.9,
        linewidths=1,
    )
    # eventplot draws row k at y = k (0 to n - 1): ticks on the first and last
    # rows, labeled by their number from 1
    ax.set_yticks((0, n_neurons - 1), (1, n_neurons))
    ax.fill_between(
        non_local_probabilities.time,
        (np.ones_like(non_local_probabilities.values) * n_neurons) + 0.75,
        where=np.asarray(is_non_local).squeeze().tolist(),
        color=COLORS["Non-Local"],
        zorder=-1,
        alpha=0.6,
        step="pre",
    )
    ax.set_ylabel(cell_label)


def plot_linear_track_graph_strip(
    track_graph: nx.Graph,
    edge_order: list,
    edge_spacing: Any,
    ax: Axes,
    max_position: float | None = None,
    node_size: int = 14,
    edge_linewidth: float = 2,
) -> None:
    """Draw the linearized track graph as a vertical key beside a posterior.

    Wraps :func:`track_linearization.plot_graph_as_1D` with ``axis="y"``,
    using the same ``edge_order`` / ``edge_spacing`` that produced the
    decoder's linear position axis so the arm segments line up exactly with
    the conditional-posterior y-axis (linear position in cm). Acts as a
    spatial key: each line segment is one track arm, gaps are the junction
    spacing, and node markers sit at well/junction boundaries.

    Parameters
    ----------
    track_graph : nx.Graph
        Track graph (``data["track_graph"]``).
    edge_order : list of 2-tuples
        Linearization edge order (``data["linear_edge_order"]``).
    edge_spacing : float or sequence of float
        Linearization edge spacing (``data["linear_edge_spacing"]``).
    ax : matplotlib.axes.Axes
        Axes to draw the vertical strip on.
    max_position : float, optional
        If given, the y-limit (cm) — match the adjacent posterior axis.
    node_size : int, default 14
        Marker size for reward-well node boundaries.
    edge_linewidth : float, default 2
        Width of each arm's line, points.

    """
    # ``plot_graph_as_1D`` (this module) already lays the linearized track
    # along y at ``other_axis_start`` with per-arm tab10 colors, using the
    # same cumulative coordinate as the decoder — so it aligns with the
    # posterior's linear-position axis.
    reward_well_nodes = [n for n in track_graph.nodes if track_graph.degree(n) == 1]
    plot_graph_as_1D(
        track_graph,
        ax=ax,
        edge_order=edge_order,
        edge_spacing=edge_spacing,
        reward_well_nodes=reward_well_nodes,
        other_axis_start=0.0,
        reward_well_size=node_size,
        edge_linewidth=edge_linewidth,
    )
    # Put the colored track line (drawn at x=0) at the right edge of the
    # axes so it sits flush against the posterior it keys.
    ax.set_xlim(-1.6, 0.0)
    if max_position is not None:
        ax.set_ylim(0.0, max_position)
        ax.set_yticks((0.0, max_position))
    ax.set_xticks([])
    for spine in ("top", "right", "bottom"):
        ax.spines[spine].set_visible(False)
    ax.set_ylabel("Position [cm]")


def _track_edge_colors() -> NDArray[np.floating]:
    """tab10 per-edge colors, matching :func:`plot_graph_as_1D`'s default.

    Both the 1D strip and the 2D key index this by position in
    ``edge_order`` so an arm has the same color in both views.
    """
    return np.array(matplotlib.colormaps["tab10"].colors)


def plot_track_graph_2d(
    track_graph: nx.Graph,
    position_info: pd.DataFrame,
    ax: Axes,
    *,
    edge_order: list | None = None,
    occupancy_color: str = "lightgray",
    mark_wells: bool = True,
    reward_well_size: int = 22,
    occupancy_linewidth: float = 0.3,
) -> None:
    """Draw the 2D track graph over the animal's 2D occupancy.

    Spatial key that connects the linearized posterior (panels in
    Figure 2a) back to the physical track. Plots the faint 2D head-position
    trajectory and the track-graph edges, coloring each arm with the same
    per-edge tab10 color that :func:`plot_linear_track_graph_strip` uses, so
    the 2D and 1D views share an arm color map. Degree-1 well nodes are
    optionally marked in their arm's color.

    Parameters
    ----------
    track_graph : nx.Graph
        Track graph with ``pos`` node attributes (``data["track_graph"]``).
    position_info : pd.DataFrame
        Position table with ``head_position_x`` / ``head_position_y``
        columns (``data["position_info"]``).
    ax : matplotlib.axes.Axes
        Axes to draw on.
    edge_order : list of 2-tuples, optional
        Linearization edge order (``data["linear_edge_order"]``). Edge
        colors are assigned by position in this list to match the 1D
        strip. Defaults to ``list(track_graph.edges)``.
    occupancy_color : str, default "lightgray"
        Color of the faint 2D occupancy trajectory.
    mark_wells : bool, default True
        If True, mark degree-1 (well) nodes with filled circles in their
        arm's color.
    reward_well_size : int, default 22
        Marker size for well nodes.
    occupancy_linewidth : float, default 0.3
        Width of the occupancy trace, points.

    """
    ax.plot(
        position_info["head_position_x"].to_numpy(),
        position_info["head_position_y"].to_numpy(),
        color=occupancy_color,
        linewidth=occupancy_linewidth,
        alpha=0.6,
        rasterized=True,
        zorder=1,
    )
    if edge_order is None:
        edge_order = list(track_graph.edges)
    edge_colors = _track_edge_colors()
    reward_well_nodes = [n for n in track_graph.nodes if track_graph.degree(n) == 1]
    node_pos = {n: track_graph.nodes[n]["pos"] for n in track_graph.nodes}
    for edge_ind, (n1, n2) in enumerate(edge_order):
        xy = np.stack((node_pos[n1], node_pos[n2]))
        ax.plot(
            xy[:, 0], xy[:, 1], color=edge_colors[edge_ind], linewidth=1.5, zorder=2
        )
        if mark_wells:
            for node in (n1, n2):
                if node in reward_well_nodes:
                    pos = node_pos[node]
                    ax.scatter(
                        pos[0],
                        pos[1],
                        s=reward_well_size,
                        color=edge_colors[edge_ind],
                        edgecolor="white",
                        linewidth=0.5,
                        zorder=3,
                    )
    ax.set_aspect("equal")
    ax.axis("off")


def plot_graph_as_1D(
    track_graph: nx.Graph,
    ax: Axes | None = None,
    edge_order: NDArray[np.int_] | None = None,
    edge_spacing: float | list[float] = 0.0,
    reward_well_nodes: list[int] | None = None,
    other_axis_start: float = 0,
    edge_colors: NDArray[np.floating] | None = None,
    reward_well_size: int = 10,
    edge_linewidth: int = 2,
) -> None:
    """Plot track graph as 1D linearized representation.

    Parameters
    ----------
    track_graph : networkx.Graph
        Track graph with distance attributes on edges
    ax : matplotlib.axes.Axes, optional
        Axes to plot on, by default None (use current axes)
    edge_order : array-like, optional
        Order of edges to plot, by default None
    edge_spacing : float or list, optional
        Spacing between edges, by default 0.0
    reward_well_nodes : list, optional
        Nodes representing reward wells, by default None
    other_axis_start : float, optional
        Starting position on other axis, by default 0
    edge_colors : array-like, optional
        Colors for each edge, by default None
    reward_well_size : int, optional
        Size of reward well markers, by default 10
    edge_linewidth : int, optional
        Line width for edges, by default 2

    """
    if ax is None:
        ax = plt.gca()
    # If no edge_order is given, then arange edges in the order passed to
    # construct the track graph
    if edge_order is None:
        edge_order = np.asarray(track_graph.edges)
    if reward_well_nodes is None:
        reward_well_nodes = []
    if edge_colors is None:
        # Get tab10 colormap colors - use getattr since .colors not in type stubs
        cmap = matplotlib.colormaps.get_cmap("tab10")
        colors = getattr(cmap, "colors", None)
        if colors is not None:
            edge_colors = np.array(colors)
        else:
            # Fallback: sample colormap at normalized indices
            edge_colors = np.array([cmap(i / 10) for i in range(10)])

    n_edges = len(edge_order)
    edge_spacing_list: list[float]
    if isinstance(edge_spacing, (int, float)):
        edge_spacing_list = [float(edge_spacing)] * (n_edges - 1)
    else:
        edge_spacing_list = edge_spacing

    start_node_linear_position = 0.0

    for edge_ind, edge in enumerate(edge_order):
        end_node_linear_position = (
            start_node_linear_position + track_graph.edges[edge]["distance"]
        )
        ax.plot(
            (other_axis_start, other_axis_start),
            (start_node_linear_position, end_node_linear_position),
            color=edge_colors[edge_ind],
            clip_on=False,
            zorder=7,
            linewidth=edge_linewidth,
        )
        if edge[0] in reward_well_nodes:
            ax.scatter(
                other_axis_start,
                start_node_linear_position,
                color=edge_colors[edge_ind],
                s=reward_well_size,
                zorder=10,
                clip_on=False,
            )
        if edge[1] in reward_well_nodes:
            ax.scatter(
                other_axis_start,
                end_node_linear_position,
                color=edge_colors[edge_ind],
                s=reward_well_size,
                zorder=10,
                clip_on=False,
            )

        try:
            start_node_linear_position += (
                track_graph.edges[edge]["distance"] + edge_spacing_list[edge_ind]
            )
        except IndexError:
            pass
