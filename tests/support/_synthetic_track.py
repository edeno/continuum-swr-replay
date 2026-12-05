"""A synthetic place-bin layout and the bandit track graph, for the tables' tests.

Moved here from ``analysis/replay_models/content/simulation.py`` when the older
content simulation was retired (2026-12-05,
``docs/history/2026-12-retired-model-families.md``); the tables' tests use them.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class SyntheticEnv:
    """Minimal stub of a non_local_detector ``Environment`` for simulation.

    Exposes ``place_bin_centers_nodes_df_`` with the two columns that
    ``map_estimate_to_arm`` actually reads: ``linear_position`` and
    ``edge_id``. Lays the 9 arms out sequentially in linear position with
    optional junction bins (edge_id=-1) interleaved between adjacent arms,
    mirroring the linearization artifacts in real ``Environment`` objects.

    Attributes
    ----------
    place_bin_centers_nodes_df_ : pd.DataFrame
        Bin table with linear_position (cm) and edge_id (0-8 for real bins,
        -1 for junction-interpolation bins).
    arm_extents : dict[int, tuple[float, float]]
        Per-arm (start, end) in linear cm. Useful for sampling MAPs inside
        a chosen arm.
    arm_length : float
        Common arm length in cm.
    """

    place_bin_centers_nodes_df_: pd.DataFrame
    arm_extents: dict[int, tuple[float, float]]
    arm_length: float


def make_synthetic_env(
    n_arms: int = 9,
    arm_length: float = 50.0,
    bins_per_arm: int = 25,
    junction_bins: int = 4,
    junction_gap: float = 4.0,
) -> SyntheticEnv:
    """Build a synthetic env with sequential arms and inter-arm junction bins.

    The layout concatenates arms 0..n_arms-1 along a single linear axis,
    each ``arm_length`` cm long with ``bins_per_arm`` evenly-spaced real
    bins. Between consecutive arms a gap of ``junction_gap`` cm holds
    ``junction_bins`` placeholder bins with edge_id=-1, matching how
    ``non_local_detector`` interpolates across edge boundaries.

    Parameters
    ----------
    n_arms : int
        Number of arms (default 9, matching the bandit task).
    arm_length : float
        Length of each arm in cm.
    bins_per_arm : int
        Number of real place bins per arm.
    junction_bins : int
        Number of junction (edge_id=-1) bins between consecutive arms.
    junction_gap : float
        Linear-cm extent of each inter-arm junction region.
    """
    rows = []
    arm_extents: dict[int, tuple[float, float]] = {}
    cursor = 0.0
    bin_step = arm_length / bins_per_arm

    for arm in range(n_arms):
        start = cursor
        for j in range(bins_per_arm):
            rows.append(
                {
                    "linear_position": start + (j + 0.5) * bin_step,
                    "edge_id": arm,
                }
            )
        end = cursor + arm_length
        arm_extents[arm] = (start, end)
        cursor = end

        if arm < n_arms - 1 and junction_bins > 0:
            jstep = junction_gap / junction_bins
            for k in range(junction_bins):
                rows.append(
                    {
                        "linear_position": cursor + (k + 0.5) * jstep,
                        "edge_id": -1,
                    }
                )
            cursor += junction_gap

    return SyntheticEnv(
        place_bin_centers_nodes_df_=pd.DataFrame(rows),
        arm_extents=arm_extents,
        arm_length=arm_length,
    )


def make_bandit_track_graph():
    """Return a NetworkX graph matching the real bandit task topology.

    6 wells (nodes 0-5, all degree-1), 3 patch junctions (6-8), 1 center
    junction (9). Each well connects to its patch junction via a leaf arm
    (edge_id = well_id), and each patch junction connects to the center
    via a trunk arm (edge_id 6, 7, 8).
    """
    import networkx as nx

    g = nx.Graph()
    well_positions = {
        0: (0, 0),
        1: (10, 0),
        2: (0, 10),
        3: (10, 10),
        4: (0, 20),
        5: (10, 20),
    }
    for node, pos in well_positions.items():
        g.add_node(node, pos=pos)
    for node, pos in [(6, (5, 2)), (7, (5, 12)), (8, (5, 22)), (9, (5, 12))]:
        g.add_node(node, pos=pos)
    leaf_edges = [(0, 6, 0), (1, 6, 1), (2, 7, 2), (3, 7, 3), (4, 8, 4), (5, 8, 5)]
    trunk_edges = [(6, 9, 6), (7, 9, 7), (8, 9, 8)]
    for u, v, eid in leaf_edges + trunk_edges:
        g.add_edge(u, v, edge_id=eid, distance=10.0)
    return g
