"""Small event tables the tests of Figure 3 and of its panels share."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tests.support._event_property_tables import distance_events


def figure03_events(n: int = 400) -> pd.DataFrame:
    """Events of both kinds, of two animals with two epochs each, whose
    durations pass the duration axis and whose speeds pass the speed axis, as
    the real ones do."""
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "animal": np.where(np.arange(n) < n // 2, "a", "b"),
            "session_date": "d1",
            "epoch": np.where(np.arange(n) % 4 < 2, "e1", "e2"),
            "is_swr": np.arange(n) % 2 == 0,
            "event_duration_s": np.r_[rng.uniform(0.02, 0.3, n - 2), 0.45, 0.6],
            "spatial_extent_cm": rng.uniform(0, 220, n),
            "map_line_fit_speed_cm_s": np.r_[
                np.zeros(4), rng.lognormal(6, 2, n - 4)
            ].clip(0, 9e4),
        }
    )


def figure03_state_events():
    """Made-up events with each one's mean state probabilities."""
    events = figure03_events(n=800)
    rng = np.random.default_rng(1)
    return events.assign(
        continuous_prob_mean=rng.uniform(0.5, 0.9, len(events)),
        fragmented_prob_mean=rng.uniform(0.0, 0.3, len(events)),
    )


def spider_track():
    """The task's track: a center (9), three patch junctions (6, 7, 8) and six
    wells (0-5), at one epoch's positions (cm); arms 0-5 are the leaf arms, 6-8
    the trunk arms. Returns the graph and its arms in drawing order."""
    import networkx as nx

    positions = {
        0: (177.0, 45.1), 1: (223.7, 122.3), 2: (181.7, 202.5), 3: (87.9, 204.2),
        4: (40.9, 126.5), 5: (86.2, 45.1), 6: (179.6, 98.7), 7: (135.4, 178.0),
        8: (86.5, 99.6), 9: (134.6, 124.8),
    }  # fmt: skip
    arms = {0: (6, 0), 1: (6, 1), 2: (7, 2), 3: (7, 3), 4: (8, 4), 5: (8, 5),
            6: (9, 6), 7: (9, 7), 8: (9, 8)}  # fmt: skip
    graph = nx.Graph()
    for node, position in positions.items():
        graph.add_node(node, pos=position)
    for arm, (first, second) in arms.items():
        graph.add_edge(first, second, edge_id=arm)
    return graph, [arms[arm] for arm in (6, 0, 1, 7, 2, 3, 8, 4, 5)]


def content_distance() -> pd.DataFrame:
    """``content_distance_distribution`` of the distance test's events."""
    from continuum_swr_replay.analysis.event_properties.event_statistics import (
        content_distance_distribution,
    )

    return content_distance_distribution(distance_events())
