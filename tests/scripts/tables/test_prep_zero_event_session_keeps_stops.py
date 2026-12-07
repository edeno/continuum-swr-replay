"""A session with stops and no non-local event keeps its stop rows.

``stop_table`` includes zero-event bouts, and the rate models fit
``n_selected_events`` per stop over a denominator that must include them. The
per-session build (``prepare_data.build_session_tables``) must therefore return
the session's stops, with zero event counts, when the event table is empty,
not drop the session.

The decode, the behavioral context and the posterior reads are replaced by a
synthetic session; the table builders run as written.
"""

from __future__ import annotations

import pickle

import networkx as nx
import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.event_tables import prepare_data
from tests.support._decode_frame_fixtures import TrackEnvStub, with_trajectory_inputs
from tests.support._port_experience_fixtures import port_experiences_from_trials

# Two immobility bouts (head speed below 4 cm/s), and no non-local event.
BOUTS = ((2.0, 2.4), (4.0, 4.4))


def _graph() -> nx.Graph:
    """The bandit track graph: wells 0-5, patch junctions 6-8, center 9."""
    graph = nx.Graph()
    for arm, (u, v) in enumerate(
        [(0, 6), (1, 6), (2, 7), (3, 7), (4, 8), (5, 8), (6, 9), (7, 9), (8, 9)]
    ):
        graph.add_edge(u, v, edge_id=arm, distance=50.0)
    for node in graph:
        graph.nodes[node]["pos"] = (float(node * 10), 0.0)
    return graph


def _session_without_events():
    times = np.arange(0.0, 9.01, 0.1)
    dot = pd.DataFrame(
        {
            "animal": "test",
            "day": 1,
            "epoch": "02_r1",
            "non_local_event": 0,
            "SWR_event": 0,
            "MUA_event": 0,
            "Non-Local_Continuous_prob": 0.0,
            "Non-Local_Fragmented_prob": 0.0,
            "map_estimate": np.nan,
            "head_speed": 10.0,
            "track_segment_id": np.nan,
            "projected_x_position": 10.0,
            "projected_y_position": 0.0,
        },
        index=pd.Index(times, name="time"),
    )
    for start, end in BOUTS:
        mask = (dot.index >= start) & (dot.index <= end)
        dot.loc[mask, "head_speed"] = 1.0
        dot.loc[mask, "track_segment_id"] = 1
    trials = pd.DataFrame(
        {
            "movement_start_time": [1.0, 6.5],
            "destination_first_poke_in_time": [3.0, 8.0],
            "end_time": [6.5, 9.0],
            "from_well": [0, 1],
            "to_well": [1, 2],
            "is_reward": [False, True],
            "reward_on_time": [np.nan, 8.1],
            "outcome_known_time": [3.3, 8.1],
            "is_patch_change": [False, True],
        }
    )
    return with_trajectory_inputs(dot), trials, _graph()


def test_a_session_with_stops_and_no_event_returns_its_stops_with_zero_counts(
    monkeypatch, tmp_path
):
    dot, trials, graph = _session_without_events()
    env_file = tmp_path / "environment.pkl"
    env_file.write_bytes(pickle.dumps(TrackEnvStub()))
    ports = port_experiences_from_trials(trials, prepend_initial=True)
    ports = ports.assign(final_poke_out_time=ports["departure_time"])
    monkeypatch.setattr(prepare_data, "read_dot_with_swr_source", lambda path: dot)
    monkeypatch.setattr(
        prepare_data,
        "load_behavioral_context",
        lambda session, *, from_cache, cache_dir, classify_bouts: (
            trials,
            ports,
            graph,
            True,
        ),
    )
    monkeypatch.setattr(prepare_data, "load_conditional_posterior", lambda path: None)
    session = {
        "nwb_file_name": "test.nwb",
        "epoch_name": "02_r1",
        "results_file": tmp_path / "results.nc",
        "dot_file": tmp_path / "dot.pkl",
        "env_file": env_file,
    }

    tables = prepare_data.build_session_tables(session, visit_end="final_beam_break")

    assert tables is not None
    assert len(tables["event_table"]) == 0
    stops = tables["stop_table"]
    assert len(stops) == len(BOUTS)
    assert (stops["n_selected_events"] == 0).all()
