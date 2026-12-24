"""The table builds end each visit where their ``visit_end`` says.

Both builds (``prepare_data.build_session_tables``, the full one, and
``table_runner.build_stop_table_scope``, the stops alone) are given visits whose
last nose poke is earlier than their final beam break. The decode, the
behavioral context and the posterior reads are replaced by a synthetic session;
the table builders run as written.
"""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_tables import prepare_data, table_runner
from tests.scripts.tables.test_prep_zero_event_session_keeps_stops import (
    _session_without_events,
)
from tests.support._decode_frame_fixtures import TrackEnvStub
from tests.support._port_experience_fixtures import port_experiences_from_trials

VISIT_ENDS = pytest.mark.parametrize(
    ("visit_end", "end_s"), [("last_nose_poke", 5.0), ("final_beam_break", 6.5)]
)
"""The two ends of the visit to well 1 (first poke-in at 3.0 s), which holds the
stop at 4.0-4.4 s."""


@pytest.fixture
def session(monkeypatch, tmp_path) -> dict:
    dot, trials, graph = _session_without_events()
    ports = port_experiences_from_trials(trials, prepend_initial=True)
    ports["final_poke_out_time"] = ports["departure_time"]
    ports["last_nose_poke_out_time"] = ports["departure_time"].where(
        ports["arrival_time"] != 3.0, 5.0
    )
    for module in (prepare_data, table_runner):
        monkeypatch.setattr(module, "read_dot_with_swr_source", lambda path: dot)
        monkeypatch.setattr(
            module,
            "load_behavioral_context",
            lambda session, **kwargs: (trials, ports, graph, True),
        )
    monkeypatch.setattr(prepare_data, "load_conditional_posterior", lambda path: None)
    env_file = tmp_path / "environment.pkl"
    env_file.write_bytes(pickle.dumps(TrackEnvStub()))
    return {
        "nwb_file_name": "test1_.nwb",
        "epoch_name": "02_r1",
        "results_file": tmp_path / "results.nc",
        "dot_file": tmp_path / "dot.pkl",
        "env_file": env_file,
    }


def _assert_visit_ends_at(stops: pd.DataFrame, end_s: float) -> None:
    np.testing.assert_allclose(stops["stop_start"], [2.0, 4.0])
    in_visit = stops.iloc[1]
    assert in_visit["visit_context"] == "in_visit"
    assert in_visit["visit_first_poke_in_s"] == 3.0
    assert in_visit["visit_last_poke_out_s"] == end_s


@VISIT_ENDS
def test_the_full_build_ends_the_visit_at_the_end_it_is_given(
    session, visit_end, end_s
):
    tables = prepare_data.build_session_tables(session, visit_end=visit_end)

    _assert_visit_ends_at(tables["stop_table"], end_s)


@VISIT_ENDS
def test_the_stop_only_build_ends_the_visit_at_the_end_it_is_given(
    session, visit_end, end_s, monkeypatch, tmp_path
):
    recorded = []
    monkeypatch.setattr(
        table_runner,
        "table_rules",
        lambda sessions, visit_end, cache_dir: recorded.append(visit_end) or {},
    )
    monkeypatch.setattr(
        table_runner, "publish_swr_table", lambda frame, output_dir, **kwargs: None
    )

    stops = table_runner.build_stop_table_scope(
        [session], from_cache=True, output_dir=tmp_path / "out", visit_end=visit_end
    )

    _assert_visit_ends_at(stops, end_s)
    assert recorded == [visit_end]
