"""Hardware events before the first position sample reach the tables.

The lab's interval ``"<epoch> noPrePostTrialTimes"`` starts a few seconds
before the epoch's first poke. In some epochs the head position is missing for
the first seconds (or minutes) of that interval, so the position samples, and
with them every time bin, start later. ``load_data`` reads the hardware events
(pokes, pumps, lights) over the lab's whole interval, not over the span of the
position samples, so that a visit that starts before the first position sample
keeps its true first poke-in and its reward, and visits wholly before it keep
their place in the visit numbering and in the reward history.

These tests run ``load_data`` offline: the position loader is a stand-in, and
``events.load_dios`` reads a stand-in for Spyglass's ``DIOEvents`` table that
stores each channel the way the lab's NWB files do (one sample per state
change), so the real time slice and the real edge detection are exercised.
The loader's outputs then go through the real stop and event table builders.
"""

from __future__ import annotations

import importlib
import sys
import types

import networkx as nx
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from continuum_swr_replay.analysis.event_tables.event_table import build_event_table
from continuum_swr_replay.analysis.event_tables.stop_table import build_stop_table
from continuum_swr_replay.data_types import SessionDataKeys
from tests.support._decode_frame_fixtures import TrackEnvStub, with_trajectory_inputs

_NWB_FILE_NAME = "sim20200101_.nwb"
_EPOCH_NAME = "02_r1"
_RECORDING_START = -100.0
_STEP = 0.02
_BEHAVIOR_KEYS = frozenset(
    {
        SessionDataKeys.WELL_VISITS,
        SessionDataKeys.TRIALS,
        SessionDataKeys.PORT_EXPERIENCES,
    }
)


def _bandit_graph() -> nx.Graph:
    """Canonical spider track: six leaf arms, three trunk arms."""
    graph = nx.Graph()
    for well, junction, edge_id in (
        (0, 6, 0),
        (1, 6, 1),
        (2, 7, 2),
        (3, 7, 3),
        (4, 8, 4),
        (5, 8, 5),
        (6, 9, 6),
        (7, 9, 7),
        (8, 9, 8),
    ):
        graph.add_edge(well, junction, edge_id=edge_id, distance=1.0)
    return graph


def _channel(on_off: list[tuple[float, float]]) -> types.SimpleNamespace:
    """One DIO channel as stored: a sample at each state change, 0 at the start."""
    times = [_RECORDING_START]
    values = [0]
    for on, off in on_off:
        times += [on, off]
        values += [1, 0]
    return types.SimpleNamespace(
        data=np.asarray(values, dtype=np.int64), timestamps=np.asarray(times)
    )


class _FakeDIOEvents:
    """Stand-in for ``spyglass.common.DIOEvents``: ``& key & 'LIKE'``, ``fetch_nwb``."""

    def __init__(self, channels: dict[str, types.SimpleNamespace], prefix: str = ""):
        self._channels = channels
        self._prefix = prefix

    def __call__(self) -> _FakeDIOEvents:
        return self

    def __and__(self, restriction: object) -> _FakeDIOEvents:
        if isinstance(restriction, str):
            prefix = restriction.split('"')[1].rstrip("%")
            return _FakeDIOEvents(self._channels, prefix)
        return self

    def fetch_nwb(self) -> list[dict]:
        return [
            {"dio_event_name": name, "dio": channel}
            for name, channel in self._channels.items()
            if name.startswith(self._prefix)
        ]


def _channels(visits) -> dict[str, types.SimpleNamespace]:
    """The poke and pump channels of ``visits`` (well, poke-in, poke-out, pump)."""
    pokes: dict[str, list] = {}
    pumps: dict[str, list] = {}
    for well, poke_in, poke_out, pump in visits:
        pokes.setdefault(f"Poke{well + 1}", []).append((poke_in, poke_out))
        if pump is not None:
            pumps.setdefault(f"Pump{well + 1}", []).append((pump, pump + 0.2))
    return {name: _channel(on_off) for name, on_off in {**pokes, **pumps}.items()}


@pytest.fixture
def bandit_task():
    """``data_loaders.bandit_task``; it imports Spyglass only inside its loaders."""
    return importlib.import_module("continuum_swr_replay.data_loaders.bandit_task")


def _load(
    bandit_task,
    monkeypatch,
    visits,
    position_start: float,
    position_end: float,
    interval: tuple[float, float] | None,
) -> tuple[dict, list]:
    """``load_data``'s behavior for one simulated epoch, and the DIO time ranges read."""
    common = types.ModuleType("spyglass.common")
    common.DIOEvents = _FakeDIOEvents(_channels(visits))
    monkeypatch.setitem(sys.modules, "spyglass", types.ModuleType("spyglass"))
    monkeypatch.setitem(sys.modules, "spyglass.common", common)
    time = pd.Index(
        np.round(np.arange(position_start, position_end, _STEP), 6), name="time"
    )
    monkeypatch.setattr(
        bandit_task,
        "get_epoch_position_info",
        lambda nwb_file_name, epoch_name: {
            "position_info": pd.DataFrame(
                {"head_position_x": 0.0, "head_position_y": 0.0}, index=time
            ),
            "track_graph": _bandit_graph(),
            "linear_edge_order": [],
            "linear_edge_spacing": [],
            "no_pre_post_trial_interval": interval,
        },
    )
    ranges: list = []
    real_load_dios = bandit_task.load_dios

    def recording_load_dios(nwb_file_name, valid_times):
        ranges.append(tuple(float(t) for t in valid_times))
        return real_load_dios(nwb_file_name, valid_times)

    monkeypatch.setattr(bandit_task, "load_dios", recording_load_dios)
    data = bandit_task.load_data(_NWB_FILE_NAME, _EPOCH_NAME, include=_BEHAVIOR_KEYS)
    return data, ranges


def _data_over_time(
    position_start: float,
    position_end: float,
    bouts: list[tuple[float, float, int]],
    event: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """A decode frame on the position samples: immobile in ``bouts`` (start, end, arm)."""
    index = pd.Index(
        np.round(np.arange(position_start, position_end, _STEP), 6), name="time"
    )
    dot = pd.DataFrame(
        {
            "animal": "sim",
            "day": 20200101,
            "epoch": _EPOCH_NAME,
            "non_local_event": 0,
            "SWR_event": 0,
            "MUA_event": 0,
            "Non-Local_Continuous_prob": 0.0,
            "Non-Local_Fragmented_prob": 0.0,
            "map_estimate": np.nan,
            "head_speed": 20.0,
            "track_segment_id": np.nan,
        },
        index=index,
    )
    for start, end, arm in bouts:
        immobile = (index >= start) & (index <= end)
        dot.loc[immobile, "head_speed"] = 0.0
        dot.loc[immobile, "track_segment_id"] = float(arm)
    if event is not None:
        in_event = (index >= event[0]) & (index <= event[1])
        dot.loc[in_event, "non_local_event"] = 1
        dot.loc[in_event, "Non-Local_Continuous_prob"] = 0.95
        dot.loc[in_event, "map_estimate"] = 2.0
    return with_trajectory_inputs(dot)


def _uniform_posterior(dot: pd.DataFrame) -> xr.DataArray:
    n_bins = 21
    return xr.DataArray(
        np.full((len(dot), n_bins), 1.0 / n_bins),
        dims=("time", "position"),
        coords={"time": dot.index.to_numpy(), "position": np.arange(n_bins)},
    )


def _stop_starting_at(stop_table: pd.DataFrame, start: float) -> pd.Series:
    match = stop_table.loc[np.isclose(stop_table["stop_start"], start, atol=0.021)]
    assert len(match) == 1, stop_table["stop_start"].tolist()
    return match.iloc[0]


# ---------------------------------------------------------------------------
# A first visit that starts before position and lasts past its first sample
# ---------------------------------------------------------------------------

# (well, poke-in, poke-out, pump onset or None). The first poke and its pump
# are at 5 s; the position samples start at 8 s, while the animal is still at
# the well.
_VISITS_A = (
    (0, 5.0, 10.0, 5.05),
    (2, 14.0, 15.0, 14.05),
    (4, 19.0, 20.0, None),
    (0, 24.0, 25.0, 24.06),
)
_INTERVAL_A = (0.0, 40.0)
_POSITION_START_A = 8.0
_FIRST_BOUT_A = (8.0, 9.5, 0)
_LATER_BOUT_A = (14.2, 14.6, 2)
_EVENT_A = (8.0, 8.06)


@pytest.fixture
def epoch_a(bandit_task, monkeypatch):
    data, ranges = _load(
        bandit_task,
        monkeypatch,
        _VISITS_A,
        _POSITION_START_A,
        _INTERVAL_A[1],
        _INTERVAL_A,
    )
    dot = _data_over_time(
        _POSITION_START_A, _INTERVAL_A[1], [_FIRST_BOUT_A, _LATER_BOUT_A], _EVENT_A
    )
    graph = _bandit_graph()
    stops = build_stop_table(dot, data["trials"], data["port_experiences"], graph)
    events = build_event_table(
        dot,
        TrackEnvStub(),
        data["trials"],
        data["port_experiences"],
        graph,
        conditional_posterior=_uniform_posterior(dot),
    )
    return {**data, "ranges": ranges, "stop_table": stops, "event_table": events}


def test_the_hardware_events_are_read_over_the_labs_interval(epoch_a):
    assert epoch_a["ranges"] == [_INTERVAL_A]


def test_the_first_visit_keeps_its_first_poke_and_its_reward(epoch_a):
    first = epoch_a["port_experiences"].iloc[0]
    assert first["port"] == 0
    assert first["arrival_time"] == pytest.approx(5.0)
    assert first["first_poke_in_time"] == pytest.approx(5.0)
    assert bool(first["is_reward"])
    assert first["reward_on_time"] == pytest.approx(5.05)
    assert epoch_a["port_experiences"]["port"].tolist() == [0, 2, 4, 0]


def test_no_stop_or_event_starts_before_the_first_position_sample(epoch_a):
    assert epoch_a["stop_table"]["stop_start"].min() >= _POSITION_START_A
    assert epoch_a["event_table"]["event_start_s"].min() >= _POSITION_START_A


def test_the_stop_at_the_first_sample_is_inside_the_first_visit(epoch_a):
    stop = _stop_starting_at(epoch_a["stop_table"], _FIRST_BOUT_A[0])
    assert stop["visit_context"] == "in_visit"
    assert stop["well_visit_id"] == 0
    assert stop["overlapping_visit_id"] == 0
    assert stop["visit_first_poke_in_s"] == pytest.approx(5.0)
    assert stop["visit_last_poke_out_s"] == pytest.approx(10.0)
    assert stop["occupancy_state"] == "at_well"


def test_the_event_clock_counts_from_the_true_first_poke(epoch_a):
    events = epoch_a["event_table"]
    assert len(events) == 1
    event = events.iloc[0]
    assert event["visit_context"] == "in_visit"
    assert event["well_visit_id"] == 0
    assert event["time_since_visit_start_s"] == pytest.approx(
        event["event_start_s"] - 5.0
    )
    assert event["n_visits_arrived"] == 1


def test_the_first_reward_counts_in_the_next_visits_history(epoch_a):
    stop = _stop_starting_at(epoch_a["stop_table"], _LATER_BOUT_A[0])
    assert stop["well_visit_id"] == 1
    assert stop["known_reward_outcome_lag_1"] == pytest.approx(1.0)
    assert stop["known_reward_outcome_lag_2"] == pytest.approx(1.0)
    assert stop["reward_fraction_last10_known_trials"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Two whole visits before position, then one across its first sample
# ---------------------------------------------------------------------------

_VISITS_B = (
    (0, 2.0, 3.0, 2.05),
    (2, 5.0, 6.0, None),
    (4, 9.0, 14.0, 9.05),
    (0, 18.0, 19.0, None),
    (2, 23.0, 24.0, 23.05),
)
_INTERVAL_B = (0.0, 50.0)
_POSITION_START_B = 12.0
_ACROSS_BOUT_B = (12.0, 13.0, 4)
_LATER_BOUT_B = (18.5, 18.9, 0)


@pytest.fixture
def epoch_b(bandit_task, monkeypatch):
    data, ranges = _load(
        bandit_task,
        monkeypatch,
        _VISITS_B,
        _POSITION_START_B,
        _INTERVAL_B[1],
        _INTERVAL_B,
    )
    dot = _data_over_time(
        _POSITION_START_B, _INTERVAL_B[1], [_ACROSS_BOUT_B, _LATER_BOUT_B]
    )
    stops = build_stop_table(
        dot, data["trials"], data["port_experiences"], _bandit_graph()
    )
    return {**data, "ranges": ranges, "stop_table": stops}


def test_visits_before_position_exist_and_are_numbered_first(epoch_b):
    experiences = epoch_b["port_experiences"]
    assert experiences["experience_id"].tolist() == [0, 1, 2, 3, 4]
    assert experiences["port"].tolist() == [0, 2, 4, 0, 2]
    assert experiences["arrival_time"].tolist() == pytest.approx(
        [2.0, 5.0, 9.0, 18.0, 23.0]
    )
    assert experiences["is_reward"].tolist() == [True, False, True, False, True]
    trials = epoch_b["trials"]
    assert trials.index.tolist() == [1, 2, 3, 4]
    assert trials["from_well"].tolist() == [0, 2, 4, 0]


def test_no_stop_starts_before_the_first_position_sample(epoch_b):
    assert epoch_b["stop_table"]["stop_start"].min() >= _POSITION_START_B


def test_a_visit_across_the_first_sample_keeps_its_arrival_clock(epoch_b):
    stop = _stop_starting_at(epoch_b["stop_table"], _ACROSS_BOUT_B[0])
    assert stop["visit_context"] == "in_visit"
    assert stop["well_visit_id"] == 2
    assert stop["visit_first_poke_in_s"] == pytest.approx(9.0)
    assert stop["last_well_arrival_time_s"] == pytest.approx(9.0)
    assert stop["outcome_known_time_s"] == pytest.approx(9.05)
    assert stop["is_rewarded_outcome"] == pytest.approx(1.0)
    # The two visits before position are in its reward history.
    assert [stop[f"known_reward_outcome_lag_{j}"] for j in (1, 2, 3)] == [
        1.0,
        0.0,
        1.0,
    ]


def test_visits_before_position_count_in_later_reward_history(epoch_b):
    stop = _stop_starting_at(epoch_b["stop_table"], _LATER_BOUT_B[0])
    assert stop["well_visit_id"] == 3
    assert stop["last_completed_well_visit_id"] == 2
    assert [stop[f"known_reward_outcome_lag_{j}"] for j in (1, 2, 3, 4)] == [
        0.0,
        1.0,
        0.0,
        1.0,
    ]
    assert stop["reward_fraction_last10_known_trials"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Without the lab's interval: the span of the position samples, as before
# ---------------------------------------------------------------------------


def test_without_the_labs_interval_the_position_span_is_read(bandit_task, monkeypatch):
    data, ranges = _load(
        bandit_task, monkeypatch, _VISITS_A, _POSITION_START_A, 40.0, None
    )
    assert ranges == [(_POSITION_START_A, 39.98)]
    # The poke that started before the first sample is not read.
    assert data["port_experiences"]["port"].tolist() == [2, 4, 0]


def test_rows_that_start_at_the_first_sample_are_marked(epoch_a, epoch_b):
    """A stop or an event that starts at the decode frame's first sample is
    marked: its true start may be before the position samples."""
    stops = epoch_a["stop_table"]
    first = np.isclose(stops["stop_start"], _POSITION_START_A)
    assert stops.loc[first, "starts_at_first_sample"].tolist() == [True]
    assert not stops.loc[~first, "starts_at_first_sample"].any()
    events = epoch_a["event_table"]
    assert events["starts_at_first_sample"].tolist() == [True]
    stops_b = epoch_b["stop_table"]
    assert stops_b["starts_at_first_sample"].sum() == 1
    assert bool(_stop_starting_at(stops_b, _ACROSS_BOUT_B[0])["starts_at_first_sample"])


def test_a_visit_after_the_last_position_sample_is_read(bandit_task, monkeypatch):
    """The read runs to the interval's end, past the last position sample: a
    visit there keeps its pokes and its reward."""
    visits = (*_VISITS_A, (2, 33.0, 34.0, 33.05))
    data, ranges = _load(
        bandit_task, monkeypatch, visits, _POSITION_START_A, 30.0, _INTERVAL_A
    )
    assert ranges == [_INTERVAL_A]
    last = data["port_experiences"].iloc[-1]
    assert last["port"] == 2
    assert last["arrival_time"] == pytest.approx(33.0)
    assert last["final_poke_out_time"] == pytest.approx(34.0)
    assert bool(last["is_reward"])
    assert data["trials"]["to_well"].iloc[-1] == 2


def test_a_pump_between_two_pokes_of_the_first_visit_is_its_reward(
    bandit_task, monkeypatch
):
    """The first visit, before position, has two pokes at one well with the
    pump in the gap between them: the gap recovery credits it to that visit."""
    visits = (
        (0, 5.0, 5.1, None),
        # the pump pulse at 5.2 s lies in the gap, before this second poke
        (0, 5.3, 10.0, 5.2),
        *_VISITS_A[1:],
    )
    data, _ = _load(
        bandit_task, monkeypatch, visits, _POSITION_START_A, 40.0, _INTERVAL_A
    )
    first = data["port_experiences"].iloc[0]
    assert first["n_physical_poke_bouts"] == 2
    assert first["arrival_time"] == pytest.approx(5.0)
    assert bool(first["is_reward"])
    assert first["reward_on_time"] == pytest.approx(5.2)
