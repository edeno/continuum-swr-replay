"""A visit's two ends (``event_tables.visit_end_rule``, ``visit_rules.visit_ends``)
and the one setting that picks one (``session_cache.VISIT_END``, applied by
``prepare_port_experiences``), on hand-made visits.

Port 0 at the origin, its leaf arm along +x (into the port is 0 rad); port 1 at
200 cm, its arm along -x (into the port is pi). A real poke has the head at the
port pointing in; a turned-around bout has it 20 cm down the arm pointing out.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay import session_cache as sc
from continuum_swr_replay.analysis.behavior.covariates.context import (
    behavioral_location_from_port_experiences,
)
from continuum_swr_replay.analysis.behavior.covariates.history import (
    prepare_port_experiences,
)
from continuum_swr_replay.analysis.detection.artifacts.analysis_only_run import (
    EpochPosition,
)
from continuum_swr_replay.analysis.event_definition import visit_rules as vr
from continuum_swr_replay.analysis.event_definition.well_visits import in_well_visit
from continuum_swr_replay.analysis.event_tables.visit_end_rule import (
    entry_visit_ends,
)

DT = 0.02
TIME = np.round(np.arange(0.0, 100.0, DT), 6)
WELLS = {0: (0.0, 0.0), 1: (200.0, 0.0), 2: (500.0, 500.0), 3: (500.0, 600.0)}
WELLS |= {4: (600.0, 500.0), 5: (600.0, 600.0)}
JUNCTIONS = {0: (-50.0, 0.0), 1: (250.0, 0.0)}
POSE = {
    ("real", 0): (-2.0, 0.0, 0.0),
    ("turned", 0): (-20.0, 0.0, np.pi),
    ("real", 1): (202.0, 0.0, np.pi),
    ("turned", 1): (220.0, 0.0, 0.0),
}

#: Visit 0: its last bout turned around. Visit 1: a turned-around bout in the
#: middle. Visit 2: only its first bout real.
BOUTS = [
    (10, 11, 0, "real"),
    (15, 16, 0, "turned"),
    (30, 31, 1, "real"),
    (35, 36, 1, "turned"),
    (40, 41, 1, "real"),
    (50, 51, 0, "real"),
    (55, 56, 0, "turned"),
    (60, 61, 0, "turned"),
]


def _graph():
    graph = nx.Graph()
    for well, pos in WELLS.items():
        junction = 10 + well
        graph.add_node(well, pos=pos)
        graph.add_node(junction, pos=JUNCTIONS.get(well, (pos[0] - 50.0, pos[1])))
        graph.add_edge(well, junction)
    return graph


def _position(bouts):
    x = np.full(TIME.size, 100.0)
    y = np.zeros(TIME.size)
    d = np.zeros(TIME.size)
    for start, end, port, kind in bouts:
        on = (TIME >= start) & (TIME <= end)
        x[on], y[on], d[on] = POSE[(kind, port)]
    return EpochPosition(
        time=TIME,
        head_x=x,
        head_y=y,
        head_direction=d,
        distance_from_wells=np.zeros((TIME.size, 6)),
        well_xy=np.array([WELLS[w] for w in range(6)]),
    )


def _experiences(bouts):
    """Port experiences as ``load_data`` makes them: consecutive bouts at one
    port are one visit, ending at its final beam break; every visit unrewarded."""
    frame = pd.DataFrame(bouts, columns=["start", "end", "port", "kind"])
    visit = np.r_[0, np.cumsum(frame["port"].to_numpy()[1:] != frame["port"][:-1])]
    rows = []
    for k, group in frame.groupby(visit):
        arrival, final = float(group["start"].iloc[0]), float(group["end"].iloc[-1])
        rows.append(
            {
                "experience_id": k,
                "movement_trial_number": pd.NA if k == 0 else k,
                "is_initial_experience": k == 0,
                "is_boundary_derived": False,
                "outcome_observed": True,
                "port": int(group["port"].iloc[0]),
                "patch": 1,
                "arrival_time": arrival,
                "departure_time": final,
                "first_poke_in_time": arrival,
                "first_poke_out_time": float(group["end"].iloc[0]),
                "final_poke_out_time": final,
                "n_physical_poke_bouts": len(group),
                "reward_on_time": np.nan,
                "outcome_known_time": min(arrival + 0.3, final),
                "is_reward": False,
            }
        )
    out = pd.DataFrame(rows)
    out["movement_trial_number"] = pd.array(out["movement_trial_number"], "Int64")
    return out


def _entry(bouts):
    raw = pd.DataFrame(
        [(s, e, p) for s, e, p, _ in bouts], columns=["start_time", "end_time", "port"]
    ).astype({"start_time": float, "end_time": float})
    experiences = _experiences(bouts)
    stretches = pd.DataFrame(columns=["start_s", "end_s"])
    return entry_visit_ends(experiences, raw, _position(bouts), stretches, _graph())


def test_each_visit_keeps_both_ends_and_its_ignored_bouts():
    experiences, poke_bouts = _entry(BOUTS)

    np.testing.assert_array_equal(experiences["final_poke_out_time"], [16, 41, 61])
    np.testing.assert_array_equal(experiences["last_nose_poke_out_time"], [11, 41, 51])
    np.testing.assert_array_equal(experiences["n_ignored_bouts"], [1, 1, 2])
    np.testing.assert_array_equal(
        poke_bouts["is_ignored"], [k == "turned" for *_, k in BOUTS]
    )
    np.testing.assert_array_equal(poke_bouts["experience_id"], [0, 0, 1, 1, 1, 2, 2, 2])
    assert list(poke_bouts.columns) == list(sc.POKE_BOUT_CACHE_COLUMNS)
    assert poke_bouts.loc[1, "distance_from_port_cm"] == pytest.approx(20.0)
    assert poke_bouts.loc[1, "angle_from_port_deg"] == pytest.approx(180.0)
    # every column the visits had before is unchanged
    before = _experiences(BOUTS)
    pd.testing.assert_frame_equal(experiences[list(before.columns)], before)
    assert sc._poke_bouts_problem(experiences, poke_bouts) is None


def test_an_epoch_with_no_ignored_bout_has_one_end():
    bouts = [(10, 11, 0, "real"), (15, 16, 0, "real"), (30, 31, 1, "real")]
    experiences, poke_bouts = _entry(bouts)
    np.testing.assert_array_equal(
        experiences["last_nose_poke_out_time"], experiences["final_poke_out_time"]
    )
    assert not poke_bouts["is_ignored"].any()
    for end in sc.VISIT_ENDS:
        prepared = prepare_port_experiences(experiences, visit_end=end)
        np.testing.assert_array_equal(prepared["departure_time"], [16, 31])


def test_the_setting_picks_the_end_everything_downstream_reads():
    experiences, _ = _entry(BOUTS)
    final = prepare_port_experiences(
        experiences, visit_end=sc.VISIT_END_FINAL_BEAM_BREAK
    )
    nose = prepare_port_experiences(experiences, visit_end=sc.VISIT_END_LAST_NOSE_POKE)

    np.testing.assert_array_equal(final["departure_time"], [16, 41, 61])
    np.testing.assert_array_equal(nose["departure_time"], [11, 41, 51])
    assert set(final["visit_end"]) == {"final_beam_break"}
    assert set(nose["visit_end"]) == {"last_nose_poke"}
    # a prepared frame keeps its end when prepared again without one
    again = prepare_port_experiences(final)
    np.testing.assert_array_equal(again["departure_time"], [16, 41, 61])
    # an entry's frame prepared without an end takes the setting
    assert sc.VISIT_END == sc.VISIT_END_LAST_NOSE_POKE
    np.testing.assert_array_equal(
        prepare_port_experiences(experiences)["departure_time"], [11, 41, 51]
    )

    # Time in the tail of visit 0 (after its last nose poke, before its turned-
    # around break) and in the middle of visit 1 (around its ignored bout).
    times = np.array([13.0, 35.5, 53.0, 41.0])
    for prepared, inside in (
        (final, [True, True, True, False]),
        (nose, [False, True, False, False]),
    ):
        arrivals = prepared["arrival_time"].to_numpy(dtype=float)
        departures = prepared["departure_time"].to_numpy(dtype=float)
        np.testing.assert_array_equal(
            in_well_visit(times, arrivals, departures), inside
        )
        location = behavioral_location_from_port_experiences(times, prepared)
        np.testing.assert_array_equal(
            location["occupancy_state"].astype(str) == "at_well", inside
        )


def test_the_setting_reads_now_and_follows_a_change(monkeypatch):
    experiences, _ = _entry(BOUTS)
    monkeypatch.setattr(sc, "VISIT_END", sc.VISIT_END_FINAL_BEAM_BREAK)
    np.testing.assert_array_equal(
        prepare_port_experiences(experiences)["departure_time"], [16, 41, 61]
    )
    with pytest.raises(ValueError, match="visit_end must be one of"):
        prepare_port_experiences(experiences, visit_end="first_poke_out")


def test_a_frame_without_the_nose_end_cannot_end_there():
    legacy = _experiences(BOUTS)
    np.testing.assert_array_equal(
        prepare_port_experiences(legacy)["departure_time"], [16, 41, 61]
    )
    with pytest.raises(ValueError, match="no last_nose_poke_out_time"):
        prepare_port_experiences(legacy, visit_end=sc.VISIT_END_LAST_NOSE_POKE)


def test_bouts_that_do_not_make_the_visits_are_refused():
    experiences = _experiences(BOUTS)
    raw = pd.DataFrame(
        [(s, e, p) for s, e, p, _ in BOUTS[:-1]],
        columns=["start_time", "end_time", "port"],
    ).astype({"start_time": float, "end_time": float})
    with pytest.raises(ValueError):
        entry_visit_ends(
            experiences,
            raw,
            _position(BOUTS),
            pd.DataFrame(columns=["start_s", "end_s"]),
            _graph(),
        )


def test_visit_ends_need_a_kept_bout():
    classified = pd.DataFrame(
        {"visit": [0, 0], "end_time": [1.0, 2.0], "is_ignored": [True, True]}
    )
    with pytest.raises(ValueError, match="no bout that rule 1 keeps"):
        vr.visit_ends(classified)
