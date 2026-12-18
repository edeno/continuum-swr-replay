"""The well-visit and tracking rules (``event_definition/visit_rules.py``), on
small hand-made visits."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_definition import visit_rules as vr
from continuum_swr_replay.intervals import contiguous_true_runs

DT = 0.02  # s, the test grid's step
TIME = np.round(np.arange(0.0, 100.0, DT), 6)
#: Port 0 at the origin, its leaf arm along +x (into the port is 0 rad); port 1
#: 200 cm away. The other ports are never visited.
WELL_XY = np.array([[0.0, 0.0], [200.0, 0.0]] + [[500.0, 500.0]] * 4)
INTO_PORT = np.zeros(6)
REAL = (-2.0, 0.0, 0.0)  # head x, y (cm) and direction (rad): a nose poke
TURNED = (-20.0, 0.0, np.pi)  # 20 cm down the arm, pointing back along it


def _bouts(rows):
    return pd.DataFrame(rows, columns=["start_time", "end_time", "port"])


def _head(segments, default=(-30.0, 0.0, 0.0)):
    """Head x, y, direction on TIME; ``segments`` maps (start, end) s to a pose."""
    x = np.full(TIME.size, default[0])
    y = np.full(TIME.size, default[1])
    d = np.full(TIME.size, default[2])
    for (a, b), (px, py, pd_) in segments.items():
        on = (TIME >= a) & (TIME <= b)
        x[on], y[on], d[on] = px, py, pd_
    return x, y, d


def _rule1(bouts, segments, filled=None):
    x, y, d = _head(segments)
    filled = np.zeros(TIME.size, bool) if filled is None else filled
    geometry = vr.bout_geometry(bouts, TIME, x, y, d, filled, INTO_PORT)
    return vr.turned_around_bouts(bouts, geometry, WELL_XY)


# ---------------------------------------------------------------- rule 1


def test_turned_around_bout_at_a_visits_end_is_ignored():
    bouts = _bouts([(10, 11, 0), (15, 16, 0), (30, 31, 1)])
    out = _rule1(
        bouts,
        {(10, 11): REAL, (15, 16): TURNED, (30, 31): (198.0, 0.0, np.pi)},
    )
    np.testing.assert_array_equal(out["is_turned_around"], [False, True, False])
    np.testing.assert_array_equal(out["is_real"], [True, False, True])
    np.testing.assert_array_equal(out["visit"], [0, 0, 1])
    assert out["distance_from_port_cm"].iloc[1] == pytest.approx(20.0)
    assert out["angle_from_port_deg"].iloc[1] == pytest.approx(180.0)


def test_a_bout_before_the_position_grid_has_unknown_geometry_and_is_not_real():
    """The reviewers' case: a bout wholly before the grid's first sample took
    sample 0 (another time) and was called real, so a later turned-around bout
    of its visit was ignored. Now it has unknown geometry: no sample, NaN
    distance and angle, neither real nor ignored; the later bout has no earlier
    real bout and is kept, and the visit ends at its final beam break."""
    bouts = _bouts([(-10.0, -9.8, 0), (15, 16, 0)])
    x, y, d = _head({(0.0, 0.5): REAL, (15, 16): TURNED})
    geometry = vr.bout_geometry(
        bouts, TIME, x, y, d, np.zeros(TIME.size, bool), INTO_PORT
    )
    assert geometry["n_samples"].tolist() == [0, 51]
    assert geometry.loc[0, ["head_x_median", "angle_from_port_deg"]].isna().all()
    assert not geometry.loc[0, "filled_in"]
    out = vr.turned_around_bouts(bouts, geometry, WELL_XY)
    assert out["is_real"].tolist() == [False, False]
    assert out["is_turned_around"].tolist() == [False, False]


def test_a_bout_after_the_position_grid_has_unknown_geometry_and_is_never_ignored():
    bouts = _bouts([(10, 11, 0), (200.0, 200.1, 0)])
    out = _rule1(bouts, {(10, 11): REAL, (99.0, 99.98): TURNED})
    assert out["distance_from_port_cm"].isna().tolist() == [False, True]
    assert out["is_real"].tolist() == [True, False]
    assert out["is_turned_around"].tolist() == [False, False]


def test_a_visit_whose_bouts_all_have_unknown_geometry_ends_at_its_final_beam_break():
    bouts = _bouts([(-10.0, -9.8, 0), (-9.0, -8.5, 0), (10, 11, 1)])
    x, y, d = _head({(10, 11): (198.0, 0.0, np.pi)})
    out = vr.classify_poke_bouts(
        bouts,
        np.array([True, True]),
        TIME,
        x,
        y,
        d,
        _stretches([]),
        WELL_XY,
        INTO_PORT,
    )
    assert out["n_samples"].tolist()[:2] == [0, 0]
    assert not out["is_real"].iloc[:2].any() and not out["is_ignored"].any()
    ends = vr.visit_ends(out)
    assert ends["last_nose_poke_out_time"].tolist() == [-8.5, 11.0]
    assert ends["final_poke_out_time"].tolist() == [-8.5, 11.0]


def test_a_short_bout_inside_the_grid_still_takes_the_sample_after_its_start():
    bouts = _bouts([(10.001, 10.002, 0)])
    out = _rule1(bouts, {(10.0, 10.1): REAL})
    assert out["is_real"].tolist() == [True]


def test_turned_around_geometry_at_a_visits_start_is_not_ignored():
    # No earlier real bout in the visit: in the study's first video sample these
    # were nose pokes with mis-tracked position.
    bouts = _bouts([(10, 11, 0), (15, 16, 0)])
    out = _rule1(bouts, {(10, 11): TURNED, (15, 16): REAL})
    assert not out["is_turned_around"].any()


def test_far_bout_pointing_into_the_port_is_not_ignored():
    bouts = _bouts([(10, 11, 0), (15, 16, 0)])
    out = _rule1(bouts, {(10, 11): REAL, (15, 16): (-20.0, 0.0, 0.0)})
    assert not out["is_turned_around"].any()


def test_bout_with_filled_in_position_is_not_ignored_and_not_real():
    bouts = _bouts([(10, 11, 0), (15, 16, 0), (20, 21, 0)])
    filled = (TIME >= 14) & (TIME < 17)
    out = _rule1(bouts, {(10, 11): REAL, (15, 16): TURNED, (20, 21): TURNED}, filled)
    np.testing.assert_array_equal(out["is_turned_around"], [False, False, True])
    np.testing.assert_array_equal(out["is_real"], [True, False, False])


def test_an_earlier_real_bout_must_be_in_the_same_visit():
    # The real bout is in the visit at port 1 before; this visit's first bout
    # is turned-around in geometry and has no earlier real bout of its own.
    bouts = _bouts([(5, 6, 1), (10, 11, 0), (15, 16, 0)])
    out = _rule1(
        bouts, {(5, 6): (198.0, 0.0, np.pi), (10, 11): TURNED, (15, 16): TURNED}
    )
    assert not out["is_turned_around"].any()


def test_port_point_is_the_median_head_at_first_bouts_of_rewarded_visits():
    starts = np.arange(10, 70, 10.0)  # six visits, alternating ports 0 and 1
    bouts = _bouts([(s, s + 1, i % 2) for i, s in enumerate(starts)])
    segments = {
        (s, s + 1): ((-3.0, 1.0, 0.0) if i % 2 == 0 else (196.0, 0.0, 0.0))
        for i, s in enumerate(starts)
    }
    x, y, d = _head(segments)
    geometry = vr.bout_geometry(
        bouts, TIME, x, y, d, np.zeros(TIME.size, bool), INTO_PORT
    )
    points = vr.port_points(bouts, geometry, np.ones(6, bool), WELL_XY)
    # Three first bouts per port: fewer than five rewarded, at least three any.
    np.testing.assert_allclose(points[0], [-3.0, 1.0])
    np.testing.assert_allclose(points[1], [196.0, 0.0])
    np.testing.assert_allclose(points[2:], WELL_XY[2:])  # never visited: the node


# ---------------------------------------------------------------- rule 2


def _distance(far):
    """Distance from well 0 on TIME: 0, and ``far`` maps (start, end) to cm."""
    d = np.zeros((TIME.size, 6))
    for (a, b), cm in far.items():
        d[(TIME >= a) & (TIME < b), 0] = cm
    return d


def _visits(rows):
    return pd.DataFrame(rows, columns=["port", "arrival_time", "departure_time"])


def test_excursion_with_a_return_is_masked():
    bouts = _bouts([(10, 11, 0), (20, 21, 0)])
    d = _distance({(12, 17): 30.0, (13, 16): 60.0})
    out = vr.excursion_intervals(
        TIME, d, bouts, np.ones(2, bool), _visits([(0, 10, 21)])
    )
    assert len(out) == 1
    row = out.iloc[0]
    assert (row.start_s, row.end_s, row.reason, row.visit) == pytest.approx(
        (12.0, 17.0, "time_away", 0)
    )
    assert row.max_distance_cm == 60.0
    assert row.far_duration_s == pytest.approx(3.0)


def test_excursion_without_a_return_poke_is_a_leaving_and_not_masked():
    # The second bout is turned around (not a poke): the visit ends at 11 s and
    # the time away is after it. Even given the old visit, nothing is masked,
    # because no poke at the port follows the time away.
    bouts = _bouts([(10, 11, 0), (20, 21, 0)])
    d = _distance({(12, 17): 60.0})
    is_poke = np.array([True, False])
    assert vr.excursion_intervals(TIME, d, bouts, is_poke, _visits([(0, 10, 11)])).empty
    assert vr.excursion_intervals(TIME, d, bouts, is_poke, _visits([(0, 10, 21)])).empty


def test_short_or_beam_broken_far_time_is_not_an_excursion():
    bouts = _bouts([(10, 11, 0), (12, 16, 0), (20, 21, 0)])
    # 0.5 s far, then far while the beam is broken (a position error).
    d = _distance({(11.2, 11.7): 60.0, (13, 15): 60.0})
    out = vr.excursion_intervals(
        TIME, d, bouts, np.ones(3, bool), _visits([(0, 10, 21)])
    )
    assert out.empty


def test_one_unknown_sample_does_not_end_a_time_away_run():
    # 6c: 1.2 s beyond 50 cm with one unknown-segment (NaN) sample in it.
    bouts = _bouts([(10, 11, 0), (20, 21, 0)])
    d = _distance({(12, 13.2): 60.0})
    d[np.flatnonzero(np.isclose(TIME, 12.6)), 0] = np.nan
    out = vr.excursion_intervals(
        TIME, d, bouts, np.ones(2, bool), _visits([(0, 10, 21)])
    )
    assert len(out) == 1
    assert (out.iloc[0].start_s, out.iloc[0].end_s) == pytest.approx((12.0, 13.2))
    assert out.iloc[0].far_duration_s == pytest.approx(1.2)


def test_unknown_samples_at_a_runs_edge_are_not_far():
    # Unknown samples bridge a run only between two far samples: 0.9 s far and
    # then unknown is not 1 s far.
    bouts = _bouts([(10, 11, 0), (20, 21, 0)])
    d = _distance({(12, 12.9): 60.0})
    d[(TIME >= 12.9) & (TIME < 13.5), 0] = np.nan
    out = vr.excursion_intervals(
        TIME, d, bouts, np.ones(2, bool), _visits([(0, 10, 21)])
    )
    assert out.empty


# ---------------------------------------------------------------- rule 3


def test_lost_stretches_and_their_ends():
    t = np.arange(0, 10, 0.1)
    lost = (t >= 2.0) & (t < 4.0)
    position = np.c_[np.where(t < 3, 0.0, 15.0), np.zeros(t.size)]
    out = vr.lost_stretches(t, lost, position)
    assert len(out) == 1
    assert out.iloc[0].start_s == pytest.approx(2.0)
    assert out.iloc[0].end_s == pytest.approx(4.0)
    assert out.iloc[0].duration_s == pytest.approx(2.0)
    assert out.iloc[0].displacement_cm == pytest.approx(15.0)
    # A stretch at the recording's edge has no end position.
    edge = vr.lost_stretches(t, t < 1.0, position)
    assert np.isnan(edge.iloc[0].displacement_cm)


def _stretches(rows):
    return pd.DataFrame(
        rows, columns=["start_s", "end_s", "duration_s", "displacement_cm"]
    )


NO_GAPS = vr.camera_gaps(np.array([0.0]))


def test_lost_stretch_across_a_first_poke_in_is_masked_at_any_length():
    s = _stretches([(9.9, 10.2, 0.3, 1.0)])
    out = vr.tracking_intervals(s, NO_GAPS, np.array([10.0]), np.array([25.0]))
    assert list(out.reason) == ["lost_tracking_at_first_poke"]
    assert out.iloc[0].first_poke_in_s == 10.0
    assert out.iloc[0].head_distance_cm == 25.0


def test_lost_stretch_at_a_first_poke_with_the_head_at_the_well_is_left_alone():
    # 6a: the head test. A stretch holding a first poke-in is masked only when
    # the head is more than LOST_AT_POKE_MIN_HEAD_DISTANCE_CM from the well.
    s = _stretches([(9.9, 10.2, 0.3, 1.0), (19.9, 20.2, 0.3, 1.0)])
    limit = vr.LOST_AT_POKE_MIN_HEAD_DISTANCE_CM
    out = vr.tracking_intervals(
        s, NO_GAPS, np.array([10.0, 20.0]), np.array([limit, limit + 0.1])
    )
    np.testing.assert_allclose(out.start_s, [19.9])
    assert list(out.reason) == ["lost_tracking_at_first_poke"]


def test_head_distance_at_first_pokes_reads_the_sample_at_or_after_the_poke():
    time = np.array([0.0, 1.0, 2.0])
    x, y = np.array([0.0, 3.0, 40.0]), np.array([0.0, 4.0, 0.0])
    well_xy = np.zeros((6, 2))
    out = vr.head_distance_at_pokes(
        time, x, y, np.array([0.5, 2.0, 9.0]), np.array([0, 0, 0]), well_xy
    )
    np.testing.assert_allclose(out, [5.0, 40.0, 40.0])


def test_long_lost_stretch_with_ends_far_apart_is_masked():
    s = _stretches([(30.0, 33.0, 3.0, 15.0)])
    out = vr.tracking_intervals(s, NO_GAPS, np.array([10.0]), np.array([0.0]))
    assert list(out.reason) == ["lost_tracking_moved"]


def test_short_or_unmoved_lost_stretch_is_left_alone():
    s = _stretches(
        [(30.0, 31.0, 1.0, 50.0), (40.0, 45.0, 5.0, 5.0), (50, 51, 1.0, np.nan)]
    )
    out = vr.tracking_intervals(s, NO_GAPS, np.array([10.0]), np.array([0.0]))
    assert out.empty


def test_long_lost_stretch_at_an_edge_is_masked_as_moved():
    # 6b: at the recording's edge a stretch has no displacement (NaN); a long
    # one is masked, as one whose ends are far apart: its position is unknown.
    s = _stretches([(0.0, 3.0, 3.0, np.nan)])
    out = vr.tracking_intervals(s, NO_GAPS, np.array([10.0]), np.array([0.0]))
    assert list(out.reason) == ["lost_tracking_moved"]
    assert np.isnan(out.iloc[0].displacement_cm)


def test_camera_gap_is_masked():
    frames = np.r_[
        np.arange(0, 5, 1 / 30), np.arange(5.6, 8, 1 / 30), np.arange(8.4, 9, 1 / 30)
    ]
    gaps = vr.camera_gaps(frames)
    assert len(gaps) == 1  # the 0.4 s step is not a gap
    out = vr.tracking_intervals(_stretches([]), gaps, np.array([]), np.array([]))
    assert list(out.reason) == ["camera_gap"]
    assert out.iloc[0].duration_s == pytest.approx(5.6 - frames[frames < 5][-1])


# ---------------------------------------------------------------- head never at the port

FAR_SPOT = (-47.0, 0.0, 0.0)  # a fixed wrong spot 47 cm down the arm, facing in


def _never_at_port(bout_rows, segments, visit_rows, filled=None):
    """Rule 1's bout statistics on the head of ``segments`` (port points are
    the well nodes: too few visits for a port point), then the rule on the
    visits of ``visit_rows``."""
    bouts = _bouts(bout_rows)
    x, y, d = _head(segments)
    filled = np.zeros(TIME.size, bool) if filled is None else filled
    stretches = _stretches(
        [
            (TIME[a], TIME[b - 1] + DT, TIME[b - 1] + DT - TIME[a], 0.0)
            for a, b in contiguous_true_runs(filled)
        ]
    )
    classified = vr.classify_poke_bouts(
        bouts,
        np.zeros(len(vr.visits_from_bouts(bouts)), bool),
        TIME,
        x,
        y,
        d,
        stretches,
        WELL_XY,
        INTO_PORT,
    )
    return vr.head_never_at_port_intervals(classified, _visits(visit_rows))


def test_a_visit_whose_head_is_frozen_far_from_the_port_is_labeled_whole():
    # the tracker repeats one frame 85 cm away: not filled in, speed 0
    out = _never_at_port(
        [(10, 12, 0), (12.5, 13, 0)], {(9.0, 14.0): (-85.0, 0.0, 0.0)}, [(0, 10, 13)]
    )
    assert out["reason"].tolist() == ["head_never_at_port"]
    np.testing.assert_allclose(out[["start_s", "end_s"]], [[10, 13]])
    assert out["visit"].tolist() == [0]
    assert out["first_poke_in_s"].tolist() == [10.0]
    assert out["head_distance_cm"].iloc[0] == pytest.approx(85.0)


def test_a_visit_tracked_at_a_wrong_spot_through_filled_in_frames_is_labeled():
    # the head sits at a fixed wrong spot; most samples are filled in, one
    # bout is not, and none is near the port
    filled = (TIME >= 10.0) & (TIME < 20.0) & ~((TIME >= 14.0) & (TIME < 15.0))
    out = _never_at_port(
        [(10, 11, 0), (14.2, 14.8, 0), (16, 20, 0)],
        {(9.0, 21.0): FAR_SPOT},
        [(0, 10, 20)],
        filled=filled,
    )
    assert out["reason"].tolist() == ["head_never_at_port"]
    assert out["head_distance_cm"].iloc[0] == pytest.approx(47.0)


def test_a_visit_whose_first_bout_is_before_the_grid_is_judged_on_the_rest():
    # the first poke-in is before the first position sample (unknown
    # geometry); the later bouts are all at the wrong spot
    out = _never_at_port(
        [(-1.0, -0.1, 0), (0.5, 2.0, 0), (2.5, 3.5, 0)],
        {(0.0, 4.0): FAR_SPOT},
        [(0, -1.0, 3.5)],
    )
    np.testing.assert_allclose(out[["start_s", "end_s"]], [[-1.0, 3.5]])


def test_a_visit_of_unknown_geometry_only_is_not_labeled():
    assert _never_at_port([(-3.0, -2.0, 0)], {}, [(0, -3.0, -2.0)]).empty


def test_a_real_poke_then_turned_around_bouts_are_not_labeled():
    bouts = [(10, 11, 0), (15, 16, 0), (17, 18, 0)]
    head = {(10.0, 11.0): REAL, (11.0, 19.0): TURNED}
    # the visit ends at its last nose poke, or at its final beam break
    assert _never_at_port(bouts, head, [(0, 10, 11)]).empty
    assert _never_at_port(bouts, head, [(0, 10, 18)]).empty


def test_a_sit_down_the_arm_between_pokes_is_not_labeled():
    # at the port, then 35 cm down the arm with the beam off, then a poke again
    out = _never_at_port(
        [(10, 11, 0), (20, 21, 0)],
        {(10.0, 11.0): REAL, (11.0, 20.0): (-35.0, 0.0, 0.0), (20.0, 21.0): REAL},
        [(0, 10, 21)],
    )
    assert out.empty


def test_a_still_animal_at_the_port_is_not_labeled():
    # the head repeats one position at the port for the whole visit
    assert _never_at_port([(10, 40, 0)], {(9.0, 41.0): REAL}, [(0, 10, 40)]).empty


def test_only_the_visits_own_bouts_count():
    # a real poke at port 0, then a visit at port 1 tracked 50 cm from it
    out = _never_at_port(
        [(10, 11, 0), (20, 21, 1)],
        {(10.0, 11.0): REAL, (19.0, 22.0): (150.0, 0.0, 0.0)},
        [(0, 10, 11), (1, 20, 21)],
    )
    assert out["visit"].tolist() == [1]
    assert out["head_distance_cm"].iloc[0] == pytest.approx(50.0)


def test_dlc_lost_frames():
    lik = np.array([[0.99, 0.99], [0.5, 0.99], [0.99, 0.99]])
    pos = np.array([[0.0, 0.0], [0.0, 0.0], [np.nan, 0.0]])
    np.testing.assert_array_equal(vr.dlc_lost_frames(lik, pos), [False, True, True])


def test_a_missing_dlc_likelihood_is_a_lost_frame_even_with_a_finite_position():
    lik = np.array([[0.99, np.nan], [np.nan, np.nan], [0.99, 0.99]])
    pos = np.zeros((3, 2))
    np.testing.assert_array_equal(vr.dlc_lost_frames(lik, pos), [True, True, False])


def test_dlc_likelihood_at_the_threshold_is_kept_just_below_is_lost():
    t = vr.DLC_LIKELIHOOD_THRESHOLD
    lik = np.array([[t, t], [t - 1e-9, 0.99], [t + 1e-9, 0.99]])
    pos = np.zeros((3, 2))
    np.testing.assert_array_equal(vr.dlc_lost_frames(lik, pos), [False, True, False])


# ---------------------------------------------------------------- rule 5


def test_outside_task_time_is_masked_on_its_own_switch():
    out = vr.outside_task_intervals(0.0, 100.0, _visits([(0, 10, 21), (1, 30, 40)]))
    assert list(out.reason) == ["before_first_poke_in", "after_last_poke_out"]
    np.testing.assert_allclose(out[["start_s", "end_s"]], [[0, 10], [40, 100]])


# ---------------------------------------------------------------- all rules


def _graph():
    g = nx.Graph()
    for n, xy in enumerate(WELL_XY):
        g.add_node(n, pos=tuple(xy))
    for n, xy in zip(
        range(6, 10), [(-60.0, 0.0), (260.0, 0.0), (900, 0), (100, 300)], strict=True
    ):
        g.add_node(n, pos=xy)
    edges = [(0, 6), (1, 7), (2, 8), (3, 8), (4, 8), (5, 8), (6, 9), (7, 9), (8, 9)]
    for k, (u, v) in enumerate(edges):
        g.add_edge(
            u,
            v,
            edge_id=k,
            distance=float(
                np.hypot(*np.subtract(g.nodes[u]["pos"], g.nodes[v]["pos"]))
            ),
        )
    return g


def test_into_port_angles_and_track_distance():
    g = _graph()
    np.testing.assert_allclose(vr.into_port_angles(g)[:2], [0.0, np.pi])
    d = vr.track_distance_from_wells(
        g, np.array([-30.0, 0.0]), np.array([0.0, 0.0]), np.array([0.0, np.nan])
    )
    assert d[0, 0] == pytest.approx(30.0)
    assert np.isnan(d[1]).all()
