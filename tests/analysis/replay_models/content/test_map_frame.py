"""The common frame of the content maps: each arm's role for an event at each
well, in the frame by history and in the strict mirror, the visit counts, the
spreading of an event's content over the segments of its arms, the animal's
position, and one epoch put in the frame."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_properties.content_along_arms import (
    arm_lengths_cm,
    content_density_along_arms,
)
from continuum_swr_replay.analysis.replay_models.content import map_frame
from continuum_swr_replay.analysis.replay_models.content.map_frame import (
    FRAME_NODES,
    NEIGHBOR_ROLES,
    OTHER_LEAF_ROLES,
    ROLE_ENDS,
    ROLES,
    animal_in_well_frame,
    arms_by_role,
    content_by_role,
    epoch_frame,
    frame_animal_xy,
    track_roles,
    visit_history,
    visits_since_well_visit,
)
from continuum_swr_replay.analysis.replay_models.content.map_values import (
    frame_view,
    map_events,
    strict_roles,
)
from tests.support._content_map_epoch import (
    epoch_events,
    epoch_head,
    epoch_mass,
    epoch_visits,
)
from tests.support._content_map_events import ARMS_AT_WELL_2
from tests.support._figure03_tables import spider_track


def spider_graph():
    """The task's track (``_figure03_tables.spider_track``)."""
    return spider_track()[0]


#: Each well's (trunk, near well, far well) of the patch next to it, and of
#: the patch next to its other well, read off the ring 5, 0, 1, 2, 3, 4.
EXPECTED = {
    0: ((8, 5, 4), (7, 2, 3)),
    1: ((7, 2, 3), (8, 5, 4)),
    2: ((6, 1, 0), (8, 4, 5)),
    3: ((8, 4, 5), (6, 1, 0)),
    4: ((7, 3, 2), (6, 0, 1)),
    5: ((6, 0, 1), (7, 3, 2)),
}


def test_each_well_has_its_patch_and_the_two_other_patches_by_side():
    _, roles = track_roles(spider_graph())
    for well, (beside_well, beside_sibling) in EXPECTED.items():
        r = roles[well]
        assert r.sibling == well ^ 1  # wells 0-1, 2-3, 4-5 share a patch
        assert r.junction == 6 + well // 2
        assert r.trunk == 6 + well // 2
        assert r.beside_well == beside_well
        assert r.beside_sibling == beside_sibling


def test_a_leaf_arm_not_carrying_its_wells_id_is_refused():
    graph = spider_graph()
    graph.edges[0, 6]["edge_id"] = 1
    graph.edges[1, 6]["edge_id"] = 0
    with pytest.raises(ValueError, match="does not carry its id"):
        track_roles(graph)


def test_a_trunk_arm_not_carrying_its_patchs_id_is_refused():
    """Arm 7 is patch 2's trunk (wells 2, 3) and arm 8 patch 3's (wells 4,
    5); a graph with the two exchanged would place patch 2's trunk where
    patch 3's leaves are."""
    graph = spider_graph()
    graph.edges[7, 9]["edge_id"] = 8
    graph.edges[8, 9]["edge_id"] = 7
    with pytest.raises(
        ValueError,
        match=r"2 trunk arms do not carry the id of their wells' patch; the "
        r"first: arm 8, joining wells \[2, 3\] to the center",
    ):
        track_roles(graph)


def test_the_patch_just_left_takes_the_upper_left_whichever_side_it_is_on():
    _, roles = track_roles(spider_graph())
    # at well 0: patch 3 is next to the well, patch 2 next to its other well;
    # before the first switch (-1) the patch next to the well takes the place
    arms, beside = arms_by_role(np.array([0, 0, 0]), np.array([3, 2, -1]), roles)
    assert arms.tolist() == [
        [6, 0, 1, 8, 5, 4, 7, 2, 3],
        [6, 0, 1, 7, 2, 3, 8, 5, 4],
        [6, 0, 1, 8, 5, 4, 7, 2, 3],
    ]
    assert beside.tolist() == [True, False, True]
    with pytest.raises(ValueError, match="its own patch"):
        arms_by_role(np.array([0]), np.array([1]), roles)


def test_the_strict_frame_is_a_mirror_of_the_track_whatever_was_left():
    """In the strict frame the upper left is the patch next to the current
    well, for an event that came from it and one that came from the other
    side; the visit counts follow their arms."""
    _, roles = track_roles(spider_graph())
    arms, beside = arms_by_role(np.array([0, 0]), np.array([3, 2]), roles)
    events = pd.DataFrame(
        {
            "animal": "a", "epoch_id": "e", "is_swr": False, "left_patch": [3, 2],
            "left_patch_beside_well": beside,
            **{f"arm_{role}": arms[:, j] for j, role in enumerate(ROLES)},
            # the visits since each other leaf arm's well, by its arm id
            **{f"since_{role}": arms[:, ROLES.index(role)] + 10
               for role in ("leaf_sibling", "leaf_left_near", "leaf_left_far",
                            "leaf_third_near", "leaf_third_far")},
        }
    )  # fmt: skip
    content = np.arange(2 * 9, dtype=np.float32).reshape(2, 9, 1)
    data = map_events(events, content, np.zeros((2, 2)))
    history = frame_view(data, "history")
    strict = frame_view(data, "strict")
    assert history.arm_of_role[:, ROLES.index("trunk_left")].tolist() == [8, 7]
    assert strict.arm_of_role.tolist() == [[6, 0, 1, 8, 5, 4, 7, 2, 3]] * 2
    # the content moves with its arm: the second event's patch 3 content
    # (its third patch by history) is drawn at the upper left
    assert strict.content[1, :, 0].tolist() == [9, 10, 11, 15, 16, 17, 12, 13, 14]
    assert strict.since.tolist() == [[11, 15, 14, 12, 13]] * 2
    # the strict frame's cases: the side each event came from
    assert [case[2].tolist() for case in strict.cases] == [[True, False], [False, True]]


def test_the_strict_frame_exchanges_the_other_patches_only_where_the_side_differs():
    # a patch just left next to the current well, one next to the other well,
    # and no patch just left
    roles = strict_roles(np.array([True, True, False]), np.array([True, False, False]))
    same = list(range(9))
    assert roles.tolist() == [same, [0, 1, 2, 6, 7, 8, 3, 4, 5], same]


def test_visits_since_a_well_was_visited_count_from_the_visit_before():
    since = visits_since_well_visit(np.array([0, 1, 0, 2, 0]))
    assert since[:, :3].tolist() == [
        [-1, -1, -1],  # nothing visited yet
        [1, -1, -1],  # well 0 the visit just before
        [2, 1, -1],
        [1, 2, -1],
        [2, 3, 1],
    ]
    assert (since[:, 3:] == -1).all()  # wells 3 to 5 never visited


def test_the_visits_around_a_patch_switch():
    history = visit_history(
        np.array([0, 1, 2, 3, 0, 4, 5]), np.array([1, 1, 2, 2, 1, 3, 3])
    )
    assert history["left_patch"].tolist() == [-1, -1, 1, 1, 2, 1, 1]
    assert history["visits_since_patch_switch"].tolist() == [0, 1, 0, 1, 0, 0, 1]
    # the epoch's last patch has no next switch: -1, not a count to its end
    assert history["visits_until_patch_switch"].tolist() == [1, 0, 1, 0, 0, -1, -1]
    assert history["next_patch"].tolist() == [2, 2, 1, 1, 3, -1, -1]


def _mass(rows):
    return pd.DataFrame(
        rows, columns=["event_id", "weight", "arm", "place_bin", "n_place_bins"]
    )


def test_a_place_bins_mass_is_spread_over_the_segments_it_covers():
    # event 1: weight 2 in the second of 4 place bins of arm 0, [0.25, 0.5) of
    # the arm, segments 5 to 9 of 20; event 2: weight 1 in the first of 3
    # place bins of arm 7, [0, 1/3): segments 0 to 5 whole, two thirds of 6
    mass = _mass([(1, 2.0, 0, 1, 4), (2, 1.0, 7, 0, 3)])
    arm_of_role = np.array([np.arange(9), np.arange(9)])  # role j is arm j
    content = content_by_role(mass, np.array([1, 2]), arm_of_role)
    assert content.shape == (2, 9, 20) and content.dtype == np.float32
    np.testing.assert_allclose(content[0, 0, 5:10], 0.4, rtol=1e-6)
    assert content[0].sum() == pytest.approx(2.0)
    np.testing.assert_allclose(content[1, 7, :6], 0.15, rtol=1e-6)
    assert content[1, 7, 6] == pytest.approx(0.1)  # (1/3 - 0.30) * 3
    assert content[1].sum() == pytest.approx(1.0)


def test_content_on_a_junction_bin_is_refused():
    mass = _mass([(1, 1.0, 0, 0, 4), (1, 0.5, -1, 0, 1)])
    with pytest.raises(ValueError, match="no arm"):
        content_by_role(mass, np.array([1]), np.array([np.arange(9)]))


@pytest.mark.parametrize(
    ("bad_row", "message"),
    [
        ((2, 1.0, 0, -1, 4), "1 content-mass rows have a place bin outside 0 to n_place_bins - 1"),
        ((2, 1.0, 0, 4, 4), "1 content-mass rows have a place bin outside 0 to n_place_bins - 1"),
        ((2, np.nan, 0, 1, 4), "1 content-mass rows have a weight that is not finite or is negative"),
        ((2, np.inf, 0, 1, 4), "1 content-mass rows have a weight that is not finite or is negative"),
        ((2, -0.5, 0, 1, 4), "1 content-mass rows have a weight that is not finite or is negative"),
    ],
    ids=["place_bin_below", "place_bin_above", "nan_weight", "inf_weight", "negative_weight"],
)  # fmt: skip
def test_a_mass_row_off_its_arm_or_without_a_weight_is_refused(bad_row, message):
    mass = _mass([(1, 1.0, 0, 0, 4), bad_row])
    with pytest.raises(ValueError, match=f"{message}; the first: event 2"):
        content_by_role(mass, np.array([1, 2]), np.array([np.arange(9)] * 2))


def test_two_rows_of_one_event_at_one_place_are_summed():
    """Event 1 has 0.25 and 0.5 time bins in place bin 1 of 4 of arm 0, two
    rows: the place bin's 0.75 is spread over its segments 5 to 9 of 20,
    0.15 each."""
    mass = _mass([(1, 0.25, 0, 1, 4), (1, 0.5, 0, 1, 4)])
    content = content_by_role(mass, np.array([1]), np.array([np.arange(9)]))
    np.testing.assert_allclose(content[0, 0, 5:10], 0.15, rtol=1e-6)
    assert content[0].sum() == pytest.approx(0.75)


def test_the_rows_must_cover_the_events():
    mass = _mass([(1, 1.0, 0, 0, 4)])
    with pytest.raises(ValueError, match="cover exactly"):
        content_by_role(mass, np.array([1, 2]), np.array([np.arange(9)] * 2))


def test_the_spreading_is_the_one_of_the_content_along_the_arms():
    """Summed over an epoch's events, the content per segment is the one
    ``content_density_along_arms`` gives the epoch's content time."""
    rng = np.random.default_rng(0)
    n_bins = {0: 27, 1: 25, 2: 26, 3: 27, 4: 25, 5: 26, 6: 26, 7: 27, 8: 24}
    rows = [
        (
            event,
            float(rng.uniform(0.1, 2.0)),
            arm,
            int(rng.integers(n_bins[arm])),
            n_bins[arm],
        )
        for event in range(5)
        for arm in rng.choice(9, size=4, replace=False).tolist()
    ]
    mass = _mass(rows)
    content = content_by_role(mass, np.arange(5), np.array([np.arange(9)] * 5), 13)
    epoch_share = content.astype(float).sum(axis=0)
    epoch_share /= epoch_share.sum()
    bins = mass.assign(
        animal="a",
        epoch_id="e",
        is_swr=True,
        arm_length_cm=mass["arm"].map(lambda a: 50.0 + a),
    )
    density = content_density_along_arms(bins, 13)["density_per_cm"].loc[True]
    segment_cm = arm_lengths_cm(bins) / 13
    for arm in sorted(mass["arm"].unique()):
        np.testing.assert_allclose(
            epoch_share[arm], density.loc[arm].to_numpy() * segment_cm[arm], rtol=1e-6
        )
    # an arm with no content in the epoch has none in any segment
    assert epoch_share[~np.isin(np.arange(9), mass["arm"])].sum() == 0


def test_content_is_placed_by_the_role_of_its_arm():
    """An event at well 2 (``ARMS_AT_WELL_2``): 1.0 in place bin 2 of 10 of
    arm 2, its own arm (``leaf_current``), and 0.5 in place bin 5 of 10 of
    arm 7, its patch's trunk (``trunk_current``)."""
    mass = _mass([(1, 1.0, 2, 2, 10), (1, 0.5, 7, 5, 10)])
    content = content_by_role(mass, np.array([1]), np.array([ARMS_AT_WELL_2]))[0]
    expected = np.zeros((9, 20))
    expected[ROLES.index("leaf_current"), [4, 5]] = 0.5
    expected[ROLES.index("trunk_current"), [10, 11]] = 0.25
    np.testing.assert_allclose(content, expected, atol=1e-7)


def test_the_animal_is_placed_in_the_frame_of_its_well():
    """At well 0: 10 cm past the well (away from its junction) is u = 10,
    v = 0; 5 cm toward the other well of the patch is v < 0; in the drawn
    frame (0, 0) is the current well's node."""
    positions, roles = track_roles(spider_graph())
    well, junction, sibling = positions[0], positions[6], positions[1]
    out = (well - junction) / np.hypot(*(well - junction))
    toward = (sibling - well) / np.hypot(*(sibling - well))
    head = np.array([well + 10 * out, well + 5 * toward])
    uv = animal_in_well_frame(
        np.array([0.0, 1.0]), head, np.array([0.0, 1.0]), np.array([0.0, 1.0]),
        np.array([0, 0]), positions, roles,
    )  # fmt: skip
    np.testing.assert_allclose(uv[0], [10, 0], atol=1e-9)
    assert uv[1, 1] < 0
    drawn = frame_animal_xy(np.array([[0.0, 0.0], [10.0, 0.0], [0.0, -5.0]]))
    np.testing.assert_allclose(drawn[0], FRAME_NODES["well_current"])
    w, j, s = (
        FRAME_NODES[k] for k in ("well_current", "junction_current", "well_sibling")
    )
    assert np.hypot(*(drawn[1] - j)) == pytest.approx(np.hypot(*(w - j)) + 10)
    assert np.hypot(*(drawn[2] - s)) < np.hypot(*(w - s))


@pytest.mark.parametrize("well", range(6))
def test_the_cross_arm_axis_points_away_from_the_other_well_at_every_well(well):
    """At each well, whichever side of its arm the other well of its patch
    lies on: 10 cm past the well is u = 10, v = 0; 5 cm straight toward the
    other well is u = 5 cos(a), v = -5 sin(a), and 5 cm straight away from it
    u = -5 cos(a), v = +5 sin(a), where a is the angle between the arm
    (junction to well) and the line from the well to its other well. In the
    drawn frame, a point toward the other well is nearer the drawn other well
    than the drawn current well is, and a point away from it farther."""
    positions, roles = track_roles(spider_graph())
    r = roles[well]
    w, j, s = positions[well], positions[r.junction], positions[r.sibling]
    out = (w - j) / np.hypot(*(w - j))
    toward = (s - w) / np.hypot(*(s - w))
    cos_a = out @ toward
    sin_a = np.sqrt(1 - cos_a**2)
    head = np.array([w + 10 * out, w + 5 * toward, w - 5 * toward])
    t = np.arange(3.0)
    uv = animal_in_well_frame(t, head, t, t, np.full(3, well), positions, roles)
    expected = [[10, 0], [5 * cos_a, -5 * sin_a], [-5 * cos_a, 5 * sin_a]]
    np.testing.assert_allclose(uv, expected, atol=1e-9)
    assert sin_a > 0.1  # the other well is well off the arm's line
    drawn = frame_animal_xy(uv)
    dw, ds = FRAME_NODES["well_current"], FRAME_NODES["well_sibling"]
    assert np.hypot(*(drawn[1] - ds)) < np.hypot(*(dw - ds))
    assert np.hypot(*(drawn[2] - ds)) > np.hypot(*(dw - ds))
    # past the well: farther from the drawn junction than the drawn well
    dj = FRAME_NODES["junction_current"]
    assert np.hypot(*(drawn[0] - dj)) == pytest.approx(np.hypot(*(dw - dj)) + 10)


def _turned(graph, matrix):
    graph = graph.copy()
    for node, xy in graph.nodes(data="pos"):
        graph.nodes[node]["pos"] = tuple(matrix @ np.asarray(xy))
    return graph


@pytest.mark.parametrize(
    "matrix",
    [
        np.array([[np.cos(1.1), -np.sin(1.1)], [np.sin(1.1), np.cos(1.1)]]),
        np.array([[-1.0, 0.0], [0.0, 1.0]]),
    ],
    ids=["rotated", "mirrored"],
)
def test_the_roles_do_not_depend_on_how_the_track_is_turned(matrix):
    """The roles come from which wells are neighbors around the track, which
    a rotation or a mirror image of the track does not change."""
    _, roles = track_roles(_turned(spider_graph(), matrix))
    for well, (beside_well, beside_sibling) in EXPECTED.items():
        assert roles[well].beside_well == beside_well
        assert roles[well].beside_sibling == beside_sibling
        assert (roles[well].sibling, roles[well].trunk) == (well ^ 1, 6 + well // 2)


#: Each drawn leaf role's well: the second end of its drawn arm.
_DRAWN_WELL = {role: ROLE_ENDS[role][1] for role in ROLES if role.startswith("leaf")}


def _drawn_neighbors(role: str) -> set[str]:
    """The two drawn wells nearest the drawn well of ``role``."""
    gap = {
        other: np.hypot(*(xy - _DRAWN_WELL[role]))
        for other, xy in _DRAWN_WELL.items()
        if other != role
    }
    return set(sorted(gap, key=gap.__getitem__)[:2])


def test_the_drawn_near_wells_are_next_to_the_current_patchs_wells():
    """Around the drawn ring of six wells, the near well of the patch just
    left is next to the current well, the third patch's near well next to the
    other well of the current patch, and the two far wells next to each
    other; a well's two nearest drawn wells are its neighbors around the ring.
    These are the neighbors across patches the strict frame keeps."""
    assert _drawn_neighbors("leaf_current") == {"leaf_sibling", "leaf_left_near"}
    assert _drawn_neighbors("leaf_sibling") == {"leaf_current", "leaf_third_near"}
    assert _drawn_neighbors("leaf_left_near") == {"leaf_current", "leaf_left_far"}
    assert _drawn_neighbors("leaf_left_far") == {"leaf_left_near", "leaf_third_far"}
    assert _drawn_neighbors("leaf_third_far") == {"leaf_left_far", "leaf_third_near"}
    assert _drawn_neighbors("leaf_third_near") == {"leaf_third_far", "leaf_sibling"}
    pairs = {frozenset(pair) for pair in NEIGHBOR_ROLES}
    assert pairs == {
        frozenset(("leaf_current", "leaf_left_near")),
        frozenset(("leaf_left_far", "leaf_third_far")),
        frozenset(("leaf_third_near", "leaf_sibling")),
    }
    for a, b in NEIGHBOR_ROLES:
        assert b in _drawn_neighbors(a) and a in _drawn_neighbors(b)
    # the role indices the strict frame's check reads
    assert [tuple(ROLES.index(r) for r in pair) for pair in NEIGHBOR_ROLES] == [
        (1, 4),
        (5, 8),
        (7, 2),
    ]


def test_each_drawn_arm_runs_from_the_center_outward():
    """A trunk arm is drawn from the center (0, 0) to its patch junction,
    54 cm out; a leaf arm from that junction (its trunk's second end) to its
    well, 95 cm out: the content's segment 0 is at the first end."""
    for patch in ("current", "left", "third"):
        center, junction = ROLE_ENDS[f"trunk_{patch}"]
        np.testing.assert_allclose(center, [0, 0])
        assert np.hypot(*junction) == pytest.approx(54.0)
        leaves = (
            ("leaf_current", "leaf_sibling")
            if patch == "current"
            else (f"leaf_{patch}_near", f"leaf_{patch}_far")
        )
        for leaf in leaves:
            first, well = ROLE_ENDS[leaf]
            np.testing.assert_array_equal(first, junction)
            assert np.hypot(*well) == pytest.approx(95.0)


def _epoch(events_change=None, head_change=None):
    events = epoch_events(on_track=False)
    if events_change is not None:
        events = events_change(events)
    time = np.arange(0.0, 50.0, 0.002)
    head = epoch_head(time)
    if head_change is not None:
        head = head_change(time, head)
    return events, epoch_visits(), spider_graph(), epoch_mass(events), time, head


def test_an_epoch_in_the_frame():
    table, content = epoch_frame(*_epoch())
    assert table["event_id"].tolist() == list(range(1, 9))
    # the last visit of the ports 0, 1, 2, 3, 0: at well 0, patch 2 just left
    last = table.iloc[-1]
    assert (last["well"], last["left_patch"]) == (0, 2)
    assert not last["left_patch_beside_well"]
    # sibling (well 1) 3, left near (well 2) 2, left far (well 3) 1, third -1
    assert [last[f"since_{leaf}"] for leaf in OTHER_LEAF_ROLES] == [3, 2, 1, -1, -1]
    assert table["visits_until_patch_switch"].tolist() == [0, 0, 1, 1, 0, 0, -1, -1]
    assert table["visit_rewarded"].tolist() == [False, False, True, True] * 2
    # 1.5 and 3 s after arrival, after a pump at 1 s
    assert table["after_reward"].tolist() == table["visit_rewarded"].tolist()
    # each event's 51 samples (0.1 s on the 2 ms grid), 34 on its own arm
    np.testing.assert_allclose(content.sum(axis=(1, 2)), 51, rtol=1e-6)
    np.testing.assert_allclose(table["content_time_bins"], 51, rtol=1e-6)
    np.testing.assert_allclose(
        content[:, ROLES.index("leaf_current")].sum(axis=1), 34, rtol=1e-6
    )


def test_the_frame_is_in_start_order_whatever_the_order_of_the_input():
    """The events given in another row order: the rows come out in start
    order, and each event has the same row, content and position as when
    given in start order."""
    sorted_table, sorted_content = epoch_frame(*_epoch())
    order = [5, 2, 7, 0, 3, 6, 1, 4]
    table, content = epoch_frame(
        *_epoch(lambda events: events.iloc[order].reset_index(drop=True))
    )
    assert table["event_start_s"].is_monotonic_increasing
    assert table["event_id"].tolist() == list(range(1, 9))
    by_id = table.set_index("event_id")
    pd.testing.assert_frame_equal(by_id, sorted_table.set_index("event_id"))
    for row, event_id in enumerate(table["event_id"]):
        expected = sorted_table.index[sorted_table["event_id"] == event_id][0]
        np.testing.assert_array_equal(content[row], sorted_content[expected])


def _starting_at(start):
    """Event 1 moved to start at ``start`` and last 0.1 s."""

    def change(events):
        events = events.copy()
        events.loc[0, ["event_start_s", "event_end_s"]] = start, start + 0.1
        return events

    return change


def test_an_event_starting_at_a_visits_first_poke_in_is_in_that_visit():
    """Visit 1 (well 1) runs from 10 s, its first poke-in, included."""
    table, _ = epoch_frame(*_epoch(_starting_at(10.0)))
    first = table[table["event_id"] == 1].iloc[0]
    assert (first["well"], first["well_visit_id"]) == (1, 1)


def test_an_event_starting_at_a_visits_final_poke_out_is_refused():
    """Visit 1 ends at 18 s, its final poke-out, not included; the next
    visit starts at 20 s, so an event starting at 18 s is in no visit."""
    with pytest.raises(
        ValueError, match="1 events do not start inside a visit; the first: event 1"
    ):
        epoch_frame(*_epoch(_starting_at(18.0)))


def test_the_animals_mark_is_its_mean_head_position_over_the_event():
    """Over event 1 (11.5 to 11.6 s, at well 1) the head is 4 cm past the
    well until 11.55 s and 10 cm past it after, with its last 5 samples
    missing: u is the mean over the known samples, (4 n_early + 10 n_late) /
    (n_early + n_late), and v is 0."""
    positions, roles = track_roles(spider_graph())
    w, j = positions[1], positions[roles[1].junction]
    out = (w - j) / np.hypot(*(w - j))
    counts = {}

    def moving(time, head):
        head = head.copy()
        during = np.flatnonzero((time >= 11.5) & (time <= 11.6))
        early = during[time[during] < 11.55]
        late = during[time[during] >= 11.55]
        head[early] = w + 4 * out
        head[late] = w + 10 * out
        head[late[-5:]] = np.nan
        counts["early"], counts["late"] = early.size, late.size - 5
        return head

    table, _ = epoch_frame(*_epoch(head_change=moving))
    first = table[table["event_id"] == 1].iloc[0]
    expected = (4 * counts["early"] + 10 * counts["late"]) / sum(counts.values())
    assert counts["early"] > 0 and counts["late"] > 0
    assert first["animal_u_cm"] == pytest.approx(expected)
    assert first["animal_v_cm"] == pytest.approx(0.0, abs=1e-9)


def _set(column, value):
    def change(events):
        events = events.copy()
        events.loc[0, column] = value
        return events

    return change


def _no_head_over_event_3(time, head):
    # event 3 is 21.5 to 21.6 s
    return np.where(((time >= 21.4) & (time <= 21.7))[:, None], np.nan, head)


@pytest.mark.filterwarnings("ignore:Mean of empty slice:RuntimeWarning")
@pytest.mark.parametrize(
    ("events_change", "head_change", "message"),
    [
        (_set("event_start_s", 9.0), None, "1 events do not start inside a visit; the first: event 1"),
        (_set("occupancy_well_arm", 0), None, "1 events have a current arm that is not their visit's well"),
        (_set("well_visit_id", 2), None, "1 events have a well_visit_id that is not the visit"),
        (_set("is_rewarded_outcome", 1.0), None, "1 events have an outcome that disagrees"),
        (None, _no_head_over_event_3, "1 events have no finite head position.*the first: event 3"),
    ],
    ids=["outside_a_visit", "arm_not_the_wells", "visit_id", "outcome", "head_position"],
)  # fmt: skip
def test_an_epoch_that_breaks_a_rule_is_refused(events_change, head_change, message):
    with pytest.raises(ValueError, match=message):
        epoch_frame(*_epoch(events_change, head_change))


def _scaled_content(factor):
    """The epoch with event 1's content time bins multiplied by ``factor``."""
    events, visits, graph, mass, time, head = _epoch()
    mass.loc[mass["event_id"] == 1, "weight"] *= factor
    return events, visits, graph, mass, time, head


def test_an_events_content_must_be_one_time_bin_per_decode_sample():
    """Event 1 runs over 51 decode samples: content of 3 x 51 time bins is
    refused; a relative difference of 1e-6, below the float32 rounding of the
    stored weights summed over an event, is not."""
    with pytest.raises(
        ValueError,
        match="1 events have content of other than one time bin per decode "
        "sample; the first: event 1",
    ):
        epoch_frame(*_scaled_content(3.0))
    table, _ = epoch_frame(*_scaled_content(1 + 1e-6))
    assert len(table) == 8


def test_another_wells_count_of_zero_is_refused(monkeypatch):
    """``visits_since_well_visit`` cannot give another well 0 (the current
    visit is not counted); the check guards the lookup by arm."""
    monkeypatch.setattr(
        map_frame,
        "visits_since_well_visit",
        lambda port: np.zeros((len(port), 6), int),
    )
    with pytest.raises(ValueError, match="8 events have leaf_sibling's visits since"):
        epoch_frame(*_epoch())
