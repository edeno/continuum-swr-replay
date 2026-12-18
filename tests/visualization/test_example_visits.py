"""Figure 6a's example visit: the rule that chooses it
(``example_visits.visit_criteria``, ``event_clarity``, ``event_near_animal``,
``choose_example_visits``) on hand-made events and decodes, the events read
from content cohort rows (``visit_events``), the places of linearized
positions on the track (``track_positions``) on a hand-made track, and the
visit's drawing (``draw_example_visit``) on made-up rows and a made-up decode
(``tests/support/_example_visits.py``)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from dataclasses import replace

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgba

from continuum_swr_replay.analysis.replay_models import content_cohort as cc
from continuum_swr_replay.visualization import example_visits as ev
from continuum_swr_replay.visualization.palettes import COLORS
from tests.support import _covariate_rows as track_support
from tests.support import _example_visits as support

#: A visit that passes criteria a to d: its kinds in order, the arm that
#: holds each event's content, and the gaps between events (s), three short.
PASSING = ("NNSSNNSS", [4, 4, 0, 3, 4, 4, 5, 1], [0.1, 0.1, 1.0, 0.1, 1.0, 1.0, 1.0])


def _events(
    animal, date, visit, kinds, arms, gaps, duration=0.05, epoch="02_r1"
) -> pd.DataFrame:
    """One visit's events of ``kinds`` (S, N) in order, each ``duration``
    long, its content all on its arm of ``arms``, the time from one's end to
    the next's start ``gaps``."""
    starts = np.concatenate([[0.0], np.cumsum(np.add(gaps, duration))])
    shares = np.eye(len(ev.ARMS))[list(arms)]
    return pd.DataFrame(
        {
            "animal": animal,
            "session_date": date,
            "epoch": epoch,
            "visit": visit,
            "event_id": [
                hash((animal, date, epoch, visit, i)) for i in range(len(kinds))
            ],
            "kind": [{"S": "SWR", "N": "No SWR"}[k] for k in kinds],
            "start": 100 * visit + starts,
            "end": 100 * visit + starts + duration,
        }
        | dict(zip(ev.SHARES, shares.T, strict=True))
    )


#: Visits each failing exactly one of criteria a to d: (kinds, arms, gaps).
FAILING = {
    "13 events": (
        PASSING[0] + "NNNNN", PASSING[1] + [4] * 5, PASSING[2] + [1.0] * 5,
    ),
    "2 short gaps": (PASSING[0], PASSING[1], [0.1, 0.1] + [1.0] * 5),
    "1 No SWR repeat": (PASSING[0], [4, 4, 0, 3, 2, 0, 5, 1], PASSING[2]),
    "2 of 5 No SWR repeats": (
        "NNSSNNSSNN", [4, 4, 0, 3, 2, 2, 5, 1, 0, 1], PASSING[2] + [1.0] * 2,
    ),
    "2 of 3 SWR avoid": (PASSING[0], [4, 4, 0, 0, 4, 4, 5, 1], PASSING[2]),
    "1 SWR pair": ("NNSNNS", [4, 4, 0, 4, 4, 3], [0.1, 0.1, 0.1, 1.0, 1.0]),
}  # fmt: skip
#: Which criterion each of :data:`FAILING` fails.
FAILS = {
    "13 events": "events",
    "2 short gaps": "bursts",
    "1 No SWR repeat": "no_swr_repeat",
    "2 of 5 No SWR repeats": "no_swr_repeat",
    "2 of 3 SWR avoid": "swr_avoid",
    "1 SWR pair": "swr_avoid",
}


def test_a_visit_that_shows_the_effects_passes_a_to_d():
    rule = ev.EXAMPLE_VISIT_RULE
    (row,) = ev.visit_criteria(_events("aa", "20200101", 1, *PASSING)).to_dict(
        "records"
    )
    assert row["n_events"] == 8 and row["n_swr"] == row["n_no_swr"] == 4
    assert row["n_short_gaps"] == 3
    assert (row["n_repeats"], row["n_repeat_pairs"]) == (3, 3)
    assert (row["n_avoids"], row["n_avoid_pairs"]) == (3, 3)
    assert all(row[c] for c in ev.CRITERIA)
    assert (rule.min_short_gaps, rule.short_gap_s) == (3, 0.15)
    assert (rule.min_repeats, rule.repeat_overlap) == (2, 0.5)
    assert (rule.min_avoid_share, rule.avoid_overlap) == (0.8, 0.1)


@pytest.mark.parametrize("name", FAILING)
def test_a_visit_fails_exactly_its_one_criterion(name):
    (row,) = ev.visit_criteria(_events("aa", "20200101", 1, *FAILING[name])).to_dict(
        "records"
    )
    assert {c for c in ev.CRITERIA if not row[c]} == {FAILS[name]}


def test_criterion_a_counts_the_events_and_each_kind():
    """5 events, and 6 with one SWR event, fail a; 6 and 12 pass it."""
    visits = pd.concat(
        [
            _events("aa", "20200101", 1, "NNSSN", [0] * 5, [1.0] * 4),
            _events("aa", "20200101", 2, "NNNNNS", [0] * 6, [1.0] * 5),
            _events("aa", "20200101", 3, "NNNNSS", [0] * 6, [1.0] * 5),
            _events("aa", "20200101", 4, "NS" * 6, [0] * 12, [1.0] * 11),
        ]
    )
    table = ev.visit_criteria(visits)
    assert table["events"].tolist() == [False, False, True, True]


def test_a_shared_content_is_the_sum_over_arms_of_the_shares_products():
    """A No SWR event with half its content on the previous one's arm
    repeats it (0.5, the least that does); of the SWR events, the second
    avoids the first (no arm shared), and the third, with 0.1 of its content
    on the second's arm, does not (avoiding is below 0.1); no event is
    compared with an event of the other kind."""
    events = _events("aa", "20200101", 1, "SNNSS", [3, 4, 4, 0, 0], [0.1] * 4)
    shares = events[list(ev.SHARES)].to_numpy()
    shares[2] = 0.0
    shares[2, [4, 5]] = 0.5
    shares[4] = 0.0
    shares[4, [0, 2]] = [0.1, 0.9]
    events[list(ev.SHARES)] = shares
    (row,) = ev.visit_criteria(events).to_dict("records")
    assert (row["n_repeats"], row["n_repeat_pairs"]) == (1, 1)
    assert (row["n_avoids"], row["n_avoid_pairs"]) == (1, 2)


def _decoder(blurred=(), near=()):
    """A ``decode_of`` of made-up decodes on the made-up track
    (``tests/support/_covariate_rows.py``), 2 cm bins over each visit's
    events, the animal at well 1 (180 cm): each time bin all its probability
    on one bin far from the animal (301 cm, on arm 2), but over the events
    of ``blurred`` (by ``event_id``) spread evenly over the track (clarity
    41/300), and over those of ``near`` on the animal's bin (179 cm); and
    the visits it was called with."""
    called = []

    def decode_of(visit):
        called.append(visit.events["visit"].iloc[0])
        events = visit.events
        time = np.arange(events["start"].min(), events["end"].max() + 0.002, 0.002)
        position = np.arange(1.0, 600.0, 2.0)
        probability = np.zeros((len(time), len(position)))
        probability[:, 150] = 1.0
        for event in events.itertuples():
            inside = (time >= event.start) & (time <= event.end)
            if event.event_id in blurred:
                probability[inside] = 1 / len(position)
            if event.event_id in near:
                probability[inside] = 0.0
                probability[inside, 89] = 1.0
        return ev.VisitDecode(
            time,
            position,
            probability,
            pd.Series(support.ANIMAL_CM, index=time),
            track_support.track_graph(),
            track_support.EDGE_ORDER,
            track_support.SPACING_CM,
        )

    return decode_of, called


def test_clarity_is_the_share_of_probability_near_each_bin_s_peak():
    """Two time bins on bins 10 cm apart: the first's peak at 0 cm holds 0.8
    within 20 cm (0, 10 and 20 cm) of its 1.0; the second's at 40 cm all of
    its 0.5, its first bin NaN (off the track). A ratio of the sums, 1.3 /
    1.5, not the mean of the bins' shares (0.9)."""
    position = np.arange(0.0, 60.0, 10.0)
    probability = np.array(
        [
            [0.5, 0.2, 0.1, 0.0, 0.0, 0.2],
            [np.nan, 0.0, 0.0, 0.05, 0.3, 0.15],
        ]
    )
    assert ev.event_clarity(probability, position, 20.0) == pytest.approx(1.3 / 1.5)
    assert ev.event_clarity(probability, position, 9.0) == pytest.approx(0.8 / 1.5)
    assert np.isnan(ev.event_clarity(np.zeros((2, 6)), position, 20.0))


def test_near_animal_is_the_share_of_the_mean_probability_near_its_place():
    """Four bins, the animal at (0, 0): the first at 10 cm, the second at 40
    cm, the third without a place (its probability left out), the fourth at
    30 cm (near: at most 30 cm). Two time bins, the mean (0.3, 0.2, 0.4,
    0.1): (0.3 + 0.1) / 0.6 near; a NaN counts as 0."""
    places = np.array([(10.0, 0.0), (0.0, 40.0), (np.nan, np.nan), (0.0, -30.0)])
    probability = np.array([[0.6, 0.0, 0.4, np.nan], [0.0, 0.4, 0.4, 0.2]])
    near = ev.event_near_animal(probability, places, np.zeros(2), 30.0)
    assert near == pytest.approx(0.4 / 0.6)
    assert np.isnan(ev.event_near_animal(probability, places, np.full(2, np.nan), 30.0))


def _passing_visits():
    """Four visits that pass a to d, of three animals: aa's of 10 and 8
    events, bb's of 8 and cc's of 6."""
    ten = ("NNSSNNSSNN", [4, 4, 0, 3, 4, 4, 5, 1, 4, 4], PASSING[2] + [1.0] * 2)
    six = ("NNSSNS", [4, 4, 0, 3, 4, 5], [0.1, 0.1, 0.1, 1.0, 1.0])
    return pd.concat(
        [
            _events("aa", "20200102", 1, *ten),
            _events("aa", "20200101", 2, *PASSING),
            _events("bb", "20200101", 3, *PASSING),
            _events("cc", "20200101", 4, *six),
        ]
    )


def test_the_rule_draws_the_best_animal_s_best_visit():
    """Of the visits that pass, aa's of 10 events is drawn; the decode is
    read once for each visit that passes a to d, and not for one that fails
    them (dd's, of one SWR pair); the drawn decode is the one
    read, and the record names the counts and the visit's values."""
    events = pd.concat(
        [_passing_visits(), _events("dd", "20200101", 5, *FAILING["1 SWR pair"])]
    )
    decode_of, called = _decoder()
    visits, record = ev.choose_example_visits(events, decode_of)
    ((visit, decode),) = visits
    assert ev.EXAMPLE_VISIT_RULE.n_visits == 1
    assert (visit.events["animal"].iloc[0], visit.events["visit"].iloc[0]) == ("aa", 1)
    assert sorted(called) == [1, 2, 3, 4]
    assert decode.time[0] == visit.events["start"].min()
    assert {k: record[k] for k in record if k.startswith("n_")} == {
        "n_visits": 5,
        "n_after_a": 5,
        "n_after_b": 5,
        "n_after_c": 5,
        "n_after_d": 4,
        "n_after_e": 4,
        "n_after_f": 4,
    }
    assert record["animals_after_f"] == ["aa", "bb", "cc"]
    (drawn,) = record["visits"]
    assert drawn["visit"] == 1
    assert drawn["event_ids"] == [int(e) for e in visit.events["event_id"]]
    assert drawn["event_clarity"] == [1.0] * 10
    assert drawn["near_animal"] == [0.0] * 10
    assert (drawn["n_repeats"], drawn["n_repeat_pairs"]) == (5, 5)
    assert (drawn["n_avoids"], drawn["n_avoid_pairs"]) == (3, 3)
    assert drawn["n_short_gaps"] == 3
    assert record["rule"] == ev.EXAMPLE_VISIT_RULE.criteria()


def test_visits_of_as_many_events_rank_by_the_earliest_session_then_visit():
    """Three visits of 8 events: the earlier day's first, then of one
    session the earlier visit."""
    events = pd.concat(
        [
            _events("aa", "20200102", 1, *PASSING),
            _events("aa", "20200101", 3, *PASSING, epoch="04_r2"),
            _events("aa", "20200101", 2, *PASSING, epoch="04_r2"),
        ]
    )
    visits, _ = ev.choose_example_visits(events, _decoder()[0])
    assert visits[0][0].events["visit"].iloc[0] == 2


def test_with_more_visits_each_is_another_animal_s():
    """Asked for two, the rule draws bb's best second, not aa's second."""
    rule = replace(ev.EXAMPLE_VISIT_RULE, n_visits=2)
    visits, record = ev.choose_example_visits(_passing_visits(), _decoder()[0], rule)
    assert [v.events["animal"].iloc[0] for v, _ in visits] == ["aa", "bb"]
    assert [v["visit"] for v in record["visits"]] == [1, 3]
    assert record["rule"] == rule.criteria()


def test_an_unclear_event_drops_the_visit():
    """aa's best visit with one event blurred: aa's second is drawn."""
    events = _passing_visits()
    blurred = {events["event_id"].iloc[9]}
    visits, record = ev.choose_example_visits(events, _decoder(blurred)[0])
    assert visits[0][0].events["visit"].iloc[0] == 2
    assert (record["n_after_d"], record["n_after_e"], record["n_after_f"]) == (4, 3, 3)


def test_an_event_decoded_at_the_animal_drops_the_visit():
    """aa's best visit with one event decoded on the animal's bin (all its
    probability within 30 cm of the animal), clear: aa's second is drawn."""
    events = _passing_visits()
    near = {events["event_id"].iloc[0]}
    visits, record = ev.choose_example_visits(events, _decoder(near=near)[0])
    assert visits[0][0].events["visit"].iloc[0] == 2
    assert (record["n_after_e"], record["n_after_f"]) == (4, 3)


def test_too_few_animals_with_a_visit_is_refused_with_the_rule():
    """With aa's visits decoded at the animal, only bb and cc have a visit
    that passes; asked for three, the rule refuses."""
    events = _passing_visits()
    near = set(events.loc[events["animal"] == "aa", "event_id"])
    rule = replace(ev.EXAMPLE_VISIT_RULE, n_visits=3)
    with pytest.raises(
        ValueError, match="2 animals have a visit that meets the rule"
    ) as error:
        ev.choose_example_visits(events, _decoder(near=near)[0], rule)
    assert "every event decoded away from the animal: at most 0.15" in str(error.value)


def test_visit_events_reads_each_event_once_with_its_visit():
    events = ev.visit_events(support.cohort_rows())
    assert len(events) == len(support.EVENTS)
    assert events["kind"].tolist() == [e[0] for e in support.EVENTS]
    np.testing.assert_allclose(
        events["start"], [support.ARRIVAL_S + e[1] for e in support.EVENTS]
    )
    np.testing.assert_allclose(events["arrival"], support.ARRIVAL_S)
    np.testing.assert_allclose(events["visit_end"], support.ARRIVAL_S + support.VISIT_S)
    assert (events["visit"] == 7).all()
    shares = events[list(ev.SHARES)].to_numpy()
    np.testing.assert_allclose(shares.sum(axis=1), 1.0)
    assert shares[:-1].argmax(axis=1).tolist() == [e[3] for e in support.EVENTS[:-1]]
    np.testing.assert_allclose(shares[-1, 6:], 1 / 3)


def test_visit_events_refuses_an_event_without_a_row_on_each_arm():
    swr, no_swr = support.cohort_rows()
    (key,) = swr
    rows = swr[key]
    rows = rows.drop(rows.index[(rows[cc.ARM] == 4) & (rows[cc.UNIT] == 102)])
    with pytest.raises(ValueError, match="one row on each arm"):
        ev.visit_events([{key: rows}, no_swr])


def test_visit_events_refuses_an_event_of_two_kinds():
    swr, no_swr = support.cohort_rows()
    (key,) = swr
    rows = swr[key].copy()
    rows.loc[rows[cc.ARM] == 4, cc.KIND] = "No SWR"
    with pytest.raises(ValueError, match="two kinds"):
        ev.visit_events([{key: rows}, no_swr])


#: The hand-made track's arms, in their linear order.
HAND_ORDER = [(0, 1), (1, 2), (3, 1)]


def _hand_track():
    """Three arms laid end to end with 5 cm gaps: (0, 1) from 0 to 10 cm,
    (1, 2) from 15 to 35 cm, and (3, 1), run from node 3 to node 1, from 40
    to 70 cm; each arm's ``distance`` is its nodes' distance apart."""
    graph = nx.Graph()
    pos = {0: (0.0, 0.0), 1: (10.0, 0.0), 2: (10.0, 20.0), 3: (10.0, -30.0)}
    for (u, v), arm in zip(HAND_ORDER, [6, 2, 3], strict=True):
        graph.add_edge(
            u, v, distance=float(np.hypot(*np.subtract(pos[u], pos[v]))), edge_id=arm
        )
    nx.set_node_attributes(graph, pos, "pos")
    return graph


def test_track_positions_place_each_arm_s_positions_between_its_nodes():
    """The hand-made track (:func:`_hand_track`)."""
    graph = _hand_track()
    linear = [4.0, 0.0, 10.0, 12.0, 15.0, 25.0, 50.0, 70.0, 75.0, -1.0]
    xy, arm = ev.track_positions(linear, graph, [(0, 1), (1, 2), (3, 1)], 5.0)
    expected = [
        (4.0, 0.0),  # on the first arm
        (0.0, 0.0),  # at node 0, its start
        (10.0, 0.0),  # at node 1, its end
        (np.nan, np.nan),  # in the gap
        (10.0, 0.0),  # at node 1 again, the second arm's start
        (10.0, 10.0),  # half along the second arm
        (10.0, -20.0),  # a third along the third, from node 3
        (10.0, 0.0),  # at node 1, the third arm's end
        (np.nan, np.nan),  # past the last arm
        (np.nan, np.nan),  # before the first
    ]
    np.testing.assert_allclose(xy, expected)
    assert arm.tolist() == [6, 6, 6, -1, 2, 2, 3, 3, -1, -1]
    # one gap per pair of arms, 1 then 5 cm: the second arm from 11 to 31 cm
    _, per_gap = ev.track_positions(
        [12.0, 33.0], graph, [(0, 1), (1, 2), (3, 1)], [1.0, 5.0]
    )
    assert per_gap.tolist() == [2, -1]


def test_the_animal_takes_the_nearest_place_on_the_track():
    """The animal is always on the track: with ``nearest``, a position at
    the last arm's end, a hair beyond it (the linearization's rounding put
    an animal at a well 1e-13 cm past the arm's summed end), at the first
    arm's start and a hair before it are placed at the nodes there; a
    position in a gap takes the nearer arm's end; without ``nearest`` a
    position in a gap or past the ends has no place, as a decode bin."""
    graph = _hand_track()
    linear = [70.0, 70.0 + 1e-9, 0.0, -1e-9, 11.0, 14.0]
    xy, arm = ev.track_positions(linear, graph, HAND_ORDER, 5.0, nearest=True)
    np.testing.assert_allclose(
        xy, [(10.0, 0.0), (10.0, 0.0), (0.0, 0.0), (0.0, 0.0), (10.0, 0.0), (10.0, 0.0)]
    )
    assert arm.tolist() == [3, 3, 6, 6, 6, 2]
    _, strict_arm = ev.track_positions(linear, graph, HAND_ORDER, 5.0)
    assert strict_arm.tolist() == [3, -1, 6, -1, -1, -1]


def test_the_animal_s_dot_is_drawn_a_hair_past_the_track_s_end():
    """The animal at the last well, its linear position a hair past the
    last arm's summed end: its dot is drawn at that well."""
    ((visit, decode),) = support.example_visits()
    end = 8 * (track_support.ARM_CM + track_support.SPACING_CM) + track_support.ARM_CM
    at_end = replace(
        decode,
        linear_position=pd.Series(end + 1e-9, index=decode.linear_position.index),
    )
    with matplotlib.rc_context():
        fig, ax = plt.subplots()
        ev.draw_event_on_track(ax, next(visit.events.itertuples()), at_end)
    (animal,) = [line for line in ax.lines if line.get_gid() == "animal"]
    well = at_end.edge_order[-1][1]
    assert (animal.get_xdata()[0], animal.get_ydata()[0]) == pytest.approx(
        at_end.track_graph.nodes[well]["pos"]
    )
    plt.close(fig)


@pytest.fixture(scope="module")
def drawn():
    """The visit drawn in a band of the figure's width and height."""
    ((visit, decode),) = support.example_visits()
    with matplotlib.rc_context():
        matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        height = ev.VISIT_ROW_IN + 1.0
        fig = plt.figure(figsize=(7.0, height))
        ax = fig.add_axes(
            (0.6 / 7.0, 0.5 / height, 6.3 / 7.0, ev.VISIT_ROW_IN / height)
        )
        axes = ev.draw_example_visit(ax, visit, decode)
        fig.canvas.draw()
        yield fig, ax, visit, decode, axes
    plt.close(fig)


def test_the_strip_draws_every_event_of_the_visit_as_a_block(drawn):
    _, _, visit, _, (strip, *_) = drawn
    events = ev.visit_events(support.cohort_rows())
    assert list(visit.events["event_id"]) == list(events["event_id"])
    blocks = [p for p in strip.patches if p.get_gid().endswith(" event")]
    assert len(blocks) == len(support.EVENTS)
    for block, (kind, start, end, _) in zip(blocks, support.EVENTS, strict=True):
        assert block.get_gid() == f"{kind} event"
        assert block.get_x() == pytest.approx(start)
        assert block.get_x() + block.get_width() == pytest.approx(end)
        assert to_rgba(block.get_facecolor()) == to_rgba(COLORS[kind])
    assert strip.get_xlim() == (0, pytest.approx(support.VISIT_S))
    # the ground a patch over the whole visit, under the blocks (an axes
    # face color would be lost in the figure's transparent save)
    (ground,) = [p for p in strip.patches if p.get_gid() == "visit"]
    assert (ground.get_x(), ground.get_width()) == (0, pytest.approx(support.VISIT_S))
    assert ground.get_zorder() < min(b.get_zorder() for b in blocks)
    assert strip.xaxis.get_ticks_position() == "top"
    assert not [p for p in strip.patches if p.get_gid() == "run"]


def test_every_event_has_a_track_in_order_evenly_spaced(drawn):
    fig, ax, visit, decode, (_, *tracks) = drawn
    assert len(tracks) == len(support.EVENTS)
    centers = np.array(
        [t.get_position().x0 + t.get_position().width / 2 for t in tracks]
    )
    np.testing.assert_allclose(np.diff(centers), np.diff(centers)[0])
    renderer = fig.canvas.get_renderer()
    boxes = [t.get_window_extent(renderer) for t in tracks]
    assert all(a.x1 <= b.x0 for a, b in zip(boxes[:-1], boxes[1:], strict=True))
    graph = decode.track_graph
    for track, event in zip(tracks, visit.events.itertuples(), strict=True):
        (arms,) = [c for c in track.collections if c.get_gid() == "track"]
        assert len(arms.get_segments()) == len(decode.edge_order)
        (dots,) = [c for c in track.collections if c.get_gid() == "decode"]
        inside = (decode.time >= event.start) & (decode.time <= event.end)
        mean = decode.probability[inside].mean(axis=0)
        xy, arm = ev.track_positions(
            decode.position, graph, decode.edge_order, decode.edge_spacing
        )
        drawn_bins = (mean >= ev.PROBABILITY_FLOOR) & (arm >= 0)
        offsets = dots.get_offsets()
        assert len(offsets) == drawn_bins.sum() > 0
        # the likeliest bin drawn last, at its place
        np.testing.assert_allclose(
            offsets[-1], xy[np.argmax(np.where(drawn_bins, mean, -1))]
        )
        (animal,) = [line for line in track.lines if line.get_gid() == "animal"]
        assert (animal.get_xdata()[0], animal.get_ydata()[0]) == pytest.approx(
            graph.nodes[1]["pos"]
        )


def test_each_track_has_its_kind_s_bar_and_a_leader_from_its_block(drawn):
    fig, ax, visit, _, (strip, *tracks) = drawn
    bars = [p for p in ax.patches if p.get_gid().endswith(" bar")]
    leaders = [line for line in ax.lines if line.get_gid().endswith(" leader")]
    assert len(bars) == len(leaders) == len(support.EVENTS)
    to_figure = ax.transAxes + fig.transFigure.inverted()
    strip_box = strip.get_position()
    arrival = visit.events["arrival"].iloc[0]
    for bar, leader, track, (kind, start, end, _) in zip(
        bars, leaders, tracks, support.EVENTS, strict=True
    ):
        assert bar.get_gid() == f"{kind} bar" and leader.get_gid() == f"{kind} leader"
        assert to_rgba(bar.get_facecolor()) == to_rgba(COLORS[kind])
        assert to_rgba(leader.get_color()) == to_rgba(COLORS[kind])
        points = to_figure.transform(np.column_stack(leader.get_data()))
        # from the block's middle at the strip's bottom ...
        middle = strip_box.x0 + strip_box.width * ((start + end) / 2) / support.VISIT_S
        assert points[0] == pytest.approx((middle, strip_box.y0))
        # ... to the middle of the track's top (its inset's, before the
        # equal aspect shrinks it), under its bar
        box = track.get_position(original=True)
        assert points[-1] == pytest.approx((box.x0 + box.width / 2, box.y1))
        (x0, _), (x1, _) = to_figure.transform(bar.get_bbox().get_points())
        assert (x0 + x1) / 2 == pytest.approx(box.x0 + box.width / 2)
    assert arrival == support.ARRIVAL_S


def test_the_key_and_the_animal_s_name_sit_in_the_margin(drawn):
    fig, ax, *_ = drawn
    (key,) = [c for c in ax.child_axes if c.get_gid() == "probability key"]
    assert key.get_position().x1 < ax.get_position().x0
    assert key.get_title(loc="left") == "Decoded\nprobability"
    assert [t.get_text() for t in key.get_xticklabels()] == ["0", "≥0.05"]
    (image,) = key.images
    assert image.get_cmap().name == ev.POSTERIOR_CMAP
    assert image.get_extent()[:2] == [0, ev.POSTERIOR_VMAX]
    (name,) = [t for t in ax.texts if t.get_gid() == "animal name"]
    assert name.get_text() == "animal"
    renderer = fig.canvas.get_renderer()
    left = ax.get_window_extent(renderer).x0
    for box in (key.get_tightbbox(renderer), name.get_window_extent(renderer)):
        assert 0 <= box.x0 and box.x1 < left


def test_nothing_of_the_former_drawing_is_left(drawn):
    fig, ax, *_ = drawn
    gids = {a.get_gid() for a in fig.findobj() if a.get_gid()}
    assert not gids & {"gap", "run", "arms", "animal's well", "share key", "visit name"}
