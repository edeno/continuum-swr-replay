"""Figure 6a's example visit: the rule that chooses it
(``example_visits.example_runs``, ``event_clarity``,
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


def _events(animal, date, visit, kinds, gaps=None, duration=0.05, epoch="02_r1"):
    """One visit's events of ``kinds`` in order, each ``duration`` long, the
    time from one's end to the next's start ``gaps`` (0.1 s by default)."""
    gaps = [0.1] * (len(kinds) - 1) if gaps is None else gaps
    starts = np.concatenate([[0.0], np.cumsum(np.add(gaps, duration))])
    return pd.DataFrame(
        {
            "animal": animal,
            "session_date": date,
            "epoch": epoch,
            "visit": visit,
            "event_id": [hash((animal, date, visit, i)) for i in range(len(kinds))],
            "kind": [{"S": "SWR", "N": "No SWR"}[k] for k in kinds],
            "start": 100 * visit + starts,
            "end": 100 * visit + starts + duration,
        }
    )


def test_a_run_breaks_where_a_gap_is_over_the_rule_s_and_not_at_it():
    rule = ev.EXAMPLE_VISIT_RULE
    events = _events(
        "aa", "20200101", 1, "SNSNSNSN", gaps=[0.1, 0.1, 0.1, 0.5, 0.1, 0.1, 0.6]
    )
    candidates, runs = ev.example_runs(events)
    (run,) = runs
    assert list(run["event_id"]) == list(events["event_id"].iloc[:7])
    assert candidates[["n_events", "n_changes", "n_swr", "n_no_swr"]].iloc[
        0
    ].tolist() == [7, 6, 4, 3]
    assert rule.max_gap_s == 0.5


def test_a_run_needs_its_fewest_events_and_two_of_each_kind():
    events = pd.concat(
        [
            _events("aa", "20200101", 1, "SNNNNNNN"),  # one SWR event
            _events("aa", "20200101", 2, "SNSNS"),  # five events
            _events("aa", "20200101", 3, "SSNNNN"),  # six, two of each
        ]
    )
    candidates, _ = ev.example_runs(events)
    assert candidates["visit"].tolist() == [3]


def test_a_long_run_is_cut_to_its_first_ten_before_it_is_judged():
    """12 events are cut to their first 10, counted and drawn as 10; a run
    whose second SWR event is past the 10th is not a candidate."""
    long = _events("aa", "20200101", 1, "SNNSNNSNNSNN")
    late = _events("aa", "20200101", 2, "SNNNNNNNNNSS")
    candidates, runs = ev.example_runs(pd.concat([long, late]))
    assert candidates["visit"].tolist() == [1]
    assert candidates["n_events"].tolist() == [10]
    assert list(runs[0]["event_id"]) == list(long["event_id"].iloc[:10])


def test_a_visit_of_more_events_than_the_rule_s_has_no_candidate():
    """The same run in a visit of 12 events and in one of 13."""
    rule = ev.EXAMPLE_VISIT_RULE
    assert rule.max_visit_events == 12
    twelve = _events(
        "aa", "20200101", 1, "SNSNSN" + "N" * 6, gaps=[0.1] * 5 + [1.0] * 6
    )
    thirteen = _events(
        "aa", "20200101", 2, "SNSNSN" + "N" * 7, gaps=[0.1] * 5 + [1.0] * 7
    )
    candidates, _ = ev.example_runs(pd.concat([twelve, thirteen]))
    assert candidates["visit"].tolist() == [1]


def test_candidates_rank_by_events_then_changes_then_the_earliest_session():
    events = pd.concat(
        [
            _events("aa", "20200103", 1, "SSNNSSNN"),  # 8 events, 3 changes
            _events("aa", "20200102", 2, "SSNNSSNN"),  # the same, earlier day
            _events("aa", "20200102", 3, "SNSNSNSN", epoch="04_r2"),  # 7 changes
            _events("aa", "20200101", 4, "SSNNSSN"),  # 7 events
            _events("aa", "20200102", 5, "SSNNSSNN"),  # a later visit
        ]
    )
    candidates, runs = ev.example_runs(events)
    assert candidates["visit"].tolist() == [3, 2, 5, 1, 4]
    assert [r["visit"].iloc[0] for r in runs] == [3, 2, 5, 1, 4]


def _decoder(blurred=()):
    """A ``decode_of`` of made-up decodes on 2 cm bins over each visit's
    events: each time bin all its probability on one bin (clarity 1), but
    over the events of ``blurred`` (by ``event_id``), spread evenly over the
    track (clarity 41/300); and the visits it was called with."""
    called = []

    def decode_of(visit):
        called.append(visit.visit["visit"].iloc[0])
        events = visit.visit
        time = np.arange(events["start"].min(), events["end"].max() + 0.002, 0.002)
        position = np.arange(1.0, 600.0, 2.0)
        probability = np.zeros((len(time), len(position)))
        probability[:, 150] = 1.0
        for event in events.itertuples():
            if event.event_id in blurred:
                inside = (time >= event.start) & (time <= event.end)
                probability[inside] = 1 / len(position)
        return ev.VisitDecode(
            time, position, probability, pd.Series(dtype=float), None, (), 15.0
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


def _clear_events():
    return pd.concat(
        [
            _events("aa", "20200101", 1, "SNSNSNSNSN"),
            _events("aa", "20200101", 2, "SNSNSNSNS"),
            _events("bb", "20200101", 3, "SSNNSSNN"),
            _events("cc", "20200101", 4, "SSNNNN"),
        ]
    )


def test_the_rule_draws_the_best_animal_s_best_visit():
    """aa holds the two best runs; the rule draws one visit, aa's best.
    Each candidate's decode is read once, and the drawn decode is the one
    read."""
    events = _clear_events()
    decode_of, called = _decoder()
    visits, record = ev.choose_example_visits(events, decode_of)
    ((visit, decode),) = visits
    assert ev.EXAMPLE_VISIT_RULE.n_visits == 1
    assert (visit.visit["animal"].iloc[0], visit.visit["visit"].iloc[0]) == ("aa", 1)
    assert sorted(called) == [1, 2, 3, 4]
    assert decode.time[0] == visit.visit["start"].min()
    assert record["n_candidates"] == record["n_clear_candidates"] == 4
    assert record["n_animals_with_a_candidate"] == 3
    assert record["animals_with_a_clear_candidate"] == ["aa", "bb", "cc"]
    (drawn,) = record["visits"]
    assert drawn["visit"] == 1
    assert drawn["event_ids"] == [int(e) for e in visit.visit["event_id"]]
    assert drawn["event_clarity"] == [1.0] * 10
    assert drawn["least_clarity"] == 1.0
    assert record["rule"] == ev.EXAMPLE_VISIT_RULE.criteria()


def test_with_more_visits_each_is_another_animal_s():
    """Asked for two, the rule draws bb's best second, not aa's second."""
    rule = replace(ev.EXAMPLE_VISIT_RULE, n_visits=2)
    visits, record = ev.choose_example_visits(_clear_events(), _decoder()[0], rule)
    assert [v.visit["animal"].iloc[0] for v, _ in visits] == ["aa", "bb"]
    assert [v["visit"] for v in record["visits"]] == [1, 3]
    assert record["rule"] == rule.criteria()


def test_an_unclear_event_outside_the_run_drops_the_visit():
    """aa's visit 1 has its run of 10 and, 1 s after it, an 11th event; that
    event blurred, the visit is not drawn though its run is clear: aa's
    second visit is drawn, and the counts before and after the criterion
    differ by one."""
    events = _clear_events()
    late = _events("aa", "20200101", 1, "SNSNSNSNSNS", gaps=[0.1] * 9 + [1.0])
    events = pd.concat([late, events.loc[events["visit"] != 1]])
    blurred = {late["event_id"].iloc[-1]}
    visits, record = ev.choose_example_visits(events, _decoder(blurred)[0])
    ((visit, _),) = visits
    assert visit.visit["visit"].iloc[0] == 2
    assert record["n_candidates"] == 4 and record["n_clear_candidates"] == 3
    assert record["visits"][0]["least_clarity"] == 1.0


def test_too_few_animals_with_a_clear_visit_is_refused_with_the_rule():
    """With aa's visits blurred, no animal but bb and cc has a clear one;
    asked for three, the rule refuses."""
    events = _clear_events()
    blurred = set(events.loc[events["animal"] == "aa", "event_id"])
    rule = replace(ev.EXAMPLE_VISIT_RULE, n_visits=3)
    with pytest.raises(
        ValueError, match="2 animals have a visit that meets the rule"
    ) as error:
        ev.choose_example_visits(events, _decoder(blurred)[0], rule)
    assert "every event of a candidate's visit clear: at least 0.75" in str(error.value)


def test_visit_events_reads_each_event_once_with_its_visit():
    events = ev.visit_events(support.cohort_rows())
    assert len(events) == len(support.EVENTS)
    assert events["kind"].tolist() == [kind for kind, _, _ in support.EVENTS]
    np.testing.assert_allclose(
        events["start"], [support.ARRIVAL_S + s for _, s, _ in support.EVENTS]
    )
    np.testing.assert_allclose(events["arrival"], support.ARRIVAL_S)
    np.testing.assert_allclose(events["visit_end"], support.ARRIVAL_S + support.VISIT_S)
    assert (events["visit"] == 7).all()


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
        ev.draw_event_on_track(ax, next(visit.visit.itertuples()), at_end)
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
    assert list(visit.run["event_id"]) == list(events["event_id"].iloc[support.RUN])
    assert list(visit.visit["event_id"]) == list(events["event_id"])
    blocks = [p for p in strip.patches if p.get_gid().endswith(" event")]
    assert len(blocks) == len(support.EVENTS)
    for block, (kind, start, end) in zip(blocks, support.EVENTS, strict=True):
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
    for track, event in zip(tracks, visit.visit.itertuples(), strict=True):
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
    arrival = visit.visit["arrival"].iloc[0]
    for bar, leader, track, (kind, start, end) in zip(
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
