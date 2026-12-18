"""Figure 6a's example visit: the rule that chooses it
(``example_visits.visit_criteria``, ``event_clarity``, ``event_near_animal``,
``choose_example_visit``) on hand-made events and decodes, the events read
from content cohort rows (``visit_events``), and the
visit's drawing (``draw_example_visit``) on made-up rows and a made-up decode
(``tests/support/_example_visits.py``)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")


from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgba

from continuum_swr_replay.analysis.replay_models import content_cohort as cc
from continuum_swr_replay.data_loaders.constants import ALL_ARMS
from continuum_swr_replay.visualization import example_visits as ev
from continuum_swr_replay.visualization.palettes import COLORS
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
    shares = np.eye(len(ALL_ARMS))[list(arms)]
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
            "visit_end": 100 * visit + starts[-1] + duration + 1.0,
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


#: The bins of the made-up decodes: one far from the animal (the middle of
#: arm 2) and the animal's (the bin with a place nearest well 1).
FAR_BIN = support.arm_bin(2)
NEAR_BIN = int(
    np.nanargmin(
        np.hypot(*(ev.bin_places(support.environment()) - support.ANIMAL_XY).T)
    )
)


def _decoder(blurred=(), near=(), missing=()):
    """A ``decode_of`` of made-up decodes (``support.visit_decode``): each
    time bin all its probability on :data:`FAR_BIN`, but over the events of
    ``blurred`` (by ``event_id``) spread evenly over the bins, and over
    those of ``near`` on :data:`NEAR_BIN`; an ``animal_of``
    (``support.visit_animal``); a ``rows_of`` (``support.visit_rows``), the
    event table holding one more event of the visits of ``missing`` than
    the cohort; and the visits each was called with."""
    called: dict[str, list] = {"decode": [], "animal": [], "rows": []}

    def probability(time, events):
        posterior = support.on_bins(time, events, [FAR_BIN] * len(events))
        for event in events.itertuples():
            inside = (time >= event.start) & (time <= event.end)
            if event.event_id in blurred:
                posterior[inside] = 1 / posterior.shape[1]
            if event.event_id in near:
                posterior[inside] = 0.0
                posterior[inside, NEAR_BIN] = 1.0
        return posterior

    def decode_of(visit):
        called["decode"].append(visit["visit"].iloc[0])
        return support.visit_decode(visit, probability)

    def animal_of(visit):
        called["animal"].append(visit["visit"].iloc[0])
        return support.visit_animal(visit)

    def rows_of(visit):
        called["rows"].append(visit["visit"].iloc[0])
        rows = support.visit_rows(visit)
        if visit["visit"].iloc[0] in missing:
            extra = {"event_id": -1, "event_end_s": visit["end"].max()}
            rows = pd.concat([rows, pd.DataFrame([extra])], ignore_index=True)
        return rows

    return decode_of, animal_of, rows_of, called


def test_clarity_is_the_share_of_probability_near_each_bin_s_peak_on_the_graph():
    """Six bins 10 cm apart along the track graph, bins 0 to 4 in a line and
    bin 5 joined to bin 0 (another arm at a junction: 10 cm from bin 0, 50
    cm from bin 4). The first time bin's peak at bin 0 holds all of its 1.0
    within 20 cm (bins 0, 1, 2 and 5); the second's at bin 4, its first bin
    NaN (off the track), 0.35 of its 0.5 (bins 2 to 4, not bin 5). A ratio
    of the sums, 1.35 / 1.5, not the mean of the bins' shares."""
    line = np.abs(np.subtract.outer(np.arange(5), np.arange(5))) * 10.0
    distance = np.zeros((6, 6))
    distance[:5, :5] = line
    distance[5, :5] = distance[:5, 5] = 10.0 + line[0]
    probability = np.array(
        [
            [0.5, 0.2, 0.1, 0.0, 0.0, 0.2],
            [np.nan, 0.15, 0.0, 0.05, 0.3, 0.0],
        ]
    )
    assert ev.event_clarity(probability, distance, 20.0) == pytest.approx(1.35 / 1.5)
    assert ev.event_clarity(probability, distance, 9.0) == pytest.approx(0.8 / 1.5)
    assert np.isnan(ev.event_clarity(np.zeros((2, 6)), distance, 20.0))


def test_near_animal_is_the_share_of_the_mean_probability_near_its_position():
    """Three interior bins at 10, 40 and 30 cm from the animal along the
    track graph (near: at most 30 cm): (0.3 + 0.1) / 0.6 is near; NaN with
    no distance from the animal or no probability."""
    mean = np.array([0.3, 0.2, 0.1])
    distance = np.array([10.0, 40.0, 30.0])
    assert ev.event_near_animal(mean, distance, 30.0) == pytest.approx(0.4 / 0.6)
    assert np.isnan(ev.event_near_animal(mean, np.full(3, np.nan), 30.0))
    assert np.isnan(ev.event_near_animal(np.zeros(3), distance, 30.0))


def test_an_animal_past_the_track_s_end_or_in_a_gap_is_on_its_nearest_bin():
    """The decode environment's distances (``get_distances_to_interior_bins``)
    take a linearized position past the last arm's end (1e-13, 1e-9 and 1 cm
    past the last bin's center) to the last bin, so an event decoded there is
    all near the animal; a position in a gap between arms is taken to an
    interior bin, its distances finite."""
    env = support.environment()
    centers = np.asarray(env.place_bin_centers_).ravel()
    interior = np.asarray(env.is_track_interior_).ravel()
    last = int(np.flatnonzero(interior)[centers[interior].argmax()])
    events = ev.visit_events(support.cohort_rows())
    on_last = support.visit_decode(
        events, lambda t, e: support.on_bins(t, e, [last] * len(e))
    )
    start, end = events["start"].iloc[0], events["end"].iloc[0]
    for past in (1e-13, 1e-9, 1.0):
        animal = support.visit_animal(events, linear=centers[last] + past)
        decode = replace(on_last, animal=animal)
        assert ev.near_animal_of(decode, start, end, 30.0) == 1.0
    gaps = centers[~interior]
    assert (
        len(gaps)
        and np.isfinite(env.get_distances_to_interior_bins(gaps[:, None])).all()
    )
    for linear in gaps:
        decode = replace(on_last, animal=support.visit_animal(events, linear=linear))
        assert np.isfinite(ev.near_animal_of(decode, start, end, 30.0))


def test_the_probability_on_the_track_is_the_event_s_mean_off_gaps():
    """Over an event's time bins (its start and end included), the mean of
    the probability, NaN as 0, and 0 at a bin with no place."""
    time = np.arange(5.0)
    probability = np.array(
        [[1.0, 0.0, 0.0]] + [[0.5, np.nan, 0.5], [0.1, 0.2, 0.7]] * 2
    )
    places = np.array([(0.0, 0.0), (1.0, 0.0), (np.nan, np.nan)])
    decode = ev.VisitDecode(time, places, probability, None, (), None)
    np.testing.assert_allclose(ev.track_probability(decode, 1.0, 2.0), [0.3, 0.1, 0.0])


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


def test_the_rule_draws_the_visit_of_the_most_events():
    """Of the visits that pass, aa's of 10 events is drawn; the decode is
    read once for each visit that passes a to d, and not for one that fails
    them (dd's, of one SWR pair); the drawn decode is the one read, and the
    record names the counts and the visit's values."""
    events = pd.concat(
        [_passing_visits(), _events("dd", "20200101", 5, *FAILING["1 SWR pair"])]
    )
    decode_of, animal_of, rows_of, called = _decoder()
    visit, decode, record = ev.choose_example_visit(
        events, decode_of, animal_of, rows_of
    )
    assert (visit["animal"].iloc[0], visit["visit"].iloc[0]) == ("aa", 1)
    assert sorted(called["decode"]) == sorted(called["animal"]) == [1, 2, 3, 4]
    assert sorted(called["rows"]) == [1, 2, 3, 4]
    assert decode.time[0] == visit["start"].min()
    assert {k: record[k] for k in record if k.startswith("n_")} == {
        "n_visits": 5,
        "n_after_a": 5,
        "n_after_b": 5,
        "n_after_c": 5,
        "n_after_d": 4,
        "n_after_e": 4,
        "n_after_f": 4,
        "n_after_g": 4,
    }
    drawn = record["visit"]
    assert drawn["visit"] == 1
    assert drawn["event_ids"] == [int(e) for e in visit["event_id"]]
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
    visit, _, _ = ev.choose_example_visit(events, *_decoder()[:3])
    assert visit["visit"].iloc[0] == 2


def test_an_unclear_event_drops_the_visit():
    """aa's best visit with one event blurred: aa's second is drawn, and the
    animal's place is not read for the unclear visit."""
    events = _passing_visits()
    blurred = {events["event_id"].iloc[9]}
    decode_of, animal_of, rows_of, called = _decoder(blurred)
    visit, _, record = ev.choose_example_visit(events, decode_of, animal_of, rows_of)
    assert sorted(called["animal"]) == sorted(called["rows"]) == [2, 3, 4]
    assert visit["visit"].iloc[0] == 2
    assert (record["n_after_d"], record["n_after_e"], record["n_after_f"]) == (4, 3, 3)


def test_an_event_decoded_at_the_animal_drops_the_visit():
    """aa's best visit with one event decoded on the animal's bin (all its
    probability within 30 cm of the animal), clear: aa's second is drawn."""
    events = _passing_visits()
    near = {events["event_id"].iloc[0]}
    visit, _, record = ev.choose_example_visit(events, *_decoder(near=near)[:3])
    assert visit["visit"].iloc[0] == 2
    assert (record["n_after_e"], record["n_after_f"]) == (4, 3)


def test_a_visit_is_whole_with_every_event_of_the_table_ending_in_it():
    """Criterion g: the support's visit, whose cohort holds every event of
    the table, all ending by the visit's end, is whole; with one more event
    in the table than in the cohort, or an event ending after the visit's
    end, it is not."""
    events = ev.visit_events(support.cohort_rows())
    rows = support.visit_rows(events)
    assert ev.visit_is_whole(events, rows)
    extra = pd.DataFrame([{"event_id": -1, "event_end_s": events["end"].min()}])
    assert not ev.visit_is_whole(events, pd.concat([rows, extra], ignore_index=True))
    late = events.assign(visit_end=events["end"].max() - 0.01)
    assert not ev.visit_is_whole(late, support.visit_rows(late))


def test_a_visit_missing_an_event_of_the_table_drops_it():
    """aa's best visit with one more event in the event table than in the
    cohort fails g: aa's second is drawn; the table is read only for the
    visits that pass f."""
    events = _passing_visits()
    decode_of, animal_of, rows_of, called = _decoder(missing={1})
    visit, _, record = ev.choose_example_visit(events, decode_of, animal_of, rows_of)
    assert visit["visit"].iloc[0] == 2
    assert sorted(called["rows"]) == [1, 2, 3, 4]
    assert (record["n_after_f"], record["n_after_g"]) == (4, 3)


def test_a_non_finite_clarity_does_not_pass_e():
    """An event with no decoded probability on the track (clarity NaN) fails
    e: aa's best visit is dropped and the animal's place is not read for
    it."""
    events = _passing_visits()
    empty = events["event_id"].iloc[0]
    decode_of, animal_of, rows_of, called = _decoder()

    def decode_without(visit):
        decode = decode_of(visit)
        inside = (decode.time >= visit["start"].iloc[0]) & (
            decode.time <= visit["end"].iloc[0]
        )
        if visit["event_id"].iloc[0] == empty:
            decode.probability[inside] = np.nan
        return decode

    visit, _, record = ev.choose_example_visit(
        events, decode_without, animal_of, rows_of
    )
    assert visit["visit"].iloc[0] == 2
    assert 1 not in called["animal"]
    assert record["n_after_e"] == 3


def test_no_visit_that_passes_is_refused_with_the_rule():
    """Every event decoded at the animal: no visit passes f, and the rule
    refuses, naming its criteria."""
    events = _passing_visits()
    near = set(events["event_id"])
    with pytest.raises(ValueError, match="no visit meets the rule") as error:
        ev.choose_example_visit(events, *_decoder(near=near)[:3])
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


@pytest.fixture(scope="module")
def drawn():
    """The visit drawn in a band of the figure's width and height."""
    visit, decode = support.example_visit()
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
    assert list(visit["event_id"]) == list(events["event_id"])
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
    # the made-up decode holds all of each event's probability on one bin
    bins = support.content_bins(visit)
    for track, place_bin in zip(tracks, bins, strict=True):
        (arms,) = [c for c in track.collections if c.get_gid() == "track"]
        assert len(arms.get_segments()) == len(decode.edge_order)
        (dots,) = [c for c in track.collections if c.get_gid() == "decode"]
        np.testing.assert_allclose(dots.get_offsets(), [decode.places[place_bin]])
        (animal,) = [line for line in track.lines if line.get_gid() == "animal"]
        assert (animal.get_xdata()[0], animal.get_ydata()[0]) == pytest.approx(
            support.ANIMAL_XY
        )


def test_each_track_has_its_kind_s_bar_and_a_leader_from_its_block(drawn):
    fig, ax, visit, _, (strip, *tracks) = drawn
    bars = [p for p in ax.patches if p.get_gid().endswith(" bar")]
    leaders = [line for line in ax.lines if line.get_gid().endswith(" leader")]
    assert len(bars) == len(leaders) == len(support.EVENTS)
    to_figure = ax.transAxes + fig.transFigure.inverted()
    strip_box = strip.get_position()
    arrival = visit["arrival"].iloc[0]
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
