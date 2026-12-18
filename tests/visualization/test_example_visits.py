"""Figure 6a's example visits: the rule that chooses them
(``example_visits.example_runs``, ``event_clarity``,
``choose_example_visits``) on hand-made events and decodes, the events read from content cohort rows (``visit_events``), and one
visit's drawing (``draw_example_visit``) on made-up rows and a made-up
decode (``tests/support/_example_visits.py``)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgba

from continuum_swr_replay.analysis.replay_models import content_cohort as cc
from continuum_swr_replay.visualization import example_visits as ev
from continuum_swr_replay.visualization.palettes import COLORS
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
    """A ``decode_of`` of made-up decodes on 2 cm bins: each time bin all its
    probability on one bin (clarity 1), but over the events of ``blurred``
    (by ``event_id``), spread evenly over the track (clarity 41/300); and
    the visits it was called with."""
    called = []

    def decode_of(visit):
        called.append(visit.run["visit"].iloc[0])
        run = visit.run
        time = np.arange(run["start"].min(), run["end"].max() + 0.002, 0.002)
        position = np.arange(1.0, 600.0, 2.0)
        probability = np.zeros((len(time), len(position)))
        probability[:, 150] = 1.0
        for event in run.itertuples():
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


def test_the_visits_are_the_two_best_animals_best_runs():
    """aa holds the two best runs; bb's best is drawn second, not aa's
    second; cc's is third and left out. Each candidate's decode is read
    once, and the drawn decodes are those read."""
    events = _clear_events()
    decode_of, called = _decoder()
    visits, record = ev.choose_example_visits(events, decode_of)
    assert [v.run["animal"].iloc[0] for v, _ in visits] == ["aa", "bb"]
    assert [v.run["visit"].iloc[0] for v, _ in visits] == [1, 3]
    assert sorted(called) == [1, 2, 3, 4]
    assert all(d.probability.shape[0] for _, d in visits)
    assert record["n_candidates"] == record["n_clear_candidates"] == 4
    assert record["n_animals_with_a_candidate"] == 3
    assert record["animals_with_a_clear_candidate"] == ["aa", "bb", "cc"]
    assert [v["visit"] for v in record["visits"]] == [1, 3]
    assert record["visits"][0]["event_clarity"] == [1.0] * 10
    assert record["visits"][0]["least_clarity"] == 1.0
    assert record["rule"] == ev.EXAMPLE_VISIT_RULE.criteria()


def test_a_run_with_one_unclear_event_gives_way_to_the_next_best():
    """One blurred event of aa's best run drops it; aa's second run is
    drawn, and the counts before and after the criterion differ by one."""
    events = _clear_events()
    blurred = {events.loc[events["visit"] == 1, "event_id"].iloc[4]}
    visits, record = ev.choose_example_visits(events, _decoder(blurred)[0])
    assert [v.run["visit"].iloc[0] for v, _ in visits] == [2, 3]
    assert record["n_candidates"] == 4 and record["n_clear_candidates"] == 3
    assert record["visits"][0]["least_clarity"] == 1.0


def test_too_few_animals_with_a_clear_run_is_refused_with_the_rule():
    """With bb's and cc's runs blurred, only aa has a clear one."""
    events = _clear_events()
    blurred = set(events.loc[events["animal"] != "aa", "event_id"])
    with pytest.raises(
        ValueError, match="1 animals have a run that meets the rule"
    ) as error:
        ev.choose_example_visits(events, _decoder(blurred)[0])
    assert "every event of a candidate clear: at least 0.75" in str(error.value)


def test_visit_events_reads_each_event_once_with_its_shares_and_its_visit():
    events = ev.visit_events(support.cohort_rows())
    assert len(events) == len(support.EVENTS)
    assert events["kind"].tolist() == [kind for kind, _, _ in support.EVENTS]
    np.testing.assert_allclose(
        events["start"], [support.ARRIVAL_S + s for _, s, _ in support.EVENTS]
    )
    np.testing.assert_allclose(events["arrival"], support.ARRIVAL_S)
    np.testing.assert_allclose(events["visit_end"], support.ARRIVAL_S + support.VISIT_S)
    assert (events["well_arm"] == support.WELL_ARM).all()
    shares = events[list(ev.SHARES)].to_numpy()
    np.testing.assert_allclose(shares.sum(axis=1), 1)
    assert shares[0, 0] == 1 and shares[1, 1] == 1
    np.testing.assert_allclose(shares[-1, 6:], 1 / 3)


def test_visit_events_refuses_an_event_without_a_row_on_every_arm():
    swr, no_swr = support.cohort_rows()
    (key,) = swr
    rows = swr[key]
    with pytest.raises(ValueError, match="one row on each arm"):
        ev.visit_events([{key: rows[rows[cc.ARM] != 4]}, no_swr])


@pytest.fixture(scope="module")
def drawn():
    """One visit drawn in a row of the figure's width and height."""
    visit = support.example_visit()
    decode = support.visit_decode(visit)
    with matplotlib.rc_context():
        matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        height = ev.VISIT_ROW_IN + 1.0
        fig = plt.figure(figsize=(7.0, height))
        ax = fig.add_axes((0.1, 0.5 / height, 0.88, ev.VISIT_ROW_IN / height))
        drawn = ev.draw_example_visit(ax, visit, decode, name="Visit 1", key=True)
        fig.canvas.draw()
        yield fig, ax, visit, decode, drawn
    plt.close(fig)


def test_the_run_is_the_rule_s_and_the_strip_ticks_every_event(drawn):
    _, _, visit, _, (strip, *_) = drawn
    events = ev.visit_events(support.cohort_rows())
    assert list(visit.run["event_id"]) == list(events["event_id"].iloc[support.RUN])
    for kind in ("SWR", "No SWR"):
        (ticks,) = [c for c in strip.collections if c.get_gid() == f"{kind} starts"]
        starts = [seg[0][0] for seg in ticks.get_segments()]
        np.testing.assert_allclose(
            sorted(starts), sorted(s for k, s, _ in support.EVENTS if k == kind)
        )
        assert to_rgba(ticks.get_color()[0]) == to_rgba(COLORS[kind])
    (run,) = [p for p in strip.patches if p.get_gid() == "run"]
    assert run.get_x() == pytest.approx(support.EVENTS[1][1])
    assert run.get_x() + run.get_width() == pytest.approx(support.EVENTS[6][2])
    assert strip.get_xlim() == (0, pytest.approx(support.VISIT_S))


def test_each_cell_is_as_wide_as_its_event_and_shows_its_decode(drawn):
    fig, ax, visit, decode, axes = drawn
    n = len(visit.run)
    cells, maps = axes[1 : 1 + n], axes[1 + n :]
    assert len(maps) == n
    widths = np.array([c.get_position().width for c in cells])
    durations = (visit.run["end"] - visit.run["start"]).to_numpy()
    np.testing.assert_allclose(widths / widths.sum(), durations / durations.sum())
    for cell, event in zip(cells, visit.run.itertuples(), strict=True):
        (image,) = cell.images
        inside = (decode.time >= event.start) & (decode.time <= event.end)
        np.testing.assert_allclose(image.get_array().T, decode.probability[inside])
        (bar,) = [p for p in cell.patches if p.get_gid() == f"{event.kind} bar"]
        assert to_rgba(bar.get_facecolor()) == to_rgba(COLORS[event.kind])
        assert cell.get_ylim()[1] == pytest.approx(decode.position[-1] + 1)


def test_the_gaps_are_written_between_the_cells_in_ms(drawn):
    fig, ax, visit, _, axes = drawn
    cells = axes[1 : 1 + len(visit.run)]
    gaps = [t for t in ax.texts if t.get_gid() == "gap"]
    expected = 1000 * (
        visit.run["start"].to_numpy()[1:] - visit.run["end"].to_numpy()[:-1]
    )
    assert [t.get_text() for t in gaps] == [f"{g:.0f}" for g in expected]
    renderer = fig.canvas.get_renderer()
    for left, text, right in zip(cells[:-1], gaps, cells[1:], strict=True):
        box = text.get_window_extent(renderer)
        assert left.get_window_extent().x1 <= box.x0
        assert box.x1 <= right.get_window_extent().x0


def test_each_map_shades_the_arms_by_the_event_s_shares_with_the_well(drawn):
    fig, ax, visit, decode, axes = drawn
    n = len(visit.run)
    maps = axes[1 + n :]
    centers = [m.get_position().x0 + m.get_position().width / 2 for m in maps]
    assert np.all(np.diff(centers) * fig.get_figwidth() >= ev.MAP_PITCH_IN - 1e-9)
    for tracks, event in zip(maps, visit.run.itertuples(), strict=True):
        (arms,) = [c for c in tracks.collections if c.get_gid() == "arms"]
        shares = np.array([getattr(event, s) for s in ev.SHARES])
        np.testing.assert_allclose(arms.get_colors(), ev.SHARE_CMAP(shares))
        (well,) = [line for line in tracks.lines if line.get_gid() == "animal's well"]
        assert (well.get_xdata()[0], well.get_ydata()[0]) == decode.track_graph.nodes[
            support.WELL_ARM
        ]["pos"]


def test_the_row_is_named_and_keyed_in_the_margin(drawn):
    fig, ax, *_ = drawn
    (name,) = [t for t in ax.texts if t.get_gid() == "visit name"]
    assert name.get_text() == "Visit 1"
    (key,) = [c for c in ax.child_axes if c.get_gid() == "share key"]
    assert key.get_position().x1 < ax.get_position().x0
    assert key.get_title(loc="left") == "Share of\ncontent"
