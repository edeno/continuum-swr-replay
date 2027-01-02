"""The values of the content maps: the two weightings of the animals' shares,
the values against an even spread and against the same arm in another patch,
the events each page selects, and the pages' order."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models.content.map_frame import (
    ROLE_ARM_CM,
    ROLES,
)
from continuum_swr_replay.analysis.replay_models.content.map_values import (
    MapPage,
    RecencyPage,
    against_even,
    against_same_arm,
    animal_mark,
    animals_with_events,
    coarser_log,
    content_map_pages,
    content_shares,
    drawn_marks,
    drawn_values,
    even_share,
    map_events,
)
from tests.support._content_map_events import (
    ARMS_AT_WELL_0,
    ARMS_AT_WELL_0_LEFT_2,
    ARMS_AT_WELL_2,
    four_event_table,
    four_events,
    frame_events,
    own_arm_content,
)

LEAF = ROLES.index("leaf_current")


def _events(animals, epochs) -> pd.DataFrame:
    return pd.DataFrame({"animal": animals, "epoch_id": epochs})


def _one_place(n_events, role, segment, n_segments=2):
    """Each event's content time, 1, all in one segment of one role."""
    content = np.zeros((n_events, 9, n_segments), dtype=np.float32)
    content[:, role, segment] = 1
    return content


def test_each_epoch_counts_the_same_or_each_event_does():
    # one animal: an epoch of one event with its content in segment 0, an
    # epoch of three events with theirs in segment 1
    events = _events(["a"] * 4, ["e1", "e2", "e2", "e2"])
    content = np.concatenate([_one_place(1, 0, 0), _one_place(3, 0, 1)])
    rows = np.ones(4, bool)
    by_epoch, counts = content_shares(events, content, rows, "epochs")
    pooled, _ = content_shares(events, content, rows, "events")
    assert counts == {"a": 4}
    np.testing.assert_allclose(by_epoch["a"][0], [0.5, 0.5])
    np.testing.assert_allclose(pooled["a"][0], [0.25, 0.75])
    # against even, the two segments of one arm have the same even share:
    # their difference is the log ratio of the shares
    epochs = against_even(events, content, rows, "epochs", ["a"])
    events_pooled = against_even(events, content, rows, "events", ["a"])
    assert epochs.log[0, 1] - epochs.log[0, 0] == pytest.approx(0.0)
    assert events_pooled.log[0, 1] - events_pooled.log[0, 0] == pytest.approx(
        np.log2(3)
    )
    with pytest.raises(ValueError, match="weighting"):
        content_shares(events, content, rows, "animals")


def test_all_content_on_one_segment_of_a_leaf_arm_against_an_even_spread():
    """The frame's track is 493.664 cm, a leaf arm 55.277 cm: all content on
    one of a leaf arm's 20 segments is log2(493.664 / (55.277 / 20))."""
    content = _one_place(1, LEAF, 3, n_segments=20)
    cell = against_even(
        _events(["a"], ["e"]), content, np.ones(1, bool), "epochs", ["a"]
    )
    assert ROLE_ARM_CM.sum() == pytest.approx(493.664, abs=1e-3)
    assert ROLE_ARM_CM[LEAF] == pytest.approx(55.277, abs=1e-3)
    assert cell.log[LEAF, 3] == pytest.approx(7.4807, abs=1e-4)
    assert np.isneginf(cell.log[LEAF, 2])  # no content elsewhere


def test_the_mean_is_of_the_animals_shares_not_their_logs():
    """Animal a has all its content on segment 3, animal b none there: the
    mean share is 0.5, log2(0.5 / even), though b's own value is -inf."""
    events = _events(["a", "b"], ["e1", "e2"])
    content = np.concatenate(
        [_one_place(1, LEAF, 3, n_segments=20), _one_place(1, LEAF, 4, n_segments=20)]
    )
    cell = against_even(events, content, np.ones(2, bool), "epochs", ["a", "b"])
    even = even_share(20)[LEAF, 3]
    assert cell.log[LEAF, 3] == pytest.approx(np.log2(0.5 / even))
    assert np.isneginf(cell.by_animal[1, LEAF, 3])


def test_a_mean_over_fewer_than_all_animals_is_the_mean_of_those_with_an_event():
    events = _events(["a", "a", "b"], ["e1", "e1", "e2"])
    content = np.concatenate([_one_place(2, 1, 0), _one_place(1, 4, 1)])
    cell = against_even(
        events, content, np.array([True, True, False]), "epochs", ["a", "b"]
    )
    assert cell.counts.tolist() == [2, 0]
    assert animals_with_events(cell.counts) == 1
    assert np.isnan(cell.by_animal[1]).all()  # the animal with no event
    # a's share is all on role 1's segment 0: the mean is a's alone
    assert cell.log[1, 0] == pytest.approx(np.log2(1 / even_share(2)[1, 0]))
    np.testing.assert_array_equal(cell.log, cell.by_animal[0])
    both = against_even(events, content, np.ones(3, bool), "epochs", ["a", "b"])
    assert animals_with_events(both.counts) == 2
    # with no event at all, every value is missing
    none = against_even(events, content, np.zeros(3, bool), "epochs", ["a", "b"])
    assert np.isnan(none.log).all() and animals_with_events(none.counts) == 0


def test_content_on_an_arm_is_read_against_the_same_arm_in_another_patch():
    """Event 1 at well 0 has all its content on its own arm (arm 0, role
    leaf_current); event 2 at well 2 has half of its content on arm 0, in the
    patch just left (role leaf_left_far), and half on its own arm (arm 2).
    Arm 0's share in the role is 1, in another patch's role 1/2: log2 2 = 1.
    Arm 2 has no content in another patch's role (in event 1): no ratio, so
    the role's value is arm 0's."""
    arms = [ARMS_AT_WELL_0, ARMS_AT_WELL_2]
    events = frame_events(arms, [0, 2], [3, 1], False)
    coarse = np.zeros((2, 9, 1))
    coarse[0, 1, 0] = 1.0
    coarse[1, 5, 0] = coarse[1, 1, 0] = 0.5
    data = map_events(events, coarse, np.zeros((2, 2)))
    for weighting in ("epochs", "events"):
        cell = against_same_arm(
            data, coarse, np.asarray(arms), np.ones(2, bool), weighting
        )
        assert cell.log[LEAF, 0] == pytest.approx(1.0)
        assert cell.counts.tolist() == [2]


def test_the_two_weightings_against_the_same_arm_differ_by_hand():
    """Animal a, epoch e1: event 1 at well 0 with all its content on arm 0
    (leaf_current), event 2 at well 2 with half on arm 0 (leaf_left_far) and
    half on its trunk; epoch e2: event 3 at well 0 with half on arm 0
    (leaf_current) and half on its trunk. Only e1 has arm 0 in both roles.

    By epochs: e1 alone, (1 / 1) / (0.5 / 1), log2 2 = 1. By events: the
    pooled (1 + 0.5) / 2 over 0.5 / 1, log2 1.5. Animal b's event is not
    selected: its values are missing and the mean is a's."""
    arms = [ARMS_AT_WELL_0, ARMS_AT_WELL_2, ARMS_AT_WELL_0, ARMS_AT_WELL_0]
    events = frame_events(
        arms, [0, 2, 0, 0], [3, 1, 3, 3], False,
        animal=["a", "a", "a", "b"], epoch=["e1", "e1", "e2", "e3"],
    )  # fmt: skip
    coarse = np.zeros((4, 9, 1))
    coarse[0, LEAF, 0] = 1.0
    coarse[1, ROLES.index("leaf_left_far"), 0] = coarse[1, 0, 0] = 0.5
    coarse[2, LEAF, 0] = coarse[2, 0, 0] = 0.5
    coarse[3, LEAF, 0] = 1.0
    data = map_events(events, coarse, np.zeros((4, 2)))
    rows = np.array([True, True, True, False])
    expected = {"epochs": 1.0, "events": np.log2(1.5)}
    for weighting, value in expected.items():
        cell = against_same_arm(data, coarse, np.asarray(arms), rows, weighting)
        assert cell.by_animal[0, LEAF, 0] == pytest.approx(value)
        assert cell.log[LEAF, 0] == pytest.approx(value)
        assert np.isnan(cell.by_animal[1]).all()
        assert cell.counts.tolist() == [3, 0]


def _one_more(arms, well, left, swr, **columns) -> pd.DataFrame:
    defaults = {
        "patch": 1, "next_patch": 2, "visits_until_patch_switch": 0,
        "visits_since_patch_switch": 0, "time_since_visit_start_s": 1.0,
        "time_until_visit_end_s": 0.2, "content_time_bins": 1.0,
        "after_reward": False, "visit_rewarded": False,
    }  # fmt: skip
    return frame_events([arms], [well], [left], [swr]).assign(**{**defaults, **columns})


def _six_events() -> pd.DataFrame:
    """:func:`four_event_table`'s events 1 to 4, then event 5 with no patch
    just left (a No SWR first visit, which no page reads) and event 6, an
    SWR event with no next switch and no other well visited yet (-1 counts),
    the third visit in its patch, 6 s after arrival and 1 s before leaving."""
    table = pd.concat(
        [
            four_event_table(),
            _one_more(ARMS_AT_WELL_0, 0, -1, False, after_reward=True, visit_rewarded=True),
            _one_more(
                ARMS_AT_WELL_0, 0, 3, True, next_patch=-1, visits_until_patch_switch=-1,
                visits_since_patch_switch=2, time_since_visit_start_s=6.0,
                time_until_visit_end_s=1.0,
            ),
        ],
        ignore_index=True,
    )  # fmt: skip
    since = [c for c in table.columns if c.startswith("since_")]
    table.loc[5, since] = -1
    return table.assign(event_id=np.arange(1, 7))


def _data(table: pd.DataFrame, content: np.ndarray | None = None):
    n = len(table)
    return map_events(
        table, own_arm_content(n) if content is None else content, np.zeros((n, 2))
    )


def _counts(page: MapPage) -> list[dict[bool, list[int]]]:
    return [
        {swr: cells[swr].counts.tolist() for swr in (False, True)}
        for cells in page.columns
    ]


def test_each_page_selects_its_events():
    """Events 5 (no patch just left) and 6's -1 counts (no next switch, no
    other well visited yet) enter no cell; each step holds its events."""
    pages = {
        page.name: page
        for page in content_map_pages(_data(_six_events()), "history", "epochs")
    }
    no, swr = False, True

    def per_kind(name):
        return [(c[no][0], c[swr][0]) for c in _counts(pages[name])]

    assert per_kind("all_visits") == [(2, 3)]
    assert per_kind("place") == [(2, 3)]
    # under 2 s: events 1, 3; 2 to 3.5 s: 2, 4; over 5 s: 6
    assert per_kind("since_arrival") == [(1, 1), (1, 1), (0, 0), (0, 1)]
    # over 3 s: 2, 4; 0.5 to 1.5 s: 6; under 0.5 s: 1, 3
    assert per_kind("until_leaving") == [(1, 1), (0, 0), (0, 1), (1, 1)]
    # only events 1 and 3 have a next switch (the last visit before it)
    assert per_kind("until_patch_switch") == [(0, 0)] * 4 + [(1, 1)]
    assert per_kind("since_patch_switch") == [(1, 1), (1, 1), (0, 1), (0, 0), (0, 0)]
    # the first visit is visits_since_patch_switch 0 (event 5 too, but it has
    # no patch just left); the change's counts are the smaller set's
    assert per_kind("first_visit") == [(1, 1), (1, 2), (1, 1)]
    assert per_kind("reward") == [(1, 1), (1, 2), (1, 1)]
    recency = pages["recent_visits"]
    assert isinstance(recency, RecencyPage)
    # every other well visited 1 visit ago in events 1 to 4; event 6 has none
    for j in range(5):
        assert recency.leaf_counts[0][no][j].tolist() == [2]
        assert recency.leaf_counts[0][swr][j].tolist() == [2]
    for step in recency.leaf_counts[1:]:
        assert all(c.tolist() == [0] for kind in step.values() for c in kind)


def test_a_contrast_is_the_first_set_minus_the_second():
    """Event 1 (No SWR, a first visit) has half its content on segment 3 and
    half on segment 4 of its arm; event 2 (No SWR, a later visit) all on
    segment 3. Drawn in 10 segments, 3 is in segment 1 and 4 in segment 2:
    the change at segment 1 is log2 0.5 - log2 1 = -1."""
    content = own_arm_content(4)
    content[0, LEAF, 3] = content[0, LEAF, 4] = 0.5
    page = next(
        p for p in content_map_pages(_data(four_event_table(), content), "history", "epochs")
        if p.name == "first_visit"
    )  # fmt: skip
    assert isinstance(page, MapPage)
    first, later, change = (cells[False] for cells in page.columns)
    assert change.log[LEAF, 1] == pytest.approx(-1.0)
    np.testing.assert_array_equal(
        change.log[LEAF, 1], first.log[LEAF, 1] - later.log[LEAF, 1]
    )
    assert page.styles == ["level", "level", "change"]


def test_an_event_before_the_pumps_onset_on_a_rewarded_visit_is_refused():
    table = four_event_table().assign(epoch_id="e")
    table.loc[0, "after_reward"] = False  # visit_rewarded stays True
    with pytest.raises(
        ValueError, match="1 events start before the pump's onset.*event 1 of e"
    ):
        content_map_pages(_data(table), "history", "epochs")


def _across_switch(table: pd.DataFrame, frame: str) -> MapPage:
    page = next(
        p
        for p in content_map_pages(_data(table), frame, "epochs")
        if p.name == "across_switch"
    )
    assert isinstance(page, MapPage)
    return page


def test_the_page_across_a_switch_places_an_event_that_came_from_the_other_side():
    """A fifth event, SWR, at well 0 on its first visit in patch 1, having
    left patch 2 (next to the other well, so not beside its well) and moving
    to patch 3 next: each frame places its patches where the page says (no
    raise), and it is in the columns of the last visit before the move and
    the first after it."""
    table = pd.concat(
        [
            four_event_table(),
            _one_more(ARMS_AT_WELL_0_LEFT_2, 0, 2, True, next_patch=3),
        ],
        ignore_index=True,
    ).assign(event_id=np.arange(1, 6))
    table.loc[4, "left_patch_beside_well"] = False
    history = _across_switch(table, "history")
    last = history.titles.index("last visit\nbefore the move")
    first = history.titles.index("first visit\nafter the move")
    # events 1 and 3 and the new one are the last visit before a move
    assert history.columns[last][True].counts.tolist() == [2]
    assert history.columns[first][True].counts.tolist() == [2]
    assert np.isfinite(history.columns[last][True].log[LEAF]).any()
    for frame in ("history", "strict"):
        _across_switch(table, frame)  # its patches are where the page says


def test_the_page_across_a_switch_by_history_draws_the_patch_moved_to_near_by_near():
    """Three events at well 0 or 2, each with content 0.75 on the near well's
    arm and 0.25 on the far well's arm of the patch the page puts at the upper
    left, in segment 3 of 20 (drawn segment 1 of 10). Around the track the
    wells run 5, 0, 1, 2, 3, 4.

    - No SWR, at well 0 having left patch 3, last visit before a move to
      patch 2 (the third patch of the stored frame): patch 2's well 2 is next
      to well 1, the other well of the current patch, so arm 2 is drawn on
      the upper left's near arm and arm 3 on its far arm.
    - SWR, at well 0 having left patch 3, last visit before a move back to
      patch 3 (the stored frame's upper left): well 5 is next to well 0, so
      arm 5 near, arm 4 far.
    - SWR, at well 2 on the first visit after the move from patch 1: well 1
      is next to well 2, so arm 1 near, arm 0 far.

    The near arm's value is log2 3 above the far arm's (the two drawn arms
    are of one length), and no other arm has content."""
    table = pd.concat(
        [
            _one_more(ARMS_AT_WELL_0, 0, 3, False, next_patch=2, visits_since_patch_switch=6),
            _one_more(ARMS_AT_WELL_0, 0, 3, True, next_patch=3, visits_since_patch_switch=6),
            _one_more(
                ARMS_AT_WELL_2, 2, 1, True, patch=2, next_patch=-1,
                visits_until_patch_switch=-1, visits_since_patch_switch=0,
            ),
        ],
        ignore_index=True,
    ).assign(event_id=np.arange(1, 4))  # fmt: skip
    near_far = [(2, 3), (5, 4), (1, 0)]  # each event's physical arms, by hand
    content = np.zeros((3, 9, 20), dtype=np.float32)
    for e, (near, far) in enumerate(near_far):
        stored = table.loc[e, [f"arm_{role}" for role in ROLES]].to_numpy(int)
        content[e, list(stored).index(near), 3] = 0.75
        content[e, list(stored).index(far), 3] = 0.25
    page = next(
        p
        for p in content_map_pages(_data(table, content), "history", "epochs")
        if p.name == "across_switch"
    )
    assert isinstance(page, MapPage)
    last = page.titles.index("last visit\nbefore the move")
    first = page.titles.index("first visit\nafter the move")
    near_role, far_role = ROLES.index("leaf_left_near"), ROLES.index("leaf_left_far")
    for column, swr in ((last, False), (last, True), (first, True)):
        log = page.columns[column][swr].log
        assert page.columns[column][swr].counts.tolist() == [1]
        finite = np.argwhere(np.isfinite(log)).tolist()
        assert finite == [[near_role, 1], [far_role, 1]]
        assert log[near_role, 1] - log[far_role, 1] == pytest.approx(np.log2(3))


def test_an_event_whose_patches_disagree_with_its_arms_is_refused():
    """The page across a switch checks each event's patches against its arms:
    a next patch that is the patch it is in, and (with no next switch) a
    patch that is not its arms'."""
    table = four_event_table().assign(epoch_id="e")
    table.loc[0, "next_patch"] = 1
    with pytest.raises(
        ValueError,
        match="1 events' patches are not where the visits_until_patch_switch page.*event 1 of e",
    ):
        _across_switch(table, "history")
    table = four_event_table().assign(epoch_id="e")
    table.loc[1, "patch"] = 3
    with pytest.raises(
        ValueError,
        match="1 events' patches are not where the visits_since_patch_switch page.*event 2 of e",
    ):
        _across_switch(table, "history")


def test_the_pages_are_all_visits_then_figure_5s_panels():
    """A tiny set of events gives every page, in both frames, the pages
    about history once per side in the strict frame."""
    data = four_events()
    history = content_map_pages(data, "history", "epochs")
    names = [page.name for page in history]
    assert names == [
        "all_visits", "since_arrival", "until_leaving", "place", "place_until_leaving",
        "recent_visits", "until_patch_switch", "since_patch_switch", "first_visit",
        "across_switch", "reward",
    ]  # fmt: skip
    strict = content_map_pages(data, "strict", "events")
    assert [page.name for page in strict][5:9] == [
        "recent_visits_from_beside_well", "until_patch_switch_from_beside_well",
        "since_patch_switch_from_beside_well", "first_visit_from_beside_well",
    ]  # fmt: skip
    # all visits: each kind's content is on its own arm's segment 3 of 20
    all_visits = history[0]
    assert isinstance(all_visits, MapPage)
    for swr in (False, True):
        cell = all_visits.columns[0][swr]
        finite = np.isfinite(cell.log)
        assert finite.sum() == 1 and finite[LEAF, 3] and cell.log[LEAF, 3] > 0
        assert cell.counts.tolist() == [2]


def test_a_coarser_map_is_the_log_of_the_mean_ratio_of_the_segments_it_joins():
    """Four stored segments, ratios 1, 3, 0.5 and 0 against even, in two:
    log2((1 + 3) / 2) = 1 and log2((0.5 + 0) / 2) = -2 (the mean of the
    ratios, not of their logs: a segment with no content counts 0)."""
    log = np.full((9, 4), np.nan)
    log[LEAF] = [0.0, np.log2(3.0), -1.0, -np.inf]
    coarse = coarser_log(log, 2)
    assert coarse.shape == (9, 2)
    assert coarse[LEAF].tolist() == pytest.approx([1.0, -2.0])
    assert np.isnan(coarse[0]).all()
    with pytest.raises(ValueError, match="3 segments do not divide the map's 4"):
        coarser_log(log, 3)


def test_a_coarser_map_is_the_map_made_with_fewer_segments():
    """Against even, coarsening the 20-segment map to 5 gives the map made
    from the content summed into 5 segments an arm: the even share is equal
    along an arm, so the mean of the joined ratios is the joined ratio."""
    rng = np.random.default_rng(0)
    events = _events(["a", "a", "a", "b", "b"], ["e1", "e1", "e2", "e3", "e3"])
    content = rng.gamma(0.3, size=(5, 9, 20))
    rows = np.ones(5, bool)
    for weighting in ("epochs", "events"):
        fine = against_even(events, content, rows, weighting, ["a", "b"])
        made = against_even(
            events, content.reshape(5, 9, 5, 4).sum(axis=3), rows, weighting, ["a", "b"]
        )
        np.testing.assert_allclose(coarser_log(fine.log, 5), made.log, rtol=1e-12)
        np.testing.assert_allclose(
            coarser_log(fine.by_animal, 5), made.by_animal, rtol=1e-12
        )


def test_the_animals_mark_is_its_median_and_middle_95_percent():
    xy = np.column_stack([np.arange(101.0), -np.arange(101.0)])
    mark = animal_mark(xy)
    assert mark.shape == (3, 2)
    assert mark[0].tolist() == [50.0, -50.0]
    assert mark[1].tolist() == pytest.approx([2.5, -97.5])
    assert mark[2].tolist() == pytest.approx([97.5, -2.5])
    assert np.isnan(animal_mark(np.empty((0, 2)))).all()


def test_the_marks_are_stored_beside_the_maps_column_by_column():
    """Each page's marks follow its maps (``drawn_values``): the animal over
    each column's events of each kind; NaN where a page draws none (the
    contrast's change, the recency page). Across a switch in the frame by
    history the animal's patch keeps its place, so its columns carry the
    animal's mark and no dots; in the strict frame, dots and no mark."""
    table = _six_events()
    xy = np.column_stack([np.arange(6.0), 10 + np.arange(6.0)])
    data = map_events(table, own_arm_content(6), xy)
    pages = content_map_pages(data, "history", "epochs")
    marks, values = drawn_marks(pages), drawn_values(pages)
    assert set(marks) == set(values)
    for name, (titles, _) in values.items():
        assert marks[name].shape == (len(titles), 2, 3, 2)
    # since arrival, under 2 s: event 1 (No SWR) and event 3 (SWR)
    since = marks["since_arrival"]
    assert since[0, 0, 0].tolist() == [0.0, 10.0]
    assert since[0, 1, 0].tolist() == [2.0, 12.0]
    # 3.5 to 5 s: no event
    assert np.isnan(since[2]).all()
    assert np.isnan(marks["first_visit"][2]).all()
    assert np.isnan(marks["recent_visits"]).all()
    across = next(p for p in pages if p.name == "across_switch")
    assert isinstance(across, MapPage) and across.dots is None
    last = across.titles.index("last visit\nbefore the move")
    # the last visit before the move: events 1 (No SWR) and 3 (SWR)
    assert marks["across_switch"][last, :, 0].tolist() == [[0.0, 10.0], [2.0, 12.0]]
    strict = _across_switch(table, "strict")
    assert strict.dots is not None and all(m is None for m in strict.marks)
