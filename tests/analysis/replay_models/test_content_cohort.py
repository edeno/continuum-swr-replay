"""The content series' cohort step (``content_cohort``): the rows, their
covariates by hand, and the parts the other series read."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models import content_cohort as cc
from continuum_swr_replay.analysis.replay_models import covariate_timing
from continuum_swr_replay.analysis.replay_models.covariate_timing import (
    assert_predictor_timing,
)
from continuum_swr_replay.analysis.replay_models.visit_covariates import (
    PORT_BELIEFS,
    PORT_VARIANCES,
)
from continuum_swr_replay.parameters import DECODE_SAMPLE_S
from tests.support._content_series_tables import (
    event_arm_rows,
    port_experiences,
    synthetic_sessions,
    visit_table,
)

KEY = ("a1", "20200101", "02_r1")


def _rows(starts: list[float]) -> pd.DataFrame:
    """Two rows per event (enough for the step), one event per start."""
    return pd.DataFrame(
        {
            cc.UNIT: [f"e{i}" for i, _ in enumerate(starts) for _ in range(2)],
            cc.EVENT_START: [t for t in starts for _ in range(2)],
        }
    )


def _listed(starts: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "event_start_s": starts,
            "reason": "no at-risk time",
            "in_default_set": True,
        }
    )


def test_the_listed_starts_leave_out_their_events_and_count_them():
    kept, counts = cc.leave_out_not_at_risk(
        {KEY: _rows([1.0, 2.0, 3.0])}, {KEY: _listed([2.0])}
    )
    assert kept[KEY][cc.UNIT].unique().tolist() == ["e0", "e2"]
    assert counts["a1/20200101/02_r1"]["events"] == 1


def test_two_listed_starts_matching_one_event_are_refused():
    # the two starts are within the design's tolerance of one event
    gap = cc.TIME_TOLERANCE_S / 2
    with pytest.raises(ValueError, match="same event"):
        cc.leave_out_not_at_risk(
            {KEY: _rows([1.0, 2.0])}, {KEY: _listed([2.0, 2.0 + gap])}
        )


def test_a_repeated_listed_start_is_refused():
    with pytest.raises(ValueError, match="listed more than once"):
        cc.leave_out_not_at_risk({KEY: _rows([1.0, 2.0])}, {KEY: _listed([2.0, 2.0])})


def test_session_rows_split_by_session_in_sorted_order() -> None:
    rows = pd.DataFrame(
        {
            "animal": ["b", "a", "a"],
            "session_date": ["2", "1", "1"],
            "epoch": ["02_r1", "04_r2", "02_r1"],
            cc.UNIT: ["x", "y", "z"],
        }
    )
    sessions = cc.session_rows(rows)
    assert list(sessions) == [
        ("a", "1", "02_r1"),
        ("a", "1", "04_r2"),
        ("b", "2", "02_r1"),
    ]
    assert sessions[("a", "1", "04_r2")][cc.UNIT].tolist() == ["y"]


# --- The rows: roles and the track's rules -----------------------------------


def test_previous_only_when_it_differs_from_current() -> None:
    role = cc.assign_roles(
        np.array([1, 2, 1, 2, 7]),
        np.array([1.0, 1.0, 1.0, 1.0, 1.0]),
        np.array([2.0, 2.0, 1.0, np.nan, 7.0]),
    )
    assert role.tolist() == ["current", "previous", "current", "other_leaf", "trunk"]


def _candidates(n_events: int = 2) -> pd.DataFrame:
    """Nine rows per event, the current arm 1, the shares even."""
    return pd.DataFrame(
        {
            cc.UNIT: np.repeat([f"e{i}" for i in range(n_events)], 9),
            cc.ARM: np.tile(np.arange(9), n_events),
            "occupancy_well_arm": 1.0,
            cc.RESPONSE: 1.0 / 9.0,
        }
    )


def test_well_formed_candidates_pass() -> None:
    cc.check_candidates(_candidates())


@pytest.mark.parametrize(
    "change, match",
    [
        (
            lambda t: t.assign(candidate_arm=t[cc.ARM].replace({8: -1})),
            "outside the nine",
        ),
        (
            lambda t: t[~((t[cc.UNIT] == t[cc.UNIT].iloc[0]) & (t[cc.ARM] == 3))],
            "exactly one row",
        ),
        (lambda t: t.assign(occupancy_well_arm=6.0), "leaf arm of the visited well"),
        (lambda t: t.assign(arm_fraction=0.2), "sum to one"),
    ],
)
def test_the_track_rules_are_checked(change, match) -> None:
    """A junction place bin is not an arm; each well touches one leaf arm."""
    with pytest.raises(ValueError, match=match):
        cc.check_candidates(change(_candidates()))


# --- The covariates, by hand --------------------------------------------------


def test_an_arms_reward_history_does_not_count_the_current_visit():
    port = np.array([0, 1, 0, 2, 0])
    rewarded = np.array([True, False, False, True, True])
    # an event in visit 4 (well 0, rewarded): its own visit is not counted
    arms = np.array([0, 1, 2, 3, 6])
    lags = cc.arm_reward_lags(np.full(5, 4), arms, port, rewarded)
    assert lags.shape == (5, 10)
    np.testing.assert_array_equal(lags[0, :3], [-0.5, 0.5, 0.0])  # visits 2, 0
    np.testing.assert_array_equal(lags[1, :2], [-0.5, 0.0])  # visit 1
    np.testing.assert_array_equal(lags[2, :2], [0.5, 0.0])  # visit 3
    np.testing.assert_array_equal(lags[3], 0.0)  # never visited
    np.testing.assert_array_equal(lags[4], 0.0)  # a trunk arm
    # in visit 2 (well 0) only visit 0 is before it
    np.testing.assert_array_equal(
        cc.arm_reward_lags(np.array([2]), np.array([0]), port, rewarded)[0, :2],
        [0.5, 0.0],
    )


def test_an_arms_familiarity_marks_each_earlier_visit_that_exists():
    # well 0 visited at 0, 2, 4, 6: in visit 7 it has three... four earlier
    port = np.array([0, 1, 0, 2, 0, 3, 0, 4])
    arms = np.array([0, 1, 2, 5, 6])
    lags = cc.arm_visit_lags(np.full(5, 6), arms, port)
    assert lags.shape == (5, 10)
    # well 0 before visit 6: visits 4, 2, 0 (the current visit not counted)
    np.testing.assert_array_equal(lags[0], [1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(lags[1], [1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(lags[2], [1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(lags[3], 0.0)  # never visited
    np.testing.assert_array_equal(lags[4], 0.0)  # a trunk arm


def test_the_familiarity_and_history_columns_are_on_the_far_well_rows_only():
    """The lead's decision of 2026-12-11: familiarity and reward history act
    on the wells of the other patches (the previous well among them when it
    is in another patch)."""
    table, pe, visits = synthetic_sessions(n_visits=40, seed=2)
    rows = cc.content_rows(
        table, pe, visits, reference_log_duration=cc.reference_log_duration(table)
    ).rows
    far = (rows[cc.PLACE] == "far_well").to_numpy()
    familiar = rows[list(cc.ARM_VISIT_LAGS)].to_numpy()
    rewards = rows[list(cc.ARM_REWARD_LAGS)].to_numpy()
    assert not familiar[~far].any() and not rewards[~far].any()
    assert familiar[far].any()
    # on a far-well row: 1 exactly where its reward history has a visit
    np.testing.assert_array_equal(familiar[far], (rewards[far] != 0).astype(float))
    # an arm never visited has no visit back at any lag
    never = far & (rows[cc.FAR_VISITED].to_numpy() == 0)
    assert never.any() and not familiar[never].any()
    # the previous well is a far well on the first visit after a switch
    previous_far = (rows[cc.ROLE] == "previous").to_numpy() & far
    assert previous_far.any()
    assert (rows.loc[previous_far, cc.FAR_VISITED] == 1).all()


def test_the_patch_left_is_that_before_the_last_switch():
    left = cc.left_patch_of(np.array([1, 1, 2, 2, 3, 1]))
    np.testing.assert_array_equal(left, [np.nan, np.nan, 1, 1, 2, 3])


def test_the_next_patch_is_that_after_the_next_switch():
    nxt = cc.next_patch_of(np.array([1, 1, 2, 2, 3, 1, 1]))
    np.testing.assert_array_equal(nxt, [2, 2, 3, 3, 1, np.nan, np.nan])
    assert cc.next_patch_of(np.array([], dtype=int)).size == 0


def test_the_places_by_hand():
    # current well 2 (patch 2, trunk 7): its other well 3, the trunks 6 and 8
    # of patches 1 and 3, the wells 0, 1, 4, 5 of the other patches
    place = cc.assign_places(np.arange(9), np.full(9, 2))
    assert place.tolist() == [
        "far_well",
        "far_well",
        "current",
        "near_well",
        "far_well",
        "far_well",
        "far_trunk",
        "near_trunk",
        "far_trunk",
    ]
    assert set(cc.PLACES) == {*cc.EFFECT_PLACES, cc.REFERENCE_PLACE}


def test_the_place_columns_mark_one_place_per_row():
    table, pe, visits = synthetic_sessions(n_visits=40, seed=2)
    rows = cc.content_rows(
        table, pe, visits, reference_log_duration=cc.reference_log_duration(table)
    ).rows
    marks = rows[list(cc.PLACE_COLUMNS.values())].to_numpy()
    np.testing.assert_array_equal(marks.sum(axis=1), 1.0)
    per_event = rows.groupby(cc.UNIT)[list(cc.PLACE_COLUMNS.values())].sum()
    expected = {"current": 1, "near_well": 1, "near_trunk": 1, "far_trunk": 2}
    for place, n in {**expected, "far_well": 4}.items():
        assert (per_event[cc.PLACE_COLUMNS[place]] == n).all(), place
    # the current place is the current role; the roles stay for the mPFC series
    np.testing.assert_array_equal(
        rows[cc.CUR].to_numpy() == 1, (rows[cc.ROLE] == "current").to_numpy()
    )


def test_the_current_well_columns_are_effect_coded_on_the_current_row():
    table, pe, visits = synthetic_sessions(n_visits=40, seed=2)
    rows = cc.content_rows(
        table, pe, visits, reference_log_duration=cc.reference_log_duration(table)
    ).rows
    coded = rows[list(cc.CURRENT_WELL_COLUMNS.values())].to_numpy()
    current = rows[cc.CUR].to_numpy() == 1
    assert not coded[~current].any()
    arm = rows.loc[current, cc.ARM].to_numpy()
    for j, w in enumerate(cc.CURRENT_WELL_COLUMNS):
        expected = (arm == w).astype(float) - (arm == 5).astype(float)
        np.testing.assert_array_equal(coded[current, j], expected)


def test_the_current_wells_value_is_on_every_row_of_its_event():
    table, pe, visits = synthetic_sessions(n_visits=30, seed=4)
    rows = cc.content_rows(
        table, pe, visits, reference_log_duration=cc.reference_log_duration(table)
    ).rows
    current = rows[rows[cc.CUR] == 1].set_index(cc.UNIT)[cc.VALUE_ARM]
    np.testing.assert_array_equal(
        rows[cc.VALUE_CURRENT].to_numpy(), current.loc[rows[cc.UNIT]].to_numpy()
    )


def _switch_session(events):
    """Five visits: wells 0, 1 (patch 1), 2, 3 (patch 2), 4 (patch 3)."""
    wells, rewarded = [0, 1, 2, 3, 4], np.array([True, False, True, False, True])
    pe = port_experiences(wells, rewarded)
    visits = visit_table(KEY, pe)
    table = event_arm_rows(KEY, wells, rewarded, pe, events)
    return table, {KEY: pe}, visits


def test_the_patch_switch_columns_by_place_and_on_the_patch_just_left():
    # an event in each visit (visit v runs 10 v + 1 to 10 v + 7 s)
    table, pe, visits = _switch_session(
        [(v, 10.0 * v + 3.0, 0.05, False) for v in range(5)]
    )
    rows = cc.content_rows(
        table, pe, visits, reference_log_duration=cc.reference_log_duration(table)
    ).rows
    by_event = {e: part.set_index(cc.ARM) for e, part in rows.groupby(cc.UNIT)}
    # visits 0 and 1: before the first switch, no curve applies
    for e in (1, 2):
        part = by_event[e]
        assert not part[list(cc.PATCH_SWITCH_APPLIES.values())].to_numpy().any()
        assert not part[list(cc.FIRST_VISIT.values())].to_numpy().any()
    # visit 2 (well 2): the first visit after the switch from patch 1
    part = by_event[3]
    applies = cc.PATCH_SWITCH_APPLIES
    assert part[applies["current"]].to_numpy().nonzero()[0].tolist() == [2]
    assert part.index[part[applies["near_well"]] == 1].tolist() == [3]
    assert part.index[part[applies["near_trunk"]] == 1].tolist() == [7]
    assert part.index[part[applies["far_trunk"]] == 1].tolist() == [6, 8]
    assert part.index[part[applies[cc.LEFT_PATCH]] == 1].tolist() == [0, 1]
    for p in cc.SWITCH_PLACES:
        np.testing.assert_array_equal(
            part[cc.FIRST_VISIT[p]].to_numpy(), part[applies[p]].to_numpy()
        )
    # the previous well (1) is a far well, recently visited
    assert part.loc[1, cc.PLACE] == "far_well" and part.loc[1, cc.ROLE] == "previous"
    # visit 3: the switch curves apply, the first visit does not
    part = by_event[4]
    assert part[applies["current"]].sum() == 1
    assert not part[list(cc.FIRST_VISIT.values())].to_numpy().any()


def test_the_curve_before_a_switch_is_on_the_next_patchs_leaf_arms():
    table, pe, visits = _switch_session(
        [(v, 10.0 * v + 3.0, 0.05, False) for v in range(5)]
    )
    rows = cc.content_rows(
        table, pe, visits, reference_log_duration=cc.reference_log_duration(table)
    ).rows
    by_event = {e: part.set_index(cc.ARM) for e, part in rows.groupby(cc.UNIT)}
    applies = cc.BEFORE_SWITCH_APPLIES
    # visits 0 and 1 (patch 1): the next patch is 2 (wells 2, 3)
    for e, until in ((1, 1.0), (2, 0.0)):
        part = by_event[e]
        assert part.index[part[applies] == 1].tolist() == [2, 3]
        assert (part[cc.UNTIL_PATCH_SWITCH] == until).all()
    # visit 4 (patch 3, the last): no later switch
    assert by_event[5][applies].sum() == 0


def _hand_session(events, *, since_rule=(0.0, 5.0, 9.0)):
    """Three visits (wells 0, 2, 3; the second rewarded) and the events."""
    wells, rewarded = [0, 2, 3], np.array([False, True, False])
    pe = port_experiences(wells, rewarded)
    visits = visit_table(KEY, pe)
    visits[cc.SINCE_RULE_CHANGE] = list(since_rule)
    visits[cc.AFTER_RULE_CHANGE] = [0.0, 1.0, 1.0]
    table = event_arm_rows(KEY, wells, rewarded, pe, events)
    return table, {KEY: pe}, visits


def test_an_event_that_crosses_its_final_poke_out_takes_its_visits_values():
    # visit 1 runs 11 to 17 s, its pump at 11.5 s; the event starts at 16.9 s
    # and ends after the final poke-out
    table, pe, visits = _hand_session([(1, 16.9, 0.5, False)])
    rows = cc.content_rows(
        table, pe, visits, reference_log_duration=cc.reference_log_duration(table)
    ).rows
    assert (rows["visit_context"] == "spans_visit_end").all()
    assert (rows[cc.REWARD] == 1.0).all()
    assert (rows[cc.TRIAL] == 1.0).all()
    assert (rows[cc.SINCE_RULE_CHANGE] == 5.0).all()
    np.testing.assert_allclose(rows[cc.LEAVING], 0.1)
    current = rows[cc.CUR] == 1
    assert rows.loc[current, cc.ARM].tolist() == [2]
    applies = cc.RULE_CHANGE_APPLIES
    assert rows.loc[current, applies["current"]].tolist() == [1.0]
    assert (rows.loc[~current, applies["current"]] == 0).all()
    # each place's curve on that place's rows
    for place, column in applies.items():
        on = rows[cc.PLACE_COLUMNS[place]] == 1
        assert (rows.loc[on, column] == 1).all() and (rows.loc[~on, column] == 0).all()


def test_the_rows_carry_the_tables_event_end_and_duration():
    """An event's end is its last sample (the table's ``event_end_s``) and its
    duration the table's ``event_duration_s``: a one-sample event ends where
    it starts and lasts one sample interval."""
    table, pe, visits = _hand_session(
        [(1, 11.2, 0.05, False), (1, 12.0, DECODE_SAMPLE_S, True)]
    )
    rows = cc.content_rows(
        table, pe, visits, reference_log_duration=cc.reference_log_duration(table)
    ).rows
    got = rows.groupby(cc.UNIT)[[cc.EVENT_START, cc.EVENT_END, cc.EVENT_DURATION]]
    want = table.groupby("event_id")[
        ["event_start_s", "event_end_s", "event_duration_s"]
    ]
    np.testing.assert_array_equal(got.first().to_numpy(), want.first().to_numpy())
    assert (got.nunique() == 1).all(axis=None)
    one_sample = rows[rows[cc.UNIT] == 2]
    np.testing.assert_array_equal(one_sample[cc.EVENT_END], 12.0)
    np.testing.assert_array_equal(one_sample[cc.EVENT_DURATION], DECODE_SAMPLE_S)


def test_rew_is_zero_before_the_pump_onset_and_on_the_current_row_only():
    # the pump of visit 1 is at 11.5 s
    table, pe, visits = _hand_session([(1, 11.2, 0.05, False), (1, 12.0, 0.05, True)])
    rows = cc.content_rows(
        table, pe, visits, reference_log_duration=cc.reference_log_duration(table)
    ).rows
    first = rows[rows[cc.UNIT] == 1]
    second = rows[rows[cc.UNIT] == 2]
    assert (first[cc.REWARD] == 0).all() and (second[cc.REWARD] == 1).all()
    assert second[cc.REW_X_CUR].tolist() == [0, 0, 1, 0, 0, 0, 0, 0, 0]
    # rew by place: wells 3 (near), the trunks 7 (near) and 6, 8 (far)
    by_place = {p: second[c].tolist() for p, c in cc.REW_X_PLACE.items()}
    assert by_place["near_well"] == [0, 0, 0, 1, 0, 0, 0, 0, 0]
    assert by_place["near_trunk"] == [0, 0, 0, 0, 0, 0, 0, 1, 0]
    assert by_place["far_trunk"] == [0, 0, 0, 0, 0, 0, 1, 0, 1]
    assert not first[list(cc.REW_X_PLACE.values())].to_numpy().any()


def test_the_recency_is_clipped_at_its_curves_range():
    """The animal is back at its first well after 210 visits elsewhere: the
    current well (212 trials) and the near well, never visited, are both at the
    end of the curve's range."""
    key = ("a1", "20200101", "02_r1")
    wells = [0] + [2, 3] * 105 + [0]
    rewarded = np.zeros(len(wells), dtype=bool)
    pe = port_experiences(wells, rewarded)
    start = float(pe["arrival_time"].iloc[-1]) + 2.0
    table = event_arm_rows(
        key, wells, rewarded, pe, [(len(wells) - 1, start, 0.05, False)]
    )
    rows = cc.content_rows(
        table, {key: pe}, visit_table(key, pe), reference_log_duration=0.0
    ).rows.set_index(cc.ARM)
    np.testing.assert_allclose(
        rows.loc[[0, 1], cc.SINCE_VISIT], np.log(cc.RECENCY_TRIALS[1])
    )
    assert rows.loc[0, cc.WELL_VISITED] == 1
    assert rows.loc[1, cc.NEVER_VISITED["near_well"]] == 1


def test_recency_is_on_every_leaf_row_and_acts_on_the_visited_wells():
    table, pe, visits = synthetic_sessions(n_visits=40, seed=2)
    rows = cc.content_rows(
        table, pe, visits, reference_log_duration=cc.reference_log_duration(table)
    ).rows
    leaf = rows[cc.LEAF] == 1
    assert (rows.loc[~leaf, cc.SINCE_VISIT] == 0).all()
    assert (rows.loc[leaf, cc.SINCE_VISIT] >= np.log(2)).all()
    # the recency curve's rows: every well with an earlier visit, counted
    # from the port experiences by hand
    (experiences,) = pe.values()
    port = experiences["port"].to_numpy(dtype=int)
    seen = np.zeros(len(rows), dtype=bool)
    count = np.zeros(len(rows))
    for i, (visit, arm) in enumerate(zip(rows[cc.VISIT], rows[cc.ARM], strict=True)):
        earlier = np.flatnonzero(port[: int(visit)] == arm)
        seen[i] = earlier.size > 0
        count[i] = visit - (earlier[-1] if earlier.size else -1) + 1
    np.testing.assert_array_equal(rows[cc.WELL_VISITED], (seen & leaf).astype(float))
    np.testing.assert_allclose(
        np.exp(rows.loc[leaf, cc.SINCE_VISIT]), np.clip(count[leaf], *cc.RECENCY_TRIALS)
    )
    # a term for the current and the near well not visited before
    for place, column in cc.NEVER_VISITED.items():
        on = (rows[cc.PLACE] == place) & ~seen
        assert on.any()
        np.testing.assert_array_equal(rows[column], on.astype(float))
    assert not [c for c in rows.columns if c.startswith("_")]
    far = rows[cc.PLACE] == "far_well"
    assert (rows.loc[~far, cc.FAR_VISITED] == 0).all()
    assert rows.loc[far, cc.FAR_VISITED].between(0, 1).all()
    assert (rows.loc[rows[cc.FAR_VISITED] == 0, cc.EVIDENCE_ARM] == 0).all()
    assert (rows.groupby(cc.UNIT).size() == 9).all()


def test_left_patch_marks_the_leaf_arms_of_the_patch_left():
    # wells 0 (patch 1), 2 (patch 2), 3 (patch 2): visits 1 and 2 left patch 1
    table, pe, visits = _hand_session([(0, 2.0, 0.05, False), (2, 22.0, 0.05, False)])
    rows = cc.content_rows(
        table, pe, visits, reference_log_duration=cc.reference_log_duration(table)
    ).rows
    assert rows.loc[rows[cc.UNIT] == 1, cc.LEFT_PATCH].sum() == 0
    later = rows[rows[cc.UNIT] == 2]
    assert later.loc[later[cc.LEFT_PATCH] == 1, cc.ARM].tolist() == [0, 1]
    # the previous well (2) is in the current patch, not the one left
    assert later.loc[later[cc.ARM] == 2, cc.ROLE].tolist() == ["previous"]


def test_an_arms_reward_history_on_the_rows_is_that_of_the_port_experiences():
    table, pe, visits = synthetic_sessions(n_visits=40, seed=3)
    rows = cc.content_rows(
        table, pe, visits, reference_log_duration=cc.reference_log_duration(table)
    ).rows
    experiences = pe[KEY]
    far = rows[rows[cc.PLACE] == "far_well"]
    for _, row in far.sample(30, random_state=0).iterrows():
        v, arm = int(row[cc.VISIT]), int(row[cc.ARM])
        earlier = experiences[
            (experiences["port"] == arm) & (experiences["experience_id"] < v)
        ]
        coded = np.where(earlier["is_reward"], 0.5, -0.5)[::-1]
        expected = np.zeros(10)
        expected[: min(10, coded.size)] = coded[:10]
        np.testing.assert_array_equal(row[list(cc.ARM_REWARD_LAGS)], expected)


def test_len_is_read_against_the_cohorts_median_when_given():
    table, pe, visits = synthetic_sessions(n_visits=30, seed=6)
    plain = cc.content_rows(
        table, pe, visits, reference_log_duration=cc.reference_log_duration(table)
    )
    given = cc.content_rows(table, pe, visits, reference_log_duration=-3.0)
    assert given.reference_log_duration == -3.0
    np.testing.assert_allclose(
        given.rows[cc.LEN] - plain.rows[cc.LEN], plain.reference_log_duration + 3.0
    )


def test_clocks_that_disagree_with_the_visit_are_refused():
    table, pe, visits = _hand_session([(1, 12.0, 0.05, False)])
    table[cc.ARRIVAL] = table[cc.ARRIVAL] + 0.01
    with pytest.raises(ValueError, match="clocks disagree"):
        cc.content_rows(
            table, pe, visits, reference_log_duration=cc.reference_log_duration(table)
        )


def test_an_event_whose_visit_has_no_row_in_the_visit_table_is_refused():
    table, pe, visits = _hand_session([(1, 12.0, 0.05, False)])
    with pytest.raises(ValueError, match="no covariate row"):
        cc.content_rows(
            table,
            pe,
            visits[visits["well_visit_id"] != 1],
            reference_log_duration=cc.reference_log_duration(table),
        )


def _missing_session():
    """Three events (all No SWR), the first in visit 1, the second in visit 0
    and the third in visit 2: in visit 1 the value of well 0 is missing and the
    uncertainty of wells 0 and 4, in visit 2 the value of every well and the
    rule change."""
    table, pe, visits = _hand_session(
        [(1, 12.0, 0.05, False), (0, 2.0, 0.05, False), (2, 22.0, 0.05, False)]
    )
    visits = visits.set_index("well_visit_id")
    visits.loc[0, PORT_BELIEFS[1]] = 0.7  # else every value is still 0.5
    visits.loc[1, PORT_BELIEFS[0]] = np.nan
    visits.loc[1, [PORT_VARIANCES[0], PORT_VARIANCES[4]]] = np.nan
    visits.loc[2, [*PORT_BELIEFS, cc.SINCE_RULE_CHANGE]] = np.nan
    visits.loc[0, cc.AFTER_RULE_CHANGE] = 1.0
    visits = visits.reset_index()
    return table, pe, visits


def test_missing_covariates_are_kept_on_the_rows_and_counted():
    table, pe, visits = _missing_session()
    cohort = cc.content_rows(
        table, pe, visits, reference_log_duration=cc.reference_log_duration(table)
    )
    rows = cohort.rows
    leaf = rows[cc.LEAF] == 1
    # missing on the leaf rows as given; a trunk row is 0
    assert rows.loc[~leaf, [cc.VALUE_ARM, cc.UNCERT_ARM]].eq(0.0).all().all()
    assert rows.loc[leaf, cc.VALUE_ARM].isna().sum() == 1 + 6
    assert rows.loc[leaf, cc.UNCERT_ARM].isna().sum() == 2
    counts = cohort.counts["No SWR"]
    assert counts["value_missing"] == {"rows": 7, "events": 2}
    assert counts["uncertainty_missing"] == {"rows": 2, "events": 1}
    assert counts["rule_change_missing_events"] == 1
    # an unknown rule change: the curve does not apply, its count is filled
    third = rows[rows[cc.UNIT] == 3]
    assert third[cc.SINCE_RULE_CHANGE].isna().all()
    assert (third[list(cc.RULE_CHANGE_APPLIES.values())] == 0).all().all()
    assert (third[cc.LOG_COUNT[cc.SINCE_RULE_CHANGE]] == 0).all()
    # a known one after the change applies on the current row
    second = rows[rows[cc.UNIT] == 2]
    current = second[cc.CUR] == 1
    assert second.loc[current, cc.RULE_CHANGE_APPLIES["current"]].item() == 1


def test_the_values_are_the_visits_whatever_stop_the_event_is_in():
    """Each leaf arm's value and uncertainty are its well's in the visit's row,
    not the event-arm table's, which are of the event's own stop: at an epoch's
    last visit that stop can lie after the behavior model's last trial."""
    table, pe, visits = synthetic_sessions(n_visits=20, seed=2)
    beliefs = [cc.VALUE_ARM, cc.UNCERT_ARM]
    last = table["well_visit_id"] == table["well_visit_id"].max()
    table.loc[last & (table["candidate_arm"] < 6), beliefs] = np.nan
    rows = cc.content_rows(
        table, pe, visits, reference_log_duration=cc.reference_log_duration(table)
    ).rows
    leaf = rows[rows[cc.LEAF] == 1]
    of = visits.set_index("well_visit_id").loc[leaf[cc.VISIT].astype(int)]
    at = (np.arange(len(leaf)), leaf[cc.ARM].to_numpy(dtype=int))
    for column, ports in zip(beliefs, (PORT_BELIEFS, PORT_VARIANCES), strict=True):
        np.testing.assert_array_equal(leaf[column], of[list(ports)].to_numpy()[at])
    assert leaf[beliefs].notna().all().all()


def test_the_candidate_arm_columns_pass_the_timing_check() -> None:
    """The columns the cohort holds about each candidate arm are known before
    the event (``covariate_timing``)."""
    assert_predictor_timing(cc.CANDIDATE_ARM_COLUMNS)
    assert {cc.VALUE_ARM, cc.UNCERT_ARM} <= set(cc.CANDIDATE_ARM_COLUMNS)


def test_the_cohort_refuses_a_candidate_arm_column_known_after_the_outcome(
    monkeypatch,
) -> None:
    """The cohort step runs the timing check: a candidate-arm column that the
    catalog classes as post-outcome is refused before any row is made."""
    table, pe, visits = synthetic_sessions(n_visits=20, seed=2)
    monkeypatch.setattr(
        covariate_timing, "POST_OUTCOME", covariate_timing.POST_OUTCOME | {cc.VALUE_ARM}
    )
    with pytest.raises(ValueError, match="post-outcome"):
        cc.content_rows(
            table, pe, visits, reference_log_duration=cc.reference_log_duration(table)
        )
