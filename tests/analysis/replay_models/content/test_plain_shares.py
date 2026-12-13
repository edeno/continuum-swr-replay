"""The observed content shares by class of arm: hand tables."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from continuum_swr_replay.analysis.replay_models import content_cohort as cc
from continuum_swr_replay.analysis.replay_models.content import plain_shares as ps
from continuum_swr_replay.data_loaders.constants import ALL_ARMS
from continuum_swr_replay.parameters import DECODE_SAMPLE_S


@pytest.mark.parametrize(
    ("current", "expected"),
    [
        # patch 1: wells 0 and 1, trunk 6
        (0, {0: "current", 1: "near_well", 6: "near_trunk", 7: "far_trunk",
             8: "far_trunk", 2: "far_well", 3: "far_well", 4: "far_well",
             5: "far_well"}),
        # patch 2: wells 2 and 3, trunk 7
        (3, {3: "current", 2: "near_well", 7: "near_trunk", 6: "far_trunk",
             8: "far_trunk", 0: "far_well", 1: "far_well", 4: "far_well",
             5: "far_well"}),
        # patch 3: wells 4 and 5, trunk 8
        (5, {5: "current", 4: "near_well", 8: "near_trunk", 6: "far_trunk",
             7: "far_trunk", 0: "far_well", 1: "far_well", 2: "far_well",
             3: "far_well"}),
    ],
)  # fmt: skip
def test_the_classes_are_the_models_places_by_hand(current, expected):
    """The classes are the content model's places (the lead, 2026-12-13): by
    hand for a well of each patch, and the same as the model's own rule
    (``content_cohort.assign_places``) for every arm."""
    assert ps.arm_classes(current) == expected
    arms = np.asarray(ALL_ARMS)
    places = cc.assign_places(arms, np.full(arms.shape, current))
    assert ps.arm_classes(current) == dict(
        zip(arms.tolist(), places.tolist(), strict=True)
    )


def test_the_classes_are_the_places_and_partition_the_nine_arms():
    assert set(ps.ARM_CLASSES) == set(cc.PLACES)
    assert ps.ARM_CLASSES[0] == "current" and ps.ARM_CLASSES[-1] == cc.REFERENCE_PLACE
    for current in range(6):
        classes = ps.arm_classes(current)
        assert sorted(classes) == list(ALL_ARMS)
        counts = {c: list(classes.values()).count(c) for c in ps.ARM_CLASSES}
        assert counts == {
            "current": 1, "near_well": 1, "near_trunk": 1, "far_trunk": 2,
            "far_well": 4,
        }  # fmt: skip
    with pytest.raises(ValueError, match="current well"):
        ps.arm_classes(6)


def _event(
    event, visit, current, previous, shares, t_arr, t_leave, rew, rewarded, length=0.05
):
    """Nine rows of one event (the content series' columns the table reads),
    ``length`` s long (its duration; its end is its last sample, one sample
    interval before its start plus its duration)."""
    roles = []
    for arm in ALL_ARMS:
        if arm == current:
            roles.append("current")
        elif previous is not None and arm == previous:
            roles.append("previous")
        elif arm >= 6:
            roles.append("trunk")
        else:
            roles.append("other_leaf")
    return pd.DataFrame(
        {
            cc.UNIT: event,
            cc.VISIT: float(visit),
            cc.ARM: list(ALL_ARMS),
            cc.ROLE: roles,
            cc.CUR: [float(a == current) for a in ALL_ARMS],
            cc.RESPONSE: shares,
            cc.ARRIVAL: t_arr,
            cc.LEAVING: t_leave,
            cc.EVENT_START: 100.0 * visit + t_arr,
            cc.EVENT_END: 100.0 * visit + t_arr + length - DECODE_SAMPLE_S,
            cc.EVENT_DURATION: length,
            cc.REWARD: float(rew),
            cc.VISIT_REWARDED: float(rewarded),
            cc.KIND: "No SWR",
        }
    )


def _hand_session():
    one = np.eye(9)
    return pd.concat(
        [
            # visit 0 at well 0 (no previous well), unrewarded: all on arm 0
            _event(0, 0, 0, None, one[0], 0.5, 2.0, 0, 0),
            # visit 1 at well 1, previous well 0 (same patch), rewarded after
            # the pump: half on the other well's arm of patch 1 (the previous
            # well's), half on the trunk of patch 1
            _event(1, 1, 1, 0, 0.5 * one[0] + 0.5 * one[6], 0.5, 2.0, 1, 1),
            _event(2, 1, 1, 0, 0.25 * one[2] + 0.75 * one[8], 0.5, 0.1, 1, 1),
            # far beyond the arrival clock's range
            _event(3, 1, 1, 0, one[1], 30.0, 0.1, 1, 1),
        ],
        ignore_index=True,
    )


def test_each_events_shares_on_the_classes_sum_to_one():
    events = ps.event_class_shares(_hand_session())
    np.testing.assert_allclose(events[list(ps.ARM_CLASSES)].sum(axis=1), 1.0)
    first, second, third, fourth = events.to_dict("records")
    assert first["current"] == 1.0
    assert second["near_well"] == 0.5 and second["near_trunk"] == 0.5
    assert third["far_well"] == 0.25
    assert third["far_trunk"] == 0.75
    assert fourth["current"] == 1.0
    assert events["state"].tolist() == [0, 2, 2, 2]


def test_the_observed_shares_by_cell_with_their_counts_and_the_minimum():
    key = ("a1", "20200101", "02_r1")
    table = ps.observed_shares({key: _hand_session()}, "arrival", min_events=2)
    # every cell kept: the clock's and the open one, in each state
    points, _, labels = ps.share_cells("arrival")
    assert len(table) == len(ps.STATES) * len(labels)
    rewarded = table[table["state"] == "rewarded"]
    full = rewarded[rewarded["events"] == 2]
    (row,) = full.itertuples()
    assert row.visits == 1 and row.why_no_value == ""
    np.testing.assert_allclose(row.share_near_well, 0.25)
    np.testing.assert_allclose(row.share_near_trunk, 0.25)
    np.testing.assert_allclose(row.share_far_well, 0.125)
    np.testing.assert_allclose(row.share_far_trunk, 0.375)
    # the open cell holds the event 30 s after arrival, kept with its counts
    open_cell = rewarded[rewarded["cell"] == ps.OPEN_CELL].iloc[0]
    assert open_cell["events"] == 1 and np.isnan(open_cell["point"])
    assert open_cell["why_no_value"] == "fewer than 2 events"
    assert np.isnan(open_cell["share_current"])
    # every event, every state: the four events are counted
    assert table.loc[table["state"] == "all", "events"].sum() == 4
    assert table.loc[table["state"] == "unrewarded", "events"].sum() == 1


def test_the_leaving_axis_has_its_own_cells():
    key = ("a1", "20200101", "02_r1")
    table = ps.observed_shares({key: _hand_session()}, "leaving", min_events=1)
    of_all = table[(table["state"] == "all") & (table["events"] > 0)]
    # leaving 2.0 s (two events) and 0.1 s (two events); none beyond 3 s
    assert of_all["events"].tolist() == [2, 2]
    assert (of_all["cell_end_s"] <= 3.0).all()
    with pytest.raises(ValueError, match="axis"):
        ps.observed_shares({key: _hand_session()}, "drift")


def test_the_summary_over_animals_is_the_mean_of_the_animals_with_a_value():
    """No animal's missing cell hides the mean (the lead, 2026-12-02): the
    mean is over the animals with a value, their number kept."""
    rows = []
    for animal, share, n in (("a", 0.2, 30), ("b", 0.4, 30), ("c", 0.9, 5)):
        for cell, events in (("0", n), ("1", 30)):
            rows.append(
                {
                    "animal": animal,
                    "kind": "SWR",
                    "state": "all",
                    "axis": "arrival",
                    "cell": cell,
                    "point": 1.0,
                    "cell_start_s": 0.0,
                    "cell_end_s": 2.0,
                    "events": events,
                    "visits": 3,
                    **{f"share_{c}": share for c in ps.ARM_CLASSES},
                    **{f"share_per_arm_{c}": share for c in ps.ARM_CLASSES},
                    **{f"arms_{c}": 1.0 for c in ps.ARM_CLASSES},
                    **{f"events_with_{c}": events for c in ps.ARM_CLASSES},
                    **{f"events_without_{c}": 0 for c in ps.ARM_CLASSES},
                    "why_no_value": "" if events >= 20 else "fewer than 20 events",
                    "events_without_clock": 1,
                }
            )
    shares = pd.DataFrame(rows)
    shares.loc[shares["why_no_value"] != "", [f"share_{c}" for c in ps.ARM_CLASSES]] = (
        np.nan
    )
    summary = ps.summarize_observed_shares(shares).set_index("cell")
    # cell 0: c has too few events; the mean is a's and b's
    np.testing.assert_allclose(summary.loc["0", "share_current"], (0.2 + 0.4) / 2)
    assert summary.loc["0", "n_animals_with_value"] == 2
    assert summary.loc["0", "n_animals_with_value_current"] == 2
    assert summary.loc["0", "animals_without_value"] == "c"
    assert summary.loc["0", "events"] == 65
    np.testing.assert_allclose(summary.loc["1", "share_current"], 0.5)
    assert summary.loc["1", "n_animals"] == 3
    assert summary.loc["1", "share_current_low"] < 0.5
    assert summary.loc["1", "events_with_current"] == 90
    assert summary.loc["1", "events_without_clock"] == 3
    # a class one animal lacks: the mean of the other two, counted per class
    shares.loc[
        (shares["cell"] == "1") & (shares["animal"] == "a"), "share_near_well"
    ] = np.nan
    summary = ps.summarize_observed_shares(shares).set_index("cell")
    np.testing.assert_allclose(summary.loc["1", "share_near_well"], (0.4 + 0.9) / 2)
    assert summary.loc["1", "n_animals_with_value_near_well"] == 2
    np.testing.assert_allclose(summary.loc["1", "share_current"], 0.5)
    # one animal alone gives a mean and no interval
    alone = shares[shares["animal"] == "a"]
    summary = ps.summarize_observed_shares(alone).set_index("cell")
    np.testing.assert_allclose(summary.loc["1", "share_current"], 0.2)
    assert np.isnan(summary.loc["1", "share_current_low"])


def test_an_event_with_no_clock_value_enters_no_cell_and_is_counted():
    key = ("a1", "20200101", "02_r1")
    rows = _hand_session()
    rows.loc[rows[cc.UNIT] == 3, cc.ARRIVAL] = np.nan  # the event 30 s in
    table = ps.observed_shares({key: rows}, "arrival", min_events=1)
    assert table.loc[table["state"] == "all", "events"].sum() == 3
    open_cell = table[(table["cell"] == ps.OPEN_CELL) & (table["state"] == "all")]
    assert open_cell["events"].tolist() == [0]
    # the event is rewarded after the pump: counted on every row of its state
    without = table.groupby("state")["events_without_clock"].unique()
    assert without["all"].tolist() == [1]
    assert without["rewarded"].tolist() == [1]
    assert without["unrewarded"].tolist() == [0]
    summary = ps.summarize_observed_shares(table)
    assert (summary.loc[summary["state"] == "all", "events_without_clock"] == 1).all()


def test_each_event_keeps_its_own_kind_in_a_frame_of_both_kinds():
    one = np.eye(9)
    rows = pd.concat(
        [
            _event(0, 0, 0, None, one[0], 0.5, 2.0, 0, 0),
            _event(1, 0, 0, None, one[3], 0.5, 2.0, 0, 0).assign(**{cc.KIND: "SWR"}),
        ],
        ignore_index=True,
    )
    key = ("x", "20200101", "02_r1")
    table = ps.observed_shares({key: rows}, "arrival", min_events=1)
    of_all = table[(table["state"] == "all") & (table["events"] > 0)]
    by_kind = of_all.set_index("kind")
    assert by_kind.loc["No SWR", "events"] == 1
    assert by_kind.loc["SWR", "events"] == 1
    assert by_kind.loc["No SWR", "share_current"] == 1.0
    assert by_kind.loc["SWR", "share_far_well"] == 1.0


def _without_near_well_row(rows: pd.DataFrame) -> pd.DataFrame:
    """The hand session without event 0's row of arm 1 (its near well), as a
    fit's rows may leave an arm out."""
    drop = (rows[cc.UNIT] == 0) & (rows[cc.ARM] == 1)
    return rows[~drop].reset_index(drop=True)


def test_a_class_with_no_row_for_an_event_is_not_a_zero_share():
    """With its nine rows an event has every class; a class with no row of
    the event has no share (NaN), not zero."""
    events = ps.event_class_shares(_hand_session())
    assert events[list(ps.ARM_CLASSES)].notna().all().all()
    first = ps.event_class_shares(_without_near_well_row(_hand_session())).iloc[0]
    assert np.isnan(first["near_well"]) and first["arms_near_well"] == 0
    assert first["far_well"] == 0.0 and first["current"] == 1.0


def test_the_class_mean_reads_only_the_events_that_have_the_class():
    key = ("a1", "20200101", "02_r1")
    rows = _without_near_well_row(_hand_session())
    # event 1 to the arrival cell of event 0 (0.5 s): one cell, two events,
    # one with a near-well row (share 0.5) and one without
    rows.loc[rows[cc.UNIT] == 1, cc.REWARD] = 0.0
    rows.loc[rows[cc.UNIT] == 1, cc.VISIT_REWARDED] = 0.0
    table = ps.observed_shares({key: rows}, "arrival", min_events=1)
    row = table[(table["state"] == "unrewarded") & (table["events"] == 2)].iloc[0]
    np.testing.assert_allclose(row["share_near_well"], 0.5)
    assert row["events_with_near_well"] == 1
    assert row["events_without_near_well"] == 1
    assert row["events_with_current"] == 2
    assert row["events_without_current"] == 0
    # with a minimum of 2, the near well has too few events for a mean
    table = ps.observed_shares({key: rows}, "arrival", min_events=2)
    row = table[(table["state"] == "unrewarded") & (table["events"] == 2)].iloc[0]
    assert np.isnan(row["share_near_well"])
    np.testing.assert_allclose(row["share_current"], 0.5)


def test_a_one_sample_event_lasts_one_sample_interval():
    """The length is the event's duration (the table's ``event_duration_s``),
    not its end less its start: a one-sample event ends where it starts."""
    one = np.eye(9)
    rows = _event(0, 0, 0, None, one[0], 0.5, 2.0, 0, 0, length=DECODE_SAMPLE_S)
    np.testing.assert_array_equal(rows[cc.EVENT_END], rows[cc.EVENT_START])
    events = ps.event_class_shares(rows)
    np.testing.assert_array_equal(events[ps.EVENT_DURATION], [DECODE_SAMPLE_S])


def test_the_length_axis_reads_each_events_duration_in_equal_linear_cells():
    key = ("a1", "20200101", "02_r1")
    one = np.eye(9)
    rows = pd.concat(
        [
            _event(0, 0, 0, None, one[0], 0.5, 2.0, 0, 0, length=0.012),
            _event(1, 0, 0, None, 0.5 * one[0] + 0.5 * one[3], 1.0, 1.5, 0, 0, 0.013),
            _event(2, 0, 0, None, one[3], 1.5, 1.0, 0, 0, length=0.3),
            _event(3, 0, 0, None, one[0], 1.8, 0.5, 0, 0, length=2.0),
        ],
        ignore_index=True,
    )
    events = ps.event_class_shares(rows)
    np.testing.assert_allclose(events[ps.EVENT_DURATION], [0.012, 0.013, 0.3, 2.0])
    points, edges, labels = ps.share_cells(ps.LENGTH)
    # 25 ms cells from 0 to 0.4 s, each point its middle, one open cell
    np.testing.assert_allclose(edges[:-1], np.arange(17) * 0.025)
    np.testing.assert_allclose(points[:-1], (np.arange(16) + 0.5) * 0.025)
    assert np.isinf(edges[-1]) and np.isnan(points[-1])
    assert labels[0] == "0" and labels[-1] == ps.OPEN_CELL
    table = ps.observed_shares({key: rows}, ps.LENGTH, min_events=1)
    of_all = table[(table["state"] == "all") & (table["events"] > 0)]
    # 12 and 13 ms share the first cell; 0.3 s its own (0.3 to 0.325 s);
    # 2 s the open cell
    assert of_all["events"].tolist() == [2, 1, 1]
    assert of_all["cell"].tolist() == ["0", "12", ps.OPEN_CELL]
    np.testing.assert_allclose(of_all["share_current"], [0.75, 0.0, 1.0])
    assert set(table["axis"]) == {ps.LENGTH}


@pytest.mark.parametrize(
    ("n_samples", "cell"), [(99, "7"), (100, "8"), (125, "10"), (150, "12")]
)
def test_a_length_on_a_cell_edge_is_in_the_cell_that_starts_there(n_samples, cell):
    """Lengths are whole samples, made as last - first + one sample on epoch
    seconds near 1.58e9, so a length on a cell's lower edge (100 samples:
    0.2 s) can fall a float step below it; it is in the cell that starts
    there. 99 samples is a whole sample below the edge."""
    first = 1.58e9 + 1234.5678
    last = first + (n_samples - 1) * DECODE_SAMPLE_S
    length = last - first + DECODE_SAMPLE_S
    rows = _event(0, 0, 0, None, np.eye(9)[0], 0.5, 2.0, 0, 0, length=length)
    key = ("a1", "20200101", "02_r1")
    table = ps.observed_shares({key: rows}, ps.LENGTH, min_events=1)
    of_all = table[(table["state"] == "all") & (table["events"] > 0)]
    assert of_all["cell"].tolist() == [cell]


def _recency_rows(animal_shift=0.0):
    """Hand rows: an event's other-leaf rows (``oth`` 1), visited (with their
    log trials since the arm's last visit) or never visited, and a
    current-arm row that the table must not read."""
    rows = []
    for event, visit, oth, never, trials, share in (
        (0, 0, 1, 0, 3.0, 0.2),
        (0, 0, 1, 0, 50.0, 0.1),
        (0, 0, 1, 1, 2.0, 0.9),  # never visited: left out, counted
        (0, 0, 0, 0, 1.0, 0.5),  # the current arm: not an other-leaf row
        (1, 1, 1, 0, 3.0, 0.4 + animal_shift),
        (1, 1, 1, 0, 400.0, 0.3),  # clipped to 200: the open cell
    ):
        rows.append(
            {
                cc.UNIT: event,
                cc.VISIT: float(visit),
                cc.KIND: "SWR",
                cc.OTH: float(oth),
                cc.NEVER_X_OTH: float(never) if oth else 0.0,
                cc.SINCE_VISIT: np.log(min(trials, 200.0)) if oth else 0.0,
                cc.RESPONSE: share,
            }
        )
    return pd.DataFrame(rows)


def test_the_recency_shares_read_each_visited_other_well_arm_per_arm():
    key = ("a1", "20200101", "02_r1")
    table = ps.observed_recency_shares({key: _recency_rows()}, min_events=2)
    points, edges = ps.recency_cells()
    # cells of 5 trials from 0 to 100, each point its middle, one open cell
    np.testing.assert_allclose(edges[:-1], np.arange(21) * 5.0)
    np.testing.assert_allclose(points[:-1], np.arange(20) * 5.0 + 2.5)
    assert np.isinf(edges[-1]) and np.isnan(points[-1])
    assert len(table) == len(points)  # every cell kept, one kind
    by_cell = table.set_index("cell")
    # 3 trials (0 to 5): two rows of two events, the mean of their shares
    np.testing.assert_allclose(by_cell.loc[0, "share"], 0.3)
    assert by_cell.loc[0, "rows"] == 2 and by_cell.loc[0, "events"] == 2
    assert by_cell.loc[0, "why_no_value"] == ""
    # 50 trials (50 to 55, read back from its log): one row, below the minimum
    assert np.isnan(by_cell.loc[10, "share"])
    assert by_cell.loc[10, "rows"] == 1
    assert by_cell.loc[10, "why_no_value"] == "fewer than 2 rows"
    assert by_cell.loc[20, "rows"] == 1  # 200 trials: the open cell
    assert table["rows"].sum() == 4
    assert (table["rows_never_visited"] == 1).all()


def test_the_recency_shares_read_another_share_column_in_the_same_cells():
    """``share`` names the rows' column read in place of the observed share
    (the model's predicted share, ``content.checks.PREDICTED``): the
    same cells and counts, that column's means."""
    key = ("a1", "20200101", "02_r1")
    rows = _recency_rows()
    observed = ps.observed_recency_shares({key: rows}, min_events=2)
    other = ps.observed_recency_shares(
        {key: rows.assign(p=rows[cc.RESPONSE] / 2)}, min_events=2, share="p"
    )
    pd.testing.assert_frame_equal(
        other.drop(columns="share"), observed.drop(columns="share")
    )
    np.testing.assert_allclose(other["share"], observed["share"] / 2)


def test_the_recency_summary_is_given_only_where_every_animal_has_a_value():
    cohort = {
        ("a1", "20200101", "02_r1"): _recency_rows(),
        ("a2", "20200101", "02_r1"): _recency_rows(animal_shift=0.2),
    }
    table = ps.observed_recency_shares(cohort, min_events=2)
    summary = ps.summarize_observed_recency_shares(table).set_index("cell")
    np.testing.assert_allclose(summary.loc[0, "share"], (0.3 + 0.4) / 2)
    assert summary.loc[0, "share_low"] < summary.loc[0, "share"]
    assert summary.loc[0, "n_animals"] == 2
    assert np.isnan(summary.loc[10, "share"])
    assert summary.loc[10, "n_animals_without_value"] == 2
    assert summary.loc[0, "rows"] == 4


def test_a_width_gives_wider_cells_over_the_same_range():
    """With ``width`` 1 s the time since arrival is in cells of 1 s from 0 to
    10 s, each point its middle, and the open cell; an event at 0.7 s and one
    at 1.2 s fall in cells 0 and 1."""
    points, edges, labels = ps.share_cells("arrival", ps.WIDE_ARRIVAL_CELL_S)
    np.testing.assert_allclose(edges[:-1], np.arange(11.0))
    np.testing.assert_allclose(points[:-1], np.arange(10) + 0.5)
    assert np.isinf(edges[-1]) and labels[-1] == ps.OPEN_CELL
    key = ("a1", "20200101", "02_r1")
    one = np.eye(9)
    rows = pd.concat(
        [
            _event(0, 0, 0, None, one[0], 0.7, 2.0, 0, 0),
            _event(1, 0, 0, None, one[3], 1.2, 1.5, 0, 0),
        ],
        ignore_index=True,
    )
    table = ps.observed_shares({key: rows}, "arrival", width=1.0)
    of_all = table[(table["state"] == "all") & (table["events"] > 0)]
    assert of_all["cell"].tolist() == ["0", "1"]
    np.testing.assert_allclose(of_all["share_current"], [1.0, 0.0])


#: The visits of the hand session around a patch switch (``_switch_session``):
#: well 0 then well 1 in patch 1, a switch, then well 2 and well 3 in patch 2,
#: the session's last patch. Each visit's counts (since the switch into its
#: patch, after the session's first switch; until the switch out of it, in a
#: stay that a switch ends).
_SWITCH_VISITS = {
    0: {"since": 0, "after": 0, "until": 1, "before": 1},
    1: {"since": 1, "after": 0, "until": 0, "before": 1},
    2: {"since": 0, "after": 1, "until": 1, "before": 0},
    3: {"since": 1, "after": 1, "until": 0, "before": 0},
}


def _switch_session() -> pd.DataFrame:
    """Five events in the four visits of :data:`_SWITCH_VISITS`, with each
    visit's counts on every row of its events."""
    one = np.eye(9)
    rows = pd.concat(
        [
            # visit 0 at well 0: all on its own arm
            _event(0, 0, 0, None, one[0], 0.5, 2.0, 0, 0),
            # visit 1 at well 1: half on well 0's arm (the near well), half on
            # trunk 6 (the near trunk); then a quarter on arm 2 (a far well)
            # and three quarters on trunk 8 (a far trunk)
            _event(1, 1, 1, 0, 0.5 * one[0] + 0.5 * one[6], 0.5, 2.0, 1, 1),
            _event(2, 1, 1, 0, 0.25 * one[2] + 0.75 * one[8], 0.5, 0.1, 1, 1),
            # visit 2 at well 2, the first after the switch: half on its own
            # arm, half on well 0's arm (the patch just left: a far well)
            _event(3, 2, 2, 1, 0.5 * one[2] + 0.5 * one[0], 0.5, 2.0, 0, 0),
            # visit 3 at well 3: all on well 2's arm (the near well)
            _event(4, 3, 3, 2, one[2], 0.5, 2.0, 0, 0),
        ],
        ignore_index=True,
    )
    visit = rows[cc.VISIT].astype(int)
    columns = {
        "since": cc.SINCE_PATCH_SWITCH,
        "after": cc.AFTER_PATCH_SWITCH,
        "until": cc.UNTIL_PATCH_SWITCH,
        "before": cc.BEFORE_PATCH_SWITCH,
    }
    for name, column in columns.items():
        rows[column] = visit.map({v: c[name] for v, c in _SWITCH_VISITS.items()})
    return rows.astype(dict.fromkeys(columns.values(), float))


def test_the_shares_by_the_visits_since_a_switch_by_hand():
    """Only the visits after the session's first switch: the first (0) holds
    event 3, the second (1) event 4; the three events before the switch are
    counted, at no value."""
    key = ("a1", "20200101", "02_r1")
    table = ps.observed_count_shares({key: _switch_session()}, cc.SINCE_PATCH_SWITCH)
    assert table["n"].tolist() == [0.0, 1.0]
    first, second = table.to_dict("records")
    assert first["count"] == cc.SINCE_PATCH_SWITCH and first["kind"] == "No SWR"
    assert first["events"] == 1 and first["visits"] == 1
    assert first["share_current"] == 0.5 and first["share_far_well"] == 0.5
    assert first["share_near_well"] == 0.0
    assert second["share_near_well"] == 1.0 and second["share_current"] == 0.0
    assert (table["events_count_not_applied"] == 3).all()
    assert (table["why_no_value"] == "").all()
    np.testing.assert_allclose(
        table[[f"share_{c}" for c in ps.ARM_CLASSES]].sum(axis=1), 1.0
    )


def test_the_shares_by_the_visits_until_a_switch_with_the_minimum():
    """Only the stay a switch ends: the last visit before it (0) holds events
    1 and 2, the one before (1) event 0; the last patch's two events are
    counted, at no value. With two events at least, the value 1 has none."""
    key = ("a1", "20200101", "02_r1")
    table = ps.observed_count_shares(
        {key: _switch_session()}, cc.UNTIL_PATCH_SWITCH, min_events=2
    ).set_index("n")
    last = table.loc[0.0]
    assert last["events"] == 2 and last["visits"] == 1
    np.testing.assert_allclose(last["share_near_well"], (0.5 + 0.0) / 2)
    np.testing.assert_allclose(last["share_near_trunk"], (0.5 + 0.0) / 2)
    np.testing.assert_allclose(last["share_far_well"], (0.0 + 0.25) / 2)
    np.testing.assert_allclose(last["share_far_trunk"], (0.0 + 0.75) / 2)
    before = table.loc[1.0]
    assert before["events"] == 1 and before["why_no_value"] == "fewer than 2 events"
    assert np.isnan(before["share_current"])
    assert before["events_with_current"] == 1
    assert (table["events_count_not_applied"] == 2).all()


def test_an_event_whose_count_is_missing_is_counted_at_no_value():
    rows = _switch_session()
    rows.loc[rows[cc.UNIT] == 4, cc.SINCE_PATCH_SWITCH] = np.nan
    key = ("a1", "20200101", "02_r1")
    table = ps.observed_count_shares({key: rows}, cc.SINCE_PATCH_SWITCH)
    assert table["n"].tolist() == [0.0]
    assert table["events_count_not_applied"].tolist() == [4]
    with pytest.raises(ValueError, match="count must be one of"):
        ps.observed_count_shares({key: rows}, cc.SINCE_RULE_CHANGE)


def test_the_count_shares_over_animals_by_hand():
    """Two animals: the mean of their means at each value, with the t
    interval; an animal without the value is counted and named."""
    session = _switch_session()
    other = session.copy()
    # the second animal's event 3 all on its own arm
    other.loc[other[cc.UNIT] == 3, cc.RESPONSE] = np.eye(9)[2]
    other = other[other[cc.UNIT] != 4]
    cohort = {
        ("a1", "20200101", "02_r1"): session,
        ("a2", "20200101", "02_r1"): other,
    }
    shares = ps.observed_count_shares(cohort, cc.SINCE_PATCH_SWITCH)
    summary = ps.summarize_observed_count_shares(shares).set_index("n")
    np.testing.assert_allclose(summary.loc[0.0, "share_current"], (0.5 + 1.0) / 2)
    # the t interval over the two animals: t(0.975, 1) times their SD over
    # sqrt(2)
    half = stats.t.ppf(0.975, 1) * np.std([0.5, 1.0], ddof=1) / np.sqrt(2)
    np.testing.assert_allclose(summary.loc[0.0, "share_current_high"], 0.75 + half)
    assert summary.loc[0.0, "n_animals_with_value"] == 2
    assert summary.loc[0.0, "events"] == 2
    one = summary.loc[1.0]
    assert one["n_animals_with_value"] == 1 and one["animals_without_value"] == "a2"
    assert one["share_near_well"] == 1.0 and np.isnan(one["share_near_well_low"])
    assert one["count"] == cc.SINCE_PATCH_SWITCH and one["kind"] == "No SWR"


def _with_oth(rows: pd.DataFrame) -> pd.DataFrame:
    """The ``oth`` column of the hand rows: the other leaf arms."""
    return rows.assign(**{cc.OTH: (rows[cc.ROLE] == "other_leaf").astype(float)})


def test_the_previous_arm_ratio_by_hand():
    """Over the events with a previous well, in a cell of 1 s: the mean share
    on the previous well's arm over the mean share per arm on the other leaf
    arms. Event 1: 0.1 on the previous arm, 0.2 on each of the four other
    leaf arms; event 2: 0.3, and 0.4 on one of four (0.1 per arm): (0.1 +
    0.3) / 2 over (0.2 + 0.1) / 2 = 4 / 3. An event with no previous well is
    left out; a cell whose other arms hold nothing has no ratio and says
    why. Over the animals: the geometric mean of the ratios."""
    one = np.eye(9)
    a1 = pd.concat(
        [
            _event(0, 0, 0, None, one[0], 0.5, 2.0, 0, 0),
            _event(
                1,
                1,
                1,
                0,
                0.1 * one[0] + 0.1 * one[1] + 0.2 * one[2:6].sum(0),
                0.5,
                2.0,
                0,
                0,
            ),  # fmt: skip
            _event(
                2, 1, 1, 0, 0.3 * one[0] + 0.3 * one[1] + 0.4 * one[2], 0.7, 1.8, 0, 0
            ),
            _event(3, 1, 1, 0, one[1], 1.5, 1.0, 0, 0),
        ],
        ignore_index=True,
    )
    a2 = _event(0, 0, 1, 0, 0.1 * one[0] + 0.2 * one[2:6].sum(0) + 0.1 * one[1],
                0.2, 2.0, 0, 0)  # fmt: skip
    a2.loc[a2[cc.ARM] == 0, cc.RESPONSE] = 0.1
    a2.loc[a2[cc.ARM].isin([2, 3, 4, 5]), cc.RESPONSE] = [0.2, 0.2, 0.2, 0.2]
    cohort = {
        ("a1", "20200101", "02_r1"): _with_oth(a1),
        ("a2", "20200101", "02_r1"): _with_oth(a2),
    }
    table = ps.previous_arm_ratio(cohort).set_index(["animal", "cell"])
    first = table.loc[("a1", "0")]
    assert first["events"] == 2
    assert first["share_previous"] == pytest.approx(0.2)
    assert first["share_other_per_arm"] == pytest.approx(0.15)
    assert first["ratio"] == pytest.approx(4 / 3)
    second = table.loc[("a1", "1")]
    assert second["events"] == 1 and np.isnan(second["ratio"])
    assert second["why_no_value"] == "no share on the other arms"
    assert table.loc[("a1", "2"), "why_no_value"] == "no event with a previous well"
    assert table.loc[("a2", "0"), "ratio"] == pytest.approx(0.5)
    summary = ps.summarize_previous_arm_ratio(ps.previous_arm_ratio(cohort))
    cell = summary.set_index("cell").loc["0"]
    assert cell["ratio"] == pytest.approx(np.sqrt(4 / 3 * 0.5))
    assert cell["n_animals_with_value"] == 2


def test_each_event_counts_the_arms_of_each_class():
    """The current well, the near well and the near trunk 1 arm; the far
    trunks 2; the far wells 4, for every event (ARM_CLASSES' order)."""
    one = np.eye(9)
    events = ps.event_class_shares(_hand_session())
    arms = events.set_index(cc.UNIT)[[f"arms_{c}" for c in ps.ARM_CLASSES]]
    assert ps.ARM_CLASSES == (
        "current", "near_well", "near_trunk", "far_trunk", "far_well"
    )  # fmt: skip
    for event in arms.index:
        assert arms.loc[event].tolist() == [1, 1, 1, 2, 4]
    other = ps.event_class_shares(_event(4, 2, 3, 4, one[0], 0.5, 2.0, 0, 0))
    assert other[[f"arms_{c}" for c in ps.ARM_CLASSES]].iloc[0].tolist() == [
        1, 1, 1, 2, 4,
    ]  # fmt: skip


def test_the_per_arm_share_is_each_events_class_share_over_its_arms():
    """The per-arm share of a class in a cell is the mean over its events of
    the class's share divided by the class's arms for that event; the summed
    share's columns stay."""
    key = ("a1", "20200101", "02_r1")
    table = ps.observed_shares({key: _hand_session()}, "arrival", min_events=2)
    rewarded = table[(table["state"] == "rewarded") & (table["events"] == 2)]
    (row,) = rewarded.itertuples()
    # events 1 and 2: 0 and 0.25 on the four arms of the other patches' wells
    np.testing.assert_allclose(row.share_per_arm_far_well, 0.25 / 4 / 2)
    np.testing.assert_allclose(row.share_far_well, 0.125)
    np.testing.assert_allclose(row.share_per_arm_far_trunk, 0.75 / 2 / 2)
    np.testing.assert_allclose(row.share_per_arm_near_well, 0.25)
    np.testing.assert_allclose(row.share_per_arm_near_trunk, 0.25)
    assert row.arms_far_well == 4.0 and row.arms_near_well == 1.0
    summary = ps.summarize_observed_shares(table)
    over = summary[(summary["state"] == "rewarded") & (summary["events"] == 2)]
    np.testing.assert_allclose(over["share_per_arm_far_well"], 0.25 / 4 / 2)
    np.testing.assert_allclose(over["arms_far_well"], 4.0)


def test_the_shares_of_another_column_are_made_as_the_observed_ones():
    """``share`` names the rows' column read (the model's predicted share in
    place of the observed one, ``content.checks.PREDICTED``): the same
    cells and classes; the table equals the observed one when the column
    equals the response, and a uniform predicted share is 1/9 per arm."""
    key = ("a1", "20200101", "02_r1")
    rows = _hand_session()
    observed = ps.observed_shares({key: rows}, "arrival", min_events=1)
    same = ps.observed_shares(
        {key: rows.assign(predicted=rows[cc.RESPONSE])},
        "arrival",
        min_events=1,
        share="predicted",
    )
    pd.testing.assert_frame_equal(observed, same)
    uniform = ps.observed_shares(
        {key: rows.assign(predicted=1 / 9)}, "arrival", min_events=1, share="predicted"
    )
    per_arm = uniform[[f"share_per_arm_{c}" for c in ps.ARM_CLASSES]].to_numpy()
    np.testing.assert_allclose(per_arm[np.isfinite(per_arm)], 1 / 9)


# --- the merged first cell and the stacked shares (Figure 5a to c, the lead,
# 2026-12-04) ---------------------------------------------------------------------


def _random_session(seed: int, n_events: int = 60) -> pd.DataFrame:
    """Events of both kinds at random times after arrival (0 to 9 s), random
    wells and shares, some without a previous well (its role only: the
    classes do not read it)."""
    rng = np.random.default_rng(seed)
    parts = []
    for e in range(n_events):
        current = int(rng.integers(6))
        previous = None if e % 7 == 0 else int((current + 1 + rng.integers(5)) % 6)
        shares = rng.dirichlet(np.full(9, 0.5))
        rows = _event(
            e, e // 3, current, previous, shares,
            float(rng.uniform(0, 9)), float(rng.uniform(0, 4)), 1, 1,
        )  # fmt: skip
        rows[cc.KIND] = "SWR" if e % 2 else "No SWR"
        parts.append(rows)
    return pd.concat(parts, ignore_index=True)


def _cohort():
    return {
        ("a1", "20200101", "02_r1"): _random_session(0),
        ("a2", "20200101", "02_r1"): _random_session(1, 40),
    }


def test_the_merged_first_cell_is_the_mean_over_its_events():
    """An animal's value in the merged cell, from the cells' means weighted
    by their events with the class, is the mean over the events that start
    there, computed directly from each event's class shares."""
    cohort = _cohort()
    table = ps.observed_shares(cohort, "arrival")
    ends = ps.first_cell_ends(table, 8.0, least=0.2)
    merged = ps.merge_first_cells(table, ends)
    assert (ends["cells_merged"] > 1).any()
    for key, rows in cohort.items():
        events = ps.event_class_shares(rows)
        for kind in ("No SWR", "SWR"):
            (end,) = ends.loc[
                (ends["kind"] == kind)
                & (ends["state"] == "all")
                & (ends["axis"] == "arrival"),
                "first_cell_end_s",
            ]
            mine = events[(events["kind"] == kind) & (events[cc.ARRIVAL] < end)]
            (row,) = merged[
                (merged["animal"] == key[0])
                & (merged["kind"] == kind)
                & (merged["state"] == "all")
                & (merged["cell_start_s"] == 0)
            ].itertuples()
            assert row.cell_end_s == end and row.events == len(mine)
            assert row.point == pytest.approx(end / 2)
            for c in ps.ARM_CLASSES:
                has = mine[mine[c].notna()]
                np.testing.assert_allclose(getattr(row, f"share_{c}"), has[c].mean())
                np.testing.assert_allclose(
                    getattr(row, f"share_per_arm_{c}"),
                    (has[c] / has[f"arms_{c}"]).mean(),
                )
                np.testing.assert_allclose(
                    getattr(row, f"arms_{c}"), has[f"arms_{c}"].mean()
                )
                assert getattr(row, f"events_with_{c}") == len(has)
    # the other cells are as they were, and no event is lost
    keys = ["kind", "state", "axis", "animal", "cell"]
    later = merged[merged["cells_merged"] == 1].set_index(keys)
    pd.testing.assert_frame_equal(
        table.set_index(keys).loc[later.index],
        later[table.set_index(keys).columns],
        check_dtype=False,
    )
    totals = [t.groupby(["kind", "state"])["events"].sum() for t in (table, merged)]
    pd.testing.assert_series_equal(*totals)


def test_the_first_cells_are_merged_until_they_hold_the_named_share():
    """The cells from zero are taken until they hold the share of the line's
    events in the drawn range; a first cell that holds it stays alone."""
    rows = []
    for animal, counts in (("a1", [1, 2, 3, 10, 10]), ("a2", [0, 1, 3, 10, 10])):
        for j, n in enumerate(counts):
            rows.append(
                {
                    "animal": animal, "kind": "SWR", "state": "all",
                    "axis": "arrival", "cell": str(j), "point": j + 0.5,
                    "cell_start_s": float(j), "cell_end_s": j + 1.0, "events": n,
                }
            )  # fmt: skip
    rows.append({**rows[-1], "cell": ps.OPEN_CELL, "point": np.nan, "events": 99})
    table = pd.DataFrame(rows)
    # in range (cells ending by 4 s): 1+0, 2+1, 3+3, 10+10 = 30 events
    (row,) = ps.first_cell_ends(table, 4.0, least=0.3).itertuples()
    assert row.events_in_range == 30
    # 1, 4, 10 >= 9: the first three cells, to 3 s
    assert (row.first_cell_end_s, row.cells_merged, row.events) == (3.0, 3, 10)
    (row,) = ps.first_cell_ends(table, 4.0, least=0.01).itertuples()
    assert (row.first_cell_end_s, row.cells_merged) == (1.0, 1)


def test_a_table_made_with_a_threshold_is_not_merged():
    table = ps.observed_shares(_cohort(), "arrival", min_events=3)
    ends = ps.first_cell_ends(table, 8.0)
    with pytest.raises(ValueError, match="threshold"):
        ps.merge_first_cells(table, ends)


def test_the_stacked_shares_sum_to_one_and_count_a_missing_class_as_zero():
    cohort = _cohort()
    table = ps.observed_shares(cohort, "arrival")
    merged = ps.merge_first_cells(table, ps.first_cell_ends(table, 8.0, least=0.2))
    for shares in (table, merged):
        stacked = ps.stacked_class_shares(shares)
        assert len(stacked) > 0
        np.testing.assert_allclose(
            stacked[[f"share_{c}" for c in ps.ARM_CLASSES]].sum(axis=1), 1.0
        )
    # directly: each animal's mean over its events, a missing class 0, then
    # the mean over the animals
    stacked = ps.stacked_class_shares(merged)
    (row,) = stacked[
        (stacked["kind"] == "SWR")
        & (stacked["state"] == "all")
        & (stacked["cell_start_s"] == 0)
    ].itertuples()
    means = []
    for rows in cohort.values():
        events = ps.event_class_shares(rows)
        mine = events[(events["kind"] == "SWR") & (events[cc.ARRIVAL] < row.cell_end_s)]
        means.append(mine[list(ps.ARM_CLASSES)].fillna(0.0).mean())
    expected = pd.concat(means, axis=1).mean(axis=1)
    for c in ps.ARM_CLASSES:
        np.testing.assert_allclose(getattr(row, f"share_{c}"), expected[c])
    assert row.n_animals == 2


def test_the_mean_class_arms_is_over_the_events_that_have_the_class():
    cohort = _cohort()
    table = ps.observed_shares(cohort, "arrival")
    rows = table[table["state"] == "all"]
    events = pd.concat([ps.event_class_shares(r) for r in cohort.values()])
    for c in ps.ARM_CLASSES:
        has = events[events[c].notna()]
        assert ps.mean_class_arms(rows, c) == pytest.approx(has[f"arms_{c}"].mean())
    # the four well arms and the two trunk arms of the other patches
    assert ps.mean_class_arms(rows, "far_well") == 4.0
    assert ps.mean_class_arms(rows, "far_trunk") == 2.0


def test_the_even_share_is_the_mean_arms_over_nine():
    rows = ps.observed_shares(_cohort(), "arrival")
    rows = rows[rows["state"] == "all"]
    for c in ("current", "far_well"):
        assert ps.even_class_share(rows, c) == pytest.approx(
            ps.mean_class_arms(rows, c) / 9
        )
    assert ps.even_class_share(rows, "current") == pytest.approx(1 / 9)
    assert ps.even_class_share(rows, "far_well") == pytest.approx(4 / 9)


def test_the_drawn_merge_is_the_figures_merge_on_each_clock():
    table = pd.concat(
        [ps.observed_shares(_cohort(), axis) for axis in ("arrival", "leaving")]
    )
    merged = ps.merge_drawn_first_cells(table, {"arrival": 8.0})
    assert set(merged["axis"]) == {"arrival"}
    arrival = table[table["axis"] == "arrival"]
    expected = ps.merge_first_cells(arrival, ps.first_cell_ends(arrival, 8.0))
    pd.testing.assert_frame_equal(merged, expected)


def test_the_share_in_a_cell_reads_the_merged_cell_that_holds_it():
    def row(kind, start, end, current):
        return {
            "kind": kind, "state": "all", "axis": "arrival",
            "cell_start_s": start, "cell_end_s": end,
            "share_current": current, "n_animals": 5, "events": 10,
        }  # fmt: skip

    stacked = pd.DataFrame(
        [
            row("SWR", 0.0, 2.0, 0.1),  # a merged first cell
            row("SWR", 2.0, 2.5, 0.2),
            row("No SWR", 0.0, 1.5, 0.3),
            row("No SWR", 1.5, 2.0, 0.4),
            row("No SWR", 2.0, 2.5, 0.5),
        ]
    )
    got = ps.class_share_in_cell(stacked, "current", "all", "arrival", (1.5, 2.0))
    got = got.set_index("kind")
    assert got.loc["SWR", ["share", "cell_start_s", "cell_end_s"]].tolist() == [
        0.1,
        0.0,
        2.0,
    ]
    assert got.loc["No SWR", ["share", "cell_start_s"]].tolist() == [0.4, 1.5]
    with pytest.raises(ValueError, match="not one"):
        ps.class_share_in_cell(stacked, "current", "all", "arrival", (1.0, 2.5))
