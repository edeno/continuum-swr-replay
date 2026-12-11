"""The well-visit time-bin design (``replay_models/visit_design.py``).

The tests run on the hand-built session of
``tests/support/_visit_design_session.py`` (its visits, stops and events are
listed there).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.constants import IN_WELL_VISIT, STARTS_IN_WELL_VISIT
from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    excluded_intervals_by_session,
    read_swr_table,
)
from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    select_visit_context_uncapped,
)
from continuum_swr_replay.analysis.replay_models.series_form import RATE_BIN_S
from continuum_swr_replay.analysis.replay_models.visit_design import (
    EVENT_KINDS,
    VISIT_BIN_COLUMNS,
    past_events_in_visit,
    visit_timebins,
)
from continuum_swr_replay.decoding.identifiers import (
    format_epoch_identifier,
    nwb_file_name,
)
from continuum_swr_replay.intervals import intersect, subtract, total_duration
from continuum_swr_replay.parameters import (
    DECODE_SAMPLE_S,
    NON_LOCAL_DEAD_TIME_S,
    NON_LOCAL_MIN_GAP_S,
)
from continuum_swr_replay.paths import table_path
from continuum_swr_replay.session_cache import (
    cached_port_experiences,
)
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS
from tests.support._visit_design_session import (
    BIN_S,
    EXCLUDED,
    SESSION,
    VISITS,
    hand_events,
    hand_port_experiences,
    hand_stop_table,
)

LAGS = [f"known_reward_outcome_lag_{j}" for j in range(1, 11)]

#: The dead time after an event's end (s): one decode sample, 2 ms.
DEAD = NON_LOCAL_DEAD_TIME_S
#: The shortest end-to-start gap (s): two decode samples, 4 ms.
MIN_GAP = NON_LOCAL_MIN_GAP_S


def _bins(kind: str | None, events: pd.DataFrame | None = None) -> pd.DataFrame:
    return visit_timebins(
        hand_stop_table(),
        hand_events() if events is None else events,
        hand_port_experiences(),
        kind=kind,
        bin_s=BIN_S,
        excluded_intervals=EXCLUDED,
    )


def _bin_at(bins: pd.DataFrame, start: float) -> pd.Series:
    rows = bins[np.isclose(bins["bin_start_s"], start)]
    assert len(rows) == 1, start
    return rows.iloc[0]


def _in_visit_blocked_seconds(events: pd.DataFrame, dead: float = DEAD) -> float:
    """Seconds of the events and of the dead time after each (``[start, end +
    dead)``) inside the stops' analyzed in-visit time."""
    stops = hand_stop_table()
    analyzed = subtract(
        stops[["stop_start", "stop_end"]].to_numpy(),
        EXCLUDED[["start_time", "end_time"]].to_numpy(),
    )
    blocked = events[["event_start_s", "event_end_s"]].to_numpy() + [0.0, dead]
    return total_duration(intersect(intersect(analyzed, VISITS), blocked))


def test_clocks_and_labels_per_bin() -> None:
    bins = _bins("SWR")
    assert list(bins.columns) == list(VISIT_BIN_COLUMNS)
    inside = bins[bins["visit_context"] == IN_WELL_VISIT]
    visit = inside["well_visit_id"].to_numpy(dtype=int)
    s = inside["time_since_visit_start_s"].to_numpy()
    u = inside["time_until_visit_end_s"].to_numpy()
    m = inside["time_until_stretch_end_s"].to_numpy()
    # s + u is the visit's length in every bin
    np.testing.assert_allclose(s + u, VISITS[visit, 1] - VISITS[visit, 0])
    # m is the time to the stretch's end clipped at the poke-out, so m <= u
    center = (inside["bin_start_s"] + inside["bin_end_s"]).to_numpy() / 2
    stop_end = inside["stop_id"].map(hand_stop_table().set_index("stop_id")["stop_end"])
    np.testing.assert_allclose(
        m, np.minimum(stop_end.to_numpy(), VISITS[visit, 1]) - center
    )
    assert np.all(m <= u + 1e-12)
    # the stop that crosses the poke-out: m equals u; visit 1's last stop ends
    # 0.5 s before its poke-out: m is u less 0.5 s
    crossing = inside["stop_id"].eq(102).to_numpy()
    np.testing.assert_allclose(m[crossing], u[crossing])
    last = inside["stop_id"].eq(104).to_numpy()
    np.testing.assert_allclose(u[last] - m[last], 0.5)
    # the in-visit bins of each stop and their stretch index (a design with
    # no events, which drops no bin at a stop's ends)
    no_events = _bins("No SWR", hand_events().iloc[:0])
    extent = no_events[no_events["visit_context"] == IN_WELL_VISIT].groupby("stop_id")
    in_visit_s = extent["bin_end_s"].max() - extent["bin_start_s"].min()
    np.testing.assert_allclose(
        in_visit_s.loc[[100, 101, 102, 104]], [0.5, 1.0, 0.5, 3.5]
    )
    assert inside.groupby("stop_id")["visit_stretch_index"].first().to_dict() == {
        100: 0,
        101: 1,
        102: 2,
        104: 0,
    }
    # no bin crosses a visit boundary or touches excluded time
    for start, end in VISITS:
        assert not ((bins["bin_start_s"] < start) & (bins["bin_end_s"] > start)).any()
        assert not ((bins["bin_start_s"] < end) & (bins["bin_end_s"] > end)).any()
    assert not ((bins["bin_start_s"] < 22.2) & (bins["bin_end_s"] > 22.0)).any()
    # bins outside the visits: their stop's label, the time after a final
    # poke-out "after_visit_at_well"; no visit, no clocks
    outside = bins[bins["visit_context"] != IN_WELL_VISIT]
    assert outside.groupby("stop_id")["visit_context"].unique().map(list).to_dict() == {
        100: ["spans_visit_start"],
        102: ["after_visit_at_well"],
        103: ["track_leaf_arm"],
    }
    assert outside["well_visit_id"].isna().all()
    assert outside["visit_stretch_index"].isna().all()
    clocks = [
        "time_since_visit_start_s",
        "time_until_visit_end_s",
        "time_until_stretch_end_s",
    ]
    assert outside[clocks].isna().all().all()
    assert not inside[clocks].isna().any().any()
    # the selection keeps exactly the in-visit bins
    selected = select_visit_context_uncapped(bins)
    pd.testing.assert_frame_equal(selected, inside.reset_index(drop=True))


def test_at_risk_excludes_ongoing_events() -> None:
    no_swr = _bins("No SWR")
    swr = _bins("SWR")
    # the No SWR event 11.55 - 11.6 covers half of its bin
    assert _bin_at(no_swr, 11.5)["exposure"] == pytest.approx(0.05)
    assert _bin_at(no_swr, 11.5)["count"] == 1
    # the two kinds share the at-risk time: the SWR design's bin is the same
    # half, with no SWR start
    assert _bin_at(swr, 11.5)["exposure"] == pytest.approx(0.05)
    assert _bin_at(swr, 11.5)["count"] == 0
    # the SWR event 11.25 - 11.45: half of the bin it starts in, the next bin
    # wholly inside it (dropped), and the half of the one it ends in less the
    # dead time after its end (11.45 - 11.454)
    assert _bin_at(swr, 11.2)["exposure"] == pytest.approx(0.05)
    assert _bin_at(swr, 11.2)["count"] == 1
    assert not np.isclose(swr["bin_start_s"], 11.3).any()
    assert _bin_at(swr, 11.4)["exposure"] == pytest.approx(0.05 - DEAD)
    assert _bin_at(swr, 11.4)["risk_start_s"] == pytest.approx(11.45 + DEAD)
    # the No SWR event ends on the edge 11.6: its dead time is in the next bin
    assert _bin_at(swr, 11.6)["exposure"] == pytest.approx(BIN_S - DEAD)
    assert _bin_at(swr, 11.6)["risk_start_s"] == pytest.approx(11.6 + DEAD)
    # and the No SWR design drops the same bins
    assert not np.isclose(no_swr["bin_start_s"], 11.3).any()
    assert _bin_at(no_swr, 11.2)["exposure"] == pytest.approx(0.05)
    # an event that starts on a bin edge (20.5) is counted in the bin that
    # ends there, which holds the at-risk time before it
    assert _bin_at(swr, 20.4)["count"] == 1
    assert _bin_at(swr, 20.4)["exposure"] == pytest.approx(BIN_S)
    assert not np.isclose(swr["bin_start_s"], 20.5).any()


def test_reward_lags_are_the_outcomes_known_at_each_bin() -> None:
    """A bin's lags are the outcomes known at its left edge: the visit's own
    outcome is lag 1 from the first bin that starts at or after it became
    known, in the stop that began before the poke-in too."""
    bins = _bins("SWR")
    start = bins["bin_start_s"].to_numpy()
    lag1, lag2, lag3 = (bins[LAGS[j]].to_numpy() for j in range(3))
    # nothing known before visit 0's omission at 10.25 s
    before = start < 10.25
    assert np.isnan(bins.loc[before, LAGS].to_numpy()).all()
    # stop 0 started at 9.5 s, before visit 0's poke-in at 10.0 s: its bins
    # from 10.3 s carry the omission it became known of (the bin 10.2 - 10.3
    # holds the boundary and keeps what was known at 10.2 s)
    stop0 = bins[bins["stop_id"] == 100].set_index("bin_start_s")[LAGS[0]]
    assert np.isnan(stop0[stop0.index < 10.25]).all()
    assert stop0[stop0.index > 10.25].eq(0.0).all()
    assert (stop0.index > 10.25).sum() == 2
    # visit 1's reward at 21.05 s: lag 1 rewarded and lag 2 the omission from
    # the first bin that starts after it; the bin that holds it keeps lag 1
    middle = (start >= 10.25) & (start < 21.05)
    assert (lag1[middle] == 0.0).all() and np.isnan(lag2[middle]).all()
    after = start >= 21.05
    assert after.any()
    assert (lag1[after] == 1.0).all() and (lag2[after] == 0.0).all()
    assert np.isnan(lag3[after]).all()
    assert lag1[np.isclose(start, 21.0)].item() == 0.0
    assert lag1[np.isclose(start, 21.1)].item() == 1.0


def test_visits_that_disagree_with_the_port_experiences_are_refused() -> None:
    stops = hand_stop_table()
    stops.loc[0, "visit_first_poke_in_s"] = 9.0
    with pytest.raises(ValueError, match="port experiences"):
        visit_timebins(
            stops,
            hand_events(),
            hand_port_experiences(),
            kind="SWR",
            bin_s=BIN_S,
            excluded_intervals=EXCLUDED,
        )


@pytest.mark.parametrize("kind", sorted(EVENT_KINDS))
def test_exposure_sums_to_in_visit_immobile_seconds(kind: str) -> None:
    """In-visit exposure plus the in-event time of both kinds and the dead
    time after each event inside the in-visit analyzed time is the stops'
    in_visit_immobile_s, 5.3 s, the same for each kind."""
    bins = _bins(kind)
    events = hand_events()
    in_visit = bins.loc[bins["visit_context"] == IN_WELL_VISIT, "exposure"].sum()
    # by hand: the events, SWR 0.2 + 0.1 (12.9 - 13.0) + 0.05 + 0.2 and No SWR
    # 0.1 + 0.05; the dead times after the ends at 10.3, 11.45, 11.6, 20.35
    # and 20.7 (those after 13.1 and 15.3 lie outside the visits)
    assert _in_visit_blocked_seconds(events, dead=0.0) == pytest.approx(0.55 + 0.15)
    assert _in_visit_blocked_seconds(events) == pytest.approx(0.7 + 5 * DEAD)
    assert in_visit == pytest.approx(5.3 - 0.7 - 5 * DEAD)
    assert in_visit + _in_visit_blocked_seconds(events) == pytest.approx(
        hand_stop_table()["in_visit_immobile_s"].sum()
    )


@pytest.mark.parametrize("kind", sorted(EVENT_KINDS))
def test_same_events_as_content(kind: str) -> None:
    """The in-visit bins count exactly the kind's events of the default set,
    each once, in the bin that holds its start."""
    bins = _bins(kind)
    events = hand_events()
    kind_events = events[events["is_swr"] == EVENT_KINDS[kind]]
    default = select_visit_context_uncapped(kind_events)
    selected = select_visit_context_uncapped(bins)
    assert selected["count"].sum() == len(default)
    # each default event's start lies in one selected bin with a count
    starts = default["event_start_s"].to_numpy()
    holds = (selected["bin_start_s"].to_numpy()[:, None] < starts[None, :]) & (
        starts[None, :] <= selected["bin_end_s"].to_numpy()[:, None]
    )
    assert (holds.sum(axis=0) == 1).all()
    assert (selected["count"].to_numpy() == holds.sum(axis=1)).all()
    # no other event is counted in them; every event of the kind is counted once
    assert (selected["count"] > 0).sum() == len(default)
    assert bins["count"].sum() == len(kind_events)
    assert bins.attrs["n_starts_not_at_risk"] == 0


def test_event_at_the_start_of_a_stop_has_no_at_risk_time() -> None:
    """An event that starts on a stop's first sample (a piece start) has no
    at-risk time before it in any bin: it is not counted, and ``attrs`` says
    so."""
    events = pd.concat(
        [
            hand_events(),
            pd.DataFrame(
                {
                    "event_start_s": [11.0],
                    "event_end_s": [11.2],
                    "is_swr": [True],
                    "visit_context": ["in_visit"],
                    "well_visit_id": pd.array([0], dtype="Int64"),
                    "time_since_visit_start_s": [1.0],
                    "time_until_visit_end_s": [2.0],
                }
            ).assign(**SESSION),
        ],
        ignore_index=True,
    )
    bins = _bins("SWR", events)
    assert bins.attrs["n_starts_not_at_risk"] == 1
    assert bins.attrs["starts_not_at_risk_s"] == [11.0]
    assert bins.attrs["n_starts_not_at_risk_by_reason"]["stop_start"] == 1
    assert not np.isclose(bins["bin_start_s"], 11.0).any()
    assert bins["count"].sum() == 5


def _with_swr_events(
    *rows: tuple[float, float, str, int], is_swr: bool = True
) -> pd.DataFrame:
    """The module's events plus events ``(start, end, label, visit)`` of one
    kind (SWR by default)."""
    extra = pd.DataFrame(
        {
            "event_start_s": [row[0] for row in rows],
            "event_end_s": [row[1] for row in rows],
            "is_swr": is_swr,
            "visit_context": [row[2] for row in rows],
            "well_visit_id": pd.array([row[3] for row in rows], dtype="Int64"),
            "time_since_visit_start_s": [row[0] - VISITS[row[3], 0] for row in rows],
            "time_until_visit_end_s": [VISITS[row[3], 1] - row[0] for row in rows],
        }
    ).assign(**SESSION)
    return pd.concat([hand_events(), extra], ignore_index=True)


def test_a_start_at_the_start_of_any_piece_has_no_at_risk_time() -> None:
    """A start is lost at the start of any piece of analyzed time: a stop's
    first sample, a poke-in, or the end of excluded time; ``attrs`` counts
    each reason."""
    events = _with_swr_events(
        (10.0, 10.11, "in_visit", 0),  # on visit 0's poke-in, inside stop 0
        (11.0, 11.2, "in_visit", 0),  # on stop 1's first sample
        (22.2, 22.35, "in_visit", 1),  # where excluded time ends, in stop 4
    )
    bins = _bins("SWR", events)
    assert bins.attrs["n_starts_not_at_risk"] == 3
    np.testing.assert_allclose(bins.attrs["starts_not_at_risk_s"], [10.0, 11.0, 22.2])
    assert bins.attrs["n_starts_not_at_risk_by_reason"] == {
        "stop_start": 1,
        "poke_in": 1,
        "poke_out": 0,
        "excluded_end": 1,
        "after_event": 0,
    }
    assert bins["count"].sum() == 5


def test_exposure_subtracts_events_of_both_kinds() -> None:
    """A No SWR event of 60 ms inside a visit, in 15 ms bins: the four SWR bins
    it covers have no at-risk time and are dropped; the SWR count is
    unchanged."""
    added = _with_swr_events((11.75, 11.81, "in_visit", 0), is_swr=False)

    def _swr_bins(events: pd.DataFrame) -> pd.DataFrame:
        return visit_timebins(
            hand_stop_table(),
            events,
            hand_port_experiences(),
            kind="SWR",
            bin_s=RATE_BIN_S,
            excluded_intervals=EXCLUDED,
        )

    before, after = _swr_bins(hand_events()), _swr_bins(added)
    covered = (after["bin_start_s"] > 11.75 - 1e-9) & (
        after["bin_end_s"] < 11.81 + 1e-9
    )
    assert not covered.any()
    assert len(before) - len(after) == 4
    assert after.attrs["n_bins_not_at_risk"] - before.attrs["n_bins_not_at_risk"] == 4
    assert after["count"].sum() == before["count"].sum()
    assert after.attrs["n_starts_not_at_risk"] == before.attrs["n_starts_not_at_risk"]
    # the bin before keeps its whole length; the bin after loses the dead time
    assert _bin_at(after, 11.735)["exposure"] == pytest.approx(RATE_BIN_S)
    assert _bin_at(after, 11.81)["exposure"] == pytest.approx(RATE_BIN_S - DEAD)


def test_events_of_the_two_kinds_that_overlap_are_refused() -> None:
    events = _with_swr_events((11.4, 11.5, "in_visit", 0), is_swr=False)
    with pytest.raises(ValueError, match="overlap"):
        _bins("SWR", events)


def _before_poke_in_events() -> pd.DataFrame:
    """The module's events plus two in stop 100 before visit 0's first poke-in
    (10.0 s): one wholly before it (9.6 - 9.7 s, ``before_visit_at_well``) and
    one across it (9.9 - 10.05 s, ``spans_visit_start``, with visit 0's id)."""
    extra = pd.DataFrame(
        {
            "event_start_s": [9.6, 9.9],
            "event_end_s": [9.7, 10.05],
            "is_swr": [True, False],
            "visit_context": ["before_visit_at_well", "spans_visit_start"],
            "well_visit_id": pd.array([pd.NA, 0], dtype="Int64"),
            "time_since_visit_start_s": [np.nan, 9.9 - VISITS[0, 0]],
            "time_until_visit_end_s": [np.nan, VISITS[0, 1] - 9.9],
        }
    ).assign(**SESSION)
    return pd.concat([hand_events(), extra], ignore_index=True)


def test_history_is_the_past_events_of_the_visit() -> None:
    """A bin's past events are the events of either kind that start inside
    its visit and ended by its first at-risk instant: an event of the visit in
    another stop is history, one of another visit or one that starts before
    the first poke-in (in the same stop) is not; an event ongoing at a bin's
    left edge that ends inside it is history of that bin at the lag of the
    dead time; one that starts inside a bin and ends at its right edge is
    history only for the bins after it."""
    events = _before_poke_in_events()
    bins = _bins("SWR", events)
    past = past_events_in_visit(bins, events, max_lag_s=5.0)

    def _of(start: float) -> pd.DataFrame:
        row = bins.index[np.isclose(bins["bin_start_s"], start)]
        assert len(row) == 1, start
        return past[past["bin_index"] == row[0]].sort_values("event_end_s")

    # the two events before the poke-in are history of no bin
    assert not np.isin(past["event_start_s"], [9.6, 9.9]).any()
    # stop 100's first in-visit bin: nothing yet
    assert _of(10.1).empty
    # stop 101's first bin: the No SWR event 10.2 - 10.3 of the same visit,
    # in stop 100
    first = _of(11.0)
    assert first["is_swr"].tolist() == [False]
    np.testing.assert_allclose(first["lag_from_end_s"], [0.7])
    # 11.4 - 11.5: the SWR event 11.25 - 11.45 is ongoing at the left edge
    # and ends inside: at-risk from 11.454, after the dead time, the event at
    # the lag of the dead time
    ongoing = _of(11.4)
    np.testing.assert_allclose(ongoing["event_end_s"], [10.3, 11.45])
    np.testing.assert_allclose(ongoing["lag_from_end_s"], [1.15 + DEAD, DEAD])
    # 11.5 - 11.6: the SWR event 11.25 - 11.45 is past; the No SWR event
    # 11.55 - 11.6 ends inside the bin and is not
    middle = _of(11.5)
    np.testing.assert_allclose(middle["event_end_s"], [10.3, 11.45])
    np.testing.assert_allclose(middle["lag_from_end_s"], [1.2, 0.05])
    # 11.9 - 12.0: the three events of the visit, ends known
    last = _of(11.9)
    assert last["is_swr"].tolist() == [False, True, False]
    np.testing.assert_allclose(last["lag_from_end_s"], [1.6, 0.45, 0.3])
    # stop 102 sees the visit's events of stop 100 and 101
    np.testing.assert_allclose(_of(12.5)["event_end_s"], [10.3, 11.45, 11.6])
    # visit 1 sees none of visit 0's events: its first bin has none
    assert _of(20.0).empty
    np.testing.assert_allclose(_of(20.4)["event_start_s"], [20.3])
    # the bins outside the visits have none
    outside = bins.index[bins["well_visit_id"].isna()]
    assert len(outside) and not past["bin_index"].isin(outside).any()
    # the lag window is closed at max_lag_s, on the lag from the event's end
    near = past_events_in_visit(bins, events, max_lag_s=0.35)
    assert near["lag_from_end_s"].max() <= 0.35 + 1e-9
    near_last = near[near["bin_index"] == _of(11.9)["bin_index"].iloc[0]]
    assert near_last["is_swr"].tolist() == [False]
    np.testing.assert_allclose(near_last["event_end_s"], [11.6])


def _rate_bins(events: pd.DataFrame) -> pd.DataFrame:
    return visit_timebins(
        hand_stop_table(),
        events,
        hand_port_experiences(),
        kind="SWR",
        bin_s=RATE_BIN_S,
        excluded_intervals=EXCLUDED,
    )


def test_history_is_read_at_the_bins_first_at_risk_instant() -> None:
    """15 ms bins from 11.0 s. A No SWR event from 11.65 s ends 5 ms into the
    bin 11.705 - 11.72: that bin's at-risk time starts after the dead time,
    at 11.712 (its exposure is the 4 ms from it to the start), and it has the event at
    the lag of the dead time; the next bin has it at 10 ms; the bins the event
    covers are absent; an SWR start in the end bin after the dead time
    (11.716 s) is counted there, with the event in its history. A short event
    inside the bin 11.9 - 11.915 makes its at-risk time two pieces: counted,
    read at the left edge, and history only for the bins after it."""
    events = _with_visit0_events(
        (11.65, 11.71, False), (11.716, 11.75, True), (11.903, 11.909, False)
    )
    bins = _rate_bins(events)
    past = past_events_in_visit(bins, events, max_lag_s=5.0)

    def _past(start: float, end: float) -> pd.DataFrame:
        row = bins.index[np.isclose(bins["bin_start_s"], start)]
        assert len(row) == 1, start
        mine = past[past["bin_index"] == row[0]]
        return mine[np.isclose(mine["event_end_s"], end)]

    end_bin = _bin_at(bins, 11.705)
    assert end_bin["risk_start_s"] == pytest.approx(11.71 + DEAD)
    assert end_bin["exposure"] == pytest.approx(11.716 - (11.71 + DEAD))
    assert end_bin["count"] == 1
    np.testing.assert_allclose(_past(11.705, 11.71)["lag_from_end_s"], [DEAD])
    # the bins the No SWR event covers (11.66 - 11.705) are absent
    covered = (bins["bin_start_s"] > 11.655) & (bins["bin_start_s"] < 11.70)
    assert not covered.any()
    # the bin after the SWR event's end: both at their lags from that instant
    after = _bin_at(bins, 11.75)
    assert after["risk_start_s"] == pytest.approx(11.75 + DEAD)
    np.testing.assert_allclose(_past(11.75, 11.71)["lag_from_end_s"], [0.04 + DEAD])
    np.testing.assert_allclose(_past(11.75, 11.75)["lag_from_end_s"], [DEAD])
    # the two-piece bin: read at its left edge; the short event is history only
    # of the bins after it
    split = _bin_at(bins, 11.9)
    assert split["split_at_risk"] and split["risk_start_s"] == pytest.approx(11.9)
    assert _past(11.9, 11.909).empty
    np.testing.assert_allclose(_past(11.915, 11.909)["lag_from_end_s"], [0.006])
    assert bins.attrs["n_bins_split_at_risk"] == int(bins["split_at_risk"].sum())
    assert bins.attrs["n_bins_split_at_risk"] >= 1
    # an end bin's exposure is exactly the bin's end less the event's end
    alone = _rate_bins(_with_visit0_events((11.65, 11.71, False)))
    np.testing.assert_allclose(_bin_at(alone, 11.705)["exposure"], 11.72 - 11.71 - DEAD)
    np.testing.assert_allclose(_bin_at(alone, 11.705)["risk_start_s"], 11.71 + DEAD)
    np.testing.assert_allclose(
        _past_of(alone, _with_visit0_events((11.65, 11.71, False)), 11.72, 11.71),
        [0.01],
    )
    # every pair ended by its bin's first at-risk instant
    risk = bins.loc[past["bin_index"], "risk_start_s"].to_numpy()
    assert np.all(past["event_end_s"].to_numpy() <= risk + 1e-5)


def _past_of(bins, events, start: float, end: float) -> np.ndarray:
    past = past_events_in_visit(bins, events, max_lag_s=5.0)
    row = bins.index[np.isclose(bins["bin_start_s"], start)]
    mine = past[past["bin_index"].isin(row) & np.isclose(past["event_end_s"], end)]
    return mine["lag_from_end_s"].to_numpy()


def test_a_start_at_the_minimum_gap_is_counted_and_never_sees_its_own_event() -> None:
    """A No SWR event 11.72 - 11.752 s and an SWR event that starts two
    samples after its end (11.756 - 11.758 s), in the 15 ms bin 11.75 -
    11.765: the bin's first at-risk instant is the end of the No SWR event's
    dead time, 11.754 s; the SWR start has the 2 ms from there as its at-risk
    time and is counted in the bin (not in ``starts_not_at_risk``); the bin's
    at-risk time is in two pieces (11.754 - 11.756 and 11.760 - 11.765, 7 ms);
    its history holds the No SWR event at the lag of the dead time and not
    the SWR event counted in it. The same within the 1e-5 s tolerance, on
    either side."""
    base = _rate_bins(hand_events())
    for gap in (0.0, 5e-6, -5e-6):
        start = 11.752 + MIN_GAP + gap
        events = _with_visit0_events((11.72, 11.752, False), (start, 11.758, True))
        bins = _rate_bins(events)
        row = _bin_at(bins, 11.75)
        assert row["risk_start_s"] == pytest.approx(11.752 + DEAD)
        assert row["exposure"] == pytest.approx(
            (start - 11.754) + (11.765 - 11.758 - DEAD), abs=1e-9
        )
        assert row["count"] == 1 and row["split_at_risk"]
        assert bins.attrs["n_starts_not_at_risk"] == base.attrs["n_starts_not_at_risk"]
        assert bins.attrs["n_starts_not_at_risk_by_reason"]["after_event"] == 0
        assert bins["count"].sum() == base["count"].sum() + 1
        np.testing.assert_allclose(_past_of(bins, events, 11.75, 11.752), [DEAD])
        assert _past_of(bins, events, 11.75, 11.758).size == 0


def test_an_event_that_starts_on_a_left_edge_moves_the_first_at_risk_instant() -> None:
    """An SWR event from exactly the left edge 11.75 s to 11.756 s: the bin's
    first at-risk instant is the end of its dead time and the event is in the
    bin's history at the lag of the dead time; its start is counted in the bin
    before, which holds the at-risk time before it."""
    events = _with_visit0_events((11.75, 11.756, True))
    bins = _rate_bins(events)
    left = float(_bin_at(bins, 11.75)["bin_start_s"])
    events = _with_visit0_events((left, 11.756, True))
    bins = _rate_bins(events)
    assert _bin_at(bins, 11.75)["risk_start_s"] == pytest.approx(11.756 + DEAD)
    np.testing.assert_allclose(_past_of(bins, events, 11.75, 11.756), [DEAD])
    assert _bin_at(bins, 11.735)["count"] == 1
    assert _bin_at(bins, 11.75)["count"] == 0


def test_a_bin_is_split_only_when_at_risk_time_follows_the_event() -> None:
    """In the bin 11.75 - 11.765 s: an event 11.752 - 11.756 s leaves at-risk
    time after it and its dead time (two pieces); so does one followed by
    another at the minimum gap that runs past the bin's end (the 2 ms before
    that start are at risk); one 11.752 - 11.78 s that runs past the bin's end
    does not (one piece); one 11.752 - 11.7635 s whose dead time runs past
    the bin's end does not."""
    cases = (
        ([(11.752, 11.756, False)], True),
        ([(11.752, 11.756, False), (11.756 + MIN_GAP, 11.78, True)], True),
        ([(11.752, 11.78, False)], False),
        ([(11.752, 11.7635, False)], False),
    )
    for rows, split in cases:
        bins = _rate_bins(_with_visit0_events(*rows))
        row = _bin_at(bins, 11.75)
        assert bool(row["split_at_risk"]) is split, rows
        assert row["risk_start_s"] == pytest.approx(float(row["bin_start_s"]))


def test_no_counted_start_has_an_event_of_its_bin_history_after_it() -> None:
    """On a session with many close events (each next event starts at the
    minimum gap after the end of the one before, 5e-6 or 2e-5 s later, or
    later still): every start is counted, it lies after its bin's first
    at-risk instant, and every past event of its bin ended at or before it."""
    rng = np.random.default_rng(3)
    rows, t = [], 11.0
    while True:
        gap = MIN_GAP + rng.choice([0.0, 5e-6, 2e-5, 0.002, 0.03])
        start = t + gap
        end = start + rng.uniform(0.002, 0.03)
        if end > 11.95:
            break
        rows.append((start, end, bool(rng.random() < 0.5)))
        t = end
    events = _with_visit0_events(*rows)
    # the module's own event 11.25 - 11.45 and 11.55 - 11.6 overlap: drop them
    events = events[
        ~((events["event_start_s"] >= 11.0) & (events["event_start_s"] < 12.0))
        | events["event_start_s"].isin([r[0] for r in rows])
    ].reset_index(drop=True)
    bins = _rate_bins(events)
    past = past_events_in_visit(bins, events, max_lag_s=5.0)
    swr = events[events["is_swr"]]
    lost = np.asarray(bins.attrs["starts_not_at_risk_s"])
    counted = swr[~swr["event_start_s"].isin(lost)]["event_start_s"].to_numpy()
    left, right = bins["bin_start_s"].to_numpy(), bins["bin_end_s"].to_numpy()
    checked = 0
    for start in counted[(counted > 11.0) & (counted < 11.95)]:
        j = np.flatnonzero((left < start - 1e-5) & (start <= right + 1e-5))
        assert len(j) == 1, start
        row = bins.iloc[j[0]]
        assert row["count"] >= 1
        assert start > row["risk_start_s"] + 1e-5
        mine = past[past["bin_index"] == bins.index[j[0]]]
        assert np.all(mine["event_end_s"].to_numpy() <= start + 1e-12)
        checked += 1
    assert checked > 5
    # no start at the minimum gap is lost
    assert bins.attrs["n_starts_not_at_risk_by_reason"]["after_event"] == 0
    at_gap = [
        r[0]
        for i, r in enumerate(rows)
        if i and r[2] and r[0] - rows[i - 1][1] - MIN_GAP < 1e-5
    ]
    assert at_gap and not np.isin(np.round(at_gap, 9), np.round(lost, 9)).any()


def test_an_event_that_ends_after_the_first_at_risk_instant_is_not_history() -> None:
    """An event that starts inside a bin, after its left edge, and ends
    there by more than the 1e-5 s tolerance after the bin's first at-risk
    instant is not a past event of the bin; one whose dead time ends within
    the tolerance after the left edge is, at the lag of the dead time (within
    the tolerance)."""
    for event, is_past in (
        ((11.702, 11.712), False),
        ((11.65, 11.700005 - DEAD), True),
    ):
        events = _with_visit0_events((*event, False))
        bins = _bins("SWR", events)
        assert _bin_at(bins, 11.7)["risk_start_s"] == pytest.approx(11.7)
        lags = _past_of(bins, events, 11.7, event[1])
        assert len(lags) == int(is_past), event
        if is_past:
            assert lags[0] == pytest.approx(DEAD, abs=1e-5)


def _with_visit0_events(*rows: tuple[float, float, bool]) -> pd.DataFrame:
    """The module's events plus in-visit events of visit 0 ``(start, end,
    is_swr)``."""
    extra = pd.DataFrame(
        {
            "event_start_s": [row[0] for row in rows],
            "event_end_s": [row[1] for row in rows],
            "is_swr": [row[2] for row in rows],
            "visit_context": "in_visit",
            "well_visit_id": pd.array([0] * len(rows), dtype="Int64"),
            "time_since_visit_start_s": [row[0] - VISITS[0, 0] for row in rows],
            "time_until_visit_end_s": [VISITS[0, 1] - row[0] for row in rows],
        }
    ).assign(**SESSION)
    return pd.concat([hand_events(), extra], ignore_index=True)


@pytest.mark.parametrize(
    "other",
    [(11.7, 11.8), (11.65, 11.75)],
    ids=["ends_on_a_bin_edge", "ends_inside_a_bin"],
)
def test_a_start_at_the_minimum_gap_after_the_other_kind_is_counted(
    other: tuple[float, float],
) -> None:
    """An SWR start exactly two samples after a No SWR event's end is counted
    in its bin, with the 2 ms from the end of the dead time to the start as
    the bin's at-risk time (the SWR event fills the rest), and is not put in
    ``starts_not_at_risk``."""
    start = other[1] + MIN_GAP
    events = _with_visit0_events((*other, False), (start, start + 0.1, True))
    base = _bins("SWR")
    bins = _bins("SWR", events)
    assert bins["count"].sum() == base["count"].sum() + 1
    assert bins.attrs["n_starts_not_at_risk"] == base.attrs["n_starts_not_at_risk"] == 0
    left = BIN_S * np.floor((start - 1e-9) / BIN_S)
    row = _bin_at(bins, left)
    assert row["count"] == 1
    assert row["exposure"] == pytest.approx(MIN_GAP - DEAD)


@pytest.mark.parametrize("gap", [0.0, 0.002, MIN_GAP - 2e-5])
def test_a_start_closer_than_the_minimum_gap_is_refused(gap: float) -> None:
    """An event that starts less than the minimum gap (two decode samples)
    after the end of the event before it, by more than 1e-5 s, cannot come
    from the event rule (the sample after an event's last sample is below
    the threshold): the design refuses it, of either kind, at the end
    itself too."""
    for is_swr in (True, False):
        events = _with_visit0_events((11.7, 11.75, False), (11.75 + gap, 11.79, is_swr))
        with pytest.raises(ValueError, match="minimum gap"):
            _bins("SWR", events)


def test_a_bin_wholly_inside_the_dead_time_has_no_at_risk_time() -> None:
    """In bins of one decode sample (2 ms) from 11.0 s, the SWR event 11.25 -
    11.45 s ends on a bin edge: the bin of its dead time (11.45 - 11.452) has
    no at-risk time and is dropped, and the next bin (the interval of the
    first sample that can start an event) is at risk over its whole length
    from its left edge, with the event at the lag of the dead time."""
    bins = visit_timebins(
        hand_stop_table(),
        hand_events(),
        hand_port_experiences(),
        kind="SWR",
        bin_s=DECODE_SAMPLE_S,
        excluded_intervals=EXCLUDED,
    )
    assert not np.isclose(bins["bin_start_s"], 11.45, rtol=0, atol=1e-9).any()
    after = _bin_at(bins, 11.452)
    assert after["exposure"] == pytest.approx(DECODE_SAMPLE_S)
    assert after["risk_start_s"] == pytest.approx(11.452)
    np.testing.assert_allclose(
        _past_of(bins, hand_events(), 11.452, 11.45), [DEAD], atol=1e-9
    )


def test_a_start_after_a_short_gap_is_counted_with_the_reduced_exposure() -> None:
    """A No SWR event ends 6 ms (three decode samples) before an SWR start,
    in one 15 ms bin: the start is counted in that bin, whose exposure is its
    length less both events' time in it and the No SWR event's dead time:
    the 4 ms from the end of the dead time to the start."""
    events = _with_visit0_events((11.75, 11.756, False), (11.762, 11.8, True))

    def _swr(frame: pd.DataFrame) -> pd.DataFrame:
        return visit_timebins(
            hand_stop_table(),
            frame,
            hand_port_experiences(),
            kind="SWR",
            bin_s=RATE_BIN_S,
            excluded_intervals=EXCLUDED,
        )

    bins, base = _swr(events), _swr(hand_events())
    row = _bin_at(bins, 11.75)
    assert row["count"] == 1
    assert row["exposure"] == pytest.approx(RATE_BIN_S - 0.006 - DEAD - 0.003)
    assert row["exposure"] == pytest.approx(0.004)
    assert bins["count"].sum() == base["count"].sum() + 1
    assert bins.attrs["n_starts_not_at_risk"] == base.attrs["n_starts_not_at_risk"]


def test_a_start_in_a_bin_partly_inside_the_other_kind_is_counted() -> None:
    """A No SWR event 11.7 - 11.73 and an SWR start at 11.76 (to 11.79) in
    the bin 11.7 - 11.8: the start is counted there, with the exposure less
    both events' time and the dead time after each."""
    events = _with_visit0_events((11.7, 11.73, False), (11.76, 11.79, True))
    row = _bin_at(_bins("SWR", events), 11.7)
    assert row["count"] == 1
    assert row["exposure"] == pytest.approx(BIN_S - 0.03 - 0.03 - 2 * DEAD)


def test_past_events_name_their_bin_by_its_label() -> None:
    """On a shuffled subset of the bins with a non-range index, ``bin_index``
    is each bin's label, and the rows of each bin are those of the whole
    frame."""
    bins = _bins("SWR")
    events = hand_events()
    whole = past_events_in_visit(bins, events, max_lag_s=5.0)
    subset = bins.sample(frac=0.5, random_state=0)
    subset.index = subset.index * 10 + 7
    part = past_events_in_visit(subset, events, max_lag_s=5.0)
    assert len(part) and set(part["bin_index"]) <= set(subset.index)
    original = (part["bin_index"] - 7) // 10
    expected = whole[whole["bin_index"].isin(original)]
    pd.testing.assert_frame_equal(
        part.assign(bin_index=original)
        .sort_values(["bin_index", "event_end_s"])
        .reset_index(drop=True),
        expected.sort_values(["bin_index", "event_end_s"]).reset_index(drop=True),
    )
    # the lags are read from the labeled bin's first at-risk instant
    np.testing.assert_allclose(
        part["lag_from_end_s"],
        subset.loc[part["bin_index"], "risk_start_s"].to_numpy() - part["event_end_s"],
    )


def test_past_events_refuse_bad_inputs() -> None:
    bins = _bins("SWR")
    events = hand_events()
    with pytest.raises(ValueError, match="unique"):
        past_events_in_visit(pd.concat([bins, bins.iloc[:1]]), events, max_lag_s=1.0)
    for lag in (-0.1, np.nan, np.inf):
        with pytest.raises(ValueError, match="max_lag_s"):
            past_events_in_visit(bins, events, max_lag_s=lag)
    with_nan = events.astype({"is_swr": object})
    with_nan.loc[0, "is_swr"] = np.nan
    with pytest.raises(ValueError, match="is_swr"):
        past_events_in_visit(bins, with_nan, max_lag_s=1.0)
    with pytest.raises(ValueError, match="is_swr"):
        past_events_in_visit(
            bins, events.assign(is_swr=events["is_swr"].astype(int)), max_lag_s=1.0
        )
    no_visit = events.copy()
    no_visit.loc[1, "well_visit_id"] = pd.NA
    with pytest.raises(ValueError, match="well_visit_id"):
        past_events_in_visit(bins, no_visit, max_lag_s=1.0)
    two = pd.concat([bins, bins.assign(epoch="04_r2")], ignore_index=True)
    with pytest.raises(ValueError, match="one session"):
        past_events_in_visit(two, events, max_lag_s=1.0)
    # events of another session only are refused (the frames name it apart)
    with pytest.raises(ValueError, match="no row of the session"):
        past_events_in_visit(bins, events.assign(epoch="04_r2"), max_lag_s=1.0)
    # an event given twice
    with pytest.raises(ValueError, match="twice"):
        past_events_in_visit(
            bins,
            pd.concat([events, events.iloc[[1]]], ignore_index=True),
            max_lag_s=1.0,
        )
    # max_lag_s at the dead time keeps only the events whose dead time ends
    # at the bin's first at-risk instant
    shortest = past_events_in_visit(bins, events, max_lag_s=DEAD)
    assert len(shortest)
    np.testing.assert_allclose(shortest["lag_from_end_s"], DEAD, atol=1e-5)


def test_a_label_that_disagrees_with_the_visits_is_refused() -> None:
    events = hand_events()
    events.loc[events["event_start_s"] == 15.2, "visit_context"] = "in_visit"
    with pytest.raises(ValueError, match="disagrees"):
        _bins("SWR", events)


def test_one_kind_or_every_event() -> None:
    every = _bins(None)
    assert every["count"].sum() == len(hand_events())
    with pytest.raises(ValueError, match="kind"):
        _bins("MUA")


@pytest.mark.real_data
def test_one_real_epoch() -> None:
    """On one epoch of the canonical tables: the in-visit bins count the
    default-set events of each kind (less those with no at-risk time before
    them, which ``attrs`` lists), and exposure plus the in-event time of both
    kinds and the dead time after each event is the stop table's
    in_visit_immobile_s."""
    session = {"animal": "chimi", "session_date": "20200212", "epoch": "02_r1"}

    def _read(name: str) -> pd.DataFrame:
        table = read_swr_table(table_path(name))
        keep = np.logical_and.reduce(
            [table[column].astype(str) == value for column, value in session.items()]
        )
        return table.loc[keep].reset_index(drop=True)

    stops, events = _read("stop_table"), _read("event_table")
    assert len(stops) and len(events)
    excluded = excluded_intervals_by_session(stops)
    analyzed = subtract(
        stops[["stop_start", "stop_end"]].to_numpy(dtype=float),
        excluded[["start_time", "end_time"]].to_numpy(dtype=float),
    )
    placed = stops["overlapping_visit_id"].notna()
    visits = (
        stops.loc[placed, ["visit_first_poke_in_s", "visit_last_poke_out_s"]]
        .drop_duplicates()
        .to_numpy(dtype=float)
    )
    experiences = cached_port_experiences(
        format_epoch_identifier(
            nwb_file_name(session["animal"], session["session_date"]),
            session["epoch"],
            "HPC",
        )
    )
    for kind, is_swr in EVENT_KINDS.items():
        bins = visit_timebins(stops, events, experiences, kind=kind)
        kind_events = events[events["is_swr"] == is_swr]
        default = kind_events[kind_events["visit_context"].isin(STARTS_IN_WELL_VISIT)]
        lost = default["event_start_s"].isin(bins.attrs["starts_not_at_risk_s"]).sum()
        selected = select_visit_context_uncapped(bins)
        assert selected["count"].sum() + lost == len(default)
        assert lost <= 0.01 * len(default)
        blocked = events[["event_start_s", "event_end_s"]].to_numpy(dtype=float)
        in_event = total_duration(
            intersect(intersect(analyzed, visits), blocked + [0.0, DEAD])
        )
        assert selected["exposure"].sum() + in_event == pytest.approx(
            stops["in_visit_immobile_s"].sum(),
            abs=1e-5 * bins.attrs["n_bins_not_at_risk"] + 1e-9,
        )
        assert set(
            selected[list(SESSION_COLUMNS)].astype(str).itertuples(index=False)
        ) == {tuple(session.values())}


def test_events_and_excluded_time_name_their_session() -> None:
    """The events and the excluded time are matched to the stop table's session
    by its columns, compared as text: an integer ``session_date`` is the same
    session as its string, a frame without the session columns is refused, and
    a non-empty frame with no row of the session is refused rather than read as
    a session with no events."""
    expected = _bins("SWR")
    as_int = hand_events().assign(session_date=int(SESSION["session_date"]))
    pd.testing.assert_frame_equal(_bins("SWR", as_int), expected)
    with pytest.raises(ValueError, match="session_date"):
        _bins("SWR", hand_events().drop(columns="session_date"))
    with pytest.raises(ValueError, match="no row of the session"):
        _bins("SWR", hand_events().assign(epoch="04_r2"))
    with pytest.raises(ValueError, match="no row of the session"):
        visit_timebins(
            hand_stop_table(),
            hand_events(),
            hand_port_experiences(),
            kind="SWR",
            bin_s=BIN_S,
            excluded_intervals=EXCLUDED.assign(**{**SESSION, "epoch": "04_r2"}),
        )


#: A clock time near the real sessions' (s), and the real decode grid's step
#: (s): 2.0000935 ms, not 2 ms (``nonlocal_event_rule.get_confident_times``).
CLOCK_ORIGIN_S = 1.6e9 + 0.371
REAL_STEP_S = 0.0020000935


def _on_the_clock(events: pd.DataFrame) -> pd.DataFrame:
    """The 15 ms SWR bins of the hand session and ``events``, every time
    moved by :data:`CLOCK_ORIGIN_S`."""
    t0 = CLOCK_ORIGIN_S
    stops = hand_stop_table()
    for column in ("stop_start", "stop_end", "visit_first_poke_in_s"):
        stops[column] += t0
    stops["visit_last_poke_out_s"] += t0
    experiences = hand_port_experiences()
    for column in ("arrival_time", "departure_time", "reward_on_time"):
        experiences[column] += t0
    experiences["outcome_known_time"] += t0
    events = events.copy()
    events[["event_start_s", "event_end_s"]] += t0
    return visit_timebins(
        stops,
        events,
        experiences,
        kind="SWR",
        bin_s=RATE_BIN_S,
        excluded_intervals=EXCLUDED.assign(
            start_time=EXCLUDED["start_time"] + t0, end_time=EXCLUDED["end_time"] + t0
        ),
    )


@pytest.mark.parametrize("n_samples", [1, 2, 3])
def test_the_dead_time_on_the_clock_and_the_decode_grid(n_samples: int) -> None:
    """Times near 1.6e9 s (where a float carries about 2.4e-7 s) on the real
    decode grid (2.0000935 ms per sample): a No SWR event of 20 samples ends
    at a sample ``g`` just after the bin edge 11.75 s, and an SWR event of 15
    samples starts ``n_samples`` samples after ``g``. One sample after: the
    event rule cannot give it, refused. Two samples after (the minimum gap,
    up to 1.9e-7 s of grid and float error): counted in the bin 11.75 -
    11.765 s, whose at-risk time is the one sample from ``g`` plus the dead
    time (one sample) to the start, about 2 ms, and not put in
    ``starts_not_at_risk``. Three samples after: counted, with about 4 ms.
    Either way the bin is read at ``g`` plus the dead time, with the No SWR
    event at the lag of the dead time."""
    t0 = CLOCK_ORIGIN_S
    g = t0 + 11.7 + 25 * REAL_STEP_S  # 11.7500023 s after the origin
    start = g + n_samples * REAL_STEP_S
    events = _with_visit0_events(
        (g - 20 * REAL_STEP_S - t0, g - t0, False),
        (start - t0, start + 15 * REAL_STEP_S - t0, True),
    )
    if n_samples == 1:
        with pytest.raises(ValueError, match="minimum gap"):
            _on_the_clock(events)
        return
    bins = _on_the_clock(events)
    base = _on_the_clock(hand_events())
    edge = t0 + 11.75
    near = np.isclose(bins["bin_start_s"], edge, rtol=0, atol=1e-6)
    assert bins.attrs["n_starts_not_at_risk_by_reason"]["after_event"] == 0
    (row,) = bins[near].itertuples()
    assert row.count == 1
    assert bins["count"].sum() == base["count"].sum() + 1
    assert bins.attrs["n_starts_not_at_risk"] == base.attrs["n_starts_not_at_risk"]
    assert row.risk_start_s == pytest.approx(g + DEAD, rel=0, abs=1e-6)
    assert row.exposure == pytest.approx(start - (g + DEAD), rel=0, abs=1e-6)
    assert row.exposure == pytest.approx(
        (n_samples - 1) * DECODE_SAMPLE_S, rel=0, abs=1e-6
    )
    past = past_events_in_visit(
        bins,
        events.assign(
            event_start_s=events["event_start_s"] + t0,
            event_end_s=events["event_end_s"] + t0,
        ),
        max_lag_s=5.0,
    )
    mine = past[past["bin_index"] == row.Index]
    mine = mine[np.isclose(mine["event_end_s"], g, rtol=0, atol=1e-6)]
    np.testing.assert_allclose(mine["lag_from_end_s"], [DEAD], rtol=0, atol=1e-6)


def test_the_first_at_risk_instant_and_the_exposure_agree_at_epoch_times() -> None:
    """At epoch-second times (resolution 2.4e-7 s) an event that starts 10.01
    microseconds after a bin's left edge, just past the 1e-5 s tolerance: the
    bin's at-risk time before the event is in its exposure, so its first
    at-risk instant is its left edge, the event is no past event of the bin
    (no lag below the dead time), and the cohort step accepts the session.
    The state of a drawn session that crashed (j16 20210707 08_r4)."""
    from continuum_swr_replay.analysis.replay_models import visit_cohort as vc
    from tests.support._event_history_simulation import simulate_session

    s = simulate_session(("j16", "20210707", "08_r4"), n_visits=3, seed=0)
    shift = 1625688000.0
    stops = s.stop_table.copy()
    for column in (
        "stop_start",
        "stop_end",
        "visit_first_poke_in_s",
        "visit_last_poke_out_s",
    ):
        stops[column] += shift
    ports = s.port_experiences.copy()
    for column in (
        "arrival_time",
        "departure_time",
        "reward_on_time",
        "outcome_known_time",
    ):
        ports[column] += shift
    arrival, departure = ports["arrival_time"].iloc[0], ports["departure_time"].iloc[0]
    start = arrival + 3 * RATE_BIN_S + 1.0013e-5
    events = pd.DataFrame(
        {
            "event_start_s": [start],
            "event_end_s": [start + 0.014],
            "is_swr": [False],
            "visit_context": "in_visit",
            "well_visit_id": pd.array([0], dtype="Int64"),
            "time_since_visit_start_s": [start - arrival],
            "time_until_visit_end_s": [departure - start],
        }
    ).assign(**dict(zip(SESSION_COLUMNS, s.key, strict=True)))
    bins = visit_timebins(
        stops, events, ports, kind="SWR", excluded_intervals=s.excluded_intervals
    )
    row = bins.iloc[3]
    assert row["bin_start_s"] < start < row["bin_end_s"]
    assert row["risk_start_s"] == row["bin_start_s"]
    in_visit = bins[bins["visit_context"] == IN_WELL_VISIT]
    past = past_events_in_visit(in_visit, events, max_lag_s=5.0)
    assert (past["lag_from_end_s"] >= DEAD - 1e-9).all()
    vc.cohort_rows(
        stops, events, ports, kind="SWR", excluded_intervals=s.excluded_intervals
    )
