"""The content cohort analyzes the rate series' events: an event whose start
the rate design does not count is left out of the content rows and counted."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models import content_cohort as cc
from continuum_swr_replay.analysis.replay_models import visit_cohort as vc
from continuum_swr_replay.analysis.replay_models.content import content_series as cs
from continuum_swr_replay.analysis.replay_models.visit_design import TIME_TOLERANCE_S
from tests.support._content_series_tables import event_arm_rows, visit_table
from tests.support._event_history_simulation import simulate_session

KEY = ("chimi", "20200101", "02_r1")


def _session(seed: int = 0, on_stop_start: bool = True):
    """A simulated session's rate tables and its content rows of the same
    events; with ``on_stop_start``, one No SWR event more, on the first
    sample of the stop of visit 1 (its first poke-in)."""
    s = simulate_session(KEY, n_visits=30, seed=seed)
    events = s.events.copy()
    pe = s.port_experiences
    if on_stop_start:
        start = float(s.stop_table["stop_start"].iloc[1])
        added = events.iloc[[0]].assign(
            event_start_s=start,
            event_end_s=start + 0.03,
            is_swr=False,
            visit_context="in_visit",
            well_visit_id=1,
            time_since_visit_start_s=start - pe["arrival_time"].iloc[1],
            time_until_visit_end_s=pe["departure_time"].iloc[1] - start,
        )
        events = (
            pd.concat([events, added], ignore_index=True)
            .sort_values("event_start_s")
            .reset_index(drop=True)
        )
    default = events[events["visit_context"].isin(["in_visit", "spans_visit_end"])]
    listed = [
        (
            int(e.well_visit_id),
            float(e.event_start_s),
            float(e.event_end_s - e.event_start_s),
            bool(e.is_swr),
        )
        for e in default.itertuples()
    ]
    wells = pe["port"].astype(int).tolist()
    table = event_arm_rows(KEY, wells, pe["is_reward"].to_numpy(bool), pe, listed)
    cohort = cs.content_rows(table, {KEY: pe}, visit_table(KEY, pe))
    starts = {
        kind: {
            KEY: vc.not_at_risk_starts(
                s.stop_table,
                events,
                pe,
                kind=kind,
                excluded_intervals=s.excluded_intervals,
            )
        }
        for kind in ("SWR", "No SWR")
    }
    rate = {
        kind: vc.cohort_rows(
            s.stop_table, events, pe, kind=kind, excluded_intervals=s.excluded_intervals
        )
        for kind in ("SWR", "No SWR")
    }
    return cohort, starts, rate


def test_an_event_on_a_stops_first_sample_is_left_out_and_counted():
    cohort, starts, rate = _session()
    assert starts["No SWR"][KEY]["reason"].tolist() == ["stop_start"]
    assert starts["SWR"][KEY].empty
    for kind in ("SWR", "No SWR"):
        rows = cohort.kind_rows(kind)
        kept, counts = cc.leave_out_not_at_risk(rows, starts[kind])
        n_before = rows[KEY][cs.UNIT].nunique()
        n_after = kept[KEY][cs.UNIT].nunique()
        left = 1 if kind == "No SWR" else 0
        assert n_before - n_after == left
        assert counts == {
            "/".join(KEY): {
                "events": left,
                "by_reason": {"stop_start": 1} if left else {},
            }
        }
        # the same events as the rate series analyzes
        assert n_after == rate[kind].counts["events_selected"]
        assert rate[kind].counts["events_not_at_risk_in_default_set"] == left
        assert (kept[KEY].groupby(cs.UNIT).size() == 9).all()


def test_the_content_events_equal_the_rates_on_a_session_without_one():
    cohort, starts, rate = _session(seed=1, on_stop_start=False)
    for kind in ("SWR", "No SWR"):
        kept, counts = cc.leave_out_not_at_risk(cohort.kind_rows(kind), starts[kind])
        assert kept[KEY][cs.UNIT].nunique() == rate[kind].counts["events_selected"]
        assert counts["/".join(KEY)]["events"] == 0


def test_a_left_out_event_stays_the_previous_event_of_its_visit():
    cohort, starts, _ = _session()
    by_kind = cs.with_previous_events(
        {kind: cohort.kind_rows(kind) for kind in ("SWR", "No SWR")}
    )
    rows = by_kind["No SWR"][KEY]
    start = float(starts["No SWR"][KEY]["event_start_s"].iloc[0])
    left = rows.loc[rows[cs.EVENT_START] == start, cs.UNIT].iloc[0]
    later = rows[(rows[cs.VISIT] == 1) & (rows[cs.EVENT_START] > start)]
    assert len(later)  # the visit has a later No SWR event
    first_later = later[later[cs.EVENT_START] == later[cs.EVENT_START].min()]
    shares = rows.loc[rows[cs.UNIT] == left, cs.RESPONSE].to_numpy()
    np.testing.assert_allclose(first_later[cs.PREV_SELF].to_numpy(), shares)
    kept, _ = cc.leave_out_not_at_risk(by_kind["No SWR"], starts["No SWR"])
    assert left not in set(kept[KEY][cs.UNIT])
    still = kept[KEY][kept[KEY][cs.UNIT] == first_later[cs.UNIT].iloc[0]]
    np.testing.assert_allclose(still[cs.PREV_SELF].to_numpy(), shares)


def test_a_session_without_its_list_is_refused():
    cohort, _, _ = _session(on_stop_start=False)
    with pytest.raises(ValueError, match="no list"):
        cc.leave_out_not_at_risk(cohort.kind_rows("SWR"), {})


def test_the_rate_design_says_which_listed_starts_are_of_the_default_set():
    _, starts, rate = _session()
    listed = starts["No SWR"][KEY]
    assert listed["in_default_set"].tolist() == [True]
    assert (
        int(listed["in_default_set"].sum())
        == rate["No SWR"].counts["events_not_at_risk_in_default_set"]
    )


def test_a_start_is_matched_within_the_designs_tolerance():
    cohort, starts, _ = _session()
    listed = starts["No SWR"][KEY].copy()
    listed["event_start_s"] += 0.5 * TIME_TOLERANCE_S
    kept, counts = cc.leave_out_not_at_risk(cohort.kind_rows("No SWR"), {KEY: listed})
    assert counts["/".join(KEY)]["events"] == 1


def test_a_listed_start_that_matches_no_event_or_two_is_refused():
    cohort, starts, _ = _session()
    rows = cohort.kind_rows("No SWR")
    listed = starts["No SWR"][KEY].copy()
    missing = listed.assign(event_start_s=listed["event_start_s"] + 1e-3)
    with pytest.raises(ValueError, match="matches no event"):
        cc.leave_out_not_at_risk(rows, {KEY: missing})
    start = float(listed["event_start_s"].iloc[0])
    twice = rows[KEY].copy()
    other = twice[cs.UNIT] != twice.loc[twice[cs.EVENT_START] == start, cs.UNIT].iloc[0]
    first_other = twice.loc[other, cs.UNIT].iloc[0]
    twice.loc[twice[cs.UNIT] == first_other, cs.EVENT_START] = start
    with pytest.raises(ValueError, match="more than one event"):
        cc.leave_out_not_at_risk({KEY: twice}, {KEY: listed})
    # a listed start outside the default set is not looked for
    outside = missing.assign(in_default_set=False)
    kept, counts = cc.leave_out_not_at_risk(rows, {KEY: outside})
    assert counts["/".join(KEY)]["events"] == 0
