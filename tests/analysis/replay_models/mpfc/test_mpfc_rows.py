"""The rows, cells and event sets of the mPFC series, on hand-made tables."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_definition.analysis_exclusions import (
    NO_EXCLUSIONS,
    ActiveExclusions,
)
from continuum_swr_replay.analysis.replay_models import content_cohort as cc
from continuum_swr_replay.analysis.replay_models import series_form as sf
from continuum_swr_replay.analysis.replay_models import visit_cohort
from continuum_swr_replay.analysis.replay_models import visit_covariates as vc
from continuum_swr_replay.analysis.replay_models.mpfc import rows as mr
from continuum_swr_replay.intervals import interval_mask
from continuum_swr_replay.parameters import DECODE_SAMPLE_S
from tests.support._content_series_tables import (
    event_arm_rows,
    port_experiences,
    visit_table,
)
from tests.support._event_history_simulation import session_tables

KEY = ("a1", "20200101", "02_r1")
KEY2 = ("a1", "20200101", "04_r2")


# --- cells -------------------------------------------------------------------------


def _units() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sort_group_id": [3, 3, 7],
            "unit_id": [0, 2, 1],
            "spike_times": [
                np.array([0.1, 0.2, 1.2]),
                np.array([], dtype=float),
                np.array([1.6, 1.7, 1.8]),
            ],
        }
    )


def test_a_cells_id_is_its_place_in_the_days_list():
    cells = mr.day_cells(_units())
    assert cells[mr.CELL].tolist() == [0, 1, 2]
    assert cells["sort_group_id"].tolist() == [3, 3, 7]
    assert cells["unit_id"].tolist() == [0, 2, 1]
    # a cell with no spike in the day keeps its place
    assert cells["n_spikes_day"].tolist() == [3, 0, 3]


def test_a_unit_listed_twice_is_refused():
    units = _units()
    units.loc[2, ["sort_group_id", "unit_id"]] = [3, 0]
    with pytest.raises(ValueError, match="twice"):
        mr.day_cells(units)


# --- spike counts --------------------------------------------------------------------


def test_spike_counts_per_row_with_a_silent_cell():
    time = np.array([0.0, 0.5, 1.0, 1.5])
    counts = mr.spike_counts(list(_units()["spike_times"]), time, np.array([0, 2, 3]))
    # bin 3 is [1.5, 2.0): the last bin ends one step after its left edge
    np.testing.assert_array_equal(counts, [[2, 0, 0], [1, 0, 0], [0, 0, 3]])
    assert counts.dtype == np.uint8


def test_spike_counts_take_a_wider_dtype_when_a_bin_holds_many_spikes():
    time = np.array([0.0, 1.0])
    counts = mr.spike_counts([np.linspace(0.0, 0.9, 300)], time, np.array([0]))
    assert counts.dtype == np.uint16
    assert int(counts[0, 0]) == 300


# --- rows ----------------------------------------------------------------------------


def _experiences() -> pd.DataFrame:
    # visit 0 at well 2 from 1.0 to 2.0, rewarded, pump at 1.5; visit 1 at well
    # 4 from 3.0 to 4.5, an omission (known at 3.5)
    return port_experiences(
        [2, 4], np.array([True, False]), gap_s=2.0, dwell_s=[1.0, 1.5]
    )


def _axis():
    time = np.arange(0.0, 6.0, 0.5)  # 12 bins of 0.5 s
    speed = np.full(time.size, 1.0)
    speed[time == 3.5] = 10.0  # above the threshold, inside a stop
    excluded = pd.DataFrame({"start_time": [1.7], "end_time": [1.8]})
    return time, speed, excluded


def _visit_bins(key=KEY, shift=0.0) -> pd.DataFrame:
    """The rate series' in-visit bins with no event: the stop of visit 0 runs
    from 1.0 to 2.5 (across its final poke-out at 2.0), that of visit 1 from
    3.0 to 3.6; excluded time [1.7, 1.8]."""
    pe = _experiences()
    for column in (
        "arrival_time",
        "departure_time",
        "reward_on_time",
        "outcome_known_time",
    ):
        pe[column] = pe[column] + shift
    s = session_tables(
        key,
        pe["arrival_time"].to_numpy(),
        pe["departure_time"].to_numpy(),
        pe["is_reward"].to_numpy(bool),
        [],
        stops=[(1.0 + shift, 2.5 + shift, 0), (3.0 + shift, 3.6 + shift, 1)],
    )
    excluded = pd.DataFrame(
        {"start_time": [1.7 + shift], "end_time": [1.8 + shift]}
    ).assign(**dict(zip(("animal", "session_date", "epoch"), key, strict=True)))
    return visit_cohort.cohort_rows(
        s.stop_table,
        s.events,
        pe,
        kind="SWR",
        excluded_intervals=excluded,
        visit_time_cap_s=None,
    ).rows


def _rows(half_width_s=0.25, visits=None, speed=None, time_shift=0.0):
    time, default_speed, excluded = _axis()
    time = time + time_shift
    pe = _experiences()
    return mr.epoch_rows(
        KEY,
        time,
        default_speed if speed is None else speed,
        pe,
        excluded,
        visit_table(KEY, pe) if visits is None else visits,
        _visit_bins(),
        half_width_s=half_width_s,
    )


def test_rows_are_the_in_visit_stop_time_whose_kernel_avoids_excluded_time():
    rows, left_out = _rows()
    # 1.0 in visit 0's stop; 1.5 reaches [1.7, 1.8] within 0.25 s; 2.0 is the
    # final poke-out (the stop goes on, the rows do not); 3.5 is above the
    # speed threshold but inside the stop; 4.0 is still but in no stop
    assert rows["bin_start_s"].tolist() == [1.0, 3.0, 3.5]
    assert rows["bin"].tolist() == [2, 6, 7]
    assert rows[sf.UNIT].tolist() == [0, 1, 1]
    assert left_out == {
        "n_bins": 12,
        "n_rows": 3,
        "before_first_visit": 2,
        "between_visits": 2,
        "after_last_visit": 3,
        "outside_stop": 1,
        "after_visit_time_cap": 0,
        "kernel_reaches_excluded": 1,
        "rows_not_immobile": 1,
        "in_visit_immobile_outside_stop": 1,
        "rows_without_visit_covariates": 0,
        "visits_without_visit_covariates": 0,
    }
    assert set(rows[["animal", "session_date", "epoch"]].itertuples(index=False)) == {
        KEY
    }


def test_a_still_sample_outside_every_stop_is_not_a_row():
    time, speed, _ = _axis()
    speed[:] = 0.0
    rows, left_out = _rows(speed=speed)
    assert 4.0 not in rows["bin_start_s"].tolist()
    assert left_out["in_visit_immobile_outside_stop"] == 1
    assert left_out["rows_not_immobile"] == 0


def test_stillness_is_the_shared_rule_and_a_sample_without_speed_is_not_still():
    """The counts read ``immobility.is_still``: a speed at 4 cm/s is still,
    and a sample without a finite speed is not still (nor running)."""
    time, speed, _ = _axis()
    speed[time == 1.0] = np.nan  # a row: not still
    speed[time == 3.0] = 4.0  # a row: still, at the threshold
    speed[time == 4.0] = np.nan  # in a visit, in no stop: not still
    rows, left_out = _rows(speed=speed)
    assert rows["bin_start_s"].tolist() == [1.0, 3.0, 3.5]
    assert left_out["rows_not_immobile"] == 2
    assert left_out["in_visit_immobile_outside_stop"] == 0


def test_the_kernel_half_width_is_a_parameter():
    rows, left_out = _rows(half_width_s=0.1)
    # 1.5 is in the stop's piece [1.0, 1.7] and 0.1 s from excluded time
    assert rows["bin_start_s"].tolist() == [1.0, 1.5, 3.0, 3.5]
    assert left_out["kernel_reaches_excluded"] == 0


def test_rows_carry_the_rate_series_visit_covariates():
    rows, _ = _rows(half_width_s=0.1)
    # the clocks at the bin center, as the rate series' bins
    np.testing.assert_allclose(rows[sf.ARRIVAL], [0.25, 0.75, 0.25, 0.75])
    np.testing.assert_allclose(rows[sf.LEAVING], [0.75, 0.25, 1.25, 0.75])
    # rew from the pump onset at 1.5 (the bin's left edge at or after it)
    assert rows[sf.REWARD].tolist() == [0.0, 1.0, 0.0, 0.0]
    assert rows[sf.VISIT_REWARDED].tolist() == [1.0, 1.0, 0.0, 0.0]
    assert rows[sf.WELL].tolist() == [2, 2, 4, 4]
    assert rows[sf.TRIAL].tolist() == [0.0, 0.0, 1.0, 1.0]
    assert rows[sf.PAST_OUTCOME_COLUMNS[0]].tolist() == [0.0, 0.0, 0.5, 0.5]
    # the visit table's columns, joined on the visit
    assert rows[vc.SINCE_PATCH_SWITCH].tolist() == [0, 0, 0, 0]
    assert rows[vc.VALUE].tolist() == [0.5] * 4
    np.testing.assert_allclose(rows["bin_end_s"] - rows["bin_start_s"], 0.5)


def test_a_visit_without_a_visit_table_row_keeps_its_rows_with_missing_covariates():
    pe = _experiences()
    rows, left_out = _rows(visits=visit_table(KEY, pe).iloc[[0]])
    assert rows[sf.UNIT].tolist() == [0, 1, 1]
    assert rows[vc.VALUE].isna().tolist() == [False, True, True]
    assert left_out["rows_without_visit_covariates"] == 2
    assert left_out["visits_without_visit_covariates"] == 1


# --- the non-local event sets ----------------------------------------------------------


def _nonlocal_session():
    """Three visits, six events: one on the first poke-in of visit 0 (the rate
    design does not count it), one across visit 0's final poke-out."""
    events = [
        (10.0, 10.05, False, 0),  # on the stop's first sample: left out
        (10.5, 10.6, True, 0),
        (11.0, 11.1, False, 0),
        (11.95, 12.1, True, 0),  # across the final poke-out at 12.0
        (21.0, 21.2, False, 1),
        (30.5, 30.55, True, 2),
    ]
    s = session_tables(
        KEY, [10.0, 20.0, 30.0], [12.0, 22.0, 31.0], [True, False, True], events
    )
    pe = s.port_experiences.copy()
    pe.loc[0, ["reward_on_time", "outcome_known_time"]] = 10.3
    pe.loc[2, ["reward_on_time", "outcome_known_time"]] = 30.7
    # each event as (visit, start, duration, is_swr): the builder's duration is
    # its samples times the sample interval, one sample more than its last
    # sample's time (``end`` here) less its start
    listed = [
        (v, start, end - start + DECODE_SAMPLE_S, swr) for start, end, swr, v in events
    ]
    wells = pe["port"].astype(int).tolist()
    table = event_arm_rows(KEY, wells, pe["is_reward"].to_numpy(bool), pe, listed)
    # the current arm (the visit's well's arm) holds 0.6 of each event, the
    # other eight arms 0.05 each
    current = table["candidate_arm"] == table["occupancy_well_arm"]
    table["arm_fraction"] = np.where(current, 0.6, 0.05)
    cohort = cc.content_rows(
        table,
        {KEY: pe},
        visit_table(KEY, pe),
        reference_log_duration=cc.reference_log_duration(table),
    )
    kept = []
    for kind in ("SWR", "No SWR"):
        starts = visit_cohort.not_at_risk_starts(
            s.stop_table,
            s.events,
            pe,
            kind=kind,
            excluded_intervals=s.excluded_intervals,
        )
        rows, _ = cc.leave_out_not_at_risk(cohort.kind_rows(kind), {KEY: starts})
        kept.append(rows[KEY])
    return s, pe, pd.concat(kept, ignore_index=True)


def test_the_nonlocal_sets_are_the_rate_series_events():
    s, pe, content = _nonlocal_session()
    sets = mr.nonlocal_event_sets(content)
    assert sets["E_swr"]["event_id"].tolist() == [2, 4, 6]
    assert sets["E_noswr"]["event_id"].tolist() == [3, 5]
    assert sets["E_nonlocal"]["event_id"].tolist() == [2, 3, 4, 5, 6]
    np.testing.assert_allclose(sets["E_swr"]["event_start_s"], [10.5, 11.95, 30.5])
    np.testing.assert_allclose(sets["E_swr"]["event_end_s"], [10.6, 12.1, 30.55])
    assert sets["E_swr"]["visit_context"].tolist() == [
        "in_visit",
        "spans_visit_end",
        "in_visit",
    ]
    for set_name, kind in (("E_swr", "SWR"), ("E_noswr", "No SWR")):
        rate = visit_cohort.cohort_rows(
            s.stop_table,
            s.events,
            pe,
            kind=kind,
            excluded_intervals=s.excluded_intervals,
        )
        bins = rate.rows
        # each event of the set is a start the rate series counts, in its bin
        start = sets[set_name]["event_start_s"].to_numpy()
        at = np.searchsorted(bins["bin_end_s"].to_numpy(), start, side="left")
        assert (bins["bin_start_s"].to_numpy()[at] < start).all()
        counted = np.bincount(at, minlength=len(bins))
        np.testing.assert_array_equal(counted, bins["count"].to_numpy())
        assert len(start) == rate.counts["events_selected"]


def test_the_event_weights_are_the_content_and_rate_series_values():
    _, _, content = _nonlocal_session()
    sets = mr.nonlocal_event_sets(content)
    swr, noswr = sets["E_swr"], sets["E_noswr"]
    np.testing.assert_allclose(swr["current"], 0.6)
    np.testing.assert_allclose(noswr["current"], 0.6)
    # rew at the start: pump of visit 0 at 10.3, of visit 2 at 30.7
    assert swr["rew"].tolist() == [1.0, 1.0, 0.0]
    assert noswr["rew"].tolist() == [1.0, 0.0]
    # the event's length is in no model (the lead, 2026-12-03 16:40 PST): not carried
    assert "len" not in swr


def _random_shares(content: pd.DataFrame, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    shares = {e: rng.dirichlet(np.ones(9)) for e in content["event_id"].unique()}
    return content.assign(
        arm_fraction=[
            shares[e][a]
            for e, a in zip(content["event_id"], content["candidate_arm"], strict=True)
        ]
    )


def test_the_arm_weights_are_the_content_series_places():
    """``current``, ``near_well``, ``near_trunk`` and ``far_trunk`` are the
    event's summed shares on the rows of each place of the content series
    (``content_cohort.PLACE``, the lead, 2026-12-12, "Follow content fully"),
    read from the rows' place column; the reference place, ``far_well``, has
    no weight, and with it the shares of every event sum to 1. ``current``
    is the share on the row whose role is ``current``: the place and the role
    agree on the current arm. No weight is NaN: every event has every place."""
    _, _, content = _nonlocal_session()
    content = _random_shares(content)
    sets = mr.nonlocal_event_sets(content)
    ours = sets["E_nonlocal"].set_index("event_id")
    by_hand = (
        content.pivot_table(
            index="event_id", columns=cc.PLACE, values="arm_fraction", aggfunc="sum"
        )
        .reindex(index=ours.index, columns=list(cc.PLACES))
        .fillna(0.0)
    )
    assert mr.ARM_WEIGHTS == ("current", "near_well", "near_trunk", "far_trunk", "rec")
    assert not {"cur", "prev", "trunk_cur", "trunk_oth", "far_well"} & set(ours.columns)
    for place in cc.EFFECT_PLACES:
        np.testing.assert_allclose(ours[place], by_hand[place])
    assert ours[list(cc.EFFECT_PLACES)].notna().all().all()
    # the role and the place agree on the current arm
    role_current = (
        content[content[cc.ROLE] == "current"]
        .set_index("event_id")["arm_fraction"]
        .loc[ours.index]
    )
    np.testing.assert_array_equal(ours["current"], role_current)
    # the four places and the far wells hold every arm
    total = ours[list(cc.EFFECT_PLACES)].sum(axis=1) + by_hand[cc.REFERENCE_PLACE]
    np.testing.assert_allclose(total, 1.0)
    # each place has its arms: one current, one near well, one near trunk,
    # two far trunks and four far wells per event
    n_rows = content.groupby(["event_id", cc.PLACE]).size().unstack()
    expected = {"current": 1, "near_well": 1, "near_trunk": 1, "far_trunk": 2}
    for place, n in {**expected, "far_well": 4}.items():
        assert (n_rows[place] == n).all()


def _with_a_return(content: pd.DataFrame) -> pd.DataFrame:
    """The rows with the last visit's well visited before (the session's three
    visits are to three wells): its events' current row has a recency of 5
    trials, as ``content_cohort.content_rows`` marks a return."""
    last = content[sf.UNIT] == content[sf.UNIT].max()
    on = last & (content[cc.PLACE] == "current")
    assert on.any() and (content.loc[on, cc.WELL_VISITED] == 0).all()
    content = content.copy()
    content.loc[on, [cc.WELL_VISITED, cc.SINCE_VISIT]] = [1.0, np.log(5.0)]
    content.loc[on, cc.NEVER_VISITED["current"]] = 0.0
    return content


def _by_hand_recency(content: pd.DataFrame, centers: dict) -> pd.Series:
    """Each event's ``rec`` by hand from the content series' own columns: over
    its rows where the recency curve acts (``content_cohort.WELL_VISITED``),
    the share times the recency (``content_cohort.SINCE_VISIT``) less the
    center of the row's place; 0 for an event with no such row."""
    acts = content[cc.WELL_VISITED] == 1
    center = content[cc.PLACE].map(centers)
    term = (content[cc.SINCE_VISIT] - center) * content["arm_fraction"]
    return (
        term.where(acts, 0.0)
        .groupby(content["event_id"])
        .sum()
        .rename("rec")
        .astype(float)
    )


def test_the_recency_weight_is_the_share_weighted_recency_of_the_visited_arms():
    """``rec``: over the event's rows where the content series' recency curve
    acts (every well visited before, whatever its place; the lead,
    2026-12-27), the share times the content model's recency column, less the
    day's center for the place: the share-weighted mean of that column over
    the place's rows of every event of both kinds. An event with no such arm
    has ``rec`` 0, not NaN (plan row M44)."""
    _, _, content = _nonlocal_session()
    content = _with_a_return(_random_shares(content))
    acts = content[cc.WELL_VISITED] == 1
    # the test is not empty: some events have visited wells, some none
    by_event = acts.groupby(content["event_id"]).any()
    assert by_event.any() and not by_event.all()
    # it acts on the wells of every place, never on a never-visited one
    wells = {cc.REFERENCE_PLACE, "near_well", "current"}
    assert set(content.loc[acts, cc.PLACE]) == wells
    far = content[cc.PLACE] == cc.REFERENCE_PLACE
    assert (content.loc[acts & far, cc.ARM_VISIT_LAGS[0]] == 1).all()
    centers = {}
    for place in wells:
        on = acts & (content[cc.PLACE] == place)
        share = content.loc[on, "arm_fraction"]
        centers[place] = float(
            (share * content.loc[on, cc.SINCE_VISIT]).sum() / share.sum()
        )
    assert mr.recency_centers(content) == pytest.approx(centers)
    assert len({round(c, 6) for c in centers.values()}) == 3
    ours = mr.nonlocal_event_sets(content)["E_nonlocal"].set_index("event_id")
    expected = _by_hand_recency(content, centers).loc[ours.index]
    np.testing.assert_allclose(ours["rec"], expected, atol=1e-12)
    assert ours["rec"].notna().all()
    assert (ours.loc[~by_event.loc[ours.index].to_numpy(), "rec"] == 0).all()
    # centered: the share-weighted sum over the day's events is zero
    assert ours["rec"].sum() == pytest.approx(0.0, abs=1e-12)
    # the centers given are the ones read, and a place with content needs one
    other = dict.fromkeys(wells, 1.5)
    given = mr.nonlocal_event_sets(content, centers=other)["E_nonlocal"]
    np.testing.assert_allclose(
        given.set_index("event_id")["rec"],
        _by_hand_recency(content, other).loc[given["event_id"]],
        atol=1e-12,
    )
    del other["current"]
    with pytest.raises(ValueError, match="no recency center.*current"):
        mr.nonlocal_event_sets(content, centers=other)


def test_a_place_with_no_content_on_a_visited_well_has_no_center():
    """No event of the day has content on the near well: it has no center, and
    ``rec`` is finite for every event."""
    _, _, content = _nonlocal_session()
    content = _with_a_return(_random_shares(content))
    near = content[cc.PLACE] == "near_well"
    content.loc[near, "arm_fraction"] = 0.0
    assert set(mr.recency_centers(content)) == {cc.REFERENCE_PLACE, "current"}
    assert np.isfinite(mr.nonlocal_event_sets(content)["E_nonlocal"]["rec"]).all()


def test_a_visited_arm_without_a_recency_is_refused():
    _, _, content = _nonlocal_session()
    acts = np.flatnonzero((content[cc.WELL_VISITED] == 1).to_numpy())
    content.loc[content.index[acts[0]], cc.SINCE_VISIT] = np.nan
    with pytest.raises(ValueError, match="recency"):
        mr.nonlocal_event_sets(content)


def test_an_event_without_its_current_arm_row_is_refused():
    _, _, content = _nonlocal_session()
    content = content[~((content["event_id"] == 3) & (content[cc.PLACE] == "current"))]
    with pytest.raises(ValueError, match="current"):
        mr.nonlocal_event_sets(content)


# --- the LFP event sets ------------------------------------------------------------------


def test_the_lfp_sets_start_in_a_visit_and_lfp_only_overlaps_no_nonlocal_event():
    pe = _experiences()  # visits [1.0, 2.0) and [3.0, 4.5)
    swrs = pd.DataFrame(
        {
            "SWR_event": [1, 2, 3, 4, 5, 6],
            "start_time": [0.9, 1.2, 1.6, 1.95, 2.5, 3.2],
            "end_time": [1.05, 1.3, 1.7, 2.05, 2.6, 3.3],
        }
    )
    non_local = pd.DataFrame({"start_time": [1.25, 2.55], "end_time": [1.4, 2.7]})
    dropped = pd.DataFrame({"start_time": [3.25], "end_time": [3.35]})
    sets, _, counts = mr.lfp_event_sets(
        swrs, non_local, dropped, pe, exclusions=NO_EXCLUSIONS
    )
    # 1 starts before the first poke-in, 5 between the visits; 4 starts
    # before the final poke-out at 2.0
    assert sets["E_lfp"]["event_id"].tolist() == [2, 3, 4, 6]
    np.testing.assert_allclose(sets["E_lfp"]["event_start_s"], [1.2, 1.6, 1.95, 3.2])
    # 2 overlaps a non-local event; 6 overlaps a dropped window (unknown)
    assert sets["E_lfp_only"]["event_id"].tolist() == [3, 4]
    assert sets["E_lfp"][sf.UNIT].tolist() == [0, 0, 0, 1]
    assert counts == {
        "n_swr": 6,
        "n_swr_start_outside_visit": 2,
        "n_swr_overlaps_analysis_exclusion": 0,
        "n_swr_start_after_visit_time_cap": 0,
        "n_lfp": 4,
        "n_swr_with_non_local": 1,
        "n_swr_no_non_local": 2,
        "n_swr_no_non_local_unknown": 1,
    }


# --- the day -------------------------------------------------------------------------------


def _epoch(key, pe, time, speed, excluded, content, swrs, visit_bins):
    events = mr.nonlocal_event_sets(content)["E_swr"]
    return mr.EpochInputs(
        matched_swrs=pd.DataFrame(
            {
                "event_id": events["event_id"],
                "matched_swr_event": pd.array([1] * len(events), dtype="Int64"),
                "matched_swr_start": events["event_start_s"] - 0.02,
                "n_swrs_overlapping": 1,
            }
        ),
        session=key,
        time=time,
        head_speed=speed,
        port_experiences=pe,
        excluded_intervals=excluded,
        visits=visit_table(key, pe),
        visit_bins=visit_bins,
        content_rows=content,
        swr_intervals=swrs,
        non_local_events=pd.DataFrame(
            {"start_time": pd.Series(dtype=float), "end_time": pd.Series(dtype=float)}
        ),
        dropped_windows=pd.DataFrame(
            {
                "start_time": pd.Series(dtype=float),
                "end_time": pd.Series(dtype=float),
                "reason": pd.Series(dtype=object),
            }
        ),
        exclusions=NO_EXCLUSIONS,
    )


def test_the_day_stacks_its_epochs_and_keeps_a_cell_silent_in_one():
    time, speed, excluded = _axis()
    pe = _experiences()
    _, _, content = _nonlocal_session()
    # the second epoch: the same layout 100 s later
    pe2 = pe.copy()
    for column in (
        "arrival_time",
        "departure_time",
        "reward_on_time",
        "outcome_known_time",
    ):
        pe2[column] = pe2[column] + 100.0
    swrs = pd.DataFrame({"SWR_event": [1], "start_time": [1.2], "end_time": [1.3]})
    swrs2 = swrs.assign(start_time=101.2, end_time=101.3)
    content2 = content.assign(
        epoch=KEY2[2],
        event_start_s=content["event_start_s"] + 100.0,
        event_end_s=content["event_end_s"] + 100.0,
    )
    units = pd.DataFrame(
        {
            "sort_group_id": [1, 1],
            "unit_id": [0, 1],
            # cell 1 fires only in the first epoch
            "spike_times": [np.array([1.1, 101.1, 101.2]), np.array([1.2, 3.1, 3.2])],
        }
    )
    day = mr.day_rows(
        units,
        [
            _epoch(KEY, pe, time, speed, excluded, content, swrs, _visit_bins()),
            _epoch(
                KEY2,
                pe2,
                time + 100.0,
                speed,
                excluded + 100.0,
                content2,
                swrs2,
                _visit_bins(KEY2, 100.0),
            ),
        ],
    )
    assert day.counts.shape == (len(day.rows), 2)
    assert day.rows["epoch"].tolist() == ["02_r1"] * 3 + ["04_r2"] * 3
    assert day.cells[mr.CELL].tolist() == [0, 1]
    np.testing.assert_array_equal(day.counts[:, 0], [1, 0, 0, 2, 0, 0])
    np.testing.assert_array_equal(day.counts[:, 1], [1, 2, 0, 0, 0, 0])
    assert day.left_out[KEY]["n_rows"] == 3
    assert day.events["E_lfp"]["epoch"].tolist() == ["02_r1", "04_r2"]
    assert len(day.events["E_swr"]) == 6
    assert (
        day.events["E_swr@lfp"]["event_id"].tolist()
        == day.events["E_swr"]["event_id"].tolist()
    )
    assert set(day.events) == set(mr.EVENT_SETS)


def test_the_recency_center_is_the_days_and_stored_with_it():
    """``rec``'s centers are computed once per day over the events of every
    epoch of both kinds, kept on the day (``DayRows.recency_centers``), and
    every epoch's ``rec`` reads it."""
    time, speed, excluded = _axis()
    pe = _experiences()
    _, _, content = _nonlocal_session()
    content = _random_shares(content)
    pe2 = pe.copy()
    for column in (
        "arrival_time",
        "departure_time",
        "reward_on_time",
        "outcome_known_time",
    ):
        pe2[column] = pe2[column] + 100.0
    swrs = pd.DataFrame({"SWR_event": [1], "start_time": [1.2], "end_time": [1.3]})
    # the second epoch's recencies are larger: the day's center is not either
    # epoch's own
    content2 = content.assign(
        epoch=KEY2[2],
        event_start_s=content["event_start_s"] + 100.0,
        event_end_s=content["event_end_s"] + 100.0,
        **{cc.SINCE_VISIT: content[cc.SINCE_VISIT] + 2.0},
    )
    units = pd.DataFrame(
        {"sort_group_id": [1], "unit_id": [0], "spike_times": [np.array([1.1])]}
    )
    day = mr.day_rows(
        units,
        [
            _epoch(KEY, pe, time, speed, excluded, content, swrs, _visit_bins()),
            _epoch(
                KEY2,
                pe2,
                time + 100.0,
                speed,
                excluded + 100.0,
                content2,
                swrs.assign(start_time=101.2, end_time=101.3),
                _visit_bins(KEY2, 100.0),
            ),
        ],
    )
    both = pd.concat([content, content2], ignore_index=True)
    centers = mr.recency_centers(both)
    assert centers != pytest.approx(mr.recency_centers(content))
    assert day.recency_centers == pytest.approx(centers)
    for name in ("E_swr", "E_noswr", "E_nonlocal"):
        events = day.events[name]
        for key, frame in ((KEY, content), (KEY2, content2)):
            of = events["epoch"] == key[2]
            expected = _by_hand_recency(frame, centers).loc[events.loc[of, "event_id"]]
            np.testing.assert_allclose(events.loc[of, "rec"], expected, atol=1e-12)
    # the share-weighted sum over the day's events is zero
    assert day.events["E_nonlocal"]["rec"].sum() == pytest.approx(0.0, abs=1e-12)


# --- E_swr at its ripple's start -------------------------------------------------------


def _matched(swr) -> pd.DataFrame:
    # event 2's ripple starts 20 ms before it; event 4 overlaps two SWRs, its
    # matched ripple starts before the first poke-in (at 9.9 s); event 6 has
    # no matched start recorded
    return pd.DataFrame(
        {
            "event_id": swr["event_id"].to_numpy(),
            "matched_swr_event": pd.array([11, 12, pd.NA], dtype="Int64"),
            "matched_swr_start": [10.48, 9.9, np.nan],
            "n_swrs_overlapping": [1, 2, 1],
        }
    )


def _at_lfp(matched=None):
    _, pe, content = _nonlocal_session()
    swr = mr.nonlocal_event_sets(content)["E_swr"]
    time = np.arange(9.0, 32.0, 0.5)
    # the rows: the bin [10.0, 10.5) only
    rows = np.array([2])
    return swr, mr.swr_at_lfp_start(
        swr, _matched(swr) if matched is None else matched, pe, time, rows
    )


def test_e_swr_at_lfp_is_e_swr_with_its_matched_ripples_start():
    swr, (at_lfp, counts) = _at_lfp()
    assert at_lfp["event_id"].tolist() == swr["event_id"].tolist()
    np.testing.assert_allclose(at_lfp["event_start_s"], swr["event_start_s"])
    np.testing.assert_allclose(at_lfp["lfp_start_s"][:2], [10.48, 9.9])
    assert np.isnan(at_lfp["lfp_start_s"].iloc[2])
    np.testing.assert_allclose(
        (at_lfp["event_start_s"] - at_lfp["lfp_start_s"]).iloc[0], 0.02, atol=1e-9
    )
    assert at_lfp["matched_swr_event"].tolist()[:2] == [11, 12]
    # kept as it is, and counted
    assert at_lfp["ripple_start_in_visit"].tolist()[:2] == [True, False]
    assert at_lfp["ripple_start_in_row"].tolist()[:2] == [True, False]
    assert counts == {
        "n_events": 3,
        "n_more_than_one_swr": 1,
        "n_matched_start_missing": 1,
        "n_ripple_start_outside_visit": 1,
        "n_ripple_start_not_in_row": 1,
    }


def test_an_e_swr_event_missing_from_the_matched_table_is_refused():
    swr = mr.nonlocal_event_sets(_nonlocal_session()[2])["E_swr"]
    with pytest.raises(ValueError, match="matched"):
        _at_lfp(_matched(swr).iloc[:2])


def test_a_bin_that_straddles_the_final_poke_out_has_no_negative_leaving_clock():
    """A decode bin is a row when its LEFT edge is inside the visit; its center
    can lie past the final poke-out (by up to half a bin: 1 ms on the 2 ms
    axis; 93 of 1.08 million rows on a real day had a negative clock, which
    the checks' cells refuse). The time until leaving is then 0."""
    rows, _ = _rows(half_width_s=0.05, time_shift=0.4)
    # the bins start at 0.4, 0.9, 1.4, 1.9, ...: [1.9, 2.4) starts inside visit
    # 0 (1.0 to 2.0) and its center, 2.15, is past the poke-out
    straddling = rows[rows["bin_start_s"] == 1.9]
    assert len(straddling) == 1
    assert float(straddling[sf.LEAVING].iloc[0]) == 0.0
    assert (rows[sf.LEAVING] >= 0.0).all()
    assert (rows[sf.ARRIVAL] > 0.0).all()


def test_the_lead_in_is_counted_and_lies_outside_excluded_time():
    """Test 8 of M22, on a 2 ms axis: a row's left edge is more than 250 ms
    from excluded time, so the 150 ms of bins before each piece (the
    lead-in) are outside it; each cell's spikes there are counted as on the
    rows."""
    time = np.arange(0.0, 6.0, 0.002)
    speed = np.full(time.size, 1.0)
    # the second interval ends 252 ms before visit 1's stop starts (3.0 s)
    excluded = pd.DataFrame({"start_time": [1.7, 2.6], "end_time": [1.8, 2.748]})
    pe = _experiences()
    _, _, content = _nonlocal_session()
    swrs = pd.DataFrame({"SWR_event": [1], "start_time": [1.2], "end_time": [1.3]})
    units = pd.DataFrame(
        {
            "sort_group_id": [1, 1],
            "unit_id": [0, 1],
            "spike_times": [np.array([0.9, 0.95, 1.1, 2.9]), np.array([2.99])],
        }
    )
    day = mr.day_rows(
        units, [_epoch(KEY, pe, time, speed, excluded, content, swrs, _visit_bins())]
    )
    rows, lead = day.rows, day.lead_in
    assert list(lead.columns) == list(mr.LEAD_IN_COLUMNS)
    # one piece per visit's stop: 75 bins before each
    starts = rows["bin_start_s"].to_numpy()
    first = starts[np.r_[True, np.diff(rows["bin"].to_numpy()) != 1]]
    np.testing.assert_allclose(first, [1.0, 3.0], atol=1e-9)
    assert len(lead) == 150
    assert not np.isin(lead["bin"], rows["bin"]).any()
    # no lead-in bin touches excluded time; the nearest is 102 ms from it
    for edge in ("bin_start_s", "bin_end_s"):
        assert not interval_mask(lead[edge].to_numpy(), excluded).any()
    gap = lead["bin_start_s"].to_numpy()[:, None] - excluded["end_time"].to_numpy()
    assert gap[gap > 0].min() == pytest.approx(0.102, abs=1e-6)
    # the counts on the lead-in are the cells' spikes in those bins
    np.testing.assert_array_equal(
        day.lead_in_counts,
        mr.spike_counts(list(units["spike_times"]), time, lead["bin"].to_numpy()),
    )
    assert day.lead_in_counts.sum(axis=0).tolist() == [3, 1]
    assert day.counts.sum(axis=0).tolist() == [1, 0]


def test_a_lead_in_bin_near_excluded_time_is_refused():
    """The check behind the rule: with a kernel half-width below the own
    history's reach, a lead-in bin can reach excluded time, and the day is
    refused."""
    time = np.arange(0.0, 6.0, 0.002)
    excluded = pd.DataFrame({"start_time": [2.95], "end_time": [2.96]})
    _, _, content = _nonlocal_session()
    swrs = pd.DataFrame({"SWR_event": [1], "start_time": [1.2], "end_time": [1.3]})
    units = pd.DataFrame(
        {"sort_group_id": [1], "unit_id": [0], "spike_times": [np.array([1.1])]}
    )
    epoch = _epoch(
        KEY,
        _experiences(),
        time,
        np.full(time.size, 1.0),
        excluded,
        content,
        swrs,
        _visit_bins(),
    )
    with pytest.raises(ValueError, match="lead-in bin"):
        mr.day_rows(units, [epoch], half_width_s=0.01)


# --- SWRs without a non-local event, and the dropped windows ------------------------


def _frame(pairs):
    return pd.DataFrame(pairs, columns=["start_time", "end_time"], dtype=float)


def test_swr_without_non_local_partitions_swrs():
    swrs = _frame([(1.0, 1.1), (2.0, 2.1), (3.0, 3.1), (4.0, 4.1)])
    non_local = _frame(
        [(1.05, 1.3), (2.1, 2.4)]
    )  # overlaps the first; abuts the second
    dropped = _frame([(3.05, 3.2)])

    kept, counts = mr.swr_without_non_local(swrs, non_local, dropped)

    np.testing.assert_array_equal(kept["start_time"], [2.0, 4.0])
    assert counts == {
        "n_swr_with_non_local": 1,
        "n_swr_no_non_local": 2,
        "n_swr_no_non_local_unknown": 1,
    }
    assert sum(counts.values()) == len(swrs)


def test_replay_outside_the_cohort_still_counts():
    # The SWR is in the cohort; the non-local event it overlaps starts before
    # the stop (so it is not a cohort event), but it is still replay.
    swrs = _frame([(10.0, 10.1)])
    non_local_all_session = _frame([(9.9, 10.05)])

    kept, counts = mr.swr_without_non_local(swrs, non_local_all_session, _frame([]))

    assert kept.empty and counts["n_swr_with_non_local"] == 1


def test_swr_without_non_local_of_empty_inputs():
    kept, counts = mr.swr_without_non_local(_frame([]), _frame([]), _frame([]))

    assert kept.empty and counts["n_swr_no_non_local"] == 0


def test_the_dropped_events_are_the_non_local_events_and_swrs():
    drops = pd.DataFrame(
        {
            "event_col": [
                "SWR_event",
                "SWR_event",
                "MUA_event",
                "non_local_event",
                "non_local_event",
                "non_local_event",
            ],
            "label": [1, 2, 1, 1, 2, 3],
            "start_time": [5.0, 1.0, 2.0, 3.0, 4.0, 0.5],
            "end_time": [5.1, 1.1, 2.1, 3.1, 4.1, 0.6],
            "speed_eligible": True,
            "drop_reason": [
                "near_artifact",
                "moving",
                "artifact",
                None,
                "overlaps_dropped_event",
                "artifact",
            ],
        }
    )

    dropped = mr.artifact_dropped_events(drops)

    np.testing.assert_allclose(
        dropped[["start_time", "end_time"]].to_numpy(),
        [[0.5, 0.6], [4.0, 4.1], [5.0, 5.1]],
    )
    # each with its drop reason (the dropped windows' reason)
    assert dropped["reason"].tolist() == [
        "artifact",
        "overlaps_dropped_event",
        "near_artifact",
    ]


# --- the dropped events that reach the rows ------------------------------------------


def _dropped(*windows, reason="artifact") -> pd.DataFrame:
    return pd.DataFrame(
        [
            dict(zip(("animal", "session_date", "epoch"), key, strict=True))
            | {"start_time": start, "end_time": end, "reason": reason}
            for key, start, end in windows
        ],
        columns=["animal", "session_date", "epoch", "start_time", "end_time", "reason"],
    )


def test_a_dropped_event_next_to_rows_is_counted_and_one_far_from_any_is_not():
    """The synthetic day's first visit of each epoch has rows of 2 ms from
    1.0 to 2.2 s (centers 1.001 to 2.199 s), its second from 5.2 s. A dropped
    event at 2.3005 to 2.35 s has its kernel window (2.0505, 2.8005) s over
    the rows centered at 2.051 to 2.199 s: 75 rows, 0.15 s; one at 3.5 to
    3.6 s reaches none; the second epoch has no dropped event."""
    from continuum_swr_replay.analysis.replay_models.mpfc.validation import (
        synthetic_days as md,
    )

    rows = md.day_rows(0, n_visits=2).rows
    near, far = (*KEY, 2.3005, 2.35), (*KEY, 3.5, 3.6)
    found = mr.dropped_reach(
        rows, _dropped((KEY, near[3], near[4]), (KEY, far[3], far[4]))
    )
    assert set(found) == {"/".join(KEY), "/".join(KEY2)}
    first = found["/".join(KEY)]
    assert first["n_dropped"] == 2
    assert first["n_dropped_reaching_rows"] == 1
    assert first["n_rows_in_reach"] == 75
    assert first["seconds_in_reach"] == pytest.approx(0.15)
    assert found["/".join(KEY2)] == {
        "n_dropped": 0,
        "n_dropped_reaching_rows": 0,
        "n_rows_in_reach": 0,
        "seconds_in_reach": 0.0,
        "by_reason": {},
    }
    # by reason: the one reason of the epoch's two events, the same counts
    assert first["by_reason"] == {
        "artifact": {k: v for k, v in first.items() if k != "by_reason"}
    }


def test_a_long_dropped_event_reaches_the_rows_to_its_end_and_a_row_is_counted_once():
    """An event from 1.5005 to 1.9005 s (its last sample) occupies to 1.9025 s
    and reaches the rows centered in (1.2505, 1.9025): 1.251 to 1.901 s, 326
    rows; a second one at 1.6 s, inside its reach, adds the rows to 1.85 s,
    which it already holds. (Before an event's end was its last sample, the
    reach ended at 1.9005 s: 325 rows.)"""
    from continuum_swr_replay.analysis.replay_models.mpfc.validation import (
        synthetic_days as md,
    )

    rows = md.day_rows(0, n_visits=2, epochs=("02_r1",)).rows
    found = mr.dropped_reach(
        rows, _dropped((KEY, 1.5005, 1.9005), (KEY, 1.6005, 1.6105))
    )
    entry = found["/".join(KEY)]
    assert entry["n_dropped_reaching_rows"] == 2
    assert entry["n_rows_in_reach"] == 326
    assert entry["seconds_in_reach"] == pytest.approx(0.652)


def test_the_day_keeps_each_epochs_dropped_windows_with_its_session():
    time, speed, excluded = _axis()
    _, _, content = _nonlocal_session()
    swrs = pd.DataFrame({"SWR_event": [1], "start_time": [1.2], "end_time": [1.3]})
    epoch = _epoch(
        KEY, _experiences(), time, speed, excluded, content, swrs, _visit_bins()
    )
    epoch = dataclasses.replace(
        epoch,
        dropped_windows=pd.DataFrame(
            {"start_time": [7.0], "end_time": [7.2], "reason": ["artifact"]}
        ),
    )
    units = pd.DataFrame(
        {"sort_group_id": [1], "unit_id": [0], "spike_times": [np.array([1.1])]}
    )
    day = mr.day_rows(units, [epoch])
    pd.testing.assert_frame_equal(day.dropped_windows, _dropped((KEY, 7.0, 7.2)))


# --- the matched-count sets ----------------------------------------------------------


def test_the_matched_sets_draw_as_many_events_as_the_ripple_only_set_per_epoch():
    """The lead, 2026-12-03 16:40 PST: per epoch, ``m`` events of each kind, ``m`` the epoch's
    ``E_lfp_only`` events (all of a kind's when it has fewer); the rest keep
    a set of their own, so matched and rest partition the kind's events."""
    from continuum_swr_replay.analysis.replay_models.mpfc.validation import (
        synthetic_days as md,
    )

    day = md.day_rows(4, n_visits=6, events_per_visit=6, matched=False)
    # an epoch with fewer SWR events than ripple-only ones: all of them drawn
    swr = day.events["E_swr"]
    second = np.flatnonzero(swr["epoch"].to_numpy() == md.EPOCHS[1])
    day.events["E_swr"] = swr.drop(index=second[2:]).reset_index(drop=True)
    sets = mr.matched_event_sets(day.events, seed=7, day=md.DAY)
    for kind, (matched, rest) in mr.MATCHED_SETS.items():
        events = day.events[kind]
        for epoch in md.EPOCHS:
            m = int((day.events["E_lfp_only"]["epoch"] == epoch).sum())
            n = int((events["epoch"] == epoch).sum())
            assert (sets[matched]["epoch"] == epoch).sum() == min(m, n)
            assert (sets[rest]["epoch"] == epoch).sum() == n - min(m, n)
        both = pd.concat([sets[matched], sets[rest]]).sort_values(
            ["epoch", "event_start_s"], kind="stable"
        )
        pd.testing.assert_frame_equal(
            both.reset_index(drop=True),
            events.sort_values(["epoch", "event_start_s"], kind="stable").reset_index(
                drop=True
            ),
        )
    assert (sets["E_swr_matched"]["epoch"] == md.EPOCHS[1]).sum() == 2
    # the draw is the seed's: the same seed the same events, another seed others
    again = mr.matched_event_sets(day.events, seed=7, day=md.DAY)
    other = mr.matched_event_sets(day.events, seed=8, day=md.DAY)
    for name in mr.MATCHED_EVENT_SETS:
        pd.testing.assert_frame_equal(sets[name], again[name])
    assert not sets["E_noswr_matched"]["event_id"].equals(
        other["E_noswr_matched"]["event_id"]
    )


def test_adding_the_matched_sets_changes_no_other_set():
    from continuum_swr_replay.analysis.replay_models.mpfc.validation import (
        synthetic_days as md,
    )

    day = md.day_rows(4, n_visits=6, events_per_visit=6, matched=False)
    before = {k: v.copy() for k, v in day.events.items()}
    matched = mr.with_matched_sets(day, seed=3)
    assert set(matched.events) == set(mr.EVENT_SETS) | set(mr.MATCHED_EVENT_SETS)
    for name, frame in before.items():
        pd.testing.assert_frame_equal(matched.events[name], frame)
        pd.testing.assert_frame_equal(day.events[name], frame)
    np.testing.assert_array_equal(matched.counts, day.counts)
    pd.testing.assert_frame_equal(matched.rows, day.rows)


# --- the cap on the time since arrival (rule 5) ------------------------------------------


def _long_visit():
    """One visit of 100 s at well 2 (first poke-in at 1.0 s), one stop over
    all of it; a time axis of 0.5 s bins from 0 to 110 s."""
    pe = port_experiences([2], np.array([True]), dwell_s=[100.0])
    s = session_tables(KEY, [1.0], [101.0], [True], [], stops=[(1.0, 101.0, 0)])
    none = pd.DataFrame({"start_time": pd.Series(dtype=float)}).assign(
        end_time=pd.Series(dtype=float)
    )
    bins = visit_cohort.cohort_rows(
        s.stop_table,
        s.events,
        pe,
        kind="SWR",
        excluded_intervals=none.assign(
            animal=KEY[0], session_date=KEY[1], epoch=KEY[2]
        ),
        visit_time_cap_s=None,
    ).rows
    time = np.arange(0.0, 110.0, 0.5)
    return s, pe, bins, time


def test_rows_after_the_cap_are_left_out_and_counted():
    """The rows end at the cap: each row's time since arrival (its center) at
    most 60 s, the one rule (``well_visits.within_visit_time_cap``); the stop
    bins after it are counted as ``after_visit_time_cap``, the rate series'
    reason. The rows' seconds are the rate design's in-visit seconds with the
    cap (``visit_cohort.cohort_rows``, cut at the cap), and without the cap
    every stop bin is a row."""
    s, pe, bins, time = _long_visit()
    excluded = pd.DataFrame({"start_time": [], "end_time": []})
    speed = np.zeros(time.size)
    visits = visit_table(KEY, pe)
    rows, left_out = mr.epoch_rows(KEY, time, speed, pe, excluded, visits, bins)
    assert rows[sf.ARRIVAL].max() <= 60.0
    assert len(rows) == 120  # 1.0 to 61.0 s, centers 0.25 to 59.75 s
    assert left_out["after_visit_time_cap"] == 80  # 61.0 to 101.0 s
    assert left_out["outside_stop"] == 0
    rate = visit_cohort.cohort_rows(
        s.stop_table,
        s.events,
        pe,
        kind="SWR",
        excluded_intervals=pd.DataFrame({"start_time": [], "end_time": []}).assign(
            animal=KEY[0], session_date=KEY[1], epoch=KEY[2]
        ),
        visit_time_cap_s=60.0,
    )
    rate_seconds = (rate.rows["bin_end_s"] - rate.rows["bin_start_s"]).sum()
    row_seconds = (rows["bin_end_s"] - rows["bin_start_s"]).sum()
    assert row_seconds == pytest.approx(rate_seconds)
    assert rate.counts["bins_after_visit_time_cap"] > 0
    uncapped, left = mr.epoch_rows(
        KEY, time, speed, pe, excluded, visits, bins, visit_time_cap_s=None
    )
    assert len(uncapped) == 200
    assert left["after_visit_time_cap"] == 0
    # a cap of 20 s
    short, left = mr.epoch_rows(
        KEY, time, speed, pe, excluded, visits, bins, visit_time_cap_s=20.0
    )
    assert len(short) == 40 and left["after_visit_time_cap"] == 160


def test_an_swr_after_the_cap_or_in_an_active_exclusion_is_not_in_e_lfp():
    """``E_lfp`` reads the analyzed visit time at each SWR's first sample
    (``well_visits.analyzed_visit_index``): an SWR 70 s after the first
    poke-in is left out at a cap of 60 s, and one in an active analysis
    exclusion too, each counted."""
    _, pe, _, _ = _long_visit()
    swrs = pd.DataFrame(
        {
            "SWR_event": [1, 2, 3, 4],
            "start_time": [5.0, 30.0, 61.0, 71.0],
            "end_time": [5.1, 30.1, 61.1, 71.1],
        }
    )
    none = pd.DataFrame({"start_time": [], "end_time": []})
    exclusions = ActiveExclusions(
        intervals=pd.DataFrame(
            {"start_time": [29.0], "end_time": [31.0], "reason": ["camera_gap"]}
        ),
        active=("camera_gap",),
    )
    sets, _, counts = mr.lfp_event_sets(swrs, none, none, pe, exclusions=exclusions)
    # 61.0 s is 60 s after the first poke-in: at the cap, in
    assert sets["E_lfp"]["event_id"].tolist() == [1, 3]
    assert counts["n_swr_start_outside_visit"] == 0
    assert counts["n_swr_overlaps_analysis_exclusion"] == 1
    assert counts["n_swr_start_after_visit_time_cap"] == 1
    assert counts["n_lfp"] == 2
    sets, _, counts = mr.lfp_event_sets(
        swrs, none, none, pe, exclusions=NO_EXCLUSIONS, visit_time_cap_s=None
    )
    assert sets["E_lfp"]["event_id"].tolist() == [1, 2, 3, 4]


def test_an_swr_whose_window_overlaps_an_active_exclusion_is_not_in_e_lfp():
    """For the exclusions an SWR is left out on any overlap of its window
    (start to its last sample, closed;
    ``well_visits.window_in_analyzed_visit_time``), as a non-local event is
    labeled: one that starts just before an active interval and runs into it
    is left out, counted; one that ends just before it is kept. The visit and
    the cap stay by the first sample: an SWR that starts before the cap and
    runs past it is kept."""
    _, pe, _, _ = _long_visit()
    swrs = pd.DataFrame(
        {
            "SWR_event": [1, 2, 3, 4],
            "start_time": [28.95, 28.80, 31.0, 60.95],
            "end_time": [29.10, 28.99, 31.1, 61.10],
        }
    )
    none = pd.DataFrame({"start_time": [], "end_time": []})
    exclusions = ActiveExclusions(
        intervals=pd.DataFrame(
            {"start_time": [29.0], "end_time": [31.0], "reason": ["camera_gap"]}
        ),
        active=("camera_gap",),
    )
    sets, _, counts = mr.lfp_event_sets(swrs, none, none, pe, exclusions=exclusions)
    # 1 runs into the interval; 3 starts on its closed end
    assert sets["E_lfp"]["event_id"].tolist() == [2, 4]
    assert sets["E_lfp"][sf.UNIT].tolist() == [0, 0]
    assert counts["n_swr_overlaps_analysis_exclusion"] == 2
    assert counts["n_swr_start_after_visit_time_cap"] == 0
    assert counts["n_lfp"] == 2
    assert "n_swr_start_in_analysis_exclusion" not in counts


def test_the_share_weights_are_the_content_rows_shares_on_each_arm():
    """``arm_0`` to ``arm_8`` (the place models, the lead 2026-12-11): an
    event's summed ``arm_fraction`` on each arm of the content rows, 0 (not
    NaN) on an arm the event has no row on; the nine sum to 1."""
    _, _, content = _nonlocal_session()
    content = _random_shares(content)
    # event 3 has no row on arm 8: its share there is 0, and its arm 8
    # content moved to arm 7 so its shares still sum to 1
    gone = (content["event_id"] == 3) & (content["candidate_arm"] == 8)
    assert gone.sum() == 1
    moved = content.loc[gone, "arm_fraction"].iloc[0]
    to = (content["event_id"] == 3) & (content["candidate_arm"] == 7)
    content.loc[to, "arm_fraction"] += moved
    content = content[~gone].reset_index(drop=True)
    sets = mr.nonlocal_event_sets(content)
    assert mr.ARM_SHARES == tuple(f"arm_{a}" for a in range(9))
    for name in ("E_swr", "E_noswr", "E_nonlocal"):
        assert set(mr.ARM_SHARES) <= set(sets[name].columns)
    ours = sets["E_nonlocal"].set_index("event_id")[list(mr.ARM_SHARES)]
    assert ours.notna().all().all()
    theirs = (
        content.pivot_table(
            index="event_id",
            columns="candidate_arm",
            values="arm_fraction",
            aggfunc="sum",
        )
        .reindex(index=ours.index, columns=range(9))
        .fillna(0.0)
    )
    np.testing.assert_allclose(ours.to_numpy(), theirs.to_numpy())
    np.testing.assert_allclose(ours.sum(axis=1), 1.0)
    assert ours.loc[3, "arm_8"] == 0.0
    # the place weights are sums of the shares: current is the current arm's
    events = sets["E_nonlocal"].set_index("event_id")
    current = (
        content[content[cc.PLACE] == "current"]
        .set_index("event_id")["candidate_arm"]
        .loc[ours.index]
    )
    np.testing.assert_allclose(
        events["current"],
        [ours.loc[e, f"arm_{a}"] for e, a in current.items()],
    )
    trunk = ours[["arm_6", "arm_7", "arm_8"]].sum(axis=1)
    np.testing.assert_allclose(events["near_trunk"] + events["far_trunk"], trunk)
