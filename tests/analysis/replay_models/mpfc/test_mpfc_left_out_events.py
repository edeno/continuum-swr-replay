"""The events the mPFC day leaves out for the 60 s cap or an active analysis
exclusion are treated as the events the analyzed-time rule dropped are (the
lead's decision of 2026-12-08): each enters ``DayRows.dropped_windows`` with
its reason, the rows in its kernel's reach are counted with that reason
(``rows.dropped_reach``), and no matched control window overlaps it.

The day is built by the real path on hand-made tables
(``family.epoch_nonlocal_rows``, ``rows.day_rows``): one visit of 80 s with an
SWR event 60.1 s after its first poke-in (after the cap), one visit of 1 s
with a No SWR event that runs into an active interval of lost tracking. The
last test runs ``family.real_day_rows`` on such tables, its loaders replaced:
a visit that an active interval covers whole, with an event in it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_definition import analysis_exclusions as ax
from continuum_swr_replay.analysis.replay_models import content_cohort as cc
from continuum_swr_replay.analysis.replay_models import visit_cohort as vc
from continuum_swr_replay.analysis.replay_models.mpfc import family as mfam
from continuum_swr_replay.analysis.replay_models.mpfc import models as mm
from continuum_swr_replay.analysis.replay_models.mpfc import plain_responses as pr
from continuum_swr_replay.analysis.replay_models.mpfc import rows as mr
from continuum_swr_replay.analysis.replay_models.visit_covariates import (
    PORT_BELIEFS,
    PORT_VARIANCES,
    QVALS_COVARIATES,
    QVALS_TRIAL,
)
from continuum_swr_replay.parameters import DECODE_SAMPLE_S
from tests.support._content_series_tables import event_arm_rows, visit_table
from tests.support._event_history_simulation import session_tables
from tests.support._swr_inventory_fixtures import (
    use_analysis_only_run,
    write_analysis_only_run,
)

KEY = ("chimi", "20200101", "02_r1")
EPOCH = "chimi20200101_02_r1_HPC"

#: (start, last sample, is_swr, visit): visit 0 from 1 to 81 s, visit 1 from
#: 90 to 91 s
EVENTS = [
    (5.0, 5.1, True, 0),
    (30.0, 30.1, False, 0),
    (61.1, 61.2, True, 0),  # 60.1 s after the first poke-in: after the cap
    (90.05, 90.15, True, 1),
    (90.6, 90.7, False, 1),  # runs into the active interval below
]
CAPPED = (61.1, 61.2)
LABELED = (90.6, 90.7)
#: lost tracking (a behavioral reason: not widened), active by default
INTERVAL = (90.68, 90.72, "lost_tracking_moved")


def _arm_table(events, experiences) -> pd.DataFrame:
    """The event-arm rows of ``events`` (as :data:`EVENTS`), most of each
    event's share on the visit's own arm."""
    pe = experiences
    listed = [
        (v, start, end - start + DECODE_SAMPLE_S, swr) for start, end, swr, v in events
    ]
    table = event_arm_rows(
        KEY, pe["port"].astype(int).tolist(), pe["is_reward"].to_numpy(bool), pe, listed
    )
    table["arm_fraction"] = np.where(
        table["candidate_arm"] == table["occupancy_well_arm"], 0.6, 0.05
    )
    return table


def _day(tmp_path, monkeypatch, *intervals) -> mr.DayRows:
    use_analysis_only_run(
        monkeypatch,
        write_analysis_only_run(tmp_path, {EPOCH: [*(intervals or (INTERVAL,))]}),
    )
    s = session_tables(
        KEY,
        [1.0, 90.0],
        [81.0, 91.0],
        [True, False],
        EVENTS,
        stops=[(1.0, 81.0, 0), (90.0, 91.0, 1)],
    )
    exclusions = {EPOCH: ax.epoch_exclusions(EPOCH)}
    events = ax.with_exclusion_labels(
        s.events, "event_start_s", "event_end_s", exclusions, [EPOCH] * len(s.events)
    )
    assert events[ax.LABEL_COLUMN].ne("").sum() == 1
    pe = s.port_experiences
    table = _arm_table(EVENTS, pe)
    table = ax.with_exclusion_labels(
        table, "event_start_s", "event_end_s", exclusions, [EPOCH] * len(table)
    )
    settings = mm.default_settings()
    cohort = cc.content_rows(
        table,
        {KEY: pe},
        visit_table(KEY, pe),
        reference_log_duration=cc.reference_log_duration(table),
    )
    artifact = pd.DataFrame(
        {
            "start_time": pd.Series(dtype=float),
            "end_time": pd.Series(dtype=float),
            "reason": pd.Series(dtype=object),
        }
    )
    content, dropped = mfam.epoch_nonlocal_rows(
        cohort,
        s.stop_table,
        events,
        pe,
        KEY,
        excluded_intervals=s.excluded_intervals,
        settings=settings,
        artifact_dropped=artifact,
    )
    bins = vc.cohort_rows(
        s.stop_table,
        events.iloc[:0],
        pe,
        kind="SWR",
        excluded_intervals=s.excluded_intervals,
        visit_time_cap_s=None,
        active_exclusions=settings.analysis_exclusions,
    ).rows
    time = np.arange(0.0, 95.0, DECODE_SAMPLE_S)
    e_swr = mr.nonlocal_event_sets(content)["E_swr"]
    epoch = mr.EpochInputs(
        session=KEY,
        time=time,
        head_speed=np.zeros(time.size),
        port_experiences=pe,
        excluded_intervals=s.excluded_intervals[["start_time", "end_time"]],
        visits=visit_table(KEY, pe),
        visit_bins=bins,
        content_rows=content,
        swr_intervals=pd.DataFrame(
            {
                "SWR_event": [1, 2, 3, 4],
                "start_time": [5.0, 61.08, 90.04, 90.62],
                "end_time": [5.08, 61.16, 90.12, 90.69],
            }
        ),
        non_local_events=events.rename(
            columns={"event_start_s": "start_time", "event_end_s": "end_time"}
        )[["start_time", "end_time"]],
        dropped_windows=dropped,
        matched_swrs=pd.DataFrame(
            {
                "event_id": e_swr["event_id"],
                "matched_swr_event": pd.array([1] * len(e_swr), dtype="Int64"),
                "matched_swr_start": e_swr["event_start_s"] - 0.01,
                "n_swrs_overlapping": 1,
            }
        ),
        exclusions=ax.active_epoch_exclusions(EPOCH, settings.analysis_exclusions),
    )
    units = pd.DataFrame(
        {"sort_group_id": [1], "unit_id": [0], "spike_times": [np.array([2.0])]}
    )
    return mr.day_rows(units, [epoch], visit_time_cap_s=settings.visit_time_cap_s)


@pytest.fixture
def day(tmp_path, monkeypatch):
    return _day(tmp_path, monkeypatch)


def _reasons(windows: pd.DataFrame, span) -> list:
    at = np.isclose(windows["start_time"], span[0]) & np.isclose(
        windows["end_time"], span[1]
    )
    return (
        windows.loc[at, "reason"].tolist() if "reason" in windows else [None] * at.sum()
    )


def test_an_event_after_the_cap_or_in_an_active_exclusion_is_a_dropped_window(day):
    starts = day.events["E_nonlocal"]["event_start_s"].tolist()
    assert CAPPED[0] not in starts and LABELED[0] not in starts
    windows = day.dropped_windows
    assert _reasons(windows, CAPPED) == [vc.AFTER_VISIT_TIME_CAP]
    assert _reasons(windows, LABELED) == [vc.IN_ANALYSIS_EXCLUSION]
    # and the SWRs E_lfp leaves out for the same reasons
    assert _reasons(windows, (61.08, 61.16)) == [vc.AFTER_VISIT_TIME_CAP]
    assert _reasons(windows, (90.62, 90.69)) == [vc.IN_ANALYSIS_EXCLUSION]
    assert len(windows) == 4


def test_an_event_while_the_animal_is_away_is_a_dropped_window(tmp_path, monkeypatch):
    """Left out only because the animal was away from the well: in the event
    history of the rate and content series, and here a dropped window, as an
    event after the cap is."""
    day = _day(tmp_path, monkeypatch, (*INTERVAL[:2], "time_away"))
    for name, events in day.events.items():
        assert not np.isclose(events["event_start_s"], LABELED[0]).any(), name
    assert _reasons(day.dropped_windows, LABELED) == [vc.AWAY_FROM_WELL]
    # and the SWR E_lfp leaves out for the same excursion
    assert _reasons(day.dropped_windows, (90.62, 90.69)) == [vc.AWAY_FROM_WELL]


def test_an_swr_away_from_the_well_with_another_reason_is_in_the_exclusion(
    tmp_path, monkeypatch
):
    """The SWR and the non-local event touch an excursion and lost tracking:
    neither is left out only for the excursion."""
    day = _day(tmp_path, monkeypatch, (*INTERVAL[:2], "time_away"), INTERVAL)
    for span in (LABELED, (90.62, 90.69)):
        assert _reasons(day.dropped_windows, span) == [vc.IN_ANALYSIS_EXCLUSION]


def test_the_rows_in_their_reach_are_counted_with_their_reason(day):
    """The rows end at the cap (61.0 s): the capped event's reach (60.85 s to
    its end) holds the 75 rows centered at 60.851 to 60.999 s, which the
    capped SWR's reach (from 60.83 s) holds too, with 10 rows more. The
    labeled event's reach (90.35 to 90.85 s) and its SWR's (90.37 to 90.87 s)
    hold 0.52 s less the 40 ms of the active interval, which are no rows: 240
    rows."""
    reach = mr.dropped_reach(day.rows, day.dropped_windows)["/".join(KEY)]
    by_reason = reach["by_reason"]
    assert by_reason[vc.AFTER_VISIT_TIME_CAP]["n_dropped"] == 2
    assert by_reason[vc.AFTER_VISIT_TIME_CAP]["n_rows_in_reach"] == 85
    assert by_reason[vc.IN_ANALYSIS_EXCLUSION]["n_dropped"] == 2
    assert by_reason[vc.IN_ANALYSIS_EXCLUSION]["n_rows_in_reach"] == 240
    assert reach["n_dropped"] == 4


@pytest.mark.parametrize("seed", range(40))
def test_no_control_window_overlaps_a_left_out_event(day, seed):
    windows = pr.matched_windows(day, seed=seed).windows
    windows = windows[np.isfinite(windows["window_start_s"])]
    for start, end in (CAPPED, LABELED):
        assert not (
            (windows["window_start_s"] < end + DECODE_SAMPLE_S)
            & (windows["window_end_s"] > start)
        ).any()


#: Visit 1 (90 to 91 s) and the event in it, covered whole by an interval.
COVERING = (89.9, 91.1, "camera_gap")
IN_COVERED_VISIT = (90.6, 90.7, False, 1)


def _real_day(tmp_path, monkeypatch, listed) -> mr.DayRows:
    """``family.real_day_rows`` of one epoch, its readers replaced by the
    tables of :func:`session_tables` with the events ``listed``."""
    import sys
    import types

    from continuum_swr_replay.analysis.event_definition import analyzed_time
    from continuum_swr_replay.analysis.replay_models import visit_tables as vt

    s = session_tables(
        KEY,
        [1.0, 90.0, 100.0],
        [81.0, 91.0, 110.0],
        [True, False, True],
        listed,
        stops=[(1.0, 81.0, 0), (90.0, 91.0, 1), (100.0, 110.0, 2)],
    )
    exclusions = {EPOCH: ax.epoch_exclusions(EPOCH)}

    def labeled(table):
        return ax.with_exclusion_labels(
            table, "event_start_s", "event_end_s", exclusions, [EPOCH] * len(table)
        )

    events = labeled(s.events).assign(
        event_id=np.arange(1, len(listed) + 1, dtype=np.uint64),
        matched_swr_event=pd.array([pd.NA] * len(listed), dtype="Int64"),
        matched_swr_start=np.nan,
        n_swrs_overlapping=0,
    )
    arms = labeled(_arm_table(listed, s.port_experiences))
    cache = {
        "tables": {
            "stop_table": s.stop_table,
            "event_table": events,
            "event_arm_table": arms,
        },
        # no behavior-model row: every visit stays, its q values missing
        "qvals": pd.DataFrame(
            columns=[
                "stop_id",
                QVALS_TRIAL,
                "chosen_arm",
                "trial_reward",
                *QVALS_COVARIATES,
                *PORT_BELIEFS,
                *PORT_VARIANCES,
            ],
            dtype=float,
        ),
        "reference": cc.reference_log_duration(arms),
        "excluded": s.excluded_intervals.assign(
            animal=KEY[0], session_date=KEY[1], epoch=KEY[2]
        ),
    }
    units = pd.DataFrame(
        {"sort_group_id": [1], "unit_id": [0], "spike_times": [np.array([2.0])]}
    )
    spikes = types.ModuleType("continuum_swr_replay.data_loaders.spikes")
    spikes.get_pfc_units = lambda nwb, area: units
    monkeypatch.setitem(sys.modules, spikes.__name__, spikes)
    time = np.arange(0.0, 115.0, DECODE_SAMPLE_S)
    frame = pd.DataFrame({"head_speed": 0.0}, index=time)
    none = pd.DataFrame({"SWR_event": [], "start_time": [], "end_time": []})
    drops = pd.DataFrame(
        {"event_col": [], "drop_reason": [], "start_time": [], "end_time": []}
    )
    monkeypatch.setattr(vt, "cached_experiences", lambda key: s.port_experiences)
    monkeypatch.setattr(mfam.pd, "read_pickle", lambda path: frame)
    monkeypatch.setattr(analyzed_time, "with_swr_source", lambda raw: raw)
    monkeypatch.setattr(analyzed_time, "swr_intervals", lambda dot: none)
    monkeypatch.setattr(analyzed_time, "artifact_event_drops", lambda raw: drops)
    return mfam.real_day_rows([KEY], mm.default_settings(), cache)[0]


def test_a_visit_an_exclusion_covers_leaves_with_its_events(tmp_path, monkeypatch):
    """The covered visit has no row; its event is joined to the visit, leaves
    every event set and is a dropped window; the other visits' rows are those
    made without it."""
    use_analysis_only_run(
        monkeypatch, write_analysis_only_run(tmp_path, {EPOCH: [COVERING]})
    )
    others = [(5.0, 5.1, True, 0), (102.0, 102.1, False, 2)]
    day = _real_day(tmp_path, monkeypatch, [others[0], IN_COVERED_VISIT, others[1]])
    without = _real_day(tmp_path, monkeypatch, others)

    assert set(day.rows["well_visit_id"].astype(int)) == {0, 2}
    for name, events in day.events.items():
        assert not np.isclose(events["event_start_s"], IN_COVERED_VISIT[0]).any(), name
    assert _reasons(day.dropped_windows, IN_COVERED_VISIT[:2]) == [
        vc.IN_ANALYSIS_EXCLUSION
    ]
    pd.testing.assert_frame_equal(day.rows, without.rows)
