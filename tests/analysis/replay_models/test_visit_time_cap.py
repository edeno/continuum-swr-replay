"""The cap on the time since a visit's first poke-in (the lead's decision of
2026-12-06, ``analysis.constants.VISIT_TIME_CAP_S``), on a hand-made session.

Four visits (port experiences), in 15 ms bins (``RATE_BIN_S``):

=====  =====  ==============  ====================================  =========
visit  well   span (s)        stops (span, s)                       outcome
=====  =====  ==============  ====================================  =========
0      1      100.0 - 200.0   100: 100.0 - 150.0; 101: 155.0 -      omission
                              198.0 (across the cap, 160 s)         at 101 s
1      2      220.0 - 230.0   102: 220.5 - 229.0                    reward at
                                                                    221 s
2      3      300.0 - 400.0   103: 370.0 - 380.0 (wholly after the  reward at
                              cap)                                  301 s
3      4      420.0 - 425.0   104: 420.5 - 424.5                    omission
                                                                    at 421 s
=====  =====  ==============  ====================================  =========

Events: 120.0 SWR; 159.0 No SWR; 160.0 No SWR (exactly at the cap of visit
0); 170.0 SWR and 190.0 No SWR (after it); 222.0 SWR; 375.0 SWR (after the
cap of visit 2); 422.0 No SWR.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.constants import VISIT_TIME_CAP_S
from continuum_swr_replay.analysis.event_definition.well_visits import (
    within_visit_time_cap,
)
from continuum_swr_replay.analysis.replay_models import content_cohort as cc
from continuum_swr_replay.analysis.replay_models import series_form as sf
from continuum_swr_replay.analysis.replay_models import visit_cohort as vc
from continuum_swr_replay.analysis.replay_models.content import design as cd
from continuum_swr_replay.analysis.replay_models.visit_covariates import (
    PORT_BELIEFS,
    PORT_VARIANCES,
    SINCE_RULE_CHANGE,
    UNCERTAINTY,
    VALUE,
)
from continuum_swr_replay.data_loaders.constants import ALL_ARMS

SESSION = {"animal": "rat", "session_date": "20200101", "epoch": "02_r1"}
KEY = tuple(SESSION.values())
VISITS = np.array([[100.0, 200.0], [220.0, 230.0], [300.0, 400.0], [420.0, 425.0]])
CAP = 60.0
#: (start, end, is_swr, visit)
EVENTS = [
    (120.0, 120.1, True, 0),
    (159.0, 159.05, False, 0),
    (160.0, 160.05, False, 0),
    (170.0, 170.1, True, 0),
    (190.0, 190.05, False, 0),
    (222.0, 222.1, True, 1),
    (375.0, 375.1, True, 2),
    (422.0, 422.05, False, 3),
]


def _stops() -> pd.DataFrame:
    visit = [0, 0, 1, 2, 3]
    return pd.DataFrame(
        {
            "stop_id": [100, 101, 102, 103, 104],
            "stop_start": [100.0, 155.0, 220.5, 370.0, 420.5],
            "stop_end": [150.0, 198.0, 229.0, 380.0, 424.5],
            "visit_context": "in_visit",
            "overlapping_visit_id": pd.array(visit, dtype="Int64"),
            "visit_first_poke_in_s": VISITS[visit, 0],
            "visit_last_poke_out_s": VISITS[visit, 1],
            "visit_stretch_index": pd.array([0, 1, 0, 0, 0], dtype="Int64"),
        }
    ).assign(**SESSION)


def _experiences() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "experience_id": [0, 1, 2, 3],
            "movement_trial_number": pd.array([pd.NA, 1, 2, 3], dtype="Int64"),
            "is_initial_experience": [True, False, False, False],
            "is_boundary_derived": False,
            "outcome_observed": True,
            "port": [1, 2, 3, 4],
            "patch": [1, 2, 2, 3],
            "arrival_time": VISITS[:, 0],
            "departure_time": VISITS[:, 1],
            "reward_on_time": [np.nan, 221.0, 301.0, np.nan],
            "outcome_known_time": [101.0, 221.0, 301.0, 421.0],
            "is_reward": [False, True, True, False],
        }
    )


def _events() -> pd.DataFrame:
    events = pd.DataFrame(
        EVENTS, columns=["event_start_s", "event_end_s", "is_swr", "visit"]
    )
    visit = events.pop("visit").to_numpy()
    start = events["event_start_s"].to_numpy()
    return events.assign(
        visit_context="in_visit",
        well_visit_id=pd.array(visit, dtype="Int64"),
        time_since_visit_start_s=start - VISITS[visit, 0],
        time_until_visit_end_s=VISITS[visit, 1] - start,
        **SESSION,
    )


def _excluded() -> pd.DataFrame:
    return pd.DataFrame(
        {
            **{c: pd.Series(dtype=object) for c in SESSION},
            "start_time": pd.Series(dtype=float),
            "end_time": pd.Series(dtype=float),
        }
    )


def _qvals() -> pd.DataFrame:
    """One trial per stop; the two stops of visit 0 are one trial."""
    stop = [100, 101, 102, 103, 104]
    trial = [0, 0, 1, 2, 3]
    return pd.DataFrame(
        {
            "stop_id": stop,
            "trial_number_by_epoch": trial,
            "chosen_arm": [1, 1, 2, 3, 4],
            VALUE: [0.5, 0.5, 0.6, 0.7, 0.4],
            UNCERTAINTY: [0.05, 0.05, 0.04, 0.03, 0.04],
            SINCE_RULE_CHANGE: trial,
            "outcome_known_time": [101.0, 101.0, 221.0, 301.0, 421.0],
            "rpe_postoutcome": 0.5,
            "trial_reward": [0, 0, 1, 1, 0],
            **dict.fromkeys(PORT_BELIEFS, 0.5),
            **dict.fromkeys(PORT_VARIANCES, 0.05),
        }
    )


def _rows(kind: str, cap: float | None) -> vc.CohortRows:
    return vc.cohort_rows(
        _stops(),
        _events(),
        _experiences(),
        kind=kind,
        excluded_intervals=_excluded(),
        qvals=_qvals(),
        visit_time_cap_s=cap,
    )


def test_the_rule_keeps_a_time_at_the_cap_and_drops_a_later_one():
    t = np.array([0.0, 59.999, 60.0, 60.0 + 1e-9, 100.0])
    np.testing.assert_array_equal(
        within_visit_time_cap(t, 60.0), [True, True, True, False, False]
    )
    assert within_visit_time_cap(t, None).all()
    assert VISIT_TIME_CAP_S == 60.0


@pytest.mark.parametrize("bad", [0.0, -1.0, np.inf, np.nan])
def test_the_rule_refuses_a_cap_that_is_not_positive(bad):
    with pytest.raises(ValueError, match="visit time cap"):
        within_visit_time_cap(np.array([1.0]), bad)


@pytest.mark.parametrize("bad", [-0.1, np.nan])
def test_the_rule_refuses_a_time_outside_a_visit(bad):
    with pytest.raises(ValueError, match="time since arrival"):
        within_visit_time_cap(np.array([1.0, bad]), 60.0)


@pytest.mark.parametrize("kind", ["SWR", "No SWR"])
def test_rows_after_the_cap_are_left_out_and_counted(kind):
    capped = _rows(kind, CAP)
    rows = capped.rows
    assert rows["time_since_visit_start_s"].max() <= CAP
    # no bin lies across the cap: the last of visit 0 ends there
    visit0 = rows[rows["well_visit_id"] == 0]
    assert visit0["bin_end_s"].max() == pytest.approx(160.0, abs=1e-12)
    # visit 2 has no row before its cap
    assert 2 not in set(rows["well_visit_id"])
    late = {"SWR": [170.0, 375.0], "No SWR": [190.0]}[kind]
    assert capped.counts["events_after_visit_time_cap"] == len(late)
    assert capped.counts["bins_after_visit_time_cap"] > 0
    uncapped = _rows(kind, None)
    assert (
        capped.counts["events_selected"] + capped.counts["events_after_visit_time_cap"]
        == uncapped.counts["events_selected"]
    )


def test_an_event_exactly_at_the_cap_is_counted_in_the_bin_that_ends_there():
    rows = _rows("No SWR", CAP).rows
    visit0 = rows[rows["well_visit_id"] == 0]
    at_cap = visit0.loc[visit0["bin_end_s"].idxmax()]
    assert at_cap["bin_end_s"] == pytest.approx(160.0, abs=1e-12)
    assert at_cap["count"] == 1
    # the No SWR events counted: 159.0, 160.0 and 422.0
    assert rows["count"].sum() == 3


def test_time_until_leaving_is_from_the_true_departure():
    rows = _rows("SWR", CAP).rows
    visit0 = rows[rows["well_visit_id"] == 0]
    center = (visit0["bin_start_s"] + visit0["bin_end_s"]) / 2
    np.testing.assert_allclose(
        visit0["time_until_visit_end_s"], 200.0 - center, atol=1e-9
    )
    # every kept row of the capped visit is on the leaving clock's far
    # plateau, beyond the end of its basis
    assert visit0["time_until_visit_end_s"].min() > 40.0 - 1e-9
    assert visit0["time_until_visit_end_s"].min() > sf.CLOCK_BASES[sf.LEAVING][1]


@pytest.mark.parametrize("kind", ["SWR", "No SWR"])
def test_the_rows_kept_are_those_of_the_cohort_with_no_cap(kind):
    """Every column of a kept row (the event history of the visit, the reward
    history, the trial counter, the visit's covariates and its place among the
    session's visits) is that of the same bin with no cap: an event or a
    visit after the cap still happened."""
    capped_cohort = _rows(kind, CAP)
    uncapped_cohort = _rows(kind, None)
    capped, uncapped = capped_cohort.rows, uncapped_cohort.rows
    # the last bin before the cut is cut there; the bins before it are the same
    before_cut = capped[~np.isclose(capped["bin_end_s"], 160.0, atol=1e-9)]
    on = ["stop_id", "bin_start_s"]
    both = before_cut.merge(uncapped, on=on, suffixes=("", "_uncapped"))
    assert len(both) == len(before_cut)
    for column in capped.columns:
        if column in on:
            continue
        a, b = both[column], both[f"{column}_uncapped"]
        if column in (vc.SAME_KIND_LAGS, vc.OTHER_KIND_LAGS):
            assert a.tolist() == b.tolist(), column
        else:
            pd.testing.assert_series_equal(a, b, check_names=False, obj=column)
    # the visit covariates are made before the cap: visit 2, all of whose
    # rows are after its cap, is still one of the session's four visits
    assert (
        capped_cohort.counts["visit_covariates"]
        == (uncapped_cohort.counts["visit_covariates"])
    )
    assert capped_cohort.counts["visit_covariates"]["n_visits"] == 4


def test_the_rate_design_lists_the_events_after_the_cap():
    listed = {
        kind: vc.not_at_risk_starts(
            _stops(),
            _events(),
            _experiences(),
            kind=kind,
            excluded_intervals=_excluded(),
            visit_time_cap_s=CAP,
        )
        for kind in ("SWR", "No SWR")
    }
    late = {
        kind: sorted(
            table.loc[table["reason"] == vc.AFTER_VISIT_TIME_CAP, "event_start_s"]
        )
        for kind, table in listed.items()
    }
    assert late == {"SWR": [170.0, 375.0], "No SWR": [190.0]}
    for table in listed.values():
        assert table["in_default_set"].all()
    with_no_cap = vc.not_at_risk_starts(
        _stops(),
        _events(),
        _experiences(),
        kind="SWR",
        excluded_intervals=_excluded(),
        visit_time_cap_s=None,
    )
    assert not (with_no_cap["reason"] == vc.AFTER_VISIT_TIME_CAP).any()


def _content_rows(kind: str) -> pd.DataFrame:
    """Nine rows per event of ``kind`` (each event's content on arm 0)."""
    events = _events()
    events = events[events["is_swr"] == (kind == "SWR")]
    rows = []
    for event_id, event in events.iterrows():
        for arm in ALL_ARMS:
            rows.append(
                {
                    cc.UNIT: f"e{event_id}",
                    cc.KIND: kind,
                    cc.VISIT: float(event["well_visit_id"]),
                    cc.ARM: arm,
                    cc.RESPONSE: 1.0 if arm == ALL_ARMS[event_id % 9] else 0.0,
                    cc.EVENT_START: event["event_start_s"],
                    cc.EVENT_END: event["event_end_s"],
                    cc.ARRIVAL: event["time_since_visit_start_s"],
                }
            )
    return pd.DataFrame(rows)


def test_the_content_rows_after_the_cap_are_left_out_after_the_previous_events():
    """The content series leaves out the events the rate design lists after
    the cap, after the previous event's columns are made from every event: a
    kept row's previous event is that of the rows with no cap, and an event
    after the cap is still the previous event of the events after it."""
    by_kind = cd.with_previous_events(
        {kind: {KEY: _content_rows(kind)} for kind in ("SWR", "No SWR")}
    )
    for kind in ("SWR", "No SWR"):
        starts = vc.not_at_risk_starts(
            _stops(),
            _events(),
            _experiences(),
            kind=kind,
            excluded_intervals=_excluded(),
            visit_time_cap_s=CAP,
        )
        kept, counts = cc.leave_out_not_at_risk(by_kind[kind], {KEY: starts})
        rows = kept[KEY]
        assert rows[cc.ARRIVAL].max() <= CAP
        n_late = {"SWR": 2, "No SWR": 1}[kind]
        assert counts["/".join(KEY)]["by_reason"].get(vc.AFTER_VISIT_TIME_CAP) == (
            n_late
        )
        merged = rows.merge(
            by_kind[kind][KEY], on=[cc.UNIT, cc.ARM], suffixes=("", "_all")
        )
        for column in (cd.PREV_SELF, cd.PREV_OTHER):
            np.testing.assert_array_equal(merged[column], merged[f"{column}_all"])
    # the No SWR event at 190 s (after the cap) has the SWR event at 170 s
    # (after the cap too) as its previous event of the other kind
    no_swr = by_kind["No SWR"][KEY]
    at_190 = no_swr[no_swr[cc.EVENT_START] == 190.0]
    assert at_190[cd.PREV_OTHER_LAG].iloc[0] == pytest.approx(190.0 - 170.1)


def test_the_arrival_basis_keeps_its_knot_spacing():
    """51 basis functions over 0 to 60 s: the knots as far apart on the log
    axis as the 43 over 0 to 20 s of the series before the cap."""
    assert sf.CLOCK_BASES[sf.ARRIVAL] == (0.0, 60.0, 51)
    spacing = {
        hi: np.log((hi + sf.AXIS_CONSTANT_S) / sf.AXIS_CONSTANT_S) / (n - 3)
        for hi, n in ((20.0, 43), (60.0, 51))
    }
    assert spacing[60.0] == pytest.approx(spacing[20.0], rel=0.006)
    assert sf.arrival_n_basis(60.0) == 51
    assert sf.arrival_n_basis(20.0) == 43
    assert sf.CLOCK_GRID_POINTS == {sf.ARRIVAL: 48, sf.LEAVING: 30}


@pytest.mark.parametrize(
    ("cap", "hi", "n"), [(60.0, 60.0, 51), (20.0, 20.0, 43), (None, 20.0, 43)]
)
def test_the_settings_carry_the_cap_and_the_arrival_range(cap, hi, n):
    """The default, and the two sensitivity checks: a cap of 20 s with a range
    of 20 s, and no cap with a range of 20 s (clamped beyond it)."""
    settings = sf.VisitRateSettings(visit_time_cap_s=cap, arrival_range_s=hi)
    assert sf.clock_basis(sf.ARRIVAL, settings) == (0.0, hi, n)
    assert sf.clock_basis(sf.LEAVING, settings) == sf.CLOCK_BASES[sf.LEAVING]
    smooth = sf.clock_smooth(sf.ARRIVAL, settings)
    assert smooth.n_basis == n
    assert smooth.hi == pytest.approx(np.log(hi + sf.AXIS_CONSTANT_S))
    points, edges = sf.clock_cells(sf.ARRIVAL, settings)
    assert points.size == n - 3 and edges[-1] == hi


def test_the_settings_default_to_the_cap_and_refuse_a_bad_one():
    settings = sf.VisitRateSettings()
    assert settings.visit_time_cap_s == VISIT_TIME_CAP_S
    assert settings.arrival_range_s == 60.0
    with pytest.raises(ValueError, match="visit time cap"):
        sf.VisitRateSettings(visit_time_cap_s=0.0)
    with pytest.raises(ValueError, match="arrival_range_s"):
        sf.VisitRateSettings(arrival_range_s=-1.0)


def test_a_plan_reads_no_cap_from_the_command_line():
    assert sf.SETTING_TYPES["visit_time_cap_s"]("none") is None
    assert sf.SETTING_TYPES["visit_time_cap_s"]("20") == 20.0


def test_the_reference_length_is_over_the_analyzed_events():
    """``L0`` (``content_cohort.reference_log_duration``) is the median log
    duration over the analyzed events: an event after the cap is not in it."""
    table = pd.DataFrame(
        {
            cc.UNIT: ["a", "b", "c", "late"],
            "visit_context": "in_visit",
            "time_since_visit_start_s": [1.0, 5.0, 20.0, 70.0],
            "event_duration_s": [0.02, 0.04, 0.08, 10.0],
        }
    )
    assert cc.reference_log_duration(table) == pytest.approx(np.log(0.04))
