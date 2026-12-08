"""One convention at the edge of a left-out interval, for the excluded-time rule
and the analysis exclusions alike.

The present rule (master): an event that runs into excluded time is dropped by
the analyzed-time rule, so it is not in the event table; the rate design's bins
are cut at excluded time (``visit_design.visit_timebins``), and the dropped
event neither counts nor blocks exposure nor enters any history. Its start bin,
when it lies outside excluded time, stays at risk with the event not counted.

An event that carries an active analysis exclusion is treated the same way: the
rate series' bins with the label path are those of the artifact path, and the
event is listed for the content series (``not_at_risk_starts``), which leaves it
out, so both series analyze the same events.
"""

from __future__ import annotations

import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_definition import analysis_exclusions as ax
from continuum_swr_replay.analysis.replay_models import visit_cohort as vc
from tests.support._event_history_simulation import simulate_session
from tests.support._swr_inventory_fixtures import (
    use_analysis_only_run,
    write_analysis_only_run,
)

KEY = ("chimi", "20200101", "02_r1")
EPOCH = "chimi20200101_02_r1_HPC"


@pytest.fixture
def session():
    s = simulate_session(KEY, n_visits=30, seed=3)
    events = s.events.sort_values("event_start_s").reset_index(drop=True)
    inside = events[(events["visit_context"] == "in_visit") & ~events["is_swr"]]
    edge = inside.iloc[len(inside) // 2]
    # the interval starts inside the event, so the event's window touches it
    # while its start (and its start bin) lies outside
    start = float((edge.event_start_s + edge.event_end_s) / 2)
    interval = (start, float(edge.event_end_s))
    return s, events, edge, interval


def _artifact_path(s, events, edge, interval):
    """The interval as excluded time, the event dropped as the analyzed-time
    rule drops it (not in the event table)."""
    extra = pd.DataFrame(
        [dict(zip(("animal", "session_date", "epoch"), KEY, strict=True))]
    ).assign(start_time=interval[0], end_time=interval[1])
    excluded = pd.concat([s.excluded_intervals, extra], ignore_index=True)
    touches = (events["event_end_s"] >= interval[0]) & (
        events["event_start_s"] <= interval[1]
    )
    kept = events[~touches]
    return kept, excluded


def test_a_labeled_event_at_the_edge_is_treated_as_excluded_time_treats_it(
    session, tmp_path, monkeypatch
):
    s, events, edge, interval = session
    kept, excluded = _artifact_path(s, events, edge, interval)
    artifact = {
        kind: vc.cohort_rows(
            s.stop_table,
            kept,
            s.port_experiences,
            kind=kind,
            excluded_intervals=excluded,
        )
        for kind in ("SWR", "No SWR")
    }
    reference = vc.cohort_rows(
        s.stop_table,
        events,
        s.port_experiences,
        kind="No SWR",
        excluded_intervals=s.excluded_intervals,
    )

    use_analysis_only_run(
        monkeypatch,
        write_analysis_only_run(
            tmp_path, {EPOCH: [(*interval, "lost_tracking_moved")]}
        ),
    )
    labeled = ax.with_exclusion_labels(
        events,
        "event_start_s",
        "event_end_s",
        {EPOCH: ax.epoch_exclusions(EPOCH)},
        [EPOCH] * len(events),
    )
    assert labeled[ax.LABEL_COLUMN].ne("").sum() == 1
    for kind in ("SWR", "No SWR"):
        label = vc.cohort_rows(
            s.stop_table,
            labeled,
            s.port_experiences,
            kind=kind,
            excluded_intervals=s.excluded_intervals,
        )
        pd.testing.assert_frame_equal(label.rows, artifact[kind].rows)
        counts = dict(label.counts)
        assert counts.pop("events_in_analysis_exclusion") == (kind == "No SWR")
        assert counts == artifact[kind].counts

    # the event's start bin stays at risk, the event not counted
    rows = artifact["No SWR"].rows
    holding = rows[
        (rows["bin_start_s"] < edge.event_start_s)
        & (rows["bin_end_s"] >= edge.event_start_s)
    ]
    assert len(holding) == 1 and holding["exposure"].iloc[0] > 0

    # the content series leaves it out: the rate design lists it
    listed = vc.not_at_risk_starts(
        s.stop_table,
        labeled,
        s.port_experiences,
        kind="No SWR",
        excluded_intervals=s.excluded_intervals,
    )
    row = listed[listed["event_start_s"] == edge.event_start_s]
    assert row["reason"].tolist() == [vc.IN_ANALYSIS_EXCLUSION]
    assert row["in_default_set"].tolist() == [True]
    # and with no reason active, nothing is left out
    plain = vc.cohort_rows(
        s.stop_table,
        labeled,
        s.port_experiences,
        kind="No SWR",
        excluded_intervals=s.excluded_intervals,
        active_exclusions=(),
    )
    pd.testing.assert_frame_equal(plain.rows, reference.rows)


def test_the_rate_path_asks_the_one_decision_whether_labels_act(monkeypatch):
    """The rate cohort's labeled events are the ones the shared decision
    gives (``analysis_exclusions.active_labeled``), so the two selection paths
    cannot differ: with no run pinned no label acts, and an unknown reason is
    refused there as in ``cohort_selection.select_analyzed_events``."""
    import pandas as pd

    from continuum_swr_replay import pinned_runs
    from continuum_swr_replay.analysis.event_definition import (
        analysis_exclusions,
        cohort_selection,
    )
    from continuum_swr_replay.analysis.replay_models import visit_cohort

    events = pd.DataFrame(
        {
            "event_id": [1, 2],
            "visit_context": ["in_visit", "in_visit"],
            analysis_exclusions.LABEL_COLUMN: ["", "time_away"],
        }
    )
    for pin, expected in ((None, [False, False]), ("run_y", [False, True])):
        monkeypatch.setattr(pinned_runs, "ANALYSIS_ONLY_INTERVALS_RUN", pin)
        assert visit_cohort._active_labeled(events, None).tolist() == expected
        assert (
            analysis_exclusions.active_labeled(events, None, "the events").tolist()
            == expected
        )
    monkeypatch.setattr(pinned_runs, "ANALYSIS_ONLY_INTERVALS_RUN", None)
    with pytest.raises(ValueError, match="unknown analysis exclusions"):
        visit_cohort._active_labeled(events, ["no_such_reason"])
    with pytest.raises(ValueError, match="unknown analysis exclusions"):
        cohort_selection.select_analyzed_events(
            events, active_exclusions=["no_such_reason"]
        )
