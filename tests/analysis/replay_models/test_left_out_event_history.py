"""Which left-out events stay in the later events' history, in both series.

An event that carries an active analysis exclusion is treated as the artifact
path treats a dropped event (decision 11): it is in no history window, the
previous event of nothing, in the rate series (``visit_cohort._as_excluded_time``)
and in the content series (``content.design.fitted_cohort``, the reason
``visit_cohort.IN_ANALYSIS_EXCLUSION``). An event left out because it starts
with no at-risk time before it is a real event of analyzed quality: it stays
the previous event of the later events of its visit, in both series.

Each test takes a visit's events A (left out) and B (the next event of the
visit, analyzed) and reads B's history: in the rate series the lags of the
bin that holds B's start, in the content series B's lag from the previous
event of A's kind.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_definition import analysis_exclusions as ax
from continuum_swr_replay.analysis.replay_models import visit_cohort as vc
from continuum_swr_replay.analysis.replay_models.content import design as cdesign
from continuum_swr_replay.analysis.replay_models.content.models import (
    PREV_OTHER_LAG,
    PREV_SELF_LAG,
)
from continuum_swr_replay.analysis.replay_models.content_cohort import UNIT
from continuum_swr_replay.parameters import DECODE_SAMPLE_S
from tests.support._content_series_tables import event_arm_rows, visit_table
from tests.support._event_history_simulation import simulate_session
from tests.support._swr_inventory_fixtures import (
    use_analysis_only_run,
    write_analysis_only_run,
)

KEY = ("chimi", "20200101", "02_r1")
EPOCH = "chimi20200101_02_r1_HPC"
KINDS = ("SWR", "No SWR")


def _kind(event) -> str:
    return "SWR" if bool(event.is_swr) else "No SWR"


def _rate_has_a(s, events, b, a, **kw) -> bool:
    """Whether A is in the history of the bin of B's start in B's kind's
    rate cohort rows: a lag of A's kind from A's end to the bin's first
    at-risk instant (``visit_design.past_events_in_visit``)."""
    rows = vc.cohort_rows(
        s.stop_table,
        events,
        s.port_experiences,
        kind=_kind(b),
        excluded_intervals=s.excluded_intervals,
        **kw,
    ).rows
    holding = rows[
        (rows["bin_start_s"] < b.event_start_s) & (rows["bin_end_s"] >= b.event_start_s)
    ]
    assert len(holding) == 1
    column = vc.SAME_KIND_LAGS if _kind(a) == _kind(b) else vc.OTHER_KIND_LAGS
    lag = float(holding["risk_start_s"].iloc[0]) - float(a.event_end_s)
    return any(np.isclose(x, lag, atol=1e-6) for x in holding[column].iloc[0])


def _content_lag(s, events, b, a, left_out=None, **kw) -> float:
    """B's lag (s) from the previous event of A's kind in the content
    series' fitted rows (NaN with none); ``left_out``, a dict, receives the
    fitted cohort's counts of the events left out, by kind."""
    pe = s.port_experiences
    default = events[events["visit_context"].isin(["in_visit", "spans_visit_end"])]
    listed = [
        (
            int(e.well_visit_id),
            float(e.event_start_s),
            float(e.event_end_s - e.event_start_s) + DECODE_SAMPLE_S,
            bool(e.is_swr),
        )
        for e in default.itertuples()
    ]
    table = event_arm_rows(
        KEY, pe["port"].astype(int).tolist(), pe["is_reward"].to_numpy(bool), pe, listed
    )
    if ax.LABEL_COLUMN in events:
        # the event table's labels on its event-arm rows
        labels = dict(
            zip(events["event_start_s"].round(9), events[ax.LABEL_COLUMN], strict=True)
        )
        table[ax.LABEL_COLUMN] = table["event_start_s"].round(9).map(labels)
        assert table[ax.LABEL_COLUMN].notna().all()
    fitted = cdesign.fitted_cohort(
        table,
        {KEY: pe},
        visit_table(KEY, pe),
        lambda key, kind: vc.not_at_risk_starts(
            s.stop_table,
            events,
            pe,
            kind=kind,
            excluded_intervals=s.excluded_intervals,
            **kw,
        ),
    )
    if left_out is not None:
        left_out.update(fitted.left_out)
    rows = fitted.rows[_kind(b)][KEY]
    mine = rows[np.isclose(rows["event_start_s"], b.event_start_s)]
    assert mine[UNIT].nunique() == 1
    column = PREV_SELF_LAG if _kind(a) == _kind(b) else PREV_OTHER_LAG
    return float(mine[column].iloc[0])


def _a_and_b(events: pd.DataFrame):
    """A visit's first in-visit event (A) and the next event of the visit
    (B), with time between them."""
    inside = events[events["visit_context"] == "in_visit"].sort_values("event_start_s")
    for _, visit in inside.groupby("well_visit_id"):
        if len(visit) >= 2:
            a, b = visit.iloc[0], visit.iloc[1]
            if b.event_start_s > a.event_end_s + 0.05:
                return a, b
    raise AssertionError("no visit with two events")


def test_a_labeled_event_is_in_no_history_in_either_series(tmp_path, monkeypatch):
    s = simulate_session(KEY, n_visits=30, seed=3)
    events = s.events.sort_values("event_start_s").reset_index(drop=True)
    a, b = _a_and_b(events)
    lag = float(b.event_start_s - a.event_end_s)

    # with no label, A is B's previous event in both series
    assert _rate_has_a(s, events, b, a)
    assert _content_lag(s, events, b, a) == pytest.approx(lag)

    # A labeled (an interval inside its window, touching no other event)
    use_analysis_only_run(
        monkeypatch,
        write_analysis_only_run(
            tmp_path,
            {
                EPOCH: [
                    (
                        float((a.event_start_s + a.event_end_s) / 2),
                        float(a.event_end_s),
                        "lost_tracking_moved",
                    )
                ]
            },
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

    assert not _rate_has_a(s, labeled, b, a)
    left_out: dict = {}
    content = _content_lag(s, labeled, b, a, left_out=left_out)
    # A is counted among the events left out, by its reason
    assert (
        left_out[_kind(a)]["/".join(KEY)]["by_reason"].get(vc.IN_ANALYSIS_EXCLUSION)
        == 1
    )
    assert not content == pytest.approx(lag)
    # B's history has no event of A's kind between A's visit start and B
    assert np.isnan(content) or content > lag
    # with no reason active, A is B's previous event again, in both series
    assert _content_lag(s, labeled, b, a, active_exclusions=()) == pytest.approx(lag)
    assert _rate_has_a(s, labeled, b, a, active_exclusions=())


def test_an_event_with_no_at_risk_time_stays_the_previous_event(tmp_path):
    """An event on a stop's first sample (no at-risk time before it) is left
    out of both series' events, and is still the previous event of the next
    event of its visit, in both series."""
    s = simulate_session(KEY, n_visits=30, seed=0)
    pe = s.port_experiences
    start = float(s.stop_table["stop_start"].iloc[1])
    added = s.events.iloc[[0]].assign(
        event_start_s=start,
        event_end_s=start + 0.03,
        is_swr=False,
        visit_context="in_visit",
        well_visit_id=1,
        time_since_visit_start_s=start - pe["arrival_time"].iloc[1],
        time_until_visit_end_s=pe["departure_time"].iloc[1] - start,
    )
    events = (
        pd.concat([s.events, added], ignore_index=True)
        .sort_values("event_start_s")
        .reset_index(drop=True)
    )
    listed = vc.not_at_risk_starts(
        s.stop_table,
        events,
        pe,
        kind="No SWR",
        excluded_intervals=s.excluded_intervals,
    )
    assert listed["reason"].tolist() == ["stop_start"]
    a = events[np.isclose(events["event_start_s"], start)].iloc[0]
    later = events[
        (events["well_visit_id"] == 1)
        & (events["visit_context"] == "in_visit")
        & (events["event_start_s"] > a.event_end_s + 0.05)
    ]
    b = later.iloc[0]
    lag = float(b.event_start_s - a.event_end_s)
    # B's previous event of A's kind is A (nothing of that kind between)
    between = events[
        (events["event_start_s"] > a.event_start_s)
        & (events["event_start_s"] < b.event_start_s)
        & (events["is_swr"] == a.is_swr)
    ]
    assert between.empty
    assert _rate_has_a(s, events, b, a)
    assert _content_lag(s, events, b, a) == pytest.approx(lag)
