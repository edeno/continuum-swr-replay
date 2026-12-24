"""The events summary reads the events that start inside a well visit, and counts
every well-visit label, kept and left out."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.constants import VISIT_CONTEXTS, VISIT_TIME_CAP_S
from continuum_swr_replay.analysis.event_definition.analysis_rules import (
    analysis_rules,
    rules_staleness,
)
from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    count_visit_context,
    select_analyzed_events,
)
from continuum_swr_replay.reported import events as builder
from continuum_swr_replay.reported.events import (
    cohort,
    common,
    properties,
    spike_evidence,
)
from continuum_swr_replay.reported.values import Summary
from tests.support._events_values import _by_key, _events


def _labeled() -> pd.DataFrame:
    """The thirteen events of the builders' tests, all starting inside a visit,
    and one more event of every label, each an SWR-partial event of animal c,
    which would change every class count and share if it were read."""
    inside = _events().assign(
        event_id=np.arange(13, dtype="uint64"),
        visit_context=["in_visit"] * 12 + ["spans_visit_end"],
        time_since_visit_start_s=1.0,
    )
    extra = inside.iloc[[12] * len(VISIT_CONTEXTS)].assign(
        event_id=np.arange(100, 100 + len(VISIT_CONTEXTS), dtype="uint64"),
        visit_context=list(VISIT_CONTEXTS),
        time_since_visit_start_s=[
            1.0 if label in ("in_visit", "spans_visit_end") else np.nan
            for label in VISIT_CONTEXTS
        ],
    )
    return pd.concat([inside, extra], ignore_index=True)


def test_every_subset_in_visit_time_names_the_cap_and_the_exclusions():
    """The selection drops events later than the cap and events the active
    exclusions reach, so every description of it says both."""
    assert f"no later than {VISIT_TIME_CAP_S:g} s" in common.ANALYZED_VISIT
    for reason in ("lost tracking", "camera gap", "time away", "noise"):
        assert reason in common.ANALYZED_VISIT
    for subset in (
        common.EVENTS_SUBSET,
        common.HELDOUT_EVENTS_SUBSET,
        common.TIME_SUBSET,
        common.BOUT_SUBSET,
    ):
        assert common.ANALYZED_VISIT in subset


def test_the_label_counts_are_count_visit_context():
    table = _labeled()
    values = _by_key(cohort.visit_context_values(table, "s"))
    counts = count_visit_context(table)
    for label in VISIT_CONTEXTS:
        assert values[f"events_label_{label}"].value == counts.loc[label, "n"]
    assert values["events_label_in_visit"].value == 13
    assert values["events_label_spans_visit_end"].value == 2
    assert values["events_label_track_center"].value == 1
    assert values["events_in_subset"].value == 15
    assert values["events_left_out"].value == len(VISIT_CONTEXTS) - 2
    # the extra events are SWR-partial: every left-out one is an SWR event
    assert values["swr_events_in_subset"].value == 6 + 2
    assert values["swr_events_left_out"].value == len(VISIT_CONTEXTS) - 2
    assert values["non_swr_events_in_subset"].value == 7
    assert values["non_swr_events_left_out"].value == 0
    assert "kept" in values["events_label_in_visit"].description
    assert "left out" in values["events_label_track_leaf_arm"].description


def test_the_subset_counts_are_the_analyzed_events_not_the_label_alone():
    """An event that starts inside a visit but later than the cap after the
    visit's first poke-in is not analyzed: it is left out, of its kind."""
    table = _labeled()
    late = table["event_id"].isin([0, 100])  # one no-SWR event, one SWR event
    assert table.loc[late, "is_swr"].tolist() == [False, True]
    assert table.loc[late, "visit_context"].tolist() == ["in_visit", "in_visit"]
    table.loc[late, "time_since_visit_start_s"] = VISIT_TIME_CAP_S + 1.0
    values = _by_key(cohort.visit_context_values(table, "s"))
    assert values["events_in_subset"].value == len(select_analyzed_events(table))
    assert values["events_in_subset"].value == 15 - 2
    assert values["events_left_out"].value == len(VISIT_CONTEXTS) - 2 + 2
    assert values["swr_events_in_subset"].value == 6 + 2 - 1
    assert values["non_swr_events_in_subset"].value == 7 - 1
    assert values["non_swr_events_left_out"].value == 1
    # the label counts still count every event of the label
    assert values["events_label_in_visit"].value == 13
    assert "60 s" in values["events_in_subset"].description


class _Read(Exception):
    """Stops the summary after the event table's values."""


def test_summary_reads_the_selected_events(monkeypatch):
    table = _labeled()
    seen: dict[str, pd.DataFrame] = {}

    def stop(events, paths):
        seen["extras"] = events
        raise _Read

    monkeypatch.setattr(builder, "read_swr_table", lambda path: table)
    monkeypatch.setattr(
        builder, "file_record", lambda path, root: {"path": "p", "sha256": "0"}
    )
    monkeypatch.setattr(properties, "with_start_and_rest_theta", stop)
    monkeypatch.setattr(properties, "analyzed_epoch_files", lambda folder: [])
    # (the label check against the visits is tested in cohort_selection)
    monkeypatch.setattr(builder, "read_manifest", lambda run: {"epochs": {}})
    monkeypatch.setattr(builder, "check_visit_context_starts", lambda t, v: None)
    # (the state shares, the HPD coverage and the content distance are not
    # columns of these events)
    monkeypatch.setattr(properties, "state_composition_values", lambda events, s: [])
    monkeypatch.setattr(properties, "hpd_tight_values", lambda events, s: [])
    monkeypatch.setattr(properties, "content_distance_values", lambda events, s: [])
    added = []
    monkeypatch.setattr(Summary, "add", lambda self, *values: added.extend(values))
    with pytest.raises(_Read):
        builder.summarize(builder.default_inputs(), "by")

    selected = select_analyzed_events(table)
    assert seen["extras"]["event_id"].tolist() == selected["event_id"].tolist()
    values = _by_key(added)
    # the class counts of the selected rows: the thirteen and the two extra
    # events labeled in_visit and spans_visit_end (both SWR-partial)
    assert values["nonlocal_events"].value == 15
    assert values["nonlocal_events_non_swr"].value == 7
    assert values["nonlocal_events_swr_partial"].value == 6
    assert values["events_label_before_first_visit"].value == 1
    for key in ("nonlocal_events", "swr_overlapping_events"):
        assert values[key].description.endswith(f"; over {common.EVENTS_SUBSET}")
    assert "; over" not in values["events_label_in_visit"].description


def test_an_output_not_made_under_the_rules_is_pending():
    assert rules_staleness(analysis_rules(), "out") is None
    assert "rerun it" in rules_staleness(None, "out")
    assert "rerun it" in rules_staleness(
        analysis_rules({"visit_time_cap_s": 20}), "out"
    )


def test_the_spike_evidence_left_out_are_counted_per_group():
    metrics = pd.DataFrame(
        {"group": ["baseline", "baseline", "SWR-remote", "nonSWR-close", "SWR-remote"]}
    )
    kept = np.array([True, False, False, True, True])
    values = _by_key(spike_evidence.spike_evidence_visit_values(metrics, kept, "s"))
    assert values["baseline_left_out"].value == 1
    assert values["swr_remote_left_out"].value == 1
    assert values["non_swr_close_left_out"].value == 0
    assert values["non_swr_remote_left_out"].value == 0
    assert "quiet windows" in values["baseline_left_out"].description


def test_the_held_out_bouts_read_and_left_out_are_the_split_s_counts():
    bouts = pd.DataFrame(
        {
            "state": [
                "Non-Local Continuous | SWR",
                "Non-Local Continuous | no SWR",
                "Non-Local Continuous | no SWR",
            ],
            "regime": ["immobile", "immobile", "running"],
            "n_bouts": [10, 20, 99],
            "n_kept": [9, 15, 1],
            "n_left_out": [1, 5, 98],
            "n_kept_matched_outside_visit": [2, 3, 0],
        }
    )
    values = _by_key(spike_evidence.heldout_bout_values(bouts, "s"))
    assert values["heldout_swr_bouts_in_subset"].value == 9
    assert values["heldout_swr_bouts_left_out"].value == 1
    assert values["heldout_non_swr_bouts_in_subset"].value == 15
    assert values["heldout_non_swr_bouts_left_out"].value == 5
    assert values["heldout_non_swr_bouts_matched_outside_visit"].value == 3
