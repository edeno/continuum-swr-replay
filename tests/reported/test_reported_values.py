"""What a reported value and a summary refuse."""

from __future__ import annotations

from typing import Any

import pytest

from continuum_swr_replay.reported.values import Summary, Value, over

GOOD: dict[str, Any] = {
    "key": "non_swr_share",
    "value": 0.5,
    "kind": "fraction",
    "style": "pct",
    "unit": "",
    "description": "the share of events outside SWRs",
    "questions": ("2d.2",),
    "figures": (),
    "source": "the event table",
    "function": "event_cohort_values",
    "pending": None,
}


def test_a_well_formed_value_is_accepted():
    assert Value(**GOOD).value == 0.5


def test_over_adds_the_subset_to_each_description():
    (value,) = over([Value(**GOOD)], "the events inside a visit")
    assert value.description == (
        "the share of events outside SWRs; over the events inside a visit"
    )
    assert value.value == 0.5 and value.source == GOOD["source"]


@pytest.mark.parametrize(
    "change, error",
    [
        # a key becomes a LaTeX macro name: lower-case words only, no digits
        ({"key": "share_2"}, "lower-case words"),
        ({"key": "Share"}, "lower-case words"),
        ({"kind": "ratio"}, "kind 'ratio'"),
        ({"style": "sig3"}, "style 'sig3'"),
        ({"value": float("nan")}, "not finite"),
        ({"value": float("inf")}, "not finite"),
        ({"value": 1.2}, r"must be in \[0, 1\]"),
        ({"value": -0.1}, r"must be in \[0, 1\]"),
        ({"kind": "fraction_difference", "value": -1.2}, r"must be in \[-1, 1\]"),
        ({"kind": "count", "style": "count", "value": 2.5}, "must be whole"),
        ({"questions": ()}, "name the questions"),
        ({"function": "event cohort"}, "not a function's name"),
        # an empty note would be pending in one place and not in another
        ({"pending": ""}, "must say why"),
        ({"pending": "  "}, "must say why"),
        # a second line would fall outside the macro file's comment
        ({"description": "a share\nof events"}, "single lines"),
        ({"pending": "rerun it\nfirst"}, "single lines"),
    ],
)
def test_a_malformed_value_is_refused(change, error):
    with pytest.raises(ValueError, match=error):
        Value(**{**GOOD, **change})


def test_a_summary_refuses_a_second_value_with_the_same_key():
    summary = Summary(name="events", produced_by="by")
    summary.add(Value(**GOOD))
    with pytest.raises(ValueError, match="duplicate key non_swr_share"):
        summary.add(Value(**{**GOOD, "value": 0.6}))
    assert summary.values["non_swr_share"].value == 0.5
