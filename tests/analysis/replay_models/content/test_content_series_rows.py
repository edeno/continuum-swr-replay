"""The content series' cohort step and its table of models: small hand cases."""

from __future__ import annotations

import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models.content import content_series as cs

KEY = ("a1", "20200101", "02_r1")


def _rows(starts: list[float]) -> pd.DataFrame:
    """Two rows per event (enough for the step), one event per start."""
    return pd.DataFrame(
        {
            cs.UNIT: [f"e{i}" for i, _ in enumerate(starts) for _ in range(2)],
            cs.EVENT_START: [t for t in starts for _ in range(2)],
        }
    )


def _listed(starts: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "event_start_s": starts,
            "reason": "no at-risk time",
            "in_default_set": True,
        }
    )


def test_the_listed_starts_leave_out_their_events_and_count_them():
    kept, counts = cs.leave_out_not_at_risk(
        {KEY: _rows([1.0, 2.0, 3.0])}, {KEY: _listed([2.0])}
    )
    assert kept[KEY][cs.UNIT].unique().tolist() == ["e0", "e2"]
    assert counts["a1/20200101/02_r1"]["events"] == 1


def test_two_listed_starts_matching_one_event_are_refused():
    # the two starts are within the design's tolerance of one event
    gap = cs.TIME_TOLERANCE_S / 2
    with pytest.raises(ValueError, match="same event"):
        cs.leave_out_not_at_risk(
            {KEY: _rows([1.0, 2.0])}, {KEY: _listed([2.0, 2.0 + gap])}
        )


def test_a_repeated_listed_start_is_refused():
    with pytest.raises(ValueError, match="listed more than once"):
        cs.leave_out_not_at_risk({KEY: _rows([1.0, 2.0])}, {KEY: _listed([2.0, 2.0])})


@pytest.mark.parametrize(
    "terms",
    [
        (cs.ARM_SESSION_KEY, cs.LEN_KEY, cs.ROLE_KEY),
        (cs.ARM_SESSION_KEY, ":prev_self", cs.ROLE_KEY),
        (cs.ARM_SESSION_KEY, cs.ROLE_KEY, cs.LEN_KEY, ":prev_self"),
        (cs.ARM_SESSION_KEY, cs.ROLE_KEY, ":prev_other", ":prev_self"),
    ],
)
def test_a_model_with_the_previous_event_or_length_terms_out_of_order_is_refused(
    terms,
):
    with pytest.raises(ValueError, match="order"):
        cs.ContentModel("x", "question", "?", terms, None)


def test_a_model_in_order_is_built():
    terms = (cs.ARM_SESSION_KEY, cs.ROLE_KEY, ":prev_self", ":prev_other", cs.LEN_KEY)
    assert cs.ContentModel("x", "question", "?", terms, None).terms == terms
