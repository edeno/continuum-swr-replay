"""The content series' cohort step and its table of models: small hand cases."""

from __future__ import annotations

import numpy as np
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


def test_previous_only_when_it_differs_from_current() -> None:
    role = cs.assign_roles(
        np.array([1, 2, 1, 2, 7]),
        np.array([1.0, 1.0, 1.0, 1.0, 1.0]),
        np.array([2.0, 2.0, 1.0, np.nan, 7.0]),
    )
    assert role.tolist() == ["current", "previous", "current", "other_leaf", "trunk"]


def _candidates(n_events: int = 2) -> pd.DataFrame:
    """Nine rows per event, the current arm 1, the shares even."""
    return pd.DataFrame(
        {
            cs.UNIT: np.repeat([f"e{i}" for i in range(n_events)], 9),
            cs.ARM: np.tile(np.arange(9), n_events),
            "occupancy_well_arm": 1.0,
            cs.RESPONSE: 1.0 / 9.0,
        }
    )


def test_well_formed_candidates_pass() -> None:
    cs.check_candidates(_candidates())


@pytest.mark.parametrize(
    "change, match",
    [
        (
            lambda t: t.assign(candidate_arm=t[cs.ARM].replace({8: -1})),
            "outside the nine",
        ),
        (
            lambda t: t[~((t[cs.UNIT] == t[cs.UNIT].iloc[0]) & (t[cs.ARM] == 3))],
            "exactly one row",
        ),
        (lambda t: t.assign(occupancy_well_arm=6.0), "leaf arm of the visited well"),
        (lambda t: t.assign(arm_fraction=0.2), "sum to one"),
    ],
)
def test_the_track_rules_are_checked(change, match) -> None:
    """A junction place bin is not an arm; each well touches one leaf arm."""
    with pytest.raises(ValueError, match=match):
        cs.check_candidates(change(_candidates()))


def test_session_rows_split_by_session_in_sorted_order() -> None:
    rows = pd.DataFrame(
        {
            "animal": ["b", "a", "a"],
            "session_date": ["2", "1", "1"],
            "epoch": ["02_r1", "04_r2", "02_r1"],
            cs.UNIT: ["x", "y", "z"],
        }
    )
    sessions = cs.session_rows(rows)
    assert list(sessions) == [
        ("a", "1", "02_r1"),
        ("a", "1", "04_r2"),
        ("b", "2", "02_r1"),
    ]
    assert sessions[("a", "1", "04_r2")][cs.UNIT].tolist() == ["y"]
