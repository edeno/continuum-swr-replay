"""The two kinds of non-local event and their difference."""

from __future__ import annotations

from continuum_swr_replay.analysis.replay_models import declared_tests as dt


def test_the_kinds_and_their_difference() -> None:
    assert dt.KINDS == ("SWR", "No SWR")
    assert dt.DIFFERENCE == "SWR minus No SWR"


def test_the_older_role_content_family_is_gone() -> None:
    """The declared family of the older role-content models was removed with
    them (the lead's decision, 2026-12-02)."""
    for name in (
        "ESTIMANDS",
        "DECLARED_TESTS",
        "BASELINES",
        "PER_DAY",
        "TESTED",
        "Estimand",
        "estimand",
        "CurveContrast",
        "SDChangeContrast",
        "CoefficientContrast",
    ):
        assert not hasattr(dt, name), name
