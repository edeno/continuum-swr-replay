"""The model terms: their checks, the prior SD of a penalty, a term at another
penalty."""

from __future__ import annotations

import numpy as np
import pytest

from continuum_swr_replay.analysis.regression.constants import (
    LOG_PENALTY_BOUNDS,
    check_log_penalty,
)
from continuum_swr_replay.analysis.regression.terms import (
    Category,
    Slope,
    Smooth,
    SmoothSum,
    log_penalty_from_prior_sd,
    with_penalty,
)

from .conftest import ROLES


def test_smooth_penalty_is_required() -> None:
    """A smooth takes its penalty as given: no default, ``"none"`` or a log
    penalty in the bounds."""
    with pytest.raises(TypeError):
        Smooth("x", 0.0, 1.0, 8)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="penalty"):
        Smooth("x", 0.0, 1.0, 8, "reml")
    with pytest.raises(ValueError, match="outside the bounds"):
        Smooth("x", 0.0, 1.0, 8, 50.0)


def test_simple_term_penalty_is_required() -> None:
    """A slope and a category take their penalty as a smooth does: no
    default, ``"none"`` or a log penalty in the bounds."""
    with pytest.raises(TypeError):
        Slope("x")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        Category("g", ("a", "b"), reference="a")  # type: ignore[call-arg]
    for bad in ("reml", True):
        with pytest.raises(ValueError, match="penalty"):
            Slope("x", bad)
        with pytest.raises(ValueError, match="penalty"):
            Category("g", ("a", "b"), reference="a", penalty=bad)
    with pytest.raises(ValueError, match="outside the bounds"):
        Slope("x", -11.0)


def test_one_check_of_a_log_penalty() -> None:
    """Every log penalty given to the fitter passes one check: a real number,
    not a bool, finite and inside the bounds (the bounds themselves pass)."""
    lo, hi = LOG_PENALTY_BOUNDS
    for good in (lo, hi, 0, np.float64(1.5), np.int64(2)):
        assert check_log_penalty(good, "p") == float(good)
    for bad in (lo - 1e-9, hi + 1.0, np.nan, np.inf, True, "1", None):
        with pytest.raises(ValueError, match=r"^p .* outside the bounds"):
            check_log_penalty(bad, "p")


def test_prior_sd_and_log_penalty() -> None:
    """A Normal prior of SD ``s`` on a coefficient is the log penalty
    ``log(1 / s**2)``, and back; an SD that is not positive and finite is
    refused."""
    for sd in (0.5, 1.0, 2.0, 4.0):
        rho = log_penalty_from_prior_sd(sd)
        assert rho == pytest.approx(np.log(1.0 / sd**2), abs=1e-15)
        assert np.exp(-0.5 * rho) == pytest.approx(sd, rel=1e-15)
    assert log_penalty_from_prior_sd(1.0) == 0.0
    for bad in (0.0, -1.0, np.inf, np.nan):
        with pytest.raises(ValueError, match="prior SD"):
            log_penalty_from_prior_sd(bad)


@pytest.mark.parametrize(
    ("uncoded", "message"),
    [
        (("next",), "not among the levels"),
        (("other",), "the reference"),
        (("trunk", "trunk"), "repeat"),
        (("current", "previous", "trunk"), "no coded level"),
    ],
)
def test_uncoded_levels_are_checked(uncoded, message) -> None:
    with pytest.raises(ValueError, match=message):
        Category("role", ROLES, reference="other", penalty="none", uncoded=uncoded)


def test_a_term_at_another_penalty() -> None:
    """``with_penalty`` keeps everything but the penalty, with or without a
    ``by``."""
    group = Category("g", ("a", "b"), "a", "none")
    for term in (
        Smooth("x", 0.0, 1.0, 6, 1.0),
        Smooth("x", 0.0, 1.0, 6, 1.0, by=group, levels=("b",)),
        Slope("z", 0.0),
        SmoothSum("v", 0.0, 1.0, 5, 1.0),
    ):
        moved = with_penalty(term, 3.5)
        assert moved.penalty == 3.5
        assert with_penalty(moved, term.penalty) == term
    with pytest.raises(ValueError, match="outside the bounds"):
        with_penalty(Slope("z", 0.0), 99.0)


def test_a_slope_by_a_category_counted_by_zero_split_is_refused() -> None:
    """A slope by a category is centered at the pooled mean, so its column is
    0 on no row and the zero-split support rule could never pass."""
    by = Category("grp", ("a", "b"), reference="a", penalty="none")
    with pytest.raises(ValueError, match="support"):
        Slope("x", "none", by=by, support="has_x")
