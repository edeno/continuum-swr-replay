"""The declared family of tests: nine estimands, each for SWR, No SWR and their difference."""

from __future__ import annotations

import numpy as np
import pytest

from continuum_swr_replay.analysis.regression.contrasts import (
    range_grid,
    range_mean_contrast,
)
from continuum_swr_replay.analysis.replay_models import declared_tests as dt

SETTLED_IDS = {
    "Q3a",
    "Q3b",
    "Q4a",
    "Q4b",
    "Q5a",
    "Q5b-var",
    "Q5b-n",
    "Q6",
    "Q7b",
}


def test_list_is_unique_and_complete() -> None:
    ids = [e.estimand_id for e in dt.ESTIMANDS]
    assert len(ids) == len(set(ids))
    assert set(ids) == SETTLED_IDS
    for e in dt.ESTIMANDS:
        assert e.question and e.description and e.model
        assert e.scale == "log share ratio"
        assert isinstance(
            e.contrast, dt.CurveContrast | dt.SDChangeContrast | dt.CoefficientContrast
        )
    # The rate model has no member (no declared time window).
    assert not any(e.model.startswith("visit_rate") for e in dt.ESTIMANDS)
    # Each estimand is tested for SWR, for No SWR and for their difference.
    assert dt.TESTED == ("SWR", "No SWR", "SWR minus No SWR")
    assert len(dt.DECLARED_TESTS) == len(dt.ESTIMANDS) * len(dt.TESTED)
    assert len(set(dt.DECLARED_TESTS)) == len(dt.DECLARED_TESTS)
    for e in dt.ESTIMANDS:
        assert {kind for i, kind in dt.DECLARED_TESTS if i == e.estimand_id} == set(
            dt.TESTED
        )


def test_estimand_looks_up_by_id() -> None:
    assert dt.estimand("Q3a").contrast == dt.CoefficientContrast(
        plus=("role[current]",)
    )
    for removed in ("Q8", "Q2"):
        with pytest.raises(KeyError, match=removed):
            dt.estimand(removed)


def test_every_curve_contrast_lies_on_the_grid() -> None:
    for e in dt.ESTIMANDS:
        if isinstance(e.contrast, dt.CurveContrast):
            for lo, hi in (e.contrast.first, e.contrast.second):
                assert range_grid(lo, hi).size >= 1


def test_the_curve_contrasts_are_the_declared_ranges() -> None:
    q7b = dt.estimand("Q7b").contrast
    assert (q7b.first, q7b.second) == ((0.0, 0.25), (1.0, 2.0))
    q5a = dt.estimand("Q5a").contrast
    assert q5a.first == (np.log(20.0), np.log(20.0))
    assert q5a.second == (np.log(3.0), np.log(3.0))


def test_the_sd_change_is_the_curve_half_an_sd_each_side_of_the_mean() -> None:
    q4a = dt.estimand("Q4a").contrast
    assert isinstance(q4a, dt.SDChangeContrast)
    curve = q4a.at(mean=0.4, sd=0.2)
    assert curve.term == q4a.term
    assert curve.first == pytest.approx((0.5, 0.5))
    assert curve.second == pytest.approx((0.3, 0.3))

    # Through range_mean_contrast: f(m + sd/2) - f(m - sd/2) of a line is its slope x sd.
    def line(x: np.ndarray) -> np.ndarray:
        return np.column_stack([np.ones_like(x), x])

    c = range_mean_contrast(line, curve.first, curve.second, term_range=(0.0, 1.0))
    assert c @ np.array([1.0, 3.0]) == pytest.approx(3.0 * 0.2)


def test_an_sd_change_past_the_terms_range_is_refused() -> None:
    """A pooled mean near the end of the reward fraction's range puts
    m + sd / 2 beyond it: the contrast is refused, not read at the clamp."""
    curve = dt.estimand("Q4a").contrast.at(mean=0.9, sd=0.4)

    def line(x: np.ndarray) -> np.ndarray:
        return np.column_stack([np.ones_like(x), x])

    with pytest.raises(ValueError, match="outside the term's range"):
        range_mean_contrast(line, curve.first, curve.second, term_range=(0.0, 1.0))


def test_no_contrast_reads_a_baseline() -> None:
    """Every declared model names its per-session baseline terms, and no
    declared contrast reads one: not a coefficient of a baseline (the
    intercept, a level of the arm category) and not a baseline as a term."""
    models = {e.model for e in dt.ESTIMANDS}
    assert models <= set(dt.BASELINES)
    for e in dt.ESTIMANDS:
        baselines = dt.BASELINES[e.model]
        contrast = e.contrast
        if isinstance(contrast, dt.CoefficientContrast):
            names = [*contrast.plus, *contrast.minus]
        else:
            names = [contrast.term]
        for name in names:
            assert not any(name == b or name.startswith(f"{b}[") for b in baselines), (
                e.estimand_id,
                name,
            )


def test_per_day_is_declared_beside_the_baselines() -> None:
    """Every model with baselines declares its per-day terms (empty for now),
    and none of them is a baseline."""
    assert set(dt.PER_DAY) == set(dt.BASELINES)
    for model, names in dt.PER_DAY.items():
        assert names == ()
        assert not set(names) & set(dt.BASELINES[model])
