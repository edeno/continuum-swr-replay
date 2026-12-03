"""The mPFC series' fits against mgcv's on the committed fixture (simulation).

The fixture (``data/mgcv/mgcv_fits.json``) holds mgcv's fits of the synthetic
day of ``scripts/checks/compare_mpfc_series_to_mgcv.py``, made by that script
with R and mgcv; these tests rebuild the day from its seed and fit it with the
shared fitter, so the suite does not need R.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from continuum_swr_replay.analysis.replay_models.mpfc import mpfc_series as ms
from scripts.checks.compare_mpfc_series_to_mgcv import (
    FIXTURE,
    MODELS,
    SEED,
    fixed_agreement,
    job_id,
    make_day,
    pooled_lines,
    reml_agreement,
    stacked_agreement,
)

pytestmark = pytest.mark.slow

#: Largest difference from mgcv allowed per quantity (the agreement
#: functions': relative for the curves, their standard errors, the
#: coefficients' standard errors and the deviance; absolute otherwise).
FIXED_TOLERANCE = {
    "curve": 1e-6,
    "se": 1e-6,
    "baseline": 1e-6,
    "simple": 1e-6,
    "se_coef": 1e-6,
    "eta": 1e-6,
    "deviance": 1e-8,
    "edf": 1e-6,
    "reml": 1e-6,
}
REML_TOLERANCE = {
    "log_penalty": 1e-4,
    "edf": 1e-4,
    "reml": 1e-6,
    "curve": 1e-4,
    "se": 1e-4,
}
#: Largest difference from mgcv's fit of the cells stacked, the copies'
#: smoothing parameters tied by ``id``.
STACKED_TOLERANCE = REML_TOLERANCE | {"S_scale_spread": 1e-12}
#: Largest difference of the summed REML scores on a line (absolute).
LINE_TOLERANCE = 1e-5


@pytest.fixture(scope="module")
def mgcv() -> dict:
    """The fixture, its jobs by id."""
    out = json.loads(FIXTURE.read_text())
    out["jobs"] = {job["id"]: job for job in out["jobs"]}
    return out


@pytest.fixture(scope="module")
def prepared(mgcv) -> ms.PreparedDay:
    """The synthetic day, checked to be the day mgcv fitted."""
    assert mgcv["seed"] == SEED
    out = ms.prepare_day(make_day(SEED))
    assert len(out.rows) == mgcv["n_rows"]
    assert out.counts.sum(axis=0).tolist() == mgcv["y_sums"]
    return out


def _held_fit(name: str, prepared: ms.PreparedDay, mgcv: dict) -> ms.DayFit:
    """Our fit of ``name`` at the log penalties mgcv's fixed jobs were given."""
    rho = mgcv["jobs"][job_id(name, 0, "fixed")]["log_penalty"]
    return ms.fit_day(MODELS[name][0], prepared, log_penalties=rho)


def test_mgcv_built_the_kernels_from_the_same_row_event_pairs(prepared, mgcv):
    design = ms.build_day_design("Q-kinds on B0", prepared)
    ours = [design.kernel_counts[f"k({s})"]["n_pairs"] for s in ("E_swr", "E_noswr")]
    assert ours == mgcv["kernel_pairs"]


@pytest.mark.parametrize("name", list(MODELS))
def test_at_fixed_penalties_the_fit_is_mgcvs(name, prepared, mgcv):
    """Curves, standard errors, coefficients, linear predictor, deviance, edf
    and REML score at the same penalties."""
    fit = _held_fit(name, prepared, mgcv)
    assert fit.kept.all()
    differences = fixed_agreement(name, fit, prepared, mgcv["jobs"])
    expected = set(FIXED_TOLERANCE) - (
        set() if "clocks" in MODELS[name][1] else {"simple", "se_coef"}
    )
    assert set(differences) == expected
    for key, value in differences.items():
        assert value < FIXED_TOLERANCE[key], f"{key}: {value:.2e}"


@pytest.mark.parametrize(
    "name", [name for name, (_, _, checks) in MODELS.items() if "reml" in checks]
)
def test_each_cells_reml_choice_alone_is_mgcvs(name, prepared, mgcv):
    """``fit_day``'s per-cell choice (the default) on the whole day: each
    cell's log penalties, edf, score and curves are mgcv's REML fit of that
    cell alone."""
    fit = ms.fit_day(MODELS[name][0], prepared, finish=True)
    assert fit.search.choice == ms.PER_CELL
    differences = reml_agreement(name, fit, prepared, mgcv["jobs"])
    assert set(differences) == set(REML_TOLERANCE)
    for key, value in differences.items():
        assert value < REML_TOLERANCE[key], f"{key}: {value:.2e}"


@pytest.mark.parametrize(
    "name", [name for name, (_, _, checks) in MODELS.items() if "score" in checks]
)
def test_the_pooled_choice_minimizes_mgcvs_summed_reml_score(name, prepared, mgcv):
    """mgcv's own pooled choice (the cells stacked, their copies' smoothing
    parameters tied by ``id``) is ours, with the same curves, bands and edf;
    and on a line through our pooled log penalties for each block, mgcv's
    REML scores summed over the cells are smallest at our choice (or, for a
    block at the search's boundary, fall toward it), and equal ours."""
    fit = ms.fit_day(MODELS[name][0], prepared, choice=ms.POOLED, finish=True)
    stacked = stacked_agreement(name, fit, prepared, mgcv["jobs"])
    assert set(stacked) == set(STACKED_TOLERANCE)
    for key, value in stacked.items():
        assert value < STACKED_TOLERANCE[key], f"{key}: {value:.2e}"
    given = mgcv["jobs"][job_id(name, 0, "fixed")]["log_penalty"]
    for block, rho in zip(fit.design.block_names, fit.rho[0], strict=True):
        if block in given:
            assert rho == pytest.approx(given[block], abs=1e-6)
    for line in pooled_lines(name, fit, prepared, mgcv["jobs"]):
        assert line["difference"] < LINE_TOLERANCE, line["block"]
        if line["at_boundary"]:
            toward = line["mgcv"] if line["rho"] > 0 else line["mgcv"][::-1]
            assert np.all(np.diff(toward) <= 0), line["block"]
        else:
            assert line["argmin"] == 0.0, line["block"]
            assert line["curvature_mgcv"] > 0
            assert line["curvature_ours"] == pytest.approx(
                line["curvature_mgcv"], rel=1e-4
            )
