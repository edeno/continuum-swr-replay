"""The mPFC series' fits against mgcv's on the committed fixture (simulation).

The fixture (``data/mgcv/mgcv_fits.json``) holds mgcv's fits of the synthetic
day, which ``mpfc/validation/mgcv_comparison.py`` builds from its seed (with
the comparison's functions); ``scripts/checks/compare_mpfc_series_to_mgcv.py``
makes the fixture with R and mgcv. These tests rebuild the day from its seed
and fit it with the shared fitter, so the suite does not need R.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from continuum_swr_replay.analysis.replay_models.mpfc import design as mpfc_design
from continuum_swr_replay.analysis.replay_models.mpfc import fit as mpfc_fit
from continuum_swr_replay.analysis.replay_models.mpfc import models as mpfc_models
from continuum_swr_replay.analysis.replay_models.mpfc import rows as mr
from continuum_swr_replay.analysis.replay_models.mpfc.checks import (
    expected_counts,
)
from continuum_swr_replay.analysis.replay_models.mpfc.validation import (
    synthetic_days as md,
)
from continuum_swr_replay.analysis.replay_models.mpfc.validation.mgcv_comparison import (
    MODELS,
    SEED,
    SETTINGS,
    deviance,
    fixed_agreement,
    job_id,
    linear_predictor,
    make_day,
    null_checks,
    pooled_lines,
    reml_agreement,
    stacked_agreement,
    worse,
)
from scripts.checks.compare_mpfc_series_to_mgcv import FIXTURE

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
def prepared(mgcv) -> mpfc_design.PreparedDay:
    """The synthetic day, checked to be the day mgcv fitted."""
    assert mgcv["seed"] == SEED
    # the fixture's basis (mgcv_comparison.SETTINGS: the arrival clock over
    # 0 to 20 s, as the fixture was made before the cap)
    out = mpfc_design.prepare_day(make_day(SEED), SETTINGS)
    assert len(out.rows) == mgcv["n_rows"]
    assert out.counts.sum(axis=0).tolist() == mgcv["y_sums"]
    return out


def _held_fit(
    name: str, prepared: mpfc_design.PreparedDay, mgcv: dict
) -> mpfc_fit.DayFit:
    """Our fit of ``name`` at the log penalties mgcv's fixed jobs were given."""
    rho = mgcv["jobs"][job_id(name, 0, "fixed")]["log_penalty"]
    return mpfc_fit.fit_day(MODELS[name][0], prepared, log_penalties=rho)


def test_mgcv_has_the_same_weak_prior_on_each_curves_null_space(prepared, mgcv):
    """mgcv's ``select = TRUE`` penalty on a smooth's null space, its sp the
    weak sp, is our null-space block: the fixture was made at the series'
    prior SD, mgcv added the penalty to the same curves we split (the kernels
    have none), and at each split curve's test vector ``b`` (in the curve's
    constrained space: its part on mgcv's constraint is rounding) the two
    quadratic forms at unit strength agree to rounding."""
    assert mgcv["weak_prior_sd"] == prepared.settings.weak_prior_sd
    assert prepared.settings.weak_prior_sd == mpfc_models.MPFC_WEAK_PRIOR_SD
    design = mpfc_design.build_day_design("Q-kinds", prepared)
    split = [
        name[: -len(mpfc_models.NULL_SPACE_SUFFIX)]
        for name in design.block_names
        if name.endswith(mpfc_models.NULL_SPACE_SUFFIX)
    ]
    assert sorted(mgcv["with_null_penalty"]) == sorted(split)
    ours = null_checks(prepared)
    assert [c["label"] for c in ours] == [c["label"] for c in mgcv["null_checks"]]
    for mine, theirs in zip(ours, mgcv["null_checks"], strict=True):
        assert mine["ours"] == pytest.approx(theirs["ours"], rel=1e-12)
        assert theirs["mgcv"] == pytest.approx(mine["ours"], rel=1e-10)
        assert theirs["residual"] < 1e-10 * np.linalg.norm(mine["b"])


def test_mgcv_built_the_kernels_from_the_same_row_event_pairs(prepared, mgcv):
    design = mpfc_design.build_day_design("Q-kinds on B0", prepared)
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
    fit = mpfc_fit.fit_day(MODELS[name][0], prepared, finish=True)
    assert fit.search.choice == mpfc_fit.PER_CELL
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
    fit = mpfc_fit.fit_day(
        MODELS[name][0], prepared, choice=mpfc_fit.POOLED, finish=True
    )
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


def test_the_scripts_predictor_leaves_a_silent_epoch_out_and_a_nan_is_not_agreement():
    """The assessment review's F4 (2026-12-02, its E2: cell 2 silent in the
    second epoch, B0): the script's linear predictor was NaN on all 20,000
    rows of the cell, its deviance NaN, and its ``worst`` helper read a NaN
    difference as agreement (``max(1e-9, nan)`` is ``1e-9``). The predictor
    is now the cell's on the rows of its fit (its active epoch), NaN on the
    silent epoch's rows as the model treats them, equal to the checks'
    expected counts there; the deviance is over those rows; and a NaN
    difference stays NaN."""
    day = md.day_rows(5, n_visits=20, visit_s=1.0, events_per_visit=2, n_cells=3)
    counts = np.random.default_rng(0).poisson(0.02, (len(day.rows), 3))
    silent = day.rows["epoch"].to_numpy() == md.EPOCHS[1]
    counts[silent, 2] = 0
    day = mr.DayRows(
        cells=day.cells.assign(n_spikes_day=counts.sum(0)),
        rows=day.rows,
        counts=counts.astype(np.uint16),
        events=day.events,
        lead_in=day.lead_in,
        lead_in_counts=np.zeros((len(day.lead_in), 3), dtype=np.uint16),
    )
    prepared = mpfc_design.prepare_day(day)
    fit = mpfc_fit.fit_day("B0", prepared)
    assert fit.silent_epochs == {
        2: {"/".join((*md.DAY, md.EPOCHS[1])): int(silent.sum())}
    }
    eta = linear_predictor(fit, prepared)
    assert np.isnan(eta[2, silent]).all() and np.isfinite(eta[2, ~silent]).all()
    assert np.isfinite(eta[:2]).all()
    mu, in_fit = expected_counts(fit, prepared, 2)
    np.testing.assert_array_equal(in_fit, ~silent)
    np.testing.assert_allclose(np.exp(eta[2, ~silent]), mu[~silent], rtol=1e-12)
    y = prepared.counts.T.astype(float)
    dev = deviance(y, eta)
    assert np.isfinite(dev).all()
    alone = deviance(y[2:, ~silent], eta[2:, ~silent])
    assert dev[2] == pytest.approx(float(alone[0]), rel=1e-12)
    assert np.isnan(worse(1e-9, float("nan"))) and np.isnan(worse(float("nan"), 0.0))
    assert worse(1e-9, 2e-9) == 2e-9
