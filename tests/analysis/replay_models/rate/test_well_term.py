"""The well term of the rate series (B7, D46): one level for each well.

The term is one 0/1 column per well (1 on the bins of a visit at that well),
each with the weak penalty and no reference well. With every session's own
baseline the six columns sum to the baselines' columns, so the likelihood
does not see the levels' mean; the weak penalty, the same on each level, sets
it to zero. A level is read as the well's deviation from the mean of the
unit's wells with a level (each well once): the log rate ratio of a bin at
that well against the mean over the wells. The well's own term is tested here
on B0 and on B4 (the simulation engine's bins have no event times, so they
cannot carry the history terms of B5 and B6); B7 itself builds and fits on
bins whose events are drawn forward. Every fitted number here is a
simulation number.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.regression.newton import CONVERGED
from continuum_swr_replay.analysis.replay_models import visit_cohort as vc
from continuum_swr_replay.analysis.replay_models.rate import (
    comparison as rc,
)
from continuum_swr_replay.analysis.replay_models.rate import event_kind_model as ek
from continuum_swr_replay.analysis.replay_models.rate import fit as rate_fit
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.analysis.replay_models.rate import readings as rate_readings
from continuum_swr_replay.analysis.replay_models.rate import (
    visit_rate_statistics as vst,
)
from continuum_swr_replay.analysis.replay_models.rate.checks import (
    series_checks,
)
from continuum_swr_replay.analysis.replay_models.visit_covariates import VALUE
from tests.support._event_history_simulation import simulate_session
from tests.support._visit_rate_cohorts import (
    ANIMAL,
    KEYS,
    planted_cohort,
    synthetic_cohort_rows,
    synthetic_visit_rows,
)

#: The well's own term on B0 and on B4 (test paths, as ``rate.models.on_b4``).
WELL_ON_B0 = rate_models.SeriesModel(
    "well on B0",
    "base",
    "Does the rate differ between the wells?",
    ("session", "well"),
    "B0",
)
WELL_ON_B4 = rate_models.SeriesModel(
    "well on B4",
    "base",
    "Does the rate differ between the wells?",
    (*rate_models.MODELS["B4"].terms, rate_models.WELL_KEY),
    "B4",
)
#: The value slope beside the well levels, on B4.
VALUE_AND_WELL_ON_B4 = rate_models.SeriesModel(
    "value and well on B4",
    "question",
    "Are events more or less frequent at a well the animal expects to pay?",
    (*rate_models.MODELS["B4"].terms, rate_models.WELL_KEY, rate_models.VALUE_KEY),
    "B4",
)
#: Planted levels, one per well (mean 0).
LEVELS = np.array([0.5, -0.4, 0.2, -0.3, 0.1, -0.1])


def _levels(fit: rate_fit.VisitRateFit) -> pd.DataFrame:
    """Each well's reading (per raw unit, the 0/1 step), indexed by well."""
    table = pd.concat(
        [
            vst.unit_estimands(fit, vst.WELL_LEVEL_ESTIMANDS[w], scale="per_raw_unit")
            for w in rate_models.WELLS
        ],
        ignore_index=True,
    )
    return table.assign(well=list(rate_models.WELLS)).set_index("well")


def _well_effect(levels: np.ndarray):
    return lambda rows: levels[rows[rate_models.WELL].to_numpy(dtype=int)]


# --- The covariate ------------------------------------------------------------------


def test_each_bin_carries_its_visits_well() -> None:
    """The cohort step gives each bin its visit's well, the port of its port
    experience; a model with the well term counts its bins without one (none)."""
    session = simulate_session(("ratA", "20200101", "02_r1"), n_visits=24, seed=5)
    rows = vc.cohort_rows(
        session.stop_table,
        session.events,
        session.port_experiences,
        kind="SWR",
        excluded_intervals=session.excluded_intervals,
    ).rows
    port = session.port_experiences["port"].to_numpy()
    visit = rows[rate_models.UNIT].to_numpy(dtype=int)
    np.testing.assert_array_equal(rows[rate_models.WELL].to_numpy(), port[visit])
    kept, counts = rate_fit.model_rows(rows, "B7", rate_models.VisitRateSettings())
    assert counts["bins_missing"][rate_models.WELL] == 0 and len(kept) == len(rows)
    for w, column in rate_models.WELL_COLUMNS.items():
        np.testing.assert_array_equal(
            kept[column], (kept[rate_models.WELL] == w).astype(float)
        )


def test_the_well_term_is_one_weakly_penalized_column_per_well() -> None:
    """Six 0/1 columns, no reference well, each with the weak penalty."""
    rows = synthetic_visit_rows(KEYS[0], n_visits=24, seed=1)
    kept, _ = rate_fit.model_rows(rows, WELL_ON_B0, rate_models.VisitRateSettings())
    design = rate_models.build_visit_rate_design(
        WELL_ON_B0, kept, rate_models.VisitRateSettings()
    )
    assert [n for n in design.coef_names if n != "(Intercept)"] == list(
        rate_models.WELL_COLUMNS.values()
    )
    X, _ = design.session(kept)
    for w, column in rate_models.WELL_COLUMNS.items():
        j = design.coef_names.index(column)
        np.testing.assert_array_equal(
            X[:, j], (kept[rate_models.WELL] == w).to_numpy(float)
        )
    penalties = design.log_penalty_record()
    weak = rate_models.VisitRateSettings().weak_log_penalty
    for column in rate_models.WELL_COLUMNS.values():
        assert penalties[column] == {"set": "fixed", "log_penalty": weak}


# --- The levels by hand -------------------------------------------------------------


def _hand_fit(n: np.ndarray, exposure: np.ndarray, sd: float) -> np.ndarray:
    """The penalized maximum of a Poisson model with one intercept and one
    level per well, each level with a Normal prior of mean 0 and SD ``sd``:
    Newton on ``(alpha, b_0, ..., b_5)`` from zero. Returns the estimate and
    the inverse of the penalized information."""
    theta = np.zeros(1 + n.size)
    S = np.diag([0.0, *([1 / sd**2] * n.size)])
    X = np.column_stack([np.ones(n.size), np.eye(n.size)])
    for _ in range(100):
        mu = exposure * np.exp(X @ theta)
        gradient = X.T @ (n - mu) - S @ theta
        H = X.T @ (mu[:, None] * X) + S
        step = np.linalg.solve(H, gradient)
        theta += step
        if np.abs(step).max() < 1e-13:
            break
    mu = exposure * np.exp(X @ theta)
    return theta, np.linalg.inv(X.T @ (mu[:, None] * X) + S)


def test_the_levels_by_hand() -> None:
    """One session, B0 with the well: the fit is the penalized maximum
    computed by hand from each well's events and at-risk seconds; the levels
    sum to zero (the penalty sets their mean, which the likelihood does not
    see); each reading is the level less the mean of the levels, with its SE
    from the penalized information; the SD is that of the six readings."""
    rows = synthetic_visit_rows(KEYS[0], n_visits=60, seed=3)
    rng = np.random.default_rng(3)
    rate = 0.8 * np.exp(LEVELS[rows[rate_models.WELL].to_numpy(dtype=int)])
    rows[rate_models.RESPONSE] = rng.poisson(rate * rows[rate_models.EXPOSURE]).astype(
        float
    )
    fit = rate_fit.fit_visit_rate(
        {KEYS[0]: synthetic_cohort_rows(rows, "SWR")},
        model=WELL_ON_B0,
        kind="SWR",
        settings=ANIMAL,
    )
    (record,) = fit.records
    assert record.status == CONVERGED
    by_well = rows.groupby(rate_models.WELL)
    n = by_well[rate_models.RESPONSE].sum().to_numpy()
    exposure = by_well[rate_models.EXPOSURE].sum().to_numpy()
    theta, V = _hand_fit(n, exposure, rate_models.WEAK_PRIOR_SD)
    b = np.array(
        [
            record.coef[record.coef_names.index(c)]
            for c in rate_models.WELL_COLUMNS.values()
        ]
    )
    np.testing.assert_allclose(b, theta[1:], atol=1e-7)
    assert abs(b.sum()) < 1e-8
    C = np.column_stack([np.zeros(6), np.eye(6) - 1 / 6])
    readings = _levels(fit)
    np.testing.assert_allclose(readings["estimate"], C @ theta, atol=1e-7)
    np.testing.assert_allclose(readings["se"], np.sqrt(np.diag(C @ V @ C.T)), rtol=1e-5)
    assert (readings["why_no_value"] == "").all()
    (spread,) = vst.unit_estimands(fit, vst.WELL_SD, scale="per_raw_unit").itertuples()
    assert spread.estimate == pytest.approx(
        np.sqrt(np.mean((C @ theta) ** 2)), abs=1e-7
    )
    assert np.isnan(spread.se) and spread.why_no_value == ""
    # no visit SD of a 0/1 column, as for rew
    per_visit = vst.unit_estimands(
        fit, vst.WELL_LEVEL_ESTIMANDS[0], scale="per_visit_sd"
    )
    assert per_visit["why_no_value"].iloc[0].startswith(rate_models.NO_VISIT_SD)


def _one_session_fit(levels: np.ndarray, seed: int):
    """B0 with the well on one session whose rate has ``levels``: the fit, and
    each well's events and at-risk seconds."""
    rows = synthetic_visit_rows(KEYS[0], n_visits=60, seed=seed)
    rng = np.random.default_rng(seed)
    rate = 0.8 * np.exp(levels[rows[rate_models.WELL].to_numpy(dtype=int)])
    rows[rate_models.RESPONSE] = rng.poisson(rate * rows[rate_models.EXPOSURE]).astype(
        float
    )
    fit = rate_fit.fit_visit_rate(
        {KEYS[0]: synthetic_cohort_rows(rows, "SWR")},
        model=WELL_ON_B0,
        kind="SWR",
        settings=ANIMAL,
    )
    by_well = rows.groupby(rate_models.WELL)
    return (
        fit,
        by_well[rate_models.RESPONSE].sum().to_numpy(),
        by_well[rate_models.EXPOSURE].sum().to_numpy(),
    )


def test_the_noise_floor_of_the_sd_by_hand() -> None:
    """The noise floor of the SD of the levels is the root of the mean over
    the wells of each reading's variance, ``sqrt(mean(diag(C V C')))``, with
    ``V`` the inverse of the penalized information computed by hand; it has
    no variance, and it is the same on the bins' scales."""
    fit, n, exposure = _one_session_fit(LEVELS, seed=3)
    _, V = _hand_fit(n, exposure, rate_models.WEAK_PRIOR_SD)
    C = np.column_stack([np.zeros(6), np.eye(6) - 1 / 6])
    expected = np.sqrt(np.mean(np.diag(C @ V @ C.T)))
    for scale in ("per_raw_unit", "per_bin_sd"):
        (floor,) = vst.unit_estimands(
            fit, vst.WELL_SD_NOISE_FLOOR, scale=scale
        ).itertuples()
        assert floor.estimate == pytest.approx(expected, rel=1e-5)
        assert np.isnan(floor.se) and floor.why_no_value == ""


def test_with_equal_levels_the_sd_squared_averages_the_floor_squared() -> None:
    """With every well at one level, the SD of the levels is noise alone:
    over 2000 redraws of each well's events (from its at-risk seconds, fitted
    by hand), the mean square of the SD is the square of the noise floor
    that the fit reads, within 5 %, and the SD is well above zero."""
    fit, _, exposure = _one_session_fit(np.zeros(6), seed=8)
    (floor,) = vst.unit_estimands(
        fit, vst.WELL_SD_NOISE_FLOOR, scale="per_raw_unit"
    ).itertuples()
    C = np.eye(6) - 1 / 6
    rng = np.random.default_rng(8)
    squares = []
    for _ in range(2000):
        theta, _ = _hand_fit(
            rng.poisson(0.8 * exposure).astype(float),
            exposure,
            rate_models.WEAK_PRIOR_SD,
        )
        squares.append(np.mean((C @ theta[1:]) ** 2))
    assert np.mean(squares) == pytest.approx(floor.estimate**2, rel=0.05)
    assert floor.estimate > 0.02


def test_a_well_with_too_few_visits_is_left_out_with_its_reason() -> None:
    """A well with fewer than five visits in the unit is left out by the
    support rule (no row is dropped); the other wells are read against their
    own mean, and the SD is over them."""
    rows = synthetic_visit_rows(KEYS[0], n_visits=60, seed=4)
    visit = rows[rate_models.UNIT].to_numpy(dtype=int)
    rare = visit[(rows[rate_models.WELL] == 5).to_numpy()]
    keep = ~np.isin(visit, np.unique(rare)[2:])  # two visits of well 5 stay
    rows = rows.loc[keep].reset_index(drop=True)
    rng = np.random.default_rng(4)
    rows[rate_models.RESPONSE] = rng.poisson(0.8 * rows[rate_models.EXPOSURE]).astype(
        float
    )
    fit = rate_fit.fit_visit_rate(
        {KEYS[0]: synthetic_cohort_rows(rows, "SWR")},
        model=WELL_ON_B0,
        kind="SWR",
        settings=ANIMAL,
    )
    (record,) = fit.records
    assert record.status == CONVERGED and record.n_rows == len(rows)
    assert record.left_out == {rate_models.WELL_COLUMNS[5]: "support"}
    readings = _levels(fit)
    assert readings.loc[5, "why_no_value"] == (
        f"{rate_models.COEFFICIENT_LEFT_OUT}: support: {rate_models.WELL_COLUMNS[5]}"
    )
    kept = readings.drop(index=5)
    assert (kept["why_no_value"] == "").all()
    assert abs(kept["estimate"].sum()) < 1e-9
    (spread,) = vst.unit_estimands(fit, vst.WELL_SD, scale="per_raw_unit").itertuples()
    assert spread.estimate == pytest.approx(
        np.sqrt(np.mean(kept["estimate"] ** 2)), rel=1e-12
    )


def test_a_left_out_well_leaves_the_others_read_against_their_own_mean() -> None:
    """Three sessions of one unit, levels planted with the left-out well far
    from the others: well 5 has one visit per session (three in the unit,
    fewer than five), so the support rule leaves it out and it becomes the
    reference of the raw coefficients (each about its level less well 5's).
    Each other well's reading is its planted level less the mean planted
    level of the five wells with a level, within 4 SE and 0.1 (simulation:
    the SEs about 0.045, the errors at most 0.06). Read without the
    re-centering (the raw coefficients) they are 0.62 to 0.74 off (measured
    with the re-centering removed), which this test fails."""
    planted = np.array([0.3, -0.3, 0.2, -0.2, 0.0, 0.8])
    cohort = {}
    for i, key in enumerate(KEYS):
        rows = synthetic_visit_rows(key, n_visits=60, seed=20 + i)
        visit = rows[rate_models.UNIT].to_numpy(dtype=int)
        rare = np.unique(visit[(rows[rate_models.WELL] == 5).to_numpy()])
        rows = rows.loc[~np.isin(visit, rare[1:])].reset_index(drop=True)
        rng = np.random.default_rng(20 + i)
        rate = 3.0 * np.exp(planted[rows[rate_models.WELL].to_numpy(dtype=int)])
        rows[rate_models.RESPONSE] = rng.poisson(
            rate * rows[rate_models.EXPOSURE]
        ).astype(float)
        cohort[key] = synthetic_cohort_rows(rows, "SWR")
    fit = rate_fit.fit_visit_rate(cohort, model=WELL_ON_B0, kind="SWR", settings=ANIMAL)
    (record,) = fit.records
    assert record.status == CONVERGED and record.n_units > 1
    assert record.left_out == {rate_models.WELL_COLUMNS[5]: "support"}
    readings = _levels(fit).drop(index=5)
    assert (readings["why_no_value"] == "").all()
    truth = planted[:5] - planted[:5].mean()
    error = readings["estimate"].to_numpy() - truth
    assert (np.abs(error) < 4 * readings["se"].to_numpy()).all(), error
    assert np.abs(error).max() < 0.1, error


# --- The table ----------------------------------------------------------------------


def test_the_well_is_the_last_step_of_the_base() -> None:
    """B7 adds the well to B6 and is the base: every question's model and the
    joint model have it, and the held-out step B7 against B6 comes from the
    table; the kind model has B7 after its history step."""
    b7 = rate_models.MODELS["B7"]
    assert rate_models.BASE == "B7" and b7.layer == "base" and b7.parent == "B6"
    assert b7.added(rate_models.MODELS) == (rate_models.WELL_KEY,)
    assert b7.question == "Does the rate differ between the wells?"
    for spec in rate_models.MODELS.values():
        if spec.layer != "base":
            assert rate_models.WELL_KEY in spec.terms
    assert rate_models.WELL_KEY not in rate_models.on_b4("Q-value").terms
    names = {c.name: c for c in rc.COMPARISONS}
    step = names["B7 against B6"]
    assert (step.reading, step.model, step.against) == ("step", "B7", "B6")
    assert names["Q-value against B7"].reading == "alone"
    assert ek.KIND_MODELS["B7"].parent == "B6"
    assert ek.KIND_MODELS["B7"].terms == b7.terms


@pytest.mark.slow
def test_b7_fits_on_bins_whose_events_are_drawn_forward() -> None:
    """B7 at the animal on two sessions with events drawn forward (history
    and all): it converges and reads a level for each well."""
    sessions = [
        simulate_session(("ratA", f"2020010{d + 1}", "02_r1"), n_visits=36, seed=40 + d)
        for d in range(2)
    ]
    cohort = {
        s.key: vc.cohort_rows(
            s.stop_table,
            s.events,
            s.port_experiences,
            kind="SWR",
            excluded_intervals=s.excluded_intervals,
        )
        for s in sessions
    }
    fit = rate_fit.fit_visit_rate(cohort, model="B7", kind="SWR", settings=ANIMAL)
    (record,) = fit.records
    assert record.status == CONVERGED
    readings = _levels(fit)
    assert (readings["why_no_value"] == "").all()
    assert np.isfinite(readings["se"]).all()


# --- Recovery -----------------------------------------------------------------------


def _cohort(effect, *, seed: int, **kwargs) -> dict:
    return planted_cohort(
        KEYS, n_visits=60, total=1500.0, seed=seed, effect=effect, bin_s=0.1, **kwargs
    )


#: The data sets of the calibration (each three sessions).
N_SETS = 20


@pytest.mark.slow
def test_planted_well_levels_are_recovered_with_calibrated_intervals() -> None:
    """Over 20 data sets of three sessions each (the well on B4 at the
    animal), with levels planted, the 95 % interval of each level holds its
    truth at about the nominal rate; with nothing planted, it holds zero at
    about the nominal rate, and the levels' mean error is small. Measured
    (simulation, 120 intervals each): planted, 0.95 of the intervals hold the
    truth, the largest mean error over the wells 0.010, the levels' SE about
    0.034; nothing planted, 0.917 hold zero, the largest mean error 0.013. The
    SD of the levels: 0.306 planted (true 0.306), 0.033 with nothing planted
    (its noise floor, about the levels' SE)."""
    for planted in (LEVELS, np.zeros(6)):
        hits, errors = [], []
        for s in range(N_SETS):
            fit = rate_fit.fit_visit_rate(
                _cohort(_well_effect(planted), seed=500 + s),
                model=WELL_ON_B4,
                kind="SWR",
                settings=ANIMAL,
            )
            readings = _levels(fit)
            assert (readings["why_no_value"] == "").all()
            error = readings["estimate"].to_numpy() - planted
            hits += list(np.abs(error) < 1.96 * readings["se"].to_numpy())
            errors.append(error)
        coverage = float(np.mean(hits))
        assert 0.88 <= coverage <= 1.0, coverage
        bias = np.mean(errors, axis=0)
        assert np.abs(bias).max() < 0.05, bias


@pytest.mark.slow
def test_a_value_slope_with_wells_of_different_value_needs_the_well_term() -> None:
    """Each well has its own mean value (0.25 to 0.75), each visit's value is
    its well's mean plus a uniform draw of +/- 0.15, and the planted rate has a
    value slope of 1 per unit of value and well levels of 2 times each well's
    mean value less their mean (so the levels go with the value across the
    wells). The value slope with the well term in the model is within 3 SE of
    1; without it (Q-value on B4) the levels go into the slope, more than 3 SE
    above 1. Measured (simulation, per unit of value, estimate (SE)): with the
    well term 1.04 (0.10); without it 2.64 (0.04)."""
    means = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
    levels = 2.0 * (means - means.mean())

    def value_by_well(rows, i, rng):
        first = rows.drop_duplicates(rate_models.UNIT)
        value = means[first[rate_models.WELL].to_numpy(dtype=int)] + rng.uniform(
            -0.15, 0.15, len(first)
        )
        by_visit = dict(zip(first[rate_models.UNIT], value, strict=True))
        rows[VALUE] = rows[rate_models.UNIT].map(by_visit).to_numpy(dtype=float)
        return rows

    cohort = planted_cohort(
        KEYS,
        n_visits=100,
        total=3000.0,
        seed=61,
        effect=lambda r: 1.0 * r[VALUE].to_numpy() + _well_effect(levels)(r),
        covariates={},
        prepare=value_by_well,
        bin_s=0.1,
    )
    with_well = rate_fit.fit_visit_rate(
        cohort, model=VALUE_AND_WELL_ON_B4, kind="SWR", settings=ANIMAL
    )
    without = rate_fit.fit_visit_rate(
        cohort, model=rate_models.on_b4("Q-value"), kind="SWR", settings=ANIMAL
    )
    (adjusted,) = rate_readings.slope_readings(with_well, VALUE).itertuples()
    (biased,) = rate_readings.slope_readings(without, VALUE).itertuples()
    assert abs(adjusted.per_raw_unit - 1.0) < 3 * adjusted.se_per_raw_unit
    assert biased.per_raw_unit - 1.0 > 3 * biased.se_per_raw_unit
    # the levels are read beside the slope, near their truth
    readings = _levels(with_well)
    assert (np.abs(readings["estimate"] - levels) < 3 * readings["se"]).all()
    # the collinearity record has the value and each well level
    (record,) = with_well.records
    assert {VALUE, *rate_models.WELL_COLUMNS.values()} <= set(record.collinearity)
    assert record.collinearity[VALUE]["r2"] > 0.5


# --- The checks ---------------------------------------------------------------------


@pytest.mark.slow
def test_a_planted_well_effect_is_seen_along_the_well_axis() -> None:
    """With levels planted, B4 leaves residuals beyond 3 on the well axis
    (not in the model); the well on B4 leaves every well inside 3 (in the
    model)."""
    cohort = _cohort(_well_effect(LEVELS), seed=71)
    residuals = {
        spec.name: series_checks(
            rate_fit.fit_visit_rate(cohort, model=spec, kind="SWR", settings=ANIMAL),
            cohort,
        ).residuals
        for spec in (rate_models.MODELS["B4"], WELL_ON_B4)
    }
    for name, has_term in (("B4", False), ("well on B4", True)):
        table = residuals[name]
        cells = table[(table["axis"] == rate_models.WELL) & (table["state"] == "all")]
        assert list(cells["cell"]) == [str(w) for w in rate_models.WELLS]
        assert (cells["in_model"] == has_term).all()
        assert cells["bins"].sum() == sum(len(c.rows) for c in cohort.values())
    assert (
        residuals["B4"].query("axis == @rate_models.WELL")["standardized"].abs().max()
        > 3
    )
    assert (
        residuals["well on B4"]
        .query("axis == @rate_models.WELL")["standardized"]
        .abs()
        .max()
        < 3
    )
