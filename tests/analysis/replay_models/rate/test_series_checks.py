"""The goodness-of-fit checks of a fitted model of the rate series, per unit.

Every number here is a simulation number: the responses are drawn, from the
event-history simulator (``tests/support/_event_history_simulation.py``,
events drawn forward in time with a shared risk set, through the real cohort
step) or from the simulation engine's expected counts
(``visit_rate_simulation.synthetic_visit_rows``, the B4 test path).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.regression.newton import CONVERGED
from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr
from continuum_swr_replay.analysis.replay_models.rate import (
    visit_rate_scenarios as scenarios,
)
from continuum_swr_replay.analysis.replay_models.rate import (
    visit_rate_simulation as vs,
)
from continuum_swr_replay.analysis.replay_models.rate.series_checks import (
    REWARD_STATE,
    fitted_bins,
    series_checks,
)
from continuum_swr_replay.analysis.replay_models.rate.visit_covariates import VALUE
from tests.support._event_history_simulation import (
    Planted,
    simulate_session,
    simulated_cohort,
)

ANIMAL = vr.VisitRateSettings(fit_by="animal")
KEYS = [("rat", "20200101", e) for e in ("02_r1", "04_r2", "06_r3")]
CLOCKS = scenarios.PlantedClocks(
    arrival=lambda s: -1.0 * np.exp(-np.asarray(s) / 0.3),
    leaving=lambda u: -0.5 * np.exp(-((np.asarray(u) / 0.2) ** 2)),
)


def _engine_cohort(
    *, log_ratio: float = 0.0, effect=None, seed: int = 0, n_visits: int = 100
):
    """Sessions of the simulation engine: the clocks, a reward ratio and
    ``effect(rows)`` (a log rate added to every bin), the value of each visit
    uniform on 0.2 to 0.8."""
    rng = np.random.default_rng(seed)
    cohort = {}
    for i, key in enumerate(KEYS):
        rows = vs.synthetic_visit_rows(key, n_visits=n_visits, seed=seed + i, bin_s=0.1)
        visit = rows["well_visit_id"].to_numpy(dtype=int)
        rows[VALUE] = rng.uniform(0.2, 0.8, visit.max() + 1)[visit]
        expected = scenarios.constant_ratio(
            rows, CLOCKS, log_ratio=log_ratio, total=3000.0
        ).expected
        if effect is not None:
            expected = expected * np.exp(effect(rows))
        rows["count"] = rng.poisson(expected).astype(float)
        cohort[key] = vs.synthetic_cohort_rows(rows, "SWR")
    return cohort


def _history_cohort(planted: Planted, *, seed: int, n_visits: int = 150) -> dict:
    sessions = [
        simulate_session(key, n_visits=n_visits, seed=seed + i, planted=planted)
        for i, key in enumerate(KEYS)
    ]
    return simulated_cohort(sessions, "SWR")


def _axis(residuals: pd.DataFrame, axis: str, state: str = "all") -> pd.DataFrame:
    return residuals[(residuals["axis"] == axis) & (residuals["state"] == state)]


# --- The binding ----------------------------------------------------------------------


def test_the_expected_counts_are_the_fits_own():
    """Each session's intercept is not penalized, so at the fit its expected
    counts sum to its observed ones (the score equation): a check that the
    expected counts are rebuilt with the fit's coefficients, the session's
    own intercept and the offset. Every row of the fit is there once."""
    cohort = _engine_cohort(log_ratio=np.log(1.5))
    fit = vr.fit_visit_rate(cohort, model="B4", kind="SWR", settings=ANIMAL)
    (record,) = fit.records
    assert record.status == CONVERGED
    (bins,) = fitted_bins(fit, cohort).values()
    assert len(bins) == record.n_rows
    for key in KEYS:
        own = bins[bins["epoch"] == key[2]]
        assert len(own) == len(cohort[key].rows)
        assert own["expected_count"].sum() == pytest.approx(
            own["count"].sum(), rel=1e-5
        )
    assert np.all(np.diff(bins["_order"].to_numpy()) > 0)


def test_a_day_fit_gives_one_frame_per_day():
    keys = [("rat", "20200101", "02_r1"), ("rat", "20200102", "02_r1")]
    sessions = list(_engine_cohort().values())[:2]
    cohort = {
        k: vr.CohortRows("SWR", v.rows.assign(session_date=k[1]), v.counts)
        for k, v in zip(keys, sessions, strict=True)
    }
    fit = vr.fit_visit_rate(
        cohort, model="B1", kind="SWR", settings=vr.VisitRateSettings(fit_by="day")
    )
    frames = fitted_bins(fit, cohort)
    assert sorted(frames) == [("rat", "20200101"), ("rat", "20200102")]
    checks = series_checks(fit, cohort)
    assert len(checks.time_rescaling) == 2
    assert set(checks.time_rescaling["session_date"]) == {"20200101", "20200102"}


def test_the_tables_hold_every_bin_once_per_axis_and_name_the_models_terms():
    cohort = _engine_cohort()
    fit = vr.fit_visit_rate(cohort, model="B2", kind="SWR", settings=ANIMAL)
    checks = series_checks(fit, cohort)
    (row,) = checks.time_rescaling.to_dict("records")
    assert row["model"] == "B2" and row["kind"] == "SWR" and row["status"] == CONVERGED
    n_bins = sum(len(c.rows) for c in cohort.values())
    assert row["n_bins"] == n_bins
    assert row["n_starts"] == int(sum(c.rows["count"].sum() for c in cohort.values()))
    residuals = checks.residuals
    for axis, group in residuals[residuals["state"] == "all"].groupby("axis"):
        assert group["bins"].sum() == n_bins, axis
        assert group["observed"].sum() == pytest.approx(row["n_starts"]), axis
    in_model = residuals.drop_duplicates("axis").set_index("axis")["in_model"]
    assert in_model[vr.ARRIVAL] and in_model[REWARD_STATE]
    assert not in_model[vr.LEAVING] and not in_model[vr.TRIAL]
    assert not in_model[VALUE]
    # the clock cells are the curve tables' cells
    points, _ = vr.clock_cells(vr.ARRIVAL, fit.settings)
    arrival = _axis(residuals, vr.ARRIVAL)
    cell = arrival["cell"].astype(int).to_numpy()
    np.testing.assert_allclose(arrival["point"], points[cell])
    assert {"omission", "rewarded_before_pump", "rewarded_after_pump"} <= set(
        residuals.loc[residuals["axis"] == vr.ARRIVAL, "state"]
    )


def test_a_unit_without_a_kept_fit_has_a_row_and_no_residuals():
    cohort = _engine_cohort()
    for c in cohort.values():
        c.rows["count"] = 0.0
    fit = vr.fit_visit_rate(cohort, model="B1", kind="SWR", settings=ANIMAL)
    checks = series_checks(fit, cohort)
    (row,) = checks.time_rescaling.to_dict("records")
    assert row["status"] != CONVERGED
    assert np.isnan(row["ks_statistic"])
    assert checks.residuals.empty


# --- A planted term the model lacks is seen ----------------------------------------


@pytest.mark.slow
def test_a_planted_reward_effect_is_seen_along_the_reward_state_by_b1():
    """A reward ratio of 2 from the pump onset, fitted with B1 (no reward
    term): the bins after the pump have more starts than B1 expects; B2
    (the reward level) leaves the reward state within the band."""
    cohort = _engine_cohort(log_ratio=np.log(2.0), seed=3)
    b1 = series_checks(
        vr.fit_visit_rate(cohort, model="B1", kind="SWR", settings=ANIMAL), cohort
    ).residuals
    b2 = series_checks(
        vr.fit_visit_rate(cohort, model="B2", kind="SWR", settings=ANIMAL), cohort
    ).residuals
    after = _axis(b1, REWARD_STATE).set_index("cell").loc["rewarded_after_pump"]
    assert after["standardized"] > 5
    assert _axis(b2, REWARD_STATE)["standardized"].abs().max() < 3


@pytest.mark.slow
def test_a_planted_value_slope_is_seen_along_value_by_the_base():
    """A slope of 1.5 per unit of value, fitted with B4 (the base of the
    engine's test path): the lowest and the highest value cells are beyond the
    band, with opposite signs; Q-value on B4 leaves every value cell inside
    three."""
    cohort = _engine_cohort(
        log_ratio=np.log(1.5), effect=lambda r: 1.5 * (r[VALUE] - 0.5), seed=4
    )
    base = series_checks(
        vr.fit_visit_rate(cohort, model="B4", kind="SWR", settings=ANIMAL), cohort
    ).residuals
    with_value = series_checks(
        vr.fit_visit_rate(
            cohort, model=vr.on_b4("Q-value"), kind="SWR", settings=ANIMAL
        ),
        cohort,
    ).residuals
    cells = _axis(base, VALUE).sort_values("lo")
    assert cells["standardized"].iloc[0] < -3
    assert cells["standardized"].iloc[-1] > 3
    assert not cells["in_model"].any()
    assert _axis(with_value, VALUE)["standardized"].abs().max() < 3
    assert _axis(with_value, VALUE)["in_model"].all()


SELF = {"SWR": lambda lag: 1.5 * np.exp(-np.asarray(lag) / 0.3)}


@pytest.mark.slow
def test_a_planted_history_is_seen_by_the_time_rescaling_check_of_b4():
    """Self-excitation ``1.5 exp(-lag / 0.3)`` from each past SWR's end,
    fitted with B4 (no history term): the KS statistic is beyond its band and
    the rescaled intervals are correlated at lag 1; B5 (the history of the
    kind) brings the KS statistic inside its band."""
    cohort = _history_cohort(Planted(self_kernel=SELF), seed=7)
    b4 = series_checks(
        vr.fit_visit_rate(cohort, model="B4", kind="SWR", settings=ANIMAL), cohort
    ).time_rescaling.iloc[0]
    b5 = series_checks(
        vr.fit_visit_rate(cohort, model="B5", kind="SWR", settings=ANIMAL), cohort
    ).time_rescaling.iloc[0]
    assert b4["ks_statistic"] > 1.5 * b4["ks_band"]
    assert b4["isi_autocorr_lag1"] > 3 * b4["autocorr_band"]
    assert b5["ks_statistic"] < b5["ks_band"]
    assert b5["ks_statistic"] < 0.5 * b4["ks_statistic"]


# --- A correct model ----------------------------------------------------------------


@pytest.mark.slow
def test_a_correct_model_is_inside_the_bands_at_about_the_nominal_share():
    """Simulation, 8 data sets of 3 sessions of 150 visits with nothing
    planted (a constant rate of each kind), each fitted with B4, a model that
    holds the truth: the KS statistic is beyond its 95 % band in at most 2 of
    8, and at most 10 % of the residual cells with 20 bins or more are beyond
    +/- 1.96 (measured: 0 of 8 data sets, and 106 of 2,668 cells, 4.0 %; with
    self-excitation planted and fitted with B5, 0 of 6 and 87 of 2,005, 4.3 %)."""
    beyond, cells, cells_beyond = 0, 0, 0
    for seed in range(8):
        cohort = _history_cohort(Planted(), seed=100 + 10 * seed)
        fit = vr.fit_visit_rate(cohort, model="B4", kind="SWR", settings=ANIMAL)
        checks = series_checks(fit, cohort)
        row = checks.time_rescaling.iloc[0]
        beyond += row["ks_statistic"] > row["ks_band"]
        filled = checks.residuals[checks.residuals["bins"] >= 20]
        cells += len(filled)
        cells_beyond += int((filled["standardized"].abs() > 1.96).sum())
    assert beyond <= 2
    assert cells_beyond / cells < 0.10
