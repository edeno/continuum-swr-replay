"""The goodness-of-fit checks of a day fit of the mPFC series, on simulated
days where a model is right or wrong by design."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.regression import newton
from continuum_swr_replay.analysis.replay_models import series_form as sf
from continuum_swr_replay.analysis.replay_models.mpfc import (
    checks as mc,
)
from continuum_swr_replay.analysis.replay_models.mpfc import design as mpfc_design
from continuum_swr_replay.analysis.replay_models.mpfc import fit as mpfc_fit
from continuum_swr_replay.analysis.replay_models.mpfc import models as mpfc_models
from continuum_swr_replay.analysis.replay_models.mpfc import (
    mpfc_series_statistics as mst,
)
from continuum_swr_replay.analysis.replay_models.mpfc import rows as mr
from continuum_swr_replay.analysis.replay_models.mpfc import (
    simulation as sim,
)
from continuum_swr_replay.analysis.replay_models.mpfc.validation import (
    synthetic_days as md,
)

#: No visit term planted: the session base is the correct base.
FLAT = dict.fromkeys(("arrival", "rew", "reward_curve", "leaving", "well"), 0.0)
#: Every cell responds, strongly, at 10 Hz: a missing kernel is seen.
STRONG = sim.Nuisance(
    own_history=None,
    visit_sd=FLAT,
    median_rate_hz=10.0,
    share_responding=1.0,
    response_median=1.0,
)
N_CELLS = 6

#: The session baselines and the own history, no visit term.
B0_OWN = mpfc_models.MpfcModel(
    "B0 + own",
    "base",
    "the own history alone",
    (mpfc_models.SESSION_KEY, mpfc_models.OWN_KEY),
    "B0",
)


def _drawn(
    scenario: str, seed: int, nuisance: sim.Nuisance, **day
) -> mpfc_design.PreparedDay:
    raw = md.day_rows(seed, n_cells=N_CELLS, **day)
    return mpfc_design.prepare_day(
        sim.draw_response(raw, scenario, seed=seed, nuisance=nuisance).day
    )


@pytest.fixture(scope="module")
def noswr_days() -> list[mpfc_design.PreparedDay]:
    return [_drawn("noswr_only", s, STRONG, n_visits=30) for s in range(3)]


@pytest.fixture(scope="module")
def correct_checks(noswr_days) -> list[mc.DayChecks]:
    """Q-kinds on B0 (it holds the planted No SWR kernel) on each day, with
    the pooled choice. With each cell's own choice (simulation, day 0) the
    largest |Pearson residual| on the No SWR lags is, for Q-kinds and Q-lfp:
    [2.14 1.93 3.30 2.28 2.15 2.32] and [8.27 4.14 3.03 19.35 2.15 4.59]:
    cells 2 and 4 chose a smoother No SWR kernel alone (log penalty 6.2 and
    7.4 against the pooled 3.0), so the right model's residual there is as
    large as the wrong model's, and the missing kernel shows in 4 of 6 cells
    (pooled: 6 of 6)."""
    return [
        mc.day_checks(mpfc_fit.fit_day("Q-kinds on B0", p, choice=mpfc_fit.POOLED), p)
        for p in noswr_days
    ]


@pytest.fixture(scope="module")
def wrong_checks(noswr_days) -> mc.DayChecks:
    """Q-lfp on B0 (no No SWR kernel) on the first day, with the pooled
    choice (see :func:`correct_checks`)."""
    p = noswr_days[0]
    return mc.day_checks(mpfc_fit.fit_day("Q-lfp on B0", p, choice=mpfc_fit.POOLED), p)


def _all_state(table: pd.DataFrame, axis: str) -> pd.DataFrame:
    return table[(table["axis"] == axis) & (table["state"] == "all")]


def test_every_row_is_in_one_cell_of_each_axis_or_in_none(noswr_days, wrong_checks):
    p = noswr_days[0]
    res = wrong_checks.residuals
    for cell, mine in res.groupby(mr.CELL):
        n_rows = len(p.rows)
        spikes = int(p.counts[:, cell].sum())
        for (_, state), part in mine.groupby(["axis", "state"]):
            if state != "all":
                continue
            assert part["rows"].sum() + part["rows_in_no_cell"].iloc[0] == n_rows
            in_cells = part["observed"].sum()
            assert in_cells <= spikes
            if part["rows_in_no_cell"].iloc[0] == 0:
                assert in_cells == spikes
    # a lag axis has a cell for every row: the out-of-reach cell holds the
    # rows with no event of the set within 250 ms (brute force)
    near = md.summed_kernel(p, "E_noswr", lambda lag: np.ones_like(lag))
    lag = _all_state(res, "lag_E_noswr")
    for _, part in lag.groupby(mr.CELL):
        assert part["rows_in_no_cell"].iloc[0] == 0
        out = part[part["cell"] == mc.OUT_OF_REACH]
        assert int(out["rows"].iloc[0]) == int((near == 0).sum())


def test_expected_counts_meet_the_baselines_score_equations(noswr_days, wrong_checks):
    """Each epoch's baseline is unpenalized, so at the fit's maximum the
    expected spikes of an epoch equal its observed spikes: the rebuilt
    expected counts are the fit's."""
    epoch = _all_state(wrong_checks.residuals, mc.EPOCH_AXIS)
    np.testing.assert_allclose(epoch["expected"], epoch["observed"], rtol=1e-6)
    cells = wrong_checks.cells
    np.testing.assert_allclose(cells["expected_spikes"], cells["n_spikes"], rtol=1e-6)


def test_a_correct_model_passes(correct_checks, capsys):
    cells = pd.concat([c.cells for c in correct_checks], ignore_index=True)
    res = pd.concat([c.residuals for c in correct_checks], ignore_index=True)
    graded = res[(res["state"] == "all") & (res["expected"] > 0)]
    beyond = (graded["standardized"].abs() > sf.RESIDUAL_BAND).mean()
    in_band = (
        (cells["dispersion"] >= cells["dispersion_band_low"])
        & (cells["dispersion"] <= cells["dispersion_band_high"])
    ).mean()
    ks = (cells["ks_statistic"] > cells["ks_band"]).sum()
    acf = (cells["max_residual_acf"] > cells["max_residual_acf_band"]).sum()
    with capsys.disabled():
        print(
            f"\n[correct model, simulation: {len(cells)} cell fits] residual cells "
            f"beyond +/-1.96: {beyond:.3f}; dispersion {cells['dispersion'].min():.3f}"
            f" to {cells['dispersion'].max():.3f}, in its band {in_band:.2f}; "
            f"KS beyond band {ks}/{len(cells)}; max residual ACF beyond band "
            f"{acf}/{len(cells)}"
        )
    assert beyond < 0.10
    assert in_band >= 0.8
    assert ks <= 4
    assert acf <= 4


def test_a_missing_kernel_shows_at_its_lags(correct_checks, wrong_checks, capsys):
    def peak(checks):
        lag = _all_state(checks.residuals, "lag_E_noswr")
        lag = lag[lag["cell"] != mc.OUT_OF_REACH]
        return lag.groupby(mr.CELL)["standardized"].apply(lambda s: s.abs().max())

    right, wrong = peak(correct_checks[0]), peak(wrong_checks)
    with capsys.disabled():
        print(
            f"\n[simulation] largest |Pearson residual| on the E_noswr lags per "
            f"cell: Q-kinds {np.round(right.to_numpy(), 1)}, Q-lfp "
            f"{np.round(wrong.to_numpy(), 1)}"
        )
    assert not _all_state(wrong_checks.residuals, "lag_E_noswr")["in_model"].any()
    assert _all_state(correct_checks[0].residuals, "lag_E_noswr")["in_model"].all()
    assert (wrong > sf.RESIDUAL_BAND).mean() >= 0.8
    assert (wrong > right).mean() >= 0.8


def test_a_session_base_shows_a_slow_visit_effect(capsys):
    slow = sim.Nuisance(own_history=None, median_rate_hz=10.0)
    flat = sim.Nuisance(own_history=None, visit_sd=FLAT, median_rate_hz=10.0)
    shares = {}
    for name, scenario, nuisance in (
        ("slow", "slow_visit_only", slow),
        ("flat", "nothing", flat),
    ):
        p = _drawn(scenario, 4, nuisance, n_visits=20, visit_s=3.0)
        checks = mc.day_checks(mpfc_fit.fit_day("B0", p), p)
        arrival = _all_state(checks.residuals, sf.ARRIVAL)
        arrival = arrival[arrival["rows"] > 0]
        assert not arrival["in_model"].any()
        shares[name] = arrival.groupby(mr.CELL)["standardized"].apply(
            lambda s: (s.abs() > sf.RESIDUAL_BAND).mean()
        )
    with capsys.disabled():
        print(
            f"\n[simulation] B0: share of arrival cells beyond +/-1.96 per cell: "
            f"slow visit {np.round(shares['slow'].to_numpy(), 2)}, nothing "
            f"{np.round(shares['flat'].to_numpy(), 2)}"
        )
    assert shares["slow"].mean() > 3 * max(shares["flat"].mean(), 0.05)


def test_a_missing_own_history_fails_the_dependence_checks(capsys):
    nuisance = sim.Nuisance(visit_sd=FLAT, median_rate_hz=20.0, rate_log_sd=0.3)
    p = _drawn("own_history_only", 6, nuisance, n_visits=30)
    without = mc.day_checks(mpfc_fit.fit_day("B0", p), p).cells
    with_own = mc.day_checks(mpfc_fit.fit_day(B0_OWN, p), p).cells
    with capsys.disabled():
        for name, c in (("B0", without), ("B0 + own", with_own)):
            print(
                f"\n[simulation, strong own history] {name}: residual ACF lag 1 "
                f"{np.round(c['residual_acf_lag1'].to_numpy(), 3)} (band "
                f"{c['residual_acf_band'].iloc[0]:.3f}); largest |ACF| over lags 1-75 "
                f"{np.round(c['max_residual_acf'].to_numpy(), 3)} (band "
                f"{c['max_residual_acf_band'].iloc[0]:.3f}); KS beyond band "
                f"{int((c['ks_statistic'] > c['ks_band']).sum())}/{len(c)}"
            )
    # the refractory dip: a negative autocorrelation at one row
    assert (without["residual_acf_lag1"] < -without["residual_acf_band"]).mean() >= 0.8
    assert (
        with_own["max_residual_acf"] > with_own["max_residual_acf_band"]
    ).mean() <= 0.34
    assert (
        with_own["residual_acf_lag1"].abs() < with_own["residual_acf_band"]
    ).mean() >= 0.66


def test_a_response_of_one_epoch_shows_by_epoch():
    """A response in the first epoch only, fitted with one kernel for the
    day: the residual at its peak is positive in that epoch and negative in
    the other."""
    raw = md.day_rows(8, n_visits=30)
    first = (raw.rows["epoch"] == md.EPOCHS[0]).to_numpy()
    bump = md.summed_kernel(raw, "E_nonlocal", md.bump(0.03, 0.03, 1.2))
    log_mu = np.log(10.0 * md.STEP) + np.where(first, bump, 0.0)
    p = mpfc_design.prepare_day(md.with_counts(raw, lambda b: log_mu, N_CELLS, seed=8))
    checks = mc.day_checks(mpfc_fit.fit_day("Q-event on B0", p), p)
    at = checks.by_epoch[
        (checks.by_epoch["axis"] == "lag_E_nonlocal")
        & (np.isclose(checks.by_epoch["point"], 0.03))
    ]
    first_label = "/".join((*md.DAY, md.EPOCHS[0]))
    signs = at.pivot(index=mr.CELL, columns="day_epoch", values="residual")
    assert (signs[first_label] > 0).all()
    assert (signs.drop(columns=first_label).iloc[:, 0] < 0).all()


def test_a_cell_without_a_kept_fit_has_a_row_in_every_table():
    raw = md.day_rows(9, n_visits=12)
    log_mu = np.log(10.0 * md.STEP)
    p = mpfc_design.prepare_day(
        md.with_counts(raw, lambda b: -np.inf if b == 1 else log_mu, 3, seed=9)
    )
    fit = mpfc_fit.fit_day("B0", p)
    assert fit.status[1] == newton.NO_FINITE_MAXIMUM
    checks = mc.day_checks(fit, p)
    for table in checks:
        mine = table[table[mr.CELL] == 1]
        assert len(mine) == 1
        assert mine["why_no_check"].iloc[0].startswith(sf.FIT_NOT_KEPT)
    values = mc.check_values(checks)
    assert values.loc[values[mr.CELL] == 1, "estimate"].isna().all()


def test_the_reductions_over_cells(correct_checks):
    values = mc.check_values(correct_checks[0])
    by_day = mst.cell_values_by_day(values)
    ks = by_day[by_day["estimand_id"] == "ks_statistic_outside_band"]
    assert len(ks) == 1 and ks["n_cells"].iloc[0] == N_CELLS
    cells = correct_checks[0].cells
    expected = float((cells["ks_statistic"] > cells["ks_band"]).mean())
    assert ks["estimate"].iloc[0] == pytest.approx(expected)
    curves = mc.residual_curves(correct_checks[0])
    mean = mst.cell_curves_by_day(curves)
    lag = mean[mean["term"] == "lag_E_noswr"]
    assert lag["n_cells"].eq(N_CELLS).all()
    assert np.isfinite(lag["estimate"]).all()
    assert len(lag) == mpfc_models.KERNEL_GRID_S.size
