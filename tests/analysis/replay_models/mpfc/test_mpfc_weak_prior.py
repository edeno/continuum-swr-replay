"""The mPFC series' weak prior on each curve's null space (plan row M27, the
project lead's option 1 of 2026-12-03 03:41), on synthetic days: what it is
on, that it makes the fit of a cell that never fires within 150 ms of its own
spike finite, that it leaves well-sampled cells' readings where they were,
and that the eigenbasis it is built in changes nothing but the prior."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from continuum_swr_replay.analysis.regression import newton
from continuum_swr_replay.analysis.regression.likelihoods import Poisson
from continuum_swr_replay.analysis.regression.pspline import (
    difference_penalty,
    point_constraint,
)
from continuum_swr_replay.analysis.regression.reml import PenaltyBlock
from continuum_swr_replay.analysis.regression.responses import fit_responses
from continuum_swr_replay.analysis.replay_models import series_form as sf
from continuum_swr_replay.analysis.replay_models.mpfc import design as mpfc_design
from continuum_swr_replay.analysis.replay_models.mpfc import fit as mpfc_fit
from continuum_swr_replay.analysis.replay_models.mpfc import models as mpfc_models
from continuum_swr_replay.analysis.replay_models.mpfc import readings as mpfc_readings
from continuum_swr_replay.analysis.replay_models.mpfc import rows as mr
from continuum_swr_replay.analysis.replay_models.mpfc.validation import (
    synthetic_days as md,
)

#: The log penalty of a null-space block "without the prior": the lower bound
#: of a held log penalty (``regression.constants.LOG_PENALTY_BOUNDS``), a
#: prior SD of exp(5) = 148.
NO_PRIOR = -10.0


def _without_prior(model: str, prepared: mpfc_design.PreparedDay) -> dict[str, float]:
    """Every null-space block of the model's design at :data:`NO_PRIOR`."""
    names = mpfc_design.build_day_design(model, prepared).block_names
    return {n: NO_PRIOR for n in names if n.endswith(mpfc_models.NULL_SPACE_SUFFIX)}


# --- The prior's form -----------------------------------------------------------------


def test_the_default_is_the_series_own_and_the_rate_series_keeps_its_value():
    assert mpfc_models.MPFC_WEAK_PRIOR_SD == 3.0
    assert (
        mpfc_models.default_settings().weak_prior_sd == mpfc_models.MPFC_WEAK_PRIOR_SD
    )
    assert sf.WEAK_PRIOR_SD == 2.0
    day = md.day_rows(0, n_visits=8, n_cells=2)
    assert (
        mpfc_design.prepare_day(day).settings.weak_prior_sd
        == mpfc_models.MPFC_WEAK_PRIOR_SD
    )


def test_each_curve_with_a_null_space_has_its_penalized_and_its_null_block():
    """B6 and a kernel: a clock curve, the reward-effect curve and the own
    history each have a REML block, full rank on its own columns, and a held
    block on their one null coordinate at the weak log penalty; the two share
    no column and cover the term's columns. A kernel has one REML block, full
    rank: no direction of it is unpenalized. ``rew`` and the wells are held at
    the same weak log penalty. The baselines have no block."""
    prepared = mpfc_design.prepare_day(md.day_rows(0, n_visits=8, n_cells=2))
    d = mpfc_design.build_day_design("Q-kinds", prepared)
    weak = prepared.settings.weak_log_penalty
    split = [
        mpfc_models.ARRIVAL_KEY,
        mpfc_models.REWARD_EFFECT_KEY,
        mpfc_models.LEAVING_KEY,
        mpfc_models.OWN_KEY,
    ]
    for key in split:
        j = [i for i, k in enumerate(d.block_terms) if k == key]
        assert len(j) == 2
        null, reml = (d.blocks[i] for i in j)
        assert (
            d.block_names[j[0]] == d.block_names[j[1]] + mpfc_models.NULL_SPACE_SUFFIX
        )
        assert d.held[j[0]] and not d.held[j[1]]
        assert d.log_penalties[j[0]] == weak
        assert null.columns.size == 1 and null.rank == 1
        assert reml.rank == reml.columns.size
        assert not set(null.columns) & set(reml.columns)
        assert sorted([*null.columns, *reml.columns]) == d.term_columns[key].tolist()
    for key in (mpfc_models.kernel_key("E_swr"), mpfc_models.kernel_key("E_noswr")):
        (j,) = [i for i, k in enumerate(d.block_terms) if k == key]
        assert not d.held[j]
        assert d.blocks[j].rank == d.blocks[j].columns.size
    simple = [
        n for n in (sf.REWARD, *mpfc_models.WELL_COLUMNS.values()) if n in d.block_names
    ]
    assert sf.REWARD in simple
    for name in simple:
        j = d.block_names.index(name)
        assert d.held[j] and d.log_penalties[j] == weak
    penalized = np.concatenate([b.columns for b in d.blocks])
    assert not set(d.term_columns[mpfc_models.SESSION_KEY]) & set(penalized)
    assert penalized.size == np.unique(penalized).size


def test_the_own_historys_prior_is_sigma_on_the_line_in_unit_bspline_length():
    """The prior means what the docs say (3c, direct): the own history's
    first coordinate is ``u' b`` for the curve's B-spline coefficients ``b``,
    with ``u`` the unit vector of the straight line on the log-lag axis
    through zero at 150 ms (a cubic B-spline's coefficients of a straight
    line are its values at the Greville abscissae); the penalty does not
    touch it, and the held block gives it ``exp(rho) = 1 / sigma^2``: the
    summed quadratic form at any curve is ``(u' b)^2 / sigma^2``."""
    basis, Z, S = mpfc_models.own_basis()
    np.testing.assert_allclose(Z.T @ Z, np.eye(Z.shape[1]), atol=1e-12)
    # Z spans the constraint's space; S is the second-difference penalty there
    Z0 = point_constraint(basis, basis.hi)
    np.testing.assert_allclose(Z @ Z.T, Z0 @ Z0.T, atol=1e-12)
    np.testing.assert_allclose(
        S, Z.T @ difference_penalty(basis.n_basis, 2) @ Z, atol=1e-10
    )
    assert S[0, 0] == 0.0 and np.all(np.diag(S)[1:] > 0)
    np.testing.assert_allclose(S - np.diag(np.diag(S)), 0.0, atol=1e-12)
    u = Z[:, 0]
    knots = basis.knots
    n = basis.n_basis
    greville = (knots[1 : n + 1] + knots[2 : n + 2] + knots[3 : n + 3]) / 3
    line = greville - basis.hi
    np.testing.assert_allclose(u, line / np.linalg.norm(line), atol=1e-12)
    # the curve of u is that line: zero at 150 ms, -0.489 at 2 ms
    x = np.log(
        np.array([0.002, mpfc_models.OWN_MAX_LAG_S]) + mpfc_models.OWN_AXIS_CONSTANT_S
    )
    np.testing.assert_allclose(basis.design(x) @ u, [-0.48890, 0.0], atol=1e-5)
    for sd in (2.0, 3.0, 4.0):
        prepared = mpfc_design.prepare_day(
            md.day_rows(0, n_visits=8, n_cells=2),
            sf.VisitRateSettings(weak_prior_sd=sd),
        )
        d = mpfc_design.build_day_design("B6", prepared)
        cols = d.term_columns[mpfc_models.OWN_KEY]
        P = np.zeros((d.n_columns, d.n_columns))
        for j, block in enumerate(d.blocks):
            if d.held[j] and d.block_terms[j] == mpfc_models.OWN_KEY:
                P[np.ix_(block.columns, block.columns)] += (
                    np.exp(d.log_penalties[j]) * block.S
                )
        b = Z @ np.random.default_rng(int(sd)).normal(size=cols.size)
        beta = np.zeros(d.n_columns)
        beta[cols] = Z.T @ b
        assert beta @ P @ beta == pytest.approx((u @ b) ** 2 / sd**2, rel=1e-12)


#: How close two fits of one model in two bases must be, for the coefficients,
#: the score and the edf. Each fit stops by its own Newton rule (a decrement
#: below ``NEWTON_DECREMENT_TOL``, 1e-8), which bounds the objective, not the
#: coefficients: the two usually agree to 1e-10, and differ by 4e-7 in the
#: coefficients, 1e-7 in the score and 4e-8 in the edf when rounding makes one
#: fit stop a step earlier (with ``OMP_NUM_THREADS=1``, 2026-12-07). The score
#: holds the log determinant of the penalized Hessian, so it moves in first
#: order with the coefficients. A 0.1 % change of the penalties moves the
#: coefficients by 7e-4, the score by 1e-3 and the edf by 2e-3, so 1e-5 still
#: tells the same optimum from another one.
SAME_OPTIMUM = 1e-5


def test_the_eigenbasis_changes_nothing_but_the_prior():
    """3d, the reparameterization: B6 on a day of well-sampled cells at fixed
    log penalties, fitted (a) in the design's eigenbasis with the null-space
    blocks left out (their coordinates unpenalized) and (b) with the curves'
    columns rotated back (``X V'``, the own history ``Z V'``) and each
    curve's penalty ``V diag V'`` on all its columns, the design before the
    eigenbasis: the coefficients mapped back, the scores and the edf agree to
    rounding."""
    day = md.with_counts(
        md.day_rows(3, n_visits=12, visit_s=1.0, n_cells=3),
        lambda b: np.log(20.0 * md.STEP) + 0.0 * b,
        3,
        seed=4,
    )
    prepared = mpfc_design.prepare_day(day)
    d = mpfc_design.build_day_design("B6", prepared)
    own = prepared.own_history()
    _, Z, S_own = mpfc_models.own_basis()
    basis, _, _ = mpfc_models.own_basis()
    Z0 = point_constraint(basis, basis.hi)
    V_own = Z0.T @ Z
    rho = d.log_penalties
    keep = [
        j
        for j, name in enumerate(d.block_names)
        if not name.endswith(mpfc_models.NULL_SPACE_SUFFIX)
    ]
    blocks_a = [d.blocks[j] for j in keep]
    X_b = d.X.copy()
    rotation = {}
    for name, (cols, V) in d.rotations.items():
        X_b[:, cols] = d.X[:, cols] @ V.T
        rotation[name] = (cols, V)
    rotation[mpfc_models.OwnHistoryTerm().name] = (
        d.term_columns[mpfc_models.OWN_KEY],
        V_own,
    )
    blocks_b = []
    for j in keep:
        name = d.block_names[j]
        if name in rotation:
            cols, V = rotation[name]
            eig = np.zeros(cols.size)
            n_null = cols.size - d.blocks[j].columns.size
            eig[n_null:] = np.diag(d.blocks[j].S)
            blocks_b.append(PenaltyBlock(cols, V @ np.diag(eig) @ V.T))
        else:
            blocks_b.append(d.blocks[j])
    Y = prepared.counts.T
    a = fit_responses(
        Poisson(),
        d.X,
        Y,
        prepared.offset,
        blocks_a,
        rho[keep],
        own_block=own,
        n_own=d.n_own,
    )
    b = fit_responses(
        Poisson(),
        X_b,
        Y,
        prepared.offset,
        blocks_b,
        rho[keep],
        own_block=lambda idx: own(idx) @ V_own.T,
        n_own=d.n_own,
    )
    for i in range(Y.shape[0]):
        beta = a.fits[i].beta.copy()
        for cols, V in rotation.values():
            beta[cols] = V @ beta[cols]
        np.testing.assert_allclose(beta, b.fits[i].beta, rtol=0, atol=SAME_OPTIMUM)
    np.testing.assert_allclose(a.score, b.score, rtol=0, atol=SAME_OPTIMUM)
    np.testing.assert_allclose(a.edf_total, b.edf_total, rtol=0, atol=SAME_OPTIMUM)


# --- The sparse cell (the case that motivated the prior) ----------------------------------


def _sparse_day(**visits) -> mr.DayRows:
    """A synthetic day with two well-sampled cells (8 and 4 Hz) and one cell
    of 40 spikes, each at least 400 ms after the one before it: the sparse
    cell has no spike within :data:`mpfc_models.OWN_MAX_LAG_S` of its own spike, so
    the likelihood rises without bound along the own history's straight line
    (without the prior: "no finite maximum ... running away:
    h(own_spikes)"). Its visits: ``md.day_rows``' (by default 30 visits of
    1.2 s per epoch)."""
    day = md.day_rows(0, n_cells=3, **({"n_visits": 30} | visits))
    n = len(day.rows)
    rng = np.random.default_rng(1)
    counts = np.zeros((n, 3), dtype=np.uint16)
    counts[:, 0] = rng.poisson(8.0 * md.STEP, n)
    counts[:, 1] = rng.poisson(4.0 * md.STEP, n)
    counts[np.sort(rng.choice(np.arange(0, n, 200), 40, replace=False)), 2] = 1
    cells = day.cells.copy()
    cells["n_spikes_day"] = counts.sum(axis=0)
    # no spike in the bins before a stretch of rows either (the own history
    # reads them): the sparse cell stays without a spike after a spike
    return dataclasses.replace(
        day,
        cells=cells,
        counts=counts,
        lead_in_counts=np.zeros_like(day.lead_in_counts),
    )


@pytest.fixture(scope="module")
def sparse_fits() -> tuple[mpfc_fit.DayFit, mpfc_fit.DayFit]:
    """Q-kinds and Q-kinds on B5 of the sparse day at the default prior."""
    prepared = mpfc_design.prepare_day(_sparse_day())
    return mpfc_fit.fit_day("Q-kinds", prepared), mpfc_fit.fit_day(
        "Q-kinds on B5", prepared
    )


#: A day whose visits reach the cap on the time since arrival, so that the
#: default arrival basis (0 to 60 s, ``series_form.clock_basis``) has rows
#: along its range: 5 visits of 60 s per epoch (two epochs), the fewest the
#: support rule keeps an epoch's baseline with (``regression.support.MIN_UNITS``
#: visits), 300,000 rows of 2 ms.
AT_CAP = {"n_visits": 5, "visit_s": 60.0}


@pytest.fixture(scope="module")
def sparse_fits_at_cap() -> tuple[mpfc_fit.DayFit, mpfc_fit.DayFit]:
    """Q-kinds and Q-kinds on B5 of the sparse day with visits that reach the
    cap (:data:`AT_CAP`, 18 events per visit: the 180 of the 1.2 s day), at
    the default settings."""
    prepared = mpfc_design.prepare_day(_sparse_day(**AT_CAP, events_per_visit=18))
    return mpfc_fit.fit_day("Q-kinds", prepared), mpfc_fit.fit_day(
        "Q-kinds on B5", prepared
    )


def _largest_z(table_a, table_b, cell: int) -> float:
    a = table_a[table_a[mr.CELL] == cell]
    b = table_b[table_b[mr.CELL] == cell]
    return float(
        np.nanmax(np.abs(a["estimate"].to_numpy() - b["estimate"].to_numpy()) / b["se"])
    )


@pytest.mark.slow
def test_the_sparse_cell_has_a_finite_fit_and_its_other_readings_stay(
    sparse_fits_at_cap,
):
    """3a, on visits that reach the cap (:data:`AT_CAP`), at the default
    settings (the 60 s arrival basis). With the prior (SD 3) the sparse
    cell's fit with the own history converges, and every cell's fit of both
    models; its kernels, clock curves and simple values are within a fraction
    of their standard errors of the model without the own history (measured
    on 2026-12-08, SD 3: 0.0019, 0.0013 and 0.00043 standard errors), and its
    own-history band is wide: at 4 ms its standard error is 1.25 (SD 3), 19
    times the larger of the two well-sampled cells' (0.067). (On the 1.2 s
    visits of the 20 s basis these were 0.017, 0.25, 0.053 and 0.88, 4.5
    times 0.20; on those visits under the 60 s basis a cell of Q-kinds on B5
    stopped at the step limit.)"""
    full, b5 = sparse_fits_at_cap
    assert full.status == (newton.CONVERGED,) * 3
    assert b5.status == (newton.CONVERGED,) * 3
    assert (
        _largest_z(
            mpfc_readings.kernel_curves(full), mpfc_readings.kernel_curves(b5), 2
        )
        < 0.1
    )
    assert (
        _largest_z(mpfc_readings.clock_curves(full), mpfc_readings.clock_curves(b5), 2)
        < 0.4
    )
    assert (
        _largest_z(
            mpfc_readings.simple_values(full), mpfc_readings.simple_values(b5), 2
        )
        < 0.1
    )
    own = mpfc_readings.own_history_curves(full).set_index("lag_s").loc[0.004]
    se = own.set_index(mr.CELL)["se"]
    assert se[2] > 0.5
    assert se[2] > 3.0 * se[[0, 1]].max()


@pytest.mark.slow
def test_the_sparse_cells_line_has_a_posterior_bounded_by_the_prior(sparse_fits):
    """3c, on data: the sparse cell's own-history line (the null coordinate)
    has posterior mean 2.93 and SD 2.03 under a prior of mean 0 and SD 3
    (SD 2: 1.94, 1.50; SD 4: 3.74, 2.51). The data say something about it
    ("no spike after a spike" pulls the curve down at short lags, a positive
    coordinate), but cannot bound it: the likelihood keeps rising along it,
    so the posterior sits about one prior SD out, with an SD below the
    prior's (the likelihood's flat tail cuts the prior's upper side only
    a little and its lower side sharply)."""
    full, _ = sparse_fits
    j = full.design.term_columns[mpfc_models.OWN_KEY][0]
    mean = full.beta[2, j]
    sd = float(np.sqrt(full.covariance[2][j, j]))
    sigma = mpfc_models.MPFC_WEAK_PRIOR_SD
    assert 0.5 * sigma < mean < 1.5 * sigma
    assert 0.5 * sigma < sd < sigma


# --- Well-sampled cells -----------------------------------------------------------------


def _planted(day: mr.DayRows) -> np.ndarray:
    rows = day.rows
    return (
        md.summed_kernel(day, "E_swr", md.bump(0.03, 0.04, 0.8))
        + md.summed_kernel(day, "E_noswr", md.bump(0.1, 0.05, -0.5))
        + 0.4 * np.exp(-rows[sf.ARRIVAL].to_numpy() / 0.3)
        + 0.2 * rows[sf.REWARD].to_numpy()
    )


def _readings(fit: mpfc_fit.DayFit, rows) -> dict:
    clocks = mpfc_readings.clock_curves(fit)
    inside = np.zeros(len(clocks), dtype=bool)
    for clock in (sf.ARRIVAL, sf.LEAVING):
        lo, hi = rows[clock].min(), rows[clock].max()
        inside |= (clocks["axis"] == clock) & clocks["point"].between(lo, hi)
    return {
        "kernel": mpfc_readings.kernel_curves(fit),
        "own": mpfc_readings.own_history_curves(fit),
        "simple": mpfc_readings.simple_values(fit),
        "clock": clocks[inside].reset_index(drop=True),
    }


@pytest.mark.slow
def test_well_sampled_cells_do_not_move():
    """3b. Six cells of 10 to 30 Hz (8,400 to 20,600 spikes) on two epochs of
    5 visits of 60 s (:data:`AT_CAP`: the visits reach the cap, so the
    default arrival basis, 0 to 60 s, has rows along its range), 24 events
    per visit (the 240 of the earlier day), Q-kinds with the prior at SD 3
    against the same fit with every null-space block at log penalty -10 (SD
    148), ``rew`` and the wells at SD 3 in both: the largest change of each
    reading in units of its standard error (without the prior), over the
    cells and the grid points (a clock curve on the points inside the rows'
    clock range) was 0.0020 (kernels), 0.0028 (own history), 0.0082 (simple
    values) and 0.093 (clock curves; measured on 2026-12-08, SD 3 only). On
    the earlier day of 6 visits of 5 s per epoch (850 to 2,300 spikes) these
    were 0.017, 0.053, 0.024 and 0.27 under the 20 s arrival basis, and the
    kernels moved by 0.031 standard errors under the 60 s basis, most of
    which had no rows; on visits of 1 s (20 s basis) the changes were larger
    (SD 3: 0.36, 0.16, 0.40 and 8.1): the prior binds where the rows do not
    identify a curve's line."""

    day = md.planted_day(5, _planted, n_cells=6, events_per_visit=24, **AT_CAP)
    prepared = mpfc_design.prepare_day(day, sf.VisitRateSettings(weak_prior_sd=3.0))
    with_prior = mpfc_fit.fit_day("Q-kinds", prepared)
    without = mpfc_fit.fit_day(
        "Q-kinds", prepared, log_penalties=_without_prior("Q-kinds", prepared)
    )
    assert with_prior.kept.all() and without.kept.all()
    a, b = _readings(with_prior, prepared.rows), _readings(without, prepared.rows)
    bounds = {"kernel": 0.03, "own": 0.08, "simple": 0.04, "clock": 0.4}
    for key, bound in bounds.items():
        z = np.abs(a[key]["estimate"] - b[key]["estimate"]) / b[key]["se"]
        assert np.nanmax(z) < bound, key
