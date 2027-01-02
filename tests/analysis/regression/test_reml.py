"""The REML score: its derivatives, the session made ready, pooling and the
Gaussian scale."""

from __future__ import annotations

import gc
import json
import weakref
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from continuum_swr_replay.analysis.regression import newton, reml
from continuum_swr_replay.analysis.regression.likelihoods import (
    Bernoulli,
    Gaussian,
    GroupedSoftmax,
    Poisson,
)
from continuum_swr_replay.analysis.regression.newton import (
    NO_FINITE_MAXIMUM,
    penalized_newton,
)
from continuum_swr_replay.analysis.regression.padding import Groups
from continuum_swr_replay.analysis.regression.penalty_search import (
    refit_session,
    select_penalties,
)
from continuum_swr_replay.analysis.regression.pspline import PSplineBasis
from continuum_swr_replay.analysis.regression.reml import (
    PenaltyBlock,
    SessionData,
    pooled_reml,
    reml_and_derivatives,
)
from continuum_swr_replay.analysis.regression.validation.gam_comparison import (
    agreement,
    fit_ours,
)
from continuum_swr_replay.analysis.regression.validation.mgcv_data_sets import (
    DATA_SETS,
    make_data,
    stop_bins,
)
from scripts.checks.compare_regression_to_mgcv import FIXTURE_DIR

from .conftest import (
    draw_response,
    jax_family,
    numeric_gradient,
    numeric_hessian,
    relative_error,
    stack_smooths,
)

FAMILIES = ("poisson", "bernoulli", "gaussian", "grouped_softmax")
N_BASIS = 7  # 6 constrained columns per smooth


def _share_without_fit(search) -> float:
    """The share of the sessions given (in the choice and set aside) that end
    without a fit: set aside and not fitted by their refits."""
    n_sessions = search.in_choice.size + len(search.set_aside)
    return sum(not r.fitted for r in search.set_aside) / n_sessions


def _smooth(x: np.ndarray, n_basis: int = N_BASIS) -> tuple[np.ndarray, np.ndarray]:
    """The constrained P-spline design of ``x`` over [0, 1] and its penalty."""
    design, penalty, _ = PSplineBasis(0.0, 1.0, n_basis).constrained(x)
    return design, penalty


def _session(
    family: str, n_smooths: int, seed: int, n_rows: int = 240
) -> tuple[object, SessionData, list[PenaltyBlock]]:
    """A likelihood, one seeded data set with ``n_smooths`` smooths, and its blocks.

    Every family but the grouped softmax has an intercept in column 0; the
    softmax has groups of four rows and no group-level column.
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=(n_smooths, n_rows))
    truth = sum(0.7 * np.sin(2 * np.pi * (j + 1) * x[j] / 2) for j in range(n_smooths))
    parts = [] if family == "grouped_softmax" else [np.ones((n_rows, 1))]
    X, blocks = stack_smooths(*parts, *(_smooth(x[j]) for j in range(n_smooths)))
    if family == "poisson":
        offset = np.log(rng.uniform(0.5, 2.0, size=n_rows))
        y = draw_response(rng, "poisson", 0.7 + truth + offset)
        return Poisson(), SessionData(X, y, offset), blocks
    if family == "bernoulli":
        y = draw_response(rng, "bernoulli", truth)
        return Bernoulli(), SessionData(X, y), blocks
    if family == "gaussian":
        y = 1.0 + truth + rng.normal(scale=0.5, size=n_rows)
        return Gaussian(), SessionData(X, y), blocks
    groups = np.repeat(np.arange(n_rows // 4), 4)
    y = draw_response(rng, "shares", truth, total=30.0)
    return GroupedSoftmax(), SessionData(X, y, groups), blocks


def _score(lik, data, blocks, rho, beta0=None):
    return reml_and_derivatives(lik, data.X, data.y, data.aux, blocks, rho, beta0)


@pytest.mark.parametrize("n_smooths", [1, 2, 3])
@pytest.mark.parametrize("family", FAMILIES)
def test_gradient_and_hessian_finite_differences(family: str, n_smooths: int) -> None:
    """The gradient and Hessian are central differences of V.

    Every fit starts from the optimum at ``rho`` (as the search warm-starts),
    so each lands on its own optimum to rounding: from a cold start the fit
    stops within about 1e-8 of it, which the score inherits through
    ``log|A|`` and the differences divide by the step.
    """
    lik, data, blocks = _session(family, n_smooths, seed=11)
    rho = np.array([0.5, 1.5, -0.5])[:n_smooths]
    warm = _score(lik, data, blocks, rho).fit.beta
    at = _score(lik, data, blocks, rho, warm)
    assert np.isfinite(at.score) and at.fit.converged

    def V(r: np.ndarray) -> float:
        return _score(lik, data, blocks, r, warm).score

    gradient = numeric_gradient(V, rho, 1e-4)
    hessian = numeric_hessian(V, rho, 1e-3)

    assert relative_error(at.gradient, gradient) < 1e-5
    assert relative_error(at.hessian, hessian) < 1e-5
    np.testing.assert_array_equal(at.hessian, at.hessian.T)


def _score_in_jax(lik, data: SessionData, blocks, beta):
    """The REML score as a JAX function of ``rho``, on the unpadded rows, from
    the log-likelihood alone: the information is ``-jax.hessian`` of it, and
    the fit ``b(rho)`` is four Newton steps from ``beta``, the fit at the
    point of differentiation. A Newton step's derivative in its start is zero
    at the optimum, so the steps' derivatives in ``rho`` there are the
    implicit derivatives of the optimum, to second order after two steps. The
    Gaussian's profiled score is written in closed form. It is written in the
    penalties' eigenbasis, as the fitter computes: with ``S`` as given, the
    rounding of its null space times ``exp(rho)`` moved the score's
    derivatives by up to 8e-7 of themselves at log penalties 8 to 12. Called
    with JAX's 64-bit types on."""
    p = data.X.shape[1]
    Q = reml.rotate_by_eigenvectors(blocks, np.eye(p))
    blocks = reml._eigenbasis(blocks, p)
    X, y = jnp.asarray(data.X @ Q), jnp.asarray(data.y)
    beta = Q.T @ beta
    units = jnp.asarray(reml.penalty_stack(blocks, np.zeros(len(blocks)), p))
    ranks = jnp.asarray([b.rank for b in blocks], dtype=float)
    constant = sum(b.log_pdet for b in blocks)
    n_null = p - sum(b.rank for b in blocks)

    def penalty(rho):
        return jnp.tensordot(jnp.exp(rho), units, axes=1)

    if isinstance(lik, Gaussian):

        def V(rho):
            A = X.T @ X + penalty(rho)
            b = jnp.linalg.solve(A, X.T @ y)
            residual = y - X @ b
            dof = y.size - n_null
            D_p = residual @ residual + b @ penalty(rho) @ b
            return (
                0.5 * dof * (1.0 + jnp.log(2 * jnp.pi) + jnp.log(D_p / dof))
                - 0.5 * (ranks @ rho + constant)
                + 0.5 * jnp.linalg.slogdet(A)[1]
            )

        return V
    aux = data.aux
    if isinstance(lik, GroupedSoftmax):
        aux = Groups(jnp.asarray(data.aux), int(data.aux.max()) + 1)
    weight = jnp.ones(y.size)

    def loglik(b):
        return lik._jax_loglik(X @ b, y, aux, weight)

    def V(rho):
        S = penalty(rho)
        b = jax.lax.stop_gradient(jnp.asarray(beta))
        for _ in range(4):
            A = -jax.hessian(loglik)(b) + S
            b = b + jnp.linalg.solve(A, jax.grad(loglik)(b) - S @ b)
        A = -jax.hessian(loglik)(b) + S
        return (
            -loglik(b)
            + 0.5 * b @ S @ b
            - 0.5 * (ranks @ rho + constant)
            + 0.5 * jnp.linalg.slogdet(A)[1]
            - 0.5 * n_null * jnp.log(2 * jnp.pi)
        )

    return V


def _with_a_ridge(family: str, seed: int):
    """Two smooths (penalties with a null space) and a third block, a ridge on
    three more columns (no null space), on 120 rows."""
    lik, data, blocks = _session(family, 2, seed=seed, n_rows=120)
    rng = np.random.default_rng(seed + 100)
    p = data.X.shape[1]
    X = np.column_stack([data.X, rng.normal(scale=0.5, size=(data.y.size, 3))])
    ridge = PenaltyBlock(np.arange(p, p + 3), np.eye(3))
    return lik, replace(data, X=X), [*blocks, ridge]


@pytest.mark.parametrize(
    "rho", [[0.5, 2.0, 1.0], [8.0, 12.0, 10.0]], ids=["moderate", "strong"]
)
@pytest.mark.parametrize("n_blocks", [1, 2, 3])
@pytest.mark.parametrize("family", FAMILIES)
def test_gradient_and_hessian_equal_autodiff_of_the_score(
    family: str, n_blocks: int, rho: list[float]
) -> None:
    """The hand-written gradient and Hessian in ``rho`` (the information's
    directional derivatives, the traces against ``A^-1``, the profiled
    Gaussian's own) equal ``jax.grad`` and ``jax.hessian`` of the score written
    in JAX (:func:`_score_in_jax`), on 120 rows, unpadded: one, two and three
    penalties (the third a ridge, with no null space), at moderate and strong
    log penalties. The
    finite differences of the score check the same derivatives on the padded
    rows (:func:`test_gradient_and_hessian_finite_differences`)."""
    if n_blocks == 3:
        lik, data, blocks = _with_a_ridge(family, seed=5)
    else:
        lik, data, blocks = _session(family, n_blocks, seed=5, n_rows=120)
    rho = np.array(rho[:n_blocks])
    # Warm-started at its own fit, so that it lands on the optimum to rounding
    # (from a cold start one softmax fit stopped 2e-13 of the score short).
    at = _score(lik, data, blocks, rho, _score(lik, data, blocks, rho).fit.beta)
    assert at.fit.converged
    with jax.enable_x64(True):
        V = _score_in_jax(lik, data, blocks, at.fit.beta)
        rho_jax = jnp.asarray(rho)
        score = float(V(rho_jax))
        gradient = np.asarray(jax.grad(V)(rho_jax))
        hessian = np.asarray(jax.hessian(V)(rho_jax))
    assert score == pytest.approx(at.score, rel=1e-12)
    # 5e-11 of the largest entry, at least 1e-14: up to 7e-12 of it measured
    # (the Bernoulli's Hessian at the strong penalties), most below 1e-13; the
    # softmax's one smooth at the strong penalties, whose gradient is 9e-6
    # (a score near its limit in the null space), differed by 9e-16.
    for got, want in [(at.gradient, gradient), (at.hessian, hessian)]:
        floor = max(5e-11 * np.abs(want).max(), 1e-14)
        np.testing.assert_allclose(got, want, rtol=0, atol=floor)


@pytest.mark.parametrize("family", FAMILIES)
def test_no_penalty_blocks_give_empty_derivatives(family: str) -> None:
    """With no penalty blocks the score is the fit's, the gradient has shape
    ``(0,)`` and the Hessian ``(0, 0)``, through ``reml_and_derivatives`` and
    ``pooled_reml``, with or without the derivatives."""
    lik, data, _ = _session(family, 1, seed=1)
    alone = reml_and_derivatives(
        lik, data.X, data.y, data.aux, [], np.array([]), derivatives=False
    )
    at = reml_and_derivatives(lik, data.X, data.y, data.aux, [], np.array([]))
    assert at.fit.converged and np.isfinite(at.score)
    assert at.score == alone.score and alone.gradient is None
    assert at.gradient.shape == (0,) and at.gradient.dtype == np.float64
    assert at.hessian.shape == (0, 0) and at.hessian.dtype == np.float64
    np.testing.assert_array_equal(at.covariance, alone.covariance)
    pooled = pooled_reml(lik, [data], [], [])
    assert pooled.score == at.score
    assert pooled.gradient.shape == (0,) and pooled.hessian.shape == (0, 0)


@pytest.mark.parametrize("family", FAMILIES)
def test_a_design_not_finite_is_counted_before_it_is_rotated(family: str) -> None:
    """One infinite and one NaN entry are counted as two: the rotation into
    the eigenbasis would spread each over the columns of its block."""
    lik, data, blocks = _session(family, 2, seed=3)
    X = data.X.copy()
    X[0, blocks[0].columns[0]] = np.inf
    X[5, blocks[1].columns[2]] = np.nan
    with pytest.raises(ValueError, match="design not finite in 2 entries"):
        reml_and_derivatives(lik, X, data.y, data.aux, blocks, [0.0, 0.0])


@pytest.mark.parametrize("what", ["design", "response"])
def test_a_session_not_finite_is_refused_once_when_made_ready(
    what: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A NaN in the design or the response is refused when the session is
    made ready for its fits, before any fit, with the session's label; a
    session made ready is checked once, not at each score of a search."""
    lik, data, blocks = _session("poisson", 2, seed=3)
    bad = data.X.copy() if what == "design" else data.y.copy()
    if what == "design":
        bad[4, blocks[1].columns[1]] = np.nan
        broken = replace(data, X=bad, name="peanut_02")
        message = r"session 0 \(peanut_02\): design not finite in 1 entries"
    else:
        bad[7] = np.nan
        broken = replace(data, y=bad, name="peanut_02")
        message = r"session 0 \(peanut_02\): response not finite on 1 rows"
    with pytest.raises(ValueError, match=message):
        select_penalties(lik, [broken], blocks)
    checks = []
    check = reml.check_design_finite
    monkeypatch.setattr(
        reml, "check_design_finite", lambda X: checks.append(X.shape) or check(X)
    )
    search = select_penalties(lik, [data], blocks).search
    assert search.n_grid_points > 1 and search.n_outer_steps > 0
    assert len(checks) == 1


def test_a_second_score_from_zero_at_the_same_penalties_reads_the_first_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A session made ready keeps its last fit from zero coefficients: a score
    from zero at the same log penalties, with or without derivatives, makes
    no new fit and equals the score of a session made afresh; another log
    penalty or a warm start makes a new fit, and so do other block objects
    (the session is made ready again for them), and a session released."""
    lik, data, blocks = _session("poisson", 2, seed=7)
    fits = []
    newton_fit = reml.fit_one
    monkeypatch.setattr(
        reml, "fit_one", lambda *a, **k: fits.append(1) or newton_fit(*a, **k)
    )
    rho = np.array([1.0, 3.0])
    with jax.enable_x64(True):
        first = reml._session_score(lik, data, blocks, rho, None, False)
        again = reml._session_score(lik, data, blocks, rho.copy(), None, True)
    assert len(fits) == 1
    fresh = _score(lik, data, blocks, rho)
    assert len(fits) == 2
    for score in (first, again):
        np.testing.assert_array_equal(score.fit.beta, fresh.fit.beta)
        np.testing.assert_array_equal(score.covariance, fresh.covariance)
        assert score.score == fresh.score
    np.testing.assert_array_equal(again.gradient, fresh.gradient)
    np.testing.assert_array_equal(again.hessian, fresh.hessian)
    with jax.enable_x64(True):
        reml._session_score(lik, data, blocks, rho + 0.5, None, False)
        reml._session_score(lik, data, blocks, rho, first.fit.beta, False)
        assert len(fits) == 4
        others = [PenaltyBlock(b.columns, b.S) for b in blocks]
        again = reml._session_score(lik, data, others, rho + 0.5, None, False)
        assert len(fits) == 5
        reml._session_score(lik, data, others, rho + 0.5, None, False)
        assert len(fits) == 5
        data.release()
        assert data._prepared is None
        reml._session_score(lik, data, others, rho + 0.5, None, False)
    assert len(fits) == 6


def _made_ready(monkeypatch: pytest.MonkeyPatch) -> list:
    """Weak references to each session made ready from now on."""
    made = []
    prepared = reml._PreparedSession.__init__

    def kept(self, *a, **k):
        prepared(self, *a, **k)
        made.append(weakref.ref(self))

    monkeypatch.setattr(reml._PreparedSession, "__init__", kept)
    return made


def test_dropping_the_data_frees_the_session_made_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The session made ready holds the arrays it reads, not the
    ``SessionData``: with the garbage collector off, dropping the data frees
    it (its padded design on the device with it)."""
    made = _made_ready(monkeypatch)
    lik, data, blocks = _session("poisson", 2, seed=7)
    gc.disable()
    try:
        refit_session(lik, data, blocks, [1.0, 1.0])
        assert len(made) == 1 and made[0]() is not None
        del data
        assert made[0]() is None
    finally:
        gc.enable()


def _separated(seed: int) -> tuple[object, SessionData, list[PenaltyBlock]]:
    """A Poisson session with a 0/1 column whose rows hold no event: its fit
    has no finite maximum along that column, and the refit leaves it out."""
    lik, data, blocks = _session("poisson", 2, seed=seed)
    flag = (np.arange(data.X.shape[0]) % 5 == 0).astype(float)
    X = np.column_stack([data.X, flag])
    y = np.where(flag == 1.0, 0.0, data.y)
    return lik, SessionData(X, y, data.aux), blocks


def test_the_arrays_of_a_session_made_ready_are_read_only() -> None:
    """Once a session is made ready its arrays cannot change: a write in
    place raises (a caller that changes the data makes a new SessionData)."""
    lik, data, blocks = _session("poisson", 2, seed=7)
    refit_session(lik, data, blocks, [1.0, 1.0])
    for array in (data.X, data.y, data.aux):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 1.0


def test_the_kept_fit_from_zero_follows_the_newton_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The kept fit from zero is read again only under the same Newton
    tolerance and step cap; its arrays are read-only."""
    lik, data, blocks = _session("poisson", 2, seed=7)
    fits = []
    newton_fit = reml.fit_one
    monkeypatch.setattr(
        reml, "fit_one", lambda *a, **k: fits.append(k) or newton_fit(*a, **k)
    )
    rho = np.array([1.0, 3.0])
    with jax.enable_x64(True):
        first = reml._session_score(lik, data, blocks, rho, None, False)
        reml._session_score(lik, data, blocks, rho, None, False)
        assert len(fits) == 1
        monkeypatch.setattr(newton, "NEWTON_DECREMENT_TOL", 1e-6)
        reml._session_score(lik, data, blocks, rho, None, False)
        assert len(fits) == 2
        monkeypatch.setattr(newton, "NEWTON_MAX_STEPS", 50)
        reml._session_score(lik, data, blocks, rho, None, False)
    assert len(fits) == 3 and fits[-1]["max_iter"] == 50
    kept = data._prepared[2]._cold[1]
    for array in (kept.beta, kept.A, kept.running_away):
        assert not array.flags.writeable
    assert first.fit.beta is not kept.beta  # rotated back: a new array


@pytest.mark.parametrize("family", FAMILIES)
def test_derivatives_of_the_free_blocks_are_those_of_every_block(
    family: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The derivatives in the log penalties of some blocks only (a search with
    the others held) are the rows and columns of those blocks of the
    derivatives in every block; the Laplace kernel makes the derivative of
    the information for those blocks only. To the bit on the CPU for every
    family, and on a GPU for the Poisson, the Bernoulli and the Gaussian; on
    a GPU the grouped softmax's derivatives, score and fit agree to rounding
    (a different compiled graph: entries moved by up to 4.4e-16 when
    measured)."""
    lik, data, blocks = _session(family, 3, seed=11)
    rho = np.array([0.5, 2.0, -1.0])
    every = _score(lik, data, blocks, rho)
    made = []
    kernel = reml._laplace_derivatives

    def recorded(*args, **kwargs):
        made.append(np.asarray(args[-1]).tolist())
        return kernel(*args, **kwargs)

    monkeypatch.setattr(reml, "_laplace_derivatives", recorded)
    free = np.array([0, 2])
    with jax.enable_x64(True):
        some = reml._session_score(lik, data, blocks, rho, None, True, free)
    assert made == ([] if family == "gaussian" else [[0, 2]])
    pairs = [
        (some.gradient, every.gradient[free]),
        (some.hessian, every.hessian[np.ix_(free, free)]),
        (np.array(some.score), np.array(every.score)),
        (some.fit.beta, every.fit.beta),
    ]
    for got, want in pairs:
        if family == "grouped_softmax" and jax.default_backend() == "gpu":
            np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-14)
        else:
            np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("family", ["poisson", "bernoulli", "grouped_softmax"])
def test_the_laplace_derivatives_equal_the_formula_pair_by_pair(family: str) -> None:
    """The gradient and Hessian are those of the kernel's documented formula
    with each matrix written out and each pair of penalties taken in turn,
    the information's derivatives from the family's own methods."""
    lik, data, blocks = _session(family, 3, seed=11)
    rho = np.array([0.5, 2.0, -1.0])
    at = _score(lik, data, blocks, rho)
    p, b = data.X.shape[1], at.fit.beta
    rows = lik.pad(data.X, data.y, data.aux)
    fixed = (rows.X, rows.X @ b, rows.y, rows.aux, rows.weight)

    def dinformation(*directions):
        """The information's derivative in one direction, or in two."""
        order = "dinformation" if len(directions) == 1 else "d2information"
        with jax.enable_x64(True):
            made = jax_family(lik, order, *fixed, *(rows.X @ d for d in directions))
            return np.array(made)

    S_j = reml.penalty_stack(blocks, rho, p)
    inverse = np.linalg.inv(at.fit.A)
    b_j = [-inverse @ S @ b for S in S_j]
    A_j = [S + dinformation(d) for S, d in zip(S_j, b_j, strict=True)]
    ranks = [block.rank for block in blocks]
    gradient = [
        0.5 * (b @ S_j[j] @ b - ranks[j] + np.trace(inverse @ A_j[j])) for j in range(3)
    ]
    hessian = np.zeros((3, 3))
    for j in range(3):
        for k in range(3):
            same = float(j == k)
            b_jk = -inverse @ (A_j[k] @ b_j[j] + S_j[j] @ b_j[k]) + same * b_j[j]
            A_jk = dinformation(b_j[j], b_j[k]) + dinformation(b_jk) + same * S_j[j]
            hessian[j, k] = 0.5 * (
                same * b @ S_j[j] @ b
                + 2.0 * b_j[k] @ S_j[j] @ b
                - np.trace(inverse @ A_j[k] @ inverse @ A_j[j])
                + np.trace(inverse @ A_jk)
            )
    np.testing.assert_allclose(at.gradient, gradient, rtol=1e-8)
    np.testing.assert_allclose(at.hessian, hessian, rtol=1e-8, atol=1e-10)


def test_the_laplace_derivatives_hold_no_matrix_per_pair_of_penalties() -> None:
    """The compiled kernel's working memory stays below one ``(p, p)`` matrix
    for each pair of penalties: with 54 penalties on 762 columns (the content
    series' joint model) a stack over the 1,485 pairs is 6.9 GB."""
    m, p, n = 24, 48, 64
    X = np.ones((n, p))
    pairs_stack = m * (m + 1) // 2 * p * p * 8
    with jax.enable_x64(True):
        rows = Poisson().pad(X, np.ones(n), np.zeros(n))
        zero = np.float64(0.0)
        lowered = reml._laplace_derivatives.lower(
            Poisson(),
            rows.X,
            rows.y[None],
            rows.aux,
            rows.weight,
            np.zeros((m, p, p)),
            np.eye(p),
            np.eye(p),
            np.zeros(p),
            np.zeros((m, p)),
            zero,
            zero,
            zero,
            np.ones(m),
            np.arange(m),
        )
    working = lowered.compile().memory_analysis().temp_size_in_bytes
    assert working < pairs_stack


@pytest.mark.parametrize("family", ["poisson", "bernoulli", "grouped_softmax"])
def test_a_converged_fit_whose_a_is_not_positive_definite_raises(
    family: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A converged fit whose ``A`` cannot be factored (forced here) stops the
    derivatives with ``LinAlgError`` rather than passing NaN on. The
    Gaussian makes its ``A`` from the rows (the test below)."""
    lik, data, blocks = _session(family, 1, seed=2)
    newton_fit = reml.fit_one

    def cracked(*args, **kwargs):
        fit = newton_fit(*args, **kwargs)
        return replace(fit, A=-np.eye(fit.A.shape[0]))

    monkeypatch.setattr(reml, "fit_one", cracked)
    with pytest.raises(np.linalg.LinAlgError, match="not positive definite"):
        _score(lik, data, blocks, [0.5])


def test_the_profiled_gaussian_flags_a_gram_it_cannot_factor() -> None:
    """The profiled Gaussian's kernel returns whether ``X'X + S`` was
    factored; the host raises on False (as for the Laplace families)."""
    _, data, blocks = _session("gaussian", 1, seed=2)
    p = data.X.shape[1]
    S_j = reml.penalty_stack(blocks[:1], np.zeros(1), p)
    rows = Gaussian().pad(data.X, data.y, None)
    with jax.enable_x64(True):

        def factored(S):
            outputs = reml._profiled_gaussian(
                rows.X,
                rows.y[None],
                rows.weight,
                S,
                np.zeros(p),
                np.ones((1, p)),
                np.float64(0.0),
                np.int64(data.y.size),
                np.int64(data.y.size - 2),
                S_j,
                np.array([float(blocks[0].rank)]),
            )
            return bool(outputs[-1])

        assert factored(S_j[0])
        assert not factored(-1e6 * np.eye(p))
    with pytest.raises(np.linalg.LinAlgError, match="not positive definite"):
        reml._require_factored(False)


@pytest.mark.parametrize("family", ["bernoulli", "grouped_softmax"])
def test_an_inner_fit_without_a_finite_maximum_has_no_derivatives(
    family: str,
) -> None:
    """An unpenalized column that separates the outcome: the inner fit has no
    finite maximum, the score is infinite and there is no gradient or
    Hessian."""
    lik, data, blocks = _session(family, 1, seed=6)
    if family == "bernoulli":
        separating = data.y.copy()
    else:  # the largest share of each group of four
        shares = data.y.reshape(-1, 4)
        separating = (shares == shares.max(axis=1, keepdims=True)).ravel() * 1.0
        data = replace(data, y=separating)
    X = np.column_stack([data.X, separating])
    at = reml_and_derivatives(lik, X, data.y, data.aux, blocks, [1.0])
    assert at.fit.status == NO_FINITE_MAXIMUM
    assert at.score == np.inf and at.gradient is None and at.hessian is None


def test_block_rank_is_the_penalty_rank() -> None:
    """The constrained second-difference penalty has rank n_basis - 2."""
    _, data, blocks = _session("poisson", 1, seed=1)
    assert blocks[0].rank == N_BASIS - 2
    eigenvalues = np.linalg.eigvalsh(blocks[0].S)
    positive = eigenvalues[eigenvalues > 1e-9 * eigenvalues.max()]
    assert blocks[0].log_pdet == pytest.approx(np.log(positive).sum(), rel=1e-12)


def test_a_block_moved_to_other_columns_keeps_its_size() -> None:
    """``at_columns`` copies the decomposition to other columns and refuses a
    column set of another length, as building the block again would."""
    block = PenaltyBlock(np.arange(2, 5), np.diag([1.0, 2.0, 0.0]))
    moved = block.at_columns(np.array([0, 3, 7]))
    np.testing.assert_array_equal(moved.columns, [0, 3, 7])
    assert moved.S is block.S and moved.rank == block.rank == 2
    with pytest.raises(ValueError, match="the penalty has 3 columns"):
        block.at_columns(np.array([0, 3]))


def test_overlapping_blocks_are_refused() -> None:
    lik, data, blocks = _session("poisson", 2, seed=2)
    overlapping = [blocks[0], PenaltyBlock(blocks[1].columns - 1, blocks[1].S)]
    with pytest.raises(ValueError, match="overlap"):
        reml_and_derivatives(lik, data.X, data.y, data.aux, overlapping, [0.0, 0.0])
    outside = [PenaltyBlock(blocks[1].columns + 5, blocks[1].S)]
    with pytest.raises(ValueError, match="outside"):
        pooled_reml(lik, [data], outside, [0.0])


def test_pooled_score_is_the_sum_and_a_failed_session_is_infinite() -> None:
    lik, first, blocks = _session("poisson", 2, seed=5)
    _, second, _ = _session("poisson", 2, seed=6)
    rho = np.array([0.0, 2.0])
    pooled = pooled_reml(lik, [first, second], blocks, rho)
    parts = [_score(lik, d, blocks, rho) for d in (first, second)]
    assert pooled.score == pytest.approx(sum(p.score for p in parts), rel=1e-12)
    np.testing.assert_allclose(pooled.gradient, sum(p.gradient for p in parts))
    np.testing.assert_allclose(pooled.hessian, sum(p.hessian for p in parts))

    broken = SessionData(
        np.column_stack([second.X, np.zeros(second.X.shape[0])]),
        second.y,
        second.aux,
    )
    blocks_wide = blocks  # the extra column is unpenalized
    failed = pooled_reml(lik, [first, broken], blocks_wide, rho)
    assert failed.score == np.inf


def _one_clock_counts(
    n_events: int, seed: int
) -> tuple[SessionData, list[PenaltyBlock]]:
    """Poisson counts over time since a stop began, with a flat truth.

    The mgcv comparison's stop bins (:func:`stop_bins`: 350 stops of
    lognormal duration, 15 ms bins over the first 4 s), the counts and exposures
    summed over bins at the same time (which leaves the likelihood unchanged
    up to a constant); a cubic P-spline with 15 basis functions over [0, 4].
    """
    rng = np.random.default_rng(seed)
    bins = stop_bins(rng)
    exposure, clock = bins["expo"].to_numpy(), bins["s"].to_numpy()
    y = rng.poisson(n_events / exposure.sum() * exposure).astype(float)
    _, cell = np.unique(bins["k"].to_numpy(), return_inverse=True)
    cell_exposure = np.bincount(cell, weights=exposure)
    cell_clock = np.bincount(cell, weights=clock * exposure) / cell_exposure
    design, penalty, _ = PSplineBasis(0.0, 4.0, 15).constrained(cell_clock)
    X, blocks = stack_smooths(np.ones(cell_clock.size), (design, penalty))
    data = SessionData(X, np.bincount(cell, weights=y), np.log(cell_exposure))
    return data, blocks


def test_gaussian_scale_is_profiled_not_given() -> None:
    lik, data, blocks = _session("gaussian", 1, seed=9)
    with pytest.raises(ValueError, match="profiled"):
        reml_and_derivatives(lik, data.X, data.y, 0.5, blocks, [0.0])


#: Largest difference from mgcv allowed per quantity (``agreement``): absolute
#: for the log penalty, edf, REML score and curves, relative for the 0/1
#: coefficient, its standard error and the scale. The fixtures agree to about
#: 2e-8 in the log penalty and edf, 1e-11 in the score and 6e-10 in the curves.
MGCV_TOLERANCE = {
    "log_penalty": 1e-6,
    "edf": 1e-6,
    "reml": 1e-8,
    "curve": 1e-7,
    "se_curve": 1e-7,
    "coef_rew": 1e-7,
    "se_rew": 1e-7,
    "scale": 1e-7,
}


@pytest.mark.parametrize("name", list(DATA_SETS))
def test_matches_mgcv_fixtures(name: str) -> None:
    """The shared fitter's REML fit equals mgcv's on the committed fixtures."""
    mgcv = json.loads((FIXTURE_DIR / f"{name}.json").read_text())
    frame = make_data(name)
    assert len(frame) == mgcv["n_rows"]
    assert frame["y"].sum() == pytest.approx(mgcv["y_sum"], rel=1e-12)

    ours = fit_ours(name, frame)
    differences = agreement(name, ours, mgcv)

    assert mgcv["converged"]
    assert not ours["in_null_space"].any()
    expected_keys = {"log_penalty", "edf", "reml", "curve", "se_curve"}
    if name.startswith("poisson"):
        expected_keys |= {"coef_rew", "se_rew"}
    if name == "gaussian_one_smooth":
        expected_keys |= {"scale"}
    assert set(differences) == expected_keys
    for key, value in differences.items():
        assert value < MGCV_TOLERANCE[key], f"{key}: {value:.2e}"


def test_the_coordinates_named_do_not_depend_on_the_basis() -> None:
    """Two bases of one space of combinations name the same coordinates: those
    with more than a tenth of their length in the space."""
    first = np.zeros((8, 2))
    first[[0, 1], 0] = 1.0
    first[[2, 3], 1] = 1.0
    first[4], first[5] = [0.13, 0.13], [0.13, -0.13]  # below a tenth in each vector
    first[6], first[7] = [0.04, 0.04], [0.04, -0.04]  # below a tenth in the space
    first /= np.linalg.norm(first, axis=0)
    turn = np.array([[1.0, -1.0], [1.0, 1.0]]) / np.sqrt(2)
    second = first @ turn  # coordinates 4 and 5 are now each in one vector
    for basis in (first, second):
        np.testing.assert_allclose(basis.T @ basis, np.eye(2), atol=1e-12)
    assert np.abs(first[[4, 5]]).max() < 0.1 < np.linalg.norm(first[4])
    np.testing.assert_array_equal(reml.named_coordinates(first), np.arange(6))
    np.testing.assert_array_equal(reml.named_coordinates(second), np.arange(6))


def _with_zero_column(data: SessionData, name: str | None = None) -> SessionData:
    """``data`` with an unpenalized column that is zero on every row, last."""
    X = np.column_stack([data.X, np.zeros(data.X.shape[0])])
    return SessionData(X, data.y, data.aux, name=name)


def test_an_inactive_penalized_column_is_refused() -> None:
    """The penalty identifies a smooth's columns: none may be inactive."""
    lik, data, blocks = _session("poisson", 1, seed=5)
    active = np.ones(data.X.shape[1], dtype=bool)
    active[blocks[0].columns[2]] = False
    with pytest.raises(ValueError, match=r"session 0.*column 3.*penalty"):
        pooled_reml(lik, [replace(data, active=active)], blocks, [0.0])


def test_a_penalty_that_is_not_symmetric_positive_semidefinite_is_refused() -> None:
    _, _, blocks = _session("poisson", 1, seed=1)
    S = blocks[0].S.copy()
    asymmetric = S.copy()
    asymmetric[0, 1] += 1e-3
    with pytest.raises(ValueError, match="not symmetric"):
        PenaltyBlock(blocks[0].columns, asymmetric)
    with pytest.raises(ValueError, match="not positive semidefinite"):
        PenaltyBlock(blocks[0].columns, S - 0.01 * np.eye(S.shape[0]))
    # Rounding is not refused.
    PenaltyBlock(blocks[0].columns, S + 1e-15 * np.triu(np.ones_like(S), 1))


def _content_session(
    seed: int, n_events: int = 140, n_arms: int = 6, by_the_clock: bool = False
) -> tuple[SessionData, list[PenaltyBlock]]:
    """A grouped-softmax session of the content model's shape.

    Each event has ``n_arms`` candidate rows and one 0/1 response; a cubic
    P-spline of a clock in [0, 5] (10 basis functions, 9 after the
    sum-to-zero constraint) with a linear truth of slope -1.2, so the fit at
    a strong penalty has null-space coefficients of several units, and two
    unpenalized 0/1 role columns (the first row of each event; one other row).
    ``by_the_clock``: each event's response is on its row of smallest clock,
    which the smooth's unpenalized line separates.
    """
    rng = np.random.default_rng(seed)
    n_rows = n_events * n_arms
    x = rng.uniform(0.0, 5.0, n_rows)
    design, penalty, _ = PSplineBasis(0.0, 5.0, 10).constrained(x)
    role = np.zeros((n_rows, 2))
    first = np.arange(n_events) * n_arms
    role[first, 0] = 1.0
    role[first + 1 + rng.integers(0, n_arms - 1, n_events), 1] = 1.0
    X = np.column_stack([design, role])
    eta = -1.2 * x + role @ np.array([1.0, -0.5])
    weight = np.exp(eta).reshape(n_events, n_arms)
    p = weight / weight.sum(axis=1, keepdims=True)
    y = np.zeros((n_events, n_arms))
    y[np.arange(n_events), [rng.choice(n_arms, p=row) for row in p]] = 1.0
    if by_the_clock:
        y = np.zeros((n_events, n_arms))
        y[np.arange(n_events), np.argmin(x.reshape(n_events, n_arms), axis=1)] = 1.0
    groups = np.repeat(np.arange(n_events), n_arms)
    blocks = [PenaltyBlock(np.arange(9), penalty)]
    return SessionData(X, y.ravel(), groups), blocks


def test_inner_fits_converge_at_strong_penalties() -> None:
    """At log penalties 15 to 20 every inner fit converges, and at 20 the fit
    is the fit in the penalty's null space (the smooth a straight line) to
    1e-6 in the linear predictor; the difference is of order exp(-20).

    Computed with the penalty matrix as given, ``b' S b`` loses
    ``eps |S| |b|^2`` to rounding, more than the gain of the last Newton steps,
    and some of these fits stopped as "step halving failed"."""
    for seed in range(10):
        data, blocks = _content_session(seed)
        for rho in np.arange(15.0, 21.0):
            pooled = pooled_reml(GroupedSoftmax(), [data], blocks, [rho])
            assert np.isfinite(pooled.score), (seed, rho, pooled.failed_status)
        strong = pooled.sessions[0].fit
        null = blocks[0].null_space
        X_null = np.column_stack([data.X[:, :9] @ null, data.X[:, 9:]])
        p = X_null.shape[1]
        line = penalized_newton(
            GroupedSoftmax(),
            X_null,
            data.y,
            data.aux,
            np.zeros((p, p)),
            np.zeros(p),
        )
        assert line.converged
        np.testing.assert_allclose(
            data.X @ strong.beta, X_null @ line.beta, rtol=0, atol=1e-6
        )


def _with_arm_columns(
    data: SessionData, seed: int, separated: bool, n_arms: int = 6
) -> SessionData:
    """``data`` (a :func:`_content_session`) with two unpenalized 0/1 columns
    on the second and third rows of events, an arm and a role.

    Separated: the arm marks the second row of the first 40 events, never
    chosen (a chosen second row is moved to the first), and the third row of
    the next 40, the role marks those same third rows. Each column has the
    response on part of its rows, so a rule on one column at a time passes
    both; the direction "arm down, role up" lowers only rows never chosen,
    and the likelihood has no finite maximum along it.
    """
    rng = np.random.default_rng(seed)
    n_events = data.X.shape[0] // n_arms
    y = data.y.reshape(n_events, n_arms).copy()
    arm = np.zeros((n_events, n_arms))
    role = np.zeros((n_events, n_arms))
    if separated:
        y[:40, 0] += y[:40, 1]
        y[:40, 1] = 0.0
        arm[:40, 1] = 1.0
        arm[40:80, 2] = 1.0
        role[40:80, 2] = 1.0
    else:
        arm[rng.uniform(size=n_events) < 0.5, 2] = 1.0
        role[rng.uniform(size=n_events) < 0.3, 2] = 1.0
    X = np.column_stack([data.X, arm.ravel(), role.ravel()])
    return SessionData(X, y.ravel(), data.aux, name=f"s{seed}")


def _rate_session_with_levels(
    seed: int, empty_reference: bool
) -> tuple[SessionData, np.ndarray]:
    """A Poisson session of 40 visits of 30 bins: an intercept, two level
    columns (the reference level is the first 10 visits), a slope and a
    P-spline of 7 columns. ``empty_reference``: no event on the reference
    level's rows, so the fit has no finite maximum along the intercept."""
    rng = np.random.default_rng(seed)
    visit = np.repeat(np.arange(40), 30)
    level = np.where(visit < 10, 0, np.where(visit < 25, 1, 2))
    x = rng.normal(size=40)[visit]
    t = np.tile(np.arange(30) * 0.1, 40)
    count = rng.poisson(0.2, visit.size).astype(float)
    if empty_reference:
        count[level == 0] = 0.0
    smooth = PSplineBasis(0.0, 3.0, 8).constrained(t)
    X = np.column_stack([np.ones(visit.size), level == 1, level == 2, x, smooth.design])
    offset = np.full(visit.size, np.log(0.1))
    return SessionData(X, count, offset, name=f"s{seed}"), smooth.penalty


def _two_smooth_session(seed: int) -> tuple[SessionData, list[PenaltyBlock]]:
    """:func:`_content_session` with a second smooth: a P-spline of a share in
    [0, 1] (8 basis functions, 7 after the constraint) with no effect."""
    data, blocks = _content_session(seed)
    rng = np.random.default_rng(1000 + seed)
    share = rng.uniform(0.0, 1.0, data.X.shape[0])
    design, penalty = _smooth(share, n_basis=8)
    X = np.column_stack([data.X[:, :9], design, data.X[:, 9:]])
    second = PenaltyBlock(np.arange(9, 16), penalty)
    return SessionData(X, data.y, data.aux), [*blocks, second]


def _stack(parts: list[SessionData], n_shared: int = 9) -> SessionData:
    """Sessions stacked into one: their first ``n_shared`` columns shared (the
    smooth), the rest one set per session (zero on the other sessions' rows),
    the group ids made consecutive."""
    n_own = parts[0].X.shape[1] - n_shared
    n_rows = sum(part.X.shape[0] for part in parts)
    X = np.zeros((n_rows, n_shared + n_own * len(parts)))
    groups, row, offset = [], 0, 0
    for k, part in enumerate(parts):
        rows = slice(row, row + part.X.shape[0])
        X[rows, :n_shared] = part.X[:, :n_shared]
        X[rows, n_shared + k * n_own : n_shared + (k + 1) * n_own] = part.X[
            :, n_shared:
        ]
        groups.append(part.aux + offset)
        row += part.X.shape[0]
        offset = groups[-1][-1] + 1
    y = np.concatenate([part.y for part in parts])
    return SessionData(X, y, np.concatenate(groups))


@pytest.mark.parametrize("rho", [0.0, 6.0, 20.0])
def test_a_separation_by_a_smooths_line_is_named_as_its_null_space(rho: float) -> None:
    """A 0/1 outcome that is a step in ``x`` beside a P-spline of ``x``: the
    smooth's unpenalized straight line separates it at every penalty. Each
    step is cut to the step cap, so the fit runs out of steps; it is reported
    as no finite maximum, running away along the block's null space and the
    intercept, which says that the smooth's own line is in the direction."""
    rng = np.random.default_rng(0)
    x = rng.uniform(0.0, 4.0, 300)
    design, penalty, _ = PSplineBasis(0.0, 4.0, 10).constrained(x)
    X, blocks = stack_smooths(np.ones(300), (design, penalty))
    y = (x > 2.0).astype(float)
    with np.errstate(over="ignore"):
        score = reml_and_derivatives(Bernoulli(), X, y, None, blocks, [rho])
    assert score.fit.status == NO_FINITE_MAXIMUM
    assert set(score.running_away_directions) == {
        reml.FreeDirection(0, 0, True),
        reml.FreeDirection(None, 0, True),
    }


class _Quadratic:
    """A pooled score given by a formula, for the search alone."""

    def __init__(self, function) -> None:
        self.function = function

    def __call__(self, rho: np.ndarray, derivatives: bool) -> reml.PooledScore:
        score, gradient, hessian = self.function(np.asarray(rho, dtype=float))
        return reml.PooledScore(score, gradient, hessian, ())


def test_a_constant_gaussian_outcome_is_named() -> None:
    """A Gaussian outcome with no variance has no scale to profile: the error
    says the outcome is constant."""
    _, data, blocks = _session("gaussian", 1, seed=9)
    constant = replace(data, y=np.full(data.y.shape, 2.5), name="flat")
    with pytest.raises(ValueError, match=r"session 0 \(flat\).*outcome is constant"):
        pooled_reml(Gaussian(), [constant], blocks, [0.0])


@pytest.mark.parametrize("rho", [15.0, 17.5, 20.0])
def test_gradient_and_hessian_at_strong_penalties(rho: float) -> None:
    """At log penalties 15 to 20 the analytic gradient and Hessian of the
    two-smooth content score equal Richardson-extrapolated central
    differences of the score (steps 0.05 and 0.025, warm-started at the
    fit): the derivatives hold in the eigenbasis where the score is a
    shallow ``c exp(-rho)``."""
    data, blocks = _two_smooth_session(3)
    point = np.array([rho, rho - 2.0])
    at = _score(GroupedSoftmax(), data, blocks, point)
    warm = at.fit.beta

    def value(r: np.ndarray) -> float:
        return reml_and_derivatives(
            GroupedSoftmax(),
            data.X,
            data.y,
            data.aux,
            blocks,
            r,
            warm,
            derivatives=False,
        ).score

    def gradient(h: float) -> np.ndarray:
        return numeric_gradient(value, point, h)

    def hessian(h: float) -> np.ndarray:
        return numeric_hessian(value, point, h)

    extrapolated_gradient = (4 * gradient(0.025) - gradient(0.05)) / 3
    extrapolated_hessian = (4 * hessian(0.025) - hessian(0.05)) / 3
    np.testing.assert_allclose(
        at.gradient, extrapolated_gradient, rtol=1e-4, atol=1e-11
    )
    np.testing.assert_allclose(at.hessian, extrapolated_hessian, rtol=1e-3, atol=1e-10)
