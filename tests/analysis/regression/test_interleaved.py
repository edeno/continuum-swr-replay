"""The interleaved search of mgcv's ``bam`` pooled over many responses: its
answer alone against ``bam``, its working-model derivatives against finite
differences, and with the nested search after it against the nested search
alone."""

from __future__ import annotations

import json

import jax
import numpy as np
import pytest

from continuum_swr_replay.analysis.regression import (
    interleaved,
    response_start,
    runtime,
)
from continuum_swr_replay.analysis.regression.interleaved import (
    InterleavedControl,
    _working_reml,
)
from continuum_swr_replay.analysis.regression.likelihoods import Poisson
from continuum_swr_replay.analysis.regression.newton import NO_FINITE_MAXIMUM
from continuum_swr_replay.analysis.regression.penalty_search import (
    PenaltySearchNotConverged,
)
from continuum_swr_replay.analysis.regression.pspline import PSplineBasis
from continuum_swr_replay.analysis.regression.reml import (
    PenaltyBlock,
)
from continuum_swr_replay.analysis.regression.response_search import (
    select_response_penalties,
)
from continuum_swr_replay.analysis.regression.runtime import COMPILE_LOG, in_float64
from continuum_swr_replay.analysis.regression.validation.bam_comparison import (
    agreement,
    fit_interleaved,
)
from continuum_swr_replay.analysis.regression.validation.mgcv_data_sets import make_data
from scripts.checks.compare_interleaved_to_bam import VARIANTS, fixture_path
from tests.analysis.regression.test_responses import (
    N_OWN,
    _day,
    _own,
    _silent_in_epoch_1,
    _two_epochs,
)

# --- One response against bam ---------------------------------------------------

#: Largest difference from ``bam`` allowed (``agreement``: absolute for the log
#: penalty, edf and the linear predictor and its standard error, relative for
#: the 0/1 coefficient and its standard error). ``bam(discrete = TRUE)`` runs
#: the same iteration (``bgam.fitd``): at ``epsilon = 1e-10`` the answers
#: agree to about 5e-9 in the log penalty. ``discrete = FALSE`` fits by
#: ``bgam.fit``, whose ``fast.REML.fit`` stops each working-model search at a
#: gradient of ``sqrt(eps)`` times the score's size: its fixed point is
#: reached to about 1e-6 in the log penalty, whatever ``epsilon``; and at
#: ``epsilon = 1e-7`` both iterations stop at their own distance from it.
BAM_TOLERANCE = {
    "exact": {
        "log_penalty": 5e-8,
        "edf": 5e-8,
        "eta": 5e-9,
        "se_eta": 5e-9,
        "coef_rew": 1e-9,
        "se_rew": 1e-9,
    },
    "loose": {
        "log_penalty": 5e-6,
        "edf": 5e-6,
        "eta": 5e-7,
        "se_eta": 5e-7,
        "coef_rew": 2e-7,
        "se_rew": 2e-8,
    },
}


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_the_answer_alone_is_bams(variant: str) -> None:
    """One response, no own block: the interleaved answer alone equals
    ``bam(method = "fREML")``'s on the committed fixtures."""
    name, epsilon, discrete = VARIANTS[variant]
    bam = json.loads(fixture_path(variant).read_text())
    frame = make_data(name)
    assert len(frame) == bam["n_rows"]
    assert frame["y"].sum() == pytest.approx(bam["y_sum"], rel=1e-12)
    assert bam["converged"]

    ours = fit_interleaved(name, frame, epsilon)

    assert ours["stop"] == interleaved.CONVERGED_STOP
    tolerance = BAM_TOLERANCE["exact" if discrete and epsilon < 1e-9 else "loose"]
    for key, value in agreement(ours, bam).items():
        assert value < tolerance[key], f"{key}: {value:.2e}"


# --- The working model's derivatives ---------------------------------------------


@in_float64
def working_reml(
    H: np.ndarray,
    g: np.ndarray,
    beta: np.ndarray,
    units: np.ndarray,
    rho: np.ndarray,
    ranks: np.ndarray,
    extra: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """The working model's REML score summed over responses, its gradient
    and Hessian in ``rho``, and each response's solution, in a basis where
    every penalty is diagonal.

    Parameters
    ----------
    H : np.ndarray, shape (B, P, P)
        Each response's ``D_b' W_b D_b``.
    g : np.ndarray, shape (B, P)
        Each response's score ``D_b' (y_b - mu_b)`` at ``beta``.
    beta : np.ndarray, shape (B, P)
        The coefficients ``H`` and ``g`` were formed at.
    units : np.ndarray, shape (m, P)
        Each penalty's diagonal at unit strength (zero off its block).
    rho : np.ndarray, shape (m,)
    ranks : np.ndarray, shape (m,)
        Each penalty's rank.
    extra : np.ndarray or None, shape (B, P)
        1 at each response's inactive columns.

    Returns
    -------
    score : float
        ``sum_b V_b(rho)``, up to a constant in ``rho``.
    gradient : np.ndarray, shape (m,)
    hessian : np.ndarray, shape (m, m)
    solution : np.ndarray, shape (B, P)
        Each ``(H_b + S)^-1 (H_b beta_b + g_b)``.
    """
    B, P = beta.shape
    m = units.shape[0]
    extra = np.zeros((B, P)) if extra is None else np.asarray(extra, dtype=float)
    masks = (units != 0).astype(float)
    bw, _, score, gradient, hessian, _, _ = jax.device_get(
        _working_reml(
            np.asarray(H, dtype=float),
            np.asarray(g, dtype=float),
            np.asarray(beta, dtype=float),
            extra,
            np.asarray(units, dtype=float),
            np.asarray(rho, dtype=float),
            np.asarray(ranks, dtype=float),
            masks,
            np.zeros(m),
            np.ones(B),
        )
    )
    return float(score), np.asarray(gradient), np.asarray(hessian), np.asarray(bw)


# ---------------------------------------------------------------------------
# The host loop.


def _small_case(seed: int = 3):
    """Two responses of five coefficients: column 0 unpenalized, a block of
    rank one on columns 1-2 and a block of rank two on columns 3-4."""
    rng = np.random.default_rng(seed)
    B, P = 2, 5
    M = rng.normal(size=(B, P, 8))
    H = M @ np.swapaxes(M, 1, 2) + 0.1 * np.eye(P)
    g = rng.normal(size=(B, P))
    beta = rng.normal(size=(B, P))
    units = np.zeros((2, P))
    units[0, 1:3] = [0.0, 1.5]
    units[1, 3:5] = [0.7, 2.0]
    ranks = np.array([1.0, 2.0])
    return H, g, beta, units, ranks


def test_the_working_gradient_and_hessian_are_the_scores_derivatives() -> None:
    """The pooled working-model gradient and Hessian equal central finite
    differences of its score and gradient; a 1 % error in a trace term is
    larger than the tolerance."""
    H, g, beta, units, ranks = _small_case()
    rho = np.array([0.4, -0.3])
    h = 1e-5
    score, gradient, hessian, _ = working_reml(H, g, beta, units, rho, ranks)
    fd_gradient, fd_hessian = np.zeros(2), np.zeros((2, 2))
    for j in range(2):
        e = np.zeros(2)
        e[j] = h
        up = working_reml(H, g, beta, units, rho + e, ranks)
        down = working_reml(H, g, beta, units, rho - e, ranks)
        fd_gradient[j] = (up[0] - down[0]) / (2 * h)
        fd_hessian[:, j] = (up[1] - down[1]) / (2 * h)
    tol = 1e-8
    np.testing.assert_allclose(gradient, fd_gradient, rtol=0, atol=tol)
    np.testing.assert_allclose(hessian, fd_hessian, rtol=0, atol=tol)
    np.testing.assert_allclose(hessian, hessian.T, rtol=0, atol=1e-14)

    # the trace terms the test must see: tr(A^-1 S_j) / 2 in the gradient and
    # tr(A^-1 S_j A^-1 S_k) / 2 in the Hessian, each summed over responses
    s_j = np.exp(rho)[:, None] * units
    inverse = np.linalg.inv(H + np.diag(s_j.sum(axis=0))[None])
    trace = 0.5 * np.einsum("bpp,jp->j", inverse, s_j)
    trace_product = 0.5 * np.einsum("jp,bpq,kq,bqp->jk", s_j, inverse, s_j, inverse)
    assert 0.01 * np.min(np.abs(trace)) > 100 * tol
    assert 0.01 * np.min(np.abs(trace_product)) > 100 * tol


def test_an_inactive_column_is_held_out_of_the_working_model() -> None:
    """A response with an inactive column (zero in ``H`` and ``g``, the
    identity in ``A``): its solution is zero there and the score, gradient and
    Hessian are those of the response without the column."""
    H, g, beta, units, ranks = _small_case()
    rho = np.array([0.4, -0.3])
    extra = np.zeros_like(beta)
    extra[1, 0] = 1.0
    H_masked, g_masked, beta_masked = H.copy(), g.copy(), beta.copy()
    H_masked[1, 0, :], H_masked[1, :, 0], g_masked[1, 0], beta_masked[1, 0] = 0, 0, 0, 0
    score, gradient, hessian, solution = working_reml(
        H_masked, g_masked, beta_masked, units, rho, ranks, extra
    )
    # the same response without column 0
    keep = np.arange(1, 5)
    first = working_reml(H[:1], g[:1], beta[:1], units, rho, ranks)
    second = working_reml(
        H[1:][:, keep][:, :, keep],
        g[1:][:, keep],
        beta[1:][:, keep],
        units[:, keep],
        rho,
        ranks,
    )
    assert solution[1, 0] == 0.0
    np.testing.assert_allclose(solution[1, keep], second[3][0], rtol=1e-12)
    assert score == pytest.approx(first[0] + second[0], rel=1e-12)
    np.testing.assert_allclose(gradient, first[1] + second[1], rtol=1e-12)
    np.testing.assert_allclose(hessian, first[2] + second[2], rtol=1e-10)


# --- Pooled over several responses -------------------------------------------------


def _assert_same_optimum(ours, nested) -> None:
    """The same statuses, choice, null-space state, log penalties (within
    1e-6 off the null space) and coefficients (within 1e-6 of the largest)."""
    assert ours.responses.status == nested.responses.status
    np.testing.assert_array_equal(ours.in_choice, nested.in_choice)
    np.testing.assert_array_equal(ours.set_aside, nested.set_aside)
    np.testing.assert_array_equal(ours.in_null_space, nested.in_null_space)
    off = ~nested.in_null_space
    np.testing.assert_allclose(ours.rho[off], nested.rho[off], rtol=0, atol=1e-6)
    beta, reference = ours.responses.beta, nested.responses.beta
    np.testing.assert_array_equal(np.isnan(beta), np.isnan(reference))
    scale = np.nanmax(np.abs(reference))
    np.testing.assert_allclose(
        np.nan_to_num(beta), np.nan_to_num(reference), rtol=0, atol=1e-6 * scale
    )


def _null_space_day(seed: int, n_rows: int = 1200, n_responses: int = 5):
    """An intercept and smooths of ``x`` and ``t`` (as ``_day``), Poisson
    counts with the planted curve of ``x`` and no effect of ``t``: the smooth
    of ``t``'s best fit is its null space (a straight line, here flat)."""
    rng = np.random.default_rng(seed)
    x, t = rng.uniform(0.0, 1.0, n_rows), rng.uniform(0.0, 1.0, n_rows)
    sx = PSplineBasis(0.0, 1.0, 8).constrained(x)
    st = PSplineBasis(0.0, 1.0, 8).constrained(t)
    X = np.column_stack([np.ones(n_rows), sx.design, st.design])
    k = sx.design.shape[1]
    blocks = [
        PenaltyBlock(np.arange(1, 1 + k), sx.penalty),
        PenaltyBlock(np.arange(1 + k, X.shape[1]), st.penalty),
    ]
    offset = np.full(n_rows, np.log(0.4))
    eta = rng.normal(0.0, 0.3, n_responses)[:, None] + 0.8 * np.sin(2 * np.pi * x)
    Y = rng.poisson(np.exp(eta + offset)).astype(float)
    return X, Y, offset, blocks


CASES = ("no own block", "own block", "held and started", "set aside", "inactive")


def _case(name: str):
    """The arguments of ``select_response_penalties`` for case ``name``."""
    if name == "no own block":
        X, Y, offset, blocks, _ = _day(4, own=False)
        return (X, Y, offset, blocks), {"response_chunk": 3, "row_chunk": 512}
    if name in ("own block", "held and started", "set aside"):
        X, Y, offset, blocks, Z = _day(3)
        kwargs = {"own_block": _own(Z), "n_own": N_OWN, "response_chunk": 3}
        if name == "held and started":
            kwargs |= {"held": {1: 3.0}, "start": [4.0, 3.0, 2.0]}
        if name == "set aside":
            Y = Y.copy()
            Y[2] = 0.0
        return (X, Y, offset, blocks), kwargs
    X, Y, offset, blocks, Z, epoch = _two_epochs(18)
    inactive = _silent_in_epoch_1(Y.shape[0], epoch, X.shape[1])
    return (X, Y, offset, blocks), {
        "own_block": _own(Z),
        "n_own": N_OWN,
        "inactive": inactive,
    }


@pytest.mark.parametrize("name", CASES)
def test_with_the_finish_it_is_the_nested_search(name: str) -> None:
    """The interleaved search with the nested search after it ends at the
    nested search's optimum from mgcv's start (or the case's start)."""
    args, kwargs = _case(name)
    kwargs.setdefault("start", response_start.INITIAL_START)
    nested = select_response_penalties(Poisson(), *args, **kwargs)
    ours = select_response_penalties(
        Poisson(), *args, search=response_start.INTERLEAVED_SEARCH, **kwargs
    )
    record = ours.interleaved

    _assert_same_optimum(ours, nested)
    assert nested.interleaved is None
    assert record.converged and record.finished and record.fallback is None
    assert record.n_iterations > 2
    assert 0 < record.n_exact_evaluations
    if name == "set aside":
        np.testing.assert_array_equal(ours.set_aside, [2])
        assert ours.responses.status[2] == NO_FINITE_MAXIMUM
    if name == "held and started":
        assert ours.rho[1] == 3.0
        assert np.all(record.rho_history[:, 1] == 3.0)


def test_a_curve_in_its_null_space_is_left_there() -> None:
    """A smooth with no effect: its direction leaves the iteration once its
    edf is that of its null space, and the finish ends in the nested search's
    state (the curve a straight line)."""
    X, Y, offset, blocks = _null_space_day(2)
    kwargs = {"start": response_start.INITIAL_START}
    nested = select_response_penalties(Poisson(), X, Y, offset, blocks, **kwargs)
    ours = select_response_penalties(
        Poisson(), X, Y, offset, blocks, search="interleaved", **kwargs
    )
    alone = select_response_penalties(
        Poisson(), X, Y, offset, blocks, search="interleaved", finish=False, **kwargs
    )

    np.testing.assert_array_equal(nested.in_null_space, [False, True])
    _assert_same_optimum(ours, nested)
    np.testing.assert_array_equal(alone.in_null_space, [False, True])


def test_duplicating_every_response_leaves_the_answer_unchanged() -> None:
    X, Y, offset, blocks, Z = _day(5)
    kwargs = {
        "n_own": N_OWN,
        "search": "interleaved",
        "finish": False,
        "start": response_start.INITIAL_START,
    }
    once = select_response_penalties(
        Poisson(), X, Y, offset, blocks, own_block=_own(Z), **kwargs
    )
    twice = select_response_penalties(
        Poisson(),
        X,
        np.concatenate([Y, Y]),
        offset,
        blocks,
        own_block=_own(np.concatenate([Z, Z])),
        **kwargs,
    )

    assert twice.interleaved.n_iterations == once.interleaved.n_iterations
    np.testing.assert_allclose(twice.rho, once.rho, rtol=0, atol=1e-9)
    scale = np.max(np.abs(once.responses.beta))
    np.testing.assert_allclose(
        twice.responses.beta,
        np.concatenate([once.responses.beta] * 2),
        atol=1e-9 * scale,
    )


def test_an_iteration_that_stops_falls_back_to_the_reference_and_says_so() -> None:
    """An iteration limit too low to converge: the nested search starts where
    it starts without the iteration (the same optimum), and the record says
    why; the answer alone raises."""
    X, Y, offset, blocks, Z = _day(3)
    kwargs = {
        "own_block": _own(Z),
        "n_own": N_OWN,
        "start": response_start.INITIAL_START,
    }
    control = InterleavedControl(max_iterations=2)
    nested = select_response_penalties(Poisson(), X, Y, offset, blocks, **kwargs)
    ours = select_response_penalties(
        Poisson(), X, Y, offset, blocks, search="interleaved", control=control, **kwargs
    )

    record = ours.interleaved
    assert record.stop == interleaved.ITERATION_LIMIT_STOP
    assert not record.finished
    assert "reference" in record.fallback and record.stop in record.fallback
    np.testing.assert_allclose(ours.rho, nested.rho, rtol=0, atol=1e-12)
    assert ours.n_outer_steps == nested.n_outer_steps
    with pytest.raises(PenaltySearchNotConverged, match="iteration limit"):
        select_response_penalties(
            Poisson(),
            X,
            Y,
            offset,
            blocks,
            search="interleaved",
            finish=False,
            control=control,
            **kwargs,
        )


def test_the_kernels_compile_once_whatever_the_iterations(monkeypatch) -> None:
    """The iteration's two kernels are traced once for a chunk shape, not
    once per iteration or per halving. The fitter's own clear of JAX's caches
    (``runtime.LIVE_PROGRAM_LIMIT``, counted over the whole process) is off
    here: after enough earlier tests it fired at the second fit's entry and
    that fit traced both kernels again."""
    monkeypatch.setattr(runtime, "LIVE_PROGRAM_LIMIT", 10**9)  # no clear here
    X, Y, offset, blocks, Z = _day(3)
    kwargs = {
        "own_block": _own(Z),
        "n_own": N_OWN,
        "response_chunk": 3,
        "search": "interleaved",
        "finish": False,
        "start": response_start.INITIAL_START,
    }
    jax.clear_caches()
    COMPILE_LOG.clear()
    loose = select_response_penalties(
        Poisson(), X, Y, offset, blocks, control=InterleavedControl(1e-4), **kwargs
    )
    first = {
        k: COMPILE_LOG.count(k)
        for k in ("coefficient_step_and_row_pass", "_working_reml")
    }
    tight = select_response_penalties(
        Poisson(), X, Y, offset, blocks, control=InterleavedControl(1e-12), **kwargs
    )

    assert tight.interleaved.n_iterations > loose.interleaved.n_iterations
    assert first == {"coefficient_step_and_row_pass": 1, "_working_reml": 1}
    assert {k: COMPILE_LOG.count(k) for k in first} == first


def test_an_unknown_search_is_refused() -> None:
    X, Y, offset, blocks, _ = _day(4, own=False)
    with pytest.raises(ValueError, match="search must be"):
        select_response_penalties(Poisson(), X, Y, offset, blocks, search="bam")
