"""The interleaved search of mgcv's ``bam`` (``bgam.fitd`` with
``Sl.fitChol``), pooled over many responses on one design.

:func:`.responses.select_response_penalties` with ``search="interleaved"``
runs it. Each iteration makes ONE pass over the rows: at each response's
current coefficients it forms ``H_b = D_b' W_b D_b`` and the score ``g_b``
(``D_b = [X | Z_b]``; :func:`.responses._information_and_score`, the pass a
Newton iteration makes). From those small matrices alone, with
``f_b = H_b beta_b + g_b`` (``D_b' W_b z_b``, ``z_b`` the working response
without the offset), it then gives each response's coefficients
``(H_b + S)^-1 f_b`` at the current log penalties, the gradient and Hessian
of the working model's REML score (the dispersion 1) summed over the
responses, and one Newton step of the log penalties. The working-model score
of response ``b`` is, up to a constant,

    V_b(rho) = (-f_b' b_b(rho) + log|H_b + S(rho)| - log|S(rho)|_+) / 2,

with ``b_b(rho) = (H_b + S)^-1 f_b`` and ``S(rho) = sum_j exp(rho_j) S_j``;
the weights do not move with ``rho`` in it (they do in the Laplace score of
:mod:`.reml`, which the nested search maximizes), so the fixed point of the
iteration is near the Laplace REML optimum, not at it.

The fits are in the penalties' eigenbasis (the basis
``select_response_penalties`` fits in), where every penalty is diagonal: with
``s_j = exp(rho_j) diag(S_j)``, ``A = H + diag(sum_j s_j)``,

    dV/drho_j = (tr(A^-1 S_j) - r_j + b' S_j b) / 2,
    d2V/drho_j drho_k = (delta_jk [tr(A^-1 S_j) + b' S_j b]
                         - s_j' (A^-1 o A^-1) s_k - 2 (s_j o b)' A^-1 (s_k o b)) / 2,

``r_j`` the rank of ``S_j`` (``d log|S|_+ / drho_j``, the blocks being
disjoint) and ``o`` the elementwise product. ``A`` is factored by Cholesky,
as every fit of the fitter factors it (``newton``, ``reml``): a response
whose ``A`` is not positive definite stops the iteration, where
``Sl.fitChol`` would drop the columns its pivoted Cholesky finds rank
deficient. The screen before the iteration refuses a design that is not
identified, so ``A`` is positive definite at every positive penalty.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import jax.scipy.linalg
import jax.scipy.special
import numpy as np

from .constants import LOG_PENALTY_BOUNDS, NULL_SPACE_EDF_TOL
from .likelihoods import Poisson
from .newton import CONVERGED, NewtonFit, _factored
from .reml import (
    PenaltySearchNotConverged,
    RemlScore,
    _log_pdet,
    _penalty_stack,
    _summed,
)
from .responses import (
    PooledResponseFit,
    _information_and_score,
    _linear_predictor,
    _pooled_result,
    _Responses,
    _summaries,
)
from .runtime import float64_kernel, in_float64

__all__ = [
    "CONVERGED_STOP",
    "FAILED_STOP",
    "ITERATION_LIMIT_STOP",
    "NO_PROGRESS_STOP",
    "InterleavedControl",
    "InterleavedSearch",
    "interleaved_search",
    "working_reml",
]

#: ``InterleavedSearch.stop``: every response's penalized deviance changed by
#: less than ``epsilon`` relative.
CONVERGED_STOP = "converged"
#: ``max_iterations`` iterations without converging.
ITERATION_LIMIT_STOP = "iteration limit"
#: ``stall_iterations`` iterations in a row without a new smallest relative
#: change of the deviance (the iteration cycles or stalls).
NO_PROGRESS_STOP = "no progress"
#: A penalized deviance or working score that is not finite, or an ``A`` that
#: is not positive definite.
FAILED_STOP = "failed"

#: The coefficient halvings of one iteration (``bgam.fitd``: 30).
COEFFICIENT_HALVINGS = 30
#: The halving rule of the log penalties' step (``bgam.fitd``): the step
#: proposed in the last iteration is halved while ``grad . step`` exceeds this
#: share of the penalized deviance.
STEP_HALVING_SHARE = 1e-7
#: The pooled iteration as the one running iteration of :func:`_stopped`.
_POOLED_RUNNING = np.ones(1, dtype=bool)


@dataclass(frozen=True)
class InterleavedControl:
    """The interleaved iteration's settings.

    Attributes
    ----------
    epsilon : float
        Converged when, after the second iteration, every response's
        penalized deviance changed by less than ``epsilon (0.1 + |dev|)``
        (``gam.control``'s ``epsilon``, 1e-7).
    max_iterations : int
        ``gam.control``'s ``maxit``, 200.
    stall_iterations : int
        Stop when the largest relative change of the responses' deviances
        has not reached a new low for this many iterations in a row.
    max_step : float
        The cap on the largest element of a step of the log penalties
        (``Sl.fitChol``: 4).
    """

    epsilon: float = 1e-7
    max_iterations: int = 200
    stall_iterations: int = 10
    max_step: float = 4.0


@dataclass(frozen=True)
class InterleavedSearch:
    """The record of one interleaved iteration.

    Attributes
    ----------
    stop : str
        :data:`CONVERGED_STOP`, :data:`ITERATION_LIMIT_STOP`,
        :data:`NO_PROGRESS_STOP` or :data:`FAILED_STOP`.
    reason : str or None
        Why it stopped, in words, for a stop other than converged.
    rho : np.ndarray, shape (m,)
        The log penalties where it stopped (the held ones as given).
    n_iterations : int
        Iterations made.
    n_passes : int
        Passes over the rows: one weighted Gram and score per iteration
        (each pass also forms the linear predictor at two coefficient
        vectors, a product of the design by a vector).
    deviance : np.ndarray, shape (n_iterations,)
        The penalized deviance summed over the responses, at each
        iteration's coefficients and log penalties.
    relative_change : np.ndarray, shape (n_iterations,)
        The largest over the responses of ``|dev - dev_old| / (0.1 + |dev|)``
        (inf at the first iteration).
    rho_history : np.ndarray, shape (n_iterations, m)
        The log penalties at each iteration.
    n_step_halvings : int
        Halvings of the log penalties' step.
    n_coefficient_halvings : int
        Halvings of the responses' coefficient steps, summed.
    finished : bool
        True when the nested search ran from its answer.
    n_exact_evaluations : int
        Pooled Laplace evaluations of the nested search after it (from its
        answer, or from the reference after a fallback); 0 alone.
    fallback : str or None
        Why the nested search started at the reference log penalties instead
        of its answer; None when it did not.
    """

    stop: str
    reason: str | None
    rho: np.ndarray
    n_iterations: int
    n_passes: int
    deviance: np.ndarray
    relative_change: np.ndarray
    rho_history: np.ndarray
    n_step_halvings: int
    n_coefficient_halvings: int
    finished: bool = False
    n_exact_evaluations: int = 0
    fallback: str | None = None

    @property
    def converged(self) -> bool:
        """True when ``stop`` is :data:`CONVERGED_STOP`."""
        return self.stop == CONVERGED_STOP


# ---------------------------------------------------------------------------
# Kernels. Shapes as in ``responses``: ``X`` (n, p), ``Z`` (c, n, q), ``Y``
# (c, n); ``s`` the diagonal of the summed penalty, shape (P,); ``extra``
# (c, P) 1 at each response's inactive columns (or None).


@float64_kernel(static_argnames=("lik",))
def _saturated(lik, Y, weight):
    """Each response's saturated log-likelihood, shape ``(c,)``: the
    Poisson's ``sum w (y log y - y)``, the Bernoulli's 0."""
    W = jnp.broadcast_to(weight, Y.shape)
    if isinstance(lik, Poisson):
        return jnp.sum(W * (jax.scipy.special.xlogy(Y, Y) - Y), axis=1)
    return jnp.zeros(Y.shape[0])


@float64_kernel(static_argnames=("lik", "rows"))
def _pass(
    lik, X, Z, Y, aux, weight, s, extra, beta_old, loglik_old, beta_new, check, rows
):
    """The coefficient step of ``bgam.fitd`` and the pass over the rows.

    Each response moves from ``beta_old`` (its log-likelihood
    ``loglik_old``) toward ``beta_new``, halved up to
    :data:`COEFFICIENT_HALVINGS` times until its penalized objective
    ``-l + beta' S beta / 2`` (``S`` of diagonal ``s``, plus ``extra``) does
    not rise; a step no halving accepts is not taken. Without ``check`` the
    step is taken whole. Then its information and score at the accepted
    coefficients (one pass over the rows).

    Returns
    -------
    beta : (c, P); loglik, F : (c,), the log-likelihood and the penalized
    objective there; halvings : (c,); H : (c, P, P); g : (c, P)
    """
    eta_old = _linear_predictor(X, Z, beta_old)
    eta_new = _linear_predictor(X, Z, beta_new)
    s_c = s if extra is None else s + extra  # (P,) shared, (c, P) each response's
    shared = weight.ndim == 1

    def step_one(y, w, e0, e1, b0, b1, l0, s_b):
        F0 = -l0 + 0.5 * jnp.sum(s_b * b0 * b0)

        def untried(state):
            k, _, found = state
            return (k < COEFFICIENT_HALVINGS) & ~found

        def try_scale(state):
            k, scale, _ = state
            loglik = lik._jax_loglik(e0 + scale * (e1 - e0), y, aux, w)
            b = b0 + scale * (b1 - b0)
            F = -loglik + 0.5 * jnp.sum(s_b * b * b)
            found = jnp.isfinite(F) & (F <= F0)
            return k + 1, jnp.where(found, scale, 0.5 * scale), found

        k0 = jnp.where(check, 0, COEFFICIENT_HALVINGS)
        k, scale, found = jax.lax.while_loop(
            untried, try_scale, (k0, jnp.asarray(1.0, b0.dtype), ~check)
        )
        scale = jnp.where(found, scale, 0.0)
        halvings = jnp.where(check, k - k0 - found.astype(k.dtype), 0)
        eta = e0 + scale * (e1 - e0)
        beta = b0 + scale * (b1 - b0)
        loglik = lik._jax_loglik(eta, y, aux, w)
        F = -loglik + 0.5 * jnp.sum(s_b * beta * beta)
        return beta, eta, loglik, F, halvings

    beta, eta, loglik, F, halvings = jax.vmap(
        step_one,
        in_axes=(0, None if shared else 0, 0, 0, 0, 0, 0, 0 if s_c.ndim == 2 else None),
    )(Y, weight, eta_old, eta_new, beta_old, beta_new, loglik_old, s_c)
    del eta_old, eta_new
    H, g = _information_and_score(lik, X, Z, Y, aux, weight, extra, eta, rows)
    return beta, loglik, F, halvings, H, g


def _working_one(H, g, b, extra, s_j, ranks, rho, masks):
    """One response's working-model solution, REML score (up to a constant),
    gradient and Hessian in ``rho``, ``log|A|``, edf per block and whether
    ``A`` could be factored; ``s_j`` (m, P) the penalties' diagonals at
    ``rho``."""
    P = H.shape[0]
    A = H + jnp.diag(jnp.sum(s_j, axis=0) + extra)
    f = H @ b + g
    factor = jax.scipy.linalg.cho_factor(A, lower=True)
    ok = _factored(A, factor)
    bw = jax.scipy.linalg.cho_solve(factor, f)
    covariance = jax.scipy.linalg.cho_solve(factor, jnp.eye(P))
    covariance = 0.5 * (covariance + covariance.T)
    trace = s_j @ jnp.diagonal(covariance)
    sb = s_j * bw[None, :]
    b_S_b = sb @ bw
    gradient = 0.5 * (trace - ranks + b_S_b)
    second = s_j @ (covariance * covariance) @ s_j.T + 2.0 * (sb @ covariance @ sb.T)
    hessian = 0.5 * (jnp.diag(trace + b_S_b) - 0.5 * (second + second.T))
    log_det = 2.0 * jnp.sum(jnp.log(jnp.diagonal(factor[0])))
    score = 0.5 * (-(bw @ f) + log_det - ranks @ rho)
    edf = masks @ jnp.sum(covariance * H, axis=1)
    return bw, ok, score, gradient, hessian, log_det, edf


@float64_kernel
def _working_each(H, g, beta, extra, units, rho, ranks, masks):
    """:func:`_working_one` of each response of a chunk at its own log
    penalties ``rho`` (shape ``(c, m)``): the solutions (c, P), whether each
    ``A`` was factored (c,), the scores (c,), gradients (c, m), Hessians
    (c, m, m), ``log|A|`` (c,) and edf per block (c, m)."""
    s_j = jnp.exp(rho)[:, :, None] * units[None]
    return jax.vmap(_working_one, in_axes=(0, 0, 0, 0, 0, None, 0, None))(
        H, g, beta, extra, s_j, ranks, rho, masks
    )


@float64_kernel
def _working_reml(H, g, beta, extra, units, rho, ranks, masks, null_dim, count):
    """:func:`_working_one` of each response of a chunk, and the sums over
    its real responses (``count`` 1, shape ``(c,)``): the solutions (c, P),
    whether every ``A`` was factored, the pooled score, gradient (m,),
    Hessian (m, m) and ``log|A|``, and per block the largest excess of a
    real response's edf over the null space's dimension (m,). ``units`` (m,
    P) is each penalty's diagonal at unit strength."""
    s_j = jnp.exp(rho)[:, None] * units
    bw, ok, score, gradient, hessian, log_det, edf = jax.vmap(
        _working_one, in_axes=(0, 0, 0, 0, None, None, None, None)
    )(H, g, beta, extra, s_j, ranks, rho, masks)
    real = count > 0
    excess = jnp.max(
        jnp.where(real[:, None], edf - null_dim[None, :], -jnp.inf), axis=0
    )
    return (
        bw,
        jnp.all(ok | ~real),
        count @ score,
        count @ gradient,
        jnp.einsum("c,cjk->jk", count, hessian),
        count @ log_det,
        excess,
    )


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


def _step_one(gradient, hessian, tol, rho, movable, max_step):
    """``Sl.fitChol``'s step for one response (or the pooled sums): on the
    directions not converged (``|g_j| > tol`` or ``|H_jj| > tol``) among
    ``movable``, ``-H~^-1 g`` with the Hessian's eigenvalues made positive
    and floored at ``sqrt(eps)`` of the largest, its largest element capped
    at ``max_step``; a direction at a bound whose gradient points out of it
    is left out (held by the bound). Zero elsewhere. The directions left out
    enter the eigendecomposition as the identity, apart from the others."""
    lo, hi = LOG_PENALTY_BOUNDS
    at_bound = ((rho <= lo) & (gradient > 0)) | ((rho >= hi) & (gradient < 0))
    diag = jnp.abs(jnp.diagonal(hessian))
    use = movable & ~at_bound & ((jnp.abs(gradient) > tol) | (diag > tol))
    both = use[:, None] & use[None, :]
    H = jnp.where(both, hessian, jnp.eye(rho.shape[0]) * ~use[:, None])
    eigenvalues, vectors = jnp.linalg.eigh(H)
    on_use = (vectors**2).T @ use.astype(float) > 0.5
    eigenvalues = jnp.abs(eigenvalues)
    largest = jnp.max(jnp.where(on_use, eigenvalues, 0.0))
    eigenvalues = jnp.maximum(
        eigenvalues, largest * jnp.sqrt(jnp.finfo(jnp.float64).eps)
    )
    g = jnp.where(use, gradient, 0.0)
    step = -vectors @ ((vectors.T @ g) / eigenvalues)
    step = jnp.where(use, step, 0.0)
    biggest = jnp.max(jnp.abs(step))
    factor = jnp.where(biggest > max_step, max_step / jnp.maximum(biggest, 1e-300), 1.0)
    return step * factor


@float64_kernel
def _steps_each(gradient, hessian, tol, rho, movable, max_step):
    """:func:`_step_one` of each row: ``gradient`` (k, m), ``hessian``
    (k, m, m), ``tol`` (k,), ``rho`` and ``movable`` (k, m)."""
    return jax.vmap(_step_one, in_axes=(0, 0, 0, 0, 0, None))(
        gradient, hessian, tol, rho, movable, max_step
    )


def _relative_change(deviance: np.ndarray, deviance_old: np.ndarray) -> np.ndarray:
    """``|dev - dev_old| / (0.1 + |dev|)``, elementwise (``bgam.fitd``)."""
    return np.abs(deviance - deviance_old) / (0.1 + np.abs(deviance))


def _stopped(
    change: np.ndarray,
    iteration: int,
    best: np.ndarray,
    stalled: np.ndarray,
    running: np.ndarray,
    control: InterleavedControl,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Of the iterations ``running`` (bool, shape ``(k,)``), those that
    converged (a relative ``change`` below ``epsilon`` after the second
    iteration) and those that stalled (``stall_iterations`` iterations in a
    row without a new smallest change), and the smallest changes ``best``
    and stall counts ``stalled`` updated. Returns ``(converged, stuck, best,
    stalled)``."""
    converged = running & (iteration > 2) & (change < control.epsilon)
    stuck = np.zeros_like(running)
    if iteration > 2:
        going = running & ~converged
        better = going & (change < best)
        best = np.where(better, change, best)
        stalled = np.where(better, 0, stalled + going)
        stuck = going & (stalled >= control.stall_iterations)
    return converged, stuck, best, stalled


def _to_halve(gradient: np.ndarray, step: np.ndarray, deviance: Any) -> np.ndarray:
    """``bgam.fitd``'s halving rule of the log penalties' step: halve a step
    that moves while ``gradient . step`` exceeds :data:`STEP_HALVING_SHARE`
    of the penalized ``deviance``; ``gradient`` and ``step`` of shape
    ``(..., m)``."""
    moves = np.any(step != 0, axis=-1)
    slope = np.einsum("...m,...m->...", gradient, step)
    return moves & (slope > deviance * STEP_HALVING_SHARE)


@dataclass
class _ChunkState:
    """One chunk of responses during the iteration, its arrays on the
    device: the responses ``indices`` (the chunk filled to ``size`` with
    copies of its first), their accepted coefficients and log-likelihoods,
    the coefficients proposed for the next iteration, and the information
    and score at the accepted coefficients."""

    indices: np.ndarray
    count: np.ndarray
    extra: object
    lsat: np.ndarray
    beta: object
    loglik: object
    proposed: object
    H: object = None
    g: object = None
    F: np.ndarray = field(default_factory=lambda: np.zeros(0))


class _State:
    """The iteration's end: its log penalties, the responses' coefficients,
    and what the answer alone returns."""

    def __init__(
        self,
        o: _Responses,
        kept: np.ndarray,
        reference: np.ndarray,
        free: np.ndarray,
        chunks: list[_ChunkState],
        rho: np.ndarray,
        gradient: np.ndarray,
        record: InterleavedSearch,
    ) -> None:
        self.o, self.kept, self.reference, self.free = o, kept, reference, free
        self.chunks, self.rho, self.gradient, self.record = (
            chunks,
            rho,
            gradient,
            record,
        )

    @property
    def starts(self) -> np.ndarray:
        """Each response's coefficients in the choice, in ``kept`` order, in
        the fits' basis, shape ``(k, P)``."""
        return np.concatenate(
            [np.asarray(c.beta)[: c.indices.size] for c in self.chunks]
        )

    def result(self, set_aside: np.ndarray) -> PooledResponseFit:
        """The interleaved answer alone: every response in the choice at its
        coefficients, ``A = H + S`` with ``H`` at them, its covariance, edf
        and Laplace score; the set-aside responses fitted at ``rho``.

        Raises
        ------
        PenaltySearchNotConverged
            When the iteration did not converge.
        """
        record = self.record
        if not record.converged:
            raise PenaltySearchNotConverged(
                f"the interleaved iteration did not converge ({record.stop}: "
                f"{record.reason}), after {record.n_iterations} iterations; log "
                f"penalties {record.rho}"
            )
        o, rho = self.o, self.rho
        S = _summed(_penalty_stack(o.basis, rho, o.n_columns))
        log_pdet = np.float64(_log_pdet(o.basis, rho))
        scores: list[RemlScore] = []
        for c in self.chunks:
            k = c.indices.size
            extra = (
                np.zeros((c.count.size, o.n_columns)) if c.extra is None else c.extra
            )
            H, g, beta = (np.asarray(a) for a in (c.H, c.g, c.beta))
            loglik = np.asarray(c.loglik)
            A = H + S[None] + np.einsum("cp,pq->cpq", extra, np.eye(o.n_columns))
            n_null = o.n_null - extra.sum(axis=1)
            score, covariance, edf, edf_total = jax.device_get(
                _summaries(A, S, extra, beta, o.masks, loglik, log_pdet, n_null)
            )
            for i in range(k):
                gp = g[i] - (S + np.diag(extra[i])) @ beta[i]
                fit = NewtonFit(
                    beta[i].copy(),
                    A[i],
                    CONVERGED,
                    float(0.5 * gp @ covariance[i] @ gp),
                    record.n_iterations,
                    float(loglik[i]),
                )
                scores.append(
                    RemlScore(
                        float(score[i]),
                        None,
                        None,
                        fit,
                        1.0,
                        covariance=np.array(covariance[i]),
                        edf=np.array(edf[i]),
                        edf_total=float(edf_total[i]),
                    )
                )
        gradient = np.full(rho.size, np.nan)
        gradient[self.free] = self.gradient[self.free]
        return _pooled_result(
            o,
            self.free,
            self.kept,
            set_aside,
            self.reference,
            rho,
            scores,
            float(sum(s.score for s in scores)),
            gradient,
            np.nan,
            record.n_iterations,
            0,
            Counter(),
            np.zeros(0, dtype=int),
            record,
        )


def interleaved_search(
    o: _Responses,
    kept: np.ndarray,
    reference: np.ndarray,
    free: np.ndarray,
    screen_fits: Sequence[NewtonFit],
    control: InterleavedControl | None = None,
) -> tuple[InterleavedSearch, _State]:
    """The interleaved iteration of ``bgam.fitd`` pooled over the responses
    ``kept``, from the log penalties ``reference`` and each response's fit
    there (``screen_fits``, every response's, in the fits' basis).

    Each iteration:

    1. each response's coefficients move to those proposed by the last
       iteration, halved until its penalized objective at the current log
       penalties does not rise (``bgam.fitd``'s step control; the first
       iteration takes the screen's fits as they are);
    2. one pass over the rows gives each response's ``H_b`` and ``g_b`` at
       its accepted coefficients, and its penalized deviance
       ``2 (l_sat - l) + beta' S beta``;
    3. converged when, after the second iteration, every response's deviance
       changed by less than ``epsilon (0.1 + |dev|)``;
    4. the step proposed by the last iteration is applied to the log
       penalties (clipped to the bounds), and halved while the pooled
       working gradient there gives ``grad . step`` above
       :data:`STEP_HALVING_SHARE` of the pooled deviance (small matrices
       only); at the accepted log penalties each response's solution is the
       next proposal, and the pooled working gradient and Hessian give the
       next step (:func:`_step`), over the free blocks that are neither
       converged (``|g_j|`` and ``|H_jj|`` at most ``|crit| sqrt(eps)``, crit
       the pooled working REML criterion) nor in the penalty's null space in
       every response (edf within ``NULL_SPACE_EDF_TOL`` of it: the
       direction is dropped as mgcv drops a converged one).

    It stops without converging at ``max_iterations``, after
    ``stall_iterations`` iterations without a new smallest relative change
    (:data:`NO_PROGRESS_STOP`), or on a deviance or score that is not
    finite or an ``A`` that is not positive definite (:data:`FAILED_STOP`).

    Returns
    -------
    InterleavedSearch
        The record (``finished``, ``n_exact_evaluations`` and ``fallback``
        are filled by the caller).
    _State
        The end state: the starts for the nested search and the answer
        alone.
    """
    control = control or InterleavedControl()
    m, P = len(o.blocks), o.n_columns
    units, null_dim = o.units, o.null_dim
    ranks = np.asarray(o.ranks, dtype=float)
    movable = np.zeros(m, dtype=bool)
    movable[free] = True
    groups, size = o.chunks(kept)
    chunks: list[_ChunkState] = []
    for indices in groups:
        chunk = o.chunk_of(indices, size)
        k = indices.size
        beta0 = np.zeros((size, P))
        beta0[:k] = np.stack([screen_fits[b].beta for b in indices.tolist()])
        beta0[k:] = beta0[0]
        loglik0 = np.array([screen_fits[b].loglik for b in indices.tolist()])
        loglik0 = np.r_[loglik0, np.full(size - k, loglik0[0])]
        extra = chunk.extra
        beta0_device = jax.device_put(beta0)
        chunks.append(
            _ChunkState(
                indices=indices,
                count=(np.arange(size) < k).astype(float),
                extra=extra,
                lsat=np.asarray(_saturated(o.lik, chunk.Y, chunk.row_weight)),
                beta=beta0_device,
                loglik=jax.device_put(loglik0),
                proposed=beta0_device,
            )
        )
        del chunk
    rho = reference.astype(float).copy()
    step = np.zeros(m)
    lo, hi = LOG_PENALTY_BOUNDS
    deviances, changes, history = [], [], []
    deviance_old: np.ndarray | None = None
    crit: float | None = None
    best_change, stalled = np.full(1, np.inf), np.zeros(1, dtype=int)
    n_step_halvings = n_coefficient_halvings = 0
    stop, reason = ITERATION_LIMIT_STOP, f"{control.max_iterations} iterations"
    gradient = np.full(m, np.nan)
    n_iterations = 0

    def evaluate_small(trial: np.ndarray):
        totals = [0.0, np.zeros(m), np.zeros((m, m)), 0.0]
        excess = np.full(m, -np.inf)
        ok, solutions = True, []
        for c in chunks:
            extra = np.zeros((size, P)) if c.extra is None else c.extra
            bw, ok_c, score, grad, hess, log_det, exc = _working_reml(
                c.H, c.g, c.beta, extra, units, trial, ranks, o.masks, null_dim, c.count
            )
            solutions.append(bw)
            ok &= bool(ok_c)
            totals[0] += float(score)
            totals[1] += np.asarray(grad)
            totals[2] += np.asarray(hess)
            totals[3] += float(log_det)
            excess = np.maximum(excess, np.asarray(exc))
        return ok, totals, excess, solutions

    for iteration in range(1, control.max_iterations + 1):
        n_iterations = iteration
        s = units.T @ np.exp(rho)
        deviance = []
        for c in chunks:
            chunk = o.chunk_of(c.indices, size)
            beta, loglik, F, halvings, H, g = _pass(
                o.lik,
                o.X,
                chunk.Z,
                chunk.Y,
                o.aux_device,
                chunk.row_weight,
                s,
                c.extra,
                c.beta,
                c.loglik,
                c.proposed,
                np.bool_(iteration > 1),
                rows=o.rows,
            )
            del chunk
            c.beta, c.loglik, c.H, c.g = beta, loglik, H, g
            k = c.indices.size
            c.F = np.asarray(F)[:k]
            n_coefficient_halvings += int(np.sum(np.asarray(halvings)[:k]))
            deviance.append(2.0 * (c.lsat[:k] + c.F))
        deviance = np.concatenate(deviance)
        history.append(rho.copy())
        deviances.append(float(deviance.sum()))
        if not np.all(np.isfinite(deviance)):
            stop, reason = (
                FAILED_STOP,
                f"a penalized deviance not finite at iteration {iteration}",
            )
            changes.append(np.nan)
            break
        change = (
            np.inf
            if deviance_old is None
            else float(np.max(_relative_change(deviance, deviance_old)))
        )
        changes.append(change)
        deviance_old = deviance
        converged, stuck, best_change, stalled = _stopped(
            np.array([change]),
            iteration,
            best_change,
            stalled,
            _POOLED_RUNNING,
            control,
        )
        if converged[0]:
            stop, reason = CONVERGED_STOP, None
            break
        if stuck[0]:
            stop = NO_PROGRESS_STOP
            reason = (
                f"the largest relative change of the deviance, {change:.3g}, "
                f"had no new low for {int(stalled[0])} iterations (lowest "
                f"{float(best_change[0]):.3g}, epsilon {control.epsilon:g})"
            )
            break
        total = float(deviance.sum())
        if crit is None:
            crit = total
        tol = abs(crit) * np.sqrt(np.finfo(float).eps)
        while True:
            trial = np.clip(rho + step, lo, hi)
            ok, totals, excess, solutions = evaluate_small(trial)
            if (
                not ok
                or not np.isfinite(totals[0])
                or not np.all(np.isfinite(totals[1]))
            ):
                break
            if not _to_halve(totals[1], step, total):
                break
            step = 0.5 * step
            n_step_halvings += 1
        if not ok:
            stop, reason = (
                FAILED_STOP,
                (
                    f"A = H + S not positive definite in a response at iteration {iteration}"
                ),
            )
            break
        if not np.isfinite(totals[0]) or not np.all(np.isfinite(totals[1])):
            stop, reason = (
                FAILED_STOP,
                f"a working score not finite at iteration {iteration}",
            )
            break
        rho = trial
        gradient = totals[1]
        for c, bw in zip(chunks, solutions, strict=True):
            c.proposed = bw
        crit = 0.5 * (total + totals[3] - len(kept) * _log_pdet(o.basis, rho))
        in_null = excess <= NULL_SPACE_EDF_TOL
        step = np.asarray(
            _steps_each(
                totals[1][None],
                totals[2][None],
                np.array([tol]),
                rho[None],
                (movable & ~in_null)[None],
                control.max_step,
            )
        )[0]
    record = InterleavedSearch(
        stop=stop,
        reason=reason,
        rho=rho.copy(),
        n_iterations=n_iterations,
        n_passes=n_iterations,
        deviance=np.array(deviances),
        relative_change=np.array(changes),
        rho_history=np.array(history),
        n_step_halvings=n_step_halvings,
        n_coefficient_halvings=n_coefficient_halvings,
    )
    return record, _State(o, kept, reference, free, chunks, rho, gradient, record)
