"""Many responses on one shared design, each with its own coefficients, and a
pooled REML choice of the penalties over them, in float64.

Response ``b`` (a cell of a recording day) is fitted on the design
``D_b = [X | Z_b]``: ``X``, shape ``(n_rows, p)``, is shared by every response
(the session baselines, the curves, the kernels); ``Z_b``, shape
``(n_rows, q)``, is the response's own (its spike history), made by the
caller's ``own_block(indices)`` for a chunk of responses at a time, so that no
more than one chunk of own blocks is held at once. The penalty blocks are those
of :mod:`.reml`, over the ``P = p + q`` columns of ``D_b``: a block lies within
``X``'s columns (a shared block) or within ``Z``'s (an own block, columns
``p`` to ``P - 1``); every block has one log penalty for every response.

:func:`fit_responses` fits every response at given log penalties: the fit of
:func:`.newton.penalized_newton` on ``D_b`` with the summed penalty, by the
same host loop (``newton._fit``, every rule and status), with the covariance,
the edf per block and the REML score. :func:`select_response_penalties`
chooses one log penalty per block by REML pooled over the responses (the sum
of their Laplace scores), with the search of :func:`.reml.select_penalties`
(or of :func:`.reml.refine_penalties` from a start), run on the same functions
(``reml._grid_start``, ``reml._search``): the responses play the part of the
sessions. Each response keeps its own coefficients.

The rows are cut into chunks of ``row_chunk`` rows, summed in a
``lax.fori_loop``, and the responses into chunks of ``response_chunk``, fitted
as one batch; neither changes a result beyond rounding (the order of the sums).
The family is the Poisson or the Bernoulli (the diagonal families whose REML
score is the Laplace one); the profiled Gaussian and the grouped softmax are
refused.

**Peak memory on the device** (float64, 8 bytes; ``n`` the padded rows, ``c``
the responses of a chunk, ``r`` the rows of a row chunk, ``m`` the blocks):

    8 [n p + c n (q + 8) + 4 c r P + c m^2 P^2] bytes

``n p`` the shared design; ``c n q`` a chunk's own blocks; ``c n`` each of the
eight per-row arrays of a chunk (the response, its linear predictor, the
step's movement of it, the line search's trial and its accepted value, and
the kernels' temporaries); ``c r P`` each copy of a row chunk's design
(``[X | Z_b]`` for the ``c`` responses, the weighted copy of the Gram, the
design times the covariance in the REML traces); ``c m^2 P^2`` the REML
derivatives' ``m`` matrices of size ``P^2`` and their products. The host holds
``Y`` as the caller gives it, ``X`` (and, for REML, ``X`` in the penalties'
eigenbasis), one chunk's own blocks and response padded (``c n (q + 1)``), and
per response ``P^2`` for ``A`` and the covariance.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import jax
import jax.numpy as jnp
import jax.scipy.linalg
import numpy as np

from . import newton
from .constants import (
    IDENTIFIABILITY_TOL,
    MAX_STEP_LENGTH,
    REML_GRID_CENTER,
    check_log_penalty,
)
from .likelihoods import Bernoulli, Likelihood, Poisson, _gram, _mirrored, _upper_pairs
from .newton import (
    NO_FINITE_MAXIMUM,
    NOT_IDENTIFIED,
    NewtonFit,
    _factored,
    _Iteration,
    _running_away,
)
from .padding import ROW_BUCKET, SMALLEST_ROW_BUCKET, bucket_size
from .reml import (
    PenaltyBlock,
    PooledScore,
    RemlScore,
    _at_boundary,
    _block_masks,
    _by_status,
    _check_blocks,
    _coefficient_derivatives,
    _grid_start,
    _held_blocks,
    _HeldEvaluator,
    _laplace_summary,
    _log_pdet,
    _named_coordinates,
    _null_dimension,
    _penalty_stack,
    _ranks,
    _rotate,
    _rotate_both,
    _search,
    _summed,
    free_basis,
)
from .runtime import float64_kernel, in_float64

__all__ = [
    "OwnBlock",
    "PooledResponseFit",
    "ResponseFits",
    "fit_responses",
    "select_response_penalties",
]

#: ``own_block(indices)``: the own columns of the responses ``indices``
#: (int, shape ``(k,)``), shape ``(k, n_rows, q)``.
OwnBlock = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class ResponseFits:
    """Each response's fit at one set of log penalties.

    Attributes
    ----------
    fits : tuple of NewtonFit, length B
        Each response's fit, as :func:`.newton.penalized_newton` returns it
        on ``[X | Z_b]``: coefficients over the ``P`` columns, ``A``, status,
        steps, log-likelihood, and for a fit with no finite maximum its step
        and the columns running away; for a design not identified, the
        combinations it does not identify.
    covariance : np.ndarray, shape (B, P, P)
        ``A^-1``; NaN for a fit that is not ``CONVERGED``.
    edf : np.ndarray, shape (B, m)
        Per block, the trace of its rows and columns of ``A^-1 H``; NaN for a
        fit that is not ``CONVERGED``.
    edf_total : np.ndarray, shape (B,)
        ``tr(A^-1 H)``; NaN likewise.
    score : np.ndarray, shape (B,)
        Each response's Laplace REML score at the log penalties
        (:func:`.reml.reml_and_derivatives`'s ``V``); NaN likewise.
    """

    fits: tuple[NewtonFit, ...]
    covariance: np.ndarray
    edf: np.ndarray
    edf_total: np.ndarray
    score: np.ndarray

    @property
    def beta(self) -> np.ndarray:
        """The coefficients, shape ``(B, P)``."""
        return np.stack([fit.beta for fit in self.fits])

    @property
    def status(self) -> tuple[newton.FitStatus, ...]:
        """Each fit's status."""
        return tuple(fit.status for fit in self.fits)

    @property
    def converged(self) -> np.ndarray:
        """True for a ``CONVERGED`` fit, shape ``(B,)``."""
        return np.array([fit.converged for fit in self.fits])


@dataclass(frozen=True)
class PooledResponseFit:
    """The log penalties chosen by REML pooled over the responses, and every
    response's fit there.

    Attributes
    ----------
    rho : np.ndarray, shape (m,)
        One log penalty per block (the held ones as given).
    score : float
        The pooled REML score at ``rho``: the sum of the scores of the
        responses in ``in_choice``.
    gradient : np.ndarray, shape (m,)
        Its gradient there; NaN at the held blocks.
    at_boundary : np.ndarray of bool, shape (m,)
        A log penalty within ``AT_BOUNDARY_MARGIN`` of a bound (as
        ``reml.PenaltySearch.at_boundary``); a held one too.
    held : np.ndarray of bool, shape (m,)
        The blocks whose log penalty was given, not chosen.
    responses : ResponseFits
        Every response's fit at ``rho``, its covariance, edf and score; the
        fits in the penalties' eigenbasis rotated back, as
        :func:`.reml.select_penalties` gives its sessions.
    in_choice : np.ndarray of int, shape (k,)
        The responses whose scores chose ``rho``.
    set_aside : np.ndarray of int, shape (B - k,)
        The responses whose fit had no finite maximum at ``reference_rho``:
        left out of the choice, and fitted at ``rho`` afterward (with every
        column; their status says how that fit ended).
    reference_rho : np.ndarray, shape (m,)
        Where every response was fitted before the search.
    start_score : float
        The pooled score where Newton started.
    n_grid_points : int
        Grid points evaluated (0 from a start).
    grid_failures : dict of str to int
        Grid points whose pooled score was not finite, by the status of the
        first response that failed there.
    n_outer_steps : int
        Newton steps on the log penalties.
    """

    rho: np.ndarray
    score: float
    gradient: np.ndarray
    at_boundary: np.ndarray
    held: np.ndarray
    responses: ResponseFits
    in_choice: np.ndarray
    set_aside: np.ndarray
    reference_rho: np.ndarray
    start_score: float
    n_grid_points: int
    grid_failures: dict[str, int]
    n_outer_steps: int


# ---------------------------------------------------------------------------
# Kernels. ``X`` is the shared design, shape (n, p), on padded rows; ``Z`` a
# chunk's own blocks, shape (c, n, q); ``Y`` its responses, shape (c, n);
# ``aux`` the shared offset, shape (n,) (None for the Bernoulli); ``weight``
# 1 on a real row and 0 on a padded one, shape (n,). ``rows`` (static) is the
# row chunk, which divides n.


def _slice(array: Any, start: Any, rows: int, axis: int) -> Any:
    """``rows`` rows of ``array`` from ``start`` along ``axis``; None stays."""
    if array is None:
        return None
    return jax.lax.dynamic_slice_in_dim(array, start, rows, axis=axis)


def _chunk_design(X: Any, Z: Any, start: Any, rows: int) -> Any:
    """The design ``[X | Z_b]`` of each response at ``rows`` rows from
    ``start``, shape ``(c, rows, P)``."""
    X_rows = _slice(X, start, rows, 0)
    Z_rows = _slice(Z, start, rows, 1)
    shared = jnp.broadcast_to(X_rows, (Z.shape[0], *X_rows.shape))
    return jnp.concatenate([shared, Z_rows], axis=2)


def _over_rows(X: Any, rows: int, body: Callable[[Any], Any], init: Any) -> Any:
    """The sum over the row chunks of ``body(start)``, from ``init``."""
    n_chunks = X.shape[0] // rows

    def add(i, total):
        return jax.tree_util.tree_map(jnp.add, total, body(i * rows))

    return jax.lax.fori_loop(0, n_chunks, add, init)


def _linear_predictor(X: Any, Z: Any, beta: Any) -> Any:
    """``[X | Z_b] beta_b`` of each response, shape ``(c, n)``."""
    p = X.shape[1]
    return jnp.einsum("np,cp->cn", X, beta[:, :p]) + jnp.einsum(
        "cnq,cq->cn", Z, beta[:, p:]
    )


@float64_kernel(static_argnames=("lik",))
def _evaluate(lik, X, Z, Y, aux, weight, S, beta):
    """``F`` and ``l`` of each response stacked, shape ``(2, c)``, and
    ``eta``, shape ``(c, n)`` (``newton._evaluate`` on ``[X | Z_b]``)."""
    eta = _linear_predictor(X, Z, beta)
    loglik = jax.vmap(lambda e, y: lik._jax_loglik(e, y, aux, weight))(eta, Y)
    penalty = jax.vmap(lambda b: b @ S @ b)(beta)
    return jnp.stack([-loglik + 0.5 * penalty, loglik]), eta


def _search_one(lik, y, aux, weight, S, beta, eta, F, step, eta_step, cap, n_halvings):
    """The step halving of ``newton._iteration_one`` for one response, from
    its step and the step's movement of the linear predictor."""
    ratio = cap / jnp.max(jnp.abs(step), initial=0.0)
    scale0 = jnp.where(ratio < 1.0, ratio, 1.0)

    def untried(state):
        k, _, _, _, _, _, found = state
        return (k < n_halvings) & ~found

    def try_scale(state):
        k, scale, _, _, _, _, _ = state
        candidate = beta + scale * step
        eta_new = eta + scale * eta_step
        loglik_new = lik._jax_loglik(eta_new, y, aux, weight)
        F_new = -loglik_new + 0.5 * candidate @ S @ candidate
        found = jnp.isfinite(F_new) & (F_new <= F)
        return (
            k + 1,
            jnp.where(found, scale, 0.5 * scale),
            candidate,
            eta_new,
            F_new,
            loglik_new,
            found,
        )

    return scale0, try_scale, untried


@float64_kernel(static_argnames=("lik", "rows"))
def _iterate(
    lik, X, Z, Y, aux, weight, S, beta, eta, F, cap, decrement_tol, n_halvings, rows
):
    """``newton._iteration_one`` of each response of a chunk on ``[X | Z_b]``,
    the information and gradient summed over row chunks; outputs as
    ``newton._iterate`` gives them (the scalars, shape ``(c, 7)``, and ``A``,
    ``step``, ``candidate`` and ``eta`` by name)."""
    c, P = beta.shape

    def sums(start):
        D = _chunk_design(X, Z, start, rows)
        e, y = _slice(eta, start, rows, 1), _slice(Y, start, rows, 1)
        a, w = _slice(aux, start, rows, 0), _slice(weight, start, rows, 0)
        H = jax.vmap(lambda d, e_, y_: lik._jax_information(d, e_, y_, a, w))(D, e, y)
        g = jax.vmap(lambda d, e_, y_: lik._jax_score(e_, y_, a, w) @ d)(D, e, y)
        return H, g

    H, score = _over_rows(X, rows, sums, (jnp.zeros((c, P, P)), jnp.zeros((c, P))))

    def solve(H_b, score_b, beta_b):
        g = score_b - S @ beta_b
        A = H_b + S
        factor = jax.scipy.linalg.cho_factor(A, lower=True)
        step = jax.scipy.linalg.cho_solve(factor, g)
        return A, _factored(A, factor), step, 0.5 * (g @ step)

    A, ok, step, decrement = jax.vmap(solve)(H, score, beta)
    eta_step = _linear_predictor(X, Z, step)

    def search(y, b, e, f, s, d, ok_b, decrement_b):
        scale0, try_scale, untried = _search_one(
            lik, y, aux, weight, S, b, e, f, s, d, cap, n_halvings
        )
        begin = ok_b & ~(decrement_b < decrement_tol)
        start = jnp.where(begin, 0, n_halvings)
        _, _, candidate, eta_new, F_new, loglik_new, found = jax.lax.while_loop(
            untried, try_scale, (start, scale0, b, e, f, jnp.nan * f, jnp.array(False))
        )
        identified = lik._jax_identified_change(d, aux)
        scalars = (
            ok_b,
            decrement_b,
            jnp.max(jnp.abs(identified)),
            scale0 < 1.0,
            F_new,
            loglik_new,
            found,
        )
        stacked = jnp.stack([jnp.asarray(v, dtype=f.dtype) for v in scalars])
        return stacked, candidate, eta_new

    stacked, candidate, eta_new = jax.vmap(search)(
        Y, beta, eta, F, step, eta_step, ok, decrement
    )
    return stacked, {"A": A, "step": step, "candidate": candidate, "eta": eta_new}


@float64_kernel(static_argnames=("rows",))
def _design_check(X, Z, basis, n_real, rows):
    """Per response, the Gram matrix of ``[X | Z_b] basis`` (shape
    ``(c, k, k)``), each column's largest ``|D_ij|`` over the real rows and
    whether it holds a zero there (shape ``(c, P)`` each)."""
    c = Z.shape[0]
    P, k = basis.shape

    def sums(start):
        D = _chunk_design(X, Z, start, rows)
        real = (start + jnp.arange(rows)) < n_real
        free = D @ basis
        gram = jnp.einsum("crk,crl->ckl", free, free)
        reach = jnp.max(jnp.abs(D), axis=1)
        zero = jnp.any((D == 0.0) & real[None, :, None], axis=1)
        return gram, reach, zero

    def combine(i, total):
        gram, reach, zero = sums(i * rows)
        return total[0] + gram, jnp.maximum(total[1], reach), total[2] | zero

    init = (jnp.zeros((c, k, k)), jnp.zeros((c, P)), jnp.zeros((c, P), dtype=bool))
    return jax.lax.fori_loop(0, X.shape[0] // rows, combine, init)


def _summary_one(A, S, b, masks, loglik, log_pdet, n_null):
    """The score, ``A^-1``, edf per block and in all of one response."""
    return _laplace_summary(A, S, b, masks, loglik, log_pdet, n_null)[1]


@float64_kernel
def _summaries(A, S, b, masks, loglik, log_pdet, n_null):
    """:func:`_summary_one` of each response of a chunk."""
    return jax.vmap(
        lambda A_b, b_b, l_b: _summary_one(A_b, S, b_b, masks, l_b, log_pdet, n_null)
    )(A, b, loglik)


@float64_kernel(static_argnames=("lik", "rows"))
def _derivatives(
    lik,
    X,
    Z,
    Y,
    aux,
    weight,
    S_j,
    A,
    S,
    b,
    masks,
    loglik,
    log_pdet,
    n_null,
    ranks,
    free,
    rows,
):
    """``reml._laplace_derivatives`` of each response of a chunk on
    ``[X | Z_b]``, the products with the rows summed over row chunks: the
    score, ``A^-1``, the edf per block and in all, the gradient (shape
    ``(c, m)``) and Hessian (shape ``(c, m, m)``) in ``rho``, and whether
    ``A`` could be factored. ``S_j`` has shape ``(m, P, P)``, ``A`` shape
    ``(c, P, P)``, ``b`` shape ``(c, P)``; the derivatives of the
    information are made for the blocks ``free`` only (the entries of the
    others are not derivatives)."""
    c, P = b.shape
    m = S_j.shape[0]

    def factored_parts(A_b, b_b, l_b):
        factor, summary = _laplace_summary(A_b, S, b_b, masks, l_b, log_pdet, n_null)
        S_j_b, b_j = _coefficient_derivatives(S_j, b_b, factor)
        return factor[0], summary, _factored(A_b, factor), S_j_b, b_j

    L, summary, factored, S_j_b, b_j = jax.vmap(factored_parts)(A, b, loglik)
    covariance = summary[1]

    def made_sums(start):
        D = _chunk_design(X, Z, start, rows)
        a, w = _slice(aux, start, rows, 0), _slice(weight, start, rows, 0)
        eta = jnp.einsum("crp,cp->cr", D, b)
        E = jnp.einsum("crp,cjp->crj", D, b_j)
        w1 = w * lik._jax_weights(eta, a)[1]

        def one_block(j):
            e_j = jax.lax.dynamic_index_in_dim(E, j, axis=2, keepdims=False)
            return jax.vmap(_gram)(D, w1 * e_j)

        return jnp.swapaxes(jax.lax.map(one_block, free), 0, 1)

    made = _over_rows(X, rows, made_sums, jnp.zeros((c, free.size, P, P)))
    j, k, diagonal = _upper_pairs(m)

    def first_part(L_b, made_b, S_j_b_b, b_j_b, b_b, cov_b):
        factor = (L_b, True)
        A_j = S_j + jnp.zeros_like(S_j).at[free].set(made_b)
        Ainv_A_j = jax.vmap(lambda M: jax.scipy.linalg.cho_solve(factor, M))(A_j)
        b_S_b = S_j_b_b @ b_b
        gradient = 0.5 * (b_S_b - ranks + jnp.trace(Ainv_A_j, axis1=1, axis2=2))
        right = (A_j[k] @ b_j_b[j][:, :, None])[:, :, 0] + (
            S_j[j] @ b_j_b[k][:, :, None]
        )[:, :, 0]
        b_jk = -jax.scipy.linalg.cho_solve(factor, right.T).T + jnp.where(
            diagonal[:, None], b_j_b[j], 0.0
        )
        trace_S = jnp.sum(cov_b * S_j, axis=(1, 2))
        partial = 0.5 * (
            jnp.where(diagonal, b_S_b[j], 0.0)
            + 2.0 * jnp.sum(b_j_b[k] * S_j_b_b[j], axis=1)
            - jnp.sum(Ainv_A_j[k] * jnp.swapaxes(Ainv_A_j[j], 1, 2), axis=(1, 2))
            + jnp.where(diagonal, trace_S[j], 0.0)
        )
        return gradient, b_jk, partial

    gradient, b_jk, partial = jax.vmap(first_part)(L, made, S_j_b, b_j, b, covariance)

    def trace_sums(start):
        D = _chunk_design(X, Z, start, rows)
        a, w = _slice(aux, start, rows, 0), _slice(weight, start, rows, 0)
        eta = jnp.einsum("crp,cp->cr", D, b)
        E = jnp.einsum("crp,cjp->crj", D, b_j)
        D_jk = jnp.einsum("crp,cjp->crj", D, b_jk)
        _, w1, w2 = lik._jax_weights(eta, a)
        h = jnp.sum(jnp.einsum("crp,cpq->crq", D, covariance) * D, axis=2)
        first = jnp.einsum("cr,crj->cj", w * w1 * h, D_jk)
        second = jax.vmap(_gram)(E, w * w2 * h)
        return first, second

    trace_first, second = _over_rows(
        X, rows, trace_sums, (jnp.zeros((c, j.size)), jnp.zeros((c, m, m)))
    )
    trace_second = jnp.triu(second) + jnp.swapaxes(jnp.triu(second, 1), 1, 2)
    upper = 0.5 * (trace_second[:, j, k] + trace_first) + partial
    hessian = jax.vmap(lambda u: _mirrored(u, j, k, m))(upper)
    return (*summary, gradient, hessian, factored)


# ---------------------------------------------------------------------------
# The rows, the chunks and the host loop.


def _check_family(lik: Likelihood) -> None:
    """Refuse a family other than the Poisson and the Bernoulli."""
    if type(lik) not in (Poisson, Bernoulli):
        raise ValueError(
            f"{type(lik).__name__} is not fitted here: the responses' fit takes the "
            "Poisson and the Bernoulli (diagonal information, a Laplace REML "
            "score); the profiled Gaussian and the grouped softmax are not "
            "written for it"
        )


class _Chunk:
    """A chunk of responses on the device, ready for ``newton._fit``: it
    answers ``evaluate`` and ``iterate`` as ``newton._Problem`` does, for the
    ``c`` responses (the last ``c - k`` repeat the first, to keep one shape).

    The design check of each response is not made here
    (:meth:`_Responses.check`); ``unidentified`` is empty, and ``reach`` and
    ``zero`` are placeholders: the columns running away are named afterward
    from each response's own (:meth:`_Responses.fit`).
    """

    def __init__(self, owner: _Responses, indices: np.ndarray) -> None:
        self.owner = owner
        self.indices = indices
        self.lik = owner.lik
        P = owner.n_columns
        self.unidentified = np.zeros((P, 0))
        self.reach = np.zeros(P)
        self.zero = np.zeros(P, dtype=bool)
        c, k, n_pad, n = owner.chunk, indices.size, owner.n_pad, owner.n_rows
        Y = np.asarray(owner.Y[indices], dtype=float)
        if Y.shape != (k, n):
            raise ValueError(
                f"responses of shape {Y.shape} for {k} responses of {n} rows"
            )
        for i, b in enumerate(indices):
            if not np.all(np.isfinite(Y[i])):
                raise ValueError(
                    f"response {b}: not finite on {np.sum(~np.isfinite(Y[i]))} rows"
                )
            try:
                owner.lik.check(Y[i], owner.aux)
            except ValueError as error:
                raise ValueError(f"response {b}: {error}") from error
        Z = owner.own(indices)
        repeat = np.r_[np.arange(k), np.zeros(c - k, dtype=int)]
        Y_pad = np.zeros((c, n_pad))
        Y_pad[:, :n] = Y[repeat]
        Z_pad = np.zeros((c, n_pad, owner.q))
        Z_pad[:, :n] = Z[repeat]
        del Y, Z
        self.Y, self.Z = jax.device_put((Y_pad, Z_pad))

    def evaluate(self, S_device: Any, beta: np.ndarray) -> tuple[Any, Any, Any]:
        """``F`` and ``l`` at ``beta`` (c, P), each shape ``(c,)``, and
        ``eta``, shape ``(c, n_pad)``, on the device."""
        o = self.owner
        stacked, eta = _evaluate(
            o.lik, o.X, self.Z, self.Y, o.aux_device, o.weight, S_device, beta
        )
        F, loglik = np.array(stacked)
        return F, loglik, eta

    def iterate(
        self, S_device: Any, beta: np.ndarray, eta: Any, F: np.ndarray, cap: float
    ) -> _Iteration:
        """One Newton iteration of each response (``newton._Problem.iterate``)."""
        o = self.owner
        scalars, arrays = _iterate(
            o.lik,
            o.X,
            self.Z,
            self.Y,
            o.aux_device,
            o.weight,
            S_device,
            beta,
            eta,
            F,
            np.float64(cap),
            np.float64(newton.NEWTON_DECREMENT_TOL),
            np.int64(newton.MAX_STEP_HALVINGS),
            rows=o.rows,
        )
        return _Iteration(np.asarray(scalars), arrays)


@dataclass(frozen=True)
class _Check:
    """A response's design check: the combinations of the free coefficients
    its design does not identify (shape ``(P, k)``), each column's largest
    ``|D_ij|`` and whether it holds a zero (shape ``(P,)`` each)."""

    unidentified: np.ndarray
    reach: np.ndarray
    zero: np.ndarray


class _Responses:
    """The shared design and the responses, made ready once for a call.

    ``X`` (rotated into the penalties' eigenbasis when ``rotate``), its
    offset and row weights are padded and moved to the device once; a chunk
    of responses (:class:`_Chunk`) is made from ``Y`` and ``own_block`` when
    it is fitted. The fits run in the basis of ``basis`` (the blocks, or the
    blocks in their eigenbasis).
    """

    def __init__(
        self,
        lik: Likelihood,
        X: np.ndarray,
        Y: np.ndarray,
        aux: object,
        blocks: Sequence[PenaltyBlock],
        own_block: OwnBlock | None,
        n_own: int,
        response_chunk: int | None,
        row_chunk: int | None,
        rotate: bool,
    ) -> None:
        _check_family(lik)
        hash(lik)
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError(f"design of shape {X.shape}: rows by columns")
        newton._check_design_finite(X)
        n, p = X.shape
        if n == 0:
            raise ValueError("a design without rows")
        if np.ndim(Y) != 2 or np.shape(Y)[1] != n:
            raise ValueError(f"responses of shape {np.shape(Y)} for {n} rows")
        if (own_block is None) != (n_own == 0):
            raise ValueError("an own block needs own_block and n_own >= 1 together")
        P = p + n_own
        _check_blocks(blocks, P)
        for i, block in enumerate(blocks):
            if (block.columns < p).any() and (block.columns >= p).any():
                raise ValueError(
                    f"block {i} spans the shared design and the own block: a "
                    "block lies within one of them"
                )
        if isinstance(lik, Poisson):
            offset = np.asarray(aux, dtype=float)
            if offset.shape != (n,):
                raise ValueError(f"offset of shape {offset.shape} for {n} rows")
        elif aux is not None:
            raise ValueError("the Bernoulli takes no aux; pass None")
        self.lik, self.Y, self.aux, self.blocks = lik, Y, aux, list(blocks)
        self.X_given = X
        self.n_rows, self.p, self.q, self.n_columns = n, p, n_own, P
        self.n_responses = int(np.shape(Y)[0])
        self.own_block = own_block
        B = self.n_responses
        if response_chunk is not None and response_chunk < 1:
            raise ValueError(f"response_chunk {response_chunk} is below 1")
        if row_chunk is not None and row_chunk < 1:
            raise ValueError(f"row_chunk {row_chunk} is below 1")
        self.chunk = max(1, min(response_chunk or B, B))
        self.rows = row_chunk or bucket_size(n, ROW_BUCKET, SMALLEST_ROW_BUCKET)
        self.n_pad = -(-n // self.rows) * self.rows
        if rotate:
            self.basis = [block.in_eigenbasis for block in blocks]
            Q = _rotate(blocks, np.eye(P))
            self.Q_own = Q[p:, p:]
            X = X @ Q[:p, :p]
        else:
            self.basis, self.Q_own = list(blocks), None
        X_pad = np.zeros((self.n_pad, p))
        X_pad[:n] = X
        weight = np.zeros(self.n_pad)
        weight[:n] = 1.0
        aux_pad = None
        if isinstance(lik, Poisson):
            aux_pad = np.zeros(self.n_pad)
            aux_pad[:n] = offset
        self.X, self.aux_device, self.weight = jax.device_put((X_pad, aux_pad, weight))
        self.free_basis = free_basis(self.basis, P)
        self.masks = _block_masks(self.basis, P)
        self.ranks = _ranks(self.basis)
        self.n_null = _null_dimension(self.basis, P)
        self.checks: dict[int, _Check] = {}

    def own(self, indices: np.ndarray) -> np.ndarray:
        """The own blocks of ``indices``, checked and rotated, shape
        ``(k, n_rows, q)``."""
        k, n, q = indices.size, self.n_rows, self.q
        if self.own_block is None:
            return np.zeros((k, n, 0))
        Z = np.asarray(self.own_block(indices.copy()), dtype=float)
        if Z.shape != (k, n, q):
            raise ValueError(
                f"own block of shape {Z.shape} for responses {indices.tolist()}; "
                f"expected {(k, n, q)}"
            )
        if not np.all(np.isfinite(Z)):
            bad = np.flatnonzero(~np.isfinite(Z).all(axis=(1, 2)))
            raise ValueError(
                f"own block not finite for responses {indices[bad].tolist()}"
            )
        return Z if self.Q_own is None else Z @ self.Q_own

    def design_reach(self, b: int) -> tuple[np.ndarray, np.ndarray]:
        """Each column's largest ``|D_ij|`` of response ``b``'s design as given
        (not rotated), and whether it holds a zero, shape ``(P,)`` each
        (``newton._reach``)."""
        reach, zero = newton._reach(self.X_given)
        if self.q:
            Z = self.own_block(np.array([b]))[0]
            own_reach, own_zero = newton._reach(np.asarray(Z, dtype=float))
            reach, zero = np.r_[reach, own_reach], np.r_[zero, own_zero]
        return reach, zero

    def chunks(self, indices: Sequence[int]) -> list[np.ndarray]:
        """``indices`` cut into chunks of at most ``chunk`` responses."""
        indices = np.asarray(indices, dtype=int)
        return [indices[i : i + self.chunk] for i in range(0, indices.size, self.chunk)]

    def check(self, chunk: _Chunk) -> None:
        """The design check of each response of ``chunk`` not yet checked
        (``newton._unidentified`` on its Gram matrix, and its reach)."""
        basis = self.free_basis
        gram, reach, zero = jax.device_get(
            _design_check(self.X, chunk.Z, basis, np.int64(self.n_rows), rows=self.rows)
        )
        for i, b in enumerate(chunk.indices.tolist()):
            self.checks[b] = _Check(_unidentified(gram[i], basis), reach[i], zero[i])

    def fit(
        self,
        indices: Sequence[int],
        S: np.ndarray,
        starts: np.ndarray | None,
        then: Callable[[_Chunk, list[NewtonFit]], Any],
    ) -> list[Any]:
        """Fit the responses ``indices`` at the penalty ``S`` from ``starts``
        (shape ``(len(indices), P)``; zeros when None), a chunk at a time, by
        ``newton._fit``; ``then(chunk, fits)`` on each chunk while it is on
        the device. Returns the concatenation of what ``then`` returns."""
        out: list[Any] = []
        S_device = jax.device_put(S)
        position = 0
        for indices_chunk in self.chunks(indices):
            chunk = _Chunk(self, indices_chunk)
            if any(b not in self.checks for b in indices_chunk.tolist()):
                self.check(chunk)
            k = indices_chunk.size
            beta0 = np.zeros((self.chunk, self.n_columns))
            if starts is not None:
                beta0[:k] = starts[position : position + k]
                beta0[k:] = beta0[0]
            position += k
            fits = newton._fit(
                chunk, S, beta0, newton.NEWTON_MAX_STEPS, MAX_STEP_LENGTH
            )[:k]
            fits = self._named(chunk, S_device, beta0, fits)
            out.extend(then(chunk, fits))
            del chunk
        return out

    def _named(
        self, chunk: _Chunk, S_device: Any, beta0: np.ndarray, fits: list[NewtonFit]
    ) -> list[NewtonFit]:
        """``fits`` with each response's own design check: a design not
        identified is that status at the start (as ``newton._fit`` gives it),
        and a fit with no finite maximum names its columns running away from
        the response's own reach."""
        loglik0 = None
        named = []
        for i, (b, fit) in enumerate(zip(chunk.indices.tolist(), fits, strict=True)):
            check = self.checks[b]
            if check.unidentified.shape[1]:
                if loglik0 is None:
                    loglik0 = chunk.evaluate(S_device, beta0)[1]
                P = self.n_columns
                fit = NewtonFit(
                    beta0[i].copy(),
                    np.full((P, P), np.nan),
                    NOT_IDENTIFIED,
                    np.nan,
                    0,
                    float(loglik0[i]),
                    unidentified=check.unidentified,
                )
            elif fit.status == NO_FINITE_MAXIMUM:
                fit = replace(
                    fit, running_away=_running_away(check.reach, check.zero, fit.step)
                )
            named.append(fit)
        return named


def _unidentified(gram: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """``newton._unidentified`` from the Gram matrix of ``D basis`` (shape
    ``(k, k)``): a column of ``D basis`` zero on every row alone, else the
    combinations whose eigenvalue of the unit-scaled Gram matrix is at most
    ``IDENTIFIABILITY_TOL``, shape ``(P, j)``."""
    norms = np.sqrt(np.diag(gram))
    if not np.all(norms > 0):
        return basis[:, ~(norms > 0)]
    eigenvalues, vectors = np.linalg.eigh(gram / np.outer(norms, norms))
    return basis @ vectors[:, eigenvalues <= IDENTIFIABILITY_TOL]


def _no_fit(fit: NewtonFit) -> RemlScore:
    """The score of a response whose fit did not converge."""
    return RemlScore(np.inf, None, None, fit, 1.0)


def _scored(
    responses: _Responses,
    rho: np.ndarray,
    S_j: np.ndarray,
    S: np.ndarray,
    derivatives: bool,
    free: np.ndarray,
) -> Callable[[_Chunk, list[NewtonFit]], list[RemlScore]]:
    """The REML score of each fit of a chunk (with its gradient and Hessian
    over the blocks ``free`` when ``derivatives``), in the fits' basis."""
    o = responses
    log_pdet = np.float64(_log_pdet(o.basis, rho))
    n_null = np.float64(o.n_null)

    def then(chunk: _Chunk, fits: list[NewtonFit]) -> list[RemlScore]:
        c, k, P = o.chunk, len(fits), o.n_columns
        A = np.tile(np.eye(P), (c, 1, 1))
        b = np.zeros((c, P))
        loglik = np.zeros(c)
        for i, fit in enumerate(fits):
            if fit.converged:
                A[i], b[i], loglik[i] = fit.A, fit.beta, fit.loglik
        if derivatives:
            outputs = jax.device_get(
                _derivatives(
                    o.lik,
                    o.X,
                    chunk.Z,
                    chunk.Y,
                    o.aux_device,
                    o.weight,
                    S_j,
                    A,
                    S,
                    b,
                    o.masks,
                    loglik,
                    log_pdet,
                    n_null,
                    o.ranks,
                    free,
                    rows=o.rows,
                )
            )
        else:
            outputs = jax.device_get(
                _summaries(A, S, b, o.masks, loglik, log_pdet, n_null)
            )
        scores = []
        for i, fit in enumerate(fits[:k]):
            if not fit.converged:
                scores.append(_no_fit(fit))
                continue
            gradient = hessian = None
            if derivatives:
                if not bool(outputs[6][i]):
                    raise np.linalg.LinAlgError(
                        f"response {chunk.indices[i]}: A = H + S is not positive "
                        "definite at the converged fit"
                    )
                gradient = np.array(outputs[4][i])[free]
                hessian = np.array(outputs[5][i])[np.ix_(free, free)]
            scores.append(
                RemlScore(
                    float(outputs[0][i]),
                    gradient,
                    hessian,
                    fit,
                    1.0,
                    covariance=np.array(outputs[1][i]),
                    edf=np.array(outputs[2][i]),
                    edf_total=float(outputs[3][i]),
                )
            )
        return scores

    return then


def _response_fits(
    responses: _Responses, scores: Sequence[RemlScore], rotate_back: bool
) -> ResponseFits:
    """The :class:`ResponseFits` of each response's score, in response order,
    rotated back to the design's columns when ``rotate_back``."""
    o = responses
    P, m = o.n_columns, len(o.blocks)
    fits, covariance = [], np.full((len(scores), P, P), np.nan)
    edf, edf_total = np.full((len(scores), m), np.nan), np.full(len(scores), np.nan)
    score = np.full(len(scores), np.nan)
    for i, session in enumerate(scores):
        fit = session.fit
        if rotate_back:
            fit = _rotated_back(o, i, fit)
        fits.append(fit)
        if fit.converged:
            cov = session.covariance
            covariance[i] = _rotate_both(o.blocks, cov) if rotate_back else cov
            edf[i], edf_total[i], score[i] = (
                session.edf,
                session.edf_total,
                session.score,
            )
    return ResponseFits(tuple(fits), covariance, edf, edf_total, score)


def _rotated_back(o: _Responses, b: int, fit: NewtonFit) -> NewtonFit:
    """Response ``b``'s fit in the eigenbasis rotated back to the design's
    columns; for a fit with no finite maximum, its step too, and the columns
    running away named on the design itself."""
    blocks = o.blocks
    fit = replace(fit, beta=_rotate(blocks, fit.beta), A=_rotate_both(blocks, fit.A))
    if fit.step is not None:
        step = _rotate(blocks, fit.step)
        reach, zero = o.design_reach(b)
        fit = replace(fit, step=step, running_away=_running_away(reach, zero, step))
    if fit.unidentified is not None:
        fit = replace(fit, unidentified=_rotate(blocks, fit.unidentified))
    return fit


# ---------------------------------------------------------------------------
# The public entries.


def _check_rho(rho: Sequence[float], m: int, what: str) -> np.ndarray:
    """``rho`` as ``m`` log penalties, each checked."""
    rho = np.asarray(rho, dtype=float)
    if rho.shape != (m,):
        raise ValueError(f"{rho.size} {what} for {m} blocks")
    for value in rho:
        check_log_penalty(float(value), what)
    return rho


@in_float64
def fit_responses(
    lik: Likelihood,
    X: np.ndarray,
    Y: np.ndarray,
    aux: object,
    blocks: Sequence[PenaltyBlock],
    rho: Sequence[float],
    *,
    own_block: OwnBlock | None = None,
    n_own: int = 0,
    beta0: np.ndarray | None = None,
    response_chunk: int | None = None,
    row_chunk: int | None = None,
) -> ResponseFits:
    """Fit every response at the log penalties ``rho``.

    Response ``b``'s fit is :func:`.newton.penalized_newton` on
    ``[X | own_block([b])[0]]`` with the penalty
    ``reml.assemble_penalty(blocks, rho, P)`` and ``free_basis`` the blocks'
    (:func:`.reml.free_basis`), from ``beta0[b]``: the same host loop, rules
    and statuses, on the same basis (not the penalties' eigenbasis). A
    response whose design is not identified, or whose fit fails, has that
    status; the others are fitted as if it were not there.

    Parameters
    ----------
    lik : Poisson or Bernoulli
    X : np.ndarray, shape (n_rows, p)
        The shared design.
    Y : array, shape (B, n_rows)
        The responses; read a chunk of responses at a time (``Y[indices]``),
        so a memory map serves.
    aux : np.ndarray, shape (n_rows,), or None
        The Poisson offset, shared by the responses; None for the Bernoulli.
    blocks : sequence of PenaltyBlock, length m
        Disjoint, over the ``P = p + n_own`` columns, each within ``X``'s
        columns or within the own block's (``p`` to ``P - 1``).
    rho : sequence of float, length m
    own_block : callable or None
        ``own_block(indices)``, ``indices`` int of shape ``(k,)``, returns the
        own columns of those responses, shape ``(k, n_rows, n_own)``; called
        once for each chunk of responses. None: no own block.
    n_own : int
        ``q``, the own block's columns; 0 without one.
    beta0 : np.ndarray or None, shape (B, P)
        Starts; zeros when None.
    response_chunk : int or None
        Responses fitted as one batch; every response when None. The last
        chunk is filled to this size with copies of its first response.
    row_chunk : int or None
        Rows summed at once; when None, the row bucket of the rows
        (``padding.bucket_size``), one chunk. The rows are padded to a
        multiple of it. The memory on the device is in the module docstring.

    Returns
    -------
    ResponseFits

    Raises
    ------
    ValueError
        For a family other than the Poisson and the Bernoulli; a design,
        response, own block, offset, penalty or start that is not finite or
        of the wrong shape; a response the family does not take (naming it);
        blocks that overlap, leave the columns or span both parts.
    """
    responses = _Responses(
        lik, X, Y, aux, blocks, own_block, n_own, response_chunk, row_chunk, False
    )
    m, P, B = len(blocks), responses.n_columns, responses.n_responses
    rho = _check_rho(rho, m, "log penalties")
    if beta0 is not None:
        beta0 = np.asarray(beta0, dtype=float)
        if beta0.shape != (B, P) or not np.all(np.isfinite(beta0)):
            raise ValueError(
                f"starts of shape {beta0.shape}, or not finite, for {(B, P)}"
            )
    S_j = _penalty_stack(blocks, rho, P)
    S = _summed(S_j)
    then = _scored(responses, rho, S_j, S, False, np.arange(m))
    scores = responses.fit(np.arange(B), S, beta0, then)
    return _response_fits(responses, scores, rotate_back=False)


class _ResponseEvaluator:
    """Pooled scores over the responses ``indices`` (``reml._Evaluator`` for
    responses): each warm-started from its fit at the last finite pooled
    score, the derivatives in the log penalties of the blocks ``free``."""

    def __init__(self, responses: _Responses, indices: np.ndarray, free: np.ndarray):
        self.responses, self.indices, self.free = responses, indices, free
        self.starts: np.ndarray | None = None

    def __call__(self, rho: np.ndarray, derivatives: bool) -> PooledScore:
        o = self.responses
        S_j = _penalty_stack(o.basis, rho, o.n_columns)
        S = _summed(S_j)
        then = _scored(o, rho, S_j, S, derivatives, self.free)
        scores = o.fit(self.indices, S, self.starts, then)
        for index, session in zip(self.indices.tolist(), scores, strict=True):
            if not np.isfinite(session.score):
                return PooledScore(np.inf, None, None, (), index, session)
        self.starts = np.stack([s.fit.beta for s in scores])
        score = float(sum(s.score for s in scores))
        if not derivatives:
            return PooledScore(score, None, None, tuple(scores))
        return PooledScore(
            score,
            np.sum([s.gradient for s in scores], axis=0),
            np.sum([s.hessian for s in scores], axis=0),
            tuple(scores),
        )

    def failure(self, pooled: PooledScore) -> str | None:
        """Why ``pooled`` is infinite, in words; None when no response failed."""
        i = pooled.failed_session
        return None if i is None else f"response {i}: {pooled.failed.fit.status}"

    def label(self, index: int) -> str:
        """``response <index>``."""
        return f"response {index}"


def _screen(
    responses: _Responses, reference: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fit every response at ``reference`` from zero: the responses whose fit
    converged, and those whose fit has no finite maximum, as
    ``reml._screen`` sorts sessions.

    Raises
    ------
    ValueError
        If a response's design is not identified (naming it and the columns
        that take part), its fit fails otherwise, or no response converges.
    """
    o = responses
    S = _summed(_penalty_stack(o.basis, reference, o.n_columns))
    fits = o.fit(np.arange(o.n_responses), S, None, lambda chunk, fits: fits)
    kept, set_aside = [], []
    for b, fit in enumerate(fits):
        if fit.converged:
            kept.append(b)
        elif fit.status == NO_FINITE_MAXIMUM:
            set_aside.append(b)
        elif fit.status == NOT_IDENTIFIED:
            columns = _named_coordinates(_rotate(o.blocks, fit.unidentified))
            raise ValueError(
                f"response {b}: design not identified at the reference log "
                f"penalties {reference} (the columns taking part: "
                f"{columns.tolist()}); leave the response out or change its own block"
            )
        else:
            raise ValueError(
                f"response {b}: {fit.status} at the reference log penalties "
                f"{reference} (a numerical failure of the fit, not a lack of support "
                "in the data)"
            )
    if not kept:
        raise ValueError(
            f"no response has a finite maximum at the reference log penalties "
            f"{reference}"
        )
    return np.array(kept, dtype=int), np.array(set_aside, dtype=int)


@in_float64
def select_response_penalties(
    lik: Likelihood,
    X: np.ndarray,
    Y: np.ndarray,
    aux: object,
    blocks: Sequence[PenaltyBlock],
    *,
    own_block: OwnBlock | None = None,
    n_own: int = 0,
    held: dict[int, float] | None = None,
    start: Sequence[float] | None = None,
    response_chunk: int | None = None,
    row_chunk: int | None = None,
) -> PooledResponseFit:
    """One log penalty per block, shared by the responses, by REML pooled over
    them; each response keeps its own coefficients.

    The pooled score is the sum of the responses' Laplace REML scores, each at
    its own fit on ``[X | Z_b]`` in the penalties' eigenbasis. The choice is
    :func:`.reml.select_penalties` (``start`` None) or
    :func:`.reml.refine_penalties` (from ``start``) with each response as a
    session of design ``[X | Z_b]``, by the same search functions: every
    response is fitted at the reference point (every log penalty at
    ``REML_GRID_CENTER``, or ``start``; a held one at its value). A response
    whose fit there has no finite maximum (a cell without spikes: its
    intercept runs away) is set aside: it does not enter the pooled score at
    any point of the search, and it is fitted at the chosen log penalties
    afterward, with every column, its status recorded. Unlike
    ``select_penalties``, no column is left out of a set-aside response
    (``reml.refit_session``), and no share of responses without a fit is an
    error: the caller reads the statuses.

    Parameters
    ----------
    lik, X, Y, aux, blocks, own_block, n_own, response_chunk, row_chunk
        As :func:`fit_responses`; at least one block.
    held : mapping of int to float, optional
        Block index -> its fixed log penalty; at least one block stays free.
    start : sequence of float, length m, optional
        Where the screen and Newton start, without the grid.

    Returns
    -------
    PooledResponseFit

    Raises
    ------
    ValueError
        As :func:`fit_responses`; and with no block, a held block or log
        penalty that is not allowed, every block held; a response whose design
        is not identified or whose fit fails numerically at the reference
        point; no response converging there; no finite pooled score on the
        grid; or a search that does not converge
        (``reml.PenaltySearchNotConverged``).
    """
    if not blocks:
        raise ValueError("no penalty to select; use fit_responses")
    responses = _Responses(
        lik, X, Y, aux, blocks, own_block, n_own, response_chunk, row_chunk, True
    )
    m = len(blocks)
    free = _held_blocks(held, m)
    if start is None:
        reference = np.full(m, REML_GRID_CENTER)
    else:
        reference = _check_rho(start, m, "start log penalties")
    for j, value in (held or {}).items():
        reference[j] = value
    kept, set_aside = _screen(responses, reference)
    evaluate = _HeldEvaluator(
        _ResponseEvaluator(responses, kept, free), reference, free
    )
    if start is None:
        rho0, n_points, failures = _grid_start(evaluate, free.size)
    else:
        rho0, n_points, failures = reference[free], 0, Counter()
    rho, pooled, start_score, n_steps = _search(evaluate, rho0)
    rho = evaluate.expand(rho)
    gradient = np.full(m, np.nan)
    gradient[free] = pooled.gradient
    by_response: dict[int, RemlScore] = dict(
        zip(kept.tolist(), pooled.sessions, strict=True)
    )
    if set_aside.size:
        S_j = _penalty_stack(responses.basis, rho, responses.n_columns)
        S = _summed(S_j)
        then = _scored(responses, rho, S_j, S, False, free)
        scores = responses.fit(set_aside, S, None, then)
        by_response.update(zip(set_aside.tolist(), scores, strict=True))
    ordered = [by_response[b] for b in range(responses.n_responses)]
    held_mask = np.ones(m, dtype=bool)
    held_mask[free] = False
    return PooledResponseFit(
        rho=rho,
        score=pooled.score,
        gradient=gradient,
        at_boundary=_at_boundary(rho),
        held=held_mask,
        responses=_response_fits(responses, ordered, rotate_back=True),
        in_choice=kept,
        set_aside=set_aside,
        reference_rho=reference,
        start_score=start_score,
        n_grid_points=n_points,
        grid_failures=_by_status(failures),
        n_outer_steps=n_steps,
    )
