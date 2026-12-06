"""The options and the start of the many-responses penalty search: the names of
:func:`.response_search.select_response_penalties`' starts, searches and
choices, the start values (mgcv's ``initial.sp`` per response:
:func:`weighted_diagonals`, :func:`initial_penalties`), the responses of the
grid (:func:`grid_responses`), the screen of every response at one point
(:func:`screen`, :func:`continued`, :func:`sorted_by_fit`) and the pooled
choice's result (:func:`pooled_result`).

The search modules that use them (``response_search``, ``per_response``,
``interleaved``) import this one; it imports only :mod:`.responses` of them,
whose fit at given penalties (:func:`.responses.fit_responses`) uses none of
these.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from .constants import LOG_PENALTY_BOUNDS, NULL_SPACE_EDF_TOL
from .likelihoods import Likelihood, Poisson
from .newton import NOT_IDENTIFIED, STEP_LIMIT, NewtonFit
from .penalty_search import at_boundary, by_status
from .reml import (
    RemlScore,
    log_pseudo_determinant,
    named_coordinates,
    penalty_stack,
    rotate_by_eigenvectors,
    summed,
)
from .responses import PooledResponseFit, Responses, response_fits, scored

if TYPE_CHECKING:
    from .interleaved import InterleavedSearch

__all__ = [
    "INITIAL_START",
    "INTERLEAVED_SEARCH",
    "NESTED_SEARCH",
    "PER_RESPONSE_CHOICE",
    "POOLED_CHOICE",
    "grid_responses",
]

#: How many more rounds of ``newton.NEWTON_MAX_STEPS`` steps a screen fit
#: that stopped at the step limit is continued from where it stopped
#: (:func:`continued`): from zero a fit travels at most ``MAX_STEP_LENGTH``
#: times the steps (1000), and the farthest real maxima seen (an mPFC cell of 5
#: spikes, 2026-12-03) needed 113 and 135 steps; 5 rounds (600 steps) leave a
#: wide margin.
SCREEN_CONTINUATION_ROUNDS = 5

#: ``select_response_penalties(start=INITIAL_START)``: start the search at
#: :func:`initial_penalties`, without a grid.
INITIAL_START = "initial"
#: ``select_response_penalties(search=NESTED_SEARCH)``: every evaluation of
#: the search fits every response to convergence (the default).
NESTED_SEARCH = "nested"
#: ``select_response_penalties(search=INTERLEAVED_SEARCH)``: mgcv's ``bam``
#: iteration pooled over the responses, then the nested search from there.
INTERLEAVED_SEARCH = "interleaved"
#: ``select_response_penalties(choice=POOLED_CHOICE)``: one log penalty per
#: block for all the responses (the default).
POOLED_CHOICE = "pooled"
#: ``select_response_penalties(choice=PER_RESPONSE_CHOICE)``: each response
#: its own log penalties.
PER_RESPONSE_CHOICE = "per_response"
#: mgcv's target of the mean ``xx / (xx + s)`` over the penalized columns
#: (``initial.sp``).
INITIAL_SHARE = 0.4
#: The most scalings by 10 of the free blocks' starting penalties in each
#: direction (``initial.sp``'s two loops have no bound). Over the free blocks'
#: columns the share falls from 1 to 0 as the scale grows, so the loops end
#: long before this; were it reached, the scale stays at ``10^40`` (or
#: ``10^-40``) and the free blocks start at their penalties at that scale,
#: clipped to ``LOG_PENALTY_BOUNDS`` (whose width is 13 powers of 10).
INITIAL_MAX_SCALINGS = 40


def weighted_diagonals(o: Responses) -> np.ndarray:
    """Each response's diagonal of ``D_b' W_b D_b``, ``D_b = [X | Z_b]`` as
    given (not rotated), ``W_b`` its weights at its intercept-only fit
    (:func:`_intercept_weights`), shape ``(B, P)``; made on the device a
    chunk of responses at a time, its sums over the rows a row chunk at a
    time: ``X`` goes to the device ``r`` rows at a time and is squared there
    (no second copy of the design), and the own blocks' weighted Gram is
    summed over ``(c, r, q)`` slices (no weighted copy of the chunk's own
    blocks)."""
    B, n, r = o.n_responses, o.n_rows, o.rows
    out = np.zeros((B, o.n_columns))
    groups, size = o.chunks(np.arange(B))
    for group in groups:
        chunk = o.chunk_of(group, size)
        w = _intercept_weights(o.lik, chunk.Y, o.aux_device, chunk.row_weight)
        k = group.size
        shared = jnp.zeros((size, o.p))
        for start in range(0, n, r):
            rows = jax.device_put(o.X_given[start : start + r])
            shared = shared + w[:, start : start + rows.shape[0]] @ jnp.square(rows)
        out[group, : o.p] = np.asarray(shared)[:k]
        if o.q:
            # in row chunks: no weighted copy of the chunk's own blocks
            gram = jnp.zeros((size, o.q, o.q))
            for start in range(0, n, r):
                z = chunk.Z[:, start : start + r]
                weighted = w[:, start : start + z.shape[1]]
                gram = gram + jnp.einsum("cnq,cn,cnr->cqr", z, weighted, z)
            if o.Q_own is not None:  # back from the eigenbasis: diag(Q G Q')
                own = jnp.einsum("qa,cab,qb->cq", o.Q_own, gram, o.Q_own)
            else:
                own = jnp.diagonal(gram, axis1=1, axis2=2)
            out[group, o.p :] = np.asarray(own)[:k]
        del chunk
    return out


def _intercept_weights(lik: Likelihood, Y: Any, aux: Any, weight: Any) -> Any:
    """Each response's working weights at its intercept-only fit on its rows
    of weight above zero, 0 elsewhere, shape ``(c, n_pad)``: the Poisson's
    mean ``exp(aux) sum(y) / sum(exp(aux))``, the Bernoulli's ``p (1 - p)``
    with ``p`` the mean of ``y``.

    These are not mgcv's weights (:func:`initial_penalties` says how they
    differ)."""
    W = jnp.broadcast_to(weight, Y.shape)
    if isinstance(lik, Poisson):
        exposure = W * jnp.exp(aux)[None, :]
        rate = jnp.sum(W * Y, axis=1) / jnp.sum(exposure, axis=1)
        return rate[:, None] * exposure
    p = jnp.sum(W * Y, axis=1) / jnp.sum(W, axis=1)
    return (p * (1.0 - p))[:, None] * W


def initial_penalties(o: Responses, held: dict[int, float]) -> np.ndarray:
    """mgcv's starting log penalties (``initial.sp``'s rule on the diagonal
    of a weighted Gram), pooled over the responses, at weights that differ
    from mgcv's (below).

    With ``xx_j`` the mean over the responses of the diagonal of
    ``D_b' W_b D_b`` (``D_b = [X | Z_b]`` as given, ``W_b`` the working
    weights of response ``b``'s intercept-only fit), block ``i``'s penalty is
    ``mean(xx_j) / mean(S_i,jj)`` over its penalized columns (those whose row,
    column and diagonal of ``|S_i|`` exceed ``eps^0.8 max|S_i|``); then every
    free block's penalty is multiplied by 10 while the mean over the free
    blocks' penalized columns of ``xx_j / (xx_j + s_j)`` (``s_j`` the free
    blocks' summed ``penalty S_i,jj``) is above :data:`INITIAL_SHARE`, and
    divided by 10 while it is below, each at most
    :data:`INITIAL_MAX_SCALINGS` times. A held block keeps its penalty
    ``exp(held)`` and is left out of that share, even on columns it shares
    with a free block: its penalty does not scale, so its columns would bound
    the share away from 0 or 1 and the loops might not end. With no held
    block this is ``initial.sp``'s rule. Our
    penalty ``exp(rho) S`` and mgcv's ``sp S`` enter the Hessian alike
    (``X'WX + exp(rho) S`` against ``2 (X'WX + sp S)``), so ``rho = log(sp)``,
    clipped to ``LOG_PENALTY_BOUNDS``.

    The weights differ from mgcv's. mgcv weights the design at ``mustart``,
    the means ``family$initialize`` sets row by row (``initial.spg`` for
    ``gam``; ``bgam.fitd``'s first iteration, whose ``X'WX`` it gives to
    ``initial.sp`` with ``XX = TRUE``, for ``bam``): ``w_i = mu_i`` at
    ``mu_i = y_i + 0.1`` for the Poisson (log link; the offset is not used),
    and ``w_i = mu_i (1 - mu_i)`` at ``mu_i = (y_i + 0.5) / 2``, that is
    ``0.1875`` on every row, for the Bernoulli. Here the weights are those of
    each response's intercept-only fit (:func:`_intercept_weights`): for the
    Poisson ``exp(offset_i)`` times the response's mean rate on every row,
    not ``y_i + 0.1`` (weight on the rows with events), and for the
    Bernoulli ``p (1 - p)`` with ``p`` the response's mean, not ``0.1875``.
    Only the start differs: the fixed point of the interleaved iteration and
    the REML optimum are the same where they are unique, but a block whose
    score is flat toward a bound stops at a value that depends on the start,
    and a score with two optima can end in either. Matching mgcv would be a
    change of these weights alone; it is not made because it would move
    every start of the default path.

    Returns
    -------
    np.ndarray, shape (m,)
    """
    return initial_from_diagonal(o, weighted_diagonals(o).mean(axis=0), held)


def initial_from_diagonal(
    o: Responses, xx: np.ndarray, held: dict[int, float]
) -> np.ndarray:
    """:func:`initial_penalties` from ``xx``, shape ``(P,)``, the diagonal
    of the weighted Gram it is given."""
    m, P = len(o.blocks), o.n_columns
    sp = np.zeros(m)
    s_free = np.zeros(P)
    penalized = np.zeros(P, dtype=bool)
    for i, block in enumerate(o.blocks):
        if i in held:
            sp[i] = np.exp(held[i])
            continue
        S = np.abs(block.S)
        threshold = np.finfo(float).eps ** 0.8 * S.max()
        ind = (S.mean(axis=1) > threshold) & (S.mean(axis=0) > threshold)
        ind &= np.diag(S) > threshold
        diagonal = np.diag(block.S)
        columns = block.columns
        penalized[columns] |= ind
        size_s = np.mean(diagonal[ind])
        if not size_s > 0:
            raise ValueError(f"block {i}: its penalty's diagonal is not positive")
        sp[i] = np.mean(xx[columns][ind]) / size_s
        s_free[columns] += sp[i] * diagonal
    # the free blocks' penalized columns only: a held block's penalty does not
    # scale, so its columns would bound the share away from 0 or 1
    use = (s_free > 0) & penalized & (xx > 0)
    free = np.array([i not in held for i in range(m)])
    scale = 1.0

    def share(scale: float) -> float:
        return float(np.mean(xx[use] / (xx[use] + scale * s_free[use])))

    if use.any():
        for _ in range(INITIAL_MAX_SCALINGS):
            if not share(scale) > INITIAL_SHARE:
                break
            scale *= 10.0
        for _ in range(INITIAL_MAX_SCALINGS):
            if not share(scale) < INITIAL_SHARE:
                break
            scale /= 10.0
    sp[free] *= scale
    lo, hi = LOG_PENALTY_BOUNDS
    with np.errstate(divide="ignore"):
        return np.clip(np.log(sp), lo, hi)


def grid_responses(Y: Any, indices: np.ndarray, n: int) -> np.ndarray:
    """``n`` of the responses ``indices`` spread over their totals: the
    positions (in ``indices``) of the responses at ``n`` evenly spaced ranks
    of the totals ``Y[b].sum()`` (ties by position), from the lowest to the
    highest, in increasing position.

    Parameters
    ----------
    Y : array, shape (B, n_rows)
    indices : np.ndarray of int, shape (k,)
    n : int
        At least 1; all of ``indices`` when ``n >= k``.

    Returns
    -------
    np.ndarray of int, shape (min(n, k),)
    """
    if n < 1:
        raise ValueError(f"grid_subset {n} is below 1")
    k = indices.size
    if n >= k:
        return np.arange(k)
    totals = np.array([float(np.sum(Y[b], dtype=float)) for b in indices.tolist()])
    order = np.argsort(totals, kind="stable")
    ranks = np.round(np.linspace(0, k - 1, n)).astype(int)
    return np.sort(order[ranks])


def _in_null_space(o: Responses, edf: np.ndarray) -> np.ndarray:
    """Per block, True when every row of ``edf`` (shape ``(k, m)``) is within
    ``NULL_SPACE_EDF_TOL`` of the block's null-space dimension."""
    return np.all(edf - o.null_dim <= NULL_SPACE_EDF_TOL, axis=0)


def screen(
    responses: Responses, reference: np.ndarray
) -> tuple[np.ndarray, np.ndarray, list[NewtonFit]]:
    """Fit every response at ``reference`` from zero, a fit at the step limit
    continued (:func:`continued`): the responses whose fit converged, those
    set aside and why (:func:`sorted_by_fit`); and every response's fit
    there (in the fits' basis).

    Raises
    ------
    ValueError
        If a response's design is not identified (naming it and the columns
        that take part), or no response converges.
    """
    o = responses
    S = summed(penalty_stack(o.basis, reference, o.n_columns))

    def fit(indices, starts):
        return o.fit(indices, S, starts, lambda chunk, fits, *_: fits)

    fits = continued(fit(np.arange(o.n_responses), None), fit)
    kept, set_aside, reasons = sorted_by_fit(o, fits, reference)
    return kept, set_aside, reasons, fits


def continued(
    fits: Sequence[NewtonFit],
    refit: Callable[[np.ndarray, np.ndarray], list[NewtonFit]],
) -> list[NewtonFit]:
    """``fits`` (in the fits' basis) with each fit that stopped at the step
    limit continued from its coefficients, the same problem, by
    ``refit(indices, starts)`` (starts shape ``(k, P)``), for at most
    :data:`SCREEN_CONTINUATION_ROUNDS` rounds, until it ends otherwise
    (converged, no finite maximum, ...). A continued fit's ``n_iter`` is its
    steps in all. The other fits are returned as they are: from zero a fit
    travels at most ``MAX_STEP_LENGTH`` per step, and a finite maximum
    farther than that times ``newton.NEWTON_MAX_STEPS`` is out of a single
    fit's reach."""
    fits = list(fits)
    for _ in range(SCREEN_CONTINUATION_ROUNDS):
        limited = np.array(
            [b for b, fit in enumerate(fits) if fit.status == STEP_LIMIT], dtype=int
        )
        if not limited.size:
            break
        starts = np.stack([fits[b].beta for b in limited.tolist()])
        for b, fit in zip(limited.tolist(), refit(limited, starts), strict=True):
            fits[b] = replace(fit, n_iter=fits[b].n_iter + fit.n_iter)
    return fits


def sorted_by_fit(
    o: Responses, fits: Sequence[NewtonFit], reference: np.ndarray
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """The responses whose fit at ``reference`` (shape ``(m,)``, or one row
    per response, ``(B, m)``) converged, those set aside (every other status
    but a design not identified: no finite maximum, the step limit after the
    continuation, a numerical failure), and why each was set aside: its
    status, steps and reference log penalties.

    Raises
    ------
    ValueError
        If a response's design is not identified (naming it and the columns
        that take part), or no response converges.
    """
    kept, set_aside, reasons = [], [], []
    for b, fit in enumerate(fits):
        row = reference if reference.ndim == 1 else reference[b]
        if fit.converged:
            kept.append(b)
        elif fit.status == NOT_IDENTIFIED:
            columns = named_coordinates(
                rotate_by_eigenvectors(o.blocks, fit.unidentified)
            )
            raise ValueError(
                f"response {b}: design not identified at the reference log "
                f"penalties {row} (the columns taking part: "
                f"{columns.tolist()}); leave the response out or change its own block"
            )
        else:
            set_aside.append(b)
            reasons.append(
                f"{fit.status} after {fit.n_iter} Newton steps at its reference "
                f"log penalties {np.round(row, 3).tolist()}"
            )
    if not kept:
        raise ValueError(
            f"no response has a finite maximum at the reference log penalties "
            f"{reference}"
        )
    return np.array(kept, dtype=int), np.array(set_aside, dtype=int), tuple(reasons)


def pooled_result(
    responses: Responses,
    free: np.ndarray,
    kept: np.ndarray,
    set_aside: np.ndarray,
    reference: np.ndarray,
    rho: np.ndarray,
    kept_scores: Sequence[RemlScore],
    score: float,
    gradient: np.ndarray,
    start_score: float,
    n_steps: int,
    n_points: int,
    failures: Counter[tuple[int, str]],
    on_grid: np.ndarray,
    record: InterleavedSearch | None,
) -> PooledResponseFit:
    """The :class:`PooledResponseFit` at ``rho`` (shape ``(m,)``): the
    responses in the choice with their scores ``kept_scores`` (in the fits'
    basis), the set-aside ones fitted there now; every fit rotated back."""
    by_response: dict[int, RemlScore] = dict(
        zip(kept.tolist(), kept_scores, strict=True)
    )
    if set_aside.size:
        S = summed(penalty_stack(responses.basis, rho, responses.n_columns))
        then = scored(
            responses, np.float64(log_pseudo_determinant(responses.basis, rho))
        )
        scores = responses.fit(set_aside, S, None, then)
        by_response.update(zip(set_aside.tolist(), scores, strict=True))
    ordered = [by_response[b] for b in range(responses.n_responses)]
    final = response_fits(responses, ordered, rotate_back=True)
    m = len(responses.blocks)
    held_mask = np.ones(m, dtype=bool)
    held_mask[free] = False
    return PooledResponseFit(
        rho=rho,
        score=score,
        gradient=gradient,
        at_boundary=at_boundary(rho),
        held=held_mask,
        in_null_space=_in_null_space(responses, final.edf[kept]),
        responses=final,
        in_choice=kept,
        set_aside=set_aside,
        reference_rho=reference,
        start_score=start_score,
        n_grid_points=n_points,
        grid_failures=by_status(failures),
        n_outer_steps=n_steps,
        grid_responses=on_grid,
        interleaved=record,
    )
