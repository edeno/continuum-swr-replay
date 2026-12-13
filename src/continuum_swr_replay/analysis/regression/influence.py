"""How much each group of a fit's rows moves the fit: leave-one-group-out
influence and leverage from one Newton step at the stored fit, with no refit.

A fit (:mod:`.newton`) minimizes ``F(b) = -l(b) + b' S b / 2``, ``S`` the summed
penalty ``sum_j exp(rho_j) S_j`` (:func:`.reml.assemble_penalty`), so at its
solution ``b`` the gradient ``X' u - S b`` is zero, ``u`` the rows' score with
respect to the linear predictor (``Likelihood._jax_score``). With ``I`` the
information at ``b`` (``R' R``, ``R`` the information-weighted design,
``Likelihood.weighted_design``) and ``A = I + S`` (the fit's ``A``; the
record's covariance is ``A^-1``), a group ``g`` of rows has its score
``s_g = X_g' u_g`` and its information ``I_g = R_g' R_g``. The fit without the
group, the penalties held, has at ``b`` the gradient ``-s_g`` and the curvature
``A - I_g``, so one Newton step from ``b`` gives::

    d_g = b_(-g) - b  ~=  -(A - I_g)^-1 s_g

exact for a likelihood quadratic in ``b`` (the Gaussian). ``-A^-1 s_g`` is the
first-order form (:attr:`GroupInfluence.first_order`); it misses the
group's own curvature and is far off for a group that holds much of the
information. Per group also:

- its leverage ``tr(A^-1 I_g)``: the group's share of the fit's effective
  degrees of freedom; the leverages of a partition of the rows sum to the
  fit's ``tr(A^-1 I)`` (``reml.RemlScore.edf_total``);
- its distance ``d_g' A d_g`` (Cook's distance in the fit's own metric, not
  divided by the number of coefficients).

Under the grouped softmax the information is a sum over events, so a group
must hold whole events: a partition that splits an event is refused.

The computation is in the whitened coordinates of ``A = L L'``: with
``Z = R L^-T`` (rows ``z_i = L^-1 r_i``) and ``t_g = L^-1 s_g``,
``A - I_g = L (I - Z_g' Z_g) L'``, so ``d_g = -L^-T (I - Z_g' Z_g)^-1 t_g``,
``d_g' A d_g = |(I - Z_g' Z_g)^-1 t_g|^2`` and the leverage is
``|Z_g|_F^2``. A group of ``n_g`` rows is solved in the smaller of its row
space and the coefficients' (``K = Z_g Z_g'`` of size ``n_g`` with
``(I - Z_g' Z_g)^-1 t = t + Z_g' (I - K)^-1 Z_g t``, or ``Z_g' Z_g`` of size
``p``): its eigenvalues lie in ``(0, 1]`` when ``A - I_g`` is positive
definite. A group with the smallest of them below
:data:`NOT_IDENTIFIED_TOL` (the group alone identifies a direction of the
coefficients the rest of the rows and the penalty leave free: a session's own
level with one visit) has no change and no distance (NaN), its leverage, and
the reason :data:`NOT_IDENTIFIED_WITHOUT_GROUP`.

The groups are a loop in NumPy, each one ``(m, m)`` matrix, ``m`` the smaller
of its rows and the coefficients: its smallest eigenvalue (LAPACK, without
the eigenvectors, a fifth of their cost) and a Cholesky solve, with BLAS at
one thread (``threadpoolctl``): beside JAX's CPU threads, eight BLAS threads
made each of these small calls 10 to 20 times slower. Measured
(2026-12-03, 16 cores, a Gaussian fit of 10,000 groups): 600 coefficients,
groups of 50 rows 21 s (peak 15 GB), of 200 rows 115 s (58 GB); 1,500
coefficients, 50 rows 51 s (37 GB), 200 rows 207 s (142 GB); the memory is
a few copies of the ``(n_rows, p)`` design (``X``, ``R``, ``Z``). No batching
across groups is needed. The score is the family's JAX kernel, the weighted
design the family's public method. It knows nothing of the task. :func:`fit_penalty` gives the
penalty of a stored fit (its blocks and log penalties) from its design and
record, and :func:`term_shifts` the change of each term in standard-error units.

The step is the leave-one-out change only at the fit's solution, so ``b`` is
checked first: its Newton decrement must be below the fitter's
``NEWTON_DECREMENT_TOL``. The fitter stops on the decrement in each penalty
block's eigenbasis (``reml``), and the check takes it there too
(:func:`_newton_decrement`): in the design's own coordinates its rounding
alone exceeds the tolerance at a fit with a penalty near ``exp(20)``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import numpy as np
import scipy.linalg
from threadpoolctl import threadpool_limits

from .constants import NEWTON_DECREMENT_TOL
from .design import (
    Design,
)
from .likelihoods import Gaussian, GroupedSoftmax, Likelihood
from .padding import pad_values
from .record import FitRecord, PenaltySet
from .reml import PenaltyBlock, assemble_penalty, positions, rotate_by_eigenvectors
from .runtime import float64_kernel, in_float64

__all__ = [
    "NOT_IDENTIFIED_TOL",
    "NOT_IDENTIFIED_WITHOUT_GROUP",
    "FitPenalty",
    "GroupInfluence",
    "fit_penalty",
    "group_influence",
    "term_shifts",
]

#: A group whose ``I - Z_g' Z_g`` (module docstring) has an eigenvalue below
#: this is not left out by a step: ``A - I_g`` is singular to rounding.
NOT_IDENTIFIED_TOL = 1e-8

#: The reason of a group whose removal leaves a direction of the coefficients
#: free (``A - I_g`` not positive definite).
NOT_IDENTIFIED_WITHOUT_GROUP = (
    "not identified without the group: the other rows and the penalty leave "
    "a direction of the coefficients free (A - I_g not positive definite)"
)


class GroupInfluence(NamedTuple):
    """The influence of each group of a fit's rows (:func:`group_influence`).

    Attributes
    ----------
    groups : np.ndarray, shape (n_groups,)
        The group labels, sorted (``np.unique``).
    rows : np.ndarray of int, shape (n_groups,)
        The rows of each group.
    change : np.ndarray, shape (n_groups, p)
        The one-step change ``b_(-g) - b`` of every coefficient; NaN for a
        column inactive in the fit and for a group not computed.
    first_order : np.ndarray, shape (n_groups, p)
        ``-A^-1 s_g``, NaN likewise (inactive columns only).
    leverage : np.ndarray, shape (n_groups,)
        ``tr(A^-1 I_g)``.
    distance : np.ndarray, shape (n_groups,)
        ``d_g' A d_g``; NaN for a group not computed.
    smallest_eigenvalue : np.ndarray, shape (n_groups,)
        The smallest eigenvalue of ``I - Z_g' Z_g`` (1 for a group with no
        information).
    reason : np.ndarray of str, shape (n_groups,)
        Empty for a computed group; else :data:`NOT_IDENTIFIED_WITHOUT_GROUP`.
    """

    groups: np.ndarray
    rows: np.ndarray
    change: np.ndarray
    first_order: np.ndarray
    leverage: np.ndarray
    distance: np.ndarray
    smallest_eigenvalue: np.ndarray
    reason: np.ndarray


class FitPenalty(NamedTuple):
    """A fit's penalty as the fitter takes it (:func:`fit_penalty`): its
    blocks and their log penalties, summed to ``S = sum_j exp(rho_j) S_j``.

    Attributes
    ----------
    blocks : sequence of PenaltyBlock
        The blocks over the fit's coefficients (all of them, inactive
        columns included); a block whose coefficients are all NaN is not in
        the fit and is left out.
    log_penalties : np.ndarray, shape (m,)
        ``rho_j`` of each block, on the scale of the log-likelihood (for the
        Gaussian, the residual-sum-of-squares penalty's less the log scale).
    """

    blocks: tuple[PenaltyBlock, ...]
    log_penalties: np.ndarray


def _active_blocks(
    blocks: tuple[PenaltyBlock, ...], rho: np.ndarray, active: np.ndarray
) -> tuple[list[PenaltyBlock], np.ndarray]:
    """The blocks on the active columns and their log penalties, shape
    ``(m_active,)``, as the fitter restricts them
    (``reml._PreparedSession``). A block whose columns are all inactive is
    left out (a copy for a session without fitted rows: not in the fit); a
    block with some of its columns inactive is refused, since the fitter
    never makes part of a block inactive."""
    position = positions(active)
    kept, kept_rho = [], []
    for block, r in zip(blocks, rho, strict=True):
        on = active[block.columns]
        if not on.any():
            continue
        if not on.all():
            raise ValueError(
                f"penalty block on columns {block.columns.tolist()} has NaN "
                "coefficients on part of its columns: the fitter never makes "
                "part of a block inactive"
            )
        kept.append(block.at_columns(position[block.columns]))
        kept_rho.append(r)
    return kept, np.array(kept_rho, dtype=float)


def _newton_decrement(
    blocks: list[PenaltyBlock],
    rho: np.ndarray,
    R: np.ndarray,
    score: np.ndarray,
    b: np.ndarray,
) -> float:
    """The Newton decrement ``g' A^-1 g / 2`` at ``b``, taken where the fitter
    takes it: in each block's eigenbasis (``Q``, ``reml.rotate_by_eigenvectors``),
    with the penalty ``diag(eigenvalues)``, exactly zero on its null space
    (``PenaltyBlock.in_eigenbasis``). There ``g = Q' X' u - S_Q Q' b`` and
    ``A = Q' R' R Q + S_Q``. The decrement does not depend on the coordinates,
    but its rounding does: in the design's own coordinates ``S b`` sums terms
    of up to ``exp(rho) |S_j| |b|`` (``exp(20)`` at the upper bound) that
    cancel on the blocks' null spaces, and the rounding of that sum, through
    a weakly identified direction of ``A``, made decrements of 3e-10 to
    1.1e-8 on a tiny content run's fits whose decrement is about 1e-17 in the
    eigenbasis (2026-12-13; it changes with the number of threads). ``score`` is
    ``X' u``, shape ``(p,)``; ``R`` the weighted design, shape ``(n, p)``."""
    p = b.size
    S = assemble_penalty([block.in_eigenbasis for block in blocks], rho, p)
    rotated = rotate_by_eigenvectors(blocks, R.T, inverse=True)  # Q' R'
    gradient = rotate_by_eigenvectors(blocks, score, inverse=True) - S @ (
        rotate_by_eigenvectors(blocks, b, inverse=True)
    )
    try:
        L = scipy.linalg.cholesky(rotated @ rotated.T + S, lower=True)
    except np.linalg.LinAlgError as error:
        raise ValueError("A = I + S is not positive definite at the fit") from error
    half = scipy.linalg.solve_triangular(L, gradient, lower=True)
    return float(half @ half) / 2.0


@float64_kernel(static_argnames=("lik",))
def _score_kernel(lik, eta, y, aux, weight):
    return lik._jax_score(eta, y, aux, weight)


def _score(lik: Likelihood, y: np.ndarray, aux: object, eta: np.ndarray) -> np.ndarray:
    """``dl/deta`` of each row, shape ``(n_rows,)``, from the family's kernel
    on the padded rows."""
    rows = lik.pad(np.empty((y.size, 0)), y, aux)
    eta = pad_values(eta, rows.n_real, rows.y.size, "eta")
    return np.array(_score_kernel(lik, eta, rows.y, rows.aux, rows.weight))[
        : rows.n_real
    ]


def _check_events_whole(groups: np.ndarray, events: np.ndarray) -> None:
    """Refuse a partition under the grouped softmax that splits an event
    (``events`` the sorted event id of each row)."""
    starts = np.flatnonzero(np.r_[True, events[1:] != events[:-1]])
    low = np.minimum.reduceat(groups, starts)
    high = np.maximum.reduceat(groups, starts)
    split = low != high
    if split.any():
        raise ValueError(
            f"{int(split.sum())} event(s) have rows in two groups or more: under "
            "the grouped softmax a group must hold whole events (its information "
            "is a sum over events)"
        )


def _smallest_and_solve(M: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, float]:
    """``M^-1 t`` for a symmetric ``M`` and its smallest eigenvalue; NaN
    below :data:`NOT_IDENTIFIED_TOL`. The eigenvalue alone (a fifth of the
    cost of the eigenvectors), then a Cholesky solve."""
    smallest = float(scipy.linalg.eigh(M, eigvals_only=True, subset_by_index=[0, 0])[0])
    if smallest < NOT_IDENTIFIED_TOL:
        return np.full(t.size, np.nan), smallest
    return scipy.linalg.cho_solve(scipy.linalg.cho_factor(M), t), smallest


def _solve_group(Zg: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, float]:
    """``(I - Zg' Zg)^-1 t`` and the smallest eigenvalue of ``I - Zg' Zg``
    (NaN solution below :data:`NOT_IDENTIFIED_TOL`), in the smaller space."""
    n_rows, p = Zg.shape
    if n_rows < p:
        inner, smallest = _smallest_and_solve(np.eye(n_rows) - Zg @ Zg.T, Zg @ t)
        return t + Zg.T @ inner, smallest
    return _smallest_and_solve(np.eye(p) - Zg.T @ Zg, t)


@in_float64
def group_influence(
    lik: Likelihood,
    X: np.ndarray,
    y: np.ndarray,
    aux: object,
    beta: np.ndarray,
    penalty: FitPenalty,
    groups: np.ndarray,
) -> GroupInfluence:
    """The one-step leave-one-group-out influence of every group of a fit's rows.

    Parameters
    ----------
    lik : Likelihood
    X : np.ndarray, shape (n_rows, p)
        The fit's design on its rows.
    y : np.ndarray, shape (n_rows,)
    aux : object
        The family's aux, as the fit took it (the offset; the sorted event
        id of each row under the grouped softmax; the scale of the Gaussian).
    beta : np.ndarray, shape (p,)
        The fit's coefficients; NaN on a column inactive in the fit, which
        is left out (its change NaN).
    penalty : FitPenalty
        The fit's penalty blocks and log penalties (:func:`fit_penalty`), on
        the scale of the log-likelihood (for the Gaussian, the
        residual-sum-of-squares penalty of ``reml`` divided by the scale).
    groups : np.ndarray of int, shape (n_rows,)
        Each row's group: any partition of the rows (a visit; or a set of
        visits left out as one deletion).

    Returns
    -------
    GroupInfluence

    Raises
    ------
    ValueError
        If the shapes do not match, a grouped-softmax group splits an event,
        part of a penalty block's coefficients is NaN, ``A`` is not positive
        definite, or ``beta`` is not the fit's solution at the penalty (its
        Newton decrement ``g' A^-1 g / 2``, taken in the blocks' eigenbasis
        as the fitter takes it, :func:`_newton_decrement`, above the
        fitter's ``NEWTON_DECREMENT_TOL``: the wrong penalty, rows or
        coefficients).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    beta = np.asarray(beta, dtype=float)
    groups = np.asarray(groups)
    n, p = X.shape
    if y.shape != (n,) or groups.shape != (n,) or beta.shape != (p,):
        raise ValueError(
            f"y {y.shape}, groups {groups.shape} and beta {beta.shape} for a "
            f"design of shape {X.shape}"
        )
    rho = np.asarray(penalty.log_penalties, dtype=float)
    S = assemble_penalty(penalty.blocks, rho, p)
    labels, code = np.unique(groups, return_inverse=True)
    if isinstance(lik, GroupedSoftmax):
        _check_events_whole(code, np.asarray(aux))
    active = np.isfinite(beta)
    blocks, active_rho = _active_blocks(tuple(penalty.blocks), rho, active)
    Xa, b, Sa = X[:, active], beta[active], S[np.ix_(active, active)]
    eta = Xa @ b
    u = _score(lik, y, aux, eta)
    R = lik.weighted_design(Xa, y, aux, eta)
    if isinstance(lik, Gaussian):  # its weighted design is at unit scale
        R = R / np.sqrt(float(aux))
    A = R.T @ R + Sa
    try:
        L = scipy.linalg.cholesky(A, lower=True)
    except np.linalg.LinAlgError as error:
        raise ValueError("A = I + S is not positive definite at the fit") from error
    decrement = _newton_decrement(blocks, active_rho, R, Xa.T @ u, b)
    if decrement > NEWTON_DECREMENT_TOL:
        raise ValueError(
            f"beta is not the fit's solution at this penalty: Newton decrement "
            f"{decrement:.3g} above {NEWTON_DECREMENT_TOL:g} (wrong penalty, rows "
            "or coefficients)"
        )
    order = np.argsort(code, kind="stable")
    sizes = np.bincount(code, minlength=labels.size)
    bounds = np.r_[0, np.cumsum(sizes)]
    score_sums = np.add.reduceat(Xa[order] * u[order, None], bounds[:-1])
    T = scipy.linalg.solve_triangular(L, score_sums.T, lower=True).T
    Z = scipy.linalg.solve_triangular(L, R[order].T, lower=True).T
    W = np.empty_like(T)
    smallest = np.empty(labels.size)
    with threadpool_limits(1, user_api="blas"):  # module docstring: the cost
        for g in range(labels.size):
            W[g], smallest[g] = _solve_group(Z[bounds[g] : bounds[g + 1]], T[g])
    leverage = np.add.reduceat(np.sum(Z * Z, axis=1), bounds[:-1])

    def back(V: np.ndarray) -> np.ndarray:
        out = np.full((labels.size, p), np.nan)
        out[:, active] = -scipy.linalg.solve_triangular(
            L, V.T, lower=True, trans="T", check_finite=False
        ).T
        return out

    computed = smallest >= NOT_IDENTIFIED_TOL
    return GroupInfluence(
        groups=labels,
        rows=sizes,
        change=back(W),
        first_order=back(T),
        leverage=leverage,
        distance=np.where(computed, np.sum(W * W, axis=1), np.nan),
        smallest_eigenvalue=smallest,
        reason=np.where(computed, "", NOT_IDENTIFIED_WITHOUT_GROUP).astype(object),
    )


def fit_penalty(design: Design, record: FitRecord) -> FitPenalty:
    """The penalty of a stored fit over the record's coefficients: the blocks
    of the unit's design copied for the fit's sessions
    (``Design.for_sessions``), each at the log penalty the fit used (the
    design's, with the values the fit chose by REML from the record's
    ``log_penalty``).

    Parameters
    ----------
    design : Design
        The unit's design, as its fit was built (before the copies).
    record : FitRecord
        The unit's fit.

    Raises
    ------
    ValueError
        If the design's coefficients, with the fit's sessions, are not the
        record's.
    """
    chosen = {
        name: float(entry["log_penalty"])
        for name, entry in record.log_penalty.items()
        if entry["set"] == PenaltySet.REML
    }
    full = design.with_log_penalties(chosen).for_sessions(record.session_keys)
    if tuple(full.coef_names) != tuple(record.coef_names):
        raise ValueError("the design's coefficients are not the record's")
    return FitPenalty(tuple(full.blocks), np.asarray(full.log_penalties, dtype=float))


def term_shifts(
    change: np.ndarray, covariance: np.ndarray, terms: Mapping[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Each term's change in standard-error units, ``sqrt(d_T' V_TT^-1 d_T)``.

    Parameters
    ----------
    change : np.ndarray, shape (n_groups, p)
        :attr:`GroupInfluence.change`.
    covariance : np.ndarray, shape (p, p)
        The fit's covariance (the record's ``vcov``, ``A^-1``); NaN on an
        inactive column.
    terms : mapping of str to np.ndarray of int
        Each term's columns (``Design.term_columns``).

    Returns
    -------
    dict
        Term -> shape ``(n_groups,)``; NaN for a group not computed. A term
        whose columns are all inactive is left out; an inactive column of a
        term is left out of its shift.
    """
    change = np.asarray(change, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    out = {}
    for name, columns in terms.items():
        columns = np.asarray(columns)
        columns = columns[np.isfinite(np.diagonal(covariance)[columns])]
        if not columns.size:
            continue
        factor = scipy.linalg.cho_factor(covariance[np.ix_(columns, columns)])
        D = change[:, columns]
        out[name] = np.sqrt(np.sum(D * scipy.linalg.cho_solve(factor, D.T).T, axis=1))
    return out
