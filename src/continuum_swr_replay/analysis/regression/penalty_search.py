"""The penalty strengths shared by the sessions: the search over the log penalties
by pooled REML, whose score and derivatives are :mod:`.reml`'s.

:func:`select_penalties` chooses the strengths: it sets aside the sessions
without a finite maximum, searches from a grid by Newton on ``rho`` with the
exact Hessian, and refits the sessions set aside (its docstring states the
rules) by :func:`refit_session`, which a per-session fit at given penalties
calls too. :func:`fit_at_penalties` fits at given strengths without a search.

The search is Newton on ``rho`` with the exact Hessian of the pooled score
(:func:`search_log_penalties`), from the best point of a grid
(:func:`grid_start`); a search with held blocks takes the derivatives in the
free log penalties only.
"""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import StrEnum

import numpy as np

from .constants import (
    AT_BOUNDARY_MARGIN,
    LOG_PENALTY_BOUNDS,
    MAX_FAILING_SHARE,
    MAX_STEP_HALVINGS,
    REFIT_MAX_ROUNDS,
    REML_DECREMENT_TOL,
    REML_EIGEN_FLOOR,
    REML_GRID_CENTER,
    REML_GRID_PASSES,
    REML_GRID_POINTS,
    REML_MAX_STEPS,
    check_log_penalty,
)
from .likelihoods import Likelihood
from .newton import (
    NO_FINITE_MAXIMUM,
    NOT_IDENTIFIED,
    rounding_slack,
)
from .reml import (
    PenaltyBlock,
    PooledScore,
    RemlScore,
    SessionData,
    check_active,
    labeled_score,
    pooled_failure,
    pooled_reml,
    pooled_reml_at_indices,
    session_failure,
    session_label,
)
from .runtime import in_float64

__all__ = [
    "ALONG_THE_INTERCEPT",
    "PenaltySearch",
    "PenaltySearchNotConverged",
    "PooledFit",
    "RefitEnd",
    "SessionRefit",
    "SetAsideSession",
    "fit_at_penalties",
    "refine_penalties",
    "refit_session",
    "select_penalties",
]


class PenaltySearchNotConverged(ValueError):
    """A penalty search that did not converge from its start: no finite REML
    score at the start, no stationary point within ``REML_MAX_STEPS`` steps,
    or a step that no halving accepts. Another start (the grid) may reach
    one; any other error of a search is not of this kind."""


@dataclass(frozen=True)
class SetAsideSession:
    """A session left out of the penalty choice and refitted after the search,
    by the rules of :func:`select_penalties`.

    Attributes
    ----------
    index : int
        Its place among the sessions given.
    name : str or None
        ``SessionData.name``.
    reference : RemlScore
        Its score and fit at the reference point.
    refit : SessionRefit
        Its refit at the chosen log penalties (:func:`refit_session`).
    """

    index: int
    name: str | None
    reference: RemlScore
    refit: SessionRefit

    @property
    def refits(self) -> tuple[RemlScore, ...]:
        """Its fits at the chosen log penalties, in order: as given, then
        after each round of columns made inactive."""
        return self.refit.refits

    @property
    def left_out(self) -> np.ndarray:
        """The columns made inactive in its last refit, in the order they
        were, shape ``(k,)``."""
        return self.refit.left_out

    @property
    def reason(self) -> str:
        """How it ended, in words."""
        return self.refit.reason

    @property
    def fitted(self) -> bool:
        """True when its last fit at the chosen log penalties converged."""
        return self.refits[-1].fit.converged


@dataclass(frozen=True)
class PenaltySearch:
    """How :func:`select_penalties` or :func:`refine_penalties` found ``rho``.

    There is one only for a converged search (the Newton decrement on the
    log penalties below ``REML_DECREMENT_TOL``; a term at a bound whose
    gradient points out of the bounds is held there): a search that does not
    converge raises.

    Attributes
    ----------
    reference_rho : np.ndarray, shape (m,)
        Where every session was fitted before the search: the sessions whose
        fit has no finite maximum there are set aside, and the search runs
        over the others.
    in_choice : np.ndarray of int, shape (n_in_choice,)
        The indices of the sessions whose scores chose the penalties (the
        pooled score's sessions); two models are compared on the same set.
    set_aside : tuple of SetAsideSession
        The sessions set aside, in order, each with its refits at the chosen
        penalties.
    start_score : float
        The pooled score where Newton started: the best grid point, or the
        given start.
    n_grid_points : int
        Grid points evaluated (0 for a given start).
    grid_failures : dict of str to int
        Grid points whose pooled score was not finite (an inner fit failed),
        counted by the status of their first failing session's fit.
    n_outer_steps : int
        Newton steps on ``rho`` taken.
    at_boundary : np.ndarray of bool, shape (m,)
        True for a term whose log penalty is within ``AT_BOUNDARY_MARGIN`` of
        a bound.
    """

    reference_rho: np.ndarray
    in_choice: np.ndarray
    set_aside: tuple[SetAsideSession, ...]
    start_score: float
    n_grid_points: int
    grid_failures: dict[str, int]
    n_outer_steps: int
    at_boundary: np.ndarray


@dataclass(frozen=True)
class PooledFit:
    """The sessions' fits at shared penalty strengths.

    Attributes
    ----------
    rho : np.ndarray, shape (m,)
        Log penalty strengths (for the Gaussian, on the residual-sum-of-squares
        scale).
    score : float
        Pooled REML score at ``rho`` over the sessions in the penalty choice
        only (``search.in_choice``; every session when the strengths were
        given), not those set aside: two models' scores are comparable only
        on the same set.
    gradient : np.ndarray or None, shape (m,)
        Its gradient there; None when the strengths were given.
    sessions : tuple of RemlScore
        One per session given, in order, each with its fit, covariance
        (``A^-1``, mgcv's ``Vp``), edf per block (mgcv's ``edf`` summed over
        the term's coefficients) and score; :func:`in_null_space` flags its
        terms shrunk to a line. A session set aside by the search
        (``search.set_aside``; not in ``search.in_choice``) and fitted
        afterward has its fit at ``rho`` (NaN at the columns its refit left
        out); one not fitted has NaN coefficients, covariance, edf, scale and
        score, and ``fit.status`` says how its last fit ended.
    search : PenaltySearch or None
        None when the strengths were given (:func:`fit_at_penalties`).
    """

    rho: np.ndarray
    score: float
    gradient: np.ndarray | None
    sessions: tuple[RemlScore, ...]
    search: PenaltySearch | None


class _Evaluator:
    """Pooled scores with each session warm-started from its last accepted
    fit, the derivatives in the log penalties of the blocks ``free`` only
    (every block when None)."""

    def __init__(
        self,
        lik: Likelihood,
        sessions: Sequence[SessionData],
        indices: Sequence[int],
        blocks: Sequence[PenaltyBlock],
        free: np.ndarray | None = None,
    ) -> None:
        self.lik, self.blocks, self.free = lik, blocks, free
        self.by_index = dict(zip(indices, sessions, strict=True))
        self.starts: list[np.ndarray | None] = [None] * len(sessions)

    def __call__(self, rho: np.ndarray, derivatives: bool) -> PooledScore:
        pooled = pooled_reml_at_indices(
            self.lik,
            list(self.by_index.values()),
            list(self.by_index),
            self.blocks,
            rho,
            self.starts,
            derivatives,
            self.free,
        )
        if np.isfinite(pooled.score):
            self.starts = [s.fit.beta for s in pooled.sessions]
        return pooled

    def failure(self, pooled: PooledScore) -> str | None:
        """Why ``pooled`` is infinite, in words; None when no session failed."""
        return pooled_failure(pooled, self.by_index)

    def label(self, index: int) -> str:
        """The label of the session at ``index`` among all sessions given."""
        return session_label(self.by_index[index], index)


class HeldEvaluator:
    """Pooled scores over the free log penalties, the held ones at their
    values: the gradient and Hessian of the free terms only, the only ones
    computed (``evaluate`` is made with the same ``free``)."""

    def __init__(self, evaluate: _Evaluator, full: np.ndarray, free: np.ndarray):
        self.evaluate, self.full, self.free = evaluate, full, free

    def expand(self, rho: np.ndarray) -> np.ndarray:
        """Every block's log penalty: ``rho`` at the free blocks."""
        out = self.full.copy()
        out[self.free] = rho
        return out

    def __call__(self, rho: np.ndarray, derivatives: bool) -> PooledScore:
        return self.evaluate(self.expand(rho), derivatives)

    def failure(self, pooled: PooledScore) -> str | None:
        return self.evaluate.failure(pooled)

    def label(self, index: int) -> str:
        return self.evaluate.label(index)


def _grid(m: int) -> list[np.ndarray]:
    """The grid points for one to three terms."""
    lo, hi = LOG_PENALTY_BOUNDS
    if m == 1:
        return [np.array([r]) for r in np.arange(lo, hi + 0.5)]
    return [np.array(point) for point in itertools.product(REML_GRID_POINTS, repeat=m)]


def grid_start(
    evaluate: _Evaluator, m: int
) -> tuple[np.ndarray, int, Counter[tuple[int, str]]]:
    """The best grid point, the number of points evaluated, and the points
    whose score was not finite counted by (first failing session, status).

    Raises
    ------
    ValueError
        If no grid point gives a finite score; the message names the sessions
        that failed and why.
    """
    best_rho, best_score, n_points = np.full(m, np.nan), np.inf, 0
    failures: Counter[tuple[int, str]] = Counter()

    def visit(rho: np.ndarray) -> None:
        nonlocal best_rho, best_score, n_points
        pooled = evaluate(rho, derivatives=False)
        n_points += 1
        if not np.isfinite(pooled.score):
            failures[pooled.failed_session, pooled.failed_status] += 1
        elif pooled.score < best_score:
            best_rho, best_score = rho, pooled.score

    if m <= 3:
        for rho in _grid(m):
            visit(rho)
    else:
        lo, hi = LOG_PENALTY_BOUNDS
        current = np.full(m, REML_GRID_CENTER)
        for _ in range(REML_GRID_PASSES):
            for j in range(m):
                for value in np.arange(lo, hi + 0.5):
                    rho = current.copy()
                    rho[j] = value
                    visit(rho)
                if np.isfinite(best_score):
                    current = best_rho.copy()
    if not np.isfinite(best_score):
        detail = "; ".join(
            f"{evaluate.label(index)}: {status} at {count} of {n_points} points"
            for (index, status), count in failures.items()
        )
        raise ValueError(
            f"no finite REML score on the grid over {LOG_PENALTY_BOUNDS}: no penalty "
            f"gives a converged inner fit in every session ({detail})"
        )
    return best_rho, n_points, failures


def _free(rho: np.ndarray, gradient: np.ndarray) -> np.ndarray:
    """The terms not held at a bound by a gradient pointing out of it."""
    lo, hi = LOG_PENALTY_BOUNDS
    return ~(((rho <= lo) & (gradient > 0)) | ((rho >= hi) & (gradient < 0)))


def _term_scale(hessian: np.ndarray) -> np.ndarray:
    """Per term, ``sqrt(max(1, |H_jj|))``: the Hessian divided by it on both
    sides has a diagonal of at most one."""
    return np.sqrt(np.maximum(1.0, np.abs(np.diag(hessian))))


@dataclass(frozen=True)
class _Curvature:
    """The Hessian of the pooled score on the free terms, decomposed once per
    outer step.

    With ``D = diag(_term_scale(H))``, ``eigenvalues`` and ``vectors`` are
    those of ``D^-1 H D^-1``, and ``floor`` is
    ``REML_EIGEN_FLOOR * max(1, max |eigenvalue|)``: a term of curvature at
    most one keeps the absolute floor ``REML_EIGEN_FLOOR``, and a stiff term
    does not set the floor of a weak one (floored over the whole Hessian, a
    term of curvature 1000 floored a term of curvature 2e-7 at 1e-3, and the
    search stopped eight units short of that term's optimum).
    """

    free: np.ndarray
    scale: np.ndarray
    eigenvalues: np.ndarray
    vectors: np.ndarray
    floor: float

    @classmethod
    def at(cls, rho: np.ndarray, current: PooledScore) -> _Curvature:
        """The curvature at ``rho`` on the terms not held at a bound."""
        free = _free(rho, current.gradient)
        hessian = current.hessian[np.ix_(free, free)]
        scale = _term_scale(hessian)
        if not free.any():
            return cls(free, scale, np.empty(0), np.empty((0, 0)), np.inf)
        eigenvalues, vectors = np.linalg.eigh(hessian / np.outer(scale, scale))
        floor = REML_EIGEN_FLOOR * max(1.0, float(np.max(np.abs(eigenvalues))))
        return cls(free, scale, eigenvalues, vectors, floor)

    def newton_step(self, gradient: np.ndarray) -> np.ndarray:
        """``-H~^-1 g`` on the free terms, with the scaled Hessian's
        eigenvalues made positive and floored; zero on the terms held at a
        bound."""
        step = np.zeros_like(gradient)
        if self.free.any():
            eigenvalues = np.maximum(np.abs(self.eigenvalues), self.floor)
            g = gradient[self.free] / self.scale
            step[self.free] = (
                -(self.vectors @ ((self.vectors.T @ g) / eigenvalues)) / self.scale
            )
        return step

    def downhill_probes(self, gradient: np.ndarray) -> list[np.ndarray]:
        """Steps along the direction of most negative curvature on the free
        terms, when the Hessian there is not positive semidefinite to the
        floor; empty otherwise. The probes are one scaled unit along the
        eigenvector, the downhill sign first."""
        if not self.free.any() or self.eigenvalues[0] >= -self.floor:
            return []
        direction = np.zeros_like(gradient)
        direction[self.free] = self.vectors[:, 0] / self.scale
        if gradient @ direction > 0:
            direction = -direction
        return [direction, -direction]


def _try_step(
    evaluate: _Evaluator,
    rho: np.ndarray,
    current: PooledScore,
    step: np.ndarray,
    max_halvings: int,
    slack: float = 0.0,
) -> tuple[np.ndarray, PooledScore] | str:
    """``step``, halved until the score does not rise by more than ``slack``.

    Returns the new point and its score, or why there is none: the step is
    empty (the bounds hold it), or no halving lowers the score.
    """
    scale, trial = 1.0, None
    for _ in range(max_halvings):
        candidate = np.clip(rho + scale * step, *LOG_PENALTY_BOUNDS)
        if np.array_equal(candidate, rho):
            return "its step is empty at the bounds"
        trial = evaluate(candidate, derivatives=True)
        if np.isfinite(trial.score) and trial.score <= current.score + slack:
            return candidate, trial
        scale *= 0.5
    reason = "no halving of its step lowered the pooled score"
    if trial is not None and trial.failed_session is not None:
        reason += f" (the last halving failed in {evaluate.failure(trial)})"
    return reason


def search_log_penalties(
    evaluate: _Evaluator, start: np.ndarray
) -> tuple[np.ndarray, PooledScore, float, int]:
    """Newton on the log penalties from ``start``.

    Returns the log penalties found, the pooled score there, the score at
    ``start`` and the number of steps taken.

    Stops when the Newton decrement in the log penalties, ``g' H~^-1 g / 2``
    on the free terms with the floored Hessian ``H~`` (the gain in the score
    the next step predicts; :class:`_Curvature`), is below
    ``REML_DECREMENT_TOL`` or below the rounding of the score,
    ``8 eps max(1, |V|)`` (a gain no halving can show), and the Hessian on the
    free terms is positive semidefinite to rounding, then takes that last
    step when the score does not rise by more than its rounding (as the inner
    fit does), so ``rho`` is the optimum to rounding. Where the decrement is
    small but the curvature negative (near a maximum or a saddle of the
    score) it steps along the direction of negative curvature instead
    (:meth:`_Curvature.downhill_probes`).

    On a flat score (the data do not support curvature; the score falls
    toward its limit in the null space as ``c exp(-rho)``) the gradient is
    ``-c exp(-rho)``, the gain left on the way to the bound, and the Hessian
    the same, below the eigenvalue floor ``REML_EIGEN_FLOOR``: the search
    stops where that gain is below ``sqrt(2 REML_DECREMENT_TOL
    REML_EIGEN_FLOOR)`` (1.4e-7), or at the bound, where a gradient pointing
    out of it holds the term.

    Raises
    ------
    ValueError
        If the score at ``start`` is not finite, or the search does not
        converge: ``REML_MAX_STEPS`` steps without a stationary point (a point
        of negative curvature reached at the last step is not one), an empty
        step or no halving that lowers the score. The message gives the last log penalties, the
        gradient and the steps taken.
    """
    rho = np.array(start, dtype=float)
    current = evaluate(rho, derivatives=True)
    if not np.isfinite(current.score):
        raise PenaltySearchNotConverged(
            f"no finite REML score at the start {rho}: {evaluate.failure(current)}"
        )
    start_score, n_steps = current.score, 0
    while True:
        curvature = _Curvature.at(rho, current)
        step = curvature.newton_step(current.gradient)
        rounding = rounding_slack(current.score)
        small = -0.5 * float(current.gradient @ step) < max(
            REML_DECREMENT_TOL, rounding
        )
        probes = curvature.downhill_probes(current.gradient) if small else []
        if probes and n_steps < REML_MAX_STEPS:
            moved = _probe(evaluate, rho, current, probes)
            if moved is None:
                raise _not_converged(
                    "it stopped where the score's curvature is negative and no step "
                    "along that direction lowered it",
                    n_steps,
                    rho,
                    current,
                )
        elif small and not probes:  # the last step, taken unless the score rises
            moved = _try_step(evaluate, rho, current, step, 1, rounding)
            if not isinstance(moved, str):
                (rho, current), n_steps = moved, n_steps + 1
            return rho, current, start_score, n_steps
        elif n_steps == REML_MAX_STEPS:
            raise _not_converged(
                f"no stationary point in {REML_MAX_STEPS} steps", n_steps, rho, current
            )
        else:
            moved = _try_step(evaluate, rho, current, step, MAX_STEP_HALVINGS)
            if isinstance(moved, str):
                raise _not_converged(moved, n_steps, rho, current)
        (rho, current), n_steps = moved, n_steps + 1


def _probe(
    evaluate: _Evaluator,
    rho: np.ndarray,
    current: PooledScore,
    probes: list[np.ndarray],
) -> tuple[np.ndarray, PooledScore] | None:
    """The first of ``probes`` (each halved as needed) that lowers the score
    strictly, and its score; None when none does."""
    for probe in probes:
        moved = _try_step(evaluate, rho, current, probe, MAX_STEP_HALVINGS)
        if not isinstance(moved, str) and moved[1].score < current.score:
            return moved
    return None


def _not_converged(
    reason: str, n_steps: int, rho: np.ndarray, current: PooledScore
) -> PenaltySearchNotConverged:
    """The error of a search that did not converge, with its last point."""
    return PenaltySearchNotConverged(
        f"the penalty search did not converge: {reason}, after {n_steps} "
        f"steps; log penalties {rho}, gradient {current.gradient}"
    )


def at_boundary(rho: np.ndarray) -> np.ndarray:
    """True for a log penalty within ``AT_BOUNDARY_MARGIN`` of a bound."""
    lo, hi = LOG_PENALTY_BOUNDS
    return (rho - lo <= AT_BOUNDARY_MARGIN) | (hi - rho <= AT_BOUNDARY_MARGIN)


def _screen(
    lik: Likelihood,
    sessions: Sequence[SessionData],
    blocks: Sequence[PenaltyBlock],
    reference: np.ndarray,
) -> tuple[list[int], list[tuple[int, RemlScore]]]:
    """Fit every session at ``reference``.

    Returns the indices of the sessions whose fit converged, and the index and
    score of each session whose fit has no finite maximum, in order.

    Raises
    ------
    ValueError
        If a session's design is not identified (naming its columns that are
        zero on every row; the remedy is to mark the columns it cannot
        estimate inactive), its fit fails otherwise (a numerical failure,
        named with its status), or no session converges.
    """
    kept, set_aside = [], []
    for index, data in enumerate(sessions):
        check_active(data, index, blocks)
        session = labeled_score(lik, data, index, blocks, reference, None, False)
        status = session.fit.status
        if np.isfinite(session.score):
            kept.append(index)
        elif status == NO_FINITE_MAXIMUM:
            set_aside.append((index, session))
        elif status == NOT_IDENTIFIED:
            raise ValueError(
                f"{session_label(data, index)}: design not identified at the reference log "
                f"penalties {reference} ({_unidentified_text(session)}); mark the "
                "columns the session cannot estimate inactive (SessionData.active)"
            )
        else:
            raise ValueError(
                f"{session_label(data, index)}: {status} at the reference log penalties "
                f"{reference} (a numerical failure of the fit, not a lack of support "
                "in the data)"
            )
    if not kept:
        raise ValueError(
            f"no session has a finite maximum at the reference log penalties "
            f"{reference}: "
            + "; ".join(
                session_failure(sessions[i], i, score) for i, score in set_aside
            )
        )
    return kept, set_aside


def _unidentified_text(session: RemlScore) -> str:
    """What a design does not identify, in words: the coordinates the
    likelihood cannot see, else the coordinates collinear to it.

    ``k`` combinations name ``k`` coordinates only when each is one coordinate
    that the likelihood cannot see: ``k`` collinear combinations of columns
    that are not zero take part in more than ``k`` coordinates.
    """
    directions = session.unidentified_directions
    if len(directions) != session.fit.unidentified.shape[1]:
        return "collinear to the likelihood: " + ", ".join(str(d) for d in directions)
    why = "(zero on every row; for the grouped softmax, constant within every group)"
    if all(d.block is None for d in directions):
        return (
            f"columns the likelihood cannot see {why}: {[d.index for d in directions]}"
        )
    names = ", ".join(str(d) for d in directions)
    return f"coordinates the likelihood cannot see {why}: {names}"


class RefitEnd(StrEnum):
    """How :func:`refit_session` ended: with a fit, or why without one
    (``record.NoFit`` takes the members but ``CONVERGED``)."""

    CONVERGED = "converged"
    #: No finite maximum along the intercept.
    ALONG_THE_INTERCEPT = "along_the_intercept"
    #: No finite maximum along a penalty block.
    ALONG_A_PENALTY = "along_a_penalty"
    #: Still no finite maximum after ``REFIT_MAX_ROUNDS`` rounds.
    TOO_MANY_ROUNDS = "too_many_rounds"
    #: Another status than converged or no finite maximum.
    OTHER_STATUS = "other_status"


@dataclass(frozen=True)
class SessionRefit:
    """One session's fit at given log penalties with the columns running away
    made inactive (:func:`refit_session`).

    Attributes
    ----------
    refits : tuple of RemlScore
        Its fits, in order: as given, then after each round of columns made
        inactive.
    left_out : np.ndarray of int, shape (k,)
        The columns made inactive, in the order they were.
    rounds : np.ndarray of int, shape (k,)
        The refit in which each of ``left_out`` was made inactive (1 for the
        first).
    ended : RefitEnd
        How it ended.
    reason : str
        How it ended, in words for a message (with the directions or the
        columns still running away).
    """

    refits: tuple[RemlScore, ...]
    left_out: np.ndarray
    rounds: np.ndarray
    ended: RefitEnd
    reason: str

    @property
    def fitted(self) -> bool:
        """True when its last fit converged."""
        return self.ended == RefitEnd.CONVERGED


#: Why a refit leaves a session without a fit when its fit has no finite
#: maximum along the intercept (:func:`refit_session`).
ALONG_THE_INTERCEPT = (
    "no finite maximum along the intercept: the rows of the reference level, or "
    "of the baseline, hold no event of the kind"
)


def _intercepts(X: np.ndarray) -> np.ndarray:
    """The design columns with one nonzero value on every row (the
    intercept), shape ``(k,)``."""
    if X.shape[0] == 0:
        return np.empty(0, dtype=int)
    same = np.all(X == X[0], axis=0) & (X[0] != 0)
    return np.flatnonzero(same)


@in_float64
def refit_session(
    lik: Likelihood,
    data: SessionData,
    blocks: Sequence[PenaltyBlock],
    rho: Sequence[float],
    *,
    index: int = 0,
) -> SessionRefit:
    """A session's fit at ``rho``, its columns running away made inactive.

    The rule (the penalty search's for a session it sets aside, and a
    per-session fit's at given penalties): the session is fitted at ``rho``;
    while that fit has no finite maximum along unpenalized design columns only
    (no direction through a penalty block), the columns running away are made
    inactive and it is fitted again, at most ``REFIT_MAX_ROUNDS`` times (a
    direction spread over near-collinear columns can name only part of them
    at a time). A direction through a penalty block (a smooth's own line, or
    its penalized coordinates) cannot be left out, and the session stays
    without a fit; so does a fit that ends with any other status. The
    intercept is never made inactive: a session fitted without it is a fit of
    another model. When the columns running away include it, the session
    stays without a fit, with the reason :data:`ALONG_THE_INTERCEPT`, also
    in the last round allowed (no further round could leave it out). The
    intercept is found from the data: a design column with the same nonzero
    value on every row. A grouped-softmax design has none (such a column is
    constant within every group, which the fitter refuses as not
    identified). Neither is
    an error here: the caller decides (the search raises at its reference
    point for a design not identified or a numerical failure, before any
    refit).

    Parameters
    ----------
    lik : Likelihood
    data : SessionData
    blocks : sequence of PenaltyBlock
    rho : sequence of float
    index : int
        The session's place among the caller's, for messages.

    Returns
    -------
    SessionRefit

    Raises
    ------
    ValueError
        If a column of a penalty block is inactive, or the inputs cannot be
        fitted; the message names the session.
    """
    check_active(data, index, blocks)
    active = (
        np.ones(data.X.shape[1], dtype=bool)
        if data.active is None
        else data.active.copy()
    )
    left_out: list[int] = []
    rounds: list[int] = []
    refits = [labeled_score(lik, data, index, blocks, rho, None, False)]
    copies: list[SessionData] = []  # each round's data, released at the end
    try:
        ended, reason = RefitEnd.CONVERGED, ""
        while not refits[-1].fit.converged:
            last = refits[-1]
            if last.fit.status != NO_FINITE_MAXIMUM:
                ended = RefitEnd.OTHER_STATUS
                reason = (
                    f"its fit at the chosen log penalties ended as {last.fit.status}"
                )
                break
            along = last.running_away_directions
            if any(d.block is not None for d in along):
                ended = RefitEnd.ALONG_A_PENALTY
                reason = (
                    "no finite maximum along a penalty block ("
                    + ", ".join(str(d) for d in along)
                    + "), whose columns cannot be made inactive"
                )
                break
            if np.intersect1d(last.fit.running_away, _intercepts(data.X)).size:
                ended, reason = RefitEnd.ALONG_THE_INTERCEPT, ALONG_THE_INTERCEPT
                break
            if len(refits) > REFIT_MAX_ROUNDS:
                ended = RefitEnd.TOO_MANY_ROUNDS
                reason = (
                    f"no finite maximum after {REFIT_MAX_ROUNDS} rounds of columns "
                    f"made inactive (still running away: {last.fit.running_away.tolist()})"
                )
                break
            new = [int(c) for c in last.fit.running_away if active[c]]
            active[new] = False
            left_out.extend(new)
            rounds.extend([len(refits)] * len(new))
            copies.append(replace(data, active=active.copy()))
            refits.append(
                labeled_score(lik, copies[-1], index, blocks, rho, None, False)
            )
    finally:
        for copy in copies:
            copy.release()
    if refits[-1].fit.converged:
        reason = "converged at the chosen log penalties" + (
            f" with columns {left_out} inactive" if left_out else ""
        )
    return SessionRefit(
        tuple(refits),
        np.array(left_out, dtype=int),
        np.array(rounds, dtype=int),
        ended,
        reason,
    )


def _refit_set_aside(
    lik: Likelihood,
    sessions: Sequence[SessionData],
    blocks: Sequence[PenaltyBlock],
    rho: np.ndarray,
    set_aside: Sequence[tuple[int, RemlScore]],
) -> tuple[SetAsideSession, ...]:
    """Each set-aside session refitted at ``rho`` (:func:`refit_session`).

    Raises
    ------
    ValueError
        If that share exceeds ``MAX_FAILING_SHARE``; the message names each
        session without a fit, its statuses and why.
    """
    records = tuple(
        SetAsideSession(
            i,
            sessions[i].name,
            score,
            refit_session(lik, sessions[i], blocks, rho, index=i),
        )
        for i, score in set_aside
    )
    unfitted = [r for r in records if not r.fitted]
    share = len(unfitted) / len(sessions)
    if share > MAX_FAILING_SHARE:
        detail = "; ".join(
            f"{session_failure(sessions[r.index], r.index, r.reference)} at the reference "
            f"point, then {r.reason}"
            for r in unfitted
        )
        raise ValueError(
            f"{len(unfitted)} of {len(sessions)} sessions ({share:.0%}, more than "
            f"MAX_FAILING_SHARE = {MAX_FAILING_SHARE:.0%}) have no fit at the log "
            f"penalties {rho}: {detail}"
        )
    return records


def _pooled_fit(
    rho: np.ndarray,
    pooled: PooledScore,
    blocks: Sequence[PenaltyBlock],
    search: PenaltySearch | None,
) -> PooledFit:
    """The per-session fits, covariances and edf of a pooled score.

    A session's covariance is NaN in the rows and columns of its inactive
    columns; its edf counts the active ones. A session the search set aside
    is put back in its place: its refit at ``rho`` when that converged, else
    NaN values.
    """
    sessions = list(pooled.sessions)
    for left_out in () if search is None else search.set_aside:
        entry = left_out.refits[-1]
        if not left_out.fitted:
            entry = entry.without_fit(len(blocks))
        sessions.insert(left_out.index, entry)
    return PooledFit(rho, pooled.score, pooled.gradient, tuple(sessions), search)


def by_status(failures: Counter[tuple[int, str]]) -> dict[str, int]:
    """Grid points that failed, counted by status: the sum over the sessions
    that failed first with that status."""
    counts: Counter[str] = Counter()
    for (_, status), n in failures.items():
        counts[status] += n
    return dict(counts)


def held_blocks(held: dict[int, float] | None, m: int) -> np.ndarray:
    """The free blocks (those not in ``held``), checked: a held block is one
    of the ``m`` blocks, its log penalty in the bounds, and one block at least
    is free."""
    held = held or {}
    for j, value in held.items():
        if not 0 <= j < m:
            raise ValueError(f"held block {j} is not one of the {m} blocks")
        check_log_penalty(value, "held log penalty")
    free = np.array([j for j in range(m) if j not in held], dtype=int)
    if not free.size:
        raise ValueError("every penalty is held: none to select; use fit_at_penalties")
    return free


def _screened_search(
    lik: Likelihood,
    sessions: Sequence[SessionData],
    blocks: Sequence[PenaltyBlock],
    reference: np.ndarray,
    start: np.ndarray | None,
    held: dict[int, float] | None = None,
) -> PooledFit:
    """Screen at ``reference``, search over the sessions kept (from the grid
    when ``start`` is None), refit the sessions set aside at the chosen
    penalties. The blocks in ``held`` keep their log penalties (``reference``
    and ``start`` hold them too): the grid and the search run over the
    others."""
    free = held_blocks(held, len(blocks))
    reference = reference.copy()
    for j, value in (held or {}).items():
        reference[j] = value
    kept, set_aside = _screen(lik, sessions, blocks, reference)
    evaluate = HeldEvaluator(
        _Evaluator(lik, [sessions[i] for i in kept], kept, blocks, free),
        reference,
        free,
    )
    if start is None:
        start, n_points, failures = grid_start(evaluate, free.size)
    else:
        start = np.asarray(start, dtype=float)[free]
        n_points, failures = 0, Counter()
    rho, pooled, start_score, n_steps = search_log_penalties(evaluate, start)
    rho = evaluate.expand(rho)
    if free.size < len(blocks):
        gradient = np.full(len(blocks), np.nan)
        gradient[free] = pooled.gradient
        pooled = replace(pooled, gradient=gradient, hessian=None)
    search = PenaltySearch(
        reference_rho=reference.copy(),
        in_choice=np.array(kept, dtype=int),
        set_aside=_refit_set_aside(lik, sessions, blocks, rho, set_aside),
        start_score=start_score,
        n_grid_points=n_points,
        grid_failures=by_status(failures),
        n_outer_steps=n_steps,
        at_boundary=at_boundary(rho),
    )
    return _pooled_fit(rho, pooled, blocks, search)


@in_float64
def refine_penalties(
    lik: Likelihood,
    sessions: Sequence[SessionData],
    blocks: Sequence[PenaltyBlock],
    rho0: Sequence[float],
    *,
    held: dict[int, float] | None = None,
) -> PooledFit:
    """Newton on the pooled REML score from ``rho0``, without the grid.

    A local search: from a poor start it can stop at the worse of two optima,
    which is why :func:`select_penalties` starts from a grid. The sessions
    are screened at ``rho0`` as :func:`select_penalties` screens them at the
    grid's center. ``held`` is as :func:`select_penalties` takes it.

    Raises
    ------
    ValueError
        As :func:`select_penalties`, with ``rho0`` the reference point.
    """
    rho0 = np.asarray(rho0, dtype=float)
    return _screened_search(lik, sessions, blocks, rho0, rho0, held)


@in_float64
def select_penalties(
    lik: Likelihood,
    sessions: Sequence[SessionData],
    blocks: Sequence[PenaltyBlock],
    *,
    held: dict[int, float] | None = None,
) -> PooledFit:
    """One penalty strength per block, shared by the sessions, by pooled REML.

    First every session is fitted at the reference point, every log penalty
    at ``REML_GRID_CENTER``. A session whose fit has no finite maximum there
    (its unpenalized columns, or a smooth's unpenalized line, separate the
    outcome: no penalty gives it one) is set aside; a session whose design is
    not identified, or whose fit fails for a numerical reason, is an error.
    The search runs over the other sessions, the same ones throughout, so
    that its objective does not change as it goes (``PenaltySearch.in_choice``);
    a session kept that fails at another point makes that point's score
    infinite. After the search each set-aside session is fitted at the chosen
    log penalties (its penalty does not depend on its own data); while that
    fit has no finite maximum along unpenalized design columns only, those
    columns are made inactive and it is fitted again, by :func:`refit_session`
    (its docstring states the rule; a direction through a penalty block or the
    intercept cannot be left out, and the session stays without a fit).
    ``PenaltySearch.set_aside`` records every step. More than
    ``MAX_FAILING_SHARE`` of the sessions without a fit at the end is an
    error.

    The search starts from the best point of a grid over the log penalties
    (the score can have two optima; the grid is described beside
    ``REML_GRID_POINTS`` in :mod:`.constants`), then takes Newton steps on the
    log penalties with the exact Hessian, an eigenvalue floor, step halving and
    the bounds, to the stopping rule of :func:`search_log_penalties`.

    A block in ``held`` keeps the log penalty given there (for example the
    weak penalty of a simple coefficient, or a penalty taken from another
    fit): the reference point, the grid and the search are over the other
    blocks only (the grid of their number), and the score is the same pooled
    score with the held blocks at their values.

    Parameters
    ----------
    lik : Likelihood
    sessions : sequence of SessionData
    blocks : sequence of PenaltyBlock, length m >= 1
    held : mapping of int to float, optional
        Block index -> its fixed log penalty; at least one block stays free.

    Returns
    -------
    PooledFit
        One entry per session given; a set-aside session has its refit, or NaN
        values when it has no fit. The
        score is over ``search.in_choice`` only. With ``held``, ``rho`` holds
        every block (the held ones as given) and ``gradient`` is NaN at the
        held blocks.

    Raises
    ------
    ValueError
        If there is no block; a held block is not one of the blocks, its log
        penalty is outside the bounds, or every block is held; a session's
        design is not identified or its fit
        fails numerically at the reference point; no session converges there;
        no grid point gives a finite pooled score over the sessions kept; the
        search does not converge; or more than ``MAX_FAILING_SHARE`` of the
        sessions end without a fit (no fallback: the model is not fitted).
    """
    if not blocks:
        raise ValueError("no penalty to select; use fit_at_penalties")
    reference = np.full(len(blocks), REML_GRID_CENTER)
    return _screened_search(lik, sessions, blocks, reference, None, held)


@in_float64
def fit_at_penalties(
    lik: Likelihood,
    sessions: Sequence[SessionData],
    blocks: Sequence[PenaltyBlock],
    rho: Sequence[float],
) -> PooledFit:
    """The sessions' fits at given log penalties, without a search.

    The score's gradient and Hessian are not computed (``gradient`` is None).

    Raises
    ------
    ValueError
        If a session's inner fit does not converge; the message names it and
        says why.
    """
    rho = np.asarray(rho, dtype=float)
    pooled = pooled_reml(lik, sessions, blocks, rho, derivatives=False)
    if not np.isfinite(pooled.score):
        raise ValueError(
            f"an inner fit did not converge at log penalties {rho}: "
            f"{pooled_failure(pooled, sessions)}"
        )
    return _pooled_fit(rho, pooled, blocks, None)
