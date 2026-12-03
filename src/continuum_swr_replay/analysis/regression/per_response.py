"""Each response's own log penalties, chosen by its own REML, on one shared
design (:func:`.responses.select_response_penalties` with
``choice="per_response"``).

Response ``b`` has its own vector of log penalties ``rho_b`` (shape ``(m,)``)
and is fitted and scored exactly as :func:`.reml.select_penalties` fits and
scores one session of design ``[X | Z_b]``: its Laplace REML score alone is
maximized by the Newton search of :func:`.reml._search` (the same curvature,
eigenvalue floor, step halvings, last step, probes along negative curvature
and stopping rule). The responses' searches run side by side: every round
makes ONE batched evaluation of the responses still searching (a pass over the
rows per chunk of responses: each response's Newton fit at its own penalty,
then its score, gradient and Hessian, which are not summed), and each
response then takes its own step. A response whose search has ended is
frozen: its log penalties, coefficients and outputs do not change afterward
(it is still fitted in the pass with its chunk, and its outputs there are
discarded). Nothing of one response enters another's choice.

With ``search="interleaved"`` each response first runs the interleaved
iteration of :mod:`.interleaved` on its own (one working-model Newton step of
its own log penalties per iteration, its own step control and convergence;
one pass over the rows per iteration for every response still iterating),
then the search above from its answer. A response whose iteration stops
without converging starts the search at its reference, with no warm start.

The fits are in the penalties' eigenbasis, where every penalty is diagonal, so
each response's penalty is ``diag(sum_j exp(rho_bj) d_j)`` (``d_j`` the
eigenvalues of block ``j`` at its columns).
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import numpy as np

from . import newton
from .constants import (
    LOG_PENALTY_BOUNDS,
    MAX_STEP_LENGTH,
    NULL_SPACE_EDF_TOL,
    REML_DECREMENT_TOL,
    REML_EIGEN_FLOOR,
    REML_MAX_STEPS,
)
from .interleaved import (
    CONVERGED_STOP,
    FAILED_STOP,
    ITERATION_LIMIT_STOP,
    NO_PROGRESS_STOP,
    STEP_HALVING_SHARE,
    InterleavedControl,
    _pass,
    _saturated,
    _working_each,
)
from .newton import MAX_STEP_HALVINGS, NewtonFit
from .reml import RemlScore, _at_boundary
from .responses import (
    ResponseFits,
    _Chunk,
    _derivatives,
    _initial_from_diagonal,
    _intercept_weights,
    _response_fits,
    _Responses,
    _sorted_by_fit,
)

__all__ = ["PerResponseFit", "PerResponseInterleaved", "select_per_response"]

#: The rounds (batched evaluations) of the search after which the responses
#: still searching stop, not converged: ``REML_MAX_STEPS`` steps, each with up
#: to ``MAX_STEP_HALVINGS`` halvings, would need at most
#: ``REML_MAX_STEPS * (MAX_STEP_HALVINGS + 1)``; a converging search takes a
#: few tens.
MAX_ROUNDS = 400

#: A response whose search (or interleaved iteration) has ended is left out of
#: the following passes: the responses still searching are cut into chunks
#: again (:func:`_active_chunks`). False keeps every response in its chunk
#: (its outputs discarded), the numbers the same.
_DROP_FINISHED = True

#: A block whose curve has shrunk to its limit (its edf within
#: ``NULL_SPACE_EDF_TOL`` of its null space's dimension) while the score still
#: falls toward the upper bound is moved to the upper bound in one step
#: (``_JUMP``) instead of walking there by Newton steps on a score that is
#: flat. False walks.
_PLATEAU_JUMP = True

_PROPOSE, _LAST, _FULL, _PROBE, _DONE, _FAILED, _JUMP = range(7)


@dataclass(frozen=True)
class PerResponseInterleaved:
    """Each response's interleaved iteration.

    Attributes
    ----------
    stop : tuple of str, length B
        ``interleaved.CONVERGED_STOP``, ``ITERATION_LIMIT_STOP``,
        ``NO_PROGRESS_STOP`` or ``FAILED_STOP``; ``"set aside"`` for a
        response set aside.
    rho : np.ndarray, shape (B, m)
        Where each response's iteration stopped.
    n_iterations : np.ndarray of int, shape (B,)
        Its iterations.
    n_passes : int
        Passes over the rows of the batch (the iterations until the last
        response stopped).
    n_response_passes : int
        The responses in those passes, the copies that fill a chunk included
        (a response whose iteration has stopped is not in the next pass).
    """

    stop: tuple[str, ...]
    rho: np.ndarray
    n_iterations: np.ndarray
    n_passes: int
    n_response_passes: int


@dataclass(frozen=True)
class PerResponseFit:
    """Each response's own log penalties, chosen by its own REML, and its fit
    there.

    Attributes
    ----------
    rho : np.ndarray, shape (B, m)
        Each response's log penalties (held ones as given; a set-aside
        response's at its reference).
    score : np.ndarray, shape (B,)
        Each response's Laplace REML score at its ``rho``; NaN for a fit that
        did not converge.
    gradient : np.ndarray, shape (B, m)
        Its gradient there; NaN at the held blocks and for a set-aside
        response.
    at_boundary, in_null_space : np.ndarray of bool, shape (B, m)
        Per response and block: a log penalty within ``AT_BOUNDARY_MARGIN`` of
        a bound; an edf within ``NULL_SPACE_EDF_TOL`` of the null space's
        dimension.
    held : np.ndarray of bool, shape (m,)
    converged : np.ndarray of bool, shape (B,)
        True when the response's search stopped at a stationary point (False
        for a set-aside response).
    reason : tuple of (str or None), length B
        Why a search did not converge, or why a response was set aside.
    n_evaluations : np.ndarray of int, shape (B,)
        The batched evaluations each response took part in until its search
        ended, the start included (0 for a set-aside response).
    n_steps : np.ndarray of int, shape (B,)
        Its accepted Newton steps (a block moved to its limit counts one).
    n_rounds : int
        Batched evaluations of the search (until the last response ended).
    n_response_fits : int
        The responses fitted by those evaluations, the copies that fill a
        chunk included (the work of the search's passes; a response whose
        search has ended is not fitted again).
    parked : np.ndarray of bool, shape (B, m)
        A block whose curve shrank to its limit and that was held where it
        was, because moving it to the upper bound raised the score (the
        module docstring); False almost everywhere.
    responses : ResponseFits
        Every response's fit at its ``rho``, rotated back to the design's
        columns.
    in_choice, set_aside : np.ndarray of int
        The responses with a converged fit at their reference, and those
        without a finite maximum there (fitted at their reference, not
        chosen).
    reference_rho : np.ndarray, shape (B, m)
    interleaved : PerResponseInterleaved or None
    """

    rho: np.ndarray
    score: np.ndarray
    gradient: np.ndarray
    at_boundary: np.ndarray
    in_null_space: np.ndarray
    held: np.ndarray
    converged: np.ndarray
    reason: tuple[str | None, ...]
    n_evaluations: np.ndarray
    n_steps: np.ndarray
    n_rounds: int
    n_response_fits: int
    parked: np.ndarray
    responses: ResponseFits
    in_choice: np.ndarray
    set_aside: np.ndarray
    reference_rho: np.ndarray
    interleaved: PerResponseInterleaved | None


# ---------------------------------------------------------------------------
# Penalties, fits and scores per response.


def _units(o: _Responses) -> np.ndarray:
    """Each block's penalty diagonal at unit strength in the eigenbasis,
    shape ``(m, P)``."""
    units = np.zeros((len(o.blocks), o.n_columns))
    for j, block in enumerate(o.basis):
        units[j, block.columns] = np.diag(block.S)
    return units


def _penalty_matrices(
    units: np.ndarray, rho: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Each response's penalty stack ``(c, m, P, P)`` and summed penalty
    ``(c, P, P)`` at ``rho`` (shape ``(c, m)``)."""
    c, (m, P) = rho.shape[0], units.shape
    s_j = np.exp(rho)[:, :, None] * units[None]
    stack = np.zeros((c, m, P, P))
    idx = np.arange(P)
    stack[:, :, idx, idx] = s_j
    return stack, stack.sum(axis=1)


def _log_pdets(o: _Responses, rho: np.ndarray) -> np.ndarray:
    """Each response's ``log|S|_+`` at ``rho`` (shape ``(k, m)``)."""
    return rho @ o.ranks + sum(b.log_pdet for b in o.basis)


def _active_chunks(o: _Responses, indices: np.ndarray) -> tuple[list[np.ndarray], int]:
    """The responses ``indices`` still searching cut into chunks: of the
    call's chunk size when they are more, else one chunk of the smallest
    power of two that holds them (at most the call's size), so that a search
    whose responses end one by one compiles a few chunk shapes, not one per
    count."""
    k = int(np.asarray(indices).size)
    size = o.chunk if k >= o.chunk else min(o.chunk, 1 << max(0, k - 1).bit_length())
    indices = np.asarray(indices, dtype=int)
    return [indices[i : i + size] for i in range(0, k, size)], size


def _fit_each(
    o: _Responses,
    indices: np.ndarray,
    rho: np.ndarray,
    starts: np.ndarray | None,
    units: np.ndarray,
    free: np.ndarray,
    derivatives: bool,
    chunked: tuple[list[np.ndarray], int] | None = None,
) -> list:
    """Each response of ``indices`` fitted at its own log penalties ``rho``
    (shape ``(k, m)``) from ``starts`` (shape ``(k, P)``; zeros when None), a
    chunk at a time (``newton._fit`` on the chunk, every rule and status), and
    with ``derivatives`` its Laplace score, gradient and Hessian over the
    blocks ``free``: a list of :class:`NewtonFit` without, of
    :class:`.reml.RemlScore` with. ``chunked``: the chunks of ``indices`` and
    their size (``_Responses.chunks`` when None)."""
    out: list = []
    P = o.n_columns
    groups, size = chunked if chunked is not None else o.chunks(indices)
    o.keep_only({(size, *c.tolist()) for c in groups})
    position = 0
    for group in groups:
        chunk = o.chunk_of(group, size)
        if any(b not in o.checks for b in group.tolist()):
            o.check(chunk)
        k = group.size
        rho_c = np.zeros((size, rho.shape[1]))
        rho_c[:k] = rho[position : position + k]
        rho_c[k:] = rho_c[0]
        beta0 = np.zeros((size, P))
        if starts is not None:
            beta0[:k] = np.where(
                o.inactive_columns(group), 0.0, starts[position : position + k]
            )
            beta0[k:] = beta0[0]
        stack, S = _penalty_matrices(units, rho_c)
        fits = newton._fit(chunk, S, beta0, newton.NEWTON_MAX_STEPS, MAX_STEP_LENGTH)[
            :k
        ]
        fits = o._named(chunk, jax.device_put(S), beta0, fits)
        if derivatives:
            out.extend(_scores(o, chunk, fits, stack, S, rho_c, free))
        else:
            out.extend(fits)
        position += k
        del chunk
    return out


def _scores(
    o: _Responses,
    chunk: _Chunk,
    fits: list[NewtonFit],
    stack: np.ndarray,
    S: np.ndarray,
    rho: np.ndarray,
    free: np.ndarray,
) -> list[RemlScore]:
    """Each fit's Laplace score with its gradient and Hessian over ``free``
    (``responses._derivatives`` with each response's own penalties), as
    :class:`.reml.RemlScore`; a fit that did not converge has score inf."""
    c, P = S.shape[0], o.n_columns
    A = np.tile(np.eye(P), (c, 1, 1))
    b = np.zeros((c, P))
    loglik = np.zeros(c)
    for i, fit in enumerate(fits):
        if fit.converged:
            A[i], b[i], loglik[i] = fit.A, fit.beta, fit.loglik
    outputs = jax.device_get(
        _derivatives(
            o.lik,
            o.X,
            chunk.Z,
            chunk.Y,
            o.aux_device,
            chunk.row_weight,
            stack,
            A,
            S,
            chunk.extra,
            b,
            o.masks,
            loglik,
            np.float64(0.0),
            chunk.n_null,
            o.ranks,
            free,
            rows=o.rows,
        )
    )
    # the score's log|S|_+ term, left out of the kernel (each response has its own)
    score = np.asarray(outputs[0]) - 0.5 * _log_pdets(o, rho)
    scores = []
    for i, fit in enumerate(fits):
        if not fit.converged or not bool(outputs[6][i]):
            scores.append(RemlScore(np.inf, None, None, fit, 1.0))
            continue
        scores.append(
            RemlScore(
                float(score[i]),
                np.array(outputs[4][i])[free],
                np.array(outputs[5][i])[np.ix_(free, free)],
                fit,
                1.0,
                covariance=np.array(outputs[1][i]),
                edf=np.array(outputs[2][i]),
                edf_total=float(outputs[3][i]),
            )
        )
    return scores


def _initial_each(o: _Responses, held: dict[int, float]) -> np.ndarray:
    """mgcv's starting log penalties computed for each response alone
    (:func:`.responses._initial_penalties` with one response), shape
    ``(B, m)``."""
    B, q = o.n_responses, o.q
    X2 = jax.device_put(o.X_given**2)
    out = np.zeros((B, len(o.blocks)))
    groups, size = o.chunks(np.arange(B))
    for group in groups:
        chunk = o.chunk_of(group, size)
        w = _intercept_weights(o.lik, chunk.Y, o.aux_device, chunk.row_weight)
        k = group.size
        xx_shared = np.asarray(w[:, : o.n_rows] @ X2)[:k]
        xx_own = np.zeros((k, q))
        if q:
            Z = np.asarray(chunk.Z)[:k]
            diag = np.einsum("cnq,cn->cq", Z**2, np.asarray(w)[:k])
            if o.Q_own is not None:  # back from the eigenbasis: diag(Q G Q')
                gram = np.einsum("cnq,cn,cnr->cqr", Z, np.asarray(w)[:k], Z)
                diag = np.einsum("qa,cab,qb->cq", o.Q_own, gram, o.Q_own)
            xx_own = diag
        for i, b in enumerate(group.tolist()):
            out[b] = _initial_from_diagonal(o, np.r_[xx_shared[i], xx_own[i]], held)
        del chunk
    return out


# ---------------------------------------------------------------------------
# The batched Newton search.


def _newton_steps(rho, gradient, hessian, fixed=None):
    """``reml._Curvature``'s Newton step and downhill probe for each response
    (rows of ``rho``, ``gradient`` (k, f) and ``hessian`` (k, f, f)): the
    terms held at a bound left out, and those ``fixed`` (k, f), the Hessian
    scaled by ``sqrt(max(1, |H_jj|))``, its eigenvalues made positive and
    floored at ``REML_EIGEN_FLOOR max(1, max |eigenvalue|)``. Returns the
    steps (k, f), whether the Hessian has curvature below minus the floor
    (k,), and the probe direction (k, f), downhill first."""
    lo, hi = LOG_PENALTY_BOUNDS
    free = ~(((rho <= lo) & (gradient > 0)) | ((rho >= hi) & (gradient < 0)))
    if fixed is not None:
        free &= ~fixed
    scale = np.sqrt(np.maximum(1.0, np.abs(np.diagonal(hessian, axis1=1, axis2=2))))
    scaled = hessian / (scale[:, :, None] * scale[:, None, :])
    both = free[:, :, None] & free[:, None, :]
    eye = np.eye(rho.shape[1])[None]
    scaled = np.where(both, scaled, eye * ~free[:, :, None])
    eigenvalues, vectors = np.linalg.eigh(scaled)
    on_free = np.einsum("kfe,kf->ke", vectors**2, free.astype(float)) > 0.5
    largest = np.max(np.where(on_free, np.abs(eigenvalues), 0.0), axis=1)
    floor = REML_EIGEN_FLOOR * np.maximum(1.0, largest)
    floored = np.maximum(np.abs(eigenvalues), floor[:, None])
    g = np.where(free, gradient, 0.0) / scale
    step = -np.einsum(
        "kfe,ke->kf", vectors, np.einsum("kfe,kf->ke", vectors, g) / floored
    )
    step = np.where(free, step / scale, 0.0)
    negative = on_free[:, 0] & (eigenvalues[:, 0] < -floor)
    direction = np.where(free, vectors[:, :, 0] / scale, 0.0)
    flip = np.einsum("kf,kf->k", gradient, direction) > 0
    direction = np.where(flip[:, None], -direction, direction)
    return step, negative, direction


class _Search:
    """The searches of the responses ``kept`` side by side (module
    docstring), over the free blocks."""

    def __init__(self, o, kept, free, units, full_rho, starts):
        self.o, self.kept, self.free, self.units = o, kept, free, units
        self.full = full_rho.copy()  # (k, m), the held blocks at their values
        self.starts = starts
        k = kept.size
        self.mode = np.full(k, _PROPOSE)
        self.reason: list[str | None] = [None] * k
        self.n_steps = np.zeros(k, dtype=int)
        self.n_evaluations = np.zeros(k, dtype=int)
        self.n_rounds = 0
        self.n_response_fits = 0
        self.parked = np.zeros((k, free.size), dtype=bool)
        self.null_dim = np.array(
            [o.basis[j].columns.size - o.basis[j].rank for j in free.tolist()],
            dtype=float,
        )

    def evaluate(
        self, rho_free: np.ndarray, which: np.ndarray
    ) -> list[RemlScore | None]:
        """The responses ``which`` (bool, (k,)) fitted at their rows of
        ``rho_free`` (with ``_DROP_FINISHED`` False every response is fitted,
        the others' outputs discarded); None for a response not fitted. The
        warm starts of ``which`` updated where the score is finite (as
        ``reml._Evaluator``)."""
        full = self.full.copy()
        full[:, self.free] = rho_free
        fitted = which if _DROP_FINISHED else np.ones_like(which)
        idx = np.flatnonzero(fitted)
        chunked = (
            _active_chunks(self.o, self.kept[idx])
            if _DROP_FINISHED
            else self.o.chunks(self.kept)
        )
        found = _fit_each(
            self.o,
            self.kept[idx],
            full[idx],
            None if self.starts is None else self.starts[idx],
            self.units,
            self.free,
            True,
            chunked,
        )
        scores: list[RemlScore | None] = [None] * which.size
        for i, s in zip(idx.tolist(), found, strict=True):
            scores[i] = s
        self.n_rounds += 1
        self.n_response_fits += len(chunked[0]) * chunked[1]
        self.n_evaluations += which
        update = which & np.array(
            [s is not None and np.isfinite(s.score) for s in scores]
        )
        if update.any():
            starts = (
                self.starts.copy()
                if self.starts is not None
                else np.zeros((which.size, self.o.n_columns))
            )
            for i in np.flatnonzero(update):
                starts[i] = scores[i].fit.beta
            self.starts = starts
        return scores

    def _flat(self, idx: np.ndarray, rho: np.ndarray, current) -> np.ndarray:
        """The free blocks of the responses ``idx`` whose curve has shrunk to
        its limit (edf within ``NULL_SPACE_EDF_TOL`` of the null space's
        dimension) below the upper bound, with the score still falling toward
        it (a negative gradient) and not parked, shape ``(len(idx), f)``."""
        hi = LOG_PENALTY_BOUNDS[1]
        edf = np.stack([current[i].edf[self.free] for i in idx])
        g = np.stack([current[i].gradient for i in idx])
        return (
            (edf - self.null_dim[None] <= NULL_SPACE_EDF_TOL)
            & (rho[idx] < hi)
            & (g < 0)
            & ~self.parked[idx]
        )

    def run(self, start: np.ndarray) -> tuple[np.ndarray, list[RemlScore]]:
        k = self.kept.size
        rho = start.copy()
        current = self.evaluate(rho, np.ones(k, dtype=bool))
        bad = np.array([not np.isfinite(s.score) for s in current])
        self.mode[bad] = _FAILED
        for i in np.flatnonzero(bad):
            self.reason[i] = (
                f"no finite REML score at the start {rho[i]}: {current[i].fit.status}"
            )
        f = rho.shape[1]
        direction = np.zeros((k, f))
        probe_dir = np.zeros((k, f))
        scale = np.ones(k)
        halvings = np.zeros(k, dtype=int)
        probe = np.zeros(k, dtype=int)
        slack = np.zeros(k)
        jump = np.zeros((k, f), dtype=bool)
        lo, hi = LOG_PENALTY_BOUNDS
        eps = np.finfo(float).eps
        moving = (_LAST, _FULL, _PROBE, _JUMP)
        while True:
            propose = self.mode == _PROPOSE
            if propose.any():
                idx = np.flatnonzero(propose)
                g = np.stack([current[i].gradient for i in idx])
                h = np.stack([current[i].hessian for i in idx])
                v = np.array([current[i].score for i in idx])
                step, negative, down = _newton_steps(rho[idx], g, h, self.parked[idx])
                rounding = 8.0 * eps * np.maximum(1.0, np.abs(v))
                small = -0.5 * np.einsum("kf,kf->k", g, step) < np.maximum(
                    REML_DECREMENT_TOL, rounding
                )
                can_step = self.n_steps[idx] < REML_MAX_STEPS
                mode = np.where(
                    small & negative & can_step,
                    _PROBE,
                    np.where(
                        small & ~negative,
                        _LAST,
                        np.where(can_step, _FULL, _FAILED),
                    ),
                )
                # a block shrunk to its limit goes to the upper bound at once
                flat = (
                    self._flat(idx, rho, current)
                    if _PLATEAU_JUMP
                    else np.zeros((idx.size, f), dtype=bool)
                )
                mode = np.where(flat.any(axis=1) & can_step, _JUMP, mode)
                for i in idx[mode == _FAILED]:
                    self.reason[i] = f"no stationary point in {REML_MAX_STEPS} steps"
                self.mode[idx] = mode
                jump[idx] = flat & (mode == _JUMP)[:, None]
                direction[idx] = np.where(
                    (mode == _JUMP)[:, None],
                    np.where(jump[idx], hi - rho[idx], 0.0),
                    np.where((mode == _PROBE)[:, None], down, step),
                )
                probe_dir[idx] = down
                scale[idx], halvings[idx], probe[idx] = 1.0, 0, 0
                slack[idx] = np.where(np.isin(mode, (_LAST, _JUMP)), rounding, 0.0)
            active = np.isin(self.mode, moving)
            candidate = np.clip(rho + scale[:, None] * direction, lo, hi)
            empty = active & np.all(candidate == rho, axis=1)
            # an empty step: the last step ends the search; a probe tries the
            # other direction; a full step fails
            last_empty = empty & (self.mode == _LAST)
            self.mode[last_empty] = _DONE
            full_empty = empty & (self.mode == _FULL)
            self.mode[full_empty] = _FAILED
            for i in np.flatnonzero(full_empty):
                self.reason[i] = "its step is empty at the bounds"
            probe_empty = empty & (self.mode == _PROBE)
            if probe_empty.any():
                self._next_probe(
                    probe_empty, probe, direction, probe_dir, scale, halvings
                )
                candidate = np.clip(rho + scale[:, None] * direction, lo, hi)
                again = (
                    probe_empty
                    & (self.mode == _PROBE)
                    & np.all(candidate == rho, axis=1)
                )
                self._fail_probe(again)
            active = np.isin(self.mode, moving)
            if not active.any():
                break
            if self.n_rounds >= MAX_ROUNDS:
                self.mode[active] = _FAILED
                for i in np.flatnonzero(active):
                    self.reason[i] = f"the search reached {MAX_ROUNDS} evaluations"
                break
            trial_rho = np.where(active[:, None], candidate, rho)
            trial = self.evaluate(trial_rho, active)
            t_score = np.array([np.inf if s is None else s.score for s in trial])
            c_score = np.array([s.score for s in current])
            finite = np.isfinite(t_score)
            lower = finite & (t_score <= c_score + slack)
            accept = active & (
                ((self.mode != _PROBE) & lower)
                | ((self.mode == _PROBE) & lower & (t_score < c_score))
            )
            for i in np.flatnonzero(accept):
                current[i] = trial[i]
            rho = np.where(accept[:, None], candidate, rho)
            self.n_steps += accept
            was_last = active & (self.mode == _LAST)
            # a move to the upper bound that raised the score: the blocks are
            # held where they are, as converged directions
            jump_refused = active & ~accept & (self.mode == _JUMP)
            self.parked[jump_refused] |= jump[jump_refused]
            self.mode[jump_refused] = _PROPOSE
            self.mode[was_last] = _DONE
            self.mode[accept & ~was_last] = _PROPOSE
            # rejected full steps and probes are halved
            rejected = active & ~accept & ~was_last & ~jump_refused
            probe_flat = rejected & (self.mode == _PROBE) & lower  # not strictly lower
            halved = rejected & ~probe_flat
            halvings += halved
            scale = np.where(halved, 0.5 * scale, scale)
            out = halved & (halvings >= MAX_STEP_HALVINGS)
            full_out = out & (self.mode == _FULL)
            self.mode[full_out] = _FAILED
            for i in np.flatnonzero(full_out):
                self.reason[i] = "no halving of its step lowered its score"
            to_next = probe_flat | (out & (self.mode == _PROBE))
            if to_next.any():
                self._next_probe(to_next, probe, direction, probe_dir, scale, halvings)
        return rho, current

    def _next_probe(self, which, probe, direction, probe_dir, scale, halvings):
        """The responses ``which`` go to their second probe, or fail after it."""
        second = which & (probe == 0)
        probe[second] = 1
        direction[second] = -probe_dir[second]
        scale[second], halvings[second] = 1.0, 0
        self._fail_probe(which & ~second)

    def _fail_probe(self, which):
        self.mode[which] = _FAILED
        for i in np.flatnonzero(which):
            self.reason[i] = (
                "it stopped where the score's curvature is negative and no step "
                "along that direction lowered it"
            )


# ---------------------------------------------------------------------------
# The interleaved iteration, per response.


def _steps_each(gradient, hessian, tol, rho, movable, max_step):
    """``interleaved._step`` for each response (rows; ``tol`` (k,),
    ``movable`` (k, m)): the directions not converged among ``movable`` and
    not held at a bound, eigenvalues made positive and floored at
    ``sqrt(eps)`` of the largest, the largest element capped."""
    lo, hi = LOG_PENALTY_BOUNDS
    at_bound = ((rho <= lo) & (gradient > 0)) | ((rho >= hi) & (gradient < 0))
    diag = np.abs(np.diagonal(hessian, axis1=1, axis2=2))
    use = (
        movable
        & ~at_bound
        & ((np.abs(gradient) > tol[:, None]) | (diag > tol[:, None]))
    )
    both = use[:, :, None] & use[:, None, :]
    eye = np.eye(rho.shape[1])[None]
    H = np.where(both, hessian, eye * ~use[:, :, None])
    eigenvalues, vectors = np.linalg.eigh(H)
    on_use = np.einsum("kfe,kf->ke", vectors**2, use.astype(float)) > 0.5
    eigenvalues = np.abs(eigenvalues)
    largest = np.max(np.where(on_use, eigenvalues, 0.0), axis=1)
    eigenvalues = np.maximum(
        eigenvalues, (largest * np.sqrt(np.finfo(float).eps))[:, None]
    )
    g = np.where(use, gradient, 0.0)
    step = -np.einsum(
        "kfe,ke->kf", vectors, np.einsum("kfe,kf->ke", vectors, g) / eigenvalues
    )
    step = np.where(use, step, 0.0)
    biggest = np.max(np.abs(step), axis=1)
    factor = np.where(biggest > max_step, max_step / np.maximum(biggest, 1e-300), 1.0)
    return step * factor[:, None]


def _interleaved_each(o, kept, reference, free, screen_fits, units, control):
    """Each response's interleaved iteration (``interleaved.interleaved_search``
    for one response), side by side: every iteration one pass over the rows
    for every chunk, a response that has stopped frozen (its coefficients
    proposed as they are, its outputs discarded). Returns the record, each
    response's log penalties (k, m) and coefficients (k, P)."""
    m, P = len(o.blocks), o.n_columns
    k = kept.size
    ranks = np.asarray(o.ranks, dtype=float)
    movable = np.zeros(m, dtype=bool)
    movable[free] = True
    groups, size = o.chunks(kept)
    o.keep_only({(size, *c.tolist()) for c in groups})
    beta = np.stack([screen_fits[b].beta for b in kept.tolist()])
    loglik = np.array([screen_fits[b].loglik for b in kept.tolist()])
    lsat = np.zeros(k)
    pos = np.cumsum([0] + [g.size for g in groups])
    for gi, group in enumerate(groups):
        chunk = o.chunk_of(group, size)
        lsat[pos[gi] : pos[gi + 1]] = np.asarray(
            _saturated(o.lik, chunk.Y, chunk.row_weight)
        )[: group.size]
        del chunk
    rho = reference.astype(float).copy()
    step = np.zeros((k, m))
    proposed = beta.copy()
    stop = np.array([ITERATION_LIMIT_STOP] * k, dtype=object)
    running = np.ones(k, dtype=bool)
    n_iter = np.zeros(k, dtype=int)
    deviance_old = np.full(k, np.nan)
    best = np.full(k, np.inf)
    stalled = np.zeros(k, dtype=int)
    crit = np.full(k, np.nan)
    lo, hi = LOG_PENALTY_BOUNDS
    H = np.zeros((k, P, P))
    g = np.zeros((k, P))
    extra_all = o.inactive_columns(kept).astype(float)

    n_passes = 0
    n_response_passes = 0
    for iteration in range(1, control.max_iterations + 1):
        if not running.any():
            break
        n_passes += 1
        s = np.exp(rho) @ units  # (k, P)
        F = np.zeros(k)
        # the positions (into kept) of the responses in this pass, by chunk
        if _DROP_FINISHED:
            in_pass = np.flatnonzero(running)
            cuts, size = _active_chunks(o, in_pass)
            o.keep_only({(size, *kept[c].tolist()) for c in cuts})
        else:
            cuts = [np.arange(pos[gi], pos[gi + 1]) for gi in range(len(groups))]
        for c in cuts:
            chunk = o.chunk_of(kept[c], size)
            n = c.size
            filled = np.r_[c, np.repeat(c[:1], size - n)]
            move = np.where(running[c, None], proposed[c], beta[c])
            out = _pass(
                o.lik,
                o.X,
                chunk.Z,
                chunk.Y,
                o.aux_device,
                chunk.row_weight,
                s[filled],
                chunk.extra,
                beta[filled],
                loglik[filled],
                np.r_[move, np.repeat(move[:1], size - n, axis=0)],
                np.bool_(iteration > 1),
                rows=o.rows,
            )
            n_response_passes += size
            b_new, l_new, F_new, _, H_new, g_new = (np.asarray(a)[:n] for a in out)
            keep = running[c]
            beta[c] = np.where(keep[:, None], b_new, beta[c])
            loglik[c] = np.where(keep, l_new, loglik[c])
            H[c] = np.where(keep[:, None, None], H_new, H[c])
            g[c] = np.where(keep[:, None], g_new, g[c])
            F[c] = F_new
            del chunk
        n_iter += running
        deviance = 2.0 * (lsat + F)
        bad = running & ~np.isfinite(deviance)
        stop[bad], running = FAILED_STOP, running & ~bad
        change = np.abs(deviance - deviance_old) / (0.1 + np.abs(deviance))
        deviance_old = np.where(running, deviance, deviance_old)
        done = running & (iteration > 2) & (change < control.epsilon)
        stop[done], running = CONVERGED_STOP, running & ~done
        if iteration > 2:
            better = running & (change < best)
            best = np.where(better, change, best)
            stalled = np.where(better, 0, stalled + running)
            stuck = running & (stalled >= control.stall_iterations)
            stop[stuck], running = NO_PROGRESS_STOP, running & ~stuck
        if not running.any():
            break
        crit = np.where(np.isnan(crit), deviance, crit)
        tol = np.abs(crit) * np.sqrt(np.finfo(float).eps)
        trying = running.copy()
        while True:
            trial = np.clip(rho + step, lo, hi)
            bw, ok, score, grad, hess, log_det, edf = (
                np.asarray(a)
                for a in _working_each(
                    H, g, beta, extra_all, units, trial, ranks, o.masks
                )
            )
            failed = trying & (
                ~ok.astype(bool)
                | ~np.isfinite(score)
                | ~np.all(np.isfinite(grad), axis=1)
            )
            stop[failed], running, trying = (
                FAILED_STOP,
                running & ~failed,
                trying & ~failed,
            )
            halve = (
                trying
                & np.any(step != 0, axis=1)
                & (np.einsum("km,km->k", grad, step) > deviance * STEP_HALVING_SHARE)
            )
            if not halve.any():
                break
            step = np.where(halve[:, None], 0.5 * step, step)
            trying = halve
        rho = np.where(running[:, None], trial, rho)
        proposed = np.where(running[:, None], bw, proposed)
        crit = np.where(running, 0.5 * (deviance + log_det - _log_pdets(o, rho)), crit)
        null_dim = np.array([b.columns.size - b.rank for b in o.basis], dtype=float)
        in_null = (edf - null_dim[None]) <= NULL_SPACE_EDF_TOL
        new_step = _steps_each(
            grad, hess, tol, rho, movable[None] & ~in_null, control.max_step
        )
        step = np.where(running[:, None], new_step, step)
    record = (stop, rho.copy(), n_iter, n_passes, n_response_passes)
    return record, rho, beta


# ---------------------------------------------------------------------------
# The entry.


def select_per_response(
    o: _Responses,
    free: np.ndarray,
    held: dict[int, float],
    start: np.ndarray | str,
    search: str,
    finish: bool,
    control: InterleavedControl | None,
) -> PerResponseFit:
    """The per-response choice (:func:`.responses.select_response_penalties`
    with ``choice="per_response"``); ``start`` is ``"initial"``, one vector of
    log penalties (shape ``(m,)``) or one per response (shape ``(B, m)``).
    With ``search="interleaved"`` and not ``finish``, each response is fitted
    at the log penalties where its iteration converged, from its
    coefficients there, and its search is not run (``converged`` is the
    iteration's convergence, ``n_steps`` 0)."""
    B, m = o.n_responses, len(o.blocks)
    units = _units(o)
    if isinstance(start, str):
        reference = _initial_each(o, held)
    else:
        reference = np.broadcast_to(np.asarray(start, dtype=float), (B, m)).copy()
    for j, value in held.items():
        reference[:, j] = value
    fits = _fit_each(o, np.arange(B), reference, None, units, free, False)
    kept, set_aside = _sorted_by_fit(o, fits, reference)
    rho0 = reference[kept]
    starts = None
    record = None
    if search == "interleaved":
        control = control or InterleavedControl()
        (stop, rho_i, n_iter, n_passes, n_resp), rho_it, beta_it = _interleaved_each(
            o, kept, rho0, free, fits, units, control
        )
        converged_it = stop == CONVERGED_STOP
        rho0 = np.where(converged_it[:, None], rho_it, rho0)
        starts = np.where(converged_it[:, None], beta_it, 0.0)
        stops = np.full(B, "set aside", dtype=object)
        stops[kept] = stop
        rho_all = reference.copy()
        rho_all[kept] = rho_i
        iterations = np.zeros(B, dtype=int)
        iterations[kept] = n_iter
        record = PerResponseInterleaved(
            tuple(stops), rho_all, iterations, n_passes, n_resp
        )
    search_ = _Search(o, kept, free, units, reference[kept], starts)
    if record is not None and not finish:
        current = search_.evaluate(rho0[:, free], np.ones(kept.size, dtype=bool))
        rho_f = rho0[:, free]
        search_.mode[:] = np.where(converged_it, _DONE, _FAILED)
        for i in np.flatnonzero(~converged_it):
            search_.reason[i] = f"its interleaved iteration stopped: {stop[i]}"
    else:
        rho_f, current = search_.run(rho0[:, free])
    rho = reference.copy()
    rho[kept[:, None], free[None, :]] = rho_f
    by_response: dict[int, RemlScore] = dict(zip(kept.tolist(), current, strict=True))
    if set_aside.size:
        scores = _fit_each(o, set_aside, reference[set_aside], None, units, free, True)
        by_response.update(zip(set_aside.tolist(), scores, strict=True))
    ordered = [by_response[b] for b in range(B)]
    final = _response_fits(o, ordered, rotate_back=True)
    gradient = np.full((B, m), np.nan)
    for i, b in enumerate(kept.tolist()):
        if current[i].gradient is not None:
            gradient[b, free] = current[i].gradient
    null_dim = np.array([b.columns.size - b.rank for b in o.blocks], dtype=float)
    held_mask = np.ones(m, dtype=bool)
    held_mask[free] = False
    converged = np.zeros(B, dtype=bool)
    converged[kept] = search_.mode == _DONE
    reason: list[str | None] = [None] * B
    for i, b in enumerate(kept.tolist()):
        reason[b] = search_.reason[i]
    for b in set_aside.tolist():
        reason[b] = "no finite maximum at its reference log penalties: set aside"
    n_evaluations = np.zeros(B, dtype=int)
    n_evaluations[kept] = search_.n_evaluations
    n_steps = np.zeros(B, dtype=int)
    n_steps[kept] = search_.n_steps
    parked = np.zeros((B, m), dtype=bool)
    parked[kept[:, None], free[None, :]] = search_.parked
    score = np.where(np.isfinite(final.score), final.score, np.nan)
    return PerResponseFit(
        rho=rho,
        score=score,
        gradient=gradient,
        at_boundary=_at_boundary(rho),
        in_null_space=(final.edf - null_dim[None]) <= NULL_SPACE_EDF_TOL,
        held=held_mask,
        converged=converged,
        reason=tuple(reason),
        n_evaluations=n_evaluations,
        n_steps=n_steps,
        n_rounds=search_.n_rounds,
        n_response_fits=search_.n_response_fits,
        parked=parked,
        responses=final,
        in_choice=kept,
        set_aside=set_aside,
        reference_rho=reference,
        interleaved=record,
    )
