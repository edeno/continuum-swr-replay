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
response then takes its own step. A response whose search has ended is left
out of the following rounds (its log penalties, coefficients and outputs are
final; :func:`_active_chunks`). The state of every search is a set of arrays
over the responses, and a round's control (the acceptance, the halving, the
freeze, the next step and its candidate) is one compiled function ``vmap``-ed
over them (:func:`_control`); a round brings to the host only values per
response and block (scores, gradients, Hessians, edf), and the covariance is
made once from the final fits. A block whose curve has shrunk to its limit
(its edf at its null space's dimension) while the score still falls toward the
upper bound is moved to the upper bound in one step instead of walked there
(``_JUMP``). Nothing of one response enters another's choice.

With ``search="interleaved"`` each response first runs the interleaved
iteration of :mod:`.interleaved` on its own (one working-model Newton step of
its own log penalties per iteration, its own step control and convergence;
one pass over the rows per iteration for the responses still iterating; the
coefficients and the information stay on the device between the pass and the
small-matrix kernel), then the search above from its answer. A response whose iteration stops
without converging starts the search at its reference, with no warm start.

The fits are in the penalties' eigenbasis, where every penalty is diagonal, so
each response's penalty is ``diag(sum_j exp(rho_bj) d_j)`` (``d_j`` the
eigenvalues of block ``j`` at its columns).
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from . import newton
from .constants import (
    LOG_PENALTY_BOUNDS,
    MAX_STEP_LENGTH,
    NULL_SPACE_EDF_TOL,
    REML_DECREMENT_TOL,
    REML_EIGEN_FLOOR,
    REML_MAX_STEPS,
    check_log_penalty,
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
    _summaries,
)
from .runtime import float64_kernel, in_float64

__all__ = [
    "PerResponseFit",
    "PerResponseInterleaved",
    "fit_each_response",
    "select_per_response",
]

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
        Its gradient there; NaN at the held blocks, for a set-aside response,
        and everywhere for the interleaved answer alone (``finish=False``:
        the REML derivatives are not computed).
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


@float64_kernel
def _penalty_matrices(units, rho):
    """Each response's penalty stack ``(c, m, P, P)`` and summed penalty
    ``(c, P, P)`` at ``rho`` (shape ``(c, m)``), made on the device, for the
    REML derivatives (on the host the stack of a chunk of 50 responses with
    12 blocks of P = 235 is 265 MB)."""
    s_j = jnp.exp(rho)[:, :, None] * units[None]
    stack = s_j[..., None] * jnp.eye(units.shape[1])
    return stack, stack.sum(axis=1)


@float64_kernel
def _summed_penalties(units, rho):
    """Each response's summed penalty ``(c, P, P)`` at ``rho`` (shape
    ``(c, m)``), without the stack of :func:`_penalty_matrices`."""
    s = (jnp.exp(rho)[:, :, None] * units[None]).sum(axis=1)
    return jax.vmap(jnp.diag)(s)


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
    summaries: bool = False,
) -> list:
    """Each response of ``indices`` fitted at its own log penalties ``rho``
    (shape ``(k, m)``) from ``starts`` (shape ``(k, P)``; zeros when None), a
    chunk at a time (``newton._fit`` on the chunk, every rule and status): a
    list of :class:`NewtonFit`; with ``summaries``, each fit's score,
    covariance and edf from its ``A`` (no pass over the rows), as
    :class:`.reml.RemlScore`."""
    out: list = []
    P = o.n_columns
    groups, size = o.chunks(indices)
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
        S = _summed_penalties(units, rho_c)
        fits = newton._fit(chunk, S, beta0, newton.NEWTON_MAX_STEPS, MAX_STEP_LENGTH)[
            :k
        ]
        fits = o._named(chunk, jax.device_put(S), beta0, fits)
        if summaries:
            out.extend(_summarized(o, chunk, fits, S, rho_c))
        else:
            out.extend(fits)
        position += k
        del chunk
    return out


def _summarized(
    o: _Responses, chunk: _Chunk, fits: list[NewtonFit], S: np.ndarray, rho: np.ndarray
) -> list[RemlScore]:
    """Each fit's Laplace score, covariance and edf at its own penalty ``S``
    (``responses._summaries``; the log determinant of each response's own
    penalty subtracted after), as :class:`.reml.RemlScore` without gradient
    and Hessian; a fit that did not converge has score inf."""
    c, P = S.shape[0], o.n_columns
    A = np.tile(np.eye(P), (c, 1, 1))
    b = np.zeros((c, P))
    loglik = np.zeros(c)
    for i, fit in enumerate(fits):
        if fit.converged:
            A[i], b[i], loglik[i] = fit.A, fit.beta, fit.loglik
    outputs = jax.device_get(
        _summaries(A, S, chunk.extra, b, o.masks, loglik, np.float64(0.0), chunk.n_null)
    )
    score = np.asarray(outputs[0]) - 0.5 * _log_pdets(o, rho)
    out = []
    for i, fit in enumerate(fits):
        if not fit.converged:
            out.append(RemlScore(np.inf, None, None, fit, 1.0))
            continue
        out.append(
            RemlScore(
                float(score[i]),
                None,
                None,
                fit,
                1.0,
                covariance=np.array(outputs[1][i]),
                edf=np.array(outputs[2][i]),
                edf_total=float(outputs[3][i]),
            )
        )
    return out


def _evaluate_each(
    o: _Responses,
    indices: np.ndarray,
    rho: np.ndarray,
    starts: np.ndarray | None,
    units: np.ndarray,
    free: np.ndarray,
    chunked: tuple[list[np.ndarray], int],
) -> dict:
    """Each response of ``indices`` fitted at its own log penalties ``rho``
    (shape ``(k, m)``) from ``starts``, with its Laplace score and its
    gradient, Hessian and edf over the blocks ``free``, as arrays: ``score``
    (k,; inf for a fit that did not converge or whose ``A`` is not positive
    definite), ``gradient`` (k, f), ``hessian`` (k, f, f), ``edf`` (k, f),
    ``finite`` (k,), ``beta`` (k, P) and ``fits`` (object array of
    :class:`NewtonFit`). The covariance is not brought to the host (the
    final fits' is made once, :func:`_final_scores`)."""
    k, f = indices.size, free.size
    out = {
        "score": np.full(k, np.inf),
        "gradient": np.zeros((k, f)),
        "hessian": np.zeros((k, f, f)),
        "edf": np.zeros((k, f)),
        "finite": np.zeros(k, dtype=bool),
        "beta": np.zeros((k, o.n_columns)),
        "fits": np.empty(k, dtype=object),
    }
    P = o.n_columns
    groups, size = chunked
    position = 0
    for group in groups:
        chunk = o.chunk_of(group, size)
        if any(b not in o.checks for b in group.tolist()):
            o.check(chunk)
        n = group.size
        rows = slice(position, position + n)
        rho_c = np.zeros((size, rho.shape[1]))
        rho_c[:n] = rho[rows]
        rho_c[n:] = rho_c[0]
        beta0 = np.zeros((size, P))
        if starts is not None:
            beta0[:n] = np.where(o.inactive_columns(group), 0.0, starts[rows])
            beta0[n:] = beta0[0]
        stack, S = _penalty_matrices(units, rho_c)
        fits = newton._fit(chunk, S, beta0, newton.NEWTON_MAX_STEPS, MAX_STEP_LENGTH)[
            :n
        ]
        fits = o._named(chunk, jax.device_put(S), beta0, fits)
        A = np.tile(np.eye(P), (size, 1, 1))
        b = np.zeros((size, P))
        loglik = np.zeros(size)
        converged = np.array([fit.converged for fit in fits])
        for i, fit in enumerate(fits):
            if fit.converged:
                A[i], b[i], loglik[i] = fit.A, fit.beta, fit.loglik
        outputs = _derivatives(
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
        score, edf, gradient, hessian, ok = jax.device_get(
            (outputs[0], outputs[2], outputs[4], outputs[5], outputs[6])
        )
        # the score's log|S|_+ term, left out of the kernel (each response has its own)
        score = np.asarray(score)[:n] - 0.5 * _log_pdets(o, rho_c[:n])
        finite = converged & np.asarray(ok, dtype=bool)[:n]
        out["score"][rows] = np.where(finite, score, np.inf)
        out["gradient"][rows] = np.where(
            finite[:, None], np.asarray(gradient)[:n][:, free], 0.0
        )
        out["hessian"][rows] = np.where(
            finite[:, None, None], np.asarray(hessian)[:n][:, free][:, :, free], 0.0
        )
        out["edf"][rows] = np.asarray(edf)[:n][:, free]
        out["finite"][rows] = finite
        out["beta"][rows] = b[:n]
        out["fits"][rows] = fits
        position += n
        del chunk
    return out


def _final_scores(
    o: _Responses, indices: np.ndarray, fits: np.ndarray, rho: np.ndarray, units
) -> list[RemlScore]:
    """The score, covariance and edf of each fit of the responses ``indices``
    at its log penalties ``rho`` (shape ``(k, m)``), from its ``A`` (no pass
    over the rows; ``responses._summaries``), as :class:`.reml.RemlScore`."""
    out: list[RemlScore] = []
    groups, size = o.chunks(indices)
    position = 0
    for group in groups:
        n = group.size
        rho_c = np.zeros((size, rho.shape[1]))
        rho_c[:n] = rho[position : position + n]
        rho_c[n:] = rho_c[0]
        S = _summed_penalties(units, rho_c)
        repeat = None if n == size else np.r_[np.arange(n), np.zeros(size - n, int)]
        extra = o.inactive_parts(group, repeat)[1]
        chunk = SimpleNamespace(
            extra=extra,
            n_null=np.full(size, float(o.n_null))
            - (0.0 if extra is None else extra.sum(axis=1)),
        )
        group_fits = list(fits[position : position + n])
        out.extend(_summarized(o, chunk, group_fits, S, rho_c)[:n])
        position += n
    return out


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
            # back from the eigenbasis: diag(Q G Q'), G = Z' W Z on the device
            gram = jnp.einsum("cnq,cn,cnr->cqr", chunk.Z, w, chunk.Z)
            xx_own = np.asarray(jnp.einsum("qa,cab,qb->cq", o.Q_own, gram, o.Q_own))[:k]
        for i, b in enumerate(group.tolist()):
            out[b] = _initial_from_diagonal(o, np.r_[xx_shared[i], xx_own[i]], held)
        del chunk
    return out


# ---------------------------------------------------------------------------
# The batched Newton search.


# ---------------------------------------------------------------------------
# The batched Newton search, its control as arrays over the responses.

#: Why a response's search ended without converging (``_ArraySearch.fail``).
_FAIL_REASONS = {
    1: "no finite REML score at its start",
    2: f"no stationary point in {REML_MAX_STEPS} steps",
    3: "its step is empty at the bounds",
    4: "no halving of its step lowered its score",
    5: (
        "it stopped where the score's curvature is negative and no step along "
        "that direction lowered it"
    ),
    6: f"the search reached {MAX_ROUNDS} evaluations",
}
_MOVING = (_LAST, _FULL, _PROBE, _JUMP)


def _newton_step_one(rho, gradient, hessian, fixed):
    """``reml._Curvature``'s Newton step and downhill probe for one response
    (``rho``, ``gradient`` (f,), ``hessian`` (f, f)): the terms held at a bound
    left out, and those ``fixed``, the Hessian scaled by
    ``sqrt(max(1, |H_jj|))``, its eigenvalues made positive and floored at
    ``REML_EIGEN_FLOOR max(1, max |eigenvalue|)``. Returns the step (f,),
    whether the Hessian has curvature below minus the floor, and the probe
    direction (f,), downhill first."""
    lo, hi = LOG_PENALTY_BOUNDS
    free = ~(((rho <= lo) & (gradient > 0)) | ((rho >= hi) & (gradient < 0))) & ~fixed
    scale = jnp.sqrt(jnp.maximum(1.0, jnp.abs(jnp.diagonal(hessian))))
    scaled = hessian / (scale[:, None] * scale[None, :])
    both = free[:, None] & free[None, :]
    eye = jnp.eye(rho.shape[0])
    scaled = jnp.where(both, scaled, eye * ~free[:, None])
    eigenvalues, vectors = jnp.linalg.eigh(scaled)
    on_free = (vectors**2).T @ free.astype(float) > 0.5
    largest = jnp.max(jnp.where(on_free, jnp.abs(eigenvalues), 0.0))
    floor = REML_EIGEN_FLOOR * jnp.maximum(1.0, largest)
    floored = jnp.maximum(jnp.abs(eigenvalues), floor)
    g = jnp.where(free, gradient, 0.0) / scale
    step = -vectors @ ((vectors.T @ g) / floored)
    step = jnp.where(free, step / scale, 0.0)
    negative = on_free[0] & (eigenvalues[0] < -floor)
    direction = jnp.where(free, vectors[:, 0] / scale, 0.0)
    direction = jnp.where(gradient @ direction > 0, -direction, direction)
    return step, negative, direction


def _next_probe(s, which):
    """The responses ``which`` go to their second probe, or fail after it."""
    second = which & (s["probe"] == 0)
    s["probe"] = jnp.where(second, 1, s["probe"])
    s["direction"] = jnp.where(second, -s["probe_dir"], s["direction"])
    s["scale"] = jnp.where(second, 1.0, s["scale"])
    s["halvings"] = jnp.where(second, 0, s["halvings"])
    failed = which & ~second
    s["mode"] = jnp.where(failed, _FAILED, s["mode"])
    s["fail"] = jnp.where(failed, 5, s["fail"])
    return s


def _control_one(s, t, has_trial, null_dim, plateau):
    """One response's round of the search: the trial's acceptance (when
    ``has_trial``), the halving, the freeze; then a new step when the
    response is to propose one (the Newton step, the probes along negative
    curvature, the last step, and a block shrunk to its limit moved to the
    upper bound at once); then the candidate and an empty step's end. ``s``
    and ``t`` are dicts of the response's state and trial (module code)."""
    lo, hi = LOG_PENALTY_BOUNDS
    s = dict(s)
    mode = s["mode"]
    # --- the trial
    active = has_trial & jnp.isin(mode, jnp.array(_MOVING))
    t_score = jnp.where(t["finite"], t["score"], jnp.inf)
    lower = t["finite"] & (t_score <= s["score"] + s["slack"])
    accept = active & (
        ((mode != _PROBE) & lower) | ((mode == _PROBE) & lower & (t_score < s["score"]))
    )
    for key in ("score", "gradient", "hessian", "edf"):
        s[key] = jnp.where(accept, t[key], s[key])
    s["rho"] = jnp.where(accept, s["candidate"], s["rho"])
    s["n_steps"] = s["n_steps"] + accept
    was_last = active & (mode == _LAST)
    jump_refused = active & ~accept & (mode == _JUMP)
    s["parked"] = s["parked"] | (s["jump"] & jump_refused)
    mode = jnp.where(jump_refused, _PROPOSE, mode)
    mode = jnp.where(was_last, _DONE, mode)
    mode = jnp.where(accept & ~was_last, _PROPOSE, mode)
    rejected = active & ~accept & ~was_last & ~jump_refused
    probe_flat = rejected & (mode == _PROBE) & lower
    halved = rejected & ~probe_flat
    s["halvings"] = s["halvings"] + halved
    s["scale"] = jnp.where(halved, 0.5 * s["scale"], s["scale"])
    out = halved & (s["halvings"] >= MAX_STEP_HALVINGS)
    full_out = out & (mode == _FULL)
    s["fail"] = jnp.where(full_out, 4, s["fail"])
    mode = jnp.where(full_out, _FAILED, mode)
    s["mode"] = mode
    s = _next_probe(s, probe_flat | (out & (mode == _PROBE)))
    s["accepted"] = accept
    # --- a new step
    propose = s["mode"] == _PROPOSE
    step, negative, down = _newton_step_one(
        s["rho"], s["gradient"], s["hessian"], s["parked"]
    )
    rounding = 8.0 * jnp.finfo(jnp.float64).eps * jnp.maximum(1.0, jnp.abs(s["score"]))
    small = -0.5 * (s["gradient"] @ step) < jnp.maximum(REML_DECREMENT_TOL, rounding)
    can_step = s["n_steps"] < REML_MAX_STEPS
    new = jnp.where(
        small & negative & can_step,
        _PROBE,
        jnp.where(small & ~negative, _LAST, jnp.where(can_step, _FULL, _FAILED)),
    )
    flat = (
        plateau
        & (s["edf"] - null_dim <= NULL_SPACE_EDF_TOL)
        & (s["rho"] < hi)
        & (s["gradient"] < 0)
        & ~s["parked"]
    )
    new = jnp.where(flat.any() & can_step, _JUMP, new)
    s["fail"] = jnp.where(propose & (new == _FAILED), 2, s["fail"])
    s["mode"] = jnp.where(propose, new, s["mode"])
    jump = flat & (new == _JUMP)
    s["jump"] = jnp.where(propose, jump, s["jump"])
    proposed = jnp.where(
        new == _JUMP,
        jnp.where(jump, hi - s["rho"], 0.0),
        jnp.where(new == _PROBE, down, step),
    )
    s["direction"] = jnp.where(propose, proposed, s["direction"])
    s["probe_dir"] = jnp.where(propose, down, s["probe_dir"])
    s["scale"] = jnp.where(propose, 1.0, s["scale"])
    s["halvings"] = jnp.where(propose, 0, s["halvings"])
    s["probe"] = jnp.where(propose, 0, s["probe"])
    s["slack"] = jnp.where(
        propose, jnp.where((new == _LAST) | (new == _JUMP), rounding, 0.0), s["slack"]
    )
    # --- the candidate; an empty step ends a last step, fails a full one and
    # sends a probe to its other direction
    moving = jnp.isin(s["mode"], jnp.array(_MOVING))
    candidate = jnp.clip(s["rho"] + s["scale"] * s["direction"], lo, hi)
    empty = moving & jnp.all(candidate == s["rho"])
    s["mode"] = jnp.where(empty & (s["mode"] == _LAST), _DONE, s["mode"])
    full_empty = empty & (s["mode"] == _FULL)
    s["fail"] = jnp.where(full_empty, 3, s["fail"])
    s["mode"] = jnp.where(full_empty, _FAILED, s["mode"])
    probe_empty = empty & (s["mode"] == _PROBE)
    s = _next_probe(s, probe_empty)
    candidate = jnp.clip(s["rho"] + s["scale"] * s["direction"], lo, hi)
    again = probe_empty & (s["mode"] == _PROBE) & jnp.all(candidate == s["rho"])
    s["mode"] = jnp.where(again, _FAILED, s["mode"])
    s["fail"] = jnp.where(again, 5, s["fail"])
    s["candidate"] = candidate
    return s


@float64_kernel(static_argnames=("has_trial", "plateau"))
def _control(state, trial, null_dim, has_trial, plateau):
    """:func:`_control_one` of every response (``vmap``)."""
    return jax.vmap(lambda s, t: _control_one(s, t, has_trial, null_dim, plateau))(
        state, trial
    )


class _ArraySearch:
    """The searches of the responses ``kept`` side by side (module
    docstring), over the free blocks: the state of every search is a set of
    arrays over the responses, and each round's control (acceptance,
    halving, freeze, the next step and the candidate) is one compiled
    function over them (:func:`_control`); only the fits and their scores
    are evaluated outside it."""

    def __init__(self, o, kept, free, units, full_rho, starts):
        self.o, self.kept, self.free, self.units = o, kept, free, units
        self.full = full_rho.copy()  # (k, m), the held blocks at their values
        self.starts = starts
        k = kept.size
        self.n_evaluations = np.zeros(k, dtype=int)
        self.n_rounds = 0
        self.n_response_fits = 0
        self.null_dim = np.array(
            [o.basis[j].columns.size - o.basis[j].rank for j in free.tolist()],
            dtype=float,
        )
        self.fits = np.empty(k, dtype=object)

    def evaluate(self, rho_free: np.ndarray, which: np.ndarray) -> dict:
        """The responses ``which`` (bool, (k,)) fitted at their rows of
        ``rho_free``, with their scores, gradients, Hessians and edf (of the
        free blocks) as arrays (inf and zeros where not fitted or not
        converged); their fits; the warm starts of ``which`` updated where
        the score is finite (as ``reml._Evaluator``)."""
        k, f = which.size, self.free.size
        # a response out of ``which`` has ended its search: it is not fitted again
        self.o.drop(self.kept[~which])
        full = self.full.copy()
        full[:, self.free] = rho_free
        fitted = which if _DROP_FINISHED else np.ones_like(which)
        idx = np.flatnonzero(fitted)
        chunked = (
            _active_chunks(self.o, self.kept[idx])
            if _DROP_FINISHED
            else self.o.chunks(self.kept)
        )
        found = _evaluate_each(
            self.o,
            self.kept[idx],
            full[idx],
            None if self.starts is None else self.starts[idx],
            self.units,
            self.free,
            chunked,
        )
        out = {
            "score": np.full(k, np.inf),
            "gradient": np.zeros((k, f)),
            "hessian": np.zeros((k, f, f)),
            "edf": np.zeros((k, f)),
            "finite": np.zeros(k, dtype=bool),
            "fits": np.empty(k, dtype=object),
        }
        for key in ("score", "gradient", "hessian", "edf", "finite", "fits"):
            out[key][idx] = found[key]
        out["finite"] &= which
        self.n_rounds += 1
        self.n_response_fits += len(chunked[0]) * chunked[1]
        self.n_evaluations += which
        update = out["finite"]
        if update.any():
            starts = (
                self.starts.copy()
                if self.starts is not None
                else np.zeros((k, self.o.n_columns))
            )
            starts[update] = found["beta"][update[idx]]
            self.starts = starts
        return out

    def run(self, start: np.ndarray) -> np.ndarray:
        """Every search from ``start`` (k, f) to its end; returns the log
        penalties of the free blocks (k, f). The fits there are
        :attr:`fits`; :attr:`mode`, :attr:`fail`, :attr:`n_steps` and
        :attr:`parked` say how each search ended."""
        k, f = self.kept.size, self.free.size
        current = self.evaluate(start, np.ones(k, dtype=bool))
        self.fits = current["fits"]
        state = {
            "rho": start.astype(float),
            "score": current["score"],
            "gradient": current["gradient"],
            "hessian": current["hessian"],
            "edf": current["edf"],
            "mode": np.where(current["finite"], _PROPOSE, _FAILED),
            "fail": np.where(current["finite"], 0, 1),
            "direction": np.zeros((k, f)),
            "probe_dir": np.zeros((k, f)),
            "scale": np.ones(k),
            "halvings": np.zeros(k, dtype=np.int64),
            "probe": np.zeros(k, dtype=np.int64),
            "slack": np.zeros(k),
            "jump": np.zeros((k, f), dtype=bool),
            "parked": np.zeros((k, f), dtype=bool),
            "n_steps": np.zeros(k, dtype=np.int64),
            "candidate": start.astype(float),
            "accepted": np.zeros(k, dtype=bool),
        }
        trial = {key: current[key] for key in ("score", "gradient", "hessian", "edf")}
        trial["finite"] = current["finite"]
        state = _control(state, trial, self.null_dim, False, _PLATEAU_JUMP)
        while True:
            mode = np.asarray(state["mode"])
            active = np.isin(mode, _MOVING)
            if not active.any():
                break
            if self.n_rounds >= MAX_ROUNDS:
                state["mode"] = np.where(active, _FAILED, mode)
                state["fail"] = np.where(active, 6, np.asarray(state["fail"]))
                break
            candidate = np.asarray(state["candidate"])
            trial = self.evaluate(
                np.where(active[:, None], candidate, np.asarray(state["rho"])), active
            )
            fits = trial.pop("fits")
            state = _control(state, trial, self.null_dim, True, _PLATEAU_JUMP)
            accepted = np.asarray(state["accepted"])
            self.fits[accepted] = fits[accepted]
        self.state = {key: np.asarray(v) for key, v in state.items()}
        return self.state["rho"]

    @property
    def mode(self) -> np.ndarray:
        return self.state["mode"]

    @property
    def n_steps(self) -> np.ndarray:
        return self.state["n_steps"]

    @property
    def parked(self) -> np.ndarray:
        return self.state["parked"]

    @property
    def reason(self) -> list[str | None]:
        return [_FAIL_REASONS.get(int(c)) for c in self.state["fail"]]


# ---------------------------------------------------------------------------
# The interleaved iteration, per response.


def _step_one(gradient, hessian, tol, rho, movable, max_step):
    """``interleaved._step`` for one response: the directions not converged
    among ``movable`` and not held at a bound, eigenvalues made positive and
    floored at ``sqrt(eps)`` of the largest, the largest element capped."""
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
    """:func:`_step_one` of each response (rows; ``tol`` (k,), ``movable``
    (k, m))."""
    return jax.vmap(_step_one, in_axes=(0, 0, 0, 0, 0, None))(
        gradient, hessian, tol, rho, movable, max_step
    )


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
    # each response's coefficients, the proposals and the information and
    # score at the coefficients stay on the device between the pass and the
    # small-matrix kernel; only values per response and block come to the host
    beta = jnp.asarray(beta)
    proposed = beta
    stop = np.array([ITERATION_LIMIT_STOP] * k, dtype=object)
    running = np.ones(k, dtype=bool)
    n_iter = np.zeros(k, dtype=int)
    deviance_old = np.full(k, np.nan)
    best = np.full(k, np.inf)
    stalled = np.zeros(k, dtype=int)
    crit = np.full(k, np.nan)
    lo, hi = LOG_PENALTY_BOUNDS
    H = jnp.zeros((k, P, P))
    g = jnp.zeros((k, P))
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
        else:
            cuts = [np.arange(pos[gi], pos[gi + 1]) for gi in range(len(groups))]
        parts = []
        for c in cuts:
            chunk = o.chunk_of(kept[c], size)
            n = c.size
            filled = np.r_[c, np.repeat(c[:1], size - n)]
            move = jnp.where(running[filled, None], proposed[filled], beta[filled])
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
                move,
                np.bool_(iteration > 1),
                rows=o.rows,
            )
            n_response_passes += size
            b_new, l_new, F_new, _, H_new, g_new = out
            keep = running[c]
            loglik[c] = np.where(keep, np.asarray(l_new)[:n], loglik[c])
            F[c] = np.asarray(F_new)[:n]
            parts.append((c, b_new[:n], H_new[:n], g_new[:n]))
            del chunk
        # one scatter per iteration of the responses in the pass
        c = np.concatenate([part[0] for part in parts])
        keep = jnp.asarray(running[c])
        b_new, H_new, g_new = (
            jnp.concatenate([part[i] for part in parts]) for i in (1, 2, 3)
        )
        beta = beta.at[c].set(jnp.where(keep[:, None], b_new, beta[c]))
        H = H.at[c].set(jnp.where(keep[:, None, None], H_new, H[c]))
        g = g.at[c].set(jnp.where(keep[:, None], g_new, g[c]))
        del parts, b_new, H_new, g_new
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
            bw, *small = _working_each(
                H, g, beta, extra_all, units, trial, ranks, o.masks
            )
            ok, score, grad, hess, log_det, edf = jax.device_get(small)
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
        proposed = jnp.where(jnp.asarray(running)[:, None], bw, proposed)
        crit = np.where(running, 0.5 * (deviance + log_det - _log_pdets(o, rho)), crit)
        null_dim = np.array([b.columns.size - b.rank for b in o.basis], dtype=float)
        in_null = (edf - null_dim[None]) <= NULL_SPACE_EDF_TOL
        new_step = np.asarray(
            _steps_each(
                grad, hess, tol, rho, movable[None] & ~in_null, control.max_step
            )
        )
        step = np.where(running[:, None], new_step, step)
    record = (stop, rho.copy(), n_iter, n_passes, n_response_passes)
    return record, rho, np.asarray(beta)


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
    log penalties (shape ``(m,)``) or one per response (shape ``(B, m)``), in
    which a NaN entry is that response's mgcv starting value for the block.
    With ``search="interleaved"`` and not ``finish``, each response is fitted
    at the log penalties where its iteration converged, from its
    coefficients there, with its score, covariance and edf from ``A`` (no
    pass over the rows for the REML derivatives: ``gradient`` is NaN), and
    its search is not run (``converged`` is the iteration's convergence,
    ``n_steps`` 0)."""
    B, m = o.n_responses, len(o.blocks)
    units = _units(o)
    if isinstance(start, str):
        reference = _initial_each(o, held)
    else:
        reference = np.broadcast_to(np.asarray(start, dtype=float), (B, m)).copy()
        missing = np.isnan(reference)
        missing[:, list(held)] = False
        if missing.any():
            reference = np.where(missing, _initial_each(o, held), reference)
    for j, value in held.items():
        reference[:, j] = value
    fits = _fit_each(o, np.arange(B), reference, None, units)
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
    if record is not None and not finish:
        # the answer alone: each response's fit at its iteration's log
        # penalties, its score, covariance and edf from ``A``; no derivatives
        current = _fit_each(o, kept, rho0, starts, units, summaries=True)
        rho_f = rho0[:, free]
        mode = np.where(converged_it, _DONE, _FAILED)
        reason_kept = [
            None if c else f"its interleaved iteration stopped: {s_}"
            for c, s_ in zip(converged_it, stop, strict=True)
        ]
        n_steps_kept = np.zeros(kept.size, dtype=int)
        parked_kept = np.zeros((kept.size, free.size), dtype=bool)
        gradient_kept = np.full((kept.size, free.size), np.nan)
        n_evaluations_kept, n_rounds, n_response_fits = 1, 1, 0
    else:
        search_ = _ArraySearch(o, kept, free, units, reference[kept], starts)
        rho_f = search_.run(rho0[:, free])
        fits_kept = search_.fits
        mode, n_steps_kept, parked_kept = (
            search_.mode,
            search_.n_steps,
            search_.parked,
        )
        reason_kept = search_.reason
        for i in np.flatnonzero(search_.state["fail"] == 1):
            reason_kept[i] = (
                f"no finite REML score at its start {rho0[i]}: {fits_kept[i].status}"
            )
        finite = np.isfinite(search_.state["score"])
        gradient_kept = np.where(finite[:, None], search_.state["gradient"], np.nan)
        n_evaluations_kept = search_.n_evaluations
        n_rounds, n_response_fits = search_.n_rounds, search_.n_response_fits
        full_kept = reference[kept].copy()
        full_kept[:, free] = rho_f
        current = _final_scores(o, kept, fits_kept, full_kept, units)
    rho = reference.copy()
    rho[kept[:, None], free[None, :]] = rho_f
    by_response: dict[int, RemlScore] = dict(zip(kept.tolist(), current, strict=True))
    if set_aside.size:
        scores = _fit_each(
            o, set_aside, reference[set_aside], None, units, summaries=True
        )
        by_response.update(zip(set_aside.tolist(), scores, strict=True))
    ordered = [by_response[b] for b in range(B)]
    final = _response_fits(o, ordered, rotate_back=True)
    gradient = np.full((B, m), np.nan)
    gradient[kept[:, None], free[None, :]] = gradient_kept
    null_dim = np.array([b.columns.size - b.rank for b in o.blocks], dtype=float)
    held_mask = np.ones(m, dtype=bool)
    held_mask[free] = False
    converged = np.zeros(B, dtype=bool)
    converged[kept] = mode == _DONE
    reason: list[str | None] = [None] * B
    for i, b in enumerate(kept.tolist()):
        reason[b] = reason_kept[i]
    for b in set_aside.tolist():
        reason[b] = "no finite maximum at its reference log penalties: set aside"
    n_evaluations = np.zeros(B, dtype=int)
    n_evaluations[kept] = n_evaluations_kept
    n_steps = np.zeros(B, dtype=int)
    n_steps[kept] = n_steps_kept
    parked = np.zeros((B, m), dtype=bool)
    parked[kept[:, None], free[None, :]] = parked_kept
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
        n_rounds=n_rounds,
        n_response_fits=n_response_fits,
        parked=parked,
        responses=final,
        in_choice=kept,
        set_aside=set_aside,
        reference_rho=reference,
        interleaved=record,
    )


@in_float64
def fit_each_response(
    lik,
    X: np.ndarray,
    Y: np.ndarray,
    aux: object,
    blocks,
    rho: np.ndarray,
    *,
    own_block=None,
    n_own: int = 0,
    response_chunk: int | None = None,
    row_chunk: int | None = None,
    keep=None,
    inactive=None,
) -> ResponseFits:
    """Fit every response at its own given log penalties.

    As :func:`.responses.fit_responses`, but response ``b`` at ``rho[b]``:
    each response's Newton fit in the penalties' eigenbasis (the fits of the
    per-response choice), its covariance, edf and Laplace score there, rotated
    back to the design's columns.

    Parameters
    ----------
    lik, X, Y, aux, blocks, own_block, n_own, response_chunk, row_chunk, keep, inactive
        As :func:`.responses.fit_responses`.
    rho : np.ndarray, shape (B, m)
        Each response's log penalties, each allowed
        (``constants.check_log_penalty``).

    Returns
    -------
    ResponseFits

    Raises
    ------
    ValueError
        As :func:`.responses.fit_responses`, and for ``rho`` of another shape
        or with a value that is not allowed.
    """
    o = _Responses(
        lik,
        X,
        Y,
        aux,
        blocks,
        own_block,
        n_own,
        response_chunk,
        row_chunk,
        True,
        keep,
        inactive,
    )
    B, m = o.n_responses, len(o.blocks)
    given = np.asarray(rho, dtype=float)
    if given.shape != (B, m):
        raise ValueError(
            f"log penalties of shape {given.shape}: one row per response, "
            f"shape {(B, m)}"
        )
    for value in given.ravel():
        check_log_penalty(float(value), "log penalties")
    scores = _fit_each(o, np.arange(B), given, None, _units(o), summaries=True)
    return _response_fits(o, scores, rotate_back=True)
