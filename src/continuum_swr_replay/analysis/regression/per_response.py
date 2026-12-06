"""Each response's own log penalties, chosen by its own REML, on one shared
design (:func:`.response_search.select_response_penalties` with
``choice="per_response"``).

Response ``b`` has its own vector of log penalties ``rho_b`` (shape ``(m,)``)
and is fitted and scored exactly as :func:`.penalty_search.select_penalties` fits and
scores one session of design ``[X | Z_b]``: its Laplace REML score alone is
maximized by the Newton search of :func:`.penalty_search.search_log_penalties` (the same curvature,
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
one pass over the rows per iteration for the responses still iterating, a
chunk at a time; a chunk's coefficients and information stay on the device
from its pass to its small-matrix kernel, which runs on that chunk alone, so
no ``(P, P)`` array of every response is held), then the search above from
its answer. A response whose iteration stops without converging starts the
search at its reference, with no warm start. Without the search
(``finish=False``) such a response is fitted where its iteration stopped (at
its reference after a failed iteration) and reported not converged: its fit
is not an estimate (:class:`PerResponseFit`).

The fits are in the penalties' eigenbasis, where every penalty is diagonal, so
each response's penalty is ``diag(sum_j exp(rho_bj) d_j)`` (``d_j`` the
eigenvalues of block ``j`` at its columns).
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .constants import (
    LOG_PENALTY_BOUNDS,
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
    InterleavedControl,
    coefficient_step_and_row_pass,
    relative_change,
    saturated,
    steps_each,
    stopped,
    to_halve,
    working_each,
)
from .newton import MAX_STEP_HALVINGS
from .penalty_search import (
    at_boundary,
)
from .reml import (
    RemlScore,
)
from .response_start import (
    continued,
    initial_from_diagonal,
    sorted_by_fit,
    weighted_diagonals,
)
from .responses import (
    ResponseFits,
    Responses,
    converged_parts,
    derivatives,
    response_fits,
    scored,
    summarized,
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
    n_iterations : np.ndarray of int, shape (B,)
        Its iterations (a response whose iteration has stopped is not in the
        next pass over the rows).
    """

    stop: tuple[str, ...]
    n_iterations: np.ndarray


@dataclass(frozen=True)
class PerResponseFit:
    """Each response's own log penalties, chosen by its own REML, and its fit
    there.

    Only a response with ``converged[b]`` True has an estimate. For any other
    response ``rho[b]`` and its fit (coefficients, covariance, edf, score) are
    returned so that the call does not stop for one response, but they are
    not the REML choice and a caller must not read them as an estimate: a
    set-aside response is fitted at its reference; with ``finish=False`` a
    response whose interleaved iteration stopped at its iteration limit or
    without progress is fitted at the last log penalties its iteration
    reached, and one whose iteration failed (a deviance or working score
    that is not finite, an ``A`` that cannot be factored) at its reference;
    a response whose final fit did not converge has that fit's status.
    ``reason[b]`` says which.

    Attributes
    ----------
    rho : np.ndarray, shape (B, m)
        Each response's log penalties (held ones as given; a set-aside
        response's at its reference; see above for a response that did not
        converge).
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
        True when the response's search stopped at a stationary point (with
        ``finish=False``: its interleaved iteration converged) and its fit at
        ``rho[b]`` has status ``CONVERGED``; False for a set-aside response.
    reason : tuple of (str or None), length B
        Why a search or iteration did not converge (and where the response
        was fitted then), why its final fit did not converge, or why it was
        set aside; None for a converged response.
    n_evaluations : np.ndarray of int, shape (B,)
        The batched evaluations each response took part in until its search
        ended, the start included (0 for a set-aside response).
    n_steps : np.ndarray of int, shape (B,)
        Its accepted Newton steps (a block moved to its limit counts one).
    n_rounds : int
        Batched evaluations of the search (until the last response ended; a
        response whose search has ended is not fitted again).
    parked : np.ndarray of bool, shape (B, m)
        A block whose curve shrank to its limit and that was held where it
        was, because moving it to the upper bound raised the score (the
        module docstring); False almost everywhere.
    responses : ResponseFits
        Every response's fit at its ``rho``, rotated back to the design's
        columns.
    in_choice, set_aside : np.ndarray of int
        The responses with a converged fit at their reference, and those
        whose fit there did not converge (no finite maximum, or a numerical
        failure such as the step limit after
        ``response_start.SCREEN_CONTINUATION_ROUNDS`` more rounds; fitted at
        their reference, not chosen).
    reference_rho : np.ndarray, shape (B, m)
    interleaved : PerResponseInterleaved or None
    set_aside_reasons : tuple of str
        Why each of ``set_aside`` was set aside (in its order): its fit's
        status, its Newton steps and its reference log penalties.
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
    parked: np.ndarray
    responses: ResponseFits
    in_choice: np.ndarray
    set_aside: np.ndarray
    reference_rho: np.ndarray
    interleaved: PerResponseInterleaved | None
    set_aside_reasons: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Penalties, fits and scores per response.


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


def _log_pdets(o: Responses, rho: np.ndarray) -> np.ndarray:
    """Each response's ``log|S|_+`` at ``rho`` (shape ``(k, m)``)."""
    return rho @ o.ranks + sum(b.log_pdet for b in o.basis)


def _active_chunks(o: Responses, indices: np.ndarray) -> tuple[list[np.ndarray], int]:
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
    o: Responses,
    indices: np.ndarray,
    rho: np.ndarray,
    starts: np.ndarray | None,
    summaries: bool = False,
) -> list:
    """Each response of ``indices`` fitted at its own log penalties ``rho``
    (shape ``(k, m)``) from ``starts`` (shape ``(k, P)``; zeros when None), a
    chunk at a time (``newton.fit_batch`` on the chunk, every rule and status): a
    list of :class:`NewtonFit`; with ``summaries``, each fit's score,
    covariance and edf from its ``A`` (no pass over the rows), as
    :class:`.reml.RemlScore`."""
    if summaries:
        then = scored(o, _log_pdets(o, rho))
    else:

        def then(chunk, fits, filled, S):
            return fits

    return o.fit(
        indices, lambda filled: _summed_penalties(o.units, rho[filled]), starts, then
    )


def _evaluate_each(
    o: Responses,
    indices: np.ndarray,
    rho: np.ndarray,
    starts: np.ndarray | None,
    free: np.ndarray,
    chunked: tuple[list[np.ndarray], int],
) -> dict:
    """Each response of ``indices`` fitted at its own log penalties ``rho``
    (shape ``(k, m)``) from ``starts``, a chunk at a time (``chunked``), with
    its Laplace score and its gradient, Hessian and edf over the blocks
    ``free``, as arrays: ``score`` (k,; inf for a fit that did not converge
    or whose ``A`` is not positive definite), ``gradient`` (k, f),
    ``hessian`` (k, f, f), ``edf`` (k, f), ``finite`` (k,), ``beta`` (k, P)
    and ``fits`` (object array of :class:`NewtonFit`). The covariance is not
    brought to the host (the final fits' is made once,
    :func:`_final_scores`)."""
    k, f, P = indices.size, free.size, o.n_columns
    out = {
        "score": np.full(k, np.inf),
        "gradient": np.zeros((k, f)),
        "hessian": np.zeros((k, f, f)),
        "edf": np.zeros((k, f)),
        "finite": np.zeros(k, dtype=bool),
        "beta": np.zeros((k, P)),
        "fits": np.empty(k, dtype=object),
    }
    log_pdets = _log_pdets(o, rho)

    def then(chunk, fits, filled, S):
        n = len(fits)
        rows = filled[:n]
        stack, _ = _penalty_matrices(o.units, rho[filled])
        A, b, loglik = converged_parts(fits, chunk.size, P)
        outputs = derivatives(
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
        score = np.asarray(score)[:n] - 0.5 * log_pdets[rows]
        converged = np.array([fit.converged for fit in fits])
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
        return []

    o.fit(
        indices,
        lambda filled: _summed_penalties(o.units, rho[filled]),
        starts,
        then,
        chunked,
    )
    return out


def _final_scores(
    o: Responses, indices: np.ndarray, fits: np.ndarray, rho: np.ndarray
) -> list[RemlScore]:
    """The score, covariance and edf of each fit of the responses ``indices``
    at its log penalties ``rho`` (shape ``(k, m)``), from its ``A`` (no pass
    over the rows; ``responses.summarized``), as :class:`.reml.RemlScore`."""
    out: list[RemlScore] = []
    groups, size = o.chunks(indices)
    log_pdets = _log_pdets(o, rho)
    position = 0
    for group in groups:
        n = group.size
        filled = position + np.r_[np.arange(n), np.zeros(size - n, dtype=int)]
        repeat = None if n == size else filled - position
        extra = o.inactive_parts(group, repeat)[1]
        S = _summed_penalties(o.units, rho[filled])
        group_fits = list(fits[position : position + n])
        out.extend(summarized(o, group_fits, S, extra, size, log_pdets[filled]))
        position += n
    return out


def _initial_each(o: Responses, held: dict[int, float]) -> np.ndarray:
    """mgcv's starting log penalties computed for each response alone
    (:func:`.response_start.initial_penalties` with one response), shape
    ``(B, m)``."""
    return np.stack(
        [initial_from_diagonal(o, xx, held) for xx in weighted_diagonals(o)]
    )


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
    """``penalty_search._Curvature``'s Newton step and downhill probe for one response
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


def _control_one(s, t, has_trial, null_dim):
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
        (s["edf"] - null_dim <= NULL_SPACE_EDF_TOL)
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


@float64_kernel(static_argnames=("has_trial",))
def _control(state, trial, null_dim, has_trial):
    """:func:`_control_one` of every response (``vmap``)."""
    return jax.vmap(lambda s, t: _control_one(s, t, has_trial, null_dim))(state, trial)


class _ArraySearch:
    """The searches of the responses ``kept`` side by side (module
    docstring), over the free blocks: the state of every search is a set of
    arrays over the responses, and each round's control (acceptance,
    halving, freeze, the next step and the candidate) is one compiled
    function over them (:func:`_control`); only the fits and their scores
    are evaluated outside it."""

    def __init__(self, o, kept, free, full_rho, starts):
        self.o, self.kept, self.free = o, kept, free
        self.full = full_rho.copy()  # (k, m), the held blocks at their values
        self.starts = starts
        k = kept.size
        self.n_evaluations = np.zeros(k, dtype=int)
        self.n_rounds = 0
        self.null_dim = o.null_dim[free]
        self.fits = np.empty(k, dtype=object)

    def evaluate(self, rho_free: np.ndarray, which: np.ndarray) -> dict:
        """The responses ``which`` (bool, (k,)) fitted at their rows of
        ``rho_free``, with their scores, gradients, Hessians and edf (of the
        free blocks) as arrays (inf and zeros where not fitted or not
        converged); their fits; the warm starts of ``which`` updated where
        the score is finite (as ``penalty_search._Evaluator``)."""
        k, f = which.size, self.free.size
        # a response out of ``which`` has ended its search: it is not fitted again
        self.o.drop(self.kept[~which])
        full = self.full.copy()
        full[:, self.free] = rho_free
        idx = np.flatnonzero(which)
        chunked = _active_chunks(self.o, self.kept[idx])
        found = _evaluate_each(
            self.o,
            self.kept[idx],
            full[idx],
            None if self.starts is None else self.starts[idx],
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
        self.n_rounds += 1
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
        :attr:`fits`; :attr:`state` (``mode``, ``fail``, ``n_steps``,
        ``parked``, ``score``, ``gradient``) says how each search ended."""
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
        state = _control(state, trial, self.null_dim, False)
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
            state = _control(state, trial, self.null_dim, True)
            accepted = np.asarray(state["accepted"])
            self.fits[accepted] = fits[accepted]
        self.state = {key: np.asarray(v) for key, v in state.items()}
        return self.state["rho"]

    @property
    def reason(self) -> list[str | None]:
        """Why each search did not converge (None when it did)."""
        return [_FAIL_REASONS.get(int(c)) for c in self.state["fail"]]


# ---------------------------------------------------------------------------
# The interleaved iteration, per response.


def _interleaved_each(o, kept, reference, free, screen_fits, control):
    """Each response's interleaved iteration (``interleaved.interleaved_search``
    for one response), side by side: every iteration one pass over the rows
    for the responses still iterating (a response that has stopped is in no
    later pass). Returns each response's stop (k,), iterations (k,), log
    penalties where it stopped (k, m) and coefficients (k, P)."""
    m = len(o.blocks)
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
            saturated(o.lik, chunk.Y, chunk.row_weight)
        )[: group.size]
        del chunk
    rho = reference.astype(float).copy()
    step = np.zeros((k, m))
    # each response's coefficients and proposals stay on the device; the
    # information and score of a chunk's responses stay there from its pass
    # to its small-matrix kernel, one chunk at a time (no (k, P, P) array);
    # only values per response and block come to the host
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
    extra_all = o.inactive_columns(kept).astype(float)

    for iteration in range(1, control.max_iterations + 1):
        if not running.any():
            break
        s = np.exp(rho) @ o.units  # (k, P)
        # the positions (into kept) of the responses in this pass, by chunk;
        # each chunk's iteration is its responses' own, so a chunk is taken
        # through the pass, the stopping rule and the step before the next
        cuts, size = _active_chunks(o, np.flatnonzero(running))
        for c in cuts:
            chunk = o.chunk_of(kept[c], size)
            n = c.size
            filled = np.r_[c, np.repeat(c[:1], size - n)]
            pad = np.r_[np.arange(n), np.zeros(size - n, dtype=int)]  # into c
            out = coefficient_step_and_row_pass(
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
                proposed[filled],
                np.bool_(iteration > 1),
                rows=o.rows,
            )
            del chunk
            b_new, l_new, F_new, _, H, g = out
            loglik[c] = np.asarray(l_new)[:n]
            beta = beta.at[c].set(b_new[:n])
            n_iter[c] += 1
            run = np.ones(n, dtype=bool)
            deviance = 2.0 * (lsat[c] + np.asarray(F_new)[:n])
            bad = ~np.isfinite(deviance)
            stop[c[bad]], run = FAILED_STOP, run & ~bad
            change = relative_change(deviance, deviance_old[c])
            deviance_old[c] = np.where(run, deviance, deviance_old[c])
            done, stuck, best[c], stalled[c] = stopped(
                change, iteration, best[c], stalled[c], run, control
            )
            stop[c[done]], run = CONVERGED_STOP, run & ~done
            stop[c[stuck]], run = NO_PROGRESS_STOP, run & ~stuck
            if not run.any():
                running[c] = run
                continue
            crit_c = np.where(np.isnan(crit[c]), deviance, crit[c])
            tol = np.abs(crit_c) * np.sqrt(np.finfo(float).eps)
            rho_c, step_c = rho[c], step[c]
            trying = run.copy()
            while True:
                trial = np.clip(rho_c + step_c, lo, hi)
                bw, *small = working_each(
                    H,
                    g,
                    beta[filled],
                    extra_all[filled],
                    o.units,
                    trial[pad],
                    ranks,
                    o.masks,
                )
                ok, score, grad, hess, log_det, edf = (
                    np.asarray(x)[:n] for x in jax.device_get(small)
                )
                failed = trying & (
                    ~ok.astype(bool)
                    | ~np.isfinite(score)
                    | ~np.all(np.isfinite(grad), axis=1)
                )
                stop[c[failed]], run, trying = (
                    FAILED_STOP,
                    run & ~failed,
                    trying & ~failed,
                )
                halve = trying & to_halve(grad, step_c, deviance)
                if not halve.any():
                    break
                step_c = np.where(halve[:, None], 0.5 * step_c, step_c)
                trying = halve
            del H, g
            rho_c = np.where(run[:, None], trial, rho_c)
            proposed = proposed.at[c].set(
                jnp.where(jnp.asarray(run)[:, None], bw[:n], proposed[c])
            )
            crit[c] = np.where(
                run, 0.5 * (deviance + log_det - _log_pdets(o, rho_c)), crit_c
            )
            in_null = (edf - o.null_dim[None]) <= NULL_SPACE_EDF_TOL
            new_step = np.asarray(
                steps_each(
                    grad[pad],
                    hess[pad],
                    tol[pad],
                    rho_c[pad],
                    (movable[None] & ~in_null)[pad],
                    control.max_step,
                )
            )[:n]
            rho[c] = rho_c
            step[c] = np.where(run[:, None], new_step, step_c)
            running[c] = run
    return stop, n_iter, rho, np.asarray(beta)


# ---------------------------------------------------------------------------
# The entry.


def select_per_response(
    o: Responses,
    free: np.ndarray,
    held: dict[int, float],
    start: np.ndarray | str,
    search: str,
    finish: bool,
    control: InterleavedControl | None,
) -> PerResponseFit:
    """The per-response choice (:func:`.response_search.select_response_penalties`
    with ``choice="per_response"``); ``start`` is ``"initial"``, one vector of
    log penalties (shape ``(m,)``) or one per response (shape ``(B, m)``), in
    which a NaN entry is that response's mgcv starting value for the block.
    With ``search="interleaved"`` and not ``finish``, each response is fitted
    at the log penalties where its iteration stopped, from its coefficients
    there (at its reference, from zero, after a failed iteration), with its
    score, covariance and edf from ``A`` (no pass over the rows for the REML
    derivatives: ``gradient`` is NaN), and its search is not run
    (``n_steps`` 0). ``converged`` is True only where the iteration converged
    and the fit converged; :class:`PerResponseFit` says what the others
    hold."""
    B, m = o.n_responses, len(o.blocks)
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
    fits = continued(
        _fit_each(o, np.arange(B), reference, None),
        lambda indices, starts: _fit_each(o, indices, reference[indices], starts),
    )
    kept, set_aside, set_aside_reasons = sorted_by_fit(o, fits, reference)
    rho0 = reference[kept]
    starts = None
    record = None
    if search == "interleaved":
        control = control or InterleavedControl()
        stop, n_iter, rho_it, beta_it = _interleaved_each(
            o, kept, rho0, free, fits, control
        )
        converged_it = stop == CONVERGED_STOP
        # the answer alone keeps where an iteration stopped by its limit or
        # without progress; the search restarts it at its reference
        taken = converged_it if finish else stop != FAILED_STOP
        rho0 = np.where(taken[:, None], rho_it, rho0)
        starts = np.where(taken[:, None], beta_it, 0.0)
        stops = np.full(B, "set aside", dtype=object)
        stops[kept] = stop
        iterations = np.zeros(B, dtype=int)
        iterations[kept] = n_iter
        record = PerResponseInterleaved(tuple(stops), iterations)
    if record is not None and not finish:
        # the answer alone: each response's fit at its iteration's log
        # penalties, its score, covariance and edf from ``A``; no derivatives
        current = _fit_each(o, kept, rho0, starts, summaries=True)
        rho_f = rho0[:, free]
        mode = np.where(converged_it, _DONE, _FAILED)
        reason_kept = [
            None
            if c
            else f"its interleaved iteration stopped: {s_}; fitted at its "
            "reference log penalties, not an estimate"
            if s_ == FAILED_STOP
            else f"its interleaved iteration stopped: {s_}; fitted at the last "
            "log penalties it reached, not an estimate"
            for c, s_ in zip(converged_it, stop, strict=True)
        ]
        n_steps_kept = np.zeros(kept.size, dtype=int)
        parked_kept = np.zeros((kept.size, free.size), dtype=bool)
        gradient_kept = np.full((kept.size, free.size), np.nan)
        n_evaluations_kept, n_rounds = 1, 1
    else:
        search_ = _ArraySearch(o, kept, free, reference[kept], starts)
        rho_f = search_.run(rho0[:, free])
        fits_kept = search_.fits
        mode = search_.state["mode"]
        n_steps_kept = search_.state["n_steps"]
        parked_kept = search_.state["parked"]
        reason_kept = search_.reason
        for i in np.flatnonzero(search_.state["fail"] == 1):
            reason_kept[i] = (
                f"no finite REML score at its start {rho0[i]}: {fits_kept[i].status}"
            )
        finite = np.isfinite(search_.state["score"])
        gradient_kept = np.where(finite[:, None], search_.state["gradient"], np.nan)
        n_evaluations_kept = search_.n_evaluations
        n_rounds = search_.n_rounds
        full_kept = reference[kept].copy()
        full_kept[:, free] = rho_f
        current = _final_scores(o, kept, fits_kept, full_kept)
    rho = reference.copy()
    rho[kept[:, None], free[None, :]] = rho_f
    by_response: dict[int, RemlScore] = dict(zip(kept.tolist(), current, strict=True))
    if set_aside.size:
        scores = _fit_each(o, set_aside, reference[set_aside], None, summaries=True)
        by_response.update(zip(set_aside.tolist(), scores, strict=True))
    ordered = [by_response[b] for b in range(B)]
    final = response_fits(o, ordered, rotate_back=True)
    gradient = np.full((B, m), np.nan)
    gradient[kept[:, None], free[None, :]] = gradient_kept
    held_mask = np.ones(m, dtype=bool)
    held_mask[free] = False
    # converged: the search (or the iteration) converged AND the final fit
    fit_converged = np.array([score.fit.converged for score in current], dtype=bool)
    converged = np.zeros(B, dtype=bool)
    converged[kept] = (mode == _DONE) & fit_converged
    reason: list[str | None] = [None] * B
    for i, b in enumerate(kept.tolist()):
        reason[b] = reason_kept[i]
        if reason[b] is None and not fit_converged[i]:
            reason[b] = (
                f"its fit at the chosen log penalties ended: {current[i].fit.status}"
            )
    for b, why in zip(set_aside.tolist(), set_aside_reasons, strict=True):
        reason[b] = f"{why}: set aside"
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
        at_boundary=at_boundary(rho),
        in_null_space=(final.edf - o.null_dim[None]) <= NULL_SPACE_EDF_TOL,
        held=held_mask,
        converged=converged,
        reason=tuple(reason),
        n_evaluations=n_evaluations,
        n_steps=n_steps,
        n_rounds=n_rounds,
        parked=parked,
        responses=final,
        in_choice=kept,
        set_aside=set_aside,
        reference_rho=reference,
        interleaved=record,
        set_aside_reasons=set_aside_reasons,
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
    o = Responses(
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
    scores = _fit_each(o, np.arange(B), given, None, summaries=True)
    return response_fits(o, scores, rotate_back=True)
