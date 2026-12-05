"""Many responses on one shared design, each with its own coefficients, and a
pooled REML choice of the penalties over them, in float64.

Response ``b`` is fitted on the design ``D_b = [X | Z_b]``: ``X``, shape
``(n_rows, p)``, is shared by every response; ``Z_b``, shape ``(n_rows, q)``,
is the response's own (in the mPFC models, a cell's columns of its own spike
history beside the day's shared columns), made by the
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
A response's padded counts and own block (padded and rotated) do not depend on
the log penalties: they are made once per call and kept, on the device or on
the host, within the budgets of :class:`KeptChunks`, for every fit of the call
(the screen, each grid point and step of a search); a chunk is stacked from
its responses' parts, so cutting the responses into other chunks makes
nothing again.
The family is the Poisson or the Bernoulli (the diagonal families whose REML
score is the Laplace one); the profiled Gaussian and the grouped softmax are
refused.

**Peak memory on the device** (float64, 8 bytes; ``n`` the padded rows, ``c``
the responses of a chunk, ``r`` the rows of a row chunk, ``m`` the blocks,
``B`` the responses of the call):

    8 [n p + c n (2 q + 9) + 4 c r P + c (m^2 + 8) P^2 + 3 B P] + K bytes

(``_Responses.working_bytes`` and ``K``). It covers the arrays of the fits,
the nested searches (pooled and per response) and the per-response
interleaved iteration, so the default path of the mPFC models (per
response, interleaved, no finish): the start values put ``X``'s squares on
the device a row chunk at a time and sum the own blocks' weighted Gram over
row-chunk slices (both inside ``4 c r P``), and the per-response
iteration holds the ``(P, P)`` information of one chunk of responses at a
time, its small-matrix kernel run chunk by chunk. Not covered: the pooled
interleaved iteration keeps every chunk's information until its pooled step
(``8 B P^2`` more). ``n p`` the shared design;
``c n (q + 1)`` the chunk fitted (its responses and own blocks, padded and
rotated, stacked from each response's part); ``c n q`` the own blocks as
``own_block`` gives them, held while their parts are made, or the parts of a
chunk's responses that are not kept, held while the chunk is stacked
(``own_block``'s own temporaries are the caller's and are not counted);
``c n`` each of the
eight per-row arrays of a chunk (the response, its linear predictor, the
step's movement of it, the line search's trial and its accepted value, and
the kernels' temporaries); ``c r P`` each copy of a row chunk's design
(``[X | Z_b]`` for the ``c`` responses, the weighted copy of the Gram, the
design times the covariance in the REML traces, a row chunk of ``X``'s
squares for the start values); ``c m^2 P^2`` the REML derivatives' ``m``
matrices of size ``P^2`` and their products; ``8 c P^2`` the chunk's
information ``H``, ``A``, its factor, its inverse and the products of the
interleaved small-matrix kernel; ``3 B P`` each response's coefficients,
proposals and their scatter copy in the per-response interleaved iteration;
``8 c n`` more for a call with an inactive row or column (:class:`Inactive`:
each response's row weights). Not counted: ``own_block``'s own temporaries,
and what XLA's allocator holds beyond the arrays. ``K`` is the responses'
parts kept on the device beside the chunk fitted, ``8 n (q + 1)`` bytes per
response, at most ``KeptChunks.device_bytes``: by default a quarter of the
device's limit, and no more than the limit leaves beside the bracket less a
tenth of it. A call
that names no ``response_chunk`` takes the largest power of two whose bracket
is at most ``AUTO_WORKING_SHARE`` of the limit (the bracket is not the peak:
see that constant); a call whose bracket alone exceeds
nine tenths of the device's limit (a ``response_chunk`` the caller named, or
one response too many) is refused before its first allocation, naming the
largest ``response_chunk`` that fits.
The bracket is a bound: the measured peaks are in
``docs/design/regression_fitter.md``. The host holds ``Y`` as the caller
gives it, ``X`` (and, for REML, ``X`` in the penalties' eigenbasis), the
parts kept on the host (at most ``KeptChunks.host_bytes``), one chunk's
responses as given while their parts are made, and per response ``P^2`` for
``A`` and the covariance.
"""

from __future__ import annotations

import weakref
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import jax.scipy.linalg
import numpy as np

from . import newton
from .constants import (
    IDENTIFIABILITY_TOL,
    LOG_PENALTY_BOUNDS,
    MAX_STEP_LENGTH,
    NULL_SPACE_EDF_TOL,
    REML_GRID_CENTER,
    check_log_penalty,
)
from .likelihoods import Bernoulli, Likelihood, Poisson, _gram, _mirrored, _upper_pairs
from .newton import (
    NO_FINITE_MAXIMUM,
    NOT_IDENTIFIED,
    STEP_LIMIT,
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

if TYPE_CHECKING:
    from .interleaved import InterleavedControl, InterleavedSearch
    from .per_response import PerResponseFit

__all__ = [
    "Inactive",
    "KeptChunks",
    "device_limit",
    "OwnBlock",
    "PooledResponseFit",
    "ResponseFits",
    "fit_responses",
    "INITIAL_START",
    "INTERLEAVED_SEARCH",
    "NESTED_SEARCH",
    "PER_RESPONSE_CHOICE",
    "POOLED_CHOICE",
    "grid_responses",
    "select_response_penalties",
]

#: ``own_block(indices)``: the own columns of the responses ``indices``
#: (int, shape ``(k,)``), shape ``(k, n_rows, q)``, a NumPy array or a JAX
#: array (one made on the device stays there).
OwnBlock = Callable[[np.ndarray], Any]
#: ``then(chunk, fits, filled, S)`` of :meth:`_Responses.fit`.
Then = Callable[[Any, list[NewtonFit], np.ndarray, Any], list[Any]]

#: How many more rounds of ``newton.NEWTON_MAX_STEPS`` steps a screen fit
#: that stopped at the step limit is continued from where it stopped
#: (:func:`_continued`): from zero a fit travels at most ``MAX_STEP_LENGTH``
#: times the steps (1000), and the farthest real maxima seen (an mPFC cell of 5
#: spikes, 2026-12-03) needed 113 and 135 steps; 5 rounds (600 steps) leave a
#: wide margin.
SCREEN_CONTINUATION_ROUNDS = 5

#: The share of the device's memory limit the kept parts may take by default
#: (on a device that reports one; a CPU device does not).
KEEP_DEVICE_SHARE = 0.25
#: The share of the device's memory limit the working bound may take when the
#: call names no ``response_chunk``. The bound is not the peak: the device runs
#: each compiled step in one contiguous block of its temporaries, and beside
#: many kept parts a free block of that size may not exist though the bytes do.
#: Measured on an A100 of 76.6 GB (1.08 million rows, 166 responses with an
#: own block of 9 columns, 157 to 325 columns): a bound of 33.6 GB (128
#: responses at a time) ran out of memory on a 16 GB block with 32 GB in use;
#: 16.9 GB (64 at a time) peaked at 37 to 40 GB, in the same time.
AUTO_WORKING_SHARE = 0.3
#: The bytes the kept parts may take by default on a device that reports no
#: memory limit (a CPU device: its arrays are in the host's memory).
KEEP_DEVICE_BYTES_UNREPORTED = 4e9
#: The share of the device's memory limit left free beside the working peak
#: and the kept parts (the allocator's fragmentation, a caller's own
#: temporaries).
KEEP_DEVICE_MARGIN = 0.1
#: The bytes of parts kept on the host by default, beyond the device's share.
KEEP_HOST_BYTES = 16e9
#: The most rows summed at once when the caller gives no ``row_chunk``: the
#: working peak grows with ``c r P`` (the module docstring), and one chunk of
#: a million rows leaves room for a few responses only.
ROW_CHUNK = 16384


@dataclass(frozen=True)
class KeptChunks:
    """Where each response's part is kept between the fits of a call.

    A response's part (its padded counts and own block, padded and rotated,
    ``8 n_pad (q + 1)`` bytes) does not depend on the log penalties: it is
    made once and kept on the device while the kept parts fit
    ``device_bytes``, else on the host while they fit ``host_bytes`` (a next
    use uploads it), else made again (``own_block`` called again) at each
    use. A kept part gives the same numbers as one made again. A part is
    dropped when the call will not fit its response again (a response whose
    per-response search has ended).

    Attributes
    ----------
    device_bytes : float or None
        None: ``KEEP_DEVICE_SHARE`` of the device's memory limit, at most
        what the limit leaves beside the working peak (:func:`device_limit`,
        ``_Responses.working_bytes``) less ``KEEP_DEVICE_MARGIN`` of the
        limit; ``KEEP_DEVICE_BYTES_UNREPORTED`` on a device that reports no
        limit. 0 keeps nothing on the device.
    host_bytes : float
        0 keeps nothing on the host.
    """

    device_bytes: float | None = None
    host_bytes: float = KEEP_HOST_BYTES

    def resolved(self, working: float, limit: float | None) -> KeptChunks:
        """These budgets with the device's default filled in, beside a
        working peak of ``working`` bytes on a device of ``limit`` bytes
        (None: not reported)."""
        if self.device_bytes is not None:
            return self
        if not limit:
            return replace(self, device_bytes=KEEP_DEVICE_BYTES_UNREPORTED)
        room = (1.0 - KEEP_DEVICE_MARGIN) * limit - working
        return replace(
            self, device_bytes=max(0.0, min(KEEP_DEVICE_SHARE * limit, room))
        )


def device_limit() -> float | None:
    """The bytes the device's allocator may take (``memory_stats``'s
    ``bytes_limit``); None on a device that reports none (a CPU).

    This is the allocator's limit of this process, not the memory free on
    the card: on a card shared with another process (allowed with
    preallocation off), the other process's memory is not subtracted, so the
    automatic chunk and the kept parts' budget can exceed what is free and
    the call can then run out of device memory. Name ``response_chunk`` and
    ``KeptChunks.device_bytes`` on a shared card.
    """
    stats = jax.devices()[0].memory_stats() or {}
    limit = stats.get("bytes_limit")
    return float(limit) if limit else None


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
    inactive : np.ndarray of bool, shape (B, P)
        Each response's inactive columns (:class:`Inactive`): NaN in its
        coefficients, ``A`` and covariance.
    """

    fits: tuple[NewtonFit, ...]
    covariance: np.ndarray
    edf: np.ndarray
    edf_total: np.ndarray
    score: np.ndarray
    inactive: np.ndarray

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
    in_null_space : np.ndarray of bool, shape (m,)
        A block shrunk to its penalty's null space (a P-spline drawn as a
        straight line) in every response of the choice: its edf within
        ``NULL_SPACE_EDF_TOL`` of the null space's dimension
        (``reml.in_null_space``). The score is flat toward the upper bound
        there, and the search stops where the gain left is below its
        tolerance: two starts can stop at different log penalties of the
        plateau with the same fit; this flag is the same for both.
    responses : ResponseFits
        Every response's fit at ``rho``, its covariance, edf and score; the
        fits in the penalties' eigenbasis rotated back, as
        :func:`.reml.select_penalties` gives its sessions.
    in_choice : np.ndarray of int, shape (k,)
        The responses whose scores chose ``rho``.
    set_aside : np.ndarray of int, shape (B - k,)
        The responses whose screen fit at ``reference_rho`` did not converge
        (no finite maximum, or a numerical failure such as the step limit
        after :data:`SCREEN_CONTINUATION_ROUNDS` more rounds): left out of
        the choice, and fitted at ``rho`` afterward (with every column; their
        status says how that fit ended).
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
    grid_responses : np.ndarray of int, shape (g,)
        The responses whose pooled score chose the grid point the search
        started from (``grid_subset``): all of ``in_choice`` unless a subset
        was asked for; empty from a start.
    interleaved : InterleavedSearch or None
        The record of the interleaved iteration
        (``search="interleaved"``); None for the nested search.
    set_aside_reasons : tuple of str
        Why each of ``set_aside`` was set aside (in its order): its screen
        fit's status, its Newton steps and the reference log penalties.
    """

    rho: np.ndarray
    score: float
    gradient: np.ndarray
    at_boundary: np.ndarray
    held: np.ndarray
    in_null_space: np.ndarray
    responses: ResponseFits
    in_choice: np.ndarray
    set_aside: np.ndarray
    reference_rho: np.ndarray
    start_score: float
    n_grid_points: int
    grid_failures: dict[str, int]
    n_outer_steps: int
    grid_responses: np.ndarray
    interleaved: InterleavedSearch | None = None
    set_aside_reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class Inactive:
    """Rows and shared columns left out of some responses' fits.

    Response ``b``'s fit is the fit on its active rows and columns only: an
    inactive row has weight zero in every sum of its fit (its likelihood,
    information, score, REML score and derivatives); an inactive column is
    held at zero, is left out of its penalty, score, edf and covariance, and
    its coefficient, ``A`` and covariance rows and columns are NaN. The
    other responses' fits do not change. A response with no event on some
    rows of a free unpenalized column (one whose coefficient runs away) has
    the exact limit of its fit as the fit without those rows and that
    column.

    Attributes
    ----------
    row_group : np.ndarray of int, shape (n_rows,)
        Each row's group, ``0`` to ``G - 1``.
    rows : np.ndarray of bool, shape (B, G)
        True: response ``b``'s rows of group ``g`` are inactive.
    columns : np.ndarray of bool, shape (B, p)
        True: shared column ``j`` is inactive in response ``b``; a column in
        a penalty block may not be (the penalty identifies it), and the own
        block's columns are always active.
    """

    row_group: np.ndarray
    rows: np.ndarray
    columns: np.ndarray


def _checked_inactive(
    inactive: Inactive | None,
    n_responses: int,
    n_rows: int,
    p: int,
    n_columns: int,
    blocks: Sequence[PenaltyBlock],
) -> Inactive | None:
    """``inactive`` with its arrays checked; None stays None.

    Raises
    ------
    ValueError
        For arrays of the wrong shape or type, a group outside ``rows``, a
        column of a penalty block made inactive, or a response without an
        active row.
    """
    if inactive is None:
        return None
    group = np.asarray(inactive.row_group)
    rows = np.asarray(inactive.rows)
    columns = np.asarray(inactive.columns)
    if group.shape != (n_rows,) or group.dtype.kind not in "iu":
        raise ValueError(f"row_group must be integers of shape ({n_rows},)")
    if rows.dtype != bool or rows.ndim != 2 or rows.shape[0] != n_responses:
        raise ValueError(f"rows must be a boolean array of {n_responses} rows")
    if group.size and (group.min() < 0 or group.max() >= rows.shape[1]):
        raise ValueError(f"row_group must lie in 0 to {rows.shape[1] - 1}")
    if columns.dtype != bool or columns.shape != (n_responses, p):
        raise ValueError(f"columns must be a boolean array of shape {(n_responses, p)}")
    penalized = np.zeros(n_columns, dtype=bool)
    for block in blocks:
        penalized[block.columns] = True
    wrong = np.argwhere(columns & penalized[:p])
    if wrong.size:
        b, j = wrong[0]
        raise ValueError(
            f"response {b}: column {j} is in a penalty block and may not be "
            "inactive (the penalty identifies it)"
        )
    counts = np.bincount(group, minlength=rows.shape[1])
    silent = np.flatnonzero((~rows * counts[None, :]).sum(axis=1) == 0)
    if silent.size:
        raise ValueError(f"response {silent[0]}: every row is inactive")
    return Inactive(group, rows, columns)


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


def _rows_of(weight: Any, start: Any, rows: int) -> Any:
    """The row weights of a row chunk: shape ``(rows,)`` for weights shared
    by the responses, ``(c, rows)`` for each response's own."""
    return _slice(weight, start, rows, weight.ndim - 1)


def _without_inactive(D: Any, extra: Any) -> Any:
    """``D`` (shape ``(c, rows, P)``) with each response's inactive columns
    (``extra`` 1, shape ``(c, P)``) set to zero; ``D`` when ``extra`` is
    None."""
    return D if extra is None else D * (1.0 - extra)[:, None, :]


def _penalties(S: Any, extra: Any) -> tuple[Any, Any]:
    """Each response's penalty and its ``vmap`` axis: ``S`` (axis None) when
    ``extra`` is None, else ``S + diag(extra_b)``, shape ``(c, P, P)`` (axis
    0): the identity on a response's inactive columns, which holds their
    coefficients at zero (their gradient and information are zero). ``S``
    of shape ``(c, P, P)`` is each response's own penalty (axis 0)."""
    if S.ndim == 3:
        return (S if extra is None else S + jax.vmap(jnp.diag)(extra)), 0
    if extra is None:
        return S, None
    return S[None] + jax.vmap(jnp.diag)(extra), 0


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
    ``eta``, shape ``(c, n)`` (``newton._evaluate`` on ``[X | Z_b]``).
    ``weight`` has shape ``(n,)``, or ``(c, n)`` with each response's
    inactive rows at zero; the coefficients of inactive columns are zero."""
    eta = _linear_predictor(X, Z, beta)
    loglik = jax.vmap(
        lambda e, y, w: lik._jax_loglik(e, y, aux, w),
        in_axes=(0, 0, None if weight.ndim == 1 else 0),
    )(eta, Y, weight)
    penalty = jax.vmap(
        lambda b, S_b: b @ S_b @ b, in_axes=(0, 0 if S.ndim == 3 else None)
    )(beta, S)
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


def _information_and_score(lik, X, Z, Y, aux, weight, extra, eta, rows):
    """Each response's information ``D_b' W_b D_b`` (shape ``(c, P, P)``) and
    score ``D_b' (y_b - mu_b)`` (shape ``(c, P)``) at ``eta`` (shape
    ``(c, n)``), summed over row chunks: one pass over the rows. ``weight``
    and ``extra`` as in :func:`_iterate` (inactive columns zero)."""
    c, P = Y.shape[0], X.shape[1] + Z.shape[2]
    axes = (0, 0, 0, None if weight.ndim == 1 else 0)

    def sums(start):
        D = _without_inactive(_chunk_design(X, Z, start, rows), extra)
        e, y = _slice(eta, start, rows, 1), _slice(Y, start, rows, 1)
        a, w = _slice(aux, start, rows, 0), _rows_of(weight, start, rows)
        H = jax.vmap(
            lambda d, e_, y_, w_: lik._jax_information(d, e_, y_, a, w_), in_axes=axes
        )(D, e, y, w)
        g = jax.vmap(
            lambda d, e_, y_, w_: lik._jax_score(e_, y_, a, w_) @ d, in_axes=axes
        )(D, e, y, w)
        return H, g

    return _over_rows(X, rows, sums, (jnp.zeros((c, P, P)), jnp.zeros((c, P))))


@float64_kernel(static_argnames=("lik", "rows"))
def _iterate(
    lik,
    X,
    Z,
    Y,
    aux,
    weight,
    S,
    extra,
    beta,
    eta,
    F,
    cap,
    decrement_tol,
    n_halvings,
    rows,
):
    """``newton._iteration_one`` of each response of a chunk on ``[X | Z_b]``,
    the information and gradient summed over row chunks; outputs as
    ``newton._iterate`` gives them (the scalars, shape ``(c, 7)``, and ``A``,
    ``step``, ``candidate`` and ``eta`` by name). ``weight`` as in
    :func:`_evaluate`; ``extra`` (shape ``(c, P)``, or None) is 1 at each
    response's inactive columns (:func:`_penalties`)."""
    c, P = beta.shape
    shared = weight.ndim == 1
    H, score = _information_and_score(lik, X, Z, Y, aux, weight, extra, eta, rows)
    S_c, S_axis = _penalties(S, extra)

    def solve(H_b, score_b, beta_b, S_b):
        g = score_b - S_b @ beta_b
        A = H_b + S_b
        factor = jax.scipy.linalg.cho_factor(A, lower=True)
        step = jax.scipy.linalg.cho_solve(factor, g)
        return A, _factored(A, factor), step, 0.5 * (g @ step)

    A, ok, step, decrement = jax.vmap(solve, in_axes=(0, 0, 0, S_axis))(
        H, score, beta, S_c
    )
    eta_step = _linear_predictor(X, Z, step)

    def search(y, b, e, f, s, d, ok_b, decrement_b, w_b, S_b):
        scale0, try_scale, untried = _search_one(
            lik, y, aux, w_b, S_b, b, e, f, s, d, cap, n_halvings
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

    stacked, candidate, eta_new = jax.vmap(
        search, in_axes=(0, 0, 0, 0, 0, 0, 0, 0, None if shared else 0, S_axis)
    )(Y, beta, eta, F, step, eta_step, ok, decrement, weight, S_c)
    return stacked, {"A": A, "step": step, "candidate": candidate, "eta": eta_new}


@float64_kernel(static_argnames=("rows",))
def _design_check(X, Z, basis, n_real, weight, rows):
    """Per response, the Gram matrix of ``[X | Z_b] basis`` (shape
    ``(c, k, k)``), each column's largest ``|D_ij|`` over the real rows and
    whether it holds a zero there (shape ``(c, P)`` each). With each
    response's row weights (``weight`` of shape ``(c, n)``), over its rows of
    weight above zero only; otherwise ``weight`` is not read."""
    c = Z.shape[0]
    P, k = basis.shape

    def sums(start):
        D = _chunk_design(X, Z, start, rows)
        free = D @ basis
        if weight.ndim == 1:
            real = ((start + jnp.arange(rows)) < n_real)[None, :, None]
            reach = jnp.max(jnp.abs(D), axis=1)
        else:
            real = (_rows_of(weight, start, rows) > 0.0)[:, :, None]
            free = free * real
            reach = jnp.max(jnp.abs(D) * real, axis=1)
        gram = jnp.einsum("crk,crl->ckl", free, free)
        zero = jnp.any((D == 0.0) & real, axis=1)
        return gram, reach, zero

    def combine(i, total):
        gram, reach, zero = sums(i * rows)
        return total[0] + gram, jnp.maximum(total[1], reach), total[2] | zero

    init = (jnp.zeros((c, k, k)), jnp.zeros((c, P)), jnp.zeros((c, P), dtype=bool))
    return jax.lax.fori_loop(0, X.shape[0] // rows, combine, init)


@float64_kernel
def _summaries(A, S, extra, b, masks, loglik, log_pdet, n_null):
    """The score, ``A^-1``, edf per block and in all of each response of a
    chunk (``reml._laplace_summary``); ``n_null`` has shape ``(c,)`` (each
    response's ``M_p``, less its inactive columns), ``extra`` as in
    :func:`_iterate`."""
    S_c, S_axis = _penalties(S, extra)
    return jax.vmap(
        lambda A_b, b_b, l_b, n_b, S_b: _laplace_summary(
            A_b, S_b, b_b, masks, l_b, log_pdet, n_b
        )[1],
        in_axes=(0, 0, 0, 0, S_axis),
    )(A, b, loglik, n_null, S_c)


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
    extra,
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
    others are not derivatives). ``weight``, ``extra`` and ``n_null`` as in
    :func:`_iterate` and :func:`_summaries`. ``S_j`` of shape
    ``(c, m, P, P)`` and ``S`` of shape ``(c, P, P)`` are each response's
    own penalties."""
    c, P = b.shape
    m = S_j.shape[-3]
    S_c, S_axis = _penalties(S, extra)
    S_j_axis = 0 if S_j.ndim == 4 else None

    def factored_parts(A_b, b_b, l_b, n_b, S_b, S_j_own):
        factor, summary = _laplace_summary(A_b, S_b, b_b, masks, l_b, log_pdet, n_b)
        S_j_b, b_j = _coefficient_derivatives(S_j_own, b_b, factor)
        return factor[0], summary, _factored(A_b, factor), S_j_b, b_j

    L, summary, factored, S_j_b, b_j = jax.vmap(
        factored_parts, in_axes=(0, 0, 0, 0, S_axis, S_j_axis)
    )(A, b, loglik, n_null, S_c, S_j)
    covariance = summary[1]

    def made_sums(start):
        D = _without_inactive(_chunk_design(X, Z, start, rows), extra)
        a, w = _slice(aux, start, rows, 0), _rows_of(weight, start, rows)
        eta = jnp.einsum("crp,cp->cr", D, b)
        E = jnp.einsum("crp,cjp->crj", D, b_j)
        w1 = w * lik._jax_weights(eta, a)[1]

        def one_block(j):
            e_j = jax.lax.dynamic_index_in_dim(E, j, axis=2, keepdims=False)
            return jax.vmap(_gram)(D, w1 * e_j)

        return jnp.swapaxes(jax.lax.map(one_block, free), 0, 1)

    made = _over_rows(X, rows, made_sums, jnp.zeros((c, free.size, P, P)))
    j, k, diagonal = _upper_pairs(m)

    def first_part(L_b, made_b, S_j_b_b, b_j_b, b_b, cov_b, S_j):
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

    gradient, b_jk, partial = jax.vmap(
        first_part, in_axes=(0, 0, 0, 0, 0, 0, S_j_axis)
    )(L, made, S_j_b, b_j, b, covariance, S_j)

    def trace_sums(start):
        D = _without_inactive(_chunk_design(X, Z, start, rows), extra)
        a, w = _slice(aux, start, rows, 0), _rows_of(weight, start, rows)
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


def _finite_each(Z: Any) -> np.ndarray:
    """Whether each response's own block (``Z`` of shape ``(k, n, q)``) is
    finite, shape ``(k,)``: one response at a time, so that the booleans of
    the test are ``(n, q)``, not ``(k, n, q)`` (XLA does not fuse the test
    into its reduction on the CPU: measured)."""
    return np.array([bool(jnp.all(jnp.isfinite(z))) for z in Z])


@partial(jax.jit, static_argnames=("n_pad",))
def _own_one(z: Any, Q: Any, n_pad: int) -> Any:
    """One response's own block ``z`` (shape ``(n, q)``) rotated by ``Q``
    (None: not rotated), its rows padded with zeros to ``n_pad``, shape
    ``(n_pad, q)``."""
    if Q is not None:
        z = z @ Q
    return jnp.pad(z, ((0, n_pad - z.shape[0]), (0, 0)))


class _Chunk:
    """A chunk of responses on the device, ready for ``newton._fit``: it
    answers ``evaluate`` and ``iterate`` as ``newton._Problem`` does, for the
    ``size`` responses (the last ``size - k`` repeat the first, to keep one
    shape).

    Its responses ``Y`` (shape ``(size, n_pad)``) and own blocks ``Z``
    (shape ``(size, n_pad, q)``) are stacked by its owner from each
    response's, made once per call (:meth:`_Responses.chunk_of`).

    The design check of each response is not made here
    (:meth:`_Responses.check`); ``unidentified`` is empty, and ``reach`` and
    ``zero`` are placeholders: the columns running away are named afterward
    from each response's own (:meth:`_Responses.fit`).
    """

    def __init__(
        self, owner: _Responses, indices: np.ndarray, size: int, Y: Any, Z: Any
    ) -> None:
        # a weak reference: a chunk does not keep its owner's device arrays
        self.owner = weakref.proxy(owner)
        self.indices = indices
        self.size = size
        self.lik = owner.lik
        P = owner.n_columns
        self.unidentified = np.zeros((P, 0))
        self.reach = np.zeros(P)
        self.zero = np.zeros(P, dtype=bool)
        k = indices.size
        repeat = None if size == k else np.r_[np.arange(k), np.zeros(size - k, int)]
        self.weight, self.extra = owner.inactive_parts(indices, repeat)
        self.Y, self.Z = Y, Z

    @property
    def row_weight(self) -> Any:
        """Its responses' row weights: the shared ones, shape ``(n_pad,)``,
        or each response's, shape ``(c, n_pad)``, when one of them has
        inactive rows or columns."""
        return self.owner.weight if self.weight is None else self.weight

    @property
    def n_null(self) -> np.ndarray:
        """Each response's ``M_p`` less its inactive columns, shape ``(c,)``."""
        return _n_null(self.owner, self.extra, self.size)

    def evaluate(self, S_device: Any, beta: np.ndarray) -> tuple[Any, Any, Any]:
        """``F`` and ``l`` at ``beta`` (c, P), each shape ``(c,)``, and
        ``eta``, shape ``(c, n_pad)``, on the device."""
        o = self.owner
        stacked, eta = _evaluate(
            o.lik, o.X, self.Z, self.Y, o.aux_device, self.row_weight, S_device, beta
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
            self.row_weight,
            S_device,
            self.extra,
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
    offset and row weights are padded and moved to the device once; each
    response's part is made from ``Y`` and ``own_block`` once and kept
    within the budgets (:meth:`parts`), and a chunk of responses
    (:class:`_Chunk`) is stacked from its responses' parts when it is
    fitted. The fits run in the basis of ``basis`` (the blocks, or the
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
        keep: KeptChunks | None = None,
        inactive: Inactive | None = None,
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
        self.rows = row_chunk or min(
            ROW_CHUNK, bucket_size(n, ROW_BUCKET, SMALLEST_ROW_BUCKET)
        )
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
        # each block's null space's dimension, and its penalty's diagonal at
        # unit strength (the penalty itself in the eigenbasis, ``rotate``)
        self.null_dim = np.array(
            [b.columns.size - b.rank for b in self.basis], dtype=float
        )
        self.units = np.zeros((len(blocks), P))
        for j, block in enumerate(self.basis):
            self.units[j, block.columns] = np.diag(block.S)
        self.checks: dict[int, _Check] = {}
        self.responses_checked: set[int] = set()
        self.inactive = _checked_inactive(inactive, B, n, p, P, blocks)
        limit = device_limit()
        if response_chunk is None and limit is not None:
            fits = self.largest_chunk(
                limit, 1.0 - KEEP_DEVICE_MARGIN - AUTO_WORKING_SHARE
            )
            if fits < B:
                # a power of two, as the chunks of a search that ends one
                # response at a time are (``per_response._active_chunks``)
                self.chunk = max(1, 1 << (max(fits, 1).bit_length() - 1))
        working = self.working_bytes()
        if limit is not None and working > (1.0 - KEEP_DEVICE_MARGIN) * limit:
            raise ValueError(
                f"the fit of {self.chunk} responses at a time needs about "
                f"{working / 1e9:.1f} GB on the device ({n} rows, {P} columns, "
                f"row_chunk {self.rows}; the module docstring's formula), more "
                f"than {1.0 - KEEP_DEVICE_MARGIN:.0%} of its {limit / 1e9:.1f} GB: "
                f"response_chunk {self.largest_chunk(limit)} fits"
            )
        self.keep = (keep or KeptChunks()).resolved(working, limit)
        if limit is not None and working + self.keep.device_bytes > limit:
            raise ValueError(
                f"kept parts of {self.keep.device_bytes / 1e9:.1f} GB beside a "
                f"working peak of {working / 1e9:.1f} GB exceed the device's "
                f"{limit / 1e9:.1f} GB"
            )
        self.kept: dict[int, tuple[Any, Any]] = {}
        self.kept_bytes = (0, 0)
        self.row_group = None
        if self.inactive is not None:
            group = np.zeros(self.n_pad, dtype=np.int64)
            group[:n] = self.inactive.row_group
            self.row_group = jax.device_put(group)

    def working_bytes(self, chunk: int | None = None) -> float:
        """The device's peak for fits ``chunk`` responses at a time (this
        call's ``response_chunk`` when None), without the parts kept beside
        the chunk fitted (the module docstring's formula, ``K`` aside, and
        what it covers)."""
        c = self.chunk if chunk is None else chunk
        n, n_pad, p, q, P = self.n_rows, self.n_pad, self.p, self.q, self.n_columns
        m, r, B = len(self.blocks), self.rows, self.n_responses
        per_row = q + 9 + (self.inactive is not None)
        return 8.0 * (
            n_pad * p
            + c * n_pad * per_row
            + c * n * q
            + 4 * c * r * P
            + c * (m * m + 8) * P * P
            + 3 * B * P
        )

    def largest_chunk(self, limit: float, kept_share: float = 0.0) -> int:
        """The most responses at a time whose working peak fits
        ``1 - KEEP_DEVICE_MARGIN - kept_share`` of ``limit`` bytes (0 if none
        does)."""
        room = (1.0 - KEEP_DEVICE_MARGIN - kept_share) * limit
        per_response = self.working_bytes(1) - self.working_bytes(0)
        return max(0, int((room - self.working_bytes(0)) // per_response))

    def inactive_columns(self, indices: Sequence[int]) -> np.ndarray:
        """The inactive columns of the responses ``indices``, shape
        ``(k, P)`` (all False without an ``inactive``)."""
        indices = np.asarray(indices, dtype=int)
        out = np.zeros((indices.size, self.n_columns), dtype=bool)
        if self.inactive is not None:
            out[:, : self.p] = self.inactive.columns[indices]
        return out

    def inactive_parts(
        self, indices: np.ndarray, repeat: np.ndarray | None
    ) -> tuple[Any, np.ndarray | None]:
        """For a chunk of the responses ``indices`` (repeated to ``repeat``):
        each response's row weights on the device, shape ``(c, n_pad)``
        (0 on a padded or inactive row), and 1 at its inactive columns,
        shape ``(c, P)``; (None, None) when none of them has an inactive row
        or column."""
        if self.inactive is None:
            return None, None
        rows = self.inactive.rows[indices]
        columns = self.inactive_columns(indices)
        if not (rows.any() or columns.any()):
            return None, None
        if repeat is not None:
            rows, columns = rows[repeat], columns[repeat]
        active = jax.device_put((~rows).astype(float))
        weight = self.weight[None, :] * jnp.take(active, self.row_group, axis=1)
        return weight, columns.astype(float)

    def check_responses(self, indices: np.ndarray, Y: np.ndarray) -> None:
        """Each response of ``indices`` not checked yet (``Y`` theirs, shape
        ``(k, n_rows)``): finite and taken by the family."""
        for i, b in enumerate(indices.tolist()):
            if b in self.responses_checked:
                continue
            y = np.asarray(Y[i], dtype=float)
            if not np.all(np.isfinite(y)):
                raise ValueError(
                    f"response {b}: not finite on {np.sum(~np.isfinite(y))} rows"
                )
            try:
                self.lik.check(y, self.aux)
            except ValueError as error:
                raise ValueError(f"response {b}: {error}") from error
            self.responses_checked.add(b)

    def own(self, indices: np.ndarray) -> Any:
        """The own blocks of ``indices``, checked, on the device, shape
        ``(k, n_rows, q)``. ``own_block`` may give a NumPy array or a JAX
        array (one on the device is not brought to the host)."""
        k, n, q = indices.size, self.n_rows, self.q
        if self.own_block is None:
            return jnp.zeros((k, n, 0))
        Z = self.own_block(indices.copy())
        if not isinstance(Z, jax.Array):
            Z = np.asarray(Z, dtype=float)
        if Z.shape != (k, n, q):
            raise ValueError(
                f"own block of shape {Z.shape} for responses {indices.tolist()}; "
                f"expected {(k, n, q)}"
            )
        Z = jnp.asarray(Z, dtype=jnp.float64)
        finite = np.asarray(_finite_each(Z))
        if not finite.all():
            raise ValueError(
                f"own block not finite for responses {indices[~finite].tolist()}"
            )
        return Z

    def parts(self, indices: np.ndarray) -> dict[int, tuple[Any, Any]]:
        """Each response's padded response (shape ``(n_pad,)``) and its own
        block, rotated and padded (shape ``(n_pad, q)``), on the device: the
        ones kept, the others made by one call of ``own_block`` and kept on
        the device while the kept parts fit ``keep.device_bytes``, else on
        the host while they fit ``keep.host_bytes``, else made again at their
        next use."""
        out: dict[int, tuple[Any, Any]] = {}
        missing = []
        for b in indices.tolist():
            kept = self.kept.get(b)
            if kept is None:
                missing.append(b)
            else:
                out[b] = jax.device_put(kept)
        if not missing:
            return out
        missing = np.array(missing, dtype=int)
        k, n = missing.size, self.n_rows
        Y = np.asarray(self.Y[missing])
        if Y.shape != (k, n):
            raise ValueError(
                f"responses of shape {Y.shape} for {k} responses of {n} rows"
            )
        self.check_responses(missing, Y)
        Z = self.own(missing)
        Q = None if self.Q_own is None else jnp.asarray(self.Q_own)
        for i, b in enumerate(missing.tolist()):
            y = np.zeros(self.n_pad)
            y[:n] = Y[i]
            part = (jax.device_put(y), _own_one(Z[i], Q, n_pad=self.n_pad))
            out[b] = part
            size = int(part[0].nbytes + part[1].nbytes)
            device, host = self.kept_bytes
            if device + size <= self.keep.device_bytes:
                self.kept[b] = part
                self.kept_bytes = (device + size, host)
            elif host + size <= self.keep.host_bytes:
                self.kept[b] = jax.device_get(part)
                self.kept_bytes = (device, host + size)
        return out

    def chunk_of(self, indices: np.ndarray, size: int) -> _Chunk:
        """The chunk of the responses ``indices``, filled to ``size`` with
        copies of the first: each response's part (:meth:`parts`) stacked."""
        parts = self.parts(indices)
        order = indices.tolist() + [int(indices[0])] * (size - indices.size)
        Y = jnp.stack([parts[b][0] for b in order])
        Z = jnp.stack([parts[b][1] for b in order])
        return _Chunk(self, indices, size, Y, Z)

    def drop(self, indices: Any) -> None:
        """Drop the kept parts of the responses ``indices`` (responses the
        call will not fit again)."""
        for b in np.asarray(indices, dtype=int).tolist():
            kept = self.kept.pop(b, None)
            if kept is None:
                continue
            size = sum(int(a.nbytes) for a in kept)
            device, host = self.kept_bytes
            if isinstance(kept[0], jax.Array):
                self.kept_bytes = (device - size, host)
            else:
                self.kept_bytes = (device, host - size)

    def design_reach(self, b: int) -> tuple[np.ndarray, np.ndarray]:
        """Each column's largest ``|D_ij|`` of response ``b``'s design as given
        (not rotated), and whether it holds a zero, shape ``(P,)`` each
        (``newton._reach``)."""
        reach, zero = newton._reach(self.X_given)
        if self.q:
            Z = np.asarray(self.own_block(np.array([b])))[0]
            own_reach, own_zero = newton._reach(np.asarray(Z, dtype=float))
            reach, zero = np.r_[reach, own_reach], np.r_[zero, own_zero]
        return reach, zero

    def chunks(self, indices: Sequence[int]) -> tuple[list[np.ndarray], int]:
        """``indices`` cut into chunks of at most ``size`` responses, and
        ``size``: ``chunk``, or fewer when ``indices`` are fewer."""
        indices = np.asarray(indices, dtype=int)
        size = max(1, min(self.chunk, indices.size))
        return [indices[i : i + size] for i in range(0, indices.size, size)], size

    def check(self, chunk: _Chunk) -> None:
        """The design check of each response of ``chunk`` not yet checked
        (``newton._unidentified`` on its Gram matrix, and its reach)."""
        basis = self.free_basis
        gram, reach, zero = jax.device_get(
            _design_check(
                self.X,
                chunk.Z,
                basis,
                np.int64(self.n_rows),
                chunk.row_weight,
                rows=self.rows,
            )
        )
        inactive = self.inactive_columns(chunk.indices)
        for i, b in enumerate(chunk.indices.tolist()):
            # an inactive column is unpenalized: its free direction is its own
            free = ~np.any(basis[inactive[i]] != 0.0, axis=0)
            unidentified = _unidentified(gram[i][np.ix_(free, free)], basis[:, free])
            self.checks[b] = _Check(unidentified, reach[i], zero[i])

    def fit(
        self,
        indices: Sequence[int],
        penalty: np.ndarray | Callable[[np.ndarray], Any],
        starts: np.ndarray | None,
        then: Then,
        chunks: tuple[list[np.ndarray], int] | None = None,
    ) -> list[Any]:
        """Fit the responses ``indices`` from ``starts`` (shape
        ``(len(indices), P)``; zeros when None), a chunk at a time (``chunks``,
        or :meth:`chunks` when None), by ``newton._fit``, and call ``then``
        on each chunk while it is on the device. ``penalty`` is the summed
        penalty shared by every response, shape ``(P, P)``, or
        ``penalty(filled)``, each response's of a chunk, shape
        ``(size, P, P)``. ``filled`` (int, shape ``(size,)``) is the
        positions in ``indices`` of the chunk's responses, filled to its size
        with copies of the first; ``then(chunk, fits, filled, S)`` receives
        the chunk's fits and penalty. Returns the concatenation of what
        ``then`` returns."""
        out: list[Any] = []
        shared = None if callable(penalty) else jax.device_put(penalty)
        position = 0
        groups, size = self.chunks(indices) if chunks is None else chunks
        for group in groups:
            chunk = self.chunk_of(group, size)
            if any(b not in self.checks for b in group.tolist()):
                self.check(chunk)
            k = group.size
            filled = position + np.r_[np.arange(k), np.zeros(size - k, dtype=int)]
            beta0 = np.zeros((size, self.n_columns))
            if starts is not None:
                beta0[:k] = np.where(
                    self.inactive_columns(group), 0.0, starts[position : position + k]
                )
                beta0[k:] = beta0[0]
            S = penalty if shared is not None else penalty(filled)
            fits = newton._fit(
                chunk, S, beta0, newton.NEWTON_MAX_STEPS, MAX_STEP_LENGTH
            )[:k]
            S_device = shared if shared is not None else jax.device_put(S)
            fits = self._named(chunk, S_device, beta0, fits)
            out.extend(then(chunk, fits, filled, S))
            position += k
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


def _n_null(o: _Responses, extra: np.ndarray | None, size: int) -> np.ndarray:
    """Each response's ``M_p`` less its inactive columns (``extra`` 1, shape
    ``(size, P)``, or None), shape ``(size,)``."""
    n_null = np.full(size, float(o.n_null))
    return n_null if extra is None else n_null - extra.sum(axis=1)


def _converged_parts(
    fits: Sequence[NewtonFit], size: int, P: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``A`` (shape ``(size, P, P)``), coefficients (``(size, P)``) and
    log-likelihood (``(size,)``) of each converged fit; the identity and
    zeros for a fit that did not converge and for the places past ``fits``."""
    A = np.tile(np.eye(P), (size, 1, 1))
    b = np.zeros((size, P))
    loglik = np.zeros(size)
    for i, fit in enumerate(fits):
        if fit.converged:
            A[i], b[i], loglik[i] = fit.A, fit.beta, fit.loglik
    return A, b, loglik


def _summarized(
    o: _Responses,
    fits: Sequence[NewtonFit],
    S: Any,
    extra: np.ndarray | None,
    size: int,
    log_pdet: Any,
) -> list[RemlScore]:
    """Each fit's Laplace score, covariance and edf from its ``A`` (no pass
    over the rows; :func:`_summaries`), as :class:`.reml.RemlScore` without
    gradient and Hessian; a fit that did not converge has score inf.

    ``S`` is the summed penalty, shared (shape ``(P, P)``) or each response's
    (shape ``(size, P, P)``); ``extra`` each response's inactive columns, as
    in :func:`_iterate`; ``log_pdet`` the penalty's ``log|S|_+``, a float, or
    one per response (shape ``(size,)``) subtracted from the kernel's
    scores."""
    A, b, loglik = _converged_parts(fits, size, o.n_columns)
    each = np.ndim(log_pdet) == 1
    outputs = jax.device_get(
        _summaries(
            A,
            S,
            extra,
            b,
            o.masks,
            loglik,
            np.float64(0.0) if each else log_pdet,
            _n_null(o, extra, size),
        )
    )
    score = np.asarray(outputs[0])
    if each:
        score = score - 0.5 * np.asarray(log_pdet)
    out = []
    for i, fit in enumerate(fits):
        if not fit.converged:
            out.append(_no_fit(fit))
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


def _scored(
    responses: _Responses,
    log_pdet: Any,
    S_j: np.ndarray | None = None,
    free: np.ndarray | None = None,
) -> Then:
    """``then`` of :meth:`_Responses.fit`: the REML score of each fit of a
    chunk, in the fits' basis, with its gradient and Hessian over the blocks
    ``free`` when the penalty stack ``S_j`` (shape ``(m, P, P)``) is given.
    ``log_pdet`` is ``log|S|_+``: a float, or one per response of the fit
    (shape ``(len(indices),)``, read at ``filled``)."""
    o = responses

    def then(
        chunk: _Chunk, fits: list[NewtonFit], filled: np.ndarray, S: Any
    ) -> list[RemlScore]:
        lp = log_pdet if np.ndim(log_pdet) == 0 else np.asarray(log_pdet)[filled]
        if S_j is None:
            return _summarized(o, fits, S, chunk.extra, chunk.size, lp)
        A, b, loglik = _converged_parts(fits, chunk.size, o.n_columns)
        outputs = jax.device_get(
            _derivatives(
                o.lik,
                o.X,
                chunk.Z,
                chunk.Y,
                o.aux_device,
                chunk.row_weight,
                S_j,
                A,
                S,
                chunk.extra,
                b,
                o.masks,
                loglik,
                lp,
                chunk.n_null,
                o.ranks,
                free,
                rows=o.rows,
            )
        )
        scores = []
        for i, fit in enumerate(fits):
            if not fit.converged:
                scores.append(_no_fit(fit))
                continue
            if not bool(outputs[6][i]):
                raise np.linalg.LinAlgError(
                    f"response {chunk.indices[i]}: A = H + S is not positive "
                    "definite at the converged fit"
                )
            scores.append(
                RemlScore(
                    float(outputs[0][i]),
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

    return then


def _response_fits(
    responses: _Responses, scores: Sequence[RemlScore], rotate_back: bool
) -> ResponseFits:
    """The :class:`ResponseFits` of each response's score, in response order,
    rotated back to the design's columns when ``rotate_back``."""
    o = responses
    P, m = o.n_columns, len(o.blocks)
    inactive = o.inactive_columns(np.arange(len(scores)))
    fits, covariance = [], np.full((len(scores), P, P), np.nan)
    edf, edf_total = np.full((len(scores), m), np.nan), np.full(len(scores), np.nan)
    score = np.full(len(scores), np.nan)
    for i, session in enumerate(scores):
        fit = session.fit
        if rotate_back:
            fit = _rotated_back(o, i, fit)
        out = inactive[i]
        if out.any():
            # an inactive column has no coefficient (held at zero in the fit)
            A = fit.A.copy()
            A[out], A[:, out] = np.nan, np.nan
            fit = replace(fit, beta=np.where(out, np.nan, fit.beta), A=A)
        fits.append(fit)
        if fit.converged:
            cov = session.covariance
            covariance[i] = _rotate_both(o.blocks, cov) if rotate_back else cov
            covariance[i][out], covariance[i][:, out] = np.nan, np.nan
            edf[i], edf_total[i], score[i] = (
                session.edf,
                session.edf_total,
                session.score,
            )
    return ResponseFits(tuple(fits), covariance, edf, edf_total, score, inactive)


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
    keep: KeptChunks | None = None,
    inactive: Inactive | None = None,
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
        for at most one chunk of responses at a time, once per response
        while the kept parts fit ``keep`` (and again for a response's fit
        without a finite maximum, to name its columns running away on its
        own block as given). None: no own block.
    n_own : int
        ``q``, the own block's columns; 0 without one.
    beta0 : np.ndarray or None, shape (B, P)
        Starts; zeros when None.
    response_chunk : int or None
        Responses fitted as one batch. When None: every response on a device
        that reports no memory limit (a CPU); else the largest power of two
        whose working bound is at most ``AUTO_WORKING_SHARE`` of the limit,
        or every response when all fit within it. The last chunk is filled to this size with copies of its first
        response.
    row_chunk : int or None
        Rows summed at once; when None, the row bucket of the rows
        (``padding.bucket_size``), at most :data:`ROW_CHUNK`. The rows are
        padded to a multiple of it. The memory on the device is in the
        module docstring.
    keep : KeptChunks or None
        Where each response's part is kept between fits (the defaults when
        None).
    inactive : Inactive or None
        Rows and shared columns left out of some responses' fits; None:
        every row and column of every response.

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
        lik,
        X,
        Y,
        aux,
        blocks,
        own_block,
        n_own,
        response_chunk,
        row_chunk,
        False,
        keep,
        inactive,
    )
    m, P, B = len(blocks), responses.n_columns, responses.n_responses
    rho = _check_rho(rho, m, "log penalties")
    if beta0 is not None:
        beta0 = np.asarray(beta0, dtype=float)
        if beta0.shape != (B, P) or not np.all(np.isfinite(beta0)):
            raise ValueError(
                f"starts of shape {beta0.shape}, or not finite, for {(B, P)}"
            )
    S = _summed(_penalty_stack(blocks, rho, P))
    then = _scored(responses, np.float64(_log_pdet(blocks, rho)))
    scores = responses.fit(np.arange(B), S, beta0, then)
    return _response_fits(responses, scores, rotate_back=False)


class _ResponseEvaluator:
    """Pooled scores over the responses ``indices`` (``reml._Evaluator`` for
    responses): each warm-started from its fit at the last finite pooled
    score, the derivatives in the log penalties of the blocks ``free``."""

    def __init__(self, responses: _Responses, indices: np.ndarray, free: np.ndarray):
        self.responses, self.indices, self.free = responses, indices, free
        self.starts: np.ndarray | None = None
        self.n_calls = 0

    def __call__(self, rho: np.ndarray, derivatives: bool) -> PooledScore:
        self.n_calls += 1
        o = self.responses
        S_j = _penalty_stack(o.basis, rho, o.n_columns)
        log_pdet = np.float64(_log_pdet(o.basis, rho))
        if derivatives:
            then = _scored(o, log_pdet, S_j, self.free)
        else:
            then = _scored(o, log_pdet)
        scores = o.fit(self.indices, _summed(S_j), self.starts, then)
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


#: ``select_response_penalties(start=INITIAL_START)``: start the search at
#: :func:`_initial_penalties`, without a grid.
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


def _weighted_diagonals(o: _Responses) -> np.ndarray:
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

    These are not mgcv's weights (:func:`_initial_penalties` says how they
    differ)."""
    W = jnp.broadcast_to(weight, Y.shape)
    if isinstance(lik, Poisson):
        exposure = W * jnp.exp(aux)[None, :]
        rate = jnp.sum(W * Y, axis=1) / jnp.sum(exposure, axis=1)
        return rate[:, None] * exposure
    p = jnp.sum(W * Y, axis=1) / jnp.sum(W, axis=1)
    return (p * (1.0 - p))[:, None] * W


def _initial_penalties(o: _Responses, held: dict[int, float]) -> np.ndarray:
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
    return _initial_from_diagonal(o, _weighted_diagonals(o).mean(axis=0), held)


def _initial_from_diagonal(
    o: _Responses, xx: np.ndarray, held: dict[int, float]
) -> np.ndarray:
    """:func:`_initial_penalties` from ``xx``, shape ``(P,)``, the diagonal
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


def _in_null_space(o: _Responses, edf: np.ndarray) -> np.ndarray:
    """Per block, True when every row of ``edf`` (shape ``(k, m)``) is within
    ``NULL_SPACE_EDF_TOL`` of the block's null-space dimension."""
    return np.all(edf - o.null_dim <= NULL_SPACE_EDF_TOL, axis=0)


def _screen(
    responses: _Responses, reference: np.ndarray
) -> tuple[np.ndarray, np.ndarray, list[NewtonFit]]:
    """Fit every response at ``reference`` from zero, a fit at the step limit
    continued (:func:`_continued`): the responses whose fit converged, those
    set aside and why (:func:`_sorted_by_fit`); and every response's fit
    there (in the fits' basis).

    Raises
    ------
    ValueError
        If a response's design is not identified (naming it and the columns
        that take part), or no response converges.
    """
    o = responses
    S = _summed(_penalty_stack(o.basis, reference, o.n_columns))

    def fit(indices, starts):
        return o.fit(indices, S, starts, lambda chunk, fits, *_: fits)

    fits = _continued(fit(np.arange(o.n_responses), None), fit)
    kept, set_aside, reasons = _sorted_by_fit(o, fits, reference)
    return kept, set_aside, reasons, fits


def _continued(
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


def _sorted_by_fit(
    o: _Responses, fits: Sequence[NewtonFit], reference: np.ndarray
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
            columns = _named_coordinates(_rotate(o.blocks, fit.unidentified))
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
    start: Sequence[float] | str | None = None,
    response_chunk: int | None = None,
    row_chunk: int | None = None,
    keep: KeptChunks | None = None,
    grid_subset: int | None = None,
    inactive: Inactive | None = None,
    search: str = NESTED_SEARCH,
    finish: bool = True,
    control: InterleavedControl | None = None,
    choice: str = POOLED_CHOICE,
) -> PooledResponseFit | PerResponseFit:
    """One log penalty per block, shared by the responses, by REML pooled over
    them; each response keeps its own coefficients.

    The pooled score is the sum of the responses' Laplace REML scores, each at
    its own fit on ``[X | Z_b]`` in the penalties' eigenbasis. The choice is
    :func:`.reml.select_penalties` (``start`` None) or
    :func:`.reml.refine_penalties` (from ``start``) with each response as a
    session of design ``[X | Z_b]``, by the same search functions: every
    response is fitted at the reference point (every log penalty at
    ``REML_GRID_CENTER``, or ``start``; a held one at its value). A response
    whose fit there has no finite maximum (a response without events: its
    intercept runs away) is set aside: it does not enter the pooled score at
    any point of the search, and it is fitted at the chosen log penalties
    afterward, with every column, its status recorded. Unlike
    ``select_penalties``, no column is left out of a set-aside response
    (``reml.refit_session``), and no share of responses without a fit is an
    error: the caller reads the statuses.

    Parameters
    ----------
    lik, X, Y, aux, blocks, own_block, n_own, response_chunk, row_chunk, keep, inactive
        As :func:`fit_responses`; at least one block. A response with
        inactive rows or columns enters the screen and the pooled score with
        its reduced data.
        Each response's part is made once for the screen, the grid and the
        search (``keep``).
    held : mapping of int to float, optional
        Block index -> its fixed log penalty; at least one block stays free.
    start : sequence of float, length m, or ``"initial"``, optional
        Where the screen and Newton start, without the grid;
        ``"initial"`` (:data:`INITIAL_START`): at
        :func:`_initial_penalties`, mgcv's starting values pooled over the
        responses.
    grid_subset : int, optional
        Without a start, evaluate the grid on at most this many of the
        responses in the choice (:func:`grid_responses`: spread over their
        totals), then run the Newton search over every response in the
        choice from the grid's best point; the log penalties found are the
        pooled optimum over all of them (Newton's stopping rule), reached
        from another start. None: the grid over every response.
    search : {"nested", "interleaved"}
        ``"nested"`` (:data:`NESTED_SEARCH`): every evaluation of the search
        fits every response to convergence. ``"interleaved"``
        (:data:`INTERLEAVED_SEARCH`): first the interleaved iteration of
        mgcv's ``bam`` pooled over the responses
        (:func:`.interleaved.interleaved_search`; one pass over the rows per
        iteration), then, with ``finish``, the nested search from its log
        penalties and coefficients, to the same optimum. Without a start it
        starts at ``"initial"`` (as ``bam``), and ``grid_subset`` is not
        read. If the iteration stops without converging, the nested search
        starts at the reference log penalties, as without it, and
        ``interleaved.fallback`` says why.
    finish : bool
        With ``search="interleaved"``: False returns the interleaved answer
        alone (its log penalties, each response's coefficients, ``A`` at
        them, the covariance, edf and Laplace score there; ``gradient`` is
        the working model's pooled REML gradient, not the Laplace score's,
        and NaN under ``choice="per_response"``),
        and raises ``reml.PenaltySearchNotConverged`` when the iteration
        does not converge. Not read by the nested search.
    control : InterleavedControl, optional
        The interleaved iteration's settings (the defaults when None).
    choice : {"pooled", "per_response"}
        ``"pooled"`` (:data:`POOLED_CHOICE`): one log penalty per block for
        all the responses, by their summed REML score. ``"per_response"``
        (:data:`PER_RESPONSE_CHOICE`): each response its own log penalties,
        by its own REML score (:mod:`.per_response`), with the same searches;
        ``start`` may then also be one vector per response (shape
        ``(B, m)``), a NaN entry standing for that response's mgcv starting
        value of the block, and without a start (or ``"initial"``) mgcv's
        starting values are computed for each response alone; ``grid_subset``
        is not read. A response without a finite maximum at its start is set aside
        and fitted there; it affects no other response.

    Returns
    -------
    PooledResponseFit or PerResponseFit
        The second for ``choice="per_response"``.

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
    m = len(blocks)
    free = _held_blocks(held, m)
    initial = isinstance(start, str)
    if initial and start != INITIAL_START:
        raise ValueError(f"start must be log penalties or {INITIAL_START!r}")
    if search not in (NESTED_SEARCH, INTERLEAVED_SEARCH):
        raise ValueError(
            f"search must be {NESTED_SEARCH!r} or {INTERLEAVED_SEARCH!r}, not {search!r}"
        )
    if search == INTERLEAVED_SEARCH and start is None:
        start, initial = INITIAL_START, True
    if choice not in (POOLED_CHOICE, PER_RESPONSE_CHOICE):
        raise ValueError(
            f"choice must be {POOLED_CHOICE!r} or {PER_RESPONSE_CHOICE!r}, not {choice!r}"
        )
    if choice == PER_RESPONSE_CHOICE:
        from .per_response import select_per_response

        if start is None or initial:
            per_start: np.ndarray | str = INITIAL_START
        else:
            per_start = np.asarray(start, dtype=float)
            B = responses.n_responses
            if per_start.shape not in ((m,), (B, m)):
                raise ValueError(
                    f"start of shape {per_start.shape}: one vector of {m} log "
                    f"penalties, or one per response, shape {(B, m)}"
                )
            for value in per_start[~np.isnan(per_start)]:
                check_log_penalty(float(value), "start log penalties")
        return select_per_response(
            responses, free, held or {}, per_start, search, finish, control
        )
    if start is None:
        reference = np.full(m, REML_GRID_CENTER)
    elif initial:
        reference = _initial_penalties(responses, held or {})
    else:
        reference = _check_rho(start, m, "start log penalties")
    for j, value in (held or {}).items():
        reference[j] = value
    kept, set_aside, reasons, screen_fits = _screen(responses, reference)
    inner = _ResponseEvaluator(responses, kept, free)
    evaluate = _HeldEvaluator(inner, reference, free)
    on_grid = np.zeros(0, dtype=int)
    record = None
    if search == INTERLEAVED_SEARCH:
        from .interleaved import interleaved_search

        record, state = interleaved_search(
            responses, kept, reference, free, screen_fits, control
        )
        if not finish:
            return replace(state.result(set_aside), set_aside_reasons=reasons)
        if record.converged:
            rho0 = record.rho[free]
            inner.starts = state.starts
        else:
            rho0 = reference[free]
            record = replace(
                record,
                fallback=(
                    f"the interleaved iteration stopped ({record.stop}: "
                    f"{record.reason}); the exact search started at the reference "
                    "log penalties"
                ),
            )
        n_points, failures = 0, Counter()
    elif start is None:
        on_grid = kept
        if grid_subset is not None and grid_subset < kept.size:
            on_grid = kept[grid_responses(Y, kept, grid_subset)]
        grid = evaluate
        if on_grid.size < kept.size:
            grid = _HeldEvaluator(
                _ResponseEvaluator(responses, on_grid, free), reference, free
            )
        rho0, n_points, failures = _grid_start(grid, free.size)
    else:
        rho0, n_points, failures = reference[free], 0, Counter()
    rho, pooled, start_score, n_steps = _search(evaluate, rho0)
    if record is not None:
        record = replace(
            record, finished=record.converged, n_exact_evaluations=inner.n_calls
        )
    rho = evaluate.expand(rho)
    gradient = np.full(m, np.nan)
    gradient[free] = pooled.gradient
    result = _pooled_result(
        responses,
        free,
        kept,
        set_aside,
        reference,
        rho,
        pooled.sessions,
        pooled.score,
        gradient,
        start_score,
        n_steps,
        n_points,
        failures,
        on_grid,
        record,
    )
    return replace(result, set_aside_reasons=reasons)


def _pooled_result(
    responses: _Responses,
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
        S = _summed(_penalty_stack(responses.basis, rho, responses.n_columns))
        then = _scored(responses, np.float64(_log_pdet(responses.basis, rho)))
        scores = responses.fit(set_aside, S, None, then)
        by_response.update(zip(set_aside.tolist(), scores, strict=True))
    ordered = [by_response[b] for b in range(responses.n_responses)]
    final = _response_fits(responses, ordered, rotate_back=True)
    m = len(responses.blocks)
    held_mask = np.ones(m, dtype=bool)
    held_mask[free] = False
    return PooledResponseFit(
        rho=rho,
        score=score,
        gradient=gradient,
        at_boundary=_at_boundary(rho),
        held=held_mask,
        in_null_space=_in_null_space(responses, final.edf[kept]),
        responses=final,
        in_choice=kept,
        set_aside=set_aside,
        reference_rho=reference,
        start_score=start_score,
        n_grid_points=n_points,
        grid_failures=_by_status(failures),
        n_outer_steps=n_steps,
        grid_responses=on_grid,
        interleaved=record,
    )
