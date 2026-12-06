"""The entry of the many-responses fitter: one log penalty per block, by REML
pooled over the responses, or each response its own, by the nested or the
interleaved search.

:func:`select_response_penalties` checks its arguments, builds the responses
(:class:`.responses.Responses`) and hands them to the search it names: the
pooled nested search on the functions of :mod:`.reml`, the pooled interleaved
iteration (:func:`.interleaved.interleaved_search`) or the per-response choice
(:func:`.per_response.select_per_response`). It sits above the three modules
it dispatches to, so none of them imports it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from .constants import REML_GRID_CENTER, check_log_penalty
from .interleaved import InterleavedControl, interleaved_search
from .likelihoods import Likelihood
from .penalty_search import (
    HeldEvaluator,
    grid_start,
    held_blocks,
    search_log_penalties,
)
from .per_response import PerResponseFit, select_per_response
from .reml import (
    PenaltyBlock,
)
from .response_start import (
    INITIAL_START,
    INTERLEAVED_SEARCH,
    NESTED_SEARCH,
    PER_RESPONSE_CHOICE,
    POOLED_CHOICE,
    grid_responses,
    initial_penalties,
    pooled_result,
    screen,
)
from .responses import (
    Inactive,
    KeptChunks,
    OwnBlock,
    PooledResponseFit,
    ResponseEvaluator,
    Responses,
    check_rho,
)
from .runtime import in_float64

__all__ = ["select_response_penalties"]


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
    :func:`.penalty_search.select_penalties` (``start`` None) or
    :func:`.penalty_search.refine_penalties` (from ``start``) with each response as a
    session of design ``[X | Z_b]``, by the same search functions: every
    response is fitted at the reference point (every log penalty at
    ``REML_GRID_CENTER``, or ``start``; a held one at its value). A response
    whose fit there has no finite maximum (a response without events: its
    intercept runs away) is set aside: it does not enter the pooled score at
    any point of the search, and it is fitted at the chosen log penalties
    afterward, with every column, its status recorded. Unlike
    ``select_penalties``, no column is left out of a set-aside response
    (``penalty_search.refit_session``), and no share of responses without a fit is an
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
        :func:`initial_penalties`, mgcv's starting values pooled over the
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
        and raises ``penalty_search.PenaltySearchNotConverged`` when the iteration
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
        (``penalty_search.PenaltySearchNotConverged``).
    """
    if not blocks:
        raise ValueError("no penalty to select; use fit_responses")
    responses = Responses(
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
    free = held_blocks(held, m)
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
        reference = initial_penalties(responses, held or {})
    else:
        reference = check_rho(start, m, "start log penalties")
    for j, value in (held or {}).items():
        reference[j] = value
    kept, set_aside, reasons, screen_fits = screen(responses, reference)
    inner = ResponseEvaluator(responses, kept, free)
    evaluate = HeldEvaluator(inner, reference, free)
    on_grid = np.zeros(0, dtype=int)
    record = None
    if search == INTERLEAVED_SEARCH:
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
            grid = HeldEvaluator(
                ResponseEvaluator(responses, on_grid, free), reference, free
            )
        rho0, n_points, failures = grid_start(grid, free.size)
    else:
        rho0, n_points, failures = reference[free], 0, Counter()
    rho, pooled, start_score, n_steps = search_log_penalties(evaluate, rho0)
    if record is not None:
        record = replace(
            record, finished=record.converged, n_exact_evaluations=inner.n_calls
        )
    rho = evaluate.expand(rho)
    gradient = np.full(m, np.nan)
    gradient[free] = pooled.gradient
    result = pooled_result(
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
