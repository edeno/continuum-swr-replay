"""Many responses on one shared design: the fit at fixed penalties against one
Newton fit per response, chunking, and pooled REML over the responses against
``penalty_search.select_penalties`` with each response as its own session."""

from __future__ import annotations

import time

import jax
import numpy as np
import pytest

from continuum_swr_replay.analysis.regression import (
    newton,
    reml,
    response_start,
    responses,
)
from continuum_swr_replay.analysis.regression.constants import (
    LOG_PENALTY_BOUNDS,
    NULL_SPACE_EDF_TOL,
)
from continuum_swr_replay.analysis.regression.likelihoods import (
    Bernoulli,
    Gaussian,
    GroupedSoftmax,
    Poisson,
)
from continuum_swr_replay.analysis.regression.newton import (
    CONVERGED,
    NO_FINITE_MAXIMUM,
    NOT_IDENTIFIED,
    penalized_newton,
)
from continuum_swr_replay.analysis.regression.penalty_search import (
    refine_penalties,
    select_penalties,
)
from continuum_swr_replay.analysis.regression.pspline import (
    PSplineBasis,
    difference_penalty,
)
from continuum_swr_replay.analysis.regression.reml import (
    PenaltyBlock,
    SessionData,
    assemble_penalty,
    free_basis,
)
from continuum_swr_replay.analysis.regression.response_search import (
    select_response_penalties,
)
from continuum_swr_replay.analysis.regression.responses import (
    fit_responses,
)
from continuum_swr_replay.analysis.regression.runtime import in_float64

N_OWN = 4


def _f(x: np.ndarray) -> np.ndarray:
    """The planted curve over ``x`` in [0, 1], centered on a uniform ``x``."""
    return 0.8 * np.sin(2.0 * np.pi * x)


def _day(seed: int, n_rows: int = 1200, n_responses: int = 5, own: bool = True):
    """A recording day: a shared design (an intercept, a smooth of ``x`` and a
    smooth of ``t``), Poisson counts of ``n_responses`` cells with the planted
    curve ``_f(x)`` and their own columns (four random covariates, a
    first-order difference penalty: a null space of one).

    Returns
    -------
    X : np.ndarray, shape (n_rows, 15)
    Y : np.ndarray, shape (n_responses, n_rows)
    offset : np.ndarray, shape (n_rows,)
    blocks : list of PenaltyBlock
        The two smooths, and the own block when ``own``.
    Z : np.ndarray, shape (n_responses, n_rows, N_OWN)
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, n_rows)
    t = rng.uniform(0.0, 1.0, n_rows)
    sx = PSplineBasis(0.0, 1.0, 8).constrained(x)
    st = PSplineBasis(0.0, 1.0, 8).constrained(t)
    X = np.column_stack([np.ones(n_rows), sx.design, st.design])
    p = X.shape[1]
    blocks = [
        PenaltyBlock(np.arange(1, 1 + sx.design.shape[1]), sx.penalty),
        PenaltyBlock(np.arange(1 + sx.design.shape[1], p), st.penalty),
    ]
    Z = rng.normal(size=(n_responses, n_rows, N_OWN))
    offset = np.full(n_rows, np.log(0.4))
    base = rng.normal(0.0, 0.3, n_responses)
    own_effect = rng.normal(0.0, 0.2, (n_responses, N_OWN)) if own else 0.0 * Z[:, 0]
    eta = base[:, None] + _f(x)[None] + 0.3 * (t[None] - 0.5)
    if own:
        eta = eta + np.einsum("bnq,bq->bn", Z, own_effect)
        blocks.append(
            PenaltyBlock(np.arange(p, p + N_OWN), difference_penalty(N_OWN, 1))
        )
    Y = rng.poisson(np.exp(eta + offset)).astype(float)
    return X, Y, offset, blocks, Z


def _own(Z):
    """The own block of ``Z`` as the fitter asks for it."""
    return lambda indices: Z[np.asarray(indices)]


def _full(X, Z, b, own):
    return np.hstack([X, Z[b]]) if own else X


def _assert_same_fit(ours, theirs, rtol=1e-9):
    assert ours.status == theirs.status
    scale = np.max(np.abs(theirs.beta))
    np.testing.assert_allclose(ours.beta, theirs.beta, rtol=0, atol=rtol * scale)
    assert ours.loglik == pytest.approx(theirs.loglik, rel=1e-12)


@pytest.mark.parametrize("own", [False, True])
def test_the_fit_is_one_newton_fit_per_response(own):
    X, Y, offset, blocks, Z = _day(1, own=own)
    rho = np.array([2.0, 4.0, 1.0][: len(blocks)])
    P = X.shape[1] + (N_OWN if own else 0)
    S = assemble_penalty(blocks, rho, P)
    fits = fit_responses(
        Poisson(),
        X,
        Y,
        offset,
        blocks,
        rho,
        own_block=_own(Z) if own else None,
        n_own=N_OWN if own else 0,
    )
    for b in range(Y.shape[0]):
        alone = penalized_newton(
            Poisson(),
            _full(X, Z, b, own),
            Y[b],
            offset,
            S,
            np.zeros(P),
            free_basis=free_basis(blocks, P),
        )
        assert alone.status == CONVERGED
        _assert_same_fit(fits.fits[b], alone)
        np.testing.assert_allclose(fits.fits[b].A, alone.A, rtol=1e-9)
        covariance = np.linalg.inv(alone.A)
        np.testing.assert_allclose(
            fits.covariance[b], covariance, rtol=1e-7, atol=1e-12
        )
        diagonal = np.diag(covariance @ (alone.A - S))
        edf = [diagonal[block.columns].sum() for block in blocks]
        np.testing.assert_allclose(fits.edf[b], edf, rtol=1e-8)
        assert fits.edf_total[b] == pytest.approx(diagonal.sum(), rel=1e-8)


def test_a_bernoulli_fit_is_one_newton_fit_per_response():
    X, Y, _, blocks, Z = _day(2)
    Y = (Y > 0).astype(float)
    rho = np.array([3.0, 3.0, 0.0])
    P = X.shape[1] + N_OWN
    fits = fit_responses(
        Bernoulli(), X, Y, None, blocks, rho, own_block=_own(Z), n_own=N_OWN
    )
    S = assemble_penalty(blocks, rho, P)
    for b in range(Y.shape[0]):
        alone = penalized_newton(
            Bernoulli(),
            _full(X, Z, b, True),
            Y[b],
            None,
            S,
            np.zeros(P),
            free_basis=free_basis(blocks, P),
        )
        _assert_same_fit(fits.fits[b], alone)


def test_chunks_of_responses_and_rows_change_nothing():
    X, Y, offset, blocks, Z = _day(3, n_rows=1100)
    rho = np.array([2.0, 5.0, 1.0])
    args = (Poisson(), X, Y, offset, blocks, rho)
    whole = fit_responses(*args, own_block=_own(Z), n_own=N_OWN)
    chunked = fit_responses(
        *args, own_block=_own(Z), n_own=N_OWN, response_chunk=2, row_chunk=256
    )
    for ours, theirs in zip(chunked.fits, whole.fits, strict=True):
        _assert_same_fit(ours, theirs, rtol=1e-10)
    np.testing.assert_allclose(chunked.covariance, whole.covariance, rtol=1e-8)
    np.testing.assert_allclose(chunked.edf, whole.edf, rtol=1e-9)


def test_the_own_block_is_asked_for_one_chunk_of_responses_at_a_time():
    X, Y, offset, blocks, Z = _day(4)
    asked = []

    def own_block(indices):
        asked.append(np.asarray(indices).tolist())
        return Z[np.asarray(indices)]

    fit_responses(
        Poisson(),
        X,
        Y,
        offset,
        blocks,
        np.array([2.0, 2.0, 1.0]),
        own_block=own_block,
        n_own=N_OWN,
        response_chunk=2,
    )
    assert max(len(a) for a in asked) <= 2
    assert {i for a in asked for i in a} == set(range(Y.shape[0]))


@pytest.mark.parametrize(
    "keep",
    [
        responses.KeptChunks(device_bytes=0.0, host_bytes=0.0),
        responses.KeptChunks(device_bytes=0.0),
        responses.KeptChunks(),
    ],
    ids=["made-again", "kept-on-host", "kept-on-device"],
)
def test_kept_chunks_give_the_numbers_of_chunks_made_again(keep):
    X, Y, offset, blocks, Z = _day(16, n_rows=1100, n_responses=5)
    whole = select_response_penalties(
        Poisson(), X, Y, offset, blocks, own_block=_own(Z), n_own=N_OWN
    )
    asked = []

    def own_block(indices):
        asked.append(np.asarray(indices).tolist())
        return Z[np.asarray(indices)]

    chunked = select_response_penalties(
        Poisson(),
        X,
        Y,
        offset,
        blocks,
        own_block=own_block,
        n_own=N_OWN,
        response_chunk=2,
        row_chunk=256,
        keep=keep,
    )
    np.testing.assert_allclose(chunked.rho, whole.rho, rtol=0, atol=1e-8)
    scale = np.abs(whole.responses.beta).max()
    np.testing.assert_allclose(
        chunked.responses.beta, whole.responses.beta, rtol=0, atol=1e-9 * scale
    )
    # a search evaluates the pooled score many times: a response kept is made once
    n_made = len(asked)
    n_chunks = 3
    n_evaluations = chunked.n_grid_points + chunked.n_outer_steps + 2
    if keep.host_bytes or keep.device_bytes is None:
        assert n_made == n_chunks
    else:
        assert n_made >= n_chunks * n_evaluations


def test_a_chunks_own_blocks_are_rotated_into_the_penalties_eigenbasis():
    X, Y, offset, blocks, Z = _day(25, n_rows=1100, n_responses=5)

    @in_float64
    def chunk_Z():
        prepared = responses.Responses(
            Poisson(), X, Y, offset, blocks, _own(Z), N_OWN, 3, 256, True
        )
        chunks, size = prepared.chunks(np.arange(5))
        out = [np.asarray(prepared.chunk_of(c, size).Z) for c in chunks]
        return out, prepared.Q_own, prepared.n_rows

    out, Q, n = chunk_Z()
    rotated = Z @ Q
    np.testing.assert_allclose(out[0][:, :n], rotated[:3], rtol=0, atol=1e-14)
    # the last chunk is filled with copies of its first response, the padded
    # rows are zero
    np.testing.assert_allclose(out[1][:, :n], rotated[[3, 4, 3]], rtol=0, atol=1e-14)
    assert not out[1][:, n:].any()


def test_kept_responses_go_to_the_device_then_the_host_then_are_made_again():
    X, Y, offset, blocks, Z = _day(26, n_rows=1100, n_responses=5)
    S = assemble_penalty(blocks, np.array([2.0, 3.0, 1.0]), X.shape[1] + N_OWN)

    @in_float64
    def placement(keep):
        prepared = responses.Responses(
            Poisson(), X, Y, offset, blocks, _own(Z), N_OWN, 2, 256, False, keep
        )
        chunk = prepared.chunk_of(np.array([0, 1]), 2)
        two = chunk.Y.nbytes + chunk.Z.nbytes
        prepared.drop([0, 1])
        prepared.keep = responses.KeptChunks(device_bytes=two, host_bytes=two)
        fits = prepared.fit(np.arange(5), S, None, lambda chunk, fits, *_: fits)
        kinds = {
            b: "device" if isinstance(v[0], jax.Array) else "host"
            for b, v in prepared.kept.items()
        }
        return kinds, [f.beta for f in fits]

    kinds, betas = placement(None)
    # room for two responses on each: the first two on the device, the next
    # two on the host, the fifth made again at each use
    assert kinds == {0: "device", 1: "device", 2: "host", 3: "host"}
    _, again = placement(responses.KeptChunks(device_bytes=0.0, host_bytes=0.0))
    for ours, theirs in zip(betas, again, strict=True):
        np.testing.assert_array_equal(ours, theirs)


def test_the_device_budget_is_checked_before_the_first_allocation(monkeypatch):
    X, Y, offset, blocks, Z = _day(27, n_rows=1100, n_responses=5)

    @in_float64
    def prepared(limit):
        monkeypatch.setattr(responses, "device_limit", lambda: limit)
        return responses.Responses(
            Poisson(), X, Y, offset, blocks, _own(Z), N_OWN, 4, 256, True
        )

    on_cpu = prepared(None)
    assert on_cpu.keep.device_bytes == responses.KEEP_DEVICE_BYTES_UNREPORTED
    working = on_cpu.working_bytes()
    roomy = prepared(100.0 * working)
    assert roomy.keep.device_bytes == responses.KEEP_DEVICE_SHARE * 100.0 * working
    tight = prepared(1.2 * working)
    assert tight.keep.device_bytes == pytest.approx(
        (1.0 - responses.KEEP_DEVICE_MARGIN) * 1.2 * working - working
    )
    limit = 0.5 * working
    largest = on_cpu.largest_chunk(limit)
    room = (1.0 - responses.KEEP_DEVICE_MARGIN) * limit
    assert on_cpu.working_bytes(largest) <= room < on_cpu.working_bytes(largest + 1)
    with pytest.raises(ValueError, match=f"response_chunk {largest} fits"):
        prepared(limit)


def test_an_own_block_on_the_device_is_taken_as_it_is():
    X, Y, offset, blocks, Z = _day(17, n_responses=3)
    rho = np.array([2.0, 3.0, 1.0])
    on_host = fit_responses(
        Poisson(), X, Y, offset, blocks, rho, own_block=_own(Z), n_own=N_OWN
    )

    def on_device(indices):
        # called inside the fitter's float64 context: a float64 device array
        return jax.numpy.asarray(Z[np.asarray(indices)])

    fits = fit_responses(
        Poisson(), X, Y, offset, blocks, rho, own_block=on_device, n_own=N_OWN
    )
    for ours, theirs in zip(fits.fits, on_host.fits, strict=True):
        _assert_same_fit(ours, theirs, rtol=1e-12)


def _sessions(X, Y, offset, Z, own):
    return [SessionData(_full(X, Z, b, own), Y[b], offset) for b in range(Y.shape[0])]


def _assert_same_choice(ours, theirs, rho_atol=1e-6):
    np.testing.assert_allclose(ours.rho, theirs.rho, rtol=0, atol=rho_atol)
    np.testing.assert_array_equal(ours.at_boundary, theirs.search.at_boundary)
    np.testing.assert_array_equal(ours.in_choice, theirs.search.in_choice)
    assert ours.score == pytest.approx(theirs.score, rel=1e-9)


@pytest.mark.parametrize("own", [False, True])
def test_pooled_reml_is_select_penalties_over_the_responses(own):
    X, Y, offset, blocks, Z = _day(5, own=own)
    ours = select_response_penalties(
        Poisson(),
        X,
        Y,
        offset,
        blocks,
        own_block=_own(Z) if own else None,
        n_own=N_OWN if own else 0,
    )
    theirs = select_penalties(Poisson(), _sessions(X, Y, offset, Z, own), blocks)
    _assert_same_choice(ours, theirs)
    for b, session in enumerate(theirs.sessions):
        fit = ours.responses.fits[b]
        assert fit.status == session.fit.status
        np.testing.assert_allclose(
            fit.beta,
            session.fit.beta,
            rtol=0,
            atol=1e-6 * np.abs(session.fit.beta).max(),
        )
        np.testing.assert_allclose(ours.responses.edf[b], session.edf, atol=1e-6)
        assert ours.responses.score[b] == pytest.approx(session.score, rel=1e-9)


@pytest.mark.parametrize("rho", [[0.0, 3.0, 1.0], [12.0, -4.0, 18.0]])
@pytest.mark.parametrize("free", [[0, 1, 2], [0, 2]])
def test_the_pooled_score_and_its_derivatives_are_pooled_reml(rho, free):
    X, Y, offset, blocks, Z = _day(15)
    rho, free = np.array(rho), np.array(free)

    @in_float64
    def ours():
        prepared = responses.Responses(
            Poisson(), X, Y, offset, blocks, _own(Z), N_OWN, 2, 512, True
        )
        return responses.ResponseEvaluator(prepared, np.arange(Y.shape[0]), free)(
            rho, derivatives=True
        )

    pooled = ours()
    sessions = _sessions(X, Y, offset, Z, True)
    theirs = in_float64(reml.pooled_reml_at_indices)(
        Poisson(),
        sessions,
        range(len(sessions)),
        blocks,
        rho,
        [None] * len(sessions),
        True,
        free,
    )
    assert pooled.score == pytest.approx(theirs.score, rel=1e-11)
    np.testing.assert_allclose(pooled.gradient, theirs.gradient, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(pooled.hessian, theirs.hessian, rtol=1e-7, atol=1e-9)


def test_a_held_penalty_and_a_start_are_those_of_refine_penalties():
    X, Y, offset, blocks, Z = _day(6)
    held = {1: 3.0}
    start = np.array([4.0, 3.0, 2.0])
    ours = select_response_penalties(
        Poisson(),
        X,
        Y,
        offset,
        blocks,
        own_block=_own(Z),
        n_own=N_OWN,
        held=held,
        start=start,
    )
    theirs = refine_penalties(
        Poisson(), _sessions(X, Y, offset, Z, True), blocks, start, held=held
    )
    _assert_same_choice(ours, theirs)
    assert ours.rho[1] == 3.0
    assert np.isnan(ours.gradient[1])
    np.testing.assert_allclose(
        ours.gradient[[0, 2]], theirs.gradient[[0, 2]], rtol=1e-5, atol=1e-7
    )


def test_duplicating_every_response_leaves_the_penalties_unchanged():
    X, Y, offset, blocks, Z = _day(7)
    once = select_response_penalties(
        Poisson(), X, Y, offset, blocks, own_block=_own(Z), n_own=N_OWN
    )
    twice = select_response_penalties(
        Poisson(),
        X,
        np.concatenate([Y, Y]),
        offset,
        blocks,
        own_block=_own(np.concatenate([Z, Z])),
        n_own=N_OWN,
    )
    # The curve of t is planted straight: its score is flat toward the upper
    # bound, where the search stops at a gain below its tolerance, which does
    # not scale with the score; both choices draw it as a line.
    null_dimension = np.array([block.columns.size - block.rank for block in blocks])
    straight = [
        (fits.edf - null_dimension <= NULL_SPACE_EDF_TOL).all(axis=0)
        for fits in (once.responses, twice.responses)
    ]
    assert straight[0].tolist() == straight[1].tolist() == [False, True, False]
    # both are reported in the same state, whatever log penalty they stopped at
    assert once.in_null_space.tolist() == twice.in_null_space.tolist()
    assert once.in_null_space.tolist() == [False, True, False]
    np.testing.assert_allclose(twice.rho[[0, 2]], once.rho[[0, 2]], atol=1e-4)
    assert twice.score == pytest.approx(2.0 * once.score, rel=1e-8)


def test_a_response_without_events_is_set_aside_and_breaks_nothing():
    X, Y, offset, blocks, Z = _day(8, n_responses=6)
    Y[2] = 0.0
    rho = np.array([2.0, 4.0, 1.0])
    with_it = fit_responses(
        Poisson(), X, Y, offset, blocks, rho, own_block=_own(Z), n_own=N_OWN
    )
    others = [0, 1, 3, 4, 5]
    without = fit_responses(
        Poisson(),
        X,
        Y[others],
        offset,
        blocks,
        rho,
        own_block=_own(Z[others]),
        n_own=N_OWN,
    )
    assert with_it.fits[2].status == NO_FINITE_MAXIMUM
    assert 0 in with_it.fits[2].running_away  # the intercept
    assert np.all(np.isnan(with_it.covariance[2]))
    for i, b in enumerate(others):
        _assert_same_fit(with_it.fits[b], without.fits[i], rtol=1e-10)

    pooled = select_response_penalties(
        Poisson(), X, Y, offset, blocks, own_block=_own(Z), n_own=N_OWN
    )
    np.testing.assert_array_equal(pooled.set_aside, [2])
    np.testing.assert_array_equal(pooled.in_choice, others)
    assert pooled.responses.fits[2].status == NO_FINITE_MAXIMUM
    assert np.isnan(pooled.responses.score[2])
    theirs = select_penalties(Poisson(), _sessions(X, Y, offset, Z, True), blocks)
    _assert_same_choice(pooled, theirs)
    alone = select_response_penalties(
        Poisson(),
        X,
        Y[others],
        offset,
        blocks,
        own_block=_own(Z[others]),
        n_own=N_OWN,
    )
    np.testing.assert_allclose(pooled.rho, alone.rho, atol=1e-6)
    assert pooled.score == pytest.approx(alone.score, rel=1e-10)


def test_an_own_block_the_design_cannot_identify_is_named():
    X, Y, offset, blocks, Z = _day(9)
    Z = Z.copy()
    Z[3] = 0.0  # the own block's null space (its constant) is not identified
    rho = np.array([2.0, 2.0, 1.0])
    fits = fit_responses(
        Poisson(), X, Y, offset, blocks, rho, own_block=_own(Z), n_own=N_OWN
    )
    P = X.shape[1] + N_OWN
    alone = penalized_newton(
        Poisson(),
        np.hstack([X, Z[3]]),
        Y[3],
        offset,
        assemble_penalty(blocks, rho, P),
        np.zeros(P),
        free_basis=free_basis(blocks, P),
    )
    assert alone.status == NOT_IDENTIFIED
    assert fits.fits[3].status == NOT_IDENTIFIED
    assert fits.fits[3].unidentified.shape == alone.unidentified.shape
    assert all(fits.fits[b].status == CONVERGED for b in (0, 1, 2, 4))
    with pytest.raises(ValueError, match="response 3: design not identified"):
        select_response_penalties(
            Poisson(), X, Y, offset, blocks, own_block=_own(Z), n_own=N_OWN
        )


def test_the_callers_float64_flag_is_unchanged():
    X, Y, offset, blocks, Z = _day(10, n_responses=2)
    before = jax.config.jax_enable_x64
    fits = fit_responses(
        Poisson(),
        X,
        Y,
        offset,
        blocks,
        np.array([2.0, 2.0, 1.0]),
        own_block=_own(Z),
        n_own=N_OWN,
    )
    assert jax.config.jax_enable_x64 == before
    assert fits.covariance.dtype == np.float64
    assert fits.fits[0].beta.dtype == np.float64


@pytest.mark.parametrize("lik", [Gaussian(), GroupedSoftmax()])
def test_other_families_are_refused(lik):
    X, Y, offset, blocks, _ = _day(11, own=False, n_responses=2)
    with pytest.raises(ValueError, match="Poisson and the Bernoulli"):
        fit_responses(lik, X, Y, None, blocks, np.array([1.0, 1.0]))


def test_an_own_block_of_the_wrong_shape_is_refused():
    X, Y, offset, blocks, Z = _day(12, n_responses=2)
    with pytest.raises(ValueError, match="own block"):
        fit_responses(
            Poisson(),
            X,
            Y,
            offset,
            blocks,
            np.array([1.0, 1.0, 1.0]),
            own_block=lambda i: Z[np.asarray(i)][:, :, :2],
            n_own=N_OWN,
        )


def test_a_planted_curve_is_recovered_within_its_band():
    n_rows, n_responses = 3000, 12
    X, Y, offset, blocks, Z = _day(13, n_rows=n_rows, n_responses=n_responses)
    pooled = select_response_penalties(
        Poisson(), X, Y, offset, blocks, own_block=_own(Z), n_own=N_OWN
    )
    grid = np.linspace(0.02, 0.98, 49)
    x = np.random.default_rng(13).uniform(0.0, 1.0, n_rows)  # _day's first draw
    constraint = PSplineBasis(0.0, 1.0, 8).constrained(x).constraint
    B = PSplineBasis(0.0, 1.0, 8).design(grid) @ constraint
    columns = blocks[0].columns
    # The constrained curve is centered on the rows; so is the truth.
    truth = _f(grid) - _f(x).mean()
    covered = []
    for b in range(n_responses):
        fit = pooled.responses.fits[b]
        assert fit.status == CONVERGED
        curve = B @ fit.beta[columns]
        sd = np.sqrt(
            np.einsum(
                "ij,jk,ik->i",
                B,
                pooled.responses.covariance[b][np.ix_(columns, columns)],
                B,
            )
        )
        covered.append(np.mean(np.abs(curve - truth) <= 2.0 * sd))
    assert np.mean(np.array(covered) >= 0.8) >= 0.75
    assert np.median(covered) >= 0.9


def test_the_newton_rules_are_read_at_the_call(monkeypatch):
    X, Y, offset, blocks, Z = _day(14, n_responses=2)
    monkeypatch.setattr(newton, "NEWTON_MAX_STEPS", 1)
    fits = fit_responses(
        Poisson(),
        X,
        Y,
        offset,
        blocks,
        np.array([2.0, 2.0, 1.0]),
        own_block=_own(Z),
        n_own=N_OWN,
    )
    assert all(f.n_iter <= 2 for f in fits.fits)


def test_a_grid_on_a_subset_ends_at_the_pooled_optimum():
    X, Y, offset, blocks, Z = _day(22, n_responses=8)
    kw = {"own_block": _own(Z), "n_own": N_OWN, "response_chunk": 3}
    full = select_response_penalties(Poisson(), X, Y, offset, blocks, **kw)
    subset = select_response_penalties(
        Poisson(), X, Y, offset, blocks, **kw, grid_subset=3
    )
    totals = Y.sum(axis=1)
    # the lowest, a middle and the highest total
    assert subset.grid_responses.size == 3
    assert totals[subset.grid_responses].min() == totals.min()
    assert totals[subset.grid_responses].max() == totals.max()
    np.testing.assert_array_equal(full.grid_responses, np.arange(8))
    np.testing.assert_allclose(subset.rho, full.rho, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(subset.in_choice, full.in_choice)
    scale = np.abs(full.responses.beta).max()
    np.testing.assert_allclose(
        subset.responses.beta, full.responses.beta, rtol=0, atol=1e-7 * scale
    )
    assert subset.score == pytest.approx(full.score, rel=1e-10)


@pytest.mark.parametrize("own", [False, True])
def test_the_initial_start_ends_at_the_grids_optimum(own):
    X, Y, offset, blocks, Z = _day(23, n_responses=6, own=own)
    kw = {"own_block": _own(Z), "n_own": N_OWN} if own else {}
    grid = select_response_penalties(Poisson(), X, Y, offset, blocks, **kw)
    initial = select_response_penalties(
        Poisson(), X, Y, offset, blocks, **kw, start=response_start.INITIAL_START
    )
    assert initial.n_grid_points == 0
    np.testing.assert_allclose(initial.rho, grid.rho, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(initial.in_null_space, grid.in_null_space)
    assert initial.score == pytest.approx(grid.score, rel=1e-10)


def test_the_initial_start_is_where_the_mean_share_crosses_its_target():
    X, Y, offset, blocks, Z = _day(24, n_responses=4)
    P = X.shape[1] + N_OWN

    @in_float64
    def start():
        prepared = responses.Responses(
            Poisson(), X, Y, offset, blocks, _own(Z), N_OWN, 2, None, True
        )
        return response_start.initial_penalties(prepared, {})

    rho = start()
    # the pooled diagonal of D_b' W_b D_b at each response's intercept-only fit
    xx = np.zeros(P)
    for b in range(Y.shape[0]):
        mu = np.exp(offset) * Y[b].sum() / np.exp(offset).sum()
        D = np.hstack([X, Z[b]])
        xx += (D**2).T @ mu / Y.shape[0]
    columns = np.concatenate([block.columns for block in blocks])

    def share(shift):
        s = np.zeros(P)
        for block, r in zip(blocks, rho + shift, strict=True):
            s[block.columns] += np.exp(r) * np.diag(block.S)
        use = columns[s[columns] > 0]
        return np.mean(xx[use] / (xx[use] + s[use]))

    # mgcv's rule: the last scaling by 10 leaves the share just above 0.4
    assert share(0.0) >= response_start.INITIAL_SHARE > share(np.log(10.0))


#: mgcv's starting log penalties with no held block, recorded at commit
#: 9eb843b8a (before the held blocks were left out of the share): pooled over
#: the four responses of ``_day(24, n_responses=4)``, and each response alone
#: of ``_day(3)``.
INITIAL_POOLED_DAY24 = [1.595673689085335, 1.6009014033626017, 6.001147310122457]
INITIAL_EACH_DAY3 = [
    [1.7582389507820309, 1.7843844185767157, 6.1636303388706475],
    [1.2445397618203078, 1.2706852296149933, 5.6232271308501645],
    [1.3997176631040964, 1.425863130898782, 5.73753978471961],
    [1.7920926773064558, 1.8182381451011411, 6.156457307529546],
    [1.9602130875131862, 1.986358555307871, 6.354571867874977],
]


@pytest.mark.parametrize("row_chunk", [None, 256])
def test_the_initial_start_without_a_held_block_is_unchanged(row_chunk):
    from continuum_swr_replay.analysis.regression.per_response import _initial_each

    @in_float64
    def starts():
        X, Y, offset, blocks, Z = _day(24, n_responses=4)
        pooled = response_start.initial_penalties(
            responses.Responses(
                Poisson(), X, Y, offset, blocks, _own(Z), N_OWN, 2, row_chunk, True
            ),
            {},
        )
        X, Y, offset, blocks, Z = _day(3)
        each = _initial_each(
            responses.Responses(
                Poisson(), X, Y, offset, blocks, _own(Z), N_OWN, 2, row_chunk, True
            ),
            {},
        )
        return pooled, each

    pooled, each = starts()
    np.testing.assert_allclose(pooled, INITIAL_POOLED_DAY24, rtol=1e-13, atol=0)
    np.testing.assert_allclose(each, INITIAL_EACH_DAY3, rtol=1e-13, atol=0)


class _TooSlow(Exception):
    pass


@pytest.mark.parametrize("value", [20.0, -5.0])
def test_the_initial_start_with_held_blocks_returns_within_the_bounds(value):
    """Blocks 0 and 1 held at 20 (their penalties dominate the penalized
    columns) or at -5 (negligible): mgcv's rule balances the share of the
    free block's columns only, so the free block's start is the same for
    both, finite and inside the bounds, and found at once (it hung, or
    started at the upper bound, while the held columns were in the share)."""
    import signal

    X, Y, offset, blocks, Z = _day(3)
    held = {0: value, 1: value}

    def too_slow(*_):
        raise _TooSlow

    @in_float64
    def start():
        o = responses.Responses(
            Poisson(), X, Y, offset, blocks, _own(Z), N_OWN, None, None, True
        )
        xx = response_start.weighted_diagonals(o)[0]
        free_alone = response_start.initial_from_diagonal(o, xx, {0: 0.0, 1: 0.0})
        previous = signal.signal(signal.SIGALRM, too_slow)
        signal.alarm(5)
        try:
            began = time.perf_counter()
            rho = response_start.initial_from_diagonal(o, xx, held)
            seconds = time.perf_counter() - began
        except _TooSlow:
            pytest.fail(f"no start in 5 s with blocks 0 and 1 held at {value}")
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous)
        return rho, seconds, free_alone, xx, o

    rho, seconds, free_alone, xx, o = start()
    assert seconds < 0.5
    np.testing.assert_array_equal(rho[:2], value)
    lo, hi = LOG_PENALTY_BOUNDS
    assert np.isfinite(rho[2]) and lo < rho[2] < hi
    assert rho[2] == free_alone[2]
    # mgcv's rule on the free block's penalized columns alone
    block = o.blocks[2]
    d = np.diag(block.S)
    use = d > np.finfo(float).eps ** 0.8 * np.abs(block.S).max()
    x = xx[block.columns][use]

    def share(r):
        return np.mean(x / (x + np.exp(r) * d[use]))

    assert share(rho[2]) >= response_start.INITIAL_SHARE > share(rho[2] + np.log(10.0))


# --- Inactive rows and columns of one response ---------------------------------


def _two_epochs(seed: int, n_responses: int = 5):
    """A day of two epochs (rows 0-599 and 600-1199), each with its own
    baseline column (no intercept), a smooth of ``x`` and the own block;
    response 2 has no event in the second epoch.

    Returns
    -------
    X, Y, offset, blocks, Z, epoch : the design, counts, offset, blocks, own
        blocks and each row's epoch (0 or 1, shape ``(n_rows,)``)
    """
    X, Y, offset, blocks, Z = _day(seed, n_responses=n_responses)
    n = X.shape[0]
    epoch = (np.arange(n) >= n // 2).astype(int)
    X = np.column_stack([epoch == 0, epoch == 1, X[:, 1:8]]).astype(float)
    p = X.shape[1]
    blocks = [
        PenaltyBlock(np.arange(2, p), blocks[0].S),
        PenaltyBlock(np.arange(p, p + N_OWN), blocks[2].S),
    ]
    Y = Y.copy()
    Y[2, epoch == 1] = 0.0
    return X, Y, offset, blocks, Z, epoch


def _silent_in_epoch_1(n_responses: int, epoch: np.ndarray, p: int):
    """Response 2's rows of epoch 1 and that epoch's baseline (column 1)
    inactive."""
    rows = np.zeros((n_responses, 2), dtype=bool)
    rows[2, 1] = True
    columns = np.zeros((n_responses, p), dtype=bool)
    columns[2, 1] = True
    return responses.Inactive(row_group=epoch, rows=rows, columns=columns)


def _reduced(X, Z, b, blocks, rows, active):
    """Response ``b``'s design on ``rows`` and its active columns, and the
    blocks on those columns."""
    D = np.hstack([X, Z[b]])[rows][:, active]
    position = np.cumsum(active) - 1
    return D, [block.at_columns(position[block.columns]) for block in blocks]


def test_a_response_with_inactive_rows_and_columns_is_its_fit_without_them():
    X, Y, offset, blocks, Z, epoch = _two_epochs(18)
    B, p = Y.shape[0], X.shape[1]
    P = p + N_OWN
    rho = np.array([3.0, 1.0])
    inactive = _silent_in_epoch_1(B, epoch, p)
    unmasked = fit_responses(
        Poisson(), X, Y, offset, blocks, rho, own_block=_own(Z), n_own=N_OWN
    )
    assert unmasked.fits[2].status == NO_FINITE_MAXIMUM
    fits = fit_responses(
        Poisson(),
        X,
        Y,
        offset,
        blocks,
        rho,
        own_block=_own(Z),
        n_own=N_OWN,
        response_chunk=2,
        inactive=inactive,
    )
    rows = epoch == 0
    active = np.ones(P, dtype=bool)
    active[1] = False
    D, reduced = _reduced(X, Z, 2, blocks, rows, active)
    S = assemble_penalty(reduced, rho, P - 1)
    alone = penalized_newton(
        Poisson(),
        D,
        Y[2, rows],
        offset[rows],
        S,
        np.zeros(P - 1),
        free_basis=free_basis(reduced, P - 1),
    )
    ours = fits.fits[2]
    assert ours.status == alone.status == CONVERGED
    assert np.isnan(ours.beta[1]) and np.isnan(fits.covariance[2][1]).all()
    assert fits.inactive[2].tolist() == (~active).tolist()
    scale = np.abs(alone.beta).max()
    np.testing.assert_allclose(ours.beta[active], alone.beta, rtol=0, atol=1e-9 * scale)
    assert ours.loglik == pytest.approx(alone.loglik, rel=1e-12)
    covariance = np.linalg.inv(alone.A)
    np.testing.assert_allclose(
        fits.covariance[2][np.ix_(active, active)], covariance, rtol=1e-7, atol=1e-12
    )
    diagonal = np.diag(covariance @ (alone.A - S))
    np.testing.assert_allclose(
        fits.edf[2], [diagonal[b.columns].sum() for b in reduced], rtol=1e-8
    )
    assert fits.edf_total[2] == pytest.approx(diagonal.sum(), rel=1e-8)
    # the other responses are the fits without any mask
    for b in (0, 1, 3, 4):
        _assert_same_fit(fits.fits[b], unmasked.fits[b], rtol=1e-12)
        np.testing.assert_allclose(fits.covariance[b], unmasked.covariance[b])


def test_pooled_reml_with_an_inactive_part_is_select_penalties_on_the_reduced_data():
    X, Y, offset, blocks, Z, epoch = _two_epochs(19)
    B, p = Y.shape[0], X.shape[1]
    P = p + N_OWN
    inactive = _silent_in_epoch_1(B, epoch, p)
    ours = select_response_penalties(
        Poisson(),
        X,
        Y,
        offset,
        blocks,
        own_block=_own(Z),
        n_own=N_OWN,
        response_chunk=2,
        inactive=inactive,
    )
    sessions = _sessions(X, Y, offset, Z, True)
    rows = epoch == 0
    active = np.ones(P, dtype=bool)
    active[1] = False
    sessions[2] = SessionData(
        np.hstack([X, Z[2]])[rows], Y[2, rows], offset[rows], active=active
    )
    theirs = select_penalties(Poisson(), sessions, blocks)
    _assert_same_choice(ours, theirs)
    assert ours.set_aside.size == 0
    for b, session in enumerate(theirs.sessions):
        fit = ours.responses.fits[b]
        assert fit.status == session.fit.status == CONVERGED
        scale = np.nanmax(np.abs(session.fit.beta))
        np.testing.assert_allclose(
            fit.beta, session.fit.beta, rtol=0, atol=1e-6 * scale
        )
        assert ours.responses.score[b] == pytest.approx(session.score, rel=1e-9)
        np.testing.assert_allclose(ours.responses.edf[b], session.edf, atol=1e-6)


def test_no_inactive_part_changes_no_number():
    X, Y, offset, blocks, Z, epoch = _two_epochs(20)
    Y = _day(20)[1]  # every response has events in both epochs
    B, p = Y.shape[0], X.shape[1]
    nothing = responses.Inactive(
        row_group=epoch,
        rows=np.zeros((B, 2), dtype=bool),
        columns=np.zeros((B, p), dtype=bool),
    )
    args = (Poisson(), X, Y, offset, blocks)
    kw = {"own_block": _own(Z), "n_own": N_OWN, "response_chunk": 2}
    without = select_response_penalties(*args, **kw)
    with_it = select_response_penalties(*args, **kw, inactive=nothing)
    np.testing.assert_array_equal(with_it.rho, without.rho)
    np.testing.assert_array_equal(with_it.responses.beta, without.responses.beta)
    np.testing.assert_array_equal(
        with_it.responses.covariance, without.responses.covariance
    )
    assert not with_it.responses.inactive.any()


def test_an_inactive_column_in_a_penalty_block_is_refused():
    X, Y, offset, blocks, Z, epoch = _two_epochs(21)
    B, p = Y.shape[0], X.shape[1]
    columns = np.zeros((B, p), dtype=bool)
    columns[0, 3] = True  # a column of the smooth
    inactive = responses.Inactive(
        row_group=epoch, rows=np.zeros((B, 2), dtype=bool), columns=columns
    )
    with pytest.raises(ValueError, match="penalty block"):
        fit_responses(
            Poisson(),
            X,
            Y,
            offset,
            blocks,
            [1.0, 1.0],
            own_block=_own(Z),
            n_own=N_OWN,
            inactive=inactive,
        )


def test_without_a_response_chunk_the_largest_that_fits_the_device_is_taken(
    monkeypatch,
):
    """No ``response_chunk``: every response on a device that reports no
    limit, else the largest power of two whose working bound is at most
    ``AUTO_WORKING_SHARE`` of the limit (a day of 166 cells by a million rows
    was refused whole before this, and ran out of memory at twice that
    share). No ``row_chunk``: the rows'
    bucket, at most ``ROW_CHUNK`` rows."""
    X, Y, offset, blocks, Z = _day(27, n_rows=1100, n_responses=12)

    @in_float64
    def prepared(limit, response_chunk=None, row_chunk=256):
        monkeypatch.setattr(responses, "device_limit", lambda: limit)
        return responses.Responses(
            Poisson(),
            X,
            Y,
            offset,
            blocks,
            _own(Z),
            N_OWN,
            response_chunk,
            row_chunk,
            True,
        )

    on_cpu = prepared(None)
    assert on_cpu.chunk == 12
    limit = on_cpu.working_bytes(7) / (responses.AUTO_WORKING_SHARE)
    tight = prepared(1.0001 * limit)
    assert tight.chunk == 4  # 7 fit: the power of two below
    assert tight.keep.device_bytes == pytest.approx(
        responses.KEEP_DEVICE_SHARE * 1.0001 * limit
    )
    assert prepared(1000.0 * limit).chunk == 12
    # a chunk the caller names is taken as it is, and refused when too large
    with pytest.raises(ValueError, match="fits"):
        prepared(0.5 * on_cpu.working_bytes(12), response_chunk=12)

    assert prepared(None, row_chunk=None).rows == 2048
    monkeypatch.setattr(responses, "ROW_CHUNK", 512)
    assert prepared(None, row_chunk=None).rows == 512


def test_the_working_bound_counts_the_interleaved_and_inactive_arrays():
    """The working bound per response of a chunk counts the interleaved
    small-matrix kernel's eight (P, P) arrays beside the REML derivatives'
    m^2, one more per-row array with an inactive part, and each response's
    three coefficient vectors of the per-response iteration."""
    X, Y, offset, blocks, Z, epoch = _two_epochs(19)
    B, n, p = Y.shape[0], X.shape[0], X.shape[1]
    P, m = p + N_OWN, len(blocks)

    @in_float64
    def prepared(inactive):
        return responses.Responses(
            Poisson(),
            X,
            Y,
            offset,
            blocks,
            _own(Z),
            N_OWN,
            2,
            256,
            True,
            inactive=inactive,
        )

    plain = prepared(None)
    masked = prepared(_silent_in_epoch_1(B, epoch, p))
    n_pad, r = plain.n_pad, plain.rows
    per_response = 8.0 * (
        n_pad * (N_OWN + 9) + n * N_OWN + 4 * r * P + (m * m + 8) * P * P
    )
    assert plain.working_bytes(1) - plain.working_bytes(0) == per_response
    assert plain.working_bytes(0) == 8.0 * (n_pad * p + 3 * B * P)
    assert masked.working_bytes(1) - masked.working_bytes(0) == per_response + 8 * n_pad


# --- A screen fit whose maximum lies beyond the step limit's reach ------------------


#: The column scale of :func:`_far_maximum_day`'s group column: response 2's
#: coefficient there is about -2400, beyond the 100 Newton steps of at most
#: ``MAX_STEP_LENGTH`` (10) each that a fit from zero can travel.
FAR_SCALE = 0.002


def _far_maximum_day():
    """``_day(3)`` with a column ``FAR_SCALE`` on rows 0-299 (a group) and 0
    elsewhere, left unpenalized; response 2 has one event in the group (the
    others over 100): its finite maximum lies about 2400 from zero along that
    column (the mPFC fold of 2026-12-03, j16 20210709 fold 3, cell 20, whose
    kernel coordinate sat at 1010)."""
    X, Y, offset, blocks, Z = _day(3)
    group = np.arange(X.shape[0]) < 300
    X = np.column_stack([X, FAR_SCALE * group])
    blocks = [blocks[0], blocks[1], blocks[2].at_columns(blocks[2].columns + 1)]
    Y = Y.copy()
    Y[2, group] = 0.0
    Y[2, 0] = 1.0
    return X, Y, offset, blocks, Z


def test_the_far_maximum_is_beyond_a_fit_from_zero_at_the_step_cap():
    """The premise of the tests below: from zero, response 2's fit at the
    pooled reference stops at the step limit; uncapped, it converges."""
    X, Y, offset, blocks, Z = _far_maximum_day()
    D = np.hstack([X, Z[2]])
    S = assemble_penalty(blocks, np.full(3, 6.0), D.shape[1])
    capped = in_float64(penalized_newton)(
        Poisson(), D, Y[2], offset, S, np.zeros(D.shape[1])
    )
    assert capped.status == newton.STEP_LIMIT
    free = in_float64(penalized_newton)(
        Poisson(), D, Y[2], offset, S, np.zeros(D.shape[1]), max_step=np.inf
    )
    assert free.status == CONVERGED
    assert free.beta[X.shape[1] - 1] < -2000.0


def test_a_pooled_screen_fit_at_the_step_limit_is_continued_to_its_maximum(
    monkeypatch,
):
    """The pooled choice (its interleaved search): response 2's screen fit
    is continued from where it stopped and reaches the maximum an uncapped
    Newton reaches, so the choice is the uncapped one. (The nested search's
    grid fits each point from zero and is not continued: there response 2
    stops at the step limit at every point.)"""
    X, Y, offset, blocks, Z = _far_maximum_day()
    kwargs = {"own_block": _own(Z), "n_own": N_OWN, "search": "interleaved"}
    ours = select_response_penalties(Poisson(), X, Y, offset, blocks, **kwargs)
    assert ours.set_aside.size == 0
    assert ours.responses.fits[2].status == CONVERGED
    monkeypatch.setattr(responses, "MAX_STEP_LENGTH", np.inf)
    free = select_response_penalties(Poisson(), X, Y, offset, blocks, **kwargs)
    np.testing.assert_allclose(ours.rho, free.rho, atol=1e-5)
    scale = np.max(np.abs(free.responses.beta[2]))
    np.testing.assert_allclose(
        ours.responses.beta[2], free.responses.beta[2], rtol=0, atol=1e-6 * scale
    )


def test_a_pooled_screen_fit_still_at_the_step_limit_is_set_aside_with_its_status(
    monkeypatch,
):
    """With no continuation, response 2's screen fit stays at the step limit:
    it is set aside with its status and steps (not raised for the whole
    fit), and the choice is the one without it."""
    monkeypatch.setattr(response_start, "SCREEN_CONTINUATION_ROUNDS", 0)
    X, Y, offset, blocks, Z = _far_maximum_day()
    ours = select_response_penalties(
        Poisson(), X, Y, offset, blocks, own_block=_own(Z), n_own=N_OWN
    )
    np.testing.assert_array_equal(ours.set_aside, [2])
    (reason,) = ours.set_aside_reasons
    assert reason.startswith(f"{newton.STEP_LIMIT} after {newton.NEWTON_MAX_STEPS} ")
    others = [0, 1, 3, 4]
    alone = select_response_penalties(
        Poisson(),
        X,
        Y[others],
        offset,
        blocks,
        own_block=_own(Z[others]),
        n_own=N_OWN,
    )
    np.testing.assert_allclose(ours.rho, alone.rho, atol=1e-6)


@pytest.mark.parametrize("choice", ["pooled", "per_response"])
def test_a_screen_whose_fits_converge_is_unchanged_by_the_continuation(
    monkeypatch, choice
):
    """Every screen fit converges: the result is bit for bit the one without
    the continuation (it runs only on a fit at the step limit)."""
    X, Y, offset, blocks, Z = _day(5)
    kwargs = {"own_block": _own(Z), "n_own": N_OWN, "choice": choice}
    ours = select_response_penalties(Poisson(), X, Y, offset, blocks, **kwargs)
    monkeypatch.setattr(response_start, "SCREEN_CONTINUATION_ROUNDS", 0)
    without = select_response_penalties(Poisson(), X, Y, offset, blocks, **kwargs)
    np.testing.assert_array_equal(ours.rho, without.rho)
    np.testing.assert_array_equal(ours.responses.beta, without.responses.beta)
    np.testing.assert_array_equal(ours.responses.score, without.responses.score)
    assert [f.n_iter for f in ours.responses.fits] == [
        f.n_iter for f in without.responses.fits
    ]


@pytest.mark.parametrize("lik", [Poisson(), Bernoulli()])
def test_the_weighted_diagonals_square_the_design_on_the_device_bit_for_bit(lik):
    """``weighted_diagonals`` squares the design's row chunks on the device:
    the shared part is bit for bit the sum, chunk by chunk in row order, of
    the weights times the squares made on the host (float64, the fits'
    type), with chunks of rows and responses that do not divide the day."""
    X, Y, offset, blocks, Z = _day(4, n_rows=1100, n_responses=5)
    if isinstance(lik, Bernoulli):
        Y, offset = (Y > 0).astype(float), None
    o = responses.Responses(lik, X, Y, offset, blocks, _own(Z), N_OWN, 2, 256, False)
    with jax.enable_x64(True):
        ours = response_start.weighted_diagonals(o)
        expected = np.zeros((o.n_responses, o.p))
        groups, size = o.chunks(np.arange(o.n_responses))
        for group in groups:
            chunk = o.chunk_of(group, size)
            w = response_start._intercept_weights(
                o.lik, chunk.Y, o.aux_device, chunk.row_weight
            )
            shared = jax.numpy.zeros((size, o.p))
            for start in range(0, o.n_rows, o.rows):
                squares = jax.device_put(X[start : start + o.rows] ** 2)
                shared = shared + w[:, start : start + squares.shape[0]] @ squares
            expected[group] = np.asarray(shared)[: group.size]
    assert ours.dtype == np.float64
    np.testing.assert_array_equal(ours[:, : o.p], expected)
