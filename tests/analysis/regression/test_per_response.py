"""Each response's own log penalties on one shared design
(``select_response_penalties(choice="per_response")``): each response's
choice is ``reml.select_penalties`` on that response alone, whatever the
other responses, the chunks or the search."""

from __future__ import annotations

import json

import numpy as np
import pytest

from continuum_swr_replay.analysis.regression.constants import NULL_SPACE_EDF_TOL
from continuum_swr_replay.analysis.regression.interleaved import InterleavedControl
from continuum_swr_replay.analysis.regression.likelihoods import Poisson
from continuum_swr_replay.analysis.regression.newton import CONVERGED, NO_FINITE_MAXIMUM
from continuum_swr_replay.analysis.regression.pspline import PSplineBasis
from continuum_swr_replay.analysis.regression.reml import (
    PenaltyBlock,
    SessionData,
    select_penalties,
)
from continuum_swr_replay.analysis.regression.responses import (
    PER_RESPONSE_CHOICE,
    select_response_penalties,
)
from scripts.checks._mgcv_data_sets import make_data
from scripts.checks.compare_interleaved_to_bam import (
    VARIANTS,
    agreement,
    fit_interleaved,
    fixture_path,
)
from tests.analysis.regression.test_interleaved import BAM_TOLERANCE
from tests.analysis.regression.test_responses import (
    N_OWN,
    _day,
    _own,
    _silent_in_epoch_1,
    _two_epochs,
)

SEARCHES = ("nested", "interleaved")


def _alone(D, y, offset, blocks, **kwargs):
    """``reml.select_penalties`` on one data set, and its blocks."""
    return select_penalties(
        Poisson(), [SessionData(D, y, offset, **kwargs)], blocks
    ), blocks


def _assert_same_as_alone(ours, b, alone) -> None:
    """Response ``b`` of ``ours`` against ``alone`` (one session and its
    blocks): the same status and null-space state, log penalties within 1e-6
    off the null space, coefficients within 1e-6 of the largest."""
    theirs, blocks = alone
    session = theirs.sessions[0]
    assert ours.responses.fits[b].status == session.fit.status == CONVERGED
    assert ours.converged[b]
    null_dim = np.array([block.columns.size - block.rank for block in blocks])
    null = ours.in_null_space[b]
    np.testing.assert_array_equal(null, session.edf - null_dim <= NULL_SPACE_EDF_TOL)
    np.testing.assert_allclose(ours.rho[b][~null], theirs.rho[~null], rtol=0, atol=1e-6)
    beta, reference = ours.responses.beta[b], session.fit.beta
    scale = np.nanmax(np.abs(reference))
    np.testing.assert_array_equal(np.isnan(beta), np.isnan(reference))
    np.testing.assert_allclose(
        np.nan_to_num(beta), np.nan_to_num(reference), rtol=0, atol=1e-6 * scale
    )


@pytest.mark.parametrize("search", SEARCHES)
@pytest.mark.parametrize("own", [False, True])
def test_each_response_is_select_penalties_on_it_alone(search, own):
    X, Y, offset, blocks, Z = _day(3, own=own)
    kwargs = {"own_block": _own(Z), "n_own": N_OWN} if own else {}
    ours = select_response_penalties(
        Poisson(),
        X,
        Y,
        offset,
        blocks,
        choice=PER_RESPONSE_CHOICE,
        search=search,
        response_chunk=3,
        **kwargs,
    )
    assert ours.set_aside.size == 0
    for b in range(Y.shape[0]):
        D = np.hstack([X, Z[b]]) if own else X
        _assert_same_as_alone(ours, b, _alone(D, Y[b], offset, blocks))


def _different_day(seed: int = 21, n_rows: int = 2000):
    """Three responses on an intercept and one smooth of ``x``: a clear curve,
    a flat one (no effect of ``x``) and a low count with the curve."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, n_rows)
    sx = PSplineBasis(0.0, 1.0, 10).constrained(x)
    X = np.column_stack([np.ones(n_rows), sx.design])
    blocks = [PenaltyBlock(np.arange(1, X.shape[1]), sx.penalty)]
    curve = 1.0 * np.sin(2 * np.pi * x)
    eta = np.stack([np.log(0.5) + curve, np.log(0.5) + 0 * x, np.log(0.01) + curve])
    Y = rng.poisson(np.exp(eta)).astype(float)
    return X, Y, np.zeros(n_rows), blocks


@pytest.mark.parametrize("search", SEARCHES)
def test_responses_that_differ_strongly_each_get_their_own(search):
    X, Y, offset, blocks = _different_day()
    ours = select_response_penalties(
        Poisson(), X, Y, offset, blocks, choice=PER_RESPONSE_CHOICE, search=search
    )
    for b in range(3):
        _assert_same_as_alone(ours, b, _alone(X, Y[b], offset, blocks))
    # the clear curve keeps its shape; the flat one is a straight line
    assert ours.responses.edf[0, 0] > 3.0
    assert ours.in_null_space[1, 0]


@pytest.mark.parametrize("search", SEARCHES)
def test_a_masked_response_is_select_penalties_on_its_reduced_data(search):
    X, Y, offset, blocks, Z, epoch = _two_epochs(19)
    B, p = Y.shape[0], X.shape[1]
    ours = select_response_penalties(
        Poisson(),
        X,
        Y,
        offset,
        blocks,
        own_block=_own(Z),
        n_own=N_OWN,
        inactive=_silent_in_epoch_1(B, epoch, p),
        choice=PER_RESPONSE_CHOICE,
        search=search,
        response_chunk=2,
    )
    rows = epoch == 0
    active = np.ones(p + N_OWN, dtype=bool)
    active[1] = False
    theirs = _alone(
        np.hstack([X, Z[2]])[rows], Y[2, rows], offset[rows], blocks, active=active
    )
    _assert_same_as_alone(ours, 2, theirs)
    _assert_same_as_alone(ours, 0, _alone(np.hstack([X, Z[0]]), Y[0], offset, blocks))


def test_a_response_without_events_is_set_aside_and_changes_no_other():
    X, Y, offset, blocks, Z = _day(3)
    Y = Y.copy()
    Y[2] = 0.0
    kwargs = {"own_block": _own(Z), "n_own": N_OWN, "choice": PER_RESPONSE_CHOICE}
    ours = select_response_penalties(Poisson(), X, Y, offset, blocks, **kwargs)
    keep = np.array([0, 1, 3, 4])
    without = select_response_penalties(
        Poisson(),
        X,
        Y[keep],
        offset,
        blocks,
        own_block=_own(Z[keep]),
        n_own=N_OWN,
        choice=PER_RESPONSE_CHOICE,
    )
    np.testing.assert_array_equal(ours.set_aside, [2])
    assert ours.responses.status[2] == NO_FINITE_MAXIMUM
    assert not ours.converged[2] and "set aside" in ours.reason[2]
    np.testing.assert_array_equal(ours.rho[keep], without.rho)
    np.testing.assert_array_equal(ours.responses.beta[keep], without.responses.beta)


@pytest.mark.parametrize("search", SEARCHES)
def test_chunks_and_the_other_responses_change_nothing(search):
    """Chunks of 2 against one chunk, and each response alone against the
    batch: the same log penalties and coefficients within rounding."""
    X, Y, offset, blocks, Z = _day(5)
    kwargs = {
        "own_block": _own(Z),
        "n_own": N_OWN,
        "choice": PER_RESPONSE_CHOICE,
        "search": search,
    }
    whole = select_response_penalties(Poisson(), X, Y, offset, blocks, **kwargs)
    chunked = select_response_penalties(
        Poisson(), X, Y, offset, blocks, response_chunk=2, **kwargs
    )
    np.testing.assert_allclose(chunked.rho, whole.rho, rtol=0, atol=1e-9)
    scale = np.max(np.abs(whole.responses.beta))
    np.testing.assert_allclose(
        chunked.responses.beta, whole.responses.beta, rtol=0, atol=1e-10 * scale
    )
    for b in (0, 3):
        alone = select_response_penalties(
            Poisson(),
            X,
            Y[b : b + 1],
            offset,
            blocks,
            own_block=_own(Z[b : b + 1]),
            n_own=N_OWN,
            choice=PER_RESPONSE_CHOICE,
            search=search,
        )
        np.testing.assert_allclose(alone.rho[0], whole.rho[b], rtol=0, atol=1e-9)
        np.testing.assert_allclose(
            alone.responses.beta[0], whole.responses.beta[b], rtol=0, atol=1e-10 * scale
        )
        assert alone.n_evaluations[0] == whole.n_evaluations[b]


def test_a_start_per_response_and_a_held_block():
    X, Y, offset, blocks, Z = _day(6)
    B = Y.shape[0]
    start = np.column_stack(
        [np.linspace(2.0, 6.0, B), np.full(B, 3.0), np.full(B, 2.0)]
    )
    ours = select_response_penalties(
        Poisson(),
        X,
        Y,
        offset,
        blocks,
        own_block=_own(Z),
        n_own=N_OWN,
        held={1: 3.0},
        start=start,
        choice=PER_RESPONSE_CHOICE,
    )
    np.testing.assert_array_equal(ours.rho[:, 1], 3.0)
    np.testing.assert_array_equal(ours.reference_rho, start)
    np.testing.assert_array_equal(ours.held, [False, True, False])
    assert np.all(np.isnan(ours.gradient[:, 1]))
    for b in range(B):
        theirs = select_penalties(
            Poisson(),
            [SessionData(np.hstack([X, Z[b]]), Y[b], offset)],
            blocks,
            held={1: 3.0},
        )
        off = ~ours.in_null_space[b]
        np.testing.assert_allclose(ours.rho[b][off], theirs.rho[off], atol=1e-6)


def test_a_start_of_the_wrong_shape_is_refused():
    X, Y, offset, blocks, _ = _day(4, own=False)
    with pytest.raises(ValueError, match="one per response"):
        select_response_penalties(
            Poisson(),
            X,
            Y,
            offset,
            blocks,
            start=np.zeros((2, 2)),
            choice="per_response",
        )
    with pytest.raises(ValueError, match="choice must be"):
        select_response_penalties(Poisson(), X, Y, offset, blocks, choice="each")


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_one_responses_interleaved_answer_alone_is_bams(variant, monkeypatch):
    """The per-response interleaved answer alone for one response equals
    ``bam``'s on the committed fixtures (the response refitted at its log
    penalties)."""
    from scripts.checks import compare_interleaved_to_bam as script

    original = script.select_response_penalties

    def per_response(*args, **kwargs):
        return original(*args, **kwargs, choice=PER_RESPONSE_CHOICE)

    monkeypatch.setattr(script, "select_response_penalties", per_response)
    name, epsilon, discrete = VARIANTS[variant]
    bam = json.loads(fixture_path(variant).read_text())
    ours = fit_interleaved(name, make_data(name), epsilon)
    tolerance = BAM_TOLERANCE["exact" if discrete and epsilon < 1e-9 else "loose"]
    for key, value in agreement(ours, bam).items():
        assert value < tolerance[key], f"{key}: {value:.2e}"


def test_the_iteration_record_per_response():
    X, Y, offset, blocks, Z = _day(3)
    ours = select_response_penalties(
        Poisson(),
        X,
        Y,
        offset,
        blocks,
        own_block=_own(Z),
        n_own=N_OWN,
        choice=PER_RESPONSE_CHOICE,
        search="interleaved",
        control=InterleavedControl(max_iterations=2),
    )
    record = ours.interleaved
    assert set(record.stop) == {"iteration limit"}
    assert record.n_passes == 2
    np.testing.assert_array_equal(record.n_iterations, 2)
    # each search started at its reference and still converged
    assert ours.converged.all()


@pytest.mark.parametrize("search", SEARCHES)
def test_a_finished_response_leaves_the_pass_and_changes_nothing(search, monkeypatch):
    """A response whose search has ended is not fitted again: the log
    penalties, coefficients and evaluations are those of the search that keeps
    every response in the pass, with fewer response fits."""
    from continuum_swr_replay.analysis.regression import per_response

    X, Y, offset, blocks, Z = _day(5)
    kwargs = {
        "own_block": _own(Z),
        "n_own": N_OWN,
        "choice": PER_RESPONSE_CHOICE,
        "search": search,
        "response_chunk": 2,
    }
    dropped = select_response_penalties(Poisson(), X, Y, offset, blocks, **kwargs)
    monkeypatch.setattr(per_response, "_DROP_FINISHED", False)
    kept = select_response_penalties(Poisson(), X, Y, offset, blocks, **kwargs)
    np.testing.assert_allclose(dropped.rho, kept.rho, rtol=0, atol=1e-9)
    scale = np.max(np.abs(kept.responses.beta))
    np.testing.assert_allclose(
        dropped.responses.beta, kept.responses.beta, rtol=0, atol=1e-10 * scale
    )
    np.testing.assert_array_equal(dropped.n_evaluations, kept.n_evaluations)
    np.testing.assert_array_equal(dropped.in_null_space, kept.in_null_space)
    assert dropped.n_rounds == kept.n_rounds
    # the responses' evaluations differ, so some rounds fit fewer of them
    assert len(set(kept.n_evaluations.tolist())) > 1
    assert dropped.n_response_fits < kept.n_response_fits


@pytest.mark.parametrize("finish", [False, True])
def test_each_responses_own_block_is_made_once(finish):
    """The responses end their iterations and searches at different rounds,
    so the chunks of those still running are cut again and again: each
    response's own block is asked for once, whatever the chunks it enters."""
    X, Y, offset, blocks, Z = _day(5)
    asked = []

    def own_block(indices):
        asked.extend(np.asarray(indices).tolist())
        return Z[np.asarray(indices)]

    ours = select_response_penalties(
        Poisson(),
        X,
        Y,
        offset,
        blocks,
        own_block=own_block,
        n_own=N_OWN,
        choice=PER_RESPONSE_CHOICE,
        search="interleaved",
        finish=finish,
        response_chunk=2,
    )
    assert len(set(ours.interleaved.n_iterations.tolist())) > 1
    assert sorted(asked) == list(range(Y.shape[0]))


def test_the_interleaved_answer_alone_runs_no_reml_derivatives(monkeypatch):
    """The answer alone is each response's fit at its iteration's log
    penalties with its score, covariance and edf from ``A``: the kernel of
    the REML derivatives is not run, and the gradient is NaN."""
    from continuum_swr_replay.analysis.regression import per_response

    X, Y, offset, blocks, Z = _day(3)
    kwargs = {
        "own_block": _own(Z),
        "n_own": N_OWN,
        "choice": PER_RESPONSE_CHOICE,
        "search": "interleaved",
        "finish": False,
    }

    def refused(*args, **kwargs):
        raise AssertionError("the REML derivatives were run")

    monkeypatch.setattr(per_response, "_derivatives", refused)
    ours = select_response_penalties(Poisson(), X, Y, offset, blocks, **kwargs)
    assert ours.converged.all()
    assert np.isnan(ours.gradient).all()
    assert np.isfinite(ours.score).all()
    assert np.isfinite(ours.responses.covariance).all()


def _flat_response_fits(search, monkeypatch, jump):
    from continuum_swr_replay.analysis.regression import per_response

    monkeypatch.setattr(per_response, "_PLATEAU_JUMP", jump)
    X, Y, offset, blocks = _different_day()
    return X, select_response_penalties(
        Poisson(), X, Y, offset, blocks, choice=PER_RESPONSE_CHOICE, search=search
    )


@pytest.mark.parametrize("search", SEARCHES)
def test_a_flat_block_goes_to_its_limit_without_walking(search, monkeypatch):
    """The flat response's curve (a straight line: edf at its null space's
    dimension) is not walked to the upper bound in steps: it goes there at
    once, with fewer evaluations, and its coefficients and curve are those of
    the walk within 1e-4 of their standard errors; the other responses are
    unchanged."""
    X, walked = _flat_response_fits(search, monkeypatch, False)
    _, ours = _flat_response_fits(search, monkeypatch, True)
    assert ours.in_null_space[1, 0] and walked.in_null_space[1, 0]
    assert ours.converged.all()
    assert ours.n_evaluations[1] < walked.n_evaluations[1]
    np.testing.assert_array_equal(
        ours.n_evaluations[[0, 2]], walked.n_evaluations[[0, 2]]
    )
    for b in range(3):
        se = np.sqrt(np.diag(walked.responses.covariance[b]))
        difference = np.abs(ours.responses.beta[b] - walked.responses.beta[b])
        assert np.max(difference / se) < 1e-4
        curve_se = np.sqrt(
            np.einsum("ij,jk,ik->i", X, walked.responses.covariance[b], X)
        )
        curve = np.abs(X @ (ours.responses.beta[b] - walked.responses.beta[b]))
        assert np.max(curve / curve_se) < 1e-4


def test_a_missing_start_entry_takes_mgcvs_start_of_that_response():
    """A NaN in a per-response start is that response's mgcv starting value
    for the block; the given entries are kept."""
    X, Y, offset, blocks, Z = _day(6)
    kwargs = {"own_block": _own(Z), "n_own": N_OWN, "choice": PER_RESPONSE_CHOICE}
    initial = select_response_penalties(
        Poisson(), X, Y, offset, blocks, start="initial", **kwargs
    ).reference_rho
    start = np.full_like(initial, np.nan)
    start[:, 1] = 3.0
    start[2, 0] = 5.0
    ours = select_response_penalties(
        Poisson(), X, Y, offset, blocks, start=start, **kwargs
    )
    np.testing.assert_array_equal(
        ours.reference_rho, np.where(np.isnan(start), initial, start)
    )


def test_each_response_fitted_at_its_own_given_penalties():
    """``fit_each_response`` at each response's own log penalties is
    ``fit_responses`` of that response alone at them."""
    from continuum_swr_replay.analysis.regression.per_response import (
        fit_each_response,
    )
    from continuum_swr_replay.analysis.regression.responses import fit_responses

    X, Y, offset, blocks, Z, epoch = _two_epochs(19)
    B, p = Y.shape[0], X.shape[1]
    rho = np.column_stack([np.linspace(1.0, 6.0, B), np.linspace(4.0, 0.0, B)])
    inactive = _silent_in_epoch_1(B, epoch, p)
    ours = fit_each_response(
        Poisson(),
        X,
        Y,
        offset,
        blocks,
        rho,
        own_block=_own(Z),
        n_own=N_OWN,
        inactive=inactive,
        response_chunk=2,
    )
    for b in range(B):
        alone = fit_responses(
            Poisson(),
            X,
            Y[b : b + 1],
            offset,
            blocks,
            rho[b],
            own_block=_own(Z[b : b + 1]),
            n_own=N_OWN,
            inactive=type(inactive)(
                inactive.row_group,
                inactive.rows[b : b + 1],
                inactive.columns[b : b + 1],
            ),
        )
        assert ours.fits[b].status == alone.fits[0].status == CONVERGED
        scale = np.nanmax(np.abs(alone.beta[0]))
        np.testing.assert_array_equal(np.isnan(ours.beta[b]), np.isnan(alone.beta[0]))
        np.testing.assert_allclose(
            np.nan_to_num(ours.beta[b]),
            np.nan_to_num(alone.beta[0]),
            rtol=0,
            atol=1e-8 * scale,
        )
        np.testing.assert_allclose(ours.edf[b], alone.edf[0], rtol=1e-7)
        cov, ref = ours.covariance[b], alone.covariance[0]
        np.testing.assert_allclose(
            np.nan_to_num(cov),
            np.nan_to_num(ref),
            rtol=1e-6,
            atol=1e-8 * np.nanmax(np.abs(ref)),
        )
