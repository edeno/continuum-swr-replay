"""Each response's own log penalties on one shared design
(``select_response_penalties(choice="per_response")``): each response's
choice is ``penalty_search.select_penalties`` on that response alone, whatever the
other responses, the chunks or the search."""

from __future__ import annotations

import json

import numpy as np
import pytest

from continuum_swr_replay.analysis.regression.constants import NULL_SPACE_EDF_TOL
from continuum_swr_replay.analysis.regression.interleaved import InterleavedControl
from continuum_swr_replay.analysis.regression.likelihoods import Bernoulli, Poisson
from continuum_swr_replay.analysis.regression.newton import CONVERGED, NO_FINITE_MAXIMUM
from continuum_swr_replay.analysis.regression.penalty_search import (
    select_penalties,
)
from continuum_swr_replay.analysis.regression.pspline import PSplineBasis
from continuum_swr_replay.analysis.regression.reml import (
    PenaltyBlock,
    SessionData,
)
from continuum_swr_replay.analysis.regression.response_search import (
    select_response_penalties,
)
from continuum_swr_replay.analysis.regression.response_start import (
    PER_RESPONSE_CHOICE,
)
from continuum_swr_replay.analysis.regression.validation.bam_comparison import (
    agreement,
    fit_interleaved,
)
from continuum_swr_replay.analysis.regression.validation.mgcv_data_sets import make_data
from scripts.checks.compare_interleaved_to_bam import VARIANTS, fixture_path
from tests.analysis.regression.test_interleaved import BAM_TOLERANCE
from tests.analysis.regression.test_responses import (
    N_OWN,
    _day,
    _own,
    _silent_in_epoch_1,
    _two_epochs,
)

SEARCHES = ("nested", "interleaved")


def _alone(D, y, offset, blocks, lik=None, **kwargs):
    """``penalty_search.select_penalties`` on one data set (the Poisson unless ``lik``),
    and its blocks."""
    return select_penalties(
        lik or Poisson(), [SessionData(D, y, offset, **kwargs)], blocks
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


@pytest.mark.parametrize("value", [20.0, -5.0])
def test_held_blocks_with_mgcvs_start_on_the_default_path(value):
    """Both shared curves held (at 20, where they dominate the penalized
    columns, or at -5) and mgcv's start for the own block: the default path
    returns (it hung at 20 while the held columns were in the start's share),
    the held blocks at their values and the own block's start inside the
    bounds."""
    X, Y, offset, blocks, Z = _day(3)
    ours = select_response_penalties(
        Poisson(),
        X,
        Y,
        offset,
        blocks,
        own_block=_own(Z),
        n_own=N_OWN,
        held={0: value, 1: value},
        choice=PER_RESPONSE_CHOICE,
        search="interleaved",
        finish=False,
    )
    np.testing.assert_array_equal(ours.rho[:, :2], value)
    assert np.all(
        (ours.reference_rho[:, 2] > -10.0) & (ours.reference_rho[:, 2] < 20.0)
    )
    assert np.isfinite(ours.rho).all()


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
    from continuum_swr_replay.analysis.regression.validation import (
        bam_comparison,
    )

    original = bam_comparison.select_response_penalties

    def per_response(*args, **kwargs):
        return original(*args, **kwargs, choice=PER_RESPONSE_CHOICE)

    monkeypatch.setattr(bam_comparison, "select_response_penalties", per_response)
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
    np.testing.assert_array_equal(record.n_iterations, 2)
    # each search started at its reference and still converged
    assert ours.converged.all()


@pytest.mark.parametrize("search", SEARCHES)
def test_a_finished_response_leaves_the_passes(search, monkeypatch):
    """A response whose iteration or search has ended is in no later chunk:
    each response enters one chunk for its start values, one for the screen
    (and, interleaved, one for its saturated likelihood), one per iteration
    and one per evaluation of its search; the responses end at different
    rounds. (That the other responses change nothing is
    ``test_chunks_and_the_other_responses_change_nothing``.)"""
    from continuum_swr_replay.analysis.regression.responses import Responses

    entered = []
    chunk_of = Responses.chunk_of

    def counted(self, indices, size):
        entered.extend(np.asarray(indices).tolist())
        return chunk_of(self, indices, size)

    monkeypatch.setattr(Responses, "chunk_of", counted)
    X, Y, offset, blocks, Z = _day(5)
    ours = select_response_penalties(
        Poisson(),
        X,
        Y,
        offset,
        blocks,
        own_block=_own(Z),
        n_own=N_OWN,
        choice=PER_RESPONSE_CHOICE,
        search=search,
        response_chunk=2,
    )
    counts = np.bincount(entered, minlength=Y.shape[0])
    expected = 2 + ours.n_evaluations
    if search == "interleaved":
        expected = expected + 1 + ours.interleaved.n_iterations
        assert len(set(ours.interleaved.n_iterations.tolist())) > 1
    assert len(set(ours.n_evaluations.tolist())) > 1
    np.testing.assert_array_equal(counts, expected)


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

    monkeypatch.setattr(per_response, "derivatives", refused)
    ours = select_response_penalties(Poisson(), X, Y, offset, blocks, **kwargs)
    assert ours.converged.all()
    assert np.isnan(ours.gradient).all()
    assert np.isfinite(ours.score).all()
    assert np.isfinite(ours.responses.covariance).all()


def _default_path(X, Y, offset, blocks, Z, **kwargs):
    """The default path (each response's own choice, the interleaved
    iteration, no finish)."""
    return select_response_penalties(
        Poisson(),
        X,
        Y,
        offset,
        blocks,
        own_block=_own(Z),
        n_own=N_OWN,
        choice=PER_RESPONSE_CHOICE,
        search="interleaved",
        finish=False,
        **kwargs,
    )


def test_a_response_whose_iteration_stops_is_fitted_where_it_stopped(monkeypatch):
    """With nine iterations at most, response 3 stops at the iteration limit
    and the others converge. Response 3 is fitted at the last log penalties
    its iteration reached (not at its reference, as before), from its
    coefficients there, and is reported not converged with the iteration's
    stop; the other responses are bitwise those of the call in which
    response 3 converges (the default limit), and those of the call without
    response 3 within rounding."""
    from continuum_swr_replay.analysis.regression import per_response
    from continuum_swr_replay.analysis.regression.per_response import (
        fit_each_response,
    )

    X, Y, offset, blocks, Z = _day(5)
    reached = {}
    iterate = per_response._interleaved_each

    def recorded(o, kept, *args):
        out = iterate(o, kept, *args)
        if o.n_responses == Y.shape[0]:
            reached.update(zip(kept.tolist(), out[2], strict=True))
        return out

    monkeypatch.setattr(per_response, "_interleaved_each", recorded)
    control = InterleavedControl(max_iterations=9)
    short = _default_path(X, Y, offset, blocks, Z, control=control)
    stop = short.interleaved.stop
    assert stop[3] == "iteration limit"
    assert all(stop[b] == "converged" for b in (0, 1, 2, 4))
    assert not short.converged[3]
    assert "iteration limit" in short.reason[3]
    assert "not an estimate" in short.reason[3]
    np.testing.assert_array_equal(short.rho[3], reached[3])
    assert np.max(np.abs(short.rho[3] - short.reference_rho[3])) > 0.5
    # its fit is the fit at those log penalties
    at = fit_each_response(
        Poisson(),
        X,
        Y[3:4],
        offset,
        blocks,
        short.rho[3:4],
        own_block=_own(Z[3:4]),
        n_own=N_OWN,
    )
    assert short.responses.fits[3].status == at.fits[0].status == CONVERGED
    scale = np.max(np.abs(at.beta[0]))
    np.testing.assert_allclose(
        short.responses.beta[3], at.beta[0], rtol=0, atol=1e-8 * scale
    )
    # the others: converged, and unchanged by response 3
    others = np.array([0, 1, 2, 4])
    assert short.converged[others].all()
    assert all(short.reason[b] is None for b in others)
    full = _default_path(X, Y, offset, blocks, Z)
    assert full.converged.all()
    np.testing.assert_array_equal(short.rho[others], full.rho[others])
    np.testing.assert_array_equal(
        short.responses.beta[others], full.responses.beta[others]
    )
    np.testing.assert_array_equal(short.score[others], full.score[others])
    np.testing.assert_array_equal(
        short.responses.covariance[others], full.responses.covariance[others]
    )
    without = _default_path(X, Y[others], offset, blocks, Z[others], control=control)
    np.testing.assert_allclose(short.rho[others], without.rho, rtol=0, atol=1e-10)
    np.testing.assert_allclose(
        short.responses.beta[others], without.responses.beta, rtol=0, atol=1e-10 * scale
    )


def test_a_final_fit_that_does_not_converge_is_not_converged(monkeypatch):
    """Every iteration converges, but the fit at the iteration's log
    penalties stops at Newton's step limit (one step from zero, forced
    here): ``converged`` is False and the reason names the fit's status."""
    from continuum_swr_replay.analysis.regression import newton, per_response

    X, Y, offset, blocks, Z = _day(3)
    fit_each = per_response._fit_each

    def one_step(o, indices, rho, starts, summaries=False):
        if not summaries:
            return fit_each(o, indices, rho, starts, summaries)
        with monkeypatch.context() as patch:
            patch.setattr(newton, "NEWTON_MAX_STEPS", 1)
            return fit_each(o, indices, rho, None, summaries)

    monkeypatch.setattr(per_response, "_fit_each", one_step)
    ours = _default_path(X, Y, offset, blocks, Z)
    assert set(ours.interleaved.stop) == {"converged"}
    assert not ours.converged.any()
    for b in range(Y.shape[0]):
        status = ours.responses.fits[b].status
        assert status != CONVERGED
        assert status in ours.reason[b]
    assert np.isnan(ours.score).all()


#: The flat response's coefficients and every response's evaluations when its
#: block is walked to the upper bound by Newton steps instead of moved there
#: at once. Recorded on 2026-12-02 from the fitter at commit 1af1d0629 with
#: the walk switched on (``per_response._PLATEAU_JUMP = False``, a switch
#: since removed), on ``_different_day()``, CPU, float64.
WALKED = {
    "nested": (
        [7, 18, 7],
        [
            -6.9417852730011143e-01,
            -1.0034262377171917e-02,
            -3.4144749761698488e-03,
            9.7594041348206457e-04,
            4.7097426392272339e-03,
            8.5683439279852294e-03,
            1.2669300984200559e-02,
            1.6276140099062104e-02,
            1.6938749890776372e-02,
            1.7600402588238275e-02,
        ],
    ),
    "interleaved": (
        [3, 12, 7],
        [
            -6.9417852730011143e-01,
            -1.0034262377171798e-02,
            -3.4144749761698080e-03,
            9.7594041348205297e-04,
            4.7097426392271784e-03,
            8.5683439279851271e-03,
            1.2669300984200408e-02,
            1.6276140099061913e-02,
            1.6938749890776171e-02,
            1.7600402588238067e-02,
        ],
    ),
}


@pytest.mark.parametrize("search", SEARCHES)
def test_a_flat_block_goes_to_its_limit_without_walking(search):
    """The flat response's curve (a straight line: edf at its null space's
    dimension) is not walked to the upper bound in steps: it goes there at
    once, with fewer evaluations than the walk (:data:`WALKED`), and its
    coefficients and curve are the walk's within 1e-4 of their standard
    errors; the other responses take the walk's evaluations (the same
    path)."""
    X, Y, offset, blocks = _different_day()
    ours = select_response_penalties(
        Poisson(), X, Y, offset, blocks, choice=PER_RESPONSE_CHOICE, search=search
    )
    walked_evaluations, walked_beta = WALKED[search]
    assert ours.in_null_space[1, 0]
    assert ours.converged.all()
    assert ours.n_evaluations[1] < walked_evaluations[1]
    np.testing.assert_array_equal(
        ours.n_evaluations[[0, 2]], np.array(walked_evaluations)[[0, 2]]
    )
    covariance = ours.responses.covariance[1]
    difference = ours.responses.beta[1] - np.array(walked_beta)
    assert np.max(np.abs(difference) / np.sqrt(np.diag(covariance))) < 1e-4
    curve_se = np.sqrt(np.einsum("ij,jk,ik->i", X, covariance, X))
    assert np.max(np.abs(X @ difference) / curve_se) < 1e-4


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


def test_the_default_paths_largest_arrays_do_not_grow_with_the_responses(monkeypatch):
    """On the default path no array of the start values or of the
    interleaved iteration grows with the number of responses beyond the
    chunk: the start values' squared design goes to the device a row chunk at
    a time (not as a second copy of the design), their own blocks' weighted
    Gram is summed over row-chunk slices (not over a weighted copy of the
    chunk's own blocks: it ran out of memory on an A100 at 1,078,121 rows,
    128 responses a chunk, q = 9), and the small-matrix kernel
    takes the (P, P) information of one chunk of responses at a time (not of
    every response at once). Five responses in chunks of 2, rows in chunks of
    256."""
    import jax
    import jax.numpy as jnp

    from continuum_swr_replay.analysis.regression import per_response

    X, Y, offset, blocks, Z = _day(5, n_rows=1100)
    p, row_chunk = X.shape[1], 256
    put_shapes, kernel_batches = [], []
    in_start = [False]
    put = jax.device_put

    def recorded_put(x, *args, **kwargs):
        if in_start[0]:
            put_shapes.extend(np.shape(leaf) for leaf in jax.tree_util.tree_leaves(x))
        return put(x, *args, **kwargs)

    diagonals = per_response.weighted_diagonals

    def recorded_diagonals(o):
        in_start[0] = True
        try:
            return diagonals(o)
        finally:
            in_start[0] = False

    kernel = per_response.working_each

    def recorded_kernel(H, *args):
        kernel_batches.append(H.shape[0])
        return kernel(H, *args)

    einsum = jnp.einsum
    einsum_rows = []

    def recorded_einsum(spec, *operands, **kwargs):
        if in_start[0]:
            einsum_rows.extend(np.shape(x)[1] for x in operands if np.ndim(x) == 3)
        return einsum(spec, *operands, **kwargs)

    monkeypatch.setattr(jax, "device_put", recorded_put)
    monkeypatch.setattr(jnp, "einsum", recorded_einsum)
    monkeypatch.setattr(per_response, "weighted_diagonals", recorded_diagonals)
    monkeypatch.setattr(per_response, "working_each", recorded_kernel)
    ours = _default_path(X, Y, offset, blocks, Z, response_chunk=2, row_chunk=row_chunk)
    assert ours.converged.all()
    design_shaped = [s for s in put_shapes if len(s) == 2 and s[1] == p]
    assert design_shaped, "the start values put no part of the design"
    assert max(s[0] for s in design_shaped) <= row_chunk
    # the own blocks' weighted Gram over (c, r, q) slices, not (c, n, q)
    assert einsum_rows and max(einsum_rows) <= row_chunk
    assert kernel_batches and max(kernel_batches) <= 2


def _default_path_case(name):
    """A day with an own block (``_day(5)``), or one with an own block and a
    response with inactive rows and columns (``_two_epochs(19)``); returns
    the data and a function giving the keywords of a subset of responses."""
    if name == "own block":
        X, Y, offset, blocks, Z = _day(5)
        return X, Y, offset, blocks, Z, lambda idx: {}
    X, Y, offset, blocks, Z, epoch = _two_epochs(19)
    full = _silent_in_epoch_1(Y.shape[0], epoch, X.shape[1])

    def inactive(idx):
        return {
            "inactive": type(full)(full.row_group, full.rows[idx], full.columns[idx])
        }

    return X, Y, offset, blocks, Z, inactive


@pytest.mark.parametrize("name", ["own block", "inactive rows and columns"])
def test_the_default_path_is_each_response_alone(name):
    """The default path (per response, interleaved, no finish) on five
    responses: the whole call, the call in chunks of 2, and each response
    fitted alone give the same log penalties within 1e-10 and coefficients
    within 1e-10 of the largest (the review's experiment 2)."""
    X, Y, offset, blocks, Z, extra = _default_path_case(name)
    B = Y.shape[0]
    every = np.arange(B)
    whole = _default_path(X, Y, offset, blocks, Z, **extra(every))
    chunked = _default_path(X, Y, offset, blocks, Z, response_chunk=2, **extra(every))
    assert whole.converged.all()
    scale = np.nanmax(np.abs(whole.responses.beta))

    def same(rho, beta, b):
        np.testing.assert_allclose(rho, whole.rho[b], rtol=0, atol=1e-10)
        np.testing.assert_array_equal(np.isnan(beta), np.isnan(whole.responses.beta[b]))
        np.testing.assert_allclose(
            np.nan_to_num(beta),
            np.nan_to_num(whole.responses.beta[b]),
            rtol=0,
            atol=1e-10 * scale,
        )

    same(chunked.rho, chunked.responses.beta, every)
    for b in range(B):
        idx = np.array([b])
        alone = _default_path(X, Y[idx], offset, blocks, Z[idx], **extra(idx))
        assert alone.converged[0]
        same(alone.rho[0], alone.responses.beta[0], b)


def test_the_bernoulli_through_each_responses_searches():
    """Bernoulli responses with an own block, in chunks of 2: each response's
    choice by the nested search and by the interleaved search with the finish
    is ``penalty_search.select_penalties`` on it alone (log penalties within 1e-6 off
    the null space, the same null-space state, coefficients within 1e-6 of
    the largest); the answer alone is within 0.05 of it in a log penalty off
    the null space and 0.25 of the standard error in each coefficient
    (measured: 0.03 and 0.17; the review's experiment 7)."""
    X, _, _, blocks, Z = _day(7, n_rows=2000, n_responses=4)
    rng = np.random.default_rng(1)
    eta = (
        -1.0
        + 1.5 * (X[:, 1:8] @ rng.normal(0, 0.5, 7))[None]
        + np.einsum("bnq,bq->bn", Z, rng.normal(0, 0.3, (4, N_OWN)))
    )
    Y = (rng.uniform(size=eta.shape) < 1 / (1 + np.exp(-eta))).astype(float)
    kwargs = {
        "own_block": _own(Z),
        "n_own": N_OWN,
        "choice": PER_RESPONSE_CHOICE,
        "response_chunk": 2,
    }
    runs = {
        (search, finish): select_response_penalties(
            Bernoulli(), X, Y, None, blocks, search=search, finish=finish, **kwargs
        )
        for search, finish in (
            ("nested", True),
            ("interleaved", True),
            ("interleaved", False),
        )
    }
    answer_alone = runs.pop(("interleaved", False))
    for b in range(Y.shape[0]):
        theirs = _alone(np.hstack([X, Z[b]]), Y[b], None, blocks, lik=Bernoulli())
        for ours in runs.values():
            _assert_same_as_alone(ours, b, theirs)
        exact = runs[("nested", True)]
        off = ~exact.in_null_space[b]
        assert answer_alone.converged[b]
        assert np.max(np.abs(answer_alone.rho[b] - exact.rho[b])[off]) < 0.05
        se = np.sqrt(np.diag(exact.responses.covariance[b]))
        difference = answer_alone.responses.beta[b] - exact.responses.beta[b]
        assert np.max(np.abs(difference) / se) < 0.25


def test_low_count_responses_return_finite_readings():
    """Responses of 1, 2, 3, 5, 8, 15 and 40 events and one of about 1,400
    (the review's experiment 4): the answer alone returns finite log
    penalties, coefficients and covariances for every one (how far it is
    from the exact optimum is measured, not asserted:
    ``docs/design/regression_fitter.md``), and with the finish the choice is
    the nested search's (log penalties within 1e-5 off the null space,
    coefficients within 1e-6 of the largest, the same null-space state),
    except on the 3-event response, whose score has two optima: there the
    finish ends at a lower score than the nested search (19.013 against
    19.108)."""
    X, Y, offset, blocks, Z = _day(5, n_rows=3000, n_responses=8)
    rng = np.random.default_rng(0)
    Y = Y.copy()
    for b, n_events in enumerate([1, 2, 3, 5, 8, 15, 40]):
        Y[b] = 0.0
        Y[b, rng.choice(Y.shape[1], n_events, replace=False)] = 1.0
    alone = _default_path(X, Y, offset, blocks, Z)
    assert np.isfinite(alone.rho).all()
    assert np.isfinite(alone.responses.beta).all()
    assert np.isfinite(alone.responses.covariance).all()
    assert alone.converged.all()
    kwargs = {"own_block": _own(Z), "n_own": N_OWN, "choice": PER_RESPONSE_CHOICE}
    finished = select_response_penalties(
        Poisson(), X, Y, offset, blocks, search="interleaved", **kwargs
    )
    nested = select_response_penalties(
        Poisson(), X, Y, offset, blocks, search="nested", **kwargs
    )
    assert finished.converged.all() and nested.converged.all()
    for b in range(Y.shape[0]):
        if b == 2:
            assert finished.score[b] < nested.score[b] - 0.05
            continue
        null = nested.in_null_space[b]
        np.testing.assert_array_equal(finished.in_null_space[b], null)
        np.testing.assert_allclose(
            finished.rho[b][~null], nested.rho[b][~null], rtol=0, atol=1e-5
        )
        scale = np.max(np.abs(nested.responses.beta[b]))
        np.testing.assert_allclose(
            finished.responses.beta[b],
            nested.responses.beta[b],
            rtol=0,
            atol=1e-6 * scale,
        )


def test_a_screen_fit_at_the_step_limit_is_continued_to_its_maximum(monkeypatch):
    """The per-response choice: response 2's screen fit (its maximum beyond
    the step limit's reach) is continued from where it stopped; its choice
    and fit are those of an uncapped Newton, and the others are those of the
    fit without it."""
    from continuum_swr_replay.analysis.regression import responses
    from tests.analysis.regression.test_responses import _far_maximum_day

    X, Y, offset, blocks, Z = _far_maximum_day()
    ours = _default_path(X, Y, offset, blocks, Z)
    assert ours.set_aside.size == 0
    assert ours.responses.fits[2].status == CONVERGED
    others = np.array([0, 1, 3, 4])
    without = _default_path(X, Y[others], offset, blocks, Z[others])
    np.testing.assert_array_equal(ours.rho[others], without.rho)
    np.testing.assert_array_equal(ours.responses.beta[others], without.responses.beta)
    monkeypatch.setattr(responses, "MAX_STEP_LENGTH", np.inf)
    free = _default_path(X, Y, offset, blocks, Z)
    np.testing.assert_allclose(ours.rho[2], free.rho[2], atol=1e-5)
    scale = np.max(np.abs(free.responses.beta[2]))
    np.testing.assert_allclose(
        ours.responses.beta[2], free.responses.beta[2], rtol=0, atol=1e-6 * scale
    )


def test_a_screen_fit_still_at_the_step_limit_is_set_aside_with_its_status(
    monkeypatch,
):
    """With no continuation, response 2's screen fit stays at the step limit:
    it is set aside with its status, its steps and its own row of reference
    log penalties (not the matrix of every response's), not raised for the
    whole fit; the others are those of the fit without it."""
    from continuum_swr_replay.analysis.regression import newton, response_start
    from tests.analysis.regression.test_responses import _far_maximum_day

    monkeypatch.setattr(response_start, "SCREEN_CONTINUATION_ROUNDS", 0)
    X, Y, offset, blocks, Z = _far_maximum_day()
    ours = _default_path(X, Y, offset, blocks, Z)
    np.testing.assert_array_equal(ours.set_aside, [2])
    assert not ours.converged[2]
    assert ours.responses.fits[2].status == newton.STEP_LIMIT
    expected = f"{newton.STEP_LIMIT} after {newton.NEWTON_MAX_STEPS} Newton steps"
    (reason,) = ours.set_aside_reasons
    assert reason.startswith(expected)
    assert ours.reason[2].startswith(expected) and "set aside" in ours.reason[2]
    assert (
        "[[" not in reason and str(np.round(ours.reference_rho[2, 0], 3))[:4] in reason
    )
    others = np.array([0, 1, 3, 4])
    without = _default_path(X, Y[others], offset, blocks, Z[others])
    np.testing.assert_array_equal(ours.rho[others], without.rho)
    np.testing.assert_array_equal(ours.responses.beta[others], without.responses.beta)
