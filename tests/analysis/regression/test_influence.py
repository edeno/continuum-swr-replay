"""The one-step leave-one-group-out influence of a fit's groups of rows.

The rows are the conftest's synthetic visits and events, the designs the
fitter's own (``design.build_design``), the outcomes drawn by
``likelihoods.draw`` and the fits and refits the fitter's
(``penalty_search.refit_session``, ``newton.penalized_newton`` at the penalty held).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.regression.design import (
    build_design,
)
from continuum_swr_replay.analysis.regression.influence import (
    NOT_IDENTIFIED_WITHOUT_GROUP,
    FitPenalty,
    fit_penalty,
    group_influence,
    term_shifts,
)
from continuum_swr_replay.analysis.regression.likelihoods import (
    Gaussian,
    GroupedSoftmax,
    Poisson,
    draw,
)
from continuum_swr_replay.analysis.regression.newton import penalized_newton
from continuum_swr_replay.analysis.regression.penalty_search import (
    refit_session,
)
from continuum_swr_replay.analysis.regression.reml import (
    PenaltyBlock,
    SessionData,
    assemble_penalty,
)
from continuum_swr_replay.analysis.regression.sessions import fit_sessions
from continuum_swr_replay.analysis.regression.terms import (
    Offset,
    Slope,
    Smooth,
)

from .conftest import ROLE, content_rows, rate_rows

#: The one-step change against the held refit, relative to the size of the
#: refit's change, measured on these data (2026-12-03): Poisson visits 0.16
#: at most (0.06 but for one visit), the twelve longest Poisson visits left
#: out as one set 0.16 (first order 1.14), grouped-softmax visits 0.05 at
#: most.
ONE_STEP_RTOL = 0.2


def _rate_design(rows: pd.DataFrame, penalty: float = 2.0):
    """A penalized curve of the arrival clock, a slope of ``x``, the last
    outcome and the exposure's offset, with an intercept."""
    return build_design(
        [
            Smooth("time_since_s", 0.0, 6.0, 10, penalty),
            Slope("x", "none"),
            Slope("last_rewarded", "none"),
            Offset("exposure"),
        ],
        rows,
        intercept=True,
    )


def _poisson_fit(rows: pd.DataFrame, design, planted: np.ndarray | None = None):
    """The design's rows with a Poisson count drawn at the design's own
    linear predictor (the fit of the conftest's counts, ``planted`` added on
    each row), fitted at the design's penalty."""
    X, offset = design.session(rows)
    eta = X @ _start_fit(X, rows["count"].to_numpy(), offset, design)
    if planted is not None:
        eta = eta + planted
    y = draw(Poisson(), eta, offset, np.random.default_rng(7))
    refit = refit_session(
        Poisson(), SessionData(X, y, offset), design.blocks, design.log_penalties
    )
    assert refit.fitted
    return X, y, offset, refit.refits[-1]


def _start_fit(X, y, offset, design) -> np.ndarray:
    refit = refit_session(
        Poisson(), SessionData(X, y, offset), design.blocks, design.log_penalties
    )
    return refit.refits[-1].fit.beta


def _held_refit(lik, X, y, aux, S, beta, keep) -> np.ndarray:
    """The fit without the rows not in ``keep``, the penalty held, from
    ``beta``; returns its change from ``beta``."""
    fit = penalized_newton(lik, X[keep], y[keep], aux_rows(aux, keep), S, beta)
    assert fit.converged
    return fit.beta - beta


def aux_rows(aux, keep):
    if aux is None or np.ndim(aux) == 0:
        return aux
    aux = np.asarray(aux)[keep]
    return np.unique(aux, return_inverse=True)[1] if aux.dtype.kind == "i" else aux


@pytest.mark.parametrize("penalty", [None, 1.0])
def test_gaussian_one_step_is_the_refit(penalty) -> None:
    """For the Gaussian the one-step change is the change of the refit
    without the group (1e-8), with and without a penalty, at a scale that is
    not 1."""
    rows = rate_rows(1, n_visits=40)
    design = _rate_design(rows, 2.0 if penalty is None else penalty)
    X, _ = design.session(rows)
    phi = 0.7
    rng = np.random.default_rng(3)
    y = draw(Gaussian(), X @ rng.normal(0.0, 0.3, X.shape[1]), phi, rng)
    held = (
        FitPenalty((), np.zeros(0))
        if penalty is None
        else FitPenalty(design.blocks, design.log_penalties)
    )
    S = assemble_penalty(*held, X.shape[1])
    beta = penalized_newton(Gaussian(), X, y, phi, S, np.zeros(X.shape[1])).beta
    visits = rows["well_visit_id"].to_numpy()
    result = group_influence(Gaussian(), X, y, phi, beta, held, visits)
    assert (result.reason == "").all()
    for g in range(0, 40, 7):
        refit = _held_refit(Gaussian(), X, y, phi, S, beta, visits != g)
        np.testing.assert_allclose(result.change[g], refit, rtol=0, atol=1e-8)


def _visits_of_events(n_events: int, rng) -> np.ndarray:
    """Each event's visit: runs of 1 to 6 consecutive events."""
    sizes = rng.integers(1, 7, size=n_events)
    return np.repeat(np.arange(n_events), sizes)[:n_events]


def _softmax_fit(seed: int = 0, plant: bool = False):
    """Content rows of events with 2 to 4 candidates (a random candidate
    other than the current arm dropped from some events), multinomial counts
    of 1 to 9 draws per event at a fitted linear predictor (with ``plant``,
    the trunk raised by 3 in the visit of the most rows), events in visits;
    fitted at the design's penalty. Returns the design, X, y, the event id
    per row, the visits and the fit."""
    rng = np.random.default_rng(seed)
    rows = content_rows(seed, n_events=200)
    drop = (rows["role"] != "current") & (rng.uniform(size=len(rows)) < 0.25)
    rows = rows[~drop].reset_index(drop=True)
    rows["reward_fraction"] = rows["reward_fraction"].fillna(0.0)
    design = build_design(
        [ROLE, Slope("reward_fraction", "none"), Smooth("clock_s", 0.0, 20.0, 8, 3.0)],
        rows,
        intercept=False,
    )
    X, _ = design.session(rows)
    events = rows["event_id"].to_numpy()
    visit_of_event = _visits_of_events(int(events.max()) + 1, rng)
    visits = visit_of_event[events]
    start = refit_session(
        GroupedSoftmax(),
        SessionData(X, rows["share"].to_numpy(), events),
        design.blocks,
        design.log_penalties,
    ).refits[-1]
    eta = X @ start.fit.beta
    if plant:
        planted = np.bincount(visits).argmax()
        eta = eta + 3.0 * ((visits == planted) & (rows["role"] == "trunk"))
    n_trials = rng.integers(1, 10, size=int(events.max()) + 1)
    y = draw(GroupedSoftmax(), eta, events, rng, n_trials=n_trials)
    y = y * n_trials[events]  # counts: each event weighted by its draws
    fit = refit_session(
        GroupedSoftmax(), SessionData(X, y, events), design.blocks, design.log_penalties
    ).refits[-1]
    assert fit.fit.converged
    return design, X, y, events, visits, fit


def _gaps(lik, X, y, aux, S, beta, groups, result, which):
    """Relative gaps of the one-step and the first-order changes to the held
    refit's, for groups ``which``."""
    one, first = [], []
    for g in which:
        refit = _held_refit(lik, X, y, aux, S, beta, groups != g)
        size = np.linalg.norm(refit)
        one.append(np.linalg.norm(result.change[g] - refit) / size)
        first.append(np.linalg.norm(result.first_order[g] - refit) / size)
    return np.array(one), np.array(first)


def test_poisson_one_step_is_close_to_the_held_refit() -> None:
    """Poisson with an offset and a penalized curve: the one-step change of
    each visit is within ``ONE_STEP_RTOL`` of the held refit's; leaving the
    long visits out as one set, the one-step change is closer to the refit
    than the first-order change is."""
    rows = rate_rows(2, n_visits=60)
    design = _rate_design(rows)
    X, y, offset, fit = _poisson_fit(rows, design)
    S = assemble_penalty(design.blocks, design.log_penalties, X.shape[1])
    beta = fit.fit.beta
    visits = rows["well_visit_id"].to_numpy()
    penalty = FitPenalty(design.blocks, design.log_penalties)
    result = group_influence(Poisson(), X, y, offset, beta, penalty, visits)
    one, _ = _gaps(Poisson(), X, y, offset, S, beta, visits, result, range(60))
    assert one.max() < ONE_STEP_RTOL

    length = rows.groupby("well_visit_id")["exposure"].sum()
    long = rows["well_visit_id"].isin(length.nlargest(12).index).to_numpy()
    as_set = group_influence(Poisson(), X, y, offset, beta, penalty, long.astype(int))
    one, first = _gaps(Poisson(), X, y, offset, S, beta, long.astype(int), as_set, [1])
    assert one[0] < ONE_STEP_RTOL and one[0] < first[0] / 3


def test_softmax_one_step_is_close_to_the_held_refit() -> None:
    """The grouped softmax with events of unequal sizes (padded in the
    kernels) and unequal totals: the one-step change of each visit is within
    ``ONE_STEP_RTOL`` of the held refit's, and closer than the first-order
    change for the visits of the largest leverage."""
    design, X, y, events, visits, fit = _softmax_fit()
    S = assemble_penalty(design.blocks, design.log_penalties, X.shape[1])
    beta = fit.fit.beta
    penalty = FitPenalty(design.blocks, design.log_penalties)
    result = group_influence(GroupedSoftmax(), X, y, events, beta, penalty, visits)
    assert (result.reason == "").all()
    one, first = _gaps(
        GroupedSoftmax(), X, y, events, S, beta, visits, result, np.unique(visits)
    )
    assert one.max() < ONE_STEP_RTOL
    top = np.argsort(result.leverage)[-5:]
    assert (one[top] < first[top]).all()


def test_leverages_sum_to_the_fits_edf() -> None:
    """The leverages of the visits (a partition of the rows) sum to the fit's
    ``tr(A^-1 I)`` (``RemlScore.edf_total``), Poisson and grouped softmax."""
    rows = rate_rows(4, n_visits=50)
    design = _rate_design(rows)
    X, y, offset, fit = _poisson_fit(rows, design)
    penalty = FitPenalty(design.blocks, design.log_penalties)
    visits = rows["well_visit_id"].to_numpy()
    result = group_influence(Poisson(), X, y, offset, fit.fit.beta, penalty, visits)
    assert result.leverage.sum() == pytest.approx(fit.edf_total, rel=1e-10)

    design, X, y, events, visits, fit = _softmax_fit(1)
    penalty = FitPenalty(design.blocks, design.log_penalties)
    result = group_influence(
        GroupedSoftmax(), X, y, events, fit.fit.beta, penalty, visits
    )
    assert result.leverage.sum() == pytest.approx(fit.edf_total, rel=1e-10)


def test_a_planted_visit_has_the_largest_distance() -> None:
    """A visit whose rate (Poisson: log rate 2 higher) or whose content
    (softmax: the trunk 3 higher) is drawn from another model has the
    largest distance of all visits."""
    rows = rate_rows(5, n_visits=60)
    design = _rate_design(rows)
    visits = rows["well_visit_id"].to_numpy()
    X, y, offset, fit = _poisson_fit(rows, design, planted=2.0 * (visits == 17))
    penalty = FitPenalty(design.blocks, design.log_penalties)
    result = group_influence(Poisson(), X, y, offset, fit.fit.beta, penalty, visits)
    assert np.argmax(result.distance) == 17

    design, X, y, events, visits, fit = _softmax_fit(2, plant=True)
    penalty = FitPenalty(design.blocks, design.log_penalties)
    result = group_influence(
        GroupedSoftmax(), X, y, events, fit.fit.beta, penalty, visits
    )
    assert result.groups[np.argmax(result.distance)] == np.bincount(visits).argmax()


def test_a_group_that_alone_identifies_a_coefficient_has_its_reason() -> None:
    """An unpenalized 0/1 column that is 1 on one visit only (a session's own
    level with one visit): that visit has no change and no distance, with its
    reason; its leverage is given; the other visits are computed."""
    rows = rate_rows(6, n_visits=30)
    rows["own"] = (rows["well_visit_id"] == 4).astype(float)
    design = build_design(
        [Smooth("time_since_s", 0.0, 6.0, 10, 2.0), Slope("own", "none")]
        + [Offset("exposure")],
        rows,
        intercept=True,
    )
    X, y, offset, fit = _poisson_fit(rows, design)
    penalty = FitPenalty(design.blocks, design.log_penalties)
    visits = rows["well_visit_id"].to_numpy()
    result = group_influence(Poisson(), X, y, offset, fit.fit.beta, penalty, visits)
    assert result.reason[4] == NOT_IDENTIFIED_WITHOUT_GROUP
    assert np.isnan(result.change[4]).all() and np.isnan(result.distance[4])
    assert np.isfinite(result.leverage[4]) and result.leverage[4] >= 1.0 - 1e-6
    others = np.arange(30) != 4
    assert (result.reason[others] == "").all()
    assert np.isfinite(result.change[others]).all()


def test_a_partition_that_splits_an_event_is_refused() -> None:
    design, X, y, events, visits, fit = _softmax_fit(3)
    penalty = FitPenalty(design.blocks, design.log_penalties)
    by_row = np.arange(events.size)  # each candidate row its own group
    with pytest.raises(ValueError, match="whole events"):
        group_influence(GroupedSoftmax(), X, y, events, fit.fit.beta, penalty, by_row)


def test_coefficients_off_the_solution_are_refused() -> None:
    """A penalty other than the fit's leaves ``beta`` off its solution: the
    step would not be the leave-one-out change, and it is refused."""
    rows = rate_rows(7, n_visits=30)
    design = _rate_design(rows)
    X, y, offset, fit = _poisson_fit(rows, design)
    penalty = FitPenalty(design.blocks, design.log_penalties + 3.0)
    visits = rows["well_visit_id"].to_numpy()
    with pytest.raises(ValueError, match="not the fit's solution"):
        group_influence(Poisson(), X, y, offset, fit.fit.beta, penalty, visits)


def test_the_fitters_solution_at_a_stiff_penalty_is_accepted() -> None:
    """A curve at the upper bound of its log penalty (20, where REML ends for
    a curve it flattens) beside an unpenalized slope of a covariate nearly
    equal to the curve's variable: the curve's line, which the penalty leaves
    free, is weakly identified (``A``'s smallest eigenvalue about 1e-4, as in
    a content model's fit) and its coefficients are large. The fitter's
    solution is accepted. In the design's own coordinates the gradient's
    ``S b`` sums terms of about ``exp(20)`` that cancel, and its rounding
    alone made the decrement 1e-7 (2026-12-13); the fitter, and the check,
    take it in each block's eigenbasis, where the penalty is diagonal and zero
    on its null space."""
    rng = np.random.default_rng(0)
    n = 500
    t = rng.uniform(0.0, 6.0, n)
    exposure = np.full(n, 0.5)
    rows = pd.DataFrame(
        {
            "t": t,
            "z": t + 0.01 * rng.normal(size=n),
            "exposure": exposure,
            "count": rng.poisson(exposure * np.exp(-1.0 + 0.3 * t)).astype(float),
        }
    )
    design = build_design(
        [Smooth("t", 0.0, 6.0, 20, 20.0), Slope("z", "none"), Offset("exposure")],
        rows,
        intercept=True,
    )
    X, offset = design.session(rows)
    y = rows["count"].to_numpy()
    refit = refit_session(
        Poisson(), SessionData(X, y, offset), design.blocks, design.log_penalties
    )
    assert refit.fitted
    penalty = FitPenalty(design.blocks, design.log_penalties)
    groups = np.arange(n) // 10
    result = group_influence(
        Poisson(), X, y, offset, refit.refits[-1].fit.beta, penalty, groups
    )
    assert (result.reason == "").all()


@pytest.mark.parametrize("own_block", [False, True])
def test_an_inactive_column_is_left_out(own_block) -> None:
    """A NaN coefficient (a column the fit left out) is left out of the
    computation: its change is NaN and the others are those of the design
    without it. With ``own_block`` the column has a penalty block of its own
    (a baseline copy's weak prior for a session without fitted rows), which
    is left out with it."""
    rows = rate_rows(8, n_visits=30)
    design = _rate_design(rows)
    X, y, offset, fit = _poisson_fit(rows, design)
    penalty = FitPenalty(design.blocks, design.log_penalties)
    visits = rows["well_visit_id"].to_numpy()
    wider = np.column_stack([X, np.zeros(len(X))])
    beta = np.r_[fit.fit.beta, np.nan]
    extra = (
        FitPenalty(
            (*design.blocks, PenaltyBlock(np.array([X.shape[1]]), np.eye(1))),
            np.r_[design.log_penalties, -1.4],
        )
        if own_block
        else penalty
    )
    result = group_influence(Poisson(), wider, y, offset, beta, extra, visits)
    alone = group_influence(Poisson(), X, y, offset, fit.fit.beta, penalty, visits)
    assert np.isnan(result.change[:, -1]).all()
    np.testing.assert_array_equal(result.change[:, :-1], alone.change)


def test_term_shifts_in_standard_errors() -> None:
    """A term of one column shifts by ``|d_j| / se_j``; a term of several by
    ``sqrt(d' V_TT^-1 d)``; an inactive column is left out."""
    rng = np.random.default_rng(0)
    M = rng.normal(size=(5, 5))
    V = M @ M.T + 5 * np.eye(5)
    V[4, :] = V[:, 4] = np.nan
    change = rng.normal(size=(3, 5))
    shifts = term_shifts(
        change, V, {"a": np.array([0]), "b": np.array([1, 2, 4]), "c": np.array([4])}
    )
    assert set(shifts) == {"a", "b"}
    np.testing.assert_allclose(shifts["a"], np.abs(change[:, 0]) / np.sqrt(V[0, 0]))
    d = change[:, 1:3]
    expected = np.sqrt(np.einsum("gi,ij,gj->g", d, np.linalg.inv(V[1:3, 1:3]), d))
    np.testing.assert_allclose(shifts["b"], expected)


def test_fit_penalty_is_the_penalty_the_fit_chose() -> None:
    """The penalty of a stored record of a fit of two sessions (its curve's
    log penalty chosen by REML, the baseline copied for each session): the
    record's coefficients are the solution at it, and the leverages of its
    visits sum to the record's edf of its terms and active baseline
    copies."""
    sessions = {}
    for seed in (11, 12):
        rows = rate_rows(seed, n_visits=40)
        sessions[tuple(rows.loc[0, ["animal", "session_date", "epoch"]])] = rows
    pooled = pd.concat(sessions.values(), ignore_index=True)
    design = build_design(
        [Smooth("time_since_s", 0.0, 6.0, 10, 2.0), Slope("x", "none")]
        + [Offset("exposure")],
        pooled,
        intercept=True,
        baseline=("(Intercept)",),
    )
    (record,) = fit_sessions(
        design,
        sessions,
        Poisson(),
        response="count",
        unit="well_visit_id",
        model="test",
        kind="SWR",
        fit_by="animal",
        reml_terms=frozenset({"s(time_since_s)"}),
        table_sha256={"t": "0" * 64},
    )
    assert record.log_penalty["s(time_since_s)"]["set"] == "reml"
    assert record.log_penalty["s(time_since_s)"]["log_penalty"] != 2.0
    full = design.for_sessions(record.session_keys)
    session = np.repeat([0, 1], [len(r) for r in sessions.values()])
    built = full.build(pooled, session)
    visits = pd.factorize(
        pd.MultiIndex.from_frame(pooled[["session_date", "well_visit_id"]])
    )[0]
    result = group_influence(
        Poisson(),
        built.X,
        pooled["count"].to_numpy(dtype=float),
        built.offset,
        np.asarray(record.coef),
        fit_penalty(design, record),
        visits,
    )
    copies = sum(len(v) for v in full.session_baselines().values())
    edf = sum(record.edf[t] for t in full.term_columns) + copies
    assert result.leverage.sum() == pytest.approx(edf, rel=1e-6)
