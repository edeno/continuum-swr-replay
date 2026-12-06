"""A day's fit by the interleaved search with the exact search after it
(``fit_day(search="interleaved", finish=True)``) ends at the nested search's
optimum, on a synthetic day; the interleaved answer alone (the default) is
near it."""

from __future__ import annotations

import numpy as np
import pytest

from continuum_swr_replay.analysis.replay_models.mpfc import design as mpfc_design
from continuum_swr_replay.analysis.replay_models.mpfc import fit as mpfc_fit
from continuum_swr_replay.analysis.replay_models.mpfc import readings as mpfc_readings
from continuum_swr_replay.analysis.replay_models.mpfc.validation import (
    synthetic_days as md,
)
from tests.analysis.replay_models.mpfc.test_mpfc_series import _planted_day


@pytest.mark.parametrize("choice", [mpfc_fit.PER_CELL, mpfc_fit.POOLED])
def test_the_interleaved_search_ends_at_the_nested_searchs_optimum(choice):
    f = md.bump(0.05, 0.04, 0.8)
    day = _planted_day(
        42,
        lambda d: md.summed_kernel(d, "E_nonlocal", f),
        n_cells=4,
        n_visits=12,
        epochs=("02_r1",),
    )
    prepared = mpfc_design.prepare_day(day)
    nested = mpfc_fit.fit_day(
        "Q-event", prepared, response_chunk=4, search="nested", choice=choice
    )
    ours = mpfc_fit.fit_day(
        "Q-event",
        prepared,
        response_chunk=4,
        search="interleaved",
        finish=True,
        choice=choice,
    )

    assert ours.search.start == nested.search.start == "initial start"
    assert (ours.search.method, nested.search.method) == ("interleaved", "nested")
    assert ours.search.choice == nested.search.choice == choice
    assert ours.status == nested.status
    np.testing.assert_array_equal(ours.in_null_space, nested.in_null_space)
    off = ~nested.in_null_space
    # one cell's score is flatter than the day's summed score, so the searches'
    # common stopping rule (a Newton decrement below 1e-8) leaves a cell's log
    # penalty within about 1e-4 (1.25e-4 here since the weak prior of SD 3 on
    # the own history's line, 6.8e-5 before it) where the pooled one is within
    # 1e-6; the coefficients agree within 1e-6 of the largest pooled, and
    # within 2e-6 per cell (1.4e-6 since the weak prior, below 1e-6 before)
    tolerance = 2e-4 if choice == mpfc_fit.PER_CELL else 1e-6
    np.testing.assert_allclose(ours.rho[off], nested.rho[off], rtol=0, atol=tolerance)
    scale = np.nanmax(np.abs(nested.beta))
    beta_tolerance = 2e-6 if choice == mpfc_fit.PER_CELL else 1e-6
    np.testing.assert_allclose(
        ours.beta, nested.beta, rtol=0, atol=beta_tolerance * scale
    )


def test_the_default_is_the_interleaved_answer_alone_near_the_exact_searchs():
    """The default (the project lead's decision M18): the interleaved answer
    alone. On this day its kernel curves are within 1 % of the exact search's
    band width (measured 0.3 %), its bands within 1 % of the exact ones in
    width, and the same blocks are flat."""
    f = md.bump(0.05, 0.04, 0.8)
    day = _planted_day(
        42,
        lambda d: md.summed_kernel(d, "E_nonlocal", f),
        n_cells=4,
        n_visits=12,
        epochs=("02_r1",),
    )
    prepared = mpfc_design.prepare_day(day)
    alone = mpfc_fit.fit_day("Q-event", prepared, response_chunk=4)
    exact = mpfc_fit.fit_day("Q-event", prepared, response_chunk=4, finish=True)

    assert alone.search.method == "interleaved" and not alone.search.finish
    assert alone.search.converged.all()
    assert alone.status == exact.status
    np.testing.assert_array_equal(alone.in_null_space, exact.in_null_space)
    ours, theirs = (
        mpfc_readings.kernel_curves(alone),
        mpfc_readings.kernel_curves(exact),
    )
    width = (theirs["high"] - theirs["low"]).to_numpy()
    shift = np.abs(ours["estimate"].to_numpy() - theirs["estimate"].to_numpy())
    assert np.nanmax(shift / width) < 0.01
    ratio = (ours["high"] - ours["low"]).to_numpy() / width
    assert 0.99 < np.nanmin(ratio) and np.nanmax(ratio) < 1.01
