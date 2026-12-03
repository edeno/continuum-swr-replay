"""A day's fit by the interleaved search (``fit_day(search="interleaved")``)
ends at the nested search's optimum, on a synthetic day."""

from __future__ import annotations

import numpy as np
import pytest

from continuum_swr_replay.analysis.replay_models.mpfc import mpfc_series as ms
from tests.analysis.replay_models.mpfc import mpfc_days as md
from tests.analysis.replay_models.mpfc.test_mpfc_series import _planted_day


@pytest.mark.parametrize("choice", [ms.PER_CELL, ms.POOLED])
def test_the_interleaved_search_ends_at_the_nested_searchs_optimum(choice):
    f = md.bump(0.05, 0.04, 0.8)
    day = _planted_day(
        42,
        lambda d: md.summed_kernel(d, "E_nonlocal", f),
        n_cells=4,
        n_visits=12,
        epochs=("02_r1",),
    )
    prepared = ms.prepare_day(day)
    nested = ms.fit_day(
        "Q-event", prepared, response_chunk=4, search="nested", choice=choice
    )
    ours = ms.fit_day(
        "Q-event", prepared, response_chunk=4, search="interleaved", choice=choice
    )

    assert ours.search.start == nested.search.start == "initial start"
    assert (ours.search.method, nested.search.method) == ("interleaved", "nested")
    assert ours.search.choice == nested.search.choice == choice
    assert ours.status == nested.status
    np.testing.assert_array_equal(ours.in_null_space, nested.in_null_space)
    off = ~nested.in_null_space
    # one cell's score is flatter than the day's summed score, so the searches'
    # common stopping rule (a Newton decrement below 1e-8) leaves a cell's log
    # penalty within about 1e-4 (6.8e-5 here) where the pooled one is within
    # 1e-6; the coefficients agree within 1e-6 of the largest in both
    tolerance = 1e-4 if choice == ms.PER_CELL else 1e-6
    np.testing.assert_allclose(ours.rho[off], nested.rho[off], rtol=0, atol=tolerance)
    scale = np.nanmax(np.abs(nested.beta))
    np.testing.assert_allclose(ours.beta, nested.beta, rtol=0, atol=1e-6 * scale)
