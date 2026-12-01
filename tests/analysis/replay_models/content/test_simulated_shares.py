"""The content series runner's simulated response: shares drawn on real rows."""

from __future__ import annotations

import numpy as np
import pytest

from continuum_swr_replay.analysis.replay_models.content import content_series as cs
from continuum_swr_replay.analysis.replay_models.content import simulated_shares as ss

from .content_tables import synthetic_sessions

KEY = ("a1", "20200101", "02_r1")


def _rows():
    table, pe, visits = synthetic_sessions((KEY,), n_visits=40, seed=5)
    (rows,) = cs.content_rows(table, pe, visits).kind_rows("No SWR").values()
    return rows


def test_the_drawn_shares_of_each_event_sum_to_one_and_only_the_response_changes():
    rows = _rows()
    drawn = ss.draw_shares(rows, ss.SCENARIOS["role_planted"], seed=3, key=KEY)
    assert drawn.drop(columns=cs.RESPONSE).equals(rows.drop(columns=cs.RESPONSE))
    totals = drawn.groupby(cs.UNIT)[cs.RESPONSE].sum()
    np.testing.assert_allclose(totals, 1.0)
    again = ss.draw_shares(rows, ss.SCENARIOS["role_planted"], seed=3, key=KEY)
    assert again.equals(drawn)
    other = ss.draw_shares(rows, ss.SCENARIOS["role_planted"], seed=4, key=KEY)
    assert not other[cs.RESPONSE].equals(drawn[cs.RESPONSE])


def test_the_planted_role_levels_set_the_shares():
    rows = _rows()
    scenario = ss.SCENARIOS["role_planted"]
    eta = ss.linear_predictor(rows, scenario)
    role = rows[cs.ROLE].to_numpy()
    np.testing.assert_array_equal(eta[role == "current"], scenario.role_current)
    np.testing.assert_array_equal(eta[role == "previous"], scenario.role_previous)
    np.testing.assert_array_equal(eta[role == "other_leaf"], 0.0)
    assert np.all(ss.linear_predictor(rows, ss.SCENARIOS["nothing_planted"]) == 0)


def test_the_truth_names_each_planted_level_at_each_unit():
    truth = ss.truth_table(
        ss.SCENARIOS["role_planted"], animal="a1", fit_bys=["animal"]
    )
    assert set(truth["estimand_id"]) == {"role_current", "role_previous"}
    assert (truth["animal"] == "a1").all() and (truth["fit_by"] == "animal").all()


def test_a_scenario_with_too_few_bins_is_refused():
    with pytest.raises(ValueError, match="n_bins"):
        ss.ShareScenario("no bins", n_bins=0)
