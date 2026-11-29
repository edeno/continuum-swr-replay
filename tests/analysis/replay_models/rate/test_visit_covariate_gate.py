"""The collinearity gate of the rate series' covariates, on synthetic tables."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models.rate.visit_covariate_gate import (
    DAY,
    OUTCOME,
    PAST_OUTCOME_COLUMNS,
    collinearity_gate,
    recording_day_index,
    visit_outcome_columns,
)


def _table(seed: int = 0, n_sessions: int = 6, n_visits: int = 300) -> pd.DataFrame:
    """Two animals; ``a`` and ``b`` a planted collinear pair; ``c`` independent
    of them but mostly between sessions; ``d`` a curve of ``u`` that a line
    does not see; ``day`` constant in each session."""
    rng = np.random.default_rng(seed)
    parts = []
    for s in range(n_sessions):
        a = rng.normal(size=n_visits)
        u = rng.uniform(-1, 1, size=n_visits)
        parts.append(
            pd.DataFrame(
                {
                    "animal": "A" if s < n_sessions // 2 else "B",
                    "session_date": f"2020010{s}",
                    "epoch": "02_r1",
                    "well_visit_id": np.arange(n_visits),
                    "a": a,
                    "b": a + 0.1 * rng.normal(size=n_visits),
                    "c": 10.0 * s + 0.3 * rng.normal(size=n_visits),
                    "u": u,
                    "d": u**2 + 0.05 * rng.normal(size=n_visits),
                    "day": float(s),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def _row(result, scope, covariate):
    terms = result.terms.set_index(["scope", "covariate"])
    return terms.loc[(scope, covariate)]


def test_the_gate_reports_a_planted_collinear_pair():
    result = collinearity_gate(
        _table(), linear=["a", "b", "c", "d", "day"], curves=["u"]
    )
    for scope in ("A", "B", "all"):
        assert _row(result, scope, "a")["r2_linear"] > 0.95
        assert _row(result, scope, "a")["vif_linear"] > 20
        pairs = result.pairs.set_index(["scope", "a", "b"])
        assert pairs.loc[(scope, "a", "b"), "r_within_session"] > 0.95
        assert abs(pairs.loc[(scope, "a", "c"), "r_within_session"]) < 0.1


def test_an_independent_covariate_is_reported_separable():
    result = collinearity_gate(
        _table(), linear=["a", "b", "c", "d", "day"], curves=["u"]
    )
    assert _row(result, "all", "c")["r2_linear"] < 0.05
    # Most of c's variance is between sessions; little of a's.
    assert _row(result, "all", "c")["between_session_share"] > 0.99
    assert _row(result, "all", "a")["between_session_share"] < 0.05


def test_a_curve_basis_sees_a_relation_a_line_does_not():
    result = collinearity_gate(
        _table(), linear=["a", "b", "c", "d", "day"], curves=["u"]
    )
    d = _row(result, "all", "d")
    assert d["r2_linear"] < 0.05  # d is u squared: no line in u
    assert d["r2_with_curves"] > 0.9
    u = _row(result, "all", "u")
    assert u["curve_worst"] > 0.9
    assert u["curve"]
    assert np.isnan(_row(result, "all", "a")["curve_estimate"])


def test_a_covariate_constant_in_each_session_is_all_between():
    result = collinearity_gate(_table(), linear=["a", "day"], curves=[])
    day = _row(result, "all", "day")
    assert day["between_session_share"] == pytest.approx(1.0)
    assert np.isnan(day["r2_linear"])
    assert day["not_measured"]


def test_rows_with_a_missing_covariate_are_counted_not_hidden():
    table = _table()
    table.loc[[0, 1, 2], "a"] = np.nan
    result = collinearity_gate(table, linear=["a", "b"], curves=[])
    assert result.counts["all"] == {"n_visits": len(table), "n_missing_any": 3}
    assert _row(result, "all", "a")["n_visits"] == len(table) - 3
    assert _row(result, "A", "a")["n_sessions"] == 3


def _experiences(rewards) -> pd.DataFrame:
    n = len(rewards)
    return pd.DataFrame({"experience_id": np.arange(n), "is_reward": rewards})


def test_outcome_columns_of_a_visit_by_hand():
    pe = _experiences([True, False, True, True])
    visits = pd.DataFrame({"well_visit_id": [0, 2, 3]})
    out = visit_outcome_columns(visits, pe)
    np.testing.assert_array_equal(out[OUTCOME], [1, 1, 1])
    np.testing.assert_array_equal(out[PAST_OUTCOME_COLUMNS[0]], [0, -0.5, 0.5])
    np.testing.assert_array_equal(out[PAST_OUTCOME_COLUMNS[1]], [0, 0.5, -0.5])
    np.testing.assert_array_equal(out[PAST_OUTCOME_COLUMNS[2]], [0, 0, 0.5])
    assert (out[list(PAST_OUTCOME_COLUMNS[3:])] == 0).all().all()


def test_recording_day_index_counts_days_within_animal():
    visits = pd.DataFrame(
        {
            "animal": ["x", "x", "x", "y"],
            "session_date": ["20200105", "20200101", "20200105", "20200301"],
        }
    )
    np.testing.assert_array_equal(recording_day_index(visits), [2, 1, 2, 1])
    assert DAY == "recording_day_index"
