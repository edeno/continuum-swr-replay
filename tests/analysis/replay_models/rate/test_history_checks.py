"""The checks of a rate design's history columns, on small hand cases."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models.rate.history_checks import (
    anchor_collinearity,
    lag_support,
)


def _bins() -> pd.DataFrame:
    """Four bins, two events in 0.06 s of exposure, two blocks of lag columns."""
    return pd.DataFrame(
        {
            "count": [1, 0, 1, 0],
            "exposure": [0.015, 0.015, 0.01, 0.02],
            "start_lag1": [0, 1, 0, 1],  # exposure 0.035 has a past start at lag 1
            "start_lag2": [0, 0, 2, 0],  # a count, not a flag: one bin's exposure
            "end_lag1": [0, 0, 0, 0],
            "end_lag2": [1, 1, 1, 1],
            "end_lag3": [0, 0, 0, 1],
        }
    )


def test_lag_support_is_the_mean_rate_times_the_exposure_at_each_lag():
    support = lag_support(
        _bins(),
        {
            "start": ["start_lag1", "start_lag2"],
            "end": ["end_lag1", "end_lag2", "end_lag3"],
            "none": [],
        },
    )
    rate = 2 / 0.06
    assert set(support) == {"start", "end"}  # a block with no column is left out
    np.testing.assert_allclose(support["start"], [rate * 0.035, rate * 0.01])
    np.testing.assert_allclose(support["end"], [0.0, 2.0, rate * 0.02])


def test_lag_support_names_its_columns():
    bins = _bins().rename(columns={"count": "n_start", "exposure": "at_risk_s"})
    support = lag_support(
        bins, {"start": ["start_lag1"]}, count="n_start", exposure="at_risk_s"
    )
    np.testing.assert_allclose(support["start"], [2 / 0.06 * 0.035])
    with pytest.raises(ValueError, match="start_lag9"):
        lag_support(_bins(), {"start": ["start_lag9"]})


def test_anchor_collinearity_is_one_for_the_same_span_and_lower_otherwise():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(200, 4))
    a[:20] = 0.0  # bins with no history in either block are left out
    mixed = a @ rng.normal(size=(4, 4))  # the same span as ``a``
    other = rng.normal(size=(200, 4))
    other[:20] = 0.0
    bins = pd.DataFrame(
        {
            **{f"a{k}": a[:, k] for k in range(4)},
            **{f"m{k}": mixed[:, k] for k in range(4)},
            **{f"o{k}": other[:, k] for k in range(4)},
        }
    )
    a_cols = [f"a{k}" for k in range(4)]
    result = anchor_collinearity(
        bins,
        {
            "same": (a_cols, [f"m{k}" for k in range(4)]),
            "independent": (a_cols, [f"o{k}" for k in range(4)]),
        },
    )
    assert result["same"] == pytest.approx(1.0)
    assert 0 < result["independent"] < 0.5
    assert anchor_collinearity(bins, {}) == {}


def test_anchor_collinearity_of_a_shifted_copy_by_hand():
    """One column each: the canonical correlation is |Pearson r| over the rows
    with a value in either column."""
    bins = pd.DataFrame(
        {
            "start": [0.0, 1.0, 2.0, 0.0, 3.0],
            "end": [0.0, 0.0, 1.0, 2.0, 3.0],
        }
    )
    rows = [1, 2, 3, 4]  # row 0 is zero in both
    r = np.corrcoef(bins.loc[rows, "start"], bins.loc[rows, "end"])[0, 1]
    result = anchor_collinearity(bins, {"pair": (["start"], ["end"])})
    assert result["pair"] == pytest.approx(abs(r))
