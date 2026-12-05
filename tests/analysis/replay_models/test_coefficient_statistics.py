"""The lowest and highest of one number over groups (``group_range``)."""

from __future__ import annotations

import numpy as np
import pytest

from continuum_swr_replay.analysis.replay_models import coefficient_statistics as stats

NAN = np.nan


# --- a number over groups -------------------------------------------------------------


def test_group_range_names_the_first_group_with_each_extreme():
    values = {"a": 3.0, "b": 1.0, "c": 1.0, "d": 5.0, "e": 5.0}
    assert stats.group_range(values) == {
        "low": 1.0,
        "low_group": "b",
        "high": 5.0,
        "high_group": "d",
        "n_excluded": 0,
    }


def test_group_range_leaves_out_the_excluded_groups():
    values = {"a": 3.0, "b": 1.0, "c": 2.0, "d": 5.0}
    excluded = {"a": 0, "b": 1, "c": 0, "d": 1}
    assert stats.group_range(values, excluded) == {
        "low": 2.0,
        "low_group": "c",
        "high": 3.0,
        "high_group": "a",
        "n_excluded": 2,
    }
    with pytest.raises(ValueError, match="no group"):
        stats.group_range(values, dict.fromkeys(values, True))


def test_group_range_refuses_a_missing_number_unless_its_group_is_left_out():
    # With a missing number first, min and max would both name it; with it
    # last, neither would.
    for values in ({"a": NAN, "b": 1.0, "c": 2.0}, {"b": 1.0, "c": 2.0, "a": NAN}):
        with pytest.raises(ValueError, match=r"no number .* \['a'\]"):
            stats.group_range(values)
        excluded = {"a": True, "b": False, "c": False}
        assert stats.group_range(values, excluded) == {
            "low": 1.0,
            "low_group": "b",
            "high": 2.0,
            "high_group": "c",
            "n_excluded": 1,
        }
