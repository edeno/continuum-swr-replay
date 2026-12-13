"""The held-out gain of SWR less No SWR (``series_comparison.gain_summary``):
each unit's SWR gain less its No SWR gain, summarized over the animals by the
rule of each kind's gain, checked by hand on a table of two animals."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from continuum_swr_replay.analysis.replay_models import series_comparison as sc
from continuum_swr_replay.analysis.replay_models.declared_tests import DIFFERENCE
from continuum_swr_replay.analysis.replay_models.series_readings import NO_ROW_OF_A_KIND

COLUMNS = sc.GainColumns(
    same=("n_events",),
    gain=(("n_events", float),),
    summary=(("n_events", float),),
    not_common=("n_not_common", "n_train_not_common"),
    no_gain_kinds=sc.NO_GAIN_KINDS,
)
NO_ROW = "n_without_value_no_row_of_a_kind"


def _gain(animal: str, kind: str, gain: float, why: str = "") -> dict:
    """One animal unit's gain of the comparison ``B1 against B0``."""
    return {
        "fit_by": "animal",
        "kind": kind,
        "n_folds": 5,
        "block_visits": 5,
        "penalties": "reml",
        "comparison": "B1 against B0",
        "reading": "step",
        "question_model": "B1",
        "question": "q",
        "model": "B1",
        "against": "B0",
        "animal": animal,
        "session_date": "",
        "epoch": "",
        "gain_per_event": gain,
        "why_no_gain": why,
        "n_events": 10.0,
        "n_session_folds": 5,
        "n_session_folds_with_gain": 0 if why else 5,
        "n_session_folds_without_gain": 5 if why else 0,
        "n_not_common": 0,
        "n_train_not_common": 0,
    }


def _summary(rows: list[dict]) -> pd.DataFrame:
    return sc.gain_summary(pd.DataFrame(rows), COLUMNS, n_draws=0, seed=0)


def test_the_difference_is_the_mean_over_animals_of_each_animals_difference():
    # a1: 0.30 - 0.10 = 0.20; a2: 0.05 - 0.15 = -0.10
    summary = _summary(
        [
            _gain("a1", "SWR", 0.30),
            _gain("a1", "No SWR", 0.10),
            _gain("a2", "SWR", 0.05),
            _gain("a2", "No SWR", 0.15),
        ]
    )
    assert sorted(summary["kind"]) == sorted(["SWR", "No SWR", DIFFERENCE])
    row = summary.set_index("kind").loc[DIFFERENCE]
    # the mean of the animals' differences, with the t interval on A - 1 = 1
    # degree of freedom: 0.05 +/- t(0.975, 1) * SD / sqrt(2)
    half = stats.t.ppf(0.975, 1) * np.std([0.20, -0.10], ddof=1) / np.sqrt(2)
    assert row["estimate"] == pytest.approx(0.05)
    assert row["low"] == pytest.approx(0.05 - half)
    assert row["high"] == pytest.approx(0.05 + half)
    assert row["n_animals"] == 2
    assert row["n_animals_positive"] == 1
    assert row["n_units_without_value"] == 0
    assert row[NO_ROW] == 0
    # the same rule as a kind's: SWR's mean 0.175, its own t interval
    swr = summary.set_index("kind").loc["SWR"]
    half_swr = stats.t.ppf(0.975, 1) * np.std([0.30, 0.05], ddof=1) / np.sqrt(2)
    assert swr["estimate"] == pytest.approx(0.175)
    assert swr["high"] == pytest.approx(0.175 + half_swr)
    assert swr[NO_ROW] == 0
    # no count is summed for the difference
    assert np.isnan(row["n_events"])


def test_a_unit_without_a_difference_is_counted_with_its_reason():
    summary = _summary(
        [
            _gain("a1", "SWR", 0.30),
            _gain("a1", "No SWR", 0.10),
            _gain("a2", "SWR", 0.05),
            _gain("a2", "No SWR", 0.15),
            # a3 has no row of No SWR; a4 has no SWR gain
            _gain("a3", "SWR", 0.40),
            _gain("a4", "SWR", np.nan, why=sc.NOT_SCORED),
            _gain("a4", "No SWR", 0.20),
        ]
    )
    row = summary.set_index("kind").loc[DIFFERENCE]
    assert row["estimate"] == pytest.approx(0.05)
    assert row["n_animals"] == 2
    assert row["n_units_without_value"] == 2
    assert row[NO_ROW] == 1
    assert row["n_without_value_not_scored"] == 1


def test_a_table_of_another_kind_has_no_difference():
    """The mPFC series' gains are of one kind ("mPFC cell"): no row and no
    column is added."""
    summary = _summary([_gain("a1", "mPFC cell", 0.3), _gain("a2", "mPFC cell", 0.1)])
    assert list(summary["kind"]) == ["mPFC cell"]
    assert NO_ROW not in summary


def test_kind_difference_gains_pairs_each_unit_by_hand():
    """Each animal's SWR gain less its No SWR gain, one row per unit that a
    kind has, with the reason of a unit without a difference."""
    differences = sc.kind_difference_gains(
        pd.DataFrame(
            [
                _gain("a2", "SWR", 0.05),
                _gain("a2", "No SWR", 0.15),
                _gain("a1", "SWR", 0.30),
                _gain("a1", "No SWR", 0.10),
                _gain("a3", "SWR", 0.40),  # no row of No SWR
                _gain("a4", "SWR", np.nan, why=sc.NOT_SCORED),
                _gain("a4", "No SWR", 0.20),
            ]
        )
    )
    assert list(differences["animal"]) == ["a1", "a2", "a3", "a4"]
    assert set(differences["kind"]) == {DIFFERENCE}
    assert set(differences["comparison"]) == {"B1 against B0"}
    assert set(differences["fit_by"]) == {"animal"}
    assert set(differences["penalties"]) == {"reml"}
    np.testing.assert_allclose(
        differences["gain_per_event"], [0.20, -0.10, np.nan, np.nan]
    )
    assert list(differences[sc.WHY_NO_DIFFERENCE]) == [
        "",
        "",
        NO_ROW_OF_A_KIND,
        sc.NOT_SCORED,
    ]


def test_kind_difference_gains_of_another_kind_is_empty():
    differences = sc.kind_difference_gains(
        pd.DataFrame([_gain("a1", "mPFC cell", 0.3)])
    )
    assert differences.empty
    assert "gain_per_event" in differences
