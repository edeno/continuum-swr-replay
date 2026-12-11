"""Tests for the restriction decoders' models, contrasts and per-category sums."""

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_evidence import restriction_contrasts as rc
from tests.support._restriction_tables import restriction_contrasts


def _table() -> pd.DataFrame:
    """Five bins; two-sided scores are the filter scores plus 10."""
    table = pd.DataFrame(
        {
            "none": [-1.0, -2.0, -3.0, -1.0, -5.0],
            "swr": [-1.5, -1.0, -2.0, -1.0, -5.0],
            "full": [-0.5, -1.0, -2.0, -0.5, -4.0],
            "in_swr": [False, True, True, False, False],
        }
    )
    for model in rc.MODELS:
        table[f"{model}_two_sided"] = table[model] + 10.0
    return table


LABELS = ["outside", "inside", "inside", "outside", "moving"]


def test_restriction_sums_by_hand():
    sums = rc.restriction_sums(_table(), LABELS)
    assert sums.loc["inside"].to_dict() == {
        "n_bins": 2,
        "none": -5.0,
        "swr": -3.0,
        "full": -3.0,
        "none_two_sided": 15.0,
        "swr_two_sided": 17.0,
        "full_two_sided": 17.0,
    }
    assert sums.loc["outside", "full"] == -1.0
    assert sums.loc["moving", "n_bins"] == 1
    # with every bin labeled, the categories add up to the all-bin sums
    total = _table()[sums.columns[1:]].sum()
    pd.testing.assert_series_equal(sums.sum()[1:], total, check_names=False)
    assert sums["n_bins"].sum() == 5


def test_an_unlabeled_bin_is_in_no_category():
    sums = rc.restriction_sums(_table(), ["outside", None, "inside", np.nan, "moving"])
    assert sums["n_bins"].to_dict() == {"inside": 1, "moving": 1, "outside": 1}
    assert sums.loc["inside", "none"] == -3.0


def test_a_labeled_bin_with_a_score_that_is_not_finite_raises():
    table = _table()
    table.loc[1, "swr"] = np.nan
    table.loc[3, "full_two_sided"] = -np.inf
    with pytest.raises(ValueError, match="'swr': 1, 'full_two_sided': 1"):
        rc.restriction_sums(table, LABELS)
    # an unlabeled bin's score is not summed, so it may be anything
    sums = rc.restriction_sums(table, ["outside", None, "inside", None, "moving"])
    assert sums.loc["inside", "swr"] == -2.0


def test_restriction_contrasts_by_hand():
    sums = rc.restriction_sums(_table(), LABELS)
    inside = restriction_contrasts(sums, ["inside"], bin_s=0.5)
    assert inside["n_bins"] == 2 and inside["seconds"] == 1.0
    assert inside["swr_minus_none"] == 2.0
    assert inside["swr_minus_none_per_s"] == 2.0
    assert inside["full_minus_swr"] == 0.0
    assert inside["swr_minus_none_two_sided"] == 2.0
    immobile = restriction_contrasts(sums, ["inside", "outside"], bin_s=0.5)
    assert immobile["seconds"] == 2.0
    assert immobile["swr_minus_none"] == 1.5
    assert immobile["full_minus_swr"] == 1.5
    assert immobile["full_minus_none"] == 3.0
    assert immobile["full_minus_none_per_s"] == 1.5
    assert immobile["full_minus_swr_two_sided"] == 1.5
    # moving is its own category, not part of the immobile result
    moving = restriction_contrasts(sums, ["moving"], bin_s=0.5)
    assert moving["full_minus_none"] == 1.0 and moving["full_minus_swr"] == 1.0


def test_share_outside_swr_by_hand():
    """full - none is 2 nats inside (bins 1, 2) and 1 outside (bins 0, 3)."""
    sums = rc.restriction_sums(_table(), LABELS)
    share = rc.share_outside_swr(sums, "inside", "outside")
    assert share == {
        "share_outside_swr": pytest.approx(1 / 3),
        "share_outside_swr_two_sided": pytest.approx(1 / 3),
    }
    # the moving bin's gain is in neither category
    assert rc.share_outside_swr(sums, "inside", "moving")["share_outside_swr"] == (
        pytest.approx(1 / 3)
    )
    assert rc.share_outside_swr(sums, "excluded", "outside")["share_outside_swr"] == 1


def test_the_share_is_nan_without_a_full_model_gain():
    table = _table()
    table["full"] = table["none"]
    table["full_two_sided"] = table["none_two_sided"]
    sums = rc.restriction_sums(table, LABELS)
    share = rc.share_outside_swr(sums, "inside", "outside")
    assert np.isnan(share["share_outside_swr"])
    assert np.isnan(share["share_outside_swr_two_sided"])
    empty = restriction_contrasts(sums, ["excluded"], bin_s=0.002)
    assert empty["n_bins"] == 0
    assert np.isnan(empty["full_minus_none_per_s"])


def test_score_columns_and_the_models_a_table_holds():
    assert (
        rc.score_columns(rc.MODELS)
        == rc.SCORE_COLUMNS
        == (
            "none",
            "swr",
            "full",
            "none_two_sided",
            "swr_two_sided",
            "full_two_sided",
        )
    )
    assert rc.score_columns(rc.ALL_MODELS)[3:5] == ("swr_allowed", "none_two_sided")
    canonical = _table().columns
    assert rc.table_models(canonical) == rc.MODELS
    assert rc.table_contrasts(canonical) == rc.CONTRASTS
    four = [*canonical, "swr_allowed", "swr_allowed_two_sided"]
    assert rc.table_models(four) == rc.ALL_MODELS
    assert rc.table_score_columns(four) == rc.score_columns(rc.ALL_MODELS)
    assert rc.table_contrasts(four) == rc.ALL_CONTRASTS
    # one family of the fourth model is not the model
    assert rc.table_models([*canonical, "swr_allowed"]) == rc.MODELS


def test_restriction_sums_carry_a_fourth_model():
    table = _table()
    table["swr_allowed"] = [-1.0, -1.0, -2.0, -1.0, -5.0]
    table["swr_allowed_two_sided"] = table["swr_allowed"] + 10.0
    sums = rc.restriction_sums(table, LABELS)
    assert list(sums.columns) == ["n_bins", *rc.score_columns(rc.ALL_MODELS)]
    assert sums.loc["inside", "swr_allowed"] == -3.0
    assert sums.loc["outside", "swr_allowed_two_sided"] == 18.0
    # the canonical table's sums are unchanged
    assert list(rc.restriction_sums(_table(), LABELS).columns) == [
        "n_bins",
        *rc.SCORE_COLUMNS,
    ]
