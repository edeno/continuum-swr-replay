"""The ``read`` stage's fitted shares: the model's predicted share of each
row made into the observed shares' cells (``content.readings
.fitted_share_tables``)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.replay_models import content_cohort
from continuum_swr_replay.analysis.replay_models.content import (
    checks,
)
from continuum_swr_replay.analysis.replay_models.content import plain_shares as ps
from continuum_swr_replay.analysis.replay_models.content import (
    readings as read,
)
from tests.analysis.replay_models.content.test_plain_shares import _hand_session


def _with_recency(rows):
    """The hand session's rows with the recency columns the fit's rows
    carry: every other leaf arm is a far well's (``far_well_arm`` 1),
    visited 3 trials before (``log`` of it), the arm 2 never
    (``far_well_visited`` 0)."""
    from continuum_swr_replay.analysis.replay_models import content_cohort as cc

    far = (rows[cc.ROLE] == "other_leaf").to_numpy(dtype=float)
    visited = far * (rows[cc.ARM] != 2).to_numpy(dtype=float)
    return rows.assign(
        **{
            cc.FAR_WELL: far,
            cc.FAR_VISITED: visited,
            cc.SINCE_VISIT: far * np.log(3.0),
        }
    )


def _fitted(predicted):
    rows = _with_recency(_hand_session()).assign(
        animal="a1", session_date="20200101", epoch="02_r1"
    )
    return {("a1",): rows.assign(**{checks.PREDICTED: predicted(rows)})}


def test_the_fitted_tables_equal_the_observed_when_the_prediction_is_the_share():
    tables = read.fitted_share_tables(_fitted(lambda r: r[content_cohort.RESPONSE]))
    key = ("a1", "20200101", "02_r1")
    rows = _with_recency(_hand_session()).assign(
        animal="a1", session_date="20200101", epoch="02_r1"
    )
    assert set(tables) == {
        "fitted_shares",
        "fitted_shares_by_second",
        "fitted_recency_shares",
    }
    observed = pd.concat(
        [ps.observed_shares({key: rows}, axis) for axis in (*ps.AXES, ps.LENGTH)],
        ignore_index=True,
    ).assign(fit_by="animal")
    pd.testing.assert_frame_equal(tables["fitted_shares"], observed)
    by_second = ps.observed_shares(
        {key: rows}, "arrival", width=ps.WIDE_ARRIVAL_CELL_S
    ).assign(fit_by="animal")
    pd.testing.assert_frame_equal(tables["fitted_shares_by_second"], by_second)


def test_a_known_prediction_gives_its_share_per_arm():
    tables = read.fitted_share_tables(_fitted(lambda r: np.full(len(r), 1 / 9)))
    for name in ("fitted_shares", "fitted_shares_by_second"):
        table = tables[name]
        per_arm = table[[f"share_per_arm_{c}" for c in ps.ARM_CLASSES]].to_numpy()
        np.testing.assert_allclose(per_arm[np.isfinite(per_arm)], 1 / 9)
    recency = tables["fitted_recency_shares"]
    np.testing.assert_allclose(recency["share"].dropna(), 1 / 9)
    assert read.fitted_share_tables({}) == {}


def test_the_fitted_recency_shares_are_the_recency_cells_of_the_prediction():
    """``fitted_recency_shares``: ``plain_shares.observed_recency_shares`` of
    the fit's rows with the predicted share in place of the observed one
    (the same cells, rows and minimum), ``fit_by`` "animal"; with the
    prediction the observed share, the observed table."""

    key = ("a1", "20200101", "02_r1")
    rows = _with_recency(_hand_session()).assign(
        animal="a1", session_date="20200101", epoch="02_r1"
    )
    observed = ps.observed_recency_shares({key: rows}).assign(fit_by="animal")
    assert observed["rows"].sum() > 0
    same = read.fitted_share_tables(_fitted(lambda r: r[content_cohort.RESPONSE]))
    pd.testing.assert_frame_equal(same["fitted_recency_shares"], observed)
    half = read.fitted_share_tables(_fitted(lambda r: 0.5 * r[content_cohort.RESPONSE]))
    expected = ps.observed_recency_shares(
        {key: rows.assign(**{checks.PREDICTED: 0.5 * rows[content_cohort.RESPONSE]})},
        share=checks.PREDICTED,
    ).assign(fit_by="animal")
    pd.testing.assert_frame_equal(half["fitted_recency_shares"], expected)
