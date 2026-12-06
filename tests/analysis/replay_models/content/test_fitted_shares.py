"""The ``read`` stage's fitted shares: the model's predicted share of each
row made into the observed shares' cells (``content_series_readings
.fitted_share_tables``)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.replay_models.content import (
    content_series_checks as checks,
)
from continuum_swr_replay.analysis.replay_models.content import (
    content_series_readings as read,
)
from continuum_swr_replay.analysis.replay_models.content import plain_shares as ps
from tests.analysis.replay_models.content.test_plain_shares import _hand_session


def _with_recency(rows):
    """The hand session's rows with the recency columns the fit's rows
    carry: every other leaf arm is another well arm (``oth`` 1), visited 3
    trials before (``log`` of it), the arm 2 never."""
    from continuum_swr_replay.analysis.replay_models import content_cohort as cc
    from continuum_swr_replay.analysis.replay_models.content import (
        content_series as cs,
    )

    oth = (rows[cs.ROLE] == "other_leaf").to_numpy(dtype=float)
    never = oth * (rows[cs.ARM] == 2).to_numpy(dtype=float)
    return rows.assign(
        **{cc.OTH: oth, cc.NEVER_X_OTH: never, cs.SINCE_VISIT: oth * np.log(3.0)}
    )


def _fitted(predicted):
    rows = _with_recency(_hand_session()).assign(
        animal="a1", session_date="20200101", epoch="02_r1"
    )
    return {("a1",): rows.assign(**{checks.PREDICTED: predicted(rows)})}


def test_the_fitted_tables_equal_the_observed_when_the_prediction_is_the_share():
    from continuum_swr_replay.analysis.replay_models.content import (
        content_series as cs,
    )

    tables = read.fitted_share_tables(_fitted(lambda r: r[cs.RESPONSE]))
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
    from continuum_swr_replay.analysis.replay_models.content import (
        content_series as cs,
    )

    key = ("a1", "20200101", "02_r1")
    rows = _with_recency(_hand_session()).assign(
        animal="a1", session_date="20200101", epoch="02_r1"
    )
    observed = ps.observed_recency_shares({key: rows}).assign(fit_by="animal")
    assert observed["rows"].sum() > 0
    same = read.fitted_share_tables(_fitted(lambda r: r[cs.RESPONSE]))
    pd.testing.assert_frame_equal(same["fitted_recency_shares"], observed)
    half = read.fitted_share_tables(_fitted(lambda r: 0.5 * r[cs.RESPONSE]))
    expected = ps.observed_recency_shares(
        {key: rows.assign(**{checks.PREDICTED: 0.5 * rows[cs.RESPONSE]})},
        share=checks.PREDICTED,
    ).assign(fit_by="animal")
    pd.testing.assert_frame_equal(half["fitted_recency_shares"], expected)
