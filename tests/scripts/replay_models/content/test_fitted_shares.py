"""The ``read`` stage's fitted shares: the model's predicted share of each
row made into the observed shares' cells (``read_content_series
.fitted_share_tables``)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.replay_models.content import (
    content_series_checks as checks,
)
from continuum_swr_replay.analysis.replay_models.content import plain_shares as ps
from scripts.replay_models.content import read_content_series as read
from tests.analysis.replay_models.content.test_plain_shares import _hand_session


def _fitted(predicted):
    rows = _hand_session().assign(animal="a1", session_date="20200101", epoch="02_r1")
    return {("a1",): rows.assign(**{checks.PREDICTED: predicted(rows)})}


def test_the_fitted_tables_equal_the_observed_when_the_prediction_is_the_share():
    from continuum_swr_replay.analysis.replay_models.content import (
        content_series as cs,
    )

    tables = read.fitted_share_tables(_fitted(lambda r: r[cs.RESPONSE]))
    key = ("a1", "20200101", "02_r1")
    rows = _hand_session().assign(animal="a1", session_date="20200101", epoch="02_r1")
    assert set(tables) == {"fitted_shares", "fitted_shares_by_second"}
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
    for table in tables.values():
        per_arm = table[[f"share_per_arm_{c}" for c in ps.ARM_CLASSES]].to_numpy()
        np.testing.assert_allclose(per_arm[np.isfinite(per_arm)], 1 / 9)
    assert read.fitted_share_tables({}) == {}
