"""What the fitter does with the arrival curve's basis functions past a unit's
last row: simulated visits of at most 20 s fitted on the 0 to 60 s basis
(``series_form.CLOCK_BASES``; many recording days have no visit longer than
20 s).

Pinned (a simulation of 2026-12-06): no column is left out (a smooth has no
support counts; the support rule leaves no basis function out), the
second-order penalty alone identifies the coefficients there, every unit's
fit converges, at the animal (REML) and at a day (holding the animal's
penalty). Past the last row the curve is the straight line of the penalty's
null space on the log axis, continuing the slope it has at the last row, and
its band widens with the distance from the last row. The figures draw the
arrival clock to 8 s (``series_form.DRAWN_CLOCK_ENDS_S``).
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from continuum_swr_replay.analysis.replay_models import series_form as sf
from continuum_swr_replay.analysis.replay_models.rate import fit as rate_fit
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.analysis.replay_models.rate import summaries as vst
from tests.support._visit_rate_cohorts import planted_cohort

KEYS = [
    ("rat", "20200101", "02_r1"),
    ("rat", "20200101", "04_r2"),
    ("rat", "20200102", "02_r1"),
]
LAST_S = 20.0


@pytest.fixture(scope="module")
def cohort() -> dict:
    planted = planted_cohort(
        KEYS,
        n_visits=40,
        total=6000.0,
        seed=5,
        covariates={},
        bin_s=0.1,
        length_s=(1.5, LAST_S),
    )
    return {
        key: dataclasses.replace(c, rows=c.rows.drop(columns="true_value"))
        for key, c in planted.items()
    }


@pytest.mark.parametrize("fit_by", ["animal", "day"])
def test_a_curve_with_no_row_past_20_s_on_the_60_s_basis(cohort, fit_by):
    last = max(c.rows[sf.ARRIVAL].max() for c in cohort.values())
    assert last < LAST_S
    settings = rate_models.VisitRateSettings(fit_by=fit_by)
    assert sf.clock_basis(sf.ARRIVAL, settings) == (0.0, 60.0, 51)
    fit = rate_fit.fit_visit_rate(
        cohort, model="B1", kind="SWR", settings=settings, collinearity=False
    )
    assert {r.status for r in fit.records} == {"converged"}
    for record in fit.records:
        assert record.left_out == {}
        assert np.isfinite(record.coef).all()
        assert np.isfinite(record.vcov).all()
    curves = vst.clock_curves(fit, seed=0)
    curves = curves[curves["axis"] == sf.ARRIVAL]
    for _, curve in curves.groupby(["animal", "session_date"], sort=False):
        point = curve["point"].to_numpy()
        estimate = curve["estimate"].to_numpy()
        width = (curve["high"] - curve["low"]).to_numpy()
        assert np.isfinite(estimate).all() and np.isfinite(width).all()
        # the unit's own last row, at or before the cohort's
        past = point > last
        assert past.sum() >= 5
        on_axis = settings.axis(point[past])
        slope = np.diff(estimate[past]) / np.diff(on_axis)
        np.testing.assert_allclose(slope, slope[0], rtol=0, atol=1e-4)
        assert (np.diff(width[past]) > 0).all()
        assert width[-1] > 3 * width[~past][-1]
