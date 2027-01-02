"""The relative value of the next choice in the rate series
(``Q-relative-value``, ``joint:relative-value``): one slope, a missing one at the
unit's mean.

The fits run on synthetic in-visit bins
(``tests/support/_visit_rate_cohorts``). Every fitted number here is a
simulation number.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.regression.newton import CONVERGED
from continuum_swr_replay.analysis.replay_models.rate import comparison as rc
from continuum_swr_replay.analysis.replay_models.rate import event_kind_model as ek
from continuum_swr_replay.analysis.replay_models.rate import fit as rate_fit
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.analysis.replay_models.rate import simulation as sr
from continuum_swr_replay.analysis.replay_models.rate import summaries as vst
from continuum_swr_replay.analysis.replay_models.visit_covariates import (
    RELATIVE_VALUE,
    VALUE,
)
from tests.support._visit_rate_cohorts import ANIMAL, DAY, KEYS, planted_cohort

SPEC = rate_models.on_b4("Q-relative-value")
#: The planted slope, per unit of relative value (probability).
SLOPE = 1.5


def _effect(rows: pd.DataFrame) -> np.ndarray:
    return SLOPE * np.nan_to_num(rows[RELATIVE_VALUE].to_numpy(dtype=float))


def _cohort(effect=None, *, missing=(), seed=3, n_visits=100, keys=KEYS) -> dict:
    return planted_cohort(
        keys,
        n_visits=n_visits,
        total=3000.0,
        seed=seed,
        effect=effect,
        covariates={"first_switch": 3, "missing": missing},
        bin_s=0.1,
    )


def _rows(cohort: dict) -> dict:
    return {k: rate_fit.model_rows(c.rows, SPEC, ANIMAL)[0] for k, c in cohort.items()}


def test_it_is_a_question_beside_the_value_and_a_variant_not_in_the_joint_model():
    question = rate_models.MODELS["Q-relative-value"]
    assert question.parent == "Q-value"
    assert question.added(rate_models.MODELS) == (rate_models.RELATIVE_VALUE_KEY,)
    assert "Q-relative-value" in rate_models.SUPPLEMENTAL
    assert rate_models.RELATIVE_VALUE_KEY not in rate_models.MODELS["joint"].terms
    having = [
        name
        for name, spec in rate_models.ALL_MODELS.items()
        if rate_models.RELATIVE_VALUE_KEY in spec.terms
    ]
    assert having == ["Q-relative-value", rate_models.RELATIVE_VALUE_MODEL]
    named = {c.name: c for c in rc.COMPARISONS}
    assert named["Q-relative-value against Q-value"].reading == "alone"
    assert named["joint:relative-value against joint"].reading == "adjusted"
    assert "Q-relative-value" not in rc.LEFT_OUT  # no adjusted reading of that form
    # the kind given an event has the question, and no variant
    assert ek.KIND_MODELS["Q-relative-value"].terms == question.terms


def test_a_missing_relative_value_is_the_units_mean_counted_and_keeps_its_bins():
    cohort = _cohort(missing=(7, 40), n_visits=60)
    own = _rows(cohort)
    out, record = rate_fit.unit_rows(own, SPEC, ANIMAL)
    pooled = pd.concat(own.values(), ignore_index=True)
    filled = pd.concat(out.values(), ignore_index=True)
    assert len(filled) == sum(len(c.rows) for c in cohort.values())
    visits = pooled.drop_duplicates(["epoch", "well_visit_id"])[RELATIVE_VALUE]
    scale = record["covariate_scale"][RELATIVE_VALUE]
    assert scale["visit_mean"] == pytest.approx(visits.mean())
    assert scale["visit_sd"] == pytest.approx(visits.std(ddof=0))
    assert scale["n_visits_known"] == 3 * 58
    gone = pooled[RELATIVE_VALUE].isna().to_numpy()
    assert set(pooled.loc[gone, "well_visit_id"]) == {7, 40}
    np.testing.assert_allclose(filled.loc[gone, RELATIVE_VALUE], visits.mean())
    np.testing.assert_array_equal(
        filled.loc[~gone, RELATIVE_VALUE], pooled.loc[~gone, RELATIVE_VALUE]
    )
    counted = record["neutral_filled"][RELATIVE_VALUE]
    assert counted["visits"] == 6 and counted["bins"] == int(gone.sum())
    assert set(counted["by_reason"]) == {"session_final_visit"}


def test_held_out_rows_take_the_training_fits_mean():
    cohort = _cohort(_effect, n_visits=50, missing=(10,), keys=KEYS[:2])
    fit = rate_fit.fit_visit_rate(cohort, model=SPEC, kind="SWR", settings=ANIMAL)
    (record,) = fit.records
    held = _cohort(n_visits=30, missing=(4,), seed=9)[KEYS[0]].rows
    prepared = rc.heldout_rows(held, SPEC, ANIMAL, record)
    mean = record.model_settings["covariate_scale"][RELATIVE_VALUE]["visit_mean"]
    gone = held[RELATIVE_VALUE].isna().to_numpy()
    assert gone.any()
    np.testing.assert_allclose(prepared.loc[gone, RELATIVE_VALUE], mean)
    own = held.drop_duplicates("well_visit_id")[RELATIVE_VALUE].mean()
    assert abs(own - mean) > 0.01


def test_a_planted_slope_is_recovered_on_every_scale_and_the_value_stays_flat():
    fit = rate_fit.fit_visit_rate(
        _cohort(_effect), model=SPEC, kind="SWR", settings=ANIMAL
    )
    (record,) = fit.records
    assert record.status == CONVERGED
    read = pd.concat(
        [vst.unit_estimands(fit, RELATIVE_VALUE, scale=s) for s in vst.SCALES]
    ).set_index("scale")
    assert (read["why_no_value"] == "").all()
    raw = read.loc["per_raw_unit"]
    assert abs(raw["estimate"] - SLOPE) < 3 * raw["se"] < 0.5 * SLOPE
    sd = record.model_settings["covariate_scale"][RELATIVE_VALUE]["visit_sd"]
    assert read.loc["per_visit_sd", "estimate"] == pytest.approx(raw["estimate"] * sd)
    (value,) = vst.unit_estimands(fit, VALUE, scale="per_raw_unit").itertuples()
    assert abs(value.estimate) < 3 * value.se
    null = rate_fit.fit_visit_rate(
        _cohort(seed=4), model=SPEC, kind="SWR", settings=ANIMAL
    )
    (flat,) = vst.unit_estimands(
        null, RELATIVE_VALUE, scale="per_raw_unit"
    ).itertuples()
    assert abs(flat.estimate) < 3 * flat.se


def test_a_unit_with_no_relative_value_is_not_fitted_and_the_others_are():
    keys = [KEYS[0], ("rat", "20200102", "02_r1")]
    cohort = _cohort(n_visits=40, keys=keys)
    rows = cohort[keys[1]].rows
    rows[RELATIVE_VALUE] = np.nan
    animal = rate_fit.fit_visit_rate(cohort, model=SPEC, kind="SWR", settings=ANIMAL)
    days = rate_fit.fit_visit_rate(
        cohort, model=SPEC, kind="SWR", settings=DAY, animal_fit=animal
    )
    first, second = days.records
    assert first.kept
    assert second.no_fit == f"no_known_value: no visit of the unit has {RELATIVE_VALUE}"


@pytest.mark.parametrize("scenario", ["alone_relative_value", "all_planted"])
def test_the_truth_is_the_planted_slope_per_unit_at_the_animal_and_each_day(scenario):
    keys = [KEYS[0], KEYS[1], ("rat", "20200102", "02_r1")]
    rows = {k: c.rows for k, c in _cohort(n_visits=40, keys=keys).items()}
    planted = sr.SCENARIOS[scenario]
    scales = sr.scales_of(rows)
    truth = sr.truth_table(
        rows,
        planted,
        scales,
        animal="j16",
        fit_bys=["animal", "day"],
        settings=ANIMAL,
    )
    got = truth[(truth["name"] == RELATIVE_VALUE) & (truth["kind"] == "SWR")]
    assert sorted(got["session_date"]) == ["", "20200101", "20200102"]
    visits = pd.concat([r.drop_duplicates("well_visit_id") for r in rows.values()])
    # a supplemental term: no scenario of the joint model's terms plants it
    expected = 0.0
    if scenario == "alone_relative_value":
        expected = sr.MODERATE_LOG_RATIO / visits[RELATIVE_VALUE].std(ddof=0)
    np.testing.assert_allclose(got["truth"], expected)
    # the draw: per unit of the covariate about the animal's mean, 0 where it
    # is missing
    if expected:
        one = rows[keys[0]].copy()
        one.loc[one["well_visit_id"] == 3, RELATIVE_VALUE] = np.nan
        drawn = sr.planted_log_ratio(one, planted, scales)
        deviation = one[RELATIVE_VALUE] - visits[RELATIVE_VALUE].mean()
        np.testing.assert_allclose(drawn, expected * deviation.fillna(0.0))
