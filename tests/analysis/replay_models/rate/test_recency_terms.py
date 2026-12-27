"""The recency terms of the rate series (``Q-recency``): the curve over the
trials since the visited well's visit before the present one, on the wells
visited before, and the level of a well not visited before.

The fits run on synthetic in-visit bins
(``tests/support/_visit_rate_cohorts``), whose first six visits of a session are
each at a well not visited before. Every fitted number here is a simulation
number.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.regression.likelihoods import Poisson
from continuum_swr_replay.analysis.regression.newton import CONVERGED
from continuum_swr_replay.analysis.replay_models import series_form as sf
from continuum_swr_replay.analysis.replay_models.rate import checks
from continuum_swr_replay.analysis.replay_models.rate import comparison as rc
from continuum_swr_replay.analysis.replay_models.rate import fit as rate_fit
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.analysis.replay_models.rate import simulation as sr
from continuum_swr_replay.analysis.replay_models.rate import summaries as vst
from continuum_swr_replay.analysis.replay_models.visit_covariates import (
    SINCE_WELL_VISIT,
    VISITED_BEFORE,
)
from tests.support._visit_rate_cohorts import ANIMAL, DAY, KEYS, planted_cohort

SPEC = rate_models.on_b4("Q-recency")
LOG, NEVER = rate_models.LOG_SINCE_WELL_VISIT, rate_models.NEVER_VISITED
TERM = rate_models.RECENCY_TERM


def _curve(trials) -> np.ndarray:
    """The planted curve: a rise of 0.8 over about ten trials."""
    return 0.8 * (1.0 - np.exp(-(np.asarray(trials, dtype=float) - 1.0) / 10.0))


def _effect(rows: pd.DataFrame, never: float = 0.5) -> np.ndarray:
    visited = rows[VISITED_BEFORE].to_numpy(dtype=float)
    return visited * _curve(rows[SINCE_WELL_VISIT]) + (1.0 - visited) * never


def _cohort(effect=None, *, seed=5, n_visits=100, prepare=None, keys=KEYS) -> dict:
    return planted_cohort(
        keys,
        n_visits=n_visits,
        total=3000.0,
        seed=seed,
        effect=effect,
        covariates={"first_switch": 3},
        prepare=prepare,
        bin_s=0.1,
    )


def _unit(cohort: dict, spec=SPEC) -> dict:
    own = {k: rate_fit.model_rows(c.rows, spec, ANIMAL)[0] for k, c in cohort.items()}
    return rate_fit.unit_rows(own, spec, ANIMAL)[0]


def _fit(cohort: dict, settings=ANIMAL, spec=SPEC, **kwargs):
    return rate_fit.fit_visit_rate(
        cohort, model=spec, kind="SWR", settings=settings, **kwargs
    )


@pytest.fixture(scope="module")
def planted():
    """A cohort with the curve and the level planted, and its fit."""
    cohort = _cohort(_effect)
    return cohort, _fit(cohort)


# --- The columns and the design ------------------------------------------------------


def test_the_columns_by_hand_with_the_count_clipped():
    rows = pd.DataFrame(
        {
            SINCE_WELL_VISIT: [2.0, 3.0, 200.0, 350.0, 7.0],
            VISITED_BEFORE: [1.0, 1.0, 1.0, 1.0, 0.0],
        }
    )
    out = rate_models.recency_columns(rows)
    np.testing.assert_allclose(np.exp(out[LOG]), [2.0, 3.0, 200.0, 200.0, 7.0])
    np.testing.assert_array_equal(out[NEVER], [0.0, 0.0, 0.0, 0.0, 1.0])
    # a model without the terms has no such column
    plain, _ = rate_fit.model_rows(_cohort()[KEYS[0]].rows, "B4", ANIMAL)
    assert LOG not in plain and NEVER not in plain


def test_the_curve_is_zero_at_a_well_not_visited_before_and_sums_to_zero_elsewhere():
    pooled = pd.concat(_unit(_cohort()).values(), ignore_index=True)
    design = rate_models.build_visit_rate_design(SPEC, pooled, ANIMAL)
    (term,) = [t for t in design.terms if t.name == TERM]
    columns = design.build(pooled).X[:, term.columns]
    visited = pooled[VISITED_BEFORE].to_numpy() == 1
    assert visited.any() and (~visited).any()
    assert not columns[~visited].any()
    assert np.abs(columns[visited]).max() > 0.1
    np.testing.assert_allclose(columns[visited].sum(axis=0), 0.0, atol=1e-8)
    # the stand-in of a well not visited before moves no column
    moved = pooled.assign(**{LOG: np.where(visited, pooled[LOG], 1.0)})
    np.testing.assert_array_equal(design.build(moved).X, design.build(pooled).X)
    never = design.build(pooled).X[:, design.coef_names.index(NEVER)]
    np.testing.assert_array_equal(never, (~visited).astype(float))


def test_the_joint_model_and_its_variants_have_both_terms_before_the_switch():
    joint = rate_models.MODELS["joint"].terms
    at = joint.index(rate_models.PATCH_SWITCH_KEY)
    both = (rate_models.RECENCY_KEY, rate_models.NEVER_KEY)
    assert joint[at - 2 : at] == both
    for name, spec in rate_models.VARIANTS.items():
        assert set(both) <= set(spec.terms), name
    for name in ("Q-patch-switch", "Q-first-visit"):
        assert not set(both) & set(rate_models.MODELS[name].terms)


def test_a_unit_with_no_well_visited_before_leaves_the_curve_out():
    """A unit whose every visit is the first to its well has no row to center
    the curve on; it is left out, with the reason."""
    cohort = _cohort(
        n_visits=30,
        keys=KEYS[:1],
        prepare=lambda r, i, g: r.assign(**{VISITED_BEFORE: 0.0}),
    )
    fit = _fit(cohort)
    (record,) = fit.records
    assert record.status == CONVERGED
    assert record.model_settings["terms_left_out"] == {
        rate_models.RECENCY_KEY: "the unit has no row of a well visited before"
    }
    curve = vst.recency_curves(fit, seed=0)
    assert curve["estimate"].isna().all()
    assert curve["why_no_value"].str.contains("no row of a well visited before").all()


def test_a_unit_with_every_well_visited_before_has_the_curve_and_no_level():
    """No visit is the first to its well (its rows are not analyzed): the
    support rule leaves the level out, with the reason, and the curve stays."""
    cohort = _cohort(
        n_visits=60,
        keys=KEYS[:1],
        prepare=lambda r, i, g: r.assign(**{VISITED_BEFORE: 1.0}),
    )
    fit = _fit(cohort)
    (record,) = fit.records
    assert record.status == CONVERGED
    assert record.left_out[NEVER] == "support"
    (value,) = vst.unit_estimands(fit, NEVER).itertuples()
    assert np.isnan(value.estimate)
    assert value.why_no_value == f"coefficient left out: support: {NEVER}"
    assert vst.recency_curves(fit, seed=0)["estimate"].notna().all()


# --- Recovery --------------------------------------------------------------------------


def test_the_planted_curve_and_level_are_recovered(planted):
    """The curve against its mean over the rows of a well visited before, and
    the level against that same mean."""
    cohort, fit = planted
    (record,) = fit.records
    assert record.status == CONVERGED
    rows = pd.concat([c.rows for c in cohort.values()])
    visited = rows[VISITED_BEFORE] == 1
    mean = _curve(rows.loc[visited, SINCE_WELL_VISIT]).mean()
    curve = vst.recency_curves(fit, seed=0)
    assert tuple(curve["point"]) == tuple(map(float, sf.RECENCY_GRID))
    data = curve[curve["point"].between(2, 45)]  # the synthetic counts: 2 to 60
    truth = _curve(data["point"]) - mean
    assert np.max(np.abs(data["estimate"] - truth)) < 0.12
    assert ((data["low"] <= truth) & (truth <= data["high"])).all()
    assert (data["low"].iloc[-1] > 0) and (data["high"].iloc[0] < 0)  # not flat
    (value,) = vst.unit_estimands(fit, NEVER).itertuples()
    assert abs(value.estimate - (0.5 - mean)) < 3 * value.se
    assert abs(value.estimate - 0.5) > 3 * value.se  # not the level against 0


def test_with_nothing_planted_the_curve_and_the_level_are_flat():
    fit = _fit(_cohort(seed=6))
    curve = vst.recency_curves(fit, seed=0)
    assert ((curve["low"] <= 0) & (0 <= curve["high"])).all()
    (value,) = vst.unit_estimands(fit, NEVER).itertuples()
    assert abs(value.estimate) < 3 * value.se


# --- The counts, the residuals and the held-out rows ---------------------------------


def test_the_counts_along_the_curve_are_of_the_wells_visited_before(planted):
    cohort, fit = planted
    (record,) = fit.records
    counted = record.cohort_counts["axis_counts"][SINCE_WELL_VISIT]
    points, edges = sf.recency_grid_cells()
    assert counted["grid"] == points.tolist()
    rows = pd.concat([c.rows for c in cohort.values()])
    visited = rows[VISITED_BEFORE] == 1
    assert counted["bins_not_applied"] == int((~visited).sum()) > 0
    expected = np.histogram(rows.loc[visited, SINCE_WELL_VISIT], edges)[0]
    np.testing.assert_array_equal(
        np.sum(list(counted["bins"].values()), axis=0), expected
    )
    curve = vst.recency_curves(fit, seed=0)
    np.testing.assert_array_equal(curve.filter(like="bins_").sum(axis=1), expected)


def test_the_residual_axis_has_the_curves_cells_and_one_of_the_wells_not_visited():
    """In a model without the terms the planted effect is seen on the axis;
    a well not visited before is in its own cell, not in that of its
    stand-in."""
    cohort = _cohort(_effect, n_visits=60)
    fit = _fit(cohort, spec=rate_models.MODELS["B4"])
    table = checks.series_checks(fit, cohort).residuals
    axis = table[table["axis"] == SINCE_WELL_VISIT].set_index("cell")
    assert not axis["in_model"].any() and (axis["bins_in_no_cell"] == 0).all()
    rows = pd.concat([c.rows for c in cohort.values()])
    never = rows[VISITED_BEFORE] == 0
    assert axis.loc["never_visited", "bins"] == int(never.sum()) > 0
    assert axis["bins"].sum() == len(rows)
    grid = axis.drop(index="never_visited")
    ratio = np.log(grid["observed"] / grid["expected"])
    assert (
        ratio[grid["point"] <= 3].mean()
        < -0.2
        < 0.1
        < ratio[grid["point"] >= 23].mean()
    )
    with_terms = checks.residual_axes(
        checks.fitted_bins(fit, cohort)[("rat",)], {rate_models.RECENCY_KEY}, ANIMAL
    )
    assert [a.in_model for a in with_terms if a.name == SINCE_WELL_VISIT] == [True]


def test_held_out_rows_read_the_training_fits_centering():
    """A held-out row's score is the same alone and with the others: the
    curve is centered on the training rows, not on the held-out ones, whose
    own mean of it is not 0."""
    cohort = _cohort(_effect, n_visits=60)
    held = {k: c.rows[rate_models.UNIT] % 5 == 0 for k, c in cohort.items()}
    train = {
        k: dataclasses.replace(c, rows=c.rows.loc[~held[k]]) for k, c in cohort.items()
    }
    fit = _fit(train)
    (record,) = fit.records
    design, key = fit.design_of(record), KEYS[0]
    rows = cohort[key].rows.loc[held[key]].reset_index(drop=True)
    prepared = rc.heldout_rows(rows, SPEC, ANIMAL, record)
    (term,) = [t for t in design.terms if t.name == TERM]
    visited = prepared[VISITED_BEFORE].to_numpy() == 1
    columns = design.build(prepared).X[:, term.columns]
    assert np.abs(columns[visited].mean(axis=0)).max() > 1e-3
    assert not columns[~visited].any() and (~visited).any()

    def score(part):
        return rc.score_rows(
            design, record, part, key, Poisson(), rate_models.RESPONSE
        )[0]

    whole = score(prepared)
    some = (prepared[rate_models.UNIT] == 10).to_numpy()
    alone = score(rc.heldout_rows(rows.loc[some], SPEC, ANIMAL, record))
    np.testing.assert_allclose(alone, whole[some], rtol=1e-12)


def test_the_held_out_readings_are_alone_and_adjusted():
    named = {c.name: c for c in rc.COMPARISONS}
    assert named["Q-recency against B7"].reading == "alone"
    assert named["joint against joint without Q-recency"].reading == "adjusted"
    assert rc.LEFT_OUT["Q-recency"] == (rate_models.RECENCY_KEY, rate_models.NEVER_KEY)
    # the switch's readings do not drop the recency, nor the reverse
    assert rate_models.RECENCY_KEY in rc.DROP_ONE["Q-patch-switch"].terms
    assert rate_models.PATCH_SWITCH_KEY in rc.DROP_ONE["Q-recency"].terms


# --- The simulated response's truths -------------------------------------------------


def _truth(name: str) -> tuple[pd.DataFrame, dict]:
    """The truth table of a scenario on three sessions of two days, whose days
    differ in their counts, and the rows."""
    keys = [KEYS[0], KEYS[1], ("rat", "20200102", "02_r1")]

    def longer(rows, i, rng):
        if i < 2:
            return rows
        return rows.assign(**{SINCE_WELL_VISIT: rows[SINCE_WELL_VISIT] + 30.0})

    rows = {
        k: c.rows for k, c in _cohort(keys=keys, n_visits=40, prepare=longer).items()
    }
    scales = sr.scales_of(rows)
    truth = sr.truth_table(
        rows,
        sr.SCENARIOS[name],
        scales,
        animal="j16",
        fit_bys=["animal", "day"],
        settings=ANIMAL,
    )
    return truth[truth["kind"] == "SWR"], rows


@pytest.mark.parametrize(
    "scenario", ["alone_recency", "alone_never_visited", "all_planted"]
)
def test_the_truths_at_the_animal_and_at_each_day(scenario):
    truth, rows = _truth(scenario)
    planted = sr.SCENARIOS[scenario].planted
    of = sr.EFFECTS[rate_models.RECENCY_KEY]
    level = sr.MODERATE_LOG_RATIO if rate_models.NEVER_KEY in planted else 0.0
    means = {}
    for (fit_by, day), part in truth.groupby(["fit_by", "session_date"]):
        own = pd.concat([r for k, r in rows.items() if day in ("", k[1])])
        trials = own.loc[own[VISITED_BEFORE] == 1, SINCE_WELL_VISIT]
        curve = part[part["reading"] == "recency_curves"]
        mean = means[fit_by, day] = float(of(trials).mean())
        if rate_models.RECENCY_KEY not in planted:
            mean = 0.0
            assert (curve["truth"] == 0).all()
        else:
            np.testing.assert_allclose(curve["truth"], of(curve["point"]) - mean)
        (value,) = part.loc[part["name"] == NEVER, "truth"]
        assert value == pytest.approx(level - mean)
    assert len(means) == 3 and len({round(m, 6) for m in means.values()}) == 3


def test_the_draw_plants_the_curve_on_the_visited_wells_and_the_level_on_the_others():
    rows = _cohort(n_visits=40)[KEYS[0]].rows
    scales = sr.scales_of({KEYS[0]: rows})
    visited = rows[VISITED_BEFORE].to_numpy() == 1
    curve = sr.planted_log_ratio(rows, sr.SCENARIOS["alone_recency"], scales)
    level = sr.planted_log_ratio(rows, sr.SCENARIOS["alone_never_visited"], scales)
    of = sr.EFFECTS[rate_models.RECENCY_KEY]
    np.testing.assert_allclose(curve[visited], of(rows.loc[visited, SINCE_WELL_VISIT]))
    assert not curve[~visited].any() and curve[visited].min() > 0
    np.testing.assert_allclose(level, np.where(visited, 0.0, sr.MODERATE_LOG_RATIO))
    # flat beyond the model's range, as the clipped count is
    np.testing.assert_array_equal(of([200.0]), of([900.0]))


# --- What the recency takes from the switch -------------------------------------------


def test_a_recency_effect_alone_is_not_read_as_a_step_on_the_first_visit():
    """The first visit after a switch is at a well not visited for long. With
    the recency's effect planted and no step, the model with the step alone
    reads one, and the model with the recency's terms beside it does not."""

    def long_on_the_first_visit(rows, i, rng):
        first = rate_models.first_visit(rows) == 1
        trials = rows[SINCE_WELL_VISIT].to_numpy()
        # 3 inside a stay; the drawn count, at least 12, on the first visit
        return rows.assign(
            **{SINCE_WELL_VISIT: np.where(first, np.maximum(trials, 12.0), 3.0)}
        )

    cohort = _cohort(_effect, seed=8, prepare=long_on_the_first_visit)
    b4 = rate_models.MODELS["B4"].terms
    readings = {}
    for name, added in (
        ("step", (rate_models.FIRST_VISIT_KEY,)),
        (
            "both",
            (*rate_models.MODELS["Q-recency"].terms[-2:], rate_models.FIRST_VISIT_KEY),
        ),
    ):
        spec = rate_models.SeriesModel(name, "question", name, (*b4, *added), "B4")
        (readings[name],) = vst.unit_estimands(
            _fit(cohort, spec=spec), rate_models.FIRST_VISIT
        ).itertuples()
    assert readings["step"].estimate > 0.4
    assert readings["step"].estimate > 5 * readings["step"].se
    assert abs(readings["both"].estimate) < 3 * readings["both"].se


def test_a_days_fit_holds_the_animals_stiffness_of_the_curve(planted):
    cohort, animal = planted
    days = _fit(cohort, settings=DAY, animal_fit=animal)
    (record,), (from_animal,) = days.records, animal.records
    assert record.status == CONVERGED
    assert record.log_penalty[TERM]["log_penalty"] == pytest.approx(
        from_animal.log_penalty[TERM]["log_penalty"]
    )
