"""The question terms of the rate series that read a visit covariate: value,
uncertainty, ``rew:value``, the drift, and the curves over the trials since
the rule change and the visits since the patch switch.

The question models of ``visit_rate.MODELS`` have the base B6, whose history
terms are not built yet; each question's own terms are built and fitted here
on B4 (``visit_rate.on_b4``, the documented test path). The fits run on
synthetic in-visit bins (``visit_rate_simulation.synthetic_visit_rows``) with
synthetic visit covariates; every fitted number is a simulation number.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.regression.likelihoods import Poisson
from continuum_swr_replay.analysis.regression.newton import CONVERGED
from continuum_swr_replay.analysis.regression.sessions import fit_sessions
from continuum_swr_replay.analysis.regression.terms import Slope, build_design
from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr
from continuum_swr_replay.analysis.replay_models.rate import (
    visit_rate_scenarios as scenarios,
)
from continuum_swr_replay.analysis.replay_models.rate import (
    visit_rate_simulation as vs,
)
from continuum_swr_replay.analysis.replay_models.rate.visit_covariates import (
    AFTER_PATCH_SWITCH,
    AFTER_RULE_CHANGE,
    SINCE_PATCH_SWITCH,
    SINCE_RULE_CHANGE,
    UNCERTAINTY,
    VALUE,
)

CLOCKS = scenarios.PlantedClocks(
    arrival=lambda s: -1.0 * np.exp(-np.asarray(s) / 0.3),
    leaving=lambda u: -0.5 * np.exp(-((np.asarray(u) / 0.2) ** 2)),
)
LOG_RATIO = float(np.log(1.5))
NEUTRAL = vr.VisitRateSettings(fit_by="animal", first_segment="neutral")
FROM_START = vr.VisitRateSettings(fit_by="animal", first_segment="from_session_start")
QUESTIONS = (
    "Q-value",
    "Q-surprise",
    "Q-drift",
    "Q-uncertainty",
    "Q-uncertainty-drift",
    "Q-rule-change",
    "Q-patch-switch",
)
KEYS = [("rat", "20200101", e) for e in ("02_r1", "04_r2", "06_r3")]


def _with_covariates(rows: pd.DataFrame, seed: int, missing=()) -> pd.DataFrame:
    """Synthetic visit covariates, one value per visit: value and
    uncertainty uniform, a rule change every 40 visits (the first block
    before any change), a patch kept for a geometric number of visits; the
    visits of ``missing`` have no qvals row."""
    rng = np.random.default_rng(seed)
    visit = rows["well_visit_id"].to_numpy(dtype=int)
    n = int(visit.max()) + 1
    value = rng.uniform(0.2, 0.8, n)
    uncert = rng.uniform(0.01, 0.08, n)
    since_rule = (np.arange(n) % 40).astype(float)
    after_rule = (np.arange(n) >= 40).astype(float)
    entry = np.r_[True, rng.random(n - 1) < 0.15]
    start = np.maximum.accumulate(np.where(entry, np.arange(n), 0))
    since_patch = (np.arange(n) - start).astype(float)
    after_patch = (start > 0).astype(float)
    reason = np.full(n, None, dtype=object)
    for m in missing:
        value[m] = uncert[m] = since_rule[m] = after_rule[m] = np.nan
        reason[m] = "session_final_visit"
    return rows.assign(
        **{
            VALUE: value[visit],
            UNCERTAINTY: uncert[visit],
            SINCE_RULE_CHANGE: since_rule[visit],
            AFTER_RULE_CHANGE: after_rule[visit],
            SINCE_PATCH_SWITCH: since_patch[visit],
            AFTER_PATCH_SWITCH: after_patch[visit],
            "qvals_missing_reason": reason[visit],
        }
    )


def _cohort(effect=None, *, n_visits=100, total=3000.0, seed=0, missing=()) -> dict:
    """Three sessions whose counts are drawn from the clocks, a reward ratio
    of 1.5 and ``effect(rows)`` (a log rate added to every bin)."""
    rng = np.random.default_rng(seed)
    cohort = {}
    for i, key in enumerate(KEYS):
        rows = vs.synthetic_visit_rows(key, n_visits=n_visits, seed=seed + i, bin_s=0.1)
        rows = _with_covariates(rows, seed + 10 + i, missing)
        expected = scenarios.constant_ratio(
            rows, CLOCKS, log_ratio=LOG_RATIO, total=total
        ).expected
        if effect is not None:
            expected = expected * np.exp(effect(rows))
        rows["count"] = rng.poisson(expected).astype(float)
        cohort[key] = vs.synthetic_cohort_rows(rows, "SWR")
    return cohort


def _coef(fit, name: str) -> tuple[float, float]:
    """A slope per raw unit of its column and its SE (``rew``: its 0/1 step)."""
    (record,) = fit.records
    assert record.status == CONVERGED
    (reading,) = vr.slope_readings(fit, name).itertuples()
    return reading.per_raw_unit, reading.se_per_raw_unit


# --- The terms and the test path -------------------------------------------------


def test_each_question_term_builds_on_b4_and_adds_its_columns():
    rows = vr.unit_rows(
        {KEYS[0]: vr.model_rows(_cohort(n_visits=60)[KEYS[0]].rows, "B4", NEUTRAL)[0]},
        vr.on_b4("Q-rule-change"),
        NEUTRAL,
    )[0][KEYS[0]]
    rows = vr.unit_rows({KEYS[0]: rows}, vr.on_b4("Q-patch-switch"), NEUTRAL)[0][
        KEYS[0]
    ]
    rows = vr.unit_rows({KEYS[0]: rows}, vr.on_b4("Q-surprise"), NEUTRAL)[0][KEYS[0]]
    b4 = list(vr.build_visit_rate_design("B4", rows, NEUTRAL).coef_names)
    names = {
        "value": [VALUE],
        "rew:value": [vr.REW_X_VALUE],
        "uncert": [UNCERTAINTY],
        "s(trial)": [vr.DRIFT_TERM],
        "s(since_rule_change)": [
            f"s({vr.LOG_COUNT[SINCE_RULE_CHANGE]}):{vr.APPLIES[SINCE_RULE_CHANGE]}=1"
        ],
        "s(since_patch_switch)": [
            f"s({vr.LOG_COUNT[SINCE_PATCH_SWITCH]}):{vr.APPLIES[SINCE_PATCH_SWITCH]}=1"
        ],
    }
    for question in QUESTIONS:
        spec = vr.on_b4(question)
        assert spec.parent == "B4" and spec.name == f"{question} on B4"
        names_of = list(vr.build_visit_rate_design(spec, rows, NEUTRAL).coef_names)
        assert names_of[: len(b4)] == b4
        added = names_of[len(b4) :]
        expected = [n for term in spec.added for n in names[term]]
        assert all(
            any(a == e or a.startswith(f"{e}.") for e in expected) for a in added
        )
        assert all(
            any(a == e or a.startswith(f"{e}.") for a in added) for e in expected
        )


def test_the_question_models_of_the_table_still_need_the_history_terms():
    for question in QUESTIONS:
        with pytest.raises(vr.NotBuiltError, match="s\\(lag, by = H_self\\)"):
            vr.model_terms(question, NEUTRAL)


@pytest.mark.parametrize("question", ["Q-rule-change", "Q-patch-switch"])
def test_a_count_curve_is_refused_until_its_first_segment_is_given(question):
    with pytest.raises(vr.UndecidedError, match="first_segment"):
        vr.model_terms(vr.on_b4(question), vr.VisitRateSettings())
    for settings in (NEUTRAL, FROM_START):
        vr.model_terms(vr.on_b4(question), settings)


def test_the_design_builder_checks_every_terms_timing(monkeypatch):
    """A term whose predictor is post-outcome is refused when it is built."""
    bad = vr.TermDefinition(
        "value",
        "a value read after the outcome",
        reads=(VALUE,),
        build=vr.TERMS["value"].build,
        timing=("rpe_postoutcome",),
    )
    monkeypatch.setitem(vr.TERMS, "value", bad)
    with pytest.raises(ValueError, match="post-outcome"):
        vr.model_terms(vr.on_b4("Q-value"), NEUTRAL)


# --- The unit step -----------------------------------------------------------------


def _unit(cohort, question, settings=NEUTRAL):
    own = {
        k: vr.model_rows(c.rows, vr.on_b4(question), settings)[0]
        for k, c in cohort.items()
    }
    return own, vr.unit_rows(own, vr.on_b4(question), settings)


def test_a_missing_value_is_the_units_mean_and_is_counted():
    cohort = _cohort(n_visits=40, missing=(39,))
    own, (rows, record) = _unit(cohort, "Q-surprise")
    pooled = pd.concat(own.values(), ignore_index=True)
    assert pooled[VALUE].isna().any()  # kept by model_rows, not dropped
    visits = pooled.drop_duplicates(["session_date", "epoch", "well_visit_id"])
    mean = visits[VALUE].mean()
    scale = record["covariate_scale"][VALUE]
    assert scale["visit_mean"] == pytest.approx(mean)
    assert scale["rew_x_value_center"] == pytest.approx(mean)
    assert scale["n_visits_known"] == len(visits) - 3
    filled = pd.concat(rows.values(), ignore_index=True)
    last = filled["well_visit_id"] == 39
    np.testing.assert_allclose(filled.loc[last, VALUE], mean)
    np.testing.assert_allclose(filled.loc[last, vr.REW_X_VALUE], 0.0)
    counts = record["neutral_filled"][VALUE]
    assert counts["visits"] == 3 and counts["bins"] == int(last.sum())
    assert counts["visits_by_reason"] == {"session_final_visit": 3}
    np.testing.assert_allclose(
        filled[vr.REW_X_VALUE], filled[vr.REWARD] * (filled[VALUE] - mean), atol=1e-12
    )


def test_a_count_curve_applies_after_the_first_change_or_from_the_start():
    cohort = _cohort(n_visits=60, missing=(59,))
    _, (neutral, record) = _unit(cohort, "Q-rule-change", NEUTRAL)
    _, (start, _) = _unit(cohort, "Q-rule-change", FROM_START)
    a, b = (pd.concat(r.values(), ignore_index=True) for r in (neutral, start))
    applies = vr.APPLIES[SINCE_RULE_CHANGE]
    before = a["well_visit_id"] < 40
    missing = a["well_visit_id"] == 59
    assert (a.loc[before | missing, applies] == 0).all()
    assert (a.loc[~before & ~missing, applies] == 1).all()
    assert (b.loc[missing, applies] == 0).all() and (
        b.loc[~missing, applies] == 1
    ).all()
    np.testing.assert_allclose(
        a[vr.LOG_COUNT[SINCE_RULE_CHANGE]],
        np.log1p(a[SINCE_RULE_CHANGE].fillna(0.0)),
    )
    filled = record["neutral_filled"][SINCE_RULE_CHANGE]
    assert filled["missing"]["visits"] == 3
    assert filled["not_applied"]["visits"] == 3 * 40 + 3


def test_the_centered_product_is_the_raw_product_reparameterized():
    """With the weak penalty off, ``rew:value`` on the centered value and on
    the raw value give the same fitted rates; ``rew``'s coefficient differs
    by the centering constant times the product's coefficient."""
    settings = vr.VisitRateSettings(fit_by="animal")
    cohort = _cohort(lambda r: 0.8 * r[vr.REWARD] * r[VALUE], n_visits=60, seed=3)
    cohort = {KEYS[0]: cohort[KEYS[0]]}
    spec = vr.on_b4("Q-surprise")
    own, (rows, record) = _unit(cohort, "Q-surprise", settings)
    center = record["covariate_scale"][VALUE]["rew_x_value_center"]
    raw = {
        k: r.assign(**{vr.REW_X_VALUE: r[vr.REWARD] * r[VALUE]})
        for k, r in rows.items()
    }
    out, sds = [], []
    for parts in (rows, raw):
        pooled = pd.concat(parts.values(), ignore_index=True)
        terms = [
            Slope(t.column, "none") if isinstance(t, Slope) else t
            for t in vr.terms_of(spec.terms, settings)
        ]
        design = build_design(terms, pooled, intercept=True, baseline=vr.BASELINE)
        (fit,) = fit_sessions(
            design,
            parts,
            Poisson(),
            model="reparameterized",
            kind="SWR",
            response=vr.RESPONSE,
            unit=vr.UNIT,
            table_sha256={},
            fit_by="animal",
            reml_terms=vr.curve_terms(terms),
        )
        beta = np.asarray(fit.coef)
        sds.append(design.standardization_record()[vr.REW_X_VALUE]["sd"])
        X, offset = design.session(pooled)
        out.append((X @ beta + offset, dict(zip(fit.coef_names, beta, strict=True))))
    np.testing.assert_allclose(out[0][0], out[1][0], rtol=0, atol=1e-5)
    # The coefficients are per SD of each design's product column.
    raw = {n: out[i][1][vr.REW_X_VALUE] / sds[i] for i, n in enumerate(("c", "r"))}
    assert raw["c"] == pytest.approx(raw["r"], rel=1e-4)
    assert out[0][1][vr.REWARD] - out[1][1][vr.REWARD] == pytest.approx(
        center * raw["c"], abs=1e-4
    )


# --- Recovery ------------------------------------------------------------------------

SLOPES = {
    "Q-value": (VALUE, lambda r: 1.0 * r[VALUE], 1.0),
    "Q-uncertainty": (UNCERTAINTY, lambda r: 10.0 * r[UNCERTAINTY], 10.0),
}


@pytest.mark.slow
@pytest.mark.parametrize("question", sorted(SLOPES))
def test_a_planted_slope_is_recovered_and_nothing_planted_is_flat(question):
    column, effect, truth = SLOPES[question]
    spec = vr.on_b4(question)
    planted = vr.fit_visit_rate(
        _cohort(effect, seed=21), model=spec, kind="SWR", settings=NEUTRAL
    )
    estimate, se = _coef(planted, column)
    assert abs(estimate - truth) < 3 * se
    null_cohort = _cohort(seed=22)
    null = vr.fit_visit_rate(null_cohort, model=spec, kind="SWR", settings=NEUTRAL)
    estimate, se = _coef(null, column)
    assert abs(estimate) < 3 * se
    # The covariate is independent of the outcome: rew does not move.
    b4 = vr.fit_visit_rate(null_cohort, model="B4", kind="SWR", settings=NEUTRAL)
    rew, rew_se = _coef(null, vr.REWARD)
    rew_b4, _ = _coef(b4, vr.REWARD)
    assert abs(rew - rew_b4) < rew_se


@pytest.mark.slow
def test_a_planted_surprise_is_recovered():
    """``log mu += 0.8 rew (value - 0.5)``: the product's coefficient is 0.8
    within three standard errors; with nothing planted it is 0."""
    spec = vr.on_b4("Q-surprise")
    planted = vr.fit_visit_rate(
        _cohort(lambda r: 0.8 * r[vr.REWARD] * (r[VALUE] - 0.5), seed=31),
        model=spec,
        kind="SWR",
        settings=NEUTRAL,
    )
    estimate, se = _coef(planted, vr.REW_X_VALUE)
    assert abs(estimate - 0.8) < 3 * se
    null = vr.fit_visit_rate(_cohort(seed=32), model=spec, kind="SWR", settings=NEUTRAL)
    estimate, se = _coef(null, vr.REW_X_VALUE)
    assert abs(estimate) < 3 * se


def _count_curve(fit, count: str, grid: np.ndarray) -> np.ndarray:
    (record,) = fit.records
    design = fit.design_of(record)
    name = f"s({vr.LOG_COUNT[count]}):{vr.APPLIES[count]}=1"
    rows = vr.curve_rows(design, name)(np.log1p(grid))
    on_fit = np.vstack([design.contrast_on(r, record.coef_names) for r in rows])
    return on_fit @ np.asarray(record.coef, dtype=float)


COUNT_QUESTIONS = {
    "Q-rule-change": (SINCE_RULE_CHANGE, AFTER_RULE_CHANGE),
    "Q-patch-switch": (SINCE_PATCH_SWITCH, AFTER_PATCH_SWITCH),
}


@pytest.mark.slow
@pytest.mark.parametrize("question", sorted(COUNT_QUESTIONS))
def test_a_planted_count_curve_is_recovered_and_nothing_planted_is_flat(question):
    """A drop of 0.6 in log rate just after the change, decaying over about
    three trials, on the visits after the session's first change: the fitted
    curve's shape is the planted one within 0.15 over 0 to 20; with nothing
    planted the curve is within 0.15 of flat; rew does not move."""
    count, after = COUNT_QUESTIONS[question]

    def planted(n):
        return -0.6 * np.exp(-np.asarray(n) / 3.0)

    def effect(rows):
        return planted(rows[count].fillna(0.0)) * (rows[after] == 1)

    spec = vr.on_b4(question)
    grid = np.arange(0.0, 21.0)
    fit = vr.fit_visit_rate(
        _cohort(effect, n_visits=120, seed=41), model=spec, kind="SWR", settings=NEUTRAL
    )
    estimate = _count_curve(fit, count, grid)
    truth = planted(grid)
    shifted = truth + np.mean(estimate - truth)
    assert np.max(np.abs(estimate - shifted)) < 0.15
    null_cohort = _cohort(n_visits=120, seed=42)
    null = vr.fit_visit_rate(null_cohort, model=spec, kind="SWR", settings=NEUTRAL)
    flat = _count_curve(null, count, grid)
    assert np.ptp(flat) < 0.15
    b4 = vr.fit_visit_rate(null_cohort, model="B4", kind="SWR", settings=NEUTRAL)
    rew, rew_se = _coef(null, vr.REWARD)
    assert abs(rew - _coef(b4, vr.REWARD)[0]) < rew_se
    (record,) = null.records
    assert count in record.cohort_counts[vr.AXIS_COUNTS]
    assert record.model_settings["first_segment"] == "neutral"
