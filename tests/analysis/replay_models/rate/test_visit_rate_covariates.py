"""The question terms of the rate series that read a visit covariate: value,
uncertainty, ``rew:value``, the drift, and the curves over the trials since
the rule change and the visits since the patch switch.

Each question's own terms are fitted and tested here on B4
(``visit_rate.on_b4``, a lighter test path: the simulation engine's bins have
no event times, so they cannot carry the history terms of the base B6); every
model of the table, the joint model among them, is built on B6 on bins whose
events are drawn forward (``tests/support/_event_history_simulation.py``).
The fits run on synthetic in-visit bins
(``visit_rate_simulation.synthetic_visit_rows``) with synthetic visit
covariates; every fitted number is a simulation number.
"""

from __future__ import annotations

import dataclasses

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
from continuum_swr_replay.analysis.replay_models.rate.visit_rate_statistics import (
    SCALES,
    axis_count_table,
    count_effect_curves,
    drift_curves,
    lag_curves,
    unit_estimands,
)
from tests.support._event_history_simulation import (
    simulate_session,
    simulated_cohort,
)

CLOCKS = scenarios.PlantedClocks(
    arrival=lambda s: -1.0 * np.exp(-np.asarray(s) / 0.3),
    leaving=lambda u: -0.5 * np.exp(-((np.asarray(u) / 0.2) ** 2)),
)
LOG_RATIO = float(np.log(1.5))
NEUTRAL = vr.VisitRateSettings(fit_by="animal")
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


def _with_covariates(
    rows: pd.DataFrame,
    seed: int,
    missing=(),
    first_switch: int = 0,
    value_from_length: bool = False,
) -> pd.DataFrame:
    """Synthetic visit covariates, one value per visit: value and
    uncertainty uniform (or the value rising with the visit's length), a rule
    change every 40 visits (the first block before any change), a patch kept
    for a geometric number of visits (none before ``first_switch``); the
    visits of ``missing`` have no qvals row, their true value kept in
    ``true_value``."""
    rng = np.random.default_rng(seed)
    visit = rows["well_visit_id"].to_numpy(dtype=int)
    n = int(visit.max()) + 1
    value = rng.uniform(0.2, 0.8, n)
    if value_from_length:
        first = rows.drop_duplicates("well_visit_id")
        length = (first[vr.ARRIVAL] + first[vr.LEAVING]).to_numpy()
        rank = np.argsort(np.argsort(length)) / max(n - 1, 1)
        value = 0.2 + 0.6 * rank
    true_value = value.copy()
    uncert = rng.uniform(0.01, 0.08, n)
    since_rule = (np.arange(n) % 40).astype(float)
    after_rule = (np.arange(n) >= 40).astype(float)
    entry = np.r_[True, rng.random(n - 1) < 0.15]
    entry[1 : max(first_switch, 1)] = False
    if first_switch:
        entry[first_switch] = True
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
            "true_value": true_value[visit],
        }
    )


def _cohort(
    effect=None,
    *,
    n_visits=100,
    total=3000.0,
    seed=0,
    missing=(),
    keys=KEYS,
    **covariates,
) -> dict:
    """Sessions whose counts are drawn from the clocks, a reward ratio of 1.5
    and ``effect(rows)`` (a log rate added to every bin)."""
    rng = np.random.default_rng(seed)
    cohort = {}
    for i, key in enumerate(keys):
        rows = vs.synthetic_visit_rows(key, n_visits=n_visits, seed=seed + i, bin_s=0.1)
        rows = _with_covariates(rows, seed + 10 + i, missing, **covariates)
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
            vr.APPLIES[SINCE_RULE_CHANGE],
            f"s({vr.LOG_COUNT[SINCE_RULE_CHANGE]}):{vr.APPLIES[SINCE_RULE_CHANGE]}=1",
        ],
        "s(since_patch_switch)": [
            vr.APPLIES[SINCE_PATCH_SWITCH],
            f"s({vr.LOG_COUNT[SINCE_PATCH_SWITCH]}):{vr.APPLIES[SINCE_PATCH_SWITCH]}=1",
        ],
    }
    for question in QUESTIONS:
        spec = vr.on_b4(question)
        assert spec.parent == "B4" and spec.name == f"{question} on B4"
        names_of = list(vr.build_visit_rate_design(spec, rows, NEUTRAL).coef_names)
        assert names_of[: len(b4)] == b4
        added = names_of[len(b4) :]
        expected = [n for term in spec.added(vr.MODELS) for n in names[term]]
        assert all(
            any(a == e or a.startswith(f"{e}.") for e in expected) for a in added
        )
        assert all(
            any(a == e or a.startswith(f"{e}.") for a in added) for e in expected
        )


def _history_cohort(n_visits: int = 60, seed: int = 5) -> dict:
    """Two sessions whose events are drawn forward (so the bins have past
    events, through the real cohort step), with synthetic visit covariates."""
    sessions = [
        simulate_session(key, n_visits=n_visits, seed=seed + i)
        for i, key in enumerate(KEYS[:2])
    ]
    return {
        key: dataclasses.replace(
            rows, rows=_with_covariates(rows.rows, seed + 10 + i, first_switch=3)
        )
        for i, (key, rows) in enumerate(simulated_cohort(sessions, "SWR").items())
    }


def _unit_design(cohort: dict, model: str):
    own = {k: vr.model_rows(c.rows, model, NEUTRAL)[0] for k, c in cohort.items()}
    rows = pd.concat(list(vr.unit_rows(own, model, NEUTRAL)[0].values()))
    return vr.build_visit_rate_design(model, rows.reset_index(drop=True), NEUTRAL)


def test_every_model_of_the_table_builds_on_a_synthetic_unit():
    """Every model of the table builds its design on one unit's rows. Each
    question's model is the base's columns and its own; the joint model is
    the base's columns and every question term's, each once."""
    cohort = _history_cohort()
    names = {model: list(_unit_design(cohort, model).coef_names) for model in vr.MODELS}
    base = names[vr.BASE]
    for model, spec in vr.MODELS.items():
        if spec.layer == "base":
            continue
        assert names[model][: len(base)] == base, model
    joint = names["joint"][len(base) :]
    assert len(joint) == len(set(joint))
    added = []
    for model, spec in vr.MODELS.items():
        if spec.layer == "question" and spec.parent == vr.BASE:
            added += [n for n in names[model][len(base) :] if n not in added]
    assert sorted(joint) == sorted(added)


@pytest.mark.slow
def test_the_joint_model_fits_on_a_small_synthetic_cohort():
    """One joint fit at the animal converges, and its record names every
    term of the model. Nothing is planted on a question's term (the events
    are drawn with a constant rate and no history): every read coefficient
    (``rew``, ``value``, ``rew:value``, ``uncert`` and the two levels after a
    change) is within 3 SE of 0."""
    fit = vr.fit_visit_rate(
        _history_cohort(n_visits=80), model="joint", kind="SWR", settings=NEUTRAL
    )
    (record,) = fit.records
    assert record.status == CONVERGED and not record.no_fit
    assert record.model_settings["terms"] == list(vr.MODELS["joint"].terms)
    assert not record.model_settings["terms_left_out"]
    curves = vr.curve_terms(vr.model_terms("joint", NEUTRAL))
    assert set(curves) <= set(record.log_penalty)
    read = (vr.REWARD, VALUE, vr.REW_X_VALUE, UNCERTAINTY, *vr.APPLIES.values())
    for column in read:
        j = record.coef_names.index(column)
        b, se = record.coef[j], np.sqrt(record.vcov[j][j])
        assert np.isfinite(se) and abs(b) < 3 * se, (column, b, se)


@pytest.mark.parametrize("question", ["Q-rule-change", "Q-patch-switch"])
def test_a_count_curve_builds_with_the_default_settings(question):
    """The lead's decision (2026-11-29): the curve applies only after a real
    change; there is no setting to give."""
    vr.model_terms(vr.on_b4(question), vr.VisitRateSettings())
    assert not hasattr(vr, "UNDECIDED")
    assert "first_segment" not in vr.VisitRateSettings.__dataclass_fields__


def test_the_design_builder_checks_what_a_term_builds(monkeypatch):
    """A term whose built column is post-outcome is refused when it is built,
    whatever its definition says it reads."""
    bad = vr.TermDefinition(
        "value",
        "a value read after the outcome",
        reads=(VALUE,),
        build=lambda settings: [Slope("rpe_postoutcome", settings.weak_log_penalty)],
    )
    monkeypatch.setitem(vr.TERMS, "value", bad)
    with pytest.raises(ValueError, match="post-outcome"):
        vr.model_terms(vr.on_b4("Q-value"), NEUTRAL)


def test_a_built_column_the_catalog_does_not_know_is_refused(monkeypatch):
    bad = vr.TermDefinition(
        "uncert",
        "a column with no timing class",
        reads=(UNCERTAINTY,),
        build=lambda settings: [Slope("unclassified_column", "none")],
    )
    monkeypatch.setitem(vr.TERMS, "uncert", bad)
    with pytest.raises(ValueError, match="unclassified"):
        vr.model_terms(vr.on_b4("Q-uncertainty"), NEUTRAL)


def test_every_built_terms_columns_map_to_a_timing_class():
    """Every column a built term reads is cataloged, or derived by the
    explicit map ``DERIVED_TIMING`` from cataloged columns."""
    from continuum_swr_replay.analysis.replay_models.covariate_timing import (
        KNOWN_ATOMS,
    )

    for key, definition in vr.TERMS.items():
        if definition.build is None:
            continue
        atoms = vr.timing_atoms(definition.build(NEUTRAL))
        assert set(atoms) <= KNOWN_ATOMS, key
    for column, atoms in vr.DERIVED_TIMING.items():
        assert set(atoms) <= KNOWN_ATOMS, column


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
    by_reason = record["neutral_filled"][VALUE]["by_reason"]["session_final_visit"]
    assert by_reason["bins"] == int(last.sum())
    assert by_reason["at_risk_s"] == pytest.approx(filled.loc[last, vr.EXPOSURE].sum())
    np.testing.assert_allclose(filled.loc[last, VALUE], mean)
    np.testing.assert_allclose(filled.loc[last, vr.REW_X_VALUE], 0.0)
    counts = record["neutral_filled"][VALUE]
    assert counts["visits"] == 3 and counts["bins"] == int(last.sum())
    assert set(counts["by_reason"]) == {"session_final_visit"}
    np.testing.assert_allclose(
        filled[vr.REW_X_VALUE], filled[vr.REWARD] * (filled[VALUE] - mean), atol=1e-12
    )


def test_a_count_curve_applies_after_the_first_change_only():
    cohort = _cohort(n_visits=60, missing=(59,))
    _, (neutral, record) = _unit(cohort, "Q-rule-change", NEUTRAL)
    a = pd.concat(neutral.values(), ignore_index=True)
    applies = vr.APPLIES[SINCE_RULE_CHANGE]
    before = a["well_visit_id"] < 40
    missing = a["well_visit_id"] == 59
    assert (a.loc[before | missing, applies] == 0).all()
    assert (a.loc[~before & ~missing, applies] == 1).all()
    np.testing.assert_allclose(
        a[vr.LOG_COUNT[SINCE_RULE_CHANGE]],
        np.log1p(a[SINCE_RULE_CHANGE].fillna(0.0)),
    )
    filled = record["neutral_filled"][SINCE_RULE_CHANGE]
    assert filled["missing"]["visits"] == 3
    assert filled["not_applied"]["visits"] == 3 * 40 + 3
    assert filled["missing"]["by_reason"]["session_final_visit"]["visits"] == 3
    assert filled["missing"]["by_reason"]["session_final_visit"]["bins"] == int(
        missing.sum()
    )


def test_a_count_term_is_a_level_and_a_curve():
    """A 0/1 slope on the rows after the first change (with the weak penalty)
    comes before the curve."""
    for question, count in (
        ("Q-rule-change", SINCE_RULE_CHANGE),
        ("Q-patch-switch", SINCE_PATCH_SWITCH),
    ):
        neutral = vr.model_terms(vr.on_b4(question), NEUTRAL)
        level = [
            t for t in neutral if isinstance(t, Slope) and t.column == vr.APPLIES[count]
        ]
        assert len(level) == 1 and level[0].penalty == NEUTRAL.weak_log_penalty
        smooths = [t for t in neutral if getattr(t, "by", None) is not None]
        assert any(t.by.column == vr.APPLIES[count] for t in smooths)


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


def _count_effect(fit, count: str) -> pd.DataFrame:
    (record,) = fit.records
    assert record.status == CONVERGED
    return count_effect_curves(fit, count, seed=0)


COUNT_QUESTIONS = {
    "Q-rule-change": (SINCE_RULE_CHANGE, AFTER_RULE_CHANGE, {}),
    "Q-patch-switch": (SINCE_PATCH_SWITCH, AFTER_PATCH_SWITCH, {"first_switch": 40}),
}


def _planted(n):
    """A lasting step of 0.4 after the change, less a dip of 0.6 that fades
    over about three trials."""
    return 0.4 - 0.6 * np.exp(-np.asarray(n, dtype=float) / 3.0)


@pytest.mark.slow
@pytest.mark.parametrize("question", sorted(COUNT_QUESTIONS))
def test_a_planted_count_effect_is_recovered_and_nothing_planted_is_flat(question):
    """On the visits after the session's first change (or
    switch, 40 visits into each session): the total effect (level plus curve)
    is the planted one within 0.15 over 0 to 20, its level included; with
    nothing planted it is within 0.15 of 0; rew does not move."""
    count, after, kwargs = COUNT_QUESTIONS[question]

    def effect(rows):
        return _planted(rows[count].fillna(0.0)) * (rows[after] == 1)

    spec = vr.on_b4(question)
    fit = vr.fit_visit_rate(
        _cohort(effect, n_visits=120, seed=41, **kwargs),
        model=spec,
        kind="SWR",
        settings=NEUTRAL,
    )
    curve = _count_effect(fit, count)
    near = curve[curve[count] <= 20]
    assert np.max(np.abs(near["estimate"] - _planted(near[count]))) < 0.15
    null_cohort = _cohort(n_visits=120, seed=42, **kwargs)
    null = vr.fit_visit_rate(null_cohort, model=spec, kind="SWR", settings=NEUTRAL)
    flat = _count_effect(null, count)
    assert np.max(np.abs(flat.loc[flat[count] <= 20, "estimate"])) < 0.15
    b4 = vr.fit_visit_rate(null_cohort, model="B4", kind="SWR", settings=NEUTRAL)
    rew, rew_se = _coef(null, vr.REWARD)
    assert abs(rew - _coef(b4, vr.REWARD)[0]) < rew_se
    (record,) = null.records
    assert count in record.cohort_counts[vr.AXIS_COUNTS]


@pytest.mark.slow
def test_a_lasting_step_after_the_change_is_the_level():
    """A constant +0.5 on every visit after the first rule change: the level
    is 0.5 within three standard errors and the total effect is flat at it."""
    count = SINCE_RULE_CHANGE
    fit = vr.fit_visit_rate(
        _cohort(lambda r: 0.5 * (r[AFTER_RULE_CHANGE] == 1), n_visits=120, seed=41),
        model=vr.on_b4("Q-rule-change"),
        kind="SWR",
        settings=NEUTRAL,
    )
    curve = _count_effect(fit, count)
    level, level_se = curve["level"].iloc[0], curve["level_se"].iloc[0]
    assert abs(level - 0.5) < 3 * level_se
    near = curve[curve[count] <= 20]
    assert np.max(np.abs(near["estimate"] - 0.5)) < 0.15


@pytest.mark.slow
def test_a_value_slope_is_recovered_with_missing_visits():
    """A planted value slope of 1 with a sixth of the visits missing their
    value (their true values drawn like the others'): filled at the unit's
    mean the slope is recovered; filled at 0 it would not be."""
    missing = tuple(range(0, 100, 6))
    cohort = _cohort(lambda r: 1.0 * r["true_value"], seed=51, missing=missing)
    fit = vr.fit_visit_rate(
        cohort, model=vr.on_b4("Q-value"), kind="SWR", settings=NEUTRAL
    )
    estimate, se = _coef(fit, VALUE)
    assert abs(estimate - 1.0) < 3 * se
    (record,) = fit.records
    assert record.cohort_counts["neutral_filled"][VALUE]["visits"] == 3 * len(missing)


@pytest.mark.slow
def test_rew_is_the_reward_effect_at_the_units_mean_visit_value():
    """Planted ``rew (log 1.5 + 1.5 (value - the unit's mean over visits))``
    with the value rising with the visit's length (so the mean over bins is
    above the mean over visits): rew's coefficient is log 1.5 within three
    standard errors; an independent covariate (uncertainty) does not move
    it."""
    keys = KEYS
    cohort = _cohort(n_visits=100, seed=61, value_from_length=True)
    visits = pd.concat([c.rows for c in cohort.values()]).drop_duplicates(
        ["epoch", "well_visit_id"]
    )
    center = visits[VALUE].mean()
    bins_mean = pd.concat([c.rows for c in cohort.values()])[VALUE].mean()
    assert bins_mean - center > 0.05
    planted = _cohort(
        lambda r: 1.5 * r[vr.REWARD] * (r[VALUE] - center),
        n_visits=100,
        seed=61,
        value_from_length=True,
        keys=keys,
    )
    fit = vr.fit_visit_rate(
        planted, model=vr.on_b4("Q-surprise"), kind="SWR", settings=NEUTRAL
    )
    rew, rew_se = _coef(fit, vr.REWARD)
    assert abs(rew - LOG_RATIO) < 3 * rew_se
    product, se = _coef(fit, vr.REW_X_VALUE)
    assert abs(product - 1.5) < 3 * se


@pytest.mark.slow
def test_an_independent_covariate_does_not_move_rew_in_q_surprise():
    """With nothing planted on value, Q-surprise's rew is B4's within one SE."""
    cohort = _cohort(seed=71)
    surprise = vr.fit_visit_rate(
        cohort, model=vr.on_b4("Q-surprise"), kind="SWR", settings=NEUTRAL
    )
    b4 = vr.fit_visit_rate(cohort, model="B4", kind="SWR", settings=NEUTRAL)
    rew, rew_se = _coef(surprise, vr.REWARD)
    assert abs(rew - _coef(b4, vr.REWARD)[0]) < rew_se


def _drift(trial):
    """A slow drift over the session: the log rate rises by 0.8 over 100
    visits."""
    return 0.8 * (np.asarray(trial, dtype=float) / 100.0 - 0.5)


def _drifting_cohort(uncertainty_slope: float, seed: int) -> dict:
    """Three sessions of 100 visits with the planted :func:`_drift` and, per
    unit of uncertainty, ``uncertainty_slope``; each visit's uncertainty rises
    with its visit index (0.01 to 0.06 over the session) plus a uniform part
    (0 to 0.03), so it is correlated with the drift."""

    def uncertain(rows, seed):
        rng = np.random.default_rng(seed + 100)
        trial = rows.drop_duplicates("well_visit_id")[vr.TRIAL].to_numpy(dtype=float)
        visit_uncert = 0.01 + 0.05 * trial / 100.0 + rng.uniform(0.0, 0.03, trial.size)
        visit = rows["well_visit_id"].to_numpy(dtype=int)
        return rows.assign(**{UNCERTAINTY: visit_uncert[visit]})

    rng = np.random.default_rng(seed)
    cohort = {}
    for i, key in enumerate(KEYS):
        rows = vs.synthetic_visit_rows(key, n_visits=100, seed=seed + i, bin_s=0.1)
        rows = uncertain(_with_covariates(rows, seed + 10 + i), seed + i)
        expected = scenarios.constant_ratio(
            rows, CLOCKS, log_ratio=LOG_RATIO, total=3000.0
        ).expected * np.exp(
            _drift(rows[vr.TRIAL]) + uncertainty_slope * rows[UNCERTAINTY]
        )
        rows["count"] = rng.poisson(expected).astype(float)
        cohort[key] = vs.synthetic_cohort_rows(rows, "SWR")
    return cohort


@pytest.mark.slow
@pytest.mark.parametrize("truth", [0.0, 10.0])
def test_a_drift_correlated_with_uncertainty_biases_it_without_the_drift(truth):
    """A slow drift over the session (:func:`_drift`) with an uncertainty that
    rises over the session, and an uncertainty slope of ``truth`` (0: none).
    Q-uncertainty, without the drift, reads the drift as uncertainty: its
    slope is more than 3 SE from the truth. Q-uncertainty-drift, with the
    drift's curve, reads the truth within 3 SE. Measured (simulation, per raw
    unit, estimate (SE); Q-uncertainty, then Q-uncertainty-drift): truth 0,
    seed 101: 12.2 (0.66), -0.78 (1.27); truth 10: 22.2 (0.52), 11.8 (0.97).
    Seeds 102 to 104 gave the same picture (Q-uncertainty 10.9 to 12.4 with
    truth 0 and 21.0 to 21.5 with truth 10; Q-uncertainty-drift within 1.8 SE
    of the truth in all six)."""
    cohort = _drifting_cohort(truth, seed=101)
    without = vr.fit_visit_rate(
        cohort, model=vr.on_b4("Q-uncertainty"), kind="SWR", settings=NEUTRAL
    )
    with_drift = vr.fit_visit_rate(
        cohort, model=vr.on_b4("Q-uncertainty-drift"), kind="SWR", settings=NEUTRAL
    )
    biased, biased_se = _coef(without, UNCERTAINTY)
    estimate, se = _coef(with_drift, UNCERTAINTY)
    assert abs(estimate - truth) < 3 * se
    assert biased - truth > 3 * biased_se


# --- Units that cannot be fitted, the readings of a slope -------------------------


def test_a_unit_that_cannot_be_fitted_for_a_term_gets_a_reason():
    """Two animals; the second's value is the same on every visit: it gets a
    record with no fit and the reason, and the first is fitted."""
    keys = [("rat", "20200101", "02_r1"), ("mouse", "20200101", "02_r1")]
    cohort = _cohort(n_visits=40, seed=81, keys=keys)
    other = cohort[keys[1]]
    cohort[keys[1]] = vs.synthetic_cohort_rows(other.rows.assign(**{VALUE: 0.5}), "SWR")
    fit = vr.fit_visit_rate(
        cohort, model=vr.on_b4("Q-value"), kind="SWR", settings=NEUTRAL
    )
    by_animal = {r.animal: r for r in fit.records}
    assert by_animal["rat"].status == CONVERGED and not by_animal["rat"].no_fit
    assert by_animal["mouse"].no_fit.startswith("constant_covariate")
    assert fit.design_of(by_animal["mouse"]) is None
    readings = vr.slope_readings(fit, VALUE).set_index("animal")
    assert np.isnan(readings.loc["mouse", "per_raw_unit"])
    assert np.isfinite(readings.loc["rat", "per_raw_unit"])


def test_the_readings_of_a_slope_by_hand():
    """per raw unit = the fitted coefficient / the SD over the unit's bins;
    per visit SD = per raw unit x the SD over the unit's visits; the product
    has no visit SD."""
    cohort = _cohort(n_visits=40, seed=91, keys=KEYS[:1])
    fit = vr.fit_visit_rate(
        cohort, model=vr.on_b4("Q-surprise"), kind="SWR", settings=NEUTRAL
    )
    (record,) = fit.records
    rows = cohort[KEYS[0]].rows
    bins_sd = rows[VALUE].std(ddof=0)
    visit_sd = rows.drop_duplicates("well_visit_id")[VALUE].std(ddof=0)
    (value,) = vr.slope_readings(fit, VALUE).itertuples()
    j = record.coef_names.index(VALUE)
    assert value.bin_sd == pytest.approx(bins_sd)
    assert value.visit_sd == pytest.approx(visit_sd)
    assert value.per_raw_unit == pytest.approx(record.coef[j] / bins_sd)
    assert value.per_visit_sd == pytest.approx(record.coef[j] / bins_sd * visit_sd)
    (product,) = vr.slope_readings(fit, vr.REW_X_VALUE).itertuples()
    assert np.isnan(product.visit_sd) and np.isnan(product.per_visit_sd)


def test_a_slope_is_read_on_each_scale():
    """The value of Q-value in each unit on each scale is the slope of
    ``slope_readings`` on that scale, with its standard error (simulation)."""
    fit = vr.fit_visit_rate(
        _cohort(seed=61), model=vr.on_b4("Q-value"), kind="SWR", settings=NEUTRAL
    )
    readings = vr.slope_readings(fit, VALUE).iloc[0]
    for scale in SCALES:
        (row,) = unit_estimands(fit, VALUE, scale=scale).itertuples()
        assert row.estimand_id == VALUE and row.scale == scale
        assert row.estimate == pytest.approx(readings[scale], rel=1e-10)
        assert row.se == pytest.approx(readings[f"se_{scale}"], rel=1e-10)
    (rew,) = unit_estimands(fit, scale="per_visit_sd").itertuples()
    assert np.isnan(rew.estimate)  # rew is on the bin clock: no visit SD
    with pytest.raises(ValueError, match="no coefficient of uncert"):
        unit_estimands(fit, UNCERTAINTY)
    with pytest.raises(ValueError, match="scale"):
        unit_estimands(fit, VALUE, scale="per_day")


@pytest.mark.parametrize(
    ("question", "read", "axis", "point"),
    [
        ("Q-history", lambda fit: lag_curves(fit, seed=0), vr.LAG_TERM, "lag"),
        ("Q-drift", lambda fit: drift_curves(fit, seed=0), vr.TRIAL, "point"),
        (
            "Q-rule-change",
            lambda fit: count_effect_curves(fit, SINCE_RULE_CHANGE, seed=0),
            SINCE_RULE_CHANGE,
            SINCE_RULE_CHANGE,
        ),
    ],
)
def test_the_lag_drift_and_count_curves_carry_their_counts(question, read, axis, point):
    """Each point of the curve carries the visits, bins and at-risk seconds
    of its cell in each state, as the count table has them, and the curve
    has a value in the unit (simulation). Nothing is planted on the curve's
    covariate: its simultaneous band holds zero at every point."""
    fit = vr.fit_visit_rate(
        _cohort(seed=62), model=vr.on_b4(question), kind="SWR", settings=NEUTRAL
    )
    curves = read(fit)
    assert curves["estimate"].notna().all() and curves["term"].notna().all()
    assert ((curves["low"] <= 0) & (curves["high"] >= 0)).all(), curves[
        ["estimate", "low", "high"]
    ]
    counts = axis_count_table(fit)
    counts = counts[counts["axis"] == axis]
    for state, of_state in counts.groupby("state"):
        for measure in ("visits", "bins", "at_risk_s"):
            np.testing.assert_allclose(
                curves[f"{measure}_{state}"],
                of_state.set_index("point").loc[curves[point], measure],
            )


def test_a_continuous_slope_without_its_sd_is_refused(monkeypatch):
    """Only a 0/1 column has SD 1 by rule: a continuous slope whose SD is not
    in the design's standardization record is an error, on every scale but
    the fitted one, and in ``slope_readings``."""
    fit = vr.fit_visit_rate(
        _cohort(seed=61), model=vr.on_b4("Q-value"), kind="SWR", settings=NEUTRAL
    )
    design = next(iter(fit.designs.values()))
    monkeypatch.setattr(type(design), "standardization_record", lambda self: {})
    with pytest.raises(ValueError, match="no SD"):
        unit_estimands(fit, VALUE, scale="per_raw_unit")
    with pytest.raises(ValueError, match="no SD"):
        vr.slope_readings(fit, VALUE)
    (rew,) = unit_estimands(fit, scale="per_raw_unit").itertuples()
    assert np.isfinite(rew.estimate)
    assert np.isfinite(vr.slope_readings(fit, vr.REWARD)["per_raw_unit"].iloc[0])
