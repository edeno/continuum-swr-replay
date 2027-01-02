"""The held-out comparison of the models of the rate series.

Every fitted number here is a simulation number: the fits run on synthetic
in-visit bins (``tests/support/_visit_rate_cohorts.synthetic_visit_rows``) or on
bins whose events are drawn forward (``tests/support/_event_history_simulation.py``),
through the real cohort step, design builder and fitter.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import gammaln
from scipy.stats import binom

from continuum_swr_replay.analysis.regression.design import (
    build_design,
    copy_name,
)
from continuum_swr_replay.analysis.regression.likelihoods import Bernoulli, Poisson
from continuum_swr_replay.analysis.regression.newton import CONVERGED
from continuum_swr_replay.analysis.regression.sessions import fit_sessions
from continuum_swr_replay.analysis.regression.terms import (
    Offset,
    Slope,
)
from continuum_swr_replay.analysis.regression.units import without_value_column
from continuum_swr_replay.analysis.replay_models import series_comparison as sc
from continuum_swr_replay.analysis.replay_models import series_readings as sr
from continuum_swr_replay.analysis.replay_models.rate import (
    comparison as rc,
)
from continuum_swr_replay.analysis.replay_models.rate import fit as rate_fit
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.analysis.replay_models.visit_covariates import (
    AFTER_RULE_CHANGE,
    SINCE_PATCH_SWITCH,
    SINCE_RULE_CHANGE,
    VALUE,
)
from continuum_swr_replay.analysis.replay_models.visit_design import KIND_GIVEN_AN_EVENT
from tests.support import _visit_rate_cohorts as cohorts
from tests.support._event_history_simulation import (
    Planted,
    drawn_cohort,
    simulate_session,
    simulated_cohort,
)
from tests.support._visit_rate_cohorts import (
    ANIMAL,
    DAY,
    KEYS,
    planted_cohort,
)


def _without_true_value(cohort: dict) -> dict:
    """The cohort with no ``true_value`` column (these tests do not read
    it)."""
    return {
        key: dataclasses.replace(rows, rows=rows.rows.drop(columns="true_value"))
        for key, rows in cohort.items()
    }


def _cohort(effect=None, *, n_visits=80, total=2500.0, seed=0, missing=(), keys=KEYS):
    """Sessions of synthetic bins whose counts are drawn from the clocks, a
    reward ratio of 1.5 and ``effect(rows)`` (a log rate added to every bin),
    with visit covariates (the first patch switch at visit 3)."""
    cohort = planted_cohort(
        keys,
        n_visits=n_visits,
        total=total,
        seed=seed,
        effect=effect,
        covariates={"missing": missing, "first_switch": 3},
        bin_s=0.1,
    )
    return _without_true_value(cohort)


def _folds(cohort, heldout=None):
    return sc.session_folds(cohort, heldout or rc.HeldoutSettings(), rc.RATE)


# --- The score -------------------------------------------------------------------


def test_the_pointwise_log_likelihood_by_hand():
    y = np.array([0.0, 1.0, 2.0])
    eta = np.array([0.0, np.log(2.0), -1.0])
    exposure = np.array([1.0, 0.5, 2.0])
    mu = np.array([1.0, 1.0, 2.0 * np.exp(-1.0)])
    expected = y * np.log(mu) - mu - gammaln(y + 1)
    got = Poisson().log_likelihood(y, eta, np.log(exposure))
    np.testing.assert_allclose(got, expected, rtol=1e-12)
    # Three bins by hand: -1, log 1 - 1, 2 log(2 / e) - 2 / e - log 2.
    np.testing.assert_allclose(
        got.sum(),
        -1.0 - 1.0 + 2.0 * (np.log(2.0) - 1.0) - 2.0 * np.exp(-1.0) - np.log(2.0),
        rtol=1e-12,
    )
    p = 1.0 / (1.0 + np.exp(-eta))
    yb = np.array([0.0, 1.0, 1.0])
    np.testing.assert_allclose(
        Bernoulli().log_likelihood(yb, eta, None),
        yb * np.log(p) + (1 - yb) * np.log1p(-p),
        rtol=1e-12,
    )


def test_a_held_out_row_is_scored_with_the_training_design_by_hand():
    """One slope, one session: the held-out linear predictor is the fitted
    intercept plus the slope times the covariate over the TRAINING rows' SD,
    and the offset."""
    rng = np.random.default_rng(3)
    key = ("rat", "20200101", "02_r1")
    x = rng.uniform(0.0, 3.0, 400)
    rows = pd.DataFrame(
        {
            "x": x,
            "exposure": 0.1,
            "count": rng.poisson(0.1 * np.exp(0.5 + 0.4 * x)).astype(float),
            "visit": np.arange(400) // 10,
        }
    )
    train, test = rows.iloc[:300], rows.iloc[300:].assign(x=lambda r: r["x"] + 5.0)
    design = build_design(
        [Offset("exposure"), Slope("x", "none")], train, intercept=True
    )
    (record,) = fit_sessions(
        design,
        {key: train},
        Poisson(),
        model="m",
        kind="SWR",
        response="count",
        unit="visit",
        table_sha256={},
    )
    assert record.status == CONVERGED
    b0, b1 = record.coef
    sd = float(np.std(train["x"], ddof=0))
    eta = b0 + b1 * test["x"].to_numpy() / sd
    y = test["count"].to_numpy()
    mu = 0.1 * np.exp(eta)
    expected = y * np.log(mu) - mu - gammaln(y + 1)
    scored, reason = rc.score_rows(design, record, test, key, Poisson(), "count")
    assert reason == ""
    np.testing.assert_allclose(scored, expected, rtol=1e-10)


# --- The folds -------------------------------------------------------------------


def _visit_fold(rows, fold) -> pd.Series:
    """Each visit's fold (one per visit, or the test fails)."""
    per_visit = pd.Series(fold).groupby(rows[rate_models.UNIT].to_numpy())
    assert (per_visit.nunique() == 1).all()
    return per_visit.first()


def test_no_visit_is_in_two_folds_and_every_session_trains_in_every_fold():
    cohort = _cohort(n_visits=23)
    folds = _folds(cohort)
    for key, c in cohort.items():
        fold = folds[key]
        _visit_fold(c.rows, fold)
        assert set(fold) == set(range(rc.N_FOLDS)), key
        for k in range(rc.N_FOLDS):
            assert (fold != k).any() and (fold == k).any(), (key, k)


def test_the_folds_are_blocks_of_consecutive_visits_in_rotation_by_hand():
    rows = cohorts.synthetic_visit_rows(KEYS[0], n_visits=60, seed=2, bin_s=0.1)
    visit = np.arange(60)
    # Blocks of 10 visits (ceil(60 / 5) = 12 is longer): six blocks, block b
    # in fold (b + 2) mod 5.
    got = _visit_fold(rows, rc.visit_folds(rows, block_visits=10, offset=2))
    np.testing.assert_array_equal(got.to_numpy(), (visit // 10 + 2) % 5)
    # Single visits.
    got = _visit_fold(rows, rc.visit_folds(rows, block_visits=1))
    np.testing.assert_array_equal(got.to_numpy(), visit % 5)
    # One contiguous part per fold: blocks of ceil(60 / 5) = 12.
    got = _visit_fold(rows, rc.visit_folds(rows, block_visits=None))
    np.testing.assert_array_equal(got.to_numpy(), visit // 12)
    # A short session: 23 visits, blocks of 23 // 5 = 4, the last of 3, so
    # six blocks and every fold used.
    short = cohorts.synthetic_visit_rows(KEYS[0], n_visits=23, seed=2, bin_s=0.1)
    got = _visit_fold(short, rc.visit_folds(short, block_visits=10))
    np.testing.assert_array_equal(got.to_numpy(), (np.arange(23) // 4) % 5)


def test_the_folds_follow_the_rows_in_any_order():
    rows = cohorts.synthetic_visit_rows(KEYS[0], n_visits=30, seed=2, bin_s=0.1)
    order = np.random.default_rng(0).permutation(len(rows))
    shuffled = rows.iloc[order].reset_index(drop=True)
    np.testing.assert_array_equal(
        rc.visit_folds(shuffled, block_visits=3),
        rc.visit_folds(rows, block_visits=3)[order],
    )


def test_the_sessions_start_the_rotation_at_their_place():
    cohort = _cohort(n_visits=50)
    folds = _folds(cohort, rc.HeldoutSettings(block_visits=10))
    for place, key in enumerate(sorted(cohort)):
        first = _visit_fold(cohort[key].rows, folds[key]).iloc[0]
        assert first == place % rc.N_FOLDS


def test_a_session_with_fewer_visits_than_folds_keeps_each_visit_whole():
    rows = cohorts.synthetic_visit_rows(KEYS[0], n_visits=3, seed=1, bin_s=0.1)
    fold = rc.visit_folds(rows, n_folds=5)
    _visit_fold(rows, fold)
    assert sorted(set(fold)) == [0, 1, 2]


# --- The training constants ----------------------------------------------------


def test_unit_rows_applies_the_constants_it_is_given():
    rows = _cohort(n_visits=20, missing=(4,))[KEYS[0]].rows
    spec = rate_models.on_b4("Q-surprise")
    model_rows, _ = rate_fit.model_rows(rows, spec, ANIMAL)
    scale = {VALUE: {"visit_mean": 0.9, "visit_sd": 0.1, "rew_x_value_center": 0.7}}
    out, record = rate_fit.unit_rows(
        {KEYS[0]: model_rows}, spec, ANIMAL, covariate_scale=scale
    )
    got = out[KEYS[0]]
    filled = model_rows[VALUE].isna().to_numpy()
    assert filled.any()
    np.testing.assert_allclose(got.loc[filled, VALUE], 0.9)
    np.testing.assert_allclose(
        got[rate_models.REW_X_VALUE],
        got[rate_models.REWARD] * (got[VALUE] - 0.7),
        rtol=1e-12,
    )
    assert record["covariate_scale"][VALUE]["visit_mean"] == 0.9


def test_held_out_rows_are_scored_on_the_training_constants_not_their_own():
    """Each held-out row's score depends on its own covariates and the
    training fit only: scoring a part of the held-out rows gives each of its
    rows the same value as scoring them all. A design centered (or a missing
    value filled) on the held-out rows themselves would change with the part."""
    cohort = _cohort(n_visits=40, missing=(5, 17), seed=4)
    folds = _folds(cohort)
    spec = rate_models.on_b4("Q-surprise")
    key = KEYS[0]
    # The fold of a visit with no value in the first session.
    k = int(folds[key][(cohort[key].rows[rate_models.UNIT] == 5).to_numpy()][0])
    train = {
        key: dataclasses.replace(c, rows=c.rows.loc[folds[key] != k])
        for key, c in cohort.items()
    }
    fit = rate_fit.fit_visit_rate(train, model=spec, kind="SWR", settings=ANIMAL)
    (record,) = fit.records
    assert record.status == CONVERGED
    held = cohort[key].rows.loc[folds[key] == k].reset_index(drop=True)
    prepared = rc.heldout_rows(held, spec, ANIMAL, record)
    missing = held[VALUE].isna().to_numpy()
    assert missing.any()
    train_mean = record.model_settings["covariate_scale"][VALUE]["visit_mean"]
    np.testing.assert_allclose(prepared.loc[missing, VALUE], train_mean)
    whole, _ = rc.score_rows(
        fit.design_of(record), record, prepared, key, Poisson(), rate_models.RESPONSE
    )
    first_visit = held[rate_models.UNIT] == held[rate_models.UNIT].iloc[0]
    part = rc.heldout_rows(held.loc[first_visit], spec, ANIMAL, record)
    alone, _ = rc.score_rows(
        fit.design_of(record), record, part, key, Poisson(), rate_models.RESPONSE
    )
    np.testing.assert_allclose(alone, whole[first_visit.to_numpy()], rtol=1e-12)
    # The same rows built as a design of their own would differ.
    own = rate_models.build_visit_rate_design(spec, prepared, ANIMAL)
    assert not np.allclose(
        own.build(prepared).X[:, 1:], fit.design_of(record).build(prepared).X[:, 1:]
    )


# --- The models compared ---------------------------------------------------------


def _history_cohort(n_visits=60, seed=5) -> dict:
    return _without_true_value(
        drawn_cohort(
            KEYS[:2], seed=seed, n_visits=n_visits, covariates={"first_switch": 3}
        )
    )


def _names(cohort, model) -> list[str]:
    own = {k: rate_fit.model_rows(c.rows, model, ANIMAL)[0] for k, c in cohort.items()}
    rows = pd.concat(list(rate_fit.unit_rows(own, model, ANIMAL)[0].values()))
    design = rate_models.build_visit_rate_design(
        model, rows.reset_index(drop=True), ANIMAL
    )
    return list(design.coef_names)


def test_each_question_leaves_out_its_own_terms_of_the_joint_model():
    assert rc.LEFT_OUT["Q-value"] == ("value", "rew:value")
    assert rc.LEFT_OUT["Q-surprise"] == ("rew:value",)
    assert rc.LEFT_OUT["Q-history"] == ("s(log(lag), by = R_past)",)
    assert rc.LEFT_OUT["Q-drift"] == ("s(trial)",)
    assert rc.LEFT_OUT["Q-rule-change"] == ("s(since_rule_change)",)
    assert rc.LEFT_OUT["Q-recency"] == ("s(log(since_visit))", "never_visited")
    assert rc.LEFT_OUT["Q-patch-switch"] == ("s(since_patch_switch)",)
    # The uncertainty is not in the joint model (the lead's decision of
    # 2026-12-03): neither of its questions has an adjusted reading of this
    # form (it is joint:unc against joint).
    assert "Q-uncertainty" not in rc.LEFT_OUT
    assert "Q-uncertainty-drift" not in rc.LEFT_OUT
    # nor has the first visit, a point of the curve the joint model has
    assert "Q-first-visit" not in rc.LEFT_OUT
    assert "Q-relative-value" not in rc.LEFT_OUT
    assert set(rc.DROP_ONE) == set(rc.LEFT_OUT)
    for question, spec in rc.DROP_ONE.items():
        assert spec.name not in rate_models.MODELS
        assert set(spec.terms) == set(rate_models.MODELS["joint"].terms) - set(
            rc.LEFT_OUT[question]
        )


def test_each_drop_one_design_is_the_joint_design_less_the_questions_columns():
    cohort = _history_cohort()
    joint = _names(cohort, "joint")
    base = _names(cohort, rate_models.BASE)
    for question, spec in rc.DROP_ONE.items():
        # The question's columns: those of the base and its left-out terms,
        # beyond the base.
        with_terms = rate_models.SeriesModel(
            "with",
            "question",
            "",
            (*rate_models.MODELS[rate_models.BASE].terms, *rc.LEFT_OUT[question]),
            rate_models.BASE,
        )
        own = [n for n in _names(cohort, with_terms) if n not in base]
        assert own, question
        assert _names(cohort, spec) == [n for n in joint if n not in own], question


def test_the_comparisons_are_the_base_chain_each_question_alone_and_adjusted():
    by = {c.name: c for c in rc.COMPARISONS}
    steps = [c for c in rc.COMPARISONS if c.reading == "step"]
    assert [(c.model, c.against) for c in steps] == [
        (f"B{i}", f"B{i - 1}") for i in range(1, 8)
    ]
    alone = {c.model: c.against for c in rc.COMPARISONS if c.reading == "alone"}
    assert alone == {
        name: spec.parent
        for name, spec in rate_models.MODELS.items()
        if spec.layer == "question"
    }
    # the variants of the joint model against it are adjusted readings too
    # (test_rate_series_variants.py)
    adjusted = [
        c
        for c in rc.COMPARISONS
        if c.reading == "adjusted" and c.model not in rate_models.VARIANTS
    ]
    assert {c.question_model for c in adjusted} == set(rc.DROP_ONE)
    # The question in words is always that of the question's model (the
    # rival and group readings: test_the_rival_and_group_comparisons_...).
    for c in rc.COMPARISONS:
        if (
            c.reading in ("step", "alone", "adjusted")
            and c.model not in rate_models.VARIANTS
        ):
            assert c.question == rate_models.MODELS[c.question_model].question, c
    for c in adjusted:
        assert c.against == rc.DROP_ONE[c.question_model].name
        # Each gain is that of the question's own terms: value adjusted is
        # the joint model without rew:value against the joint model without
        # value and rew:value.
        larger = (
            rc.DROP_ONE["Q-surprise"].name if c.question_model == "Q-value" else "joint"
        )
        assert c.model == larger, c
    assert len(by) == len(rc.COMPARISONS)
    assert {m.name for m in rc.compared_models()} == set(rate_models.ALL_MODELS) | {
        s.name for s in (*rc.DROP_ONE.values(), *rc.GROUP.values())
    }


def test_every_comparison_but_a_rival_is_nested_as_it_reads_its_models():
    """The check the held-out summary makes, on the table, before any run."""
    terms = {m.name: m.terms for m in rc.compared_models()}
    errors = [
        sc.nesting_error(c, terms[c.model], terms[c.against]) for c in rc.COMPARISONS
    ]
    assert [e for e in errors if e] == []


#: The comparisons of the step, alone and adjusted readings as they were before
#: the rival and group readings (2026-12-01), with the well step B7 as the
#: base (D46), less the uncertainty's adjusted reading (it left the joint
#: model, the lead's decision of 2026-12-03): name, reading, question's model,
#: model, against.
PINNED_COMPARISONS = (
    ("B1 against B0", "step", "B1", "B1", "B0"),
    ("B2 against B1", "step", "B2", "B2", "B1"),
    ("B3 against B2", "step", "B3", "B3", "B2"),
    ("B4 against B3", "step", "B4", "B4", "B3"),
    ("B5 against B4", "step", "B5", "B5", "B4"),
    ("B6 against B5", "step", "B6", "B6", "B5"),
    ("B7 against B6", "step", "B7", "B7", "B6"),
    ("Q-history against B7", "alone", "Q-history", "Q-history", "B7"),
    ("Q-value against B7", "alone", "Q-value", "Q-value", "B7"),
    ("Q-surprise against B7", "alone", "Q-surprise", "Q-surprise", "B7"),
    (
        "Q-relative-value against Q-value",
        "alone",
        "Q-relative-value",
        "Q-relative-value",
        "Q-value",
    ),
    ("Q-drift against B7", "alone", "Q-drift", "Q-drift", "B7"),
    ("Q-uncertainty against B7", "alone", "Q-uncertainty", "Q-uncertainty", "B7"),
    (
        "Q-uncertainty-drift against Q-drift",
        "alone",
        "Q-uncertainty-drift",
        "Q-uncertainty-drift",
        "Q-drift",
    ),
    ("Q-rule-change against B7", "alone", "Q-rule-change", "Q-rule-change", "B7"),
    ("Q-recency against B7", "alone", "Q-recency", "Q-recency", "B7"),
    ("Q-patch-switch against B7", "alone", "Q-patch-switch", "Q-patch-switch", "B7"),
    ("Q-first-visit against B7", "alone", "Q-first-visit", "Q-first-visit", "B7"),
    (
        "joint against joint without Q-history",
        "adjusted",
        "Q-history",
        "joint",
        "joint without Q-history",
    ),
    (
        "joint without Q-surprise against joint without Q-value",
        "adjusted",
        "Q-value",
        "joint without Q-surprise",
        "joint without Q-value",
    ),
    (
        "joint against joint without Q-surprise",
        "adjusted",
        "Q-surprise",
        "joint",
        "joint without Q-surprise",
    ),
    (
        "joint against joint without Q-drift",
        "adjusted",
        "Q-drift",
        "joint",
        "joint without Q-drift",
    ),
    (
        "joint against joint without Q-rule-change",
        "adjusted",
        "Q-rule-change",
        "joint",
        "joint without Q-rule-change",
    ),
    (
        "joint against joint without Q-recency",
        "adjusted",
        "Q-recency",
        "joint",
        "joint without Q-recency",
    ),
    (
        "joint against joint without Q-patch-switch",
        "adjusted",
        "Q-patch-switch",
        "joint",
        "joint without Q-patch-switch",
    ),
)

#: Each drop-one model -> the terms of the joint model it does not have.
PINNED_DROPPED = {
    "joint without Q-history": ("s(log(lag), by = R_past)",),
    "joint without Q-value": ("value", "rew:value"),
    "joint without Q-surprise": ("rew:value",),
    "joint without Q-drift": ("s(trial)",),
    "joint without Q-rule-change": ("s(since_rule_change)",),
    "joint without Q-recency": ("s(log(since_visit))", "never_visited"),
    "joint without Q-patch-switch": ("s(since_patch_switch)",),
}


def test_the_comparisons_of_the_step_alone_and_adjusted_readings_are_unchanged():
    """The comparisons that were there before the rival and group readings
    keep their place, names, models and the models' terms."""
    old = rc.COMPARISONS[: len(PINNED_COMPARISONS)]
    assert [
        (c.name, c.reading, c.question_model, c.model, c.against) for c in old
    ] == list(PINNED_COMPARISONS)
    assert all(c.question == rate_models.MODELS[c.question_model].question for c in old)
    assert [
        c
        for c in rc.COMPARISONS
        if c.reading in ("step", "alone", "adjusted")
        and c.model not in rate_models.VARIANTS
    ] == list(old)
    joint = rate_models.MODELS["joint"].terms
    assert {s.name for s in rc.DROP_ONE.values()} == set(PINNED_DROPPED)
    for spec in rc.DROP_ONE.values():
        assert spec.terms == tuple(
            t for t in joint if t not in PINNED_DROPPED[spec.name]
        )
    assert joint == (
        *rate_models.MODELS["B7"].terms,
        "s(log(lag), by = R_past)",
        "value",
        "rew:value",
        "s(trial)",
        "s(since_rule_change)",
        "s(log(since_visit))",
        "never_visited",
        "s(since_patch_switch)",
    )


# --- The gains -------------------------------------------------------------------


MODEL_TERMS = {"big": '["session", "x"]', "small": '["session"]'}


def _score(model, fold, ll, events=2.0, scored=True, epoch="02_r1", left="{}"):
    return {
        "fit_by": "animal",
        "kind": "SWR",
        "unit": "rat",
        "animal": "rat",
        "session_date": "20200101",
        "epoch": epoch,
        "fold": fold,
        "model": model,
        "model_terms": MODEL_TERMS[model],
        "n_folds": 5,
        "block_visits": 10,
        "penalties": "held",
        "fold_status": CONVERGED,
        "terms_left_out": left,
        "scored": scored,
        "reason": "" if scored else "no_baseline",
        "log_likelihood": ll if scored else np.nan,
        "n_bins": 10,
        "n_events": events,
        "at_risk_s": 1.5,
        "n_visits": 3,
        "n_bins_not_common": 1,
        "n_train_bins_not_common": 2,
    }


def test_the_gain_by_hand():
    """A gain is summed over the session-folds scored in both models, per
    held-out event of those session-folds."""
    scores = pd.DataFrame(
        [
            _score("big", 0, -10.0),
            _score("big", 1, -12.0, events=3.0),
            _score("big", 2, -5.0),
            _score("small", 0, -11.0),
            _score("small", 1, -12.5, events=3.0),
            _score("small", 2, np.nan, scored=False),
        ]
    )
    comparison = rc.Comparison("big against small", "step", "big", "q", "big", "small")
    (row,) = rc.heldout_gains(scores, [comparison]).itertuples()
    assert row.gain_nats == pytest.approx(1.0 + 0.5)
    assert row.n_events == 5.0
    assert row.gain_per_event == pytest.approx(1.5 / 5.0)
    assert row.n_session_folds == 3 and row.n_session_folds_scored == 2
    assert row.n_bins == 20 and row.at_risk_s == pytest.approx(3.0)
    assert row.n_visits == 6
    assert row.n_session_folds_with_gain == 2 and row.n_session_folds_without_gain == 1
    assert json.loads(row.why_no_gain_by_session_fold) == {
        "not scored: small: no_baseline": 1
    }
    assert row.why_no_gain == ""
    # Counted over every session-fold, those without a gain too.
    assert row.n_bins_not_common == 3 and row.n_train_bins_not_common == 6


#: The per-unit columns of a gains table that the hand cases do not vary.
UNIT_COUNTS = {
    "question_model": "big",
    "why_no_gain": "",
    "n_session_folds": 5,
    "n_session_folds_with_gain": 5,
    "n_session_folds_without_gain": 0,
    "n_bins_not_common": 1,
    "n_train_bins_not_common": 2,
}


def test_the_summary_over_animals_counts_the_animals_with_a_positive_gain():
    gains = pd.DataFrame(
        {
            "fit_by": "animal",
            "kind": "SWR",
            "n_folds": 5,
            "block_visits": 10,
            "penalties": "held",
            **UNIT_COUNTS,
            "comparison": "c",
            "reading": "step",
            "question": "q",
            "model": "big",
            "against": "small",
            "animal": ["a", "b", "c", "d"],
            "session_date": "",
            "epoch": "",
            "gain_per_event": [0.1, 0.2, -0.05, 0.3],
            "gain_nats": [1.0, 2.0, -0.5, 3.0],
            "n_events": 10.0,
            "at_risk_s": 5.0,
            "n_visits": 4,
        }
    )
    (row,) = rc.gain_summary(gains, n_draws=0, seed=0).itertuples()
    assert row.estimate == pytest.approx(0.1375)
    assert row.n_animals == 4 and row.n_animals_positive == 3
    assert row.n_events == 40.0
    days = gains.assign(
        fit_by="day",
        animal=["a", "a", "a", "b"],
        session_date=["d1", "d2", "d3", "d1"],
    )
    spread = rc.day_spread(days).set_index("animal")
    assert spread.loc["a", "n_days"] == 3 and spread.loc["a", "n_days_positive"] == 2
    assert spread.loc["a", "median"] == pytest.approx(0.1)
    assert spread.loc["a", "min"] == pytest.approx(-0.05)
    assert spread.loc["b", "n_days"] == 1 and np.isnan(spread.loc["b", "sd"])


# --- The gain with and without a planted term (simulation) ------------------------


def _gain(cohort, model, against, *, penalties="held"):
    scores = sc.heldout_scores(
        cohort,
        family=rc.RATE,
        models=[model, against],
        kind="SWR",
        settings=ANIMAL,
        heldout=rc.HeldoutSettings(penalties=penalties),
    )
    assert (scores["penalties"] == penalties).all()
    assert scores["scored"].all()
    comparison = rc.Comparison("c", "step", model.name, "q", model.name, against.name)
    (row,) = rc.heldout_gains(scores, [comparison]).itertuples()
    return row


B4 = rate_models.MODELS["B4"]


def _null_floor(n: int, alpha: float = 0.05) -> int:
    """The fewest of ``n`` null gains at or below 0 that a test accepts: the
    smallest ``k`` with P(K <= k) >= ``alpha`` for K ~ Binomial(n, 1/2).
    With nothing planted a larger model's held-out gain is at or below 0 at
    least half the time; a count below the floor says the gains are
    positive more often than chance allows (a leak of the held-out rows)."""
    return int(binom.ppf(alpha, n, 0.5))


@pytest.mark.slow
def test_the_gain_of_an_added_slope_is_not_positive_without_a_planted_effect():
    """Nothing planted for the value: of twelve data sets (seeds 100 + 7 s,
    s = 0..11), the number whose gain of the value's slope is at or below
    zero is not below the binomial floor (:func:`_null_floor`: 3 of 12); with
    a planted slope the gain is above zero in every one of three data sets.

    The test counts signs, not a mean, so a change of numerics moves it only
    when a gain changes sign and the count crosses the floor (simulation,
    blocks of 5 visits, the folds of ``max(1, min(5, n // 5))`` visits: the
    null gains are +2.19, -0.30, -0.98, +0.49, +0.18, -0.28, -0.52, -0.99,
    -0.30, -1.60, -1.36, -1.01 nats, 9 of 12 at or below zero; the planted
    gains 612, 569, 632 nats)."""
    spec = rate_models.on_b4("Q-value")
    null = [_gain(_cohort(seed=100 + 7 * s), spec, B4).gain_nats for s in range(12)]
    assert _null_floor(12) == 3
    assert sum(g <= 0.0 for g in null) >= _null_floor(12), null
    planted = [
        _gain(_cohort(lambda r: 1.5 * r[VALUE], seed=200 + 7 * s), spec, B4)
        for s in range(3)
    ]
    assert all(row.gain_nats > 0 for row in planted)


@pytest.mark.slow
def test_the_gain_of_the_history_curve_follows_what_is_planted():
    """B5 against B4 on events drawn forward: a planted self-excitation
    gives a positive gain; with nothing planted, of six data sets (seeds
    300 + 7 s, s = 0..5; REML in each fold) the number whose gain is at or
    below zero is not below the binomial floor (:func:`_null_floor`: 1 of
    6; simulation: -1.05, -3.52, -1.51, -1.74, +1.29, -1.71 nats, 5 of 6 at
    or below zero; the planted gain 792 nats)."""

    def cohort(planted, seed):
        sessions = [
            simulate_session(key, n_visits=60, seed=seed + i, planted=planted)
            for i, key in enumerate(KEYS)
        ]
        return simulated_cohort(sessions, "SWR")

    # Under "reml": with the penalties held from the full-data fit the
    # curve's null gain is higher (simulation, 8 seeds: mean -0.11 nats held
    # against -1.19 with REML in each fold, held higher in 7 of 8).
    null = [
        _gain(cohort(None, 300 + 7 * s), rate_models.MODELS["B5"], B4, penalties="reml")
        for s in range(6)
    ]
    assert _null_floor(6) == 1
    assert sum(row.gain_nats <= 0.0 for row in null) >= _null_floor(6)
    kernel = Planted(self_kernel={"SWR": lambda lag: 1.2 * np.exp(-lag / 0.3)})
    planted = _gain(cohort(kernel, 400), rate_models.MODELS["B5"], B4)
    assert planted.gain_nats > 0


@pytest.mark.slow
def test_the_penalties_chosen_in_each_fold_give_a_gain_close_to_the_held_ones():
    """A planted slope: the gain with the penalties chosen in each fold is
    within 2 % of the gain with them held (simulation: the slope is not a
    curve, so the held penalties of the clocks move its gain little)."""
    spec = rate_models.on_b4("Q-value")
    data = _cohort(lambda r: 1.5 * r[VALUE], seed=500)
    held = _gain(data, spec, B4, penalties="held")
    chosen = _gain(data, spec, B4, penalties="reml")
    assert held.gain_nats > 0
    assert chosen.gain_nats == pytest.approx(held.gain_nats, rel=0.02)


# --- What a score refuses, and what it counts -----------------------------------

TWO = [("rat", "20200101", "02_r1"), ("rat", "20200102", "02_r1")]


def _two_session_fit(binary=False):
    """Two sessions of one animal with rates differing by e^2, one slope,
    one baseline per session; with ``binary`` a 0/1 slope ``z`` that is 0 on
    every training row (so the support rule makes it inactive)."""
    rng = np.random.default_rng(8)
    parts = {}
    for i, key in enumerate(TWO):
        x = rng.uniform(0.0, 3.0, 400)
        parts[key] = pd.DataFrame(
            {
                "x": x,
                "z": 0.0,
                "exposure": 0.1,
                "count": rng.poisson(0.1 * np.exp(2.0 * i + 0.4 * x)).astype(float),
                "visit": np.arange(400) // 10,
            }
        )
    terms = [Offset("exposure"), Slope("x", "none")]
    if binary:
        terms.append(Slope("z", "none"))
    pooled = pd.concat(list(parts.values()), ignore_index=True)
    design = build_design(terms, pooled, intercept=True, baseline=("(Intercept)",))
    (record,) = fit_sessions(
        design,
        parts,
        Poisson(),
        model="m",
        kind="SWR",
        response="count",
        unit="visit",
        table_sha256={},
        fit_by="animal",
    )
    assert record.status == CONVERGED
    return design, record, parts


def _expected(record, rows, key, sd):
    coef = dict(zip(record.coef_names, record.coef, strict=True))
    eta = coef[copy_name("(Intercept)", key)] + coef["x"] * rows["x"].to_numpy() / sd
    mu = rows["exposure"].to_numpy() * np.exp(eta)
    y = rows["count"].to_numpy()
    return y * np.log(mu) - mu - gammaln(y + 1)


def test_each_held_out_row_is_scored_with_its_own_sessions_baseline():
    design, record, parts = _two_session_fit()
    sd = float(np.std(pd.concat(list(parts.values()))["x"], ddof=0))
    for key in TWO:
        rows = parts[key].iloc[:50]
        scored, _ = rc.score_rows(design, record, rows, key, Poisson(), "count")
        np.testing.assert_allclose(scored, _expected(record, rows, key, sd), rtol=1e-10)


def test_a_fit_not_converged_or_without_the_sessions_baseline_is_not_scored():
    design, record, parts = _two_session_fit()
    rows = parts[TWO[1]].iloc[:50]
    failed = dataclasses.replace(record, status="step limit")
    scored, reason = rc.score_rows(design, failed, rows, TWO[1], Poisson(), "count")
    assert scored is None and "step limit" in reason
    coef = list(record.coef)
    coef[record.coef_names.index(copy_name("(Intercept)", TWO[1]))] = np.nan
    no_baseline = dataclasses.replace(record, coef=coef)
    scored, reason = rc.score_rows(
        design, no_baseline, rows, TWO[1], Poisson(), "count"
    )
    assert scored is None and "baseline" in reason
    # The other session keeps its baseline and is scored.
    scored, _ = rc.score_rows(
        design, no_baseline, parts[TWO[0]].iloc[:50], TWO[0], Poisson(), "count"
    )
    assert scored is not None


def test_a_term_the_fit_made_inactive_adds_nothing_to_the_score():
    design, record, parts = _two_session_fit(binary=True)
    assert np.isnan(record.coef[record.coef_names.index("z")])
    sd = float(np.std(pd.concat(list(parts.values()))["x"], ddof=0))
    rows = parts[TWO[0]].iloc[:50].assign(z=1.0)
    scored, _ = rc.score_rows(design, record, rows, TWO[0], Poisson(), "count")
    np.testing.assert_allclose(scored, _expected(record, rows, TWO[0], sd), rtol=1e-10)


def test_a_coefficient_not_finite_that_the_fit_did_not_leave_out_is_refused():
    """The score reads a coefficient as 0 only when the fit lists it as left
    out; any other coefficient that is not finite is an error, not a silent
    0 (the same rule as the series checks)."""
    design, record, parts = _two_session_fit(binary=True)
    rows = parts[TWO[0]].iloc[:50].assign(z=1.0)
    coef = list(record.coef)
    coef[record.coef_names.index("x")] = np.nan
    broken = dataclasses.replace(record, coef=coef)
    with pytest.raises(ValueError, match="not left out"):
        rc.score_rows(design, broken, rows, TWO[0], Poisson(), "count")
    unexplained = dataclasses.replace(
        record, left_out={k: v for k, v in record.left_out.items() if k != "z"}
    )
    with pytest.raises(ValueError, match=r"\['z'\] are not finite"):
        rc.score_rows(design, unexplained, rows, TWO[0], Poisson(), "count")


def test_the_two_models_of_a_gain_must_have_the_same_held_out_rows():
    scores = pd.DataFrame([_score("big", 0, -10.0), _score("small", 0, -11.0)])
    scores.loc[1, "n_bins"] = 9
    comparison = rc.Comparison("c", "step", "big", "q", "big", "small")
    with pytest.raises(ValueError, match="held-out rows differ"):
        rc.heldout_gains(scores, [comparison])


def _scores(cohort, models, settings=ANIMAL, **heldout):
    """The scores under ``heldout``'s settings, the penalties "held" unless
    given (the tests that are not about them)."""
    return sc.heldout_scores(
        cohort,
        family=rc.RATE,
        models=models,
        kind="SWR",
        settings=settings,
        heldout=rc.HeldoutSettings(**{"penalties": "held", **heldout}),
    )


def test_a_visit_with_a_neutral_filled_value_is_scored():
    cohort = _cohort(n_visits=30, missing=(4, 11))
    scores = _scores(cohort, [rate_models.on_b4("Q-value"), B4])
    assert scores["scored"].all() and (scores["n_bins_not_common"] == 0).all()
    total = sum(len(c.rows) for c in cohort.values())
    assert scores.groupby("model")["n_bins"].sum().eq(total).all()


def test_rows_a_model_cannot_read_are_left_out_of_both_models_and_counted():
    """A visit with no patch-switch count (not set to a neutral value): its
    bins are neither trained on nor scored by B4 or the patch-switch model."""
    cohort = _cohort(n_visits=30)
    key = KEYS[0]
    rows = cohort[key].rows.copy()
    gone = rows[rate_models.UNIT] == 6
    rows.loc[gone, SINCE_PATCH_SWITCH] = np.nan
    cohort[key] = dataclasses.replace(cohort[key], rows=rows)
    scores = _scores(cohort, [rate_models.on_b4("Q-patch-switch"), B4])
    assert scores["scored"].all()
    own = scores[scores["epoch"] == key[2]]
    assert own.groupby("model")["n_bins_not_common"].sum().eq(int(gone.sum())).all()
    trained = own.groupby("model")["n_train_bins_not_common"].sum()
    assert trained.eq(int(gone.sum()) * (rc.N_FOLDS - 1)).all()
    total = sum(len(c.rows) for c in cohort.values()) - int(gone.sum())
    assert scores.groupby("model")["n_bins"].sum().eq(total).all()


def test_the_scores_carry_the_settings_that_ran():
    """Under "held" no curve's penalty is chosen in a fold at the animal;
    under "reml" REML chooses them there."""
    cohort = _cohort(n_visits=25, keys=KEYS[:2])
    held = _scores(cohort, [B4], block_visits=3)
    assert (held["penalties"] == "held").all() and (held["block_visits"] == 3).all()
    assert (held["n_folds"] == rc.N_FOLDS).all()
    assert (held["n_curves_reml_in_unit_fit"] == 0).all()
    chosen = _scores(cohort, [B4], penalties="reml")
    assert (chosen["n_curves_reml_in_unit_fit"] > 0).all()


def test_a_start_penalty_starts_the_search_and_reml_still_chooses():
    cohort = _cohort(n_visits=25, keys=KEYS[:1])
    start = {rate_models.ARRIVAL_TERM: 3.0}
    fit = rate_fit.fit_visit_rate(
        cohort,
        model="B4",
        kind="SWR",
        settings=dataclasses.replace(ANIMAL, start_log_penalties=start),
    )
    (record,) = fit.records
    assert record.log_penalty[rate_models.ARRIVAL_TERM]["set"] == "reml"
    assert record.model_settings["start_log_penalties"] == start
    cold = rate_fit.fit_visit_rate(cohort, model="B4", kind="SWR", settings=ANIMAL)
    (cold_record,) = cold.records
    assert record.log_penalty[rate_models.ARRIVAL_TERM]["log_penalty"] == pytest.approx(
        cold_record.log_penalty[rate_models.ARRIVAL_TERM]["log_penalty"], abs=0.05
    )
    with pytest.raises(ValueError, match="start_log_penalties of curves"):
        rate_models.model_terms(
            "B0", dataclasses.replace(ANIMAL, start_log_penalties=start)
        )


def test_a_full_fit_of_another_model_is_refused():
    cohort = _cohort(n_visits=25, keys=KEYS[:1])
    full = rate_fit.fit_visit_rate(cohort, model="B3", kind="SWR", settings=ANIMAL)
    with pytest.raises(ValueError, match="same model, kind and settings"):
        sc.fold_fit(cohort, B4, "SWR", ANIMAL, "held", full, rc.RATE)


def _fold_coefficients(cohort, folds, k, penalties, full):
    common = {key: np.ones(len(c.rows), bool) for key, c in cohort.items()}
    train, _, _ = sc.fold_rows(cohort, folds, common, k, list(cohort), rc.RATE)
    (record,) = sc.fold_fit(train, B4, "SWR", ANIMAL, penalties, full, rc.RATE).records
    return np.asarray(record.coef)


@pytest.mark.parametrize("penalties", ["held", "reml"])
def test_the_held_out_responses_do_not_reach_the_training_fit(penalties):
    """Change the counts of the fold's held-out rows: the fold's training
    coefficients do not change (with the same full-data fit; under "reml"
    also with the full-data fit made again on the changed counts, which
    moves only the search's start)."""
    cohort = _cohort(n_visits=25, keys=KEYS[:2])
    folds = _folds(cohort)
    k = 1
    changed = {
        key: dataclasses.replace(
            c,
            rows=c.rows.assign(
                count=np.where(folds[key] == k, c.rows["count"] + 3.0, c.rows["count"])
            ),
        )
        for key, c in cohort.items()
    }
    full = rate_fit.fit_visit_rate(cohort, model=B4, kind="SWR", settings=ANIMAL)
    before = _fold_coefficients(cohort, folds, k, penalties, full)
    after = _fold_coefficients(changed, folds, k, penalties, full)
    np.testing.assert_array_equal(before, after)
    if penalties == "reml":
        refit = rate_fit.fit_visit_rate(changed, model=B4, kind="SWR", settings=ANIMAL)
        again = _fold_coefficients(changed, folds, k, penalties, refit)
        np.testing.assert_allclose(again, before, atol=1e-3)


DAYS = [("rat", d, e) for d in ("20200101", "20200102") for e in ("02_r1", "04_r2")]


def test_the_day_unit_scores_each_day_with_its_own_fit():
    cohort = _cohort(n_visits=25, keys=DAYS)
    scores = _scores(cohort, [rate_models.on_b4("Q-value"), B4], settings=DAY)
    assert scores["scored"].all()
    assert set(scores["unit"]) == {"rat/20200101", "rat/20200102"}
    assert (scores["unit"] == scores["animal"] + "/" + scores["session_date"]).all()
    comparison = rc.Comparison(
        "c", "alone", "Q-value on B4", "q", "Q-value on B4", "B4"
    )
    gains = rc.heldout_gains(scores, [comparison])
    assert sorted(gains["session_date"]) == ["20200101", "20200102"]
    assert (gains["epoch"] == "").all()


def test_a_day_without_training_rows_in_a_fold_is_counted_not_raised():
    """A day of one visit: its fold holds the whole day, which has no
    training rows there; that fold's score of the day is not made, with the
    reason, and the run goes on."""
    cohort = _cohort(n_visits=25, keys=DAYS[:3])
    key = DAYS[2]
    one = (
        cohort[key].rows[cohort[key].rows[rate_models.UNIT] == 0].reset_index(drop=True)
    )
    cohort[key] = dataclasses.replace(cohort[key], rows=one)
    scores = _scores(cohort, [B4], settings=DAY)
    day = scores[scores["session_date"] == key[1]]
    assert not day["scored"].any()
    reasons = day["reason"].value_counts()
    assert reasons["the unit has no training rows in the fold"] == 1
    assert reasons["no held-out rows"] == rc.N_FOLDS - 1
    assert scores.loc[scores["session_date"] != key[1], "scored"].all()


def test_the_summary_at_the_day_unit_weighs_each_animal_once():
    """Animal a has three days of 0.3, animal b one day of -0.1: the mean is
    0.1 (each animal once), not 0.2 (each day once)."""
    gains = pd.DataFrame(
        {
            "fit_by": "day",
            "kind": "SWR",
            "n_folds": 5,
            "block_visits": 10,
            "penalties": "held",
            **UNIT_COUNTS,
            "comparison": "c",
            "reading": "step",
            "question": "q",
            "model": "big",
            "against": "small",
            "animal": ["a", "a", "a", "b", "b"],
            "session_date": ["d1", "d2", "d3", "d1", "d2"],
            "epoch": "",
            "gain_per_event": [0.3, 0.3, 0.3, -0.1, np.nan],
            "gain_nats": [3.0, 3.0, 3.0, -1.0, np.nan],
            "n_events": 10.0,
            "at_risk_s": 5.0,
            "n_visits": 4,
        }
    )
    (row,) = rc.gain_summary(gains, n_draws=0, seed=0).itertuples()
    assert row.estimate == pytest.approx(0.1)
    assert row.n_animals_positive == 1
    assert row.n_events == 40.0 and row.n_units_without_value == 1


def test_the_summary_counts_the_units_without_a_gain_by_reason():
    """Five days: one with a gain from part of its session-folds, one with
    no gain (its own term not in any fold's fit), one with no held-out
    event; the session-fold and row counts are summed over every day."""
    gains = pd.DataFrame(
        {
            **UNIT_COUNTS,
            "fit_by": "day",
            "kind": "SWR",
            "n_folds": 5,
            "block_visits": 5,
            "penalties": "held",
            "comparison": "c",
            "reading": "step",
            "question": "q",
            "model": "big",
            "against": "small",
            "animal": ["a", "a", "a", "b", "b"],
            "session_date": ["d1", "d2", "d3", "d1", "d2"],
            "epoch": "",
            "gain_per_event": [0.3, 0.1, np.nan, -0.1, np.nan],
            "gain_nats": [3.0, 1.0, np.nan, -1.0, 0.0],
            "n_events": [10.0, 10.0, 0.0, 10.0, 0.0],
            "at_risk_s": 5.0,
            "n_visits": 4,
            "why_no_gain": ["", "", "own term not in the fit", "", ""],
            "n_session_folds_with_gain": [5, 3, 0, 5, 5],
            "n_session_folds_without_gain": [0, 2, 5, 0, 0],
        }
    )
    (row,) = rc.gain_summary(gains, n_draws=0, seed=0).itertuples()
    assert row.n_units_without_value == 2
    assert {
        r: getattr(row, without_value_column(r)) for r in rc.COLUMNS.no_gain_reasons
    } == {
        rc.NOT_SCORED: 0,
        rc.TERM_NOT_FITTED: 1,
        rc.SHARED_TERM_DIFFERS: 0,
        rc.NO_HELD_OUT_EVENT: 1,
        rc.GAIN_NOT_FINITE: 0,
    }
    assert "units_not_finite_by_reason" not in row._fields
    assert row.n_units_part_of_session_folds == 1
    assert row.n_session_folds == 25
    assert row.n_session_folds_with_gain == 18
    assert row.n_session_folds_without_gain == 7
    assert row.n_bins_not_common == 5 and row.n_train_bins_not_common == 10
    assert row.n_events == 30.0
    spread = rc.day_spread(gains).set_index("animal")
    assert spread.loc["a", "n_days"] == 2
    assert spread.loc["a", "n_days_without_value"] == 1
    assert spread.loc["b", "n_days"] == 1
    assert spread.loc["b", "n_days_without_value"] == 1
    # The events of the days with a value only.
    assert spread.loc["a", "n_events"] == 20.0 and spread.loc["b", "n_events"] == 10.0


# --- A gain exists only where the comparison's own term is fitted ------------------


def _rule_change_cohort(applies) -> dict:
    """The rule-change curve applies to the visits ``applies(key, visit)``
    selects and to no other."""
    cohort = _cohort(seed=3, n_visits=30)
    for key, c in cohort.items():
        visit = c.rows[rate_models.UNIT].to_numpy()
        c.rows[AFTER_RULE_CHANGE] = applies(key, visit).astype(float)
    return cohort


RULE_CHANGE = rate_models.on_b4("Q-rule-change")
RULE_CHANGE_GAIN = rc.Comparison(
    "c", "alone", RULE_CHANGE.name, "q", RULE_CHANGE.name, "B4"
)


def test_a_fit_without_the_own_term_gives_no_gain_not_zero():
    """No visit where the rule-change curve applies: every fold's fit of the
    larger model leaves the curve out, so it is scored like B4. The unit has
    no gain (not 0), and the reason is counted."""
    cohort = _rule_change_cohort(lambda key, visit: np.zeros(len(visit), bool))
    scores = _scores(cohort, [RULE_CHANGE, B4])
    assert scores["scored"].all()
    larger = scores[scores["model"] == RULE_CHANGE.name]
    assert all(
        set(json.loads(v)) == {rate_models.RULE_CHANGE_KEY}
        for v in larger["terms_left_out"]
    )
    assert (scores.loc[scores["model"] == "B4", "terms_left_out"] == "{}").all()
    (row,) = rc.heldout_gains(scores, [RULE_CHANGE_GAIN]).itertuples()
    assert np.isnan(row.gain_nats) and np.isnan(row.gain_per_event)
    assert row.n_session_folds_scored == 15 and row.n_session_folds_with_gain == 0
    assert row.why_no_gain == rc.NO_GAIN_KINDS[1]
    (reason,) = json.loads(row.why_no_gain_by_session_fold)
    assert reason.startswith(f"{rc.NO_GAIN_KINDS[1]}: {rate_models.RULE_CHANGE_KEY}: ")
    assert row.n_events == 0.0 and row.n_bins == 0
    gains = rc.heldout_gains(scores, [RULE_CHANGE_GAIN])
    (summary,) = rc.gain_summary(gains, n_draws=0, seed=0).itertuples()
    assert summary.n_animals == 0 and summary.n_units_without_value == 1
    assert summary.n_without_value_own_term_not_in_the_fit == 1
    # No unit has a value: every entry of the summary is there, NaN.
    assert np.isnan(summary.estimate) and np.isnan(summary.day_p)
    assert summary.n_units == 0 and summary.n_animals_same_sign == 0


def test_a_unit_gain_is_over_the_session_folds_where_the_own_term_is_fitted():
    """The curve applies only to the first session's visits of fold 0: the
    fit of fold 0 has no row where it applies and leaves it out, the other
    folds' fits have it. The unit's gain is summed over the other folds'
    session-folds; fold 0's are counted with the reason."""
    cohort = _cohort(seed=3, n_visits=30)
    folds = _folds(cohort)
    for key, c in cohort.items():
        c.rows[AFTER_RULE_CHANGE] = ((folds[key] == 0) & (key == KEYS[0])).astype(float)
    scores = _scores(cohort, [RULE_CHANGE, B4])
    left = scores.loc[scores["model"] == RULE_CHANGE.name].set_index(["epoch", "fold"])[
        "terms_left_out"
    ]
    without = {
        i for i, v in left.items() if rate_models.RULE_CHANGE_KEY in json.loads(v)
    }
    assert without == {(key[2], 0) for key in KEYS}
    (row,) = rc.heldout_gains(scores, [RULE_CHANGE_GAIN]).itertuples()
    assert row.n_session_folds == 15
    assert row.n_session_folds_with_gain == 12
    assert row.n_session_folds_without_gain == 3
    assert sum(json.loads(row.why_no_gain_by_session_fold).values()) == 3
    assert row.why_no_gain == ""
    # The gain by hand over the session-folds of folds 1 to 4.
    kept = scores[scores["fold"] != 0].pivot_table(
        index=["epoch", "fold"], columns="model", values="log_likelihood"
    )
    assert row.gain_nats == pytest.approx(
        float((kept[RULE_CHANGE.name] - kept["B4"]).sum()), rel=1e-9
    )
    events = scores[(scores["fold"] != 0) & (scores["model"] == "B4")]["n_events"]
    assert row.n_events == float(events.sum())


def test_a_fold_that_loses_a_well_has_no_well_step_gain_but_a_question_gain():
    """Two sessions with events drawn forward, three folds, penalties held.
    Well 5 keeps seven visits in the animal (its other visits are moved to
    well 4): three in fold 0, two in each other fold. Fold 0's training rows
    have four visits at well 5, fewer than five, so its fits of B7 and of
    Q-value leave that level out (the well term is not whole); the other
    folds' training rows have five and keep it. ``B7 against B6`` has no
    gain in fold 0's session-folds, with the reason, and a gain over the
    others; ``Q-value against B7`` has a gain in every session-fold, the
    level left out of both of fold 0's fits alike."""
    heldout = {"n_folds": 3, "block_visits": None}
    cohort = _history_cohort()
    folds = _folds(cohort, rc.HeldoutSettings(**heldout))
    keep = {0: 3, 1: 2, 2: 2}
    kept = {key: [] for key in cohort}
    for fold, n in keep.items():
        at_fold = [
            (key, v)
            for key in sorted(cohort)
            for v in np.unique(
                cohort[key]
                .rows[rate_models.UNIT]
                .to_numpy()[
                    (cohort[key].rows[rate_models.WELL] == 5).to_numpy()
                    & (folds[key] == fold)
                ]
            )
        ]
        assert len(at_fold) >= n
        for key, v in at_fold[:n]:
            kept[key].append(v)
    for key, c in cohort.items():
        moved = (c.rows[rate_models.WELL] == 5) & ~c.rows[rate_models.UNIT].isin(
            kept[key]
        )
        c.rows.loc[moved, rate_models.WELL] = 4
    scores = _scores(cohort, ["B6", "B7", "Q-value"], **heldout)
    assert scores["scored"].all()
    left = scores.set_index(["model", "epoch", "fold"])["terms_left_out"].map(
        json.loads
    )
    for model in ("B7", "Q-value"):
        for (epoch, fold), terms in left[model].items():
            assert (rate_models.WELL_KEY in terms) == (fold == 0), (model, epoch, fold)
    assert (left["B6"].map(len) == 0).all()
    names = {c.name: c for c in rc.COMPARISONS}
    step, question = rc.heldout_gains(
        scores, [names["B7 against B6"], names["Q-value against B7"]]
    ).itertuples()
    assert step.n_session_folds == 6 and step.n_session_folds_with_gain == 4
    assert step.why_no_gain == "" and np.isfinite(step.gain_nats)
    ((reason, n),) = json.loads(step.why_no_gain_by_session_fold).items()
    assert n == 2
    assert reason == (
        f"{rc.TERM_NOT_FITTED}: {rate_models.WELL_KEY}: coefficient "
        f"{rate_models.WELL_COLUMNS[5]} left out: support"
    )
    assert question.n_session_folds_with_gain == 6
    assert question.why_no_gain == "" and np.isfinite(question.gain_nats)


def test_terms_left_out_names_a_term_whose_coefficient_the_fitter_left_out():
    """The curve applies to three visits: the design has it, but the support
    rule leaves its level out, so the fit does not have the whole term."""
    cohort = _rule_change_cohort(
        lambda key, visit: (key == KEYS[0]) & np.isin(visit, [3, 4, 5])
    )
    fit = rate_fit.fit_visit_rate(
        cohort, model=RULE_CHANGE, kind="SWR", settings=ANIMAL
    )
    (record,) = fit.records
    assert record.model_settings["terms_left_out"] == {}
    assert rate_models.APPLIES[SINCE_RULE_CHANGE] in record.left_out
    assert rc.RATE.terms_left_out(fit, record, record.session_keys[0]) == {
        rate_models.RULE_CHANGE_KEY: (
            f"coefficient {rate_models.APPLIES[SINCE_RULE_CHANGE]} left out: support"
        )
    }
    full = rate_fit.fit_visit_rate(cohort, model=B4, kind="SWR", settings=ANIMAL)
    assert (
        rc.RATE.terms_left_out(full, full.records[0], full.records[0].session_keys[0])
        == {}
    )


def test_terms_left_out_of_a_fit_with_held_penalties():
    """A fold fit holds its curves' penalties (``fold_fit``, "held"): the
    term left out is named as without them, not refused because a held
    penalty names a curve of another term."""
    cohort = _rule_change_cohort(
        lambda key, visit: (key == KEYS[0]) & np.isin(visit, [3, 4, 5])
    )
    arrival = sr.curve_name(rate_models.TERMS, rate_models.ARRIVAL_KEY)
    held = dataclasses.replace(ANIMAL, held_log_penalties={arrival: 2.0})
    fit = rate_fit.fit_visit_rate(cohort, model=RULE_CHANGE, kind="SWR", settings=held)
    (record,) = fit.records
    assert record.log_penalty[arrival]["log_penalty"] == 2.0
    assert rc.RATE.terms_left_out(fit, record, record.session_keys[0]) == {
        rate_models.RULE_CHANGE_KEY: (
            f"coefficient {rate_models.APPLIES[SINCE_RULE_CHANGE]} left out: support"
        )
    }


def test_a_term_of_both_models_in_one_fit_only_gives_no_gain():
    """The smaller model's fit lacks a term the larger one's has (or the
    reverse): the difference is not the own term's alone, so no gain."""
    scores = pd.DataFrame(
        [
            _score("big", 0, -10.0),
            _score("big", 1, -12.0, left='{"session": "no baseline"}'),
            _score("big", 2, -9.0),
            _score("small", 0, -11.0, left='{"session": "no baseline"}'),
            _score("small", 1, -12.5),
            _score("small", 2, -9.5),
        ]
    )
    (row,) = rc.heldout_gains(
        scores, [rc.Comparison("c", "step", "big", "q", "big", "small")]
    ).itertuples()
    assert row.gain_nats == pytest.approx(0.5)
    assert row.n_session_folds_with_gain == 1
    assert json.loads(row.why_no_gain_by_session_fold) == {
        f"{rc.NO_GAIN_KINDS[2]}: session not in the fit of small: no baseline": 1,
        f"{rc.NO_GAIN_KINDS[2]}: session not in the fit of big: no baseline": 1,
    }
    # The own term left out in one session-fold.
    scores.loc[2, "terms_left_out"] = '{"x": "the unit has no row with rew 1"}'
    (row,) = rc.heldout_gains(
        scores, [rc.Comparison("c", "step", "big", "q", "big", "small")]
    ).itertuples()
    assert json.loads(row.why_no_gain_by_session_fold) == {
        f"{rc.NO_GAIN_KINDS[2]}: session not in the fit of small: no baseline": 1,
        f"{rc.NO_GAIN_KINDS[2]}: session not in the fit of big: no baseline": 1,
        f"{rc.NO_GAIN_KINDS[1]}: x: the unit has no row with rew 1": 1,
    }
    assert np.isnan(row.gain_nats) and row.why_no_gain == "; ".join(
        rc.NO_GAIN_KINDS[1:]
    )


def test_a_comparison_whose_smaller_model_is_not_nested_is_refused():
    scores = pd.DataFrame([_score("big", 0, -10.0), _score("small", 0, -11.0)])
    scores.loc[1, "model_terms"] = '["session", "y"]'
    with pytest.raises(ValueError, match="are not all terms of big"):
        rc.heldout_gains(
            scores, [rc.Comparison("c", "step", "big", "q", "big", "small")]
        )


# --- The rival and group readings ----------------------------------------------------


def test_the_rival_and_group_comparisons_and_their_models():
    """Q-value against Q-history (D39), and the three slow curves as a group
    alone (the base with the three against the base) and adjusted (the joint
    model against the joint model without them; D41)."""
    assert rc.SLOW_CURVES == (
        rate_models.DRIFT_KEY,
        rate_models.RULE_CHANGE_KEY,
        rate_models.PATCH_SWITCH_KEY,
    )
    new = rc.COMPARISONS[len(PINNED_COMPARISONS) :]
    assert [(c.name, c.reading, c.question_model, c.model, c.against) for c in new] == [
        ("Q-value against Q-history", "rival", "Q-value", "Q-value", "Q-history"),
        (
            "B7 with the slow curves against B7",
            "group",
            "B7 with the slow curves",
            "B7 with the slow curves",
            "B7",
        ),
        (
            "joint against joint without the slow curves",
            "group",
            "B7 with the slow curves",
            "joint",
            "joint without the slow curves",
        ),
        ("B3 against B1", "group", "B3", "B3", "B1"),
        *(
            (
                f"{name} against joint",
                "rival" if name in rate_models.NOT_NESTED else "adjusted",
                name,
                name,
                "joint",
            )
            for name in rate_models.VARIANTS
        ),
        (
            "joint:first-visit against joint without Q-patch-switch",
            "adjusted",
            "Q-first-visit",
            "joint:first-visit",
            "joint without Q-patch-switch",
        ),
    ]
    assert new[1].question == new[2].question == rc.GROUP["alone"].question
    alone, adjusted = rc.GROUP["alone"], rc.GROUP["adjusted"]
    assert alone.name == "B7 with the slow curves"
    assert alone.terms == (*rate_models.MODELS["B7"].terms, *rc.SLOW_CURVES)
    assert adjusted.name == "joint without the slow curves"
    assert adjusted.terms == tuple(
        t for t in rate_models.MODELS["joint"].terms if t not in rc.SLOW_CURVES
    )
    names = [m.name for m in rc.compared_models()]
    assert len(names) == len(set(names))
    assert {alone.name, adjusted.name} <= set(names)
    for c in rc.COMPARISONS:
        assert {c.model, c.against} <= set(names), c


def test_the_rival_gain_by_hand():
    """Two models that are not nested: the first model's held-out log
    likelihood less the second's over the session-folds where both are
    scored, each fit has its own model's own term, and each shared term is
    in both fits or in neither."""
    rows = [
        _score("big", 0, -10.0),
        _score("big", 1, -12.0),
        _score("big", 2, -9.0, left='{"session": "no baseline"}'),
        _score("big", 3, np.nan, scored=False),
        _score("big", 4, -8.0, left='{"x": "support"}'),
        _score("small", 0, -11.0),
        _score("small", 1, -12.5, left='{"y": "support"}'),
        _score("small", 2, -9.5),
        _score("small", 3, -7.0),
        _score("small", 4, -8.5),
    ]
    scores = pd.DataFrame(rows)
    scores.loc[scores["model"] == "small", "model_terms"] = '["session", "y"]'
    rival = rc.Comparison("big against small", "rival", "big", "q", "big", "small")
    gains = rc.heldout_gains(scores, [rival])
    (row,) = gains.itertuples()
    assert row.gain_nats == pytest.approx(1.0)
    assert row.gain_per_event == pytest.approx(0.5)
    assert row.n_session_folds == 5 and row.n_session_folds_scored == 4
    assert row.n_session_folds_with_gain == 1
    assert json.loads(row.why_no_gain_by_session_fold) == {
        f"{rc.TERM_NOT_FITTED}: y not in the fit of small: support": 1,
        f"{rc.SHARED_TERM_DIFFERS}: session not in the fit of big: no baseline": 1,
        f"{rc.NOT_SCORED}: big: no_baseline": 1,
        f"{rc.TERM_NOT_FITTED}: x not in the fit of big: support": 1,
    }
    assert row.reading == "rival" and row.why_no_gain == ""
    # The summaries carry the rival reading with the counts of every gain.
    (summary,) = rc.gain_summary(gains, n_draws=0, seed=0).itertuples()
    assert summary.reading == "rival" and summary.n_session_folds_without_gain == 4
    assert summary.n_animals == 1 and summary.n_animals_positive == 1
    assert {
        r: getattr(summary, without_value_column(r)) for r in rc.COLUMNS.no_gain_reasons
    }
    (spread,) = rc.day_spread(gains.assign(fit_by="day")).itertuples()
    assert spread.reading == "rival" and spread.n_days == 1


def test_a_rival_session_fold_without_the_second_models_own_term_has_no_gain():
    scores = pd.DataFrame(
        [_score("big", 0, -10.0), _score("small", 0, -11.0, left='{"y": "support"}')]
    )
    scores.loc[1, "model_terms"] = '["session", "y"]'
    (row,) = rc.heldout_gains(
        scores, [rc.Comparison("c", "rival", "big", "q", "big", "small")]
    ).itertuples()
    assert np.isnan(row.gain_nats) and row.why_no_gain == rc.TERM_NOT_FITTED


@pytest.mark.slow
def test_the_rival_and_group_gains_from_fits_of_drawn_sessions():
    """The rival's and both group forms' models are fitted and scored by the
    real fitter (penalties held) on sessions whose events are drawn forward;
    each gain is the difference of the two models' summed scores over the
    session-folds with a value."""
    cohort = _history_cohort()
    new = [c for c in rc.COMPARISONS if c.reading in ("rival", "group")]
    models = sorted({m for c in new for m in (c.model, c.against)})
    scores = _scores(cohort, models)
    assert set(scores["model"]) == set(models)
    gains = rc.heldout_gains(scores, new)
    assert list(gains["comparison"]) == [c.name for c in new]
    for row in gains.itertuples():
        assert row.n_session_folds_with_gain > 0, row.comparison
        # By hand: the session-folds where both fits leave out the same
        # terms (here: none) have a value; the others (the patch-switch
        # curve without support in a fold) are counted.
        side = {
            m: scores[scores["model"] == m].set_index(["epoch", "fold"])
            for m in (row.model, row.against)
        }
        kept = (
            side[row.model]["scored"]
            & side[row.against]["scored"]
            & (side[row.model]["terms_left_out"] == side[row.against]["terms_left_out"])
        )
        assert int(kept.sum()) == row.n_session_folds_with_gain, row.comparison
        assert row.gain_nats == pytest.approx(
            float(
                (
                    side[row.model]["log_likelihood"]
                    - side[row.against]["log_likelihood"]
                )[kept].sum()
            ),
            rel=1e-9,
        )
    summary = rc.gain_summary(gains, n_draws=0, seed=0)
    # in the order of COMPARISONS; the last is the first visit's step against
    # the joint model's curve
    assert list(summary["reading"]) == ["rival", "group", "group", "group", "rival"]


def test_the_reward_on_this_visit_is_one_comparison_of_two_base_steps():
    """The reward on this visit is read as one effect: B3 (``rew`` and
    ``s(t_arr, by = rew)``) against B1, beside the two steps B2 against B1
    and B3 against B2, which stay."""
    assert rc.REWARD_ON_VISIT == (rate_models.REWARD_KEY, rate_models.REWARD_EFFECT_KEY)
    assert set(rate_models.MODELS["B3"].terms) - set(
        rate_models.MODELS["B1"].terms
    ) == set(rc.REWARD_ON_VISIT)
    (reward,) = [c for c in rc.COMPARISONS if c.name == "B3 against B1"]
    assert (reward.reading, reward.question_model, reward.model, reward.against) == (
        "group",
        "B3",
        "B3",
        "B1",
    )
    assert reward.question == "Does a reward on this visit change the rate?"
    names = [c.name for c in rc.COMPARISONS]
    assert {"B2 against B1", "B3 against B2"} <= set(names)


def test_the_reward_on_this_visit_gain_by_hand():
    """B3 against B1 from scores of B1, B2 and B3: B3's held-out log
    likelihood less B1's, summed over the session-folds where both are
    scored and B3's fit has both reward terms; it is the sum of the two
    steps' gains where all three models have a gain."""
    terms = {
        m: json.dumps(list(rate_models.MODELS[m].terms)) for m in ("B1", "B2", "B3")
    }
    lls = {
        "B1": (-12.0, -20.0, -7.0),
        "B2": (-11.0, -19.5, -6.5),
        "B3": (-10.5, -18.0, -6.0),
    }
    rows = []
    for model, values in lls.items():
        for fold, ll in enumerate(values):
            left = (
                json.dumps({rate_models.REWARD_EFFECT_KEY: "support"})
                if model == "B3" and fold == 2
                else "{}"
            )
            rows.append(
                _score("big", fold, ll, events=4.0, left=left)
                | {"model": model, "model_terms": terms[model]}
            )
    scores = pd.DataFrame(rows)
    reward = [c for c in rc.COMPARISONS if c.name == "B3 against B1"]
    (row,) = rc.heldout_gains(scores, reward).itertuples()
    assert row.gain_nats == pytest.approx((-10.5 + 12.0) + (-18.0 + 20.0))
    assert row.gain_per_event == pytest.approx(3.5 / 8.0)
    assert row.n_session_folds_with_gain == 2
    assert json.loads(row.why_no_gain_by_session_fold) == {
        f"{rc.TERM_NOT_FITTED}: {rate_models.REWARD_EFFECT_KEY}: support": 1
    }
    steps = [c for c in rc.COMPARISONS if c.name in ("B2 against B1", "B3 against B2")]
    gains = rc.heldout_gains(scores[scores["fold"] < 2], steps)
    assert gains["gain_nats"].sum() == pytest.approx(row.gain_nats)
    (summary,) = rc.gain_summary(
        rc.heldout_gains(scores, reward), n_draws=0, seed=0
    ).itertuples()
    assert summary.comparison == "B3 against B1" and summary.reading == "group"
    assert summary.estimate == pytest.approx(3.5 / 8.0)


def test_a_group_comparison_whose_smaller_model_is_not_nested_is_refused():
    scores = pd.DataFrame([_score("big", 0, -10.0), _score("small", 0, -11.0)])
    scores.loc[1, "model_terms"] = '["session", "y"]'
    with pytest.raises(ValueError, match="are not all terms of big"):
        rc.heldout_gains(
            scores, [rc.Comparison("c", "group", "big", "q", "big", "small")]
        )


# --- The fold rule over session lengths, and what the settings refuse ---------------


def _visits(n: int) -> pd.DataFrame:
    """``n`` visits of two bins each."""
    return pd.DataFrame(
        {
            "bin_start_s": np.arange(2 * n, dtype=float),
            rate_models.UNIT: np.arange(2 * n) // 2,
        }
    )


@pytest.mark.parametrize("block_visits", [1, rc.BLOCK_VISITS, 10, None])
def test_every_fold_is_used_and_every_visit_is_held_out_once(block_visits):
    """For every session of 1 to 60 visits and every offset: a whole visit
    is in one fold (so held out once, in that fold's score); a session of
    ``n_folds`` visits or more has visits in every fold, a shorter one each
    visit in its own fold; and the blocks are at most ``block_visits``
    visits of consecutive visits."""
    n_folds = rc.N_FOLDS
    for n in range(1, 61):
        rows = _visits(n)
        for offset in range(n_folds):
            fold = rc.visit_folds(
                rows, n_folds=n_folds, block_visits=block_visits, offset=offset
            )
            per_visit = _visit_fold(rows, fold).to_numpy()
            used = set(per_visit.tolist())
            if n >= n_folds:
                assert used == set(range(n_folds)), (n, offset)
            else:
                assert len(used) == n, (n, offset)
            if block_visits is not None:
                runs = np.diff(
                    np.flatnonzero(np.r_[True, per_visit[1:] != per_visit[:-1], True])
                )
                assert runs.max() <= block_visits, (n, offset)


def test_the_settings_refuse_a_count_that_is_not_an_int_and_an_unknown_penalty():
    for bad in ({"n_folds": 2.5}, {"block_visits": 1.5}, {"n_folds": True}):
        with pytest.raises(ValueError, match="must be an int"):
            rc.HeldoutSettings(**bad)
    with pytest.raises(ValueError, match="penalties must be one of"):
        rc.HeldoutSettings(penalties="Held")
    cohort = _cohort(n_visits=25, keys=KEYS[:1])
    full = rate_fit.fit_visit_rate(cohort, model=B4, kind="SWR", settings=ANIMAL)
    with pytest.raises(ValueError, match="penalties must be one of"):
        sc.fold_fit(cohort, B4, "SWR", ANIMAL, "Held", full, rc.RATE)


def test_the_training_rows_carry_their_own_counts_and_design_rows_are_refused():
    cohort = _cohort(n_visits=25, keys=KEYS[:1])
    folds = _folds(cohort)
    key = KEYS[0]
    common = {key: np.ones(len(cohort[key].rows), bool)}
    train, held, _ = sc.fold_rows(cohort, folds, common, 0, [key], rc.RATE)
    rows = cohort[key].rows[folds[key] != 0]
    assert train[key].counts == {
        "bins_fold_training": len(rows),
        "events_fold_training": int(rows[rate_models.RESPONSE].sum()),
    }
    assert len(held[key]) == int((folds[key] == 0).sum())
    kind_rows = {
        key: rate_models.CohortRows(
            KIND_GIVEN_AN_EVENT,
            cohort[key].rows,
            {},
            design_rows=cohort[key].rows,
        )
    }
    with pytest.raises(ValueError, match="have no held-out score"):
        sc.fold_rows(kind_rows, folds, common, 0, [key], rc.RATE)


def test_the_figure_terms_are_comparisons_of_the_series():
    """Figure 4i and the behavior summary read the gains of
    ``rc.HELDOUT_TERMS``: each names a comparison the series makes, once."""
    declared = {c.name for c in rc.COMPARISONS}
    names = [name for _, name in rc.HELDOUT_TERMS]
    assert set(names) <= declared
    assert len(set(names)) == len(names) == 9
