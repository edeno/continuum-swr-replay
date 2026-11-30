"""The held-out comparison of the models of the rate series.

Every fitted number here is a simulation number: the fits run on synthetic
in-visit bins (``visit_rate_simulation.synthetic_visit_rows``) or on bins
whose events are drawn forward (``tests/support/_event_history_simulation.py``),
through the real cohort step, design builder and fitter.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest
from scipy.special import gammaln

from continuum_swr_replay.analysis.regression.likelihoods import Bernoulli, Poisson
from continuum_swr_replay.analysis.regression.newton import CONVERGED
from continuum_swr_replay.analysis.regression.sessions import fit_sessions
from continuum_swr_replay.analysis.regression.terms import (
    Offset,
    Slope,
    build_design,
    copy_name,
)
from continuum_swr_replay.analysis.replay_models.rate import (
    rate_series_comparison as rc,
)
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
from tests.support._event_history_simulation import (
    Planted,
    simulate_session,
    simulated_cohort,
)

ANIMAL = vr.VisitRateSettings(fit_by="animal")
DAY = vr.VisitRateSettings(fit_by="day")
KEYS = [("rat", "20200101", e) for e in ("02_r1", "04_r2", "06_r3")]
CLOCKS = scenarios.PlantedClocks(
    arrival=lambda s: -1.0 * np.exp(-np.asarray(s) / 0.3),
    leaving=lambda u: -0.5 * np.exp(-((np.asarray(u) / 0.2) ** 2)),
)


def _with_covariates(rows: pd.DataFrame, seed: int, missing=()) -> pd.DataFrame:
    """Synthetic visit covariates, one value per visit (the visits of
    ``missing`` have no qvals row)."""
    rng = np.random.default_rng(seed)
    visit = rows[vr.UNIT].to_numpy(dtype=int)
    n = int(visit.max()) + 1
    value = rng.uniform(0.2, 0.8, n)
    uncert = rng.uniform(0.01, 0.08, n)
    since_rule = (np.arange(n) % 40).astype(float)
    after_rule = (np.arange(n) >= 40).astype(float)
    entry = np.r_[True, rng.random(n - 1) < 0.15]
    entry[1:3] = False
    entry[3] = True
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


def _cohort(effect=None, *, n_visits=80, total=2500.0, seed=0, missing=(), keys=KEYS):
    """Sessions of synthetic bins whose counts are drawn from the clocks, a
    reward ratio of 1.5 and ``effect(rows)`` (a log rate added to every bin)."""
    rng = np.random.default_rng(seed)
    cohort = {}
    for i, key in enumerate(keys):
        rows = vs.synthetic_visit_rows(key, n_visits=n_visits, seed=seed + i, bin_s=0.1)
        rows = _with_covariates(rows, seed + 10 + i, missing)
        expected = scenarios.constant_ratio(
            rows, CLOCKS, log_ratio=float(np.log(1.5)), total=total
        ).expected
        if effect is not None:
            expected = expected * np.exp(effect(rows))
        rows["count"] = rng.poisson(expected).astype(float)
        cohort[key] = vs.synthetic_cohort_rows(rows, "SWR")
    return cohort


def _folds(cohort, heldout=None):
    return rc.session_folds(cohort, heldout or rc.HeldoutSettings())


# --- The score -------------------------------------------------------------------


def test_the_pointwise_log_likelihood_by_hand():
    y = np.array([0.0, 1.0, 2.0])
    eta = np.array([0.0, np.log(2.0), -1.0])
    exposure = np.array([1.0, 0.5, 2.0])
    mu = np.array([1.0, 1.0, 2.0 * np.exp(-1.0)])
    expected = y * np.log(mu) - mu - gammaln(y + 1)
    got = rc.pointwise_log_likelihood(Poisson(), y, eta, np.log(exposure))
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
        rc.pointwise_log_likelihood(Bernoulli(), yb, eta),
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
    per_visit = pd.Series(fold).groupby(rows[vr.UNIT].to_numpy())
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
    rows = vs.synthetic_visit_rows(KEYS[0], n_visits=60, seed=2, bin_s=0.1)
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
    # A short session: 23 visits, blocks of ceil(23 / 5) = 5, the last of 3.
    short = vs.synthetic_visit_rows(KEYS[0], n_visits=23, seed=2, bin_s=0.1)
    got = _visit_fold(short, rc.visit_folds(short, block_visits=10))
    np.testing.assert_array_equal(got.to_numpy(), np.arange(23) // 5)


def test_the_folds_follow_the_rows_in_any_order():
    rows = vs.synthetic_visit_rows(KEYS[0], n_visits=30, seed=2, bin_s=0.1)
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
    rows = vs.synthetic_visit_rows(KEYS[0], n_visits=3, seed=1, bin_s=0.1)
    fold = rc.visit_folds(rows, n_folds=5)
    _visit_fold(rows, fold)
    assert sorted(set(fold)) == [0, 1, 2]


# --- The training constants ----------------------------------------------------


def test_unit_rows_applies_the_constants_it_is_given():
    rows = _cohort(n_visits=20, missing=(4,))[KEYS[0]].rows
    spec = vr.on_b4("Q-surprise")
    model_rows, _ = vr.model_rows(rows, spec, ANIMAL)
    scale = {VALUE: {"visit_mean": 0.9, "visit_sd": 0.1, "rew_x_value_center": 0.7}}
    out, record = vr.unit_rows(
        {KEYS[0]: model_rows}, spec, ANIMAL, covariate_scale=scale
    )
    got = out[KEYS[0]]
    filled = model_rows[VALUE].isna().to_numpy()
    assert filled.any()
    np.testing.assert_allclose(got.loc[filled, VALUE], 0.9)
    np.testing.assert_allclose(
        got[vr.REW_X_VALUE], got[vr.REWARD] * (got[VALUE] - 0.7), rtol=1e-12
    )
    assert record["covariate_scale"][VALUE]["visit_mean"] == 0.9


def test_held_out_rows_are_scored_on_the_training_constants_not_their_own():
    """Each held-out row's score depends on its own covariates and the
    training fit only: scoring a part of the held-out rows gives each of its
    rows the same value as scoring them all. A design centered (or a missing
    value filled) on the held-out rows themselves would change with the part."""
    cohort = _cohort(n_visits=40, missing=(5, 17), seed=4)
    folds = _folds(cohort)
    spec = vr.on_b4("Q-surprise")
    key = KEYS[0]
    # The fold of a visit with no value in the first session.
    k = int(folds[key][(cohort[key].rows[vr.UNIT] == 5).to_numpy()][0])
    train = {
        key: dataclasses.replace(c, rows=c.rows.loc[folds[key] != k])
        for key, c in cohort.items()
    }
    fit = vr.fit_visit_rate(train, model=spec, kind="SWR", settings=ANIMAL)
    (record,) = fit.records
    assert record.status == CONVERGED
    held = cohort[key].rows.loc[folds[key] == k].reset_index(drop=True)
    prepared = rc.heldout_rows(held, spec, ANIMAL, record)
    missing = held[VALUE].isna().to_numpy()
    assert missing.any()
    train_mean = record.model_settings["covariate_scale"][VALUE]["visit_mean"]
    np.testing.assert_allclose(prepared.loc[missing, VALUE], train_mean)
    whole, _ = rc.score_rows(
        fit.design_of(record), record, prepared, key, Poisson(), vr.RESPONSE
    )
    first_visit = held[vr.UNIT] == held[vr.UNIT].iloc[0]
    part = rc.heldout_rows(held.loc[first_visit], spec, ANIMAL, record)
    alone, _ = rc.score_rows(
        fit.design_of(record), record, part, key, Poisson(), vr.RESPONSE
    )
    np.testing.assert_allclose(alone, whole[first_visit.to_numpy()], rtol=1e-12)
    # The same rows built as a design of their own would differ.
    own = vr.build_visit_rate_design(spec, prepared, ANIMAL)
    assert not np.allclose(
        own.build(prepared).X[:, 1:], fit.design_of(record).build(prepared).X[:, 1:]
    )


# --- The models compared ---------------------------------------------------------


def _history_cohort(n_visits=60, seed=5) -> dict:
    sessions = [
        simulate_session(key, n_visits=n_visits, seed=seed + i)
        for i, key in enumerate(KEYS[:2])
    ]
    return {
        key: dataclasses.replace(rows, rows=_with_covariates(rows.rows, seed + 10 + i))
        for i, (key, rows) in enumerate(simulated_cohort(sessions, "SWR").items())
    }


def _names(cohort, model) -> list[str]:
    own = {k: vr.model_rows(c.rows, model, ANIMAL)[0] for k, c in cohort.items()}
    rows = pd.concat(list(vr.unit_rows(own, model, ANIMAL)[0].values()))
    design = vr.build_visit_rate_design(model, rows.reset_index(drop=True), ANIMAL)
    return list(design.coef_names)


def test_each_question_leaves_out_its_own_terms_of_the_joint_model():
    assert rc.LEFT_OUT["Q-value"] == ("value", "rew:value")
    assert rc.LEFT_OUT["Q-surprise"] == ("rew:value",)
    assert rc.LEFT_OUT["Q-history"] == ("s(log(lag), by = R_past)",)
    assert rc.LEFT_OUT["Q-drift"] == ("s(trial)",)
    assert rc.LEFT_OUT["Q-uncertainty"] == ("uncert",)
    assert rc.LEFT_OUT["Q-rule-change"] == ("s(since_rule_change)",)
    assert rc.LEFT_OUT["Q-patch-switch"] == ("s(since_patch_switch)",)
    # The uncertainty beside the drift is read in the joint model, where the
    # drift is: it has no model of its own without the joint's terms.
    assert "Q-uncertainty-drift" not in rc.LEFT_OUT
    assert set(rc.DROP_ONE) == set(rc.LEFT_OUT)
    for question, spec in rc.DROP_ONE.items():
        assert spec.name not in vr.MODELS
        assert set(spec.terms) == set(vr.MODELS["joint"].terms) - set(
            rc.LEFT_OUT[question]
        )


def test_each_drop_one_design_is_the_joint_design_less_the_questions_columns():
    cohort = _history_cohort()
    joint = _names(cohort, "joint")
    base = _names(cohort, vr.BASE)
    for question, spec in rc.DROP_ONE.items():
        # The question's columns: those of the base and its left-out terms,
        # beyond the base.
        with_terms = vr.SeriesModel(
            "with",
            "question",
            "",
            (*vr.MODELS[vr.BASE].terms, *rc.LEFT_OUT[question]),
            vr.BASE,
        )
        own = [n for n in _names(cohort, with_terms) if n not in base]
        assert own, question
        assert _names(cohort, spec) == [n for n in joint if n not in own], question


def test_the_comparisons_are_the_base_chain_each_question_alone_and_adjusted():
    by = {c.name: c for c in rc.COMPARISONS}
    steps = [c for c in rc.COMPARISONS if c.reading == "step"]
    assert [(c.model, c.against) for c in steps] == [
        (f"B{i}", f"B{i - 1}") for i in range(1, 7)
    ]
    alone = {c.model: c.against for c in rc.COMPARISONS if c.reading == "alone"}
    assert alone == {
        name: spec.parent
        for name, spec in vr.MODELS.items()
        if spec.layer == "question"
    }
    adjusted = [c for c in rc.COMPARISONS if c.reading == "adjusted"]
    assert {c.question for c in adjusted} == set(rc.DROP_ONE)
    for c in adjusted:
        assert c.against == rc.DROP_ONE[c.question].name
        # Each gain is that of the question's own terms: value adjusted is
        # the joint model without rew:value against the joint model without
        # value and rew:value.
        larger = rc.DROP_ONE["Q-surprise"].name if c.question == "Q-value" else "joint"
        assert c.model == larger, c
    assert len(by) == len(rc.COMPARISONS)
    assert {m.name for m in rc.compared_models()} == set(vr.MODELS) | {
        s.name for s in rc.DROP_ONE.values()
    }


# --- The gains -------------------------------------------------------------------


def _score(model, fold, ll, events=2.0, scored=True, epoch="02_r1"):
    return {
        "fit_by": "animal",
        "kind": "SWR",
        "unit": "rat",
        "animal": "rat",
        "session_date": "20200101",
        "epoch": epoch,
        "fold": fold,
        "model": model,
        "n_folds": 5,
        "block_visits": 10,
        "penalties": "held",
        "fold_status": CONVERGED,
        "scored": scored,
        "reason": "" if scored else "no_baseline",
        "log_likelihood": ll if scored else np.nan,
        "n_bins": 10,
        "n_events": events,
        "at_risk_s": 1.5,
        "n_visits": 3,
        "n_bins_not_common": 0,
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
    comparison = rc.Comparison("big against small", "step", "q", "big", "small")
    (row,) = rc.heldout_gains(scores, [comparison]).itertuples()
    assert row.gain_nats == pytest.approx(1.0 + 0.5)
    assert row.n_events == 5.0
    assert row.gain_per_event == pytest.approx(1.5 / 5.0)
    assert row.n_session_folds == 3 and row.n_session_folds_scored == 2
    assert row.n_bins == 20 and row.at_risk_s == pytest.approx(3.0)
    assert row.n_visits == 6


def test_the_summary_over_animals_counts_the_animals_with_a_positive_gain():
    gains = pd.DataFrame(
        {
            "fit_by": "animal",
            "kind": "SWR",
            "n_folds": 5,
            "block_visits": 10,
            "penalties": "held",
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
    scores = rc.heldout_scores(
        cohort,
        models=[model, against],
        kind="SWR",
        settings=ANIMAL,
        heldout=rc.HeldoutSettings(penalties=penalties),
    )
    assert (scores["penalties"] == penalties).all()
    assert scores["scored"].all()
    comparison = rc.Comparison("c", "step", "q", model.name, against.name)
    (row,) = rc.heldout_gains(scores, [comparison]).itertuples()
    return row


B4 = vr.MODELS["B4"]


@pytest.mark.slow
def test_the_gain_of_an_added_slope_is_not_positive_without_a_planted_effect():
    """Nothing planted for the value: over twelve data sets the mean gain of
    the value's slope is not above zero; with a planted slope it is above
    zero in every one.

    Twelve data sets, not six: one null gain is about 1 nat wide, so the mean
    of six can be above zero by chance (simulation, blocks of 5 visits: the
    first six of these seeds give +0.22, the twelve -0.37 with standard error
    0.29; blocks of 10: -0.37 and -0.53 with standard error 0.23)."""
    spec = vr.on_b4("Q-value")
    null = [_gain(_cohort(seed=100 + 7 * s), spec, B4).gain_nats for s in range(12)]
    assert np.mean(null) < 0.0
    planted = [
        _gain(_cohort(lambda r: 1.5 * r[VALUE], seed=200 + 7 * s), spec, B4)
        for s in range(3)
    ]
    assert all(row.gain_nats > 0 for row in planted)


@pytest.mark.slow
def test_the_gain_of_the_history_curve_follows_what_is_planted():
    """B5 against B4 on events drawn forward: a planted self-excitation
    gives a positive gain; nothing planted gives a mean gain below zero over
    six data sets, with REML in each fold."""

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
        _gain(cohort(None, 300 + 7 * s), vr.MODELS["B5"], B4, penalties="reml")
        for s in range(6)
    ]
    assert np.mean([row.gain_nats for row in null]) < 0.0
    kernel = Planted(self_kernel={"SWR": lambda lag: 1.2 * np.exp(-lag / 0.3)})
    planted = _gain(cohort(kernel, 400), vr.MODELS["B5"], B4)
    assert planted.gain_nats > 0


@pytest.mark.slow
def test_the_penalties_chosen_in_each_fold_give_a_gain_close_to_the_held_ones():
    """A planted slope: the gain with the penalties chosen in each fold is
    within 2 % of the gain with them held (simulation: the slope is not a
    curve, so the held penalties of the clocks move its gain little)."""
    spec = vr.on_b4("Q-value")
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


def test_the_two_models_of_a_gain_must_have_the_same_held_out_rows():
    scores = pd.DataFrame([_score("big", 0, -10.0), _score("small", 0, -11.0)])
    scores.loc[1, "n_bins"] = 9
    comparison = rc.Comparison("c", "step", "q", "big", "small")
    with pytest.raises(ValueError, match="held-out rows differ"):
        rc.heldout_gains(scores, [comparison])


def _scores(cohort, models, settings=ANIMAL, **heldout):
    return rc.heldout_scores(
        cohort,
        models=models,
        kind="SWR",
        settings=settings,
        heldout=rc.HeldoutSettings(**heldout),
    )


def test_a_visit_with_a_neutral_filled_value_is_scored():
    cohort = _cohort(n_visits=30, missing=(4, 11))
    scores = _scores(cohort, [vr.on_b4("Q-value"), B4])
    assert scores["scored"].all() and (scores["n_bins_not_common"] == 0).all()
    total = sum(len(c.rows) for c in cohort.values())
    assert scores.groupby("model")["n_bins"].sum().eq(total).all()


def test_rows_a_model_cannot_read_are_left_out_of_both_models_and_counted():
    """A visit with no patch-switch count (not set to a neutral value): its
    bins are neither trained on nor scored by B4 or the patch-switch model."""
    cohort = _cohort(n_visits=30)
    key = KEYS[0]
    rows = cohort[key].rows.copy()
    gone = rows[vr.UNIT] == 6
    rows.loc[gone, SINCE_PATCH_SWITCH] = np.nan
    cohort[key] = dataclasses.replace(cohort[key], rows=rows)
    scores = _scores(cohort, [vr.on_b4("Q-patch-switch"), B4])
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
    start = {vr.ARRIVAL_TERM: 3.0}
    fit = vr.fit_visit_rate(
        cohort,
        model="B4",
        kind="SWR",
        settings=dataclasses.replace(ANIMAL, start_log_penalties=start),
    )
    (record,) = fit.records
    assert record.log_penalty[vr.ARRIVAL_TERM]["set"] == "reml"
    assert record.model_settings["start_log_penalties"] == start
    cold = vr.fit_visit_rate(cohort, model="B4", kind="SWR", settings=ANIMAL)
    (cold_record,) = cold.records
    assert record.log_penalty[vr.ARRIVAL_TERM]["log_penalty"] == pytest.approx(
        cold_record.log_penalty[vr.ARRIVAL_TERM]["log_penalty"], abs=0.05
    )
    with pytest.raises(ValueError, match="start_log_penalties of curves"):
        vr.model_terms("B0", dataclasses.replace(ANIMAL, start_log_penalties=start))


def test_a_full_fit_of_another_model_is_refused():
    cohort = _cohort(n_visits=25, keys=KEYS[:1])
    full = vr.fit_visit_rate(cohort, model="B3", kind="SWR", settings=ANIMAL)
    with pytest.raises(ValueError, match="same model, kind and settings"):
        rc.fold_fit(cohort, B4, "SWR", ANIMAL, "held", full)


def _fold_coefficients(cohort, folds, k, penalties, full):
    common = {key: np.ones(len(c.rows), bool) for key, c in cohort.items()}
    train, _, _ = rc.fold_rows(cohort, folds, common, k, list(cohort))
    (record,) = rc.fold_fit(train, B4, "SWR", ANIMAL, penalties, full).records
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
    full = vr.fit_visit_rate(cohort, model=B4, kind="SWR", settings=ANIMAL)
    before = _fold_coefficients(cohort, folds, k, penalties, full)
    after = _fold_coefficients(changed, folds, k, penalties, full)
    np.testing.assert_array_equal(before, after)
    if penalties == "reml":
        refit = vr.fit_visit_rate(changed, model=B4, kind="SWR", settings=ANIMAL)
        again = _fold_coefficients(changed, folds, k, penalties, refit)
        np.testing.assert_allclose(again, before, atol=1e-3)


DAYS = [("rat", d, e) for d in ("20200101", "20200102") for e in ("02_r1", "04_r2")]


def test_the_day_unit_scores_each_day_with_its_own_fit():
    cohort = _cohort(n_visits=25, keys=DAYS)
    scores = _scores(cohort, [vr.on_b4("Q-value"), B4], settings=DAY)
    assert scores["scored"].all()
    assert set(scores["unit"]) == {"rat/20200101", "rat/20200102"}
    assert (scores["unit"] == scores["animal"] + "/" + scores["session_date"]).all()
    comparison = rc.Comparison("c", "alone", "q", "Q-value on B4", "B4")
    gains = rc.heldout_gains(scores, [comparison])
    assert sorted(gains["session_date"]) == ["20200101", "20200102"]
    assert (gains["epoch"] == "").all()


def test_a_day_without_training_rows_in_a_fold_is_counted_not_raised():
    """A day of one visit: its fold holds the whole day, which has no
    training rows there; that fold's score of the day is not made, with the
    reason, and the run goes on."""
    cohort = _cohort(n_visits=25, keys=DAYS[:3])
    key = DAYS[2]
    one = cohort[key].rows[cohort[key].rows[vr.UNIT] == 0].reset_index(drop=True)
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
    assert row.n_events == 40.0 and row.n_units_not_finite == 1
