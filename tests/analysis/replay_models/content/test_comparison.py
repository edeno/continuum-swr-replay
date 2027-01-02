"""The held-out comparison of the content series' models.

Every fitted number here is a simulation number: the shares are drawn by
the series' own simulator (``content.simulation.draw_response``) with
the noise of one draw per event (each event's content on one arm, drawn from
its expected shares) on synthetic sessions
(``_content_series_tables.synthetic_sessions``), and fitted by the series' fitter.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.regression.likelihoods import GroupedSoftmax
from continuum_swr_replay.analysis.replay_models import content_cohort as cc
from continuum_swr_replay.analysis.replay_models import series_comparison as sc
from continuum_swr_replay.analysis.replay_models.content import (
    comparison as csc,
)
from continuum_swr_replay.analysis.replay_models.content import design as content_design
from continuum_swr_replay.analysis.replay_models.content import fit as content_fit
from continuum_swr_replay.analysis.replay_models.content import models as content_models
from continuum_swr_replay.analysis.replay_models.content import (
    noise as cn,
)
from continuum_swr_replay.analysis.replay_models.content import (
    simulation as sim,
)
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from tests.support._content_series_tables import synthetic_sessions

KEYS = (("a1", "20200101", "02_r1"), ("a1", "20200102", "02_r1"))
ANIMAL = rate_models.VisitRateSettings(fit_by="animal")
#: The folds' penalties of the tests that are not about them (the default,
#: "reml", in the test of the scored and the not-scored events).
HELD = sc.HeldoutSettings(penalties="held")
#: The noise of one draw per event: every event's content on one arm.
ONE_DRAW = cn.NoiseParameters((0.0,), (50.0,), (0.0,))


def _rows(n_visits=40, seed=3, keys=KEYS) -> tuple[dict, float]:
    """One animal's No SWR rows, by session, and the cohort's ``L0``."""
    table, pe, visits = synthetic_sessions(
        keys, n_visits=n_visits, seed=seed, swr_share=0.0, no_overlap=True
    )
    cohort = cc.content_rows(
        table, pe, visits, reference_log_duration=cc.reference_log_duration(table)
    )
    return cohort.kind_rows("No SWR"), cohort.reference_log_duration


def _drawn(scenario="nothing", seed=0, **kwargs) -> dict:
    rows, reference = _rows(**kwargs)
    return sim.draw_response(
        rows, scenario, seed=seed, reference_log_duration=reference, noise=ONE_DRAW
    )


@pytest.fixture(scope="module")
def drawn() -> dict:
    return _drawn()


# --- The comparisons -----------------------------------------------------------------


def test_the_comparisons_mirror_the_rate_series_readings():
    by_reading: dict[str, list[str]] = {}
    for c in csc.COMPARISONS:
        by_reading.setdefault(c.reading, []).append(c.name)
    assert by_reading["step"] == [f"C{i} against C{i - 1}" for i in range(1, 7)]
    assert by_reading["alone"] == [
        "Q-familiarity against C6",
        "Q-history against Q-familiarity",
        "Q-value against C6",
        "Q-surprise against Q-value",
        "Q-relative-value against Q-value",
        "Q-recency-and-switch against C6",
        "Q-first-visit against C6",
        "Q-drift against C6",
        "Q-uncertainty against Q-drift",
        "Q-rule-change against C6",
    ]
    # Q-value's adjusted reading: the joint model without the surprise terms
    # (which read the value) against it without the value too
    assert by_reading["adjusted"] == [
        "joint against joint without Q-familiarity",
        "joint against joint without Q-history",
        "joint without Q-surprise against joint without Q-value",
        "joint against joint without Q-surprise",
        "joint against joint without Q-recency-and-switch",
        "joint against joint without Q-drift",
        "joint against joint without Q-rule-change",
        "joint:prev against joint:prev without prev_other_arm",
        "joint:prev against joint:prev without prev_self_arm",
        *(
            f"{name} against joint"
            for name in content_models.VARIANTS
            if name not in content_models.NOT_NESTED
        ),
        f"{content_models.FIRST_VISIT_MODEL} against "
        "joint without the patch-switch curves",
    ]
    assert by_reading["rival"] == [
        "Q-value against Q-history",
        f"{content_models.FIRST_VISIT_MODEL} against joint",
    ]
    assert by_reading["group"] == [
        "C6 with the slow curves against C6",
        "joint against joint without the slow curves",
        "C4 against C2",
        "joint:prev against joint",
        *(f"joint against {name}" for name in content_models.REDUCED_FORMS),
    ]
    # each drop-one model is the joint model less its question's own terms
    # and the terms that need them (the surprise needs the value)
    joint = set(content_models.MODELS["joint"].terms)
    surprise = set(content_models.SURPRISE_KEYS.values())
    for question, left in csc.LEFT_OUT.items():
        own = set(content_models.MODELS[question].added(content_models.MODELS))
        assert set(left) == (own | surprise if question == "Q-value" else own)
        assert set(csc.DROP_ONE[question].terms) == joint - set(left)
    assert csc.REWARD_ON_VISIT == (
        *content_models.REW_KEYS.values(),
        *content_models.REWARD_EFFECT_KEYS.values(),
    )
    assert set(csc.GROUP["alone"].terms) == {
        *content_models.MODELS["C6"].terms,
        *csc.SLOW_CURVES,
    }
    names = {m.name for m in csc.compared_models()}
    assert {n for c in csc.COMPARISONS for n in (c.model, c.against)} <= names


def test_every_comparison_but_a_rival_is_nested_as_it_reads_its_models():
    """The check the held-out summary makes, on the table, before any run:
    the reduced form with one drift curve on the far wells is the joint model
    with its four drift curves by place equal, so it reads that curve as
    replaced."""
    terms = {m.name: m.terms for m in csc.compared_models()}
    errors = [
        sc.nesting_error(c, terms[c.model], terms[c.against]) for c in csc.COMPARISONS
    ]
    assert [e for e in errors if e] == []
    (drift,) = [
        c for c in csc.COMPARISONS if c.against == "joint with drift on far wells only"
    ]
    assert drift.replaced == (content_models.DRIFT_FAR_KEY,)


# --- The folds -----------------------------------------------------------------------


def test_every_row_of_an_event_and_every_event_of_a_visit_is_in_one_fold(drawn):
    folds = sc.session_folds(drawn, sc.HeldoutSettings(), csc.CONTENT)
    for key, rows in drawn.items():
        fold = pd.Series(folds[key])
        assert (fold.groupby(rows[cc.UNIT].to_numpy()).nunique() == 1).all()
        per_visit = fold.groupby(rows[cc.VISIT].to_numpy())
        assert (per_visit.nunique() == 1).all()
        assert set(fold) == set(range(sc.N_FOLDS))
        # blocks of 5 consecutive visits with events, in rotation
        visits = rows.groupby(cc.VISIT)[cc.EVENT_START].min().sort_values().index
        order = per_visit.first().loc[visits].to_numpy()
        runs = np.diff(np.flatnonzero(np.r_[True, order[1:] != order[:-1], True]))
        assert runs.max() <= sc.BLOCK_VISITS


# --- The score -----------------------------------------------------------------------


def test_an_events_score_is_its_shares_log_likelihood_under_the_fitted_shares(drawn):
    """By hand: p = softmax of the fit's linear predictor over the event's
    nine rows, l = sum y log p; the held-out rows' reward levels by place
    centered on the training unit's mean of rew (decision 13), not on their
    own."""
    key = KEYS[0]
    folds = sc.session_folds(drawn, sc.HeldoutSettings(), csc.CONTENT)
    train = {k: r.loc[folds[k] != 0].reset_index(drop=True) for k, r in drawn.items()}
    held = drawn[key].loc[folds[key] == 0].reset_index(drop=True)
    fit = content_fit.fit_content_series(
        train, model="C3", kind="No SWR", settings=ANIMAL, collinearity=False
    )
    (record,) = fit.records
    scores, reasons, reason = csc.score_events(fit, record, held, key)
    assert reason == "" and (reasons == "").all()
    centers = content_design.unit_centers(record.model_settings["covariate_scale"])
    trained = centers[content_design.LEVEL_CENTERS["rew"]]
    own = held.loc[held[cc.CUR] == 1, cc.REW_X_PLACE["current"]].mean()
    assert abs(own - trained) > 1e-3
    prepared = content_design.event_columns(
        held, fit.spec, fit.settings, centers=centers
    )
    eta = fit.design_of(record).linear_predictor(record, prepared, key).eta
    for event, rows in held.groupby(cc.UNIT):
        at = rows.index.to_numpy()
        p = np.exp(eta[at]) / np.exp(eta[at]).sum()
        expected = float(np.sum(rows[cc.RESPONSE].to_numpy() * np.log(p)))
        assert scores[event] == pytest.approx(expected, rel=1e-10)
    # the family's log likelihood, the same number
    np.testing.assert_allclose(
        scores.sum(),
        GroupedSoftmax()
        .log_likelihood(held[cc.RESPONSE].to_numpy(), eta, held[cc.UNIT].to_numpy())
        .sum(),
        rtol=1e-10,
    )


def test_an_event_reading_a_level_the_fit_left_out_is_not_scored_and_counted():
    """No training event of the first session has content on arm 8, so its
    arm level has no finite maximum there and the fitter leaves it out: every
    held-out event of that session reads that level, and none is scored; the
    other session's events are."""
    drawn = _drawn()
    folds = sc.session_folds(drawn, sc.HeldoutSettings(), csc.CONTENT)
    key, other = KEYS
    rows = drawn[key].copy()
    training = folds[key] != 0
    on_8 = rows[cc.UNIT].isin(
        rows.loc[training & (rows[cc.ARM] == 8) & (rows[cc.RESPONSE] == 1), cc.UNIT]
    )
    # move those training events' content to arm 7
    moved = on_8.to_numpy() & np.isin(rows[cc.ARM], (7, 8))
    rows.loc[moved, cc.RESPONSE] = 1.0 - rows.loc[moved, cc.RESPONSE]
    drawn = {**drawn, key: rows}
    scores = csc.heldout_scores(
        drawn, models=["C0", "C1"], kind="No SWR", settings=ANIMAL, heldout=HELD
    )
    fold0 = scores[scores["fold"] == 0].set_index(["model", "epoch", "session_date"])
    for model in ("C0", "C1"):
        mine = fold0.loc[(model, key[2], key[1])]
        assert not mine["scored"] and mine["reason"] == "no event scored"
        assert mine["n_events"] == 0
        n_held = mine["n_events_held_out"]
        assert n_held == drawn[key].loc[folds[key] == 0, cc.UNIT].nunique() > 0
        assert json.loads(mine["why_not_scored"]) == {
            "level not in the fit: candidate_arm": n_held
        }
        left = json.loads(mine["terms_left_out"])
        assert list(left) == ["arm:session"]
        assert left["arm:session"].startswith("coefficient candidate_arm[8]@")
        theirs = fold0.loc[(model, other[2], other[1])]
        assert theirs["scored"] and theirs["n_events_not_scored"] == 0
        assert json.loads(theirs["terms_left_out"]) == {}
    # the session-fold has no gain, with the reason; the other one has one
    (gain,) = csc.heldout_gains(
        scores[scores["fold"] == 0],
        [c for c in csc.COMPARISONS if c.reading == "step"][:1],
    ).itertuples()
    assert gain.n_session_folds_with_gain == 1
    assert json.loads(gain.why_no_gain_by_session_fold) == {
        "not scored: C1: no event scored": 1
    }


def test_a_training_fold_without_content_on_arm_0_drops_only_arm_0():
    """No training event of the first session has content on arm 0: the
    session's reference in the training fit is an arm with content, so only
    arm 0's level is left out (before the reference rule every other arm's
    level was, and the session's training events left the fit). Every
    held-out event of the session reads arm 0's level and is not scored."""
    drawn = _drawn()
    folds = sc.session_folds(drawn, sc.HeldoutSettings(), csc.CONTENT)
    key, other = KEYS
    rows = drawn[key].copy()
    training = folds[key] != 0
    on_0 = rows[cc.UNIT].isin(
        rows.loc[training & (rows[cc.ARM] == 0) & (rows[cc.RESPONSE] == 1), cc.UNIT]
    )
    # move those training events' content to arm 6
    moved = on_0.to_numpy() & np.isin(rows[cc.ARM], (0, 6))
    rows.loc[moved, cc.RESPONSE] = 1.0 - rows.loc[moved, cc.RESPONSE]
    assert rows.loc[training & (rows[cc.ARM] == 0), cc.RESPONSE].sum() == 0
    drawn = {**drawn, key: rows}
    scores = csc.heldout_scores(
        drawn, models=["C1"], kind="No SWR", settings=ANIMAL, heldout=HELD
    )
    fold0 = scores[scores["fold"] == 0].set_index(["model", "epoch", "session_date"])
    mine = fold0.loc[("C1", key[2], key[1])]
    left = json.loads(mine["terms_left_out"])
    assert list(left) == ["arm:session"]
    assert left["arm:session"].startswith(f"coefficient {cc.ARM}[0]@")
    assert json.loads(mine["why_not_scored"]) == {
        "level not in the fit: candidate_arm": mine["n_events_held_out"]
    }
    theirs = fold0.loc[("C1", other[2], other[1])]
    assert theirs["scored"] and json.loads(theirs["terms_left_out"]) == {}


def test_the_scored_and_the_not_scored_events_are_the_held_out_events(drawn):
    scores = csc.heldout_scores(
        drawn, models=["C0", "C1"], kind="No SWR", settings=ANIMAL
    )
    assert (
        scores["n_events"] + scores["n_events_not_scored"]
        == scores["n_events_held_out"]
    ).all()
    total = sum(r[cc.UNIT].nunique() for r in drawn.values())
    per_model = scores.groupby("model")["n_events_held_out"].sum()
    assert (per_model == total).all()
    assert (scores["n_events_not_common"] == 0).all()


def test_two_models_that_scored_different_events_have_no_gain():
    scores = pd.DataFrame(
        {
            "fit_by": "animal",
            "kind": "No SWR",
            "unit": "a",
            "n_folds": 5,
            "block_visits": 5,
            "penalties": "held",
            "animal": "a",
            "session_date": "d",
            "epoch": "e",
            "fold": [0, 0, 1, 1],
            "model": ["big", "small", "big", "small"],
            "model_terms": [
                json.dumps(["arm:session", "place"]),
                json.dumps(["arm:session"]),
            ]
            * 2,
            "terms_left_out": "{}",
            "scored": True,
            "reason": "",
            "log_likelihood": [-10.0, -12.0, -9.0, -9.5],
            "n_events": [5.0, 5.0, 4.0, 5.0],
            "n_rows": [45, 45, 36, 45],
            "n_visits": 2,
            "n_events_held_out": 5,
            "n_events_not_scored": [0, 0, 1, 0],
            "events_scored": ["x", "x", "y", "x"],
            "n_events_not_common": 0,
            "n_train_events_not_common": 0,
        }
    )
    comparison = sc.Comparison("c", "step", "big", "q", "big", "small")
    (row,) = csc.heldout_gains(scores, [comparison]).itertuples()
    assert row.gain_nats == pytest.approx(2.0)
    assert row.gain_per_event == pytest.approx(0.4)
    assert row.n_session_folds_with_gain == 1
    assert json.loads(row.why_no_gain_by_session_fold) == {
        "rows scored differ: big and small": 1
    }
    (summary,) = csc.gain_summary(
        csc.heldout_gains(scores, [comparison]), n_draws=0, seed=0
    ).itertuples()
    assert summary.n_events == 5.0 and summary.n_units_part_of_session_folds == 1


def test_the_held_out_event_counts_are_over_every_session_fold():
    """A unit with five session-folds, four of them without a gain (no event
    scored in either model): its held-out events and those not scored are
    counted over all five, as the not-common counts are; the gain and its
    events are those of the one session-fold with a gain."""
    failed = np.arange(5) >= 1
    scores = pd.DataFrame(
        {
            "fit_by": "day",
            "kind": "SWR",
            "unit": "a/d1",
            "n_folds": 5,
            "block_visits": 5,
            "penalties": "held",
            "animal": "a",
            "session_date": "d1",
            "epoch": "e",
            "fold": np.tile(np.arange(5), 2),
            "model": np.repeat(["C1", "C0"], 5),
            "model_terms": np.repeat(
                [json.dumps(["arm", "place"]), json.dumps(["arm"])], 5
            ),
            "terms_left_out": "{}",
            "scored": np.tile(~failed, 2),
            "reason": np.tile(np.where(failed, "no event scored", ""), 2),
            "log_likelihood": np.r_[
                np.where(failed, np.nan, -10.0), np.where(failed, np.nan, -11.0)
            ],
            "n_events": np.tile(np.where(failed, 0.0, 20.0), 2),
            "n_rows": np.tile(np.where(failed, 0, 180), 2),
            "n_visits": np.tile(np.where(failed, 0, 5), 2),
            "n_events_held_out": 20,
            "n_events_not_scored": np.tile(np.where(failed, 20, 0), 2),
            "events_scored": np.tile(np.where(failed, "", "x"), 2),
            "n_events_not_common": 0,
            "n_train_events_not_common": 0,
        }
    )
    comparison = sc.Comparison("c", "step", "C1", "q", "C1", "C0")
    gains = csc.heldout_gains(scores, [comparison])
    (row,) = gains.itertuples()
    assert row.gain_nats == pytest.approx(1.0) and row.n_events == 20.0
    assert row.n_events_held_out == 100 and row.n_events_not_scored == 80
    (summary,) = csc.gain_summary(gains, n_draws=0, seed=0).itertuples()
    assert summary.n_events == 20.0
    assert summary.n_events_held_out == 100 and summary.n_events_not_scored == 80


def test_the_previous_events_shares_are_read_from_the_rows_in_one_fold():
    """``joint:prev``'s columns are in the rows; every event of a visit is
    in one fold, so the previous event of a held-out event is held out."""
    table, pe, visits = synthetic_sessions(
        KEYS[:1], n_visits=30, seed=5, swr_share=0.5, no_overlap=True
    )
    cohort = cc.content_rows(
        table, pe, visits, reference_log_duration=cc.reference_log_duration(table)
    )
    both = content_design.with_previous_events(
        {k: cohort.kind_rows(k) for k in ("SWR", "No SWR")}
    )
    rows = both["No SWR"][KEYS[0]]
    fold = csc.event_folds(rows, 5, 5, 0)
    assert (pd.Series(fold).groupby(rows[cc.VISIT].to_numpy()).nunique() == 1).all()
    # each event with an earlier No SWR event in its visit: its columns are
    # that event's shares (found by hand: the latest one ended by its start),
    # and that event is in its fold
    events = rows.groupby(cc.UNIT, sort=False).first()
    fold_of = pd.Series(fold, index=rows[cc.UNIT].to_numpy()).groupby(level=0).first()
    shares = rows.pivot(index=cc.UNIT, columns=cc.ARM, values=cc.RESPONSE)
    checked = 0
    for event, row in events.iterrows():
        earlier = events[
            (events[cc.VISIT] == row[cc.VISIT])
            & (events[cc.EVENT_END] <= row[cc.EVENT_START])
        ]
        mine = rows[rows[cc.UNIT] == event]
        if earlier.empty:
            assert mine[content_models.PREV_SELF_LAG].isna().all()
            assert (mine[content_models.PREV_SELF] == 0).all()
            continue
        previous = earlier[cc.EVENT_END].idxmax()
        np.testing.assert_allclose(
            mine[content_models.PREV_SELF].to_numpy(),
            shares.loc[previous, mine[cc.ARM]].to_numpy(),
        )
        np.testing.assert_allclose(
            mine[content_models.PREV_SELF_LAG],
            row[cc.EVENT_START] - earlier.loc[previous, cc.EVENT_END],
        )
        assert fold_of[previous] == fold_of[event]
        checked += 1
    assert checked > 10


# --- The gains on planted data -------------------------------------------------------


def _small(name: str, *keys: str) -> content_models.ContentModel:
    """The smallest model that shows a gain: the session's arm effects, the
    places and ``keys``."""
    return content_models.ContentModel(
        name,
        "question",
        f"a test's smallest model with {list(keys)}",
        (content_models.ARM_SESSION_KEY, content_models.PLACE_KEY, *keys),
        None,
    )


def _comparison(model, against, reading="alone") -> sc.Comparison:
    return sc.Comparison(
        f"{model.name} against {against.name}",
        reading,
        model.name,
        model.question,
        model.name,
        against.name,
    )


#: The planted size: three times the simulator's moderate size (a value slope
#: of -0.9 per SD of the leaf rows; a history curve of -0.9 at lag 1), so that
#: one data set of about 500 one-draw events shows it.
SCALE = 3.0
#: The smallest models of the value's and the history's gains and of their
#: rival: the places alone, with the value, with the familiarity, and with
#: the familiarity and the history (the base's clock curves planted flat).
PLACES = _small("places")
VALUE = _small("value", content_models.VALUE_KEY)
FAMILIARITY = _small("familiarity", content_models.FAMILIARITY_KEY)
HISTORY = _small("history", content_models.FAMILIARITY_KEY, content_models.HISTORY_KEY)
_GAINS = (
    _comparison(VALUE, PLACES),
    _comparison(HISTORY, FAMILIARITY),
    _comparison(VALUE, HISTORY, "rival"),
)
#: The seeds each planted gain is read on (every one must hold).
GAIN_SEEDS = (1, 2, 3)


def _planted_gains(monkeypatch, planted: tuple[str, ...], seed: int) -> pd.Series:
    """The gains per held-out event of the value, of the history and of the
    rival, at the animal, penalties held, on two sessions of 80 visits (about
    500 No SWR events) with ``planted`` scaled by :data:`SCALE`, no visit
    deviation and the base's clock curves flat, by name (``"value against
    places"``, ``"history against familiarity"``, ``"value against
    history"``)."""
    monkeypatch.setitem(sim.VISIT_SD, "No SWR", 0.0)
    for name in ("arrival_curve", "leaving_curve"):
        monkeypatch.setattr(sim, name, lambda t: np.zeros(np.shape(t)))
    for key in planted:
        effect = sim.EFFECTS[key]
        scaled = (
            (lambda x, e=effect: SCALE * e(x)) if callable(effect) else SCALE * effect
        )
        monkeypatch.setitem(sim.EFFECTS, key, scaled)
    rows, reference = _rows(n_visits=80, seed=seed)
    drawn = sim.draw_response(
        rows,
        sim.Scenario(planted, "planted"),
        seed=seed,
        reference_log_duration=reference,
        noise=ONE_DRAW,
    )
    scores = csc.heldout_scores(
        drawn,
        models=[PLACES, FAMILIARITY, VALUE, HISTORY],
        kind="No SWR",
        settings=ANIMAL,
        heldout=HELD,
    )
    gains = csc.heldout_gains(scores, _GAINS)
    assert (gains["why_no_gain"] == "").all()
    return gains.set_index("comparison")["gain_per_event"]


@pytest.mark.parametrize("seed", GAIN_SEEDS)
def test_a_planted_value_slope_gains_and_the_rival_favors_the_value(monkeypatch, seed):
    """Seeds 1 to 3 (the smallest models, 2026-12-12): the value's gain
    0.088, 0.082, 0.040 nats per event; the rival +0.082, +0.083, +0.042
    (the history model holds nothing of a value slope)."""
    gains = _planted_gains(monkeypatch, (content_models.VALUE_KEY,), seed=seed)
    assert 0.02 < gains["value against places"] < 0.12
    assert 0.02 < gains["value against history"] < 0.12


@pytest.mark.parametrize("seed", GAIN_SEEDS)
def test_a_planted_reward_history_makes_the_rival_favor_the_history(monkeypatch, seed):
    """Seeds 1 to 3 (the smallest models, 2026-12-12): the rival -0.045,
    -0.042, -0.062 nats per event (the history's gain 0.047, 0.042,
    0.069)."""
    gains = _planted_gains(monkeypatch, (content_models.HISTORY_KEY,), seed=seed)
    assert 0.02 < gains["history against familiarity"] < 0.12
    assert -0.12 < gains["value against history"] < -0.02


@pytest.mark.parametrize("seed", GAIN_SEEDS)
def test_with_nothing_planted_the_question_gains_are_about_zero(monkeypatch, seed):
    """Seeds 1 to 3 (the smallest models, 2026-12-12): the value's gain
    -0.000, -0.001, +0.000, the history's -0.002, +0.007, -0.005 nats per
    event, against 0.04 to 0.09 when planted; the test allows within 0.01 of
    zero."""
    gains = _planted_gains(monkeypatch, (), seed=seed)
    assert abs(gains["value against places"]) < 0.01
    assert abs(gains["history against familiarity"]) < 0.01


def test_the_common_rows_are_made_under_the_runs_settings(monkeypatch):
    """``_common`` makes the columns with the run's settings: a non-default
    clock constant reaches ``event_columns``."""
    rows, _ = _rows(n_visits=10)
    (one,) = list(rows.values())[:1]
    seen = []
    real = content_design.event_columns

    def spy(rows, spec, settings, **kwargs):
        seen.append(settings.axis_constant_s)
        return real(rows, spec, settings, **kwargs)

    monkeypatch.setattr(content_design, "event_columns", spy)
    settings = rate_models.VisitRateSettings(fit_by="animal", axis_constant_s=0.7)
    common = csc._common(one, [content_models.MODELS["C2"]], settings)
    assert common.all()
    assert seen == [0.7]


# --- The arms not visited recently, and the uncertainty -----------------------------


def test_the_arms_not_visited_recently_and_the_uncertainty_against_the_joint_model():
    """Decision C12's group, now Q-recency-and-switch's own terms (the recency
    curve and the patch-switch curves by place, the lead's decision of
    2026-12-11): its adjusted reading is the group's comparison. The
    uncertainty's readings are variants of the joint model (the direct test
    is ``joint:unc-visited`` against ``joint``)."""
    by_name = {c.name: c for c in csc.COMPARISONS}
    joint = content_models.MODELS["joint"].terms

    group = by_name[csc.NOT_VISITED_RECENTLY]
    assert group.reading == "adjusted" and group.model == "joint"
    assert csc.NOT_VISITED_RECENTLY_TERMS == (
        content_models.RECENCY_KEY,
        *content_models.NEVER_KEYS.values(),
        *content_models.PATCH_SWITCH_KEYS.values(),
    )
    smaller = csc.NOT_VISITED_RECENTLY_MODEL
    assert group.against == smaller.name
    assert smaller.terms == tuple(
        t for t in joint if t not in csc.NOT_VISITED_RECENTLY_TERMS
    )
    assert csc.NOT_VISITED_RECENTLY_ENTRY in csc.HELDOUT_ENTRIES
    # every entry reads a comparison of the series
    assert {c for _, c in csc.HELDOUT_ENTRIES} <= set(by_name)

    restricted = content_models.UNCERTAINTY_VISITED["joint"]
    beyond = by_name[f"{restricted.name} against joint"]
    assert beyond.reading == "adjusted"
    assert set(restricted.terms) - set(joint) == {
        content_models.UNCERTAINTY_VISITED_KEY
    }
    assert not any(
        c.reading == "rival" and "Q-recency" in c.model for c in csc.COMPARISONS
    )

    names = [m.name for m in csc.compared_models()]
    # the 18 models of the table, 7 drop-one, 2 slow-curve groups, joint:prev
    # and its 2 drops, the joint model without the switch curves, the 2
    # reduced forms and the 7 variants
    assert len(names) == len(set(names)) == 40
    assert {smaller.name, *content_models.VARIANTS} <= set(names)


# --- The previous event of each kind, adjusted ---------------------------------------


def test_each_previous_event_term_is_read_adjusted_for_the_other():
    """Two adjusted gains of ``joint:prev``: each against ``joint:prev``
    without one previous-event term, the other term kept; the group of both
    stays."""
    by_name = {c.name: c for c in csc.COMPARISONS}
    larger = csc.PREVIOUS_EVENT
    assert f"{larger.name} against joint" in by_name
    for column in (content_models.PREV_OTHER, content_models.PREV_SELF):
        smaller = csc.PREVIOUS_EVENT_DROP[column]
        comparison = by_name[f"{larger.name} against {smaller.name}"]
        assert comparison.reading == "adjusted"
        assert (comparison.model, comparison.against) == (larger.name, smaller.name)
        assert set(larger.terms) - set(smaller.terms) == {
            content_models.PREV_TERM_KEYS[column]
        }
        assert set(smaller.terms) < set(larger.terms)
        assert smaller.name not in content_models.MODELS
        assert smaller in csc.compared_models()
        assert column in {
            t.column
            for t in content_models.model_terms(larger, ANIMAL)
            if hasattr(t, "column")
        } - {
            t.column
            for t in content_models.model_terms(smaller, ANIMAL)
            if hasattr(t, "column")
        }
    other = by_name[
        f"{larger.name} against {csc.PREVIOUS_EVENT_DROP[content_models.PREV_OTHER].name}"
    ]
    assert "other kind" in other.question and "same kind" in other.question


def _same_kind_dependence(beta: float, seed: int = 5) -> dict:
    """No SWR shares drawn in time order with ``beta`` times the share the
    visit's previous No SWR event put on the arm; SWR shares drawn without
    any dependence. Each event's shares: 20 multinomial bins."""
    table, pe, visits = synthetic_sessions(
        KEYS, n_visits=120, swr_share=0.4, seed=seed, no_overlap=True
    )
    cohort = cc.content_rows(
        table, pe, visits, reference_log_duration=cc.reference_log_duration(table)
    )
    rng = np.random.default_rng(seed)
    arm_effects = np.array([0.0, 0.2, -0.1, 0.3, -0.2, 0.1, -0.5, -0.3, -0.4])
    by_kind = {}
    for kind in ("SWR", "No SWR"):
        drawn = {}
        for key, rows in cohort.kind_rows(kind).items():
            eta0 = arm_effects[rows[cc.ARM].to_numpy()] + 0.8 * rows[cc.CUR].to_numpy()
            eta0 = eta0.reshape(-1, 9)
            events = rows.groupby(cc.UNIT, sort=False).first()
            shares, last = np.zeros_like(eta0), {}
            for e in np.argsort(events[cc.EVENT_START].to_numpy(), kind="stable"):
                visit = events[cc.VISIT].iloc[e]
                weight = beta if kind == "No SWR" else 0.0
                p = np.exp(eta0[e] + weight * last.get(visit, np.zeros(9)))
                shares[e] = rng.multinomial(20, p / p.sum()) / 20
                last[visit] = shares[e]
            drawn[key] = rows.assign(**{cc.RESPONSE: shares.ravel()})
        by_kind[kind] = drawn
    return content_design.with_previous_events(by_kind)["No SWR"]


def test_a_same_kind_dependence_gains_held_out_and_the_other_kind_does_not():
    """Only a same-kind dependence is planted: the same-kind term's adjusted
    gain is positive in the animal and larger than the other-kind term's,
    which is below 0.01 nats per held-out event (about zero, or negative);
    the smallest models of the two terms (the places, with both terms and
    with one)."""
    sessions = _same_kind_dependence(beta=2.0)
    self_key = content_models.PREV_TERM_KEYS[content_models.PREV_SELF]
    other_key = content_models.PREV_TERM_KEYS[content_models.PREV_OTHER]
    larger = _small("prev", self_key, other_key)
    drops = {
        content_models.PREV_SELF: _small("prev without self", other_key),
        content_models.PREV_OTHER: _small("prev without other", self_key),
    }
    scores = csc.heldout_scores(
        sessions,
        models=[larger, *drops.values()],
        kind="No SWR",
        settings=ANIMAL,
        heldout=HELD,
    )
    comparisons = [_comparison(larger, m, "adjusted") for m in drops.values()]
    gains = csc.heldout_gains(scores, comparisons).set_index("against")
    same = gains.loc[drops[content_models.PREV_SELF].name]
    other = gains.loc[drops[content_models.PREV_OTHER].name]
    assert same["why_no_gain"] == "" and other["why_no_gain"] == ""
    values = (same["gain_per_event"], other["gain_per_event"])
    assert same["gain_per_event"] > 0, values
    assert other["gain_per_event"] < 0.01, values
    assert same["gain_per_event"] > other["gain_per_event"], values
