"""The content series' simulated response: its draw, its scenarios, its truth."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models import content_cohort as cc
from continuum_swr_replay.analysis.replay_models import visit_covariates
from continuum_swr_replay.analysis.replay_models.content import design as content_design
from continuum_swr_replay.analysis.replay_models.content import fit as content_fit
from continuum_swr_replay.analysis.replay_models.content import models as content_models
from continuum_swr_replay.analysis.replay_models.content import (
    noise as cn,
)
from continuum_swr_replay.analysis.replay_models.content import (
    simulation as sim,
)
from continuum_swr_replay.analysis.replay_models.content import (
    summaries as css,
)
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from tests.support._content_series_tables import synthetic_sessions

KEYS = (
    ("a1", "20200101", "02_r1"),
    ("a1", "20200101", "04_r2"),
    ("a1", "20200102", "02_r1"),
)
SETTINGS = rate_models.VisitRateSettings(fit_by="animal")


def _cohort(n_visits: int = 60, seed: int = 3, keys=KEYS) -> cc.ContentCohort:
    table, pe, visits = synthetic_sessions(keys, n_visits=n_visits, seed=seed)
    return cc.content_rows(
        table, pe, visits, reference_log_duration=cc.reference_log_duration(table)
    )


@pytest.fixture(scope="module")
def cohort() -> cc.ContentCohort:
    return _cohort()


def _draw(cohort, scenario, seed=0, kind="No SWR"):
    return sim.draw_response(
        cohort.kind_rows(kind),
        scenario,
        seed=seed,
        reference_log_duration=cohort.reference_log_duration,
    )


def test_drawn_shares_sum_to_one_per_event_and_only_the_response_changes(cohort):
    sessions = cohort.kind_rows("No SWR")
    drawn = _draw(cohort, "every_effect")
    assert list(drawn) == sorted(sessions)
    for key, rows in drawn.items():
        totals = rows.groupby(cc.UNIT)[cc.RESPONSE].sum()
        np.testing.assert_allclose(totals, 1.0)
        pd.testing.assert_frame_equal(
            rows.drop(columns=cc.RESPONSE), sessions[key].drop(columns=cc.RESPONSE)
        )
        assert not np.allclose(rows[cc.RESPONSE], sessions[key][cc.RESPONSE])


def test_seeds_reproduce_and_differ(cohort):
    a, b, c = (_draw(cohort, "every_effect", seed=s) for s in (1, 1, 2))
    for key in a:
        np.testing.assert_array_equal(a[key][cc.RESPONSE], b[key][cc.RESPONSE])
    assert any(not np.array_equal(a[k][cc.RESPONSE], c[k][cc.RESPONSE]) for k in a)
    sessions = cohort.kind_rows("No SWR")
    t1 = sim.truth_table(sessions, "every_effect", seed=1, settings=SETTINGS)
    t2 = sim.truth_table(sessions, "every_effect", seed=1, settings=SETTINGS)
    pd.testing.assert_frame_equal(t1, t2)


def test_scenarios_share_their_day_deviations(cohort):
    sessions = cohort.kind_rows("No SWR")
    one = sim.animal_context(sessions, seed=5)
    assert one.day_deviation == sim.animal_context(sessions, seed=5).day_deviation
    assert one.day_deviation != sim.animal_context(sessions, seed=6).day_deviation
    assert set(one.day_deviation) == {"20200101", "20200102"}


def test_the_expected_shares_are_the_softmax_of_the_linear_predictor(cohort):
    sessions = cohort.kind_rows("No SWR")
    scenario = sim.SCENARIOS["every_effect"]
    context = sim.animal_context(sessions, seed=0)
    expected = sim.expected_shares(sessions, scenario, context)
    for key, rows in sessions.items():
        eta = sim.linear_predictor(rows, scenario, context).reshape(-1, 9)
        softmax = np.exp(eta) / np.exp(eta).sum(axis=1, keepdims=True)
        np.testing.assert_allclose(expected[key], softmax.ravel())


def test_the_mean_of_many_draws_of_one_event_is_its_expected_share(cohort):
    (key, rows), *_ = cohort.kind_rows("SWR").items()
    middle = len(rows) // 9 // 2 * 9  # an event late enough to have a history
    one = rows.iloc[middle : middle + 9]
    n = 4000
    copies = pd.concat([one] * n, ignore_index=True)
    copies[cc.UNIT] = np.repeat(np.arange(n), 9)
    sessions = {key: copies}
    context = sim.animal_context(sessions, seed=0)
    scenario = sim.SCENARIOS["every_effect"]
    expected = sim.expected_shares(sessions, scenario, context)[key][:9]
    drawn = sim.draw_response(
        sessions, scenario, seed=0, reference_log_duration=np.log(0.08)
    )[key]
    shares = drawn[cc.RESPONSE].to_numpy().reshape(n, 9)
    se = shares.std(axis=0) / np.sqrt(n)
    assert np.all(np.abs(shares.mean(axis=0) - expected) <= 4 * se + 1e-9)
    # the event's expected shares are not flat: the test can fail
    assert expected.max() > 2 * expected.min()


def _length_adjusted(truth):
    """The truth of the length-adjusted variant (the planted value) and of any
    variant: a fit on shares drawn with a length term that does not differ
    along the covariates recovers it in either variant."""
    return truth[truth["variant"].isin(["length_adjusted", sim.ANY_VARIANT])]


def _value(table, estimand, scale="per_row_sd", fit_by="animal", variant=None):
    """A value's truth; for a role level, of ``variant`` (default: the
    length-adjusted one, which has no length part)."""
    row = table[
        (table["reading"] == "values")
        & (table["name"] == estimand)
        & (table["scale"] == scale)
        & (table["fit_by"] == fit_by)
        & table["variant"].isin([variant or "length_adjusted", sim.ANY_VARIANT])
    ]
    return row["truth"].to_numpy()


def test_a_planted_slope_is_b_per_raw_unit_and_b_times_the_unit_sd_per_sd(cohort):
    sessions = cohort.kind_rows("No SWR")
    context = sim.animal_context(sessions, seed=0)
    truth = sim.truth_table(
        sessions, "value_only", seed=0, settings=SETTINGS, fit_bys=("animal", "day")
    )
    b = sim.EFFECTS[content_models.VALUE_KEY] / context.slope_sd[cc.VALUE_ARM]
    np.testing.assert_allclose(_value(truth, "value_arm", "per_raw_unit"), b)
    # at the animal unit, per SD of its leaf rows is the planted size itself
    np.testing.assert_allclose(
        _value(truth, "value_arm", "per_row_sd"), sim.EFFECTS[content_models.VALUE_KEY]
    )
    # at a day, b times the SD over that day's leaf rows of the deviation
    # within the event
    day_rows = pd.concat(
        [r for k, r in sessions.items() if k[1] == "20200102"], ignore_index=True
    )
    deviation = content_design.within_event_deviation(day_rows, cc.VALUE_ARM)
    sd = float(np.std(deviation[day_rows[cc.LEAF] == 1]))
    day = truth[(truth["fit_by"] == "day") & (truth["session_date"] == "20200102")]
    np.testing.assert_allclose(_value(day, "value_arm", "per_row_sd", "day"), b * sd)
    np.testing.assert_allclose(_value(truth, "uncert_arm", "per_raw_unit"), 0.0)


def test_the_nothing_scenario_has_zero_truth_for_every_question_term(cohort):
    truth = sim.truth_table(
        cohort.kind_rows("No SWR"), "nothing", seed=0, settings=SETTINGS
    )
    # the base's readings, the current arm's level plus a clock curve and
    # the leaving curve's contrast at two times too
    base = truth["reading"].isin(["clock_curves", css.CURRENT_ARM_CLOCK_CURVES]) | (
        truth["name"].isin(["role_current", "role_previous", css.LEAVING_CONTRAST])
    )
    questions = truth[~base]
    assert len(questions) and questions["truth"].fillna(0.0).eq(0.0).all()
    # the base is planted
    assert (_value(truth, "role_current") > 0).all()
    clocks = truth[truth["reading"] == "clock_curves"]
    assert clocks["truth"].abs().max() > 0.1


def test_every_reading_has_a_truth_row_on_its_grid(cohort):
    truth = sim.truth_table(
        cohort.kind_rows("SWR"), "every_effect", seed=0, settings=SETTINGS
    )
    animal = truth[truth["fit_by"] == "animal"]
    values = animal[animal["reading"] == "values"]
    assert set(zip(values["name"], values["scale"], strict=True)) == {
        (e, s) for e in css.ESTIMANDS for s in css.SCALES
    }
    curves = animal[animal["reading"] != "values"]
    points = {
        (r, n): set(p["point"]) for (r, n), p in curves.groupby(["reading", "name"])
    }
    assert points[("lag_curves", "lag")] == set(map(float, rate_models.LAGS))
    assert points[("familiarity_curves", "lag")] == set(map(float, rate_models.LAGS))
    assert points[("recency_curves", "trials_since_last_visit")] == set(
        map(float, content_design.RECENCY_GRID)
    )
    assert points[("drift_curves", cc.TRIAL)] == set(rate_models.drift_grid())
    assert points[("clock_curves", cc.ARRIVAL)] == set(
        rate_models.clock_grid(cc.ARRIVAL, SETTINGS)
    )
    for count in (
        visit_covariates.SINCE_PATCH_SWITCH,
        visit_covariates.SINCE_RULE_CHANGE,
    ):
        assert points[("count_effect_curves", count)] == set(
            map(float, rate_models.COUNT_GRID[:-1])
        )


def test_the_planted_curves_are_the_truth_where_they_are_planted(cohort):
    sessions = cohort.kind_rows("No SWR")
    truth = sim.truth_table(sessions, "every_effect", seed=0, settings=SETTINGS)
    animal = _length_adjusted(truth[truth["fit_by"] == "animal"])
    lag = animal[animal["reading"] == "lag_curves"]
    np.testing.assert_allclose(
        lag["truth"], sim.EFFECTS[content_models.HISTORY_KEY](lag["point"])
    )
    count = animal[
        (animal["reading"] == "count_effect_curves")
        & (animal["name"] == visit_covariates.SINCE_RULE_CHANGE)
    ]
    np.testing.assert_allclose(
        count["truth"], sim.EFFECTS[content_models.RULE_CHANGE_KEY](count["point"])
    )
    # the level after the change is the curve's mean over the rows it acts on
    rows = pd.concat(list(sessions.values()), ignore_index=True)
    on = rows[cc.RULE_CHANGE_APPLIES] == 1
    level = sim.EFFECTS[content_models.RULE_CHANGE_KEY](
        rows.loc[on, visit_covariates.SINCE_RULE_CHANGE]
    ).mean()
    np.testing.assert_allclose(_value(truth, "after_rule_change"), level)
    np.testing.assert_allclose(_value(truth, "rew:cur"), sim.MODERATE)
    # the role level at the animal: planted plus the mean day deviation
    context = sim.animal_context(sessions, seed=0)
    mean_day = np.mean([d["current"] for d in context.day_deviation.values()])
    np.testing.assert_allclose(
        _value(truth, "role_current"), sim.ROLE_LEVELS["current"] + mean_day
    )


def test_the_draw_takes_the_calibrated_noise_of_its_kind(cohort):
    # a noise of one draw for every event gives one arm per event
    one = cn.NoiseParameters((0.0,), (50.0,), (0.0,))
    drawn = sim.draw_response(
        cohort.kind_rows("SWR"),
        "nothing",
        seed=0,
        reference_log_duration=cohort.reference_log_duration,
        noise=one,
    )
    for rows in drawn.values():
        assert np.isin(rows[cc.RESPONSE], (0.0, 1.0)).all()


def test_a_session_of_another_animal_is_refused(cohort):
    sessions = dict(cohort.kind_rows("SWR"))
    key = next(iter(sessions))
    other = ("a2", *key[1:])
    sessions[other] = sessions[key].assign(animal="a2")
    with pytest.raises(ValueError, match="one animal"):
        sim.animal_context(sessions, seed=0)


def test_the_planted_role_levels_are_on_the_role_rows_only(cohort):
    sessions = cohort.kind_rows("No SWR")
    context = sim.animal_context(sessions, seed=0)
    key = next(iter(sessions))
    rows = sessions[key]
    parts = sim.term_values(rows, sim.SCENARIOS["nothing"], context)
    role = rows[cc.ROLE].to_numpy()
    for name in ("current", "previous"):
        np.testing.assert_array_equal(
            parts["role"][role == name], sim.ROLE_LEVELS[name]
        )
        np.testing.assert_array_equal(
            parts["day"][role == name], context.day_deviation[key[1]][name]
        )
    other = ~np.isin(role, list(sim.ROLE_LEVELS))
    assert not parts["role"][other].any() and not parts["day"][other].any()
    assert set(parts) == {"baseline", "role", "length", "day", "arrival", "leaving"}


@pytest.mark.parametrize("scenario", ["nothing", "nothing_no_length"])
def test_a_role_level_is_the_unweighted_mean_of_its_day_values(cohort, scenario):
    """With no length term planted both variants' day values are the planted
    level plus the day's deviation; with the length term planted the
    unadjusted variant's are not known (the module's truth rule)."""
    sessions = cohort.kind_rows("SWR")
    context = sim.animal_context(sessions, seed=0)
    truth = sim.truth_table(
        sessions, scenario, seed=0, settings=SETTINGS, fit_bys=("animal", "day")
    )
    animal = truth[truth["fit_by"] == "animal"]
    for variant in sim.VARIANTS:
        days = animal[
            (animal["reading"] == "day_levels")
            & (animal["name"] == "role_current")
            & (animal["variant"] == variant)
        ].set_index("session_date")["truth"]
        assert sorted(days.index) == ["20200101", "20200102"]
        value = _value(truth, "role_current", variant=variant)
        if variant == "unadjusted" and sim.SCENARIOS[scenario].length:
            assert days.isna().all() and np.isnan(value).all()
            continue
        for day, level in days.items():
            planted = sim.ROLE_LEVELS["current"] + context.day_deviation[day]["current"]
            np.testing.assert_allclose(level, planted)
        # the animal's value is the plain mean of the days (not weighted by
        # their events: the first day has twice the sessions)
        np.testing.assert_allclose(value, days.mean())
    # a day fit has no day levels
    assert not (truth.loc[truth["fit_by"] == "day", "reading"] == "day_levels").any()


def test_the_length_term_is_planted_on_the_role_rows(cohort):
    sessions = cohort.kind_rows("SWR")
    context = sim.animal_context(sessions, seed=0)
    rows = next(iter(sessions.values()))
    part = sim.term_values(rows, sim.SCENARIOS["nothing"], context)["length"]
    role = rows[cc.ROLE].to_numpy()
    length = rows[cc.LEN].to_numpy()
    for name, slope in sim.LENGTH_SLOPES["SWR"].items():
        np.testing.assert_allclose(part[role == name], slope * length[role == name])
    assert not part[role == "other_leaf"].any()


def test_the_visit_deviation_is_shared_by_a_visits_events(cohort):
    rows = next(iter(cohort.kind_rows("No SWR").values()))
    v = sim.visit_deviation(rows, seed=0, kind="No SWR")
    keyed = pd.DataFrame(
        {"visit": rows[cc.VISIT], "arm": rows[cc.ARM], "v": v}
    ).groupby(["visit", "arm"])["v"]
    assert (keyed.nunique() == 1).all()
    assert 0.3 < keyed.first().std() < 0.9  # VISIT_SD of No SWR
    assert not sim.visit_deviation(rows, seed=0, kind="SWR").any()


def test_the_truth_has_every_unit_of_each_fit_by(cohort):
    sessions = cohort.kind_rows("SWR")
    truth = sim.truth_table(
        sessions, "nothing", seed=0, settings=SETTINGS, fit_bys=("animal", "day")
    )
    units = (
        truth[truth["reading"] != "day_levels"]
        .groupby("fit_by")[["animal", "session_date", "epoch"]]
        .apply(lambda t: set(map(tuple, t.drop_duplicates().to_numpy())))
    )
    assert units["animal"] == {("a1", "", "")}
    assert units["day"] == {("a1", d, "") for d in ("20200101", "20200102")}
    assert set(truth["kind"]) == {"SWR"}
    # by default the truth is of the animal unit only, as the runner's
    # default plan (the lead's decision of 2026-12-11)
    default = sim.truth_table(sessions, "nothing", seed=0, settings=SETTINGS)
    assert set(default["fit_by"]) == {"animal"}


def test_the_value_slope_is_planted_within_the_event(cohort):
    sessions = cohort.kind_rows("No SWR")
    scenario = sim.SCENARIOS["value_only"]
    context = sim.animal_context(sessions, seed=0)
    for rows in sessions.values():
        planted = sim.term_values(rows, scenario, context)[content_models.VALUE_KEY]
        events = rows[cc.UNIT].to_numpy()
        leaf = rows[cc.LEAF].to_numpy() == 1
        # zero on the trunk rows, summing to zero over each event's leaf rows
        assert not planted[~leaf].any()
        sums = pd.Series(planted[leaf]).groupby(events[leaf]).sum()
        np.testing.assert_allclose(sums, 0.0, atol=1e-12)


def test_a_scenario_of_an_unknown_term_is_refused():
    with pytest.raises(ValueError, match="no planted effect"):
        sim.Scenario(("s(nothing)",), "")


@pytest.mark.parametrize("seed", (4, 5))
def test_the_fit_recovers_the_planted_value_slope_and_role_levels(seed):
    cohort = _cohort(n_visits=150, seed=11, keys=KEYS[:2])
    sessions = cohort.kind_rows("No SWR")
    drawn = sim.draw_response(
        sessions,
        "value_only",
        seed=seed,
        reference_log_duration=cohort.reference_log_duration,
    )
    fit = content_fit.fit_content_series(
        drawn, model="Q-value", kind="No SWR", settings=SETTINGS
    )
    truth = sim.truth_table(sessions, "value_only", seed=seed, settings=SETTINGS)
    for estimand in ("value_arm", "role_current", "role_previous"):
        (row,) = css.unit_estimands(fit, estimand).itertuples()
        (planted,) = _value(truth, estimand)
        assert abs(row.estimate - planted) <= 3.3 * row.se, (estimand, row, planted)


def test_a_days_role_level_holds_its_deviation_and_its_curves_remainders(cohort):
    sessions = cohort.kind_rows("No SWR")
    scenario = sim.SCENARIOS["every_effect"]
    context = sim.animal_context(sessions, seed=0)
    truth = sim.truth_table(
        sessions, scenario, seed=0, settings=SETTINGS, fit_bys=("animal", "day")
    )
    day = "20200101"
    rows = [r for k, r in sessions.items() if k[1] == day]
    parts = [sim.term_values(r, scenario, context) for r in rows]
    cur = np.concatenate([r[cc.CUR].to_numpy() == 1 for r in rows])
    visited = np.concatenate([r[cc.OTH_VISITED].to_numpy() == 1 for r in rows])

    def joined(name):
        return np.concatenate([p[name] for p in parts])

    on_cur = sum(
        joined(n)[cur].mean() for n in ("arrival", "leaving", content_models.DRIFT_KEY)
    )
    on_visited = joined(content_models.RECENCY_KEY)[visited].mean()
    assert abs(on_cur) > 1e-3 and abs(on_visited) > 1e-4  # the test can fail
    deviation = context.day_deviation[day]
    of_day = truth[(truth["fit_by"] == "day") & (truth["session_date"] == day)]
    np.testing.assert_allclose(
        _value(of_day, "role_current", fit_by="day"),
        sim.ROLE_LEVELS["current"] + deviation["current"] + on_cur,
    )
    np.testing.assert_allclose(
        _value(of_day, "role_previous", fit_by="day"),
        sim.ROLE_LEVELS["previous"] + deviation["previous"],
    )
    # the recency curve's remainder is a level of the visited other arms,
    # which the familiarity curve holds at lag 1 (every visited arm has a
    # visit 1 back, a never-visited arm none; decision C11)
    familiar = of_day[of_day["reading"] == "familiarity_curves"].set_index("point")
    planted = sim.EFFECTS[content_models.FAMILIARITY_KEY](familiar.index.to_numpy())
    np.testing.assert_allclose(
        familiar["truth"].to_numpy() - planted,
        np.where(familiar.index == 1.0, on_visited, 0.0),
    )


def test_the_recency_curve_is_planted_on_the_visited_other_leaf_rows_only(cohort):
    sessions = cohort.kind_rows("No SWR")
    scenario = sim.SCENARIOS["recency_only"]
    context = sim.animal_context(sessions, seed=0)
    pooled = pd.concat(list(sessions.values()), ignore_index=True)
    visited = pooled[cc.OTH_VISITED].to_numpy() == 1
    planted = np.concatenate(
        [
            sim.term_values(r, scenario, context)[content_models.RECENCY_KEY]
            for r in sessions.values()
        ]
    )
    assert not planted[~visited].any()
    # centered over the animal's visited other-leaf rows
    np.testing.assert_allclose(planted[visited].mean(), 0.0, atol=1e-12)
    assert planted[visited].std() > 0.01


@pytest.mark.parametrize(("kind", "size"), [("SWR", 0.40), ("No SWR", 0.20)])
def test_uncertainty_only_plants_the_restricted_slope_by_hand(cohort, kind, size):
    """The uncertainty slope on the visited other leaf arms alone, of the size
    the real fits would need (per SD of its deviation over the animal's
    visited other-leaf rows): each visited row's uncertainty less its event's
    mean over those rows, times size / SD; zero on every other row. Its truth:
    the planted slope; joint's leaf slope has no known truth (another model);
    the recency curve's is zero."""
    sessions = cohort.kind_rows(kind)
    scenario = sim.SCENARIOS["uncertainty_only"]
    assert scenario.planted == (content_models.UNCERTAINTY_VISITED_KEY,)
    context = sim.animal_context(sessions, seed=0)
    pooled = pd.concat(list(sessions.values()), ignore_index=True)

    def by_hand(rows):
        on = rows[cc.OTH_VISITED].to_numpy() == 1
        u = rows[cc.UNCERT_ARM].to_numpy(dtype=float)
        frame = pd.DataFrame({"e": rows[cc.UNIT].to_numpy()[on], "u": u[on]})
        out = np.zeros(len(rows))
        out[on] = u[on] - frame.groupby("e")["u"].transform("mean").to_numpy()
        return out, on

    deviation, on = by_hand(pooled)
    sd = deviation[on].std()
    for rows in sessions.values():
        mine, visited = by_hand(rows)
        planted = sim.term_values(rows, scenario, context)
        np.testing.assert_allclose(
            planted[content_models.UNCERTAINTY_VISITED_KEY],
            size / sd * mine,
            atol=1e-12,
        )
        assert not planted[content_models.UNCERTAINTY_VISITED_KEY][~visited].any()
        assert content_models.RECENCY_KEY not in planted
    truth = sim.truth_table(sessions, scenario, seed=0, settings=SETTINGS)
    np.testing.assert_allclose(_value(truth, "uncert_visited_arm"), size)
    np.testing.assert_allclose(
        _value(truth, "uncert_visited_arm", "per_raw_unit"), size / sd
    )
    assert np.isnan(_value(truth, "uncert_arm", variant="length_adjusted")).all()
    animal = truth[truth["fit_by"] == "animal"]
    recency = animal[animal["reading"] == "recency_curves"]
    assert len(recency) and (recency["truth"] == 0).all()


# --- Recovery of each planted question term on a small unit --------------------

#: A gentle noise (no one-draw events, a Dirichlet-multinomial of high
#: concentration over the event's bins), so that a small unit has power.
GENTLE = cn.NoiseParameters((0.0,), (-20.0,), (6.0,))


@pytest.fixture(scope="module")
def recovery_rows():
    keys = (("a1", "20200101", "02_r1"), ("a1", "20200102", "02_r1"))
    table, pe, visits = synthetic_sessions(keys, n_visits=200, swr_share=0.0, seed=21)
    cohort = cc.content_rows(
        table, pe, visits, reference_log_duration=cc.reference_log_duration(table)
    )
    return cohort.kind_rows("No SWR"), cohort.reference_log_duration


#: The planted size is scaled by this in the recovery tests, so that a small
#: unit has the power to show a term attached to the wrong arm.
SCALE = 3.0


#: The smoothing bias allowed beyond a band: where a centered curve crosses
#: zero its band is nearly of zero width, and the penalized spline's small
#: misfit of the planted shape (0.013 at 6 trials for the recency curve,
#: the same in three data sets) shows there.
BIAS = 0.02


#: The seeds of each curve's recovery (every one must recover).
CURVE_SEEDS = (2, 3)


def _recovered(recovery_rows, key, model, monkeypatch, seed):
    sessions, reference = recovery_rows
    effect = sim.EFFECTS[key]
    monkeypatch.setitem(sim.EFFECTS, key, lambda x: SCALE * effect(x))
    monkeypatch.setitem(sim.VISIT_SD, "No SWR", 0.0)  # recovery, not coverage
    scenario = sim.Scenario((key,), key)
    drawn = sim.draw_response(
        sessions, scenario, seed=seed, reference_log_duration=reference, noise=GENTLE
    )
    fit = content_fit.fit_content_series(
        drawn, model=model, kind="No SWR", settings=SETTINGS, collinearity=False
    )
    assert fit.records[0].status == "converged"
    truth = sim.truth_table(sessions, scenario, seed=seed, settings=SETTINGS)
    return fit, _length_adjusted(truth[truth["fit_by"] == "animal"])


def _curve_recovered(curves, truth, reading, name, point="point") -> bool:
    """The truth is inside the simultaneous band at every point with data
    (within :data:`BIAS`); whether the band excludes zero somewhere (the
    test's power to fail)."""
    planted = truth[(truth["reading"] == reading) & (truth["name"] == name)]
    joined = curves.merge(
        planted[["point", "truth"]].rename(columns={"point": point}), on=point
    )
    joined = joined[joined["events"] > 0]
    assert len(joined) >= 3
    inside = (joined["low"] - BIAS <= joined["truth"]) & (
        joined["truth"] <= joined["high"] + BIAS
    )
    assert inside.all(), joined[[point, "estimate", "truth", "low", "high"]]
    return bool(((joined["low"] > 0) | (joined["high"] < 0)).any())


def _over_seeds(recovery_rows, monkeypatch, key, model, read) -> None:
    """Every seed of :data:`CURVE_SEEDS` recovers the curve (``read(fit,
    truth)`` asserts it and says whether the band excludes zero), and the
    band excludes zero in at least one (the planted curve is seen)."""
    seen = []
    for seed in CURVE_SEEDS:
        with monkeypatch.context() as m:
            fit, truth = _recovered(recovery_rows, key, model, m, seed)
        seen.append(read(fit, truth))
    assert any(seen)


def test_the_reward_history_curve_is_recovered(recovery_rows, monkeypatch):
    def read(fit, truth):
        curves = css.lag_curves(fit, seed=0)
        return _curve_recovered(curves, truth, "lag_curves", "lag", point="lag")

    _over_seeds(
        recovery_rows, monkeypatch, content_models.HISTORY_KEY, "Q-history", read
    )


def test_the_familiarity_curve_is_recovered(recovery_rows, monkeypatch):
    def read(fit, truth):
        curves = css.familiarity_curves(fit, seed=0)
        return _curve_recovered(curves, truth, "familiarity_curves", "lag", point="lag")

    _over_seeds(recovery_rows, monkeypatch, content_models.FAMILIARITY_KEY, "C6", read)


def test_the_recency_curve_is_recovered(recovery_rows, monkeypatch):
    def read(fit, truth):
        curves = css.recency_curves(fit, seed=0)
        return _curve_recovered(
            curves, truth, "recency_curves", "trials_since_last_visit"
        )

    _over_seeds(
        recovery_rows, monkeypatch, content_models.RECENCY_KEY, "Q-recency", read
    )


@pytest.mark.slow
def test_joint_unc_visited_recovers_the_planted_restricted_uncertainty_slope(
    recovery_rows, monkeypatch
):
    """``uncertainty_only_no_length`` (No SWR, its size times :data:`SCALE`):
    the model with every term and the restricted slope recovers the slope
    within its 99 % interval, and the interval excludes zero. Of the leak into
    the recency curve nothing is asserted (the power check measures it)."""
    sessions, reference = recovery_rows
    monkeypatch.setitem(sim.VISIT_SD, "No SWR", 0.0)
    sizes = dict(sim.EFFECTS[content_models.UNCERTAINTY_VISITED_KEY])
    sizes["No SWR"] *= SCALE
    monkeypatch.setitem(sim.EFFECTS, content_models.UNCERTAINTY_VISITED_KEY, sizes)
    scenario = sim.SCENARIOS["uncertainty_only_no_length"]
    drawn = sim.draw_response(
        sessions, scenario, seed=2, reference_log_duration=reference, noise=GENTLE
    )
    fit = content_fit.fit_content_series(
        drawn,
        model="joint:unc-visited",
        kind="No SWR",
        settings=SETTINGS,
        collinearity=False,
    )
    assert fit.records[0].status == "converged"
    truth = sim.truth_table(sessions, scenario, seed=2, settings=SETTINGS)
    (planted,) = _value(truth[truth["fit_by"] == "animal"], "uncert_visited_arm")
    assert planted == pytest.approx(0.6)
    (row,) = css.unit_estimands(fit, "uncert_visited_arm").itertuples()
    assert abs(row.estimate - planted) <= 2.58 * row.se, (row, planted)
    assert abs(row.estimate) > 2.58 * row.se


def test_the_drift_curve_is_recovered(recovery_rows, monkeypatch):
    def read(fit, truth):
        curves = css.drift_curves(fit, seed=0)
        return _curve_recovered(curves, truth, "drift_curves", cc.TRIAL)

    _over_seeds(recovery_rows, monkeypatch, content_models.DRIFT_KEY, "Q-drift", read)


@pytest.mark.parametrize(
    ("key", "model", "count", "level"),
    [
        (
            content_models.PATCH_SWITCH_KEY,
            "Q-patch-switch",
            visit_covariates.SINCE_PATCH_SWITCH,
            "after_patch_switch",
        ),
        (
            content_models.RULE_CHANGE_KEY,
            "Q-rule-change",
            visit_covariates.SINCE_RULE_CHANGE,
            "after_rule_change",
        ),
    ],
)
def test_a_count_curve_is_recovered(
    recovery_rows, monkeypatch, key, model, count, level
):
    """Seed 3's rule-change band holds zero everywhere (its truth is inside);
    seed 2's excludes it."""

    def read(fit, truth):
        curves = css.count_effect_curves(fit, count, seed=0)
        seen = _curve_recovered(
            curves, truth, "count_effect_curves", count, point=count
        )
        (row,) = css.unit_estimands(fit, level).itertuples()
        (planted,) = _value(truth, level)
        assert abs(row.estimate - planted) <= 3.5 * row.se
        return seen

    _over_seeds(recovery_rows, monkeypatch, key, model, read)


# --- The reward-effect curve (C4) ----------------------------------------------------


def test_the_reward_curve_is_planted_centered_on_the_rewarded_current_rows(cohort):
    sessions = cohort.kind_rows("No SWR")
    context = sim.animal_context(sessions, seed=0)
    scenario = sim.SCENARIOS["reward_curve_only"]
    pooled = pd.concat(list(sessions.values()), ignore_index=True)
    values = np.concatenate(
        [
            sim.term_values(r, scenario, context)[content_models.REWARD_EFFECT_KEY]
            for r in sessions.values()
        ]
    )
    rewarded = pooled[cc.REW_X_CUR].to_numpy() == 1
    assert rewarded.any()
    np.testing.assert_array_equal(values[~rewarded], 0.0)
    np.testing.assert_allclose(values[rewarded].mean(), 0.0, atol=1e-12)
    # a fall: early rewarded events are above the late ones
    t = pooled.loc[rewarded, cc.ARRIVAL].to_numpy()
    assert values[rewarded][t < 1.0].mean() > values[rewarded][t > 6.0].mean()
    assert sim.EFFECTS[content_models.REWARD_EFFECT_KEY](0.0) == pytest.approx(
        sim.MODERATE
    )
    for name in ("nothing", "familiarity_only", "history_only", "value_only"):
        assert content_models.REWARD_EFFECT_KEY not in sim.SCENARIOS[name].planted
    assert content_models.REWARD_EFFECT_KEY in sim.SCENARIOS["every_effect"].planted


def test_the_truth_of_the_reward_effect_and_its_value_at_the_events_times(cohort):
    sessions = cohort.kind_rows("No SWR")
    context = sim.animal_context(sessions, seed=0)
    pooled = pd.concat(list(sessions.values()), ignore_index=True)
    curve = sim.EFFECTS[content_models.REWARD_EFFECT_KEY]
    center = context.curve_center[content_models.REWARD_EFFECT_KEY]
    for scenario, level in (("every_effect", sim.MODERATE), ("nothing", 0.0)):
        truth = sim.truth_table(sessions, scenario, seed=0, settings=SETTINGS)
        truth = _length_adjusted(truth[truth["fit_by"] == "animal"])
        planted = scenario != "nothing"
        effect = truth[truth["reading"] == "reward_effect_curves"]
        expected = level + (curve(effect["point"].to_numpy()) - center) * planted
        np.testing.assert_allclose(effect["truth"], expected)
        # at the animal rew:cur is the planted level (the curve is centered)
        np.testing.assert_allclose(_value(truth, "rew:cur"), level, atol=1e-12)
        times = pooled.loc[pooled[cc.CUR] == 1, cc.ARRIVAL].to_numpy()
        at_events = level + (curve(np.clip(times, 0.0, 20.0)) - center) * planted
        np.testing.assert_allclose(
            _value(truth, css.REWARD_AT_EVENT_TIMES), at_events.mean()
        )


#: The seeds of the reward curve's recovery, and how many must recover.
REWARD_SEEDS = (1, 2, 3)
REWARD_RECOVERED = 3


def _reward_fit(recovery_rows, monkeypatch, seed, planted):
    """A C4 fit of one draw with ``planted`` (keys of ``EFFECTS``, each scaled
    by :data:`SCALE`; none: the scenario ``nothing``) and its truth."""
    sessions, reference = recovery_rows
    monkeypatch.setitem(sim.VISIT_SD, "No SWR", 0.0)
    for key in planted:
        effect = sim.EFFECTS[key]
        scaled = (
            (lambda x, e=effect: SCALE * e(x)) if callable(effect) else SCALE * effect
        )
        monkeypatch.setitem(sim.EFFECTS, key, scaled)
    scenario = sim.Scenario(tuple(planted), "the reward level and curve")
    drawn = sim.draw_response(
        sessions, scenario, seed=seed, reference_log_duration=reference, noise=GENTLE
    )
    fit = content_fit.fit_content_series(
        drawn, model="C4", kind="No SWR", settings=SETTINGS, collinearity=False
    )
    assert fit.records[0].status == "converged"
    truth = sim.truth_table(sessions, scenario, seed=seed, settings=SETTINGS)
    return fit, drawn, _length_adjusted(truth[truth["fit_by"] == "animal"])


def test_the_reward_curve_and_its_value_at_the_events_times_are_recovered(
    recovery_rows, monkeypatch
):
    recovered = 0
    for seed in REWARD_SEEDS:
        with monkeypatch.context() as m:
            fit, drawn, truth = _reward_fit(
                recovery_rows,
                m,
                seed,
                (content_models.REW_X_CUR_KEY, content_models.REWARD_EFFECT_KEY),
            )
        curves = css.reward_effect_curves(fit, seed=0)
        planted = truth[truth["reading"] == "reward_effect_curves"]
        joined = curves.merge(
            planted[["point", "truth"]].rename(
                columns={"point": "time_since_arrival_s"}
            ),
            on="time_since_arrival_s",
        )
        joined = joined[joined["events_rewarded_after_pump"] > 0]
        assert len(joined) >= 5
        inside = (joined["low"] - BIAS <= joined["truth"]) & (
            joined["truth"] <= joined["high"] + BIAS
        )
        (row,) = css.unit_estimands(
            fit, css.REWARD_AT_EVENT_TIMES, cohort=drawn
        ).itertuples()
        (value,) = _value(truth, css.REWARD_AT_EVENT_TIMES)
        # the planted effect is seen: the band excludes zero
        assert ((joined["low"] > 0) | (joined["high"] < 0)).any()
        recovered += bool(inside.all() and abs(row.estimate - value) <= 2.576 * row.se)
    assert recovered >= REWARD_RECOVERED


def test_with_nothing_planted_the_reward_effects_band_holds_zero(
    recovery_rows, monkeypatch
):
    fit, _, truth = _reward_fit(recovery_rows, monkeypatch, 2, ())
    curves = css.reward_effect_curves(fit, seed=0)
    curves = curves[curves["events_rewarded_after_pump"] > 0]
    assert len(curves) >= 5
    assert ((curves["low"] <= 0) & (curves["high"] >= 0)).all()
    effect = truth[truth["reading"] == "reward_effect_curves"]
    np.testing.assert_array_equal(effect["truth"], 0.0)


# --- joint:prev, the simple validation (decision C8) ----------------------------------


@pytest.fixture(scope="module")
def both_kinds():
    """Both kinds' rows of two sessions whose events do not overlap."""
    keys = (("a1", "20200101", "02_r1"), ("a1", "20200102", "02_r1"))
    table, pe, visits = synthetic_sessions(
        keys, n_visits=160, swr_share=0.5, seed=23, no_overlap=True
    )
    cohort = cc.content_rows(
        table, pe, visits, reference_log_duration=cc.reference_log_duration(table)
    )
    return {k: cohort.kind_rows(k) for k in ("SWR", "No SWR")}, cohort


def _drawn_with_previous(both_kinds, scenario, seed):
    by_kind, cohort = both_kinds
    drawn = {
        kind: sim.draw_response(
            rows,
            scenario,
            seed=seed,
            reference_log_duration=cohort.reference_log_duration,
            noise=GENTLE,
        )
        for kind, rows in by_kind.items()
    }
    return content_design.with_previous_events(drawn)


def test_the_previous_events_columns_come_from_the_drawn_shares(both_kinds):
    by_kind, cohort = both_kinds
    one = _drawn_with_previous(both_kinds, "nothing", 1)
    two = _drawn_with_previous(both_kinds, "nothing", 2)
    key = sorted(one["SWR"])[0]
    columns = [content_models.PREV_SELF, content_models.PREV_OTHER]
    assert not np.allclose(one["SWR"][key][columns], two["SWR"][key][columns])
    # the real shares do not enter: change them, the columns stay
    changed = {
        kind: {k: r.assign(**{cc.RESPONSE: 1.0 / 9}) for k, r in sessions.items()}
        for kind, sessions in by_kind.items()
    }
    again = _drawn_with_previous(((changed, cohort)), "nothing", 1)
    pd.testing.assert_frame_equal(one["SWR"][key][columns], again["SWR"][key][columns])
    # and they are the drawn shares of the visit's earlier events
    rows = one["SWR"][key]
    has = rows.groupby(cc.UNIT)[content_models.PREV_SELF].transform("sum") > 0
    np.testing.assert_allclose(
        rows.loc[has].groupby(cc.UNIT)[content_models.PREV_SELF].sum(), 1.0
    )


#: The seeds of the simple validation of joint:prev.
PREV_SEEDS = (1, 2, 3)


def _joint_fits(drawn, kind):
    fits = {}
    for model in ("joint", "joint:prev"):
        fits[model] = content_fit.fit_content_series(
            drawn[kind], model=model, kind=kind, settings=SETTINGS, collinearity=False
        )
        assert fits[model].records[0].status == "converged"
    return fits


@pytest.mark.slow  # about 6 minutes: six fits of the joint model
def test_with_independent_draws_the_previous_events_coefficients_hold_zero(
    both_kinds, monkeypatch
):
    """With no visit deviation, events are independent given the model: the
    two coefficients' 99 % intervals hold zero in at least 5 of the 6
    (seed, coefficient) cases, and joint's readings do not move."""
    monkeypatch.setitem(sim.VISIT_SD, "No SWR", 0.0)
    held, moved = 0, []
    for seed in PREV_SEEDS:
        drawn = _drawn_with_previous(both_kinds, "every_effect", seed)
        fits = _joint_fits(drawn, "No SWR")
        for estimand in (content_models.PREV_SELF, content_models.PREV_OTHER):
            (row,) = css.unit_estimands(
                fits["joint:prev"], estimand, scale="per_raw_unit"
            ).itertuples()
            assert row.why_no_value == ""
            held += abs(row.estimate) <= 2.576 * row.se
        for estimand in ("role_current", "rew:cur", "value_arm"):
            base, variant = (
                css.unit_estimands(fits[m], estimand).iloc[0]
                for m in ("joint", "joint:prev")
            )
            moved.append(abs(variant.estimate - base.estimate) / base.se)
    assert held >= 5
    assert max(moved) < 0.5, moved


def test_a_visit_deviation_makes_the_previous_same_kind_coefficient_positive(
    both_kinds, monkeypatch
):
    monkeypatch.setitem(sim.VISIT_SD, "No SWR", 2 * sim.VISIT_SD["No SWR"])
    drawn = _drawn_with_previous(both_kinds, "nothing", 1)
    fit = content_fit.fit_content_series(
        drawn["No SWR"],
        model="joint:prev",
        kind="No SWR",
        settings=SETTINGS,
        collinearity=False,
    )
    (row,) = css.unit_estimands(
        fit, content_models.PREV_SELF, scale="per_raw_unit"
    ).itertuples()
    assert row.estimate - 2.576 * row.se > 0
    truth = sim.truth_table(dict(drawn["No SWR"]), "nothing", seed=1, settings=SETTINGS)
    assert np.isnan(_value(truth, content_models.PREV_SELF)).all()  # unknown, not zero
    assert (_value(truth, content_models.PREV_OTHER) == 0).all()


def test_the_truth_of_fitted_rows_reads_the_draws_context(cohort):
    """The cohort draws on every event and fits a subset (the events the rate
    design does not count are left out): the truth is computed on the fitted
    rows with the draw's context (its curve centers over every row)."""
    sessions = cohort.kind_rows("No SWR")
    context = sim.animal_context(sessions, seed=0)
    kept = {}
    for key, rows in sessions.items():
        rewarded = rows.loc[rows[cc.REW_X_CUR] == 1, cc.UNIT].unique()
        kept[key] = rows[~rows[cc.UNIT].isin(rewarded[::3])].reset_index(drop=True)
    truth = sim.truth_table(
        kept, "every_effect", seed=0, settings=SETTINGS, context=context
    )
    pooled = pd.concat(list(kept.values()), ignore_index=True)
    on = pooled[cc.REW_X_CUR] == 1
    curve = sim.EFFECTS[content_models.REWARD_EFFECT_KEY]
    remainder = (
        curve(pooled.loc[on, cc.ARRIVAL].to_numpy())
        - context.curve_center[content_models.REWARD_EFFECT_KEY]
    ).mean()
    assert abs(remainder) > 1e-4  # the subset's mean is not the draw's
    np.testing.assert_allclose(_value(truth, "rew:cur"), sim.MODERATE + remainder)
    with pytest.raises(ValueError, match="context"):
        sim.truth_table(
            kept,
            "every_effect",
            seed=0,
            settings=SETTINGS,
            context=sim.animal_context(cohort.kind_rows("SWR"), seed=0),
        )


# --- The truth of the models without the length terms ----------------------------

#: The readings of terms on the current, previous or trunk arm's rows over an
#: event-level covariate: without the length terms they take a part of the
#: planted length term that has no closed form.
ON_THE_LENGTH_ROWS = {
    "values": {
        "rew:cur",
        css.REWARD_AT_EVENT_TIMES,
        "after_patch_switch",
        "after_rule_change",
        "value_arm",
        "uncert_arm",
        # the leaving curve at two times, as the clock curves
        css.LEAVING_CONTRAST,
    },
    "clock_curves": None,
    "reward_effect_curves": None,
    # the current arm's level plus a clock curve
    "current_arm_clock_curves": None,
    # joint:value-smooth's curve acts on every leaf row (and its event's mean)
    "value_curves": None,
    "drift_curves": None,
    "count_effect_curves": None,
    "lag_curves": None,
}


def _len_by_reward(sessions, shift):
    """The rows with ``len`` larger by ``shift`` in the events after the pump
    of a rewarded visit (the current row's ``rew:cur`` 1), the length
    products made again."""
    out = {}
    for key, rows in sessions.items():
        current = rows[rows[cc.CUR] == 1].set_index(cc.UNIT)[cc.REW_X_CUR]
        rewarded = rows[cc.UNIT].map(current).to_numpy()
        rows = rows.assign(**{cc.LEN: 0.3 * rows[cc.LEN] + shift * rewarded})
        for role, column in cc.LEN_X_ROLE.items():
            rows[column] = rows[cc.LEN] * (rows[cc.ROLE] == role)
        out[key] = rows
    return out


def test_without_the_length_terms_rew_cur_has_no_known_truth(
    recovery_rows, monkeypatch
):
    """``len`` is longer after the pump: without the length terms ``rew:cur``
    takes a part of the planted length term (here it is near zero, not the
    planted 0.3); the length-adjusted variant recovers the planted value.
    The response is the expected shares themselves (the limit of many
    events)."""
    sessions, _ = recovery_rows
    sessions = _len_by_reward(sessions, 0.6)
    monkeypatch.setitem(sim.LENGTH_SLOPES["No SWR"], "current", -0.86)
    scenario = sim.Scenario((content_models.REW_X_CUR_KEY,), "the reward level")
    context = sim.animal_context(sessions, seed=1)
    expected = sim.expected_shares(sessions, scenario, context)
    exact = {k: r.assign(**{cc.RESPONSE: expected[k]}) for k, r in sessions.items()}
    truth = sim.truth_table(sessions, scenario, seed=1, settings=SETTINGS)
    truth = truth[truth["fit_by"] == "animal"]
    for model, variant in (("C3", "unadjusted"), ("C3:len", "length_adjusted")):
        fit = content_fit.fit_content_series(
            exact, model=model, kind="No SWR", settings=SETTINGS, collinearity=False
        )
        assert fit.records[0].status == "converged"
        (row,) = css.unit_estimands(fit, "rew:cur").itertuples()
        (value,) = _value(truth, "rew:cur", variant=variant)
        if variant == "unadjusted":
            assert abs(row.estimate - sim.MODERATE) > 0.2  # the truth is not 0.3
            assert np.isnan(value)
        else:
            assert value == sim.MODERATE
            assert abs(row.estimate - value) <= 0.05


def test_each_reading_on_the_length_rows_has_a_truth_of_each_variant(cohort):
    sessions = cohort.kind_rows("No SWR")
    truth = sim.truth_table(sessions, "every_effect", seed=0, settings=SETTINGS)
    for reading, names in ON_THE_LENGTH_ROWS.items():
        of = truth[truth["reading"] == reading]
        if names is not None:
            of = of[of["name"].isin(names)]
        assert len(of), reading
        assert set(of["variant"]) == set(sim.VARIANTS), reading
        unadjusted = of[of["variant"] == "unadjusted"]
        adjusted = of[of["variant"] == "length_adjusted"]
        assert unadjusted["truth"].isna().all(), reading
        assert len(unadjusted) == len(adjusted)
        assert adjusted["truth"].notna().any(), reading
    # every other reading but the role levels is of any variant
    rest = truth[
        ~truth["reading"].isin([r for r, n in ON_THE_LENGTH_ROWS.items() if n is None])
        & ~truth["name"].isin(ON_THE_LENGTH_ROWS["values"])
        & ~truth["name"].isin(["role_current", "role_previous"])
    ]
    assert set(rest["variant"]) == {sim.ANY_VARIANT}
    assert sim.ON_THE_LENGTH_ROWS == {
        r: None if n is None else frozenset(n) for r, n in ON_THE_LENGTH_ROWS.items()
    }


def test_with_no_length_term_planted_every_unadjusted_truth_is_known(cohort):
    """``every_effect_no_length``: each reading's unadjusted truth is its
    planted value, the length-adjusted one's (the role levels with no length
    correction); the only unknown truths are those unknown in either variant
    (``prev_self_arm`` of No SWR; ``every_effect`` no longer plants the leaf
    uncertainty slope, the lead's decision of 2026-12-03, so the restricted
    one's truth is known)."""
    sessions = cohort.kind_rows("No SWR")
    truth = sim.truth_table(
        sessions, "every_effect_no_length", seed=0, settings=SETTINGS
    )
    keys = ["fit_by", "session_date", "reading", "name", "scale", "point"]
    by_variant = {
        v: truth[truth["variant"] == v].set_index(keys)["truth"].sort_index()
        for v in sim.VARIANTS
    }
    pd.testing.assert_series_equal(
        by_variant["unadjusted"], by_variant["length_adjusted"]
    )
    unknown = truth[truth["truth"].isna()]
    assert set(unknown["name"]) == {content_models.PREV_SELF}
    # and the same scenario with the length term: the unadjusted truths of the
    # readings on the length rows are not known
    with_length = sim.truth_table(sessions, "every_effect", seed=0, settings=SETTINGS)
    on = with_length[with_length["variant"] == "unadjusted"]
    assert on["truth"].isna().all()


def test_a_scenario_without_the_length_term_plants_none(cohort):
    sessions = cohort.kind_rows("SWR")
    context = sim.animal_context(sessions, seed=0)
    for name in ("nothing", "every_effect", "recency_only", "uncertainty_only"):
        with_length = sim.SCENARIOS[name]
        without = sim.SCENARIOS[f"{name}_no_length"]
        assert with_length.length and not without.length
        assert without.planted == with_length.planted
        for rows in sessions.values():
            parts = sim.term_values(rows, without, context)
            assert not parts["length"].any()
            full = sim.term_values(rows, with_length, context)
            np.testing.assert_allclose(
                sim.linear_predictor(rows, without, context),
                sim.linear_predictor(rows, with_length, context) - full["length"],
            )


# --- The role level's days are the fit's -----------------------------------------


def _few_previous_on_day_two(sessions, keep):
    """The rows with the previous arm of all but ``keep`` events of the second
    day made another leaf arm (that day's copy of the previous level then has
    ``keep`` events)."""
    out = {}
    for key, rows in sessions.items():
        if key[1] == "20200102":
            events = rows.loc[rows[cc.ROLE] == "previous", cc.UNIT].unique()
            drop = rows[cc.UNIT].isin(events[keep:]) & (rows[cc.ROLE] == "previous")
            rows = rows.assign(**{cc.ROLE: rows[cc.ROLE].mask(drop, "other_leaf")})
        out[key] = rows
    return out


def test_a_role_level_averages_the_days_whose_copies_the_fit_keeps(cohort):
    """The second day has 3 events with a previous arm: the fit leaves that
    day's copy out (fewer than ``support.MIN_UNITS`` events), so the
    animal's previous level is the first day's alone, and so is its
    truth."""
    sessions = _few_previous_on_day_two(cohort.kind_rows("No SWR"), keep=3)
    drawn = sim.draw_response(
        sessions,
        "nothing",
        seed=0,
        reference_log_duration=cohort.reference_log_duration,
    )
    fit = content_fit.fit_content_series(
        drawn, model="C1", kind="No SWR", settings=SETTINGS
    )
    (record,) = fit.records
    assert "role[previous]@a1/20200102" in record.left_out
    assert css.unit_estimands(fit, "role_previous")["copies_left_out"].item() == 1
    truth = sim.truth_table(sessions, "nothing", seed=0, settings=SETTINGS)
    truth = truth[truth["fit_by"] == "animal"]
    for variant in sim.VARIANTS:
        days = truth[
            (truth["reading"] == "day_levels")
            & (truth["name"] == "role_previous")
            & (truth["variant"] == variant)
        ].set_index("session_date")["truth"]
        np.testing.assert_allclose(
            _value(truth, "role_previous", variant=variant), days["20200101"]
        )
    # with five events the copy is kept, and both days are averaged
    sessions = _few_previous_on_day_two(cohort.kind_rows("No SWR"), keep=5)
    truth = sim.truth_table(sessions, "nothing", seed=0, settings=SETTINGS)
    truth = truth[truth["fit_by"] == "animal"]
    days = truth[
        (truth["reading"] == "day_levels")
        & (truth["name"] == "role_previous")
        & (truth["variant"] == "length_adjusted")
    ]["truth"]
    np.testing.assert_allclose(_value(truth, "role_previous"), days.mean())


# --- Each session's baselines, each day's deviation --------------------------------


def test_the_linear_predictor_reads_its_sessions_baselines_and_its_days_deviation(
    cohort,
):
    """Three sessions on two days, each with its own real shares: each row's
    planted predictor (scenario ``nothing``) is its session's baseline, its
    role's level, its day's deviation, its length term and the clocks,
    computed by hand."""
    import zlib

    from continuum_swr_replay.analysis.replay_models import series_form as sf

    rng = np.random.default_rng(7)
    sessions = {}
    for key, rows in cohort.kind_rows("No SWR").items():
        shares = rng.dirichlet(np.full(9, 0.5), rows[cc.UNIT].nunique()).ravel()
        sessions[key] = rows.assign(**{cc.RESPONSE: shares})
    seed, kind = 4, "No SWR"
    context = sim.animal_context(sessions, seed=seed)
    pooled = pd.concat(list(sessions.values()), ignore_index=True)
    on = pooled[cc.CUR] == 1

    def clock(name, curve):
        lo, hi = sf.CLOCK_BASES[name][:2]
        center = curve(np.clip(pooled.loc[on, name].to_numpy(), lo, hi)).mean()
        return lambda t: curve(np.clip(t, lo, hi)) - center

    arrival = clock(cc.ARRIVAL, sim.arrival_curve)
    leaving = clock(cc.LEAVING, sim.leaving_curve)
    deviations = {}
    for day in ("20200101", "20200102"):
        z = np.random.default_rng(
            [
                seed,
                zlib.crc32(f"a1/{day}".encode()),
                zlib.crc32(kind.encode()),
                0,
            ]
        ).standard_normal(2)
        deviations[day] = {
            "current": z[0] * sim.ROLE_DAY_SD[kind]["current"],
            "previous": z[1] * sim.ROLE_DAY_SD[kind]["previous"],
        }
    assert deviations["20200101"] != deviations["20200102"]
    baselines = []
    for key, rows in sessions.items():
        free = rows[rows[cc.ROLE].isin(["other_leaf", "trunk"])]
        mean = free.groupby(cc.ARM)[cc.RESPONSE].mean().reindex(range(9))
        baseline = np.log(np.maximum(mean.fillna(1 / 9).to_numpy(), 1e-3))
        baselines.append(baseline)
        role = rows[cc.ROLE].to_numpy()
        expected = baseline[rows[cc.ARM].to_numpy()]
        for name in ("current", "previous"):
            level = sim.ROLE_LEVELS[name] + deviations[key[1]][name]
            expected = expected + level * (role == name)
        for name in ("current", "previous", "trunk"):
            slope = sim.LENGTH_SLOPES[kind][name]
            expected = expected + slope * rows[cc.LEN].to_numpy() * (role == name)
        cur = rows[cc.CUR].to_numpy() == 1
        expected = expected + cur * arrival(rows[cc.ARRIVAL].to_numpy())
        expected = expected + cur * leaving(rows[cc.LEAVING].to_numpy())
        np.testing.assert_allclose(
            sim.linear_predictor(rows, sim.SCENARIOS["nothing"], context), expected
        )
    # the sessions' baselines differ: a session read with another's fails
    assert np.abs(baselines[0] - baselines[1]).max() > 0.1


def test_the_planted_arrival_curves_are_flat_beyond_the_runs_range(cohort, monkeypatch):
    """The planted curves over the time since arrival are clamped at the
    run's arrival range (``VisitRateSettings.arrival_range_s``), as the
    model's basis is, not at ``CLOCK_BASES``' (a planted line so that the
    clamp shows)."""
    monkeypatch.setattr(sim, "arrival_curve", lambda t: np.asarray(t, float) / 10)
    sessions = cohort.kind_rows("No SWR")
    key = next(iter(sessions))
    rows = sessions[key].copy()
    current = (rows[cc.CUR] == 1).to_numpy()
    rows.loc[current, cc.ARRIVAL] = np.where(
        np.arange(current.sum()) % 2 == 0, 30.0, 50.0
    )
    short = sim.animal_context({key: rows}, seed=0, arrival_range_s=20.0)
    part = sim.term_values(rows, sim.SCENARIOS["nothing"], short)["arrival"]
    assert short.curve_center["arrival"] == pytest.approx(2.0)
    np.testing.assert_allclose(part[current], 0.0, atol=1e-12)
    wide = sim.animal_context({key: rows}, seed=0)
    part = sim.term_values(rows, sim.SCENARIOS["nothing"], wide)["arrival"]
    assert np.unique(np.round(part[current], 9)).size == 2


def test_the_truth_refuses_a_context_of_another_arrival_range(cohort):
    sessions = cohort.kind_rows("No SWR")
    context = sim.animal_context(sessions, seed=0, arrival_range_s=20.0)
    with pytest.raises(ValueError, match="arrival range"):
        sim.truth_table(
            sessions,
            sim.SCENARIOS["nothing"],
            seed=0,
            settings=SETTINGS,
            fit_bys=("animal",),
            context=context,
        )
