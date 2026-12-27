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


#: Each family of the centered levels by place, and its value's id.
CENTERED_VALUES = {
    "rew": "rew:{}",
    "after_patch_switch": "after_patch_switch:{}",
    "after_rule_change": "after_rule_change:{}",
    "first_visit": "first_visit:{}",
}


def _mix_of(table, rows, place, fit_by="animal"):
    """What a place level holds at the unit's mix (decision 13): for each
    family, its mean over the unit's events (its 0/1 variable on the current
    arm's row) times its level's truth at the place, less the far trunks'
    for the near trunk (the far trunks have no level)."""
    current = rows[cc.CUR].to_numpy() == 1
    total = 0.0
    for family, template in CENTERED_VALUES.items():
        column = content_models.CENTERED_LEVELS[family]["current"][0]
        mean = rows.loc[current, column].mean()
        places = {place: 1.0, **({"far_trunk": -1.0} if place == "near_trunk" else {})}
        for at, sign in places.items():
            (level,) = _value(table, template.format(at), "per_raw_unit", fit_by)
            if np.isfinite(level):
                total += sign * mean * level
    return total


def _value(table, estimand, scale="per_row_sd", fit_by="animal"):
    """A value's truth."""
    row = table[
        (table["reading"] == "values")
        & (table["name"] == estimand)
        & (table["scale"] == scale)
        & (table["fit_by"] == fit_by)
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


def _base(truth: pd.DataFrame) -> pd.Series:
    """The rows of the base's readings: the place levels and their days, the
    fitted shares, the leaving contrasts, the clock curves and a place's
    level plus a clock curve."""
    return truth["reading"].isin(
        ["clock_curves", css.PLACE_CLOCK_CURVES, "day_levels"]
    ) | truth["name"].isin(
        [
            *css.PLACE_LEVELS.values(),
            *css.PLACE_TYPICAL.values(),
            *css.SHARES.values(),
            *(f"{css.LEAVING_CONTRAST}:{p}" for p in cc.EFFECT_PLACES),
        ]
    )


def test_the_nothing_scenario_has_zero_truth_for_every_question_term(cohort):
    truth = sim.truth_table(
        cohort.kind_rows("No SWR"), "nothing", seed=0, settings=SETTINGS
    )
    questions = truth[~_base(truth)]
    assert len(questions) and questions["truth"].fillna(0.0).eq(0.0).all()
    # the base is planted
    assert (_value(truth, css.PLACE_LEVELS["current"]) > 0).all()
    clocks = truth[truth["reading"] == "clock_curves"]
    assert clocks["truth"].abs().max() > 0.1
    assert set(clocks["place"]) == set(cc.EFFECT_PLACES)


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
        (r, n, p): set(c["point"])
        for (r, n, p), c in curves.groupby(["reading", "name", "place"])
    }
    far = cc.REFERENCE_PLACE
    assert points[("lag_curves", "lag", far)] == set(map(float, rate_models.LAGS))
    assert points[("familiarity_curves", "lag", far)] == set(
        map(float, rate_models.LAGS)
    )
    assert points[("recency_curves", "trials_since_last_visit", far)] == set(
        map(float, content_design.RECENCY_GRID)
    )
    for place in cc.EFFECT_PLACES:
        assert points[("drift_curves", cc.TRIAL, place)] == set(
            rate_models.drift_grid()
        )
        assert points[("clock_curves", cc.ARRIVAL, place)] == set(
            rate_models.clock_grid(cc.ARRIVAL, SETTINGS)
        )
        assert points[
            ("count_effect_curves", visit_covariates.SINCE_RULE_CHANGE, place)
        ]
    for _, count, _, place in content_models.COUNT_CURVES:
        assert points[("count_effect_curves", count, place)] == set(
            map(float, rate_models.COUNT_GRID[:-1])
        )
    assert {p for r, _, p in points if r == css.PLACE_CLOCK_CURVES} == set(
        css.PLACE_LEVELS
    )


def test_the_planted_curves_are_the_truth_where_they_are_planted(cohort):
    sessions = cohort.kind_rows("No SWR")
    truth = sim.truth_table(sessions, "every_effect", seed=0, settings=SETTINGS)
    animal = truth[truth["fit_by"] == "animal"]
    lag = animal[animal["reading"] == "lag_curves"]
    assert set(lag["place"]) == {cc.REFERENCE_PLACE}
    np.testing.assert_allclose(
        lag["truth"], sim.EFFECTS[content_models.HISTORY_KEY](lag["point"])
    )
    rows = pd.concat(list(sessions.values()), ignore_index=True)
    for place in cc.EFFECT_PLACES:
        key = content_models.RULE_CHANGE_KEYS[place]
        count = animal[
            (animal["reading"] == "count_effect_curves")
            & (animal["name"] == visit_covariates.SINCE_RULE_CHANGE)
            & (animal["place"] == place)
        ]
        np.testing.assert_allclose(count["truth"], sim.EFFECTS[key](count["point"]))
        # the level after the change is the curve's mean over the rows it acts on
        on = rows[cc.RULE_CHANGE_APPLIES[place]] == 1
        level = sim.EFFECTS[key](
            rows.loc[on, visit_covariates.SINCE_RULE_CHANGE]
        ).mean()
        np.testing.assert_allclose(_value(truth, f"after_rule_change:{place}"), level)
        np.testing.assert_allclose(
            _value(truth, f"rew:{place}"), sim.MODERATE * sim.PLACE_FACTORS[place]
        )
    # the place level at the animal: planted plus the mean day deviation,
    # at the unit's mix of the levels by place
    context = sim.animal_context(sessions, seed=0)
    for place, estimand in css.PLACE_LEVELS.items():
        mean_day = np.mean([d[place] for d in context.day_deviation.values()])
        mix = _mix_of(truth, rows, place)
        assert abs(mix) > 1e-3  # the mix is there
        np.testing.assert_allclose(
            _value(truth, estimand), sim.PLACE_LEVELS[place] + mean_day + mix
        )
    for well, level in sim.CURRENT_WELL_LEVELS.items():
        np.testing.assert_allclose(
            _value(truth, f"current_well:{well}", "per_raw_unit"), level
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


def test_the_planted_place_levels_are_on_the_place_rows_only(cohort):
    sessions = cohort.kind_rows("No SWR")
    context = sim.animal_context(sessions, seed=0)
    key = next(iter(sessions))
    rows = sessions[key]
    parts = sim.term_values(rows, sim.SCENARIOS["nothing"], context)
    place = rows[cc.PLACE].to_numpy()
    for name in sim.PLACE_LEVELS:
        np.testing.assert_array_equal(
            parts["place"][place == name], sim.PLACE_LEVELS[name]
        )
        np.testing.assert_array_equal(
            parts["day"][place == name], context.day_deviation[key[1]][name]
        )
    other = ~np.isin(place, list(sim.PLACE_LEVELS))
    assert not parts["place"][other].any() and not parts["day"][other].any()
    assert set(parts) == {
        "baseline",
        "place",
        "day",
        *(f"{c}:{p}" for c in ("arrival", "leaving") for p in cc.EFFECT_PLACES),
    }
    # each place's clock curve is on its own rows only, times its factor
    for p in cc.EFFECT_PLACES:
        assert not parts[f"arrival:{p}"][place != p].any()
        assert parts[f"arrival:{p}"][place == p].std() > 0


def test_a_place_level_is_the_unweighted_mean_of_its_day_values(cohort):
    sessions = cohort.kind_rows("SWR")
    context = sim.animal_context(sessions, seed=0)
    truth = sim.truth_table(
        sessions, "nothing", seed=0, settings=SETTINGS, fit_bys=("animal", "day")
    )
    animal = truth[truth["fit_by"] == "animal"]
    for place, estimand in css.PLACE_LEVELS.items():
        days = animal[
            (animal["reading"] == "day_levels") & (animal["name"] == estimand)
        ].set_index("session_date")["truth"]
        assert sorted(days.index) == ["20200101", "20200102"]
        for day, level in days.items():
            planted = sim.PLACE_LEVELS[place] + context.day_deviation[day][place]
            np.testing.assert_allclose(level, planted)
        # the animal's value is the plain mean of the days (not weighted by
        # their events: the first day has twice the sessions)
        np.testing.assert_allclose(_value(truth, estimand), days.mean())
    # a day fit has no day levels
    assert not (truth.loc[truth["fit_by"] == "day", "reading"] == "day_levels").any()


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


def test_the_relative_value_and_the_never_visited_levels_are_planted_by_place(cohort):
    """``rel_value:<place>``: the size on the place's rows, times the event's
    relative value less the animal's mean; ``never:<place>``: the level on the
    place's rows of a well not visited before, and nowhere else."""
    sessions = cohort.kind_rows("No SWR")
    keys = (
        *content_models.RELATIVE_VALUE_KEYS.values(),
        *content_models.NEVER_KEYS.values(),
    )
    scenario = sim.Scenario(keys, "the relative value and the never-visited levels")
    context = sim.animal_context(sessions, seed=0)
    pooled = pd.concat(list(sessions.values()), ignore_index=True)
    relative = content_design.relative_value(pooled)[pooled[cc.CUR].to_numpy() == 1]
    np.testing.assert_allclose(context.relative_value_center, np.nanmean(relative))
    planted_never = 0
    for rows in sessions.values():
        parts = sim.term_values(rows, scenario, context)
        value = content_design.relative_value(rows) - context.relative_value_center
        place = rows[cc.PLACE].to_numpy()
        for p, key in content_models.RELATIVE_VALUE_KEYS.items():
            np.testing.assert_allclose(
                parts[key], sim.EFFECTS[key] * (place == p) * np.nan_to_num(value)
            )
        for p, key in content_models.NEVER_KEYS.items():
            on = (place == p) & (rows[cc.WELL_VISITED].to_numpy() == 0)
            np.testing.assert_allclose(parts[key], sim.EFFECTS[key] * on)
            planted_never += on.sum()
    assert planted_never


def test_the_days_truths_of_the_relative_value(cohort):
    """A day's place levels move by the size times the day's mean relative
    value less the animal's (the near trunk's less the far trunks', which have
    no level); the slope per SD is of the column at the day's own center."""
    sessions = cohort.kind_rows("No SWR")
    context = sim.animal_context(sessions, seed=0)
    day = "20200101"

    def of_day(scenario):
        truth = sim.truth_table(
            sessions, scenario, seed=0, settings=SETTINGS, fit_bys=("animal", "day")
        )
        return truth[(truth["fit_by"] == "day") & (truth["session_date"] == day)]

    planted, nothing = of_day("relative_value_only"), of_day("nothing")
    rows = pd.concat([r for k, r in sessions.items() if k[1] == day], ignore_index=True)
    relative = content_design.relative_value(rows)
    center = relative[rows[cc.CUR].to_numpy() == 1].mean()
    shift = center - context.relative_value_center
    assert abs(shift) > 1e-3  # the test can fail
    size = {p: sim.EFFECTS[k] for p, k in content_models.RELATIVE_VALUE_KEYS.items()}
    for place, estimand in css.PLACE_LEVELS.items():
        of_place = size[place] - (size["far_trunk"] if place == "near_trunk" else 0.0)
        np.testing.assert_allclose(
            _value(planted, estimand, fit_by="day")
            - _value(nothing, estimand, fit_by="day"),
            of_place * shift,
            atol=1e-12,
        )
    for p in cc.EFFECT_PLACES:
        column = rows[cc.PLACE_COLUMNS[p]].to_numpy() * (relative - center)
        np.testing.assert_allclose(
            _value(planted, f"relative_value:{p}", fit_by="day"),
            size[p] * column.std(),
        )


def test_the_surprise_is_planted_on_the_rewarded_place_rows_by_the_current_value(
    cohort,
):
    """``rew_x_value_cur`` by place: the size times the place's factor, times
    ``rew:<place>``, times the current well's value less the animal's mean
    over its events (a missing value at that mean)."""
    sessions = cohort.kind_rows("No SWR")
    scenario = sim.SCENARIOS["surprise_only"]
    context = sim.animal_context(sessions, seed=0)
    pooled = pd.concat(list(sessions.values()), ignore_index=True)
    current = pooled[cc.CUR] == 1
    np.testing.assert_allclose(
        context.value_center, pooled.loc[current, cc.VALUE_CURRENT].mean()
    )
    for rows in sessions.values():
        parts = sim.term_values(rows, scenario, context)
        value = rows[cc.VALUE_CURRENT].fillna(context.value_center).to_numpy()
        for place in cc.EFFECT_PLACES:
            rew = rows[cc.REW_X_PLACE[place]].to_numpy()
            np.testing.assert_allclose(
                parts[content_models.SURPRISE_KEYS[place]],
                sim.SURPRISE_SIZE
                * sim.PLACE_FACTORS[place]
                * rew
                * (value - context.value_center),
            )
    truth = sim.truth_table(sessions, scenario, seed=0, settings=SETTINGS)
    for place in cc.EFFECT_PLACES:
        np.testing.assert_allclose(
            _value(truth, f"surprise:{place}", "per_raw_unit"),
            sim.SURPRISE_SIZE * sim.PLACE_FACTORS[place],
        )


def test_a_scenario_of_an_unknown_term_is_refused():
    with pytest.raises(ValueError, match="no planted effect"):
        sim.Scenario(("s(nothing)",), "")


@pytest.mark.parametrize("seed", (4, 5))
def test_the_fit_recovers_the_planted_value_slope_and_place_levels(seed, monkeypatch):
    """The smallest model of the value (the places and the value slope), the
    base's clock curves planted flat."""
    _without_base_curves(monkeypatch)
    cohort = _cohort(n_visits=150, seed=11, keys=KEYS[:2])
    sessions = cohort.kind_rows("No SWR")
    drawn = sim.draw_response(
        sessions,
        "value_only",
        seed=seed,
        reference_log_duration=cohort.reference_log_duration,
    )
    fit = content_fit.fit_content_series(
        drawn,
        model=_small("value", content_models.VALUE_KEY),
        kind="No SWR",
        settings=SETTINGS,
    )
    truth = sim.truth_table(sessions, "value_only", seed=seed, settings=SETTINGS)
    for estimand in ("value_arm", *css.PLACE_LEVELS.values()):
        (row,) = css.unit_estimands(fit, estimand).itertuples()
        (planted,) = _value(truth, estimand)
        assert abs(row.estimate - planted) <= 3.3 * row.se, (estimand, row, planted)


def test_a_days_place_level_holds_its_deviation_and_its_curves_remainders(cohort):
    sessions = cohort.kind_rows("No SWR")
    scenario = sim.SCENARIOS["every_effect"]
    context = sim.animal_context(sessions, seed=0)
    truth = sim.truth_table(
        sessions, scenario, seed=0, settings=SETTINGS, fit_bys=("animal", "day")
    )
    day = "20200101"
    rows = [r for k, r in sessions.items() if k[1] == day]
    parts = [sim.term_values(r, scenario, context) for r in rows]
    visited = np.concatenate([r[cc.WELL_VISITED].to_numpy() == 1 for r in rows])

    def joined(name):
        return np.concatenate([p[name] for p in parts])

    # the recency curve's remainder: a level of every visited well
    on_visited = joined(content_models.RECENCY_KEY)[visited].mean()
    assert abs(on_visited) > 1e-4

    deviation = context.day_deviation[day]
    of_day = truth[(truth["fit_by"] == "day") & (truth["session_date"] == day)]
    for place, estimand in css.PLACE_LEVELS.items():
        on = np.concatenate([r[cc.PLACE].to_numpy() == place for r in rows])
        remainders = sum(
            joined(n)[on].mean()
            for n in (
                f"arrival:{place}",
                f"leaving:{place}",
                content_models.DRIFT_KEYS[place],
            )
        )
        if place in cc.NEVER_VISITED:
            remainders += on_visited
        assert abs(remainders) > 1e-4  # the test can fail
        day_rows = pd.concat(rows, ignore_index=True)
        np.testing.assert_allclose(
            _value(of_day, estimand, fit_by="day"),
            sim.PLACE_LEVELS[place]
            + deviation[place]
            + remainders
            + _mix_of(of_day, day_rows, place, fit_by="day"),
        )
    # on the far wells the familiarity curve holds that level at lag 1 (every
    # visited arm has a visit 1 back, a never-visited arm none); on the current
    # and the near well the place level does, and a well never visited is
    # less by it
    for place, key in content_models.NEVER_KEYS.items():
        np.testing.assert_allclose(
            _value(of_day, f"never:{place}", fit_by="day"),
            sim.EFFECTS[key] - on_visited,
        )
    familiar = of_day[of_day["reading"] == "familiarity_curves"].set_index("point")
    planted = sim.EFFECTS[content_models.FAMILIARITY_KEY](familiar.index.to_numpy())
    np.testing.assert_allclose(
        familiar["truth"].to_numpy() - planted,
        np.where(familiar.index == 1.0, on_visited, 0.0),
    )


def test_the_recency_curve_is_planted_on_every_visited_well_only(cohort):
    sessions = cohort.kind_rows("No SWR")
    scenario = sim.SCENARIOS["recency_only"]
    context = sim.animal_context(sessions, seed=0)
    pooled = pd.concat(list(sessions.values()), ignore_index=True)
    visited = pooled[cc.WELL_VISITED].to_numpy() == 1
    planted = np.concatenate(
        [
            sim.term_values(r, scenario, context)[content_models.RECENCY_KEY]
            for r in sessions.values()
        ]
    )
    assert not planted[~visited].any()
    for place in (cc.REFERENCE_PLACE, *cc.NEVER_VISITED):
        assert planted[visited & (pooled[cc.PLACE] == place).to_numpy()].any()
    # centered over the animal's rows of visited wells
    np.testing.assert_allclose(planted[visited].mean(), 0.0, atol=1e-12)
    assert planted[visited].std() > 0.01


@pytest.mark.parametrize(("kind", "size"), [("SWR", 0.40), ("No SWR", 0.20)])
def test_uncertainty_only_plants_the_restricted_slope_by_hand(cohort, kind, size):
    """The uncertainty slope on the visited far wells alone, of the size the
    real fits would need (per SD of its deviation over the animal's visited
    far-well rows): each visited row's uncertainty less its event's mean over
    those rows, times size / SD; zero on every other row. Its truth: the
    planted slope; the leaf slope has no known truth (another model); the
    recency curve's is zero."""
    sessions = cohort.kind_rows(kind)
    scenario = sim.SCENARIOS["uncertainty_only"]
    assert scenario.planted == (content_models.UNCERTAINTY_VISITED_KEY,)
    context = sim.animal_context(sessions, seed=0)
    pooled = pd.concat(list(sessions.values()), ignore_index=True)

    def by_hand(rows):
        on = rows[cc.FAR_VISITED].to_numpy() == 1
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
    assert np.isnan(_value(truth, "uncert_arm")).all()
    animal = truth[truth["fit_by"] == "animal"]
    recency = animal[animal["reading"] == "recency_curves"]
    assert len(recency) and (recency["truth"] == 0).all()


# --- Recovery of each planted term on a small unit (the real fitter) ------------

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
#: unit has the power to show a term attached to the wrong place.
SCALE = 3.0


#: The smoothing bias allowed beyond a band: where a centered curve crosses
#: zero its band is nearly of zero width, and the penalized spline's small
#: misfit of the planted shape (0.013 at 6 trials for the recency curve,
#: the same in three data sets) shows there.
BIAS = 0.02


#: The seeds of each curve's recovery (every one must recover).
CURVE_SEEDS = (2, 3)


def _scaled(monkeypatch, planted) -> None:
    """Each planted effect times :data:`SCALE` (a level, a curve, the current
    well's levels)."""
    for key in planted:
        if key == content_models.CURRENT_WELL_KEY:
            monkeypatch.setattr(
                sim,
                "CURRENT_WELL_LEVELS",
                {w: SCALE * v for w, v in sim.CURRENT_WELL_LEVELS.items()},
            )
            continue
        effect = sim.EFFECTS[key]
        scaled = (
            (lambda x, e=effect: SCALE * e(x)) if callable(effect) else SCALE * effect
        )
        monkeypatch.setitem(sim.EFFECTS, key, scaled)


def _small(name: str, *keys: str) -> content_models.ContentModel:
    """The smallest model that shows a term: the session's arm effects, the
    places and ``keys`` (a recovery's model; the base's clock curves are not
    planted there, :func:`_without_base_curves`)."""
    return content_models.ContentModel(
        name,
        "question",
        "a test's smallest model of its terms",
        (content_models.ARM_SESSION_KEY, content_models.PLACE_KEY, *keys),
        None,
    )


def _without_base_curves(monkeypatch) -> None:
    """The base's clock curves planted flat (zero), so that a model without
    them is the planted one: a recovery fits only the terms it reads."""
    for name in ("arrival_curve", "leaving_curve"):
        monkeypatch.setattr(sim, name, lambda t: np.zeros(np.shape(t)))


def _planted_fit(
    recovery_rows, monkeypatch, planted, model, seed, *, base_curves=False
):
    """One draw with ``planted`` (keys of ``EFFECTS``, each times
    :data:`SCALE`), no visit deviation (recovery, not coverage), the base's
    clock curves flat, or times :data:`SCALE` with ``base_curves``, fitted by
    ``model`` at the animal; the fit, the drawn rows and the animal's
    truth."""
    sessions, reference = recovery_rows
    _scaled(monkeypatch, planted)
    if base_curves:
        for name in ("arrival_curve", "leaving_curve"):
            curve = getattr(sim, name)
            monkeypatch.setattr(sim, name, lambda t, c=curve: SCALE * c(t))
    else:
        _without_base_curves(monkeypatch)
    monkeypatch.setitem(sim.VISIT_SD, "No SWR", 0.0)
    scenario = sim.Scenario(tuple(planted), "planted")
    drawn = sim.draw_response(
        sessions, scenario, seed=seed, reference_log_duration=reference, noise=GENTLE
    )
    fit = content_fit.fit_content_series(
        drawn, model=model, kind="No SWR", settings=SETTINGS, collinearity=False
    )
    assert fit.records[0].status == "converged"
    truth = sim.truth_table(sessions, scenario, seed=seed, settings=SETTINGS)
    return fit, drawn, truth[truth["fit_by"] == "animal"]


def _curve_recovered(curves, truth, reading, name, place, point="point") -> bool:
    """The truth is inside the simultaneous band at every point with data
    (within :data:`BIAS`); whether the band excludes zero somewhere (the
    test's power to fail)."""
    planted = truth[
        (truth["reading"] == reading)
        & (truth["name"] == name)
        & (truth["place"] == place)
    ]
    joined = curves[curves["place"] == place].merge(
        planted[["point", "truth"]].rename(columns={"point": point}), on=point
    )
    joined = joined[joined["events"] > 0]
    assert len(joined) >= 3
    inside = (joined["low"] - BIAS <= joined["truth"]) & (
        joined["truth"] <= joined["high"] + BIAS
    )
    assert inside.all(), (place, joined[[point, "estimate", "truth", "low", "high"]])
    return bool(((joined["low"] > 0) | (joined["high"] < 0)).any())


def _over_seeds(recovery_rows, monkeypatch, planted, model, read) -> None:
    """Every seed of :data:`CURVE_SEEDS` recovers the curves (``read(fit,
    truth)`` asserts it and says whether each band excludes zero), and each
    band excludes zero in at least one seed (the planted curve is seen)."""
    seen = []
    for seed in CURVE_SEEDS:
        with monkeypatch.context() as m:
            fit, _, truth = _planted_fit(recovery_rows, m, planted, model, seed)
        seen.append(read(fit, truth))
    assert np.any(seen, axis=0).all(), seen


def test_the_reward_history_curve_on_the_far_wells_is_recovered(
    recovery_rows, monkeypatch
):
    def read(fit, truth):
        curves = css.lag_curves(fit, seed=0)
        return [
            _curve_recovered(
                curves, truth, "lag_curves", "lag", cc.REFERENCE_PLACE, point="lag"
            )
        ]

    _over_seeds(
        recovery_rows,
        monkeypatch,
        (content_models.HISTORY_KEY,),
        _small("history", content_models.FAMILIARITY_KEY, content_models.HISTORY_KEY),
        read,
    )


def test_the_familiarity_curve_on_the_far_wells_is_recovered(
    recovery_rows, monkeypatch
):
    def read(fit, truth):
        curves = css.familiarity_curves(fit, seed=0)
        return [
            _curve_recovered(
                curves,
                truth,
                "familiarity_curves",
                "lag",
                cc.REFERENCE_PLACE,
                point="lag",
            )
        ]

    _over_seeds(
        recovery_rows,
        monkeypatch,
        (content_models.FAMILIARITY_KEY,),
        _small("familiarity", content_models.FAMILIARITY_KEY),
        read,
    )


def test_the_recency_curve_on_the_visited_wells_is_recovered(
    recovery_rows, monkeypatch
):
    def read(fit, truth):
        curves = css.recency_curves(fit, seed=0)
        return [
            _curve_recovered(
                curves,
                truth,
                "recency_curves",
                "trials_since_last_visit",
                cc.REFERENCE_PLACE,
            )
        ]

    _over_seeds(
        recovery_rows,
        monkeypatch,
        (content_models.RECENCY_KEY,),
        _small("recency", content_models.FAMILIARITY_KEY, content_models.RECENCY_KEY),
        read,
    )


#: The drift curves are planted this many times larger again (times
#: :data:`SCALE`, 12 times the simulator's size: over the session the near
#: well's curve rises by 2.05 and the near trunk's falls by 1.71). This is
#: power, not the fitter: at :data:`SCALE` alone (a rise of 0.51 and a fall
#: of 0.43, 1235 events, seed 2, 2026-12-12) the REML score of the two
#: curves falls toward the straight line (2641.7 at log penalty 0, 2632.9 at
#: 3, 2630.1 at 6, 2629.80 at 9, 2629.787 at 12 and at the bound 20, the
#: search's optimum), so the fit is the line (edf 1) and its band, of no
#: width where the line crosses zero, misses the bend. At 9 times REML
#: leaves the bound (log penalties 5 to 6, edf 1.3 to 1.7) and every truth
#: is inside its band, but the near trunk's band holds zero everywhere; at 12
#: times (log penalties 4.7 to 5.6, edf 1.5 to 1.8) every band excludes zero
#: somewhere.
DRIFT_SCALE = 4.0


def test_each_places_drift_curve_is_recovered(recovery_rows, monkeypatch):
    """Each place's drift curve, planted :data:`DRIFT_SCALE` times larger than
    the other recoveries' terms (for power: the near places' curves of the
    other recoveries' size are fitted as straight lines, as REML should)."""
    for key in content_models.DRIFT_KEYS.values():
        effect = sim.EFFECTS[key]
        monkeypatch.setitem(sim.EFFECTS, key, lambda x, e=effect: DRIFT_SCALE * e(x))

    def read(fit, truth):
        curves = css.drift_curves(fit, seed=0)
        return [
            _curve_recovered(curves, truth, "drift_curves", cc.TRIAL, place)
            for place in cc.EFFECT_PLACES
        ]

    _over_seeds(
        recovery_rows,
        monkeypatch,
        tuple(content_models.DRIFT_KEYS.values()),
        _small("drift", *content_models.DRIFT_KEYS.values()),
        read,
    )


#: Each recovery of the terms by place: the planted keys, the smallest model
#: that fits them (:func:`_small`), the values read (estimand ids of
#: ``summaries.ESTIMANDS``) and whether the base's clock curves are planted.
#: Every term by place of the lead's decisions of 2026-12-11 is planted in one
#: of them or in a curve's recovery (the place levels and their day
#: deviations are planted in every one).
BY_PLACE = {
    "places": (
        (*content_models.REW_KEYS.values(), content_models.CURRENT_WELL_KEY),
        _small(
            "places",
            *content_models.REW_KEYS.values(),
            content_models.CURRENT_WELL_KEY,
        ),
        (
            *css.PLACE_LEVELS.values(),
            *(f"rew:{p}" for p in cc.EFFECT_PLACES),
            *(f"current_well:{w}" for w in sim.CURRENT_WELL_LEVELS),
        ),
        False,
    ),
    "clocks": (
        (),
        _small(
            "clocks",
            *content_models.ARRIVAL_KEYS.values(),
            *content_models.LEAVING_KEYS.values(),
        ),
        (
            *css.PLACE_LEVELS.values(),
            *(f"{css.LEAVING_CONTRAST}:{p}" for p in cc.EFFECT_PLACES),
        ),
        True,
    ),
    "surprise": (
        (
            *content_models.REW_KEYS.values(),
            *content_models.SURPRISE_KEYS.values(),
        ),
        _small(
            "surprise",
            *content_models.REW_KEYS.values(),
            *content_models.SURPRISE_KEYS.values(),
        ),
        tuple(f"surprise:{p}" for p in cc.EFFECT_PLACES),
        False,
    ),
    "relative_value": (
        tuple(content_models.RELATIVE_VALUE_KEYS.values()),
        _small("relative_value", *content_models.RELATIVE_VALUE_KEYS.values()),
        (
            *css.PLACE_LEVELS.values(),
            *(f"relative_value:{p}" for p in cc.EFFECT_PLACES),
        ),
        False,
    ),
    "patch_switch": (
        tuple(content_models.PATCH_SWITCH_KEYS.values()),
        _small("patch_switch", *content_models.PATCH_SWITCH_KEYS.values()),
        (
            *css.PLACE_LEVELS.values(),
            *(f"after_patch_switch:{p}" for p in cc.SWITCH_PLACES),
        ),
        False,
    ),
    "first_visit": (
        tuple(content_models.FIRST_VISIT_KEYS.values()),
        _small("first_visit", *content_models.FIRST_VISIT_KEYS.values()),
        (*css.PLACE_LEVELS.values(), *(f"first_visit:{p}" for p in cc.SWITCH_PLACES)),
        False,
    ),
    "never_visited": (
        (content_models.RECENCY_KEY, *content_models.NEVER_KEYS.values()),
        _small(
            "never_visited",
            content_models.RECENCY_KEY,
            *content_models.NEVER_KEYS.values(),
        ),
        (
            *css.PLACE_LEVELS.values(),
            *css.PLACE_TYPICAL.values(),
            *(f"never:{p}" for p in cc.NEVER_VISITED),
        ),
        False,
    ),
    "rule_change": (
        tuple(content_models.RULE_CHANGE_KEYS.values()),
        _small("rule_change", *content_models.RULE_CHANGE_KEYS.values()),
        (
            *css.PLACE_LEVELS.values(),
            *(f"after_rule_change:{p}" for p in cc.EFFECT_PLACES),
        ),
        False,
    ),
    "before_switch": (
        (content_models.BEFORE_SWITCH_KEY,),
        _small("before_switch", content_models.BEFORE_SWITCH_KEY),
        ("before_patch_switch",),
        False,
    ),
}


def test_every_term_by_place_is_planted_in_a_recovery():
    """Each key of a question or the base by place is planted in one recovery
    of :data:`BY_PLACE` or a curve's recovery above."""
    planted = {k for keys, *_ in BY_PLACE.values() for k in keys}
    curves = {
        content_models.HISTORY_KEY,
        content_models.FAMILIARITY_KEY,
        content_models.RECENCY_KEY,
        *content_models.DRIFT_KEYS.values(),
        *content_models.REWARD_EFFECT_KEYS.values(),
    }
    by_place = {
        *content_models.REW_KEYS.values(),
        *content_models.REWARD_EFFECT_KEYS.values(),
        content_models.CURRENT_WELL_KEY,
        content_models.FAMILIARITY_KEY,
        content_models.HISTORY_KEY,
        *content_models.SURPRISE_KEYS.values(),
        *content_models.RELATIVE_VALUE_KEYS.values(),
        content_models.RECENCY_KEY,
        *content_models.NEVER_KEYS.values(),
        *content_models.PATCH_SWITCH_KEYS.values(),
        *content_models.FIRST_VISIT_KEYS.values(),
        *content_models.DRIFT_KEYS.values(),
        *content_models.RULE_CHANGE_KEYS.values(),
        content_models.BEFORE_SWITCH_KEY,
    }
    assert by_place <= planted | curves


@pytest.mark.parametrize("name", list(BY_PLACE))
def test_each_term_by_place_is_recovered(recovery_rows, monkeypatch, name):
    """The planted values by place (times :data:`SCALE`) are within 3.3 SEs
    of the fit's estimates at every place (99.9 %), and the planted terms
    are seen: at least half of the values with a planted size of 0.1 or more
    are nearer their truth than half of it. (Under :data:`GENTLE` draws the
    working SE, that of one draw per event, overstates the estimates'
    spread: a level that few events tell from the place level, as after a
    patch switch, which nearly every synthetic event follows, has an SE above
    its size while its estimate is within a tenth of an SE of its truth; so
    the test of being seen reads the estimate, not its SE.)"""
    planted, model, estimands, base_curves = BY_PLACE[name]
    fit, drawn, truth = _planted_fit(
        recovery_rows, monkeypatch, planted, model, 2, base_curves=base_curves
    )
    seen, sized = 0, 0
    for estimand in estimands:
        scale = "per_raw_unit"
        (row,) = css.unit_estimands(fit, estimand, scale=scale).itertuples()
        (value,) = _value(truth, estimand, scale)
        assert row.why_no_value == "", (estimand, row.why_no_value)
        assert abs(row.estimate - value) <= 3.3 * row.se, (estimand, row, value)
        if abs(value) >= 0.1:
            sized += 1
            seen += abs(row.estimate - value) < abs(value) / 2
    assert sized and seen >= sized / 2, (seen, sized)


# --- The reward-effect curves by place (C4) ------------------------------------------


def test_the_reward_curves_are_planted_centered_on_each_places_rewarded_rows(cohort):
    sessions = cohort.kind_rows("No SWR")
    context = sim.animal_context(sessions, seed=0)
    scenario = sim.SCENARIOS["reward_curve_only"]
    pooled = pd.concat(list(sessions.values()), ignore_index=True)
    parts = [sim.term_values(r, scenario, context) for r in sessions.values()]
    for place in cc.EFFECT_PLACES:
        key = content_models.REWARD_EFFECT_KEYS[place]
        values = np.concatenate([p[key] for p in parts])
        rewarded = pooled[cc.REW_X_PLACE[place]].to_numpy() == 1
        assert rewarded.any()
        np.testing.assert_array_equal(values[~rewarded], 0.0)
        np.testing.assert_allclose(values[rewarded].mean(), 0.0, atol=1e-12)
        # the curve times the place's factor: early against late
        t = pooled.loc[rewarded, cc.ARRIVAL].to_numpy()
        early_minus_late = (
            values[rewarded][t < 1.0].mean() - values[rewarded][t > 6.0].mean()
        )
        assert np.sign(early_minus_late) == np.sign(sim.PLACE_FACTORS[place])
        assert sim.EFFECTS[key](0.0) == pytest.approx(
            sim.MODERATE * sim.PLACE_FACTORS[place]
        )
    for name in ("nothing", "familiarity_only", "history_only", "value_only"):
        assert not set(content_models.REWARD_EFFECT_KEYS.values()) & set(
            sim.SCENARIOS[name].planted
        )
    assert set(content_models.REWARD_EFFECT_KEYS.values()) <= set(
        sim.SCENARIOS["every_effect"].planted
    )


def test_the_truth_of_the_reward_effect_and_its_value_at_the_events_times(cohort):
    sessions = cohort.kind_rows("No SWR")
    context = sim.animal_context(sessions, seed=0)
    pooled = pd.concat(list(sessions.values()), ignore_index=True)
    times = pooled.loc[pooled[cc.CUR] == 1, cc.ARRIVAL].to_numpy()
    for scenario in ("every_effect", "nothing"):
        truth = sim.truth_table(sessions, scenario, seed=0, settings=SETTINGS)
        truth = truth[truth["fit_by"] == "animal"]
        planted = scenario != "nothing"
        for place in cc.EFFECT_PLACES:
            key = content_models.REWARD_EFFECT_KEYS[place]
            curve, center = sim.EFFECTS[key], context.curve_center[key]
            level = sim.MODERATE * sim.PLACE_FACTORS[place] * planted
            effect = truth[
                (truth["reading"] == "reward_effect_curves") & (truth["place"] == place)
            ]
            expected = level + (curve(effect["point"].to_numpy()) - center) * planted
            np.testing.assert_allclose(effect["truth"], expected)
            # at the animal rew:<place> is the planted level (the curve is
            # centered)
            np.testing.assert_allclose(_value(truth, f"rew:{place}"), level, atol=1e-12)
            at_events = level + (curve(np.clip(times, 0.0, 20.0)) - center) * planted
            np.testing.assert_allclose(
                _value(truth, f"{css.REWARD_AT_EVENT_TIMES}:{place}"),
                at_events.mean(),
            )


#: The smallest model of the reward on this visit by place: its levels and
#: curves.
REWARD = _small(
    "reward",
    *content_models.REW_KEYS.values(),
    *content_models.REWARD_EFFECT_KEYS.values(),
)

#: The seeds of the reward curves' recovery, and how many must recover.
REWARD_SEEDS = (1, 2, 3)
REWARD_RECOVERED = 3


def test_each_places_reward_curve_and_its_value_at_the_events_times_are_recovered(
    recovery_rows, monkeypatch
):
    planted = (
        *content_models.REW_KEYS.values(),
        *content_models.REWARD_EFFECT_KEYS.values(),
    )
    recovered = 0
    for seed in REWARD_SEEDS:
        with monkeypatch.context() as m:
            fit, drawn, truth = _planted_fit(recovery_rows, m, planted, REWARD, seed)
        curves = css.reward_effect_curves(fit, seed=0)
        ok = True
        for place in cc.EFFECT_PLACES:
            mine = truth[
                (truth["reading"] == "reward_effect_curves") & (truth["place"] == place)
            ]
            joined = curves[curves["place"] == place].merge(
                mine[["point", "truth"]].rename(
                    columns={"point": "time_since_arrival_s"}
                ),
                on="time_since_arrival_s",
            )
            joined = joined[joined["events_rewarded_after_pump"] > 0]
            assert len(joined) >= 5
            inside = (joined["low"] - BIAS <= joined["truth"]) & (
                joined["truth"] <= joined["high"] + BIAS
            )
            estimand = f"{css.REWARD_AT_EVENT_TIMES}:{place}"
            (row,) = css.unit_estimands(fit, estimand, cohort=drawn).itertuples()
            (value,) = _value(truth, estimand)
            # the planted effect is seen on the current arm, where it is
            # largest: the band excludes zero (on a place of a smaller factor
            # the one-draw band, wider than the GENTLE draws' spread, may not)
            if place == "current":
                assert ((joined["low"] > 0) | (joined["high"] < 0)).any(), place
            ok &= bool(inside.all() and abs(row.estimate - value) <= 2.576 * row.se)
        recovered += ok
    assert recovered >= REWARD_RECOVERED


def test_with_nothing_planted_the_reward_effects_band_holds_zero(
    recovery_rows, monkeypatch
):
    fit, _, truth = _planted_fit(recovery_rows, monkeypatch, (), REWARD, 2)
    curves = css.reward_effect_curves(fit, seed=0)
    curves = curves[curves["events_rewarded_after_pump"] > 0]
    assert len(curves) >= 5 * len(cc.EFFECT_PLACES)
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


#: The smallest models of the previous events' coefficients: the places
#: (the scenario's terms) without and with the two coefficients, the base's
#: clock curves planted flat (:func:`_without_base_curves`).
PLACES = _small(
    "places",
    *content_models.REW_KEYS.values(),
    *content_models.REWARD_EFFECT_KEYS.values(),
    content_models.CURRENT_WELL_KEY,
)
PLACES_PREV = _small(
    "places:prev",
    *PLACES.terms[2:],
    *content_models.PREV_TERM_KEYS.values(),
)


def _prev_fits(drawn, kind):
    fits = {}
    for model in (PLACES, PLACES_PREV):
        fits[model.name] = content_fit.fit_content_series(
            drawn[kind], model=model, kind=kind, settings=SETTINGS, collinearity=False
        )
        assert fits[model.name].records[0].status == "converged"
    return fits


def test_with_independent_draws_the_previous_events_coefficients_hold_zero(
    both_kinds, monkeypatch
):
    """With no visit deviation, events are independent given the model: the
    two coefficients' 99 % intervals hold zero in at least 5 of the 6
    (seed, coefficient) cases, and the model's readings do not move (the
    places' terms planted, ``places_only``, fitted by the smallest model of
    them with and without the two coefficients)."""
    monkeypatch.setitem(sim.VISIT_SD, "No SWR", 0.0)
    _without_base_curves(monkeypatch)
    held, moved = 0, []
    for seed in PREV_SEEDS:
        drawn = _drawn_with_previous(both_kinds, "places_only", seed)
        fits = _prev_fits(drawn, "No SWR")
        for estimand in (content_models.PREV_SELF, content_models.PREV_OTHER):
            (row,) = css.unit_estimands(
                fits[PLACES_PREV.name], estimand, scale="per_raw_unit"
            ).itertuples()
            assert row.why_no_value == ""
            held += abs(row.estimate) <= 2.576 * row.se
        for estimand in ("place_current", "rew:current"):
            base, variant = (
                css.unit_estimands(fits[m.name], estimand).iloc[0]
                for m in (PLACES, PLACES_PREV)
            )
            moved.append(abs(variant.estimate - base.estimate) / base.se)
    assert held >= 5
    assert max(moved) < 0.5, moved


def test_a_visit_deviation_makes_the_previous_same_kind_coefficient_positive(
    both_kinds, monkeypatch
):
    monkeypatch.setitem(sim.VISIT_SD, "No SWR", 2 * sim.VISIT_SD["No SWR"])
    _without_base_curves(monkeypatch)
    drawn = _drawn_with_previous(both_kinds, "nothing", 1)
    fit = content_fit.fit_content_series(
        drawn["No SWR"],
        model=_small("prev", *content_models.PREV_TERM_KEYS.values()),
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
    rewarded_current = cc.REW_X_PLACE["current"]
    kept = {}
    for key, rows in sessions.items():
        rewarded = rows.loc[rows[rewarded_current] == 1, cc.UNIT].unique()
        kept[key] = rows[~rows[cc.UNIT].isin(rewarded[::3])].reset_index(drop=True)
    truth = sim.truth_table(
        kept, "every_effect", seed=0, settings=SETTINGS, context=context
    )
    pooled = pd.concat(list(kept.values()), ignore_index=True)
    on = pooled[rewarded_current] == 1
    key = content_models.REWARD_EFFECT_KEYS["current"]
    remainder = (
        sim.EFFECTS[key](pooled.loc[on, cc.ARRIVAL].to_numpy())
        - context.curve_center[key]
    ).mean()
    assert abs(remainder) > 1e-4  # the subset's mean is not the draw's
    # with the surprise planted, rew:current also takes the surprise times the
    # subset's value centering less the draw's
    center = pooled.loc[pooled[cc.CUR] == 1, cc.VALUE_CURRENT].mean()
    surprise = sim.EFFECTS[content_models.SURPRISE_KEYS["current"]] * (
        center - context.value_center
    )
    np.testing.assert_allclose(
        _value(truth, "rew:current"), sim.MODERATE + remainder + surprise
    )
    with pytest.raises(ValueError, match="context"):
        sim.truth_table(
            kept,
            "every_effect",
            seed=0,
            settings=SETTINGS,
            context=sim.animal_context(cohort.kind_rows("SWR"), seed=0),
        )


def test_no_scenario_plants_a_length_term():
    """The models by place have no length term (the lead's decision of
    2026-12-11): the simulation plants none, and has no length variants."""
    assert not any("no_length" in name for name in sim.SCENARIOS)
    for gone in ("LENGTH_SLOPES", "VARIANTS", "ANY_VARIANT", "ON_THE_LENGTH_ROWS"):
        assert not hasattr(sim, gone)


# --- The place level's days are the fit's ----------------------------------------


def _few_near_wells_on_day_two(sessions, keep):
    """The rows with the near well of all but ``keep`` events of the second
    day made a far well (that day's copy of the near well's level then has
    ``keep`` events)."""
    near, far = "near_well", cc.REFERENCE_PLACE
    out = {}
    for key, rows in sessions.items():
        if key[1] == "20200102":
            events = rows.loc[rows[cc.PLACE] == near, cc.UNIT].unique()
            drop = rows[cc.UNIT].isin(events[keep:]) & (rows[cc.PLACE] == near)
            rows = rows.assign(
                **{
                    cc.PLACE: rows[cc.PLACE].mask(drop, far),
                    cc.PLACE_COLUMNS[near]: rows[cc.PLACE_COLUMNS[near]].mask(
                        drop, 0.0
                    ),
                    cc.PLACE_COLUMNS[far]: rows[cc.PLACE_COLUMNS[far]].mask(drop, 1.0),
                }
            )
        out[key] = rows
    return out


def test_a_place_level_averages_the_days_whose_copies_the_fit_keeps(cohort):
    """The second day has 3 events with a near well: the fit leaves that
    day's copy out (fewer than ``support.MIN_UNITS`` events), so the
    animal's near-well level is the first day's alone, and so is its
    truth."""
    estimand = css.PLACE_LEVELS["near_well"]
    sessions = _few_near_wells_on_day_two(cohort.kind_rows("No SWR"), keep=3)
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
    assert "place[near_well]@a1/20200102" in record.left_out
    assert css.unit_estimands(fit, estimand)["copies_left_out"].item() == 1
    truth = sim.truth_table(sessions, "nothing", seed=0, settings=SETTINGS)
    truth = truth[truth["fit_by"] == "animal"]
    days = truth[
        (truth["reading"] == "day_levels") & (truth["name"] == estimand)
    ].set_index("session_date")["truth"]
    np.testing.assert_allclose(_value(truth, estimand), days["20200101"])
    # with five events the copy is kept, and both days are averaged
    sessions = _few_near_wells_on_day_two(cohort.kind_rows("No SWR"), keep=5)
    truth = sim.truth_table(sessions, "nothing", seed=0, settings=SETTINGS)
    truth = truth[truth["fit_by"] == "animal"]
    days = truth[(truth["reading"] == "day_levels") & (truth["name"] == estimand)][
        "truth"
    ]
    np.testing.assert_allclose(_value(truth, estimand), days.mean())


# --- Each session's baselines, each day's deviation --------------------------------


def test_the_linear_predictor_reads_its_sessions_baselines_and_its_days_deviation(
    cohort,
):
    """Three sessions on two days, each with its own real shares: each row's
    planted predictor (scenario ``nothing``) is its session's baseline, its
    place's level, its day's deviation and each place's clocks times the
    place's factor, computed by hand."""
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

    def clock(name, curve, place):
        lo, hi = sf.CLOCK_BASES[name][:2]
        on = pooled[cc.PLACE] == place
        factor = sim.PLACE_FACTORS[place]
        center = factor * curve(np.clip(pooled.loc[on, name].to_numpy(), lo, hi)).mean()
        return lambda t: factor * curve(np.clip(t, lo, hi)) - center

    clocks = {
        place: (
            clock(cc.ARRIVAL, sim.arrival_curve, place),
            clock(cc.LEAVING, sim.leaving_curve, place),
        )
        for place in cc.EFFECT_PLACES
    }
    deviations = {}
    for day in ("20200101", "20200102"):
        z = np.random.default_rng(
            [
                seed,
                zlib.crc32(f"a1/{day}".encode()),
                zlib.crc32(kind.encode()),
                0,
            ]
        ).standard_normal(3)
        deviations[day] = {
            place: z[j] * sim.PLACE_DAY_SD[kind][place]
            for j, place in enumerate(("current", "near_well", "near_trunk"))
        }
    assert deviations["20200101"] != deviations["20200102"]
    baselines = []
    for key, rows in sessions.items():
        free = rows[rows[cc.PLACE].isin([cc.REFERENCE_PLACE, "far_trunk"])]
        mean = free.groupby(cc.ARM)[cc.RESPONSE].mean().reindex(range(9))
        baseline = np.log(np.maximum(mean.fillna(1 / 9).to_numpy(), 1e-3))
        baselines.append(baseline)
        place = rows[cc.PLACE].to_numpy()
        expected = baseline[rows[cc.ARM].to_numpy()]
        for name in ("current", "near_well", "near_trunk"):
            level = sim.PLACE_LEVELS[name] + deviations[key[1]][name]
            expected = expected + level * (place == name)
        for name, (arrival, leaving) in clocks.items():
            on = place == name
            expected = expected + on * arrival(rows[cc.ARRIVAL].to_numpy())
            expected = expected + on * leaving(rows[cc.LEAVING].to_numpy())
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
    part = sim.term_values(rows, sim.SCENARIOS["nothing"], short)["arrival:current"]
    assert short.curve_center["arrival:current"] == pytest.approx(2.0)
    np.testing.assert_allclose(part[current], 0.0, atol=1e-12)
    wide = sim.animal_context({key: rows}, seed=0)
    part = sim.term_values(rows, sim.SCENARIOS["nothing"], wide)["arrival:current"]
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
