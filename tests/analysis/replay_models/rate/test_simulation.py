"""The simulated response of the rate series: events drawn forward on visits,
the rows rebuilt from them by the cohort step, and the planted truth.

The visits are simulated sessions (``tests/support``) with synthetic visit
covariates; every fitted number is a simulation number."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models import visit_cohort as vc
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.analysis.replay_models.rate import simulation as sr
from continuum_swr_replay.analysis.replay_models.rate.event_history import (
    OTHER_KIND_LAGS,
    SAME_KIND_LAGS,
)
from continuum_swr_replay.analysis.replay_models.rate.forward_draw import KINDS
from continuum_swr_replay.analysis.replay_models.visit_covariates import (
    AFTER_RULE_CHANGE,
    RELATIVE_VALUE,
    SINCE_RULE_CHANGE,
    SINCE_WELL_VISIT,
    UNCERTAINTY,
    UNTIL_PATCH_SWITCH,
    VALUE,
    VISITED_BEFORE,
)
from continuum_swr_replay.analysis.replay_models.visit_design import KIND_GIVEN_AN_EVENT
from continuum_swr_replay.intervals import intersect
from continuum_swr_replay.parameters import (
    DECODE_SAMPLE_S,
    NON_LOCAL_DEAD_TIME_S,
    NON_LOCAL_MIN_GAP_S,
)
from tests.support._event_history_simulation import simulate_session
from tests.support._visit_rate_cohorts import with_visit_covariates

KEYS = [("j16", f"2021070{d}", "02_r1") for d in (1, 2)]
SETTINGS = rate_models.VisitRateSettings()


def _session(key, i, n_visits, stop_at_poke_out=False):
    """A simulated session with no event: its tables, and its in-visit bins
    with synthetic covariates (the same per visit whatever the events). With
    ``stop_at_poke_out`` each stop ends at its visit's final poke-out, so
    that an event running past the poke-out leaves its stop."""
    s = simulate_session(key, n_visits=n_visits, seed=i)
    if stop_at_poke_out:
        stops = s.stop_table.assign(stop_end=s.stop_table["visit_last_poke_out_s"])
        s = type(s)(s.key, stops, s.events, s.port_experiences, s.excluded_intervals)
    free = vc.cohort_rows(
        s.stop_table,
        s.events.iloc[:0],
        s.port_experiences,
        kind="SWR",
        excluded_intervals=s.excluded_intervals,
    ).rows
    return s, with_visit_covariates(free, 50 + i)


def _drawn(scenario, seed, n_visits=60, keys=KEYS, stop_at_poke_out=False):
    """Each session's drawn events and its cohort rows of both kinds rebuilt
    from the events that enter the tables (with the same covariates)."""
    sessions = {
        k: _session(k, i, n_visits, stop_at_poke_out) for i, k in enumerate(keys)
    }
    scales = sr.scales_of({k: free for k, (_, free) in sessions.items()})
    out = {}
    for i, (key, (s, free)) in enumerate(sessions.items()):
        events = sr.draw_session(
            free,
            s.stop_table,
            s.port_experiences,
            s.excluded_intervals,
            animal="j16",
            scenario=scenario,
            scales=scales,
            seed=seed,
            key=key,
        )
        rows = {}
        for kind in KINDS:
            cohort = vc.cohort_rows(
                s.stop_table,
                sr.table_events(events),
                s.port_experiences,
                kind=kind,
                excluded_intervals=s.excluded_intervals,
            )
            covariates = with_visit_covariates(cohort.rows, 50 + i)
            rows[kind] = type(cohort)(kind, covariates, cohort.counts)
        out[key] = (free, events, rows)
    return out, scales


# --- The draw ------------------------------------------------------------------


def test_same_seed_same_data_set_bit_for_bit():
    first, _ = _drawn(sr.SCENARIOS["all_planted"], seed=3)
    again, _ = _drawn(sr.SCENARIOS["all_planted"], seed=3)
    other, _ = _drawn(sr.SCENARIOS["all_planted"], seed=4)
    for key in KEYS:
        pd.testing.assert_frame_equal(first[key][1], again[key][1])
        for kind in KINDS:
            pd.testing.assert_frame_equal(
                first[key][2][kind].rows, again[key][2][kind].rows
            )
    assert not first[KEYS[0]][1].equals(other[KEYS[0]][1])


def test_each_session_and_visit_has_its_own_stream_and_scenarios_share_them():
    a, b = sr.visit_term_rng(1, KEYS[0]), sr.visit_term_rng(1, KEYS[1])
    assert a.random() != b.random()
    assert sr.visit_rng(1, KEYS[0], 3).random() != sr.visit_rng(1, KEYS[0], 4).random()
    # the event rule's switch changes no draw, only what enters the tables
    on, _ = _drawn(sr.SCENARIOS["nothing_planted"], seed=5, stop_at_poke_out=True)
    off, _ = _drawn(
        sr.SCENARIOS["nothing_planted_no_event_rule"], seed=5, stop_at_poke_out=True
    )
    for key in KEYS:
        drawn = ["event_start_s", "event_end_s", "is_swr"]
        pd.testing.assert_frame_equal(on[key][1][drawn], off[key][1][drawn])


def test_the_visit_term_is_one_draw_per_visit_and_the_effects_are_per_kind():
    _, free = _session(KEYS[0], 0, 40)
    scales = sr.scales_of({KEYS[0]: free})
    known = (
        sr.arrival_curve(free[rate_models.ARRIVAL])
        + sr.REWARD_LOG_RATIO * free[rate_models.REWARD]
    ).to_numpy()
    nothing = sr.step_log_ratio(
        free,
        sr.SCENARIOS["nothing_planted"],
        scales,
        "j16",
        sr.visit_term_rng(2, KEYS[0]),
    )
    for k, kind in enumerate(KINDS):
        term = pd.Series(nothing[:, k] - known - sr.BASE_LOG_RATE[kind])
        per_visit = term.groupby(free[rate_models.UNIT].to_numpy())
        assert (per_visit.max() - per_visit.min()).max() < 1e-12
        assert per_visit.first().std() == pytest.approx(
            sr.VISIT_SD["j16"][kind], rel=0.4
        )
    planted = sr.planted_log_ratio(free, sr.SCENARIOS["all_planted"], scales)
    assert np.abs(planted).max() > 0.1
    for name, kinds in (("all_planted", KINDS), ("kind_difference", ("SWR",))):
        with_effects = sr.step_log_ratio(
            free, sr.SCENARIOS[name], scales, "j16", sr.visit_term_rng(2, KEYS[0])
        )
        for k, kind in enumerate(KINDS):
            expected = planted if kind in kinds else 0.0
            np.testing.assert_allclose(
                with_effects[:, k] - nothing[:, k], expected, atol=1e-12
            )


def test_without_the_visit_term_the_history_stays_and_no_visit_has_a_level():
    """The control scenarios ``*_no_visit_term``: the same planted effects,
    event rule and kinds; the animal's history kernels are drawn and are the
    truth, as with the visit term; no visit has its own level."""
    with_term = sr.SCENARIOS["alone_value"]
    scenario = sr.SCENARIOS["alone_value_no_visit_term"]
    assert scenario.planted == with_term.planted
    assert (scenario.event_rule, scenario.kinds) == (True, KINDS)
    for name in ("nothing_planted", "all_planted"):
        assert sr.SCENARIOS[f"{name}_no_visit_term"].planted == (
            sr.SCENARIOS[name].planted
        )
    drawn = sr._planted_history("j16", scenario.noise)
    lag = np.array([0.003, 0.05, 0.3, 3.0])
    for kind in KINDS:
        other = KINDS[1] if kind == KINDS[0] else KINDS[0]
        np.testing.assert_array_equal(
            drawn.kernel(kind, kind)(lag), sr.history_kernel("j16", kind, "self")(lag)
        )
        np.testing.assert_array_equal(
            drawn.kernel(kind, other)(lag), sr.history_kernel("j16", kind, "other")(lag)
        )
    _, free = _session(KEYS[0], 0, 40)
    scales = sr.scales_of({KEYS[0]: free})
    known = (
        sr.arrival_curve(free[rate_models.ARRIVAL])
        + sr.REWARD_LOG_RATIO * free[rate_models.REWARD]
    ).to_numpy() + sr.planted_log_ratio(free, scenario, scales)
    log_ratio = sr.step_log_ratio(
        free, scenario, scales, "j16", sr.visit_term_rng(2, KEYS[0])
    )
    for k, kind in enumerate(KINDS):
        np.testing.assert_allclose(
            log_ratio[:, k], sr.BASE_LOG_RATE[kind] + known, atol=1e-12
        )
    truth, _, _ = _truth("alone_value_no_visit_term")
    reference, _, _ = _truth("alone_value")
    for kind in KINDS:
        for past_kind in ("same", "other"):
            point, value = _curve(truth, "history_curves", kind, past_kind=past_kind)
            ref_point, ref_value = _curve(
                reference, "history_curves", kind, past_kind=past_kind
            )
            np.testing.assert_array_equal(point, ref_point)
            np.testing.assert_array_equal(value, ref_value)
            assert np.abs(value).max() > 0.1


def test_the_draw_plants_each_kinds_own_kernels():
    planted = sr._planted_history("j16", "nuisance")
    lag = np.array([0.003, 0.05, 0.12, 0.3, 1.0, 3.0])
    for kind in KINDS:
        other = KINDS[1] if kind == KINDS[0] else KINDS[0]
        np.testing.assert_array_equal(
            planted.kernel(kind, kind)(lag), sr.history_kernel("j16", kind, "self")(lag)
        )
        np.testing.assert_array_equal(
            planted.kernel(kind, other)(lag),
            sr.history_kernel("j16", kind, "other")(lag),
        )
    assert not np.allclose(
        sr.history_kernel("j16", "SWR", "self")(lag),
        sr.history_kernel("j16", "SWR", "other")(lag),
    )


def test_the_history_kernel_is_smooth_through_the_band_values():
    edges = np.asarray(sr.HISTORY_BAND_EDGES_S)
    middle = np.r_[edges[1] / 2, np.sqrt(edges[1:-1] * edges[2:])]
    kernel = sr.history_kernel("j16", "SWR", "self")
    np.testing.assert_allclose(kernel(middle), sr.HISTORY_BANDS["j16"]["SWR"]["self"])
    assert kernel(np.array([5.0, 6.0])) == pytest.approx([0.0, 0.0], abs=1e-12)
    # no corner: the second difference on a fine axis is small everywhere
    assert sr.history_kernel_roughness(400) < 0.01


def test_the_at_risk_rows_are_rebuilt_from_the_drawn_events():
    drawn, _ = _drawn(sr.SCENARIOS["nothing_planted"], seed=1)
    for free, events, rows in drawn.values():
        kept = sr.table_events(events)
        assert len(kept) > 50
        swr, no_swr = rows["SWR"].rows, rows["No SWR"].rows
        # one risk set: the same bins and exposure for both kinds
        np.testing.assert_array_equal(swr["exposure"], no_swr["exposure"])
        # events and their durations are on the 2 ms decode grid
        span = (kept["event_end_s"] - kept["event_start_s"]) / DECODE_SAMPLE_S
        np.testing.assert_allclose(span, np.round(span), atol=1e-6)
        # the time an event of either kind covers, and its dead time, is not
        # at risk: the free bins' seconds less those seconds inside them
        bins = free[["bin_start_s", "bin_end_s"]].to_numpy()
        spans = kept[["event_start_s", "event_end_s"]].to_numpy()
        spans[:, 1] += NON_LOCAL_DEAD_TIME_S
        inside = np.diff(intersect(bins, spans), axis=1).sum()
        assert swr["exposure"].sum() == pytest.approx(
            np.diff(bins, axis=1).sum() - inside, abs=1e-6
        )
        # every start that enters the tables is counted once, in its kind's rows
        for kind, flag in (("SWR", True), ("No SWR", False)):
            n_kind = int((kept["is_swr"] == flag).sum())
            counts = rows[kind].counts
            assert counts["events_selected"] + counts["starts_not_at_risk"] == n_kind
            assert counts["starts_not_at_risk"] == 0
        # no start lies within the minimum gap after an end
        ordered = kept.sort_values("event_start_s")
        gap = (
            ordered["event_start_s"].to_numpy()[1:]
            - ordered["event_end_s"].to_numpy()[:-1]
        )
        assert gap.min() >= NON_LOCAL_MIN_GAP_S - 1e-9
        # the past events' lags come from the drawn events
        assert swr[SAME_KIND_LAGS].map(len).sum() > 0


def test_the_event_rule_drops_the_events_that_leave_their_stop_and_can_be_off():
    on, _ = _drawn(sr.SCENARIOS["nothing_planted"], seed=6, stop_at_poke_out=True)
    off, _ = _drawn(
        sr.SCENARIOS["nothing_planted_no_event_rule"], seed=6, stop_at_poke_out=True
    )
    n_crossing = 0
    for key in KEYS:
        events = on[key][1]
        crosses = events["crosses_piece_end"].to_numpy()
        departure = events["event_start_s"] + events["time_until_visit_end_s"]
        np.testing.assert_array_equal(crosses, events["event_end_s"] > departure)
        n_crossing += int(crosses.sum())
        assert len(sr.table_events(events)) == int((~crosses).sum())
        assert len(sr.table_events(off[key][1])) == len(off[key][1])
        # a dropped event's start is in no row; without the rule it is
        n_on = sum(on[key][2][k].counts["events_selected"] for k in KINDS)
        n_off = sum(off[key][2][k].counts["events_selected"] for k in KINDS)
        assert n_off - n_on == int(crosses.sum())
    assert n_crossing > 0


# --- The truth ---------------------------------------------------------------------


def _truth(scenario_name, seed=2, fit_bys=("animal", "day")):
    drawn, scales = _drawn(sr.SCENARIOS[scenario_name], seed=seed)
    rows = {key: r["SWR"].rows for key, (_, _, r) in drawn.items()}
    truth = sr.truth_table(
        rows,
        sr.SCENARIOS[scenario_name],
        scales,
        animal="j16",
        fit_bys=list(fit_bys),
        settings=SETTINGS,
    )
    return truth, rows, scales


def _curve(truth, reading, kind="SWR", fit_by="animal", past_kind="", unit=None):
    part = truth[
        (truth["reading"] == reading)
        & (truth["kind"] == kind)
        & (truth["fit_by"] == fit_by)
        & (truth["past_kind"] == past_kind)
    ]
    if unit is not None:
        part = part[part["session_date"] == unit]
    return part["point"].to_numpy(), part["truth"].to_numpy()


def _value(truth, name, kind="SWR", fit_by="animal", unit=None):
    part = truth[truth["name"] == name]
    return _curve(part, "values", kind, fit_by, unit=unit)[1][0]


def test_the_truth_of_each_term_is_the_term_the_draw_used():
    truth, rows, scales = _truth("all_planted")
    pooled = pd.concat(rows.values(), ignore_index=True)
    lag, value = _curve(truth, "lag_curves")
    np.testing.assert_allclose(value, sr.EFFECTS[rate_models.REWARD_HISTORY_KEY](lag))
    # no scenario plants the visits until a switch: that curve's truth is 0
    for reading in ("effect", "shape"):
        _, flat = _curve(truth, f"count_{reading}_curves_{UNTIL_PATCH_SWITCH}")
        assert flat.size and (flat == 0).all()
    # the planted curve since a switch is not a step: no exact truth of one
    assert np.isnan(_value(truth, rate_models.FIRST_VISIT))
    for key, count in rate_models.COUNT_TERMS.items():
        if key not in sr.EFFECTS:
            continue
        n, value = _curve(truth, f"count_effect_curves_{count}")
        np.testing.assert_allclose(value, sr.EFFECTS[key](n))
        # the level after the change: the curve's mean over the applied bins
        applies = rate_models.curve_applies(pooled, count)
        level = sr.EFFECTS[key](pooled.loc[applies, count].to_numpy()).mean()
        assert _value(truth, rate_models.APPLIES[count]) == pytest.approx(level)
        n, value = _curve(truth, f"count_shape_curves_{count}")
        np.testing.assert_allclose(value, sr.EFFECTS[key](n) - level)
        assert level > 0.01
    for past_kind, which in (("same", "self"), ("other", "other")):
        lag_s, value = _curve(truth, "history_curves", past_kind=past_kind)
        np.testing.assert_allclose(value, sr.history_kernel("j16", "SWR", which)(lag_s))
    trial, value = _curve(truth, "drift_curves")
    drift = sr.EFFECTS[rate_models.DRIFT_KEY]
    np.testing.assert_allclose(
        value - drift(trial), -drift(pooled[rate_models.TRIAL].to_numpy()).mean()
    )
    for name, column in (
        (VALUE, VALUE),
        (rate_models.REW_X_VALUE, VALUE),
    ):
        expected = sr.MODERATE_LOG_RATIO / scales.sd[column]
        assert _value(truth, name) == pytest.approx(expected)
    # all_planted plants the joint model's terms, not the uncertainty (the
    # lead's decision of 2026-12-03)
    assert _value(truth, UNCERTAINTY) == 0.0
    # rew is the reward effect at the unit's mean value: at a day unit the
    # mean differs from the animal's center the draw used
    for day in sorted(set(truth["session_date"]) - {""}):
        day_rows = pooled[pooled["session_date"] == day]
        mean = day_rows.drop_duplicates(["epoch", rate_models.UNIT])[VALUE].mean()
        expected = sr.REWARD_LOG_RATIO + sr.MODERATE_LOG_RATIO / scales.sd[VALUE] * (
            mean - scales.center[VALUE]
        )
        rew = _value(truth, "rew", fit_by="day", unit=day)
        assert rew == pytest.approx(expected)
        assert rew != pytest.approx(sr.REWARD_LOG_RATIO, abs=1e-6)
        _, curve = _curve(truth, "reward_effect_curves", fit_by="day", unit=day)
        np.testing.assert_allclose(curve, rew)
    assert set(truth["truth_of"]) == {sr.TRUTH_OF}


def test_the_planted_count_curve_applies_only_after_the_first_change():
    _, free = _session(KEYS[0], 0, 120)
    scales = sr.scales_of({KEYS[0]: free})
    effect = sr.planted_log_ratio(
        free, sr.Scenario((rate_models.RULE_CHANGE_KEY,)), scales
    )
    before = free[AFTER_RULE_CHANGE].to_numpy() == 0
    assert before.any() and free.loc[before, SINCE_RULE_CHANGE].notna().all()
    assert (effect[before] == 0).all()
    np.testing.assert_allclose(
        effect[~before],
        sr.EFFECTS[rate_models.RULE_CHANGE_KEY](free.loc[~before, SINCE_RULE_CHANGE]),
    )


def test_the_kind_difference_and_the_kind_model_have_their_truth():
    truth, _, scales = _truth("kind_difference", fit_bys=("animal",))
    slope = sr.MODERATE_LOG_RATIO / scales.sd[VALUE]
    assert _value(truth, VALUE, "SWR") == pytest.approx(slope)
    assert _value(truth, VALUE, "No SWR") == 0.0
    assert _value(truth, VALUE, KIND_GIVEN_AN_EVENT) == pytest.approx(slope)
    _, swr_self = _curve(truth, "history_curves", "SWR", past_kind="same")
    _, no_other = _curve(truth, "history_curves", "No SWR", past_kind="other")
    _, kind_past_swr = _curve(
        truth, "history_curves", KIND_GIVEN_AN_EVENT, past_kind="SWR"
    )
    np.testing.assert_allclose(kind_past_swr, swr_self - no_other)
    _, swr_other = _curve(truth, "history_curves", "SWR", past_kind="other")
    _, no_self = _curve(truth, "history_curves", "No SWR", past_kind="same")
    _, kind_past_no = _curve(
        truth, "history_curves", KIND_GIVEN_AN_EVENT, past_kind="No SWR"
    )
    np.testing.assert_allclose(kind_past_no, swr_other - no_self)
    assert not np.allclose(kind_past_no, kind_past_swr)
    # with every effect planted for both kinds the kind model's terms are 0
    both, _, _ = _truth("all_planted", fit_bys=("animal",))
    kind = both[
        (both["kind"] == KIND_GIVEN_AN_EVENT) & (both["reading"] != "history_curves")
    ]
    assert np.allclose(kind["truth"].fillna(0.0), 0.0)


#: The estimand id of the value slope in rewarded time.
VALUE_IN_REWARDED_TIME = "value_in_rewarded_time"


def test_the_value_slope_in_rewarded_time_has_its_truth():
    """Its truth is the planted value slope plus the planted product slope
    per raw unit of value, for each kind (the kind model's: the SWR truth
    less the No SWR truth), 0 where nothing is planted."""
    slope = sr.MODERATE_LOG_RATIO
    for name, kinds, value, product in (
        ("all_planted", ("SWR", "No SWR"), 1, 1),
        ("kind_difference", ("SWR",), 1, 1),
        ("alone_value", ("SWR", "No SWR"), 1, 0),
        ("alone_surprise", ("SWR", "No SWR"), 0, 1),
        ("nothing_planted", (), 0, 0),
    ):
        truth, _, scales = _truth(name, fit_bys=("animal",))
        expected = (value + product) * slope / scales.sd[VALUE]
        for kind in KINDS:
            got = _value(truth, VALUE_IN_REWARDED_TIME, kind)
            assert got == pytest.approx(expected if kind in kinds else 0.0), name
            assert got == pytest.approx(
                _value(truth, VALUE, kind)
                + _value(truth, rate_models.REW_X_VALUE, kind)
            )
        for kind in (*KINDS, KIND_GIVEN_AN_EVENT):
            assert _value(truth, "value_in_unrewarded_time", kind) == _value(
                truth, VALUE, kind
            )
            assert _value(truth, "value_rewarded_less_unrewarded", kind) == _value(
                truth, rate_models.REW_X_VALUE, kind
            )
        swr, no_swr = (_value(truth, VALUE_IN_REWARDED_TIME, k) for k in KINDS)
        kind_model = _value(truth, VALUE_IN_REWARDED_TIME, KIND_GIVEN_AN_EVENT)
        assert kind_model == pytest.approx(swr - no_swr), name


def test_the_reward_at_the_events_times_has_its_truth():
    """No scenario plants a reward-by-time curve, so the truth of the reward
    effect at the events' times is the truth of ``rew`` (the planted reward
    effect at the unit's mean value) for each kind and unit; the kind
    model's is the SWR truth less the No SWR truth."""
    for name in ("all_planted", "nothing_planted", "alone_surprise"):
        truth, _, _ = _truth(name)
        for fit_by in ("animal", "day"):
            units = truth.loc[truth["fit_by"] == fit_by, "session_date"].unique()
            for unit in units:
                read = {
                    kind: _value(truth, "rew_at_event_times", kind, fit_by, unit)
                    for kind in (*KINDS, KIND_GIVEN_AN_EVENT)
                }
                for kind in KINDS:
                    assert read[kind] == pytest.approx(
                        _value(truth, "rew", kind, fit_by, unit)
                    ), (name, kind)
                assert read[KIND_GIVEN_AN_EVENT] == pytest.approx(
                    read["SWR"] - read["No SWR"]
                )


# --- A large draw against the stored truth ------------------------------------------


def _predictor(term, rows, truth, scales):
    """The planted term's log rate at each bin, built from the STORED truth
    (so that the draw is checked against the truth, not against itself)."""
    if term == rate_models.REWARD_HISTORY_KEY:
        lag, value = _curve(truth, "lag_curves")
        columns = [f"past_visit_reward_lag_{int(j)}" for j in lag]
        return rows[columns].to_numpy(dtype=float) @ value
    if term == rate_models.DRIFT_KEY:
        trial, value = _curve(truth, "drift_curves")
        return np.interp(rows[rate_models.TRIAL].to_numpy(dtype=float), trial, value)
    if term in rate_models.COUNT_TERMS:
        count = rate_models.COUNT_TERMS[term]
        n, value = _curve(truth, f"count_effect_curves_{count}")
        x = np.interp(rows[count].fillna(0.0).to_numpy(dtype=float), n, value)
        return np.where(rate_models.curve_applies(rows, count), x, 0.0)
    if term in (rate_models.RECENCY_KEY, rate_models.NEVER_KEY):
        n, value = _curve(truth, "recency_curves")
        x = np.interp(rows[SINCE_WELL_VISIT].to_numpy(dtype=float), n, value)
        level = _value(truth, rate_models.NEVER_VISITED)
        return np.where(rows[VISITED_BEFORE].to_numpy() == 1, x, level)
    name, column = {
        rate_models.VALUE_KEY: (VALUE, VALUE),
        rate_models.RELATIVE_VALUE_KEY: (RELATIVE_VALUE, RELATIVE_VALUE),
        rate_models.UNCERTAINTY_KEY: (UNCERTAINTY, UNCERTAINTY),
        rate_models.REW_X_VALUE_KEY: (rate_models.REW_X_VALUE, VALUE),
    }[term]
    x = np.nan_to_num(rows[column].to_numpy(dtype=float) - scales.center[column])
    out = _value(truth, name) * x
    if term == rate_models.REW_X_VALUE_KEY:
        out = out * rows[rate_models.REWARD].to_numpy(dtype=float)
    return out


def _poisson_gain(count, offset, predictor):
    """The Poisson fit of ``log mu = offset + a + g * predictor``: ``g`` and
    its standard error (Newton's method)."""
    X = np.column_stack([np.ones_like(predictor), predictor])
    beta = np.array([np.log(count.sum() / np.exp(offset).sum()), 0.0])
    for _ in range(50):
        mu = np.exp(offset + X @ beta)
        step = np.linalg.solve(X.T @ (X * mu[:, None]), X.T @ (count - mu))
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    mu = np.exp(offset + X @ beta)
    cov = np.linalg.inv(X.T @ (X * mu[:, None]))
    return float(beta[1]), float(np.sqrt(cov[1, 1]))


@pytest.mark.slow
@pytest.mark.parametrize("term", ["rew", *sr.EFFECTS])
def test_a_large_draw_recovers_the_stored_truth_of_each_term(term, monkeypatch):
    """Nuisance off (no history, no visit term), one effect planted alone at
    three times its size (for power); the at-risk bins rebuilt from the draw;
    a Poisson fit of the gain of the term's log rate built from the stored
    truth, with the known arrival curve (and reward) in the offset: the gain
    is 1 for both kinds."""
    planted = () if term == "rew" else (term,)
    if term != "rew":
        effect = sr.EFFECTS[term]
        larger = 3.0 * effect if np.isscalar(effect) else (lambda x: 3.0 * effect(x))
        monkeypatch.setitem(sr.EFFECTS, term, larger)
    scenario = sr.Scenario(planted, "independent")
    keys = [("j16", f"202107{d:02d}", "02_r1") for d in range(1, 7)]
    drawn, scales = _drawn(scenario, seed=11, n_visits=300, keys=keys)
    rows_swr = {key: r["SWR"].rows for key, (_, _, r) in drawn.items()}
    truth = sr.truth_table(
        rows_swr, scenario, scales, animal="j16", fit_bys=["animal"], settings=SETTINGS
    )
    for kind in KINDS:
        rows = pd.concat(
            [r[kind].rows for _, _, r in drawn.values()], ignore_index=True
        )
        offset = np.log(rows[rate_models.EXPOSURE].to_numpy()) + sr.arrival_curve(
            rows[rate_models.ARRIVAL].to_numpy()
        )
        kind_truth = truth[truth["kind"] == kind].assign(kind="SWR")
        if term == "rew":
            predictor = rows[rate_models.REWARD].to_numpy(dtype=float) * _value(
                kind_truth, "rew"
            )
        else:
            offset = offset + sr.REWARD_LOG_RATIO * rows[rate_models.REWARD].to_numpy()
            predictor = _predictor(term, rows, kind_truth, scales)
        gain, se = _poisson_gain(
            rows[rate_models.RESPONSE].to_numpy(), offset, predictor
        )
        assert se < 0.2, (term, kind, se)
        assert abs(gain - 1.0) < 3.5 * se, (term, kind, gain, se)


def test_an_unknown_animal_or_scenario_is_refused():
    with pytest.raises(ValueError, match="no planted effect"):
        sr.Scenario(("not a term",))
    with pytest.raises(ValueError, match="noise"):
        sr.Scenario((), "loud")
    with pytest.raises(ValueError, match="kinds"):
        sr.Scenario((), kinds=("MUA",))
    s, free = _session(("ann", "20200101", "02_r1"), 0, 10)
    with pytest.raises(ValueError, match="no nuisance values"):
        sr.draw_session(
            free,
            s.stop_table,
            s.port_experiences,
            s.excluded_intervals,
            animal="ann",
            scenario=sr.SCENARIOS["nothing_planted"],
            scales=sr.scales_of({"k": free}),
            seed=0,
            key=s.key,
        )


# --- The history and the visit term against drawn events ---------------------------

#: The data sets of the checks below, fixed before they were run.
CHECK_SEEDS = tuple(range(101, 109))
CHECK_KEYS = [("j16", f"202108{d:02d}", "02_r1") for d in (1, 2)]


def _pooled(scenario, n_visits=150):
    """The 8 data sets of :data:`CHECK_SEEDS`, drawn on the same sessions,
    each kind's at-risk rows pooled (a data set's sessions renamed by its
    seed), with the truth of the first."""
    rows = {kind: [] for kind in KINDS}
    truth = None
    for seed in CHECK_SEEDS:
        drawn, scales = _drawn(scenario, seed=seed, n_visits=n_visits, keys=CHECK_KEYS)
        if truth is None:
            truth = sr.truth_table(
                {key: r["SWR"].rows for key, (_, _, r) in drawn.items()},
                scenario,
                scales,
                animal="j16",
                fit_bys=["animal"],
                settings=SETTINGS,
            )
        for _, _, r in drawn.values():
            for kind in KINDS:
                rows[kind].append(r[kind].rows.assign(data_set=seed))
    return {k: pd.concat(v, ignore_index=True) for k, v in rows.items()}, truth


def _poisson(count, offset, X):
    """The Poisson fit of ``log mu = offset + a + X b``: ``b`` and its
    standard errors."""
    X = np.column_stack([np.ones(len(count)), X])
    beta = np.zeros(X.shape[1])
    beta[0] = np.log(count.sum() / np.exp(offset).sum())
    for _ in range(100):
        mu = np.exp(offset + X @ beta)
        step = np.linalg.solve(X.T @ (X * mu[:, None]), X.T @ (count - mu))
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    mu = np.exp(offset + X @ beta)
    cov = np.linalg.inv(X.T @ (X * mu[:, None]))
    return beta[1:], np.sqrt(np.diag(cov))[1:]


def _summed_kernel(lag_lists, lag_s, values):
    """Each bin's history term: the stored truth curve (linear on the history
    axis between its grid points) summed over the bin's past events' lags."""
    c = SETTINGS.history_axis_constant_s
    lags = lag_lists.explode().dropna().astype(float)
    at = np.interp(np.log(lags.to_numpy() + c), np.log(lag_s + c), values)
    return (
        (
            pd.Series(at, index=lags.index)
            .groupby(level=0)
            .sum()
            .reindex(lag_lists.index)
        )
        .fillna(0.0)
        .to_numpy()
    )


@pytest.mark.slow
def test_the_history_truth_is_the_history_of_the_drawn_events(monkeypatch):
    """The visit term off (its SD set to 0) so that the history alone is
    the noise; 8 data sets (seeds fixed in advance) pooled; for each kind a
    Poisson fit of the gains of the same-kind and the other-kind history
    terms, each built from the STORED truth curve summed over the bin's past
    events (their lags from the end to the first at-risk instant, as the row
    builders give them). Pass rule, stated before the run: each gain within
    3.5 standard errors of 1, each standard error below 0.15. A draw that
    measured the lag from the start, read it at the bin's left edge, or
    swapped the two kernels would fail it."""
    monkeypatch.setitem(sr.VISIT_SD, "j16", {"SWR": 0.0, "No SWR": 0.0})
    rows, truth = _pooled(sr.SCENARIOS["nothing_planted"], n_visits=300)
    for kind in KINDS:
        r = rows[kind]
        kind_truth = truth[truth["kind"] == kind].assign(kind="SWR")
        offset = (
            np.log(r[rate_models.EXPOSURE].to_numpy())
            + sr.arrival_curve(r[rate_models.ARRIVAL].to_numpy())
            + sr.REWARD_LOG_RATIO * r[rate_models.REWARD].to_numpy()
        )
        terms = []
        for column, past_kind in (
            (SAME_KIND_LAGS, "same"),
            (OTHER_KIND_LAGS, "other"),
        ):
            lag_s, values = _curve(kind_truth, "history_curves", past_kind=past_kind)
            terms.append(_summed_kernel(r[column], lag_s, values))
        gain, se = _poisson(
            r[rate_models.RESPONSE].to_numpy(), offset, np.column_stack(terms)
        )
        print(kind, "gains", gain, "se", se)
        assert (se < 0.15).all(), (kind, se)
        assert (np.abs(gain - 1.0) < 3.5 * se).all(), (kind, gain, se)


@pytest.mark.slow
def test_the_visit_term_sd_is_recovered_from_the_drawn_counts(monkeypatch):
    """No history (its bands set to 0) and a visit SD of 0.6 for both kinds;
    the 8 data sets pooled; the expected count of each visit from a Poisson
    fit without the visit term; the moment estimate ``log(1 + sum((y - m)^2
    - y) / sum(m^2))`` of the visit term's variance. Pass rule, stated
    before the run: the estimated SD within 0.15 of 0.6 for each kind, and
    below 0.2 when the planted SD is 0."""
    bands = sr.HISTORY_BANDS["j16"]
    zero = {
        k: {w: tuple(0.0 for _ in v) for w, v in b.items()} for k, b in bands.items()
    }
    monkeypatch.setitem(sr.HISTORY_BANDS, "j16", zero)
    for planted_sd, check in (
        (0.6, lambda sd: abs(sd - 0.6) < 0.15),
        (0.0, lambda sd: sd < 0.2),
    ):
        monkeypatch.setitem(
            sr.VISIT_SD, "j16", {"SWR": planted_sd, "No SWR": planted_sd}
        )
        rows, _ = _pooled(sr.SCENARIOS["nothing_planted"], n_visits=100)
        for kind in KINDS:
            r = rows[kind]
            offset = (
                np.log(r[rate_models.EXPOSURE].to_numpy())
                + sr.arrival_curve(r[rate_models.ARRIVAL].to_numpy())
                + sr.REWARD_LOG_RATIO * r[rate_models.REWARD].to_numpy()
            )
            count = r[rate_models.RESPONSE].to_numpy()
            mu = np.exp(offset) * count.sum() / np.exp(offset).sum()
            visit = (
                r.groupby(["data_set", "session_date", rate_models.UNIT])
                .ngroup()
                .to_numpy()
            )
            y = np.bincount(visit, count)
            m = np.bincount(visit, mu)
            variance = np.log1p(max(np.sum((y - m) ** 2 - y) / np.sum(m**2), 0.0))
            assert check(np.sqrt(variance)), (kind, planted_sd, np.sqrt(variance))


def test_an_event_that_starts_on_its_piece_end_is_not_kept(monkeypatch):
    """At epoch-second times, visits whose final poke-out (and stop end) is
    on the 2 ms grid of their first poke-in, and high rates, so that some
    drawn events start on the last sample of a piece, its end. A piece holds
    starts in [start, end), as the design does: with the event rule off such
    an event is counted (``starts_on_piece_end``) and not kept, and the
    cohort step runs; with the rule on it is dropped as before (it crosses
    the end)."""
    monkeypatch.setitem(sr.BASE_LOG_RATE, "SWR", float(np.log(30.0)))
    monkeypatch.setitem(sr.BASE_LOG_RATE, "No SWR", float(np.log(30.0)))
    s = simulate_session(KEYS[0], n_visits=40, seed=0)
    shift = 1604360000.0
    ports = s.port_experiences.copy()
    length = ports["departure_time"] - ports["arrival_time"]
    ports["departure_time"] = (
        ports["arrival_time"] + np.round(length / DECODE_SAMPLE_S) * DECODE_SAMPLE_S
    )
    for column in (
        "arrival_time",
        "departure_time",
        "reward_on_time",
        "outcome_known_time",
    ):
        ports[column] += shift
    stops = s.stop_table.copy()
    stops["visit_first_poke_in_s"] = ports["arrival_time"].to_numpy()[
        stops["overlapping_visit_id"]
    ]
    stops["visit_last_poke_out_s"] = ports["departure_time"].to_numpy()[
        stops["overlapping_visit_id"]
    ]
    stops["stop_start"] = stops["visit_first_poke_in_s"]
    stops["stop_end"] = stops["visit_last_poke_out_s"]
    free = vc.cohort_rows(
        stops,
        s.events.iloc[:0],
        ports,
        kind="SWR",
        excluded_intervals=s.excluded_intervals,
    ).rows
    free = with_visit_covariates(free, 50)
    scales = sr.scales_of({KEYS[0]: free})
    n_on_end = []
    for name in ("nothing_planted", "nothing_planted_no_event_rule"):
        events = sr.draw_session(
            free,
            stops,
            ports,
            s.excluded_intervals,
            animal="j16",
            scenario=sr.SCENARIOS[name],
            scales=scales,
            seed=1,
            key=KEYS[0],
        )
        on_end = events["starts_on_piece_end"].to_numpy()
        n_on_end.append(int(on_end.sum()))
        assert not events.loc[on_end, "in_tables"].any()
        assert (events.loc[on_end, "crosses_piece_end"]).all()
        if name == "nothing_planted_no_event_rule":
            assert events.loc[~on_end, "in_tables"].all()
        for kind in KINDS:
            vc.cohort_rows(
                stops,
                sr.table_events(events),
                ports,
                kind=kind,
                excluded_intervals=s.excluded_intervals,
            )
    assert n_on_end[0] == n_on_end[1] > 0


def test_the_two_counts_of_events_not_kept_have_true_names():
    """``n_dropped_by_event_rule`` counts the events the rule drops (none
    with the rule off); ``n_starts_on_piece_end_not_kept`` counts the starts
    on a piece's end that the rule did not drop (none with the rule on,
    where such an event crosses the end)."""
    for name in ("nothing_planted", "nothing_planted_no_event_rule"):
        drawn, _ = _drawn(sr.SCENARIOS[name], seed=6, stop_at_poke_out=True)
        rule = sr.SCENARIOS[name].event_rule
        for _, events, _ in drawn.values():
            crosses = events["crosses_piece_end"].to_numpy()
            on_end = events["starts_on_piece_end"].to_numpy()
            dropped = events.attrs["n_dropped_by_event_rule"]
            assert dropped == (int(crosses.sum()) if rule else 0)
            assert events.attrs["n_starts_on_piece_end_not_kept"] == (
                0 if rule else int(on_end.sum())
            )
            assert dropped + events.attrs["n_starts_on_piece_end_not_kept"] == int(
                (~events["in_tables"]).sum()
            )


def _split_session(key, n_visits=80, seed=0):
    """A simulated session whose visits of more than 1 s have two stops, the
    first ending half way through the visit and the second starting 0.3 s
    later and ending at the final poke-out: an event that runs past the
    first stop's end is dropped by the event rule, and the second stop's
    bins are within 5 s of it."""
    s = simulate_session(key, n_visits=n_visits, seed=seed)
    rows = []
    for stop in s.stop_table.itertuples(index=False):
        first, last = stop.visit_first_poke_in_s, stop.visit_last_poke_out_s
        if last - first > 1.0:
            mid = first + (last - first) / 2
            rows += [
                (stop, first, mid, "in_visit", 0),
                (stop, mid + 0.3, last, "spans_visit_end", 1),
            ]
        else:
            rows.append((stop, first, last, "spans_visit_end", 0))
    stops = pd.DataFrame(
        [
            {
                **stop._asdict(),
                "stop_start": a,
                "stop_end": b,
                "visit_context": label,
                "visit_stretch_index": index,
            }
            for stop, a, b, label, index in rows
        ]
    )
    stops["stop_id"] = np.arange(len(stops))
    for column in ("overlapping_visit_id", "visit_stretch_index"):
        stops[column] = pd.array(stops[column], dtype="Int64")
    s = type(s)(s.key, stops, s.events, s.port_experiences, s.excluded_intervals)
    free = vc.cohort_rows(
        stops,
        s.events.iloc[:0],
        s.port_experiences,
        kind="SWR",
        excluded_intervals=s.excluded_intervals,
    ).rows
    return s, with_visit_covariates(free, 50)


def _lags_from(rows, events, kind):
    """Each bin's lags, rebuilt by hand: the events of its visit of the kind
    that ended at or before the bin's first at-risk instant, within 5 s."""
    out = []
    flag = kind == "SWR"
    mine = events[events["is_swr"] == flag]
    for row in rows.itertuples(index=False):
        same = mine[mine["well_visit_id"] == row.well_visit_id]
        lag = row.risk_start_s - same["event_end_s"].to_numpy()
        out.append(np.sort(lag[(lag >= -1e-5) & (lag <= 5.0 + 1e-5)]))
    return out


def test_dropped_events_act_in_the_draw_but_not_in_the_designs_history():
    """Exact: with the event rule on, every bin's same-kind and other-kind
    lags (the design's history columns) are those rebuilt from the events
    in the tables only, and differ from those rebuilt from every drawn event
    in some bins after a dropped event; with the rule off they are those of
    every kept event."""
    s, free = _split_session(KEYS[0])
    scales = sr.scales_of({KEYS[0]: free})
    for name in ("nothing_planted", "nothing_planted_no_event_rule"):
        events = sr.draw_session(
            free,
            s.stop_table,
            s.port_experiences,
            s.excluded_intervals,
            animal="j16",
            scenario=sr.SCENARIOS[name],
            scales=scales,
            seed=3,
            key=KEYS[0],
        )
        kept = sr.table_events(events)
        if name == "nothing_planted":
            assert (events["crosses_piece_end"] & ~events["in_tables"]).sum() > 0
        differs = 0
        for kind in KINDS:
            rows = vc.cohort_rows(
                s.stop_table,
                kept,
                s.port_experiences,
                kind=kind,
                excluded_intervals=s.excluded_intervals,
            ).rows
            other = "No SWR" if kind == "SWR" else "SWR"
            for column, of in ((SAME_KIND_LAGS, kind), (OTHER_KIND_LAGS, other)):
                design = [np.sort(np.asarray(v, dtype=float)) for v in rows[column]]
                from_kept = _lags_from(rows, kept, of)
                for a, b in zip(design, from_kept, strict=True):
                    np.testing.assert_allclose(a, b, atol=1e-5)
                from_all = _lags_from(rows, events, of)
                differs += sum(
                    len(a) != len(b) for a, b in zip(design, from_all, strict=True)
                )
        if name == "nothing_planted":
            assert differs > 0
        else:
            assert differs == 0


def test_the_well_readings_have_a_truth_of_zero():
    """No scenario plants a well effect: each well's level and the SD of the
    levels have the truth 0 in every unit and kind, the kind model's
    included, so that the measures count how often a level looks real with
    nothing planted. The SD's noise floor has the row 0 too (not a planted
    effect: every reading needs a truth row)."""
    from continuum_swr_replay.analysis.replay_models.rate import (
        summaries as vst,
    )
    from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

    truth, _, _ = _truth("all_planted")
    names = [*vst.WELL_LEVEL_ESTIMANDS.values(), vst.WELL_SD, vst.WELL_SD_NOISE_FLOOR]
    rows = truth[(truth["reading"] == "values") & truth["name"].isin(names)]
    units = truth[[*SESSION_COLUMNS, "fit_by"]].drop_duplicates()
    kinds = (*KINDS, KIND_GIVEN_AN_EVENT)
    assert len(rows) == len(units) * len(kinds) * len(names)
    assert (rows["truth"] == 0.0).all() and rows["point"].isna().all()
