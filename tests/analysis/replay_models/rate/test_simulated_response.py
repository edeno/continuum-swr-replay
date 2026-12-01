"""The simulated response of the rate series: events drawn forward on visits,
the rows rebuilt from them by the cohort step, and the planted truth.

The visits are simulated sessions (``tests/support``) with synthetic visit
covariates; every fitted number is a simulation number."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models.rate import simulated_response as sr
from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr
from continuum_swr_replay.analysis.replay_models.rate.event_history import (
    SAME_KIND_LAGS,
)
from continuum_swr_replay.analysis.replay_models.rate.visit_covariates import VALUE
from continuum_swr_replay.analysis.replay_models.rate.visit_rate_statistics import (
    unit_estimands,
)
from continuum_swr_replay.intervals import intersect
from continuum_swr_replay.parameters import (
    DECODE_SAMPLE_S,
    NON_LOCAL_DEAD_TIME_S,
    NON_LOCAL_MIN_GAP_S,
)
from tests.support._event_history_simulation import simulate_session
from tests.support._visit_rate_cohorts import with_visit_covariates

KEYS = [("j16", f"2021070{d}", "02_r1") for d in (1, 2)]


def _session(key, i, n_visits):
    """A simulated session with no event: its tables, and its in-visit bins
    with synthetic covariates (the same per visit whatever the events)."""
    s = simulate_session(key, n_visits=n_visits, seed=i)
    no_events = s.events.iloc[:0]
    free = vr.cohort_rows(
        s.stop_table,
        no_events,
        s.port_experiences,
        kind="SWR",
        excluded_intervals=s.excluded_intervals,
    ).rows
    return s, with_visit_covariates(free, 50 + i)


def _drawn(scenario, seed, n_visits=60, keys=KEYS):
    """Each session's drawn events and its cohort rows of both kinds rebuilt
    from them (with the same covariates)."""
    sessions = {k: _session(k, i, n_visits) for i, k in enumerate(keys)}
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
            rng=sr.session_rng(seed, "test", key),
        )
        rows = {}
        for kind in ("SWR", "No SWR"):
            cohort = vr.cohort_rows(
                s.stop_table,
                events,
                s.port_experiences,
                kind=kind,
                excluded_intervals=s.excluded_intervals,
            )
            covariates = with_visit_covariates(cohort.rows, 50 + i)
            rows[kind] = type(cohort)(kind, covariates, cohort.counts)
        out[key] = (free, events, rows)
    return out, scales


def test_same_seed_same_data_set_bit_for_bit():
    first, _ = _drawn(sr.SCENARIOS["all_planted"], seed=3)
    again, _ = _drawn(sr.SCENARIOS["all_planted"], seed=3)
    other, _ = _drawn(sr.SCENARIOS["all_planted"], seed=4)
    for key in KEYS:
        pd.testing.assert_frame_equal(first[key][1], again[key][1])
        for kind in ("SWR", "No SWR"):
            pd.testing.assert_frame_equal(
                first[key][2][kind].rows, again[key][2][kind].rows
            )
    assert not first[KEYS[0]][1].equals(other[KEYS[0]][1])


def test_the_at_risk_rows_are_rebuilt_from_the_drawn_events():
    drawn, _ = _drawn(sr.SCENARIOS["nothing_planted"], seed=1)
    for free, events, rows in drawn.values():
        assert len(events) > 50
        swr, no_swr = rows["SWR"].rows, rows["No SWR"].rows
        # one risk set: the same bins and exposure for both kinds
        np.testing.assert_array_equal(swr["exposure"], no_swr["exposure"])
        # events and their durations are on the 2 ms decode grid
        span = (events["event_end_s"] - events["event_start_s"]) / DECODE_SAMPLE_S
        np.testing.assert_allclose(span, np.round(span), atol=1e-6)
        # the time an event of either kind covers, and its dead time, is not
        # at risk: the free bins' seconds less those seconds inside them
        bins = free[["bin_start_s", "bin_end_s"]].to_numpy()
        spans = events[["event_start_s", "event_end_s"]].to_numpy()
        spans[:, 1] += NON_LOCAL_DEAD_TIME_S
        inside = np.diff(intersect(bins, spans), axis=1).sum()
        assert swr["exposure"].sum() == pytest.approx(
            np.diff(bins, axis=1).sum() - inside, abs=1e-6
        )
        # every drawn start is counted once, in its kind's rows
        for kind, flag in (("SWR", True), ("No SWR", False)):
            n_kind = int((events["is_swr"] == flag).sum())
            counts = rows[kind].counts
            assert counts["events_selected"] + counts["starts_not_at_risk"] == n_kind
        # no start lies within the minimum gap after an end
        ordered = events.sort_values("event_start_s")
        gap = (
            ordered["event_start_s"].to_numpy()[1:]
            - ordered["event_end_s"].to_numpy()[:-1]
        )
        assert gap.min() >= NON_LOCAL_MIN_GAP_S - 1e-9
        # the past events' lags come from the drawn events: a bin after a
        # drawn event of its visit has that event in its history
        assert swr[SAME_KIND_LAGS].map(len).sum() > 0


def test_a_large_draw_recovers_the_stored_truth_of_a_slope():
    scenario = sr.Scenario((vr.VALUE_KEY,), "independent")
    keys = [("j16", f"2021070{d}", "02_r1") for d in range(1, 5)]
    drawn, scales = _drawn(scenario, seed=7, n_visits=200, keys=keys)
    cohort = {key: rows["SWR"] for key, (_, _, rows) in drawn.items()}
    settings = vr.VisitRateSettings(fit_by="animal")
    truth = sr.truth_table(
        {key: c.rows for key, c in cohort.items()},
        scenario,
        scales,
        animal="j16",
        fit_bys=["animal"],
        settings=settings,
    )
    planted = truth.query("kind == 'SWR' and reading == 'values' and name == @VALUE")
    assert planted["truth"].item() == pytest.approx(
        sr.MODERATE_LOG_RATIO / scales.sd[VALUE]
    )
    fit = vr.fit_visit_rate(cohort, model="Q-value", kind="SWR", settings=settings)
    (estimate,) = unit_estimands(fit, VALUE, scale="per_raw_unit").itertuples()
    assert abs(estimate.estimate - planted["truth"].item()) < 3 * estimate.se
    # nothing else planted: the other slopes' truths are zero
    others = truth.query("reading == 'values' and name not in [@VALUE, 'rew']")
    assert (others["truth"].fillna(0.0) == 0).all()


def test_the_truth_of_each_curve_is_the_curve_the_draw_used():
    drawn, scales = _drawn(sr.SCENARIOS["all_planted"], seed=2)
    rows = {key: r["SWR"].rows for key, (_, _, r) in drawn.items()}
    settings = vr.VisitRateSettings()
    truth = sr.truth_table(
        rows,
        sr.SCENARIOS["all_planted"],
        scales,
        animal="j16",
        fit_bys=["animal", "day"],
        settings=settings,
    )
    animal = truth[(truth["fit_by"] == "animal") & (truth["kind"] == "SWR")]

    def curve(reading, past_kind=""):
        part = animal[
            (animal["reading"] == reading) & (animal["past_kind"] == past_kind)
        ]
        return part["point"].to_numpy(), part["truth"].to_numpy()

    lag, value = curve("lag_curves")
    np.testing.assert_allclose(value, sr.EFFECTS[vr.REWARD_HISTORY_KEY](lag))
    n, value = curve("count_effect_curves_trials_since_block_change")
    np.testing.assert_allclose(value, sr.EFFECTS[vr.RULE_CHANGE_KEY](n))
    lag_s, value = curve("history_curves", "same")
    np.testing.assert_allclose(value, sr.history_kernel("j16", "SWR", "self")(lag_s))
    # the drift sums to zero over the unit's bins, as the fitted curve does
    pooled = pd.concat(rows.values())
    trial, value = curve("drift_curves")
    drift = sr.EFFECTS[vr.DRIFT_KEY]
    shift = value - drift(trial)
    np.testing.assert_allclose(shift, -drift(pooled[vr.TRIAL]).mean())
    # the planted log ratio of a bin is the sum of the truths of its terms
    bins = pooled.iloc[[10, 500, 900]]
    expected = (
        bins[list(vr.PAST_OUTCOME_COLUMNS)].to_numpy()
        @ sr.EFFECTS[vr.REWARD_HISTORY_KEY](np.arange(1.0, 11.0))
        + drift(bins[vr.TRIAL])
        + sr.MODERATE_LOG_RATIO
        / scales.sd[VALUE]
        * (bins[VALUE] - scales.center[VALUE])
        * (1 + bins[vr.REWARD])
    )
    for key in (vr.UNCERTAINTY_KEY, vr.RULE_CHANGE_KEY, vr.PATCH_SWITCH_KEY):
        expected = expected + sr.planted_log_ratio(bins, sr.Scenario((key,)), scales)
    np.testing.assert_allclose(
        sr.planted_log_ratio(bins, sr.SCENARIOS["all_planted"], scales), expected
    )


def test_an_unknown_animal_or_scenario_is_refused():
    with pytest.raises(ValueError, match="no planted effect"):
        sr.Scenario(("not a term",))
    with pytest.raises(ValueError, match="noise"):
        sr.Scenario((), "loud")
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
            rng=np.random.default_rng(0),
        )
