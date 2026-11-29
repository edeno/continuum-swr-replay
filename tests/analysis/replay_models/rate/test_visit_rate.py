"""The visit rate series (``replay_models/rate/visit_rate.py``): the table of
models, the design builder, the outcome, the cohort step and the fit.

The fits run on synthetic in-visit bins
(``visit_rate_simulation.synthetic_visit_rows``) whose counts are drawn from a
planted rate (``visit_rate_scenarios``); the cohort step runs on the
hand-built session of ``test_visit_design``. One test reads one real session
(``real_data``). Every fitted number here is a simulation number.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.behavior.covariates.history import (
    lagged_trial_rewards,
)
from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    excluded_intervals_by_session,
    read_swr_table,
)
from continuum_swr_replay.analysis.regression.newton import CONVERGED
from continuum_swr_replay.analysis.regression.terms import (
    build_design,
    log_penalty_from_prior_sd,
)
from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr
from continuum_swr_replay.analysis.replay_models.rate import (
    visit_rate_scenarios as scenarios,
)
from continuum_swr_replay.analysis.replay_models.rate import (
    visit_rate_simulation as vs,
)
from continuum_swr_replay.analysis.replay_models.rate.visit_rate_statistics import (
    clock_curves,
    reward_effect_curves,
    unit_estimands,
)
from continuum_swr_replay.data_loaders.constants import WELL_PATCH_MAPPING
from continuum_swr_replay.paths import table_path
from scripts.replay_models.rate.describe_visit_clocks import session_port_experiences
from tests.analysis.replay_models.test_visit_design import (
    BIN_S,
    EXCLUDED,
    _events,
    _port_experiences,
    _stop_table,
)

#: Planted clocks: a fast rise after arrival (time constant 0.3 s) and a drop
#: in the last half second before leaving.
CLOCKS = scenarios.PlantedClocks(
    arrival=lambda s: -1.0 * np.exp(-np.asarray(s) / 0.3),
    leaving=lambda u: -0.5 * np.exp(-((np.asarray(u) / 0.2) ** 2)),
)
LOG_RATIO = float(np.log(1.5))
SESSION_FIT = vr.VisitRateSettings(fit_by="session")
BUILT = ("B0", "B1", "B2", "B3", "B4")


def _planted_cohort(
    keys,
    *,
    n_visits: int,
    total: float,
    seed: int,
    scenario=None,
    kind: str = "SWR",
    **rows_kwargs,
) -> dict:
    """Sessions whose counts are drawn from ``scenario(rows, total=...)`` (a
    constant ratio of 1.5 on :data:`CLOCKS` by default)."""
    if scenario is None:

        def scenario(rows, total):
            return scenarios.constant_ratio(
                rows, CLOCKS, log_ratio=LOG_RATIO, total=total
            )

    rng = np.random.default_rng(seed)
    cohort = {}
    for i, key in enumerate(keys):
        rows = vs.synthetic_visit_rows(
            key, n_visits=n_visits, seed=seed + i, **rows_kwargs
        )
        rows["count"] = rng.poisson(scenario(rows, total=total).expected).astype(float)
        cohort[key] = vs.synthetic_cohort_rows(rows, kind)
    return cohort


def _rows_of(model: str, n_visits: int = 30, seed: int = 1) -> pd.DataFrame:
    """One synthetic session's model rows."""
    rows = vs.synthetic_visit_rows(
        ("rat", "20200101", "02_r1"), n_visits=n_visits, seed=seed, bin_s=0.1
    )
    return vr.model_rows(rows, model, SESSION_FIT)[0]


# --- The table of models ---------------------------------------------------------


def test_the_table_has_the_three_layers() -> None:
    """The base is a chain B0 to B6, each step its parent's terms and one
    more; each question's model is the base and its terms; the joint model is
    the base and every question's term, once each."""
    base = [f"B{k}" for k in range(7)]
    assert list(vr.MODELS)[:7] == base and vr.BASE == "B6"
    assert vr.MODELS["B0"].terms == ("session",) and vr.MODELS["B0"].parent is None
    for before, name in zip(base, base[1:], strict=False):
        spec = vr.MODELS[name]
        assert spec.layer == "base" and spec.parent == before
        assert spec.terms[:-1] == vr.MODELS[before].terms
        assert spec.added == spec.terms[-1:]
    assert vr.MODELS["B3"].terms == ("session", "s(t_arr)", "rew", "s(t_arr, by = rew)")
    base_terms = vr.MODELS[vr.BASE].terms
    questions = {
        "Q-history": ("s(log(lag), by = R_past)",),
        "Q-value": ("value",),
        "Q-surprise": ("value", "rew:value"),
        "Q-drift": ("s(trial)",),
        "Q-uncertainty": ("uncert",),
        "Q-uncertainty-drift": ("s(trial)", "uncert"),
        "Q-rule-change": ("s(since_rule_change)",),
        "Q-patch-switch": ("s(since_patch_switch)",),
    }
    for name, added in questions.items():
        spec = vr.MODELS[name]
        assert spec.layer == "question" and spec.question
        assert spec.terms == (*base_terms, *added)
    assert vr.MODELS["Q-uncertainty-drift"].parent == "Q-drift"
    assert vr.MODELS["Q-uncertainty-drift"].added == ("uncert",)
    assert all(
        vr.MODELS[n].parent == vr.BASE for n in questions if n != "Q-uncertainty-drift"
    )
    joint = vr.MODELS["joint"]
    every = list(dict.fromkeys(t for added in questions.values() for t in added))
    assert joint.layer == "joint" and joint.parent == vr.BASE
    assert joint.terms == (*base_terms, *every)
    assert set(vr.MODELS) == {*base, *questions, "joint"}
    assert {t for m in vr.MODELS.values() for t in m.terms} == set(vr.TERMS)


def test_a_model_with_a_term_not_built_is_refused() -> None:
    """Only B0 to B4 build; every other model names each term it lacks and
    what that term needs, and the fit refuses it before reading a row."""
    built = [m for m in vr.MODELS if _builds(m)]
    assert built == list(BUILT)
    for name, spec in vr.MODELS.items():
        if name in BUILT:
            continue
        lacking = [t for t in spec.terms if vr.TERMS[t].build is None]
        with pytest.raises(vr.NotBuiltError) as raised:
            vr.model_terms(name, SESSION_FIT)
        for term in lacking:
            assert f"{term}: not built yet" in str(raised.value)
        with pytest.raises(vr.NotBuiltError):
            vr.fit_visit_rate({}, model=name, kind="SWR", settings=SESSION_FIT)


def _builds(model: str) -> bool:
    try:
        vr.model_terms(model, SESSION_FIT)
    except vr.NotBuiltError:
        return False
    return True


def _design(keys, rows) -> list[str]:
    return list(
        build_design(
            vr.terms_of(keys, SESSION_FIT), rows, intercept=True, baseline=vr.BASELINE
        ).coef_names
    )


def test_each_step_adds_exactly_its_term() -> None:
    """Each built step's design has exactly its parent's columns and then its
    own term's; the reward-history and drift terms, the built terms of the
    question models, add exactly their columns to B4's design."""
    rows = _rows_of("B4")
    names = {
        "s(t_arr)": vr.ARRIVAL_TERM,
        "rew": vr.REWARD,
        "s(t_arr, by = rew)": vr.REWARD_EFFECT_TERM,
        "s(t_leave)": vr.LEAVING_TERM,
        "s(log(lag), by = R_past)": vr.LAG_TERM,
        "s(trial)": vr.DRIFT_TERM,
    }
    assert _design(vr.MODELS["B0"].terms, rows) == ["(Intercept)"]
    for name in BUILT[1:]:
        spec = vr.MODELS[name]
        parent = _design(vr.MODELS[spec.parent].terms, rows)
        child = _design(spec.terms, rows)
        (term,) = spec.added
        assert child[: len(parent)] == parent
        added = child[len(parent) :]
        assert added and all(
            n == names[term] or n.startswith(f"{names[term]}.") for n in added
        )
    lag_rows = vr.model_rows(
        vs.synthetic_visit_rows(("rat", "20200101", "02_r1"), n_visits=30, seed=1),
        "B4",
        SESSION_FIT,
    )[0]
    b4 = _design(vr.MODELS["B4"].terms, lag_rows)
    for term in ("s(log(lag), by = R_past)", "s(trial)"):
        with_term = _design((*vr.MODELS["B4"].terms, term), lag_rows)
        assert with_term[: len(b4)] == b4
        assert all(n.startswith(f"{names[term]}.") for n in with_term[len(b4) :])


# --- The outcome --------------------------------------------------------------


def _cohort(kind: str, stops=None, events=None, port=None) -> vr.CohortRows:
    return vr.cohort_rows(
        _stop_table() if stops is None else stops,
        _events() if events is None else events,
        _port_experiences() if port is None else port,
        kind=kind,
        excluded_intervals=EXCLUDED,
        bin_s=BIN_S,
    )


def test_rew_is_this_visits_outcome_from_the_pump_onset() -> None:
    """The hand-built session (0.1 s bins): visit 0 is an omission, so every
    bin of it has ``rew`` 0; visit 1's pump onset is at 21.05 s, so its bins
    whose left edge is before it (the bin 21.0 - 21.1 holds the onset) have
    0 and those at or after it 1. The outcome of visit 0 is lag 1 of the
    reward history in visit 1, not ``rew``; visit 0 has no earlier visit."""
    rows = _cohort("SWR").rows
    first, second = rows[rows[vr.UNIT] == 0], rows[rows[vr.UNIT] == 1]
    assert (first[vr.REWARD] == 0.0).all()
    start = second["bin_start_s"].to_numpy()
    expected = (start >= 21.05 - 1e-12).astype(float)
    np.testing.assert_array_equal(second[vr.REWARD].to_numpy(), expected)
    assert second.loc[np.isclose(start, 21.0), vr.REWARD].item() == 0.0
    assert second.loc[np.isclose(start, 21.1), vr.REWARD].item() == 1.0
    assert first[vr.PAST_OUTCOME_COLUMNS[0]].isna().all()
    assert (second[vr.PAST_OUTCOME_COLUMNS[0]] == 0.0).all()
    assert second[list(vr.PAST_OUTCOME_COLUMNS[1:])].isna().all().all()
    np.testing.assert_array_equal(rows[vr.TRIAL], rows[vr.UNIT].astype(float))


def _long_port_experiences(n: int, seed: int) -> pd.DataFrame:
    """``n`` visits of 4 s, 6 s apart, at wells 0 to 5 in turn; a rewarded
    visit's pump onset 0.5 s after its first poke-in, an omission known 0.3 s
    after it."""
    rng = np.random.default_rng(seed)
    rewarded = rng.random(n) < 0.6
    arrival = 10.0 + 6.0 * np.arange(n)
    known = arrival + np.where(rewarded, 0.5, 0.3)
    ports = np.arange(n) % 6
    return pd.DataFrame(
        {
            "experience_id": np.arange(n),
            "movement_trial_number": pd.array([pd.NA, *range(1, n)], dtype="Int64"),
            "is_initial_experience": np.arange(n) == 0,
            "is_boundary_derived": False,
            "outcome_observed": True,
            "port": ports,
            "patch": [WELL_PATCH_MAPPING[p] for p in ports],
            "arrival_time": arrival,
            "departure_time": arrival + 4.0,
            "reward_on_time": np.where(rewarded, known, np.nan),
            "outcome_known_time": known,
            "is_reward": rewarded,
        }
    )


def test_the_reward_history_is_the_visits_before() -> None:
    """Lag ``j`` of the reward history is the ``j``-th visit before, in every
    bin of the visit. Before the visit's outcome is known it equals the
    known-outcome lag ``j`` the bins carry (``lagged_trial_rewards``); after,
    the known lags have moved by one (known lag 1 is this visit's outcome)
    and the history has not."""
    port = _long_port_experiences(16, seed=2)
    visit = np.repeat(np.arange(16), 3)
    # Per visit: a bin before its outcome is known, one that starts on it,
    # one after.
    offset = np.tile([0.1, 0.0, 1.0], 16)
    known = port["outcome_known_time"].to_numpy()
    start = np.where(offset == 0.1, port["arrival_time"].to_numpy()[visit] + 0.1, 0.0)
    start = np.where(offset == 0.0, known[visit], start)
    start = np.where(offset == 1.0, known[visit] + 1.0, start)
    bins = pd.DataFrame(
        {"well_visit_id": pd.array(visit, dtype="Int64"), "bin_start_s": start}
    )
    out = vr.outcome_columns(bins, port)
    known_lags = lagged_trial_rewards(start, port, 10)
    past = out[list(vr.PAST_OUTCOME_COLUMNS)].to_numpy()
    before = offset == 0.1
    np.testing.assert_array_equal(past[before], known_lags[before])
    after = ~before
    np.testing.assert_array_equal(past[after][:, :9], known_lags[after][:, 1:])
    rewarded = port["is_reward"].to_numpy()[visit]
    np.testing.assert_array_equal(known_lags[after][:, 0], rewarded[after])
    np.testing.assert_array_equal(out[vr.REWARD], (after & rewarded).astype(float))
    # The bin that starts on the pump onset has rew 1 (the left-edge rule).
    on_onset = (offset == 0.0) & rewarded
    assert (out.loc[on_onset, vr.REWARD] == 1.0).all()


def test_a_rewarded_visit_without_a_pump_onset_is_refused() -> None:
    """Every in-visit bin has an outcome: the port experiences' checks
    refuse a rewarded visit without a pump onset."""
    port = _long_port_experiences(3, seed=0)
    port.loc[port["is_reward"].idxmax(), "is_reward"] = True
    port.loc[port["is_reward"], "reward_on_time"] = np.nan
    bins = pd.DataFrame(
        {"well_visit_id": pd.array([0], dtype="Int64"), "bin_start_s": [10.1]}
    )
    with pytest.raises(ValueError, match="reward_on_time"):
        vr.outcome_columns(bins, port)


# --- The cohort step ----------------------------------------------------------


def test_cohort_counts_on_the_hand_built_session() -> None:
    """The hand-built session of ``test_visit_design`` in 0.1 s bins.

    The two kinds share one risk set: 48 in-visit bins for each. Every bin
    has ``rew`` (an outcome is known as 0 from the first poke-in on), so
    B4's rows are the 48 bins and the SWR kind's 4 starts. No visit has ten
    visits before it: the reward history leaves out every bin. No SWR: 2
    starts.
    """
    swr = _cohort("SWR")
    counts = swr.counts
    assert counts["bins_visit_context"]["in_visit"] == {"n": 48, "kept": True}
    assert counts["bins_visit_context"]["after_visit_at_well"]["kept"] is False
    assert counts["events_visit_context"]["in_visit"]["n"] == 3
    assert counts["events_visit_context"]["spans_visit_end"]["n"] == 1
    assert counts["events_visit_context"]["track_leaf_arm"] == {"n": 1, "kept": False}
    assert (counts["bins_selected"], counts["events_selected"]) == (48, 4)
    assert counts["events_on_stop_first_sample"] == 0
    assert (swr.rows["visit_context"] == "in_visit").all()
    rows, model = vr.model_rows(swr.rows, "B4", SESSION_FIT)
    assert (model["bins_model"], model["events_model"]) == (48, 4)
    assert model["bins_missing_any"] == 0 and len(rows) == 48
    assert set(model["bins_missing"]) == set(vr.model_reads("B4"))
    _, history = vr.model_rows(swr.rows, "Q-history", SESSION_FIT)
    assert (history["bins_model"], history["bins_missing_any"]) == (0, 48)
    assert history["bins_missing"][vr.PAST_OUTCOME_COLUMNS[0]] == 17
    no_swr = _cohort("No SWR").counts
    assert (no_swr["bins_selected"], no_swr["events_selected"]) == (48, 2)


def test_no_bin_is_dropped_for_its_time_since_arrival() -> None:
    """Visit 1 made 8 s longer (its last stop to 31 s, the poke-out at 32 s)
    and an SWR event at 30.5 s: the 10 bins whose time since arrival is 10 s
    or more stay in the model with the event, each with its true time since
    arrival."""
    stops = _stop_table()
    stops.loc[stops["stop_id"] == 104, "stop_end"] = 31.0
    stops.loc[stops["overlapping_visit_id"] == 1, "visit_last_poke_out_s"] = 32.0
    port = _port_experiences()
    port.loc[1, "departure_time"] = 32.0
    events = _events()
    events.loc[events["well_visit_id"] == 1, "time_until_visit_end_s"] += 8.0
    late = events.iloc[[5]].assign(
        event_start_s=30.5,
        event_end_s=30.55,
        time_since_visit_start_s=10.5,
        time_until_visit_end_s=1.5,
    )
    events = pd.concat([events, late], ignore_index=True)
    rows, counts = vr.model_rows(
        _cohort("SWR", stops=stops, events=events, port=port).rows, "B4", SESSION_FIT
    )
    late_rows = rows[rows[vr.ARRIVAL] >= 10.0]
    assert len(late_rows) == 10 and late_rows[vr.RESPONSE].sum() == 1
    center = (late_rows["bin_start_s"] + late_rows["bin_end_s"]) / 2
    np.testing.assert_allclose(late_rows[vr.ARRIVAL], center - 20.0, atol=1e-9)
    assert counts["bins_missing_any"] == 0


def test_a_missing_arrival_time_is_a_missing_covariate() -> None:
    """A bin with no time since arrival is counted as missing and left out of
    a model that reads the clock, not of B0."""
    rows = _cohort("SWR").rows
    rows.loc[rows.index[-1], vr.ARRIVAL] = np.nan
    _, b1 = vr.model_rows(rows, "B1", SESSION_FIT)
    assert b1["bins_missing"][vr.ARRIVAL] == 1 and b1["bins_model"] == 47
    _, b0 = vr.model_rows(rows, "B0", SESSION_FIT)
    assert b0["bins_model"] == 48


# --- The time axis --------------------------------------------------------------


@pytest.mark.parametrize("c", [vr.AXIS_CONSTANT_S, *vr.AXIS_CONSTANT_SENSITIVITY_S])
def test_the_clocks_are_on_the_log_axis(c) -> None:
    """Each clock's curve is on ``log(t + c)``, its knots evenly spaced on
    that axis from ``log(c)`` to ``log(hi + c)``; the rows carry the clock on
    the axis; the grids stay in seconds. Log time is the default, c = 0.1 s."""
    assert vr.VisitRateSettings().axis_constant_s == 0.1
    settings = vr.VisitRateSettings(fit_by="session", axis_constant_s=c)
    rows = vs.synthetic_visit_rows(("rat", "20200101", "02_r1"), n_visits=30, seed=1)
    kept, _ = vr.model_rows(rows, "B4", settings)
    np.testing.assert_allclose(kept[vr.LOG_ARRIVAL], np.log(kept[vr.ARRIVAL] + c))
    np.testing.assert_allclose(kept[vr.LOG_LEAVING], np.log(kept[vr.LEAVING] + c))
    design = vr.build_visit_rate_design("B4", kept, settings)
    basis = design.basis_record()
    for term, clock in ((vr.ARRIVAL_TERM, vr.ARRIVAL), (vr.LEAVING_TERM, vr.LEAVING)):
        lo, hi, n_basis = vr.CLOCK_BASES[clock]
        record = basis[term]
        np.testing.assert_allclose(record["range"], [np.log(lo + c), np.log(hi + c)])
        steps = np.diff(record["knots"])
        np.testing.assert_allclose(steps, steps[0])
        assert len(record["knots"]) == n_basis + 4
    grid = vr.clock_grid(vr.ARRIVAL)
    assert grid[0] == 0.0 and grid[-1] == 20.0
    np.testing.assert_allclose(np.diff(grid), vr.CLOCK_GRID_STEP_S)
    with pytest.raises(ValueError, match="axis_constant_s"):
        vr.VisitRateSettings(axis_constant_s=0.0)


# --- The fit -------------------------------------------------------------------


def test_reml_chooses_every_curve_and_the_weak_penalty_stays() -> None:
    """Each curve's penalty is chosen by REML in the unit's fit and recorded
    with its edf; ``rew`` keeps the weak penalty (prior SD 2); a curve held
    at a value from another fit keeps that value and the others are still
    chosen. The record names the model, its layer, the axis and the rule."""
    cohort = _planted_cohort(
        [("rat", "20200101", "02_r1")], n_visits=40, total=300.0, seed=3, bin_s=0.1
    )
    fit = vr.fit_visit_rate(cohort, model="B4", kind="SWR", settings=SESSION_FIT)
    (record,) = fit.records
    assert record.status == CONVERGED
    curves = (vr.ARRIVAL_TERM, vr.REWARD_EFFECT_TERM, vr.LEAVING_TERM)
    for term in curves:
        assert record.log_penalty[term]["set"] == "reml"
        assert np.isfinite(record.log_penalty[term]["log_penalty"])
        assert record.edf[term] > 0.0
    assert record.log_penalty[vr.REWARD] == {
        "set": "fixed",
        "log_penalty": log_penalty_from_prior_sd(vr.WEAK_PRIOR_SD),
    }
    settings = record.model_settings
    assert settings["model"] == "B4" and settings["layer"] == "base"
    assert settings["parent"] == "B3" and settings["axis"] == "log(t + c)"
    assert settings["axis_constant_s"] == 0.1 and settings["penalty_rule"] == "reml"
    assert settings["weak_prior_sd"] == 2.0 and settings["centered_on"] == "unit"
    assert record.model == "B4"
    held = dataclasses.replace(SESSION_FIT, held_log_penalties={vr.ARRIVAL_TERM: 3.0})
    (with_held,) = vr.fit_visit_rate(
        cohort, model="B4", kind="SWR", settings=held
    ).records
    assert with_held.log_penalty[vr.ARRIVAL_TERM] == {
        "set": "fixed",
        "log_penalty": 3.0,
    }
    assert with_held.log_penalty[vr.LEAVING_TERM]["set"] == "reml"
    assert with_held.model_settings["held_log_penalties"] == {vr.ARRIVAL_TERM: 3.0}
    with pytest.raises(ValueError, match="not in the model"):
        vr.model_terms(
            "B1",
            dataclasses.replace(SESSION_FIT, held_log_penalties={vr.LEAVING_TERM: 1.0}),
        )


def _units_cohort() -> dict:
    """Two animals, each two days of two sessions."""
    keys = [
        (f"rat{a}", f"2020010{d}", epoch)
        for a in range(2)
        for d in range(2)
        for epoch in ("02_r1", "04_r2")
    ]
    return _planted_cohort(keys, n_visits=25, total=150.0, seed=40, bin_s=0.1)


@pytest.mark.parametrize("fit_by", ["session", "day", "animal"])
def test_a_units_curves_do_not_depend_on_the_other_units(fit_by) -> None:
    """With the weak penalty on, the first unit's fit (its coefficients, its
    covariance, its chosen penalties and its reward effect) is the same
    fitted alone and beside the other units: its design is built on its own
    rows."""
    cohort = _units_cohort()
    settings = vr.VisitRateSettings(fit_by=fit_by)
    every = vr.fit_visit_rate(cohort, model="B3", kind="SWR", settings=settings)
    first = every.records[0].unit_key
    own = {k: v for k, v in cohort.items() if k[: len(first)] == first}
    assert len(own) < len(cohort)
    alone = vr.fit_visit_rate(own, model="B3", kind="SWR", settings=settings)
    a, b = alone.records[0], every.records[0]
    assert a.unit_key == b.unit_key and a.status == b.status == CONVERGED
    np.testing.assert_allclose(a.coef, b.coef, rtol=0, atol=1e-10)
    np.testing.assert_allclose(a.vcov, b.vcov, rtol=0, atol=1e-10)
    assert a.log_penalty == b.log_penalty
    curve_a = reward_effect_curves(alone, seed=0)
    curve_b = reward_effect_curves(every, seed=0)
    curve_b = curve_b[curve_b["animal"] == first[0]].iloc[: len(curve_a)]
    np.testing.assert_allclose(
        curve_a["estimate"], curve_b["estimate"], rtol=0, atol=1e-10
    )


def test_a_unit_without_a_rewarded_row_is_centered_on_the_run() -> None:
    """A session with no reward cannot center the reward-effect curve: its
    design is built on the run's rows (recorded), its curve and ``rew`` are
    inactive, and the other session is centered on its own rows."""
    keys = [("rat0", "20200101", "02_r1"), ("rat1", "20200101", "02_r1")]
    cohort = _planted_cohort(keys, n_visits=30, total=200.0, seed=7, bin_s=0.1)
    rows = cohort[keys[0]].rows.assign(**{vr.REWARD: 0.0})
    cohort[keys[0]] = vs.synthetic_cohort_rows(rows, "SWR")
    fit = vr.fit_visit_rate(cohort, model="B3", kind="SWR", settings=SESSION_FIT)
    without, with_reward = fit.records
    assert without.model_settings["centered_on"] == "run"
    assert with_reward.model_settings["centered_on"] == "unit"
    assert vr.REWARD in without.left_out
    assert without.status == CONVERGED


@pytest.mark.slow
def test_the_planted_curves_are_recovered() -> None:
    """B4 on one animal of three sessions of 120 visits (0.05 s bins) and
    about 3000 expected events each: a fast rise after arrival (time constant
    0.3 s), a drop before leaving and a constant reward ratio of 1.5. The
    reward coefficient is within three standard errors of the planted log
    ratio; each centered clock curve lies inside its simultaneous band where
    the data are (0.05 to 10 s since arrival; 0.05 to 3 s before leaving),
    to a tolerance of 0.05; the reward effect is flat within its band."""
    keys = [("rat", "20200101", e) for e in ("02_r1", "04_r2", "06_r3")]
    cohort = _planted_cohort(
        keys, n_visits=120, total=3000.0, seed=11, length_s=(1.5, 12.0)
    )
    settings = vr.VisitRateSettings(fit_by="animal")
    fit = vr.fit_visit_rate(cohort, model="B4", kind="SWR", settings=settings)
    (record,) = fit.records
    assert record.status == CONVERGED
    value = unit_estimands(fit).iloc[0]
    assert abs(value["estimate"] - LOG_RATIO) < 3 * value["se"]
    curves = clock_curves(fit, seed=0)
    for clock, planted, lo, hi in (
        (vr.ARRIVAL, CLOCKS.arrival, 0.05, 10.0),
        (vr.LEAVING, CLOCKS.leaving, 0.05, 3.0),
    ):
        curve = curves[curves["axis"] == clock]
        x = curve["point"].to_numpy()
        where = (x >= lo) & (x <= hi)
        truth = planted(x)
        est = curve["estimate"].to_numpy()
        # Only the curve's shape has a meaning: its level is the centering's.
        truth = truth + np.mean((est - truth)[where])
        inside = (curve["low"].to_numpy() - 0.05 <= truth) & (
            truth <= curve["high"].to_numpy() + 0.05
        )
        assert inside[where].all(), clock
    effect = reward_effect_curves(fit, seed=0)
    x = effect["time_since_arrival_s"].to_numpy()
    where = (x >= 0.5) & (x <= 10.0)
    assert (effect["low"].to_numpy()[where] <= LOG_RATIO).all()
    assert (effect["high"].to_numpy()[where] >= LOG_RATIO).all()


@pytest.mark.slow
def test_a_later_start_of_the_reward_effect_shows_in_its_curve() -> None:
    """With the reward effect starting late (log ratio 0.7 times ``1 -
    exp(-(t / 1.5)^2)``, so near 0 in the first half second), the fitted
    reward effect is lower at 0.5 s than at 5 s, and the planted effect lies
    inside its band there."""
    log_ratio = 0.7

    def later(s):
        return log_ratio * (1.0 - np.exp(-((np.asarray(s) / 1.5) ** 2)))

    def scenario(rows, total):
        return scenarios._from_curves(rows, CLOCKS, later, total=total)

    keys = [("rat", "20200101", e) for e in ("02_r1", "04_r2", "06_r3")]
    cohort = _planted_cohort(
        keys,
        n_visits=120,
        total=3000.0,
        seed=12,
        scenario=scenario,
        length_s=(1.5, 12.0),
    )
    fit = vr.fit_visit_rate(
        cohort, model="B4", kind="SWR", settings=vr.VisitRateSettings(fit_by="animal")
    )
    effect = reward_effect_curves(fit, seed=0).set_index("time_since_arrival_s")
    assert effect.loc[0.5, "estimate"] < effect.loc[5.0, "estimate"]
    for t in (0.5, 5.0):
        assert effect.loc[t, "low"] <= later(t) <= effect.loc[t, "high"]


def test_the_cohort_counts_join_each_record() -> None:
    """Each unit's record holds its sessions' cohort counts summed, the
    model's counts and the counts along each axis."""
    keys = [("rat", "20200101", "02_r1"), ("rat", "20200101", "04_r2")]
    cohort = _planted_cohort(keys, n_visits=20, total=100.0, seed=5, bin_s=0.1)
    fit = vr.fit_visit_rate(
        cohort, model="B2", kind="SWR", settings=vr.VisitRateSettings(fit_by="day")
    )
    (record,) = fit.records
    total = sum(len(c.rows) for c in cohort.values())
    assert record.cohort_counts["bins_selected"] == total
    assert record.cohort_counts["bins_model"] == total == record.n_rows
    assert set(record.cohort_counts[vr.AXIS_COUNTS]) == {vr.ARRIVAL}
    assert fit.design_of(record) is fit.designs[("rat", "20200101")]


def test_the_lag_curve_needs_outcomes_that_vary() -> None:
    """The reward-history term on B4 (the term of Q-history): a unit whose
    past outcomes are all the same cannot identify its curve; the check says
    so, and outcomes that vary pass."""
    rows = _rows_of("B4", n_visits=30)
    assert vr._lag_curve_identified([rows.dropna(subset=list(vr.PAST_OUTCOME_COLUMNS))])
    same = rows.assign(**dict.fromkeys(vr.PAST_OUTCOME_COLUMNS, 1.0))
    assert not vr._lag_curve_identified([same])


def test_no_old_name_remains() -> None:
    """The forms before the series and their fixed declared penalties are
    gone (models A and D, the by-outcome form, the calibration), and so are
    the window names of the thirty-first round."""
    from continuum_swr_replay.analysis.regression import simulation, terms
    from continuum_swr_replay.analysis.replay_models import declared_tests
    from continuum_swr_replay.analysis.replay_models.rate import (
        visit_rate_statistics,
    )

    removed = {
        vr: (
            "MODEL_NAMES",
            "REWARD_FORMS",
            "CLOCK_LOG_PENALTIES",
            "CLOCK_LOG_PENALTIES_ARE_PROVISIONAL",
            "CLOCK_PENALTY_SETTINGS",
            "PROVISIONAL_USES",
            "CalibratedPenalty",
            "calibrate_log_penalty",
            "declared_contrasts",
            "SECONDARY_ESTIMAND",
            "require_declared_penalized",
            "tested_terms",
            "OMITTED_ARRIVAL_TERM",
            "REWARDED_ARRIVAL_TERM",
            "ARRIVAL_BY_OUTCOME",
            "difference_curve_rows",
            "model_d_rows",
            "lag_curve_counts",
            "fit_visit_rate_session",
            "RATE_ESTIMANDS",
            "WINDOW_TESTS",
            "ARRIVAL_CENTER_S",
            "TIME_RANGE_CAPS_S",
            "window_support",
        ),
        vs: (
            "CLOCK_TARGETS",
            "CALIBRATION_SEED",
            "calibrate_clocks",
            "estimand_support",
        ),
        scenarios: (
            "later_onset_after_omission",
            "drop_before_leaving",
            "drop_before_small_movements",
            "LEAVING_CELL_S",
            "STRETCH_COLUMN",
            "WINDOWS",
        ),
        visit_rate_statistics: (
            "difference_curves",
            "difference_curve_band",
            "_passes",
        ),
        declared_tests: ("OutcomeWindowContrast", "Q2_WINDOW_S", "ONSET_WINDOW_S"),
    }
    for module, names in removed.items():
        for name in names:
            assert not hasattr(module, name), f"{module.__name__}.{name}"
    fields = {f.name for f in dataclasses.fields(vs.Config)}
    assert not fields & {"reward_form", "calibrate", "calibration_path"}
    fields = {f.name for f in dataclasses.fields(vr.VisitRateSettings)}
    assert not fields & {"clock_penalty", "reward_form", "calibrated_penalties"}
    assert (
        "projection_by_outcome" not in scenarios.poisson_projection.__code__.co_varnames
    )
    assert "by_outcome" not in scenarios.poisson_projection.__code__.co_varnames
    assert "center_on" not in {f.name for f in dataclasses.fields(terms.Smooth)}
    assert "share_below_support" not in simulation.SUMMARY_COLUMNS
    assert not any(e.model.startswith("visit_rate") for e in declared_tests.ESTIMANDS)


@pytest.mark.real_data
def test_one_real_session_of_each_kind() -> None:
    """One epoch of the canonical tables, each kind: the cohort step's counts
    add up, and B0 to B4 fit the session (shapes, statuses and counts only;
    no estimate is asserted)."""
    session = {"animal": "chimi", "session_date": "20200212", "epoch": "02_r1"}
    key = tuple(session.values())

    def _read(name: str) -> pd.DataFrame:
        table = read_swr_table(table_path(name))
        keep = np.logical_and.reduce(
            [table[column].astype(str) == value for column, value in session.items()]
        )
        return table.loc[keep].reset_index(drop=True)

    stops, events = _read("stop_table"), _read("event_table")
    excluded = excluded_intervals_by_session(stops)
    experiences = session_port_experiences(**session)
    for kind in ("SWR", "No SWR"):
        rows = vr.cohort_rows(
            stops, events, experiences, kind=kind, excluded_intervals=excluded
        )
        counts = rows.counts
        assert counts["bins_selected"] == counts["bins_visit_context"]["in_visit"]["n"]
        default_set = sum(
            label["n"]
            for label in counts["events_visit_context"].values()
            if label["kept"]
        )
        assert default_set == (
            counts["events_selected"] + counts["events_not_at_risk_in_default_set"]
        )
        for model in BUILT:
            fit = vr.fit_visit_rate(
                {key: rows}, model=model, kind=kind, settings=SESSION_FIT
            )
            (record,) = fit.records
            assert record.status == CONVERGED and not record.no_fit
            assert record.n_rows == record.cohort_counts["bins_model"]
            assert record.n_events == record.cohort_counts["events_model"]
