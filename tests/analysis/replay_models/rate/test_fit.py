"""The visit rate series (``replay_models/rate/fit.py``): the table of
models, the design builder, the outcome, the cohort step and the fit.

The fits run on synthetic in-visit bins
(``tests/support/_visit_rate_cohorts.synthetic_visit_rows``) whose counts are
drawn from a planted rate (the same module); the cohort step runs on the
hand-built session of ``tests/support/_visit_design_session.py``. One test
reads one real session (``real_data``). Every fitted number here is a
simulation number.
"""

from __future__ import annotations

import dataclasses
import json
from functools import partial
from pathlib import Path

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
from continuum_swr_replay.analysis.regression.design import (
    build_design,
)
from continuum_swr_replay.analysis.regression.likelihoods import Poisson
from continuum_swr_replay.analysis.regression.newton import CONVERGED
from continuum_swr_replay.analysis.regression.sessions import (
    fit_sessions,
    held_from,
)
from continuum_swr_replay.analysis.regression.terms import (
    log_penalty_from_prior_sd,
)
from continuum_swr_replay.analysis.replay_models import series_readings as sr
from continuum_swr_replay.analysis.replay_models import visit_cohort as vc
from continuum_swr_replay.analysis.replay_models.rate import fit as rate_fit
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.analysis.replay_models.rate import readings as rate_readings
from continuum_swr_replay.analysis.replay_models.rate.summaries import (
    clock_curves,
    history_curves,
    reward_effect_curves,
    unit_estimands,
)
from continuum_swr_replay.data_loaders.constants import WELL_PATCH_MAPPING
from continuum_swr_replay.decoding.identifiers import (
    format_epoch_identifier,
    nwb_file_name,
)
from continuum_swr_replay.paths import table_path
from continuum_swr_replay.session_cache import (
    cached_port_experiences,
)
from tests.support import _visit_rate_cohorts as cohorts
from tests.support._event_history_simulation import (
    DIP,
    Planted,
    kind_cohort,
    simulate_session,
    simulated_cohort,
)
from tests.support._visit_design_session import (
    BIN_S,
    EXCLUDED,
    hand_events,
    hand_port_experiences,
    hand_stop_table,
)
from tests.support._visit_rate_cohorts import ANIMAL as ANIMAL_FIT
from tests.support._visit_rate_cohorts import (
    CLOCKS,
    LOG_RATIO,
    planted_cohort,
)

SESSION_FIT = rate_models.VisitRateSettings(fit_by="session")
#: The steps of the base up to the leaving curve (no history).
CLOCK_STEPS = ("B0", "B1", "B2", "B3", "B4")
#: The models that build: every model of the table.
BUILT = tuple(rate_models.MODELS)


def _history_rows(model: str, n_visits: int = 60, seed: int = 1) -> pd.DataFrame:
    """One simulated session's model rows, with events drawn forward (so the
    bins have past events) and through the cohort step."""
    session = simulate_session(
        ("rat", "20200101", "02_r1"), n_visits=n_visits, seed=seed
    )
    (rows,) = simulated_cohort([session], "SWR").values()
    return rate_fit.model_rows(rows.rows, model, SESSION_FIT)[0]


def _rows_of(model: str, n_visits: int = 30, seed: int = 1) -> pd.DataFrame:
    """One synthetic session's model rows."""
    rows = cohorts.synthetic_visit_rows(
        ("rat", "20200101", "02_r1"), n_visits=n_visits, seed=seed, bin_s=0.1
    )
    return rate_fit.model_rows(rows, model, SESSION_FIT)[0]


# --- The table of models ---------------------------------------------------------


def test_the_table_has_the_three_layers() -> None:
    """The base is a chain B0 to B7, each step its parent's terms and one
    more; each question's model is the base and its terms; the joint model is
    the base and every question's term but the uncertainty's, once each."""
    base = [f"B{k}" for k in range(8)]
    assert list(rate_models.MODELS)[:8] == base and rate_models.BASE == "B7"
    assert (
        rate_models.MODELS["B0"].terms == ("session",)
        and rate_models.MODELS["B0"].parent is None
    )
    for before, name in zip(base, base[1:], strict=False):
        spec = rate_models.MODELS[name]
        assert spec.layer == "base" and spec.parent == before
        assert spec.terms[:-1] == rate_models.MODELS[before].terms
        assert spec.added(rate_models.MODELS) == spec.terms[-1:]
    assert rate_models.MODELS["B3"].terms == (
        "session",
        "s(t_arr)",
        "rew",
        "s(t_arr, by = rew)",
    )
    base_terms = rate_models.MODELS[rate_models.BASE].terms
    questions = {
        "Q-history": ("s(log(lag), by = R_past)",),
        "Q-value": ("value",),
        "Q-surprise": ("value", "rew:value"),
        "Q-relative-value": ("value", "rel_value"),
        "Q-drift": ("s(trial)",),
        "Q-uncertainty": ("uncert",),
        "Q-uncertainty-drift": ("s(trial)", "uncert"),
        "Q-rule-change": ("s(since_rule_change)",),
        "Q-recency": ("s(log(since_visit))", "never_visited"),
        "Q-patch-switch": ("s(since_patch_switch)",),
        "Q-first-visit": ("first_visit",),
    }
    for name, added in questions.items():
        spec = rate_models.MODELS[name]
        assert spec.layer == "question" and spec.question
        assert spec.terms == (*base_terms, *added)
    assert rate_models.MODELS["Q-uncertainty-drift"].parent == "Q-drift"
    assert rate_models.MODELS["Q-uncertainty-drift"].added(rate_models.MODELS) == (
        "uncert",
    )
    assert rate_models.MODELS["Q-relative-value"].parent == "Q-value"
    assert all(
        rate_models.MODELS[n].parent == rate_models.BASE
        for n in questions
        if n not in ("Q-uncertainty-drift", "Q-relative-value")
    )
    joint = rate_models.MODELS["joint"]
    # every question's term but the uncertainty's (the lead's decision of
    # 2026-12-03, rate.models.SUPPLEMENTAL; the drift stays, Q-drift adds it)
    every = list(
        dict.fromkeys(
            t
            for name, added in questions.items()
            if name not in rate_models.SUPPLEMENTAL
            for t in added
        )
    )
    assert joint.layer == "joint" and joint.parent == rate_models.BASE
    assert joint.terms == (*base_terms, *every)
    assert set(rate_models.MODELS) == {*base, *questions, "joint"}
    # the variants' own terms are in no model of the table
    variant_terms = {
        rate_models.VALUE_SMOOTH_KEY,
        rate_models.EVIDENCE_KEY,
        rate_models.BEFORE_SWITCH_KEY,
    }
    assert {t for m in rate_models.MODELS.values() for t in m.terms} == set(
        rate_models.TERMS
    ) - (variant_terms)
    assert {t for m in rate_models.ALL_MODELS.values() for t in m.terms} == set(
        rate_models.TERMS
    )


def test_every_model_builds_and_a_term_not_built_is_refused(monkeypatch) -> None:
    """Every model of the table builds. A term without a build names what it
    needs, and every model that has it is refused, by the builder and by the
    fit before it reads a row."""
    assert [m for m in rate_models.MODELS if _builds(m)] == list(BUILT)
    lacking = rate_models.TermDefinition(
        "value", "the value", missing="not built yet: x"
    )
    monkeypatch.setitem(rate_models.TERMS, "value", lacking)
    for name, spec in rate_models.MODELS.items():
        if "value" not in spec.terms:
            assert _builds(name), name
            continue
        with pytest.raises(rate_models.NotBuiltError, match="value: not built yet: x"):
            rate_models.model_terms(name, SESSION_FIT)
        with pytest.raises(rate_models.NotBuiltError):
            rate_fit.fit_visit_rate({}, model=name, kind="SWR", settings=SESSION_FIT)


def _builds(model: str) -> bool:
    try:
        rate_models.model_terms(model, SESSION_FIT)
    except rate_models.NotBuiltError:
        return False
    return True


def _design(keys, rows) -> list[str]:
    return list(
        build_design(
            rate_models.terms_of(keys, SESSION_FIT),
            rows,
            intercept=True,
            baseline=rate_models.BASELINE,
        ).coef_names
    )


def test_each_step_adds_exactly_its_term() -> None:
    """Each step of the base has exactly its parent's columns and then its own
    term's; the reward-history and drift terms, the built terms of the
    question models, add exactly their columns to B6's design."""
    rows = _history_rows("B6")
    names = {
        "s(t_arr)": rate_models.ARRIVAL_TERM,
        "rew": rate_models.REWARD,
        "s(t_arr, by = rew)": rate_models.REWARD_EFFECT_TERM,
        "s(t_leave)": rate_models.LEAVING_TERM,
        "s(lag, by = H_self)": rate_models.HISTORY_SELF_TERM,
        "s(lag, by = H_other)": rate_models.HISTORY_OTHER_TERM,
        "s(log(lag), by = R_past)": rate_models.LAG_TERM,
        "s(trial)": rate_models.DRIFT_TERM,
    }
    assert _design(rate_models.MODELS["B0"].terms, rows) == ["(Intercept)"]
    for name in ("B1", "B2", "B3", "B4", "B5", "B6"):
        spec = rate_models.MODELS[name]
        parent = _design(rate_models.MODELS[spec.parent].terms, rows)
        child = _design(spec.terms, rows)
        (term,) = spec.added(rate_models.MODELS)
        assert child[: len(parent)] == parent
        added = child[len(parent) :]
        assert added and all(
            n == names[term] or n.startswith(f"{names[term]}.") for n in added
        )
    b6 = _design(rate_models.MODELS["B6"].terms, rows)
    for term in ("s(log(lag), by = R_past)", "s(trial)"):
        with_term = _design((*rate_models.MODELS["B6"].terms, term), rows)
        assert with_term[: len(b6)] == b6
        assert all(n.startswith(f"{names[term]}.") for n in with_term[len(b6) :])


# --- The outcome --------------------------------------------------------------


def _cohort(kind: str, stops=None, events=None, port=None) -> rate_models.CohortRows:
    return vc.cohort_rows(
        hand_stop_table() if stops is None else stops,
        hand_events() if events is None else events,
        hand_port_experiences() if port is None else port,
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
    first, second = rows[rows[rate_models.UNIT] == 0], rows[rows[rate_models.UNIT] == 1]
    assert (first[rate_models.REWARD] == 0.0).all()
    start = second["bin_start_s"].to_numpy()
    expected = (start >= 21.05 - 1e-12).astype(float)
    np.testing.assert_array_equal(second[rate_models.REWARD].to_numpy(), expected)
    assert second.loc[np.isclose(start, 21.0), rate_models.REWARD].item() == 0.0
    assert second.loc[np.isclose(start, 21.1), rate_models.REWARD].item() == 1.0
    # The history: +1/2 a reward, -1/2 an omission, 0 where no visit is.
    assert (first[list(rate_models.PAST_OUTCOME_COLUMNS)] == 0.0).all().all()
    assert (second[rate_models.PAST_OUTCOME_COLUMNS[0]] == -0.5).all()
    assert (second[list(rate_models.PAST_OUTCOME_COLUMNS[1:])] == 0.0).all().all()
    np.testing.assert_array_equal(
        rows[rate_models.TRIAL], rows[rate_models.UNIT].astype(float)
    )
    assert (first[rate_models.VISIT_REWARDED] == 0.0).all()
    assert (second[rate_models.VISIT_REWARDED] == 1.0).all()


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
    out = rate_models.outcome_columns(bins, port)
    known_lags = lagged_trial_rewards(start, port, 10)
    # The 0/1 known outcomes on the history's code: +1/2, -1/2, 0 unknown.
    known_lags = np.where(np.isnan(known_lags), 0.0, known_lags - 0.5)
    past = out[list(rate_models.PAST_OUTCOME_COLUMNS)].to_numpy()
    before = offset == 0.1
    np.testing.assert_array_equal(past[before], known_lags[before])
    after = ~before
    np.testing.assert_array_equal(past[after][:, :9], known_lags[after][:, 1:])
    rewarded = port["is_reward"].to_numpy()[visit]
    np.testing.assert_array_equal(known_lags[after][:, 0], rewarded[after] - 0.5)
    np.testing.assert_array_equal(
        out[rate_models.REWARD], (after & rewarded).astype(float)
    )
    # The bin that starts on the pump onset has rew 1 (the left-edge rule).
    on_onset = (offset == 0.0) & rewarded
    assert (out.loc[on_onset, rate_models.REWARD] == 1.0).all()


def test_rew_is_zero_before_the_pump_whatever_the_visit_before() -> None:
    """In every bin before its visit's pump onset ``rew`` is 0, also after a
    rewarded visit (the outcome of the visit before does not leak into
    ``rew``), and from the onset on it is the visit's outcome: synthetic
    sessions through ``outcome_columns``, the cohort's path."""
    rows = cohorts.synthetic_visit_rows(
        ("rat", "20200101", "02_r1"), n_visits=60, seed=4, p_reward=0.7
    )
    past = rows[rate_models.PAST_OUTCOME_COLUMNS[0]].to_numpy()
    rew = rows[rate_models.REWARD].to_numpy()
    rewarded = rows[rate_models.VISIT_REWARDED].to_numpy()
    first_bin = (
        rows.groupby(rate_models.UNIT)["bin_start_s"].transform("min").to_numpy()
    )
    at_start = rows["bin_start_s"].to_numpy() == first_bin
    after_reward = past == 0.5
    assert (after_reward & at_start).sum() > 10
    assert (rew[at_start] == 0.0).all()
    assert (rew[rewarded == 0] == 0.0).all()
    assert (rew <= rewarded).all() and (rew[rewarded == 1] == 1.0).any()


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
        rate_models.outcome_columns(bins, port)


# --- The cohort step ----------------------------------------------------------


def test_cohort_counts_on_the_hand_built_session() -> None:
    """The hand-built session (``tests/support/_visit_design_session.py``) in
    0.1 s bins.

    The two kinds share one risk set: 48 in-visit bins for each. Every bin
    has ``rew``, so B4's rows are the 48 bins and the SWR kind's 4 starts,
    one visit with a reward and one without. No visit has ten visits before
    it, and no bin is dropped for it: the reward history's model has the same
    48 bins. No SWR: 2 starts.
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
    rows, model = rate_fit.model_rows(swr.rows, "B4", SESSION_FIT)
    assert (model["bins_model"], model["events_model"]) == (48, 4)
    assert model["bins_missing_any"] == 0 and len(rows) == 48
    assert set(model["bins_missing"]) == set(rate_fit.model_reads("B4"))
    assert (model["visits_rewarded"], model["visits_omission"]) == (1, 1)
    _, history = rate_fit.model_rows(swr.rows, "Q-history", SESSION_FIT)
    assert (history["bins_model"], history["bins_missing_any"]) == (48, 0)
    assert not any("ten_lags" in name for name in history)
    no_swr = _cohort("No SWR").counts
    assert (no_swr["bins_selected"], no_swr["events_selected"]) == (48, 2)


def test_no_bin_is_dropped_for_its_time_since_arrival() -> None:
    """Visit 1 made 8 s longer (its last stop to 31 s, the poke-out at 32 s)
    and an SWR event at 30.5 s: the 10 bins whose time since arrival is 10 s
    or more stay in the model with the event, each with its true time since
    arrival."""
    stops = hand_stop_table()
    stops.loc[stops["stop_id"] == 104, "stop_end"] = 31.0
    stops.loc[stops["overlapping_visit_id"] == 1, "visit_last_poke_out_s"] = 32.0
    port = hand_port_experiences()
    port.loc[1, "departure_time"] = 32.0
    events = hand_events()
    events.loc[events["well_visit_id"] == 1, "time_until_visit_end_s"] += 8.0
    late = events.iloc[[5]].assign(
        event_start_s=30.5,
        event_end_s=30.55,
        time_since_visit_start_s=10.5,
        time_until_visit_end_s=1.5,
    )
    events = pd.concat([events, late], ignore_index=True)
    rows, counts = rate_fit.model_rows(
        _cohort("SWR", stops=stops, events=events, port=port).rows, "B4", SESSION_FIT
    )
    late_rows = rows[rows[rate_models.ARRIVAL] >= 10.0]
    assert len(late_rows) == 10 and late_rows[rate_models.RESPONSE].sum() == 1
    center = (late_rows["bin_start_s"] + late_rows["bin_end_s"]) / 2
    np.testing.assert_allclose(late_rows[rate_models.ARRIVAL], center - 20.0, atol=1e-9)
    assert counts["bins_missing_any"] == 0


def test_a_missing_arrival_time_is_a_missing_covariate() -> None:
    """A bin with no time since arrival is counted as missing and left out of
    a model that reads the clock, not of B0."""
    rows = _cohort("SWR").rows
    rows.loc[rows.index[-1], rate_models.ARRIVAL] = np.nan
    _, b1 = rate_fit.model_rows(rows, "B1", SESSION_FIT)
    assert b1["bins_missing"][rate_models.ARRIVAL] == 1 and b1["bins_model"] == 47
    _, b0 = rate_fit.model_rows(rows, "B0", SESSION_FIT)
    assert b0["bins_model"] == 48


# --- The time axis --------------------------------------------------------------


@pytest.mark.parametrize(
    "c", [rate_models.AXIS_CONSTANT_S, *rate_models.AXIS_CONSTANT_SENSITIVITY_S]
)
def test_the_clocks_are_on_the_log_axis(c) -> None:
    """Each clock's curve is on ``log(t + c)``, its knots evenly spaced on
    that axis from ``log(c)`` to ``log(hi + c)``; the rows carry the clock on
    the axis; the grids stay in seconds. Log time is the default, c = 0.1 s."""
    assert rate_models.VisitRateSettings().axis_constant_s == 0.1
    settings = rate_models.VisitRateSettings(fit_by="session", axis_constant_s=c)
    rows = cohorts.synthetic_visit_rows(
        ("rat", "20200101", "02_r1"), n_visits=30, seed=1
    )
    kept, _ = rate_fit.model_rows(rows, "B4", settings)
    np.testing.assert_allclose(
        kept[rate_models.LOG_ARRIVAL], np.log(kept[rate_models.ARRIVAL] + c)
    )
    np.testing.assert_allclose(
        kept[rate_models.LOG_LEAVING], np.log(kept[rate_models.LEAVING] + c)
    )
    design = rate_models.build_visit_rate_design("B4", kept, settings)
    basis = design.basis_record()
    for term, clock in (
        (rate_models.ARRIVAL_TERM, rate_models.ARRIVAL),
        (rate_models.LEAVING_TERM, rate_models.LEAVING),
    ):
        lo, hi, n_basis = rate_models.CLOCK_BASES[clock]
        record = basis[term]
        np.testing.assert_allclose(record["range"], [np.log(lo + c), np.log(hi + c)])
        steps = np.diff(record["knots"])
        np.testing.assert_allclose(steps, steps[0])
        assert len(record["knots"]) == n_basis + 4
    for clock in (rate_models.ARRIVAL, rate_models.LEAVING):
        points, edges = rate_models.clock_cells(clock, settings)
        lo, hi, _ = rate_models.CLOCK_BASES[clock]
        assert edges[0] == lo and edges[-1] == hi and points.size == edges.size - 1
        assert (points > edges[:-1]).all() and (points < edges[1:]).all()
        assert points[0] > 0.0  # no point at t = 0, where no bin is
        steps = np.diff(np.log(edges + c))
        np.testing.assert_allclose(steps, steps[0])
        np.testing.assert_allclose(
            np.log(points + c), (np.log(edges[:-1] + c) + np.log(edges[1:] + c)) / 2
        )
        # dense in the first second: the points below 1 s are its share of
        # the log axis
        share = np.log((1.0 + c) / (lo + c)) / np.log((hi + c) / (lo + c))
        assert abs((points < 1.0).sum() - share * points.size) <= 1
    with pytest.raises(ValueError, match="axis_constant_s"):
        rate_models.VisitRateSettings(axis_constant_s=0.0)


# --- The fit -------------------------------------------------------------------


def test_reml_chooses_every_curve_and_the_weak_penalty_stays() -> None:
    """At the animal each curve's penalty is chosen by REML in the unit's fit
    and recorded with its edf, the search's path and its score; ``rew``
    keeps the weak penalty (prior SD 2); a curve held at a given value keeps
    it and the others are still chosen. The record names the model, its
    layer, the axis and the rule."""
    cohort = planted_cohort(
        [("rat", "20200101", "02_r1")], n_visits=40, total=300.0, seed=3, bin_s=0.1
    )
    fit = rate_fit.fit_visit_rate(cohort, model="B4", kind="SWR", settings=ANIMAL_FIT)
    (record,) = fit.records
    assert record.status == CONVERGED and fit.animal_fit is None
    curves = (
        rate_models.ARRIVAL_TERM,
        rate_models.REWARD_EFFECT_TERM,
        rate_models.LEAVING_TERM,
    )
    for term in curves:
        entry = record.log_penalty[term]
        assert entry["set"] == "reml" and np.isfinite(entry["log_penalty"])
        assert entry["search"] in ("warm start", "grid")
        assert np.isfinite(entry["score"]) and isinstance(entry["at_boundary"], bool)
        assert record.edf[term] > 0.0
    assert record.log_penalty[rate_models.REWARD] == {
        "set": "fixed",
        "log_penalty": log_penalty_from_prior_sd(rate_models.WEAK_PRIOR_SD),
    }
    settings = record.model_settings
    assert settings["model"] == "B4" and settings["layer"] == "base"
    assert settings["parent"] == "B3" and settings["axis"] == "log(t + c)"
    assert settings["axis_constant_s"] == 0.1 and settings["penalty_rule"] == "reml"
    assert settings["weak_prior_sd"] == 2.0 and settings["terms_left_out"] == {}
    assert record.model == "B4"
    held = dataclasses.replace(
        ANIMAL_FIT, held_log_penalties={rate_models.ARRIVAL_TERM: 3.0}
    )
    (with_held,) = rate_fit.fit_visit_rate(
        cohort, model="B4", kind="SWR", settings=held
    ).records
    assert with_held.log_penalty[rate_models.ARRIVAL_TERM] == {
        "set": "held_log_penalties",
        "log_penalty": 3.0,
    }
    assert with_held.log_penalty[rate_models.LEAVING_TERM]["set"] == "reml"
    assert with_held.model_settings["held_log_penalties"] == {
        rate_models.ARRIVAL_TERM: 3.0
    }
    with pytest.raises(ValueError, match="not in the model"):
        rate_models.model_terms(
            "B1",
            dataclasses.replace(
                ANIMAL_FIT, held_log_penalties={rate_models.LEAVING_TERM: 1.0}
            ),
        )


def _units_cohort() -> dict:
    """Two animals, each two days of two sessions."""
    keys = [
        (f"rat{a}", f"2020010{d}", epoch)
        for a in range(2)
        for d in range(2)
        for epoch in ("02_r1", "04_r2")
    ]
    return planted_cohort(keys, n_visits=25, total=150.0, seed=40, bin_s=0.1)


def test_an_animals_fit_does_not_depend_on_the_other_animals() -> None:
    """With the weak penalty on, an animal's fit (its coefficients, its
    covariance, its chosen penalties and its reward effect) is the same
    fitted alone and beside the other animal: its design is built on its own
    rows."""
    cohort = _units_cohort()
    every = rate_fit.fit_visit_rate(cohort, model="B3", kind="SWR", settings=ANIMAL_FIT)
    own = {k: v for k, v in cohort.items() if k[0] == "rat0"}
    alone = rate_fit.fit_visit_rate(own, model="B3", kind="SWR", settings=ANIMAL_FIT)
    a, b = alone.records[0], every.records[0]
    assert a.unit_key == b.unit_key and a.status == b.status == CONVERGED
    np.testing.assert_allclose(a.coef, b.coef, rtol=0, atol=1e-10)
    np.testing.assert_allclose(a.vcov, b.vcov, rtol=0, atol=1e-10)
    assert a.log_penalty == b.log_penalty
    curve_a = reward_effect_curves(alone, seed=0)
    curve_b = reward_effect_curves(every, seed=0)
    curve_b = curve_b[curve_b["animal"] == "rat0"]
    np.testing.assert_allclose(
        curve_a["estimate"], curve_b["estimate"], rtol=0, atol=1e-10
    )


@pytest.mark.parametrize("fit_by", ["day", "session"])
def test_a_day_holds_its_animals_stiffness(fit_by) -> None:
    """A day's (or a session's) curve penalties are those REML chose in its
    animal's fit, held and recorded with the animal fit's identity; the
    animal fit made inside is the animal fit made alone; and, its penalties
    given, a day's fit does not depend on the other days."""
    cohort = _units_cohort()
    settings = rate_models.VisitRateSettings(fit_by=fit_by)
    fit = rate_fit.fit_visit_rate(cohort, model="B3", kind="SWR", settings=settings)
    direct = rate_fit.fit_visit_rate(
        cohort, model="B3", kind="SWR", settings=ANIMAL_FIT
    )
    for a, b in zip(fit.animal_fit.records, direct.records, strict=True):
        np.testing.assert_array_equal(a.coef, b.coef)
        assert a.log_penalty == b.log_penalty
    animals = {r.animal: r for r in direct.records}
    curves = (rate_models.ARRIVAL_TERM, rate_models.REWARD_EFFECT_TERM)
    for record in fit.records:
        animal = animals[record.animal]
        assert record.model_settings["penalty_rule"] == "held from the animal's fit"
        source = record.model_settings["animal_fit"]
        assert source["animal"] == record.animal and source["status"] == CONVERGED
        for curve in curves:
            assert record.log_penalty[curve] == {
                "set": "held from the animal's fit",
                "log_penalty": animal.log_penalty[curve]["log_penalty"],
                "at_boundary": animal.log_penalty[curve]["at_boundary"],
                "search": animal.log_penalty[curve]["search"],
            }
            assert source["log_penalty"][curve] == animal.log_penalty[curve]
        assert record.status == CONVERGED
    first = fit.records[0]
    own = {
        k: v for k, v in cohort.items() if k[: len(first.unit_key)] == first.unit_key
    }
    alone = rate_fit.fit_visit_rate(
        own, model="B3", kind="SWR", settings=settings, animal_fit=direct
    )
    np.testing.assert_allclose(alone.records[0].coef, first.coef, rtol=0, atol=1e-10)
    np.testing.assert_allclose(alone.records[0].vcov, first.vcov, rtol=0, atol=1e-10)
    with pytest.raises(ValueError, match="same model, kind and settings"):
        rate_fit.fit_visit_rate(
            own, model="B2", kind="SWR", settings=settings, animal_fit=direct
        )


def test_a_day_whose_animal_has_no_chosen_value_chooses_its_own() -> None:
    """The stated rule: a curve without a chosen value in the animal's fit
    (here the animal's fit is replaced by one not converged) is chosen by
    REML in the day's own fit, and the record says why; nothing is dropped."""
    cohort = _units_cohort()
    direct = rate_fit.fit_visit_rate(
        cohort, model="B1", kind="SWR", settings=ANIMAL_FIT
    )
    broken = direct._replace(
        records=[
            dataclasses.replace(r, status="step limit reached")
            if r.animal == "rat0"
            else r
            for r in direct.records
        ]
    )
    fit = rate_fit.fit_visit_rate(
        cohort,
        model="B1",
        kind="SWR",
        settings=rate_models.VisitRateSettings(fit_by="day"),
        animal_fit=broken,
    )
    for record in fit.records:
        entry = record.log_penalty[rate_models.ARRIVAL_TERM]
        source = record.model_settings["animal_fit"]
        if record.animal == "rat0":
            assert entry["set"] == "reml"
            assert rate_models.ARRIVAL_TERM in source["chosen_by_the_unit"]
            assert (
                "step limit reached"
                in source["chosen_by_the_unit"][rate_models.ARRIVAL_TERM]
            )
        else:
            assert entry["set"] == "held from the animal's fit"


@pytest.mark.parametrize(
    "entry",
    [
        {"set": "inactive", "log_penalty": None, "reason": "support"},
        {"set": "reml not run", "log_penalty": 2.0, "reason": "not run"},
    ],
)
def test_a_day_does_not_hold_a_penalty_reml_did_not_choose(entry) -> None:
    """The animal's fit converged, but its record of a curve is not one REML
    chose (the two other entries of the fitter's record,
    ``FitRecord.log_penalty``: the curve inactive, the search not run): the
    day does not hold that entry's value; REML chooses the curve in the
    day's own fit, and the record says why. The other animal's days hold."""
    cohort = _units_cohort()
    direct = rate_fit.fit_visit_rate(
        cohort, model="B1", kind="SWR", settings=ANIMAL_FIT
    )
    rat0 = next(r for r in direct.records if r.animal == "rat0")
    changed = dataclasses.replace(
        rat0, log_penalty={**rat0.log_penalty, rate_models.ARRIVAL_TERM: entry}
    )
    held, record = held_from(changed, [rate_models.ARRIVAL_TERM])
    assert (
        held == {}
        and entry["set"] in record["chosen_by_the_unit"][rate_models.ARRIVAL_TERM]
    )
    assert held_from(rat0, [rate_models.ARRIVAL_TERM])[0] == {
        rate_models.ARRIVAL_TERM: rat0.log_penalty[rate_models.ARRIVAL_TERM][
            "log_penalty"
        ]
    }
    animal_fit = direct._replace(
        records=[changed if r is rat0 else r for r in direct.records]
    )
    fit = rate_fit.fit_visit_rate(
        cohort,
        model="B1",
        kind="SWR",
        settings=rate_models.VisitRateSettings(fit_by="day"),
        animal_fit=animal_fit,
    )
    for day in fit.records:
        mine = day.log_penalty[rate_models.ARRIVAL_TERM]
        if day.animal == "rat0":
            assert mine["set"] == "reml" and np.isfinite(mine["log_penalty"])
            assert (
                rate_models.ARRIVAL_TERM
                in (day.model_settings["animal_fit"]["chosen_by_the_unit"])
            )
        else:
            assert mine["set"] == "held from the animal's fit"


def test_a_unit_without_a_reward_leaves_out_the_reward_effect_curve() -> None:
    """A session with no reward cannot center the reward-effect curve: its
    design, built on its own rows, leaves the curve out (recorded); ``rew``
    is inactive; its reward effect is NaN; the run of that session alone
    fits, and so does a run where no unit has a reward."""
    keys = [("rat0", "20200101", "02_r1"), ("rat1", "20200101", "02_r1")]
    cohort = planted_cohort(
        keys, n_visits=30, total=200.0, seed=7, bin_s=0.1, p_reward=0.0
    )
    lone = {keys[0]: cohort[keys[0]]}
    for run in (lone, cohort):
        fit = rate_fit.fit_visit_rate(run, model="B3", kind="SWR", settings=ANIMAL_FIT)
        for record in fit.records:
            assert record.model_settings["terms_left_out"] == {
                "s(t_arr, by = rew)": "the unit has no row with rew 1"
            }
            assert rate_models.REWARD_EFFECT_TERM not in fit.design_of(record).by_name
            assert rate_models.REWARD in record.left_out and record.status == CONVERGED
            assert record.cohort_counts["visits_rewarded"] == 0
        assert reward_effect_curves(fit, seed=0)["estimate"].isna().all()


def test_a_unit_with_no_omission_visit_is_fitted_and_counted() -> None:
    """Every visit rewarded: the reward effect then compares the rows after
    the pump only with those before it, and where those rows end the
    penalty sets the curve. The fit runs; the counts say there is no
    omission visit, in the record and beside each point of the curve."""
    cohort = planted_cohort(
        [("rat", "20200101", "02_r1")],
        n_visits=40,
        total=400.0,
        seed=8,
        bin_s=0.1,
        p_reward=1.0,
    )
    fit = rate_fit.fit_visit_rate(cohort, model="B3", kind="SWR", settings=ANIMAL_FIT)
    (record,) = fit.records
    assert record.status == CONVERGED
    assert record.cohort_counts["visits_omission"] == 0
    assert record.cohort_counts["visits_rewarded"] == 40
    counts = record.cohort_counts[rate_models.AXIS_COUNTS][rate_models.ARRIVAL]
    assert sum(counts["visits"]["omission"]) == 0
    assert sum(counts["visits"]["rewarded_before_pump"]) > 0
    effect = reward_effect_curves(fit, seed=0)
    assert (effect["visits_omission"] == 0).all()
    assert effect["visits_rewarded_after_pump"].sum() > 0
    assert effect["visits_rewarded_before_pump"].sum() > 0


def test_rew_is_the_mean_reward_effect_over_the_rewarded_bins() -> None:
    """The reward-effect curve sums to zero over the unit's rows with
    ``rew`` 1 (each bin once) and not over all rows, so the coefficient of
    ``rew`` is the mean, over the rewarded bins, of the reward effect
    (coefficient plus curve) at their times, to rounding. The rows that give
    the reward effect (``reward_effect_rows``) are the difference of two
    design rows that differ only in ``rew``."""
    cohort = planted_cohort(
        [("rat", "20200101", "02_r1")], n_visits=40, total=400.0, seed=9, bin_s=0.1
    )
    fit = rate_fit.fit_visit_rate(cohort, model="B3", kind="SWR", settings=ANIMAL_FIT)
    (record,) = fit.records
    design = fit.design_of(record)
    rows = rate_fit.model_rows(
        cohort[("rat", "20200101", "02_r1")].rows, "B3", ANIMAL_FIT
    )[0]
    columns = design.by_name[rate_models.REWARD_EFFECT_TERM].columns
    X = design.build(rows).X[:, columns]
    rewarded = rows[rate_models.REWARD].to_numpy() == 1.0
    np.testing.assert_allclose(X[rewarded].sum(axis=0), 0.0, atol=1e-9)
    every = design.build(rows.assign(**{rate_models.REWARD: 1.0})).X[:, columns]
    assert np.abs(every.sum(axis=0)).max() > 1.0
    beta = np.asarray(record.coef)
    j = record.coef_names.index(rate_models.REWARD)
    total = beta[j] + X[rewarded] @ beta[columns]
    assert total.mean() == pytest.approx(beta[j], abs=1e-9)
    # the rows of the reward effect are the difference of two design rows
    # that differ only in rew, at the rows' own times since arrival
    some = rows.iloc[:: max(len(rows) // 25, 1)]
    X1 = design.build(some.assign(**{rate_models.REWARD: 1.0})).X
    X0 = design.build(some.assign(**{rate_models.REWARD: 0.0})).X
    C = rate_readings.reward_effect_rows(
        design, some[rate_models.ARRIVAL].to_numpy(), ANIMAL_FIT
    )
    assert np.abs(X1 - X0).max() > 0.1
    np.testing.assert_allclose(C, X1 - X0, rtol=0, atol=1e-9)


def test_the_history_code_is_the_0_1_code_up_to_the_intercept() -> None:
    """On rows with all ten past outcomes known, the reward-history term on
    +1/2 and -1/2 and the same term on 1 and 0 give the same lag curve, the
    same chosen penalty and the same fitted rate (REML and the weak penalty
    on): the codes differ by a constant the session's intercept takes. The
    planted 0.4 on lag 1 is recovered: the lag curve is within 3 SE of 0.4 at
    lag 1 and of 0 at every other lag."""
    rows = cohorts.synthetic_visit_rows(
        ("rat", "20200101", "02_r1"), n_visits=60, seed=5
    )
    rows = rows[rows[rate_models.TRIAL] >= 10]
    rng = np.random.default_rng(3)
    rows = rows.assign(
        count=rng.poisson(
            rows[rate_models.EXPOSURE]
            * np.exp(1.5 + 0.4 * rows[rate_models.PAST_OUTCOME_COLUMNS[0]])
        ).astype(float)
    )
    rows = rate_fit.model_rows(rows, "B2", ANIMAL_FIT)[0]
    keys = (*rate_models.MODELS["B2"].terms, "s(log(lag), by = R_past)")
    out = []
    for shift in (0.0, 0.5):
        coded = rows.assign(
            **{c: rows[c] + shift for c in rate_models.PAST_OUTCOME_COLUMNS}
        )
        design = build_design(
            rate_models.terms_of(keys, ANIMAL_FIT),
            coded,
            intercept=True,
            baseline=rate_models.BASELINE,
        )
        (record,) = fit_sessions(
            design,
            {("rat", "20200101", "02_r1"): coded},
            Poisson(),
            model="code",
            kind="SWR",
            response=rate_models.RESPONSE,
            unit=rate_models.UNIT,
            table_sha256={},
            reml_terms=(rate_models.ARRIVAL_TERM, rate_models.LAG_TERM),
        )
        X, offset = design.session(coded)
        beta = np.asarray(record.coef)
        C = sr.lag_curve_rows(
            design,
            rate_models.LAG_TERM,
            rate_models.PAST_OUTCOME_COLUMNS,
            rate_readings.probe,
        )
        out.append((C @ beta, X @ beta + offset, record))
        se = np.sqrt(np.einsum("ij,jk,ik->i", C, np.asarray(record.vcov), C))
        planted = np.r_[0.4, np.zeros(len(rate_models.LAGS) - 1)]
        assert np.all(np.abs(C @ beta - planted) < 3 * se), (C @ beta, se)
    np.testing.assert_allclose(out[0][0], out[1][0], rtol=0, atol=1e-6)
    np.testing.assert_allclose(out[0][1], out[1][1], rtol=0, atol=1e-6)
    for term in (rate_models.ARRIVAL_TERM, rate_models.LAG_TERM):
        assert out[0][2].log_penalty[term]["log_penalty"] == pytest.approx(
            out[1][2].log_penalty[term]["log_penalty"], abs=1e-4
        )


def _nearest(curve: pd.DataFrame, t: float) -> pd.Series:
    """The row of a curve at the grid point nearest to ``t`` (s)."""
    x = curve["time_since_arrival_s"].to_numpy()
    return curve.iloc[int(np.argmin(np.abs(x - t)))]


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
    cohort = planted_cohort(
        keys, n_visits=120, total=3000.0, seed=11, length_s=(1.5, 12.0)
    )
    settings = rate_models.VisitRateSettings(fit_by="animal")
    fit = rate_fit.fit_visit_rate(cohort, model="B4", kind="SWR", settings=settings)
    (record,) = fit.records
    assert record.status == CONVERGED
    value = unit_estimands(fit).iloc[0]
    assert abs(value["estimate"] - LOG_RATIO) < 3 * value["se"]
    curves = clock_curves(fit, seed=0)
    for clock, planted, lo, hi in (
        (rate_models.ARRIVAL, CLOCKS.arrival, 0.05, 10.0),
        (rate_models.LEAVING, CLOCKS.leaving, 0.05, 3.0),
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
        return cohorts.from_curves(rows, CLOCKS, later, total=total)

    keys = [("rat", "20200101", e) for e in ("02_r1", "04_r2", "06_r3")]
    cohort = planted_cohort(
        keys,
        n_visits=120,
        total=3000.0,
        seed=12,
        scenario=scenario,
        length_s=(1.5, 12.0),
    )
    fit = rate_fit.fit_visit_rate(
        cohort,
        model="B4",
        kind="SWR",
        settings=rate_models.VisitRateSettings(fit_by="animal"),
    )
    effect = reward_effect_curves(fit, seed=0)
    early, late = _nearest(effect, 0.5), _nearest(effect, 5.0)
    assert early["estimate"] < late["estimate"]
    for point in (early, late):
        t = point["time_since_arrival_s"]
        assert point["low"] <= later(t) <= point["high"]


#: A sharp rise after arrival (time constant 0.1 s) and a sharp drop before
#: leaving (0.08 s).
SHARP = cohorts.PlantedClocks(
    arrival=lambda s: -2.0 * np.exp(-np.asarray(s) / 0.1),
    leaving=lambda u: -1.5 * np.exp(-np.asarray(u) / 0.08),
)


def _inside(curve: pd.DataFrame, planted, x_name: str, lo: float, hi: float):
    """Whether the planted curve, shifted to the fit's level over
    ``[lo, hi]`` (only a clock curve's shape has a meaning), lies inside the
    simultaneous band there, to 0.05."""
    x = curve[x_name].to_numpy()
    where = (x >= lo) & (x <= hi)
    truth = planted(x)
    est = curve["estimate"].to_numpy()
    truth = truth + np.mean((est - truth)[where])
    inside = (curve["low"].to_numpy() - 0.05 <= truth) & (
        truth <= curve["high"].to_numpy() + 0.05
    )
    return bool(inside[where].all())


def _effect_inside(effect: pd.DataFrame, planted, lo: float, hi: float) -> bool:
    """Whether the planted reward effect lies inside the fitted one's
    simultaneous band over ``[lo, hi]`` s, to 0.05."""
    t = effect["time_since_arrival_s"]
    truth = planted(t.to_numpy())
    inside = (effect["low"] - 0.05 <= truth) & (truth <= effect["high"] + 0.05)
    return bool(inside[t.between(lo, hi)].all())


@pytest.mark.slow
def test_a_sharp_rise_and_drop_need_the_log_axis_and_reml() -> None:
    """B4 on one animal of three sessions of 120 visits (0.05 s bins), about
    20,000 expected events each, a sharp rise after arrival (time constant
    0.1 s), a sharp drop before leaving (0.08 s) and a reward effect that
    starts late: with each curve's penalty chosen by REML on the log axis,
    both clock curves and the reward effect hold the planted curves in their
    simultaneous bands (to 0.05). With every curve held at a stiff penalty
    (log 12, close to a straight line on the axis) they do not. (A test
    against the start value 6 cannot fail here: on these rows REML chooses
    7 to 8, close to it.)"""

    def later(s):
        return 0.6 * (1.0 - np.exp(-((np.asarray(s) / 1.0) ** 2)))

    def scenario(rows, total):
        return cohorts.from_curves(rows, SHARP, later, total=total)

    keys = [("rat", "20200101", e) for e in ("02_r1", "04_r2", "06_r3")]
    cohort = planted_cohort(
        keys,
        n_visits=120,
        total=20000.0,
        seed=13,
        scenario=scenario,
        length_s=(1.5, 12.0),
    )
    curves = (
        rate_models.ARRIVAL_TERM,
        rate_models.REWARD_EFFECT_TERM,
        rate_models.LEAVING_TERM,
    )

    def recovered(settings) -> list[bool]:
        fit = rate_fit.fit_visit_rate(cohort, model="B4", kind="SWR", settings=settings)
        clocks = clock_curves(fit, seed=0)
        effect = reward_effect_curves(fit, seed=0)
        on = clocks["axis"]
        return fit.records[0], [
            _inside(
                clocks[on == rate_models.ARRIVAL], SHARP.arrival, "point", 0.0, 10.0
            ),
            _inside(
                clocks[on == rate_models.LEAVING], SHARP.leaving, "point", 0.0, 3.0
            ),
            _effect_inside(effect, later, 0.3, 10.0),
        ]

    record, inside = recovered(ANIMAL_FIT)
    assert inside == [True, True, True]
    assert all(record.log_penalty[c]["set"] == "reml" for c in curves)
    stiff = dataclasses.replace(
        ANIMAL_FIT, held_log_penalties=dict.fromkeys(curves, 12.0)
    )
    assert not all(recovered(stiff)[1])


# --- Agreement with mgcv ------------------------------------------------------------

#: mgcv's fit of :func:`mgcv_rate_unit` (``gam(count ~ ... +
#: offset(log(exposure)), family = poisson, method = "REML")``, R 4.5.3, mgcv
#: 1.9-4, the ``csr-mgcv`` environment), written by
#: ``data/make_mgcv_fixtures.py b5`` (with ``data/mgcv_rate_b5.R``; the command
#: is in the fixture's ``made_by``).
MGCV_B5 = Path(__file__).parent / "data" / "mgcv_rate_b5.json"

#: The model of the comparison: B5 without the reward-effect curve, whose
#: constraint (zero where ``rew`` is 0, summing to zero over the rows where it
#: is 1) mgcv has no plain form for: the session baselines, the arrival and
#: leaving curves, ``rew`` with the weak penalty, and the same-kind history
#: sum held at zero at 5 s, with the exposure offset. Both fits read the same
#: bins, so the clock curves are centered over the same rows in both.
MGCV_B5_MODEL = rate_models.SeriesModel(
    "mgcv check",
    "base",
    "",
    ("session", "s(t_arr)", "rew", "s(t_leave)", "s(lag, by = H_self)"),
    None,
)


def mgcv_rate_unit() -> dict[tuple, rate_models.CohortRows]:
    """One synthetic unit (one animal, two days of 100 visits) of the SWR
    rate for the mgcv comparison, drawn forward: a refractory dip after a
    past SWR event, a rise of the SWR rate after arrival and a reward effect
    of +0.5 on it."""
    planted = Planted(
        log_rate={"SWR": np.log(1.5), "No SWR": np.log(0.6)},
        self_kernel={"SWR": DIP},
    )

    def effect(visit, t, rew):
        return np.array([-1.0 * np.exp(-t / 0.5) + 0.5 * rew, 0.0])

    sessions = [
        simulate_session(
            ("rat", f"2020010{day + 1}", "02_r1"),
            n_visits=100,
            seed=300 + day,
            planted=planted,
            effect=effect,
        )
        for day in range(2)
    ]
    return simulated_cohort(sessions, "SWR")


@pytest.mark.slow
def test_the_rate_model_matches_mgcv() -> None:
    """Outside check, on one synthetic unit (:func:`mgcv_rate_unit`): the
    shared fitter's REML fit of :data:`MGCV_B5_MODEL` and mgcv's give the
    same edf of each curve (to 1e-3), the same ``rew`` coefficient and
    standard error (to 1e-5), the same arrival and leaving curves on their
    grids (to 1e-5) and the same history curve and standard errors on its
    grid (to 1e-5 and 1e-4 relative). When the fixture was made on the
    decode-grid draws (48,606 bins, 1,006 events) the edf differed by less
    than 1e-7 and the clock curves by at most 1.4e-11; the edf were 2.61
    (arrival), 1.98 (leaving) and 4.34 (history)."""
    reference = json.loads(MGCV_B5.read_text())
    fit = rate_fit.fit_visit_rate(
        mgcv_rate_unit(),
        model=MGCV_B5_MODEL,
        kind="SWR",
        # mgcv's reference was made on the arrival basis before the cap (43
        # basis functions over 0 to 20 s), which this range gives
        settings=dataclasses.replace(ANIMAL_FIT, arrival_range_s=20.0),
    )
    (record,) = fit.records
    assert record.status == CONVERGED and not record.no_fit
    assert record.n_rows == reference["n_rows"]
    assert record.n_events == reference["y_sum"]
    for term, edf in reference["edf"].items():
        assert record.edf[term] == pytest.approx(edf, abs=1e-3), term
    j = record.coef_names.index(rate_models.REWARD)
    assert record.coef[j] == pytest.approx(reference["coef_rew"], abs=1e-5)
    assert np.sqrt(record.vcov[j][j]) == pytest.approx(reference["se_rew"], abs=1e-5)
    clocks = clock_curves(fit, seed=0)
    for term in (rate_models.ARRIVAL_TERM, rate_models.LEAVING_TERM):
        mine = clocks[clocks["term"] == term]
        np.testing.assert_allclose(mine["point"], reference["clocks"][term]["grid"])
        np.testing.assert_allclose(
            mine["estimate"], reference["clocks"][term]["curve"], atol=1e-5
        )
    history = history_curves(fit, seed=0)
    mine = history[history["term"] == rate_models.HISTORY_SELF_TERM]
    ref = reference["history"][rate_models.HISTORY_SELF_TERM]
    np.testing.assert_allclose(mine["lag_s"], ref["grid"])
    np.testing.assert_allclose(mine["estimate"], ref["curve"], atol=1e-5)
    np.testing.assert_allclose(mine["se"], ref["se"], rtol=1e-4)


def test_the_cohort_counts_join_each_record() -> None:
    """Each unit's record holds its sessions' cohort counts summed, the
    model's counts and the counts along each axis."""
    keys = [("rat", "20200101", "02_r1"), ("rat", "20200101", "04_r2")]
    cohort = planted_cohort(keys, n_visits=20, total=100.0, seed=5, bin_s=0.1)
    fit = rate_fit.fit_visit_rate(
        cohort,
        model="B2",
        kind="SWR",
        settings=rate_models.VisitRateSettings(fit_by="day"),
    )
    (record,) = fit.records
    total = sum(len(c.rows) for c in cohort.values())
    assert record.cohort_counts["bins_selected"] == total
    assert record.cohort_counts["bins_model"] == total == record.n_rows
    assert set(record.cohort_counts[rate_models.AXIS_COUNTS]) == {rate_models.ARRIVAL}
    assert fit.design_of(record) is fit.designs[("rat", "20200101")]


def test_the_lag_curve_needs_outcomes_that_vary() -> None:
    """The reward-history term on B4 (the term of Q-history): a unit whose
    past outcomes are all the same cannot identify its curve; the check says
    so, and outcomes that vary pass."""
    rows = _rows_of("B4", n_visits=30)
    assert rate_fit._lag_curve_identified([rows])
    same = rows.assign(**dict.fromkeys(rate_models.PAST_OUTCOME_COLUMNS, 0.5))
    assert not rate_fit._lag_curve_identified([same])


def test_a_unit_that_cannot_identify_the_lag_curve_is_not_fitted() -> None:
    """A unit whose past outcomes are all the same in each session cannot
    identify the reward-history curve: its record is a unit not fitted with
    the reason ``lag_curve_not_identified`` and its rows counted (not a fit
    of no rows); a unit with varied outcomes beside it is fitted."""
    keys = [("rat0", "20200101", "02_r1"), ("rat1", "20200101", "02_r1")]
    cohort = planted_cohort(keys, n_visits=30, total=150.0, seed=9, bin_s=0.1)
    same = cohort[keys[0]]
    cohort[keys[0]] = cohorts.synthetic_cohort_rows(
        same.rows.assign(**dict.fromkeys(rate_models.PAST_OUTCOME_COLUMNS, 0.5)), "SWR"
    )
    fit = rate_fit.fit_visit_rate(
        cohort, model=rate_models.on_b4("Q-history"), kind="SWR", settings=ANIMAL_FIT
    )
    first, second = fit.records
    assert first.no_fit.startswith("lag_curve_not_identified")
    assert first.n_rows == len(same.rows) and fit.design_of(first) is None
    assert first.cohort_counts["bins_lag_curve_not_identified"] == len(same.rows)
    assert second.status == CONVERGED and not second.no_fit
    assert second.cohort_counts["bins_lag_curve_not_identified"] == 0
    assert set(first.model_settings) == set(second.model_settings)


def test_a_model_name_is_read_from_the_familys_table() -> None:
    """The kind model's B6 adds both history curves to B4; fitted by name
    with the kind family, the fit's model is the kind table's (parent B4),
    and a name the kind table lacks (B5) is refused. A model given whole
    under the name of another model of the table is refused."""
    from continuum_swr_replay.analysis.replay_models.rate import (
        event_kind_model as ek,
    )

    session = simulate_session(("rat", "20200101", "02_r1"), n_visits=30, seed=2)
    cohort = {session.key: kind_cohort(session)}
    fit = rate_fit.fit_visit_rate(
        cohort, model="B6", kind=ek.KIND, settings=ANIMAL_FIT, family=ek.KIND_FAMILY
    )
    assert fit.spec == ek.KIND_MODELS["B6"] and fit.spec.parent == "B4"
    assert fit.records[0].model_settings["parent"] == "B4"
    with pytest.raises(ValueError, match="must be one of"):
        rate_fit.fit_visit_rate(
            cohort, model="B5", kind=ek.KIND, settings=ANIMAL_FIT, family=ek.KIND_FAMILY
        )
    with pytest.raises(ValueError, match="another model in this table"):
        rate_fit.fit_visit_rate(
            cohort,
            model=rate_models.MODELS["B6"],
            kind=ek.KIND,
            settings=ANIMAL_FIT,
            family=ek.KIND_FAMILY,
        )


def test_a_model_has_the_series_rules() -> None:
    """A model's layer is one of the three, its terms are terms of the
    series, none repeated, the baseline first; what it adds is read against
    the table it is given, which must hold its parent and not another model
    of its name."""
    from continuum_swr_replay.analysis.replay_models.rate import (
        event_kind_model as ek,
    )

    good = ("session", "s(t_arr)")
    for layer, terms in (
        ("bogus", good),
        ("base", ("session", "nope")),
        ("base", ("s(t_arr)",)),
        ("base", ("s(t_arr)", "session")),
        ("base", ("session", "s(t_arr)", "s(t_arr)")),
    ):
        with pytest.raises(ValueError):
            rate_models.SeriesModel("X", layer, "q", terms, None)
    kind_b6 = ek.KIND_MODELS["B6"]
    assert set(kind_b6.added(ek.KIND_MODELS)) == {
        rate_models.HISTORY_SELF_KEY,
        rate_models.HISTORY_OTHER_KEY,
    }
    with pytest.raises(ValueError, match="another model"):
        kind_b6.added(rate_models.MODELS)
    orphan = rate_models.SeriesModel("X", "base", "q", good, "nowhere")
    with pytest.raises(ValueError, match="not in the table"):
        orphan.added(rate_models.MODELS)
    assert rate_models.on_b4("Q-value").added(rate_models.MODELS) == (
        rate_models.VALUE_KEY,
    )


def test_the_settings_keep_a_checked_copy_of_their_penalties() -> None:
    """A held or start penalty must be a finite log penalty within the
    bounds; the settings keep a copy that the caller's mapping cannot
    change, compare equal to it and can be pickled."""
    import pickle

    for value in (np.nan, np.inf, 1e9, -1e9, True):
        for name in ("held_log_penalties", "start_log_penalties"):
            with pytest.raises(ValueError, match="finite log penalty"):
                rate_models.VisitRateSettings(
                    **{name: {rate_models.ARRIVAL_TERM: value}}
                )
    given = {rate_models.ARRIVAL_TERM: 3.0}
    settings = rate_models.VisitRateSettings(held_log_penalties=given)
    given[rate_models.ARRIVAL_TERM] = 5.0
    given[rate_models.LEAVING_TERM] = 1.0
    assert dict(settings.held_log_penalties) == {rate_models.ARRIVAL_TERM: 3.0}
    assert settings == rate_models.VisitRateSettings(
        held_log_penalties={rate_models.ARRIVAL_TERM: 3}
    )
    with pytest.raises(TypeError):
        settings.held_log_penalties[rate_models.ARRIVAL_TERM] = 4.0
    assert pickle.loads(pickle.dumps(settings)) == settings


def test_a_slope_the_model_lacks_reads_as_no_value() -> None:
    """``slope_readings`` of a slope the model does not have gives NaN for
    every unit (with the reason), as its docstring says, not an error."""
    keys = [("rat", "20200101", "02_r1")]
    cohort = planted_cohort(keys, n_visits=20, total=100.0, seed=5, bin_s=0.1)
    fit = rate_fit.fit_visit_rate(cohort, model="B2", kind="SWR", settings=ANIMAL_FIT)
    table = rate_readings.slope_readings(fit, rate_models.VALUE)
    assert len(table) == 1
    assert np.isnan(table["per_bin_sd"]).all() and np.isnan(table["bin_sd"]).all()
    assert (
        table["why_no_value"].iloc[0]
        == f"{rate_models.NOT_IN_MODEL}: {rate_models.VALUE}"
    )


def test_no_old_name_remains() -> None:
    """The forms before the series and their fixed declared penalties are
    gone (models A and D, the by-outcome form, the calibration), and so are
    the window names of the thirty-first round."""
    from continuum_swr_replay.analysis.regression import terms
    from continuum_swr_replay.analysis.replay_models import declared_tests
    from continuum_swr_replay.analysis.replay_models.rate import summaries

    removed = {
        rate_fit: (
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
            "CLOCK_GRID_STEP_S",
            "PENALTY_RULE",
            "_centering_rows",
        ),
        summaries: (
            "difference_curves",
            "difference_curve_band",
            "_passes",
            "reward_effect_band",
            "lag_curve_band",
            "history_curve_band",
        ),
        declared_tests: (
            "OutcomeWindowContrast",
            "Q2_WINDOW_S",
            "ONSET_WINDOW_S",
            "ESTIMANDS",
        ),
    }
    for module, names in removed.items():
        for name in names:
            assert not hasattr(module, name), f"{module.__name__}.{name}"
    fields = {f.name for f in dataclasses.fields(rate_models.VisitRateSettings)}
    assert not fields & {"clock_penalty", "reward_form", "calibrated_penalties"}
    assert "center_on" not in {f.name for f in dataclasses.fields(terms.Smooth)}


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
    experiences = cached_port_experiences(
        format_epoch_identifier(
            nwb_file_name(session["animal"], session["session_date"]),
            session["epoch"],
            "HPC",
        )
    )
    for kind in ("SWR", "No SWR"):
        rows = vc.cohort_rows(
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
        for model in CLOCK_STEPS:
            fit = rate_fit.fit_visit_rate(
                {key: rows}, model=model, kind=kind, settings=SESSION_FIT
            )
            (record,) = fit.records
            assert record.status == CONVERGED and not record.no_fit
            assert record.n_rows == record.cohort_counts["bins_model"]
            assert record.n_events == record.cohort_counts["events_model"]


#: A small synthetic cohort for the engine's units: three animals of two days
#: of two sessions, 30 visits and 120 expected events a session; rewarded
#: visits 1 to 12 s long, the others 0.5 to 12 s.
SMALL_COHORT = (3, 2, 2, 30, 120.0, (0.5, 12.0), (1.0, 12.0))
#: Its planted clocks: a rise after arrival and a flat leaving curve.
SMALL_CLOCKS = cohorts.PlantedClocks(
    arrival=partial(np.interp, xp=[0.0, 1.0, 3.0], fp=[-2.0, 0.0, 0.5]),
    leaving=partial(np.interp, xp=[0.0, 1.0], fp=[0.0, 0.0]),
)


def _small_cohort(kind: str) -> dict[tuple, rate_models.CohortRows]:
    """:data:`SMALL_COHORT`, each session's counts drawn once from
    :data:`SMALL_CLOCKS` with a rate ratio of 1.5 after a reward."""
    n_animals, n_days, n_per_day, n_visits, total, length_s, rewarded_s = SMALL_COHORT
    rng = np.random.default_rng(0)
    out = {}
    for a in range(n_animals):
        for d in range(n_days):
            for e in range(n_per_day):
                key = (f"animal{a}", f"2026{d + 1:04d}", f"{2 * e + 2:02d}_r{e + 1}")
                rows = cohorts.synthetic_visit_rows(
                    key,
                    n_visits=n_visits,
                    seed=(n_days * a + d) * n_per_day + e,
                    length_s=length_s,
                    rewarded_length_s=rewarded_s,
                )
                truth = cohorts.constant_ratio(
                    rows, SMALL_CLOCKS, log_ratio=float(np.log(1.5)), total=total
                )
                rows["count"] = rng.poisson(truth.expected).astype(float)
                out[key] = cohorts.synthetic_cohort_rows(rows, kind)
    return out
