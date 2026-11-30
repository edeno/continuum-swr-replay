"""The kind given an event (``rate/event_kind_model.py``).

The rows come from sessions whose events are drawn forward in time
(``tests/support/_event_history_simulation.py``) and go through the real
cohort step; a planted reward effect acts from the pump onset on, as ``rew``
does. Every fitted number here is a simulation number.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.behavior.design_constants import RATE_BIN_S
from continuum_swr_replay.analysis.regression.newton import CONVERGED
from continuum_swr_replay.analysis.replay_models.rate import event_history as eh
from continuum_swr_replay.analysis.replay_models.rate import event_kind_model as ek
from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr
from continuum_swr_replay.analysis.replay_models.rate.visit_rate_statistics import (
    axis_count_table,
    count_effect_curves,
    history_curves,
    lag_curves,
    reward_effect_curves,
    unit_estimands,
)
from tests.analysis.replay_models.rate.test_visit_rate_covariates import (
    KEYS,
    _with_covariates,
)
from tests.support._event_history_simulation import (
    KINDS,
    Planted,
    _forward,
    _visits,
    session_tables,
    simulate_session,
)

ANIMAL_FIT = vr.VisitRateSettings(fit_by="animal")
KEY = ("rat", "20200101", "02_r1")


def _kind_cohort(sessions) -> dict[tuple, vr.CohortRows]:
    return {
        s.key: ek.kind_cohort_rows(
            s.stop_table,
            s.events,
            s.port_experiences,
            excluded_intervals=s.excluded_intervals,
        )
        for s in sessions
    }


def _rate_cohort(sessions, kind: str) -> dict[tuple, vr.CohortRows]:
    return {
        s.key: vr.cohort_rows(
            s.stop_table,
            s.events,
            s.port_experiences,
            kind=kind,
            excluded_intervals=s.excluded_intervals,
        )
        for s in sessions
    }


def reward_session(
    key: tuple[str, str, str],
    *,
    n_visits: int,
    seed: int,
    planted: Planted,
    reward: dict[str, float],
    gap_s: tuple[float, float] = (5.0, 15.0),
):
    """One session drawn forward as ``simulate_session`` draws it, with a
    log rate ratio ``reward[kind]`` for each kind from the pump onset of a
    rewarded visit on (in the bins whose left edge is at or after it, as
    ``rew`` is 1)."""
    rng = np.random.default_rng(seed)
    rewarded, arrival, departure, _ = _visits(rng, n_visits, 0.5, 0.6, gap_s)
    table_seed = int(rng.integers(2**31))
    # the pump onsets depend on the table seed only, not on the events
    onset = (
        session_tables(key, arrival, departure, rewarded, [], seed=table_seed)
        .port_experiences["reward_on_time"]
        .to_numpy(dtype=float)
    )
    ratio = np.array([reward.get(k, 0.0) for k in KINDS])
    rows = []
    for visit in range(n_visits):

        def modulation(left: float, at: float = onset[visit]) -> np.ndarray:
            return ratio * float(np.isfinite(at) and left >= at - 1e-9)

        rows += [
            (start, end, is_swr, visit)
            for start, end, is_swr in _forward(
                rng,
                arrival[visit],
                departure[visit],
                planted,
                RATE_BIN_S,
                (0.06, 0.5),
                modulation=modulation,
            )
        ]
    return session_tables(key, arrival, departure, rewarded, rows, seed=table_seed)


# --- The rows -------------------------------------------------------------------


def test_the_rows_are_the_two_kinds_counted_starts() -> None:
    """A session's rows are one per counted start of each kind, in its start
    bin, with the bin's columns and the SWR rate's history; the counts record
    the identity; the counts along each axis are the events of each kind."""
    session = simulate_session(KEY, n_visits=40, seed=3)
    (kind_rows,) = _kind_cohort([session]).values()
    swr = _rate_cohort([session], "SWR")[KEY]
    no_swr = _rate_cohort([session], "No SWR")[KEY]
    rows = kind_rows.rows
    assert kind_rows.kind == ek.KIND
    n_swr = int(swr.rows[vr.RESPONSE].sum())
    n_no_swr = int(no_swr.rows[vr.RESPONSE].sum())
    assert n_swr > 20 and n_no_swr > 20
    assert len(rows) == n_swr + n_no_swr
    assert kind_rows.counts["rows"] == len(rows)
    assert kind_rows.counts["starts_swr"] == n_swr == int(rows[ek.KIND_RESPONSE].sum())
    assert kind_rows.counts["starts_no_swr"] == n_no_swr
    assert (rows[vr.RESPONSE] == 1.0).all()
    # per bin: as many rows of each kind as the bin's starts of the kind
    per_bin = rows.groupby("bin_start_s")[ek.KIND_RESPONSE].agg(["sum", "size"])
    counted = swr.rows.set_index("bin_start_s")[vr.RESPONSE]
    other = no_swr.rows.set_index("bin_start_s")[vr.RESPONSE]
    np.testing.assert_array_equal(per_bin["sum"], counted.loc[per_bin.index])
    np.testing.assert_array_equal(
        per_bin["size"] - per_bin["sum"], other.loc[per_bin.index]
    )
    assert set(counted.index[(counted + other) > 0]) == set(per_bin.index)
    # each row has its start bin's columns, the history as the SWR rows have it
    by_start = swr.rows.set_index("bin_start_s")
    for column in (vr.ARRIVAL, vr.LEAVING, vr.REWARD, vr.EXPOSURE, vr.UNIT):
        np.testing.assert_array_equal(
            rows[column].to_numpy(), by_start.loc[rows["bin_start_s"], column]
        )
    for column in eh.LOG_COLUMNS:
        for i in np.flatnonzero(rows[column].map(len).to_numpy() > 0)[:20]:
            np.testing.assert_array_equal(
                rows[column].iloc[i],
                by_start.loc[rows["bin_start_s"].iloc[i], column],
            )
    # the counts along the arrival clock: the events of each kind and the visits
    model_rows, _ = vr.model_rows(rows, "B6", ANIMAL_FIT)
    counts = ek.kind_axis_counts([model_rows], "B6", ANIMAL_FIT)
    arrival = counts[vr.ARRIVAL]
    assert sum(sum(v) for v in arrival["swr_events"].values()) == n_swr
    assert sum(sum(v) for v in arrival["no_swr_events"].values()) == n_no_swr
    for term in (ek.PAST_SWR_TERM, ek.PAST_NO_SWR_TERM):
        held = counts[term]
        by_past = held["events_by_past_events"]
        assert sum(by_past["SWR"].values()) == n_swr
        assert sum(by_past["No SWR"].values()) == n_no_swr
        assert sum(held["pairs"]["all"]) == int(
            model_rows[term_lags(term)].map(len).sum()
        )


def term_lags(term: str) -> str:
    """The lag column of a history curve's past events."""
    return {
        ek.PAST_SWR_TERM: eh.SAME_KIND_LAGS,
        ek.PAST_NO_SWR_TERM: eh.OTHER_KIND_LAGS,
    }[term]


def test_an_event_in_the_bin_where_rew_becomes_1_has_rew_0() -> None:
    """The left-edge rule. A rewarded visit from 10 s; its pump onset at
    10.307 s, inside the bin 10.300 to 10.315 s. An SWR event that starts at
    10.310 s (after the onset, in that bin) has ``rew`` 0, as its start bin;
    a No SWR event that starts at 10.500 s has ``rew`` 1. The time since
    arrival of each is its start bin's."""
    session = session_tables(
        KEY,
        [10.0],
        [14.0],
        [True],
        [(10.31, 10.36, True, 0), (10.5, 10.56, False, 0)],
    )
    experiences = session.port_experiences.copy()
    experiences["reward_on_time"] = 10.307
    experiences["outcome_known_time"] = 10.307
    rows = ek.kind_cohort_rows(
        session.stop_table,
        session.events,
        experiences,
        excluded_intervals=session.excluded_intervals,
    ).rows
    assert rows[ek.KIND_RESPONSE].tolist() == [1.0, 0.0]
    assert rows[vr.REWARD].tolist() == [0.0, 1.0]
    np.testing.assert_allclose(rows["bin_start_s"], [10.3, 10.495], atol=1e-9)
    # the No SWR event's history: the SWR event's end, from its bin's left edge
    np.testing.assert_allclose(rows[eh.SAME_KIND_LAGS].iloc[1], [10.495 - 10.36])
    assert len(rows[eh.OTHER_KIND_LAGS].iloc[1]) == 0


def test_a_kind_other_than_the_kind_models_is_refused() -> None:
    session = simulate_session(KEY, n_visits=10, seed=1)
    with pytest.raises(ValueError, match="kind must be one of"):
        vr.fit_visit_rate(
            _kind_cohort([session]),
            model="B0",
            kind="SWR",
            settings=ANIMAL_FIT,
            family=ek.KIND_FAMILY,
        )
    with pytest.raises(ValueError, match="rows of SWR given an event, not SWR"):
        vr.fit_visit_rate(
            _kind_cohort([session]), model="B0", kind="SWR", settings=ANIMAL_FIT
        )


def test_a_unit_with_events_of_one_kind_only_is_not_fitted() -> None:
    """An animal whose events are all SWR events gets a ``no_fit`` record with
    the reason and its counts; the other animal is fitted."""
    both = simulate_session(("rat", "20200101", "02_r1"), n_visits=30, seed=2)
    only = simulate_session(
        ("mouse", "20200101", "02_r1"),
        n_visits=30,
        seed=4,
        planted=Planted(log_rate={"SWR": np.log(0.6), "No SWR": -np.inf}),
    )
    fit = ek.fit_event_kind(_kind_cohort([both, only]), model="B0", settings=ANIMAL_FIT)
    records = {r.animal: r for r in fit.records}
    assert records["mouse"].no_fit.startswith("one_kind_only")
    assert records["mouse"].likelihood == "bernoulli"
    assert records["mouse"].n_rows == records["mouse"].cohort_counts["starts_swr"] > 0
    assert fit.design_of(records["mouse"]) is None
    assert records["rat"].status == CONVERGED and not records["rat"].no_fit
    assert records["rat"].likelihood == "bernoulli"


def test_a_session_with_events_of_one_kind_only_is_dropped_by_the_fitter() -> None:
    """In an animal of two days, a day whose events are all SWR events has no
    finite baseline: the fitter leaves it out and drops the day's rows,
    counted; the cohort counts still hold its starts."""
    both = simulate_session(("rat", "20200101", "02_r1"), n_visits=30, seed=2)
    only = simulate_session(
        ("rat", "20200102", "02_r1"),
        n_visits=30,
        seed=4,
        planted=Planted(log_rate={"SWR": np.log(0.6), "No SWR": -np.inf}),
    )
    cohort = _kind_cohort([both, only])
    fit = ek.fit_event_kind(cohort, model="B0", settings=ANIMAL_FIT)
    (record,) = fit.records
    assert record.status == CONVERGED and not record.no_fit
    baseline = "(Intercept)@rat/20200102/02_r1"
    assert record.left_out[baseline] == "no_finite_maximum"
    dropped = len(cohort[only.key].rows)
    assert record.cohort_counts["rows_dropped"][baseline] == dropped
    assert record.n_rows == len(cohort[both.key].rows)
    assert record.cohort_counts["rows"] == record.n_rows + dropped


# --- The fits -------------------------------------------------------------------


def _dip(lag):
    """A refractory dip."""
    return -1.5 * np.exp(-np.asarray(lag) / 0.3)


def _excitation(lag):
    """An excitation."""
    return 1.0 * np.exp(-np.asarray(lag) / 0.15)


def _sessions(planted, reward, *, seed, n_visits=150, days=2, gap_s=(0.5, 3.0)):
    return [
        reward_session(
            ("rat", f"2020010{day}", "02_r1"),
            n_visits=n_visits,
            seed=1000 * seed + day,
            planted=planted,
            reward=reward,
            gap_s=gap_s,
        )
        for day in range(days)
    ]


def _converged(fit) -> vr.VisitRateFit:
    assert all(r.status == CONVERGED and not r.no_fit for r in fit.records)
    return fit


def _curves(fit) -> dict[str, pd.DataFrame]:
    """The reward effect and the two history curves, each with ``point``."""
    out = {
        "reward": reward_effect_curves(fit, seed=0).rename(
            columns={"time_since_arrival_s": "point"}
        )
    }
    history = history_curves(fit, seed=0).rename(columns={"lag_s": "point"})
    for term in (vr.HISTORY_SELF_TERM, vr.HISTORY_OTHER_TERM):
        out[term] = history[history["term"] == term].reset_index(drop=True)
    return out


@pytest.mark.slow
def test_kind_curve_is_the_difference_of_the_rate_curves() -> None:
    """Two kinds drawn forward with one shared risk set, their planted terms
    different: a reward effect of +0.7 for SWR and -0.3 for No SWR (the kind's
    difference 1.0, flat over the time since arrival); a refractory dip of SWR
    after a past SWR event and an excitation of SWR by a past No SWR event,
    nothing else (so the kind's past-SWR curve is the dip, its past-No SWR
    curve the excitation). B6 is fitted to each kind's rate and to the kind
    given an event. At every point of each curve the kind model's estimate
    and the difference of the two rate fits' estimates are within 1.5
    standard errors of their difference (the three fits taken as
    independent), and the planted difference is within the kind curve's
    simultaneous band."""
    planted = Planted(
        log_rate={"SWR": np.log(0.8), "No SWR": np.log(0.6)},
        self_kernel={"SWR": _dip},
        cross_kernel={"SWR": _excitation},
    )
    sessions = _sessions(planted, {"SWR": 0.7, "No SWR": -0.3}, seed=1)
    kind = _curves(
        _converged(
            ek.fit_event_kind(_kind_cohort(sessions), model="B6", settings=ANIMAL_FIT)
        )
    )
    rate = {
        k: _curves(
            _converged(
                vr.fit_visit_rate(
                    _rate_cohort(sessions, k), model="B6", kind=k, settings=ANIMAL_FIT
                )
            )
        )
        for k in KINDS
    }
    # the kind curve of a past SWR event: SWR's same-kind less No SWR's other-kind
    pairs = {
        "reward": ("reward", "reward"),
        ek.PAST_SWR_TERM: (vr.HISTORY_SELF_TERM, vr.HISTORY_OTHER_TERM),
        ek.PAST_NO_SWR_TERM: (vr.HISTORY_OTHER_TERM, vr.HISTORY_SELF_TERM),
    }
    truth = {
        "reward": lambda t: np.full_like(t, 1.0),
        ek.PAST_SWR_TERM: _dip,
        ek.PAST_NO_SWR_TERM: _excitation,
    }
    for name, (of_swr, of_no_swr) in pairs.items():
        k, s, n = kind[name], rate["SWR"][of_swr], rate["No SWR"][of_no_swr]
        np.testing.assert_allclose(k["point"], s["point"])
        difference = s["estimate"] - n["estimate"]
        se = np.sqrt(k["se"] ** 2 + s["se"] ** 2 + n["se"] ** 2)
        z = (k["estimate"] - difference) / se
        assert np.all(np.abs(z) < 1.5), (name, np.round(z, 2).tolist())
        planted_values = truth[name](k["point"].to_numpy())
        assert np.all(k["low"] <= planted_values), name
        assert np.all(planted_values <= k["high"]), name


#: The seeds of the null fits, chosen before they were run.
NULL_SEEDS = (21, 22, 23)


@pytest.mark.slow
def test_with_the_same_planted_terms_the_kind_curves_cover_zero() -> None:
    """Both kinds with the same reward effect (+0.5) and the same response
    to a past event of each kind (a dip after a past SWR event, an excitation
    after a past No SWR event), the baselines different: the kind's terms are
    zero. Over three data sets the simultaneous bands of the kind's reward
    effect and its two history curves hold zero at every point in at least 7
    of the 9 curves (each band has a nominal 5 % chance not to; 8 of 9 when
    this test was written, and 17 of 18 over these seeds and 24 to 26).
    """
    planted = Planted(
        log_rate={"SWR": np.log(0.8), "No SWR": np.log(0.5)},
        self_kernel={"SWR": _dip, "No SWR": _excitation},
        cross_kernel={"SWR": _excitation, "No SWR": _dip},
    )
    outside = 0
    for seed in NULL_SEEDS:
        sessions = _sessions(planted, {"SWR": 0.5, "No SWR": 0.5}, seed=seed)
        fit = _converged(
            ek.fit_event_kind(_kind_cohort(sessions), model="B6", settings=ANIMAL_FIT)
        )
        for curve in _curves(fit).values():
            outside += int(((curve["low"] > 0) | (curve["high"] < 0)).any())
    assert outside <= 2


@pytest.mark.slow
def test_the_records_hold_the_row_count_identity_and_the_readings_count_events() -> (
    None
):
    """Per unit (each day, the penalties held from the animal's fit): the
    kind model's rows are the SWR and No SWR rate models' counted starts;
    the record holds both numbers; the readings carry the events of each
    kind along each axis, and the history curves name the past event's
    kind."""
    planted = Planted(log_rate={"SWR": np.log(0.8), "No SWR": np.log(0.6)})
    sessions = _sessions(planted, {"SWR": 0.4}, seed=5, n_visits=60, gap_s=(5.0, 15.0))
    day = vr.VisitRateSettings(fit_by="day")
    kind = _converged(
        ek.fit_event_kind(_kind_cohort(sessions), model="B6", settings=day)
    )
    rate = {
        k: _converged(
            vr.fit_visit_rate(
                _rate_cohort(sessions, k), model="B6", kind=k, settings=day
            )
        )
        for k in KINDS
    }
    assert len(kind.records) == 2
    for i, record in enumerate(kind.records):
        swr, no_swr = rate["SWR"].records[i], rate["No SWR"].records[i]
        assert record.unit_key == swr.unit_key == no_swr.unit_key
        assert record.n_rows == swr.n_events + no_swr.n_events
        counts = record.cohort_counts
        assert counts["rows"] == counts["starts_swr"] + counts["starts_no_swr"]
        assert counts["starts_swr"] == swr.n_events
        assert counts["starts_no_swr"] == no_swr.n_events
        # the fitter's n_events is the response's sum: the SWR events
        assert record.n_events == counts["starts_swr"]
        assert record.model_settings["penalty_rule"] == "held from the animal's fit"
        assert (
            record.log_penalty[vr.HISTORY_SELF_TERM]["set"]
            == "held from the animal's fit"
        )
    table = axis_count_table(kind)
    assert {"swr_events", "no_swr_events", "visits"} <= set(table.columns)
    assert "at_risk_s" not in table.columns
    arrival = table[table["axis"] == vr.ARRIVAL]
    for record in kind.records:
        mine = arrival[arrival["session_date"] == record.session_date]
        assert mine["swr_events"].sum() == record.cohort_counts["starts_swr"]
        assert mine["no_swr_events"].sum() == record.cohort_counts["starts_no_swr"]
    effect = reward_effect_curves(kind, seed=0)
    assert {
        "swr_events_rewarded_after_pump",
        "no_swr_events_omission",
        "visits_rewarded_before_pump",
    } <= set(effect.columns)
    history = history_curves(kind, seed=0)
    assert set(history["past_kind"]) == {"SWR", "No SWR"}
    assert {"swr_events", "no_swr_events", "pairs"} <= set(history.columns)
    assert (history["kind"] == ek.KIND).all()


def _covariate_cohort(n_visits: int = 60, seed: int = 5) -> dict:
    """Two sessions drawn forward, the kind model's rows with synthetic visit
    covariates (``test_visit_rate_covariates._with_covariates``)."""
    sessions = [
        simulate_session(key, n_visits=n_visits, seed=seed + i)
        for i, key in enumerate(KEYS[:2])
    ]
    return {
        key: dataclasses.replace(
            rows, rows=_with_covariates(rows.rows, seed + 10 + i, first_switch=3)
        )
        for i, (key, rows) in enumerate(_kind_cohort(sessions).items())
    }


def test_every_model_of_the_table_builds_for_the_kind() -> None:
    """Every model of the series builds its kind design on one unit's rows:
    the rate design's coefficients, with no offset."""
    cohort = _covariate_cohort()
    for model in vr.MODELS:
        own = {
            k: vr.model_rows(c.rows, model, ANIMAL_FIT)[0] for k, c in cohort.items()
        }
        prepared, _ = vr.unit_rows(own, model, ANIMAL_FIT)
        rows = pd.concat(list(prepared.values()), ignore_index=True)
        design = ek.build_event_kind_design(model, rows, ANIMAL_FIT)
        rate = vr.build_visit_rate_design(model, rows, ANIMAL_FIT)
        assert design.offset is None and rate.offset is not None, model
        assert design.coef_names == rate.coef_names, model


@pytest.mark.slow
def test_the_joint_kind_model_fits_and_its_readings_run() -> None:
    """The joint model of the kind converges at the animal on a small
    synthetic cohort, with every term; the readings of the question terms
    run on it (simulation; nothing planted)."""
    fit = _converged(
        ek.fit_event_kind(
            _covariate_cohort(n_visits=80), model="joint", settings=ANIMAL_FIT
        )
    )
    (record,) = fit.records
    assert record.likelihood == "bernoulli"
    assert record.model_settings["terms"] == list(vr.MODELS["joint"].terms)
    assert not record.model_settings["terms_left_out"]
    assert set(vr.curve_terms(vr.model_terms("joint", ANIMAL_FIT))) <= set(
        record.log_penalty
    )
    assert record.cohort_counts["neutral_filled"]
    assert len(lag_curves(fit, seed=0)) == len(vr.LAGS)
    rule = count_effect_curves(fit, vr.SINCE_RULE_CHANGE, seed=0)
    assert np.isfinite(rule["estimate"]).all() and np.isfinite(rule["level"]).all()
    assert np.isfinite(unit_estimands(fit)["estimate"]).all()


# --- Agreement with mgcv ------------------------------------------------------------

#: mgcv's fit of :func:`mgcv_unit` (``gam(is_swr ~ ..., family = binomial,
#: method = "REML")``, R 4.5.3, mgcv 1.9-4, the ``csr-mgcv`` environment),
#: written by ``.claude/research/2026-11-20-regression-prototypes/rate_event_kind/
#: compare_kind_to_mgcv.py``.
MGCV = Path(__file__).parent / "data" / "mgcv_event_kind.json"

#: The model of the comparison: B6 without the reward-effect curve, whose
#: constraint (zero where ``rew`` is 0, summing to zero over the rows where it
#: is 1) mgcv has no plain form for. Every other kind of term of the series is
#: in it: the baselines, two clock curves, a weakly penalized 0/1 slope and
#: the two history sums held at zero at 5 s.
MGCV_MODEL = vr.SeriesModel(
    "mgcv check",
    "base",
    "",
    (
        "session",
        "s(t_arr)",
        "rew",
        "s(t_leave)",
        "s(lag, by = H_self)",
        "s(lag, by = H_other)",
    ),
    None,
)


def mgcv_unit() -> dict[tuple, vr.CohortRows]:
    """One synthetic unit (one animal, two days) for the mgcv comparison."""
    planted = Planted(
        log_rate={"SWR": np.log(0.8), "No SWR": np.log(0.6)},
        self_kernel={"SWR": _dip},
        cross_kernel={"SWR": _excitation},
    )
    sessions = _sessions(
        planted, {"SWR": 0.7, "No SWR": -0.3}, seed=9, n_visits=100, gap_s=(5.0, 15.0)
    )
    return _kind_cohort(sessions)


@pytest.mark.slow
def test_the_kind_model_matches_mgcv() -> None:
    """Outside check, on one synthetic unit (1,019 events): the shared
    fitter's REML fit of the kind model and mgcv's give the same edf of each
    curve (to 1e-3), the same ``rew`` coefficient and standard error (to
    1e-5), and the same history curves and standard errors on their grid (to
    1e-5 and 1e-4 relative). When the fixture was made the differences were
    at most 3e-5 (an edf), 6e-7 (the standard error of ``rew``) and 1.2e-7
    (a curve). REML makes the arrival curve a straight line on the log axis
    there (edf 1; mgcv warns that its outer iteration did not converge as its
    penalty grows without bound, and records ``converged`` false)."""
    reference = json.loads(MGCV.read_text())
    fit = _converged(
        ek.fit_event_kind(mgcv_unit(), model=MGCV_MODEL, settings=ANIMAL_FIT)
    )
    (record,) = fit.records
    assert record.n_rows == reference["n_rows"]
    assert record.cohort_counts["starts_swr"] == reference["y_sum"]
    for term, edf in reference["edf"].items():
        assert record.edf[term] == pytest.approx(edf, abs=1e-3), term
    j = record.coef_names.index(vr.REWARD)
    assert record.coef[j] == pytest.approx(reference["coef_rew"], abs=1e-5)
    assert np.sqrt(record.vcov[j][j]) == pytest.approx(reference["se_rew"], abs=1e-5)
    history = history_curves(fit, seed=0)
    for term in (vr.HISTORY_SELF_TERM, vr.HISTORY_OTHER_TERM):
        mine = history[history["term"] == term]
        np.testing.assert_allclose(mine["lag_s"], reference["history"][term]["grid"])
        np.testing.assert_allclose(
            mine["estimate"], reference["history"][term]["curve"], atol=1e-5
        )
        np.testing.assert_allclose(
            mine["se"], reference["history"][term]["se"], rtol=1e-4
        )
