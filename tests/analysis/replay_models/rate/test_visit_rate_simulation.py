"""The visit rate series' scenario list of step B2 (``rate/visit_rate_simulation.py``).

The quick configuration (a synthetic cohort of 5 animals of 2 sessions, 2 data
sets) runs through the engine; one test plants a coefficient inside the model
on a larger synthetic cohort. Every number here is a simulation number.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.regression import simulation as engine
from continuum_swr_replay.analysis.regression.sessions import PENALTY_RULES
from continuum_swr_replay.analysis.regression.simulation import (
    InsideScenario,
    OutsideScenario,
    Simulation,
)
from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr
from continuum_swr_replay.analysis.replay_models.rate import (
    visit_rate_scenarios as sc,
)
from continuum_swr_replay.analysis.replay_models.rate import (
    visit_rate_simulation as vs,
)

COEF = sc.ESTIMAND


@pytest.fixture(scope="module")
def quick() -> Simulation:
    return vs.simulation(True, 1)


@pytest.fixture(scope="module")
def quick_result(quick):
    return engine.run(quick)


def test_the_quick_list_runs_through_the_engine(quick, quick_result) -> None:
    """Every scenario of the kind, every model and estimand has a row; the
    every fit converged and every unit has a value."""
    summary = quick_result.summary
    assert list(dict.fromkeys(summary["scenario"])) == list(vs.SCENARIOS["SWR"])
    assert set(summary["model"]) == {"session_sd2"}
    assert set(summary["estimand"]) == {COEF}
    assert (summary["share_not_converged"] == 0.0).all()
    # A unit without a value here lacks only the fitter's support of a term.
    assert (summary["share_without_value"] == summary["without_value_support"]).all()
    assert (summary["n_data_sets_with_estimate"] == 2).all()
    table = vs.table(quick_result, quick)
    assert {"kind", "series_model", "prior_sd"} <= set(table.columns)
    assert (table["series_model"] == "B2").all()
    assert quick.attrs["penalty_rule"] == {"session": "held from the animal's fit"}
    assert all(m.unit_design is not None for m in quick.models)
    assert quick.attrs["axis_constant_s"] == vr.AXIS_CONSTANT_S
    assert all(m.reml_terms == (vr.ARRIVAL_TERM,) for m in quick.models)


def test_the_same_seed_gives_the_same_table(quick, quick_result) -> None:
    """A second run of one scenario gives its rows of the run of every
    scenario: the same seed, the same data sets."""
    again = engine.run(quick, scenarios=["constant_ratio"]).summary
    first = quick_result.summary.query("scenario == 'constant_ratio'")
    pd.testing.assert_frame_equal(
        again.reset_index(drop=True), first.reset_index(drop=True)
    )


def test_the_planted_values(quick) -> None:
    """A constant ratio is the truth of the coefficient (the quick clocks
    have a flat leaving curve); the differing ratios' truth is the reduction
    of the sessions' own ratios."""
    truths = quick.attrs["truths"]
    log_ratio = vs.LOG_RATIO["SWR"]
    for name, value in (("constant_ratio", log_ratio), ("no_effect", 0.0)):
        assert truths[name] == pytest.approx({COEF: value})
    keys = pd.DataFrame(
        list(quick.sessions), columns=["animal", "session_date", "epoch"]
    )
    ratios = sc.session_log_ratios(
        keys, mean=log_ratio, animal_sd=0.2, session_sd=0.3, seed=vs.DIFFERING_SEED
    )
    per_animal = pd.Series(ratios).groupby(level=0).mean()
    assert truths["differing_ratio"][COEF] == pytest.approx(per_animal.mean())


def test_a_planted_coefficient_inside_the_model_is_recovered() -> None:
    """Ten synthetic sessions of 80 visits and about 2,000 events each, the
    rate flat on the clocks and 0.6 higher where ``rew`` is 1, planted on
    the session-level model's design: the coefficient of the session-level
    model is within 3 standard errors of 0.6 over four data sets (a
    simulation tolerance)."""
    sessions = {}
    for a in range(5):
        for e in range(2):
            key = (f"animal{a}", f"2026{e + 1:04d}", "02_r1")
            rows = vs.synthetic_visit_rows(
                key, n_visits=80, seed=100 + 2 * a + e, length_s=(1.5, 12.0)
            )
            sessions[key] = vr.model_rows(rows, vs.MODEL, vr.VisitRateSettings())[0]
    pooled = pd.concat(sessions.values(), ignore_index=True)
    config = vs.Config(prior_sds=(2.0,), fit_by=("session",))
    models = vs._models(pooled, config)
    seconds = np.mean([rows[vr.EXPOSURE].sum() for rows in sessions.values()])
    inside = InsideScenario(
        "inside", {"(Intercept)": float(np.log(2000.0 / seconds)), vr.REWARD: 0.6}
    )
    outside = OutsideScenario("outside", _constant, planted={COEF: 0.6})
    result = engine.run(Simulation(models, sessions, [inside, outside], 4, 200, 3))
    table = result.summary.set_index(["scenario", "model", "estimand"])
    for row in (
        table.loc[("inside", "session_sd2", COEF)],
        table.loc[("outside", "session_sd2", COEF)],
    ):
        assert row["planted"] == pytest.approx(0.6)
        assert abs(row["bias"]) < 3 * row["sd"] / 2 + 0.01


def _constant(sessions, rng):
    """About 2,000 events a session, flat on the clocks, 0.6 higher after a
    reward."""
    out = {}
    for key, rows in sessions.items():
        log_rate = 0.6 * rows[vr.REWARD].to_numpy()
        mean = rows[vr.EXPOSURE].to_numpy() * np.exp(log_rate)
        out[key] = mean * 2000.0 / mean.sum()
    return out


def test_sessions_spread_over_each_animal() -> None:
    keys = [("a", f"{d}", "02_r1") for d in range(10)] + [("b", "1", "02_r1")]
    picked = vs.spread_sessions(keys, 3)
    assert picked == [
        ("a", "0", "02_r1"),
        ("a", "4", "02_r1"),
        ("a", "9", "02_r1"),
        ("b", "1", "02_r1"),
    ]


def test_a_smoothed_curve_follows_its_bins() -> None:
    """Binned counts from a known log rate: the smoothed curve (on the log
    axis) is within 0.1 of it on the grid's interior (a simulation
    tolerance)."""
    rng = np.random.default_rng(0)
    x = np.arange(0.125, 10.0, 0.25)
    truth = np.log(0.5) + np.log(4.0) * (1 - np.exp(-x / 1.5))
    at_risk = np.full(x.size, 2000.0)
    starts = rng.poisson(at_risk * np.exp(truth)).astype(float)
    curve = vs.smoothed_log_rate(starts, at_risk, x, 0.0, 10.0, 23, 0.0)
    inner = (x > 0.5) & (x < 9.5)
    assert np.max(np.abs(curve(x[inner]) - truth[inner])) < 0.1


def _stored_curves(rng) -> tuple[pd.DataFrame, dict]:
    """A hand-made table of the stored model-free curves
    (``describe_visit_clocks.py``): two animals, each kind and clock in bins
    of 0.1 s, the starts drawn from a known log rate per clock (SWR: a rise
    after arrival and a drop before leaving; No SWR: flat)."""
    truth = {
        vr.ARRIVAL: lambda x: np.log(0.5) + np.log(3.0) * (1 - np.exp(-x / 1.0)),
        vr.LEAVING: lambda x: np.log(0.8) - 0.7 * np.exp(-x / 0.5),
    }
    parts = []
    for animal in ("rat", "mouse"):
        for kind in ("SWR", "No SWR"):
            for clock, (lo, hi, _) in vr.CLOCK_BASES.items():
                start = np.arange(lo, hi - 1e-9, 0.1)
                end = start + 0.1
                at_risk = np.full(start.size, 1500.0)
                log_rate = truth[clock](start + 0.05) if kind == "SWR" else 0.0
                parts.append(
                    pd.DataFrame(
                        {
                            "animal": animal,
                            "kind": kind,
                            "clock": clock,
                            "clock_bin_start_s": start,
                            "clock_bin_end_s": end,
                            "n_starts": rng.poisson(at_risk * np.exp(log_rate)),
                            "at_risk_s": at_risk,
                        }
                    )
                )
    return pd.concat(parts, ignore_index=True), truth


def test_the_shaped_clocks_follow_the_stored_curves_of_their_kind() -> None:
    """``shaped_clocks`` on a hand-made table of stored curves: each clock's
    curve is the smoothed log rate of the kind's starts and at-risk seconds
    summed over the animals (within 0.1 of the planted log rate inside the
    range, flat beyond it); the other kind's rows do not enter it; and the
    animals are pooled (the curve of one table that holds the sums is the
    same). The curves are log rates, not centered (the docstring says
    centered; the simulation rescales each session to its total of events,
    so a constant does not matter there)."""
    curves, truth = _stored_curves(np.random.default_rng(4))
    clocks = vs.shaped_clocks("SWR", curves)
    for clock, curve in ((vr.ARRIVAL, clocks.arrival), (vr.LEAVING, clocks.leaving)):
        lo, hi, _ = vr.CLOCK_BASES[clock]
        x = np.linspace(lo + 0.2, hi - 0.2, 25)
        assert np.max(np.abs(curve(x) - truth[clock](x))) < 0.1, clock
        assert curve(hi + 5.0) == curve(hi)
    # the other kind's rows are not read: drop them, or change them
    other = curves["kind"] == "No SWR"
    for table in (
        curves[~other],
        curves.assign(n_starts=np.where(other, 0, curves["n_starts"])),
    ):
        again = vs.shaped_clocks("SWR", table)
        x = np.linspace(0.0, 3.0, 31)
        np.testing.assert_allclose(again.arrival(x), clocks.arrival(x), atol=1e-10)
        np.testing.assert_allclose(again.leaving(x), clocks.leaving(x), atol=1e-10)
    # the animals are summed
    summed = curves.groupby(
        ["kind", "clock", "clock_bin_start_s", "clock_bin_end_s"], as_index=False
    )[["n_starts", "at_risk_s"]].sum()
    pooled = vs.shaped_clocks("SWR", summed)
    x = np.linspace(0.0, 3.0, 31)
    np.testing.assert_allclose(pooled.arrival(x), clocks.arrival(x), atol=1e-10)
    flat = vs.shaped_clocks("No SWR", curves)
    assert np.ptp(flat.arrival(np.linspace(0.2, 19.8, 25))) < 0.1


@pytest.mark.real_data
def test_the_real_cohort_reads_the_canonical_tables() -> None:
    """One session of each animal of the canonical tables (covariates and
    design counts only): every session's rows are the kind's cohort rows, the
    record holds the tables' hashes and the counts of the rows, and B2 fits
    each animal on a synthetic response drawn on those rows (no real count
    is read into a fit)."""
    cohort, record = vs.real_cohort("SWR", sessions_per_animal=1)
    animals = {key[0] for key in cohort}
    assert len(cohort) == len(animals) == record["n_sessions"] >= 2
    assert record["sessions"] == ["/".join(key) for key in cohort]
    assert set(record["tables"]) == {"stop_table", "event_table"}
    assert all(len(h) == 64 for h in record["tables"].values())
    assert record["n_rows"] == sum(len(c.rows) for c in cohort.values())
    assert all(c.kind == "SWR" and len(c.rows) > 0 for c in cohort.values())
    rng = np.random.default_rng(0)
    drawn = {
        key: vr.CohortRows(
            c.kind,
            c.rows.assign(
                count=rng.poisson(0.5 * c.rows[vr.EXPOSURE].to_numpy()).astype(float)
            ),
            c.counts,
        )
        for key, c in cohort.items()
    }
    fit = vr.fit_visit_rate(
        drawn, model="B2", kind="SWR", settings=vr.VisitRateSettings(fit_by="animal")
    )
    assert len(fit.records) == len(animals)
    assert all(r.status == "converged" and not r.no_fit for r in fit.records)


def test_the_rate_table_truth_is_flagged_as_read_from_the_real_counts(
    quick, quick_result
) -> None:
    """The rate table's planted values are a projection of a tabulation of the
    rows' counts (the real counts on the real cohort): its rows of the table
    carry ``truth_from_real_counts`` and the run's ``attrs`` say so; no other
    scenario's do."""
    table = vs.table(quick_result, quick)
    flagged = table.groupby("scenario")["truth_from_real_counts"].agg(["all", "any"])
    assert flagged.loc["rate_table"].all()
    assert not flagged.drop(index="rate_table")["any"].any()
    assert list(quick.attrs["truth_from_real_counts"]["scenarios"]) == ["rate_table"]


#: A small cohort of two sessions a day, for the units.
SMALL = (3, 2, 2, 30, 120.0, (0.5, 12.0), (1.0, 12.0))


@pytest.fixture(scope="module")
def at_every_unit() -> Simulation:
    return vs.simulation(
        False,
        1,
        {"synthetic": SMALL, "n_data_sets": 2, "n_draws": 50, "prior_sds": (2.0,)},
    )


def test_models_at_each_unit_on_the_same_draws(at_every_unit) -> None:
    """One model per unit (session, day, animal), named for it, of one
    design; the engine fits each on the same data sets, and each unit's rows
    are its fits."""
    models = at_every_unit.models
    assert [m.name for m in models] == ["session_sd2", "day_sd2", "animal_sd2"]
    assert [m.fit_by for m in models] == ["session", "day", "animal"]
    assert len({m.design.coef_names for m in models}) == 1
    result = engine.run(at_every_unit, scenarios=["constant_ratio"])
    units = result.sessions.groupby("model")["fit_by"].agg(["first", "size"])
    n_estimands = len(models[0].estimands)
    assert units.loc["session_sd2", "size"] == 12 * 2 * n_estimands
    assert units.loc["day_sd2", "size"] == 6 * 2 * n_estimands
    assert units.loc["animal_sd2", "size"] == 3 * 2 * n_estimands
    summary = result.summary.set_index(["model", "estimand"])
    assert summary.loc[("animal_sd2", COEF), "planted"] == pytest.approx(
        vs.LOG_RATIO["SWR"]
    )
    assert np.isfinite(summary.loc[("animal_sd2", COEF), "planted_unit"])


def test_the_run_fits_b2(at_every_unit) -> None:
    """The run is of B2 at each unit, its one estimand the coefficient of
    ``rew``, planted from the coefficient's projection; the scenarios with no
    meaning for B2 are not in the list."""
    run = at_every_unit
    assert {tuple(m.estimands) for m in run.models} == {(COEF,)}
    constant = run.scenarios[vs.SCENARIOS["SWR"].index("constant_ratio")]
    model = run.models[0]
    assert engine.planted_value(constant, model, COEF) == pytest.approx(
        vs.LOG_RATIO["SWR"]
    )
    assert run.attrs["series_model"] == "B2" == vs.MODEL
    for kind in ("SWR", "No SWR"):
        assert not set(vs.SCENARIOS[kind]) & {
            "later_onset",
            "drop_before_leaving",
            "drop_before_small_movements",
        }


@pytest.mark.parametrize("fit_by", ["animal", "day", "session"])
def test_the_engine_fits_each_unit_as_the_real_fit_does(fit_by) -> None:
    """At every unit, the engine fits each unit with its own design and the
    real penalty rule (REML at the animal; at a day or a session, the
    penalties the animal's fit of the same data chose, held), so its records
    equal the real fit's (``visit_rate.fit_visit_rate``) on the same rows and
    counts: coefficients and penalties, with how each was set."""
    cohort = vs._synthetic_cohort("SWR", SMALL)
    config = vs.Config(prior_sds=(2.0,), fit_by=(fit_by,))
    sessions = {
        key: vr.model_rows(rows.rows, vs.MODEL, vr.VisitRateSettings())[0]
        for key, rows in cohort.items()
    }
    pooled = pd.concat(sessions.values(), ignore_index=True)
    (model,) = vs._models(pooled, config)
    engine_records = engine.fit_model(model, sessions, kind="SWR")
    real = vr.fit_visit_rate(
        cohort,
        model=vs.MODEL,
        kind="SWR",
        settings=vr.VisitRateSettings(fit_by=fit_by),
    )
    assert len(engine_records) == len(real.records)
    for a, b in zip(engine_records, real.records, strict=True):
        assert a.unit_key == b.unit_key
        np.testing.assert_allclose(a.coef, b.coef, rtol=0, atol=1e-10)
        assert a.log_penalty[vr.ARRIVAL_TERM] == b.log_penalty[vr.ARRIVAL_TERM]
        assert a.log_penalty[vr.ARRIVAL_TERM]["set"] == PENALTY_RULES[fit_by]
