"""The visit rate series' curves and values (``rate/summaries.py``).

Every fitted number here is a simulation number (synthetic rows, planted
counts).
"""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.regression.bands import across_session_band
from continuum_swr_replay.analysis.regression.contrasts import (
    coefficient_contrast,
    evaluate_contrast,
)
from continuum_swr_replay.analysis.regression.design import (
    build_design,
)
from continuum_swr_replay.analysis.regression.newton import CONVERGED
from continuum_swr_replay.analysis.regression.sessions import NOT_FITTED
from continuum_swr_replay.analysis.regression.units import unit_summary
from continuum_swr_replay.analysis.replay_models import series_readings as sr
from continuum_swr_replay.analysis.replay_models.declared_tests import DIFFERENCE
from continuum_swr_replay.analysis.replay_models.rate import fit as rate_fit
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.analysis.replay_models.rate import readings as rate_readings
from continuum_swr_replay.analysis.replay_models.rate import (
    summaries as vst,
)
from continuum_swr_replay.analysis.replay_models.rate.summaries import (
    REWARD_ESTIMAND,
    axis_count_table,
    clock_curves,
    curve_over_animals,
    lag_curves,
    reward_effect_curves,
    settings_id,
    spread_over_days,
    summarize_estimands,
    unit_estimands,
)
from continuum_swr_replay.analysis.shared_statistics import estimand_summary
from tests.support import _visit_rate_cohorts as cohorts
from tests.support._visit_rate_cohorts import planted_cohort

#: This file's clocks: a slow rise after arrival and a drop before leaving.
RISE_CLOCKS = cohorts.PlantedClocks(
    arrival=lambda s: 1.5 * (1.0 - np.exp(-np.asarray(s) / 1.5)),
    leaving=lambda u: -1.0 * np.exp(-np.asarray(u) / 0.3),
)
SETTINGS = rate_models.VisitRateSettings(fit_by="session")
COEF = REWARD_ESTIMAND

#: The reason a hand-made unit without a value gives.
HAND_REASON = rate_models.no_value(rate_models.FIT_NOT_KEPT, "a hand-made unit")


def _with_reasons(table: pd.DataFrame) -> pd.DataFrame:
    """A hand-made table with ``why_no_value``: :data:`HAND_REASON` where
    the estimate is not finite, empty where it is."""
    finite = np.isfinite(table["estimate"].to_numpy(dtype=float))
    return table.assign(why_no_value=np.where(finite, "", HAND_REASON))


@pytest.fixture
def cohort(make_visit_rows, cohort_of):
    """Three sessions with counts from a constant ratio of 1.3 (3000 expected
    events each), and a fourth
    with no event (0.1 s bins)."""
    keys = [(f"rat{i}", "20200101", "02_r1") for i in range(3)]
    out = planted_cohort(
        keys,
        n_visits=40,
        total=3000,
        seed=5,
        rows_seed=60,
        clocks=RISE_CLOCKS,
        log_ratio=np.log(1.3),
        length_s=(1.5, 12.0),
        bin_s=0.1,
    )
    key = ("rat0", "20200102", "02_r1")
    out[key] = cohort_of(make_visit_rows(key, n_visits=20, seed=70, bin_s=0.1), "SWR")
    return out


def test_the_value_is_the_coefficient_of_rew(cohort) -> None:
    """B2's value in each unit is its coefficient of ``rew``, with the
    variance ``c' V c``; the session without an event has no fit and no
    value. B1 has no such value."""
    fit = rate_fit.fit_visit_rate(cohort, model="B2", kind="SWR", settings=SETTINGS)
    values = unit_estimands(fit).set_index(["animal", "session_date"])
    assert set(values["estimand_id"]) == {COEF} and set(values["model"]) == {"B2"}
    for record in fit.records:
        at = (record.animal, record.session_date)
        if record.status != CONVERGED:
            assert record.no_fit == "no_events"
            assert np.isnan(values.loc[at, "estimate"])
            continue
        j = record.coef_names.index(rate_models.REWARD)
        assert values.loc[at, "estimate"] == pytest.approx(record.coef[j], rel=1e-12)
        assert values.loc[at, "variance"] == pytest.approx(record.vcov[j][j])
    assert sum(r.status == CONVERGED for r in fit.records) == 3
    b1 = rate_fit.fit_visit_rate(cohort, model="B1", kind="SWR", settings=SETTINGS)
    with pytest.raises(ValueError, match="no coefficient of rew"):
        unit_estimands(b1)


def _values(kind: str, seed: int) -> pd.DataFrame:
    """Hand-made session values: 5 animals, 2 days, 1 or 2 sessions a day."""
    rng = np.random.default_rng(seed)
    rows = []
    for a in range(5):
        for d in range(2):
            for e in range(1 + (a + d) % 2):
                rows.append(
                    {
                        "animal": f"rat{a}",
                        "session_date": f"2020010{d}",
                        "epoch": f"0{2 * e + 2}_r{e + 1}",
                        "fit_by": "session",
                        "kind": kind,
                        "model": "B2",
                        "estimand_id": COEF,
                        "scale": "per_bin_sd",
                        "estimate": rng.normal(0.3, 0.2),
                        "variance": 0.01,
                        "se": 0.1,
                        "settings": "same",
                    }
                )
    return _with_reasons(pd.DataFrame(rows))


def test_difference_between_kinds() -> None:
    """Each kind is ``estimand_summary`` of its session values; the
    difference is ``estimand_summary`` of the per-session differences,
    over the sessions where both kinds have a value."""
    swr, no_swr = _values("SWR", 0), _values("No SWR", 1)
    no_swr.loc[0, "estimate"] = np.nan  # one session without a No SWR value
    no_swr = _with_reasons(no_swr)
    summary = summarize_estimands(
        pd.concat([swr, no_swr], ignore_index=True), n_draws=200, seed=3
    ).set_index(["estimand_id", "tested"])
    assert len(summary) == 3
    keys = ["animal", "session_date", "epoch"]
    a = swr.set_index(keys)["estimate"]
    b = no_swr.set_index(keys)["estimate"]
    for tested, values in (("SWR", a), ("No SWR", b), (DIFFERENCE, a - b)):
        values = values.reset_index()
        expected = estimand_summary(
            values["estimate"],
            values["animal"],
            values["session_date"],
            values["epoch"],
            n_draws=200,
            seed=3,
        )
        got = summary.loc[(COEF, tested)]
        for name, value in expected.items():
            assert got[name] == pytest.approx(value), (tested, name)
    assert summary.loc[(COEF, DIFFERENCE), "n_sessions"] == len(a) - 1
    assert summary.loc[(COEF, DIFFERENCE), "n_units_without_value"] == 1
    assert "min_visits" not in summary.columns
    with pytest.raises(ValueError, match="No SWR"):
        summarize_estimands(swr, n_draws=10, seed=0)


def test_the_lag_curve_rows_by_hand(make_visit_rows) -> None:
    """The reward-history curve at lag ``l`` reads the lag functional's basis
    at ``log l`` and nothing else (the term of Q-history, on B4's design);
    ``lag_curves`` refuses a model without the term."""
    rows = make_visit_rows(("rat", "20200101", "02_r1"), n_visits=30, seed=2)
    rows = rate_fit.model_rows(rows, "B4", SETTINGS)[0]
    terms = rate_models.terms_of(
        (*rate_models.MODELS["B4"].terms, "s(log(lag), by = R_past)"), SETTINGS
    )
    design = build_design(terms, rows, intercept=True, baseline=rate_models.BASELINE)
    C = sr.lag_curve_rows(
        design,
        rate_models.LAG_TERM,
        rate_models.PAST_OUTCOME_COLUMNS,
        rate_readings.probe,
    )
    columns = design.by_name[rate_models.LAG_TERM].columns
    assert C.shape == (len(rate_models.LAGS), len(design.coef_names))
    assert not np.delete(C, columns, axis=1).any()
    basis = design.basis_record()[rate_models.LAG_TERM]
    from continuum_swr_replay.analysis.regression.pspline import PSplineBasis

    lo, hi = basis["range"]
    expected = PSplineBasis(lo, hi, rate_models.LAG_N_BASIS).design(
        np.log(rate_models.LAGS)
    )
    np.testing.assert_allclose(C[:, columns], expected)


def test_a_curve_a_model_lacks_is_refused(cohort) -> None:
    """The reward effect is read from B3 on, the lag curve from a model with
    the reward history; B2 has neither."""
    fit = rate_fit.fit_visit_rate(cohort, model="B2", kind="SWR", settings=SETTINGS)
    with pytest.raises(ValueError, match="has no"):
        reward_effect_curves(fit, seed=0)
    with pytest.raises(ValueError, match="has no"):
        lag_curves(fit, seed=0)
    assert set(clock_curves(fit, seed=0)["term"]) == {rate_models.ARRIVAL_TERM}


def _two_days() -> dict:
    """Two animals of two days, each day two sessions, counts from a constant
    ratio of 1.3."""
    keys = [
        (f"rat{a}", f"2020010{d}", epoch)
        for a in range(2)
        for d in range(2)
        for epoch in ("02_r1", "04_r2")
    ]
    return planted_cohort(
        keys,
        n_visits=30,
        total=400,
        seed=9,
        rows_seed=90,
        clocks=RISE_CLOCKS,
        log_ratio=np.log(1.3),
        length_s=(1.5, 12.0),
        bin_s=0.1,
    )


@pytest.mark.parametrize(
    ("fit_by", "n_units"), [("session", 8), ("day", 4), ("animal", 2)]
)
def test_unit_estimands_at_each_unit(fit_by, n_units) -> None:
    """One row per unit, keyed by the unit; each value is the contrast mapped
    onto the unit's coefficients by name (the baseline copies are not read);
    the summary is ``unit_summary`` at the unit."""
    cohort = _two_days()
    settings = dataclasses.replace(SETTINGS, fit_by=fit_by)
    fit = rate_fit.fit_visit_rate(cohort, model="B2", kind="SWR", settings=settings)
    values = unit_estimands(fit)
    assert len(values) == n_units
    assert (values["fit_by"] == fit_by).all()
    record = fit.records[-1]
    design = fit.design_of(record)
    contrast = coefficient_contrast(design.coef_names, (rate_models.REWARD,))
    got = values[
        (values["animal"] == record.animal)
        & (values["session_date"] == record.session_date)
        & (values["epoch"] == record.epoch)
    ].set_index("estimand_id")
    on_fit = design.contrast_on(contrast, record.coef_names)
    expected = evaluate_contrast(
        on_fit, np.asarray(record.coef), np.asarray(record.vcov)
    )
    assert got.loc[COEF, "estimate"] == pytest.approx(expected.estimate, rel=1e-10)
    both = pd.concat(
        [values, values.assign(kind="No SWR", estimate=values["estimate"] - 0.1)]
    )
    summary = summarize_estimands(both, n_draws=100, seed=1).set_index(
        ["estimand_id", "tested"]
    )
    assert (summary["fit_by"] == fit_by).all()
    columns = {"session": [0, 1, 2], "day": [0, 1], "animal": [0]}[fit_by]
    keys = values.iloc[:, columns]
    index = (
        pd.Index(keys.iloc[:, 0].to_numpy(), name="animal")
        if fit_by == "animal"
        else pd.MultiIndex.from_frame(keys)
    )
    expected = unit_summary(
        pd.Series(values["estimate"].to_numpy(), index=index),
        fit_by,
        n_draws=100,
        seed=1,
    )
    assert summary.loc[(COEF, "SWR"), "estimate"] == pytest.approx(expected["estimate"])
    assert summary.loc[(COEF, DIFFERENCE), "estimate"] == pytest.approx(0.1)


def test_values_of_mixed_units_are_refused() -> None:
    """Records of a day and of an animal are not reduced together; a fit
    whose records are of another unit than its setting is refused."""
    cohort = _two_days()
    tables = []
    for fit_by in ("day", "animal"):
        settings = dataclasses.replace(SETTINGS, fit_by=fit_by)
        fit = rate_fit.fit_visit_rate(cohort, model="B2", kind="SWR", settings=settings)
        tables.append(unit_estimands(fit))
    mixed = pd.concat(tables)
    mixed = pd.concat([mixed, mixed.assign(kind="No SWR")])
    with pytest.raises(ValueError, match="one unit of the fit"):
        summarize_estimands(mixed, n_draws=10, seed=0)
    relabeled = fit._replace(
        records=[r.__class__(**{**r.__dict__, "fit_by": "day"}) for r in fit.records]
    )
    with pytest.raises(ValueError, match="fit_by"):
        unit_estimands(relabeled)


# --- The counts along each curve's axis --------------------------------------


POINTS, EDGES = rate_models.clock_cells(rate_models.ARRIVAL, SETTINGS)
L_POINTS, L_EDGES = rate_models.clock_cells(rate_models.LEAVING, SETTINGS)


def _hand_rows() -> list[pd.DataFrame]:
    """Two sessions of hand-made rows, each clock value at a grid point (the
    middle of its cell on the log axis) or beyond the range.

    Session 1: visit 1 rewarded, three rows at arrival point 0 (before the
    pump: ``rew`` 0, 0.1 s), point 0 (after it, 0.1 s) and point 3 (after
    it, 0.05 s), all at leaving point 20; visit 2 not rewarded, at arrival
    point 3 (leaving point 5) and at 75 s, beyond the arrival range (leaving
    point 0), 0.1 s each. Session 2: visit 1 (the same id, another visit)
    rewarded after its pump, at arrival point 0 (leaving point 29) and point
    5 (3.5 s before leaving, beyond the range), 0.1 s each. Lag 1 of the
    reward history: +1/2 on session 1's rewarded rows, -1/2 on its other
    rows, 0 (unknown) in session 2; lags 2 to 10 are +1/2. The visit index
    is 5 in session 1 and 12 in session 2."""
    columns = [
        rate_models.UNIT,
        rate_models.ARRIVAL,
        rate_models.LEAVING,
        rate_models.REWARD,
        rate_models.VISIT_REWARDED,
        rate_models.EXPOSURE,
    ]
    first = pd.DataFrame(
        [
            (1, POINTS[0], L_POINTS[20], 0.0, 1.0, 0.1),
            (1, POINTS[0], L_POINTS[20], 1.0, 1.0, 0.1),
            (1, POINTS[3], L_POINTS[20], 1.0, 1.0, 0.05),
            (2, POINTS[3], L_POINTS[5], 0.0, 0.0, 0.1),
            (2, 75.0, L_POINTS[0], 0.0, 0.0, 0.1),
        ],
        columns=columns,
    )
    second = pd.DataFrame(
        [
            (1, POINTS[0], L_POINTS[29], 1.0, 1.0, 0.1),
            (1, POINTS[5], 3.5, 1.0, 1.0, 0.1),
        ],
        columns=columns,
    )
    first[rate_models.PAST_OUTCOME_COLUMNS[0]] = first[rate_models.VISIT_REWARDED] - 0.5
    second[rate_models.PAST_OUTCOME_COLUMNS[0]] = 0.0
    for rows, trial in ((first, 5.0), (second, 12.0)):
        for column in rate_models.PAST_OUTCOME_COLUMNS[1:]:
            rows[column] = 0.5
        rows[rate_models.TRIAL] = trial
    return [first, second]


def _at(counted: dict, j: int, states=rate_models.STATES) -> dict[str, float]:
    """Each state's visits and at-risk s at grid point ``j``."""
    return {
        f"{name}_{measure}": counted[measure][name][j]
        for name in states
        for measure in ("visits", "at_risk_s")
    }


def _hand(states=rate_models.STATES, **cells) -> dict:
    """The hand counts of one point, as :func:`_at` gives them: state ->
    (visits, at-risk s); zero for a state not given."""
    out = {}
    for name in states:
        visits, seconds = cells.get(name, (0, 0.0))
        out[f"{name}_visits"], out[f"{name}_at_risk_s"] = visits, seconds
    return out


def test_counts_along_the_axis_by_hand() -> None:
    """The counts of :func:`_hand_rows`, worked by hand: a point holds the
    rows of its cell (the last cell also those beyond the range), in three
    states (an omission visit, a rewarded visit before its pump, after it);
    a visit is counted in each session apart; the reward history's lag axis
    counts each lag's outcome (an omission, a reward, unknown); the drift's
    axis the visit index. Every other point is zero. The points are the
    cells' middles on the log axis, none at 0. A model has the axes of its
    curves."""
    counts = rate_fit.axis_counts(
        _hand_rows(), rate_models.on_b4("Q-history"), SETTINGS
    )
    assert set(counts) == {
        rate_models.ARRIVAL,
        rate_models.LEAVING,
        rate_models.LAG_TERM,
    }
    arrival = counts[rate_models.ARRIVAL]
    assert arrival["grid"] == POINTS.tolist() and arrival["edges"] == EDGES.tolist()
    expected = {
        0: {"rewarded_before_pump": (1, 0.1), "rewarded_after_pump": (2, 0.2)},
        3: {"rewarded_after_pump": (1, 0.05), "omission": (1, 0.1)},
        5: {"rewarded_after_pump": (1, 0.1)},
        POINTS.size - 1: {"omission": (1, 0.1)},
    }
    for j in range(POINTS.size):
        assert _at(arrival, j) == pytest.approx(_hand(**expected.get(j, {}))), j
    assert sum(arrival["bins"]["rewarded_after_pump"]) == 4
    leaving = counts[rate_models.LEAVING]
    expected = {
        0: {"omission": (1, 0.1)},
        5: {"omission": (1, 0.1)},
        20: {"rewarded_before_pump": (1, 0.1), "rewarded_after_pump": (1, 0.15)},
        29: {"rewarded_after_pump": (1, 0.2)},
    }
    for j in range(L_POINTS.size):
        assert _at(leaving, j) == pytest.approx(_hand(**expected.get(j, {}))), j
    lags = counts[rate_models.LAG_TERM]
    assert lags["grid"] == list(rate_models.LAGS)
    past = ("omission", "rewarded", "unknown")
    assert _at(lags, 0, past) == pytest.approx(
        {
            "omission_visits": 1,
            "omission_at_risk_s": 0.2,
            "rewarded_visits": 1,
            "rewarded_at_risk_s": 0.25,
            "unknown_visits": 1,
            "unknown_at_risk_s": 0.2,
        }
    )
    assert _at(lags, 1, past) == pytest.approx(
        {
            "omission_visits": 0,
            "omission_at_risk_s": 0.0,
            "rewarded_visits": 3,
            "rewarded_at_risk_s": 0.65,
            "unknown_visits": 0,
            "unknown_at_risk_s": 0.0,
        }
    )
    drift = rate_fit.axis_counts(_hand_rows(), rate_models.on_b4("Q-drift"), SETTINGS)[
        rate_models.TRIAL
    ]
    assert drift["grid"] == rate_models.drift_grid().tolist()
    assert drift["visits"]["omission"][0] == 1
    assert drift["at_risk_s"]["rewarded_after_pump"][1] == pytest.approx(0.2)
    assert set(rate_fit.axis_counts(_hand_rows(), "B4", SETTINGS)) == {
        rate_models.ARRIVAL,
        rate_models.LEAVING,
    }
    assert set(rate_fit.axis_counts(_hand_rows(), "B3", SETTINGS)) == {
        rate_models.ARRIVAL
    }
    assert rate_fit.axis_counts(_hand_rows(), "B0", SETTINGS) == {}


@pytest.mark.parametrize("bad", [np.nan, 2.0, 0.5])
def test_an_outcome_outside_its_codes_is_refused(bad) -> None:
    """The counts read ``rew`` and the visit's outcome as 0 or 1 (``rew`` 1
    only on a rewarded visit), and a past outcome as +1/2, -1/2 or 0: any
    other value is refused with a clear error."""
    rows = _hand_rows()
    clock = [rows[0].assign(**{rate_models.REWARD: [1.0, 1.0, 1.0, bad, 0.0]}), rows[1]]
    with pytest.raises(ValueError, match="must be 0 or 1"):
        rate_fit.axis_counts(clock, "B4", SETTINGS)
    leak = [rows[0].assign(**{rate_models.REWARD: [1.0, 1.0, 1.0, 1.0, 0.0]}), rows[1]]
    with pytest.raises(ValueError, match="only on"):
        rate_fit.axis_counts(leak, "B4", SETTINGS)
    lag = [rows[0].assign(**{rate_models.PAST_OUTCOME_COLUMNS[4]: bad * 2}), rows[1]]
    rate_fit.axis_counts(lag, "B4", SETTINGS)
    with pytest.raises(ValueError, match="past outcome"):
        rate_fit.axis_counts(lag, rate_models.on_b4("Q-history"), SETTINGS)


def test_the_counts_leave_out_a_session_the_fit_drops(make_visit_rows, cohort_of):
    """A day of two sessions, one with no event: the fit drops that session
    whole (its baseline has no finite maximum: ``n_rows`` 0, its rows in
    ``rows_dropped``), so the counts along the axis are the other session's
    rows alone, the rows the fit used; the ``bins_*`` counts keep both
    sessions."""
    rng = np.random.default_rng(3)
    cohort = {}
    for i, n_visits in enumerate((60, 20)):
        key = ("rat0", "20200101", f"0{2 * i + 2}_r1")
        rows = make_visit_rows(
            key, n_visits=n_visits, seed=40 + i, length_s=(1.5, 10.0), bin_s=0.1
        )
        rows["count"] = (
            rng.poisson(0.6 * rows["exposure"]).astype(float) if i == 0 else 0.0
        )
        cohort[key] = cohort_of(rows, "SWR")
    settings = dataclasses.replace(SETTINGS, fit_by="day")
    fit = rate_fit.fit_visit_rate(cohort, model="B4", kind="SWR", settings=settings)
    (record,) = fit.records
    kept, dropped = cohort.values()
    kept_rows = rate_fit.model_rows(kept.rows, "B4", settings)[0]
    assert [e["n_rows"] for e in record.sessions] == [len(kept_rows), 0]
    assert sum(record.sessions[1]["rows_dropped"].values()) == len(dropped.rows)
    assert record.cohort_counts[rate_models.AXIS_COUNTS] == rate_fit.axis_counts(
        [kept_rows], "B4", settings
    )
    table = axis_count_table(fit)
    for axis in (rate_models.ARRIVAL, rate_models.LEAVING):
        seconds = table.loc[table["axis"] == axis, "at_risk_s"].sum()
        assert seconds == pytest.approx(kept_rows[rate_models.EXPOSURE].sum())
    assert record.cohort_counts["bins_model"] == sum(
        len(c.rows) for c in cohort.values()
    )


def test_the_count_table_is_the_records_counts(cohort) -> None:
    """Each record holds the counts of its unit's rows (``axis_counts`` of
    the sessions with rows in the fit, a session without a kept fit
    included), and the table has one row per unit, axis, point and outcome,
    with the record's numbers."""
    fit = rate_fit.fit_visit_rate(cohort, model="B4", kind="SWR", settings=SETTINGS)
    table = axis_count_table(fit)
    n_points = sum(
        rate_models.clock_grid(c, SETTINGS).size
        for c in (rate_models.ARRIVAL, rate_models.LEAVING)
    )
    assert len(table) == len(fit.records) * n_points * len(rate_models.STATES)
    for record, rows in zip(fit.records, cohort.values(), strict=True):
        assert record.cohort_counts[rate_models.AXIS_COUNTS] == rate_fit.axis_counts(
            [rate_fit.model_rows(rows.rows, "B4", SETTINGS)[0]], "B4", SETTINGS
        )
    record = fit.records[0]
    rows = table[
        (table["animal"] == record.animal)
        & (table["session_date"] == record.session_date)
        & (table["axis"] == rate_models.ARRIVAL)
        & (table["state"] == "rewarded_after_pump")
    ]
    counted = record.cohort_counts[rate_models.AXIS_COUNTS][rate_models.ARRIVAL]
    assert rows["point"].tolist() == counted["grid"]
    assert rows["visits"].tolist() == counted["visits"]["rewarded_after_pump"]
    assert rows["at_risk_s"].tolist() == counted["at_risk_s"]["rewarded_after_pump"]
    seconds = table.groupby(["animal", "session_date", "axis"])["at_risk_s"].sum()
    for (animal, date, _), total in seconds.items():
        key = (animal, date, "02_r1")
        assert total == pytest.approx(cohort[key].rows[rate_models.EXPOSURE].sum())


def test_the_clock_curves_recover_the_planted_shape(cohort) -> None:
    """The planted rise after arrival and drop before leaving: each fitted
    clock curve of B4 has its difference between two times (which does not
    depend on the centering) within three standard errors of the planted
    difference, in every unit with a fit; each estimate lies inside its
    simultaneous band and its pointwise band; the grid of each axis is the
    count table's, and every row joins the counts of both values of
    ``rew``."""
    fit = rate_fit.fit_visit_rate(cohort, model="B4", kind="SWR", settings=SETTINGS)
    curves = clock_curves(fit, seed=0)
    assert set(curves["term"]) == {rate_models.ARRIVAL_TERM, rate_models.LEAVING_TERM}
    fitted = curves.dropna(subset=["estimate"])
    assert len(fitted) and (fitted["low"] <= fitted["estimate"]).all()
    assert (fitted["estimate"] <= fitted["high"]).all()
    assert (fitted["pointwise_low"] < fitted["estimate"]).all()
    assert (
        fitted["pointwise_high"] - fitted["pointwise_low"]
        <= fitted["high"] - fitted["low"] + 1e-12
    ).all()
    planted = {
        rate_models.ARRIVAL: (RISE_CLOCKS.arrival, 0.3, 5.0),
        rate_models.LEAVING: (RISE_CLOCKS.leaving, 0.0, 1.5),
    }
    keys = ["animal", "session_date", "epoch", "term"]
    n_checked = 0
    for (*_, term), curve in fitted.groupby(keys):
        axis = curve["axis"].iloc[0]
        truth, a, b = planted[axis]
        x = curve["point"].to_numpy()
        ia, ib = int(np.argmin(np.abs(x - a))), int(np.argmin(np.abs(x - b)))
        a_row, b_row = curve.iloc[ia], curve.iloc[ib]
        got = b_row["estimate"] - a_row["estimate"]
        se = np.hypot(a_row["se"], b_row["se"])
        want = truth(x[ib]) - truth(x[ia])
        assert abs(got - want) < 3 * se, (term, got)
        n_checked += 1
    assert n_checked == 3 * 2
    counts = axis_count_table(fit)
    for axis in (rate_models.ARRIVAL, rate_models.LEAVING):
        grid = rate_models.clock_grid(axis, SETTINGS).tolist()
        assert sorted(set(curves.loc[curves["axis"] == axis, "point"])) == grid
        assert sorted(set(counts.loc[counts["axis"] == axis, "point"])) == grid
    keys = ["animal", "session_date", "epoch", "axis", "point"]
    assert len(curves.merge(counts, on=keys)) == len(rate_models.STATES) * len(curves)


def test_the_reward_effect_and_its_band(cohort) -> None:
    """B3's reward effect in each unit is ``rew``'s coefficient plus the
    reward-effect curve on the arrival clock's grid (s), inside its
    simultaneous band; with a constant planted ratio it is flat within its
    band; across units it has a band."""
    fit = rate_fit.fit_visit_rate(cohort, model="B3", kind="SWR", settings=SETTINGS)
    curves = reward_effect_curves(fit, seed=0)
    grid = rate_models.clock_grid(rate_models.ARRIVAL, SETTINGS)
    assert len(curves) == len(fit.records) * grid.size
    assert {
        "visits_omission",
        "visits_rewarded_before_pump",
        "visits_rewarded_after_pump",
        "at_risk_s_omission",
        "penalty_set",
        "log_penalty",
        "at_boundary",
    } <= set(curves.columns)
    held = curves.dropna(subset=["estimate"])["penalty_set"]
    assert (held == "held from the animal's fit").all()
    fitted = curves.dropna(subset=["estimate"])
    assert (fitted["low"] <= fitted["estimate"]).all()
    assert (fitted["estimate"] <= fitted["high"]).all()
    record = fit.records[0]
    C = rate_readings.reward_effect_rows(fit.design_of(record), grid, SETTINGS)
    first = curves[
        (curves["animal"] == record.animal)
        & (curves["session_date"] == record.session_date)
    ]["estimate"].to_numpy()
    assert first == pytest.approx(C @ np.asarray(record.coef), rel=1e-10)
    where = (grid >= 0.5) & (grid <= 10.0)
    for _, unit in fitted.groupby(["animal", "session_date"]):
        unit = unit.set_index("time_since_arrival_s").loc[grid[where]]
        assert (unit["low"] <= np.log(1.3)).all() and (
            unit["high"] >= np.log(1.3)
        ).all()
    over = curve_over_animals(curves, n_draws=200, seed=1)
    assert len(over) == grid.size
    assert (over["low"] < over["high"]).all()
    assert over["visits_rewarded_after_pump"].sum() == pytest.approx(
        curves["visits_rewarded_after_pump"].sum()
    )


def _animal_values(kind: str, n: int, estimate: list[float] | None = None):
    """Hand-made values of ``n`` animals at the animal unit."""
    table = pd.DataFrame(
        {
            "animal": [f"rat{a}" for a in range(n)],
            "session_date": "",
            "epoch": "",
            "fit_by": "animal",
            "kind": kind,
            "model": "B2",
            "estimand_id": COEF,
            "scale": "per_bin_sd",
            "estimate": np.linspace(0.1, 0.5, n) if estimate is None else estimate,
            "variance": 0.01,
            "se": 0.1,
            "settings": "same",
        }
    )
    return _with_reasons(table)


def _summary_of(*tables: pd.DataFrame) -> pd.DataFrame:
    return summarize_estimands(pd.concat(tables), n_draws=100, seed=0).set_index(
        ["estimand_id", "tested"]
    )


def test_a_value_without_an_estimate_is_counted() -> None:
    """A unit whose estimate is NaN is counted ``n_units_without_value`` and
    left out of the summary."""
    swr = _animal_values("SWR", 5, estimate=[np.nan, 0.1, 0.2, 0.3, 0.4])
    no_swr = _animal_values("No SWR", 5)
    summary = _summary_of(swr, no_swr)
    for tested in ("SWR", DIFFERENCE):
        row = summary.loc[(COEF, tested)]
        assert row["n_units_without_value"] == 1, tested
        assert row["n_units"] == 4, tested
    assert summary.loc[(COEF, "No SWR"), "n_units_without_value"] == 0


def test_a_unit_one_kind_lacks_is_counted_without_value() -> None:
    """Five animals of SWR against four of No SWR: the difference has four
    units and counts the fifth as without a value; no pandas warning."""
    swr = _animal_values("SWR", 5)
    no_swr = _animal_values("No SWR", 4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        summary = _summary_of(swr, no_swr)
    difference = summary.loc[(COEF, DIFFERENCE)]
    assert difference["n_units"] == 4
    assert difference["n_units_without_value"] == 1
    assert summary.loc[(COEF, "SWR"), "n_units_without_value"] == 0
    assert summary.loc[(COEF, "No SWR"), "n_units_without_value"] == 0


def test_no_value_of_any_unit_gives_an_empty_summary() -> None:
    """With no finite value of a kind the summary row is NaN with no unit."""
    swr = _animal_values("SWR", 3, estimate=[np.nan] * 3)
    no_swr = _animal_values("No SWR", 3)
    row = _summary_of(swr, no_swr).loc[(COEF, "SWR")]
    assert np.isnan(row["estimate"]) and row["n_units"] == 0
    assert row["n_units_without_value"] == 3


def test_tables_of_other_settings_are_refused(cohort) -> None:
    """Each unit table carries its fit's settings; tables of other settings
    (another prior SD here) are not reduced together."""
    tables = []
    for sd in (2.0, 1.0):
        settings = dataclasses.replace(SETTINGS, weak_prior_sd=sd)
        fit = rate_fit.fit_visit_rate(cohort, model="B2", kind="SWR", settings=settings)
        tables.append(unit_estimands(fit))
    assert tables[0]["settings"].nunique() == 1
    assert tables[0]["settings"].iloc[0] != tables[1]["settings"].iloc[0]
    with pytest.raises(ValueError, match="settings"):
        summarize_estimands(
            pd.concat([tables[0], tables[1].assign(kind="No SWR")]), n_draws=10, seed=0
        )
    summarize_estimands(
        pd.concat([tables[0], tables[0].assign(kind="No SWR")]), n_draws=10, seed=0
    )


def test_equal_settings_have_one_id() -> None:
    """``settings_id`` is canonical: a prior SD of 2.0, np.float64(2.0) or 2,
    held penalties in another key order give one id; a setting that differs
    in any field gives another."""
    base = rate_models.VisitRateSettings()
    held = {rate_models.LEAVING_TERM: 1.5, rate_models.ARRIVAL_TERM: 0.5}
    pairs = [
        (
            dataclasses.replace(base, weak_prior_sd=2.0),
            dataclasses.replace(base, weak_prior_sd=np.float64(2.0)),
        ),
        (
            dataclasses.replace(base, weak_prior_sd=2.0),
            dataclasses.replace(base, weak_prior_sd=2),
        ),
        (
            dataclasses.replace(base, held_log_penalties=held),
            dataclasses.replace(
                base, held_log_penalties={k: held[k] for k in reversed(list(held))}
            ),
        ),
    ]
    for a, b in pairs:
        assert settings_id(a) == settings_id(b)
        assert len(settings_id(a)) == 16
    others = [
        dataclasses.replace(base, weak_prior_sd=1.0),
        dataclasses.replace(base, fit_by="animal"),
        dataclasses.replace(base, axis_constant_s=0.25),
        dataclasses.replace(base, held_log_penalties=held),
    ]
    ids = {settings_id(s) for s in [base, *others]}
    assert len(ids) == len(others) + 1


def test_the_settings_id_is_a_function_of_the_stored_settings_alone(monkeypatch):
    """The analysis exclusions always enter the id as their resolved set:
    two fits made with different sets, each the default of its day, have two
    ids; a stored fit's id does not move when the code's default set does;
    None and the default set it resolves to are one id, no exclusion
    another."""
    from continuum_swr_replay.analysis.event_definition import (
        analysis_exclusions as ax,
    )

    old = rate_models.VisitRateSettings().resolved()
    id_at_write = settings_id(old)
    assert settings_id(rate_models.VisitRateSettings()) == id_at_write
    assert settings_id(dataclasses.replace(old, analysis_exclusions=())) != id_at_write
    monkeypatch.setattr(ax, "DEFAULT_ACTIVE_REASONS", ("camera_gap", "noise_n2"))
    new = rate_models.VisitRateSettings().resolved()
    assert new.analysis_exclusions != old.analysis_exclusions
    assert settings_id(new) != id_at_write
    assert settings_id(old) == id_at_write


# --- The readings of every curve over animals and days -----------------------


def _made_up_curves(fit_by: str, values: dict, points=(0.5, 1.0, 2.0)):
    """A curve table of made-up unit curves: unit key -> its values at
    ``points``, with a count column of 1 visit per point."""
    rows = []
    for (animal, day), curve in values.items():
        for point, estimate in zip(points, curve, strict=True):
            rows.append(
                {
                    "animal": animal,
                    "session_date": day,
                    "epoch": "",
                    "fit_by": fit_by,
                    "kind": "SWR",
                    "model": "B4",
                    "settings": "same",
                    "term": rate_models.LEAVING_TERM,
                    "axis": rate_models.LEAVING,
                    "point": point,
                    "estimate": estimate,
                    "visits_omission": 1,
                }
            )
    return _with_reasons(pd.DataFrame(rows))


FIVE = {(f"rat{a}", ""): [0.1 * a, 0.2 + 0.05 * a**2, -0.3 + 0.1 * a] for a in range(5)}


def test_the_curve_over_animals_by_hand() -> None:
    """Five made-up animal curves: at each point the mean of the five, the
    pointwise band the t interval over the five animals, a simultaneous band
    at least as wide, and the counts summed."""
    from scipy.stats import t as student_t

    over = curve_over_animals(_made_up_curves("animal", FIVE), n_draws=2000, seed=0)
    values = np.array(list(FIVE.values()))
    mean = values.mean(axis=0)
    half = student_t.ppf(0.975, 4) * values.std(axis=0, ddof=1) / np.sqrt(5)
    assert over["point"].tolist() == [0.5, 1.0, 2.0]
    np.testing.assert_allclose(over["estimate"], mean)
    np.testing.assert_allclose(over["pointwise_low"], mean - half)
    np.testing.assert_allclose(over["pointwise_high"], mean + half)
    assert (over["low"] <= over["pointwise_low"]).all()
    assert (over["high"] >= over["pointwise_high"]).all()
    assert (over["n_animals"] == 5).all() and (over["visits_omission"] == 5).all()
    assert set(over["term"]) == {rate_models.LEAVING_TERM}


def test_the_curve_over_animals_of_day_fits_is_the_scalar_rule_at_each_point():
    """Day curves: at each point the summary is that of a scalar of the
    series (``estimand_summary``, each day its own session), and the
    simultaneous band is ``across_session_band`` of the same curves."""
    rng = np.random.default_rng(2)
    values = {
        (f"rat{a}", f"2020010{d}"): rng.normal(0.2 * a, 0.3, 3)
        for a in range(4)
        for d in range(1 + a % 3)
    }
    curves = _made_up_curves("day", values)
    over = curve_over_animals(curves, n_draws=300, seed=4)
    keys = pd.DataFrame(list(values), columns=["animal", "day"])
    table = np.array(list(values.values()))
    for j in range(3):
        expected = estimand_summary(
            pd.Series(table[:, j]),
            keys["animal"],
            keys["day"],
            keys["day"],
            n_draws=300,
            seed=4,
        )
        row = over.iloc[j]
        assert row["estimate"] == pytest.approx(expected["estimate"])
        assert row["pointwise_low"] == pytest.approx(expected["low"])
        assert row["pointwise_high"] == pytest.approx(expected["high"])
        assert row["n_days"] == len(values)
    band = across_session_band(
        table,
        keys["animal"].to_numpy(),
        keys["day"].to_numpy(),
        n_draws=300,
        seed=4,
    )
    np.testing.assert_allclose(over["low"], band.low)
    np.testing.assert_allclose(over["high"], band.high)
    np.testing.assert_allclose(over["estimate"], band.estimate)


def test_a_unit_without_a_curve_is_counted_and_one_animal_has_no_band() -> None:
    """A unit whose curve has a NaN point enters at no point and is counted;
    with one animal left the bands are NaN and the mean is its curve."""
    values = dict(FIVE)
    values[("rat0", "")] = [0.0, np.nan, 0.0]
    over = curve_over_animals(_made_up_curves("animal", values), n_draws=10, seed=0)
    assert (over["n_units"] == 4).all() and (over["n_units_without_value"] == 1).all()
    np.testing.assert_allclose(
        over["estimate"], np.array(list(FIVE.values()))[1:].mean(axis=0)
    )
    one = {("rat1", ""): FIVE[("rat1", "")], ("rat0", ""): [np.nan] * 3}
    alone = curve_over_animals(_made_up_curves("animal", one), n_draws=10, seed=0)
    np.testing.assert_allclose(alone["estimate"], FIVE[("rat1", "")])
    assert alone[["low", "high", "pointwise_low", "pointwise_high"]].isna().all().all()


def test_the_spread_over_days_by_hand() -> None:
    """Per animal and point: the days with a value, their mean, SD, smallest
    and largest; a day without a value is counted; a table not of day fits
    is refused."""
    values = {
        ("rat0", "20200101"): [1.0, 0.0, 2.0],
        ("rat0", "20200102"): [2.0, 0.0, 4.0],
        ("rat0", "20200103"): [3.0, np.nan, 6.0],
        ("rat1", "20200101"): [5.0, 5.0, 5.0],
    }
    spread = spread_over_days(_made_up_curves("day", values)).set_index(
        ["animal", "point"]
    )
    row = spread.loc[("rat0", 0.5)]
    assert row["n_days"] == 3 and row["day_mean"] == pytest.approx(2.0)
    assert row["day_sd"] == pytest.approx(1.0)
    assert (row["day_min"], row["day_max"]) == (1.0, 3.0)
    assert spread.loc[("rat0", 1.0), "n_days"] == 2
    assert spread.loc[("rat0", 1.0), "n_days_without_value"] == 1
    assert spread.loc[("rat0", 2.0), "day_sd"] == pytest.approx(2.0)
    assert spread.loc[("rat1", 2.0), "n_days"] == 1
    assert np.isnan(spread.loc[("rat1", 2.0), "day_sd"])
    with pytest.raises(ValueError, match="day fits"):
        spread_over_days(_made_up_curves("animal", FIVE))


def test_the_spread_over_days_of_a_coefficient() -> None:
    """The coefficient of ``rew`` of day fits: per animal the days' mean and
    SD, read from the unit table (simulation)."""
    cohort = _two_days()
    settings = dataclasses.replace(SETTINGS, fit_by="day")
    fit = rate_fit.fit_visit_rate(cohort, model="B2", kind="SWR", settings=settings)
    values = unit_estimands(fit)
    spread = spread_over_days(values).set_index("animal")
    for animal, own in values.groupby("animal"):
        assert spread.loc[animal, "n_days"] == 2
        assert spread.loc[animal, "day_mean"] == pytest.approx(own["estimate"].mean())
        assert spread.loc[animal, "day_sd"] == pytest.approx(own["estimate"].std())
    assert set(spread["estimand_id"]) == {COEF} and set(spread["scale"]) == {
        "per_bin_sd"
    }


def test_every_curve_table_carries_its_counts(cohort) -> None:
    """Each point of the clock curves and of the reward effect carries the
    visits, bins and at-risk seconds of its cell in each state, as the
    count table has them; every row names its term."""
    fit = rate_fit.fit_visit_rate(cohort, model="B4", kind="SWR", settings=SETTINGS)
    counts = axis_count_table(fit).set_index(
        ["animal", "session_date", "axis", "point", "state"]
    )
    b3 = rate_fit.fit_visit_rate(cohort, model="B3", kind="SWR", settings=SETTINGS)
    effect = reward_effect_curves(b3, seed=0).assign(axis=rate_models.ARRIVAL)
    effect_counts = axis_count_table(b3).set_index(counts.index.names)
    tables = (
        (clock_curves(fit, seed=0), "point", counts),
        (
            effect.rename(columns={"time_since_arrival_s": "point"}),
            "point",
            effect_counts,
        ),
    )
    for curves, point, table in tables:
        assert curves["term"].notna().all()
        for state in rate_models.STATES:
            for measure in ("visits", "bins", "at_risk_s"):
                column = f"{measure}_{state}"
                expected = table.loc[
                    [
                        (r.animal, r.session_date, r.axis, getattr(r, point), state)
                        for r in curves.itertuples()
                    ],
                    measure,
                ]
                np.testing.assert_allclose(curves[column], expected.to_numpy())


def test_the_pointwise_band_of_a_unit_is_the_normal_interval(cohort) -> None:
    """A unit's pointwise band is the estimate plus or minus
    1.959963984540054 standard errors (the normal quantile at 95 %)."""
    fit = rate_fit.fit_visit_rate(cohort, model="B4", kind="SWR", settings=SETTINGS)
    fitted = clock_curves(fit, seed=0).dropna(subset=["estimate"])
    np.testing.assert_allclose(
        fitted["pointwise_high"] - fitted["estimate"], 1.959963984540054 * fitted["se"]
    )
    np.testing.assert_allclose(
        fitted["estimate"] - fitted["pointwise_low"], 1.959963984540054 * fitted["se"]
    )


def test_a_unit_without_counts_has_nan_counts(cohort) -> None:
    """A unit whose record holds no counts along the axis gets NaN counts,
    not 0."""
    fit = rate_fit.fit_visit_rate(cohort, model="B4", kind="SWR", settings=SETTINGS)
    first = fit.records[0]
    stripped = dataclasses.replace(
        first,
        cohort_counts={
            k: v for k, v in first.cohort_counts.items() if k != rate_models.AXIS_COUNTS
        },
    )
    fit = fit._replace(records=[stripped, *fit.records[1:]])
    curves = clock_curves(fit, seed=0)
    mine = (curves["animal"] == first.animal) & (
        curves["session_date"] == first.session_date
    )
    assert curves.loc[mine, "visits_omission"].isna().all()
    assert curves.loc[~mine, "visits_omission"].notna().all()


def test_every_curve_table_carries_its_settings(cohort) -> None:
    """Each curve row carries its fit's settings id, and the readings keep
    curves of other settings apart."""
    fit = rate_fit.fit_visit_rate(cohort, model="B4", kind="SWR", settings=SETTINGS)
    curves = clock_curves(fit, seed=0)
    assert set(curves["settings"]) == {settings_id(SETTINGS)}
    other = curves.assign(settings="other", estimate=curves["estimate"] + 1.0)
    over = curve_over_animals(pd.concat([curves, other]), n_draws=50, seed=0)
    by = over.groupby("settings")["estimate"].mean()
    assert by["other"] == pytest.approx(by[settings_id(SETTINGS)] + 1.0)


def test_two_tables_of_one_curve_are_refused() -> None:
    """Two rows of one unit, curve and point (two tables of the same kind,
    model and settings concatenated) are refused with a clear message."""
    table = _made_up_curves("animal", FIVE)
    with pytest.raises(ValueError, match="more than one row"):
        curve_over_animals(pd.concat([table, table]), n_draws=10, seed=0)


def test_two_scales_in_one_table_are_summarized_apart() -> None:
    """A table with two scales of one estimand gives one summary for each
    scale, of its own values."""
    swr, no_swr = _animal_values("SWR", 5), _animal_values("No SWR", 5)
    raw = [
        t.assign(scale="per_raw_unit", estimate=t["estimate"] * 10)
        for t in (swr, no_swr)
    ]
    summary = summarize_estimands(
        pd.concat([swr, no_swr, *raw]), n_draws=10, seed=0
    ).set_index(["estimand_id", "scale", "tested"])
    assert summary.loc[(COEF, "per_raw_unit", "SWR"), "estimate"] == pytest.approx(
        10 * summary.loc[(COEF, "per_bin_sd", "SWR"), "estimate"]
    )
    assert len(summary) == 6


def _correlated(n_units: int, seed: int, points: np.ndarray) -> np.ndarray:
    """Made-up curves almost perfectly correlated along the grid."""
    rng = np.random.default_rng(seed)
    level = rng.normal(0.0, 1.0, n_units)[:, None]
    return level * (1 + 0.01 * points) + 1e-4 * rng.normal(size=(n_units, points.size))


@pytest.mark.parametrize("fit_by", ["animal", "day"])
def test_the_simultaneous_band_holds_the_pointwise_band(fit_by) -> None:
    """With curves strongly correlated along the grid, the simultaneous band
    contains the pointwise band at every point, by construction, at the
    animal and at the day."""
    points = np.linspace(0.1, 3.0, 30)
    for rep in range(10):
        curves = _correlated(10, rep, points)
        if fit_by == "animal":
            keys = [(f"rat{i}", "") for i in range(5)]
            curves = curves[:5]
        else:
            keys = [(f"rat{i % 5}", f"2020010{i // 5}") for i in range(10)]
        values = dict(zip(keys, curves, strict=True))
        over = curve_over_animals(
            _made_up_curves(fit_by, values, points=points), n_draws=500, seed=rep
        )
        assert (over["low"] <= over["pointwise_low"] + 1e-12).all(), rep
        assert (over["high"] >= over["pointwise_high"] - 1e-12).all(), rep


@pytest.mark.parametrize("fit_by", ["animal", "day"])
def test_a_clock_curve_over_animals_is_banded_over_its_drawn_range(fit_by) -> None:
    """A clock curve (a table with ``drawn_end_s``) whose grid runs past the
    drawn end: its simultaneous band over the animals is the one of the same
    curve cut at the drawn end, and past the drawn end the band has the same
    critical value on each point's SD."""
    points = np.array([0.5, 1.0, 2.0, 5.0, 7.9, 9.0, 20.0, 56.0])
    rng = np.random.default_rng(3)
    if fit_by == "animal":
        keys = [(f"rat{i}", "") for i in range(5)]
    else:
        keys = [(f"rat{i % 5}", f"2020010{i // 5}") for i in range(10)]
    values = {
        key: rng.normal(0.1 * i, 0.3, points.size) * (1 + points / 10)
        for i, key in enumerate(keys)
    }
    table = _made_up_curves(fit_by, values, points=points)
    clock = curve_over_animals(table.assign(drawn_end_s=8.0), n_draws=300, seed=2)
    cut = curve_over_animals(table[table["point"] <= 8.0], n_draws=300, seed=2)
    assert (clock["drawn_end_s"] == 8.0).all()
    inside = clock[clock["point"] <= 8.0].reset_index(drop=True)
    for column in ("estimate", "low", "high", "critical"):
        np.testing.assert_allclose(inside[column], cut[column], err_msg=column)
    beyond = clock[clock["point"] > 8.0]
    scale = (beyond["high"] - beyond["estimate"]) / beyond["sd"]
    np.testing.assert_allclose(scale, scale.iloc[0])
    np.testing.assert_allclose(
        (inside["high"] - inside["estimate"]) / inside["sd"], scale.iloc[0]
    )


def test_a_clock_curve_s_unit_band_is_simultaneous_over_its_drawn_range(
    cohort,
) -> None:
    """A unit's reward effect on the arrival clock (grid to 60 s): its
    critical value is the one fit's simultaneous band's over the grid points
    inside the drawn range (0 to 8 s), its band that critical value times the
    standard error at every point; the clock curves carry their range's end."""
    from continuum_swr_replay.analysis.regression.bands import simultaneous_band

    fit = rate_fit.fit_visit_rate(cohort, model="B4", kind="SWR", settings=SETTINGS)
    grid = rate_models.clock_grid(rate_models.ARRIVAL, SETTINGS)
    inside = grid <= 8.0
    assert 0 < inside.sum() < grid.size
    curves = reward_effect_curves(fit, seed=0)
    assert (curves["drawn_end_s"] == 8.0).all()
    record = next(r for r in fit.records if r.kept)
    C = rate_readings.reward_effect_rows(fit.design_of(record), grid, SETTINGS)
    beta, vcov = np.asarray(record.coef), np.asarray(record.vcov)
    drawn = simultaneous_band(C[inside], beta, vcov, seed=0)
    unit = curves[
        (curves["animal"] == record.animal)
        & (curves["session_date"] == record.session_date)
        & (curves["epoch"] == record.epoch)
    ].sort_values("time_since_arrival_s")
    assert (unit["critical"] == drawn.critical).all()
    assert drawn.critical != simultaneous_band(C, beta, vcov, seed=0).critical
    np.testing.assert_allclose(
        unit["high"] - unit["estimate"], drawn.critical * unit["se"]
    )
    np.testing.assert_allclose(
        unit["estimate"] - unit["low"], drawn.critical * unit["se"]
    )
    ends = clock_curves(fit, seed=0).groupby("axis")["drawn_end_s"].unique()
    assert ends[rate_models.ARRIVAL].tolist() == [8.0]
    assert ends[rate_models.LEAVING].tolist() == [3.0]


#: Three recording days whose longest visits differ: the cells (of the points
#: 1, 3, 6 and 9 s) where each day has bins, by kind. rat0 has days A and B,
#: rat1 day C; day C's No SWR rows stop at 3 s.
REACH_POINTS = (1.0, 3.0, 6.0, 9.0)
REACH_CELLS = {
    ("rat0", "20200101"): {"SWR": (1.0,), "No SWR": (1.0,)},
    ("rat0", "20200102"): {"SWR": (1.0, 3.0, 6.0), "No SWR": (1.0, 3.0, 6.0)},
    ("rat1", "20200103"): {"SWR": (1.0, 9.0), "No SWR": (1.0, 3.0)},
}


def _reach_table(fit_by: str) -> pd.DataFrame:
    """The arrival curves of :data:`REACH_CELLS` at the day (each day a
    unit) or at the animal (each animal's days' bins summed), with their
    drawn range's end."""
    rows = []
    for (animal, day), cells in REACH_CELLS.items():
        for kind, filled in cells.items():
            for x in REACH_POINTS:
                rows.append(
                    {
                        "animal": animal,
                        "session_date": day if fit_by == "day" else "",
                        "epoch": "",
                        "fit_by": fit_by,
                        "kind": kind,
                        "model": "B4",
                        "settings": fit_by,
                        "term": rate_models.ARRIVAL_TERM,
                        "axis": rate_models.ARRIVAL,
                        "drawn_end_s": 8.0,
                        "point": x,
                        "estimate": 0.1 * len(rows) % 0.7,
                        "bins_omission": 5 if x in filled else 0,
                    }
                )
    table = pd.DataFrame(rows)
    if fit_by == "animal":
        keys = [c for c in table.columns if c not in ("estimate", "bins_omission")]
        table = table.groupby(keys, as_index=False).agg(
            estimate=("estimate", "mean"), bins_omission=("bins_omission", "sum")
        )
    return _with_reasons(table)


def test_the_days_and_animals_with_data_at_each_point_of_a_clock_curve() -> None:
    """At each point the days and animals with a bin in its cell or a later
    one: 3 days and 2 animals at 1 s, 2 and 2 at 3 and 6 s, 1 and 1 at 9 s
    (day C's bins at 9 s count at 3 and 6 s too); the difference between the
    kinds counts a day where both kinds have data. The animal fits' summary
    takes the days from the day fits' (``series_readings.summaries``)."""
    day = curve_over_animals(_reach_table("day"), n_draws=50, seed=0)
    swr = day[day["kind"] == "SWR"].sort_values("point")
    assert swr["n_days_reaching"].tolist() == [3, 2, 2, 1]
    assert swr["n_animals_reaching"].tolist() == [2, 2, 2, 1]
    no_swr = day[day["kind"] == "No SWR"].sort_values("point")
    assert no_swr["n_days_reaching"].tolist() == [3, 2, 1, 0]
    both = day[day["kind"] == DIFFERENCE].sort_values("point")
    assert both["n_days_reaching"].tolist() == [3, 2, 1, 0]
    assert both["n_animals_reaching"].tolist() == [2, 2, 1, 0]
    animal = curve_over_animals(_reach_table("animal"), n_draws=50, seed=0)
    assert animal["n_days_reaching"].isna().all()
    swr = animal[animal["kind"] == "SWR"].sort_values("point")
    assert swr["n_animals_reaching"].tolist() == [2, 2, 2, 1]
    out, errors = sr.summaries(
        {"clock_curves": pd.concat([_reach_table("day"), _reach_table("animal")])},
        ["clock_curves"],
        n_draws=50,
        seed=0,
    )
    assert not errors
    summary = out["clock_curves__over_animals__animal"]
    assert list(summary.columns) == list(animal.columns)
    swr = summary[summary["kind"] == "SWR"].sort_values("point")
    assert swr["n_days_reaching"].tolist() == [3, 2, 2, 1]
    assert swr["estimate"].tolist() == pytest.approx(
        animal[animal["kind"] == "SWR"].sort_values("point")["estimate"].tolist()
    )


def test_a_curve_on_another_axis_has_no_counts_of_days_with_data() -> None:
    """The counts of days with data are made for the clock curves only."""
    over = curve_over_animals(_made_up_curves("animal", FIVE), n_draws=10, seed=0)
    assert not set(sr.REACH_COLUMNS) & set(over.columns)


def test_a_point_where_every_unit_is_equal_has_a_zero_width_band() -> None:
    """At a point where every animal has the same value the bands have zero
    width there; the other points have their bands."""
    values = {(f"rat{i}", ""): [0.1 * i, 1.0, -0.2 * i**2] for i in range(5)}
    over = curve_over_animals(_made_up_curves("animal", values), n_draws=100, seed=0)
    at = over.set_index("point").loc[1.0]
    for column in ("low", "high", "pointwise_low", "pointwise_high"):
        assert at[column] == pytest.approx(1.0), column
    others = over[over["point"] != 1.0]
    assert (others["high"] > others["pointwise_high"]).all()


# --- Why a unit has no value, and the column contract ------------------------


@pytest.fixture(scope="module")
def reasons_fit():
    """A B3 fit by session with a unit for each reason (simulation): two
    sessions with rewarded visits, one with none (its reward-effect curve
    is left out of its design and the support rule leaves out ``rew``), and
    one with no event (not fitted)."""
    from tests.support._visit_rate_cohorts import (
        synthetic_cohort_rows,
        synthetic_visit_rows,
    )

    # Its own loop: each session has its own chance of a reward, and
    # ``planted_cohort`` gives every session the same row arguments.
    rng = np.random.default_rng(5)
    cohort = {}
    for i, p_reward in enumerate((0.6, 0.6, 0.0)):
        key = (f"rat{i}", "20200101", "02_r1")
        rows = synthetic_visit_rows(
            key,
            n_visits=30,
            seed=60 + i,
            length_s=(1.5, 12.0),
            bin_s=0.1,
            p_reward=p_reward,
        )
        truth = cohorts.constant_ratio(
            rows, RISE_CLOCKS, log_ratio=np.log(1.3), total=2000
        )
        rows["count"] = rng.poisson(truth.expected).astype(float)
        cohort[key] = synthetic_cohort_rows(rows, "SWR")
    key = ("rat0", "20200102", "02_r1")
    cohort[key] = synthetic_cohort_rows(
        synthetic_visit_rows(key, n_visits=20, seed=70, bin_s=0.1), "SWR"
    )
    return rate_fit.fit_visit_rate(cohort, model="B3", kind="SWR", settings=SETTINGS)


#: The unit of each reason in :func:`reasons_fit`.
NO_REWARD = ("rat2", "20200101")
NO_EVENT = ("rat0", "20200102")


def _why(table: pd.DataFrame) -> pd.Series:
    """Each unit's one ``why_no_value`` (the same at every point)."""
    by_unit = table.groupby(["animal", "session_date"])["why_no_value"]
    assert (by_unit.nunique() == 1).all()
    return by_unit.first()


def test_every_unit_table_says_why_a_value_is_missing(reasons_fit) -> None:
    """Each unit table has ``why_no_value``: empty with a value; else one of
    ``series_form.NO_VALUE_REASONS`` with its detail: the fit not kept (with
    its ``no_fit`` cause), the term left out of the unit's design (with the
    design's reason), the coefficient left out by the fitter (with its
    reason), no visit SD (simulation)."""
    fit = reasons_fit
    tables = {
        "rew": unit_estimands(fit),
        "rew per visit SD": unit_estimands(fit, scale="per_visit_sd"),
        "reward effect": reward_effect_curves(fit, seed=0),
        "clock": clock_curves(fit, seed=0),
    }
    for name, table in tables.items():
        finite = np.isfinite(table["estimate"].to_numpy(dtype=float))
        assert ((table["why_no_value"] == "") == finite).all(), name
        assert table["why_no_value"].map(rate_models.no_value_reason).notna().all(), (
            name
        )
    not_kept = f"{rate_models.FIT_NOT_KEPT}: {NOT_FITTED}; no_events"
    rew = _why(tables["rew"])
    assert rew[NO_EVENT] == not_kept
    assert (
        rew[NO_REWARD]
        == f"{rate_models.COEFFICIENT_LEFT_OUT}: support: {rate_models.REWARD}"
    )
    assert (rew.drop([NO_EVENT, NO_REWARD]) == "").all()
    per_visit = _why(tables["rew per visit SD"])
    assert (
        per_visit.drop([NO_EVENT, NO_REWARD])
        == f"{rate_models.NO_VISIT_SD}: {rate_models.REWARD}"
    ).all()
    effect = _why(tables["reward effect"])
    assert effect[NO_EVENT] == not_kept
    assert effect[NO_REWARD] == (
        f"{rate_models.TERM_LEFT_OUT}: {rate_models.REWARD_EFFECT_KEY}: the unit has no row with rew 1"
    )
    assert (effect.drop([NO_EVENT, NO_REWARD]) == "").all()
    clock = _why(tables["clock"])
    assert clock[NO_EVENT] == not_kept and (clock.drop([NO_EVENT]) == "").all()
    slopes = rate_readings.slope_readings(fit, rate_models.REWARD).set_index("animal")[
        "why_no_value"
    ]
    assert slopes.loc["rat2"] == rew[NO_REWARD]


def test_the_summaries_count_the_units_without_a_value_by_reason(
    reasons_fit,
) -> None:
    """Each summary over units counts the units without a value for each
    reason, and the counts add up to ``n_units_without_value``; for the
    difference between the kinds, a unit one kind lacks is counted as
    ``NO_ROW_OF_A_KIND`` (simulation)."""
    from continuum_swr_replay.analysis.replay_models.rate.summaries import (
        NO_ROW_OF_A_KIND,
        NO_VALUE_COUNT_COLUMNS,
    )

    count = NO_VALUE_COUNT_COLUMNS
    swr = unit_estimands(reasons_fit)
    no_swr = swr.assign(kind="No SWR")
    no_swr = no_swr[no_swr["animal"] != "rat1"]
    summary = summarize_estimands(
        pd.concat([swr, no_swr]), n_draws=20, seed=0
    ).set_index("tested")
    for tested in summary.index:
        row = summary.loc[tested]
        assert sum(row[c] for c in count.values()) == row["n_units_without_value"]
    assert summary.loc["SWR", count[rate_models.FIT_NOT_KEPT]] == 1
    assert summary.loc["SWR", count[rate_models.COEFFICIENT_LEFT_OUT]] == 1
    difference = summary.loc[DIFFERENCE]
    assert difference[count[NO_ROW_OF_A_KIND]] == 1
    assert difference["n_units_without_value"] == 3

    over = curve_over_animals(
        reward_effect_curves(reasons_fit, seed=0), n_draws=20, seed=0
    )
    assert (over[count[rate_models.TERM_LEFT_OUT]] == 1).all()
    assert (over[count[rate_models.FIT_NOT_KEPT]] == 1).all()
    assert (over["n_units_without_value"] == 2).all()
    assert (over[count[rate_models.NO_VISIT_SD]] == 0).all()


def test_the_spread_over_days_counts_the_days_without_a_value_by_reason() -> None:
    """Per animal and point, the days without a value for each reason."""
    from continuum_swr_replay.analysis.replay_models.rate.summaries import (
        NO_VALUE_COUNT_COLUMNS,
    )

    values = {
        ("rat0", "20200101"): [1.0, 0.0, 2.0],
        ("rat0", "20200102"): [np.nan] * 3,
        ("rat0", "20200103"): [np.nan] * 3,
    }
    table = _made_up_curves("day", values)
    third = table["session_date"] == "20200103"
    table.loc[third, "why_no_value"] = rate_models.no_value(
        rate_models.TERM_LEFT_OUT, "hand"
    )
    spread = spread_over_days(table)
    assert (spread["n_days_without_value"] == 2).all()
    assert (spread[NO_VALUE_COUNT_COLUMNS[rate_models.FIT_NOT_KEPT]] == 1).all()
    assert (spread[NO_VALUE_COUNT_COLUMNS[rate_models.TERM_LEFT_OUT]] == 1).all()


@pytest.mark.parametrize("column", ["settings", "why_no_value", "term", "fit_by"])
def test_a_table_without_a_column_of_the_contract_is_refused(column) -> None:
    """A hand-made table that lacks a column of the contract is refused with
    the column's name, by each reading over units."""
    curves = _made_up_curves("day", {("rat0", "20200101"): [1.0, 2.0, 3.0]})
    values = _animal_values("SWR", 3).assign(fit_by="day", session_date="20200101")
    values = pd.concat([values, values.assign(kind="No SWR")])
    calls = [
        lambda t: curve_over_animals(t, n_draws=10, seed=0),
        spread_over_days,
    ]
    for call in calls:
        with pytest.raises(ValueError, match=f"lacks required column.*{column}"):
            call(curves.drop(columns=column))
    if column in values:
        for call in (
            lambda t: summarize_estimands(t, n_draws=10, seed=0),
            spread_over_days,
        ):
            with pytest.raises(ValueError, match=f"lacks required column.*{column}"):
                call(values.drop(columns=column))


def test_a_unit_without_a_value_needs_a_reason() -> None:
    """A NaN estimate with no reason, a value with a reason, and an unknown
    reason are refused."""
    curves = _made_up_curves("animal", FIVE)
    silent = curves.copy()
    silent.loc[0, "estimate"] = np.nan
    with pytest.raises(ValueError, match="no reason"):
        curve_over_animals(silent, n_draws=10, seed=0)
    loud = curves.copy()
    loud.loc[0, "why_no_value"] = HAND_REASON
    with pytest.raises(ValueError, match="a row with a value has a reason"):
        curve_over_animals(loud, n_draws=10, seed=0)
    unknown = silent.copy()
    unknown.loc[0, "why_no_value"] = "the moon"
    with pytest.raises(ValueError, match="unknown reason"):
        curve_over_animals(unknown, n_draws=10, seed=0)


def test_only_the_declared_count_columns_are_summed() -> None:
    """A column that looks like a count but is not in ``COUNT_COLUMNS`` is
    not summed; every family's axis and history measures are declared."""
    from continuum_swr_replay.analysis.replay_models.rate import event_kind_model as ek
    from continuum_swr_replay.analysis.replay_models.rate.summaries import (
        COUNT_COLUMNS,
    )

    curves = _made_up_curves("animal", FIVE).assign(bins_made_up=1.0)
    over = curve_over_animals(curves, n_draws=10, seed=0)
    assert "bins_made_up" not in over and (over["visits_omission"] == 5).all()
    for family in (rate_fit.RATE_FAMILY, ek.KIND_FAMILY):
        for measure in family.axis_measures:
            for state in (*rate_models.STATES, *rate_models.PAST_STATES.values()):
                assert f"{measure}_{state}" in COUNT_COLUMNS
        assert set(family.history_measures) <= set(COUNT_COLUMNS)


def test_a_unit_that_lacks_a_point_is_refused() -> None:
    """A curve table where a unit has no row at a point is refused."""
    curves = _made_up_curves("animal", FIVE)
    with pytest.raises(ValueError, match="lacks a point"):
        curve_over_animals(curves.iloc[1:], n_draws=10, seed=0)


def test_a_curve_point_without_counts_is_refused(reasons_fit) -> None:
    """When a unit has counts along the axis, every point of its curve must
    have counts: grids that differ are refused, not joined as NaN."""
    record = reasons_fit.records[0]
    counts = {
        axis: dict(counted)
        for axis, counted in record.cohort_counts[rate_models.AXIS_COUNTS].items()
    }
    counts[rate_models.ARRIVAL]["grid"] = (
        np.asarray(counts[rate_models.ARRIVAL]["grid"]) + 1e-9
    )
    shifted = dataclasses.replace(
        record, cohort_counts={**record.cohort_counts, rate_models.AXIS_COUNTS: counts}
    )
    fit = reasons_fit._replace(records=[shifted, *reasons_fit.records[1:]])
    with pytest.raises(ValueError, match="have no counts"):
        clock_curves(fit, seed=0)


def test_an_unknown_count_is_refused(reasons_fit) -> None:
    """``count_effect_curves`` and ``count_shape_curves`` refuse a count that
    is not one of the series' counts with a ValueError."""
    from continuum_swr_replay.analysis.replay_models.rate.summaries import (
        count_effect_curves,
        count_shape_curves,
    )

    with pytest.raises(ValueError, match="count must be one of"):
        count_effect_curves(reasons_fit, "bogus", seed=0)
    with pytest.raises(ValueError, match="count must be one of"):
        count_shape_curves(reasons_fit, "bogus", seed=0)


# --- The value slope in rewarded time (D43) -------------------------------------

#: A cohort of one animal and day (three sessions) with synthetic visit
#: covariates (``with_visit_covariates``: the value uniform on 0.2 to 0.8).
VALUE_SETTINGS = rate_models.VisitRateSettings(fit_by="animal")


def _value_cohort(seed: int, keys=None, effect=None, **rows_kwargs) -> dict:
    return planted_cohort(
        keys or [("rat", "20200101", e) for e in ("02_r1", "04_r2", "06_r3")],
        n_visits=40,
        total=1500.0,
        seed=seed,
        effect=effect,
        covariates={},
        bin_s=0.1,
        **rows_kwargs,
    )


def _with_coefficients(fit, values: dict, covariance: dict):
    """The fit with its one record's coefficients and covariance entries set
    by hand: ``values`` name -> coefficient, ``covariance`` (name, name) ->
    entry (set on both sides)."""
    (record,) = fit.records
    coef = list(record.coef)
    vcov = [list(row) for row in record.vcov]
    for name, value in values.items():
        coef[record.coef_names.index(name)] = value
    for (one, two), value in covariance.items():
        i, j = record.coef_names.index(one), record.coef_names.index(two)
        vcov[i][j] = vcov[j][i] = value
    changed = record.__class__(**{**record.__dict__, "coef": coef, "vcov": vcov})
    return fit._replace(records=[changed])


def test_the_value_slope_in_rewarded_time_by_hand() -> None:
    """Q-surprise with its coefficients set by hand: the value's ``a`` = 0.4
    per SD of the value over the bins and the product's ``b`` = -0.3 per SD of
    the product over the bins, var 0.04 and 0.09, covariance -0.05. Per raw
    unit of value the slope in rewarded time is ``a / sd_v + b / sd_p`` with
    the variance ``0.04 / sd_v^2 + 0.09 / sd_p^2 - 0.1 / (sd_v sd_p)``; per
    SD of the value over the bins it is that times ``sd_v``, per SD of the
    value over the visits that times the visits' SD (the SDs by hand from the
    rows; simulation rows)."""
    cohort = _value_cohort(seed=91)
    fit = rate_fit.fit_visit_rate(
        cohort,
        model=rate_models.on_b4("Q-surprise"),
        kind="SWR",
        settings=VALUE_SETTINGS,
    )
    a, b = 0.4, -0.3
    fit = _with_coefficients(
        fit,
        {rate_models.VALUE: a, rate_models.REW_X_VALUE: b},
        {
            (rate_models.VALUE, rate_models.VALUE): 0.04,
            (rate_models.REW_X_VALUE, rate_models.REW_X_VALUE): 0.09,
            (rate_models.VALUE, rate_models.REW_X_VALUE): -0.05,
        },
    )
    rows = pd.concat([c.rows for c in cohort.values()], ignore_index=True)
    visits = rows.drop_duplicates(["epoch", "well_visit_id"])[rate_models.VALUE]
    product = rows[rate_models.REWARD] * (rows[rate_models.VALUE] - visits.mean())
    sd_v, sd_p = rows[rate_models.VALUE].std(ddof=0), product.std(ddof=0)
    visit_sd = visits.std(ddof=0)
    (record,) = fit.records
    design = fit.design_of(record)
    assert design.column_sd(rate_models.VALUE) == pytest.approx(sd_v)
    assert design.column_sd(rate_models.REW_X_VALUE) == pytest.approx(sd_p)
    raw = a / sd_v + b / sd_p
    raw_variance = 0.04 / sd_v**2 + 0.09 / sd_p**2 + 2 * -0.05 / (sd_v * sd_p)
    estimand = vst.VALUE_IN_REWARDED_TIME
    for scale, factor in (
        ("per_raw_unit", 1.0),
        ("per_bin_sd", sd_v),
        ("per_visit_sd", visit_sd),
    ):
        (row,) = unit_estimands(fit, estimand, scale=scale).itertuples()
        assert row.estimand_id == estimand and row.scale == scale
        assert row.estimate == pytest.approx(raw * factor, rel=1e-10), scale
        assert row.variance == pytest.approx(raw_variance * factor**2, rel=1e-10)
        assert row.se == pytest.approx(np.sqrt(raw_variance) * factor, rel=1e-10)
        assert row.why_no_value == ""
    # per raw unit it is the sum of the two readings; its variance is not
    # the sum of theirs (the covariance enters)
    value, rew_x = (
        unit_estimands(fit, name, scale="per_raw_unit").iloc[0]
        for name in (rate_models.VALUE, rate_models.REW_X_VALUE)
    )
    (row,) = unit_estimands(fit, estimand, scale="per_raw_unit").itertuples()
    assert row.estimate == pytest.approx(value["estimate"] + rew_x["estimate"])
    assert row.variance < value["variance"] + rew_x["variance"]


def test_a_model_without_the_product_has_no_value_slope_in_rewarded_time() -> None:
    """Q-value's value slope is one slope for all time: the reading is
    refused, with the reason (simulation rows)."""
    fit = rate_fit.fit_visit_rate(
        _value_cohort(seed=92),
        model=rate_models.on_b4("Q-value"),
        kind="SWR",
        settings=VALUE_SETTINGS,
    )
    with pytest.raises(ValueError, match="one slope for all time"):
        unit_estimands(fit, vst.VALUE_IN_REWARDED_TIME)


def test_the_value_slope_in_rewarded_time_without_a_coefficient_says_why() -> None:
    """A unit whose fitter left the product out has no value: the reason
    names the coefficient (simulation rows)."""
    fit = rate_fit.fit_visit_rate(
        _value_cohort(seed=93),
        model=rate_models.on_b4("Q-surprise"),
        kind="SWR",
        settings=VALUE_SETTINGS,
    )
    fit = _with_coefficients(fit, {rate_models.REW_X_VALUE: np.nan}, {})
    (row,) = unit_estimands(fit, vst.VALUE_IN_REWARDED_TIME).itertuples()
    assert np.isnan(row.estimate)
    assert row.why_no_value == rate_models.coefficient_left_out(
        fit.records[0], [rate_models.REW_X_VALUE]
    )


def test_the_value_slope_in_rewarded_time_over_animals_and_days() -> None:
    """The reading is summarized like the other values: for each kind and
    their difference over the animals, and spread over days (simulation)."""
    keys = [(f"rat{a}", f"2020010{d}", "02_r1") for a in range(2) for d in (1, 2)]
    cohort = _value_cohort(seed=94, keys=keys)
    estimand = vst.VALUE_IN_REWARDED_TIME
    tables = {}
    for fit_by in ("animal", "day"):
        settings = dataclasses.replace(VALUE_SETTINGS, fit_by=fit_by)
        fit = rate_fit.fit_visit_rate(
            cohort, model=rate_models.on_b4("Q-surprise"), kind="SWR", settings=settings
        )
        tables[fit_by] = unit_estimands(fit, estimand, scale="per_raw_unit")
        assert np.isfinite(tables[fit_by]["estimate"]).all()
    values = tables["animal"]
    both = pd.concat([values, values.assign(kind="No SWR", estimate=0.0)])
    summary = summarize_estimands(both, n_draws=50, seed=0).set_index("tested")
    assert set(summary["estimand_id"]) == {estimand}
    assert summary.loc["SWR", "estimate"] == pytest.approx(values["estimate"].mean())
    assert summary.loc[DIFFERENCE, "estimate"] == pytest.approx(
        values["estimate"].mean()
    )
    spread = spread_over_days(tables["day"]).set_index("animal")
    for animal, own in tables["day"].groupby("animal"):
        assert spread.loc[animal, "n_days"] == 2
        assert spread.loc[animal, "day_mean"] == pytest.approx(own["estimate"].mean())


#: The planted value slopes per raw unit of value: ``a`` with no reward
#: delivered, ``b`` the change after it; the slope in rewarded time is
#: ``a + b`` = -0.5.
PLANTED_A, PLANTED_B = 1.0, -1.5


@pytest.mark.slow
def test_a_planted_value_slope_in_rewarded_time_is_recovered() -> None:
    """Twenty sessions, each its own unit, where nearly all events start in
    rewarded time (a visit rewarded with chance 0.95, the pump 0.1 to 0.2 s
    after the first poke-in), with ``a`` and ``b`` planted
    (:data:`PLANTED_A`, :data:`PLANTED_B`): per raw unit of value the slope in
    rewarded time reads ``a + b`` with a calibrated interval (at least 17 of
    the 20 intervals of estimate +/- 1.96 SE hold it), and in every session
    its interval is narrower than those of ``a`` and ``b`` (simulation)."""
    keys = [("rat", f"202001{d:02d}", "02_r1") for d in range(1, 21)]
    cohort = _value_cohort(
        seed=95,
        keys=keys,
        effect=lambda r: (PLANTED_A + PLANTED_B * r[rate_models.REWARD])
        * (r[rate_models.VALUE] - 0.5),
        p_reward=0.95,
        pump_delay_s=(0.1, 0.2),
    )
    rows = pd.concat([c.rows for c in cohort.values()], ignore_index=True)
    rewarded = rows[rate_models.REWARD] == 1
    assert rows.loc[rewarded, "count"].sum() > 0.9 * rows["count"].sum()
    settings = dataclasses.replace(VALUE_SETTINGS, fit_by="session")
    fit = rate_fit.fit_visit_rate(
        cohort, model=rate_models.on_b4("Q-surprise"), kind="SWR", settings=settings
    )
    assert all(r.status == CONVERGED for r in fit.records)
    read = {
        name: unit_estimands(fit, name, scale="per_raw_unit").set_index("session_date")
        for name in (
            vst.VALUE_IN_REWARDED_TIME,
            rate_models.VALUE,
            rate_models.REW_X_VALUE,
        )
    }
    rewarded_slope = read[vst.VALUE_IN_REWARDED_TIME]
    z = (rewarded_slope["estimate"] - (PLANTED_A + PLANTED_B)) / rewarded_slope["se"]
    assert int((z.abs() < 1.96).sum()) >= 17, z.round(2).tolist()
    assert abs(z.mean()) < 3 / np.sqrt(len(z)), z.mean()
    for name in (rate_models.VALUE, rate_models.REW_X_VALUE):
        assert (rewarded_slope["se"] < read[name]["se"]).all(), name


#: The three numbers of the value part (D43), each on the value's scales.
THREE = ("value_in_rewarded_time", "value_in_unrewarded_time")
DIFFERENCE_ID = "value_rewarded_less_unrewarded"


def test_the_three_value_numbers_are_one_set_on_every_scale() -> None:
    """With the coefficients of the hand case (a = 0.4, b = -0.3 per SD of
    their own columns, var 0.04 and 0.09, cov -0.05): on every scale the
    slope in rewarded time is the slope in unrewarded time plus their
    difference; per raw unit of value the slope in unrewarded time is
    ``a / sd_v`` (variance ``0.04 / sd_v^2``) and the difference ``b / sd_p``
    (variance ``0.09 / sd_p^2``), each times ``sd_v`` per SD over the bins
    and times the visits' SD per SD over the visits; the slope in unrewarded
    time is the value's own reading (simulation rows)."""
    cohort = _value_cohort(seed=91)
    fit = rate_fit.fit_visit_rate(
        cohort,
        model=rate_models.on_b4("Q-surprise"),
        kind="SWR",
        settings=VALUE_SETTINGS,
    )
    a, b = 0.4, -0.3
    fit = _with_coefficients(
        fit,
        {rate_models.VALUE: a, rate_models.REW_X_VALUE: b},
        {
            (rate_models.VALUE, rate_models.VALUE): 0.04,
            (rate_models.REW_X_VALUE, rate_models.REW_X_VALUE): 0.09,
            (rate_models.VALUE, rate_models.REW_X_VALUE): -0.05,
        },
    )
    rows = pd.concat([c.rows for c in cohort.values()], ignore_index=True)
    visits = rows.drop_duplicates(["epoch", "well_visit_id"])[rate_models.VALUE]
    product = rows[rate_models.REWARD] * (rows[rate_models.VALUE] - visits.mean())
    sd_v, sd_p = rows[rate_models.VALUE].std(ddof=0), product.std(ddof=0)
    for scale, factor in (
        ("per_raw_unit", 1.0),
        ("per_bin_sd", sd_v),
        ("per_visit_sd", visits.std(ddof=0)),
    ):
        read = {
            name: unit_estimands(fit, name, scale=scale).iloc[0]
            for name in (*THREE, DIFFERENCE_ID, rate_models.VALUE)
        }
        rewarded, unrewarded, difference = (read[n] for n in (*THREE, DIFFERENCE_ID))
        assert rewarded["estimate"] == pytest.approx(
            unrewarded["estimate"] + difference["estimate"], rel=1e-12
        ), scale
        assert unrewarded["estimate"] == pytest.approx(a / sd_v * factor, rel=1e-10)
        assert unrewarded["variance"] == pytest.approx(
            0.04 / sd_v**2 * factor**2, rel=1e-10
        )
        assert difference["estimate"] == pytest.approx(b / sd_p * factor, rel=1e-10)
        assert difference["variance"] == pytest.approx(
            0.09 / sd_p**2 * factor**2, rel=1e-10
        )
        for column in ("estimate", "variance", "se", "why_no_value"):
            assert unrewarded[column] == read[rate_models.VALUE][column], (
                scale,
                column,
            )
        assert (difference["why_no_value"], unrewarded["why_no_value"]) == ("", "")
    other = rate_fit.fit_visit_rate(
        _value_cohort(seed=92),
        model=rate_models.on_b4("Q-value"),
        kind="SWR",
        settings=VALUE_SETTINGS,
    )
    for name in (THREE[1], DIFFERENCE_ID):
        with pytest.raises(ValueError, match="one slope for all time"):
            unit_estimands(other, name)


def test_a_planted_value_slope_in_rewarded_time_where_the_sds_differ() -> None:
    """A reward share near one half (each visit rewarded with chance 0.5), so
    that the product's SD over the bins is clearly not the value's; planted
    ``a`` = 1 and ``b`` = -3 per raw unit of value. The three numbers recover
    ``a + b``, ``a`` and ``b`` within 3 SE per raw unit of value; a sum that
    added the fitted per-SD coefficients without taking the product to the
    value's SD would miss ``a + b`` by ``b (1 - sd_p / sd_v)``, more than 4
    SE here (simulation)."""
    a, b = 1.0, -3.0
    cohort = _value_cohort(
        seed=96,
        effect=lambda r: (a + b * r[rate_models.REWARD]) * (r[rate_models.VALUE] - 0.5),
        p_reward=0.5,
    )
    fit = rate_fit.fit_visit_rate(
        cohort,
        model=rate_models.on_b4("Q-surprise"),
        kind="SWR",
        settings=VALUE_SETTINGS,
    )
    (record,) = fit.records
    assert record.status == CONVERGED
    design = fit.design_of(record)
    ratio = design.column_sd(rate_models.REW_X_VALUE) / design.column_sd(
        rate_models.VALUE
    )
    assert abs(1.0 - ratio) > 0.2, ratio
    read = {
        name: unit_estimands(fit, name, scale="per_raw_unit").iloc[0]
        for name in (*THREE, DIFFERENCE_ID)
    }
    for name, truth in zip((*THREE, DIFFERENCE_ID), (a + b, a, b), strict=True):
        assert abs(read[name]["estimate"] - truth) < 3 * read[name]["se"], name
    assert abs(b * (1.0 - ratio)) > 4 * read[THREE[0]]["se"]


# --- The reward effect at the events' times (D51) -------------------------------------

#: One session with few events (simulation rows, 0.1 s bins).
FEW_KEY = ("rat", "20200101", "02_r1")


def _few_events_cohort() -> dict:
    """One session of 30 visits whose counts are zero but at five bins: one
    event at four bins, two at one (simulation rows)."""
    (cohort,) = planted_cohort(
        [FEW_KEY], n_visits=30, total=1500.0, seed=31, bin_s=0.1
    ).values()
    rows = cohort.rows.assign(**{rate_models.RESPONSE: 0.0})
    at = np.random.default_rng(1).choice(len(rows), 5, replace=False)
    rows.loc[at, rate_models.RESPONSE] = [2.0, 1.0, 1.0, 1.0, 1.0]
    return {FEW_KEY: rate_models.CohortRows("SWR", rows, {})}


def _event_bins(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The times since arrival (s) of the bins with events and their counts."""
    has = rows[rate_models.RESPONSE].to_numpy(dtype=float) > 0
    return (
        rows.loc[has, rate_models.ARRIVAL].to_numpy(dtype=float),
        rows.loc[has, rate_models.RESPONSE].to_numpy(dtype=float),
    )


def _curve_coefficients(fit) -> list[str]:
    """The reward-effect curve's coefficient names in a fit of one unit."""
    (record,) = fit.records
    design = fit.design_of(record)
    columns = design.by_name[rate_models.REWARD_EFFECT_TERM].columns
    return [design.coef_names[j] for j in columns]


def test_the_reward_at_event_times_by_hand() -> None:
    """B3 with ``rew`` and the curve's coefficients set by hand, and their
    covariance diagonal by hand. The reading is ``rew`` plus the curve at
    each event's bin, averaged over the events (a bin of two events counts
    twice): by hand from the curve at the event times
    (``rate.readings.reward_effect_rows``), its variance ``w' V w`` with ``w`` the
    mean of those rows; the same on both bin scales (a 0/1 column), none per
    SD over the visits (simulation rows)."""
    cohort = _few_events_cohort()
    fit = rate_fit.fit_visit_rate(
        cohort, model="B3", kind="SWR", settings=VALUE_SETTINGS
    )
    (record,) = fit.records
    assert record.kept
    curve = _curve_coefficients(fit)
    assert len(curve) >= 3
    values = {
        rate_models.REWARD: 0.3,
        **{n: 0.1 * (j - 2) for j, n in enumerate(curve)},
    }
    variances = {
        rate_models.REWARD: 0.04,
        **{n: 0.01 * (j + 1) for j, n in enumerate(curve)},
    }
    names = [rate_models.REWARD, *curve]
    covariance = {
        (a, b): (variances[a] if a == b else 0.0) for a in names for b in names
    }
    fit = _with_coefficients(fit, values, covariance)
    (record,) = fit.records
    design = fit.design_of(record)
    times, counts = _event_bins(cohort[FEW_KEY].rows)
    assert counts.sum() == 6
    rows = rate_readings.reward_effect_rows(design, times, VALUE_SETTINGS)
    on_fit = np.stack([design.contrast_on(r, record.coef_names) for r in rows])
    w = counts @ on_fit / counts.sum()
    beta, vcov = np.asarray(record.coef), np.asarray(record.vcov)
    expected = float(w @ beta)
    variance = float(w @ vcov @ w)
    # by hand on the named coefficients: rew plus the mean of the curve
    curve_at = on_fit[:, [record.coef_names.index(n) for n in curve]]
    assert expected == pytest.approx(
        0.3 + counts @ (curve_at @ [values[n] for n in curve]) / counts.sum()
    )
    assert variance == pytest.approx(
        0.04
        + sum(
            (counts @ curve_at[:, j] / counts.sum()) ** 2 * variances[n]
            for j, n in enumerate(curve)
        )
    )
    for scale in ("per_bin_sd", "per_raw_unit"):
        (row,) = unit_estimands(
            fit, vst.REWARD_AT_EVENT_TIMES, scale=scale, cohort=cohort
        ).itertuples()
        assert row.estimand_id == vst.REWARD_AT_EVENT_TIMES and row.why_no_value == ""
        assert row.estimate == pytest.approx(expected, rel=1e-10), scale
        assert row.variance == pytest.approx(variance, rel=1e-10)
        assert row.se == pytest.approx(np.sqrt(variance), rel=1e-10)
    (row,) = unit_estimands(
        fit, vst.REWARD_AT_EVENT_TIMES, scale="per_visit_sd", cohort=cohort
    ).itertuples()
    assert np.isnan(row.estimate) and row.why_no_value.startswith(
        rate_models.NO_VISIT_SD
    )


def test_the_reward_at_event_times_needs_the_rows_and_the_curve() -> None:
    """Without the cohort rows the reading is refused; B2 has no curve, and
    the reading is refused as every reading of a term the model lacks
    (simulation rows)."""
    cohort = _few_events_cohort()
    fit = rate_fit.fit_visit_rate(
        cohort, model="B3", kind="SWR", settings=VALUE_SETTINGS
    )
    with pytest.raises(ValueError, match="cohort rows"):
        unit_estimands(fit, vst.REWARD_AT_EVENT_TIMES)
    b2 = rate_fit.fit_visit_rate(
        cohort, model="B2", kind="SWR", settings=VALUE_SETTINGS
    )
    with pytest.raises(ValueError, match="no coefficient of"):
        unit_estimands(b2, vst.REWARD_AT_EVENT_TIMES, cohort=cohort)


def test_a_unit_without_an_event_of_the_kind_says_why() -> None:
    """A session with no event in its unit: its B3 fit is not kept, with its
    reason; a kept fit read on rows without an event (the same bins, every
    count zero) has no value, with the reason (simulation rows)."""
    cohort = _few_events_cohort()
    fit = rate_fit.fit_visit_rate(
        cohort, model="B3", kind="SWR", settings=VALUE_SETTINGS
    )
    rows = cohort[FEW_KEY].rows.assign(**{rate_models.RESPONSE: 0.0})
    empty = {FEW_KEY: rate_models.CohortRows("SWR", rows, {})}
    (row,) = unit_estimands(fit, vst.REWARD_AT_EVENT_TIMES, cohort=empty).itertuples()
    assert np.isnan(row.estimate)
    assert row.why_no_value == rate_models.no_value(
        rate_models.VALUE_NOT_FINITE, "the unit has no event of the kind"
    )
    unfitted = rate_fit.fit_visit_rate(
        empty, model="B3", kind="SWR", settings=VALUE_SETTINGS
    )
    (row,) = unit_estimands(
        unfitted, vst.REWARD_AT_EVENT_TIMES, cohort=empty
    ).itertuples()
    assert np.isnan(row.estimate)
    assert row.why_no_value == rate_models.fit_not_kept(unfitted.records[0])


def test_bins_without_events_early_in_the_visit_move_rew_but_not_the_reading() -> None:
    """The same reward effect over time since arrival, read in two designs:
    the session's bins, and the same bins plus copies, without events, of its
    rewarded bins in the first second. The curve is centered on each
    design's rewarded bins, so ``rew`` (the effect averaged over the bins)
    moves with the added bins; the effect at the events' times does not (to
    the bit, up to rounding). The coefficients of the second design are those
    that give the same effect at every time (least squares on a grid of the
    curve's axis; simulation rows)."""
    cohort = _few_events_cohort()
    rows = cohort[FEW_KEY].rows
    early = rows[(rows[rate_models.REWARD] == 1) & (rows[rate_models.ARRIVAL] < 1.0)]
    assert len(early) > 20
    more = pd.concat(
        [
            rows,
            early.assign(**{rate_models.RESPONSE: 0.0}),
            early.assign(**{rate_models.RESPONSE: 0.0}),
        ],
        ignore_index=True,
    )
    padded = {FEW_KEY: rate_models.CohortRows("SWR", more, {})}
    fits = {
        name: rate_fit.fit_visit_rate(
            c, model="B3", kind="SWR", settings=VALUE_SETTINGS
        )
        for name, c in (("plain", cohort), ("padded", padded))
    }
    (plain,), (other,) = (f.records for f in fits.values())
    grid = np.geomspace(0.05, 60.0, 80)
    effect = {}
    for name, fit in fits.items():
        (record,) = fit.records
        design = fit.design_of(record)
        rows_at = rate_readings.reward_effect_rows(design, grid, VALUE_SETTINGS)
        effect[name] = np.stack(
            [design.contrast_on(r, record.coef_names) for r in rows_at]
        )
    used = [rate_models.REWARD, *_curve_coefficients(fits["padded"])]
    at = [other.coef_names.index(n) for n in used]
    target = effect["plain"] @ np.asarray(plain.coef)
    solved, *_ = np.linalg.lstsq(effect["padded"][:, at], target, rcond=None)
    np.testing.assert_allclose(effect["padded"][:, at] @ solved, target, atol=1e-8)
    moved = _with_coefficients(fits["padded"], dict(zip(used, solved, strict=True)), {})
    reading = {
        name: unit_estimands(fit, vst.REWARD_AT_EVENT_TIMES, cohort=c).iloc[0]
        for name, fit, c in (
            ("plain", fits["plain"], cohort),
            ("padded", moved, padded),
        )
    }
    assert reading["padded"]["estimate"] == pytest.approx(
        reading["plain"]["estimate"], abs=1e-8
    )
    rew = {
        name: unit_estimands(fit, REWARD_ESTIMAND).iloc[0]["estimate"]
        for name, fit in (("plain", fits["plain"]), ("padded", moved))
    }
    assert abs(rew["padded"] - rew["plain"]) > 0.05, rew


def test_a_planted_reward_curve_is_recovered_at_the_events_times() -> None:
    """Three sessions of one animal with a planted reward level and a planted
    reward-by-time curve: the log rate ratio of rewarded to unrewarded time is
    ``log 1.5 - 1.2 exp(-t / 1.5)``. The reading's truth is that ratio averaged
    over the drawn events' times (every event of the kind, rewarded or not):
    its interval of 3 SE holds it (simulation)."""

    def curve(t):
        return -1.2 * np.exp(-np.asarray(t, dtype=float) / 1.5)

    keys = [("rat", "20200101", e) for e in ("02_r1", "04_r2", "06_r3")]
    cohort = planted_cohort(
        keys,
        n_visits=60,
        total=2500.0,
        seed=41,
        bin_s=0.1,
        effect=lambda r: r[rate_models.REWARD].to_numpy()
        * curve(r[rate_models.ARRIVAL]),
    )
    fit = rate_fit.fit_visit_rate(
        cohort, model="B3", kind="SWR", settings=VALUE_SETTINGS
    )
    (record,) = fit.records
    assert record.status == CONVERGED
    times, counts = zip(*(_event_bins(c.rows) for c in cohort.values()), strict=True)
    times, counts = np.concatenate(times), np.concatenate(counts)
    truth = np.log(1.5) + counts @ curve(times) / counts.sum()
    (row,) = unit_estimands(
        fit, vst.REWARD_AT_EVENT_TIMES, scale="per_raw_unit", cohort=cohort
    ).itertuples()
    assert abs(row.estimate - truth) < 3 * row.se, (row.estimate, truth, row.se)


def test_the_curve_over_animals_has_the_swr_less_no_swr_curve():
    """Both kinds on one grid: a third curve, ``kind`` "SWR minus No SWR",
    each unit's SWR curve less its No SWR curve, summarized as a kind's curve
    is (the mean over the animals, the t interval, a simultaneous band at
    least as wide); a unit with one kind only has no difference and is
    counted, as the scalar difference counts it (``NO_ROW_OF_A_KIND``)."""
    from scipy.stats import t as student_t

    from continuum_swr_replay.analysis.replay_models.declared_tests import DIFFERENCE
    from continuum_swr_replay.analysis.replay_models.series_readings import (
        NO_ROW_OF_A_KIND,
        NO_VALUE_COUNT_COLUMNS,
    )

    swr = _made_up_curves("animal", FIVE)
    difference = np.array([0.5, -0.25, 1.0])
    no_swr_values = {
        key: list(np.asarray(curve) - difference)
        for key, curve in FIVE.items()
        if key != ("rat4", "")
    }
    no_swr = _made_up_curves("animal", no_swr_values).assign(kind="No SWR")
    over = curve_over_animals(pd.concat([swr, no_swr]), n_draws=500, seed=0)
    assert set(over["kind"]) == {"SWR", "No SWR", DIFFERENCE}
    rows = over[over["kind"] == DIFFERENCE].sort_values("point")
    # every animal with both kinds differs by exactly ``difference``
    np.testing.assert_allclose(rows["estimate"], difference)
    np.testing.assert_allclose(rows["pointwise_low"], difference)
    assert (rows["n_animals"] == 4).all()
    assert (rows["n_units_without_value"] == 1).all()
    assert (rows[NO_VALUE_COUNT_COLUMNS[NO_ROW_OF_A_KIND]] == 1).all()
    # a varying difference: the t interval over the animals, the band wider
    varied = {
        key: list(np.asarray(c) - difference * (1 + 0.1 * i))
        for i, (key, c) in enumerate(FIVE.items())
    }
    no_swr = _made_up_curves("animal", varied).assign(kind="No SWR")
    over = curve_over_animals(pd.concat([swr, no_swr]), n_draws=500, seed=0)
    rows = over[over["kind"] == DIFFERENCE].sort_values("point")
    diffs = np.array([difference * (1 + 0.1 * i) for i in range(5)])
    half = student_t.ppf(0.975, 4) * diffs.std(axis=0, ddof=1) / np.sqrt(5)
    np.testing.assert_allclose(rows["estimate"], diffs.mean(axis=0))
    np.testing.assert_allclose(rows["pointwise_high"], diffs.mean(axis=0) + half)
    assert (rows["low"] <= rows["pointwise_low"] + 1e-12).all()
    assert (rows["high"] >= rows["pointwise_high"] - 1e-12).all()


def test_no_difference_curve_without_both_kinds_on_one_grid():
    swr = _made_up_curves("animal", FIVE)
    other = _made_up_curves("animal", FIVE, points=(0.5, 1.0, 3.0)).assign(
        kind="No SWR"
    )
    for table in (swr, pd.concat([swr, other])):
        over = curve_over_animals(table, n_draws=200, seed=0)
        assert "SWR minus No SWR" not in set(over["kind"])
