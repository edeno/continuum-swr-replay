"""The visit rate model's curves and values (``rate/visit_rate_statistics.py``)."""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.regression.contrasts import evaluate_contrast
from continuum_swr_replay.analysis.regression.newton import CONVERGED
from continuum_swr_replay.analysis.regression.units import unit_summary
from continuum_swr_replay.analysis.replay_models.declared_tests import DIFFERENCE
from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr
from continuum_swr_replay.analysis.replay_models.rate import (
    visit_rate_scenarios as scenarios,
)
from continuum_swr_replay.analysis.replay_models.rate.visit_rate_statistics import (
    axis_count_table,
    clock_curves,
    difference_curve_band,
    difference_curves,
    lag_curve_band,
    lag_curves,
    summarize_estimands,
    unit_estimands,
)
from continuum_swr_replay.analysis.replay_models.visit_design import (
    REWARD_LAG_COLUMNS,
)
from continuum_swr_replay.analysis.shared_statistics import estimand_summary

CLOCKS = scenarios.PlantedClocks(
    arrival=lambda s: 1.5 * (1.0 - np.exp(-np.asarray(s) / 1.5)),
    leaving=lambda u: -1.0 * np.exp(-np.asarray(u) / 0.3),
)
SETTINGS = vr.VisitRateSettings(fit_by="session")
COEFFICIENT = vr.VisitRateSettings(fit_by="session", reward_form="coefficient")
COEF = vr.SECONDARY_ESTIMAND


@pytest.fixture
def cohort(make_visit_rows, cohort_of):
    """Three sessions with counts from a constant ratio of 1.3, and a fourth
    with no event."""
    rng = np.random.default_rng(5)
    out = {}
    for i in range(3):
        key = (f"rat{i}", "20200101", "02_r1")
        rows = make_visit_rows(key, n_visits=60, seed=60 + i, length_s=(1.5, 12.0))
        truth = scenarios.constant_ratio(rows, CLOCKS, log_ratio=np.log(1.3), total=500)
        rows["count"] = rng.poisson(truth.expected).astype(float)
        out[key] = cohort_of(rows, "SWR")
    key = ("rat0", "20200102", "02_r1")
    out[key] = cohort_of(make_visit_rows(key, n_visits=20, seed=70), "SWR")
    return out


def test_the_value_is_the_reward_coefficient(cohort) -> None:
    """The coefficient form's value in each unit is its reward coefficient,
    with the variance ``c' V c``; the session without an event has no fit and
    no value. The by-outcome form has no value."""
    fit = vr.fit_visit_rate(
        cohort, model="A", kind="SWR", settings=COEFFICIENT, allow_provisional="test"
    )
    values = unit_estimands(fit).set_index(["animal", "session_date"])
    assert set(values["estimand_id"]) == {COEF}
    for record in fit.records:
        at = (record.animal, record.session_date)
        if record.status != CONVERGED:
            assert record.no_fit == "no_events"
            assert np.isnan(values.loc[at, "estimate"])
            continue
        j = record.coef_names.index(vr.REWARD)
        assert values.loc[at, "estimate"] == pytest.approx(record.coef[j], rel=1e-12)
        assert values.loc[at, "variance"] == pytest.approx(record.vcov[j][j])
    assert sum(r.status == CONVERGED for r in fit.records) == 3
    by_outcome = vr.fit_visit_rate(
        cohort, model="A", kind="SWR", settings=SETTINGS, allow_provisional="test"
    )
    with pytest.raises(ValueError, match="no scalar value"):
        unit_estimands(by_outcome)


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
                        "estimand_id": COEF,
                        "estimate": rng.normal(0.3, 0.2),
                        "variance": 0.01,
                        "se": 0.1,
                        "settings": "same",
                    }
                )
    return pd.DataFrame(rows)


def test_difference_between_kinds() -> None:
    """Each kind is ``estimand_summary`` of its session values; the
    difference is ``estimand_summary`` of the per-session differences,
    over the sessions where both kinds have a value."""
    swr, no_swr = _values("SWR", 0), _values("No SWR", 1)
    no_swr.loc[0, "estimate"] = np.nan  # one session without a No SWR value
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


def test_lag_curves_and_their_band(cohort) -> None:
    fit = vr.fit_visit_rate(
        cohort, model="D", kind="SWR", settings=SETTINGS, allow_provisional="test"
    )
    curves = lag_curves(fit, seed=0)
    assert len(curves) == len(fit.records) * len(vr.LAGS)
    fitted = curves.dropna(subset=["estimate"])
    assert len(fitted) == 3 * len(vr.LAGS)
    assert (fitted["low"] < fitted["estimate"]).all()
    assert (fitted["estimate"] < fitted["high"]).all()
    band = lag_curve_band(curves, n_draws=200, seed=1)
    assert band.estimate.shape == (len(vr.LAGS),)
    assert np.all(band.low < band.high)
    with pytest.raises(ValueError, match="model A"):
        unit_estimands(fit)


def _two_days(make_visit_rows, cohort_of) -> dict:
    """Two animals of two days, each day two sessions, counts from a constant
    ratio of 1.3."""
    rng = np.random.default_rng(9)
    out = {}
    for a in range(2):
        for d in range(2):
            for epoch in ("02_r1", "04_r2"):
                key = (f"rat{a}", f"2020010{d}", epoch)
                rows = make_visit_rows(
                    key, n_visits=50, seed=len(out) + 90, length_s=(1.5, 12.0)
                )
                truth = scenarios.constant_ratio(
                    rows, CLOCKS, log_ratio=np.log(1.3), total=400
                )
                rows["count"] = rng.poisson(truth.expected).astype(float)
                out[key] = cohort_of(rows, "SWR")
    return out


@pytest.mark.parametrize(
    ("fit_by", "n_units"), [("session", 8), ("day", 4), ("animal", 2)]
)
def test_unit_estimands_at_each_unit(
    make_visit_rows, cohort_of, fit_by, n_units
) -> None:
    """One row per unit, keyed by the unit; each value is the contrast mapped
    onto the unit's coefficients by name (the baseline copies are not read);
    the summary is ``unit_summary`` at the unit."""
    cohort = _two_days(make_visit_rows, cohort_of)
    settings = dataclasses.replace(COEFFICIENT, fit_by=fit_by)
    fit = vr.fit_visit_rate(
        cohort, model="A", kind="SWR", settings=settings, allow_provisional="test"
    )
    values = unit_estimands(fit)
    assert len(values) == n_units
    assert (values["fit_by"] == fit_by).all()
    (contrast,) = vr.declared_contrasts(fit.design, settings).values()
    record = fit.records[-1]
    got = values[
        (values["animal"] == record.animal)
        & (values["session_date"] == record.session_date)
        & (values["epoch"] == record.epoch)
    ].set_index("estimand_id")
    on_fit = fit.design.contrast_on(contrast, record.coef_names)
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


def test_values_of_mixed_units_are_refused(make_visit_rows, cohort_of) -> None:
    """Records of a day and of an animal are not reduced together; a fit
    whose records are of another unit than its setting is refused."""
    cohort = _two_days(make_visit_rows, cohort_of)
    tables = []
    for fit_by in ("day", "animal"):
        settings = dataclasses.replace(COEFFICIENT, fit_by=fit_by)
        fit = vr.fit_visit_rate(
            cohort, model="A", kind="SWR", settings=settings, allow_provisional="test"
        )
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


def _hand_rows() -> list[pd.DataFrame]:
    """Two sessions of hand-made rows. Session 1: visit 1 rewarded, its rows
    at 0.05, 0.15 and 0.12 s since arrival (0.1, 0.1 and 0.05 at-risk s;
    1.0, 0.9 and 0.88 s before leaving); visit 2 omitted, at 0.08 s (0.5 s
    before leaving) and at 25 s, beyond the arrival clock's range (0.05 s
    before leaving), 0.1 s each. Session 2: visit 1 (the same id, another
    visit) rewarded, at 0.01 s (2.95 s before leaving) and 0.2 s (3.5 s,
    beyond the leaving clock's range), 0.1 s each. Lag 1 of the outcome
    history is the last outcome; lag 2 is its opposite; lags 3 to 10 are 1."""
    columns = [vr.UNIT, vr.ARRIVAL, vr.LEAVING, vr.REWARD, vr.EXPOSURE]
    first = pd.DataFrame(
        [
            (1, 0.05, 1.0, 1.0, 0.1),
            (1, 0.15, 0.9, 1.0, 0.1),
            (1, 0.12, 0.88, 1.0, 0.05),
            (2, 0.08, 0.5, 0.0, 0.1),
            (2, 25.0, 0.05, 0.0, 0.1),
        ],
        columns=columns,
    )
    second = pd.DataFrame(
        [(1, 0.01, 2.95, 1.0, 0.1), (1, 0.2, 3.5, 1.0, 0.1)], columns=columns
    )
    for rows in (first, second):
        rows[REWARD_LAG_COLUMNS[0]] = rows[vr.REWARD]
        rows[REWARD_LAG_COLUMNS[1]] = 1.0 - rows[vr.REWARD]
        for column in REWARD_LAG_COLUMNS[2:]:
            rows[column] = 1.0
    return [first, second]


def _at(counted: dict, point: float) -> dict[str, float]:
    """Each outcome's visits and at-risk s at one grid point."""
    j = counted["grid"].index(point)
    return {
        f"{name}_{measure}": counted[measure][name][j]
        for name in ("omitted", "rewarded")
        for measure in ("visits", "at_risk_s")
    }


def _hand(omitted: tuple = (0, 0.0), rewarded: tuple = (0, 0.0)) -> dict:
    """The hand counts of one point, as :func:`_at` gives them."""
    return {
        "omitted_visits": omitted[0],
        "omitted_at_risk_s": omitted[1],
        "rewarded_visits": rewarded[0],
        "rewarded_at_risk_s": rewarded[1],
    }


def test_counts_along_the_axis_by_hand() -> None:
    """The counts of :func:`_hand_rows`, worked by hand: a point holds the
    rows from it to the next point and the last point the rows at or beyond
    it; a visit is counted in each session apart; model D's lag axis counts
    each lag's outcome. Every other point is zero."""
    counts = vr.axis_counts(_hand_rows(), "D")
    assert set(counts) == {vr.ARRIVAL, vr.LEAVING, vr.LAG_TERM}
    arrival = counts[vr.ARRIVAL]
    assert arrival["grid"] == vr.clock_grid(vr.ARRIVAL).tolist()
    assert _at(arrival, 0.0) == pytest.approx(_hand((1, 0.1), (2, 0.2)))
    assert _at(arrival, 0.1) == pytest.approx(_hand((0, 0.0), (1, 0.15)))
    assert _at(arrival, 0.2) == pytest.approx(_hand((0, 0.0), (1, 0.1)))
    assert _at(arrival, 20.0) == pytest.approx(_hand((1, 0.1), (0, 0.0)))
    assert sum(arrival["visits"]["rewarded"]) == 4
    assert sum(arrival["visits"]["omitted"]) == 2
    leaving = counts[vr.LEAVING]
    expected = {
        0.0: {"omitted": (1, 0.1)},
        0.5: {"omitted": (1, 0.1)},
        0.8: {"rewarded": (1, 0.05)},
        0.9: {"rewarded": (1, 0.1)},
        1.0: {"rewarded": (1, 0.1)},
        2.9: {"rewarded": (1, 0.1)},
        3.0: {"rewarded": (1, 0.1)},
    }
    for point in leaving["grid"]:
        hand = _hand(**expected.get(point, {}))
        assert _at(leaving, point) == pytest.approx(hand), point
    lags = counts[vr.LAG_TERM]
    assert lags["grid"] == list(vr.LAGS)
    assert _at(lags, 1) == pytest.approx(_hand((1, 0.2), (2, 0.45)))
    assert _at(lags, 2) == pytest.approx(_hand((2, 0.45), (1, 0.2)))
    assert _at(lags, 3) == pytest.approx(_hand((0, 0.0), (3, 0.65)))
    assert set(vr.axis_counts(_hand_rows(), "A")) == {vr.ARRIVAL, vr.LEAVING}


def test_a_time_just_below_a_grid_point_is_at_that_point() -> None:
    """A clock value a rounding error below a grid point (0.7 - 0.4) is
    counted at that point (0.3), not at the one before."""
    rows = _hand_rows()[1].iloc[[0]].assign(**{vr.ARRIVAL: 0.7 - 0.4})
    assert 0.7 - 0.4 < 0.3
    counts = vr.axis_counts([rows], "A")[vr.ARRIVAL]
    assert _at(counts, 0.3)["rewarded_visits"] == 1
    assert _at(counts, 0.2)["rewarded_visits"] == 0


@pytest.mark.parametrize("bad", [np.nan, 2.0, 0.5])
def test_an_outcome_outside_zero_and_one_is_refused(bad) -> None:
    """The counts read the last outcome as 0 or 1: a missing value or any
    other value is refused with a clear error, on the clock axes and on
    model D's lag axis."""
    rows = _hand_rows()
    clock = [rows[0].assign(**{vr.REWARD: [1.0, 1.0, 1.0, bad, 0.0]}), rows[1]]
    with pytest.raises(ValueError, match="must be 0 or 1"):
        vr.axis_counts(clock, "A")
    lag = [rows[0].assign(**{REWARD_LAG_COLUMNS[4]: bad}), rows[1]]
    vr.axis_counts(lag, "A")
    with pytest.raises(ValueError, match="must be 0 or 1"):
        vr.axis_counts(lag, "D")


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
            key, n_visits=n_visits, seed=40 + i, length_s=(1.5, 10.0)
        )
        rows["count"] = (
            rng.poisson(0.6 * rows["exposure"]).astype(float) if i == 0 else 0.0
        )
        cohort[key] = cohort_of(rows, "SWR")
    settings = dataclasses.replace(SETTINGS, fit_by="day")
    fit = vr.fit_visit_rate(
        cohort, model="A", kind="SWR", settings=settings, allow_provisional="test"
    )
    (record,) = fit.records
    kept, dropped = cohort.values()
    assert [e["n_rows"] for e in record.sessions] == [len(kept.rows["A"]), 0]
    assert sum(record.sessions[1]["rows_dropped"].values()) == len(dropped.rows["A"])
    assert record.cohort_counts[vr.AXIS_COUNTS] == vr.axis_counts([kept.rows["A"]], "A")
    table = axis_count_table(fit)
    for axis in (vr.ARRIVAL, vr.LEAVING):
        seconds = table.loc[table["axis"] == axis, "at_risk_s"].sum()
        assert seconds == pytest.approx(kept.rows["A"][vr.EXPOSURE].sum())
    assert record.cohort_counts["bins_without_ten_lags"] == sum(
        c.counts["bins_without_ten_lags"] for c in cohort.values()
    )


def test_the_count_table_is_the_records_counts(cohort) -> None:
    """Each record holds the counts of its unit's rows (``axis_counts`` of
    the sessions with rows in the fit, a session without a kept fit
    included), and the table has one row per unit, axis, point and outcome,
    with the record's numbers."""
    fit = vr.fit_visit_rate(
        cohort, model="A", kind="SWR", settings=SETTINGS, allow_provisional="test"
    )
    table = axis_count_table(fit)
    n_points = sum(vr.clock_grid(c).size for c in (vr.ARRIVAL, vr.LEAVING))
    assert len(table) == len(fit.records) * n_points * 2
    for record, rows in zip(fit.records, cohort.values(), strict=True):
        assert record.cohort_counts[vr.AXIS_COUNTS] == vr.axis_counts(
            [rows.rows["A"]], "A"
        )
    record = fit.records[0]
    rows = table[
        (table["animal"] == record.animal)
        & (table["session_date"] == record.session_date)
        & (table["axis"] == vr.ARRIVAL)
        & (table["outcome"] == "rewarded")
    ]
    counted = record.cohort_counts[vr.AXIS_COUNTS][vr.ARRIVAL]
    assert rows["point"].tolist() == counted["grid"]
    assert rows["visits"].tolist() == counted["visits"]["rewarded"]
    assert rows["at_risk_s"].tolist() == counted["at_risk_s"]["rewarded"]
    seconds = table.groupby(["animal", "session_date", "axis"])["at_risk_s"].sum()
    for (animal, date, _), total in seconds.items():
        key = (animal, date, "02_r1")
        assert total == pytest.approx(cohort[key].rows["A"][vr.EXPOSURE].sum())


@pytest.mark.parametrize(
    "settings", [SETTINGS, COEFFICIENT], ids=["by_outcome", "coefficient"]
)
def test_the_clock_curves_recover_the_planted_shape(cohort, settings) -> None:
    """The planted rise after arrival and drop before leaving: each fitted
    clock curve's difference between two times (which does not depend on the
    centering) is within three standard errors of the planted difference,
    in every unit with a fit; each estimate lies inside its simultaneous
    band and its pointwise band; the grid of each axis is the count
    table's, and every row joins one row of the counts."""
    fit = vr.fit_visit_rate(
        cohort, model="A", kind="SWR", settings=settings, allow_provisional="test"
    )
    curves = clock_curves(fit, seed=0)
    by_outcome = settings.reward_form == "by_outcome"
    expected_terms = (
        {*vr.ARRIVAL_BY_OUTCOME.values(), f"s({vr.LEAVING})"}
        if by_outcome
        else {f"s({vr.ARRIVAL})", f"s({vr.LEAVING})"}
    )
    assert set(curves["term"]) == expected_terms
    fitted = curves.dropna(subset=["estimate"])
    assert len(fitted) and (fitted["low"] <= fitted["estimate"]).all()
    assert (fitted["estimate"] <= fitted["high"]).all()
    assert (fitted["pointwise_low"] < fitted["estimate"]).all()
    assert (
        fitted["pointwise_high"] - fitted["pointwise_low"]
        <= fitted["high"] - fitted["low"] + 1e-12
    ).all()
    planted = {
        vr.ARRIVAL: (CLOCKS.arrival, 0.3, 5.0),
        vr.LEAVING: (CLOCKS.leaving, 0.0, 1.5),
    }
    keys = ["animal", "session_date", "epoch", "term"]
    n_checked = 0
    for (*_, term), curve in fitted.groupby(keys):
        axis = curve["axis"].iloc[0]
        truth, a, b = planted[axis]
        curve = curve.set_index("point")
        got = curve.loc[b, "estimate"] - curve.loc[a, "estimate"]
        se = np.hypot(curve.loc[a, "se"], curve.loc[b, "se"])
        assert abs(got - (truth(b) - truth(a))) < 3 * se, (term, got)
        n_checked += 1
    assert n_checked == 3 * len(expected_terms)
    counts = axis_count_table(fit)
    for axis in (vr.ARRIVAL, vr.LEAVING):
        grid = vr.clock_grid(axis).tolist()
        assert sorted(set(curves.loc[curves["axis"] == axis, "point"])) == grid
        assert sorted(set(counts.loc[counts["axis"] == axis, "point"])) == grid
    keys = ["animal", "session_date", "epoch", "axis", "point", "outcome"]
    one_outcome = curves[curves["outcome"] != "both"]
    joined = one_outcome.merge(counts, on=keys, how="left", validate="many_to_one")
    assert len(joined) == len(one_outcome) and joined["visits"].notna().all()
    shared = curves[curves["outcome"] == "both"].drop(columns="outcome")
    assert len(shared.merge(counts, on=keys[:-1])) == 2 * len(shared)


def test_the_difference_curve_and_its_band(cohort) -> None:
    """The difference curve of each unit is the outcome coefficient plus the
    rewarded arrival curve less the omitted one on the arrival clock's grid,
    inside its simultaneous band; across units it has a band."""
    fit = vr.fit_visit_rate(
        cohort, model="A", kind="SWR", settings=SETTINGS, allow_provisional="test"
    )
    curves = difference_curves(fit, seed=0)
    grid = vr.clock_grid(vr.ARRIVAL)
    assert len(curves) == len(fit.records) * grid.size
    fitted = curves.dropna(subset=["estimate"])
    assert (fitted["low"] <= fitted["estimate"]).all()
    assert (fitted["estimate"] <= fitted["high"]).all()
    record = fit.records[0]
    C = vr.difference_curve_rows(fit.design, grid)
    first = curves[
        (curves["animal"] == record.animal)
        & (curves["session_date"] == record.session_date)
    ]["estimate"].to_numpy()
    assert first == pytest.approx(C @ np.asarray(record.coef), rel=1e-10)
    band = difference_curve_band(fitted, n_draws=200, seed=1)
    assert band.estimate.shape == grid.shape and np.all(band.low < band.high)


def _animal_values(kind: str, n: int, estimate: list[float] | None = None):
    """Hand-made values of ``n`` animals at the animal unit."""
    return pd.DataFrame(
        {
            "animal": [f"rat{a}" for a in range(n)],
            "session_date": "",
            "epoch": "",
            "fit_by": "animal",
            "kind": kind,
            "estimand_id": COEF,
            "estimate": np.linspace(0.1, 0.5, n) if estimate is None else estimate,
            "variance": 0.01,
            "se": 0.1,
            "settings": "same",
        }
    )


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
        settings = dataclasses.replace(COEFFICIENT, weak_prior_sd=sd)
        fit = vr.fit_visit_rate(
            cohort, model="A", kind="SWR", settings=settings, allow_provisional="test"
        )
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
    a mapping in another key order give one id; a setting that differs in
    any field gives another."""
    from continuum_swr_replay.analysis.replay_models.rate.visit_rate_statistics import (
        settings_id,
    )

    base = vr.VisitRateSettings()
    record = {"tables": {"a": "x", "b": "y"}, "n": 1}
    calibrated = {
        ("SWR", vr.LEAVING): vr.CalibratedPenalty(1.5, 10.0, record),
        ("SWR", vr.OMITTED_ARRIVAL_TERM): vr.CalibratedPenalty(0.5, 15.0, record),
    }
    reordered = {k: calibrated[k] for k in reversed(list(calibrated))}
    reordered_record = {"n": 1, "tables": {"b": "y", "a": "x"}}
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
            dataclasses.replace(base, calibrated_penalties=calibrated),
            dataclasses.replace(
                base,
                calibrated_penalties={
                    k: vr.CalibratedPenalty(
                        p.log_penalty, p.target_edf, reordered_record
                    )
                    for k, p in reordered.items()
                },
            ),
        ),
    ]
    for a, b in pairs:
        assert settings_id(a) == settings_id(b)
        assert len(settings_id(a)) == 16
    others = [
        dataclasses.replace(base, weak_prior_sd=1.0),
        dataclasses.replace(base, fit_by="animal"),
        dataclasses.replace(base, reward_form="coefficient"),
        dataclasses.replace(base, clock_penalty="stiffer"),
        dataclasses.replace(base, log_penalties={vr.LEAVING: 2.0}),
        dataclasses.replace(base, calibrated_penalties=calibrated),
    ]
    ids = {settings_id(s) for s in [base, *others]}
    assert len(ids) == len(others) + 1
