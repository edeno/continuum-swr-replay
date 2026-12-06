"""The goodness-of-fit checks of a fitted model of the rate series, per unit.

Every number here is a simulation number: the responses are drawn, from the
event-history simulator (``tests/support/_event_history_simulation.py``,
events drawn forward in time with a shared risk set, through the real cohort
step) or from a planted rate's expected counts on synthetic bins
(``tests/support/_visit_rate_cohorts.synthetic_visit_rows``, the B4 test
path).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.regression.newton import CONVERGED
from continuum_swr_replay.analysis.replay_models.rate import fit as rate_fit
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.analysis.replay_models.rate.checks import (
    REWARD_STATE,
    ResidualAxis,
    fitted_bins,
    residual_table,
    series_checks,
)
from continuum_swr_replay.analysis.replay_models.rate.model_checks import (
    GRID_HAZARD_KEYS,
    TIME_RESCALING_KEYS,
)
from continuum_swr_replay.analysis.replay_models.visit_covariates import VALUE
from tests.support._event_history_simulation import (
    Planted,
    drawn_cohort,
)
from tests.support._visit_rate_cohorts import ANIMAL, KEYS, planted_cohort


def _draw_value(rows: pd.DataFrame, i: int, rng: np.random.Generator) -> pd.DataFrame:
    """The value of each visit, uniform on 0.2 to 0.8, drawn from the
    generator of the counts (before the session's counts)."""
    visit = rows["well_visit_id"].to_numpy(dtype=int)
    rows[VALUE] = rng.uniform(0.2, 0.8, visit.max() + 1)[visit]
    return rows


def _engine_cohort(
    *, log_ratio: float = 0.0, effect=None, seed: int = 0, n_visits: int = 100
):
    """Sessions of the simulation engine: the clocks, a reward ratio and
    ``effect(rows)`` (a log rate added to every bin), the value of each visit
    uniform on 0.2 to 0.8."""
    return planted_cohort(
        KEYS,
        n_visits=n_visits,
        total=3000.0,
        seed=seed,
        log_ratio=log_ratio,
        effect=effect,
        prepare=_draw_value,
        bin_s=0.1,
    )


def _history_cohort(planted: Planted, *, seed: int, n_visits: int = 150) -> dict:
    return drawn_cohort(KEYS, seed=seed, n_visits=n_visits, planted=planted)


def _axis(residuals: pd.DataFrame, axis: str, state: str = "all") -> pd.DataFrame:
    return residuals[(residuals["axis"] == axis) & (residuals["state"] == state)]


# --- The binding ----------------------------------------------------------------------


def test_the_expected_counts_are_the_fits_own():
    """Each session's intercept is not penalized, so at the fit its expected
    counts sum to its observed ones (the score equation): a check that the
    expected counts are rebuilt with the fit's coefficients, the session's
    own intercept and the offset. Every row of the fit is there once."""
    cohort = _engine_cohort(log_ratio=np.log(1.5))
    fit = rate_fit.fit_visit_rate(cohort, model="B4", kind="SWR", settings=ANIMAL)
    (record,) = fit.records
    assert record.status == CONVERGED
    (bins,) = fitted_bins(fit, cohort).values()
    assert len(bins) == record.n_rows
    for key in KEYS:
        own = bins[bins["epoch"] == key[2]]
        assert len(own) == len(cohort[key].rows)
        assert own["expected_count"].sum() == pytest.approx(
            own["count"].sum(), rel=1e-5
        )
    assert np.all(np.diff(bins["_order"].to_numpy()) > 0)


def test_a_day_fit_gives_one_frame_per_day():
    keys = [("rat", "20200101", "02_r1"), ("rat", "20200102", "02_r1")]
    sessions = list(_engine_cohort().values())[:2]
    cohort = {
        k: rate_models.CohortRows("SWR", v.rows.assign(session_date=k[1]), v.counts)
        for k, v in zip(keys, sessions, strict=True)
    }
    fit = rate_fit.fit_visit_rate(
        cohort,
        model="B1",
        kind="SWR",
        settings=rate_models.VisitRateSettings(fit_by="day"),
    )
    frames = fitted_bins(fit, cohort)
    assert sorted(frames) == [("rat", "20200101"), ("rat", "20200102")]
    checks = series_checks(fit, cohort)
    assert len(checks.time_rescaling) == 2
    assert set(checks.time_rescaling["session_date"]) == {"20200101", "20200102"}


def test_the_tables_hold_every_bin_once_per_axis_and_name_the_models_terms():
    cohort = _engine_cohort()
    fit = rate_fit.fit_visit_rate(cohort, model="B2", kind="SWR", settings=ANIMAL)
    checks = series_checks(fit, cohort)
    (row,) = checks.time_rescaling.to_dict("records")
    assert row["model"] == "B2" and row["kind"] == "SWR" and row["status"] == CONVERGED
    assert row["why_no_check"] == ""
    n_bins = sum(len(c.rows) for c in cohort.values())
    assert row["n_bins"] == n_bins
    assert row["n_starts"] == int(sum(c.rows["count"].sum() for c in cohort.values()))
    residuals = checks.residuals
    for axis, group in residuals[residuals["state"] == "all"].groupby("axis"):
        assert group["bins"].sum() == n_bins, axis
        assert (group["bins_in_no_cell"] == 0).all(), axis
        assert group["observed"].sum() == pytest.approx(row["n_starts"]), axis
    in_model = residuals.drop_duplicates("axis").set_index("axis")["in_model"]
    assert in_model[rate_models.ARRIVAL] and in_model[REWARD_STATE]
    assert not in_model[rate_models.LEAVING] and not in_model[rate_models.TRIAL]
    assert not in_model[VALUE]
    # the clock cells are the curve tables' cells
    points, _ = rate_models.clock_cells(rate_models.ARRIVAL, fit.settings)
    arrival = _axis(residuals, rate_models.ARRIVAL)
    cell = arrival["cell"].astype(int).to_numpy()
    np.testing.assert_allclose(arrival["point"], points[cell])
    assert {"omission", "rewarded_before_pump", "rewarded_after_pump"} <= set(
        residuals.loc[residuals["axis"] == rate_models.ARRIVAL, "state"]
    )


def test_a_unit_without_a_kept_fit_has_a_row_and_no_residuals():
    cohort = _engine_cohort()
    for c in cohort.values():
        c.rows["count"] = 0.0
    fit = rate_fit.fit_visit_rate(cohort, model="B1", kind="SWR", settings=ANIMAL)
    checks = series_checks(fit, cohort)
    (row,) = checks.time_rescaling.to_dict("records")
    assert row["status"] != CONVERGED
    assert row["why_no_check"].startswith("fit not kept")
    for name in (*TIME_RESCALING_KEYS, *GRID_HAZARD_KEYS):
        assert np.isnan(row[name]), name
    assert checks.residuals.empty


def test_a_cohort_of_the_other_kind_is_refused():
    """The cohorts of the two kinds have the same bins and row counts, so a
    No SWR cohort given with an SWR fit would pass the row check and compare
    the wrong events: the kind is checked."""
    cohort = _engine_cohort(n_visits=40)
    fit = rate_fit.fit_visit_rate(cohort, model="B1", kind="SWR", settings=ANIMAL)
    other = {
        k: rate_models.CohortRows("No SWR", c.rows, c.counts) for k, c in cohort.items()
    }
    with pytest.raises(ValueError, match="'No SWR', the fit is of 'SWR'"):
        series_checks(fit, other)
    with pytest.raises(ValueError, match="'No SWR', the fit is of 'SWR'"):
        fitted_bins(fit, other)


# --- A planted term the model lacks is seen ----------------------------------------


@pytest.mark.slow
def test_a_planted_reward_effect_is_seen_along_the_reward_state_by_b1():
    """A reward ratio of 2 from the pump onset, fitted with B1 (no reward
    term): the bins after the pump have more starts than B1 expects; B2
    (the reward level) leaves the reward state within the band."""
    cohort = _engine_cohort(log_ratio=np.log(2.0), seed=3)
    b1 = series_checks(
        rate_fit.fit_visit_rate(cohort, model="B1", kind="SWR", settings=ANIMAL), cohort
    ).residuals
    b2 = series_checks(
        rate_fit.fit_visit_rate(cohort, model="B2", kind="SWR", settings=ANIMAL), cohort
    ).residuals
    after = _axis(b1, REWARD_STATE).set_index("cell").loc["rewarded_after_pump"]
    assert after["standardized"] > 5
    assert _axis(b2, REWARD_STATE)["standardized"].abs().max() < 3


@pytest.mark.slow
def test_a_planted_value_slope_is_seen_along_value_by_the_base():
    """A slope of 1.5 per unit of value, fitted with B4 (the base of the
    engine's test path): the lowest and the highest value cells are beyond the
    band, with opposite signs; Q-value on B4 leaves every value cell inside
    three."""
    cohort = _engine_cohort(
        log_ratio=np.log(1.5), effect=lambda r: 1.5 * (r[VALUE] - 0.5), seed=4
    )
    base = series_checks(
        rate_fit.fit_visit_rate(cohort, model="B4", kind="SWR", settings=ANIMAL), cohort
    ).residuals
    with_value = series_checks(
        rate_fit.fit_visit_rate(
            cohort, model=rate_models.on_b4("Q-value"), kind="SWR", settings=ANIMAL
        ),
        cohort,
    ).residuals
    cells = _axis(base, VALUE).sort_values("lo")
    assert cells["standardized"].iloc[0] < -3
    assert cells["standardized"].iloc[-1] > 3
    assert not cells["in_model"].any()
    assert _axis(with_value, VALUE)["standardized"].abs().max() < 3
    assert _axis(with_value, VALUE)["in_model"].all()


#: A bounded self-excitation of the SWR kind on the decode grid.
SELF = {"SWR": lambda lag: 1.2 * np.exp(-np.asarray(lag) / 0.3)}


@pytest.mark.slow
def test_a_planted_history_is_seen_by_the_time_rescaling_check_of_b4():
    """Self-excitation ``1.2 exp(-lag / 0.3)`` from each past SWR's end on a
    base of 0.3 per s of each kind, drawn on the 2 ms decode grid, fitted
    with B4 (no history term): the KS statistic is beyond 1.5 times its band;
    B5 (the history of the kind) brings it inside its band and below half of
    B4's.

    The setting is bounded so that the model form holds on the grid: the
    per-sample hazard of both kinds at the starts was 0.0012 at the median,
    0.0062 at the 99th percentile and 0.023 at most over seeds 7 to 14
    (simulation). With a weight of 1.5 the 99th percentile was 2.74 (bursts
    that run away), where the model cannot describe gridded starts and even
    the true model fails the check (``docs/rate_series.md``, "What the model
    assumes on the 2 ms grid"). Over 8 seeds fixed in advance (7 to 14) each
    assertion held on 8 of 8; the test keeps seed 7. The assertion that B4's
    rescaled intervals are correlated at lag 1 (beyond 3 times the band) was
    removed: it held on 0 of 8 at this rate and sample size (the lag-1
    autocorrelation was -0.01 to 0.10 against bands of 0.08 to 0.09), while
    the missing history shows in the KS distance on 8 of 8, so the
    autocorrelation is not a reliable sign of this misfit here."""
    cohort = _history_cohort(
        Planted(log_rate={"SWR": np.log(0.3), "No SWR": np.log(0.3)}, self_kernel=SELF),
        seed=7,
    )
    b4 = series_checks(
        rate_fit.fit_visit_rate(cohort, model="B4", kind="SWR", settings=ANIMAL), cohort
    ).time_rescaling.iloc[0]
    b5 = series_checks(
        rate_fit.fit_visit_rate(cohort, model="B5", kind="SWR", settings=ANIMAL), cohort
    ).time_rescaling.iloc[0]
    assert b4["ks_statistic"] > 1.5 * b4["ks_band"]
    assert b5["ks_statistic"] < b5["ks_band"]
    assert b5["ks_statistic"] < 0.5 * b4["ks_statistic"]


# --- A correct model ----------------------------------------------------------------


@pytest.mark.slow
def test_a_correct_model_is_inside_the_bands_at_about_the_nominal_share():
    """Simulation, 8 data sets of 3 sessions of 150 visits with nothing
    planted (a constant rate of each kind), each fitted with B4, a model that
    holds the truth: the KS statistic is beyond its 95 % band in at most 2 of
    8, and at most 10 % of the residual cells with 20 bins or more are beyond
    +/- 1.96. A coarse guard of the code; the calibration over 200 data sets
    is in the research folder that the module docstring names."""
    beyond, cells, cells_beyond = 0, 0, 0
    for seed in range(8):
        cohort = _history_cohort(Planted(), seed=100 + 10 * seed)
        fit = rate_fit.fit_visit_rate(cohort, model="B4", kind="SWR", settings=ANIMAL)
        checks = series_checks(fit, cohort)
        row = checks.time_rescaling.iloc[0]
        beyond += row["ks_statistic"] > row["ks_band"]
        filled = checks.residuals[checks.residuals["bins"] >= 20]
        cells += len(filled)
        cells_beyond += int((filled["standardized"].abs() > 1.96).sum())
    assert beyond <= 2
    assert cells_beyond / cells < 0.10


# --- Hand cases of the cells -------------------------------------------------------


def _hand_rows() -> pd.DataFrame:
    """One session; visit 0 of five 15 ms bins, visits 1 to 10 of one bin
    each. The SWR is the kind modeled; the dead time after each end is 2 ms
    and events are at least 4 ms apart. Visit 0's events (s):

    - SWR A, ongoing at 0.015, ends at 0.020: bin 1's at-risk time starts at
      the end of its dead time (``risk_start_s`` 0.022; A at lag 0.002).
    - No SWR B, from 0.033 to 0.040, inside bin 2 (its at-risk time, from
      0.042, is in two pieces, ``split_at_risk``); B is history only of the
      bins after it.
    - SWR C, from 0.0445 (ongoing at 0.045), ends at 0.050, and No SWR D from
      0.054 (4 ms after C's end) to 0.055: bin 3's at-risk time starts at the
      end of C's dead time (0.052; C at lag 0.002) and is in two pieces (0.052
      - 0.054 and from 0.057); D is history only of the bins after it.
    - Bin 4 has A, C, B, D and an older SWR that ended 2 s before."""
    from continuum_swr_replay.analysis.replay_models.rate import event_history as eh

    starts = [0.0, 0.015, 0.03, 0.045, 0.06] + [10.0 * v for v in range(1, 11)]
    risk = [0.0, 0.022, 0.03, 0.052, 0.06] + starts[5:]
    visit = [0] * 5 + list(range(1, 11))
    same = [[], [0.002], [0.01], [0.032, 0.002], [2.0, 0.04, 0.01]] + [[]] * 10
    other = [[], [], [], [0.012], [0.02, 0.005]] + [[]] * 10
    rows = pd.DataFrame(
        {
            "animal": "rat",
            "session_date": "20200101",
            "epoch": "02_r1",
            rate_models.UNIT: visit,
            "bin_start_s": starts,
            "bin_end_s": np.asarray(starts) + 0.015,
            "risk_start_s": risk,
            "split_at_risk": [False, False, True, True, False] + [False] * 10,
            rate_models.EXPOSURE: 0.01,
            rate_models.RESPONSE: 0.0,
            "expected_count": 0.01,
            rate_models.ARRIVAL: 0.5,
            rate_models.LEAVING: 0.5,
            rate_models.REWARD: 0.0,
            rate_models.VISIT_REWARDED: 0.0,
            rate_models.TRIAL: np.asarray(visit, dtype=float),
            # visit 0: one value over its five bins; visits 1-10: 0.1 ... 1.0
            VALUE: [0.05] * 5 + [0.1 * v for v in range(1, 11)],
        }
    )
    for column, lags in ((eh.SAME_KIND_LAGS, same), (eh.OTHER_KIND_LAGS, other)):
        lengths = np.array([len(x) for x in lags])
        flat = np.array([v for x in lags for v in x], dtype=float)
        rows[column] = eh.lag_lists(flat, lengths, index=rows.index)
    return rows


def _axis_of(rows: pd.DataFrame, name: str):
    from continuum_swr_replay.analysis.replay_models.rate.checks import (
        residual_axes,
    )

    (axis,) = [a for a in residual_axes(rows, {"session"}, ANIMAL) if a.name == name]
    return axis


def test_the_end_of_an_event_in_a_bin_is_an_axis():
    """The cells: no end in the bin; the end of an event of the kind modeled
    (bin 1: ongoing at its left edge, at the lag of the dead time at its
    first at-risk instant);
    of the other kind (bin 2: an event that starts and ends inside it, its
    at-risk time split, seen from bin 3 and bin 4); of both (bin 3: two
    events 4 ms apart, the second history only of the bins after it). Each
    end
    is that of a past event, its first at-risk instant less its lag."""
    from continuum_swr_replay.analysis.replay_models.rate.checks import (
        END_IN_BIN,
    )

    axis = _axis_of(_hand_rows(), END_IN_BIN)
    labels = [axis.labels[c][0] for c in axis.codes[:5]]
    assert labels == ["none", "same_kind", "other_kind", "both", "none"]
    assert all(axis.labels[c][0] == "none" for c in axis.codes[5:])


def test_a_bin_in_no_cell_is_counted_per_axis_and_state():
    """An axis on which two bins have no cell (code -1): they are in no cell
    and counted in ``bins_in_no_cell``, for the axis and for the state they
    are in (a state whose bins are all in no cell still has its row); every
    bin is in a cell or counted."""
    rows = _hand_rows()
    codes = np.zeros(len(rows), dtype=int)
    codes[[1, 7]] = -1
    rows.loc[7, rate_models.REWARD] = 1.0  # bin 7: rewarded, after the pump
    rows.loc[7, rate_models.VISIT_REWARDED] = 1.0
    axis = ResidualAxis("x", False, codes, [("only", 0.0, 1.0, 0.5)], by_state=True)
    table = residual_table(rows, [axis]).set_index("state")
    assert table.loc["all", "bins"] == len(rows) - 2
    assert table.loc["all", "bins_in_no_cell"] == 2
    assert table.loc["omission", "bins_in_no_cell"] == 1
    assert table.loc["rewarded_after_pump", "bins_in_no_cell"] == 1
    # no bin is before a pump: that state has no row; the one bin after a
    # pump is in no cell: one row with no bin in a cell
    assert "rewarded_before_pump" not in table.index
    assert table.loc["rewarded_after_pump", "cell"] == ""
    assert table.loc["rewarded_after_pump", "bins"] == 0
    in_state = {"all": len(rows), "omission": len(rows) - 1, "rewarded_after_pump": 1}
    for state, row in table.iterrows():
        assert row["bins"] + row["bins_in_no_cell"] == in_state[state]


def test_the_history_axis_reads_the_most_recent_past_event():
    from continuum_swr_replay.analysis.replay_models.rate import event_history as eh

    axis = _axis_of(_hand_rows(), f"last_{eh.SAME_KIND_LAGS}")
    label, lo, hi, _ = axis.labels[axis.codes[4]]
    assert lo <= 0.01 < hi


def test_the_value_cells_are_deciles_over_visits_not_bins():
    """Visit 0 has five bins at value 0.05, the ten others one bin each: the
    edges are the deciles of the eleven visits' values."""
    rows = _hand_rows()
    axis = _axis_of(rows, VALUE)
    visits = np.array([0.05] + [0.1 * v for v in range(1, 11)])
    edges = np.unique(np.quantile(visits, np.linspace(0, 1, 11)))
    cells = [lab for lab in axis.labels if lab[0] != "missing"]
    np.testing.assert_allclose([lab[1] for lab in cells], edges[:-1])
    np.testing.assert_allclose([lab[2] for lab in cells], edges[1:])


def _with_missing_values(cohort: dict) -> dict:
    for c in cohort.values():
        v = c.rows["well_visit_id"].to_numpy(dtype=int)
        c.rows.loc[v % 7 == 0, VALUE] = np.nan
    return cohort


def test_the_value_cells_are_the_same_with_and_without_the_term():
    """A missing value is filled with the unit's mean only in a model that
    reads it; the cells are made from the values before the fill, so every
    visit is in the same cell for both models, and the missing cell is there
    for both."""
    cohort = _with_missing_values(_engine_cohort(seed=5))
    tables = []
    for model in ("B4", rate_models.on_b4("Q-value")):
        fit = rate_fit.fit_visit_rate(cohort, model=model, kind="SWR", settings=ANIMAL)
        tables.append(
            _axis(series_checks(fit, cohort).residuals, VALUE)[
                ["cell", "lo", "hi", "bins", "pieces"]
            ].reset_index(drop=True)
        )
    pd.testing.assert_frame_equal(*tables)
    assert "missing" in set(tables[0]["cell"])


def test_the_fitted_rows_are_in_time_order_whatever_the_cohort_order():
    """A session's rows given in reverse time order: the fitted rows of each
    session are in time order (the at-risk time of a start's bin before the
    start is counted before the start), and the checks equal those of the rows
    in order."""
    forward = _engine_cohort(seed=6)
    backward = {
        k: rate_models.CohortRows(
            c.kind, c.rows.iloc[::-1].reset_index(drop=True), c.counts
        )
        for k, c in forward.items()
    }
    results = []
    for cohort in (forward, backward):
        fit = rate_fit.fit_visit_rate(cohort, model="B1", kind="SWR", settings=ANIMAL)
        (bins,) = fitted_bins(fit, cohort).values()
        for _, session in bins.groupby("epoch"):
            assert np.all(np.diff(session["bin_start_s"].to_numpy()) > 0)
        results.append(series_checks(fit, cohort).time_rescaling.iloc[0])
    for name in ("ks_statistic", "n_intervals", "isi_autocorr_lag1"):
        assert results[0][name] == pytest.approx(results[1][name], rel=1e-6), name


def test_a_missing_coefficient_that_the_fit_did_not_leave_out_is_refused():
    import dataclasses

    cohort = _engine_cohort(seed=7)
    fit = rate_fit.fit_visit_rate(cohort, model="B2", kind="SWR", settings=ANIMAL)
    (record,) = fit.records
    j = next(i for i, n in enumerate(record.coef_names) if "Intercept" not in n)
    coef = list(record.coef)
    coef[j] = float("nan")
    broken = fit._replace(records=[dataclasses.replace(record, coef=coef)])
    with pytest.raises(ValueError, match="not left out"):
        fitted_bins(broken, cohort)
    left = dataclasses.replace(
        record, coef=coef, left_out={record.coef_names[j]: "no_finite_maximum"}
    )
    fitted_bins(fit._replace(records=[left]), cohort)


def test_the_time_rescaling_row_counts_the_starts_not_at_risk():
    """Each unit's row gives the starts of its sessions that the design does
    not count (a start with no at-risk time before it in its bin), from the
    cohort step's counts; NaN where the cohort has no such count."""
    cohort = _history_cohort(Planted(), seed=11, n_visits=40)
    fit = rate_fit.fit_visit_rate(cohort, model="B4", kind="SWR", settings=ANIMAL)
    (row,) = series_checks(fit, cohort).time_rescaling.to_dict("records")
    assert row["starts_not_at_risk"] == sum(
        c.counts["starts_not_at_risk"] for c in cohort.values()
    )
    engine = _engine_cohort()
    fit = rate_fit.fit_visit_rate(engine, model="B1", kind="SWR", settings=ANIMAL)
    (row,) = series_checks(fit, engine).time_rescaling.to_dict("records")
    assert np.isnan(row["starts_not_at_risk"])


def test_a_fit_of_the_kind_model_is_refused():
    from continuum_swr_replay.analysis.replay_models.rate.event_kind_model import (
        KIND_FAMILY,
    )

    cohort = _engine_cohort()
    fit = rate_fit.fit_visit_rate(cohort, model="B1", kind="SWR", settings=ANIMAL)
    with pytest.raises(ValueError, match="rate"):
        series_checks(fit._replace(family=KIND_FAMILY), cohort)
    with pytest.raises(ValueError, match="rate"):
        fitted_bins(fit._replace(family=KIND_FAMILY), cohort)


@pytest.mark.slow
@pytest.mark.parametrize("seed", [9000, 9001, 9002])
def test_the_true_history_model_passes_under_continuous_time_draws(seed):
    """Events drawn in continuous time (a past event acts from its end at
    every instant; ``tests/support/_continuous_time_simulation.py``) at a
    bounded setting: both kinds at 0.3 per s with self-excitation
    ``1.5 exp(-lag / 0.3)``. One session of 1,000 visits, with the true model
    in the model's discrete form (the kernel at the lags the cohort step
    gives, read at each bin's first at-risk instant): the KS statistic is
    inside its band, the residual of the bins that hold the end of an SWR is
    within +/- 3, and the starts the design cannot count are under 0.5 %. The
    rows are made with the draws' own dead time and minimum gap, 2 ms
    (``continuous_cohort``): the design that matches their continuous-time
    truth.

    Simulation, 100 such sessions (research folder
    ``rate_series_checks_calibration``, ``end_bin_ct.py``): KS beyond its band
    in 0.05; the residual's z mean -0.53, SD 0.97, never beyond +/- 3. With
    the history read at the bins' left edges (the rule before 2026-11-30): KS
    beyond its band in 0.56, the z mean +9.0, beyond 3 in 98 of 100; that
    mutant fails this test on each seed."""
    from continuum_swr_replay.analysis.replay_models.rate import event_history as eh
    from continuum_swr_replay.analysis.replay_models.rate.checks import (
        END_IN_BIN,
        residual_axes,
        residual_table,
    )
    from continuum_swr_replay.analysis.replay_models.rate.model_checks import (
        time_rescaling_check,
    )
    from tests.support._continuous_time_simulation import (
        continuous_cohort,
        simulate_continuous_session,
    )

    session = simulate_continuous_session(
        ("rat", "20200101", "02_r1"), n_visits=1000, seed=seed, rate=0.3, a=1.5
    )
    cohort = continuous_cohort([session], "SWR")[session.key]
    rows = cohort.rows
    lags, lengths = eh.flat(rows[eh.SAME_KIND_LAGS])
    owner = np.repeat(np.arange(len(rows)), lengths)
    eta = np.log(0.3) + np.bincount(
        owner, weights=1.5 * np.exp(-lags / 0.3), minlength=len(rows)
    )
    rows = rows.assign(expected_count=np.exp(eta) * rows[rate_models.EXPOSURE])
    check = time_rescaling_check(rows, order=("bin_start_s",), piece=rate_models.UNIT)
    lost = cohort.counts["starts_not_at_risk"]
    assert check["n_intervals"] > 1000
    assert lost < 0.005 * (check["n_starts"] + lost)
    assert check["ks_statistic"] < check["ks_band"]
    axes = [a for a in residual_axes(rows, set(), ANIMAL) if a.name == END_IN_BIN]
    end = residual_table(rows, axes).set_index("cell")
    assert abs(end.loc["same_kind", "standardized"]) < 3


def test_a_fit_of_any_model_is_checked_by_its_model() -> None:
    """The checks read the fit's model (``VisitRateFit.spec``), not its
    name: a model given whole under a name that is no model of the table (a
    drop-one model, for one) is checked on its own terms."""
    cohort = _engine_cohort(n_visits=40)
    spec = rate_models.SeriesModel(
        "joint without everything", "joint", "q", ("session", "s(t_arr)"), "joint"
    )
    fit = rate_fit.fit_visit_rate(cohort, model=spec, kind="SWR", settings=ANIMAL)
    assert fit.spec == spec and fit.model == spec.name
    checks = series_checks(fit, cohort)
    in_model = checks.residuals.groupby("axis")["in_model"].first()
    assert in_model[rate_models.ARRIVAL] and not in_model[rate_models.LEAVING]


@pytest.mark.slow
@pytest.mark.parametrize("seed", [9101, 9102, 9104])
def test_the_true_cross_kind_history_passes_under_continuous_time_draws(seed):
    """Events drawn in continuous time (``tests/support/
    _continuous_time_simulation.py``): both kinds at 0.3 per s, the log rate
    of each kind raised by ``2.0 exp(-lag / 0.3)`` for each past event of the
    other kind, the lag from that event's END (no self kernel). One session
    of 1,000 visits, the SWR rows, with the true model in the model's
    discrete form on the project's columns (the kernel at the other-kind lags
    the cohort step gives, read at each bin's first at-risk instant): the KS
    statistic is inside its band, the residuals of the bins that hold the end
    of a No SWR event (``other_kind``) and of an SWR (``same_kind``) are
    within +/- 3, and the starts the design cannot count are under 0.5 %. The
    rows are made with the draws' own dead time and minimum gap, 2 ms
    (``continuous_cohort``).

    Simulation, 200 such sessions (seeds 9100 to 9299; script
    ``cross_kind_ct.py`` of the 2026-11-20 regression-prototypes study of the
    cross-kind calibration, scratch not in the repository, output
    ``cross_kind_ct_r0.3_a0.0_b2.0.txt``; the numbers are in
    ``docs/rate_series.md``, "Calibration of the history models"). The KS
    statistic of the true model is beyond its band in 0.105 +/- 0.022 of the
    sessions, seed 9100 among them, so the seeds here are three inside the
    band. The mutant it kills: the other-kind lags read at the bin's left
    edge (an end inside the bin is not yet history), with ``other_kind`` z
    of +14.8 to +17.6 on these seeds."""
    from continuum_swr_replay.analysis.replay_models.rate import event_history as eh
    from continuum_swr_replay.analysis.replay_models.rate.checks import (
        END_IN_BIN,
        residual_axes,
    )
    from continuum_swr_replay.analysis.replay_models.rate.model_checks import (
        time_rescaling_check,
    )
    from tests.support._continuous_time_simulation import (
        continuous_cohort,
        simulate_continuous_session,
    )

    rate, cross = 0.3, 2.0
    session = simulate_continuous_session(
        ("rat", "20200101", "02_r1"),
        n_visits=1000,
        seed=seed,
        rate=rate,
        a=0.0,
        b=cross,
    )
    cohort = continuous_cohort([session], "SWR")[session.key]
    rows = cohort.rows
    lags, lengths = eh.flat(rows[eh.OTHER_KIND_LAGS])
    owner = np.repeat(np.arange(len(rows)), lengths)
    eta = np.log(rate) + np.bincount(
        owner, weights=cross * np.exp(-lags / 0.3), minlength=len(rows)
    )
    rows = rows.assign(expected_count=np.exp(eta) * rows[rate_models.EXPOSURE])
    check = time_rescaling_check(rows, order=("bin_start_s",), piece=rate_models.UNIT)
    lost = cohort.counts["starts_not_at_risk"]
    assert check["n_intervals"] > 500
    assert lost < 0.005 * (check["n_starts"] + lost)
    assert check["ks_statistic"] < check["ks_band"]
    axes = [x for x in residual_axes(rows, set(), ANIMAL) if x.name == END_IN_BIN]
    end = residual_table(rows, axes).set_index("cell")
    assert end.loc["other_kind", "expected"] > 20
    assert abs(end.loc["other_kind", "standardized"]) < 3
    assert abs(end.loc["same_kind", "standardized"]) < 3


def _fit_edf(fit, record) -> float:
    """The fit's ``tr(A^-1 I)`` from its record: the edf of its terms and its
    active intercept and baseline copies."""
    full = fit.design_of(record).for_sessions(record.session_keys)
    free = [j for j in full.projected_columns if np.isfinite(record.coef[j])]
    return sum(record.edf[t] for t in full.term_columns) + len(free)


def test_the_visit_influence_table_holds_every_visit_and_term():
    """One row per visit and term of the design; the visits' rows, starts and
    at-risk seconds are the fit's, and their leverages sum to the fit's edf
    (the record's)."""
    cohort = _engine_cohort(n_visits=40)
    fit = rate_fit.fit_visit_rate(cohort, model="B2", kind="SWR", settings=ANIMAL)
    (record,) = fit.records
    table = series_checks(fit, cohort).visit_influence
    full = fit.design_of(record).for_sessions(record.session_keys)
    assert set(table["term"]) == set(full.term_columns)
    visits = table[table["term"] == table["term"].iloc[0]]
    assert len(visits) == sum(
        c.rows[rate_models.UNIT].nunique() for c in cohort.values()
    )
    assert (visits["reason"] == "").all()
    assert visits["rows"].sum() == record.n_rows
    assert visits["events"].sum() == record.n_events
    exposure = sum(c.rows[rate_models.EXPOSURE].sum() for c in cohort.values())
    assert visits["seconds"].sum() == pytest.approx(exposure)
    assert (visits["time_since_arrival_at_end_s"] > 0).all()
    assert visits["leverage"].sum() == pytest.approx(_fit_edf(fit, record), rel=1e-6)
    assert np.isfinite(table["shift_se"]).all() and (table["distance"] > 0).all()


def test_a_unit_without_a_kept_fit_has_one_visit_influence_row():
    cohort = _engine_cohort(n_visits=40)
    for c in cohort.values():
        c.rows["count"] = 0.0
    fit = rate_fit.fit_visit_rate(cohort, model="B1", kind="SWR", settings=ANIMAL)
    (row,) = series_checks(fit, cohort).visit_influence.to_dict("records")
    assert row["reason"].startswith("fit not kept")
    assert np.isnan(row["leverage"]) and row["model"] == "B1"


def test_a_model_without_terms_has_one_visit_influence_row_per_visit():
    """B0 has only the sessions' baselines: one row per visit, its leverage
    and distance, with no term and no shift."""
    cohort = _engine_cohort(n_visits=40)
    fit = rate_fit.fit_visit_rate(cohort, model="B0", kind="SWR", settings=ANIMAL)
    table = series_checks(fit, cohort).visit_influence
    assert len(table) == sum(
        c.rows[rate_models.UNIT].nunique() for c in cohort.values()
    )
    assert (table["term"] == "").all() and table["shift_se"].isna().all()
    assert table["leverage"].sum() == pytest.approx(len(KEYS), rel=1e-6)
