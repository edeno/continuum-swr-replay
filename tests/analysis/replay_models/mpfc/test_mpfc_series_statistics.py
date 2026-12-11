"""The readings of the mPFC series over cells, days and animals: on hand
tables of per-cell curves and values, and on one small synthetic day fit for
the wiring."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.regression.bands import BAND_LEVEL
from continuum_swr_replay.analysis.regression.units import unit_series, unit_summary
from continuum_swr_replay.analysis.replay_models import series_form as sf
from continuum_swr_replay.analysis.replay_models import series_readings as sr
from continuum_swr_replay.analysis.replay_models.mpfc import design as mpfc_design
from continuum_swr_replay.analysis.replay_models.mpfc import fit as mpfc_fit
from continuum_swr_replay.analysis.replay_models.mpfc import models as mpfc_models
from continuum_swr_replay.analysis.replay_models.mpfc import readings as mpfc_readings
from continuum_swr_replay.analysis.replay_models.mpfc import rows as mr
from continuum_swr_replay.analysis.replay_models.mpfc import (
    summaries as mss,
)
from continuum_swr_replay.analysis.replay_models.mpfc.validation import (
    synthetic_days as md,
)
from tests.support._mpfc_summary_rows import (
    GRID,
    LEFT_OUT,
    NOT_KEPT,
    cell_row,
    curve_rows,
)

#: Animal a has two days of three and one cells (and a cell without a value
#: on its first day); animal b one day of two cells.
_HAND = [
    cell_row("a", "d1", 0, 1.0),
    cell_row("a", "d1", 1, 0.0),
    cell_row("a", "d1", 2, 2.0),
    cell_row("a", "d1", 3, None),
    cell_row("a", "d2", 0, 4.0),
    cell_row("b", "d1", 0, 0.0),
    cell_row("b", "d1", 1, 3.0),
]


def test_a_clock_curve_over_the_animals_is_banded_inside_its_drawn_range():
    """A clock curve's table carries the end of its drawn range
    (``series_readings.DRAWN_END``) through the day table to the curve over
    the animals, whose simultaneous band takes its critical value over the
    drawn points only: the same as the curve cut to those points."""
    end = sf.drawn_clock_end_s(sf.ARRIVAL)
    seconds = dict(zip(GRID.tolist(), [1.0, 5.0, 20.0], strict=True))
    assert sf.in_drawn_range(list(seconds.values()), end).tolist() == [
        True,
        True,
        False,
    ]
    cells = [
        cell_row("a", "d1", 0, [1.0, 0.5, 9.0]),
        cell_row("a", "d2", 0, [2.0, 1.5, -7.0]),
        cell_row("b", "d1", 0, [0.0, 2.5, 30.0]),
        cell_row("c", "d1", 0, [3.0, 0.0, -20.0]),
    ]
    clock = (
        curve_rows(cells, term="s(log_time_since_visit_start)")
        .drop(columns=["event_set", "weight"])
        .rename(columns={"lag_s": "point"})
        .assign(axis=sf.ARRIVAL)
    )
    clock["point"] = clock["point"].map(seconds)
    marked = clock.assign(**{sr.DRAWN_END: end})
    by_day = mss.cell_curves_by_day(marked)
    assert set(by_day[sr.DRAWN_END]) == {end}
    over = mss.curves_over_animals(by_day, n_draws=200, seed=3)
    assert set(over[sr.DRAWN_END]) == {end}
    cut = mss.curves_over_animals(
        mss.cell_curves_by_day(clock[clock["point"] <= end]), n_draws=200, seed=3
    )
    whole = mss.curves_over_animals(mss.cell_curves_by_day(clock), n_draws=200, seed=3)
    assert over["critical"].nunique() == 1
    assert over["critical"].iloc[0] == pytest.approx(cut["critical"].iloc[0])
    assert over["critical"].iloc[0] != whole["critical"].iloc[0]
    np.testing.assert_allclose(over["estimate"], whole["estimate"])


def test_a_clock_curve_s_points_carry_the_days_and_animals_with_data_there():
    """A fit's clock curves, read with its day, carry the day's rows in each
    point's cell by state (``readings.clock_row_counts``); the day tables
    keep them, and the curve over the animals counts the days and the animals
    with a row at or past each point (``series_readings.REACH_COLUMNS``)."""
    day = md.with_counts(
        md.day_rows(0), lambda b: float(np.log(20.0 * md.STEP)), 3, seed=4
    )
    prepared = mpfc_design.prepare_day(day)
    fit = mpfc_fit.fit_day("B6", prepared)
    counted = [f"rows_{state}" for state in sf.STATES]
    assert set(counted) <= set(sr.COUNT_COLUMNS)
    for clock in (sf.ARRIVAL, sf.LEAVING):
        counts = mpfc_readings.clock_row_counts(prepared, clock)
        np.testing.assert_array_equal(
            counts["point"], sf.clock_grid(clock, fit.settings)
        )
        # every row of the day is in one cell and one state
        assert counts[counted].to_numpy().sum() == len(prepared.rows)
    plain = mpfc_readings.clock_curves(fit)
    assert not set(counted) & set(plain.columns)
    curves = mpfc_readings.clock_curves(fit, prepared=prepared)
    pd.testing.assert_frame_equal(curves[plain.columns], plain)
    arrival = mpfc_readings.clock_row_counts(prepared, sf.ARRIVAL).set_index("point")
    one = curves[curves["axis"] == sf.ARRIVAL].drop_duplicates(
        [mr.CELL, "term", "point"]
    )
    for _, cell in one.groupby([mr.CELL, "term"]):
        np.testing.assert_array_equal(
            cell.set_index("point")[counted].to_numpy(), arrival[counted].to_numpy()
        )
    # the same day as the day of a second and a third animal, each curve
    # shifted and tilted so that the animals differ at every point
    days = pd.concat(
        [
            curves.assign(
                animal=a,
                session_date=d,
                estimate=curves["estimate"] * (1.0 + 0.3 * k) + 0.1 * k,
            )
            for k, (a, d) in enumerate((("a", "d1"), ("b", "d1"), ("c", "d2")))
        ],
        ignore_index=True,
    )
    by_day = mss.cell_curves_by_day(days)
    assert set(counted) <= set(by_day.columns)
    over = mss.curves_over_animals(by_day, n_draws=20, seed=0)
    assert set(sr.REACH_COLUMNS) <= set(over.columns)
    curve = over[(over["axis"] == sf.ARRIVAL) & (over["term"] != "reward_effect")]
    curve = curve.sort_values("point")
    has = arrival[counted].sum(axis=1).to_numpy() > 0
    reached = np.logical_or.accumulate(has[::-1])[::-1]
    np.testing.assert_array_equal(curve["n_days_reaching"], np.where(reached, 3.0, 0.0))
    np.testing.assert_array_equal(
        curve["n_animals_reaching"], np.where(reached, 3.0, 0.0)
    )
    # the synthetic day's visits are short: no day has a row at the last point
    assert reached[0] and not reached[-1]
    # the counts are summed over the days
    np.testing.assert_array_equal(
        curve[counted].to_numpy(), 3 * arrival[counted].to_numpy()
    )


def test_counts_that_are_each_units_own_do_not_enter_the_day_curve():
    """A residual curve's ``rows`` differ between the cells of a day (the
    rows at a lag after the cell's own last spike): the day's mean curve is
    the one without them and carries no such column, while clock counts that
    differ between the cells, which are the day's, are refused."""
    curves = curve_rows(_HAND)
    per_cell = np.arange(len(curves), dtype=float)
    pd.testing.assert_frame_equal(
        mss.cell_curves_by_day(curves.assign(rows=per_cell)),
        mss.cell_curves_by_day(curves),
    )
    clock_count = mpfc_readings.CLOCK_COUNT_COLUMNS[0]
    with pytest.raises(ValueError, match="differ in a count"):
        mss.cell_curves_by_day(curves.assign(**{clock_count: per_cell}))


def test_a_days_curve_is_the_mean_of_its_cells_and_an_animal_the_mean_of_its_days():
    by_day = mss.cell_curves_by_day(curve_rows(_HAND))
    at = by_day[by_day["lag_s"] == 0.0].set_index(["animal", "session_date"])
    assert at.loc[("a", "d1"), "estimate"] == pytest.approx(1.0)
    assert at.loc[("a", "d2"), "estimate"] == pytest.approx(4.0)
    assert at.loc[("b", "d1"), "estimate"] == pytest.approx(1.5)
    assert at["n_cells"].to_dict() == {("a", "d1"): 3, ("a", "d2"): 1, ("b", "d1"): 2}
    # the cell without a value is counted by its reason and changes no mean
    assert at.loc[("a", "d1"), "n_cells_without_value"] == 1
    assert at.loc[("a", "d1"), mss.CELL_COUNT_COLUMNS[sf.FIT_NOT_KEPT]] == 1
    assert at.loc[("a", "d2"), "n_cells_without_value"] == 0
    assert set(by_day["why_no_value"]) == {""}

    over = mss.curves_over_animals(by_day, n_draws=200, seed=3)
    zero = over[over["lag_s"] == 0.0].iloc[0]
    # animal a is the mean of its days (2.5), not of its cells (1.75)
    assert zero["estimate"] == pytest.approx((2.5 + 1.5) / 2)
    assert zero["n_animals"] == 2
    assert zero["n_days"] == 3
    # the interval over the animals is regression.units' on the day values
    day_values = by_day[by_day["lag_s"] == 0.0]
    expected = unit_summary(
        unit_series(day_values, "day", "estimate"), "day", n_draws=200, seed=3
    )
    assert zero["pointwise_low"] == pytest.approx(expected["low"])
    assert zero["pointwise_high"] == pytest.approx(expected["high"])
    # the cells are counted at the animal level, beside the days
    assert zero["n_cells"] == 6
    assert zero["n_cells_without_value"] == 1
    assert zero[mss.CELL_COUNT_COLUMNS[sf.FIT_NOT_KEPT]] == 1
    assert zero["n_units_without_value"] == 0
    assert zero["event_set"] == "E_swr"


def test_the_spread_over_days_is_of_the_day_means():
    by_day = mss.cell_curves_by_day(curve_rows(_HAND))
    spread = mss.spread_of_days(by_day)
    a = spread[(spread["animal"] == "a") & (spread["lag_s"] == 0.0)].iloc[0]
    assert a["n_days"] == 2
    assert a["day_mean"] == pytest.approx(2.5)
    assert a["day_sd"] == pytest.approx(np.std([1.0, 4.0], ddof=1))


def test_a_day_with_no_cell_with_a_value_has_the_cells_reason_and_counts():
    cells = [cell_row("a", "d1", 0, None), cell_row("a", "d1", 1, None, why=LEFT_OUT)]
    by_day = mss.cell_curves_by_day(curve_rows(cells))
    assert by_day["estimate"].isna().all()
    assert (by_day["n_cells"] == 0).all()
    assert (by_day["n_cells_without_value"] == 2).all()
    assert sf.no_value_reason(by_day["why_no_value"].iloc[0]) == sf.VALUE_NOT_FINITE
    # one reason for every cell: the day has that reason
    one = mss.cell_curves_by_day(curve_rows(cells[:1]))
    assert sf.no_value_reason(one["why_no_value"].iloc[0]) == sf.FIT_NOT_KEPT


def test_with_one_animal_the_bands_over_animals_are_nan_with_the_counts():
    by_day = mss.cell_curves_by_day(curve_rows(_HAND[:5]))
    over = mss.curves_over_animals(by_day, n_draws=100, seed=0)
    assert over["low"].isna().all() and over["high"].isna().all()
    assert (over["n_animals"] == 1).all()
    assert (over["n_cells"] == 4).all()


# --- The share of responding cells ------------------------------------------------


def test_the_responding_share_splits_above_below_and_both():
    zero = np.zeros(GRID.size)
    cells = [
        # above zero at one lag
        cell_row("a", "d1", 0, 0.0, low=[-1, 0.1, -1], high=[1, 1, 1]),
        # below zero at one lag
        cell_row("a", "d1", 1, 0.0, low=[-1, -1, -1], high=[1, 1, -0.1]),
        # above at one lag and below at another: both
        cell_row("a", "d1", 2, 0.0, low=[0.1, -1, -1], high=[1, 1, -0.1]),
        # the band holds zero everywhere
        cell_row("a", "d1", 3, 0.0, low=zero - 1, high=zero + 1),
        cell_row("a", "d1", 4, None),
    ]
    per_cell = mss.responding_cells(curve_rows(cells))
    call = per_cell.set_index(mr.CELL)["call"].to_dict()
    assert call == {0: "above", 1: "below", 2: "both", 3: "none", 4: ""}
    # the per-cell call is not named ``response``: the run's label column of
    # that name (``series_pieces.LABEL_COLUMNS``) overwrote it when stored
    assert "response" not in per_cell
    assert per_cell.set_index(mr.CELL).loc[4, "why_no_value"] == NOT_KEPT
    shares = mss.responding_share_by_day(per_cell).set_index("estimand_id")
    assert shares.loc["share_responding", "estimate"] == pytest.approx(3 / 4)
    for name in ("share_above_only", "share_below_only", "share_both"):
        assert shares.loc[name, "estimate"] == pytest.approx(1 / 4)
    assert (shares["n_cells"] == 4).all()
    assert (shares["n_cells_without_value"] == 1).all()
    assert (shares[mss.CELL_COUNT_COLUMNS[sf.FIT_NOT_KEPT]] == 1).all()
    assert (shares["band_level"] == BAND_LEVEL).all()
    assert (shares["term"] == "k(E_swr)").all()


def test_the_shares_over_animals_are_the_mean_of_the_animals_day_means():
    def responding(animal, day, cell, yes):
        low = [0.1, -1, -1] if yes else [-1, -1, -1]
        return cell_row(animal, day, cell, 0.0, low=low, high=[1, 1, 1])

    cells = [
        responding("a", "d1", 0, True),
        responding("a", "d1", 1, False),
        responding("a", "d2", 0, True),
        responding("b", "d1", 0, False),
        responding("b", "d1", 1, False),
        responding("b", "d1", 2, True),
        cell_row("b", "d1", 3, None),
    ]
    shares = mss.responding_share_by_day(mss.responding_cells(curve_rows(cells)))
    over = mss.values_over_animals(shares, n_draws=200, seed=1)
    row = over[over["estimand_id"] == "share_responding"].iloc[0]
    # a: (1/2 + 1) / 2; b: 1/3
    assert row["estimate"] == pytest.approx(((0.5 + 1.0) / 2 + 1 / 3) / 2)
    assert row["n_cells"] == 6
    assert row["n_cells_without_value"] == 1
    assert row["band_level"] == BAND_LEVEL
    spread = mss.spread_of_days(shares)
    a = spread[
        (spread["animal"] == "a") & (spread["estimand_id"] == "share_responding")
    ].iloc[0]
    assert a["day_mean"] == pytest.approx(0.75)
    assert a["term"] == "k(E_swr)"


# --- The SD over cells and its noise floor ----------------------------------------


def test_the_sd_over_cells_and_its_floor_by_hand():
    cells = [
        cell_row("a", "d1", 0, 0.0, se=[0.1] * 3),
        cell_row("a", "d1", 1, 1.0, se=[0.2] * 3),
        cell_row("a", "d1", 2, 2.0, se=[0.2] * 3),
        cell_row("a", "d1", 3, None),
        cell_row("a", "d2", 0, 1.0),
    ]
    sd = mss.cell_sd_by_day(curve_rows(cells))
    d1 = sd[(sd["session_date"] == "d1") & (sd["lag_s"] == 0.0)]
    d1 = d1.set_index("reading")["estimate"]
    assert d1["cell_sd"] == pytest.approx(1.0)
    assert d1["cell_sd_noise_floor"] == pytest.approx(np.sqrt(0.03))
    # a day of one cell has no SD, and its reason
    d2 = sd[sd["session_date"] == "d2"]
    assert d2["estimate"].isna().all()
    assert (d2["n_cells"] == 1).all()
    assert d2["why_no_value"].str.contains("fewer than two cells").all()


@pytest.mark.parametrize("true_sd", [0.0, 1.0])
def test_the_sd_over_cells_is_about_its_floor_when_the_cells_are_alike(true_sd):
    rng = np.random.default_rng(5)
    n = 400
    truth = rng.normal(0.0, true_sd, n)
    se = rng.uniform(0.2, 0.4, n)
    cells = [
        cell_row(
            "a",
            "d1",
            i,
            float(truth[i] + rng.normal(0.0, se[i])),
            se=[se[i]] * 3,
        )
        for i in range(n)
    ]
    sd = mss.cell_sd_by_day(curve_rows(cells))
    at = sd[sd["lag_s"] == 0.0].set_index("reading")["estimate"]
    floor = at["cell_sd_noise_floor"]
    assert floor == pytest.approx(np.sqrt(np.mean(se**2)))
    # E[SD^2] = (SD of the true curves)^2 + floor^2
    assert at["cell_sd"] ** 2 - floor**2 == pytest.approx(
        np.var(truth, ddof=1), abs=0.03
    )


def test_the_sd_over_animals_reads_each_reading_apart():
    cells = [
        cell_row(a, "d1", i, float(i), se=[0.1] * 3) for a in "ab" for i in range(3)
    ]
    sd = mss.cell_sd_by_day(curve_rows(cells))
    over = mss.curves_over_animals(sd, n_draws=100, seed=0)
    at = over[over["lag_s"] == 0.0].set_index("reading")
    assert at.loc["cell_sd", "estimate"] == pytest.approx(1.0)
    assert at.loc["cell_sd_noise_floor", "estimate"] == pytest.approx(0.1)


# --- Peak time and sign ------------------------------------------------------------


def _bump_curve(height: float):
    grid = mpfc_models.KERNEL_GRID_S
    curve = height * np.exp(-0.5 * ((grid - 0.05) / 0.04) ** 2)
    return grid, curve


@pytest.mark.parametrize("height", [1.0, -1.0])
def test_the_peak_of_a_known_curve_and_its_interval(height):
    grid, curve = _bump_curve(height)
    C = np.eye(grid.size)
    V = 0.01**2 * np.eye(grid.size)
    found = mss.peak_of_curve(C, curve, V, grid, n_draws=500, seed=7)
    assert found["peak_lag_s"] == pytest.approx(0.05)
    assert found["peak_sign"] == np.sign(height)
    assert found["peak_value"] == pytest.approx(height)
    assert found["peak_lag_low"] <= 0.05 <= found["peak_lag_high"]
    # seeded: the same draw twice
    again = mss.peak_of_curve(C, curve, V, grid, n_draws=500, seed=7)
    assert again == found
    # more noise: a wider interval that still covers the peak
    wide = mss.peak_of_curve(
        C, curve, 0.3**2 * np.eye(grid.size), grid, n_draws=500, seed=7
    )
    assert wide["peak_lag_high"] - wide["peak_lag_low"] > (
        found["peak_lag_high"] - found["peak_lag_low"]
    )
    assert wide["peak_lag_low"] <= 0.05 <= wide["peak_lag_high"]


def _peaks(rows: list[tuple]) -> pd.DataFrame:
    """A per-cell peak table: (animal, day, cell, peak lag or None)."""
    out = []
    for animal, day, cell, lag in rows:
        out.append(
            {
                "animal": animal,
                "session_date": day,
                "epoch": "",
                "fit_by": "day",
                mr.CELL: cell,
                "kind": mpfc_models.KIND,
                "model": "Q-kinds",
                "settings": "s0",
                "term": "k(E_swr)",
                "peak_lag_s": np.nan if lag is None else lag,
                "peak_sign": np.nan if lag is None else (1.0 if lag >= 0 else -1.0),
                "peak_value": np.nan,
                "peak_lag_low": np.nan,
                "peak_lag_high": np.nan,
                "why_no_value": NOT_KEPT if lag is None else "",
            }
        )
    return pd.DataFrame(out)


def test_the_peaks_of_a_day_for_every_cell_and_for_the_responding_cells():
    peaks = _peaks(
        [
            ("a", "d1", 0, -0.1),
            ("a", "d1", 1, 0.0),
            ("a", "d1", 2, 0.05),
            ("a", "d1", 3, 0.2),
            ("a", "d1", 4, None),
        ]
    )
    responding = peaks[["animal", "session_date", mr.CELL, "model", "settings", "term"]]
    responding = responding.assign(call=["above", "none", "both", "below", ""])
    by_day = mss.peak_times_by_day(peaks, responding)
    every = by_day[by_day["cells"] == "all"].set_index("estimand_id")
    assert every.loc["peak_lag_median", "estimate"] == pytest.approx(0.025)
    assert every.loc["peak_lag_q25", "estimate"] == pytest.approx(
        np.quantile([-0.1, 0.0, 0.05, 0.2], 0.25)
    )
    assert every.loc["peak_positive_share", "estimate"] == pytest.approx(3 / 4)
    assert (every["n_cells"] == 4).all()
    assert (every["n_cells_without_value"] == 1).all()
    responders = by_day[by_day["cells"] == "responding"].set_index("estimand_id")
    assert responders.loc["peak_lag_median", "estimate"] == pytest.approx(0.05)
    assert (responders["n_cells"] == 3).all()
    assert (responders["n_cells_not_responding"] == 1).all()
    assert (responders["n_cells_without_value"] == 1).all()


# --- Simple values -------------------------------------------------------------------


def test_the_simple_values_of_a_day_are_the_mean_of_its_cells():
    rows = []
    for animal, day, cell, value in [
        ("a", "d1", 0, 1.0),
        ("a", "d1", 1, 3.0),
        ("a", "d1", 2, np.nan),
        ("a", "d2", 0, 6.0),
        ("b", "d1", 0, 0.0),
    ]:
        rows.append(
            {
                "animal": animal,
                "session_date": day,
                "epoch": "",
                "fit_by": "day",
                mr.CELL: cell,
                "kind": mpfc_models.KIND,
                "model": "B5",
                "settings": "s0",
                "estimand_id": sf.REWARD,
                "scale": "raw",
                "estimate": value,
                "se": 0.1,
                "why_no_value": NOT_KEPT if np.isnan(value) else "",
            }
        )
    by_day = mss.cell_values_by_day(pd.DataFrame(rows))
    assert by_day.set_index(["animal", "session_date"])["estimate"].to_dict() == {
        ("a", "d1"): 2.0,
        ("a", "d2"): 6.0,
        ("b", "d1"): 0.0,
    }
    over = mss.values_over_animals(by_day, n_draws=100, seed=0).iloc[0]
    assert over["estimate"] == pytest.approx((4.0 + 0.0) / 2)
    assert over["n_cells_without_value"] == 1
    assert over[mss.CELL_COUNT_COLUMNS[sf.FIT_NOT_KEPT]] == 1


# --- The variants beside their model -----------------------------------------------------


def test_a_reading_beside_the_same_reading_of_its_variants():
    tables = [
        curve_rows([cell_row("a", "d1", 0, level)], model=model)
        for model, level in [
            ("Q-kinds", 1.0),
            ("Q-kinds on B0", 3.0),
            ("Q-kinds on B5", 0.5),
            ("Q-event", 9.0),
        ]
    ]
    beside = mss.beside_variants(pd.concat(tables, ignore_index=True), "Q-kinds")
    assert len(beside) == GRID.size
    row = beside[beside["lag_s"] == 0.0].iloc[0]
    assert row["estimate_Q-kinds"] == 1.0
    assert row["estimate_Q-kinds on B0"] == 3.0
    assert row["difference_Q-kinds on B0"] == pytest.approx(2.0)
    assert row["difference_Q-kinds on B5"] == pytest.approx(-0.5)
    assert row["se_Q-kinds on B5"] == pytest.approx(0.1)
    assert "estimate_Q-event" not in beside.columns


def test_a_reading_of_one_model_only_stays_with_nan_beside_it():
    a = curve_rows([cell_row("a", "d1", 0, 1.0)], model="Q-kinds")
    b = curve_rows([cell_row("a", "d1", 1, 2.0)], model="Q-kinds on B0")
    beside = mss.beside_variants(pd.concat([a, b], ignore_index=True), "Q-kinds")
    assert len(beside) == 2 * GRID.size
    assert beside["difference_Q-kinds on B0"].isna().all()


# --- The wiring on a synthetic day fit -------------------------------------------------


@pytest.fixture(scope="module")
def planted_fit() -> mpfc_fit.DayFit:
    f = md.bump(0.05, 0.04, 1.0)
    day = md.day_rows(41, n_visits=20, visit_s=1.0, events_per_visit=4)
    term = md.summed_kernel(day, "E_nonlocal", f)
    rng = np.random.default_rng(141)
    rates = rng.uniform(10.0, 30.0, 6)
    day = md.with_counts(day, lambda b: np.log(rates[b] * md.STEP) + term, 6, 241)
    return mpfc_fit.fit_day("Q-event on B0", mpfc_design.prepare_day(day))


def test_the_peaks_of_a_fit_read_its_kernel_curves(planted_fit):
    peaks = mss.peak_times(planted_fit, n_draws=400, seed=2)
    curves = mpfc_readings.kernel_curves(planted_fit)
    assert len(peaks) == planted_fit.cell_ids.size
    for cell, curve in curves.groupby(mr.CELL):
        mine = peaks[peaks[mr.CELL] == cell].iloc[0]
        top = curve.iloc[int(np.argmax(np.abs(curve["estimate"].to_numpy())))]
        assert mine["peak_lag_s"] == pytest.approx(top["lag_s"])
        assert mine["peak_value"] == pytest.approx(top["estimate"])
    covered = (peaks["peak_lag_low"] <= 0.05) & (0.05 <= peaks["peak_lag_high"])
    assert covered.mean() >= 5 / 6
    again = mss.peak_times(planted_fit, n_draws=400, seed=2)
    pd.testing.assert_frame_equal(peaks, again)
    # the day's readings run on the fit's tables
    responding = mss.responding_cells(curves)
    assert (responding["call"] != "none").all()
    by_day = mss.peak_times_by_day(peaks, responding)
    assert set(by_day["cells"]) == {"all", "responding"}
    mean = mss.cell_curves_by_day(curves)
    np.testing.assert_allclose(
        mean["estimate"].to_numpy(),
        curves.groupby("lag_s")["estimate"].mean().to_numpy(),
    )


def _penalty_rows(animal, day, cells) -> pd.DataFrame:
    """A penalty table (``io.penalty_table``'s columns) of one
    day: ``cells`` is a list of (cell, block, log penalty, in null space,
    why_no_value)."""
    return pd.DataFrame(
        [
            {
                "animal": animal,
                "session_date": day,
                "epoch": "",
                "fit_by": "day",
                "kind": mpfc_models.KIND,
                "model": "Q-kinds",
                "settings": "s",
                mr.CELL: cell,
                "block": block,
                "term": block,
                "penalty_set": "reml",
                "log_penalty": lam,
                "at_boundary": False,
                "in_null_space": null,
                "choice": mpfc_fit.PER_CELL,
                "search": "initial start",
                "why_no_value": why,
            }
            for cell, block, lam, null, why in cells
        ]
    )


def test_the_flat_kernels_and_penalty_quartiles_of_a_day_by_hand():
    table = pd.concat(
        [
            _penalty_rows(
                "a",
                "d1",
                [
                    (0, "k(E_swr)", 2.0, False, ""),
                    (1, "k(E_swr)", 20.0, True, ""),
                    (2, "k(E_swr)", 4.0, False, ""),
                    (3, "k(E_swr)", 20.0, True, ""),
                    (4, "k(E_swr)", np.nan, False, NOT_KEPT),
                ],
            ),
            _penalty_rows(
                "a",
                "d1",
                [(0, "lam", 1.0, False, "")],
            ).assign(penalty_set="fixed"),
        ],
        ignore_index=True,
    )
    day = mss.penalty_states_by_day(table)
    # the weak penalty is not read
    assert set(day["term"]) == {"k(E_swr)"}
    value = day.set_index("estimand_id")["estimate"]
    assert value["share_flat"] == 0.5
    np.testing.assert_allclose(
        [
            value["log_penalty_q25"],
            value["log_penalty_median"],
            value["log_penalty_q75"],
        ],
        np.quantile([2.0, 20.0, 4.0, 20.0], [0.25, 0.5, 0.75]),
    )
    row = day.iloc[0]
    assert (row["n_cells"], row["n_cells_flat"], row["n_cells_without_value"]) == (
        4,
        2,
        1,
    )


def test_the_share_of_flat_kernels_over_animals_is_the_mean_of_day_means():
    days = []
    shares = {
        ("a", "d1"): [True, False],
        ("a", "d2"): [True, True],
        ("b", "d1"): [False, False],
    }
    for (animal, day), nulls in shares.items():
        days.append(
            _penalty_rows(
                animal,
                day,
                [(c, "k(E_swr)", 3.0 + 10 * n, n, "") for c, n in enumerate(nulls)],
            )
        )
    by_day = mss.penalty_states_by_day(pd.concat(days, ignore_index=True))
    flat = by_day[by_day["estimand_id"] == "share_flat"]
    over = mss.values_over_animals(flat, n_draws=50, seed=0)
    # animal a: days 0.5 and 1.0, mean 0.75; animal b: 0.0
    np.testing.assert_allclose(over["estimate"].iloc[0], (0.75 + 0.0) / 2)
    assert over["n_cells_flat"].iloc[0] == 3


# --- How alike the two kinds' responses are ------------------------------------------


def _kind_rows(cells: list[tuple]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-cell peaks and calls of the two kinds' kernels: (animal, day, cell,
    SWR peak, SWR call, No SWR peak, No SWR call); a peak None is a cell
    without a value."""
    peaks, calls = [], []
    for animal, day, cell, *pairs in cells:
        for term, (peak, call) in zip(
            ("k(E_swr)", "k(E_noswr)"), (pairs[:2], pairs[2:]), strict=True
        ):
            key = {
                "animal": animal,
                "session_date": day,
                "epoch": "",
                "fit_by": "day",
                mr.CELL: cell,
                "kind": mpfc_models.KIND,
                "model": "Q-kinds",
                "settings": "s0",
                "term": term,
            }
            why = NOT_KEPT if peak is None else ""
            peaks.append(
                key
                | {
                    "peak_value": np.nan if peak is None else peak,
                    "peak_sign": np.nan if peak is None else np.sign(peak),
                    "why_no_value": why,
                }
            )
            calls.append(key | {"call": call, "why_no_value": why})
    return pd.DataFrame(peaks), pd.DataFrame(calls)


def test_the_kinds_similarity_of_a_day_by_hand():
    peaks, calls = _kind_rows(
        [
            ("a", "d1", 0, 0.5, "above", 0.4, "above"),
            ("a", "d1", 1, -0.3, "below", 0.2, "above"),
            ("a", "d1", 2, 0.2, "none", 0.1, "above"),
            ("a", "d1", 3, 0.1, "above", -0.5, "below"),
            ("a", "d1", 4, None, "", None, ""),
        ]
    )
    day = mss.kind_similarity_by_day(peaks, calls).set_index("estimand_id")
    # responding to both: cells 0, 1 and 3; the same sign: cell 0
    same = day.loc["same_sign_share"]
    assert same["estimate"] == pytest.approx(1 / 3)
    assert same["cells"] == "responding to both"
    assert same["n_cells"] == 3
    assert same["n_cells_not_responding"] == 1
    assert same["n_cells_without_value"] == 1
    # Spearman over the four cells with both peaks: ranks (4, 1, 3, 2) and
    # (4, 3, 2, 1), d^2 summing to 6: 1 - 6 * 6 / (4 * 15)
    rho = day.loc["peak_rank_correlation"]
    assert rho["estimate"] == pytest.approx(0.4)
    assert rho["cells"] == "all"
    assert rho["n_cells"] == 4
    assert rho["n_cells_without_value"] == 1
    assert (day["term"] == "k(E_swr) vs k(E_noswr)").all()
    assert (day["scale"] == "raw").all()
    assert set(day["why_no_value"]) == {""}


def test_the_kinds_similarity_without_cells_has_a_reason_and_reduces_by_animal():
    peaks, calls = _kind_rows(
        [
            # day a/d1: no cell responds to both, so no share
            ("a", "d1", 0, 0.5, "above", 0.4, "none"),
            ("a", "d1", 1, 0.2, "none", 0.3, "above"),
            # day a/d2: one cell responding to both, of one sign
            ("a", "d2", 0, 0.5, "above", 0.4, "above"),
            ("a", "d2", 1, 0.1, "none", 0.2, "none"),
            # animal b: of opposite signs
            ("b", "d1", 0, 0.5, "above", -0.4, "below"),
            ("b", "d1", 1, -0.2, "below", 0.3, "above"),
        ]
    )
    day = mss.kind_similarity_by_day(peaks, calls)
    share = day[day["estimand_id"] == "same_sign_share"].set_index(
        ["animal", "session_date"]
    )
    assert np.isnan(share.loc[("a", "d1"), "estimate"])
    assert share.loc[("a", "d1"), "why_no_value"] != ""
    assert share.loc[("a", "d2"), "estimate"] == 1.0
    assert share.loc[("b", "d1"), "estimate"] == 0.0
    over = mss.values_over_animals(day, n_draws=200, seed=1)
    row = over[over["estimand_id"] == "same_sign_share"].iloc[0]
    # animal a: its one day with a value (1.0); b: 0.0
    assert row["estimate"] == pytest.approx(0.5)
    assert row["n_animals"] == 2
    spread = mss.spread_of_days(day)
    a = spread[(spread["animal"] == "a") & (spread["estimand_id"] == "same_sign_share")]
    assert a["day_mean"].iloc[0] == pytest.approx(1.0)


# --- When the responding cells' peaks fall ------------------------------------------


def test_the_peak_time_histogram_is_the_mean_of_the_animals_shares():
    """Unit -> day -> animal: a day's shares and median over its responding
    units, an animal's the mean over its days, then the mean over the
    animals. Animal a's two days differ in their units (2 and 1) and their
    medians (-0.05 and 0), so pooling its units would give other numbers."""
    peaks, calls = _kind_rows(
        [
            ("a", "d1", 0, 0.5, "above", 0.1, "none"),
            ("a", "d1", 1, -0.5, "below", 0.1, "none"),
            ("a", "d2", 0, 0.5, "both", 0.1, "none"),
            ("a", "d2", 1, 0.5, "none", 0.1, "none"),  # no response: no peak time
            ("b", "d1", 0, 0.5, "above", 0.1, "none"),
            ("b", "d1", 1, None, "", None, ""),  # no value
        ]
    )
    lags = {("a", "d1", 0): -0.1, ("a", "d1", 1): 0.0, ("a", "d2", 0): 0.0}
    lags |= {("a", "d2", 1): -0.1, ("b", "d1", 0): 0.1, ("b", "d1", 1): np.nan}
    peaks["peak_lag_s"] = [
        lags[(a, d, c)] for a, d, c in peaks[["animal", "session_date", mr.CELL]].values
    ]
    edges = np.array([-0.15, -0.05, 0.05, 0.15])
    hist, medians = mss.peak_time_histogram(peaks, calls, edges, terms=("k(E_swr)",))
    swr = hist[hist["term"] == "k(E_swr)"]
    # a: d1 1/2, 1/2, 0 and d2 0, 1, 0, so 1/4, 3/4, 0; b: 0, 0, 1
    # (its units pooled, a would be 1/3, 2/3, 0)
    assert swr["share"].tolist() == pytest.approx([1 / 8, 3 / 8, 1 / 2])
    assert swr["lo"].tolist() == pytest.approx([-0.15, -0.05, 0.05])
    assert swr["hi"].tolist() == pytest.approx([-0.05, 0.05, 0.15])
    by_animal = medians.set_index("animal")
    # a: the mean of its days' medians, (-0.05 + 0) / 2 (pooled: 0)
    assert by_animal.loc["a", "median_peak_lag_s"] == pytest.approx(-0.025)
    assert by_animal.loc["a", "n_cells"] == 3
    assert by_animal.loc["a", "n_days"] == 2
    assert by_animal.loc["b", "median_peak_lag_s"] == pytest.approx(0.1)
    assert by_animal.loc["b", "n_cells"] == 1
    assert by_animal.loc["b", "n_days"] == 1
    assert (swr["n_animals"] == 2).all()
    assert (swr["n_cells"] == 4).all()
    assert (swr["n_days"] == 3).all()
    assert medians["mean_over_animals"].tolist() == pytest.approx([0.0375, 0.0375])
