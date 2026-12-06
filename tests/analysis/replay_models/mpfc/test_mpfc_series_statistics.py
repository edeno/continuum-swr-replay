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
from continuum_swr_replay.analysis.replay_models.mpfc import mpfc_rows as mr
from continuum_swr_replay.analysis.replay_models.mpfc import mpfc_series as ms
from continuum_swr_replay.analysis.replay_models.mpfc import (
    mpfc_series_statistics as mss,
)
from continuum_swr_replay.analysis.replay_models.mpfc import synthetic_days as md

GRID = np.array([-0.01, 0.0, 0.01])
NOT_KEPT = sf.no_value(sf.FIT_NOT_KEPT, "no finite maximum")
LEFT_OUT = sf.no_value(sf.TERM_LEFT_OUT, "k(E_swr): support")


def _curves(
    cells: list[dict], term: str = "k(E_swr)", model: str = "Q-kinds"
) -> pd.DataFrame:
    """A per-cell curve table in ``mpfc_series.kernel_curves``' columns: one
    entry per cell with ``animal``, ``day``, ``cell``, and ``estimate`` (one
    per grid point, or None for a cell without a value, then ``why``),
    optionally ``se``, ``low``, ``high``."""
    rows = []
    for c in cells:
        estimate = (
            np.full(GRID.size, np.nan)
            if c.get("estimate") is None
            else np.asarray(c["estimate"], dtype=float)
        )
        se = np.asarray(c.get("se", np.full(GRID.size, 0.1)), dtype=float)
        low = np.asarray(c.get("low", estimate - 2 * se), dtype=float)
        high = np.asarray(c.get("high", estimate + 2 * se), dtype=float)
        why = "" if c.get("estimate") is not None else c["why"]
        for j, lag in enumerate(GRID):
            rows.append(
                {
                    "animal": c["animal"],
                    "session_date": c["day"],
                    "epoch": "",
                    "fit_by": "day",
                    mr.CELL: c["cell"],
                    "kind": ms.KIND,
                    "model": model,
                    "settings": "s0",
                    "term": term,
                    "event_set": "E_swr",
                    "weight": "",
                    "lag_s": lag,
                    "estimate": estimate[j],
                    "se": np.nan if why else se[j],
                    "low": np.nan if why else low[j],
                    "high": np.nan if why else high[j],
                    "why_no_value": why,
                }
            )
    return pd.DataFrame(rows)


def _cell(animal, day, cell, level=None, why=NOT_KEPT, **kwargs) -> dict:
    """A cell whose curve is ``level`` plus ten times the lag (None: no value)."""
    estimate = None if level is None else level + 10 * GRID
    return (
        {"animal": animal, "day": day, "cell": cell, "estimate": estimate}
        | ({"why": why} if level is None else {})
        | kwargs
    )


#: Animal a has two days of three and one cells (and a cell without a value
#: on its first day); animal b one day of two cells.
_HAND = [
    _cell("a", "d1", 0, 1.0),
    _cell("a", "d1", 1, 0.0),
    _cell("a", "d1", 2, 2.0),
    _cell("a", "d1", 3, None),
    _cell("a", "d2", 0, 4.0),
    _cell("b", "d1", 0, 0.0),
    _cell("b", "d1", 1, 3.0),
]


def test_a_days_curve_is_the_mean_of_its_cells_and_an_animal_the_mean_of_its_days():
    by_day = mss.cell_curves_by_day(_curves(_HAND))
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
    by_day = mss.cell_curves_by_day(_curves(_HAND))
    spread = mss.spread_of_days(by_day)
    a = spread[(spread["animal"] == "a") & (spread["lag_s"] == 0.0)].iloc[0]
    assert a["n_days"] == 2
    assert a["day_mean"] == pytest.approx(2.5)
    assert a["day_sd"] == pytest.approx(np.std([1.0, 4.0], ddof=1))


def test_a_day_with_no_cell_with_a_value_has_the_cells_reason_and_counts():
    cells = [_cell("a", "d1", 0, None), _cell("a", "d1", 1, None, why=LEFT_OUT)]
    by_day = mss.cell_curves_by_day(_curves(cells))
    assert by_day["estimate"].isna().all()
    assert (by_day["n_cells"] == 0).all()
    assert (by_day["n_cells_without_value"] == 2).all()
    assert sf.no_value_reason(by_day["why_no_value"].iloc[0]) == sf.VALUE_NOT_FINITE
    # one reason for every cell: the day has that reason
    one = mss.cell_curves_by_day(_curves(cells[:1]))
    assert sf.no_value_reason(one["why_no_value"].iloc[0]) == sf.FIT_NOT_KEPT


def test_with_one_animal_the_bands_over_animals_are_nan_with_the_counts():
    by_day = mss.cell_curves_by_day(_curves(_HAND[:5]))
    over = mss.curves_over_animals(by_day, n_draws=100, seed=0)
    assert over["low"].isna().all() and over["high"].isna().all()
    assert (over["n_animals"] == 1).all()
    assert (over["n_cells"] == 4).all()


# --- The share of responding cells ------------------------------------------------


def test_the_responding_share_splits_above_below_and_both():
    zero = np.zeros(GRID.size)
    cells = [
        # above zero at one lag
        _cell("a", "d1", 0, 0.0, low=[-1, 0.1, -1], high=[1, 1, 1]),
        # below zero at one lag
        _cell("a", "d1", 1, 0.0, low=[-1, -1, -1], high=[1, 1, -0.1]),
        # above at one lag and below at another: both
        _cell("a", "d1", 2, 0.0, low=[0.1, -1, -1], high=[1, 1, -0.1]),
        # the band holds zero everywhere
        _cell("a", "d1", 3, 0.0, low=zero - 1, high=zero + 1),
        _cell("a", "d1", 4, None),
    ]
    per_cell = mss.responding_cells(_curves(cells))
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
        return _cell(animal, day, cell, 0.0, low=low, high=[1, 1, 1])

    cells = [
        responding("a", "d1", 0, True),
        responding("a", "d1", 1, False),
        responding("a", "d2", 0, True),
        responding("b", "d1", 0, False),
        responding("b", "d1", 1, False),
        responding("b", "d1", 2, True),
        _cell("b", "d1", 3, None),
    ]
    shares = mss.responding_share_by_day(mss.responding_cells(_curves(cells)))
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
        _cell("a", "d1", 0, 0.0, se=[0.1] * 3),
        _cell("a", "d1", 1, 1.0, se=[0.2] * 3),
        _cell("a", "d1", 2, 2.0, se=[0.2] * 3),
        _cell("a", "d1", 3, None),
        _cell("a", "d2", 0, 1.0),
    ]
    sd = mss.cell_sd_by_day(_curves(cells))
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
        _cell(
            "a",
            "d1",
            i,
            float(truth[i] + rng.normal(0.0, se[i])),
            se=[se[i]] * 3,
        )
        for i in range(n)
    ]
    sd = mss.cell_sd_by_day(_curves(cells))
    at = sd[sd["lag_s"] == 0.0].set_index("reading")["estimate"]
    floor = at["cell_sd_noise_floor"]
    assert floor == pytest.approx(np.sqrt(np.mean(se**2)))
    # E[SD^2] = (SD of the true curves)^2 + floor^2
    assert at["cell_sd"] ** 2 - floor**2 == pytest.approx(
        np.var(truth, ddof=1), abs=0.03
    )


def test_the_sd_over_animals_reads_each_reading_apart():
    cells = [_cell(a, "d1", i, float(i), se=[0.1] * 3) for a in "ab" for i in range(3)]
    sd = mss.cell_sd_by_day(_curves(cells))
    over = mss.curves_over_animals(sd, n_draws=100, seed=0)
    at = over[over["lag_s"] == 0.0].set_index("reading")
    assert at.loc["cell_sd", "estimate"] == pytest.approx(1.0)
    assert at.loc["cell_sd_noise_floor", "estimate"] == pytest.approx(0.1)


# --- Peak time and sign ------------------------------------------------------------


def _bump_curve(height: float):
    grid = ms.KERNEL_GRID_S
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
                "kind": ms.KIND,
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
                "kind": ms.KIND,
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
        _curves([_cell("a", "d1", 0, level)], model=model)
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
    a = _curves([_cell("a", "d1", 0, 1.0)], model="Q-kinds")
    b = _curves([_cell("a", "d1", 1, 2.0)], model="Q-kinds on B0")
    beside = mss.beside_variants(pd.concat([a, b], ignore_index=True), "Q-kinds")
    assert len(beside) == 2 * GRID.size
    assert beside["difference_Q-kinds on B0"].isna().all()


# --- The wiring on a synthetic day fit -------------------------------------------------


@pytest.fixture(scope="module")
def planted_fit() -> ms.DayFit:
    f = md.bump(0.05, 0.04, 1.0)
    day = md.day_rows(41, n_visits=20, visit_s=1.0, events_per_visit=4)
    term = md.summed_kernel(day, "E_nonlocal", f)
    rng = np.random.default_rng(141)
    rates = rng.uniform(10.0, 30.0, 6)
    day = md.with_counts(day, lambda b: np.log(rates[b] * md.STEP) + term, 6, 241)
    return ms.fit_day("Q-event on B0", ms.prepare_day(day))


def test_the_peaks_of_a_fit_read_its_kernel_curves(planted_fit):
    peaks = mss.peak_times(planted_fit, n_draws=400, seed=2)
    curves = ms.kernel_curves(planted_fit)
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
    """A penalty table (``mpfc_series_io.penalty_table``'s columns) of one
    day: ``cells`` is a list of (cell, block, log penalty, in null space,
    why_no_value)."""
    return pd.DataFrame(
        [
            {
                "animal": animal,
                "session_date": day,
                "epoch": "",
                "fit_by": "day",
                "kind": ms.KIND,
                "model": "Q-kinds",
                "settings": "s",
                mr.CELL: cell,
                "block": block,
                "term": block,
                "penalty_set": "reml",
                "log_penalty": lam,
                "at_boundary": False,
                "in_null_space": null,
                "choice": ms.PER_CELL,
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
                "kind": ms.KIND,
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


# --- How alike two kernels are over cells, lag by lag --------------------------------


def test_the_kernels_resemblance_raw_and_corrected_for_noise_by_hand():
    rows = []
    # animal a, one lag, four cells: kernel A = [0, 1, 2, 3], B = [0, 2, 2, 4]
    for cell, (va, vb) in enumerate([(0, 0), (1, 2), (2, 2), (3, 4)]):
        for term, value, se in (("k(E_swr)", va, 0.5), ("k(E_lfp_only)", vb, 1.0)):
            rows.append(
                {
                    "animal": "a",
                    "session_date": "d1",
                    "cell_id": cell,
                    "model": "joint",
                    "term": term,
                    "lag_s": 0.0,
                    "estimate": float(value),
                    "se": se,
                    "why_no_value": "",
                }
            )
    curves = pd.DataFrame(rows)
    out = mss.kernel_resemblance(curves, "k(E_swr)", "k(E_lfp_only)")
    row = out.iloc[0]
    a = np.array([0, 1, 2, 3.0])
    b = np.array([0, 2, 2, 4.0])
    cov = np.cov(a, b, ddof=1)
    assert row["raw"] == pytest.approx(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]))
    # var a = 1.6667 - 0.25, var b = 2.9167 - 1.0
    expected = cov[0, 1] / np.sqrt((cov[0, 0] - 0.25) * (cov[1, 1] - 1.0))
    assert row["corrected"] == pytest.approx(expected)
    assert row["n_cells"] == 4
    assert row["animal"] == "a"


def test_the_kernels_resemblance_is_the_mean_of_the_animals_days():
    """An animal's correlation at a lag is the mean of its days' (each over
    the day's units), not the correlation over its days' units pooled: day
    d1 (3 units) agrees perfectly, day d2 (4 units) is opposite, but d2's
    level is shifted, so pooled they agree."""
    days = {
        "d1": [(0.0, 0.0), (1.0, 1.0), (2.0, 2.0)],
        "d2": [(10.0, 13.0), (11.0, 12.0), (12.0, 11.0), (13.0, 10.0)],
    }
    rows = []
    for date, values in days.items():
        for cell, pair in enumerate(values):
            for term, value in zip(("k(E_swr)", "k(E_lfp_only)"), pair, strict=True):
                rows.append(
                    {
                        "animal": "a",
                        "session_date": date,
                        "cell_id": cell,
                        "model": "joint",
                        "term": term,
                        "lag_s": 0.0,
                        "estimate": value,
                        "se": 0.01,
                        "why_no_value": "",
                    }
                )
    row = mss.kernel_resemblance(pd.DataFrame(rows), "k(E_swr)", "k(E_lfp_only)").iloc[
        0
    ]
    assert row["raw"] == pytest.approx(0.0)
    assert row["n_cells"] == 7 and row["n_days"] == 2
    pairs = np.array([p for v in days.values() for p in v])
    pooled = np.corrcoef(pairs[:, 0], pairs[:, 1])[0, 1]
    assert pooled > 0.9


def test_a_corrected_variance_not_positive_has_no_corrected_value():
    rows = []
    for cell, (va, vb) in enumerate([(0, 0), (1, 1), (0, 1)]):
        for term, value, se in (("k(E_swr)", va, 5.0), ("k(E_lfp_only)", vb, 0.1)):
            rows.append(
                {
                    "animal": "a",
                    "session_date": "d1",
                    "cell_id": cell,
                    "model": "joint",
                    "term": term,
                    "lag_s": 0.01,
                    "estimate": float(value),
                    "se": se,
                    "why_no_value": "",
                }
            )
    out = mss.kernel_resemblance(pd.DataFrame(rows), "k(E_swr)", "k(E_lfp_only)")
    assert np.isfinite(out["raw"].iloc[0])
    assert np.isnan(out["corrected"].iloc[0])
