"""The example rasters' analysis: each event's spikes by lag, the rows of a
cell's fit, and the observed and expected rates of a lag axis."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models.mpfc import event_rasters as er

STEP = 0.002


def _rows(epoch: str, starts: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "animal": "a",
            "session_date": "d",
            "epoch": epoch,
            "bin_start_s": starts,
            "bin_end_s": starts + STEP,
        }
    )


def _events(epoch: str, starts: list[float], ids: list[int]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "animal": "a",
            "session_date": "d",
            "epoch": epoch,
            "event_id": ids,
            "event_start_s": starts,
        }
    )


def test_a_raster_puts_each_rows_spikes_at_its_lag_and_marks_no_data():
    # rows every 2 ms over 0-1 s, but none between 0.40 and 0.50 s (not a row)
    starts = np.arange(500) * STEP
    starts = starts[(starts < 0.40 - 1e-9) | (starts >= 0.50 - 1e-9)]
    rows = _rows("e1", starts)
    counts = np.zeros(len(rows), dtype=int)
    # a spike on the row whose center is 0.601 s: 101 ms after an event at 0.5
    counts[np.argmin(np.abs(starts + STEP / 2 - 0.601))] = 2
    # the second event first in the table: the raster is in time order
    events = _events("e1", [0.9, 0.5005], [7, 3])
    raster = er.event_raster(rows, counts, events)
    assert raster.events["event_id"].tolist() == [3, 7]
    assert raster.lag_edges[0] == pytest.approx(-0.25)
    assert raster.lag_edges[-1] == pytest.approx(0.25)
    assert raster.spikes.shape == raster.has_row.shape == (2, 250)
    # the spike: center 0.601 less start 0.5005 is 100.5 ms: the cell
    # [100, 102) ms, index (0.1005 + 0.25) / 0.002 = 175
    assert raster.spikes[0, 175] == 2
    assert raster.spikes.sum() == 2
    # event 3: the rows between 0.40 and 0.50 s are no data (lags of about
    # -100 to 0 ms), the others hold a row
    center = (np.arange(250) + 0.5) * STEP - 0.25 + 0.5005
    gap = (center > 0.40 + 0.001) & (center < 0.50 - 0.001)
    assert not raster.has_row[0, gap].any()
    assert raster.has_row[0, (center < 0.399) | (center > 0.501)].all()
    # event 7 at 0.9 s: its window runs past the last row (1 s): no data there
    late = (np.arange(250) + 0.5) * STEP - 0.25 + 0.9
    assert not raster.has_row[1, late > 1.0].any()
    assert raster.has_row[1, late < 0.999].all()
    assert raster.events["n_rows"].tolist() == [
        int(raster.has_row[0].sum()),
        int(raster.has_row[1].sum()),
    ]
    assert raster.n_events_without_rows == 0


def test_an_event_of_an_epoch_out_of_the_fit_reaches_no_row():
    rows = _rows("e1", np.arange(200) * STEP)
    events = pd.concat(
        [_events("e1", [0.2], [1]), _events("e2", [0.2], [2])], ignore_index=True
    )
    raster = er.event_raster(rows, np.ones(len(rows), dtype=int), events)
    assert raster.events["event_id"].tolist() == [1]
    assert raster.n_events_without_rows == 1
    # every row of e1 within 250 ms of 0.2 s holds one spike
    assert raster.spikes.sum() == raster.has_row.sum() == raster.events["n_rows"][0]


def test_rows_of_a_silent_epoch_are_not_in_the_cells_fit():
    rows = pd.concat(
        [_rows("e1", np.arange(3) * STEP), _rows("e2", np.arange(2) * STEP)],
        ignore_index=True,
    )
    silent = er.silent_epochs(json.dumps({"a/d/e2": 2}))
    assert silent == [("a", "d", "e2")]
    keep = er.rows_in_cell_fit(rows, silent)
    assert keep.tolist() == [True, True, True, False, False]
    assert er.rows_in_cell_fit(rows, er.silent_epochs("{}")).all()


def test_rows_of_more_than_one_length_are_refused():
    rows = _rows("e1", np.arange(10) * STEP)
    rows.loc[3, "bin_end_s"] += STEP
    with pytest.raises(ValueError, match="one length"):
        er.event_raster(rows, np.zeros(10), _events("e1", [0.01], [1]))


def test_the_lag_rates_are_spikes_over_seconds_without_the_cell_out_of_reach():
    residuals = pd.DataFrame(
        {
            "cell_id": 4,
            "model": "Q-kinds",
            "axis": ["lag_E_swr"] * 3 + ["lag_E_noswr"],
            "state": "all",
            "cell": ["1", "0", er.OUT_OF_REACH, "0"],
            "lo": [-0.005, -0.015, np.nan, -0.015],
            "hi": [0.005, -0.005, np.nan, -0.005],
            "point": [0.0, -0.01, np.nan, -0.01],
            "rows": [5, 5, 100, 5],
            "seconds": [0.5, 0.0, 10.0, 0.5],
            "observed": [3.0, 0.0, 10.0, 1.0],
            "expected": [2.0, 0.0, 9.0, 1.5],
        }
    )
    rates = er.lag_rates(residuals, "E_swr")
    assert rates["point"].tolist() == [-0.01, 0.0]
    assert rates["observed_hz"].iloc[1] == pytest.approx(6.0)
    assert rates["expected_hz"].iloc[1] == pytest.approx(4.0)
    # a lag cell with no second has no rate
    assert np.isnan(rates["observed_hz"].iloc[0])
    with pytest.raises(ValueError, match="no lag cell"):
        er.lag_rates(residuals, "E_lfp")


def test_the_events_reaching_a_row_are_counted_per_epoch():
    rows = pd.concat(
        [_rows("e1", np.arange(100) * STEP), _rows("e2", np.arange(100) * STEP)],
        ignore_index=True,
    )
    events = pd.concat(
        [
            # e1: one event within the rows, one 0.3 s past the last row
            _events("e1", [0.1, 0.5], [1, 2]),
            _events("e3", [0.1], [3]),  # an epoch with no rows
        ],
        ignore_index=True,
    )
    counts = er.events_reaching_by_epoch(rows, events)
    assert counts.to_dict() == {("a", "d", "e1"): 1, ("a", "d", "e2"): 0}


def test_the_fitted_rate_is_a_baseline_times_the_kernel_by_hand():
    rates = pd.DataFrame(
        {
            "point": [-0.01, 0.0],
            "seconds": [1.0, 2.0],
            "expected": [3.0, 6.0],
        }
    )
    curve = pd.DataFrame(
        {
            "lag_s": [0.0, -0.01, 0.01],
            "estimate": [np.log(2.0), 0.0, 5.0],
            "low": [0.0, -1.0, 4.0],
            "high": [np.log(4.0), 1.0, 6.0],
        }
    )
    fitted = er.fitted_lag_rate(rates, curve)
    # baseline: 9 expected spikes over 1 * exp(0) + 2 * exp(log 2) = 5 s
    assert fitted["baseline_hz"].tolist() == pytest.approx([1.8, 1.8])
    assert fitted["point"].tolist() == [-0.01, 0.0]
    assert fitted["fitted_hz"].tolist() == pytest.approx([1.8, 3.6])
    assert fitted["low_hz"].tolist() == pytest.approx([1.8 * np.exp(-1.0), 1.8])
    assert fitted["high_hz"].tolist() == pytest.approx([1.8 * np.e, 7.2])
    # the expected spikes summed over the lag cells are kept
    assert (fitted["fitted_hz"] * rates["seconds"]).sum() == pytest.approx(9.0)


def test_the_fitted_rate_needs_the_kernel_at_every_lag_cell():
    rates = pd.DataFrame(
        {"point": [0.0, 0.02], "seconds": [1.0, 1.0], "expected": [1.0, 1.0]}
    )
    curve = pd.DataFrame(
        {"lag_s": [0.0], "estimate": [0.0], "low": [0.0], "high": [0.0]}
    )
    with pytest.raises(ValueError, match="no kernel value"):
        er.fitted_lag_rate(rates, curve)


def test_joined_lag_cells_sum_spikes_and_seconds():
    rates = pd.DataFrame(
        {
            "lo": [-0.025, -0.015, -0.005, 0.005, 0.015],
            "hi": [-0.015, -0.005, 0.005, 0.015, 0.025],
            "point": [-0.02, -0.01, 0.0, 0.01, 0.02],
            "seconds": [1.0, 3.0, 2.0, 2.0, 0.5],
            "observed": [2.0, 6.0, 0.0, 4.0, 1.0],
        }
    )
    joined = er.joined_lag_rates(rates, 2)
    # pairs from the first cell; the last bin is the one cell left
    assert joined["lo"].tolist() == pytest.approx([-0.025, -0.005, 0.015])
    assert joined["hi"].tolist() == pytest.approx([-0.005, 0.015, 0.025])
    assert joined["observed"].tolist() == [8.0, 4.0, 1.0]
    assert joined["seconds"].tolist() == [4.0, 4.0, 0.5]
    assert joined["observed_hz"].tolist() == pytest.approx([2.0, 1.0, 2.0])
    assert joined["n_cells"].tolist() == [2, 2, 1]
    # one cell a bin: the stored cells' rates
    same = er.joined_lag_rates(rates, 1)
    assert same["observed_hz"].tolist() == pytest.approx([2.0, 2.0, 0.0, 2.0, 2.0])


def test_the_day_s_slices_passed_give_the_same_rasters_and_counts():
    """With the day's epoch slices passed (``PreparedDay.slices``, moved up
    for a silent epoch by ``cell_fit_slices``), the rasters and the counts
    per epoch are those made from the rows alone."""
    from continuum_swr_replay.analysis.replay_models.mpfc import design as mpfc_design

    rng = np.random.default_rng(0)
    rows = pd.concat(
        [_rows(e, np.arange(300) * STEP) for e in ("e1", "e2", "e3")],
        ignore_index=True,
    )
    events = pd.concat(
        [
            _events(e, list(rng.uniform(0, 0.7, 6)), list(range(10 * k, 10 * k + 6)))
            for k, e in enumerate(("e1", "e2", "e3"))
        ],
        ignore_index=True,
    )
    day_slices = mpfc_design.epoch_slices(rows)
    reaching = er.events_reaching_by_epoch(rows, events)
    pd.testing.assert_series_equal(
        er.events_reaching_by_epoch(rows, events, day_slices), reaching
    )
    counts = rng.poisson(0.3, len(rows))
    for silent in ([], [("a", "d", "e2")]):
        keep = er.rows_in_cell_fit(rows, silent)
        fit_rows, fit_counts = rows.loc[keep], counts[keep]
        slices = er.cell_fit_slices(day_slices, silent)
        assert slices == mpfc_design.epoch_slices(fit_rows.reset_index(drop=True))
        alone = er.event_raster(fit_rows, fit_counts, events)
        passed = er.event_raster(fit_rows, fit_counts, events, slices=slices)
        pd.testing.assert_frame_equal(passed.events, alone.events)
        np.testing.assert_array_equal(passed.spikes, alone.spikes)
        np.testing.assert_array_equal(passed.has_row, alone.has_row)
        np.testing.assert_array_equal(passed.lag_edges, alone.lag_edges)
        assert passed.n_events_without_rows == alone.n_events_without_rows


def _day() -> SimpleNamespace:
    """A day as ``design.PreparedDay`` holds it: two epochs of 1 s of rows,
    one spike count per cell, and each kind's events."""
    rows = pd.concat(
        [_rows("e1", np.arange(500) * STEP), _rows("e2", np.arange(500) * STEP)],
        ignore_index=True,
    )
    counts = np.zeros((len(rows), 2), dtype=int)
    counts[::50, 1] = 1  # cell 1: a spike every 100 ms
    events = {
        "E_noswr": _events("e1", [0.3, 0.6], [1, 2]),
        "E_swr": pd.concat(
            [_events("e1", [0.5], [3]), _events("e2", [0.5], [4])], ignore_index=True
        ),
        "E_lfp_only": _events("e2", [0.2], [5]),
    }
    slices = {("a", "d", "e1"): slice(0, 500), ("a", "d", "e2"): slice(500, 1000)}
    return SimpleNamespace(rows=rows, counts=counts, events=events, slices=slices)


def test_each_kinds_events_reaching_a_row_are_counted_per_epoch():
    reaching = er.kinds_reaching_by_epoch(_day())
    assert list(reaching) == list(er.RIPPLE_SETS)
    assert {k: v.to_dict() for k, v in reaching.items()} == {
        "No SWR": {("a", "d", "e1"): 2, ("a", "d", "e2"): 0},
        "SWR": {("a", "d", "e1"): 1, ("a", "d", "e2"): 1},
        er.RIPPLE_ONLY: {("a", "d", "e1"): 0, ("a", "d", "e2"): 1},
    }


def test_an_example_holds_each_kinds_raster_rates_and_kernel_of_its_fit():
    """A unit silent in e2: its fit, so its rasters, hold e1's rows only."""
    day = _day()
    points = [-0.01, 0.0, 0.01]
    curves = pd.DataFrame(
        [
            {"animal": "a", "session_date": "d", "cell_id": 1, "term": term,
             "lag_s": lag, "estimate": 0.0, "low": -0.1, "high": 0.1}
            for term in er.KERNELS.values()
            for lag in points
        ]
    )  # fmt: skip
    residuals = pd.DataFrame(
        [
            {"cell_id": 1, "axis": f"lag_{s}", "state": "all", "cell": str(k),
             "lo": p - 0.005, "hi": p + 0.005, "point": p, "rows": 5,
             "seconds": 1.0, "observed": 2.0, "expected": 3.0}
            for s in er.EVENT_SETS.values()
            for k, p in enumerate(points)
        ]
    )  # fmt: skip
    cells = pd.DataFrame(
        [
            {"animal": "a", "session_date": "d", "cell_id": 1, "n_spikes": 20,
             "silent_epochs": json.dumps({"a/d/e2": 0})}
        ]
    )  # fmt: skip
    row = pd.Series({"animal": "a", "session_date": "d", "cell_id": 1, "pattern": "p"})
    example = er.make_example(
        day, row, {"cells": cells, "kernel_curves": curves}, residuals
    )
    assert (example.cell_id, example.pattern, example.n_spikes) == (1, "p", 20)
    assert list(example.rasters) == list(er.EVENT_SETS)
    # e2's SWR event reaches no row of the unit's fit
    assert example.rasters["SWR"].events["event_id"].tolist() == [3]
    assert example.rasters["No SWR"].events["event_id"].tolist() == [1, 2]
    # the observed rate in bins of HISTOGRAM_CELLS lag cells: 4 spikes over 2 s
    observed = example.observed["SWR"]
    assert observed["n_cells"].tolist() == [er.HISTOGRAM_CELLS, 1]
    assert observed["observed_hz"].tolist() == pytest.approx([2.0, 2.0])
    # a flat kernel: the model's rate is the expected spikes over the seconds
    assert example.rates["SWR"]["fitted_hz"].tolist() == pytest.approx([3.0] * 3)
    assert example.curves["SWR"]["term"].unique().tolist() == [er.KERNELS["SWR"]]
