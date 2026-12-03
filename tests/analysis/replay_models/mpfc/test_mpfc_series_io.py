"""The mPFC series' stored fits and the cells a run fits."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from continuum_swr_replay.analysis.replay_models.mpfc import mpfc_rows as mr
from continuum_swr_replay.analysis.replay_models.mpfc import mpfc_series as ms
from continuum_swr_replay.analysis.replay_models.mpfc import mpfc_series_io as mio

from . import mpfc_days


def _day(log_rates):
    day = mpfc_days.day_rows(0, n_visits=8, n_cells=len(log_rates))
    return mpfc_days.with_counts(
        day, lambda b: np.log(log_rates[b]), len(log_rates), seed=1
    )


def test_the_rate_of_a_cell_is_its_spikes_per_second_of_rows():
    day = _day([0.01, 0.02])
    seconds = (day.rows["bin_end_s"] - day.rows["bin_start_s"]).sum()
    np.testing.assert_allclose(mio.cell_rates_hz(day), day.counts.sum(axis=0) / seconds)


def test_one_cell_is_chosen_from_each_run_of_the_cells_ordered_by_rate():
    rates = [0.04, 0.001, 0.02, 0.002, 0.03, 0.003]
    day = _day(rates)
    choice = mio.choose_cells(day, 3, seed=7)
    order = np.argsort(mio.cell_rates_hz(day), kind="stable")
    runs = [set(order[i : i + 2].tolist()) for i in (0, 2, 4)]
    assert [len(run & set(choice.cell_ids.tolist())) for run in runs] == [1, 1, 1]
    again = mio.choose_cells(day, 3, seed=7)
    np.testing.assert_array_equal(again.cell_ids, choice.cell_ids)
    assert choice.record["seed"] == 7 and choice.record["n_per_day"] == 3
    every = mio.choose_cells(day, 10, seed=7)
    assert every.cell_ids.tolist() == list(range(6))
    with pytest.raises(ValueError, match="at least 1"):
        mio.choose_cells(day, 0, seed=7)


def test_a_subset_keeps_its_cells_counts_and_every_row():
    day = _day([0.01, 0.02, 0.03])
    sub = mio.subset_cells(day, [2, 0])
    assert sub.cells[mr.CELL].tolist() == [0, 2]
    np.testing.assert_array_equal(sub.counts, day.counts[:, [0, 2]])
    assert sub.rows is day.rows
    with pytest.raises(ValueError, match="cells not of"):
        mio.given_cells(day, [5])


def test_a_stored_fit_reads_back_without_its_design_matrix(tmp_path):
    day = _day([0.02, 0.03])
    fit = ms.fit_day("B1", ms.prepare_day(day))
    path = tmp_path / "fit.pkl"
    records = mio.save_day_fit(fit, path)
    back = mio.load_day_fit(path)
    assert back.design.X.shape == (0, fit.design.n_shared)
    np.testing.assert_array_equal(back.covariance, fit.covariance)
    assert len(records.read_text().splitlines()) == 2
    curves = ms.clock_curves(back, seed=0)
    np.testing.assert_allclose(
        curves["estimate"], ms.clock_curves(fit, seed=0)["estimate"]
    )
    # a fit whose model's terms are not the table's now is refused
    with open(path, "rb") as handle:
        header = pickle.load(handle)
        body = handle.read()
    header["model_terms"] = ["session"]
    path.write_bytes(pickle.dumps(header) + body)
    with pytest.raises(ValueError, match="differ from the table now"):
        mio.load_day_fit(path)
    (tmp_path / "other.pkl").write_bytes(pickle.dumps({"format": "x"}))
    with pytest.raises(ValueError, match="not a stored day fit"):
        mio.load_day_fit(tmp_path / "other.pkl")


def test_a_stored_fit_holds_each_cells_penalties_and_an_old_one_is_refused(tmp_path):
    day = _day([0.02, 0.03, 0.04])
    fit = ms.fit_day("B1", ms.prepare_day(day))
    path = tmp_path / "fit.pkl"
    mio.save_day_fit(fit, path)
    back = mio.load_day_fit(path)
    np.testing.assert_array_equal(back.rho, fit.rho)
    assert back.rho.shape == (3, len(fit.design.blocks))
    assert back.search.choice == ms.PER_CELL
    penalties = mio.penalty_table(back)
    assert len(penalties) == 3 * len(fit.design.blocks)
    for (cell, block), row in penalties.set_index([mr.CELL, "block"]).iterrows():
        b = fit.cell_ids.tolist().index(cell)
        j = fit.design.block_names.index(block)
        assert row["log_penalty"] == fit.rho[b, j]
    cells = mio.cell_table(back)
    assert set(cells["search_choice"]) == {ms.PER_CELL}
    assert cells["search_converged"].all()
    # a fit stored in another format (the earlier one-vector form) is refused
    with open(path, "rb") as handle:
        header = pickle.load(handle)
        body = handle.read()
    header["format"] = "mpfc_day_fit_1"
    path.write_bytes(pickle.dumps(header) + body)
    with pytest.raises(
        ValueError, match=f"not a stored day fit of format {mio.FIT_FORMAT}"
    ):
        mio.load_day_fit(path)
