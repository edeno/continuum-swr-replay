"""The mPFC series' stored fits and the cells a run fits."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models import series_form as sf
from continuum_swr_replay.analysis.replay_models.mpfc import (
    comparison as mc,
)
from continuum_swr_replay.analysis.replay_models.mpfc import design as mpfc_design
from continuum_swr_replay.analysis.replay_models.mpfc import fit as mpfc_fit
from continuum_swr_replay.analysis.replay_models.mpfc import io as mio
from continuum_swr_replay.analysis.replay_models.mpfc import models as mpfc_models
from continuum_swr_replay.analysis.replay_models.mpfc import readings as mpfc_readings
from continuum_swr_replay.analysis.replay_models.mpfc import rows as mr
from continuum_swr_replay.analysis.replay_models.mpfc.validation import (
    synthetic_days as mpfc_days,
)
from tests.support import _mpfc_stored_runs as stored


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


def test_a_stored_fit_reads_back_with_its_design_built_again(tmp_path):
    day = _day([0.02, 0.03])
    prepared = mpfc_design.prepare_day(day)
    fit = mpfc_fit.fit_day("B1", prepared)
    path = mio.save_day_fit(fit, tmp_path / "a__d__B1.fit.json", prepared)
    back = mio.load_day_fit(path, prepared)
    np.testing.assert_array_equal(back.design.X, fit.design.X)
    np.testing.assert_array_equal(back.covariance, fit.covariance)
    assert len(back.records()) == 2
    curves = mpfc_readings.clock_curves(back, seed=0)
    np.testing.assert_allclose(
        curves["estimate"], mpfc_readings.clock_curves(fit, seed=0)["estimate"]
    )
    # a fit whose model's terms are not the table's now is refused
    header = json.loads(path.read_text())
    header["model"]["terms"] = ["session"]
    path.write_text(json.dumps(header))
    with pytest.raises(ValueError, match="differ from the table now"):
        mio.load_day_fit(path, prepared)
    (tmp_path / "other.fit.json").write_text(json.dumps({"format": "x"}))
    with pytest.raises(ValueError, match="not a stored mPFC day fit"):
        mio.load_day_fit(tmp_path / "other.fit.json", prepared)


def test_a_stored_fit_holds_each_cells_penalties_and_an_old_one_is_refused(tmp_path):
    day = _day([0.02, 0.03, 0.04])
    prepared = mpfc_design.prepare_day(day)
    fit = mpfc_fit.fit_day("B1", prepared)
    path = mio.save_day_fit(fit, tmp_path / "a__d__B1.fit.json", prepared)
    back = mio.load_day_fit(path, prepared)
    np.testing.assert_array_equal(back.rho, fit.rho)
    assert back.rho.shape == (3, len(fit.design.blocks))
    assert back.search.choice == mpfc_fit.PER_CELL
    penalties = mio.penalty_table(back)
    assert len(penalties) == 3 * len(fit.design.blocks)
    for (cell, block), row in penalties.set_index([mr.CELL, "block"]).iterrows():
        b = fit.cell_ids.tolist().index(cell)
        j = fit.design.block_names.index(block)
        assert row["log_penalty"] == fit.rho[b, j]
    cells = mio.cell_table(back)
    assert set(cells["search_choice"]) == {mpfc_fit.PER_CELL}
    assert cells["search_converged"].all()
    # a fit stored in another format (the earlier pickled form) is refused
    header = json.loads(path.read_text())
    path.write_text(json.dumps({**header, "format": "mpfc_day_fit_4"}))
    with pytest.raises(
        ValueError, match=f"not a stored mPFC day fit of format {mio.FIT_FORMAT}"
    ):
        mio.load_day_fit(path, prepared)


def test_a_partly_kept_term_reads_the_same_in_the_design_records_and_scores():
    """The assessment review's F6: ``terms_left_out`` was keyed by design names
    in the records and the design table (``at_well_5``) and by term keys in
    the held-out scores (``well``), and a term with one well left out read
    ``in_design: True`` in the design table but left out in the comparison.
    One vocabulary now, the term keys ``series_form.term_left_out`` looks up,
    with one rule: a term with a piece left out (one well's column) is left
    out as a term, the fit has only a part of it; its pieces are listed by
    design name beside it."""
    day = mpfc_days.day_rows(3, n_visits=20, visit_s=1.0, events_per_visit=2)
    rows = day.rows.copy()
    # well 5 keeps one visit (visit 5 of the first epoch): too few for support
    lone = (rows["epoch"] == mpfc_days.EPOCHS[0]) & (rows[sf.UNIT] == 5)
    rows.loc[(rows[sf.WELL] == 5) & ~lone, sf.WELL] = 4
    day = mpfc_days.with_counts(
        dataclasses.replace(day, rows=rows),
        lambda b: np.full(1, np.log(20.0 * mpfc_days.STEP)),
        3,
        seed=3,
    )
    model = mpfc_models.MpfcModel(
        "wells", "question", "x", (mpfc_models.SESSION_KEY, mpfc_models.WELL_KEY), None
    )
    fit = mpfc_fit.fit_day(model, mpfc_design.prepare_day(day))
    reason = f"{mpfc_models.WELL_COLUMNS[5]}: support"
    assert fit.design.left_out == {mpfc_models.WELL_COLUMNS[5]: "support"}
    assert fit.design.terms_left_out == {mpfc_models.WELL_KEY: reason}
    design = mio.design_table(fit).set_index("term")
    assert json.loads(design.loc[mpfc_models.WELL_KEY, "terms_left_out"]) == {
        mpfc_models.WELL_KEY: reason
    }
    assert design.loc[mpfc_models.WELL_KEY, "left_out"] == reason
    assert design.loc[mpfc_models.WELL_KEY, "n_columns"] == 5
    assert design.loc[mpfc_models.SESSION_KEY, "left_out"] == ""
    assert json.loads(design.loc[mpfc_models.WELL_KEY, "pieces_left_out"]) == {
        mpfc_models.WELL_COLUMNS[5]: "support"
    }
    record = fit.records()[0]
    assert record.model_settings["terms_left_out"] == {mpfc_models.WELL_KEY: reason}
    assert sf.term_left_out(record, mpfc_models.WELL_KEY, "well") == sf.no_value(
        sf.TERM_LEFT_OUT, f"{mpfc_models.WELL_KEY}: {reason}"
    )
    scores = mc.heldout_scores(day, [model])
    # the same key in every fold (the first piece left out names the reason:
    # in fold 3 well 2 too has too few training visits)
    left = scores["terms_left_out"].map(json.loads)
    assert all(set(t) == {mpfc_models.WELL_KEY} for t in left)
    assert (
        left[scores["fold"] == 0]
        .map(lambda t: t == {mpfc_models.WELL_KEY: reason})
        .all()
    )


def _heldout_tables():
    """A held-out summary of one comparison on the full base and on B0."""
    summary = pd.DataFrame(
        {
            "model": ["Q-kinds", "Q-kinds on B0"],
            "against": ["Q-event", "Q-event on B0"],
            "base": [mio.HELDOUT_BASE, "B0"],
            "value": "gain_per_spike",
            "estimate": [0.002, 9.0],
        }
    )
    animals = pd.DataFrame(
        {
            "model": ["Q-kinds", "Q-kinds", "Q-kinds on B0"],
            "against": ["Q-event", "Q-event", "Q-event on B0"],
            "base": [mio.HELDOUT_BASE, mio.HELDOUT_BASE, "B0"],
            "animal": ["a1", "a2", "a1"],
            "value": "gain_per_spike",
            "gain_per_spike": [0.001, 0.003, 9.0],
        }
    )
    return {"gain_summary": summary, "animal_gains": animals}


def test_a_heldout_comparison_is_its_row_and_animals_on_the_full_base():
    row, gains = mio.heldout_comparison(_heldout_tables(), "Q-kinds", "Q-event")
    assert len(row) == 1 and row["estimate"].iloc[0] == 0.002
    assert gains.to_dict() == {"a1": 0.001, "a2": 0.003}


def test_a_heldout_region_is_the_region_s_columns_under_the_whole_gain_s_names():
    tables = _heldout_tables()
    region = "_event_window"
    stem = f"gain_per_spike{region}"
    for suffix, values in (
        ("_estimate", [0.02, 8.0]),
        ("_low", [0.01, 7.0]),
        ("_high", [0.04, 9.0]),
        ("_n_animals_positive", [2, 1]),
        ("_n_units", [2, 1]),
    ):
        tables["gain_summary"][f"{stem}{suffix}"] = values
    tables["gain_summary"]["n_folds"] = 5
    tables["animal_gains"][stem] = [0.01, 0.03, 8.0]
    row, gains = mio.heldout_region(tables, "Q-kinds", "Q-event", region)
    assert row["estimate"] == 0.02 and row["low"] == 0.01 and row["high"] == 0.04
    assert row["n_animals_positive"] == 2 and row["n_animals"] == 2
    # the settings of the comparison's row are kept
    assert row["n_folds"] == 5
    assert gains.to_dict() == {"a1": 0.01, "a2": 0.03}


def test_a_heldout_comparison_not_once_or_not_per_spike_is_refused():
    tables = _heldout_tables()
    with pytest.raises(ValueError, match="0 held-out summary rows"):
        mio.heldout_comparison(tables, "Q-kinds", "B6")
    tables["gain_summary"]["value"] = "gain_nats"
    with pytest.raises(ValueError, match="not the gain per held-out spike"):
        mio.heldout_comparison(tables, "Q-kinds", "Q-event")


def test_a_heldout_summary_is_read_and_one_without_animals_refused(tmp_path):
    folder = tmp_path / "summary"
    folder.mkdir()
    for name, table in _heldout_tables().items():
        table.to_parquet(folder / f"{name}.parquet")
    tables = mio.heldout_summary(tmp_path)
    assert list(tables) == list(mio.HELDOUT_TABLES)
    (folder / "animal_gains.parquet").unlink()
    with pytest.raises(ValueError, match="no animal_gains"):
        mio.heldout_summary(tmp_path)


def test_a_comparison_the_stage_did_not_make_is_made_from_its_stored_scores(
    tmp_path,
):
    """Q-place-content against Q-place (``COMPARISONS_FROM_SCORES``): an
    animal's gain per held-out spike is the summed difference of the two
    models' stored held-out log likelihoods over its held-out spikes, the
    summary is the animals' mean with the stored summary's settings, and
    both tables carry the full base and the scores' completeness."""
    steps = {"a1": 0.5, "a2": -0.25}
    _, stage = stored.write_runs(
        tmp_path, scores=stored.place_scores(steps, stored.WHOLE)
    )
    tables = mio.heldout_summary_from_scores(stage, mc.COMPARISONS_FROM_SCORES)
    assert list(tables) == list(mio.HELDOUT_TABLES)
    for table in tables.values():
        assert (table["base"] == mio.HELDOUT_BASE).all()
        assert table[list(stored.WHOLE)].drop_duplicates().to_dict("records") == [
            stored.WHOLE
        ]
    row, gains = mio.heldout_comparison(tables, "Q-place-content", "Q-place")
    expected = stored.place_gains(steps)
    assert gains.to_dict() == pytest.approx(expected)
    assert expected["a1"] > 0 > expected["a2"]
    row = row.iloc[0]
    assert row["estimate"] == pytest.approx(np.mean(list(expected.values())))
    assert row["n_animals_positive"] == 1 and row["n_animals"] == 2
    assert (row["n_draws"], row["seed"]) == (2000, 0)
    # all of the gain is on the event window's rows
    inside, inside_gains = mio.heldout_region(
        tables, "Q-place-content", "Q-place", "_event_window"
    )
    assert inside_gains.to_dict() == pytest.approx(
        stored.place_gains(steps, "_event_window")
    )
    assert inside["n_animals"] == 2
    _, outside_gains = mio.heldout_region(
        tables, "Q-place-content", "Q-place", "_outside_event_window"
    )
    assert outside_gains.to_dict() == pytest.approx({"a1": 0.0, "a2": 0.0})


def test_scores_without_one_completeness_or_a_scored_model_are_refused(tmp_path):
    steps = {"a1": 0.5, "a2": -0.25}
    scores = stored.place_scores(steps, stored.WHOLE)
    mixed = scores.assign(
        animals_read=np.where(scores["animal"] == "a1", "a1", "a1,a2")
    )
    _, stage = stored.write_runs(tmp_path / "a", scores=mixed)
    with pytest.raises(ValueError, match="2 values of 'animals_read'"):
        mio.heldout_summary_from_scores(stage, mc.COMPARISONS_FROM_SCORES)
    only = scores[scores["model"] == "Q-place"]
    _, stage = stored.write_runs(tmp_path / "b", scores=only)
    with pytest.raises(ValueError, match="no scores of the model 'Q-place-content'"):
        mio.heldout_summary_from_scores(stage, mc.COMPARISONS_FROM_SCORES)


# --- A firing-rate setting of the summaries ------------------------------------------


@pytest.fixture(scope="module")
def three_rates():
    """A day of cells at about 1, 5 and 15 Hz, Q-event on B0's readings."""
    day = _day([0.002, 0.01, 0.03])
    fit = mpfc_fit.fit_day("Q-event on B0", mpfc_design.prepare_day(day))
    return day, mio.reading_tables(fit, seed=0, peak_draws=20)


def test_a_days_cell_rates_are_its_cells_spikes_per_second_of_rows():
    day = _day([0.002, 0.01])
    rates = mio.day_cell_rates(day)
    assert rates.columns.tolist() == ["animal", "session_date", mr.CELL, "rate_hz"]
    assert rates[mr.CELL].tolist() == [0, 1]
    np.testing.assert_array_equal(rates["rate_hz"], mio.cell_rates_hz(day))


def test_without_a_rate_setting_the_summaries_are_as_before(three_rates):
    day, tables = three_rates
    plain, _ = mio.summary_tables(tables, n_draws=20, seed=0)
    given, _ = mio.summary_tables(
        tables,
        n_draws=20,
        seed=0,
        min_rate_hz=None,
        cell_rates=mio.day_cell_rates(day),
    )
    assert list(given) == list(plain)
    for name in plain:
        pd.testing.assert_frame_equal(given[name], plain[name])


def test_a_rate_setting_leaves_out_the_units_below_it_and_counts_them(three_rates):
    day, tables = three_rates
    rates = mio.day_cell_rates(day)
    threshold = float(rates["rate_hz"].iloc[1]) - 1e-9  # keeps cells 1 and 2
    made, errors = mio.summary_tables(
        tables, n_draws=20, seed=0, min_rate_hz=threshold, cell_rates=rates
    )
    assert not errors
    kept = {
        name: table[table[mr.CELL].isin([1, 2])].reset_index(drop=True)
        if mr.CELL in table
        else table
        for name, table in tables.items()
    }
    want, _ = mio.summary_tables(kept, n_draws=20, seed=0)
    assert set(made) == {*want, mio.UNITS_BELOW_RATE}
    for name in want:
        pd.testing.assert_frame_equal(made[name], want[name])
    assert set(made["kernel_curves__by_day"]["n_cells"]) == {2}
    below = made[mio.UNITS_BELOW_RATE]
    assert len(below) == 1
    row = below.iloc[0]
    assert (row["animal"], row["session_date"]) == mr.day_of(day.rows)
    assert row["min_rate_hz"] == threshold
    assert (row["n_units"], row["n_units_kept"], row["n_units_left_out"]) == (3, 2, 1)
    assert json.loads(row["left_out_cell_ids"]) == [0]
    # a rate setting needs the cells' rates, and a rate for every cell read
    with pytest.raises(ValueError, match="cell_rates"):
        mio.summary_tables(tables, n_draws=20, seed=0, min_rate_hz=1.0)
    with pytest.raises(ValueError, match="no rate"):
        mio.summary_tables(
            tables, n_draws=20, seed=0, min_rate_hz=1.0, cell_rates=rates.iloc[:2]
        )


# --- The observed responses over units, days and animals -------------------------------


def test_the_plain_summary_is_the_statistics_of_the_plain_curves():
    from continuum_swr_replay.analysis.replay_models.mpfc import plain_responses as pr
    from continuum_swr_replay.analysis.replay_models.mpfc import (
        summaries as mss,
    )

    day = mpfc_days.with_counts(
        mpfc_days.day_rows(0, n_visits=10, visit_s=3.0, events_per_visit=1),
        lambda b: np.log(0.02),
        3,
        seed=2,
    )
    windows = pr.matched_windows(day, seed=4)
    differences = pr.plain_differences(pr.peri_event_rates(day, windows))
    made = mio.plain_summary_tables(
        differences, windows.counts.assign(animal="a1"), n_draws=20, seed=0
    )
    curves = pd.concat(
        [pr.plain_curves(differences, v) for v in ("difference_hz", "log_ratio")],
        ignore_index=True,
    )
    by_day = pd.concat(
        [mss.cell_curves_by_day(curves), mss.cell_sd_by_day(curves)],
        ignore_index=True,
    )
    pd.testing.assert_frame_equal(made["plain_curves__by_day"], by_day)
    pd.testing.assert_frame_equal(
        made["plain_curves__over_animals"],
        mss.curves_over_animals(by_day, n_draws=20, seed=0),
    )
    pd.testing.assert_frame_equal(
        made["plain_curves__spread_over_days"], mss.spread_of_days(by_day)
    )
    assert len(made["plain_window_counts"]) == len(windows.counts)


def test_the_response_calls_of_the_kernel_tables_are_one_table_in_their_order():
    """``responding_cells_of``: the summary's ``responding_cells`` and Figure
    7's response calls, each kernel table's calls in the order named."""
    from continuum_swr_replay.analysis.replay_models.mpfc import summaries as mss
    from tests.support._mpfc_summary_rows import cell_row as _cell
    from tests.support._mpfc_summary_rows import curve_rows as _curves

    cells = [_cell("a", "d1", 0, 1.0), _cell("a", "d1", 1, 0.0)]
    tables = {
        "kernel_curves": _curves(cells),
        "kernel_difference_curves": _curves(cells, term="k(E_swr) - k(E_noswr)"),
    }
    calls = mio.responding_cells_of(tables)
    pd.testing.assert_frame_equal(
        calls,
        pd.concat(
            [mss.responding_cells(tables[n]) for n in mio.KERNEL_TABLES],
            ignore_index=True,
        ),
    )
    assert calls["term"].tolist() == ["k(E_swr)"] * 2 + ["k(E_swr) - k(E_noswr)"] * 2
    only = mio.responding_cells_of(tables, ["kernel_difference_curves"])
    assert only["term"].unique().tolist() == ["k(E_swr) - k(E_noswr)"]
