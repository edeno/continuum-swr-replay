"""The mPFC series runner: the shared runner's plan, pieces and run folder
serving the mPFC family, on synthetic recording days with simulated spikes."""

from __future__ import annotations

import csv
import dataclasses
import json
import os
import re

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_definition.analysis_rules import (
    analysis_rules,
)
from continuum_swr_replay.analysis.replay_models import series_runner as rs
from continuum_swr_replay.analysis.replay_models.mpfc import (
    checks as chk,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (
    comparison as cmp,
)
from continuum_swr_replay.analysis.replay_models.mpfc import design as mpfc_design
from continuum_swr_replay.analysis.replay_models.mpfc import (
    family as msf,
)
from continuum_swr_replay.analysis.replay_models.mpfc import fit as mpfc_fit
from continuum_swr_replay.analysis.replay_models.mpfc import io as mio
from continuum_swr_replay.analysis.replay_models.mpfc import models as mpfc_models
from continuum_swr_replay.analysis.replay_models.mpfc import plain_responses as pr
from continuum_swr_replay.analysis.replay_models.mpfc import readings as mpfc_readings
from continuum_swr_replay.analysis.replay_models.mpfc import rows as mr
from continuum_swr_replay.analysis.replay_models.mpfc import (
    simulation as sim,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (
    stages as stages,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (
    summaries as mss,
)
from continuum_swr_replay.analysis.replay_models.mpfc.validation import (
    synthetic_days as mpfc_days,
)
from continuum_swr_replay.data_loaders import epoch_register
from continuum_swr_replay.runs import series_pieces as sp
from continuum_swr_replay.runs.fit_provenance import fit_provenance_path
from scripts.replay_models.mpfc import assess_mpfc_series as assess_script
from scripts.replay_models.mpfc import fit_mpfc_series as fit_script
from scripts.replay_models.mpfc import read_mpfc_series as read_script

COMMIT = "c0ffee" + "0" * 34
#: Two recording days of two analyzed epochs; the first day has a third
#: epoch the register leaves out, and a third day has no cortical sorting.
DAYS = {("a1", "20200101"): 0, ("a2", "20200102"): 1}
EPOCHS = ("02_r1", "04_r2")
SORTED = ["a120200101_.nwb", "a220200102_.nwb"]
N_CELLS = 4
#: One question model on the full base (with the own history), a variant,
#: and the variant's child (its search starts from the variant's fit).
MODELS = ("Q-kinds", "Q-kinds on B0", "Q-lfp-only on B0")
#: The held-out models: two the plan fits and one it does not (fitted by the
#: held-out piece itself).
HELDOUT_MODELS = ("Q-event on B0", "Q-kinds on B0", "Q-lfp-only on B0")
HELDOUT = ("--models", *HELDOUT_MODELS)
#: The held-out stage with the folds' penalties held at the full-day fits'.
HELD = (*HELDOUT, "--penalties", "held")


def write_register(path):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(epoch_register.COLUMNS)
        for animal, date in DAYS:
            for epoch in EPOCHS:
                writer.writerow(
                    [f"{animal}{date}_.nwb", epoch, "analyzed", "", "", "False"]
                )
        writer.writerow(
            [
                "a120200101_.nwb",
                "06_r3",
                "excluded",
                "FIRST_EXPOSURE",
                "p(R) 1 then 0.5",
                "True",
            ]
        )
        writer.writerow(["a320200103_.nwb", "02_r1", "analyzed", "", "", "False"])
    return path


def synthetic_day(keys, settings) -> tuple[mr.DayRows, dict]:
    """A day of ``validation.synthetic_days`` under the keys' animal and date, with real
    counts of four cells at different rates. Its visits (1.2 s) end before
    any cap of the run's ``settings``, which it does not read."""
    animal, date = keys[0][0], keys[0][1]
    seed = DAYS[(animal, date)]
    day = mpfc_days.day_rows(
        seed, n_visits=16, epochs=[k[2] for k in keys], n_cells=N_CELLS
    )
    rows = day.rows.assign(animal=animal, session_date=date)
    events = {
        name: frame.assign(animal=animal, session_date=date)
        for name, frame in day.events.items()
    }
    day = mr.DayRows(
        cells=day.cells,
        rows=rows,
        counts=day.counts,
        events=events,
        **mpfc_days.spikeless_lead_in(rows, N_CELLS),
        recency_centers={"far_well": 2.7, "current": 1.1},
    )
    log_rates = np.log([0.002, 0.01, 0.03, 0.06])
    day = mpfc_days.with_counts(day, lambda b: log_rates[b], N_CELLS, seed + 10)
    # the real spikes on the lead-in bins, at the cells' rates
    lead = np.random.default_rng(seed + 20).poisson(
        np.exp(log_rates), (len(day.lead_in), N_CELLS)
    )
    day = dataclasses.replace(day, lead_in_counts=lead.astype(np.uint16))
    if animal == "a1":
        # the first day's dropped windows: one next to the first visit's rows
        # of its first epoch (1.0 to 2.2 s), one far from any row
        day = dataclasses.replace(
            day,
            dropped_windows=pd.DataFrame(
                {
                    "animal": animal,
                    "session_date": date,
                    "epoch": keys[0][2],
                    "start_time": [2.3005, 3.5],
                    "end_time": [2.35, 3.6],
                    "reason": "artifact",
                }
            ),
        )
    return day, {"synthetic": True}


def fake_inputs() -> msf.Inputs:
    return msf.Inputs(
        inputs={},
        source_of=lambda keys: {},
        sorted_nwb_file_names=lambda: SORTED,
        day_rows=synthetic_day,
    )


def _setup(monkeypatch, register_path):
    monkeypatch.setattr(epoch_register, "REGISTER_PATH", write_register(register_path))
    monkeypatch.setattr(rs, "code_state", lambda: {"commit": COMMIT, "dirty": False})
    inputs = fake_inputs()
    monkeypatch.setattr(msf, "inputs", lambda: inputs)
    msf._PREPARED.clear()


@pytest.fixture
def setup(monkeypatch, tmp_path, processed_data_root):
    _setup(monkeypatch, tmp_path / "epoch_register.csv")


def _plan(*extra, response="simulated:nothing:1", models=("B0", "B1"), root=None):
    argv = ["plan", "--run-id", "t", "--response", response, "--models", *models]
    argv += ["--n-draws", "50", *extra]
    if root is not None:
        argv += ["--output-root", str(root)]
    return msf.make_plan(argv)


def _run(run_dir, script, *stages, extra=()):
    for stage in stages:
        script.main([stage, "--run-dir", str(run_dir), *extra])


def _status(run_dir, stage, name):
    return json.loads((run_dir / "pieces" / stage / f"{name}.json").read_text())


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """A whole run, plan to summaries, of the three models on both days with
    every effect planted."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        root = tmp_path_factory.mktemp("Processed-Data")
        monkeypatch.setenv("CSR_PROCESSED_DATA_DIR", str(root))
        _setup(monkeypatch, tmp_path_factory.mktemp("register") / "register.csv")
        run_dir = _plan(response="simulated:every_effect:3", models=MODELS)
        _run(run_dir, fit_script, "cohort")
        _run(run_dir, read_script, "plain")
        _run(run_dir, fit_script, "fit")
        _run(run_dir, read_script, "read", "summarize")
        _run(run_dir, assess_script, "heldout", "heldout_summary", extra=HELDOUT)
        _run(run_dir, assess_script, "heldout", "heldout_summary", extra=HELD)
        _run(run_dir, assess_script, "checks", "checks_summary")
        yield run_dir


def _summary(run_dir, name):
    return sp.without_labels(pd.read_parquet(run_dir / "summaries" / f"{name}.parquet"))


def _direct_fits():
    """The three models fitted by the series' functions directly, per day."""
    out = {}
    for (animal, date), _ in DAYS.items():
        day, _ = synthetic_day([(animal, date, e) for e in EPOCHS], None)
        drawn = sim.draw_response(day, "every_effect", seed=3)
        prepared = mpfc_design.prepare_day(drawn.day)
        variant = mpfc_fit.fit_day("Q-kinds on B0", prepared)
        out[(animal, date)] = {
            "day": drawn,
            "Q-kinds": mpfc_fit.fit_day("Q-kinds", prepared),
            "Q-kinds on B0": variant,
            "Q-lfp-only on B0": mpfc_fit.fit_day(
                "Q-lfp-only on B0", prepared, parent=variant
            ),
        }
    return out


@pytest.fixture(scope="module")
def direct():
    return _direct_fits()


def test_the_plan_holds_the_sorted_days_analyzed_epochs(run):
    plan = rs.read_plan(run)
    assert plan.rules == analysis_rules(msf.visit_settings(plan))
    assert plan.family == "mpfc"
    assert plan.sessions == {
        "a1": [["a1", "20200101", e] for e in EPOCHS],
        "a2": [["a2", "20200102", e] for e in EPOCHS],
    }
    assert plan.not_analyzed == {"FIRST_EXPOSURE": [["a1", "20200101", "06_r3"]]}
    assert plan.models == list(MODELS)
    assert plan.model_terms["Q-kinds"] == list(mpfc_models.MODELS["Q-kinds"].terms)
    assert [p.name for p in rs.pieces(plan, "cohort")] == [
        "a1__20200101",
        "a2__20200102",
    ]
    fits = [p.name for p in rs.pieces(plan, "fit")]
    # the variant's child after the variant, on every day
    assert fits.index("a2__Q-lfp-only_on_B0__20200102") > fits.index(
        "a1__Q-kinds_on_B0__20200101"
    )
    assert fits.index("a1__Q-lfp-only_on_B0__20200101") > fits.index(
        "a2__Q-kinds_on_B0__20200102"
    )


def test_every_piece_of_the_run_is_ok(run):
    plan = rs.read_plan(run)
    for stage in rs.FAMILIES["mpfc"].stages:
        tags = [_tag(run, *t) for t in (HELDOUT, HELD)] if "heldout" in stage else [""]
        for tag in tags:
            folder = f"{stage}__{tag}" if tag else stage
            for piece in rs.pieces(plan, stage, tag):
                assert _status(run, folder, piece.name)["status"] == "ok", piece.name


def _fit_of(run_dir, animal, date, model):
    """A stored fit, read with its day's stored cohort made ready."""
    return mio.load_day_fit(
        msf.fit_path(run_dir, animal, date, model),
        msf.prepared_day(msf.cohort_path(run_dir, animal, date)),
    )


def test_the_verify_step_fully_checks_every_stored_fit(run):
    """``verify_series_fits.py`` (``series_runner.verify_fits``) on the run:
    every fit of ``fits/`` and of the held stage's ``full_fits/`` read with
    its day's cohort and fully checked, the record in ``verified_fits.json``."""
    from scripts.replay_models import verify_series_fits

    assert verify_series_fits.main(["--run-dir", str(run)]) == 0
    record = json.loads((run / rs.VERIFIED_FITS).read_text())
    assert record["family"] == "mpfc" and record["all_passed"]
    held = [f for f in record["fits"] if "/full_fits/" in f]
    assert record["n_fits"] == len(DAYS) * len(MODELS) + len(held)
    assert len(held) == len(DAYS)


def test_the_stored_fit_is_the_fit_of_the_series_called_directly(run, direct):
    for (animal, date), fits in direct.items():
        stored = msf.cohort_file(msf.cohort_path(run, animal, date))
        np.testing.assert_array_equal(stored["day"].counts, fits["day"].day.counts)
        assert stored["counts"] == "drawn"
        for model in MODELS:
            fit = _fit_of(run, animal, date, model)
            want = fits[model]
            np.testing.assert_array_equal(fit.design.X, want.design.X)
            assert fit.status == want.status
            assert fit.search.start == want.search.start
            assert fit.search.choice == want.search.choice == mpfc_fit.PER_CELL
            assert fit.search.method == want.search.method == "interleaved"
            np.testing.assert_allclose(fit.beta, want.beta, rtol=1e-9, atol=1e-12)
            np.testing.assert_allclose(
                fit.covariance, want.covariance, rtol=1e-9, atol=1e-12
            )
            np.testing.assert_allclose(fit.rho, want.rho, rtol=1e-9)
            assert fit.rho.shape == (fit.cell_ids.size, len(fit.design.blocks))
            np.testing.assert_array_equal(fit.at_boundary, want.at_boundary)
            np.testing.assert_array_equal(fit.in_null_space, want.in_null_space)
            assert fit.design.coef_names == want.design.coef_names
            assert fit.silent_epochs == want.silent_epochs


def test_a_models_search_starts_from_its_parents_fit_of_the_day(run):
    plan = rs.read_plan(run)
    for animal, date in DAYS:
        child = _fit_of(run, animal, date, "Q-lfp-only on B0")
        assert child.search.start == "parent start"
        record = json.loads(
            fit_provenance_path(
                msf.fit_path(run, animal, date, "Q-lfp-only on B0")
            ).read_text()
        )
        assert record["parent"] == "Q-kinds on B0"
        assert record["parent_fit"] == str(
            msf.fit_path(run, animal, date, "Q-kinds on B0")
        )
        assert record["search"]["start"] == "parent start"
        assert record["search"]["choice"] == mpfc_fit.PER_CELL
        # a CPU reports no memory limit
        assert record["device_bytes_limit"] is None
        # B6, Q-kinds' parent, is not in the plan: no parent
        assert msf.planned_parent(plan, "Q-kinds") is None
        top = json.loads(
            fit_provenance_path(msf.fit_path(run, animal, date, "Q-kinds")).read_text()
        )
        assert top["parent"] is None
        assert top["search"]["start"] == "initial start"
    # the parts beside each fit's header, no pickle and no records file: the
    # records are the read fit's, one per cell
    path = msf.fit_path(run, "a1", "20200101", "Q-kinds")
    assert sorted(
        p.name for p in path.parent.glob("a1__20200101__Q-kinds.*")
    ) == sorted(
        [
            path.name,
            "a1__20200101__Q-kinds.fit.provenance.json",
            *(f"a1__20200101__Q-kinds.{part}" for part in mio.FIT_PARTS),
        ]
    )
    assert len(_fit_of(run, "a1", "20200101", "Q-kinds").records()) == N_CELLS


def test_the_readings_are_the_series_readings_of_the_stored_fit(run, direct):
    plan = rs.read_plan(run)
    folder = run / "readings" / "a1__Q-kinds__20200101"
    stored = sp.without_labels(pd.read_parquet(folder / "kernel_curves.parquet"))
    fit = _fit_of(run, "a1", "20200101", "Q-kinds")
    pd.testing.assert_frame_equal(
        stored, mpfc_readings.kernel_curves(fit, seed=plan.seed)
    )
    names = {p.stem for p in folder.glob("*.parquet")}
    assert names == {
        "cells",
        "penalties",
        "design",
        "kernel_curves",
        "kernel_difference_curves",
        "own_history_curves",
        "clock_curves",
        "simple_values",
        "peak_times",
    }
    variant = {
        p.stem
        for p in (run / "readings" / "a1__Q-kinds_on_B0__20200101").glob("*.parquet")
    }
    assert "own_history_curves" not in variant and "clock_curves" not in variant
    penalties = sp.without_labels(pd.read_parquet(folder / "penalties.parquet"))
    assert {"at_boundary", "in_null_space", "log_penalty"} <= set(penalties.columns)


def test_the_summaries_are_the_statistics_of_the_readings(run, direct):
    plan = rs.read_plan(run)
    fits = [_fit_of(run, a, d, m) for (a, d) in DAYS for m in MODELS]
    curves = pd.concat(
        [mpfc_readings.kernel_curves(f, seed=plan.seed) for f in fits],
        ignore_index=True,
    )
    by_day = pd.concat(
        [mss.cell_curves_by_day(curves), mss.cell_sd_by_day(curves)], ignore_index=True
    )
    stored = _summary(run, "kernel_curves__by_day")
    pd.testing.assert_frame_equal(
        stored.drop(
            columns=["partial", "animals_planned", "animals_read", "scenario", "seed"]
        ),
        by_day,
    )
    over = mss.curves_over_animals(by_day, n_draws=plan.n_draws, seed=plan.seed)
    pd.testing.assert_frame_equal(
        _summary(run, "kernel_curves__over_animals")[over.columns].reset_index(
            drop=True
        ),
        over,
    )
    responding = mss.responding_cells(curves)
    share = mss.responding_share_by_day(responding)
    stored_share = _summary(run, "responding_share__by_day")
    kernel_rows = stored_share[stored_share["term"].isin(set(share["term"]))]
    kernel_rows = kernel_rows[~kernel_rows["term"].str.contains(" - ")]
    pd.testing.assert_frame_equal(
        kernel_rows[share.columns].reset_index(drop=True), share
    )
    beside = mss.beside_variants(over, "Q-kinds")
    stored_beside = _summary(
        run, "beside_variants/kernel_curves__over_animals__Q-kinds"
    )
    pd.testing.assert_frame_equal(stored_beside[beside.columns], beside)
    counts = _summary(run, "cell_counts")
    assert counts["n_cells"].sum() == N_CELLS * len(DAYS) * len(MODELS)


def test_a_simulated_runs_outputs_carry_the_scenario_and_seed(run):
    for name in ("kernel_curves__by_day", "truth__cells"):
        table = pd.read_parquet(run / "summaries" / f"{name}.parquet")
        assert set(table["scenario"]) == {"every_effect"}
        assert set(table["seed"]) == {3}
        assert set(table["response"]) == {"simulated:every_effect:3"}
    record = json.loads(
        fit_provenance_path(msf.fit_path(run, "a1", "20200101", "Q-kinds")).read_text()
    )
    assert record["response_is_real"] is False
    assert record["simulated"]["scenario"] == "every_effect"
    assert record["simulated"]["seed"] == 3
    # the truth the piece's outputs are judged against: its day's three files
    assert record["simulated"]["truth"] == (
        "truth/a1__20200101.parquet, truth/a1__20200101.cells.parquet, "
        "truth/a1__20200101.population.parquet"
    )
    truth = pd.read_parquet(msf.truth_path(run, "a1", "20200101"))
    assert set(truth["scenario"]) == {"every_effect"} and set(truth["seed"]) == {3}


def test_every_reading_row_has_a_truth_or_a_reason(run):
    joined = _summary(run, "truth__cells")
    readings = sum(
        len(_summary(run, name))
        for name in mio.READING_OF
        if (run / "summaries" / f"{name}.parquet").exists()
    )
    assert len(joined) == readings
    has_truth = np.isfinite(joined["truth"].to_numpy(dtype=float))
    reason = joined["why_no_truth"].fillna("").astype(str) != ""
    assert (has_truth | reason).all()
    # the kernel of a planted response has a truth that is not zero in some cell
    kernel = joined[(joined["reading"] == "kernel") & (joined["model"] == "Q-kinds")]
    assert (kernel["truth"].abs() > 0).any()
    assert {"estimate", "low", "high", "truth"} <= set(joined.columns)
    population = _summary(run, "truth__population")
    assert set(population["statistic"]) == {"mean", "sd", "share_responding"}
    assert population["truth"].notna().any()
    responses = _summary(run, "truth__responses")
    assert len(responses) == len(_summary(run, "responding_cells"))
    # each cell's call survives the run's label column ``response``
    for name in ("truth__responses", "responding_cells"):
        table = pd.read_parquet(run / "summaries" / f"{name}.parquet")
        assert set(table["call"]) <= set(mss.RESPONSES) | {""}
        assert (table["call"] != "").any()
        assert set(table["response"]) == {"simulated:every_effect:3"}


def test_a_finished_piece_is_skipped(run):
    before = {
        p.name: _status(run, "fit", p.name)["finished"]
        for p in rs.pieces(rs.read_plan(run), "fit")
    }
    counts = rs.run_stage(run, "fit", lambda plan, piece: pytest.fail("ran again"))
    assert counts["skipped"] == len(before) and counts["ok"] == 0
    after = {name: _status(run, "fit", name)["finished"] for name in before}
    assert after == before


def _records(run_dir, animal, date, model):
    return [
        dataclasses.asdict(r) for r in _fit_of(run_dir, animal, date, model).records()
    ]


def test_the_fit_stage_records_the_days_collinearity_once_for_its_cells(run):
    for animal, date in DAYS:
        fit = _fit_of(run, animal, date, "Q-kinds")
        prepared = mpfc_design.prepare_day(
            msf.cohort_file(msf.cohort_path(run, animal, date))["day"]
        )
        want = mpfc_design.design_collinearity(
            mpfc_design.build_day_design("Q-kinds", prepared)
        )
        assert set(fit.collinearity["terms"]) == set(want["terms"])
        for key, entry in want["terms"].items():
            for measure, value in entry.items():
                np.testing.assert_allclose(
                    fit.collinearity["terms"][key][measure], value
                )
        records = _records(run, animal, date, "Q-kinds")
        assert all(r["collinearity"] == records[0]["collinearity"] for r in records)
        assert set(records[0]["collinearity"]) == set(want["terms"])
        provenance = json.loads(
            fit_provenance_path(msf.fit_path(run, animal, date, "Q-kinds")).read_text()
        )
        assert provenance["collinearity"] == "measure"
        assert provenance["collinearity_seconds"] >= 0


def test_a_fit_stage_run_with_collinearity_skip_leaves_the_records_empty(setup):
    run_dir = _plan(models=("Q-kinds on B0",))
    _run(run_dir, fit_script, "cohort")
    _run(run_dir, fit_script, "fit", extra=["--collinearity", "skip"])
    for animal, date in DAYS:
        fit = _fit_of(run_dir, animal, date, "Q-kinds on B0")
        assert fit.collinearity is None
        assert all(
            r["collinearity"] == {}
            for r in _records(run_dir, animal, date, "Q-kinds on B0")
        )
        provenance = json.loads(
            fit_provenance_path(
                msf.fit_path(run_dir, animal, date, "Q-kinds on B0")
            ).read_text()
        )
        assert provenance["collinearity"] == "skip"
        assert provenance["collinearity_seconds"] is None


def test_the_cohort_counts_the_dropped_events_that_reach_its_rows(setup):
    run_dir = _plan(models=("B0",))
    _run(run_dir, fit_script, "cohort")
    path = msf.cohort_path(run_dir, "a1", "20200101")
    reach = msf.dropped_reach_of(msf.cohort_file(path))
    assert reach == {
        "a1/20200101/02_r1": {
            "n_dropped": 2,
            "n_dropped_reaching_rows": 1,
            "n_rows_in_reach": 75,
            "seconds_in_reach": pytest.approx(0.15),
            "by_reason": {
                "artifact": {
                    "n_dropped": 2,
                    "n_dropped_reaching_rows": 1,
                    "n_rows_in_reach": 75,
                    "seconds_in_reach": pytest.approx(0.15),
                }
            },
        },
        "a1/20200101/04_r2": {
            "n_dropped": 0,
            "n_dropped_reaching_rows": 0,
            "n_rows_in_reach": 0,
            "seconds_in_reach": 0.0,
            "by_reason": {},
        },
    }
    record = json.loads(fit_provenance_path(path).read_text())
    assert record["dropped_events_reaching_rows"] == reach
    # the stored day keeps its dropped windows (the drawn response's too)
    assert len(msf.cohort_file(path)["day"].dropped_windows) == 2
    # a day without its dropped windows, and a file made before the count
    other = msf.cohort_path(run_dir, "a2", "20200102")
    assert msf.dropped_reach_of(msf.cohort_file(other)) == msf.NOT_RECORDED
    old = {k: v for k, v in msf.cohort_file(other).items() if k != "dropped_reach"}
    assert msf.dropped_reach_of(old) == msf.NOT_RECORDED


def test_the_plain_stage_stores_each_days_observed_responses(run):
    plan = rs.read_plan(run)
    for animal, date in DAYS:
        piece = sp.Piece("plain", animal, fit_by=date)
        assert _status(run, "plain", piece.name)["status"] == "ok"
        day = msf.cohort_file(msf.cohort_path(run, animal, date))["day"]
        folder = run / "plain" / piece.name
        stored = {
            p.stem: sp.without_labels(pd.read_parquet(p))
            for p in folder.glob("*.parquet")
        }
        assert set(stored) == set(stages.PLAIN_TABLES)
        # the functions called directly, with the run's seed
        windows = pr.matched_windows(day, seed=plan.seed)
        rates = pr.peri_event_rates(day, windows)
        pd.testing.assert_frame_equal(stored["windows"], windows.windows)
        pd.testing.assert_frame_equal(stored["rates"], rates)
        pd.testing.assert_frame_equal(
            stored["differences"], pr.plain_differences(rates)
        )
        counts = stored["window_counts"]
        assert set(counts["animal"]) == {animal}
        pd.testing.assert_frame_equal(
            counts.drop(columns=["animal", "session_date"]), windows.counts
        )
        assert set(stored["rates"]["side"]) == {"event", "control"}
        record = json.loads(
            fit_provenance_path(folder / "differences.parquet").read_text()
        )
        assert record["seed"] == plan.seed
        assert record["cohort"] == str(msf.cohort_path(run, animal, date))
        # the first day keeps its two dropped windows; no window lies on one
        if animal == "a1":
            assert record["n_dropped_windows"] == 2
            dropped = day.dropped_windows
            placed = windows.windows[windows.windows["why_no_window"] == ""]
            for w in placed.itertuples(index=False):
                same = dropped[dropped["epoch"] == w.epoch]
                assert not (
                    (same["start_time"] < w.window_end_s)
                    & (same["end_time"] > w.window_start_s)
                ).any()
        else:
            assert record["n_dropped_windows"] == msf.NOT_RECORDED
    # the summary reduces them unit -> day -> animal
    gathered = rs.gathered(run, rs.pieces(plan, "plain"))
    want = mio.plain_summary_tables(
        gathered["differences"],
        gathered["window_counts"],
        n_draws=plan.n_draws,
        seed=plan.seed,
    )
    for name, table in want.items():
        stored = _summary(run, name)
        pd.testing.assert_frame_equal(stored[table.columns], table)
    assert {"plain_curves__by_day", "plain_curves__over_animals"} <= set(want)
    # a finished piece is skipped
    counts = rs.run_stage(run, "plain", lambda plan, piece: pytest.fail("ran again"))
    assert counts["skipped"] == len(DAYS) and counts["ok"] == 0


def _summaries(folder):
    return {
        p.stem: sp.without_labels(pd.read_parquet(p)) for p in folder.glob("*.parquet")
    }


def test_a_summary_with_a_rate_setting_goes_to_its_own_folder(setup):
    run_dir = _plan(models=("Q-kinds on B0",))
    _run(run_dir, fit_script, "cohort", "fit")
    _run(run_dir, read_script, "read", "summarize")
    every = _summaries(run_dir / "summaries")
    default_status = _status(run_dir, "summarize", "all")
    rates = pd.concat(
        [
            mio.day_cell_rates(msf.cohort_file(msf.cohort_path(run_dir, a, d))["day"])
            for a, d in DAYS
        ],
        ignore_index=True,
    )
    threshold = float(rates["rate_hz"].median())
    read_script.main(
        ["--min-rate-hz", str(threshold), "summarize", "--run-dir", str(run_dir)]
    )
    tag = stages.rate_tag(threshold)
    assert stages.rate_of_tag(tag) == threshold
    folder = stages.summary_folder(run_dir, tag)
    assert folder == run_dir / f"summaries__{tag}" and folder.is_dir()
    below = sp.without_labels(
        pd.read_parquet(folder / f"{mio.UNITS_BELOW_RATE}.parquet")
    )
    for (a, d), _ in DAYS.items():
        mine = rates[(rates["animal"] == a) & (rates["session_date"] == d)]
        row = below[(below["animal"] == a) & (below["session_date"] == d)].iloc[0]
        left = mine.loc[mine["rate_hz"] < threshold, mr.CELL].tolist()
        assert json.loads(row["left_out_cell_ids"]) == left
        assert row["n_units"] == N_CELLS and row["n_units_left_out"] == len(left)
    assert below["n_units_left_out"].sum() > 0
    gathered = rs.gathered(
        run_dir, rs.completeness(run_dir, rs.read_plan(run_dir), ("read",), False)[0]
    )
    want, _ = mio.summary_tables(
        gathered,
        n_draws=50,
        seed=rs.read_plan(run_dir).seed,
        min_rate_hz=threshold,
        cell_rates=rates,
    )
    by_day = sp.without_labels(
        pd.read_parquet(folder / "kernel_curves__by_day.parquet")
    )
    pd.testing.assert_frame_equal(
        by_day[want["kernel_curves__by_day"].columns], want["kernel_curves__by_day"]
    )
    record = json.loads(
        fit_provenance_path(folder / "kernel_curves__by_day.parquet").read_text()
    )
    assert record["min_rate_hz"] == threshold
    assert sum(record["units_below_rate"].values()) == below["n_units_left_out"].sum()
    # its own piece status; the default summary's is untouched, and so are
    # its tables, without a table of units below a rate
    assert _status(run_dir, f"summarize__{tag}", "all")["status"] == "ok"
    assert _status(run_dir, "summarize", "all") == default_status
    assert not (run_dir / "summaries" / f"{mio.UNITS_BELOW_RATE}.parquet").exists()
    after = _summaries(run_dir / "summaries")
    assert set(after) == set(every)
    for name, table in every.items():
        pd.testing.assert_frame_equal(after[name], table)
    # a second run of the setting is a finished piece, skipped
    finished = _status(run_dir, f"summarize__{tag}", "all")["finished"]
    read_script.main(
        ["--min-rate-hz", str(threshold), "summarize", "--run-dir", str(run_dir)]
    )
    assert _status(run_dir, f"summarize__{tag}", "all")["finished"] == finished
    # only summarize takes the setting
    with pytest.raises(SystemExit, match="summarize"):
        read_script.main(["--min-rate-hz", "1", "read", "--run-dir", str(run_dir)])


def test_a_rate_tag_reads_back_to_its_value_and_is_a_safe_folder_name():
    for value in (0.5, 1.0, 1e-05, 2.25, 10.0, 0.1 + 0.2):
        tag = stages.rate_tag(value)
        assert stages.rate_of_tag(tag) == value
        assert re.fullmatch(r"[A-Za-z0-9._+-]+", tag)
    assert stages.rate_of_tag("") is None
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            stages.rate_tag(bad)


def test_the_reported_inputs_read_the_default_summary_beside_a_thresholded_one(
    run, tmp_path
):
    from continuum_swr_replay.reported.mpfc import series as reported

    tag = stages.rate_tag(0.0)  # every unit kept, in a folder of its own
    read_script.main(["--min-rate-hz", "0", "summarize", "--run-dir", str(run)])
    assert stages.summary_folder(run, tag).is_dir()
    heldout = run / "heldout" / _tag(run, *HELDOUT)
    found = reported.read_series_run(run, heldout)
    assert all(
        p.parent in (run, run / "summaries") or heldout in p.parents
        for p in found.paths
    )
    for name, table in found.tables.items():
        models = reported.TABLE_MODELS[name]
        stored = pd.read_parquet(run / "summaries" / f"{name}.parquet")
        if models:
            stored = stored[stored["model"].isin(models)].reset_index(drop=True)
        pd.testing.assert_frame_equal(table.reset_index(drop=True), stored)


def test_a_worker_makes_each_day_ready_once(setup, monkeypatch):
    run_dir = _plan(models=MODELS)
    _run(run_dir, fit_script, "cohort")
    days_made = []
    prepare_day = mpfc_design.prepare_day

    def counted(day, *args, **kwargs):
        days_made.append(tuple(day.rows[["animal", "session_date"]].iloc[0]))
        return prepare_day(day, *args, **kwargs)

    monkeypatch.setattr(mpfc_design, "prepare_day", counted)
    _run(run_dir, fit_script, "fit")
    # the pieces are ordered by depth (Q-lfp-only on B0 below Q-kinds on B0),
    # and a worker takes next a free piece of the day it holds
    # (Family.affinity): one day made ready per day, not one per depth and day
    assert days_made == [("a1", "20200101"), ("a2", "20200102")]


def test_a_child_fit_depends_on_its_parents_fit_and_fails_naming_it(setup):
    run_dir = _plan(models=MODELS)
    plan = rs.read_plan(run_dir)
    depends_on = rs.FAMILIES["mpfc"].depends_on
    child = sp.Piece("fit", "a1", model="Q-lfp-only on B0", fit_by="20200101")
    parent = sp.Piece("fit", "a1", model="Q-kinds on B0", fit_by="20200101")
    assert depends_on(plan, child, "") == [parent]
    # B0, the parent of Q-kinds on B0, is not planned: no dependency
    assert depends_on(plan, parent, "") == []
    _run(run_dir, fit_script, "cohort")
    path = sp.status_path(run_dir, parent)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"status": "failed", "error": "planted failure"}))
    with pytest.raises(SystemExit):
        _run(run_dir, fit_script, "fit", extra=["--piece", child.name])
    status = _status(run_dir, "fit", child.name)
    assert status["status"] == "failed"
    # the worker loop refuses it before it runs, naming the parent
    assert (
        "it depends on fit/a1__Q-kinds_on_B0__20200101, which failed: planted "
        "failure" in status["error"]
    )
    assert not msf.fit_path(run_dir, "a1", "20200101", child.model).exists()


def test_a_cohort_made_under_other_rules_is_neither_fitted_nor_held_out(setup):
    """The fit stage and the held-out stage (its folds and its full-day
    fits) refuse a cohort whose record of the rules is not the run's now, as
    the rate and content series' do (``series_io.require_current_rules``)."""
    run_dir = _plan(models=("B0",))
    _run(run_dir, fit_script, "cohort")
    path = msf.cohort_path(run_dir, "a2", "20200102")
    # another visit end of the same length, the file's size and time kept, so
    # that the piece's own check of its source passes and the rules refuse
    end = json.loads(path.read_text())["rules"]["visit_end"]
    stat = path.stat()
    text = path.read_text()
    assert text.count(f'"{end}"') == 1
    path.write_text(text.replace(f'"{end}"', f'"{end[::-1]}"'))
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    with pytest.raises(SystemExit):
        _run(run_dir, fit_script, "fit")
    assert _status(run_dir, "fit", "a1__B0__20200101")["status"] == "ok"
    refused = [_status(run_dir, "fit", "a2__B0__20200102")]
    for extra, name in (
        (HELDOUT, "a2__20200102__fold0"),
        (HELD, "a2__Q-event_on_B0__20200102"),
    ):
        with pytest.raises(SystemExit):
            _run(run_dir, assess_script, "heldout", extra=extra)
        stage = f"heldout__{_tag(None, *extra)}"
        refused.append(_status(run_dir, stage, name))
    for status in refused:
        assert status["status"] == "failed"
        assert "other rules than its run's: visit_end" in status["error"]


def test_a_failed_day_stops_neither_the_other_day_nor_the_stage(setup, tmp_path):
    run_dir = _plan(models=("B0", "B1"))
    _run(run_dir, fit_script, "cohort")
    # the second day's cohort file is no longer the file its piece recorded
    path = msf.cohort_path(run_dir, "a2", "20200102")
    path.write_bytes(path.read_bytes() + b"\0")
    with pytest.raises(SystemExit) as stopped:
        _run(run_dir, fit_script, "fit")
    assert stopped.value.code == 1
    for model in ("B0", "B1"):
        name = f"a1__{model}__20200101"
        assert _status(run_dir, "fit", name)["status"] == "ok"
        other = _status(run_dir, "fit", f"a2__{model}__20200102")
        assert other["status"] == "failed"
    assert (
        "is not the file its source piece cohort/a2__20200102"
        in (_status(run_dir, "fit", "a2__B0__20200102")["error"])
    )
    with pytest.raises(SystemExit):
        _run(run_dir, read_script, "read")
    assert _status(run_dir, "read", "a1__B1__20200101")["status"] == "ok"
    refused = _status(run_dir, "read", "a2__B1__20200102")
    assert refused["status"] == "failed"
    assert "the source piece fit/a2__B1__20200102 is 'failed'" in refused["error"]
    with pytest.raises(SystemExit):
        _run(run_dir, read_script, "summarize")
    assert "planned pieces are not ok" in _status(run_dir, "summarize", "all")["error"]
    _run(run_dir, read_script, "summarize", extra=["--allow-partial"])
    cells = pd.read_parquet(run_dir / "summaries" / "cells.parquet")
    assert set(cells["partial"]) == {True}
    assert set(cells["animals_read"]) == {"a1"}


def test_the_cells_per_day_are_chosen_once_seeded_and_kept_at_every_stage(
    setup, tmp_path
):
    run_dir = _plan("--cells-per-day", "2", "--cells-seed", "5", models=("B1",))
    plan = rs.read_plan(run_dir)
    assert plan.settings["cells_per_day"] == 2 and plan.settings["cells_seed"] == 5
    _run(run_dir, fit_script, "cohort", "fit")
    _run(run_dir, read_script, "read", "summarize")
    summary_cells = pd.read_parquet(run_dir / "summaries" / "cells.parquet")
    for animal, date in DAYS:
        day, _ = synthetic_day([(animal, date, e) for e in EPOCHS], None)
        want = mio.choose_cells(day, 2, seed=5)
        stored = msf.cohort_file(msf.cohort_path(run_dir, animal, date))
        assert stored["cell_choice"] == want.record
        ids = want.cell_ids.tolist()
        assert stored["day"].cells[mr.CELL].tolist() == ids
        # one cell of the two slowest, one of the two fastest
        slowest = set(np.argsort(mio.cell_rates_hz(day))[:2].tolist())
        assert len(slowest & set(ids)) == 1
        fit = _fit_of(run_dir, animal, date, "B1")
        assert fit.cell_ids.tolist() == ids
        read = pd.read_parquet(
            run_dir / "readings" / f"{animal}__B1__{date}" / "cells.parquet"
        )
        assert read[mr.CELL].tolist() == ids
        truth = pd.read_parquet(msf.truth_path(run_dir, animal, date))
        assert sorted(set(truth[mr.CELL])) == ids
        mine = summary_cells[summary_cells["animal"] == animal]
        assert mine[mr.CELL].tolist() == ids
        # each chosen cell is drawn as it is in a draw of the whole day
        whole = sim.draw_response(day, "nothing", seed=1).day.counts
        np.testing.assert_array_equal(stored["day"].counts, whole[:, ids])
    # the same seed chooses the same cells in another run; another seed may not
    again = _plan(
        "--cells-per-day",
        "2",
        "--cells-seed",
        "5",
        models=("B1",),
        response="simulated:nothing:2",
    )
    _run(again, fit_script, "cohort")
    stored = msf.cohort_file(msf.cohort_path(again, "a1", "20200101"))
    first = msf.cohort_file(msf.cohort_path(run_dir, "a1", "20200101"))
    assert stored["cell_choice"] == first["cell_choice"]


def test_the_cells_a_plan_names_are_fitted(setup, tmp_path):
    run_dir = _plan("--cells", "a120200101_.nwb:0,2", models=("B0",))
    _run(run_dir, fit_script, "cohort")
    named = msf.cohort_file(msf.cohort_path(run_dir, "a1", "20200101"))
    assert named["day"].cells[mr.CELL].tolist() == [0, 2]
    assert named["cell_choice"]["rule"] == "the cells the plan names"
    other = msf.cohort_file(msf.cohort_path(run_dir, "a2", "20200102"))
    assert other["day"].cells[mr.CELL].tolist() == list(range(N_CELLS))
    with pytest.raises(SystemExit, match="days not planned"):
        _plan(
            "--cells",
            "a320200103_.nwb:1",
            models=("B0",),
            response="simulated:nothing:4",
        )


def test_the_real_response_is_refused_without_the_flag(setup, tmp_path):
    with pytest.raises(SystemExit, match="allow-real-response"):
        _plan(response="real")
    run_dir = _plan("--allow-real-response", response="real")
    with pytest.raises(SystemExit, match="allow-real-response"):
        _run(run_dir, fit_script, "cohort")
    assert not (run_dir / "pieces").exists()
    _run(run_dir, fit_script, "cohort", extra=[sp.ALLOW_REAL])
    stored = msf.cohort_file(msf.cohort_path(run_dir, "a1", "20200101"))
    assert stored["counts"] == "real"
    day, _ = synthetic_day([("a1", "20200101", e) for e in EPOCHS], None)
    np.testing.assert_array_equal(stored["day"].counts, day.counts)
    assert not (run_dir / "truth").exists()
    # the real spikes on the lead-in bins are stored with the rows' (M22)
    assert stored["format"] == msf.COHORT_FORMAT
    pd.testing.assert_frame_equal(stored["day"].lead_in, day.lead_in)
    np.testing.assert_array_equal(stored["day"].lead_in_counts, day.lead_in_counts)
    assert stored["day"].lead_in_counts.sum() > 0
    # rec's centers are stored with the day (M44)
    assert stored["day"].recency_centers == {"far_well": 2.7, "current": 1.1}
    # the matched-count sets are drawn with the plan's seed; every other set
    # is the day's as read (the lead, 2026-12-03 16:40 PST)
    plan = rs.read_plan(run_dir)
    want = mr.matched_event_sets(day.events, plan.seed, ("a1", "20200101"))
    for name in mr.MATCHED_EVENT_SETS:
        pd.testing.assert_frame_equal(stored["day"].events[name], want[name])
    for name in mr.EVENT_SETS:
        pd.testing.assert_frame_equal(stored["day"].events[name], day.events[name])


def test_a_cohort_of_another_format_or_of_pickles_is_refused(setup, tmp_path):
    """A stored cohort of another format (``mpfc_cohort_2``: the earlier
    form), or a cohort of the store of pickles, is refused by every stage
    that reads it, with what to do."""
    run_dir = _plan(models=("B0",))
    _run(run_dir, fit_script, "cohort")
    path = msf.cohort_path(run_dir, "a1", "20200101")
    assert msf.cohort_file(path)["format"] == msf.COHORT_FORMAT
    header = json.loads(path.read_text())
    path.write_text(json.dumps({**header, "format": "mpfc_cohort_2"}))
    with pytest.raises(ValueError, match=f"of format {msf.COHORT_FORMAT}"):
        msf.cohort_file(path)
    with pytest.raises(ValueError, match=f"of format {msf.COHORT_FORMAT}"):
        msf.prepared_day(path)
    # a cohort of rebuild's stored format (mpfc_cohort_7: no rec center, no
    # matched-count sets), of the pickled next-run formats, or of the weights
    # by role (mpfc_cohort_8: cur, prev, trunk_cur, trunk_oth) too
    for old in ("mpfc_cohort_5", "mpfc_cohort_7", "mpfc_cohort_8"):
        path.write_text(json.dumps({**header, "format": old}))
        with pytest.raises(ValueError, match=f"of format {msf.COHORT_FORMAT}"):
            msf.cohort_file(path)
    old = path.with_name("a1__20200101.pkl")
    old.write_bytes(b"a pickle")
    path.unlink()
    with pytest.raises(ValueError, match="store of pickles.*cohort stage again"):
        msf.cohort_file(path)


def test_a_real_run_refuses_a_dirty_tree(setup, monkeypatch):
    run_dir = _plan("--allow-real-response", response="real")
    monkeypatch.setattr(rs, "code_state", lambda: {"commit": COMMIT, "dirty": True})
    with pytest.raises(SystemExit, match="clean tree"):
        _run(run_dir, fit_script, "cohort", extra=[sp.ALLOW_REAL])


def _tag(run, *options):
    parsed = rs.command_parser("", assess_script.STAGES).parse_args(
        ["heldout", "--run-dir", str(run), *options]
    )
    return rs.heldout_settings(parsed, "mpfc")[2]


def _heldout_folder(run, options=HELDOUT):
    return run / "heldout" / _tag(run, *options)


def _fold_scores(folder, animal, date):
    """A day's per-fold score files put together in fold order."""
    return pd.concat(
        [
            sp.without_labels(
                pd.read_parquet(folder / f"{animal}__{date}__fold{k}.parquet")
            )
            for k in range(cmp.HeldoutSettings().n_folds)
        ],
        ignore_index=True,
    )


def test_the_heldout_stage_has_a_piece_per_day_and_fold(setup):
    plan = rs.read_plan(_plan(models=MODELS))
    folds = [
        f"{a}__{d}__fold{k}"
        for a, d in (("a1", "20200101"), ("a2", "20200102"))
        for k in range(5)
    ]
    reml = _tag(None, *HELDOUT)
    assert [p.name for p in rs.pieces(plan, "heldout", reml)] == folds
    fold = sp.Piece("heldout", "a1", fit_by="20200101", fold=2)
    assert rs.FAMILIES["mpfc"].depends_on(plan, fold, reml) == []
    # under "held", a full-day fit of each compared model the plan does not
    # fit, made once per day, which the day's folds wait for
    held = _tag(None, *HELD)
    full = [
        sp.Piece("heldout", a, model="Q-event on B0", fit_by=d)
        for a, d in (("a1", "20200101"), ("a2", "20200102"))
    ]
    assert rs.pieces(plan, "heldout", held)[:2] == full
    assert [p.name for p in rs.pieces(plan, "heldout", held)[2:]] == folds
    assert rs.FAMILIES["mpfc"].depends_on(plan, fold, held) == full[:1]
    assert rs.FAMILIES["mpfc"].depends_on(plan, full[0], held) == []


def test_the_heldout_scores_are_the_comparisons_of_the_stored_fits(run, direct):
    folder = _heldout_folder(run)
    for (animal, date), fits in direct.items():
        stored = _fold_scores(folder, animal, date)
        specs = [s for s in cmp.compared_models() if s.name in HELDOUT_MODELS]
        # under "reml" (the default) a fold takes nothing from the full-day
        # fits: none is read or fitted
        want = cmp.heldout_scores(fits["day"].day, specs)
        pd.testing.assert_frame_equal(stored, want, rtol=1e-8)
        record = json.loads(
            fit_provenance_path(folder / f"{animal}__{date}__fold3.parquet").read_text()
        )
        assert record["heldout"]["penalties"] == "reml"
        assert record["fold"] == 3
        assert record["fitted_here"] == []
        # each model's fold fit and score, timed, in the order they ran
        timed = record["model_seconds"]
        assert [(r["model"], r["place"], r["fold"]) for r in timed] == [
            (s.name, i, 3) for i, s in enumerate(specs, start=1)
        ]
        assert all(r["fit_s"] >= 0 and r["score_s"] >= 0 for r in timed)
        assert {r["n_cells"] for r in timed} == {4}
    assert not (folder / "full_fits").exists()
    _check_gains(folder)


def _check_gains(folder):
    scores = sp.without_labels(pd.read_parquet(folder / "summary" / "scores.parquet"))
    gains = sp.without_labels(pd.read_parquet(folder / "summary" / "gains.parquet"))
    present = set(HELDOUT_MODELS)
    comparisons = [c for c in cmp.COMPARISONS if {c.model, c.against} <= present]
    assert {c.name for c in comparisons} == {
        "Q-lfp-only on B0 against Q-kinds on B0",
        "Q-kinds on B0 against Q-event on B0",
    }
    labels = ["partial", "animals_planned", "animals_read"]
    pd.testing.assert_frame_equal(
        scores.drop(columns=labels),
        pd.concat([_fold_scores(folder, a, d) for a, d in DAYS], ignore_index=True),
    )
    want = cmp.heldout_gains(scores.drop(columns=labels), comparisons)
    pd.testing.assert_frame_equal(gains.drop(columns=labels), want)
    day_gains = sp.without_labels(
        pd.read_parquet(folder / "summary" / "day_gains.parquet")
    )
    pd.testing.assert_frame_equal(day_gains.drop(columns=labels), cmp.day_gains(want))
    animal_gains = sp.without_labels(
        pd.read_parquet(folder / "summary" / "animal_gains.parquet")
    )
    pd.testing.assert_frame_equal(
        animal_gains.drop(columns=labels), cmp.animal_gains(want)
    )
    assert fit_provenance_path(folder / "summary" / "animal_gains.parquet").exists()
    summary = sp.without_labels(
        pd.read_parquet(folder / "summary" / "gain_summary.parquet")
    )
    assert set(summary["comparison"]) == {c.name for c in comparisons}


def test_held_heldout_scores_hold_the_full_day_fits_penalties(run, direct):
    folder = _heldout_folder(run, HELD)
    specs = [s for s in cmp.compared_models() if s.name in HELDOUT_MODELS]
    held = cmp.HeldoutSettings(penalties="held")
    for (animal, date), fits in direct.items():
        # the full-day fits fitted in the call, each started from its
        # parent's fit when that is compared: the stored fits of Q-kinds on
        # B0 and Q-lfp-only on B0 and the full-fit piece's Q-event on B0
        want = cmp.heldout_scores(fits["day"].day, specs, heldout=held)
        pd.testing.assert_frame_equal(
            _fold_scores(folder, animal, date), want, rtol=1e-8
        )
        full = mio.load_checked_day_fit(
            folder / "full_fits" / f"{animal}__{date}__Q-event_on_B0.fit.json",
            msf.prepared_day(msf.cohort_path(run, animal, date)),
        )
        assert full.model.name == "Q-event on B0"
        record = json.loads(
            fit_provenance_path(folder / f"{animal}__{date}__fold0.parquet").read_text()
        )
        assert record["heldout"]["penalties"] == "held"
        assert record["fitted_here"] == ["Q-event on B0"]
    _check_gains(folder)


def test_a_day_enters_the_heldout_summary_with_every_fold_or_not_at_all(run, tmp_path):
    import shutil

    copy = tmp_path / run.name
    shutil.copytree(run, copy)
    tag = _tag(copy, *HELDOUT)
    failed = sp.status_path(
        copy, sp.Piece("heldout", "a2", fit_by="20200102", fold=2), tag
    )
    failed.write_text(json.dumps({"status": "failed", "error": "planted failure"}))
    # the copy's summary has not run (its status names the run's own files)
    sp.status_path(copy, sp.Piece("heldout_summary"), tag).unlink()
    _run(copy, assess_script, "heldout_summary", extra=[*HELDOUT, "--allow-partial"])
    folder = copy / "heldout" / tag / "summary"
    scores = pd.read_parquet(folder / "scores.parquet")
    assert set(scores["animal"]) == {"a1"}
    assert set(scores["partial"]) == {True} and set(scores["animals_read"]) == {"a1"}
    record = json.loads(fit_provenance_path(folder / "scores.parquet").read_text())
    assert record["days_left_out"] == {
        "a2__20200102": {"missing_fold_pieces": ["a2__20200102__fold2"]}
    }


def test_a_heldout_summary_refuses_fold_pieces_of_another_fold_start(run):
    """The run's fold pieces were made cold (the default): a summary asked
    for parent starts refuses them before it writes anything."""
    scores = pd.read_parquet(_heldout_folder(run) / "a1__20200101__fold0.parquet")
    assert set(scores["fold_starts"]) == {"cold"}
    args = rs.command_parser("", assess_script.STAGES).parse_args(
        ["heldout_summary", "--run-dir", str(run), *HELDOUT]
    )
    stages.FOLD_STARTS["value"] = "parent"
    try:
        with pytest.raises(ValueError, match="fold starts"):
            stages.heldout_summary_piece(
                rs.read_plan(run), sp.Piece("heldout_summary"), run, args
            )
    finally:
        stages.FOLD_STARTS["value"] = "cold"


def test_a_fold_piece_with_parent_starts_records_them(setup):
    """``--fold-starts parent``: the fold piece starts each child's search
    from its parent's fit in the same fold and records the start (scores and
    provenance); the next command without the option is cold again."""
    run_dir = _plan(response="simulated:every_effect:3", models=("B0",))
    _run(run_dir, fit_script, "cohort")
    models = ("--models", "Q-kinds on B0", "Q-lfp-only on B0")
    piece = "a1__20200101__fold0"
    assess_script.main(
        ["heldout", "--run-dir", str(run_dir), *models, "--fold-starts", "parent"]
        + ["--piece", piece]
    )
    assert stages.FOLD_STARTS["value"] == "parent"
    folder = _heldout_folder(run_dir, models)
    scores = pd.read_parquet(folder / f"{piece}.parquet")
    assert set(scores["fold_starts"]) == {"parent"}
    search = scores.groupby("model")["fold_search"].unique()
    assert list(search["Q-lfp-only on B0"]) == ["parent start"]
    assert list(search["Q-kinds on B0"]) == ["initial start"]
    record = json.loads(fit_provenance_path(folder / f"{piece}.parquet").read_text())
    assert record["fold_starts"] == "parent"
    assert [r["model"] for r in record["model_seconds"]] == [
        "Q-kinds on B0",
        "Q-lfp-only on B0",
    ]
    assess_script.main(
        ["heldout", "--run-dir", str(run_dir), *models]
        + ["--piece", "a1__20200101__fold1"]
    )
    assert stages.FOLD_STARTS["value"] == "cold"
    scores = pd.read_parquet(folder / "a1__20200101__fold1.parquet")
    assert set(scores["fold_starts"]) == {"cold"}


@pytest.mark.parametrize("argv", [["--help"], ["heldout", "--help"]])
def test_the_assess_scripts_help_names_its_own_option(argv, capsys):
    """``--fold-starts`` is taken off the command line before the shared
    stage command reads it, so the shared help does not know it: the script
    prints its own option first."""
    with pytest.raises(SystemExit) as stopped:
        assess_script.main(argv)
    assert stopped.value.code == 0
    printed = capsys.readouterr().out
    assert "--fold-starts {cold,parent}" in printed
    assert "heldout" in printed


def test_the_launcher_runs_the_heldout_stage_on_the_cards_it_is_given(run):
    import shlex

    from scripts.replay_models import launch_series as launch

    argv = ["--run-dir", str(run), "--stages", "heldout", "--gpus", "2", "3"]
    args = launch.parser().parse_args([*argv, "--penalties", "reml", *HELDOUT])
    args.started = "2026-01-01T00:00:00+00:00"
    tag = _heldout_folder(run).name
    assert launch.stage_tag(args, "mpfc", "heldout") == tag
    plan = rs.read_plan(run)
    commands = launch.worker_commands(args, plan, "heldout", tag)
    assert len(commands) == 2
    for card, command in zip((2, 3), commands, strict=True):
        words = shlex.split(command.split(" > ")[0])
        script = next(i for i, w in enumerate(words) if w.endswith(".py"))
        assert words[script].endswith("mpfc/assess_mpfc_series.py")
        # the mPFC script takes every option the launcher passes, and its
        # stage sets the device from them (start_stage -> setup_device)
        parsed = rs.command_parser("", assess_script.STAGES).parse_args(
            words[script + 1 :]
        )
        assert (parsed.stage, parsed.device, parsed.gpu) == ("heldout", "gpu", card)
        assert rs.heldout_settings(parsed, "mpfc")[2] == tag
    # the workers share the stage's pieces, one per day and fold, so each
    # fold of a day can run on its own card
    planned = rs.pieces(rs.read_plan(run), "heldout", tag)
    assert len(planned) == len(DAYS) * 5 > len(commands)
    assert {p.fold for p in planned} == set(range(5))
    # without --penalties the launcher passes none, and the stage takes the
    # shared default (each fold's penalties chosen again)
    plain = launch.worker_commands(
        launch.parser().parse_args([*argv, *HELDOUT]), plan, "heldout", tag
    )
    assert "--penalties" not in plain[0]
    words = shlex.split(plain[0].split(" > ")[0])
    script = next(i for i, w in enumerate(words) if w.endswith(".py"))
    parsed = rs.command_parser("", assess_script.STAGES).parse_args(words[script + 1 :])
    assert parsed.penalties == cmp.HeldoutSettings().penalties == "reml"
    # under "held" the launcher's tag holds the full-fit pieces too
    held = launch.parser().parse_args([*argv, "--penalties", "held", *HELDOUT])
    held_tag = launch.stage_tag(held, "mpfc", "heldout")
    assert held_tag == _tag(run, *HELD)
    assert len(rs.pieces(rs.read_plan(run), "heldout", held_tag)) == len(DAYS) * 6


def test_the_checks_are_the_checks_of_the_fit_on_its_day(run, direct):
    plan = rs.read_plan(run)
    assert [p.name for p in rs.pieces(plan, "checks")] == [
        "a1__Q-kinds__20200101",
        "a1__Q-kinds_on_B0__20200101",
        "a2__Q-kinds__20200102",
        "a2__Q-kinds_on_B0__20200102",
    ]
    fits = direct[("a1", "20200101")]
    prepared = mpfc_design.prepare_day(fits["day"].day)
    want = chk.day_checks(fits["Q-kinds"], prepared, seed=plan.seed)
    stored = sp.without_labels(
        pd.read_parquet(run / "checks" / "a1__Q-kinds__20200101" / "cells.parquet")
    )
    pd.testing.assert_frame_equal(stored, want.cells, rtol=1e-8)
    values = sp.without_labels(
        pd.read_parquet(run / "checks" / "summary" / "check_values.parquet")
    ).drop(columns=["partial", "animals_planned", "animals_read"])
    by_day = sp.without_labels(
        pd.read_parquet(run / "checks" / "summary" / "check_values__by_day.parquet")
    ).drop(columns=["partial", "animals_planned", "animals_read"])
    pd.testing.assert_frame_equal(by_day, mss.cell_values_by_day(values))
    for name in ("residual_curves__over_animals", "check_values__over_animals"):
        assert (run / "checks" / "summary" / f"{name}.parquet").exists()


def test_a_stored_fit_read_with_another_day_is_refused(run):
    path = msf.fit_path(run, "a1", "20200101", "Q-kinds")
    other = msf.prepared_day(msf.cohort_path(run, "a2", "20200102"))
    with pytest.raises(ValueError, match="the day"):
        mio.load_day_fit(path, other)


def test_the_plan_records_the_choice_and_search_and_the_fit_uses_them(setup):
    default = rs.read_plan(_plan(models=("B1",)))
    assert {k: default.settings[k] for k in ("choice", "search", "finish")} == {
        "choice": mpfc_fit.PER_CELL,
        "search": "interleaved",
        "finish": False,
    }
    run_dir = _plan(
        "--choice",
        "pooled",
        "--search",
        "nested",
        models=("B1",),
        response="simulated:nothing:2",
    )
    plan = rs.read_plan(run_dir)
    assert msf.fit_settings(plan) == {
        "choice": mpfc_fit.POOLED,
        "search": "nested",
        "finish": False,
    }
    _run(run_dir, fit_script, "cohort", "fit")
    for animal, date in DAYS:
        fit = _fit_of(run_dir, animal, date, "B1")
        assert (fit.search.choice, fit.search.method) == (mpfc_fit.POOLED, "nested")
        # the pooled choice: one vector on every cell's row
        np.testing.assert_array_equal(fit.rho, np.tile(fit.rho[0], (len(fit.rho), 1)))
    old = dataclasses.replace(
        plan, settings={k: v for k, v in plan.settings.items() if k != "choice"}
    )
    with pytest.raises(ValueError, match="earlier form"):
        msf.fit_settings(old)


def test_the_plan_names_the_simulated_cells_nuisance_values(setup):
    """``--nuisance measured`` draws the cells with the rate distribution
    measured on the real cells (``simulation.MEASURED``); the
    default is the author's values, and the plan and the cohort record which."""
    default = rs.read_plan(_plan(models=("B1",)))
    assert default.settings["nuisance"] == "author"
    run_dir = _plan(
        "--nuisance", "measured", models=("B1",), response="simulated:nothing:2"
    )
    assert rs.read_plan(run_dir).settings["nuisance"] == "measured"
    _run(run_dir, fit_script, "cohort")
    for (animal, date), _ in DAYS.items():
        day, _ = synthetic_day([(animal, date, e) for e in EPOCHS], None)
        stored = msf.cohort_file(msf.cohort_path(run_dir, animal, date))
        assert stored["nuisance"] == "measured"
        want = sim.draw_response(day, "nothing", seed=2, nuisance=sim.MEASURED)
        np.testing.assert_array_equal(stored["day"].counts, want.day.counts)
        other = sim.draw_response(day, "nothing", seed=2)
        assert not np.array_equal(stored["day"].counts, other.day.counts)
