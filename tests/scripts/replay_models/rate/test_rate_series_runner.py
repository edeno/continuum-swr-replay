"""The rate series runner on a small simulated cohort: plan, cohort, fit,
store, read back; resume; a failed piece; the response switch; the day fits'
penalties. The tables are simulated sessions (``tests/support``), so every
fitted number is a simulation number."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models.rate import event_kind_model as ekm
from continuum_swr_replay.analysis.replay_models.rate import series_io
from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr
from scripts.replay_models.rate import _rate_series_run as rs
from scripts.replay_models.rate import assess_rate_series as assess
from scripts.replay_models.rate import fit_rate_series as fit_script
from scripts.replay_models.rate import launch_rate_series as launch
from scripts.replay_models.rate import read_rate_series as read_script
from tests.support._event_history_simulation import simulate_session

KEYS = [
    ("chimi", "20200101", "02_r1"),
    ("chimi", "20200102", "02_r1"),
    ("j16", "20200101", "02_r1"),
    ("j16", "20200102", "02_r1"),
]


@pytest.fixture(scope="module")
def tables() -> rs.Tables:
    sessions = {
        key: simulate_session(key, n_visits=30, seed=i) for i, key in enumerate(KEYS)
    }
    return rs.Tables(
        stops={k: s.stop_table for k, s in sessions.items()},
        events={k: s.events for k, s in sessions.items()},
        # the last session has no excluded time: no row, as in the real table
        excluded={
            k: s.excluded_intervals for k, s in sessions.items() if k != KEYS[-1]
        },
        qvals=None,
        experiences_of=lambda key: sessions[key].port_experiences,
        inputs={},
    )


@pytest.fixture
def simulated(tables, monkeypatch):
    monkeypatch.setattr(rs, "load_tables", lambda: tables)
    fit_script._TABLES.clear()
    fit_script._COHORT.clear()
    return tables


def _plan(
    tmp_path, *extra, response="simulated:nothing_planted:3", models=("B0", "B2")
):
    return fit_script.make_plan(
        [
            "plan",
            "--run-id",
            "t",
            "--response",
            response,
            "--output-root",
            str(tmp_path),
            "--models",
            *models,
            "--n-draws",
            "50",
            *extra,
        ]
    )


def _status(run_dir, stage):
    return {
        p.stem: json.loads(p.read_text())
        for p in (run_dir / "pieces" / stage).glob("*.json")
    }


def test_the_chain_reads_back_what_the_fit_in_memory_gives(simulated, tmp_path):
    run_dir = _plan(tmp_path)
    for stage in ("cohort", "fit"):
        fit_script.main([stage, "--run-dir", str(run_dir)])
    for stage in ("read", "rates", "summarize"):
        read_script.main([stage, "--run-dir", str(run_dir)])
    for stage in ("cohort", "fit", "read", "rates", "summarize"):
        assert all(s["status"] == "ok" for s in _status(run_dir, stage).values())
    plan = rs.read_plan(run_dir)
    # each piece's readings equal those of a fit made in memory from the
    # stored cohort rows, at the same settings
    for kind in ("swr", "kind"):
        cohort = pd.read_pickle(rs.cohort_path(run_dir, "j16", kind))["cohort"]
        animal = fit_script.fit_one(
            cohort, kind, "B2", plan.visit_settings("animal"), {}, None
        )
        day = fit_script.fit_one(
            cohort, kind, "B2", plan.visit_settings("day"), {}, animal
        )
        for fit_by, fit in (("animal", animal), ("day", day)):
            piece = rs.Piece("read", "j16", kind, "B2", fit_by)
            for name, table in read_script.reading_tables(fit, plan.seed).items():
                stored = pd.read_parquet(
                    run_dir / "readings" / piece.name / f"{name}.parquet"
                )
                pd.testing.assert_frame_equal(
                    stored, table.reset_index(drop=True), check_dtype=False
                )
            stored_fit = series_io.load_fit(
                rs.fit_path(run_dir, "j16", kind, "B2", fit_by)
            )
            np.testing.assert_array_equal(
                [r.coef for r in stored_fit.records], [r.coef for r in fit.records]
            )
    summaries = {p.stem for p in (run_dir / "summaries").glob("*.parquet")}
    assert {
        "values",
        "clock_curves",
        "clock_curves__over_animals__animal",
        "clock_curves__over_animals__day",
        "clock_curves__spread_over_days",
        "values__over_animals__animal__B2",
        "values__spread_over_days",
        "plain_rates__over_animals__animal",
        "event_rule_drop",
    } <= summaries
    record = fit_script.rs.manifest(run_dir)
    assert record["stages"]["fit"]["ok"] == record["stages"]["fit"]["planned"] == 12


def test_a_finished_piece_is_skipped_and_a_failed_one_is_recorded(simulated, tmp_path):
    # Q-value reads the value of each visit, which these sessions lack (no
    # qvals): its pieces fail, the others run.
    run_dir = _plan(
        tmp_path, "--kinds", "swr", "--fit-by", "animal", models=("B0", "Q-value")
    )
    fit_script.main(["cohort", "--run-dir", str(run_dir)])
    counts = rs.run_stage(
        run_dir, "fit", lambda plan, piece: fit_script.fit_piece(plan, piece, run_dir)
    )
    assert counts == {"ok": 2, "failed": 2, "skipped": 0, "held": 0}
    status = _status(run_dir, "fit")
    failed = {n: s for n, s in status.items() if s["status"] == "failed"}
    assert set(failed) == {"chimi__swr__Q-value", "j16__swr__Q-value"}
    assert all(s["error"] and s["traceback"] for s in failed.values())
    before = rs.fit_path(run_dir, "chimi", "swr", "B0", "animal").stat().st_mtime_ns
    again = rs.run_stage(
        run_dir, "fit", lambda plan, piece: fit_script.fit_piece(plan, piece, run_dir)
    )
    assert again == {"ok": 0, "failed": 2, "skipped": 2, "held": 0}
    assert (
        rs.fit_path(run_dir, "chimi", "swr", "B0", "animal").stat().st_mtime_ns
        == before
    )
    # --overwrite runs a finished piece again once: a second worker of the
    # same launch finds it finished since the launch
    launch_time = rs.datetime.now(rs.UTC).isoformat()

    def once():
        return rs.run_stage(
            run_dir,
            "fit",
            lambda plan, piece: fit_script.fit_piece(plan, piece, run_dir),
            only=["chimi__swr__B0"],
            overwrite=True,
            overwrite_before=launch_time,
        )

    assert once()["ok"] == 1
    assert once() == {"ok": 0, "failed": 0, "skipped": 1, "held": 0}
    assert (
        rs.fit_path(run_dir, "chimi", "swr", "B0", "animal").stat().st_mtime_ns > before
    )
    manifest = rs.manifest(run_dir)["stages"]["fit"]
    assert manifest["failed"] == 2 and set(manifest["errors"]) == set(failed)


def test_a_piece_another_worker_holds_is_left_to_it(simulated, tmp_path):
    run_dir = _plan(tmp_path, "--kinds", "swr", "--fit-by", "animal", models=("B0",))
    held = rs.claim_path(run_dir, rs.Piece("cohort", "chimi"))
    held.parent.mkdir(parents=True)
    held.write_text("other 1\n")
    counts = rs.run_stage(
        run_dir,
        "cohort",
        lambda plan, piece: fit_script.cohort_piece(plan, piece, run_dir),
    )
    assert counts == {"ok": 1, "failed": 0, "skipped": 0, "held": 1}
    rs.clear_claims(run_dir, "cohort")
    assert not held.exists()


def test_the_real_response_needs_the_second_flag(simulated, tmp_path):
    with pytest.raises(SystemExit, match="allow-real-response"):
        _plan(tmp_path, response="real")
    run_dir = _plan(tmp_path, rs.ALLOW_REAL, response="real")
    assert run_dir.name == "t__response-real"
    assert _plan(tmp_path, rs.ALLOW_REAL, response="real") == run_dir  # the same plan
    with pytest.raises(SystemExit, match="another plan"):
        _plan(tmp_path, rs.ALLOW_REAL, response="real", models=("B0",))
    with pytest.raises(SystemExit, match="allow-real-response"):
        fit_script.main(["cohort", "--run-dir", str(run_dir)])
    with pytest.raises(SystemExit, match="allow-real-response"):
        launch.main(["--run-dir", str(run_dir), "--stages", "cohort"])


def test_a_simulated_output_is_labeled_and_cannot_be_read_as_real(simulated, tmp_path):
    run_dir = _plan(tmp_path, "--kinds", "swr", "--fit-by", "animal", models=("B0",))
    assert run_dir.name == "t__response-simulated-nothing_planted-3"
    response = rs.read_plan(run_dir).parsed_response
    assert not response.real and response.simulated
    fit_script.main(["cohort", "--run-dir", str(run_dir)])
    fit_script.main(["fit", "--run-dir", str(run_dir)])
    sidecars = list(run_dir.rglob("*.provenance.json"))
    assert sidecars
    for sidecar in sidecars:
        record = json.loads(sidecar.read_text())
        assert record["response"] == "simulated:nothing_planted:3"
        assert record["response_is_real"] is False
        assert record["simulated"]["scenario"] == "nothing_planted"
    truth = pd.read_parquet(rs.truth_path(run_dir, "j16"))
    assert set(truth["response"]) == {"simulated-nothing_planted-3"}
    # a folder whose name is not the plan's response is refused
    moved = run_dir.with_name("t__response-real")
    run_dir.rename(moved)
    with pytest.raises(SystemExit, match="does not end in"):
        rs.read_plan(moved)
    # the old count-draw mode and unknown scenarios are refused
    for text in (
        "synthetic:3",
        "simulated:no_such_scenario:3",
        "simulated:all_planted",
    ):
        with pytest.raises(argparse.ArgumentTypeError):
            rs.Response.parse(text)


def test_every_count_of_a_simulated_run_is_of_the_drawn_events(simulated, tmp_path):
    run_dir = _plan(tmp_path, "--fit-by", "animal", models=("B0",))
    fit_script.main(["cohort", "--run-dir", str(run_dir)])
    events = pd.read_pickle(rs.truth_path(run_dir, "j16").with_suffix(".events.pkl"))
    kind_rows = pd.read_pickle(rs.cohort_path(run_dir, "j16", "kind"))["cohort"]
    drawn_starts = {}
    for kind, flag in (("swr", True), ("no_swr", False)):
        stored = pd.read_pickle(rs.cohort_path(run_dir, "j16", kind))
        for key, rows in stored["cohort"].items():
            drawn = events[key][events[key]["is_swr"] == flag]
            real = simulated.events[key]
            real = real[real["is_swr"] == flag]
            counts = rows.counts
            # the stored counts are those of the draw, not of the tables
            assert counts["events_selected"] + counts["starts_not_at_risk"] == len(
                drawn
            )
            assert rows.rows[vr.RESPONSE].sum() == counts["events_selected"]
            assert len(drawn) != len(real)
            np.testing.assert_array_equal(
                np.sort(stored["durations"][key]),
                np.sort(drawn["event_end_s"] - drawn["event_start_s"]),
            )
            drawn_starts[kind, key] = counts["events_selected"]
    for key in events:
        # the two kinds are drawn apart, and the kind model's rows are the
        # drawn starts of both
        assert drawn_starts["swr", key] != drawn_starts["no_swr", key]
        assert len(kind_rows[key].rows) == (
            drawn_starts["swr", key] + drawn_starts["no_swr", key]
        )
        assert kind_rows[key].rows[ekm.KIND_RESPONSE].sum() == drawn_starts["swr", key]


def test_a_planted_effect_is_in_the_stored_truth(simulated, tmp_path):
    runs = {
        scenario: _plan(
            tmp_path,
            "--kinds",
            "swr",
            "--fit-by",
            "animal",
            response=f"simulated:{scenario}:3",
            models=("Q-drift",),
        )
        for scenario in ("nothing_planted", "alone_drift")
    }
    truths = {}
    for scenario, run_dir in runs.items():
        fit_script.main(["cohort", "--run-dir", str(run_dir)])
        truth = pd.read_parquet(rs.truth_path(run_dir, "j16"))
        truths[scenario] = truth[truth["reading"] == "drift_curves"]["truth"]
    assert (truths["nothing_planted"] == 0).all()
    assert truths["alone_drift"].abs().max() > 0.1
    # the draws differ (that the data carry the planted effect is tested
    # with a large draw: test_simulated_response)
    counts = [
        sum(
            c.counts["events_selected"]
            for c in pd.read_pickle(rs.cohort_path(r, "j16", "swr"))["cohort"].values()
        )
        for r in runs.values()
    ]
    assert counts[0] != counts[1]


def test_the_day_fits_hold_the_penalties_of_the_animal_fit_of_the_run(
    simulated, tmp_path
):
    run_dir = _plan(tmp_path, "--kinds", "swr", "kind", models=("B2",))
    fit_script.main(["cohort", "--run-dir", str(run_dir)])
    fit_script.main(["fit", "--run-dir", str(run_dir)])
    for kind in ("swr", "kind"):
        for animal in ("chimi", "j16"):
            stored = series_io.load_fit(
                rs.fit_path(run_dir, animal, kind, "B2", "animal")
            )
            day = series_io.load_fit(rs.fit_path(run_dir, animal, kind, "B2", "day"))
            (record,) = stored.records
            chosen = {
                curve: entry["log_penalty"]
                for curve, entry in record.log_penalty.items()
                if entry["set"] == "reml"
            }
            assert chosen
            np.testing.assert_array_equal(
                [r.coef for r in day.animal_fit.records], [record.coef]
            )
            assert len(day.records) == 2
            for unit in day.records:
                for curve, value in chosen.items():
                    entry = unit.log_penalty[curve]
                    assert entry["set"] != "reml"
                    assert entry["log_penalty"] == value


@pytest.mark.slow
def test_the_heldout_comparison_and_the_checks_run_from_the_stored_fits(
    simulated, tmp_path
):
    run_dir = _plan(
        tmp_path, "--kinds", "swr", "--fit-by", "animal", models=("B0", "B1")
    )
    fit_script.main(["cohort", "--run-dir", str(run_dir)])
    fit_script.main(["fit", "--run-dir", str(run_dir)])
    common = ["--run-dir", str(run_dir), "--models", "B0", "B1", "--block-visits", "2"]
    assess.main(["heldout", *common])
    assess.main(["heldout_summary", *common])
    assess.main(["checks", "--run-dir", str(run_dir)])
    assess.main(["checks_summary", "--run-dir", str(run_dir)])
    manifest = rs.manifest(run_dir)["stages"]
    tagged = [name for name in manifest if name.startswith("heldout") and "__" in name]
    assert len(tagged) == 2
    assert all(manifest[n]["ok"] == manifest[n]["planned"] for n in tagged)
    assert manifest["checks"]["ok"] == manifest["checks"]["planned"] == 4
    (folder,) = (run_dir / "heldout").iterdir()
    gains = pd.read_parquet(folder / "summary" / "gains.parquet")
    assert set(gains["animal"]) == {"chimi", "j16"}
    assert (
        len(pd.read_parquet(run_dir / "checks" / "summary" / "time_rescaling.parquet"))
        == 4
    )


def test_the_launcher_prints_its_workers_and_starts_nothing_without_go(
    simulated, tmp_path, capsys, monkeypatch
):
    run_dir = _plan(tmp_path, "--kinds", "swr", "--fit-by", "animal", models=("B0",))
    started = []
    monkeypatch.setattr(launch.subprocess, "run", lambda *a, **k: started.append(a))
    launch.main(
        [
            "--run-dir",
            str(run_dir),
            "--stages",
            "cohort",
            "fit",
            "summarize",
            "--workers",
            "3",
            "--cores-per-worker",
            "2",
            "--first-core",
            "10",
        ]
    )
    out = capsys.readouterr().out
    assert not started and "not started: give --go" in out
    assert out.count("taskset -c 10-11 ") == 3  # one worker of each stage
    assert "taskset -c 14-15 " in out and "taskset -c 16-17 " not in out
    assert "OMP_NUM_THREADS=2" in out and "--device cpu" in out
    assert not (run_dir / "launch").exists()
    args = launch.parser().parse_args(
        ["--run-dir", str(run_dir), "--stages", "fit", "--gpus", "2", "5"]
    )
    commands = launch.worker_commands(args, "fit", "")
    assert len(commands) == 2
    assert "--gpu 2" in commands[0] and "--gpu 5" in commands[1]
    assert all("XLA_PYTHON_CLIENT_PREALLOCATE=false" in c for c in commands)
    assert all("env -u JAX_PLATFORMS" in c for c in commands)
