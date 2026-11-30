"""The rate series runner on a small simulated cohort: plan, cohort, fit,
store, read back; resume; a failed piece; the response switch; the day fits'
penalties. The tables are simulated sessions (``tests/support``), so every
fitted number is a simulation number."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models.rate import series_io
from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr
from scripts.replay_models.rate import _rate_series_run as rs
from scripts.replay_models.rate import assess_rate_series as assess
from scripts.replay_models.rate import fit_rate_series as fit_script
from scripts.replay_models.rate import launch_rate_series as launch
from scripts.replay_models.rate import read_rate_series as read_script
from tests.support._event_history_simulation import simulate_session

KEYS = [
    ("ann", "20200101", "02_r1"),
    ("ann", "20200102", "02_r1"),
    ("bob", "20200101", "02_r1"),
    ("bob", "20200102", "02_r1"),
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
    fit_script._DESIGNS.clear()
    return tables


def _plan(tmp_path, *extra, response="synthetic:3", models=("B0", "B2")):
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
        cohort = pd.read_pickle(rs.cohort_path(run_dir, "bob", kind))["cohort"]
        animal = fit_script.fit_one(
            cohort, kind, "B2", plan.visit_settings("animal"), {}, None
        )
        day = fit_script.fit_one(
            cohort, kind, "B2", plan.visit_settings("day"), {}, animal
        )
        for fit_by, fit in (("animal", animal), ("day", day)):
            piece = rs.Piece("read", "bob", kind, "B2", fit_by)
            for name, table in read_script.reading_tables(fit, plan.seed).items():
                stored = pd.read_parquet(
                    run_dir / "readings" / piece.name / f"{name}.parquet"
                )
                pd.testing.assert_frame_equal(
                    stored, table.reset_index(drop=True), check_dtype=False
                )
            stored_fit = series_io.load_fit(
                rs.fit_path(run_dir, "bob", kind, "B2", fit_by)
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


def test_a_worker_keeps_one_design_cache_for_the_animal_it_fits(
    simulated, tmp_path
) -> None:
    """The fit pieces of one animal that a worker takes one after another
    share one design cache (both rate kinds); the next animal gets a new one.
    The fits are those of the plain cohort (the chain test above)."""
    run_dir = _plan(tmp_path)
    fit_script.main(["cohort", "--run-dir", str(run_dir)])
    swr = fit_script.prepared_cohort(run_dir, "ann", "swr")
    no_swr = fit_script.prepared_cohort(run_dir, "ann", "no_swr")
    assert isinstance(swr, vr.PreparedCohort) and swr.cache is no_swr.cache
    stored = pd.read_pickle(rs.cohort_path(run_dir, "ann", "no_swr"))["cohort"]
    assert list(no_swr) == list(stored)
    assert fit_script.prepared_cohort(run_dir, "bob", "swr").cache is not swr.cache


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
    assert set(failed) == {"ann__swr__Q-value", "bob__swr__Q-value"}
    assert all(s["error"] and s["traceback"] for s in failed.values())
    before = rs.fit_path(run_dir, "ann", "swr", "B0", "animal").stat().st_mtime_ns
    again = rs.run_stage(
        run_dir, "fit", lambda plan, piece: fit_script.fit_piece(plan, piece, run_dir)
    )
    assert again == {"ok": 0, "failed": 2, "skipped": 2, "held": 0}
    assert (
        rs.fit_path(run_dir, "ann", "swr", "B0", "animal").stat().st_mtime_ns == before
    )
    # --overwrite runs a finished piece again once: a second worker of the
    # same launch finds it finished since the launch
    launch_time = rs.datetime.now(rs.UTC).isoformat()

    def once():
        return rs.run_stage(
            run_dir,
            "fit",
            lambda plan, piece: fit_script.fit_piece(plan, piece, run_dir),
            only=["ann__swr__B0"],
            overwrite=True,
            overwrite_before=launch_time,
        )

    assert once()["ok"] == 1
    assert once() == {"ok": 0, "failed": 0, "skipped": 1, "held": 0}
    assert (
        rs.fit_path(run_dir, "ann", "swr", "B0", "animal").stat().st_mtime_ns > before
    )
    manifest = rs.manifest(run_dir)["stages"]["fit"]
    assert manifest["failed"] == 2 and set(manifest["errors"]) == set(failed)


def test_a_piece_another_worker_holds_is_left_to_it(simulated, tmp_path):
    run_dir = _plan(tmp_path, "--kinds", "swr", "--fit-by", "animal", models=("B0",))
    held = rs.claim_path(run_dir, rs.Piece("cohort", "ann"))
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


def test_a_synthetic_output_is_labeled_in_its_folder_and_provenance(
    simulated, tmp_path
):
    run_dir = _plan(tmp_path, "--kinds", "swr", "--fit-by", "animal", models=("B0",))
    assert run_dir.name == "t__response-synthetic-3"
    fit_script.main(["cohort", "--run-dir", str(run_dir)])
    fit_script.main(["fit", "--run-dir", str(run_dir)])
    sidecars = list(run_dir.rglob("*.provenance.json"))
    assert sidecars
    for sidecar in sidecars:
        record = json.loads(sidecar.read_text())
        assert record["response"] == "synthetic:3"
        assert record["response_is_real"] is False
        assert record["synthetic_rate"]["reward_log_ratio"] == pytest.approx(
            np.log(1.5)
        )
    # a folder whose name is not the plan's response is refused
    moved = run_dir.with_name("t__response-real")
    run_dir.rename(moved)
    with pytest.raises(SystemExit, match="does not end in"):
        rs.read_plan(moved)


def test_the_synthetic_counts_are_drawn_on_the_real_rows(simulated, tmp_path):
    key = KEYS[0]
    stops, events, experiences, excluded = simulated.session(key)
    rows = vr.cohort_rows(
        stops, events, experiences, kind="SWR", excluded_intervals=excluded
    )
    one = rs.synthetic_cohort_rows(rows, key, 3)
    two = rs.synthetic_cohort_rows(rows, key, 3)
    other = rs.synthetic_cohort_rows(rows, key, 4)
    assert one.rows[vr.RESPONSE].equals(two.rows[vr.RESPONSE])
    assert not one.rows[vr.RESPONSE].equals(other.rows[vr.RESPONSE])
    rest = [c for c in rows.rows.columns if c != vr.RESPONSE]
    pd.testing.assert_frame_equal(one.rows[rest], rows.rows[rest])
    assert one.counts["events_selected"] == int(one.rows[vr.RESPONSE].sum())


def test_the_day_fits_hold_the_penalties_of_the_animal_fit_of_the_run(
    simulated, tmp_path
):
    run_dir = _plan(tmp_path, "--kinds", "swr", "kind", models=("B2",))
    fit_script.main(["cohort", "--run-dir", str(run_dir)])
    fit_script.main(["fit", "--run-dir", str(run_dir)])
    for kind in ("swr", "kind"):
        for animal in ("ann", "bob"):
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
    assert set(gains["animal"]) == {"ann", "bob"}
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
