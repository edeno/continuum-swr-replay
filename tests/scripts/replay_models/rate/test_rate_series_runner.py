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

from continuum_swr_replay.analysis.replay_models import series_runner as rs
from continuum_swr_replay.analysis.replay_models import visit_cohort as vc
from continuum_swr_replay.analysis.replay_models import visit_tables as vt
from continuum_swr_replay.analysis.replay_models.rate import event_kind_model as ekm
from continuum_swr_replay.analysis.replay_models.rate import (
    family as rate_family,
)
from continuum_swr_replay.analysis.replay_models.rate import fit as rate_fit
from continuum_swr_replay.analysis.replay_models.rate import io as rate_io
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.analysis.replay_models.rate import readings as rate_readings
from continuum_swr_replay.analysis.replay_models.rate import simulation as sr
from continuum_swr_replay.data_loaders import epoch_register
from continuum_swr_replay.runs import series_pieces as sp
from scripts.replay_models import launch_series as launch
from scripts.replay_models.rate import assess_rate_series as assess
from scripts.replay_models.rate import fit_rate_series as fit_script
from scripts.replay_models.rate import read_rate_series as read_script
from tests.scripts.replay_models.rate.conftest import (
    KEYS,
    _plan,
    _status,
    write_register,
)

#: The fit stage's options: the records' collinearity measured.
MEASURE = argparse.Namespace(collinearity="measure")


def test_a_plan_fits_by_animal_unless_asked_for_days(simulated, tmp_path):
    """The series are fitted by animal by default (the lead's decision of
    2026-12-11); a fit by day is planned only when asked for."""
    assert rs.DEFAULT_FIT_BYS == ("animal",)
    assert rs.plan_parser("rate").get_default("fit_by") == ["animal"]
    assert rs.read_plan(_plan(tmp_path / "default")).fit_bys == ["animal"]
    asked = _plan(tmp_path / "days", "--fit-by", "day", "animal")
    assert rs.read_plan(asked).fit_bys == ["animal", "day"]


def test_the_chain_reads_back_what_the_fit_in_memory_gives(simulated, tmp_path):
    run_dir = _plan(tmp_path, "--fit-by", "animal", "day")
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
        cohort = rate_io.read_cohort(sp.cohort_path(run_dir, "j16", kind))["cohort"]
        piece = sp.Piece("fit", "j16", kind, "B2")
        animal = rate_family.rate_fit(
            cohort, piece, plan.visit_settings("animal"), {}, None
        )
        day = rate_family.rate_fit(
            cohort, piece, plan.visit_settings("day"), {}, animal
        )
        for fit_by, fit in (("animal", animal), ("day", day)):
            piece = sp.Piece("read", "j16", kind, "B2", fit_by)
            tables = rate_family.reading_tables(fit, plan.seed, cohort)
            for name, table in tables.items():
                stored = pd.read_parquet(
                    run_dir / "readings" / piece.name / f"{name}.parquet"
                )
                pd.testing.assert_frame_equal(
                    sp.without_labels(stored),
                    table.reset_index(drop=True),
                    check_dtype=False,
                )
            stored_fit = rate_io.load_fit(
                sp.fit_path(run_dir, "j16", kind, "B2", fit_by), cohort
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
    record = rs.manifest(run_dir)
    assert record["stages"]["fit"]["ok"] == record["stages"]["fit"]["planned"] == 12


def test_a_worker_keeps_one_design_cache_for_the_animal_it_fits(
    simulated, tmp_path
) -> None:
    """The fit pieces of one animal that a worker takes one after another
    share one design cache (both rate kinds); the next animal gets a new one.
    The fits are those of the plain cohort (the chain test above)."""
    run_dir = _plan(tmp_path)
    fit_script.main(["cohort", "--run-dir", str(run_dir)])

    def prepared(animal, kind):
        return rate_family.design_cohort(
            animal, rate_io.read_cohort(sp.cohort_path(run_dir, animal, kind))["cohort"]
        )

    swr = prepared("chimi", "swr")
    no_swr = prepared("chimi", "no_swr")
    assert isinstance(swr, rate_fit.PreparedCohort) and swr.cache is no_swr.cache
    stored = rate_io.read_cohort(sp.cohort_path(run_dir, "chimi", "no_swr"))["cohort"]
    assert list(no_swr) == list(stored)
    assert prepared("j16", "swr").cache is not swr.cache


def test_a_finished_piece_is_skipped_and_a_failed_one_is_recorded(simulated, tmp_path):
    # Q-value reads the value of each visit, which these sessions lack (no
    # qvals): its pieces fail, the others run.
    run_dir = _plan(
        tmp_path, "--kinds", "swr", "--fit-by", "animal", models=("B0", "Q-value")
    )
    fit_script.main(["cohort", "--run-dir", str(run_dir)])
    counts = rs.run_stage(
        run_dir, "fit", lambda plan, piece: rs.fit_piece(plan, piece, run_dir, MEASURE)
    )
    assert counts == {"ok": 2, "failed": 2, "skipped": 0, "held": 0}
    status = _status(run_dir, "fit")
    failed = {n: s for n, s in status.items() if s["status"] == "failed"}
    assert set(failed) == {"chimi__swr__Q-value", "j16__swr__Q-value"}
    assert all(s["error"] and s["traceback"] for s in failed.values())
    before = sp.fit_path(run_dir, "chimi", "swr", "B0", "animal").stat().st_mtime_ns
    again = rs.run_stage(
        run_dir, "fit", lambda plan, piece: rs.fit_piece(plan, piece, run_dir, MEASURE)
    )
    assert again == {"ok": 0, "failed": 2, "skipped": 2, "held": 0}
    assert (
        sp.fit_path(run_dir, "chimi", "swr", "B0", "animal").stat().st_mtime_ns
        == before
    )
    # --overwrite runs a finished piece again once: a second worker of the
    # same launch finds it finished since the launch
    launch_time = rs.datetime.now(rs.UTC).isoformat()

    def once():
        return rs.run_stage(
            run_dir,
            "fit",
            lambda plan, piece: rs.fit_piece(plan, piece, run_dir, MEASURE),
            only=["chimi__swr__B0"],
            overwrite=True,
            overwrite_before=launch_time,
        )

    assert once()["ok"] == 1
    assert once() == {"ok": 0, "failed": 0, "skipped": 1, "held": 0}
    assert (
        sp.fit_path(run_dir, "chimi", "swr", "B0", "animal").stat().st_mtime_ns > before
    )
    manifest = rs.manifest(run_dir)["stages"]["fit"]
    assert manifest["failed"] == 2 and set(manifest["errors"]) == set(failed)


def test_a_piece_another_worker_holds_is_left_to_it(simulated, tmp_path):
    run_dir = _plan(tmp_path, "--kinds", "swr", "--fit-by", "animal", models=("B0",))
    held = sp.claim_path(run_dir, sp.Piece("cohort", "chimi"))
    held.parent.mkdir(parents=True)
    held.write_text("other 1\n")
    counts = rs.run_stage(
        run_dir,
        "cohort",
        lambda plan, piece: rate_family.cohort_piece(plan, piece, run_dir),
    )
    assert counts == {"ok": 1, "failed": 0, "skipped": 0, "held": 1}
    sp.clear_claims(run_dir, "cohort")
    assert not held.exists()


@pytest.mark.parametrize("response", ["simulated:nothing_planted:3", "real"])
def test_a_plan_leaves_out_a_session_the_epoch_register_does_not_analyze(
    simulated, tmp_path, monkeypatch, capsys, response
):
    """The tables still hold a first-exposure session the register excludes
    (tables built before the exclusion): the plan leaves it out for every
    response, records it with its reason and counts it."""
    first = KEYS[2]  # j16's first session
    register = write_register(tmp_path / "register.csv", first_exposure=first)
    monkeypatch.setattr(epoch_register, "REGISTER_PATH", register)

    run_dir = _plan(tmp_path, sp.ALLOW_REAL, response=response)
    plan = rs.read_plan(run_dir)

    assert plan.sessions == {
        "chimi": [list(KEYS[0]), list(KEYS[1])],
        "j16": [list(KEYS[3])],
    }
    assert plan.not_analyzed == {"FIRST_EXPOSURE": [list(first)]}
    assert "1 left out (FIRST_EXPOSURE: 1)" in capsys.readouterr().out
    assert rs.manifest(run_dir)["sessions"] == {
        "planned": 3,
        "not_analyzed": {"FIRST_EXPOSURE": 1},
    }


def test_a_plan_reports_the_analyzed_epochs_absent_from_the_tables(
    simulated, tmp_path, monkeypatch, capsys
):
    """An epoch the register analyzes with no row of the stop table is listed
    in the plan's source (as the content plan lists those absent from its
    table) and printed; the planned sessions are the tables' analyzed ones,
    as before."""
    absent = ("peanut", "20200101", "02_r1")
    register = write_register(tmp_path / "register.csv")
    with register.open("a") as handle:
        handle.write(f"{absent[0]}{absent[1]}_.nwb,{absent[2]},analyzed,,,False\n")
    monkeypatch.setattr(epoch_register, "REGISTER_PATH", register)
    assert vt.analyzed_without_rows(simulated.stops) == {
        "sessions": ["/".join(absent)],
        "n": 1,
    }
    # the tables as load_tables gives them: with the register's gap
    tables = vt.Tables(
        **{
            **simulated.__dict__,
            "source": {vt.WITHOUT_STOP_ROWS: vt.analyzed_without_rows(simulated.stops)},
        }
    )
    monkeypatch.setattr(vt, "load_tables", lambda: tables)
    plan = rs.read_plan(_plan(tmp_path))
    assert plan.source[vt.WITHOUT_STOP_ROWS] == {"sessions": ["/".join(absent)], "n": 1}
    assert plan.sessions == {
        "chimi": [list(KEYS[0]), list(KEYS[1])],
        "j16": [list(KEYS[2]), list(KEYS[3])],
    }
    out = capsys.readouterr().out
    assert f"{vt.WITHOUT_STOP_ROWS}: 1 epochs the register analyzes" in out
    assert "/".join(absent) in out


def test_the_real_response_needs_the_second_flag(simulated, tmp_path):
    with pytest.raises(SystemExit, match="allow-real-response"):
        _plan(tmp_path, response="real")
    run_dir = _plan(tmp_path, sp.ALLOW_REAL, response="real")
    assert run_dir.name == "t__response-real"
    assert _plan(tmp_path, sp.ALLOW_REAL, response="real") == run_dir  # the same plan
    with pytest.raises(SystemExit, match="another plan"):
        _plan(tmp_path, sp.ALLOW_REAL, response="real", models=("B0",))
    with pytest.raises(SystemExit, match="allow-real-response"):
        fit_script.main(["cohort", "--run-dir", str(run_dir)])
    with pytest.raises(SystemExit, match="allow-real-response"):
        launch.main(["--run-dir", str(run_dir), "--stages", "cohort"])


def test_the_stored_durations_are_of_the_events_the_run_analyzes(simulated, tmp_path):
    """The real response's cohort stage stores the durations of the events
    the run analyzes: under a cap of 5 s, those that start no later than 5 s
    after their visit's first poke-in (``event_rule_drop.event_durations``
    with the run's cap and active exclusions)."""
    from continuum_swr_replay.analysis.replay_models.rate import (
        event_rule_drop as erd,
    )

    run_dir = _plan(
        tmp_path,
        sp.ALLOW_REAL,
        "--kinds",
        "swr",
        "--fit-by",
        "animal",
        "--visit-time-cap-s",
        "5",
        response="real",
        models=("B0",),
    )
    fit_script.main(["cohort", "--run-dir", str(run_dir), "--allow-real-response"])
    stored = rate_io.read_cohort(sp.cohort_path(run_dir, "j16", "swr"))
    for key, durations in stored["durations"].items():
        events = simulated.events[key]
        run = erd.event_durations(events, "SWR", cap_s=5.0, active_exclusions=None)
        default = erd.event_durations(events, "SWR", cap_s=60.0, active_exclusions=None)
        assert len(run) < len(default)
        np.testing.assert_array_equal(np.sort(durations), np.sort(run))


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
    truth = pd.read_parquet(sp.truth_path(run_dir, "j16"))
    assert set(truth["response"]) == {"simulated:nothing_planted:3"}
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
    stored = pd.read_parquet(
        sp.truth_path(run_dir, "j16").with_suffix(".events.parquet")
    )
    events = {
        tuple(name.split("/")): frame.droplevel(rate_family.SESSION_LEVEL)
        for name, frame in stored.groupby(level=rate_family.SESSION_LEVEL, sort=False)
    }
    kind_rows = rate_io.read_cohort(sp.cohort_path(run_dir, "j16", "kind"))["cohort"]
    drawn_starts = {}
    for kind, flag in (("swr", True), ("no_swr", False)):
        stored = rate_io.read_cohort(sp.cohort_path(run_dir, "j16", kind))
        for key, rows in stored["cohort"].items():
            table = sr.table_events(events[key])
            drawn = table[table["is_swr"] == flag]
            real = simulated.events[key]
            real = real[real["is_swr"] == flag]
            counts = rows.counts
            # the stored counts are those of the draw, not of the tables
            assert counts["events_selected"] + counts["starts_not_at_risk"] == len(
                drawn
            )
            assert rows.rows[rate_models.RESPONSE].sum() == counts["events_selected"]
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
        truth = pd.read_parquet(sp.truth_path(run_dir, "j16"))
        truths[scenario] = truth[truth["reading"] == "drift_curves"]["truth"]
    assert (truths["nothing_planted"] == 0).all()
    assert truths["alone_drift"].abs().max() > 0.1
    # the draws differ (that the data carry the planted effect is tested
    # with a large draw: test_simulation)
    counts = [
        sum(
            c.counts["events_selected"]
            for c in rate_io.read_cohort(sp.cohort_path(r, "j16", "swr"))[
                "cohort"
            ].values()
        )
        for r in runs.values()
    ]
    assert counts[0] != counts[1]
    # the truth is built on the at-risk bins rebuilt from the draw, not on the
    # bins before any event: the drift is centered on the stored rows
    run_dir = runs["alone_drift"]
    truth = pd.read_parquet(sp.truth_path(run_dir, "j16"))
    drift = truth[
        (truth["reading"] == "drift_curves")
        & (truth["kind"] == "SWR")
        & (truth["fit_by"] == "animal")
    ]
    stored = rate_io.read_cohort(sp.cohort_path(run_dir, "j16", "swr"))["cohort"]
    effect = sr.EFFECTS[rate_models.DRIFT_KEY]

    def centered(trials):
        return effect(drift["point"].to_numpy()) - effect(trials).mean()

    drawn_trials = np.concatenate(
        [c.rows[rate_models.TRIAL].to_numpy() for c in stored.values()]
    )
    np.testing.assert_allclose(
        drift["truth"], centered(drawn_trials), rtol=0, atol=1e-13
    )
    free_trials = np.concatenate(
        [
            vc.cohort_rows(
                *(simulated.stops[k], simulated.events[k].iloc[:0]),
                simulated.experiences_of(k),
                kind="SWR",
                excluded_intervals=simulated.excluded.get(k),
            )
            .rows[rate_models.TRIAL]
            .to_numpy()
            for k in stored
        ]
    )
    assert len(free_trials) > len(drawn_trials)
    assert np.abs(drift["truth"].to_numpy() - centered(free_trials)).max() > 1e-12


def test_the_day_fits_hold_the_penalties_of_the_animal_fit_of_the_run(
    simulated, tmp_path
):
    run_dir = _plan(
        tmp_path, "--kinds", "swr", "kind", "--fit-by", "animal", "day", models=("B2",)
    )
    fit_script.main(["cohort", "--run-dir", str(run_dir)])
    fit_script.main(["fit", "--run-dir", str(run_dir)])
    for kind in ("swr", "kind"):
        for animal in ("chimi", "j16"):
            cohort = rate_io.read_cohort(sp.cohort_path(run_dir, animal, kind))
            stored = rate_io.load_fit(
                sp.fit_path(run_dir, animal, kind, "B2", "animal"), cohort["cohort"]
            )
            day = rate_io.load_fit(
                sp.fit_path(run_dir, animal, kind, "B2", "day"), cohort["cohort"]
            )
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
                    # held from this animal's fit: no REML search in the day
                    entry = unit.log_penalty[curve]
                    assert entry["set"] == "held from the animal's fit"
                    assert entry["log_penalty"] == value
                assert not any(e["set"] == "reml" for e in unit.log_penalty.values())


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
    influence = pd.read_parquet(
        run_dir / "checks" / "summary" / "visit_influence.parquet"
    )
    assert set(influence["animal"]) == {"chimi", "j16"}
    assert set(influence["model"]) == {"B0", "B1"} and not influence["partial"].any()


def test_the_launcher_prints_its_workers_and_starts_nothing_without_go(
    simulated, tmp_path, capsys, monkeypatch
):
    run_dir = _plan(tmp_path, "--kinds", "swr", "--fit-by", "animal", models=("B0",))
    started = []
    monkeypatch.setattr(launch.subprocess, "run", lambda *a, **k: started.append(a))
    # a machine of 32 cores, whatever cores the test process is given
    monkeypatch.setattr(launch.os, "sched_getaffinity", lambda pid: set(range(32)))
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
    commands = launch.worker_commands(args, rs.read_plan(run_dir), "fit", "")
    assert len(commands) == 2
    assert "--gpu 2" in commands[0] and "--gpu 5" in commands[1]
    assert all("XLA_PYTHON_CLIENT_PREALLOCATE=false" in c for c in commands)
    assert all("env -u JAX_PLATFORMS" in c for c in commands)
    assert all("--workers-per-gpu" not in c and "ALLOCATOR" not in c for c in commands)
    assert all("--collinearity measure" in c for c in commands)
    args = launch.parser().parse_args(
        ["--run-dir", str(run_dir), "--stages", "fit", "--collinearity", "skip"]
    )
    assert all(
        "--collinearity skip" in c
        for c in launch.worker_commands(args, rs.read_plan(run_dir), "fit", "")
    )
    assert all(
        "--collinearity" not in c
        for c in launch.worker_commands(args, rs.read_plan(run_dir), "read", "")
    )


def test_the_launcher_passes_a_held_out_setting_only_when_given(simulated, tmp_path):
    """A held-out worker gets --n-folds, --block-visits, --penalties and
    --models only when given to the launcher (else the stage script's default
    holds), and the launcher's settings tag is the one the worker computes
    from the options it gets."""
    run_dir = _plan(tmp_path, "--kinds", "swr", "--fit-by", "animal", models=("B0",))

    def worker(*given):
        args = launch.parser().parse_args(
            ["--run-dir", str(run_dir), "--stages", "heldout", *given]
        )
        args.started = "2026-01-01T00:00:00+00:00"
        tag = launch.stage_tag(args, "rate", "heldout")
        command = launch.worker_commands(args, rs.read_plan(run_dir), "heldout", tag)[0]
        words = command.split(" > ")[0].split()
        parser = rs.command_parser("t", assess.STAGES)
        parsed = parser.parse_args(words[words.index("heldout") :])
        return command, tag, rs.heldout_settings(parsed, "rate")[2]

    command, tag, computed = worker()
    assert not {"--n-folds", "--block-visits", "--penalties", "--models"} & set(
        command.split()
    )
    # the default penalties: chosen again in each fold (the lead's C13)
    assert tag == computed == rs.heldout_tag(5, 5, "reml", None)
    command, tag, computed = worker(
        "--penalties", "held", "--block-visits", "none", "--models", "B0", "B1"
    )
    assert "--penalties held" in command and "--block-visits none" in command
    assert "--n-folds" not in command
    assert tag == computed == rs.heldout_tag(5, None, "held", ["B0", "B1"])


def _launch(run_dir, *extra):
    return [
        "--run-dir",
        str(run_dir),
        "--stages",
        "fit",
        "--cores-per-worker",
        "4",
        "--first-core",
        "8",
        *extra,
    ]


def _cards(monkeypatch, used_mib: dict[int, int]):
    from continuum_swr_replay.runs import device

    lines = "\n".join(
        f"{i}, {used}, 81920, 0, GPU-{i}, A100" for i, used in used_mib.items()
    )
    monkeypatch.setattr(device, "query_gpus", lambda: device.parse_gpu_query(lines))
    monkeypatch.setattr(launch, "_card_users", lambda uuid: f"the users of {uuid}")


def test_the_launcher_shares_a_card_among_its_workers(
    simulated, tmp_path, capsys, monkeypatch
):
    """With --workers-per-gpu N each card gets N workers, each on its own
    cores and claiming one slot of the card; above two the workers use the
    platform allocator; the card must have room for N workers; more than 4,
    or a card listed twice, are refused. Nothing is started without --go."""
    run_dir = _plan(tmp_path, "--kinds", "swr", "--fit-by", "animal", models=("B0",))
    monkeypatch.setattr(launch.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(launch.os, "sched_getaffinity", lambda pid: set(range(64)))
    _cards(monkeypatch, {2: 1300, 5: 1300})
    args = launch.parser().parse_args(_launch(run_dir, "--gpus", "2", "5"))
    args.workers_per_gpu = 4
    commands = launch.worker_commands(args, rs.read_plan(run_dir), "fit", "")
    assert len(commands) == 8
    assert [c.count("--gpu 2 ") for c in commands] == [1] * 4 + [0] * 4
    assert all("--gpu 5 " in c for c in commands[4:])
    cores = [c.split()[2] for c in commands]
    assert cores == [f"{8 + 4 * k}-{11 + 4 * k}" for k in range(8)]
    assert all("--workers-per-gpu 4" in c for c in commands)
    assert all("XLA_PYTHON_CLIENT_ALLOCATOR=platform" in c for c in commands)
    args.workers_per_gpu = 2
    two = launch.worker_commands(args, rs.read_plan(run_dir), "fit", "")
    assert len(two) == 4 and all("--workers-per-gpu 2" in c for c in two)
    assert all("ALLOCATOR" not in c for c in two)
    assert launch.room_needed(args) == 2 * launch.GIB_PER_WORKER["default"]
    args.workers_per_gpu = 3
    assert launch.room_needed(args) == 3 * launch.GIB_PER_WORKER["platform"]
    args.gib_per_worker = 20.0
    assert launch.room_needed(args) == 60.0
    # the dry run prints the plan: 8 workers on 2 cards
    launch.main(_launch(run_dir, "--gpus", "2", "5", "--workers-per-gpu", "4"))
    out = capsys.readouterr().out
    assert "8 workers on gpu [2, 5]" in out and "not started" in out
    assert out.count("XLA_PYTHON_CLIENT_ALLOCATOR=platform") == 8
    for bad, message in (
        (["--gpus", "2", "--workers-per-gpu", "5"], "must be 1 to 4"),
        (["--gpus", "2", "--workers-per-gpu", "0"], "must be 1 to 4"),
        (["--gpus", "2", "2", "--workers-per-gpu", "2"], "listed twice"),
        (["--workers-per-gpu", "2"], "is for --gpus"),
    ):
        with pytest.raises(SystemExit, match=message):
            launch.main(_launch(run_dir, *bad))


def test_the_launcher_refuses_a_card_without_room_for_its_workers(
    simulated, tmp_path, monkeypatch
):
    """A card is refused when it lacks room for N workers by the budget of
    their allocator, naming the card and what uses it; one worker needs
    --min-free-gib, as before."""
    run_dir = _plan(tmp_path, "--kinds", "swr", "--fit-by", "animal", models=("B0",))
    monkeypatch.setattr(launch.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(launch.os, "sched_getaffinity", lambda pid: set(range(64)))
    _cards(monkeypatch, {3: 20000})  # about 60 GiB free
    launch.main(_launch(run_dir, "--gpus", "3"))  # one worker: room
    launch.main(_launch(run_dir, "--gpus", "3", "--workers-per-gpu", "4"))  # 44 GiB
    with pytest.raises(SystemExit, match=r"GPU 3 has 60\.5 GiB free .*for 2 workers"):
        launch.main(_launch(run_dir, "--gpus", "3", "--workers-per-gpu", "2"))
    with pytest.raises(SystemExit, match="On it: the users of GPU-3"):
        launch.main(
            _launch(run_dir, "--gpus", "3", "--workers-per-gpu", "4")
            + ["--gib-per-worker", "20"]
        )


def test_the_fit_stage_can_skip_the_collinearity_record(simulated, tmp_path):
    """``fit --collinearity skip``: each record's collinearity says it was not
    computed, the status (``options``) and the provenance say so, and every
    other field of the stored fit equals the fit with the record, to the bit.
    A run of the real response refuses it."""
    import dataclasses
    import pickle

    from continuum_swr_replay.analysis.regression.collinearity import NOT_ASKED

    stored = {}
    for choice in ("measure", "skip"):
        root = tmp_path / choice
        run_dir = _plan(
            root, "--kinds", "swr", "--fit-by", "animal", "day", "--models", "B2"
        )
        fit_script.main(["cohort", "--run-dir", str(run_dir)])
        rs._COHORT.clear()
        rate_family._DESIGNS.clear()
        fit_script.main(["fit", "--run-dir", str(run_dir), "--collinearity", choice])
        status = _status(run_dir, "fit")
        assert all(s["options"] == {"collinearity": choice} for s in status.values())
        for fit_by in ("animal", "day"):
            path = sp.fit_path(run_dir, "chimi", "swr", "B2", fit_by)
            sidecar = json.loads(path.with_suffix(".provenance.json").read_text())
            assert sidecar["collinearity"] == choice
            stored[choice, fit_by] = rate_io.load_fit(
                path,
                rate_io.read_cohort(sp.cohort_path(run_dir, "chimi", "swr"))["cohort"],
            )
    for fit_by in ("animal", "day"):
        full, bare = stored["measure", fit_by], stored["skip", fit_by]
        for a, b in zip(full.records, bare.records, strict=True):
            assert a.collinearity
            assert all(e["not_measured"] == NOT_ASKED for e in b.collinearity.values())
            assert set(b.collinearity) == set(a.collinearity)
            rest = [f.name for f in dataclasses.fields(a) if f.name != "collinearity"]
            assert pickle.dumps([getattr(a, f) for f in rest]) == pickle.dumps(
                [getattr(b, f) for f in rest]
            )
    real = _plan(tmp_path / "real", sp.ALLOW_REAL, response="real", models=("B0",))
    with pytest.raises(SystemExit, match="collinearity skip is for synthetic"):
        fit_script.main(
            ["fit", "--run-dir", str(real), sp.ALLOW_REAL, "--collinearity", "skip"]
        )


# --- The value readings (D43) --------------------------------------------------------

#: The estimand id of the value slope in rewarded time.
VALUE_IN_REWARDED_TIME = "value_in_rewarded_time"
#: The three numbers of the value part on the value's scales (D43).
ON_VALUE_SCALES = (
    VALUE_IN_REWARDED_TIME,
    "value_in_unrewarded_time",
    "value_rewarded_less_unrewarded",
)


@pytest.fixture(scope="module")
def value_fits() -> tuple[dict[str, rate_fit.VisitRateFit], dict]:
    """Q-value and Q-surprise (on B4) fitted at the animal on three sessions
    with synthetic visit covariates, and the cohort rows (simulation)."""
    from tests.support._visit_rate_cohorts import ANIMAL, KEYS, planted_cohort

    cohort = planted_cohort(
        KEYS, n_visits=60, total=2000.0, seed=7, covariates={}, bin_s=0.1
    )
    fits = {
        model: rate_fit.fit_visit_rate(
            cohort, model=rate_models.on_b4(model), kind="SWR", settings=ANIMAL
        )
        for model in ("Q-value", "Q-surprise")
    }
    return fits, cohort


def test_the_stored_value_readings_keep_their_names_and_numbers(value_fits):
    """The stored values of Q-value and Q-surprise, but the value slope in
    rewarded time, are the readings of ``rew``, value and ``rew:value`` on
    each scale, each the coefficient of ``slope_readings`` on that scale
    (simulation)."""
    from continuum_swr_replay.analysis.replay_models.rate import (
        summaries as vst,
    )

    fits, cohort = value_fits
    for model, columns in (
        ("Q-value", (rate_models.REWARD, rate_models.VALUE)),
        (
            "Q-surprise",
            (rate_models.REWARD, rate_models.VALUE, rate_models.REW_X_VALUE),
        ),
    ):
        fit = fits[model]
        values = rate_family.reading_tables(fit, 0, cohort)["values"]
        old = values[
            ~values["estimand_id"].isin([*ON_VALUE_SCALES, vst.REWARD_AT_EVENT_TIMES])
        ]
        ids = {vst.REWARD_ESTIMAND if c == rate_models.REWARD else c for c in columns}
        assert list(old["estimand_id"].drop_duplicates()) == [
            e for e in vst.ESTIMANDS if e in ids
        ]
        assert len(old) == len(ids) * len(vst.SCALES)
        old = old.set_index(["estimand_id", "scale"])
        for column in columns:
            reading = rate_readings.slope_readings(fit, column).iloc[0]
            estimand = vst.REWARD_ESTIMAND if column == rate_models.REWARD else column
            for scale in vst.SCALES:
                row = old.loc[(estimand, scale)]
                if column == rate_models.REWARD and scale == "per_visit_sd":
                    assert np.isnan(row["estimate"])
                    continue
                np.testing.assert_allclose(
                    [row["estimate"], row["se"]],
                    [reading[scale], reading[f"se_{scale}"]],
                    rtol=1e-12,
                )


def test_the_value_slope_in_rewarded_time_is_stored_and_summarized(value_fits):
    """Q-surprise stores the three numbers of the value part (the value slope
    in rewarded time, in unrewarded time, their difference) on every scale
    and the summary over the animals reads them for each kind and their
    difference; Q-value, whose value slope is one slope for all time, stores
    none (simulation)."""
    from types import SimpleNamespace

    from continuum_swr_replay.analysis.replay_models.rate import (
        summaries as vst,
    )

    fits, cohort = value_fits
    stored = {
        model: rate_family.reading_tables(fit, 0, cohort)["values"]
        for model, fit in fits.items()
    }
    assert not set(ON_VALUE_SCALES) & set(stored["Q-value"]["estimand_id"])
    new = stored["Q-surprise"][
        stored["Q-surprise"]["estimand_id"].isin(ON_VALUE_SCALES)
    ]
    assert list(zip(new["estimand_id"], new["scale"], strict=True)) == [
        (e, s) for e in ON_VALUE_SCALES for s in vst.SCALES
    ]
    assert np.isfinite(new["estimate"]).all() and (new["why_no_value"] == "").all()
    values = stored["Q-surprise"]
    both = pd.concat([values, values.assign(kind="No SWR")], ignore_index=True)
    made, errors = rate_family.summaries(
        {"values": both}, SimpleNamespace(n_draws=20, seed=0)
    )
    assert not errors
    (name,) = [n for n in made if n.startswith("values__over_animals__")]
    summary = made[name]
    rows = summary[summary["estimand_id"].isin(ON_VALUE_SCALES)]
    assert len(rows) == len(ON_VALUE_SCALES) * len(vst.SCALES) * 3


def test_the_reward_at_the_events_times_is_stored_and_summarized(value_fits):
    """A model with the reward-effect curve stores the reward effect at the
    events' times on every scale, read from the cohort rows (no visit SD: a
    0/1 column, as rew), and the summary over the animals reads it for each
    kind and their difference (simulation)."""
    from types import SimpleNamespace

    from continuum_swr_replay.analysis.replay_models.rate import (
        summaries as vst,
    )

    fits, cohort = value_fits
    values = rate_family.reading_tables(fits["Q-value"], 0, cohort)["values"]
    read = values[values["estimand_id"] == vst.REWARD_AT_EVENT_TIMES]
    assert list(read["scale"]) == list(vst.SCALES)
    on_bins = read[read["scale"] != "per_visit_sd"]
    assert np.isfinite(on_bins["estimate"]).all()
    assert (on_bins["why_no_value"] == "").all()
    assert on_bins["estimate"].iloc[0] == on_bins["estimate"].iloc[1]
    per_visit = read[read["scale"] == "per_visit_sd"]
    assert per_visit["why_no_value"].str.startswith(rate_models.NO_VISIT_SD).all()
    both = pd.concat([values, values.assign(kind="No SWR")], ignore_index=True)
    made, errors = rate_family.summaries(
        {"values": both}, SimpleNamespace(n_draws=20, seed=0)
    )
    assert not errors
    (name,) = [n for n in made if n.startswith("values__over_animals__")]
    rows = made[name][made[name]["estimand_id"] == vst.REWARD_AT_EVENT_TIMES]
    assert len(rows) == len(vst.SCALES) * 3


# --- The well readings (D46) ---------------------------------------------------------


def test_the_well_readings_are_stored_and_summarized():
    """A model with the well term stores each well's level and the SD of the
    levels on every scale (no visit SD: a 0/1 column, as rew), and the
    summary over the animals reads them for each kind and their difference
    (simulation: the well on B4 at the animal)."""
    from types import SimpleNamespace

    from continuum_swr_replay.analysis.replay_models.rate import (
        summaries as vst,
    )
    from tests.support._visit_rate_cohorts import ANIMAL, KEYS, planted_cohort

    cohort = planted_cohort(KEYS, n_visits=60, total=1500.0, seed=9, bin_s=0.1)
    spec = rate_models.SeriesModel(
        "well on B4",
        "base",
        "Does the rate differ between the wells?",
        (*rate_models.MODELS["B4"].terms, rate_models.WELL_KEY),
        "B4",
    )
    fit = rate_fit.fit_visit_rate(cohort, model=spec, kind="SWR", settings=ANIMAL)
    values = rate_family.reading_tables(fit, 0, cohort)["values"]
    ids = [*vst.WELL_LEVEL_ESTIMANDS.values(), vst.WELL_SD, vst.WELL_SD_NOISE_FLOOR]
    wells = values[values["estimand_id"].isin(ids)]
    assert list(zip(wells["estimand_id"], wells["scale"], strict=True)) == [
        (e, s) for e in ids for s in vst.SCALES
    ]
    on_bins = wells[wells["scale"] != "per_visit_sd"]
    assert (
        np.isfinite(on_bins["estimate"]).all() and (on_bins["why_no_value"] == "").all()
    )
    per_visit = wells[wells["scale"] == "per_visit_sd"]
    assert per_visit["why_no_value"].str.startswith(rate_models.NO_VISIT_SD).all()
    both = pd.concat([values, values.assign(kind="No SWR")], ignore_index=True)
    made, errors = rate_family.summaries(
        {"values": both}, SimpleNamespace(n_draws=20, seed=0)
    )
    assert not errors
    (name,) = [n for n in made if n.startswith("values__over_animals__")]
    summary = made[name]
    rows = summary[summary["estimand_id"].isin(ids)]
    assert len(rows) == len(ids) * len(vst.SCALES) * 3
