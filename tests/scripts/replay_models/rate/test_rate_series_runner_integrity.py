"""The rate series runner's integrity: a piece reads only sources that are
finished and unchanged, a rerun removes its old outputs, a summary reads every
planned piece, a run names the code it ran, the inputs and the device are the
ones asked for, and every table says what it is. The tables are simulated
sessions (``tests/support``), so every fitted number is a simulation number."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess

import pandas as pd
import pytest

from continuum_swr_replay import session_cache
from continuum_swr_replay.analysis.event_definition.analysis_rules import (
    analysis_rules,
)
from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    stamp_table_rules,
)
from continuum_swr_replay.analysis.replay_models import series_runner as rs
from continuum_swr_replay.analysis.replay_models import visit_tables as vt
from continuum_swr_replay.analysis.replay_models.rate import (
    comparison as rsc,
)
from continuum_swr_replay.runs import series_pieces as sp
from scripts.replay_models import launch_series as launch
from scripts.replay_models.rate import assess_rate_series as assess
from scripts.replay_models.rate import fit_rate_series as fit_script
from scripts.replay_models.rate import read_rate_series as read_script
from tests.scripts.replay_models.rate.conftest import COMMIT, _plan, _status

ONE = ("--kinds", "swr")


def _run(run_dir, *stages):
    for stage in stages:
        script = fit_script if stage in ("cohort", "fit") else read_script
        try:
            script.main([stage, "--run-dir", str(run_dir)])
        except SystemExit as error:  # a stage with a failed piece exits 1
            assert error.code == 1


# --- H2: stale sources ------------------------------------------------------------


def test_a_failed_rerun_removes_its_old_outputs_and_a_reader_refuses_it(
    simulated, tmp_path, monkeypatch
):
    run_dir = _plan(tmp_path, *ONE, "--fit-by", "animal", "day", models=("B0",))
    _run(run_dir, "cohort", "fit", "read")
    day = sp.fit_path(run_dir, "chimi", "swr", "B0", "day")
    assert day.exists()
    # the fit's parts as its header names them, the records among them: each
    # exists now, so their absence below is the rerun's removal
    parts = [
        day.with_name(e["file"]) for e in json.loads(day.read_text())["parts"].values()
    ]
    records = sp.part_path(day, "records.jsonl")
    assert records in parts and all(p.exists() for p in parts)
    real_fit = rs.FAMILIES["rate"].fit

    def day_fails(cohort, piece, settings, *rest):
        if settings.fit_by == "day":
            raise RuntimeError("the day fit failed")
        return real_fit(cohort, piece, settings, *rest)

    monkeypatch.setitem(
        rs.FAMILIES, "rate", dataclasses.replace(rs.FAMILIES["rate"], fit=day_fails)
    )
    with pytest.raises(SystemExit):
        fit_script.main(["fit", "--run-dir", str(run_dir), "--overwrite"])
    assert not day.exists()  # the old day fit is gone, not left to be read
    assert not any(p.exists() for p in parts)  # its records and other parts too
    status = _status(run_dir, "read")
    with pytest.raises(SystemExit):
        read_script.main(["read", "--run-dir", str(run_dir), "--overwrite"])
    status = _status(run_dir, "read")
    for fit_by in ("animal", "day"):
        failed = status[f"chimi__swr__B0__{fit_by}"]
        assert failed["status"] == "failed"
        assert "chimi__swr__B0" in failed["error"]


def test_a_reader_refuses_a_source_changed_or_finished_after_it_started(
    simulated, tmp_path
):
    run_dir = _plan(tmp_path, *ONE, "--fit-by", "animal", models=("B0",))
    _run(run_dir, "cohort", "fit")
    path = sp.fit_path(run_dir, "j16", "swr", "B0", "animal")
    path.write_bytes(path.read_bytes() + b"\0")  # not the file the fit wrote
    with pytest.raises(SystemExit):
        read_script.main(["read", "--run-dir", str(run_dir)])
    status = _status(run_dir, "read")
    assert status["chimi__swr__B0__animal"]["status"] == "ok"
    assert "not the file" in status["j16__swr__B0__animal"]["error"]
    source = sp.Piece("fit", "chimi", "swr", "B0")
    record = json.loads(sp.status_path(run_dir, source).read_text())
    with pytest.raises(sp.SourceNotReady, match="chimi__swr__B0"):
        sp.require_source(
            run_dir,
            source,
            sp.fit_path(run_dir, "chimi", "swr", "B0", "animal"),
            started="1970-01-01T00:00:00+00:00",
        )
    sp.require_source(
        run_dir,
        source,
        sp.fit_path(run_dir, "chimi", "swr", "B0", "animal"),
        started=record["finished"],
    )


def test_every_output_is_recorded_with_its_size_and_digest(simulated, tmp_path):
    run_dir = _plan(tmp_path, *ONE, "--fit-by", "animal", models=("B0",))
    _run(run_dir, "cohort", "fit")
    (status,) = [s for n, s in _status(run_dir, "fit").items() if n.startswith("chimi")]
    (output,) = [o for o in status["outputs"] if o["path"].endswith(".fit.json")]
    path = sp.fit_path(run_dir, "chimi", "swr", "B0", "animal")
    assert output["path"] == str(path) and output["bytes"] == path.stat().st_size
    assert output["sha256"] == rs.sha256_file(path)


# --- M1: complete summaries -----------------------------------------------------------


def test_a_summary_refuses_a_missing_piece_unless_partial_is_asked(simulated, tmp_path):
    run_dir = _plan(tmp_path, *ONE, models=("B1",))
    _run(run_dir, "cohort", "fit")
    read_script.main(
        [
            "read",
            "--run-dir",
            str(run_dir),
            "--piece",
            "chimi__swr__B1__animal",
            "chimi__swr__B1__day",
        ]
    )
    read_script.main(["rates", "--run-dir", str(run_dir)])
    with pytest.raises(SystemExit):
        read_script.main(["summarize", "--run-dir", str(run_dir)])
    (status,) = _status(run_dir, "summarize").values()
    assert "j16__swr__B1__animal" in status["error"]
    read_script.main(
        ["summarize", "--run-dir", str(run_dir), "--allow-partial", "--overwrite"]
    )
    for name in ("units", "clock_curves__over_animals__animal"):
        table = pd.read_parquet(run_dir / "summaries" / f"{name}.parquet")
        assert table["partial"].all()
        assert set(table["animals_planned"]) == {"chimi,j16"}
        assert set(table["animals_read"]) == {"chimi"}
    sidecar = json.loads((run_dir / "summaries" / "units.provenance.json").read_text())
    assert sidecar["partial"] is True and sidecar["pieces_not_read"]


def test_a_stage_with_a_failed_piece_exits_with_an_error_and_the_driver_stops(
    simulated, tmp_path
):
    run_dir = _plan(tmp_path, *ONE, "--fit-by", "animal", models=("Q-value",))
    fit_script.main(["cohort", "--run-dir", str(run_dir)])
    with pytest.raises(SystemExit) as error:
        fit_script.main(["fit", "--run-dir", str(run_dir)])
    assert error.value.code == 1
    args = launch.parser().parse_args(
        ["--run-dir", str(run_dir), "--stages", "cohort", "fit"]
    )
    args.started = "2026-01-01T00:00:00+00:00"
    script = launch.driver(args, rs.read_plan(run_dir))
    assert 'wait "$pid" || failed=1' in script
    assert script.count("exit 1") == 2


def test_the_driver_gives_the_workers_the_launchers_data_root(
    simulated, tmp_path, monkeypatch
):
    """A tmux session has its server's environment: without the line the
    workers would read the tables of another data root."""
    run_dir = _plan(tmp_path, *ONE, "--fit-by", "animal", models=("Q-value",))
    args = launch.parser().parse_args(["--run-dir", str(run_dir), "--stages", "cohort"])
    args.started = "2026-01-01T00:00:00+00:00"
    plan = rs.read_plan(run_dir)
    monkeypatch.setenv("CSR_PROCESSED_DATA_DIR", str(tmp_path / "a root"))
    script = launch.driver(args, plan)
    assert f"export CSR_PROCESSED_DATA_DIR='{tmp_path / 'a root'}'" in script
    monkeypatch.delenv("CSR_PROCESSED_DATA_DIR")
    assert "unset CSR_PROCESSED_DATA_DIR" in launch.driver(args, plan)


# --- M2: the code a run ran ---------------------------------------------------------


def test_the_plan_and_every_piece_record_the_code_and_the_manifest_lists_it(
    simulated, tmp_path
):
    run_dir = _plan(tmp_path, *ONE, "--fit-by", "animal", models=("B0",))
    assert rs.read_plan(run_dir).code == {"commit": COMMIT, "dirty": False}
    _run(run_dir, "cohort")
    status = _status(run_dir, "cohort")["chimi"]
    assert status["code"] == {"commit": COMMIT, "dirty": False}
    assert (
        status["commit"] == COMMIT
        and status["response"] == "simulated:nothing_planted:3"
    )
    assert rs.manifest(run_dir)["code"] == [{"commit": COMMIT, "dirty": False}]


def test_a_real_run_refuses_a_dirty_tree_or_another_commit(
    simulated, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(rs, "code_state", lambda: {"commit": COMMIT, "dirty": True})
    with pytest.raises(SystemExit, match="dirty"):
        _plan(tmp_path, sp.ALLOW_REAL, response="real")
    synthetic = _plan(tmp_path, *ONE, models=("B0",))
    assert "warning" in capsys.readouterr().err
    assert rs.read_plan(synthetic).code["dirty"] is True
    monkeypatch.setattr(rs, "code_state", lambda: {"commit": COMMIT, "dirty": False})
    run_dir = _plan(tmp_path, sp.ALLOW_REAL, response="real")
    monkeypatch.setattr(rs, "code_state", lambda: {"commit": "f" * 40, "dirty": False})
    with pytest.raises(SystemExit, match="commit"):
        fit_script.main(["cohort", "--run-dir", str(run_dir), sp.ALLOW_REAL])


def test_a_real_run_s_stored_fits_may_be_read_at_a_later_clean_commit(
    simulated, tmp_path, monkeypatch, capsys
):
    """The stages that only read what a run stored (the readings, the observed
    tables, the summaries, the checks) run at a later clean commit, said on
    stderr; the stages that make the fits, and any stage on a dirty tree, do
    not (the lead, 2026-12-03: a new reading must not force a refit of a
    draft)."""
    monkeypatch.setattr(rs, "code_state", lambda: {"commit": COMMIT, "dirty": False})
    plan = rs.read_plan(_plan(tmp_path, sp.ALLOW_REAL, response="real"))
    later = {"commit": "f" * 40, "dirty": False}
    for stage in sp.STAGES_OF_STORED_OUTPUTS:
        rs.require_code(plan, later, stage)
        assert "not the plan's" in capsys.readouterr().err
    assert set(sp.STAGES_OF_STORED_OUTPUTS) == {
        "read", "plain", "rates", "summarize", "checks", "checks_summary",
        "heldout_summary"
    }  # fmt: skip
    for stage in ("cohort", "fit", "heldout", None):
        with pytest.raises(SystemExit, match="commit"):
            rs.require_code(plan, later, stage)
    with pytest.raises(SystemExit, match="dirty"):
        rs.require_code(plan, {"commit": "f" * 40, "dirty": True}, "read")


def test_untracked_files_under_src_or_scripts_make_the_tree_dirty(tmp_path):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "a.py").write_text("")
    git("add", "a.py")
    git("commit", "-q", "-m", "a")
    assert sp.code_state(tmp_path)["dirty"] is False
    (tmp_path / "notes.txt").write_text("")
    assert sp.code_state(tmp_path)["dirty"] is False
    (tmp_path / "scripts" / "new.py").write_text("")
    assert sp.code_state(tmp_path)["dirty"] is True


# --- M3: the inputs a cohort piece reads ---------------------------------------------------


def test_a_cohort_piece_refuses_inputs_changed_since_the_plan(
    simulated, tmp_path, monkeypatch
):
    table = tmp_path / "stop_table.parquet"
    _stop_table(table, session_cache.VISIT_END, value=2.0)
    tables = vt.Tables(
        **{
            **simulated.__dict__,
            "inputs": {"stop_table": table},
            "source": {"session_cache": {"digest": "one"}},
        }
    )
    monkeypatch.setattr(vt, "load_tables", lambda: tables)
    run_dir = _plan(tmp_path, *ONE, "--fit-by", "animal", models=("B0",))
    plan = rs.read_plan(run_dir)
    assert plan.inputs["stop_table"]["sha256"] == rs.sha256_file(table)
    _stop_table(table, session_cache.VISIT_END, value=3.0)
    with pytest.raises(SystemExit):
        fit_script.main(["cohort", "--run-dir", str(run_dir)])
    assert all("stop_table" in s["error"] for s in _status(run_dir, "cohort").values())
    _stop_table(table, session_cache.VISIT_END, value=2.0)
    if rs.sha256_file(table) != plan.inputs["stop_table"]["sha256"]:
        pytest.skip("parquet bytes not reproducible")
    tables.source = {"session_cache": {"digest": "two"}}
    with pytest.raises(SystemExit):
        fit_script.main(["cohort", "--run-dir", str(run_dir)])
    assert all(
        "session_cache" in s["error"] for s in _status(run_dir, "cohort").values()
    )


def test_the_provenance_records_the_input_hashes_and_the_commit(
    simulated, tmp_path, monkeypatch
):
    table = tmp_path / "stop_table.parquet"
    _stop_table(table, session_cache.VISIT_END, value=2.0)
    tables = vt.Tables(**{**simulated.__dict__, "inputs": {"stop_table": table}})
    monkeypatch.setattr(vt, "load_tables", lambda: tables)
    run_dir = _plan(tmp_path, *ONE, "--fit-by", "animal", models=("B0",))
    _run(run_dir, "cohort", "fit")
    sidecars = list((run_dir / "fits").glob("*.provenance.json"))
    assert sidecars
    for sidecar in sidecars:
        record = json.loads(sidecar.read_text())
        assert record["inputs"]["stop_table"]["sha256"] == rs.sha256_file(table)
        assert record["code"] == {"commit": COMMIT, "dirty": False}


# --- M4: the device ------------------------------------------------------------------------


def test_the_cpu_is_set_without_condition_and_checked(monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cuda")
    record = sp.setup_device("cpu", None, 0.5)
    assert os.environ["JAX_PLATFORMS"] == "cpu"
    assert record["backend"] == "cpu" and "cpu" in record["jax_device"].lower()
    import jax

    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    with pytest.raises(SystemExit, match="backend"):
        sp.setup_device("cpu", None, 0.5)


# --- Low ---------------------------------------------------------------------------------------


def test_a_piece_finished_by_another_worker_just_before_the_claim_is_skipped(
    simulated, tmp_path, monkeypatch
):
    run_dir = _plan(tmp_path, *ONE, "--fit-by", "animal", models=("B0",))
    claim = sp._claim

    def finished_meanwhile(run_dir_, piece, tag):
        path = sp.status_path(run_dir_, piece, tag)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"status": "ok", "finished": "9999"}))
        return claim(run_dir_, piece, tag)

    monkeypatch.setattr(sp, "_claim", finished_meanwhile)
    ran = []
    counts = rs.run_stage(
        run_dir, "cohort", lambda plan, piece: ran.append(piece) or []
    )
    assert not ran and counts["skipped"] == 2


def test_clear_claims_can_keep_the_claims_of_live_processes(simulated, tmp_path):
    run_dir = _plan(tmp_path, *ONE, "--fit-by", "animal", models=("B0",))
    host = os.uname().nodename
    live, dead, other = (
        sp.claim_path(run_dir, sp.Piece("fit", a, "swr", "B0"))
        for a in ("chimi", "j16", "peanut")
    )
    live.parent.mkdir(parents=True)
    live.write_text(f"{host} {os.getpid()}\n")
    dead.write_text(f"{host} 999999999\n")
    other.write_text(f"another-host {os.getpid()}\n")
    sp.clear_claims(run_dir, "fit", stale_only=True)
    assert live.exists() and other.exists() and not dead.exists()
    sp.clear_claims(run_dir, "fit")
    assert not live.exists()


def test_the_rates_follow_the_units_of_the_plan(simulated, tmp_path):
    run_dir = _plan(tmp_path, *ONE, "--fit-by", "animal", models=("B0",))
    _run(run_dir, "cohort", "rates")
    drop = pd.read_parquet(
        run_dir / "readings" / "chimi__swr" / "event_rule_drop.parquet"
    )
    assert set(drop["fit_by"]) == {"animal"}


def test_the_heldout_tag_names_the_models_in_any_order_and_by_default():
    one = rs.heldout_tag(5, 5, "held", ["B1", "B0"])
    assert one == rs.heldout_tag(5, 5, "held", ["B0", "B1"])
    default = rs.heldout_tag(5, 5, "held", None)
    assert "_models" in default and default != one
    assert default == rs.heldout_tag(
        5, 5, "held", sorted(m.name for m in rsc.compared_models())
    )


def test_the_heldout_stage_fits_every_model_of_every_gain_by_default(tmp_path):
    """With no --models the held-out stage scores every model a gain reads,
    the rival's and the group's included, and the summary then has every
    gain (it keeps the comparisons whose two models were scored)."""
    args = sp.stage_parser("t", assess.STAGES)
    rs.add_heldout_arguments(args)
    parsed = args.parse_args(["heldout", "--run-dir", str(tmp_path)])
    _, models, _ = rs.heldout_settings(parsed, "rate")
    needed = {m for c in rsc.COMPARISONS for m in (c.model, c.against)}
    assert needed <= set(models)
    assert {"B7 with the slow curves", "joint without the slow curves"} <= needed
    assert {"rival", "group"} <= {c.reading for c in rsc.COMPARISONS}
    for name in ("B7 with the slow curves", "joint without the slow curves"):
        assert name in {m.name for m in rsc.GROUP.values()}


def test_the_launcher_refuses_a_card_twice_and_cores_the_machine_lacks(
    simulated, tmp_path
):
    run_dir = _plan(tmp_path, *ONE, "--fit-by", "animal", models=("B0",))
    with pytest.raises(SystemExit, match="twice"):
        launch.main(["--run-dir", str(run_dir), "--stages", "fit", "--gpus", "2", "2"])
    n = len(os.sched_getaffinity(0))
    with pytest.raises(SystemExit, match="cores"):
        launch.main(
            [
                "--run-dir",
                str(run_dir),
                "--stages",
                "fit",
                "--workers",
                str(n),
                "--cores-per-worker",
                "2",
            ]
        )


def test_the_launcher_passes_the_real_flag_only_when_given(simulated, tmp_path):
    run_dir = _plan(tmp_path, *ONE, "--fit-by", "animal", models=("B0",))
    for given in ([], [sp.ALLOW_REAL]):
        args = launch.parser().parse_args(
            ["--run-dir", str(run_dir), "--stages", "fit", *given]
        )
        args.started = "2026-01-01T00:00:00+00:00"
        (command, *_) = launch.worker_commands(args, rs.read_plan(run_dir), "fit", "")
        assert (sp.ALLOW_REAL in command) == bool(given)


def test_every_reading_and_summary_table_says_its_response_and_run(simulated, tmp_path):
    run_dir = _plan(tmp_path, *ONE, models=("B0",))
    _run(run_dir, "cohort", "fit", "read", "rates", "summarize")
    tables = list((run_dir / "readings").glob("*/*.parquet")) + list(
        (run_dir / "summaries").glob("*.parquet")
    )
    assert tables
    for path in tables:
        table = pd.read_parquet(path)
        assert {"response", "run_id"} <= set(table.columns), path
        if len(table):
            assert set(table["response"]) == {"simulated:nothing_planted:3"}, path
            assert set(table["run_id"]) == {"t"}, path


# --- The input check: a stage that reads tables only checks their bytes -------------


def _stop_table(path, visit_end=None, value=1.0):
    """A stop table at ``path``, stamped with ``visit_end`` (None: no stamp)."""
    from continuum_swr_replay.tables.io import write_table

    frame = pd.DataFrame({"stop_start": [value]})
    if visit_end is not None:
        stamp_table_rules(frame, analysis_rules(selects=False, visit_end=visit_end))
    return write_table(frame, path)


def _plan_and_tables(tmp_path, cache_path="/a/checkout", visit_end=None):
    from types import SimpleNamespace

    from continuum_swr_replay.runs.io import sha256_file

    table = _stop_table(
        tmp_path / "stop_table.parquet",
        session_cache.VISIT_END if visit_end is None else visit_end,
    )
    plan = SimpleNamespace(
        source={"session_cache": {"path": "/a/checkout", "n_files": 3}},
        inputs={"stop_table": {"sha256": sha256_file(table)}},
        family="rate",
        settings={},
        rules=analysis_rules(),
    )
    tables = SimpleNamespace(
        source={"session_cache": {"path": cache_path, "n_files": 3}},
        inputs={"stop_table": table},
    )
    return plan, tables, table


def test_the_input_check_refuses_a_source_record_that_is_not_the_plans(tmp_path):
    plan, tables, _ = _plan_and_tables(tmp_path, cache_path="/another/checkout")
    with pytest.raises(ValueError, match="session_cache record has changed"):
        rs.check_inputs(plan, tables)


def test_a_stage_that_checks_the_tables_bytes_only_reads_from_another_checkout(
    tmp_path,
):
    """The content ``rates`` stage reads tables; it checks their bytes, as it did
    before it called ``check_inputs``, and not the source records (the session
    cache's record holds its checkout's path)."""
    plan, tables, table = _plan_and_tables(tmp_path, cache_path="/another/checkout")
    rs.check_inputs(plan, tables, sources=False)
    _stop_table(table, session_cache.VISIT_END, value=2.0)
    with pytest.raises(ValueError, match="stop_table .* has changed"):
        rs.check_inputs(plan, tables, sources=False)


@pytest.mark.parametrize("sources", [True, False])
def test_the_input_check_refuses_tables_built_under_other_rules(
    tmp_path, monkeypatch, sources
):
    """Tables whose record of the rules is not the code's are refused, naming
    them and the differing rule, whichever end the setting is (both
    directions), and a table without a record was made before the rules were
    recorded; every stage that checks its inputs refuses them, the
    tables-only check too."""
    from continuum_swr_replay.runs.io import sha256_file

    last, final = (
        session_cache.VISIT_END_LAST_NOSE_POKE,
        session_cache.VISIT_END_FINAL_BEAM_BREAK,
    )
    for setting, other in ((last, final), (final, last)):
        monkeypatch.setattr(session_cache, "VISIT_END", setting)
        plan, tables, _ = _plan_and_tables(tmp_path / setting, visit_end=setting)
        rs.check_inputs(plan, tables, sources=sources)
        plan, tables, _ = _plan_and_tables(tmp_path / other, visit_end=other)
        with pytest.raises(
            ValueError,
            match=f"stop_table.parquet was made under other rules than the "
            f"paper's: visit_end: '{other}', now '{setting}'",
        ):
            rs.check_inputs(plan, tables, sources=sources)

    monkeypatch.setattr(session_cache, "VISIT_END", last)
    plan, tables, table = _plan_and_tables(tmp_path / "unstamped", visit_end=last)
    _stop_table(table, None)
    plan.inputs["stop_table"]["sha256"] = sha256_file(table)
    with pytest.raises(ValueError, match="made before the rules were recorded"):
        rs.check_inputs(plan, tables, sources=sources)


def test_the_input_check_refuses_tables_labeled_by_another_intervals_run(
    tmp_path, monkeypatch
):
    """Tables whose record names another analysis-only intervals run than the
    pin are refused, naming them."""
    from continuum_swr_replay import pinned_runs
    from continuum_swr_replay.analysis.event_definition import analysis_rules as ar
    from continuum_swr_replay.runs.io import sha256_file
    from continuum_swr_replay.tables.io import write_table

    monkeypatch.setattr(ar, "intervals_run_staleness", lambda: None)
    monkeypatch.setattr(ar, "_pinned_intervals", lambda run: {})

    def stamped(folder, run):
        plan, tables, table = _plan_and_tables(folder)
        frame = pd.DataFrame({"stop_start": [1.0]})
        stamp_table_rules(frame, analysis_rules(selects=False, intervals_run=run))
        write_table(frame, table)
        plan.inputs["stop_table"]["sha256"] = sha256_file(table)
        return plan, tables

    for pin, run in ((None, "run_x"), ("run_y", "run_x"), ("run_y", None)):
        monkeypatch.setattr(pinned_runs, "ANALYSIS_ONLY_INTERVALS_RUN", pin)
        plan, tables = stamped(tmp_path / f"{pin}_{run}", run)
        with pytest.raises(
            ValueError,
            match=f"stop_table.parquet .*intervals_run: {run!r}, now {pin!r}",
        ):
            rs.check_inputs(plan, tables, sources=False)
        plan, tables = stamped(tmp_path / f"{pin}_{run}_same", pin)
        rs.check_inputs(plan, tables, sources=False)


def test_the_input_check_refuses_an_intervals_run_of_other_rules(tmp_path, monkeypatch):
    """A pinned analysis-only intervals run made under other rules than the
    code's makes no run: its intervals follow other rules (the plan's record
    names the run, and its check adds the run's own)."""
    from continuum_swr_replay import pinned_runs
    from continuum_swr_replay.analysis.event_definition import analysis_rules as ar

    monkeypatch.setattr(pinned_runs, "ANALYSIS_ONLY_INTERVALS_RUN", "run_old")
    monkeypatch.setattr(ar, "_pinned_intervals", lambda run: {})
    monkeypatch.setattr(ar, "intervals_run_staleness", lambda: None)
    plan, tables, _ = _plan_and_tables(tmp_path)
    plan.inputs, tables.inputs = {}, {}
    rs.check_inputs(plan, tables, sources=False)
    monkeypatch.setattr(
        ar,
        "intervals_run_staleness",
        lambda: "the analysis-only intervals run run_old was made with other rules",
    )
    with pytest.raises(ValueError, match="run_old was made with other rules"):
        rs.check_inputs(plan, tables, sources=False)


def test_a_plan_without_its_rules_or_of_other_rules_is_not_continued(
    tmp_path, monkeypatch
):
    """A plan written before the rules were recorded is refused; one whose
    rules are not its run's now (the code moved) is refused, naming the rule;
    one of a sensitivity run is continued under its own settings."""
    plan, tables, _ = _plan_and_tables(tmp_path)
    plan.inputs, tables.inputs = {}, {}
    plan.rules = {}
    with pytest.raises(ValueError, match="written before the rules were recorded"):
        rs.check_inputs(plan, tables, sources=False)
    plan.settings = {"visit_time_cap_s": 20.0, "arrival_range_s": 20.0}
    plan.rules = analysis_rules(plan.settings)
    rs.check_inputs(plan, tables, sources=False)
    monkeypatch.setattr(
        session_cache, "VISIT_END", session_cache.VISIT_END_FINAL_BEAM_BREAK
    )
    with pytest.raises(
        ValueError,
        match=r"the plan \(run.json\) was made under other rules than its run's: "
        "visit_end: 'last_nose_poke', now 'final_beam_break'",
    ):
        rs.check_inputs(plan, tables, sources=False)


# --- A fit records its cohort's visit rules, and is made only under them ----------


def test_a_cohort_of_other_rules_is_refused_by_the_heldout_folds(
    simulated, tmp_path, monkeypatch
):
    """The fold pieces of the held-out stage refuse it too. With the
    penalties chosen in each fold they read no stored fit, so no check of a
    fit against its cohort stands in for this one."""
    run_dir = _plan(tmp_path, "--kinds", "swr", "--fit-by", "animal", models=("B0",))
    fit_script.main(["cohort", "--run-dir", str(run_dir)])
    monkeypatch.setattr(
        session_cache, "VISIT_END", session_cache.VISIT_END_FINAL_BEAM_BREAK
    )
    plan = rs.read_plan(run_dir)
    args = argparse.Namespace(
        n_folds=2, block_visits=2, penalties="reml", models=["B0"]
    )
    piece = sp.Piece("heldout", "j16", "swr", None, "animal", 0)
    with pytest.raises(
        ValueError, match="the cohort was made under other rules than its run's"
    ):
        rs.heldout_piece(plan, piece, run_dir, args)


def test_a_cohort_of_other_rules_is_refused_at_the_fit_stage(
    simulated, tmp_path, monkeypatch
):
    """A cohort made under other rules than its run's now (the setting
    changed after the cohort stage) is refused at the fit stage, with the
    store's wording; under its own rules each fit's header records its
    cohort's rules."""
    run_dir = _plan(tmp_path, "--kinds", "swr", "--fit-by", "animal", models=("B0",))
    fit_script.main(["cohort", "--run-dir", str(run_dir)])
    monkeypatch.setattr(
        session_cache, "VISIT_END", session_cache.VISIT_END_FINAL_BEAM_BREAK
    )
    with pytest.raises(SystemExit):
        fit_script.main(["fit", "--run-dir", str(run_dir)])
    errors = [s["error"] for s in _status(run_dir, "fit").values()]
    assert errors and all(
        "the cohort was made under other rules than its run's: visit_end: "
        "'last_nose_poke', now 'final_beam_break'"
        in e
        and "a run is not continued under other rules than its own" in e
        for e in errors
    )
    assert not list((run_dir / "fits").glob(f"*{sp.FIT_HEADER}"))

    monkeypatch.setattr(
        session_cache, "VISIT_END", session_cache.VISIT_END_LAST_NOSE_POKE
    )
    fit_script.main(["fit", "--run-dir", str(run_dir), "--overwrite"])
    fits = sorted((run_dir / "fits").glob(f"*{sp.FIT_HEADER}"))
    assert fits
    for fit in fits:
        animal, kind = fit.name.split("__")[:2]
        cohort = json.loads(sp.cohort_path(run_dir, animal, kind).read_text())
        header = json.loads(fit.read_text())
        assert header["rules"] == cohort["rules"] == analysis_rules()
