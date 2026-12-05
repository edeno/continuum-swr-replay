"""The refit driver: its run list, what a selection adds, and how runs are scheduled."""

import json
import os
import sys

import pytest

from scripts.workflows import run_refits as rr


def test_every_dependency_is_a_run_listed_before_it():
    seen = set()
    for run in rr.RUNS:
        assert set(run.deps) <= seen, run.name
        seen.add(run.name)


def test_every_script_exists_and_names_are_unique():
    for run in rr.RUNS:
        assert (rr.REPO / run.argv[0]).is_file(), run.argv[0]
    assert len(rr.BY_NAME) == len(rr.RUNS)


def test_every_run_is_in_a_listed_group():
    assert {r.group for r in rr.RUNS} <= set(rr.GROUPS)


def test_no_dependents_selects_only_what_is_named():
    names = [r.name for r in rr.select(["tables.qvals"], False)]
    assert names == ["tables.qvals"]


def test_a_prefix_selects_every_run_under_it():
    names = {r.name for r in rr.select(["tables.contfrag"], False)}
    assert names == {f"tables.contfrag.{s}" for s in ("swr", "mua")}
    assert {r.group for r in rr.select(["tables"], False)} == {"tables"}


def test_a_prefix_must_end_at_a_dot():
    with pytest.raises(SystemExit):
        rr.select(["tables.contf"])


def test_the_environment_caps_threads_and_keeps_jax_on_cpu():
    env = rr.run_env(rr.Run("tables.t", ("t.py",), cores=4, threads=3))
    assert {env[v] for v in rr.THREAD_VARS} == {"3"}
    assert env["JAX_PLATFORMS"] == "cpu" and env["CUDA_VISIBLE_DEVICES"] == ""


def _py(code):
    return (sys.executable, "-c", code)


def _cpus(n):
    if not hasattr(os, "sched_getaffinity"):
        pytest.skip("CPU affinity (os.sched_getaffinity) exists only on Linux")
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < n:
        pytest.skip(f"needs {n} CPUs")
    return cpus[:n]


def test_a_failed_run_blocks_its_dependents_and_nothing_else(tmp_path):
    out = tmp_path / "threads.txt"
    write_threads = (
        f"import os; open({str(out)!r}, 'w').write(os.environ['OMP_NUM_THREADS'])"
    )
    runs = [
        rr.Run("tables.a", _py(write_threads), 1, threads=2),
        rr.Run("tables.b", _py("raise SystemExit(3)"), 1),
        rr.Run("tables.c", _py("pass"), 1, deps=("tables.b",)),
        # tables.z is not selected, so it is taken as done.
        rr.Run("tables.d", _py("pass"), 1, deps=("tables.a", "tables.z")),
        rr.Run("tables.e", _py("pass"), 1, deps=("tables.c",)),
    ]
    logs = tmp_path / "logs"
    codes = rr.schedule(runs, _cpus(2), log_dir=logs, prefix=[], poll_s=0.05)
    assert codes == {
        "tables.a": 0,
        "tables.b": 3,
        "tables.c": None,
        "tables.d": 0,
        "tables.e": None,
    }
    assert out.read_text() == "2"
    record = json.loads((logs / "tables.b.json").read_text())
    assert record["exit_code"] == 3 and record["argv"][-1] == "raise SystemExit(3)"
    assert record["group"] == rr.GROUPS["tables"]
    assert record["env"]["OMP_NUM_THREADS"] == "1"
    blocked = {n: json.loads((logs / f"tables.{n}.json").read_text()) for n in "ce"}
    assert blocked["c"]["status"] == "blocked" and blocked["c"]["blocked_by"] == [
        "tables.b"
    ]
    assert blocked["e"]["blocked_by"] == ["tables.c"]


def test_each_run_is_pinned_to_its_own_cpus(tmp_path):
    cpus = _cpus(3)
    show = "import os, time; print(sorted(os.sched_getaffinity(0))); time.sleep(0.3)"
    runs = [rr.Run("tables.a", _py(show), 2), rr.Run("tables.b", _py(show), 1)]
    logs = tmp_path / "logs"
    rr.schedule(runs, cpus, log_dir=logs, prefix=[], poll_s=0.02)
    a = json.loads((logs / "tables.a.log").read_text())
    b = json.loads((logs / "tables.b.log").read_text())
    assert len(a) == 2 and len(b) == 1 and not set(a) & set(b)
    assert set(a) | set(b) == set(cpus)


def test_runs_wait_for_cpus_and_a_run_larger_than_the_list_still_runs(tmp_path):
    stamp = "import time; print(time.time()); time.sleep(0.3); print(time.time())"
    runs = [rr.Run(f"tables.{i}", _py(stamp), 2) for i in ("a", "b")]
    runs.append(
        rr.Run("tables.c", _py("import os; print(len(os.sched_getaffinity(0)))"), 9)
    )
    logs = tmp_path / "logs"
    codes = rr.schedule(runs, _cpus(3), log_dir=logs, prefix=[], poll_s=0.02)
    assert codes == {"tables.a": 0, "tables.b": 0, "tables.c": 0}
    a_end = float((logs / "tables.a.log").read_text().split()[1])
    b_start = float((logs / "tables.b.log").read_text().split()[0])
    assert b_start >= a_end
    assert (logs / "tables.c.log").read_text().strip() == "3"


def test_only_artifacts_whose_sidecar_changed_are_checked(tmp_path):
    def fit(path, ext=".pkl"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix(ext).write_bytes(b"")
        path.with_suffix(".provenance.json").write_text("{}")

    fit(tmp_path / "models_dm" / "M0")  # untouched by the runs
    fit(tmp_path / "models" / "C1")  # rewritten by the runs
    before = rr.sidecar_times(tmp_path)
    os.utime(tmp_path / "models" / "C1.provenance.json", (1, 1))
    fit(tmp_path / "_backup_x" / "C1")  # backups are skipped
    fit(tmp_path / "stage6", ".parquet")  # new, at the root
    # A z-reference file sits beside its fit and has no sidecar of its own.
    fit(tmp_path / "models" / "K1")
    (tmp_path / "models" / "K1.z_reference.json").write_text("{}")
    found = rr.written_artifacts(tmp_path, before)
    assert sorted(p.relative_to(tmp_path).as_posix() for p in found) == [
        "models/C1.pkl",
        "models/K1.pkl",
        "stage6.parquet",
    ]


TABLE_RUNS = {
    "tables.stop_bootstrap": (),
    "tables.qvals": ("tables.stop_bootstrap",),
    "tables.replay_content": ("tables.qvals",),
    "tables.timebin": (),
    "tables.contfrag.swr": ("tables.qvals",),
    "tables.contfrag.mua": ("tables.qvals",),
}


def test_the_table_runs_come_first_in_the_order_their_code_requires():
    tables = [r for r in rr.RUNS if r.group == rr.TABLES]
    assert {r.name: r.deps for r in tables} == TABLE_RUNS
    assert rr.RUNS[: len(tables)] == tuple(tables)
    assert [r.argv[1:] for r in tables[:3]] == [("--stop-only",), ("--write",), ()]


def test_the_table_runs_are_left_out_unless_asked_for():
    default = [r.name for r in rr.select(None)]
    assert not set(default) & set(TABLE_RUNS)
    assert set(TABLE_RUNS) <= {r.name for r in rr.select(None, with_tables=True)}
    # With tables, the default selection is the same fits, after the tables.
    with_tables = [r.name for r in rr.select(None, with_tables=True)]
    assert with_tables == [*TABLE_RUNS, *default]


def test_no_preflight_without_a_table_run():
    assert rr.missing_prerequisites(rr.select(None)) == []


def test_the_plan_lists_the_prerequisites_then_the_tables(capsys):
    rr.print_plan(rr.select(None, with_tables=True))
    out = capsys.readouterr().out
    steps = [step for step, _ in rr.PREREQUISITES]
    assert [out.index(s) for s in steps] == sorted(out.index(s) for s in steps)
    assert out.index(steps[-1]) < out.index("tables.stop_bootstrap")
    # Without the table runs, the fits do not name them.
    rr.print_plan(rr.select(None))
    assert "after tables." not in capsys.readouterr().out
