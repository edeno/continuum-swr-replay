"""The runner's worker loop with pieces that depend on others of the same
stage (``Family.depends_on``) and with an order of preference among free
pieces (``Family.affinity``), on a tiny fake family whose pieces only log
when they ran (no fit)."""

from __future__ import annotations

import json
import multiprocessing
import os
import time

import pytest

from continuum_swr_replay.analysis.replay_models import series_runner as rs
from continuum_swr_replay.runs import series_pieces as sp
from tests.scripts.replay_models.rate.conftest import COMMIT

NAMES = ("a", "b", "c", "d")
#: Each piece -> the pieces it depends on: c waits for b, b for a.
PARENTS = {"b": ("a",), "c": ("b",)}


def _family(**hooks) -> rs.Family:
    return rs.Family(
        "fake",
        ("cohort",),
        ("swr",),
        lambda: {},
        lambda: {"x": object()},
        lambda: None,
        "fake",
        "nothing",
        "nothing",
        (),
        kind_models=lambda kind: {},
        plan_models=lambda: {},
        pieces=lambda plan, stage, tag: [sp.Piece(stage, n) for n in NAMES],
        **hooks,
    )


def _depends(parents):
    def depends_on(plan, piece, tag=""):
        return [sp.Piece(piece.stage, p) for p in parents.get(piece.animal, ())]

    return depends_on


@pytest.fixture
def run_dir(tmp_path, monkeypatch):
    def install(**hooks):
        monkeypatch.setitem(rs.FAMILIES, "fake", _family(**hooks))
        folder = rs.run_folder("t", rs.Response(False, 1, "x"), tmp_path)
        plan = rs.Plan(
            run_id="t",
            response="simulated:x:1",
            sessions={},
            kinds=["swr"],
            models=[],
            fit_bys=[],
            settings={},
            family="fake",
        )
        rs.write_plan(folder, plan)
        return folder

    monkeypatch.setattr(rs, "code_state", lambda: {"commit": COMMIT, "dirty": False})
    monkeypatch.setattr(sp, "DEPENDENCY_POLL_S", 0.02)
    return install


def _logging_work(log_dir, fail=(), seconds=0.0, together=None):
    """A piece's work that logs when and where it ran; ``together`` (pieces, a
    barrier of their number) makes these pieces wait until all have started, so
    each runs in its own worker however late the workers start."""

    def work(plan, piece):
        start = time.time()
        if piece.animal in fail:
            raise RuntimeError(f"{piece.animal} failed")
        if together is not None and piece.animal in together[0]:
            together[1].wait(timeout=60)
        time.sleep(seconds)
        (log_dir / f"{piece.animal}.json").write_text(
            json.dumps({"start": start, "end": time.time(), "pid": os.getpid()})
        )
        return []

    return work


def _status(run_dir, name):
    return json.loads(sp.status_path(run_dir, sp.Piece("cohort", name)).read_text())


def test_several_workers_run_a_piece_only_after_the_pieces_it_depends_on(
    run_dir, tmp_path
):
    folder = run_dir(depends_on=_depends(PARENTS))
    log = tmp_path / "log"
    log.mkdir()
    context = multiprocessing.get_context("fork")
    # "a" and "d" depend on nothing: two workers run them at once
    work = _logging_work(log, seconds=0.2, together=("ad", context.Barrier(2)))
    workers = [
        context.Process(target=rs.run_stage, args=(folder, "cohort", work))
        for _ in range(3)
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=120)
        assert worker.exitcode == 0
    ran = {n: json.loads((log / f"{n}.json").read_text()) for n in NAMES}
    assert all(_status(folder, n)["status"] == "ok" for n in NAMES)
    assert ran["b"]["start"] >= ran["a"]["end"]
    assert ran["c"]["start"] >= ran["b"]["end"]
    assert ran["a"]["pid"] != ran["d"]["pid"]  # the workers shared them


def test_a_failed_parent_fails_the_piece_naming_it(run_dir, tmp_path):
    folder = run_dir(depends_on=_depends(PARENTS))
    counts = rs.run_stage(folder, "cohort", _logging_work(tmp_path, fail=("a",)))
    assert counts == {"ok": 1, "failed": 3, "skipped": 0, "held": 0}
    error = _status(folder, "b")["error"]
    assert "cohort/a" in error and "which failed" in error
    assert "cohort/b" in _status(folder, "c")["error"]
    assert _status(folder, "d")["status"] == "ok"


def test_a_parent_that_is_not_planned_fails_the_piece(run_dir, tmp_path):
    folder = run_dir(depends_on=_depends({"b": ("zzz",)}))
    rs.run_stage(folder, "cohort", _logging_work(tmp_path))
    assert "cohort/zzz, which is not planned" in _status(folder, "b")["error"]


def test_a_parent_whose_worker_died_does_not_hold_the_piece_forever(run_dir, tmp_path):
    folder = run_dir(depends_on=_depends(PARENTS))
    claim = sp.claim_path(folder, sp.Piece("cohort", "a"))
    claim.parent.mkdir(parents=True)
    claim.write_text(f"{os.uname().nodename} 999999999\n")  # a process that is gone
    assert not sp.claim_alive(claim)
    counts = rs.run_stage(folder, "cohort", _logging_work(tmp_path))
    assert counts == {"ok": 1, "failed": 2, "skipped": 0, "held": 1}
    assert "cohort/a, whose worker is gone" in _status(folder, "b")["error"]
    # the claim of a live process makes the piece wait: here this process's
    claim.write_text(f"{os.uname().nodename} {os.getpid()}\n")
    assert sp.claim_alive(claim)


def test_the_affinity_orders_the_free_pieces_and_not_what_runs(run_dir, tmp_path):
    results = {}
    for name, affinity in (
        ("plain", None),
        ("affinity", lambda piece: piece.animal in ("a", "c")),
    ):
        folder = run_dir(affinity=affinity)
        order = []

        def work(plan, piece, order=order):
            order.append(piece.animal)
            return []

        counts = rs.run_stage(folder, "cohort", work)
        results[name] = (counts, sorted(order), order)
        for n in NAMES:
            sp.status_path(folder, sp.Piece("cohort", n)).unlink()
    assert results["plain"][:2] == results["affinity"][:2]
    assert results["plain"][2] == ["a", "b", "c", "d"]
    assert results["affinity"][2] == ["a", "c", "b", "d"]
