"""The runners' per-epoch loop and task logging (``runs.batch``).

``run_batch``, ``release_nwb_files`` and ``raise_open_file_limit`` are tested in
``test_decoding_save_dir`` and ``test_open_files``; ``run_lock`` through the
SWR runner's tests.
"""

from __future__ import annotations

import functools
import json

import dask
import pytest
from dask.distributed import LocalCluster, get_worker

from continuum_swr_replay.runs import batch


def _cluster(tmp_path):
    return functools.partial(
        LocalCluster,
        n_workers=2,
        processes=False,
        # A thread worker measures the whole test process, which can pass
        # dask's memory limit late in the suite and pause the worker for good.
        memory_limit=0,
        dashboard_address=":0",
        local_directory=str(tmp_path / "dask-scratch"),
    )


def _task_key(epoch: str) -> dict:
    """In a worker: the record names the task's dask key."""
    if epoch == "dies":
        raise RuntimeError("simulated: the worker died")
    return {"status": "ok", "key": get_worker().get_current_task()}


@pytest.mark.parametrize(("key_prefix", "key"), [(None, "{}"), ("swr", "swr-{}")])
def test_each_epoch_is_one_keyed_task_and_a_lost_one_is_recorded(
    tmp_path, key_prefix, key
):
    """A task that raises instead of returning its record is recorded as
    failed, and the other epoch still finishes."""
    with dask.config.set({"temporary-directory": str(tmp_path / "dask-temporary")}):
        records = dict(
            batch.run_epochs(
                {"a_HPC": ("lives",), "b_HPC": ("dies",)},
                _task_key,
                _cluster(tmp_path),
                key_prefix=key_prefix,
            )
        )

    assert records["a_HPC"] == {"status": "ok", "key": key.format("a_HPC")}
    failed = records["b_HPC"]
    assert failed["status"] == "failed"
    assert failed["error"] == repr(RuntimeError("simulated: the worker died"))
    assert "simulated: the worker died" in failed["traceback"]


def test_a_lost_epochs_record_can_be_the_runners_own(tmp_path):
    def lost(error: Exception) -> dict:
        return {"status": "failed", "error": repr(error), "git_commit": "c0ffee"}

    with dask.config.set({"temporary-directory": str(tmp_path / "dask-temporary")}):
        records = dict(
            batch.run_epochs(
                {"b_HPC": ("dies",)}, _task_key, _cluster(tmp_path), lost=lost
            )
        )

    assert records["b_HPC"]["git_commit"] == "c0ffee"


def test_no_epochs_make_no_cluster():
    def cluster_factory():
        raise AssertionError("a cluster was made for no epochs")

    assert list(batch.run_epochs({}, _task_key, cluster_factory)) == []


@pytest.mark.parametrize("log_provenance", [True, False])
@pytest.mark.parametrize("status", ["ok", "failed"])
def test_an_epoch_task_logs_its_outcome_and_closes_the_nwb_files(
    tmp_path, monkeypatch, log_provenance, status
):
    closed = []
    monkeypatch.setattr(batch, "release_nwb_files", lambda: closed.append(1) or True)
    record = {
        "status": status,
        "provenance": {"commit": "abc", "dirty": False},
        "traceback": "Traceback: simulated",
    }
    given = []

    def run(log):
        given.append(log.name)
        return record

    returned = batch.run_epoch_logged(
        run,
        log_name="e_HPC_test",
        log_path=tmp_path / "logs" / "e_HPC_test.log",
        start="e_HPC: run {'output_dir': 'x'}",
        describe=lambda r: f"{r['status']}: described",
        log_provenance=log_provenance,
    )

    assert returned is record
    assert given == ["e_HPC_test"]
    assert closed == [1]
    lines = (tmp_path / "logs" / "e_HPC_test.log").read_text().splitlines()
    messages = [line.split(" - ", 3)[-1] for line in lines]
    expected = [
        "e_HPC: run {'output_dir': 'x'}",
        "NWB files Spyglass held open closed: True",
        *(['PROVENANCE {"commit": "abc", "dirty": false}'] if log_provenance else []),
        f"{status}: described",
    ]
    if status == "failed":
        expected.append("Traceback: simulated")
    assert messages == expected
    outcome = lines[messages.index(f"{status}: described")]
    assert (" - ERROR " in outcome) is (status == "failed")


def test_an_epoch_task_that_raises_still_closes_the_nwb_files(tmp_path, monkeypatch):
    closed = []
    monkeypatch.setattr(batch, "release_nwb_files", lambda: closed.append(1) or True)

    def run(log):
        raise RuntimeError("simulated")

    with pytest.raises(RuntimeError, match="simulated"):
        batch.run_epoch_logged(
            run,
            log_name="e_HPC_raises",
            log_path=tmp_path / "e.log",
            start="start",
            describe=str,
            log_provenance=True,
        )
    assert closed == [1]


_HEADER = {"produced_by": "scripts/x.py", "run_id": "run0001", "settings": {"a": 1}}


def test_a_run_manifest_writes_its_header_then_its_epochs(tmp_path):
    """In the header's order, as strict JSON; a new run has no records."""
    path = tmp_path / "manifest.json"
    manifest = batch.RunManifest.resume(path, _HEADER)
    assert manifest.records == {}
    manifest.records["e1"] = {"status": "ok"}

    manifest.write()

    assert path.read_text() == json.dumps(
        {**_HEADER, "epochs": {"e1": {"status": "ok"}}}, indent=2
    )
    manifest.records["e2"] = {"status": "ok", "x": float("nan")}
    with pytest.raises(ValueError):
        manifest.write()


def test_a_resumed_run_keeps_ok_epochs_and_drops_the_records_it_redoes(
    tmp_path, capsys
):
    """An ``ok`` epoch is kept unless overwriting; a failed, partial or new one
    is run, and its old record goes before it runs."""
    path = tmp_path / "manifest.json"
    first = batch.RunManifest.resume(path, _HEADER)
    first.records.update(
        {
            "e1": {"status": "ok"},
            "e2": {"status": "failed"},
            "e3": {"status": "partial"},
        }
    )
    first.write()

    resumed = batch.RunManifest.resume(path, _HEADER)
    to_run = resumed.to_redo(["e3", "e1", "e4", "e2"], overwrite=False)

    assert to_run == ["e3", "e4", "e2"]
    assert resumed.records == {"e1": {"status": "ok"}}
    assert capsys.readouterr().out == "e1: already written\n"
    again = batch.RunManifest.resume(path, _HEADER)
    assert again.to_redo(["e1", "e2"], overwrite=True) == ["e1", "e2"]
    assert again.records == {"e3": {"status": "partial"}}


def test_a_run_made_with_other_settings_is_refused(tmp_path):
    """Two settings must not mix in one run folder; a manifest with no
    settings at all is another run's too."""
    path = tmp_path / "manifest.json"
    batch.RunManifest.resume(path, _HEADER).write()
    other = {**_HEADER, "settings": {"a": 2}}

    with pytest.raises(SystemExit, match="other settings.*Start a new --run-id"):
        batch.RunManifest.resume(path, other)
    with pytest.raises(SystemExit, match="other settings.*Rerun elsewhere"):
        batch.RunManifest.resume(path, other, hint="Rerun elsewhere.")
    path.write_text(json.dumps({"epochs": {}}))
    with pytest.raises(SystemExit, match="other settings"):
        batch.RunManifest.resume(path, _HEADER)


def test_records_are_kept_as_they_arrive_and_the_runners_rule_fails_the_run(
    tmp_path, capsys
):
    """Each record is printed and written as it arrives; the run then exits
    naming the epochs the runner's own rule fails, and only those."""
    path = tmp_path / "manifest.json"
    records = [
        ("e1", {"status": "ok"}),
        ("e2", {"status": "partial"}),
        ("e3", {"status": "failed"}),
    ]

    def written_so_far():
        # the manifest on disk holds every record before the one arriving
        for number, (identifier, record) in enumerate(records):
            assert list(json.loads(path.read_text())["epochs"]) == [
                i for i, _ in records[:number]
            ]
            yield identifier, record

    manifest = batch.RunManifest.resume(path, _HEADER)
    manifest.write()
    with pytest.raises(SystemExit) as stopped:
        batch.record_epochs(
            manifest,
            written_so_far(),
            3,
            describe=lambda record: record["status"],
            failed=lambda record: record["status"] == "failed",
        )

    assert stopped.value.code == f"1 epochs failed: e3; see {path}"
    assert capsys.readouterr().out.splitlines() == [
        "[1/3] e1: ok",
        "[2/3] e2: partial",
        "[3/3] e3: failed",
        f"manifest -> {path}",
    ]
    assert json.loads(path.read_text())["epochs"] == dict(records)
    with pytest.raises(SystemExit, match="2 epochs failed: e2, e3;"):
        batch.record_epochs(
            batch.RunManifest.resume(tmp_path / "other.json", _HEADER),
            iter(records),
            3,
            describe=str,
            failed=lambda record: record["status"] != "ok",
        )


def test_a_run_on_a_cluster_runs_the_epochs_not_yet_written(
    tmp_path, monkeypatch, capsys
):
    """An ``ok`` epoch is not run again; each other one is one task, given its
    NWB file and epoch names, the run's keyword arguments and the log folder."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "manifest.json"
    first = batch.RunManifest.resume(path, _HEADER)
    first.records["e1"] = {"status": "ok"}
    first.write()

    def task(nwb_file_name, epoch_name, kwargs, log_directory):
        return {
            "status": "ok",
            "ran": [nwb_file_name, epoch_name, kwargs["x"], str(log_directory)],
        }

    with dask.config.set({"temporary-directory": str(tmp_path / "dask-temporary")}):
        batch.run_epochs_on_cluster(
            batch.RunManifest.resume(path, _HEADER),
            {"e1": ("a.nwb", "02_r1"), "e2": ("a.nwb", "04_r2")},
            overwrite=False,
            n_workers=2,
            cluster_factory=_cluster(tmp_path),
            task=task,
            run_epoch_kwargs={"x": 1},
            log_tag="tag",
            key_prefix="tag",
            describe=str,
            failed=lambda record: record["status"] != "ok",
        )

    epochs = json.loads(path.read_text())["epochs"]
    assert epochs == {
        "e1": {"status": "ok"},
        "e2": {"status": "ok", "ran": ["a.nwb", "04_r2", 1, str(tmp_path / "logs")]},
    }
    out = capsys.readouterr().out
    assert "e1: already written" in out
    assert (
        f"1 epochs to run on 2 worker processes, each logging to "
        f"{tmp_path / 'logs' / '<epoch_id>_tag.log'}"
    ) in out


class _Unclosable:
    """A cluster whose shutdown times out, as a worker holding a GPU's can."""

    def __init__(self, cluster):
        self.cluster = cluster

    def __getattr__(self, name):
        return getattr(self.cluster, name)

    def close(self, *args, **kwargs):
        self.cluster.close(*args, **kwargs)
        raise TimeoutError("simulated: a worker outlasted the shutdown timeout")


def test_a_cluster_that_will_not_shut_down_does_not_fail_the_run(tmp_path, caplog):
    """Every record is yielded before the cluster closes, so a shutdown timeout
    is logged and the run ends normally (it used to exit 1 after 242 of 242)."""
    make = _cluster(tmp_path)
    with dask.config.set({"temporary-directory": str(tmp_path / "dask-temporary")}):
        with caplog.at_level("WARNING", logger=batch.__name__):
            records = dict(
                batch.run_epochs(
                    {"a_HPC": ("lives",)}, _task_key, lambda: _Unclosable(make())
                )
            )

    assert records["a_HPC"]["status"] == "ok"
    assert "did not shut down cleanly" in caplog.text


def test_a_record_that_is_not_ok_fails_the_run_except_the_detectors_partial_one():
    """One rule, :func:`not_ok`, the default of :func:`record_epochs`; the SWR,
    Carey and artifact detectors keep their exception, a ``partial`` record
    passes (:func:`failed_detection`)."""
    records = {status: {"status": status} for status in ("ok", "partial", "failed")}
    assert [batch.not_ok(r) for r in records.values()] == [False, True, True]
    assert [batch.failed_detection(r) for r in records.values()] == [
        False,
        False,
        True,
    ]


def test_records_fail_the_run_by_the_one_rule_by_default(tmp_path):
    manifest = batch.RunManifest.resume(tmp_path / "manifest.json", _HEADER)
    with pytest.raises(SystemExit, match="1 epochs failed: e2;"):
        batch.record_epochs(
            manifest,
            iter([("e1", {"status": "ok"}), ("e2", {"status": "partial"})]),
            2,
            describe=str,
        )


def test_epoch_record_of_a_run_that_returns():
    """The record the run returns, with the wall clock and the worker's peak
    resident set, in strict JSON types; nothing is cleaned up."""
    cleaned = []
    record = batch.epoch_record(
        lambda: {"status": "ok", "n": float("nan")}, lambda: cleaned.append(1)
    )
    assert record["status"] == "ok"
    assert record["n"] is None  # json_ready: NaN -> null
    assert record["wall_clock_s"] >= 0
    assert record["worker_peak_rss_gib"] > 0
    assert cleaned == []
    json.dumps(record, allow_nan=False)


def test_epoch_record_of_a_run_that_raises():
    """A raised error is recorded and the run goes on: the epoch's outputs are
    cleaned up and the record is the failure, with its traceback."""
    cleaned = []

    def run() -> dict:
        raise ValueError("no inputs")

    record = batch.epoch_record(run, lambda: cleaned.append(1))
    assert cleaned == [1]
    assert record["status"] == "failed"
    assert record["error"] == "ValueError('no inputs')"
    assert "ValueError: no inputs" in record["traceback"]
    assert set(record) == {
        "status",
        "error",
        "traceback",
        "wall_clock_s",
        "worker_peak_rss_gib",
    }
