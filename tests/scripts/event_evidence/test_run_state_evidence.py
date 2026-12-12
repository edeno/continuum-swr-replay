"""The state-evidence runner, on a synthetic decode
(``tests/support/_state_evidence_decode.py``): its command line, its ``main``
(reuse, provenance, outputs, exit), where its epochs run (this process, or a
GPU cluster) and under which XLA flags, its epoch task, and the summary it
writes. One epoch's own checks are tested with
``state_evidence.epoch.run_epoch``
(``tests/analysis/event_evidence/state_evidence/test_run_epoch.py``).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_definition import analyzed_time
from continuum_swr_replay.analysis.event_evidence.state_evidence import (
    UNDERFLOW_OCCUPANCY_FLOOR,
)
from continuum_swr_replay.analysis.event_evidence.state_evidence.epoch import (
    output_paths,
    run_settings,
)
from continuum_swr_replay.analysis.event_evidence.state_evidence.report import (
    CAVEATS,
)
from continuum_swr_replay.intervals import interval_mask
from continuum_swr_replay.runs import batch
from continuum_swr_replay.tables.io import read_table
from scripts.event_evidence import run_state_evidence as runner
from tests.support import _state_evidence_decode
from tests.support._state_evidence_decode import (
    EPOCH,
    TIME,
    decode_copy,
    run,
)
from tests.support._xla_flags import DETERMINISTIC, TRITON_OFF

# the decode's fixtures, autouse ones included
source = _state_evidence_decode.source
short_blocks = _state_evidence_decode.short_blocks
simulated = _state_evidence_decode.simulated


def test_an_epoch_is_validated_and_written(simulated, tmp_path):
    decode_dir = decode_copy(simulated, tmp_path)
    output_dir = tmp_path / "out"

    record = run(decode_dir, output_dir, simulated[1])

    assert record["status"] == "ok", record.get("traceback")
    refit = record["canonical_refit"]
    assert refit["same_n_encoding_spikes"] and refit["max_abs_encoding_positions"] == 0
    assert record["stored_log_likelihood"]["max_rel"] < 1e-5
    for name in ("can", "run", "runcv0", "runcv1"):
        assert record["library_log_likelihood"][name]["max_rel"] < 1e-5
    running_only = record["running_only"]
    for name in ("run", "runcv0", "runcv1"):
        assert running_only[name]["event_bins_in_library_span"] == 0
        assert running_only[name]["training_bins"] > 0
    assert (
        running_only["runcv0"]["training_bins"]
        + running_only["runcv1"]["training_bins"]
        == running_only["run"]["training_bins"]
    )
    held_out = record["time_held_out"]
    assert held_out["block_s"] == 2.0 and held_out["windows"] > 0
    assert 0 < held_out["straddling_windows"] < held_out["windows"]
    paths = output_paths(EPOCH, output_dir)
    assert json.loads(paths["validation"].read_text())["status"] == "ok"
    table = read_table(paths["windows"])
    assert (table.epoch_id == EPOCH).all() and (table.animal == "aa").all()
    # every encoding's evidence, and one copy of what they share
    assert {"runcv_loc_mark", "run_loc_mark", "can_loc_mark", "n_spikes"} <= set(table)
    assert not {"runcv_n_spikes", "run_n_spikes", "can_n_spikes"} & set(table)
    assert set(table.cv_fold) == {0, 1}
    assert (table.cv_insample_share > 0).any() and (table.cv_insample_share < 1).all()
    # the held-out scores differ from those of the model fit on every running bin
    assert not np.allclose(table.runcv_loc_mark, table.run_loc_mark, equal_nan=True)
    assert set(table.kind) == {"bout", "baseline", "calib"}
    assert record["windows"]["silent_ns_logratio_identity_max_abs"] < 1e-9
    # no bin underflows: the check was made, nothing is left out, no column is added
    assert record["underflowed_bins"] == {
        "floor": UNDERFLOW_OCCUPANCY_FLOOR, "n": 0, "bins": [],
    }  # fmt: skip
    assert not [c for c in table if "left_out" in c]
    assert "left_out_selection" not in record["windows"]
    # excluded time is no window's, and no masked bin is in a running-only fit
    excluded = interval_mask(TIME, analyzed_time.excluded_intervals(EPOCH))
    assert excluded[2801:3199].all() and excluded[4801:5199].all()
    reach = np.r_[0, np.cumsum(excluded)]
    assert (reach[table.e.to_numpy() + 1] == reach[table.s.to_numpy()]).all()
    assert running_only["missing_bins_at_running_speed"] > 0
    for name in ("run", "runcv0", "runcv1"):
        assert running_only[name]["missing_bins_in_training_bins"] == 0

    runner.summarize(output_dir, [EPOCH])
    for name in ("bout_stats.csv", "trend_stats.csv", "silence_stats.csv",
                 "fig_bouts_vs_matched.png", "fig_calibration.png"):  # fmt: skip
        assert (output_dir / name).exists(), name
    # the window-level statistics only on request
    default = pd.read_csv(output_dir / "bout_stats.csv")
    assert not [c for c in default if c.endswith("_window_level")]
    runner.summarize(output_dir, [EPOCH], window_level=True)
    assert "p_signflip_window_level" in pd.read_csv(output_dir / "bout_stats.csv")


def test_the_window_level_flag_is_off_by_default():
    parser = runner.build_parser()

    assert not parser.parse_args([]).window_level_stats
    assert parser.parse_args(["--window-level-stats"]).window_level_stats


def test_the_run_settings_record_the_xla_flags(monkeypatch):
    """Every process that runs JAX gets them; a rerun under others recomputes."""
    monkeypatch.delenv("XLA_FLAGS", raising=False)

    assert run_settings()["xla_flags"] == f"{DETERMINISTIC} {TRITON_OFF}"


# --- where the epochs run -------------------------------------------------------------
def test_without_devices_the_epochs_run_in_this_process_under_the_xla_flags(
    tmp_path, monkeypatch
):
    """One after another, each under the flags the settings record; the
    environment is restored after, and an epoch that raises is recorded as
    failed while the next one runs."""
    monkeypatch.setenv("XLA_FLAGS", "--inherited")
    seen = []

    def run_epoch(epoch_id, **kwargs):
        seen.append((epoch_id, os.environ["XLA_FLAGS"]))
        if epoch_id == "b":
            raise RuntimeError("simulated")
        return {"status": "ok"}

    monkeypatch.setattr(runner, "run_epoch", run_epoch)
    monkeypatch.setattr(batch, "release_nwb_files", lambda: True)

    records = list(
        runner.run_epochs(
            ["a", "b", "c"],
            {"output_dir": tmp_path},
            cuda_visible_devices=None,
            local_directory="unused",
            worker_xla_flags="--recorded",
        )
    )

    assert seen == [("a", "--recorded"), ("b", "--recorded"), ("c", "--recorded")]
    assert [epoch_id for epoch_id, _ in records] == ["a", "b", "c"]
    assert records[0][1] == records[2][1] == {"status": "ok"}
    assert records[1][1]["status"] == "failed"
    assert "simulated" in records[1][1]["error"]
    assert os.environ["XLA_FLAGS"] == "--inherited"


def test_with_devices_the_epochs_run_on_a_cuda_cluster_of_those_gpus(
    tmp_path, monkeypatch
):
    """One ``cuda_cluster`` worker per listed GPU, given the scratch folder and
    the XLA flags; each epoch is one task of ``_run_epoch_logged``."""
    made = []

    def cuda_cluster(cuda_visible_devices, local_directory, worker_xla_flags):
        made.append((cuda_visible_devices, local_directory, worker_xla_flags))
        return "cluster"

    def batch_run_epochs(epochs, task, cluster_factory):
        assert task is runner._run_epoch_logged
        assert cluster_factory() == "cluster"
        for epoch_id, arguments in epochs.items():
            yield epoch_id, {"status": "ok", "arguments": arguments}

    monkeypatch.setattr(runner, "cuda_cluster", cuda_cluster)
    monkeypatch.setattr(runner, "batch_run_epochs", batch_run_epochs)
    kwargs = {"output_dir": tmp_path}

    records = dict(
        runner.run_epochs(
            [EPOCH],
            kwargs,
            cuda_visible_devices="0,2,3",
            local_directory="scratch",
            worker_xla_flags="--recorded",
        )
    )

    assert made == [("0,2,3", "scratch", "--recorded")]
    assert records[EPOCH]["arguments"] == (EPOCH, kwargs, tmp_path / "logs")


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ([], {"cuda_visible_devices": None, "local_directory": ".local_scratch"}),
        (
            ["--cuda_visible_devices", "0,2,3", "--local_scratch_dir", "scratch"],
            {"cuda_visible_devices": "0,2,3", "local_directory": "scratch"},
        ),
    ],
)
def test_main_passes_the_devices_and_the_recorded_xla_flags(
    tmp_path, monkeypatch, argv, expected
):
    """The command line's devices, and the flags the settings record."""
    given = {}

    def run_epochs(epochs, kwargs, **options):
        given.update(options)
        raise _WorkersStarted

    monkeypatch.setattr(runner, "run_epochs", run_epochs)
    monkeypatch.setattr(runner, "cuda_cluster_class", lambda: object)
    monkeypatch.setattr(runner, "raise_open_file_limit", lambda: (1024, 65536))
    monkeypatch.setattr(runner, "provenance_record", provenance("a" * 40))
    _register_analyzing(tmp_path, monkeypatch, ("aa20200101_.nwb", "02_r1"))
    (tmp_path / "decode").mkdir()

    with pytest.raises(_WorkersStarted):
        runner.main(["--epochs", EPOCH, "--decode-dir", str(tmp_path / "decode"),
                     "--output-dir", str(tmp_path / "out"), *argv])  # fmt: skip

    assert given == {**expected, "worker_xla_flags": run_settings()["xla_flags"]}


def test_main_refuses_devices_without_dask_cuda(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "cuda_cluster_class", lambda: None)
    monkeypatch.setattr(runner, "raise_open_file_limit", _never_runs)
    (tmp_path / "decode").mkdir()

    with pytest.raises(SystemExit, match="needs dask_cuda"):
        runner.main(["--decode-dir", str(tmp_path / "decode"), "--output-dir",
                     str(tmp_path / "out"), "--cuda_visible_devices", "0"])  # fmt: skip


# --- main(): reuse, provenance and outputs -----------------------------------------
def serial_epochs(inputs: dict):
    """``run_epochs`` in this process, with the stand-in loader.

    Dask's worker processes would not see a stand-in loader, so ``main`` runs
    its epochs here instead.
    """

    def run_epochs(epochs, kwargs, **_devices):
        for epoch_id in epochs:
            record = runner.run_epoch(
                epoch_id, load_inputs=lambda _e: inputs, log=lambda _m: None, **kwargs
            )
            yield epoch_id, record

    return run_epochs


def provenance(commit: str, dirty: bool = False):
    record = {
        "commit": commit,
        "dirty": dirty,
        "uv_lock_sha256": "0" * 64,
        "ripple_detection_commit": None,
        "non_local_detector_version": "test",
        "cuda_plugin_version": None,
    }
    return lambda _repo: record


def snapshot(directory: Path) -> dict:
    """Every file's size and mtime_ns, by name."""
    return {
        path.name: (path.stat().st_size, path.stat().st_mtime_ns)
        for path in sorted(directory.iterdir())
    }


def _register_analyzing(tmp_path: Path, monkeypatch, *keys: tuple[str, str]) -> None:
    """``REGISTER_PATH`` at a register that analyzes these (nwb, epoch) keys."""
    from continuum_swr_replay.data_loaders import epoch_register

    path = tmp_path / "epoch_register.csv"
    pd.DataFrame(
        [[name, epoch, "analyzed", "", "", "False"] for name, epoch in keys],
        columns=list(epoch_register.COLUMNS),
    ).to_csv(path, index=False)
    monkeypatch.setattr(epoch_register, "REGISTER_PATH", path)


def test_main_reuses_an_epoch_only_while_nothing_changed(
    simulated, tmp_path, monkeypatch
):
    _register_analyzing(tmp_path, monkeypatch, ("aa20200101_.nwb", "02_r1"))
    decode_dir = decode_copy(simulated, tmp_path)
    output_dir = tmp_path / "out"
    monkeypatch.setattr(runner, "run_epochs", serial_epochs(simulated[1]))
    monkeypatch.setattr(runner, "provenance_record", provenance("a" * 40))
    argv = ["--decode-dir", str(decode_dir), "--output-dir", str(output_dir)]
    before = snapshot(decode_dir)

    runner.main(argv)

    manifest = json.loads((output_dir / "manifest.json").read_text())
    assert manifest["recomputed"] == {EPOCH: "not written before"}
    assert manifest["reused"] == []
    record = manifest["epochs"][EPOCH]
    assert record["status"] == "ok"
    assert record["code"] == {"commit": "a" * 40, "dirty": False}
    detector = decode_dir / f"{EPOCH}_detector.pkl"
    assert record["decode_files"]["detector"] == {
        "path": str(detector.resolve()),
        "size": detector.stat().st_size,
        "mtime_ns": detector.stat().st_mtime_ns,
    }
    discovery = manifest["discovery"]
    assert discovery["n_epochs"] == 1 and discovery["n_with_all_files"] == 1
    assert "the audit's job" in discovery["coverage"]
    readme = (output_dir / "README.md").read_text()
    assert (
        "every epoch the epoch register analyzes with a canonical HPC decode file"
    ) in readme
    assert "1 listed, 1 with all three decode files" in readme
    assert "Computed in this run: 1; reused" in readme
    assert (output_dir / "bout_stats.csv").exists()
    # the No-Spike cost at the decoder's own rate
    rate, bin_s = record["decode"]["no_spike_rate"], record["decode"]["bin_s"]
    assert (
        f"One spike costs {-np.log(rate * bin_s):.1f} nats (log({rate:g} Hz" in readme
    )
    assert "1e-10 Hz x 2 ms" not in "\n".join(CAVEATS)

    # the same commit, settings and decode files: reused, not rewritten
    windows = output_paths(EPOCH, output_dir)["windows"]
    written = windows.stat().st_mtime_ns
    runner.main(argv)
    manifest = json.loads((output_dir / "manifest.json").read_text())
    assert manifest["reused"] == [EPOCH] and manifest["recomputed"] == {}
    assert manifest["epochs"][EPOCH] == record
    assert windows.stat().st_mtime_ns == written
    assert (
        "reused from an earlier run with the same commit"
        in (output_dir / "README.md").read_text()
    )
    # two runs read the decode folder and changed nothing in it
    assert snapshot(decode_dir) == before

    # a decode file that changed: recomputed, and the reason logged
    stat = detector.stat()
    os.utime(detector, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    runner.main(argv)
    manifest = json.loads((output_dir / "manifest.json").read_text())
    assert manifest["recomputed"] == {
        EPOCH: "a decode file's path, size or mtime_ns differs"
    }
    assert manifest["epochs"][EPOCH]["decode_files"]["detector"]["mtime_ns"] == (
        stat.st_mtime_ns + 10**9
    )
    assert windows.stat().st_mtime_ns != written


def test_main_exits_with_an_error_when_an_epoch_fails(simulated, tmp_path, monkeypatch):
    _register_analyzing(tmp_path, monkeypatch, ("aa20200101_.nwb", "02_r1"))
    decode_dir = decode_copy(simulated, tmp_path)
    output_dir = tmp_path / "out"
    inputs = dict(simulated[1])
    inputs["spike_times"] = [st[1:] for st in inputs["spike_times"]]
    inputs["marks"] = [mk[1:] for mk in inputs["marks"]]
    monkeypatch.setattr(runner, "run_epochs", serial_epochs(inputs))
    monkeypatch.setattr(runner, "provenance_record", provenance("a" * 40))

    with pytest.raises(SystemExit) as exit_:
        runner.main(["--epochs", EPOCH, "--decode-dir", str(decode_dir),
                     "--output-dir", str(output_dir)])  # fmt: skip

    assert exit_.value.code == f"1 epochs failed: {EPOCH}"
    manifest = json.loads((output_dir / "manifest.json").read_text())
    record = manifest["epochs"][EPOCH]
    assert record["status"] == "failed" and record["code"]["commit"] == "a" * 40
    assert manifest["discovery"]["rule"] == "the epochs given with --epochs"
    readme = (output_dir / "README.md").read_text()
    assert f"| {EPOCH} | failed |" in readme
    assert "does not reproduce the stored encoding model" in readme


def test_main_refuses_a_requested_epoch_the_register_does_not_analyze(
    tmp_path, monkeypatch
):
    """Before anything runs, with the runners' one message
    (``runs.io.requested_analyzed``)."""
    _register_analyzing(tmp_path, monkeypatch, ("aa20200101_.nwb", "02_r1"))
    monkeypatch.setattr(runner, "raise_open_file_limit", _never_runs)
    (tmp_path / "decode").mkdir()

    with pytest.raises(
        ValueError, match=r"not analyzed epochs: \['bb20200101_02_r1_HPC'\]"
    ):
        runner.main(["--epochs", "bb20200101_02_r1_HPC", "--decode-dir",
                     str(tmp_path / "decode"), "--output-dir", str(tmp_path / "out")])  # fmt: skip


def _never_runs():
    raise AssertionError("the run started before refusing the requested epoch")


def test_main_exits_with_an_error_when_an_epoch_is_skipped(
    simulated, tmp_path, monkeypatch
):
    """A record that is not ``ok`` fails the run: an analyzed epoch whose
    decode is missing a file is recorded as skipped, and the run exits with an
    error naming it."""
    _register_analyzing(tmp_path, monkeypatch, ("aa20200101_.nwb", "02_r1"))
    decode_dir = decode_copy(simulated, tmp_path)
    (decode_dir / f"{EPOCH}_results.nc").unlink()
    output_dir = tmp_path / "out"
    monkeypatch.setattr(runner, "run_epochs", serial_epochs(simulated[1]))
    monkeypatch.setattr(runner, "provenance_record", provenance("a" * 40))

    with pytest.raises(SystemExit) as exit_:
        runner.main(["--decode-dir", str(decode_dir), "--output-dir", str(output_dir)])

    assert exit_.value.code == f"1 epochs failed: {EPOCH}"
    manifest = json.loads((output_dir / "manifest.json").read_text())
    assert manifest["epochs"][EPOCH]["status"] == "skipped"


# --- open files: Spyglass's NWB cache and the open-file limit ------------------------
@pytest.mark.parametrize("outcome", ["ok", "raises"])
def test_each_epoch_task_closes_the_nwb_files_spyglass_opened(
    tmp_path, monkeypatch, outcome
):
    """A worker runs one epoch at a time, so when its epoch ends, pass or fail,
    it closes the NWB files ``load_data`` opened through Spyglass and logs that
    it did."""
    closed = []

    def release_nwb_files():
        closed.append(True)
        return True

    def run_epoch(epoch_id, **kwargs):
        if outcome == "raises":
            raise RuntimeError("simulated: the task itself failed")
        return {"status": "ok"}

    monkeypatch.setattr(runner, "run_epoch", run_epoch)
    monkeypatch.setattr(batch, "release_nwb_files", release_nwb_files)

    def task():
        return runner._run_epoch_logged(EPOCH, {}, tmp_path / "logs")

    if outcome == "raises":
        with pytest.raises(RuntimeError, match="the task itself failed"):
            task()
    else:
        assert task() == {"status": "ok"}

    assert closed == [True]
    log = (tmp_path / "logs" / f"{EPOCH}.log").read_text().splitlines()
    assert any(
        line.endswith("NWB files Spyglass held open closed: True") for line in log
    )


class _WorkersStarted(Exception):
    """Raised where the run would start its workers."""


def test_main_raises_the_open_file_limit_before_its_workers_start(
    tmp_path, monkeypatch, capsys
):
    """The worker processes inherit the limit only if it is raised before they
    start; the run says what it was raised from and to."""
    events = []

    def raise_open_file_limit():
        events.append("limit")
        return 1024, 65536

    def run_epochs(epochs, kwargs, **_devices):
        events.append("workers")
        raise _WorkersStarted

    monkeypatch.setattr(runner, "raise_open_file_limit", raise_open_file_limit)
    monkeypatch.setattr(runner, "run_epochs", run_epochs)
    monkeypatch.setattr(runner, "provenance_record", provenance("a" * 40))
    _register_analyzing(tmp_path, monkeypatch, ("aa20200101_.nwb", "02_r1"))
    (tmp_path / "decode").mkdir()

    with pytest.raises(_WorkersStarted):
        runner.main(["--epochs", EPOCH, "--decode-dir", str(tmp_path / "decode"),
                     "--output-dir", str(tmp_path / "out")])  # fmt: skip

    assert events == ["limit", "workers"]
    assert "open-file soft limit 1024 -> 65536" in capsys.readouterr().out


def test_summary_only_remakes_the_pooled_outputs_of_the_ok_epochs(
    tmp_path, monkeypatch
):
    """--summary-only runs no epoch: it summarizes the stored windows of the
    epochs the manifest marks ok, with the manifest's window-level setting,
    appends a dated note to the README and leaves the manifest as it was."""
    manifest = {
        "window_level_stats": False,
        "epochs": {
            "b_02_r1_HPC": {"status": "ok"},
            "a_02_r1_HPC": {"status": "ok"},
            "a_04_r2_HPC": {"status": "failed"},
        },
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "README.md").write_text("# earlier\n")
    calls = []
    monkeypatch.setattr(
        runner,
        "summarize",
        lambda output_dir, epochs, *, window_level: calls.append(
            (output_dir, epochs, window_level)
        ),
    )
    monkeypatch.setattr(
        runner, "provenance_record", lambda root: {"commit": "abc123", "dirty": False}
    )

    runner.main(["--output-dir", str(tmp_path), "--summary-only"])

    assert calls == [(tmp_path.resolve(), ["a_02_r1_HPC", "b_02_r1_HPC"], False)]
    readme = (tmp_path / "README.md").read_text()
    assert readme.startswith("# earlier\n")
    assert "rewritten at commit abc123" in readme and "of the 2 ok epochs" in readme
    assert json.loads((tmp_path / "manifest.json").read_text()) == manifest
