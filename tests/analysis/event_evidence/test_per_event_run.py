"""The per-event runners' shared epoch loop (records, the gathered manifest,
re-runs and failures) and the epoch inputs."""

import json
import os
import queue

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_evidence import per_event_run as per_event
from tests.support._analyzed_epochs import analyze

HEADER = {
    "produced_by": "runner",
    "provenance": {"commit": "abc"},
    "settings": {"seed": 1},
    "inputs": {"event_table": {"sha256": "x", "path": "/a"}},
}


def _task(epoch_id: str, calls: str) -> dict:
    with open(calls, "a") as handle:
        handle.write(epoch_id + "\n")
    if epoch_id == "bad":
        raise RuntimeError("out of memory")
    return {"status": "ok", "n": len(epoch_id)}


def _run(tmp_path, epochs, overwrite=False):
    per_event.run(
        epochs=epochs,
        task=_task,
        task_args=(str(tmp_path / "calls.txt"),),
        output=tmp_path / "run",
        name="scores",
        header=HEADER,
        overwrite=overwrite,
        max_workers=1,
    )


def test_the_loop_records_each_epoch_gathers_and_skips_done_epochs(tmp_path):
    _run(tmp_path, ["e1", "e22"])
    manifest = json.loads((tmp_path / "run" / "manifest.json").read_text())
    assert manifest["epochs"]["e22"]["n"] == 3
    assert manifest["inputs"] == HEADER["inputs"]
    # a re-run adds an epoch and runs only it
    _run(tmp_path, ["e1", "e22", "e3"])
    calls = (tmp_path / "calls.txt").read_text().split()
    assert sorted(calls) == ["e1", "e22", "e3"]
    manifest = json.loads((tmp_path / "run" / "manifest.json").read_text())
    assert set(manifest["epochs"]) == {"e1", "e22", "e3"}


def test_a_failed_epoch_is_recorded_and_the_run_exits_with_an_error(tmp_path):
    with pytest.raises(SystemExit, match="1 epochs failed"):
        _run(tmp_path, ["e1", "bad"])
    manifest = json.loads((tmp_path / "run" / "manifest.json").read_text())
    assert manifest["epochs"]["bad"]["status"] == "failed"
    assert "out of memory" in manifest["epochs"]["bad"]["error"]
    assert manifest["epochs"]["e1"]["status"] == "ok"


def test_shards_split_the_sorted_analyzed_epochs(monkeypatch):
    analyze(monkeypatch, ["e3", "e1", "e2", "e4"])
    assert per_event.select_epochs(None, [0], 2) == ["e1", "e3"]
    assert per_event.select_epochs(None, [1], 2) == ["e2", "e4"]
    assert per_event.select_epochs(None, None, 1) == ["e1", "e2", "e3", "e4"]
    assert per_event.select_epochs(["e4", "e2"], None, 1) == ["e2", "e4"]
    with pytest.raises(ValueError, match=r"not analyzed epochs: \['e5'\]"):
        per_event.select_epochs(["e5"], None, 1)


def test_a_complete_run_removes_other_epochs_files_before_it_gathers(
    tmp_path, monkeypatch
):
    """Only a run of every analyzed epoch removes the files of the epochs
    outside the cohort; a partial run gathers what is there."""
    analyze(monkeypatch, ["e1"])
    for name in ("e1_scores.parquet", "e9_scores.json"):
        (tmp_path / name).write_text("{}")
    # every analyzed epoch is ok: the run is complete
    (tmp_path / "e1_scores.json").write_text('{"status": "ok"}')
    gathered = []
    monkeypatch.setattr(
        per_event,
        "gather_manifest",
        lambda output, name, header: gathered.append(
            sorted(p.name for p in output.iterdir())
        ),
    )
    monkeypatch.setattr(per_event, "epochs_to_run", lambda *args: [])
    options = {
        "task": None,
        "task_args": (),
        "output": tmp_path,
        "name": "scores",
        "header": {},
        "overwrite": False,
        "max_workers": 1,
    }
    per_event.run(epochs=[], **options)
    per_event.run(epochs=["e1"], **options)
    assert gathered == [
        ["e1_scores.json", "e1_scores.parquet", "e9_scores.json"],
        ["e1_scores.json", "e1_scores.parquet"],
    ]


def _epoch_inputs(tmp_path, monkeypatch, loader_time):
    """``epoch_inputs`` with the decode frame, the loader and the detector
    replaced at their boundaries; the frame's time is 0, 0.002, 0.004 s."""
    import sys
    import types

    from continuum_swr_replay.analysis.event_definition import analyzed_time

    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=[0.0, 0.002, 0.004])
    monkeypatch.setattr(analyzed_time, "read_dot_with_swr_source", lambda path: frame)
    monkeypatch.setattr(
        per_event,
        "decode_paths",
        lambda epoch_id, data_dir: types.SimpleNamespace(data_over_time="d"),
    )
    terms = types.ModuleType("terms")
    terms.load_marks_and_training_mask = lambda epoch_id, trials: {"time": loader_time}
    terms.load_detector = lambda epoch_id, data_dir: "detector"
    monkeypatch.setitem(
        sys.modules,
        "continuum_swr_replay.analysis.event_evidence.state_evidence.terms",
        terms,
    )
    return frame


def test_epoch_inputs_read_the_detector_only_when_asked(tmp_path, monkeypatch):
    frame = _epoch_inputs(tmp_path, monkeypatch, np.array([0.0, 0.002, 0.004]))
    epoch = per_event.epoch_inputs("e", tmp_path)
    assert epoch.detector == "detector" and epoch.frame is frame
    np.testing.assert_array_equal(epoch.time, [0.0, 0.002, 0.004])
    assert per_event.epoch_inputs("e", tmp_path, detector=False).detector is None


def test_epoch_inputs_refuse_a_loader_on_another_time_axis(tmp_path, monkeypatch):
    _epoch_inputs(tmp_path, monkeypatch, np.array([0.0, 0.002, 0.005]))
    with pytest.raises(ValueError, match="the loader's time axis is not the decode's"):
        per_event.epoch_inputs("e", tmp_path, detector=False)


TRIALS = pd.DataFrame(
    {
        "movement_start_time": [10.0, 12.5, 15.0],
        "end_time": [12.0, 14.5, 17.25],
        "to_well": [2, 3, 2],
        "trial_number": [1, 2, 3],
    }
)


def test_the_trials_digest_follows_the_fold_columns():
    """The digest changes with a trial's time or well, not with the frame's
    index, its column order, its row order or a column the folds do not use."""
    digest = per_event.trials_input(TRIALS)
    assert digest["n_trials"] == 3 and len(digest["sha256"]) == 64
    same = [
        TRIALS.set_axis([7, 8, 9]),
        TRIALS[["to_well", "trial_number", "end_time", "movement_start_time"]],
        TRIALS.iloc[::-1],
        TRIALS.assign(trial_number=[4, 5, 6], to_well=TRIALS["to_well"].astype(float)),
    ]
    for trials in same:
        assert per_event.trials_input(trials) == digest
    changed = [
        TRIALS.assign(movement_start_time=[10.0, 12.5, 15.002]),
        TRIALS.assign(end_time=[12.0, 14.5, 17.0]),
        TRIALS.assign(to_well=[2, 3, 4]),
        TRIALS.iloc[:2],
    ]
    for trials in changed:
        assert per_event.trials_input(trials)["sha256"] != digest["sha256"]


def test_a_gpu_worker_is_set_on_its_card_without_claiming_it(monkeypatch, tmp_path):
    from continuum_swr_replay.runs import device

    cards = device.parse_gpu_query(
        "0, 100, 81920, 0, GPU-aaa, A100\n1, 100, 81920, 0, GPU-bbb, A100\n"
    )
    checked = []
    monkeypatch.setattr(device, "query_gpus", lambda: cards)
    monkeypatch.setattr(device, "verify_jax_device", checked.append)
    monkeypatch.setattr(device, "CLAIM_DIRECTORY", tmp_path / "claims")
    for name in (
        "CUDA_VISIBLE_DEVICES",
        "XLA_PYTHON_CLIENT_PREALLOCATE",
        "XLA_PYTHON_CLIENT_MEM_FRACTION",
    ):
        monkeypatch.setenv(name, "")
    cards_left = queue.Queue()
    cards_left.put(1)

    per_event.use_gpu(cards_left, 0.3)

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-bbb"
    assert os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    assert os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] == "0.3"
    assert checked == [
        {
            "jax_backend": "gpu",
            "gpu_index": 1,
            "gpu_uuid": "GPU-bbb",
            "gpu_name": "A100",
        }
    ]
    assert not (tmp_path / "claims").exists()


def test_the_trials_digest_is_the_sha256_of_the_little_endian_float64_rows():
    """The digest is the sha256 of the sorted trials' fold columns as
    little-endian float64 bytes, as it was before ``runs.io.array_sha256`` made
    it (a stored run's digest is compared with a new one)."""
    import hashlib

    from continuum_swr_replay.runs.io import array_sha256

    ordered = TRIALS.sort_values("movement_start_time", kind="stable")
    values = ordered[per_event.TRIAL_FOLD_COLUMNS].to_numpy(dtype="<f8")
    old = hashlib.sha256(np.ascontiguousarray(values, dtype="<f8").tobytes())
    assert per_event.trials_input(TRIALS)["sha256"] == old.hexdigest()
    assert array_sha256(values) == old.hexdigest()


def test_a_run_with_a_failed_epoch_removes_no_file(tmp_path, monkeypatch):
    """A run of every analyzed epoch one of which failed is not complete: the
    files of an epoch outside the cohort stay, and the run exits with an
    error after gathering what is there."""
    analyze(monkeypatch, ["e1", "bad"])
    output = tmp_path / "run"
    output.mkdir()
    per_event.write_record(output, "e9", "scores", HEADER, {"status": "ok"})
    with pytest.raises(SystemExit, match="1 epochs failed"):
        _run(tmp_path, ["e1", "bad"])
    assert (output / "e9_scores.json").exists()
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["epochs"]["bad"]["status"] == "failed"
