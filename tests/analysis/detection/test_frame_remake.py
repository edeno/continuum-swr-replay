"""The frame remake (``analysis/detection/frame_remake.py``, the
``--remake-frames`` and ``--check`` of ``run_decoding_bandit.py``): the decode
frames remade from the stored decodes on CPU.

Offline: the module is imported with ``spyglass`` stubbed, as
``tests/scripts/decoding/test_decoding_save_dir.py`` imports the script. The
stored decode is synthetic: a small
``results.nc`` and a placeholder detector in a folder under ``tmp_path``. The
loader, the saved-decode reader and the organizer are stand-ins (the organizer
reads the synthetic ``results.nc`` it is given), so what is tested is the
remake around them: where it reads and writes, its records, its failed epochs,
and the check. Its command line (its refusals, and that it starts no cluster and
imports no GPU module) is tested with the script
(``tests/scripts/decoding/test_remake_frames.py``). The worker pool
runs in this process (``InProcessExecutor``), so the stand-ins reach the
epochs; the test asserts the pool the remake asks for.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
import os
import sys
import types
from concurrent.futures import Future
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from continuum_swr_replay.paths import PROCESSED_DATA_DIR_ENV
from continuum_swr_replay.tables.versions import EVENT_RULES_ATTR, EVENT_RULES_VERSION

MODULE = "continuum_swr_replay.analysis.detection.frame_remake"
EPOCH = "testrat20990101_02_r1_HPC"
OTHER_EPOCH = "testrat20990101_04_r2_HPC"
"""Synthetic epochs: no real decode has their file names."""
FRAME = "_80_data_over_time.pkl"
TIME = np.round(100.0 + np.arange(20) / 500.0, 6)

_STUB_BOUND_MODULES = (
    "continuum_swr_replay.data_loaders.bandit_task",
    "continuum_swr_replay.analysis.detection.decode_frame",
    MODULE,
)


class InProcessExecutor:
    """Stands in for ``ProcessPoolExecutor``: runs each task as it is submitted,
    in this process, and keeps the options it was made with."""

    made_with: list[dict[str, Any]] = []

    def __init__(self, **options: Any) -> None:
        InProcessExecutor.made_with.append(options)

    def __enter__(self) -> InProcessExecutor:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def submit(self, fn, *args) -> Future:
        future: Future = Future()
        future.set_result(fn(*args))
        return future


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def remake(monkeypatch, tmp_path):
    """The remake's module, imported offline, with its database and decode
    readers replaced by stand-ins over the synthetic stored decode."""
    common = types.ModuleType("spyglass.common")
    common.PositionIntervalMap = type("PositionIntervalMap", (), {})
    monkeypatch.setitem(sys.modules, "spyglass", types.ModuleType("spyglass"))
    monkeypatch.setitem(sys.modules, "spyglass.common", common)
    data_loaders = importlib.import_module("continuum_swr_replay.data_loaders")
    fresh = [name for name in _STUB_BOUND_MODULES if name not in sys.modules]
    load_data_was_cached = "load_data" in vars(data_loaders)
    module = importlib.import_module(MODULE)

    # restored after the test: the remake sets them for itself and its workers
    monkeypatch.setenv("JAX_PLATFORMS", "unset-by-test")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "unset-by-test")
    monkeypatch.setenv(PROCESSED_DATA_DIR_ENV, str(tmp_path / "canonical"))
    seen: dict[str, Any] = {"environ": [], "masks_checked": []}

    def load_epoch_data(logger, nwb_file_name, epoch_name, ripple, brain_area):
        return object(), {"spike_times": {"HPC": [np.array([100.01])]}}

    def load_saved(nwb_file_name, epoch_name, brain_area, *, root):
        stem = f"{nwb_file_name.removesuffix('_.nwb')}_{epoch_name}_{brain_area}"
        path = Path(root) / f"{stem}_results.nc"
        results = xr.open_dataset(path, engine="h5netcdf")
        return results, None, None

    def organize_results(runner, data, results, env, nwb, epoch, area, **kwargs):
        seen["environ"].append(
            (os.environ["JAX_PLATFORMS"], os.environ["CUDA_VISIBLE_DEVICES"])
        )
        frame = _stored_frame(results["local_prob"].to_numpy())
        del frame["n_non_local"]
        # the rule drops the second non-local event
        frame["non_local_event"] = frame["non_local_event"].where(
            frame["non_local_event"] != 2, 0
        )
        frame["in_excluded_time"] = False
        frame.attrs[EVENT_RULES_ATTR] = EVENT_RULES_VERSION
        return frame, None

    monkeypatch.setattr(module, "load_epoch_data", load_epoch_data)
    monkeypatch.setattr(
        module, "RUNNER", dataclasses.replace(module.RUNNER, load_saved=load_saved)
    )
    monkeypatch.setattr(module, "organize_results", organize_results)
    monkeypatch.setattr(
        module,
        "require_saved_decode_masks",
        lambda attrs, path: seen["masks_checked"].append(path),
    )
    monkeypatch.setattr(module, "ProcessPoolExecutor", InProcessExecutor)
    analyzed = [EPOCH, OTHER_EPOCH]
    monkeypatch.setattr(
        module, "requested_analyzed", lambda epochs: sorted(epochs or analyzed)
    )
    monkeypatch.setattr(module, "analyzed_epoch_ids", lambda: analyzed)
    InProcessExecutor.made_with.clear()
    module.seen = seen

    yield module

    for name in fresh:
        sys.modules.pop(name, None)
        parent, _, child = name.rpartition(".")
        vars(sys.modules[parent]).pop(child, None)
    if not load_data_was_cached:
        vars(data_loaders).pop("load_data", None)


def _stored_frame(local_prob: np.ndarray) -> pd.DataFrame:
    """A stored frame: a non-local event of 8 samples and one of 4, an MUA
    event of 8 above the threshold, a decode count column."""
    mua = np.repeat([0, 1, 1, 0, 0], 4)
    return pd.DataFrame(
        {
            "non_local_event": np.repeat([1, 1, 0, 2, 0], 4),
            "MUA_event": mua,
            "local_prob": local_prob,
            "MUA_zscore": np.where(mua > 0, 3.0, 0.0),
            "head_speed": 1.0,
            "n_non_local": 2,
            "animal": "testrat",
        },
        index=pd.Index(TIME, name="time"),
    )


def _stored_decode(folder: Path, epoch_id: str = EPOCH) -> dict[str, str]:
    """Write a synthetic stored decode and frame; return their sha256s."""
    folder.mkdir(parents=True, exist_ok=True)
    local_prob = np.linspace(0.0, 1.0, TIME.size)
    xr.Dataset({"local_prob": ("time", local_prob)}, coords={"time": TIME}).to_netcdf(
        folder / f"{epoch_id}_results.nc", engine="h5netcdf"
    )
    (folder / f"{epoch_id}_detector.pkl").write_bytes(b"detector")
    _stored_frame(local_prob).to_pickle(folder / f"{epoch_id}{FRAME}")
    return {path.name: _sha256(path) for path in folder.glob(f"{epoch_id}_*")}


def test_remake_writes_the_frame_and_the_manifest(remake, tmp_path):
    stored = tmp_path / "stored"
    before = _stored_decode(stored)
    out = tmp_path / "out"

    remake.remake_frames(out, decode_dir=stored, epochs=[EPOCH], jobs=3)

    frame_path = out / f"{EPOCH}{FRAME}"
    frame = pd.read_pickle(frame_path)
    assert frame.attrs[EVENT_RULES_ATTR] == EVENT_RULES_VERSION
    np.testing.assert_array_equal(frame["local_prob"], np.linspace(0.0, 1.0, TIME.size))
    # the stored decode and frame are read, never written
    assert {p.name: _sha256(p) for p in stored.glob(f"{EPOCH}_*")} == before
    assert remake.seen["masks_checked"] == [str(stored / f"{EPOCH}_results.nc")]

    manifest = json.loads((out / "frame_remake" / "manifest.json").read_text())
    record = manifest["epochs"][EPOCH]
    assert record["status"] == "ok"
    assert record["results_sha256"] == before[f"{EPOCH}_results.nc"]
    assert record["detector_sha256"] == before[f"{EPOCH}_detector.pkl"]
    assert record["old_frame_sha256"] == before[f"{EPOCH}{FRAME}"]
    assert record["frame_sha256"] == _sha256(frame_path)
    assert record["event_rules"] == EVENT_RULES_VERSION
    assert record["n_rows"] == TIME.size
    assert record["wall_clock_s"] >= 0 and record["peak_rss_gib"] > 0
    assert record["provenance"]["commit"]
    assert manifest["settings"]["decode_dir"] == str(stored.resolve())
    assert (out / "frame_remake" / "logs" / f"{EPOCH}.log").is_file()
    # one epoch per spawned process, three at once
    (options,) = InProcessExecutor.made_with
    assert options["max_workers"] == 3 and options["max_tasks_per_child"] == 1
    assert options["mp_context"].get_start_method() == "spawn"


def test_in_place_replaces_the_stored_frame(remake, tmp_path):
    stored = tmp_path / "stored"
    before = _stored_decode(stored)

    remake.remake_frames(stored, decode_dir=stored, epochs=[EPOCH], in_place=True)

    frame = pd.read_pickle(stored / f"{EPOCH}{FRAME}")
    assert frame.attrs[EVENT_RULES_ATTR] == EVENT_RULES_VERSION
    assert _sha256(stored / f"{EPOCH}_results.nc") == before[f"{EPOCH}_results.nc"]


def test_a_missing_decode_fails_its_epoch_and_the_run_names_it(remake, tmp_path):
    stored = tmp_path / "stored"
    _stored_decode(stored)
    _stored_decode(stored, OTHER_EPOCH)
    (stored / f"{OTHER_EPOCH}_results.nc").unlink()
    out = tmp_path / "out"

    with pytest.raises(SystemExit, match=f"1 epochs failed: {OTHER_EPOCH}"):
        remake.remake_frames(out, decode_dir=stored)

    assert (out / f"{EPOCH}{FRAME}").is_file()
    assert not (out / f"{OTHER_EPOCH}{FRAME}").exists()
    manifest = json.loads((out / "frame_remake" / "manifest.json").read_text())
    failed = manifest["epochs"][OTHER_EPOCH]
    assert failed["status"] == "failed"
    assert "no stored decode" in failed["error"]
    assert manifest["epochs"][EPOCH]["status"] == "ok"


def test_the_check_passes_on_the_rule_columns(remake, tmp_path):
    stored = tmp_path / "stored"
    _stored_decode(stored)
    out = tmp_path / "out"
    remake.remake_frames(out, decode_dir=stored, epochs=[EPOCH])

    remake.check_frames(out, decode_dir=stored)

    # the check records no memory, so its processes are reused
    assert InProcessExecutor.made_with[-1]["max_tasks_per_child"] is None
    check = json.loads((out / "frame_remake" / "check.json").read_text())
    result = check["epochs"][EPOCH]
    assert result["status"] == "pass", result["problems"]
    assert result["differing_rows"] == {"non_local_event": 4}
    assert result["columns_only_old"] == ["n_non_local"]
    assert result["columns_only_new"] == ["in_excluded_time"]
    nonlocal_change = result["events"]["non_local_event"]
    assert (nonlocal_change["stored"], nonlocal_change["remade"]) == (2, 1)
    assert nonlocal_change["minimum_samples"] == 8
    assert nonlocal_change["dropped_runs"] == {"4": 1}
    assert result["events"]["MUA_event"]["dropped"] == 0
    assert check["complete"] is False  # one of the two analyzed epochs


def test_the_check_fails_on_another_column_and_names_it(remake, tmp_path):
    stored = tmp_path / "stored"
    _stored_decode(stored)
    out = tmp_path / "out"
    remake.remake_frames(out, decode_dir=stored, epochs=[EPOCH])
    # the stored frame is changed after the remake: the check refuses it
    frame_path = stored / f"{EPOCH}{FRAME}"
    pd.read_pickle(frame_path).iloc[:-1].to_pickle(frame_path)

    with pytest.raises(SystemExit, match=f"{EPOCH}: the stored frame changed"):
        remake.check_frames(out, decode_dir=stored)


def test_compare_frames_allows_only_the_rule_changes(remake):
    old = _stored_frame(np.linspace(0.0, 1.0, TIME.size))
    old.loc[old.index[4:6], "MUA_zscore"] = 0.0  # a core of 6 samples
    new = old.drop(columns="n_non_local")
    new["MUA_event"] = 0
    new["non_local_event"] = new["non_local_event"].where(
        new["non_local_event"] != 2, 0
    )
    new["in_excluded_time"] = False
    new.attrs[EVENT_RULES_ATTR] = EVENT_RULES_VERSION
    assert remake.compare_frames(old, new)["status"] == "pass"

    changed = new.copy()
    changed.iloc[3, changed.columns.get_loc("local_prob")] = 0.5
    result = remake.compare_frames(old, changed)
    assert result["status"] == "fail"
    assert result["problems"] == ["column local_prob differs in 1 rows"]

    added = new.assign(other=1.0)
    assert remake.compare_frames(old, added)["problems"] == [
        "column other only in the remade frame"
    ]

    unstamped = new.copy()
    unstamped.attrs = {}
    assert remake.compare_frames(old, unstamped)["problems"] == [
        f"attr {EVENT_RULES_ATTR} is None"
    ]

    retyped = new.assign(local_prob=new["local_prob"].astype(np.float32))
    assert (
        "column local_prob dtype float64 -> float32"
        in (remake.compare_frames(old, retyped)["problems"])
    )

    shorter = new.iloc[1:]
    assert remake.compare_frames(old, shorter)["status"] == "fail"


def test_compare_frames_allows_only_dropped_short_events(remake):
    old = _stored_frame(np.linspace(0.0, 1.0, TIME.size))
    old["non_local_event"] = old["non_local_event"].where(
        old["non_local_event"] != 2, 0
    )
    new = old.drop(columns="n_non_local").assign(in_excluded_time=False)
    new.attrs[EVENT_RULES_ATTR] = EVENT_RULES_VERSION

    # an MUA event whose core above the threshold lasts 8 samples stays
    dropped_mua = new.assign(MUA_event=0)
    assert remake.compare_frames(old, dropped_mua)["problems"] == [
        "column MUA_event: 1 dropped events of 8 or more samples"
    ]
    # a remade event the stored frame does not hold
    added = new.copy()
    added.iloc[10:20, added.columns.get_loc("non_local_event")] = 3
    assert remake.compare_frames(old, added)["problems"] == [
        "column non_local_event: 1 events not in the stored frame"
    ]
    # relabeled events are the same events
    renumbered = new.assign(non_local_event=new["non_local_event"] * 5)
    result = remake.compare_frames(old, renumbered)
    assert result["status"] == "pass"
    assert result["events"]["non_local_event"]["dropped"] == 0


@pytest.mark.parametrize(
    ("fastest", "allowed"), [(4.0, True), (3.99, False), (4.01, False)]
)
def test_compare_frames_allows_an_event_the_speed_rule_now_admits(
    remake, fastest, allowed
):
    """An event whose fastest sample is at 4 cm/s was not an event before the
    limit itself counted as still; one below it was, and one above is not."""
    old = _stored_frame(np.linspace(0.0, 1.0, TIME.size))
    old["non_local_event"] = old["non_local_event"].where(
        old["non_local_event"] != 2, 0
    )
    old.loc[old.index[12], "head_speed"] = fastest
    new = old.drop(columns="n_non_local").assign(in_excluded_time=False)
    new.attrs[EVENT_RULES_ATTR] = EVENT_RULES_VERSION
    new.iloc[10:20, new.columns.get_loc("non_local_event")] = 3
    result = remake.compare_frames(old, new)
    assert result["events"]["non_local_event"]["added"] == 1
    assert (result["status"] == "pass") is allowed


@pytest.mark.parametrize("column", ["MUA_event", "non_local_event"])
def test_compare_frames_refuses_a_kept_event_shorter_than_the_minimum(remake, column):
    """An event in both frames whose run is 7 samples: the rule drops it."""
    old = _stored_frame(np.linspace(0.0, 1.0, TIME.size))
    old["non_local_event"] = old["non_local_event"].where(
        old["non_local_event"] != 2, 0
    )
    changed = "MUA_zscore" if column == "MUA_event" else column
    old.iloc[4, old.columns.get_loc("MUA_zscore")] = 0.0 if column == "MUA_event" else 3
    if column == "non_local_event":
        old.iloc[0, old.columns.get_loc(changed)] = 0
    new = old.drop(columns="n_non_local").assign(in_excluded_time=False)
    new.attrs[EVENT_RULES_ATTR] = EVENT_RULES_VERSION
    assert remake.compare_frames(old, new)["problems"] == [
        f"column {column}: 1 remade events shorter than 8 samples"
    ]


def test_compare_frames_reads_the_normalized_columns_without_the_artifact_mask(
    remake, monkeypatch
):
    """The stored theta power is z-scored over every bin, the remade one over
    the bins outside the mask: equal as a reader takes them; another value is
    named."""
    from continuum_swr_replay.analysis.event_definition import analyzed_time

    source = types.SimpleNamespace(
        artifacts=pd.DataFrame({"start_time": [TIME[17]], "end_time": [TIME[19]]})
    )
    monkeypatch.setattr(analyzed_time.swr_source, "epoch_source", lambda epoch: source)
    old = _stored_frame(np.linspace(0.0, 1.0, TIME.size)).assign(
        theta_power_zscore=np.linspace(-1.0, 2.0, TIME.size),
        run_speed_baseline=5.0,
        day="20990101",
        epoch="02_r1",
    )
    old["head_speed"] = np.linspace(0.0, 2.0, TIME.size)
    old["non_local_event"] = old["non_local_event"].where(
        old["non_local_event"] != 2, 0
    )
    new = old.drop(columns="n_non_local").assign(in_excluded_time=False)
    new.attrs[EVENT_RULES_ATTR] = EVENT_RULES_VERSION
    outside = old["theta_power_zscore"].to_numpy()[:17]
    theta = (old["theta_power_zscore"] - outside.mean()) / outside.std()
    new["theta_power_zscore"] = theta.where(np.arange(TIME.size) < 17)
    new["run_speed_baseline"] = np.percentile(old["head_speed"].to_numpy()[:17], 90)
    result = remake.compare_frames(old, new)
    assert result["status"] == "pass", result["problems"]

    wrong = new.assign(run_speed_baseline=4.0)
    assert remake.compare_frames(old, wrong)["problems"] == [
        "column run_speed_baseline differs in 20 rows"
    ]
