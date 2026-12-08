"""The frame remake of ``run_decoding_bandit.py`` (``--remake-frames``,
``--check``): the decode frames remade from the stored decodes on CPU.

Offline: the script is imported with ``spyglass`` stubbed, as
``test_decoding_save_dir.py`` does. The stored decode is synthetic: a small
``results.nc`` and a placeholder detector in a folder under ``tmp_path``. The
loader, the saved-decode reader and the organizer are stand-ins (the organizer
reads the synthetic ``results.nc`` it is given), so what is tested is the
remake around them: where it reads and writes, its records, its refusals, that
it starts no cluster and imports no GPU module, and the check. The worker pool
runs in this process (``InProcessExecutor``), so the stand-ins reach the
epochs; the test asserts the pool the remake asks for.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import importlib.abc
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
from continuum_swr_replay.runs import batch
from continuum_swr_replay.tables.versions import EVENT_RULES_ATTR, EVENT_RULES_VERSION

MODULE = "scripts.decoding.run_decoding_bandit"
EPOCH = "testrat20990101_02_r1_HPC"
OTHER_EPOCH = "testrat20990101_04_r2_HPC"
"""Synthetic epochs: no real decode has their file names."""
FRAME = "_80_data_over_time.pkl"
TIME = np.round(100.0 + np.arange(20) / 500.0, 6)

_STUB_BOUND_MODULES = ("continuum_swr_replay.data_loaders.bandit_task", MODULE)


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


class _RefuseGpuImports(importlib.abc.MetaPathFinder):
    """Fails the test at any import of a GPU cluster module."""

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {"dask_cuda", "jax_cuda12_plugin"}:
            raise AssertionError(f"the frame remake imported {name}")
        return None


def _no_cluster(*args: Any, **kwargs: Any) -> None:
    raise AssertionError("the frame remake started a cluster or a decode batch")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def flow(monkeypatch, tmp_path):
    """The script, imported offline, with the remake's database and decode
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
    """A stored frame: two events of each label, a decode count column."""
    return pd.DataFrame(
        {
            "non_local_event": np.repeat([0, 1, 0, 2, 0], 4),
            "MUA_event": np.repeat([0, 1, 1, 0, 0], 4),
            "local_prob": local_prob,
            "MUA_zscore": 0.0,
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


def _remake(flow, out: Path, stored: Path, *extra: str) -> None:
    flow.main(["--remake-frames", str(out), "--decode-dir", str(stored), *extra])


def test_remake_writes_the_frame_and_the_manifest(flow, tmp_path):
    stored = tmp_path / "stored"
    before = _stored_decode(stored)
    out = tmp_path / "out"

    _remake(flow, out, stored, "--epochs", EPOCH, "--jobs", "3")

    frame_path = out / f"{EPOCH}{FRAME}"
    frame = pd.read_pickle(frame_path)
    assert frame.attrs[EVENT_RULES_ATTR] == EVENT_RULES_VERSION
    np.testing.assert_array_equal(frame["local_prob"], np.linspace(0.0, 1.0, TIME.size))
    # the stored decode and frame are read, never written
    assert {p.name: _sha256(p) for p in stored.glob(f"{EPOCH}_*")} == before
    assert flow.seen["masks_checked"] == [str(stored / f"{EPOCH}_results.nc")]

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


def test_remake_starts_no_cluster_and_imports_no_gpu_module(
    flow, tmp_path, monkeypatch
):
    monkeypatch.delitem(sys.modules, "dask_cuda", raising=False)
    monkeypatch.setattr(sys, "meta_path", [_RefuseGpuImports(), *sys.meta_path])
    monkeypatch.setattr(batch, "cuda_cluster_class", _no_cluster)
    monkeypatch.setattr(flow, "run_batch", _no_cluster)
    import dask.distributed

    monkeypatch.setattr(dask.distributed, "LocalCluster", _no_cluster)
    monkeypatch.setattr(dask.distributed, "Client", _no_cluster)
    stored = tmp_path / "stored"
    _stored_decode(stored)

    _remake(flow, tmp_path / "out", stored, "--epochs", EPOCH)

    assert "dask_cuda" not in sys.modules
    # the epoch ran with JAX on the CPU and no GPU visible
    assert flow.seen["environ"] == [("cpu", "")]
    assert (tmp_path / "out" / f"{EPOCH}{FRAME}").is_file()


def test_the_output_folder_is_required(flow, tmp_path):
    with pytest.raises(SystemExit):
        flow.main(["--remake-frames"])


@pytest.mark.parametrize("real", ["stored", "canonical"])
def test_the_stored_frames_folder_is_refused_without_in_place(flow, tmp_path, real):
    stored = tmp_path / "stored"
    before = _stored_decode(stored)

    with pytest.raises(SystemExit):
        _remake(flow, tmp_path / real, stored, "--epochs", EPOCH)

    assert {p.name: _sha256(p) for p in stored.glob(f"{EPOCH}_*")} == before
    assert sorted(p.name for p in stored.iterdir()) == sorted(before)
    assert not (tmp_path / "canonical").exists()
    assert flow.seen["environ"] == []


def test_in_place_replaces_the_stored_frame(flow, tmp_path):
    stored = tmp_path / "stored"
    before = _stored_decode(stored)

    _remake(flow, stored, stored, "--epochs", EPOCH, "--in-place")

    frame = pd.read_pickle(stored / f"{EPOCH}{FRAME}")
    assert frame.attrs[EVENT_RULES_ATTR] == EVENT_RULES_VERSION
    assert _sha256(stored / f"{EPOCH}_results.nc") == before[f"{EPOCH}_results.nc"]


def test_a_missing_decode_fails_its_epoch_and_the_run_names_it(flow, tmp_path):
    stored = tmp_path / "stored"
    _stored_decode(stored)
    _stored_decode(stored, OTHER_EPOCH)
    (stored / f"{OTHER_EPOCH}_results.nc").unlink()
    out = tmp_path / "out"

    with pytest.raises(SystemExit, match=f"1 epochs failed: {OTHER_EPOCH}"):
        _remake(flow, out, stored)

    assert (out / f"{EPOCH}{FRAME}").is_file()
    assert not (out / f"{OTHER_EPOCH}{FRAME}").exists()
    manifest = json.loads((out / "frame_remake" / "manifest.json").read_text())
    failed = manifest["epochs"][OTHER_EPOCH]
    assert failed["status"] == "failed"
    assert "no stored decode" in failed["error"]
    assert manifest["epochs"][EPOCH]["status"] == "ok"


def test_the_check_passes_on_the_rule_columns(flow, tmp_path):
    stored = tmp_path / "stored"
    _stored_decode(stored)
    out = tmp_path / "out"
    _remake(flow, out, stored, "--epochs", EPOCH)

    flow.main(["--check", str(out), "--decode-dir", str(stored)])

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


def test_the_check_fails_on_another_column_and_names_it(flow, tmp_path):
    stored = tmp_path / "stored"
    _stored_decode(stored)
    out = tmp_path / "out"
    _remake(flow, out, stored, "--epochs", EPOCH)
    # the stored frame is changed after the remake: the check refuses it
    frame_path = stored / f"{EPOCH}{FRAME}"
    pd.read_pickle(frame_path).iloc[:-1].to_pickle(frame_path)

    with pytest.raises(SystemExit, match=f"{EPOCH}: the stored frame changed"):
        flow.main(["--check", str(out), "--decode-dir", str(stored)])


def test_compare_frames_allows_only_the_rule_changes(flow):
    old = _stored_frame(np.linspace(0.0, 1.0, TIME.size))
    new = old.drop(columns="n_non_local")
    new["MUA_event"] = 0
    new["in_excluded_time"] = False
    new.attrs[EVENT_RULES_ATTR] = EVENT_RULES_VERSION
    assert flow.compare_frames(old, new)["status"] == "pass"

    changed = new.copy()
    changed.iloc[3, changed.columns.get_loc("local_prob")] = 0.5
    result = flow.compare_frames(old, changed)
    assert result["status"] == "fail"
    assert result["problems"] == ["column local_prob differs in 1 rows"]

    added = new.assign(other=1.0)
    assert flow.compare_frames(old, added)["problems"] == [
        "column other only in the remade frame"
    ]

    unstamped = new.copy()
    unstamped.attrs = {}
    assert flow.compare_frames(old, unstamped)["problems"] == [
        f"attr {EVENT_RULES_ATTR} is None"
    ]

    retyped = new.assign(local_prob=new["local_prob"].astype(np.float32))
    assert (
        "column local_prob dtype float64 -> float32"
        in (flow.compare_frames(old, retyped)["problems"])
    )

    shorter = new.iloc[1:]
    assert flow.compare_frames(old, shorter)["status"] == "fail"


def test_compare_frames_allows_only_dropped_short_events(flow):
    old = _stored_frame(np.linspace(0.0, 1.0, TIME.size))
    old["MUA_zscore"] = np.where(old["MUA_event"] > 0, 3.0, 0.0)
    new = old.drop(columns="n_non_local").assign(in_excluded_time=False)
    new.attrs[EVENT_RULES_ATTR] = EVENT_RULES_VERSION

    # an MUA event whose core above the threshold lasts 8 samples stays
    dropped_mua = new.assign(MUA_event=0)
    assert flow.compare_frames(old, dropped_mua)["problems"] == [
        "column MUA_event: 1 dropped events of 8 or more samples"
    ]
    # a remade event the stored frame does not hold
    added = new.copy()
    added.iloc[16:20, added.columns.get_loc("non_local_event")] = 3
    assert flow.compare_frames(old, added)["problems"] == [
        "column non_local_event: 1 events not in the stored frame"
    ]
    # relabeled events are the same events
    renumbered = new.assign(non_local_event=new["non_local_event"] * 5)
    result = flow.compare_frames(old, renumbered)
    assert result["status"] == "pass"
    assert result["events"]["non_local_event"]["dropped"] == 0
