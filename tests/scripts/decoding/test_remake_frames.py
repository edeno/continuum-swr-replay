"""The frame remake's command line in ``run_decoding_bandit.py``
(``--remake-frames``, ``--check``): its refusals, and that a remake through it
starts no cluster and imports no GPU module.

The remake itself (``analysis/detection/frame_remake.py``) is tested in
``tests/analysis/detection/test_frame_remake.py``, whose ``remake`` fixture
puts its stand-ins in place here too; the script is imported after it, offline,
with ``spyglass`` stubbed by that fixture.
"""

from __future__ import annotations

import importlib
import importlib.abc
import sys
from pathlib import Path
from typing import Any

import pytest

from continuum_swr_replay.runs import batch
from tests.analysis.detection.test_frame_remake import (  # noqa: F401
    EPOCH,
    FRAME,
    _sha256,
    _stored_decode,
    remake,
)

MODULE = "scripts.decoding.run_decoding_bandit"


class _RefuseGpuImports(importlib.abc.MetaPathFinder):
    """Fails the test at any import of a GPU cluster module."""

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {"dask_cuda", "jax_cuda12_plugin"}:
            raise AssertionError(f"the frame remake imported {name}")
        return None


def _no_cluster(*args: Any, **kwargs: Any) -> None:
    raise AssertionError("the frame remake started a cluster or a decode batch")


@pytest.fixture
def flow(remake):  # noqa: F811
    """The script, imported offline after the remake's stand-ins are in place."""
    fresh = MODULE not in sys.modules
    module = importlib.import_module(MODULE)

    yield module

    if fresh:
        sys.modules.pop(MODULE, None)
        parent, _, child = MODULE.rpartition(".")
        vars(sys.modules[parent]).pop(child, None)


def _remake(flow, out: Path, stored: Path, *extra: str) -> None:
    flow.main(["--remake-frames", str(out), "--decode-dir", str(stored), *extra])


def test_remake_starts_no_cluster_and_imports_no_gpu_module(
    flow,
    remake,  # noqa: F811
    tmp_path,
    monkeypatch,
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
    assert remake.seen["environ"] == [("cpu", "")]
    assert (tmp_path / "out" / f"{EPOCH}{FRAME}").is_file()


def test_the_output_folder_is_required(flow, tmp_path):
    with pytest.raises(SystemExit):
        flow.main(["--remake-frames"])


@pytest.mark.parametrize("real", ["stored", "canonical"])
def test_the_stored_frames_folder_is_refused_without_in_place(
    flow,
    remake,  # noqa: F811
    tmp_path,
    real,
):
    stored = tmp_path / "stored"
    before = _stored_decode(stored)

    with pytest.raises(SystemExit):
        _remake(flow, tmp_path / real, stored, "--epochs", EPOCH)

    assert {p.name: _sha256(p) for p in stored.glob(f"{EPOCH}_*")} == before
    assert sorted(p.name for p in stored.iterdir()) == sorted(before)
    assert not (tmp_path / "canonical").exists()
    assert remake.seen["environ"] == []
