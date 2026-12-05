"""Readers of a decode folder take the register's analyzed epochs, never a glob.

A pending epoch's decode in the folder, or any other epoch the register does
not analyze, must not reach a figure, a QA summary or an exploratory scan. Each
reader names the analyzed epochs' files through
``epoch_register.analyzed_decode_files``.

Offline: ``REGISTER_PATH`` points at a register written under ``tmp_path``,
analyzing ``a20200101 02_r1`` and ``b20200102 04_r2`` and holding
``a20200101 06_r3`` pending; the decode files are small stand-ins, and the SWR
source is a synthetic inventory with no SWRs (the frames are read through it).
The data root is ``tmp_path / "decodes"``: the inventory is written under it, and
the decode folder a reader scans by default is that root.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import scripts.checks.run_quality_metrics as quality_metrics
import scripts.event_evidence.analyze_event_spike_evidence as spike_evidence
from continuum_swr_replay.analysis.detection.nonlocal_events import (
    load_data_over_time,
)
from continuum_swr_replay.data_loaders import epoch_register
from continuum_swr_replay.decoding.files import non_local_threshold_percent
from tests.support._swr_inventory_fixtures import use_swr_source, write_swr_inventory

ANALYZED = ("a20200101_02_r1_HPC", "b20200102_04_r2_HPC")
PENDING = "a20200101_06_r3_HPC"


@pytest.fixture(autouse=True)
def register(tmp_path, monkeypatch):
    path = tmp_path / "epoch_register.csv"
    pd.DataFrame(
        [
            ["a20200101_.nwb", "02_r1", "analyzed", "", "", "False"],
            ["b20200102_.nwb", "04_r2", "analyzed", "", "", "False"],
            [
                "a20200101_.nwb",
                "06_r3",
                "pending",
                "PENDING_POPULATE",
                "no PIM",
                "False",
            ],
        ],
        columns=list(epoch_register.COLUMNS),
    ).to_csv(path, index=False)
    monkeypatch.setattr(epoch_register, "REGISTER_PATH", path)


@pytest.fixture(autouse=True)
def source(tmp_path, monkeypatch):
    """The decode frames are read through the SWR source: an empty inventory,
    under the data root ``tmp_path / "decodes"``."""
    inventory = write_swr_inventory(
        tmp_path / "decodes", {epoch_id: [] for epoch_id in (*ANALYZED, PENDING)}
    )
    use_swr_source(monkeypatch, inventory)


def _frame(epoch_id: str) -> pd.DataFrame:
    """A two-row stand-in for a decode's ``data_over_time``."""
    stem, number, replicate, _ = epoch_id.split("_")
    return pd.DataFrame(
        {
            "epoch_id": epoch_id,
            "animal": stem[:-8],
            "day": int(stem[-8:]),
            "epoch": f"{number}_{replicate}",
            "head_speed": [0.0, 0.0],
            "Non-Local_Continuous_prob": [0.1, 0.2],
            "Non-Local_Fragmented_prob": [0.3, 0.4],
            "ahead_behind_distance": [-1.0, 2.0],
        },
        index=pd.Index([100.0, 100.002], name="time"),
    )


def _folder(tmp_path: Path, suffix: str, epoch_ids=(*ANALYZED, PENDING)) -> Path:
    folder = tmp_path / "decodes"
    folder.mkdir(parents=True, exist_ok=True)
    for epoch_id in epoch_ids:
        _frame(epoch_id).to_pickle(folder / f"{epoch_id}{suffix}")
    return folder


def test_the_nonlocal_loader_reads_only_the_analyzed_epochs(tmp_path):
    folder = _folder(tmp_path, "_80_data_over_time.pkl")

    data = load_data_over_time(folder)

    assert sorted(set(data["epoch_id"])) == list(ANALYZED)
    np.testing.assert_allclose(data["Non-Local_prob"], [0.4, 0.6, 0.4, 0.6])


def test_the_nonlocal_loader_refuses_a_missing_analyzed_epoch(tmp_path):
    folder = _folder(tmp_path, "_80_data_over_time.pkl", (ANALYZED[0], PENDING))

    with pytest.raises(FileNotFoundError, match=ANALYZED[1]):
        load_data_over_time(folder)


def test_quality_metrics_load_only_the_analyzed_epochs(tmp_path):
    _folder(tmp_path, "_80_data_over_time.pkl")  # the data root

    data = quality_metrics.load_all_sessions(threshold=80)
    one_animal = quality_metrics.load_all_sessions(animal="b", threshold=80)

    assert sorted(set(data["epoch_id"])) == list(ANALYZED)
    assert sorted(set(one_animal["epoch_id"])) == [ANALYZED[1]]
    with pytest.raises(ValueError, match="'c'"):
        quality_metrics.load_all_sessions(animal="c", threshold=80)


def test_the_spike_evidence_scan_finds_only_analyzed_epochs(tmp_path, monkeypatch):
    folder = tmp_path / "decodes"
    for epoch_id in (*ANALYZED, PENDING):
        for suffix in ("_detector.pkl", "_results.nc", "_80_data_over_time.pkl"):
            (folder / f"{epoch_id}{suffix}").touch()

    assert spike_evidence.find_sessions(None) == list(ANALYZED)
    assert spike_evidence.find_sessions("a") == [ANALYZED[0]]


@pytest.mark.parametrize("script", [spike_evidence])
def test_a_scan_names_the_file_its_threshold_validates(script, tmp_path):
    """The file a scan reads is the one the library's
    ``DEFAULT_NON_LOCAL_THRESHOLD`` names, the threshold the read then checks
    its labels at."""
    folder = tmp_path / "decodes"
    for suffix in (
        "_environment.pkl",
        "_detector.pkl",
        "_results.nc",
        "_50_data_over_time.pkl",
    ):
        (folder / f"{ANALYZED[0]}{suffix}").touch()

    assert script.find_sessions(None) == []
    percent = non_local_threshold_percent(script.DEFAULT_NON_LOCAL_THRESHOLD)
    (folder / f"{ANALYZED[0]}_{percent}_data_over_time.pkl").touch()
    assert script.find_sessions(None) == [ANALYZED[0]]
