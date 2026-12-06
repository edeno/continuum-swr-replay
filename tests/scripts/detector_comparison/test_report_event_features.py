"""The event features report written from a small run on disk, into temporary folders.

The tables themselves are tested in
``tests/analysis/detector_comparison/test_feature_report.py``, whose hand-built
tables these tests write as a run.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

import scripts.detector_comparison.report_event_features as report
from continuum_swr_replay.analysis.detection.detection_inputs import (
    memoryless_output_paths as memoryless_outputs,
)
from continuum_swr_replay.analysis.detector_comparison import (
    feature_report,
    feature_run,
)
from continuum_swr_replay.analysis.detector_comparison.features import (
    DURATION_STRATUM_LABELS,
)
from continuum_swr_replay.paths import (
    event_features_root,
    inventory_comparison_root,
)
from continuum_swr_replay.paths import memoryless_root as memoryless_runs_root
from continuum_swr_replay.runs.io import output_path
from continuum_swr_replay.tables.io import write_table
from tests.analysis.detector_comparison.test_feature_report import (
    DETECTORS,
    SETTINGS,
    build,
    event,
    key,
    row_of,
)
from tests.support._swr_inventory_fixtures import under_root

# The report written from a small run on disk.


def _write_run(root) -> tuple:
    """A run, its comparison run and its memoryless run, where ``paths`` puts
    them under data root `root`; the three run folders' parents."""
    events = [
        event(
            epoch,
            detector,
            i,
            animal=animal,
            evidence_dll=float(i),
            n_rows=10,
            n_spikes=i,
            duration_stratum=DURATION_STRATUM_LABELS[i % 5],
            ss_disagreement=(None if detector == "state_space" else "near"),
        )
        for animal, epoch in (("sim", "02_r1"), ("sim", "04_r2"), ("toy", "02_r1"))
        for detector in DETECTORS
        for i in range(4)
    ] + [
        event("02_r1", "baseline", 0, matched_event_key=key("kay", "02_r1", 0)),
    ]
    rejection = [
        {
            "animal": e["animal"],
            "epoch": e["epoch"],
            "detector": "state_space",
            "event_key": e["event_key"],
            "cohort": cohort,
            "membership": "unmatched",
            "stage": "no_candidate",
            "unknown_reason": "",
            "n_windows": 2,
        }
        for e in events
        if e["detector"] == "state_space"
        for cohort in ("memoryless", "memoryless_criteria")
    ]
    manifest, tables = build(events, rejection=rejection)
    manifest["epochs"]["sim20200101_06_r3_HPC"] = {"status": "failed", "error": "e"}
    run_dir = under_root(root, event_features_root) / "run01"
    inventory_dir = under_root(root, inventory_comparison_root) / "inventory01"
    memoryless_dir = under_root(root, memoryless_runs_root) / "memoryless01"
    for folder in (run_dir, inventory_dir, memoryless_dir):
        folder.mkdir(parents=True)
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    session = ["animal", "day", "epoch"]
    for (animal, day, epoch), _ in tables["features"].groupby(session):
        identifier = f"{animal}{day}_{epoch}_HPC"

        def of(frame: pd.DataFrame, session=(animal, day, epoch)) -> pd.DataFrame:
            mask = (frame[["animal", "day", "epoch"]] == session).all(axis=1)
            return frame[mask.to_numpy()].reset_index(drop=True)

        for name in feature_run.TABLE_DTYPES:
            write_table(of(tables[name]), output_path(identifier, run_dir, name))
        for name in ("cells", "directional"):
            write_table(
                of(tables[name]),
                output_path(identifier, inventory_dir, name),
            )
        write_table(
            of(tables["memoryless_events"]),
            memoryless_outputs(identifier, memoryless_dir)["events"],
        )
    return run_dir, inventory_dir.parent, memoryless_dir.parent


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("report")
    run_dir, inventory_root, memoryless_root = _write_run(tmp_path)
    # an earlier version of the report's outputs
    (run_dir / "report").mkdir()
    (run_dir / "report" / "evidence_vs_baseline_by_animal.csv").write_text("old")
    (tmp_path / "figures" / "run01" / "examples").mkdir(parents=True)
    (tmp_path / "figures" / "run01" / "evidence_vs_baseline.png").write_bytes(b"old")
    (tmp_path / "figures" / "run01" / "examples" / "kept.png").write_bytes(b"x")
    paths = report.write_report(
        run_dir,
        tmp_path / "figures",
        inventory_root=inventory_root,
        memoryless_root=memoryless_root,
        analyzed=[
            "sim20200101_02_r1_HPC",
            "sim20200101_04_r2_HPC",
            "toy20200101_02_r1_HPC",
            "sim20200101_06_r3_HPC",
            "sim20200101_08_r4_HPC",
        ],
    )
    return run_dir / "report", tmp_path / "figures" / "run01", paths


class TestTheReportOnARunOnDisk:
    def test_every_table_figure_and_caption_is_written(self, written):
        report_dir, figure_dir, paths = written

        for name in feature_report.TABLE_CAPTIONS:
            assert (report_dir / f"{name}.csv").exists(), name
        for name in feature_report.FIGURE_CAPTIONS:
            assert (figure_dir / name).exists(), name
        assert (figure_dir / "captions.md").exists()
        assert len(paths["tables"]) == len(feature_report.TABLE_CAPTIONS)
        assert len(paths["figures"]) == len(feature_report.FIGURE_CAPTIONS)
        # nothing of an earlier version is left beside them; examples are kept
        assert sorted(p.stem for p in report_dir.glob("*.csv")) == sorted(
            feature_report.TABLE_CAPTIONS
        )
        assert sorted(p.name for p in figure_dir.glob("*.png")) == sorted(
            feature_report.FIGURE_CAPTIONS
        )
        assert (figure_dir / "examples" / "kept.png").exists()

    def test_report_md_lists_every_table_and_states_the_unknowns(self, written):
        report_dir, _, _ = written

        text = (report_dir / "report.md").read_text()

        for name, caption in feature_report.TABLE_CAPTIONS.items():
            assert f"`{name}.csv`" in text
            assert caption in text
        for name in ("boundary_offsets", "match_strength", "recount"):
            for level in ("by_session", "by_animal"):
                assert f"inventory01/report/{name}_{level}.csv" in text, name
        assert "tracking confidence" in text.lower()
        assert SETTINGS["tracking_confidence"] in text
        assert "Widloski" in text
        assert f"SWR source {SETTINGS['swr_source']}" in text.split("## ")[0]
        # 3 ok, 1 failed, and 1 analyzed epoch outside the run
        assert "3 ok epochs, 1 failed, and 1 analyzed epochs" in text

    def test_the_tables_read_back_from_disk(self, written):
        report_dir, _, _ = written

        epochs = pd.read_csv(report_dir / "epochs.csv", keep_default_na=False)
        assert sorted(epochs.status) == ["failed", "ok", "ok", "ok"]
        timing = pd.read_csv(report_dir / "features_timing_by_animal.csv")
        assert set(timing.animal) == {"sim", "toy"}
        assert (
            row_of(timing, animal="sim", detector="kay", population="all").n_events == 8
        )


def test_main_reads_the_run_named(tmp_path, processed_data_root, monkeypatch):
    run_dir, _, _ = _write_run(processed_data_root)
    monkeypatch.setattr(report, "report_figure_root", lambda: tmp_path / "figures")
    monkeypatch.setattr(report, "analyzed_epoch_ids", lambda: [])

    report.main(["--run-id", "run01"])

    assert (run_dir / "report" / "report.md").exists()
    assert (tmp_path / "figures" / "run01" / "evidence_by_spikes.png").exists()
