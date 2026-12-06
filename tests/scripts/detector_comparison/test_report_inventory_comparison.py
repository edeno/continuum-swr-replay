"""The inventory comparison's report written by the script, into temporary folders.

The report runs on the tables the runner itself writes for its simulated
epochs, and on a run with no ok epoch. The tables' rules are tested in
``tests/analysis/detector_comparison/test_inventory_report.py``.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

import scripts.detector_comparison.report_inventory_comparison as report
from continuum_swr_replay.analysis.detector_comparison import (
    inventory_report,
    inventory_run,
)

# the runner's simulated run, built once for this module
from tests.integration.test_run_inventory_comparison import (  # noqa: F401
    ANIMAL,
    DAY,
    EPOCHS,
    NO_DECODE,
    SHIFTED,
    inputs,
    module_monkeypatch,
    run,
)

MEMORYLESS_INVENTORIES = {"memoryless", "memoryless_criteria"}


def test_a_run_with_no_ok_epoch_gives_empty_tables(tmp_path, monkeypatch):
    settings = json.loads(
        json.dumps(
            {
                "roster": dict(inventory_run.ROSTER),
                "cells": {
                    name: {"sources": sources, "against": against}
                    for name, (sources, against) in inventory_run.CELLS.items()
                },
                "comparisons": dict(inventory_run.COMPARISONS),
                "no_detector_time": inventory_run.CELL_DETECTORS,
                "recount": {"detector": "state_space"},
            }
        )
    )
    run_dir = tmp_path / "run01"
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "settings": settings,
                "epochs": {"sim20200101_02_r1_HPC": {"status": "failed", "error": "e"}},
            }
        )
    )
    monkeypatch.setattr(report, "analyzed_epoch_ids", lambda: [])

    written = report.write_report(run_dir, tmp_path / "figures")

    assert len(written["figures"]) == len(inventory_report.FIGURE_CAPTIONS)
    for name in inventory_report.TABLE_CAPTIONS:
        table = pd.read_csv(run_dir / "report" / f"{name}.csv")
        assert len(table) == (1 if name == "epochs" else 0), name


# The report on the runner's own tables: two ok epochs, two failed.


@pytest.fixture(scope="module")
def written(run, tmp_path_factory, module_monkeypatch):  # noqa: F811
    module_monkeypatch.setattr(
        report,
        "analyzed_epoch_ids",
        lambda: [*EPOCHS.values(), SHIFTED, NO_DECODE, "sim20200101_10_r5_HPC"],
    )
    figure_root = tmp_path_factory.mktemp("figures")
    report.write_report(run, figure_root)
    return run / "report", figure_root / run.name


@pytest.mark.slow
class TestTheReportOnTheRunnersTables:
    def test_every_table_figure_and_caption_is_written(self, written):
        report_dir, figure_dir = written

        for name in inventory_report.TABLE_CAPTIONS:
            assert (report_dir / f"{name}.csv").exists(), name
        for name in inventory_report.FIGURE_CAPTIONS:
            assert (figure_dir / name).exists(), name
        assert (report_dir / "report.md").exists()
        assert (figure_dir / "captions.md").exists()

    def test_every_caption_carries_the_pending_note(self, written):
        report_dir, figure_dir = written

        for caption in [
            *inventory_report.TABLE_CAPTIONS.values(),
            *inventory_report.FIGURE_CAPTIONS.values(),
        ]:
            assert inventory_report.PENDING in caption
        assert inventory_report.PENDING in (report_dir / "report.md").read_text()
        assert inventory_report.PENDING in (figure_dir / "captions.md").read_text()

    def test_failed_epochs_are_listed_and_unrun_ones_counted(self, written):
        report_dir, _ = written

        epochs = pd.read_csv(report_dir / "epochs.csv").set_index("epoch_id")
        assert epochs.status.to_dict() == {
            EPOCHS["02_r1"]: "ok",
            EPOCHS["04_r2"]: "ok",
            SHIFTED: "failed",
            NO_DECODE: "failed",
        }
        assert "1 analyzed epochs of the epoch register outside the run" in (
            (report_dir / "report.md").read_text()
        )
        assert "position span" in epochs.reason[SHIFTED]
        assert "FileNotFoundError" in epochs.reason[NO_DECODE]
        assert epochs.unavailable_detectors[EPOCHS["04_r2"]] == (
            "memoryless; memoryless_criteria"
        )
        assert epochs.pending[EPOCHS["04_r2"]] == inventory_report.PENDING
        assert pd.isna(epochs.pending[EPOCHS["02_r1"]])

    def test_the_pending_marks_of_the_cells_and_exclusion_tables(
        self,
        run,  # noqa: F811
        written,
    ):
        """Every row's mark follows the rule: a cell row is marked when its own
        detector or the cell's against set has a memoryless inventory, and a
        comparison when it holds one, the same on all its rows."""
        report_dir, _ = written
        settings = json.loads((run / "manifest.json").read_text())["settings"]

        def expected(detectors) -> str:
            return (
                inventory_report.PENDING
                if MEMORYLESS_INVENTORIES & set(detectors)
                else ""
            )

        for level in ("by_session", "by_animal"):
            cells = pd.read_csv(report_dir / f"cells_{level}.csv")
            assert len(cells) > 0
            want = [
                expected([detector, *settings["cells"][cell]["against"]])
                for cell, detector in zip(cells.cell, cells.detector, strict=True)
            ]
            assert cells.pending.fillna("").tolist() == want, level
            # both kinds occur, so the comparison is not vacuous
            assert set(want) == {"", inventory_report.PENDING}

            exclusion = pd.read_csv(report_dir / f"exclusion_{level}.csv")
            assert set(exclusion.comparison) == set(settings["comparisons"])
            want = [
                expected(settings["comparisons"][comparison])
                for comparison in exclusion.comparison
            ]
            assert exclusion.pending.fillna("").tolist() == want, level
            assert set(want) == {"", inventory_report.PENDING}
            assert (
                exclusion.assign(pending=exclusion.pending.fillna(""))
                .groupby("comparison")
                .pending.nunique()
                .eq(1)
                .all()
            )

    def test_the_criteria_twin_keeps_its_durations_and_its_sequence_cell(
        self,
        run,  # noqa: F811
        written,
    ):
        """The components leave memoryless_criteria out, but its compared
        events keep their duration rows, and it is a source of the sequences
        cell, pooled apart from memoryless."""
        report_dir, _ = written
        inventory = pd.read_parquet(run / f"{EPOCHS['02_r1']}_inventory.parquet")

        durations = pd.read_csv(
            report_dir / "native_durations_by_session.csv"
        ).set_index(["epoch", "detector"])
        compared = inventory[inventory.whole_event_speed_eligible]
        for detector in ("memoryless", "memoryless_criteria", "state_space"):
            assert (
                durations.n_events[("02_r1", detector)]
                == (compared.detector == detector).sum()
            ), detector
        assert durations.n_events[("02_r1", "memoryless_criteria")] == 2
        cells = pd.read_csv(report_dir / "cells_by_animal.csv").set_index(
            ["cell", "detector"]
        )
        sources = cells.loc["sequence_matched_by_no_trigger"]
        assert set(sources.index) == {
            "state_space",
            "memoryless",
            "memoryless_criteria",
        }
        assert sources.n_unmatched["memoryless_criteria"] == 2
        assert sources.pending["memoryless_criteria"] == inventory_report.PENDING

    def test_the_label_tables_list_the_session_without_memoryless(self, written):
        report_dir, _ = written

        paired = pd.read_csv(report_dir / "paired_labels_by_animal.csv")
        disagreement = pd.read_csv(
            report_dir / "definition_disagreement_by_animal.csv"
        ).set_index("cohort")

        assert set(paired.unavailable_sessions) == {f"{ANIMAL}{DAY}_04_r2"}
        assert disagreement.unavailable_sessions["memoryless"] == f"{ANIMAL}{DAY}_04_r2"
        assert pd.isna(disagreement.unavailable_sessions["state_space"])

    def test_the_animal_counts_are_the_session_counts_summed(self, run, written):  # noqa: F811
        report_dir, _ = written

        sessions = pd.concat(
            pd.read_parquet(run / f"{identifier}_counts.parquet")
            for identifier in EPOCHS.values()
        )
        animal = pd.read_csv(report_dir / "counts_by_animal.csv").set_index("detector")
        # kay looked in both epochs; memoryless only in the first
        assert (
            animal.n_native["kay"]
            == sessions[sessions.detector == "kay"].n_native.sum()
        )
        memoryless = animal.loc["memoryless"]
        assert memoryless.n_sessions == 1
        assert memoryless.unavailable_sessions == f"{ANIMAL}{DAY}_04_r2"
        assert memoryless.pending == inventory_report.PENDING
        assert pd.isna(animal.pending["kay"])
        assert animal.native_note["mua"] and animal.native_note["state_space"]

    def test_an_epoch_without_memoryless_reads_unknown_not_unmatched(
        self,
        run,  # noqa: F811
        written,
    ):
        report_dir, _ = written

        cells = pd.concat(
            pd.read_parquet(run / f"{identifier}_cells.parquet")
            for identifier in EPOCHS.values()
        )
        by_animal = pd.read_csv(report_dir / "cells_by_animal.csv").set_index(
            ["cell", "detector"]
        )
        for (cell, detector), row in by_animal.iterrows():
            source = cells[(cells.cell == cell) & (cells.detector == detector)]
            assert row.n_unmatched == (source.membership == "unmatched").sum()
            assert row.n_unknown == (source.membership == "unknown").sum()
        assert by_animal.n_unknown.sum() > 0

    def test_main_reads_the_run_named(self, run, tmp_path, monkeypatch):  # noqa: F811
        # ``run``'s data root is the one in use, so main finds the run by name
        monkeypatch.setattr(report, "report_figure_root", lambda: tmp_path / "figures")

        report.main(["--run-id", run.name])

        manifest = json.loads((run / "manifest.json").read_text())
        assert manifest["run_id"] == run.name
        assert (tmp_path / "figures" / run.name / "native_durations.png").exists()
