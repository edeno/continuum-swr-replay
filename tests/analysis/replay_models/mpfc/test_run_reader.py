"""The mPFC run reader (``mpfc.run_reader``), on a tiny made-up run and the
held-out stage of its cross-validation written as the summary builder's and
Figure 7's tests write them: a complete reading of the requested rows, every
missing file named in one error, a partial table refused, a held-out stage of
other fits refused, the held-out summary required or optional, and the record
of what was read."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from continuum_swr_replay import paths, pinned_runs
from continuum_swr_replay.analysis.replay_models.mpfc import run_reader as mrr

ANIMALS = ("a1", "a2")
WHOLE = {
    "partial": False,
    "animals_planned": ",".join(ANIMALS),
    "animals_read": ",".join(ANIMALS),
}
PLAN = {
    "sessions": {a: [[a, "20200101", "02_r1"]] for a in ANIMALS},
    "kinds": [],
    "models": ["B6", "Q-kinds"],
    "settings": {"choice": "per_response"},
    "fit_bys": [],
    "response": "real",
    "inputs": {"event_table": {"sha256": "e"}},
}
SETTINGS = "folds5_block5_reml_models0"


def _summary(models=("Q-kinds", "joint"), terms=("k(E_swr)", "k(E_noswr)")):
    """A summary table: one row per model and term, read whole."""
    return pd.DataFrame(
        [{"model": m, "term": t, "estimate": 0.1} for m in models for t in terms]
    ).assign(**WHOLE)


def _heldout_tables() -> dict[str, pd.DataFrame]:
    row = {"model": "Q-kinds", "against": "Q-event", "base": "B6"}
    return {
        "gain_summary": pd.DataFrame([{**row, "estimate": 0.001}]).assign(**WHOLE),
        "animal_gains": pd.DataFrame(
            [{**row, "animal": a, "gain_per_spike": 0.001} for a in ANIMALS]
        ).assign(**WHOLE),
    }


def write_runs(root, found=None, heldout=None, heldout_plan=None, summary=True):
    """The fit's run and the cross-validation run under ``root``; the run's
    folder and the held-out stage's settings folder."""
    run_dir, cv = root / "fit__response-real", root / "cv__response-real"
    (run_dir / "summaries").mkdir(parents=True)
    tables = (
        {name: _summary() for name in (mrr.CELLS, mrr.KERNEL_CURVES)}
        if found is None
        else found
    )
    for name, table in tables.items():
        table.to_parquet(run_dir / "summaries" / f"{name}.parquet")
    (run_dir / "run.json").write_text(json.dumps(PLAN))
    stage = cv / "heldout" / SETTINGS
    (stage / "summary").mkdir(parents=True)
    (cv / "run.json").write_text(json.dumps(heldout_plan or PLAN))
    if summary:
        for name, table in (heldout or _heldout_tables()).items():
            table.to_parquet(stage / "summary" / f"{name}.parquet")
    return run_dir, stage


REQUEST = {
    "cells": mrr.Table(mrr.CELLS, ["Q-kinds"]),
    "joint_curves": mrr.Table(mrr.KERNEL_CURVES, ["joint"], ["k(E_swr)"]),
    "curves": mrr.Table(mrr.KERNEL_CURVES),
}


def test_a_complete_reading_holds_each_request_s_rows_and_the_heldout_summary(
    tmp_path,
):
    run_dir, stage = write_runs(tmp_path)
    reading = mrr.read_run(run_dir, stage, REQUEST)

    assert set(reading.tables) == set(REQUEST)
    assert set(reading.tables["cells"]["model"]) == {"Q-kinds"}
    joint = reading.tables["joint_curves"]
    assert set(zip(joint["model"], joint["term"], strict=True)) == {
        ("joint", "k(E_swr)")
    }
    assert len(reading.tables["curves"]) == 4  # every model and term
    assert set(reading.heldout) == set(mrr.HELDOUT_TABLES)
    assert reading.heldout_dir == stage
    assert reading.summaries_dir == run_dir / "summaries"
    assert reading.heldout_summary_dir == stage / "summary"
    # the plans, each summary file once in the order asked, the held-out tables
    assert reading.files == (
        run_dir / "run.json",
        stage.parents[1] / "run.json",
        run_dir / "summaries" / "cells.parquet",
        run_dir / "summaries" / "kernel_curves.parquet",
        stage / "summary" / "gain_summary.parquet",
        stage / "summary" / "animal_gains.parquet",
    )


def test_the_record_names_the_run_the_stage_and_every_file_read(tmp_path):
    run_dir, stage = write_runs(tmp_path)
    record = mrr.read_run(run_dir, stage, REQUEST).record()
    assert record == {
        "mpfc_series_run": "fit__response-real",
        "heldout_stage": f"cv__response-real/heldout/{SETTINGS}",
        "files": [
            "fit__response-real/run.json",
            "cv__response-real/run.json",
            "fit__response-real/summaries/cells.parquet",
            "fit__response-real/summaries/kernel_curves.parquet",
            f"cv__response-real/heldout/{SETTINGS}/summary/gain_summary.parquet",
            f"cv__response-real/heldout/{SETTINGS}/summary/animal_gains.parquet",
        ],
    }
    without = mrr.read_run(run_dir, None, REQUEST, heldout="optional").record()
    assert without["heldout_stage"] is None
    assert without["files"] == [
        "fit__response-real/summaries/cells.parquet",
        "fit__response-real/summaries/kernel_curves.parquet",
    ]


def test_every_missing_file_is_named_in_one_error(tmp_path):
    run_dir, stage = write_runs(tmp_path, found={mrr.CELLS: _summary()}, summary=False)
    with pytest.raises(FileNotFoundError) as refused:
        mrr.read_run(run_dir, stage, REQUEST)
    for name in ("kernel_curves.parquet", "gain_summary", "animal_gains"):
        assert name in str(refused.value)
    assert "cells.parquet" not in str(refused.value)


def test_a_partial_table_is_refused(tmp_path):
    partial = _summary().assign(partial=True)
    run_dir, stage = write_runs(
        tmp_path, found={mrr.CELLS: _summary(), mrr.KERNEL_CURVES: partial}
    )
    with pytest.raises(ValueError, match="'curves' is partial"):
        mrr.read_run(run_dir, stage, {"curves": REQUEST["curves"]})
    held = _heldout_tables()
    held["animal_gains"]["animals_read"] = "a1"
    run_dir, stage = write_runs(tmp_path / "b", heldout=held)
    with pytest.raises(ValueError, match="'animal_gains' is over the animals a1"):
        mrr.read_run(run_dir, stage, REQUEST)


def test_a_heldout_stage_of_other_fits_is_refused_for_both_callers(tmp_path):
    run_dir, stage = write_runs(tmp_path, heldout_plan={**PLAN, "models": ["B6"]})
    for heldout in ("required", "optional"):
        with pytest.raises(ValueError, match="differ in models"):
            mrr.read_run(run_dir, stage, REQUEST, heldout=heldout)


def test_the_heldout_summary_required_or_optional(tmp_path):
    run_dir, stage = write_runs(tmp_path, summary=False)
    # required: the missing summary is refused, a stage must be named
    with pytest.raises(FileNotFoundError, match="gain_summary"):
        mrr.read_run(run_dir, stage, REQUEST, heldout="required")
    with pytest.raises(ValueError, match="none was named"):
        mrr.read_run(run_dir, None, REQUEST, heldout="required")
    with pytest.raises(ValueError, match="heldout is one of"):
        mrr.read_run(run_dir, stage, REQUEST, heldout="maybe")
    # optional: no stage, or one without a summary, reads as none
    for given in (None, stage):
        reading = mrr.read_run(run_dir, given, REQUEST, heldout="optional")
        assert reading.heldout is None and reading.heldout_dir is None
        assert reading.heldout_summary_dir is None
    # optional, a summary made before the animal unit is refused
    held = _heldout_tables()
    del held["animal_gains"]
    run_dir, stage = write_runs(tmp_path / "b", heldout=held)
    with pytest.raises(ValueError, match="animal_gains.*heldout_summary"):
        mrr.read_run(run_dir, stage, REQUEST, heldout="optional")


def test_a_table_outside_the_catalog_is_refused():
    with pytest.raises(ValueError, match="not a summary table"):
        mrr.Table("cell_counts")


def test_the_pinned_folders_are_the_pins(processed_data_root):
    run_dir, stage = mrr.pinned_folders()
    run, settings = pinned_runs.MPFC_SERIES_HELDOUT
    assert run_dir == paths.mpfc_series_root() / pinned_runs.MPFC_SERIES_RUN
    assert stage == paths.mpfc_series_root() / run / "heldout" / settings


def test_a_checks_folder_is_named_as_the_checks_stage_names_its_piece(tmp_path):
    """``family.checks_dir``: the folder the checks stage writes a day's and
    model's tables to (``stages.checks_piece``), which Figure 7 reads."""
    from continuum_swr_replay.analysis.replay_models.mpfc import family as msf
    from continuum_swr_replay.runs import series_pieces as sp

    folder = msf.checks_dir(tmp_path, "j16", "20210701", "Q-kinds")
    piece = sp.Piece("checks", "j16", model="Q-kinds", fit_by="20210701")
    assert folder == tmp_path / "checks" / piece.name
    assert folder.name == "j16__Q-kinds__20210701"
