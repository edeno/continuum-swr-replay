"""The runner's shared stage functions write the same tables as the content
series scripts' own functions did before they were shared: the old
functions (a fit stored as a bare pickle and read back with
``pd.read_pickle``) are kept here, as they were, and a run folder made with
them and one made with the shared ones hold byte-identical tables
(simulated sessions, ``tests/support``). A fit stored by the old function,
without ``series_io``'s header, is refused by the reader now, saying so."""

from __future__ import annotations

import dataclasses
import json
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models import series_readings
from continuum_swr_replay.analysis.replay_models.content import content_series as cs
from continuum_swr_replay.analysis.replay_models.content import (
    content_series_checks as cc,
)
from continuum_swr_replay.runs.io import json_ready
from continuum_swr_replay.tables.io import write_atomically
from scripts.replay_models.content import assess_content_series as assess_script
from scripts.replay_models.content import fit_content_series as fit_script
from scripts.replay_models.content import read_content_series as read_script
from scripts.replay_models.rate import _rate_series_run as rs
from tests.scripts.replay_models.content.test_content_series_runner import (  # noqa: F401
    _plan,
    simulated,
    tables,
)
from tests.scripts.replay_models.rate.test_rate_series_runner_shared_stages import (
    assert_same_tables,
    old_write_summaries,
)

# --- The content scripts' functions before the stages were shared --------------------


def _old_save_fit(fit, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomically(path, lambda temporary: pd.to_pickle(fit, temporary))
    records = path.with_name(f"{path.stem}.records.jsonl")
    lines = "".join(
        json.dumps(json_ready(dataclasses.asdict(r)), allow_nan=False) + "\n"
        for r in fit.records
    )
    write_atomically(records, lambda temporary: Path(temporary).write_text(lines))
    return records


def _old_fit_piece(plan, piece, run_dir):
    path = rs.cohort_path(run_dir, piece.animal, piece.kind)
    rs.require_source(run_dir, rs.Piece("cohort", piece.animal), path)
    sessions = pd.read_pickle(path)["cohort"]
    animal_fit, outputs = None, []
    for fit_by in plan.fit_bys:
        clock = time.perf_counter()
        fit = cs.fit_content_series(
            sessions,
            model=piece.model,
            kind=rs.KINDS[piece.kind],
            settings=plan.visit_settings(fit_by),
            animal_fit=animal_fit if fit_by != "animal" else None,
            table_sha256=rs.input_hashes(plan),
            collinearity=True,
        )
        seconds = time.perf_counter() - clock
        out = rs.fit_path(run_dir, piece.animal, piece.kind, piece.model, fit_by)
        _old_save_fit(fit, out)
        rs.provenance(
            plan,
            piece,
            out,
            {
                "fit_by": fit_by,
                "fit_seconds": seconds,
                "statuses": [r.status for r in fit.records],
                "collinearity": "measure",
                "cohort": str(path),
            },
        )
        outputs.append(out)
        if fit_by == "animal":
            animal_fit = fit
    return outputs


def _old_read_piece(plan, piece, run_dir):
    path = rs.fit_path(run_dir, piece.animal, piece.kind, piece.model, piece.fit_by)
    rs.require_source(
        run_dir, rs.Piece("fit", piece.animal, piece.kind, piece.model), path
    )
    fit = pd.read_pickle(path)
    rows = rs.cohort_path(run_dir, piece.animal, piece.kind)
    rs.require_source(run_dir, rs.Piece("cohort", piece.animal), rows)
    cohort = pd.read_pickle(rows)["cohort"]
    folder = Path(run_dir) / "readings" / piece.name
    outputs = []
    for name, table in read_script.reading_tables(fit, plan.seed, cohort).items():
        out = folder / f"{name}.parquet"
        rs.write_parquet(out, table, plan)
        rs.provenance(plan, piece, out)
        outputs.append(out)
    return outputs


def _old_summarize_piece(plan, piece, run_dir):
    read, complete = rs.completeness(run_dir, plan, ("read", "rates"), False)
    made, errors = series_readings.summaries(
        rs.gathered(run_dir, read),
        read_script.CURVE_TABLES,
        read_script.rate_summaries,
        n_draws=plan.n_draws,
        seed=plan.seed,
    )
    made.update(read_script.model_comparisons(made, errors))
    folder = Path(run_dir) / "summaries"
    return old_write_summaries(plan, piece, folder, made, errors, complete)


def _old_checks_piece(plan, piece, run_dir):
    fit_file = rs.fit_path(run_dir, piece.animal, piece.kind, piece.model, piece.fit_by)
    cohort_file = rs.cohort_path(run_dir, piece.animal, piece.kind)
    rs.require_source(
        run_dir, rs.Piece("fit", piece.animal, piece.kind, piece.model), fit_file
    )
    rs.require_source(run_dir, rs.Piece("cohort", piece.animal), cohort_file)
    fit = pd.read_pickle(fit_file)
    cohort = pd.read_pickle(cohort_file)["cohort"]
    checks = cc.content_checks(fit, cohort)
    outputs = []
    for name in cc.CHECK_TABLES:
        path = Path(run_dir) / "checks" / piece.name / f"{name}.parquet"
        rs.write_parquet(path, getattr(checks, name), plan)
        rs.provenance(plan, piece, path)
        outputs.append(path)
    return outputs


def _old_checks_summary_piece(plan, piece, run_dir):
    args = Namespace(allow_partial=False)
    return rs.summarize_checks(plan, piece, run_dir, args, cc.CHECK_TABLES)


OLD = {
    "fit": _old_fit_piece,
    "read": _old_read_piece,
    "summarize": _old_summarize_piece,
    "checks": _old_checks_piece,
    "checks_summary": _old_checks_summary_piece,
}
#: The scripts that run each stage now.
SCRIPTS = {
    "fit": fit_script,
    "read": read_script,
    "rates": read_script,
    "summarize": read_script,
    "checks": assess_script,
    "checks_summary": assess_script,
}


def test_the_shared_stages_write_the_content_scripts_tables(simulated, tmp_path):  # noqa: F811
    folders = {}
    for which in ("old", "new"):
        run_dir = _plan(
            tmp_path / which,
            "--kinds",
            "no_swr",
            "--animals",
            "chimi",
            response="simulated:every_effect:4",
            models=("C1", "C6"),
        )
        fit_script.main(["cohort", "--run-dir", str(run_dir)])
        for stage in ("fit", "read", "rates", "summarize", "checks", "checks_summary"):
            if which == "new" or stage == "rates":
                SCRIPTS[stage].main([stage, "--run-dir", str(run_dir)])
            else:
                counts = rs.run_stage(
                    run_dir,
                    stage,
                    lambda plan, piece, stage=stage, run_dir=run_dir: OLD[stage](
                        plan, piece, run_dir
                    ),
                    options={"collinearity": "measure"} if stage == "fit" else None,
                )
                assert counts["failed"] == 0
        folders[which] = run_dir
    assert_same_tables(folders["old"], folders["new"])
    # a fit stored before the content fits had series_io's header is refused
    old_fit = rs.fit_path(folders["old"], "chimi", "no_swr", "C1", "animal")
    with pytest.raises(ValueError, match="is not a stored fit of format 2"):
        rs.FAMILIES["content"].load_fit(old_fit)
    # one stored now is read back whole, of its class
    new_fit = rs.FAMILIES["content"].load_fit(
        rs.fit_path(folders["new"], "chimi", "no_swr", "C1", "animal")
    )
    assert isinstance(new_fit, cs.ContentSeriesFit)
    for new, old in zip(new_fit.records, pd.read_pickle(old_fit).records, strict=True):
        np.testing.assert_array_equal(new.coef, old.coef)
