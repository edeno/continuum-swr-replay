"""The runner's shared stage functions write the same tables as the content
series scripts' own functions did before they were shared: the old
functions are kept here, as they were but for the store (``series_io`` in
place of a bare pickle), and a run folder made with them and one made with
the shared ones hold byte-identical tables (simulated sessions,
``tests/support``). A fit stored as the old functions stored it, a bare
pickle, is refused by the reader now, saying so."""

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
from continuum_swr_replay.analysis.replay_models import series_runner as rs
from continuum_swr_replay.analysis.replay_models.content import (
    checks as cc,
)
from continuum_swr_replay.analysis.replay_models.content import (
    family as content_family,
)
from continuum_swr_replay.analysis.replay_models.content import fit as content_fit
from continuum_swr_replay.analysis.replay_models.content import (
    readings,
)
from continuum_swr_replay.runs import series_pieces as sp
from continuum_swr_replay.runs.io import json_ready
from continuum_swr_replay.tables.io import write_atomically
from scripts.replay_models.content import assess_content_series as assess_script
from scripts.replay_models.content import fit_content_series as fit_script
from scripts.replay_models.content import read_content_series as read_script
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
    path = sp.cohort_path(run_dir, piece.animal, piece.kind)
    sp.require_source(run_dir, sp.Piece("cohort", piece.animal), path)
    sessions = content_family.read_content_cohort(path)["cohort"]
    animal_fit, outputs = None, []
    for fit_by in plan.fit_bys:
        clock = time.perf_counter()
        fit = content_fit.fit_content_series(
            sessions,
            model=piece.model,
            kind=rs.KINDS[piece.kind],
            settings=plan.visit_settings(fit_by),
            animal_fit=animal_fit if fit_by != "animal" else None,
            table_sha256=rs.input_hashes(plan),
            collinearity=True,
        )
        seconds = time.perf_counter() - clock
        out = sp.fit_path(run_dir, piece.animal, piece.kind, piece.model, fit_by)
        out.parent.mkdir(parents=True, exist_ok=True)
        content_family.save_content_fit(fit, out, sessions)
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
    path = sp.fit_path(run_dir, piece.animal, piece.kind, piece.model, piece.fit_by)
    sp.require_source(
        run_dir, sp.Piece("fit", piece.animal, piece.kind, piece.model), path
    )
    rows = sp.cohort_path(run_dir, piece.animal, piece.kind)
    sp.require_source(run_dir, sp.Piece("cohort", piece.animal), rows)
    cohort = content_family.read_content_cohort(rows)["cohort"]
    fit = content_family.load_content_fit(path, cohort)
    folder = Path(run_dir) / "readings" / piece.name
    outputs = []
    for name, table in readings.reading_tables(fit, plan.seed, cohort).items():
        out = folder / f"{name}.parquet"
        rs.write_parquet(out, table, plan)
        rs.provenance(plan, piece, out)
        outputs.append(out)
    return outputs


def _old_summarize_piece(plan, piece, run_dir):
    read, complete = rs.completeness(run_dir, plan, ("read", "rates"), False)
    made, errors = series_readings.summaries(
        rs.gathered(run_dir, read),
        readings.CURVE_TABLES,
        content_family.rate_summaries,
        n_draws=plan.n_draws,
        seed=plan.seed,
    )
    made.update(readings.model_comparisons(made, errors))
    folder = Path(run_dir) / "summaries"
    return old_write_summaries(plan, piece, folder, made, errors, complete)


def _old_checks_piece(plan, piece, run_dir):
    fit_file = sp.fit_path(run_dir, piece.animal, piece.kind, piece.model, piece.fit_by)
    cohort_file = sp.cohort_path(run_dir, piece.animal, piece.kind)
    sp.require_source(
        run_dir, sp.Piece("fit", piece.animal, piece.kind, piece.model), fit_file
    )
    sp.require_source(run_dir, sp.Piece("cohort", piece.animal), cohort_file)
    cohort = content_family.read_content_cohort(cohort_file)["cohort"]
    fit = content_family.load_content_fit(fit_file, cohort)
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
    cohort = content_family.read_content_cohort(
        sp.cohort_path(folders["new"], "chimi", "no_swr")
    )["cohort"]
    # one stored now is read back whole, of its class
    new_fit = rs.FAMILIES["content"].load_fit(
        sp.fit_path(folders["new"], "chimi", "no_swr", "C1", "animal"), cohort
    )
    assert isinstance(new_fit, content_fit.ContentSeriesFit)
    old_fit = rs.FAMILIES["content"].load_fit(
        sp.fit_path(folders["old"], "chimi", "no_swr", "C1", "animal"), cohort
    )
    for new, old in zip(new_fit.records, old_fit.records, strict=True):
        np.testing.assert_array_equal(new.coef, old.coef)
    # a fit stored as a bare pickle, as before, is refused
    pickled = tmp_path / "pickled.fit.json"
    _old_save_fit(new_fit, pickled)
    with pytest.raises(ValueError, match="is not a stored fit"):
        rs.FAMILIES["content"].load_fit(pickled, cohort)
