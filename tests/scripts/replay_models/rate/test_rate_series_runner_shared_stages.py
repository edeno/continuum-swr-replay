"""The runner's shared stage functions (``series_runner.fit_piece``,
``read_piece``, ``summarize_piece``, ``checks_piece``) write the same tables
as the rate series scripts' own functions did before they were shared: the
old functions are kept here, as they were, and a run folder made with them
and one made with the shared ones hold byte-identical tables (simulated
sessions, ``tests/support``)."""

from __future__ import annotations

import time
from argparse import Namespace
from pathlib import Path

from continuum_swr_replay.analysis.replay_models import series_runner as rs
from continuum_swr_replay.analysis.replay_models.rate import event_kind_model as ekm
from continuum_swr_replay.analysis.replay_models.rate import (
    family as rate_family,
)
from continuum_swr_replay.analysis.replay_models.rate import fit as rate_fit
from continuum_swr_replay.analysis.replay_models.rate import io as rate_io
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.analysis.replay_models.rate.checks import (
    series_checks,
)
from continuum_swr_replay.runs import series_pieces as sp
from continuum_swr_replay.runs.io import write_json
from scripts.replay_models.rate import assess_rate_series as assess
from scripts.replay_models.rate import fit_rate_series as fit_script
from scripts.replay_models.rate import read_rate_series as read_script
from tests.scripts.replay_models.rate.conftest import _plan

# --- The rate scripts' functions before the stages were shared -----------------------

_OLD_DESIGNS: dict = {}


def _old_fit_one(cohort, kind, model, settings, table_sha256, animal_fit):
    if kind == "kind":
        return ekm.fit_event_kind(
            cohort,
            model=model,
            settings=settings,
            table_sha256=table_sha256,
            animal_fit=animal_fit,
            collinearity=True,
        )
    return rate_fit.fit_visit_rate(
        cohort,
        model=model,
        kind=rs.KINDS[kind],
        settings=settings,
        table_sha256=table_sha256,
        animal_fit=animal_fit,
        collinearity=True,
    )


def _old_fit_piece(plan, piece, run_dir):
    cohort_file = sp.cohort_path(run_dir, piece.animal, piece.kind)
    sp.require_source(run_dir, sp.Piece("cohort", piece.animal), cohort_file)
    cohort = rate_io.read_cohort(cohort_file)["cohort"]
    if piece.kind != "kind":
        if _OLD_DESIGNS.get("animal") != piece.animal:
            _OLD_DESIGNS.clear()
            _OLD_DESIGNS.update(animal=piece.animal, cache=rate_models.DesignCache())
        cohort = rate_fit.prepare_cohort(cohort, cache=_OLD_DESIGNS["cache"])
    animal_fit, outputs = None, []
    for fit_by in plan.fit_bys:
        clock = time.perf_counter()
        fit = _old_fit_one(
            cohort,
            piece.kind,
            piece.model,
            plan.visit_settings(fit_by),
            rs.input_hashes(plan),
            animal_fit if fit_by != "animal" else None,
        )
        seconds = time.perf_counter() - clock
        path = sp.fit_path(run_dir, piece.animal, piece.kind, piece.model, fit_by)
        path.parent.mkdir(parents=True, exist_ok=True)
        rate_io.save_fit(fit, path, cohort)
        rs.provenance(
            plan,
            piece,
            path,
            {
                "fit_by": fit_by,
                "fit_seconds": seconds,
                "statuses": [r.status for r in fit.records],
                "collinearity": "measure",
                "cohort": str(cohort_file),
            },
        )
        outputs.append(path)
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
    cohort = rate_io.read_cohort(rows)["cohort"]
    fit = rate_io.load_fit(path, cohort)
    folder = Path(run_dir) / "readings" / piece.name
    outputs = []
    for name, table in rate_family.reading_tables(fit, plan.seed, cohort).items():
        path = folder / f"{name}.parquet"
        rs.write_parquet(path, table, plan)
        rs.provenance(plan, piece, path)
        outputs.append(path)
    return outputs


def old_write_summaries(plan, piece, folder, made, errors, complete):
    """The summarize loop both families' read scripts had."""
    outputs = []
    for name, table in made.items():
        path = folder / f"{name}.parquet"
        rs.write_parquet(path, table.assign(**complete["columns"]), plan)
        rs.provenance(
            plan,
            piece,
            path,
            {
                "partial": complete["columns"]["partial"],
                "pieces_not_read": complete["pieces_not_read"],
            },
        )
        outputs.append(path)
    write_json(folder / "errors.json", errors, indent=2)
    sp.record_output(folder / "errors.json")
    if errors:
        raise RuntimeError(f"{len(errors)} summaries failed: {sorted(errors)}")
    return outputs


def _old_summarize_piece(plan, piece, run_dir):
    read, complete = rs.completeness(run_dir, plan, ("read", "rates"), False)
    made, errors = rate_family.summaries(rs.gathered(run_dir, read), plan)
    folder = Path(run_dir) / "summaries"
    return old_write_summaries(plan, piece, folder, made, errors, complete)


def _old_checks_piece(plan, piece, run_dir):
    fit_file = sp.fit_path(run_dir, piece.animal, piece.kind, piece.model, piece.fit_by)
    cohort_file = sp.cohort_path(run_dir, piece.animal, piece.kind)
    sp.require_source(
        run_dir, sp.Piece("fit", piece.animal, piece.kind, piece.model), fit_file
    )
    sp.require_source(run_dir, sp.Piece("cohort", piece.animal), cohort_file)
    cohort = rate_io.read_cohort(cohort_file)["cohort"]
    fit = rate_io.load_fit(fit_file, cohort)
    checks = series_checks(fit, cohort)
    outputs = []
    for name in ("time_rescaling", "residuals", "visit_influence"):
        path = Path(run_dir) / "checks" / piece.name / f"{name}.parquet"
        rs.write_parquet(path, getattr(checks, name), plan)
        rs.provenance(plan, piece, path)
        outputs.append(path)
    return outputs


def _old_checks_summary_piece(plan, piece, run_dir):
    args = Namespace(allow_partial=False)
    return rs.summarize_checks(
        plan, piece, run_dir, args, ("time_rescaling", "residuals", "visit_influence")
    )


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
    "checks": assess,
    "checks_summary": assess,
}


# --- The comparison --------------------------------------------------------------------


def tables_of(run_dir: Path) -> dict[str, bytes]:
    """Every stored table and records file of a run folder, by its path in
    the folder."""
    return {
        str(path.relative_to(run_dir)): path.read_bytes()
        for pattern in ("readings/*/*.parquet", "summaries/*", "checks/*/*.parquet")
        for path in sorted(run_dir.glob(pattern))
        if path.suffix in (".parquet", ".json") and ".provenance" not in path.name
    } | {
        str(path.relative_to(run_dir)): path.read_bytes()
        for path in sorted(run_dir.glob("fits/*.records.jsonl"))
    }


def assert_same_tables(old: Path, new: Path) -> None:
    before, after = tables_of(old), tables_of(new)
    assert before and set(before) == set(after)
    differ = sorted(name for name in before if before[name] != after[name])
    assert not differ, differ


def test_the_shared_stages_write_the_rate_scripts_tables(simulated, tmp_path):
    folders = {}
    for which in ("old", "new"):
        run_dir = _plan(tmp_path / which, "--kinds", "swr", "kind", models=("B0", "B2"))
        fit_script.main(["cohort", "--run-dir", str(run_dir)])
        rs._COHORT.clear()
        rate_family._DESIGNS.clear()
        _OLD_DESIGNS.clear()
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
