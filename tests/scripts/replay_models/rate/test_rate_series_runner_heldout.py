"""The held-out stage of the runner: each full-data fit of a compared model
that the plan does not hold is a piece of its own, the scoring pieces are one
per animal, kind, unit and fold and wait for those fits
(``Family.depends_on``), and the summary reads every fold piece. Simulated
sessions (``tests/support``)."""

from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models import series_comparison as sc
from continuum_swr_replay.analysis.replay_models.rate import (
    rate_series_comparison as rsc,
)
from scripts.replay_models.rate import _rate_series_run as rs
from scripts.replay_models.rate import assess_rate_series as assess
from scripts.replay_models.rate import fit_rate_series as fit_script
from scripts.replay_models.rate import launch_rate_series as launch
from tests.scripts.replay_models.rate.conftest import _plan, _status

MODELS = ["B0", "B1", "B2"]


def _options(penalties: str) -> list[str]:
    return ["--models", *MODELS, "--block-visits", "2", "--penalties", penalties]


def test_the_heldout_pieces_are_the_full_fits_and_the_folds(simulated, tmp_path):
    """B2 is not planned: one full-fit piece per animal and kind; the fold
    pieces wait for their animal's; the other stages' pieces keep their
    names. A plan without the animal unit holds no full-data fit."""
    plan = rs.read_plan(_plan(tmp_path, "--kinds", "swr", models=("B0", "B1")))
    tag = rs.heldout_tag(5, 2, "held", MODELS)
    names = [p.name for p in rs.pieces(plan, "heldout", tag)]
    full = ["chimi__swr__B2__animal", "j16__swr__B2__animal"]
    assert names == full + [
        f"{a}__swr__{f}__fold{k}"
        for a in ("chimi", "j16")
        for f in ("animal", "day")
        for k in range(5)
    ]
    fold = rs.Piece("heldout", "j16", "swr", None, "day", 3)
    family = rs.FAMILIES["rate"]
    assert family.depends_on(plan, fold, tag) == [
        rs.Piece("heldout", "j16", "swr", "B2", "animal")
    ]
    assert (
        family.depends_on(plan, rs.Piece("heldout", "j16", "swr", "B2", "animal"), tag)
        == []
    )
    assert family.depends_on(plan, rs.Piece("fit", "j16", "swr", "B0"), tag) == []
    assert [p.name for p in rs.pieces(plan, "fit")][:2] == [
        "chimi__swr__B0",
        "chimi__swr__B1",
    ]
    day = rs.read_plan(
        _plan(tmp_path / "day", "--kinds", "swr", "--fit-by", "day", models=("B0",))
    )
    one = rs.heldout_tag(3, 2, "reml", ["B0"])
    assert [p.name for p in rs.pieces(day, "heldout", one)][:2] == [
        "chimi__swr__B0__animal",
        "j16__swr__B0__animal",
    ]
    assert len(rs.pieces(day, "heldout", one)) == 2 + 2 * 3


def test_a_tag_of_other_models_is_known_from_the_runs_record(simulated, tmp_path):
    run_dir = _plan(tmp_path, "--kinds", "swr", models=("B0", "B1"))
    tag = rs.heldout_tag(5, 2, "held", ["B1", "B0"])
    rs.write_tag_models(run_dir, tag, ["B1", "B0"])
    del rs._TAG_MODELS[tag]  # a new process
    with pytest.raises(ValueError, match="are not known"):
        rs.tag_models("rate", tag)
    rs.read_tag_models(run_dir, tag)
    assert rs.tag_models("rate", tag) == ["B0", "B1"]
    assert rs.tag_models("rate", "") == rs.tag_models(
        "rate", rs.heldout_tag(5, 5, "reml", None)
    )


def _direct_gains(run_dir, plan, tag, settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The scores and gains of the stage made by ``heldout_scores`` (every
    fold at once) on the stored cohorts and full-data fits."""
    parts = []
    for animal in plan.animals:
        cohort = rs.read_cohort(run_dir, animal, "swr")["cohort"]
        fold = rs.Piece("heldout", animal, "swr", None, "animal", 0)
        full_fits = rs.heldout_full_fits(plan, run_dir, fold, MODELS, tag)
        for fit_by in plan.fit_bys:
            parts.append(
                sc.heldout_scores(
                    cohort,
                    family=rsc.RATE,
                    models=MODELS,
                    kind="SWR",
                    settings=plan.visit_settings(fit_by),
                    heldout=settings,
                    full_fits=full_fits,
                )
            )
    scores = pd.concat(parts, ignore_index=True)
    present = set(scores["model"])
    comparisons = [c for c in rsc.COMPARISONS if {c.model, c.against} <= present]
    return scores, sc.heldout_gains(scores, comparisons, rsc.COLUMNS)


@pytest.mark.slow
@pytest.mark.parametrize("penalties", ["held", "reml"])
def test_the_stage_gives_the_scores_and_gains_of_every_fold_at_once(
    simulated, tmp_path, penalties
):
    run_dir = _plan(tmp_path, "--kinds", "swr", models=("B0", "B1"))
    fit_script.main(["cohort", "--run-dir", str(run_dir)])
    fit_script.main(["fit", "--run-dir", str(run_dir)])
    common = ["--run-dir", str(run_dir), *_options(penalties)]
    assess.main(["heldout", *common])
    assess.main(["heldout_summary", *common])
    plan = rs.read_plan(run_dir)
    tag = rs.heldout_tag(5, 2, penalties, MODELS)
    scores, gains = _direct_gains(
        run_dir, plan, tag, sc.HeldoutSettings(block_visits=2, penalties=penalties)
    )
    folder = run_dir / "heldout" / tag / "summary"
    extra = ["partial", "animals_planned", "animals_read"]
    for name, expected in (("scores", scores), ("gains", gains)):
        stored = rs.without_labels(pd.read_parquet(folder / f"{name}.parquet"))
        # the same round trip as the stored table
        expected.to_parquet(tmp_path / f"{name}.parquet")
        pd.testing.assert_frame_equal(
            stored.drop(columns=extra), pd.read_parquet(tmp_path / f"{name}.parquet")
        )
    assert set(gains["comparison"]) == {"B1 against B0", "B2 against B1"}
    assert (scores["penalties"] == penalties).all()


def test_a_failed_full_fit_fails_its_folds_and_an_ok_one_is_not_made_again(
    simulated, tmp_path, monkeypatch
):
    run_dir = _plan(tmp_path, "--kinds", "swr", "--fit-by", "animal", models=("B0",))
    fit_script.main(["cohort", "--run-dir", str(run_dir)])
    fit_script.main(["fit", "--run-dir", str(run_dir)])
    models = ["--models", "B0", "B1", "--n-folds", "2", "--penalties", "held"]
    family = rs.FAMILIES["rate"]

    def failing(cohort, **options):
        if next(iter(cohort))[0] == "chimi":
            raise RuntimeError("chimi's full fit fails")
        return rsc.RATE.fit_series(cohort, **options)

    broken = dataclasses.replace(rsc.RATE, fit_series=failing)
    monkeypatch.setitem(
        rs.FAMILIES, "rate", dataclasses.replace(family, heldout=lambda: broken)
    )
    with pytest.raises(SystemExit):
        assess.main(["heldout", "--run-dir", str(run_dir), *models])
    tag = rs.heldout_tag(2, 5, "held", ["B0", "B1"])
    status = _status(run_dir, f"heldout__{tag}")
    assert status["chimi__swr__B1__animal"]["status"] == "failed"
    for k in range(2):
        error = status[f"chimi__swr__animal__fold{k}"]["error"]
        assert f"heldout__{tag}/chimi__swr__B1__animal, which failed" in error
    assert all(
        status[n]["status"] == "ok"
        for n in ("j16__swr__B1__animal", "j16__swr__animal__fold0")
    )
    full = rs.heldout_full_fit_path(
        run_dir, tag, rs.Piece("heldout", "j16", "swr", "B1", "animal")
    )
    before = full.stat().st_mtime_ns
    monkeypatch.setitem(rs.FAMILIES, "rate", family)
    counts = rs.run_stage(
        run_dir,
        "heldout",
        lambda plan, piece: rs.heldout_piece(
            plan, piece, run_dir, _parsed(run_dir, models)
        ),
        tag=tag,
    )
    # chimi's full fit and its two folds again; j16's three are finished
    assert counts == {"ok": 3, "failed": 0, "skipped": 3, "held": 0}
    assert full.stat().st_mtime_ns == before
    assess.main(["heldout_summary", "--run-dir", str(run_dir), *models])
    manifest = rs.manifest(run_dir)["stages"][f"heldout__{tag}"]
    assert manifest["planned"] == manifest["ok"] == 2 + 2 * 2


def _parsed(run_dir, words):
    return rs.command_parser("t", assess.STAGES).parse_args(
        ["heldout", "--run-dir", str(run_dir), *words]
    )


def test_the_launcher_counts_the_full_fits_and_the_folds(
    simulated, tmp_path, capsys, monkeypatch
):
    run_dir = _plan(tmp_path, "--kinds", "swr", models=("B0", "B1"))
    monkeypatch.setattr(launch.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(launch.os, "sched_getaffinity", lambda pid: set(range(32)))
    launch.main(["--run-dir", str(run_dir), "--stages", "heldout", "--models", *MODELS])
    out = capsys.readouterr().out
    assert "heldout: 22 pieces (0 finished)" in out  # 2 full fits, 2 x 2 x 5 folds
