"""The held-out stage of the runner: each full-data fit of a compared model
that the plan does not hold is a piece of its own, the scoring pieces are one
per animal, kind, unit and fold and wait for those fits
(``Family.depends_on``), and the summary reads every fold piece. Simulated
sessions (``tests/support``)."""

from __future__ import annotations

import dataclasses
import re

import pandas as pd
import pytest

from continuum_swr_replay.analysis.regression.sessions import NumericalFitFailure
from continuum_swr_replay.analysis.replay_models import series_comparison as sc
from continuum_swr_replay.analysis.replay_models import series_runner as rs
from continuum_swr_replay.analysis.replay_models.rate import (
    comparison as rsc,
)
from continuum_swr_replay.analysis.replay_models.rate import io as rate_io
from continuum_swr_replay.runs import series_pieces as sp
from scripts.replay_models import launch_series as launch
from scripts.replay_models.rate import assess_rate_series as assess
from scripts.replay_models.rate import fit_rate_series as fit_script
from tests.scripts.replay_models.rate.conftest import _plan, _status

MODELS = ["B0", "B1", "B2"]


def _options(penalties: str) -> list[str]:
    return ["--models", *MODELS, "--block-visits", "2", "--penalties", penalties]


def test_the_heldout_pieces_are_the_full_fits_and_the_folds(simulated, tmp_path):
    """B2 is not planned: one full-fit piece per animal and kind; the fold
    pieces wait for their animal's; the other stages' pieces keep their
    names. A plan without the animal unit holds no full-data fit."""
    plan = rs.read_plan(
        _plan(
            tmp_path, "--kinds", "swr", "--fit-by", "animal", "day", models=("B0", "B1")
        )
    )
    tag = rs.heldout_tag(5, 2, "held", MODELS)
    names = [p.name for p in rs.pieces(plan, "heldout", tag)]
    full = ["chimi__swr__B2__animal", "j16__swr__B2__animal"]
    assert names == full + [
        f"{a}__swr__{f}__fold{k}"
        for a in ("chimi", "j16")
        for f in ("animal", "day")
        for k in range(5)
    ]
    fold = sp.Piece("heldout", "j16", "swr", None, "day", 3)
    family = rs.FAMILIES["rate"]
    assert family.depends_on(plan, fold, tag) == [
        sp.Piece("heldout", "j16", "swr", "B2", "animal")
    ]
    assert (
        family.depends_on(plan, sp.Piece("heldout", "j16", "swr", "B2", "animal"), tag)
        == []
    )
    assert family.depends_on(plan, sp.Piece("fit", "j16", "swr", "B0"), tag) == []
    assert [p.name for p in rs.pieces(plan, "fit")][:2] == [
        "chimi__swr__B0",
        "chimi__swr__B1",
    ]
    day = rs.read_plan(
        _plan(tmp_path / "day", "--kinds", "swr", "--fit-by", "day", models=("B0",))
    )
    one = rs.heldout_tag(3, 2, "held", ["B0"])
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
        cohort = rate_io.read_cohort(sp.cohort_path(run_dir, animal, "swr"))["cohort"]
        fold = sp.Piece("heldout", animal, "swr", None, "animal", 0)
        full_fits = (
            None
            if settings.penalties == "reml"
            else rs.heldout_full_fits(plan, run_dir, fold, MODELS, tag, cohort)
        )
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
        stored = sp.without_labels(pd.read_parquet(folder / f"{name}.parquet"))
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
        run_dir, tag, sp.Piece("heldout", "j16", "swr", "B1", "animal")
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
    words = ["--run-dir", str(run_dir), "--stages", "heldout", "--models", *MODELS]
    launch.main([*words, "--penalties", "held"])
    out = capsys.readouterr().out
    # the default plan fits the animal unit only: 2 full fits, 2 x 1 x 5 folds
    assert "heldout: 12 pieces (0 finished)" in out
    launch.main(words)
    out = capsys.readouterr().out
    assert "heldout: 10 pieces (0 finished)" in out  # reml: the folds only


def test_under_reml_the_stage_has_no_full_fit_piece_and_no_parent(simulated, tmp_path):
    """Under "reml" a fold's fit reads no full-data fit: the stage plans the
    fold pieces only, and none waits for another; a plan without the animal
    unit needs no full fit either."""
    for extra in ((), ("--fit-by", "day")):
        plan = rs.read_plan(
            _plan(tmp_path / str(len(extra)), "--kinds", "swr", *extra, models=("B0",))
        )
        tag = rs.heldout_tag(5, 2, "reml", MODELS)
        planned = rs.pieces(plan, "heldout", tag)
        assert all(p.fold is not None for p in planned)
        assert len(planned) == 2 * len(plan.fit_bys) * 5
        assert all(rs.FAMILIES["rate"].depends_on(plan, p, tag) == [] for p in planned)
        assert rs.heldout_full_fit_pieces(plan, "j16", "swr", tag) == []


# --- The summary takes a unit with every fold or not at all -----------------------

TWO_FOLDS = ["--n-folds", "2", "--penalties", "held"]


def _fitted_run(tmp_path, models=("B0", "B1")):
    run_dir = _plan(tmp_path, "--kinds", "swr", "--fit-by", "animal", models=models)
    fit_script.main(["cohort", "--run-dir", str(run_dir)])
    fit_script.main(["fit", "--run-dir", str(run_dir)])
    return run_dir


def _with_fit_series(monkeypatch, fit_series):
    family = rs.FAMILIES["rate"]
    harness = dataclasses.replace(rsc.RATE, fit_series=fit_series)
    monkeypatch.setitem(
        rs.FAMILIES, "rate", dataclasses.replace(family, heldout=lambda: harness)
    )
    return family


def _summary_record(run_dir, tag):
    import json

    path = run_dir / "heldout" / tag / "summary" / "gains.provenance.json"
    return json.loads(path.read_text())


def test_a_unit_missing_a_fold_piece_is_left_out_whole(simulated, tmp_path):
    """On the tiny simulated run: chimi's fold 1 piece is not run. Without
    --allow-partial the summary refuses; with it, chimi's unit is left out
    whole (its fold 0 is not read either) and listed with the missing piece."""
    run_dir = _fitted_run(tmp_path)
    models = ["--models", "B0", "B1", *TWO_FOLDS]
    names = [f"{a}__swr__animal__fold{k}" for a in ("chimi", "j16") for k in (0, 1)]
    names.remove("chimi__swr__animal__fold1")
    assess.main(["heldout", "--run-dir", str(run_dir), *models, "--piece", *names])
    with pytest.raises(SystemExit):
        assess.main(["heldout_summary", "--run-dir", str(run_dir), *models])
    assess.main(
        ["heldout_summary", "--run-dir", str(run_dir), *models, "--allow-partial"]
    )
    tag = rs.heldout_tag(2, 5, "held", ["B0", "B1"])
    folder = run_dir / "heldout" / tag / "summary"
    scores = pd.read_parquet(folder / "scores.parquet")
    assert set(scores["animal"]) == {"j16"} and set(scores["fold"]) == {0, 1}
    gains = pd.read_parquet(folder / "gains.parquet")
    assert set(gains["animal"]) == {"j16"} and gains["partial"].all()
    assert set(gains["animals_read"]) == {"j16"}
    left = _summary_record(run_dir, tag)["units_left_out"]
    assert left == {
        "chimi__swr__animal": {"missing_fold_pieces": ["chimi__swr__animal__fold1"]}
    }


def test_a_model_never_fitted_in_a_unit_leaves_it_out_only_when_partial(
    simulated, tmp_path, monkeypatch
):
    """On the tiny simulated run: every B1 training fit of chimi is refused.
    Without --allow-partial the summary refuses, naming it; with it, chimi's
    unit is left out whole, listed with the check's message."""
    run_dir = _fitted_run(tmp_path)
    models = ["--models", "B0", "B1", *TWO_FOLDS]

    def fit_series(train, **options):
        unit = next(iter(train))[:1]
        if options["model"].name == "B1" and unit == ("chimi",):
            raise NumericalFitFailure(f"animal chimi: refused in {unit}", unit=unit)
        return rsc.RATE.fit_series(train, **options)

    _with_fit_series(monkeypatch, fit_series)
    assess.main(["heldout", "--run-dir", str(run_dir), *models])
    with pytest.raises(SystemExit):
        assess.main(["heldout_summary", "--run-dir", str(run_dir), *models])
    tag = rs.heldout_tag(2, 5, "held", ["B0", "B1"])
    error = _status(run_dir, f"heldout_summary__{tag}")["all"]["error"]
    assert re.search(r"every training fit .*animal SWR chimi.*'B1'", error)
    assess.main(
        ["heldout_summary", "--run-dir", str(run_dir), *models, "--allow-partial"]
    )
    tag = rs.heldout_tag(2, 5, "held", ["B0", "B1"])
    gains = pd.read_parquet(run_dir / "heldout" / tag / "summary" / "gains.parquet")
    assert set(gains["animal"]) == {"j16"} and gains["partial"].all()
    assert set(gains["animals_read"]) == {"j16"}
    record = _summary_record(run_dir, tag)
    (reason,) = record["units_left_out"]["chimi__swr__animal"].values()
    assert reason.startswith("every training fit of a model was refused")
    assert record["pieces_not_read"] == []


def test_a_summary_with_no_fold_piece_read_names_the_settings_folder(
    simulated, tmp_path, monkeypatch
):
    """On the tiny simulated run: the full fit of B2 is ok, every fold piece
    fails; the partial summary says no fold piece was read."""
    run_dir = _fitted_run(tmp_path)
    models = ["--models", "B0", "B1", "B2", *TWO_FOLDS]

    def fit_series(train, **options):
        if options.get("collinearity") is False:  # a fold's training fit
            raise RuntimeError("no fold fit")
        return rsc.RATE.fit_series(train, **options)

    _with_fit_series(monkeypatch, fit_series)
    with pytest.raises(SystemExit):
        assess.main(["heldout", "--run-dir", str(run_dir), *models])
    tag = rs.heldout_tag(2, 5, "held", ["B0", "B1", "B2"])
    status = _status(run_dir, f"heldout__{tag}")
    assert status["chimi__swr__B2__animal"]["status"] == "ok"
    with pytest.raises(SystemExit):
        assess.main(
            ["heldout_summary", "--run-dir", str(run_dir), *models, "--allow-partial"]
        )
    error = _status(run_dir, f"heldout_summary__{tag}")["all"]["error"]
    assert re.search(f"no fold piece of the heldout stage was read.*{tag}", error)
