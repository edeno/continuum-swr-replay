"""The content series runner: the rate series runner's plan, pieces and run
folder serving a second family, on simulated sessions."""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import partial

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_definition.analysis_rules import (
    analysis_rules,
)
from continuum_swr_replay.analysis.regression.record import PenaltySet
from continuum_swr_replay.analysis.replay_models import content_cohort as cc
from continuum_swr_replay.analysis.replay_models import series_comparison as sc
from continuum_swr_replay.analysis.replay_models import series_runner as rs
from continuum_swr_replay.analysis.replay_models import visit_cohort as vc
from continuum_swr_replay.analysis.replay_models import visit_tables as vt
from continuum_swr_replay.analysis.replay_models.content import (
    comparison as cs_comparison,
)
from continuum_swr_replay.analysis.replay_models.content import design as content_design
from continuum_swr_replay.analysis.replay_models.content import (
    family as content_family,
)
from continuum_swr_replay.analysis.replay_models.content import models as content_models
from continuum_swr_replay.analysis.replay_models.content import plain_shares as ps
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.data_loaders import epoch_register
from continuum_swr_replay.runs import series_pieces as sp
from scripts.replay_models.content import assess_content_series as assess_script
from scripts.replay_models.content import fit_content_series as fit_script
from scripts.replay_models.content import read_content_series as read_script
from tests.scripts.replay_models.rate.conftest import COMMIT, KEYS, write_register
from tests.support._content_series_tables import synthetic_sessions


def _tables(n_visits: int) -> tuple[vt.ContentTables, Callable]:
    """The content tables of simulated sessions of ``n_visits`` visits each,
    and their rate bins."""
    table, experiences, visits = synthetic_sessions(
        tuple(KEYS), n_visits=n_visits, seed=8, no_overlap=True
    )
    event_arms = {
        tuple(str(v) for v in key): part
        for key, part in table.groupby(["animal", "session_date", "epoch"])
    }
    by_session = {
        tuple(key): part
        for key, part in visits.groupby(["animal", "session_date", "epoch"])
    }
    return vt.ContentTables(
        event_arms=event_arms,
        experiences_of=lambda key: experiences[key],
        visits_of=lambda key: by_session[key],
        not_at_risk_of=partial(_not_at_risk, event_arms),
        inputs={},
    ), partial(_bins, event_arms, experiences)


@pytest.fixture(scope="module")
def tables() -> tuple[vt.ContentTables, Callable]:
    return _tables(50)


@pytest.fixture(scope="module")
def longer_tables() -> tuple[vt.ContentTables, Callable]:
    """Sessions long enough that half of one holds the joint model's fit of a
    day: at 50 visits the fitter refuses three of the four day fits of two
    folds, and makes the animal's penalty search again after each."""
    return _tables(100)


def _not_at_risk(event_arms, key, kind, cap=None, exclusions=None) -> pd.DataFrame:
    """A stand-in for the rate design's list (these sessions have no stops):
    the first No SWR event of the first session, on a stop's first sample."""
    listed = pd.DataFrame({"event_start_s": [], "reason": [], "in_default_set": []})
    if key == tuple(KEYS[0]) and kind == "No SWR":
        table = event_arms[key]
        first = table.loc[~table["is_swr"].astype(bool), "event_start_s"].min()
        listed = pd.DataFrame(
            {
                "event_start_s": [first],
                "reason": ["stop_start"],
                "in_default_set": [True],
            }
        )
    return listed


def _bins(event_arms, experiences, key, kind) -> rate_models.CohortRows:
    """A stand-in for the rate design's bins of a session and kind (these
    sessions have no stops): one bin for each start the design counts (the
    events that start inside a visit, less :func:`_not_at_risk`'s), ending
    at the start (at most 10 ms long, and not past half the way back to the
    start before), with a quarter second at risk."""
    events = event_arms[key].groupby("event_id").first()
    events = events[
        (events["is_swr"].astype(bool) == (kind == "SWR"))
        & events["visit_context"].isin(["in_visit", "spans_visit_end"])
    ]
    listed = _not_at_risk(event_arms, key, kind)["event_start_s"]
    events = events[~events["event_start_s"].isin(listed)].sort_values("event_start_s")
    visit = events["well_visit_id"].to_numpy(dtype=int)
    start = events["event_start_s"].to_numpy(dtype=float)
    width = np.minimum(0.01, np.diff(start, prepend=-np.inf) / 2)
    pump = experiences[key]["reward_on_time"].to_numpy(dtype=float)[visit]
    rows = pd.DataFrame(
        {
            "bin_start_s": start - width,
            "bin_end_s": start,
            rate_models.RESPONSE: 1.0,
            rate_models.EXPOSURE: 0.25,
            cc.VISIT: visit,
            cc.ARRIVAL: events[cc.ARRIVAL].to_numpy(dtype=float),
            cc.LEAVING: events[cc.LEAVING].to_numpy(dtype=float),
            cc.VISIT_REWARDED: experiences[key]["is_reward"].to_numpy(dtype=float)[
                visit
            ],
            cc.REWARD: (start >= pump).astype(float),
        }
    )
    return rate_models.CohortRows(kind, rows, {})


def test_the_cohort_leaves_out_the_events_the_rate_design_does_not_count(
    simulated, tmp_path
):
    run_dir = _plan(tmp_path, "--animals", "chimi", models=("joint:prev",))
    _run(run_dir, fit_script, "cohort")
    key = tuple(KEYS[0])
    table = simulated.event_arms[key]
    first = table.loc[~table["is_swr"].astype(bool), "event_start_s"].min()
    stored = content_family.read_content_cohort(
        sp.cohort_path(run_dir, "chimi", "no_swr")
    )
    rows = stored["cohort"][key]
    assert first not in set(rows[cc.EVENT_START])
    left = stored[cc.NOT_AT_RISK_LEFT_OUT]
    assert left["/".join(key)] == {"events": 1, "by_reason": {"stop_start": 1}}
    assert all(v["events"] == 0 for k, v in left.items() if k != "/".join(key))
    swr = content_family.read_content_cohort(sp.cohort_path(run_dir, "chimi", "swr"))
    assert all(v["events"] == 0 for v in swr[cc.NOT_AT_RISK_LEFT_OUT].values())
    in_table = table.loc[~table["is_swr"].astype(bool)]
    in_table = in_table[in_table["visit_context"].isin(["in_visit", "spans_visit_end"])]
    assert rows[cc.UNIT].nunique() == in_table["event_id"].nunique() - 1
    # one reference event length for every run: a run of one animal takes it
    # over every session of the table, not over its own sessions
    whole = cc.reference_log_duration(pd.concat(simulated.event_arms.values()))
    own = cc.reference_log_duration(
        pd.concat(v for k, v in simulated.event_arms.items() if k[0] == "chimi")
    )
    assert whole != own
    assert stored["reference_log_duration"] == whole


def test_the_reference_event_length_is_over_the_registers_analyzed_epochs(
    simulated, tmp_path, monkeypatch
):
    excluded = KEYS[3]
    register = write_register(tmp_path / "register.csv", first_exposure=excluded)
    monkeypatch.setattr(epoch_register, "REGISTER_PATH", register)
    table = pd.concat(simulated.event_arms.values(), ignore_index=True)
    analyzed = cc.reference_log_duration(
        pd.concat(v for k, v in simulated.event_arms.items() if k != tuple(excluded))
    )
    assert vt.register_reference_log_duration(table) == analyzed
    assert analyzed != cc.reference_log_duration(table)


def test_the_rate_designs_list_is_read_from_the_rate_tables():
    from tests.support._event_history_simulation import simulate_session

    s = simulate_session(tuple(KEYS[0]), n_visits=20, seed=3)
    tables = vt.Tables(
        stops={tuple(KEYS[0]): s.stop_table},
        events={tuple(KEYS[0]): s.events},
        excluded={tuple(KEYS[0]): s.excluded_intervals},
        qvals=None,
        experiences_of=lambda key: s.port_experiences,
        inputs={},
    )
    for kind in ("SWR", "No SWR"):
        listed = vt.session_not_at_risk(tables, tuple(KEYS[0]), kind)
        counts = vc.cohort_rows(
            s.stop_table,
            s.events,
            s.port_experiences,
            kind=kind,
            excluded_intervals=s.excluded_intervals,
        ).counts
        assert len(listed) == counts["starts_not_at_risk"]
        assert list(listed.columns) == ["event_start_s", "reason", "in_default_set"]


def _simulate(tables, monkeypatch, tmp_path_factory) -> vt.ContentTables:
    """Make the runner read ``tables`` in place of the stored ones."""
    register = tmp_path_factory.mktemp("register") / "epoch_register.csv"
    monkeypatch.setattr(epoch_register, "REGISTER_PATH", write_register(register))
    tables, bins = tables
    monkeypatch.setattr(vt, "load_content_tables", lambda: tables)
    monkeypatch.setattr(content_family, "bins_source", lambda plan: bins)
    monkeypatch.setattr(rs, "code_state", lambda: {"commit": COMMIT, "dirty": False})
    return tables


@pytest.fixture
def simulated(tables, monkeypatch, tmp_path_factory):
    return _simulate(tables, monkeypatch, tmp_path_factory)


@pytest.fixture
def longer_simulated(longer_tables, monkeypatch, tmp_path_factory):
    return _simulate(longer_tables, monkeypatch, tmp_path_factory)


def _plan(tmp_path, *extra, response="simulated:nothing:3", models=("C1",)):
    return content_family.make_plan(
        [
            "plan",
            "--run-id",
            "t",
            "--response",
            response,
            "--output-root",
            str(tmp_path),
            "--models",
            *models,
            "--n-draws",
            "50",
            *extra,
        ]
    )


def test_the_planner_lists_the_content_pieces_of_a_tiny_cohort(simulated, tmp_path):
    run_dir = _plan(tmp_path, "--fit-by", "animal", "day", models=("C1", "joint:unc"))
    plan = rs.read_plan(run_dir)
    assert plan.family == "content"
    assert run_dir.name == "t__response-simulated-nothing-3"
    assert [p.name for p in rs.pieces(plan, "cohort")] == ["chimi", "j16"]
    fits = [p.name for p in rs.pieces(plan, "fit")]
    assert fits == [
        f"{a}__{k}__{m}"
        for a in ("chimi", "j16")
        for k in ("swr", "no_swr")
        for m in ("C1", "joint_unc")
    ]
    reads = rs.pieces(plan, "read")
    assert len(reads) == len(fits) * 2  # the animal and the day
    assert [p.name for p in rs.pieces(plan, "summarize")] == ["all"]
    assert rs.pieces(plan, "checks") == []  # no model checked (C6, joint)
    assert [p.name for p in rs.pieces(plan, "rates")] == [
        f"{a}__{k}" for a in ("chimi", "j16") for k in ("swr", "no_swr")
    ]
    # the held-out stage with the default models and penalties ("reml"): the
    # scores of each animal, kind, unit and fold; under "held" first a
    # full-data fit piece per animal, kind and compared model the plan does
    # not hold
    assert len(rs.pieces(plan, "heldout")) == 2 * 2 * 2 * 5
    planned = {"C1", "joint:unc"}
    n_full = sum(m.name not in planned for m in cs_comparison.compared_models())
    held = rs.heldout_tag(5, 5, "held", None, "content")
    assert len(rs.pieces(plan, "heldout", held)) == 2 * 2 * n_full + 2 * 2 * 2 * 5
    with pytest.raises(SystemExit, match="models not in the content"):
        _plan(tmp_path, models=("B0",))


def test_the_real_response_is_refused_without_the_flag(simulated, tmp_path):
    with pytest.raises(SystemExit, match="allow-real-response"):
        _plan(tmp_path, response="real")
    with pytest.raises(SystemExit):
        _plan(tmp_path, response="simulated:nothing_planted_rate:1")
    with pytest.raises(SystemExit):  # a rate series scenario
        _plan(tmp_path, response="simulated:nothing_planted:1")


def _run(run_dir, script, *stages):
    for stage in stages:
        script.main([stage, "--run-dir", str(run_dir)])


def test_a_tiny_run_goes_from_the_plan_to_the_summaries(simulated, tmp_path):
    run_dir = _plan(
        tmp_path,
        "--kinds",
        "no_swr",
        "--fit-by",
        "animal",
        "day",
        response="simulated:nothing:3",
    )
    _run(run_dir, fit_script, "cohort", "fit")
    _run(run_dir, read_script, "read", "rates", "summarize")
    status = json.loads(
        (run_dir / "pieces" / "fit" / "chimi__no_swr__C1.json").read_text()
    )
    assert status["status"] == "ok"
    stored = content_family.read_content_cohort(
        sp.cohort_path(run_dir, "chimi", "no_swr")
    )
    rows = pd.concat(stored["cohort"].values())
    assert set(rows["animal"]) == {"chimi"}
    sums = rows.groupby(["session_date", cc.UNIT])[cc.RESPONSE].sum()
    assert (sums.round(9) == 1).all()
    # the reference duration is the whole cohort's, the same for each animal
    other = content_family.read_content_cohort(sp.cohort_path(run_dir, "j16", "no_swr"))
    assert other["reference_log_duration"] == stored["reference_log_duration"]
    # the day fits are of one day each (that they hold the animal fit's curve
    # penalties: test_a_tiny_run_goes_from_the_fits_to_the_checks_summary)
    day = rs.FAMILIES["content"].load_fit(
        sp.fit_path(run_dir, "chimi", "no_swr", "C1", "day"), stored["cohort"]
    )
    assert [r.fit_by for r in day.records] == ["day", "day"]
    animal = rs.FAMILIES["content"].load_fit(
        sp.fit_path(run_dir, "chimi", "no_swr", "C1", "animal"), stored["cohort"]
    )
    assert any(n.startswith("place[current]@") for n in animal.records[0].coef_names)
    values = pd.read_parquet(
        run_dir / "readings" / "chimi__no_swr__C1__animal" / "values.parquet"
    )
    current = values[
        (values["estimand_id"] == "place_current") & (values["scale"] == "per_row_sd")
    ]
    (row,) = current.itertuples()
    truth = pd.read_parquet(sp.truth_path(run_dir, "chimi"))
    assert set(truth["kind"]) == {"No SWR"} and set(truth["fit_by"]) == {
        "animal",
        "day",
    }
    assert set(truth["scenario"]) == {"nothing"}
    assert set(truth["seed"]) == {3}
    (planted,) = truth.loc[
        (truth["fit_by"] == "animal")
        & (truth["reading"] == "values")
        & (truth["name"] == "place_current")
        & (truth["scale"] == "per_row_sd"),
        "truth",
    ]
    assert abs(row.estimate - planted) < 4 * row.se
    assert row.copies_left_out == 0
    assert row.response == "simulated:nothing:3"
    days = pd.read_parquet(
        run_dir / "readings" / "chimi__no_swr__C1__animal" / "day_levels.parquet"
    )
    assert len(days) == 6  # three place levels on each of two days
    summary = pd.read_parquet(run_dir / "summaries" / "values.parquet")
    assert set(summary["animal"]) == {"chimi", "j16"}
    assert not summary["partial"].any()
    manifest = rs.manifest(run_dir)
    assert set(manifest["stages"]) == {
        "cohort",
        "fit",
        "read",
        "rates",
        "summarize",
        "heldout",
        "heldout_summary",
        "checks",
        "checks_summary",
    }
    assert manifest["stages"]["checks"]["planned"] == 0  # C1 is not checked
    assert all(s["failed"] == 0 for s in manifest["stages"].values())


def test_a_rate_run_folder_is_refused_by_the_content_stages(tmp_path, monkeypatch):
    run_dir = rs.run_folder("t", rs.Response(False, 1, "nothing_planted"), tmp_path)
    plan = rs.Plan(
        run_id="t",
        response="simulated:nothing_planted:1",
        sessions={},
        kinds=["swr"],
        models=["B0"],
        fit_bys=["animal"],
        settings={},
    )
    rs.write_plan(run_dir, plan)
    monkeypatch.setattr(rs, "setup_device", lambda *a, **k: {})
    monkeypatch.setattr(rs, "code_state", lambda: {"commit": COMMIT, "dirty": False})
    with pytest.raises(SystemExit, match="rate series"):
        fit_script.main(["fit", "--run-dir", str(run_dir)])


def test_the_launcher_runs_the_content_scripts(simulated, tmp_path, monkeypatch):
    from scripts.replay_models import launch_series as launch

    run_dir = _plan(tmp_path)
    args = launch.parser().parse_args(
        ["--run-dir", str(run_dir), "--stages", "cohort", "fit", "read", "summarize"]
    )
    args.started = "2026-01-01T00:00:00+00:00"
    script = launch.driver(args, rs.read_plan(run_dir))
    assert "content/fit_content_series.py fit" in script
    assert "content/read_content_series.py summarize" in script
    assert "fit_rate_series" not in script and "read_rate_series" not in script
    assert "content/fit_content_series.py manifest" in script
    args = launch.parser().parse_args(["--run-dir", str(run_dir), "--stages", "rates"])
    args.started = "2026-01-01T00:00:00+00:00"
    assert "content/read_content_series.py rates" in launch.driver(
        args, rs.read_plan(run_dir)
    )


@pytest.mark.parametrize(
    ("script", "stage"),
    [
        ("fit_rate_series", "cohort"),
        ("fit_rate_series", "fit"),
        ("read_rate_series", "read"),
        ("read_rate_series", "summarize"),
        ("assess_rate_series", "heldout"),
        ("assess_rate_series", "checks"),
    ],
)
def test_each_rate_stage_refuses_a_content_run(simulated, tmp_path, script, stage):
    import importlib

    module = importlib.import_module(f"scripts.replay_models.rate.{script}")
    run_dir = _plan(tmp_path, response="simulated:nothing:1")
    with pytest.raises(SystemExit, match="a run of the content series"):
        module.main([stage, "--run-dir", str(run_dir)])
    assert not (run_dir / "pieces").exists()


@pytest.mark.parametrize(
    ("script", "stage"),
    [
        (fit_script, "cohort"),
        (fit_script, "fit"),
        (read_script, "read"),
        (assess_script, "checks"),
    ],
)
def test_each_content_stage_refuses_a_rate_run(tmp_path, monkeypatch, script, stage):
    run_dir = rs.run_folder("t", rs.Response(False, 1, "nothing_planted"), tmp_path)
    rs.write_plan(run_dir, _rate_plan())
    monkeypatch.setattr(rs, "code_state", lambda: {"commit": COMMIT, "dirty": False})
    with pytest.raises(SystemExit, match="a run of the rate series"):
        script.main([stage, "--run-dir", str(run_dir)])


def _rate_plan() -> rs.Plan:
    return rs.Plan(
        run_id="t",
        response="simulated:nothing_planted:1",
        sessions={"chimi": [list(KEYS[0])]},
        kinds=["swr"],
        models=["B0"],
        fit_bys=["animal"],
        settings={},
    )


def test_a_plan_written_before_the_family_field_reads_as_a_rate_plan(tmp_path):
    run_dir = rs.run_folder("t", rs.Response(False, 1, "nothing_planted"), tmp_path)
    rs.write_plan(run_dir, _rate_plan())
    path = sp.plan_path(run_dir)
    record = json.loads(path.read_text())
    del record["family"]
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    before = path.read_bytes()
    plan = rs.read_plan(run_dir)
    assert plan.family == "rate"
    rs.write_plan(run_dir, plan)  # the same plan: accepted, the file kept
    assert path.read_bytes() == before
    assert [p.name for p in rs.pieces(plan, "fit")] == [
        p.name for p in rs.pieces(_rate_plan(), "fit")
    ]


def test_a_content_plan_offers_only_its_own_settings(simulated, tmp_path):
    with pytest.raises(SystemExit):
        _plan(tmp_path, "--history-axis-constant-s", "0.02")
    plan = rs.read_plan(_plan(tmp_path, "--axis-constant-s", "0.05"))
    assert plan.settings == {
        "weak_prior_sd": 2.0,
        "axis_constant_s": 0.05,
        "visit_time_cap_s": 60.0,
        "arrival_range_s": 60.0,
        "analysis_exclusions": None,
    }
    assert plan.rules == analysis_rules(plan.settings)
    # fitted by animal unless a fit by day is asked for (2026-12-11)
    assert plan.fit_bys == ["animal"]
    help_text = rs.plan_parser("content").format_help()
    assert "content.simulation" in help_text
    assert "forward on the real visits" not in help_text


def test_the_checks_are_planned_for_the_base_and_the_joint_model(simulated, tmp_path):
    run_dir = _plan(tmp_path, "--fit-by", "animal", "day", models=("C1", "C6", "joint"))
    plan = rs.read_plan(run_dir)
    checks = {(p.model, p.fit_by) for p in rs.pieces(plan, "checks")}
    assert checks == {(m, f) for m in ("C6", "joint") for f in ("animal", "day")}
    assert len(rs.pieces(plan, "checks")) == 2 * 2 * 2 * 2  # animals, kinds
    assert [p.name for p in rs.pieces(plan, "checks_summary")] == ["all"]


def test_a_tiny_run_goes_from_the_fits_to_the_checks_summary(simulated, tmp_path):
    run_dir = _plan(
        tmp_path, "--kinds", "no_swr", "--fit-by", "animal", "day", models=("C6",)
    )
    _run(run_dir, fit_script, "cohort", "fit")
    cohort = content_family.read_content_cohort(
        sp.cohort_path(run_dir, "chimi", "no_swr")
    )
    # each day fit holds every curve penalty its animal's fit chose
    (animal,) = (
        rs.FAMILIES["content"]
        .load_fit(
            sp.fit_path(run_dir, "chimi", "no_swr", "C6", "animal"), cohort["cohort"]
        )
        .records
    )
    chosen = {
        term: animal.penalty(term).log_penalty
        for term in animal.log_penalty
        if animal.penalty(term).set == PenaltySet.REML
    }
    assert chosen  # C6's curves
    days = rs.FAMILIES["content"].load_fit(
        sp.fit_path(run_dir, "chimi", "no_swr", "C6", "day"), cohort["cohort"]
    )
    assert len(days.records) == 2
    for record in days.records:
        for term, value in chosen.items():
            entry = record.penalty(term)
            assert entry.set == PenaltySet.HELD_FROM_ANIMAL, (term, entry)
            assert entry.log_penalty == value
    _run(run_dir, assess_script, "checks", "checks_summary")
    piece = run_dir / "checks" / "chimi__no_swr__C6__animal"
    for name in rs.FAMILIES["content"].check_tables():
        table = pd.read_parquet(piece / f"{name}.parquet")
        assert set(table["run_id"]) == {"t"}
        assert (piece / f"{name}.provenance.json").exists()
    influence = pd.read_parquet(
        run_dir / "checks" / "summary" / "visit_influence.parquet"
    )
    assert set(influence["fit_by"]) == {"animal", "day"}
    assert set(influence["animal"]) == {"chimi", "j16"}
    summary = pd.read_parquet(run_dir / "checks" / "summary" / "units.parquet")
    assert set(summary["animal"]) == {"chimi", "j16"}
    assert set(summary["fit_by"]) == {"animal", "day"}
    assert not summary["partial"].any()
    assert (summary["why_no_check"] == "").all()
    cells = pd.read_parquet(run_dir / "checks" / "summary" / "cells.parquet")
    assert {"place", "arm", cc.ARRIVAL, "earlier_visits"} <= set(cells["axis"])
    dispersion = pd.read_parquet(run_dir / "checks" / "summary" / "dispersion.parquet")
    all_events = dispersion[dispersion["by"] == "all"]
    assert len(all_events) == 2 + 4  # two animal fits, four day fits


def test_a_tiny_run_goes_from_the_plan_to_the_held_out_summary(simulated, tmp_path):
    """Plan, cohort, fit, heldout and heldout_summary of two models: the
    stored fits are the full-data fits; the shared stages write the scores
    and the gains under the run folder, by settings."""
    run_dir = _plan(
        tmp_path, "--kinds", "no_swr", "--fit-by", "animal", "day", models=("C0", "C1")
    )
    _run(run_dir, fit_script, "cohort", "fit")
    # the default penalties ("reml")
    common = ["--run-dir", str(run_dir), "--models", "C0", "C1", "--block-visits", "2"]
    assess_script.main(["heldout", *common])
    assess_script.main(["heldout_summary", *common])
    manifest = rs.manifest(run_dir)["stages"]
    tagged = [name for name in manifest if name.startswith("heldout") and "__" in name]
    assert len(tagged) == 2
    assert all(manifest[n]["ok"] == manifest[n]["planned"] for n in tagged)
    # both models planned: no full-fit piece; two animals, two units, five
    # folds, and the summary
    assert manifest[tagged[0]]["planned"] + manifest[tagged[1]]["planned"] == 20 + 1
    (folder,) = (run_dir / "heldout").iterdir()
    assert folder.name == rs.heldout_tag(5, 2, "reml", ["C0", "C1"], "content")
    scores = pd.read_parquet(folder / "summary" / "scores.parquet")
    assert set(scores["fit_by"]) == {"animal", "day"}
    assert (
        scores["n_events"] + scores["n_events_not_scored"]
        == scores["n_events_held_out"]
    ).all()
    gains = pd.read_parquet(folder / "summary" / "gains.parquet")
    assert list(gains["comparison"].unique()) == ["C1 against C0"]
    assert set(gains["animal"]) == {"chimi", "j16"}
    summary = pd.read_parquet(folder / "summary" / "gain_summary.parquet")
    assert set(summary["fit_by"]) == {"animal", "day"}
    assert not summary["partial"].any()
    assert (folder / "summary" / "day_spread.parquet").exists()


def test_the_checks_refuse_a_fit_that_is_not_ok(simulated, tmp_path):
    run_dir = _plan(tmp_path, "--kinds", "no_swr", models=("C6",))
    _run(run_dir, fit_script, "cohort")
    with pytest.raises(SystemExit):
        assess_script.main(["checks", "--run-dir", str(run_dir)])
    status = json.loads(
        (run_dir / "pieces" / "checks" / "chimi__no_swr__C6__animal.json").read_text()
    )
    assert status["status"] == "failed"


def test_a_tiny_every_effect_run_reads_the_reward_effect_end_to_end(
    simulated, tmp_path
):
    """The gate of the reward-effect step (C4): plan, cohort, fit, read,
    summarize, checks, checks_summary with every effect planted."""
    run_dir = _plan(
        tmp_path,
        "--kinds",
        "no_swr",
        "--animals",
        "chimi",
        response="simulated:every_effect:4",
        models=("C3", "C4", "C6"),
    )
    _run(run_dir, fit_script, "cohort", "fit")
    _run(run_dir, read_script, "read", "rates", "summarize")
    _run(run_dir, assess_script, "checks", "checks_summary")
    readings = run_dir / "readings" / "chimi__no_swr__C4__animal"
    curves = pd.read_parquet(readings / "reward_effect_curves.parquet")
    assert set(curves["place"]) == set(cc.EFFECT_PLACES)
    for _, place_curve in curves.groupby("place"):
        assert place_curve["time_since_arrival_s"].is_monotonic_increasing
    assert "events_rewarded_after_pump" in curves and "events_omission" in curves
    assert (curves["why_no_value"] == "").all()
    values = pd.read_parquet(readings / "values.parquet")
    at_events = values[values["estimand_id"].str.startswith("rew_at_event_times:")]
    assert len(at_events) == 2 * 4  # the two scales, the four places
    assert (at_events["why_no_value"] == "").all()
    assert at_events["se"].gt(0).all()
    # C3 has no reward-effect curve and no value at the events' times
    c3 = run_dir / "readings" / "chimi__no_swr__C3__animal"
    assert not (c3 / "reward_effect_curves.parquet").exists()
    c3_values = pd.read_parquet(c3 / "values.parquet")
    assert not c3_values["estimand_id"].str.startswith("rew_at_event_times").any()
    assert "rew:current" in set(c3_values["estimand_id"])
    summaries = run_dir / "summaries"
    over = pd.read_parquet(
        summaries / "reward_effect_curves__over_animals__animal.parquet"
    )
    assert set(over["model"]) == {"C4", "C6"}
    truth = pd.read_parquet(sp.truth_path(run_dir, "chimi"))
    assert {"reward_effect_curves"} <= set(truth["reading"])
    assert "rew_at_event_times:current" in set(truth["name"])
    cells = pd.read_parquet(run_dir / "checks" / "summary" / "cells.parquet")
    axis = cells[cells["axis"] == content_design.REWARD_AXIS]
    assert len(axis) and axis["in_model"].all()  # C6 is checked, and has it


def test_a_content_plan_without_its_models_terms_is_refused(simulated, tmp_path):
    run_dir = _plan(tmp_path, models=("C1", "C4"))
    path = sp.plan_path(run_dir)
    record = json.loads(path.read_text())
    assert record["model_terms"]["C4"] == list(content_models.MODELS["C4"].terms)
    # a plan written before the steps were renamed records no terms
    del record["model_terms"]
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    with pytest.raises(SystemExit, match="records no model terms"):
        fit_script.main(["cohort", "--run-dir", str(run_dir)])
    # a planned model whose terms changed
    record["model_terms"] = {
        "C1": list(content_models.MODELS["C1"].terms),
        "C4": list(content_models.MODELS["C5"].terms[:-2]) + ["s(t_leave, by = cur)"],
    }
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    with pytest.raises(SystemExit, match=r"terms of the planned models \['C4'\]"):
        read_script.main(["read", "--run-dir", str(run_dir)])
    # a model the table no longer has
    record["models"] = ["C1", "C9"]
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    with pytest.raises(SystemExit, match="no longer has"):
        assess_script.main(["checks", "--run-dir", str(run_dir)])
    assert not (run_dir / "pieces").exists()


@pytest.mark.slow  # fits of joint and joint:prev, both kinds
def test_a_tiny_run_with_joint_prev_goes_through_every_stage(simulated, tmp_path):
    """The alternative full model (C8): its covariates made at the cohort
    stage from both kinds' drawn shares, its values read, and every reading
    of joint beside joint:prev at the summarize stage."""
    with pytest.raises(SystemExit, match="models not in the content"):
        _plan(tmp_path, models=("C6:prev",))
    run_dir = _plan(
        tmp_path,
        "--kinds",
        "no_swr",
        "swr",
        "--animals",
        "chimi",
        response="simulated:every_effect:5",
        models=("joint", "joint:prev"),
    )
    _run(run_dir, fit_script, "cohort", "fit")
    _run(run_dir, read_script, "read", "rates", "summarize")
    _run(run_dir, assess_script, "checks", "checks_summary")
    stored = content_family.read_content_cohort(
        sp.cohort_path(run_dir, "chimi", "no_swr")
    )["cohort"]
    rows = pd.concat(stored.values(), ignore_index=True)
    assert {
        content_models.PREV_SELF,
        content_models.PREV_OTHER,
        content_models.PREV_SELF_LAG,
    } <= set(rows.columns)
    assert (rows[content_models.PREV_SELF] > 0).any() and (
        rows[content_models.PREV_OTHER] > 0
    ).any()
    values = pd.read_parquet(
        run_dir / "readings" / "chimi__no_swr__joint_prev__animal" / "values.parquet"
    )
    prev = values[
        values["estimand_id"].isin(
            [content_models.PREV_SELF, content_models.PREV_OTHER]
        )
    ]
    assert len(prev) == 4 and (prev["why_no_value"] == "").all()
    summaries = run_dir / "summaries"
    compared = pd.read_parquet(summaries / "values__joint_vs_joint_prev.parquet")
    assert {"estimate_joint", "se_joint", "estimate_joint_prev", "difference"} <= set(
        compared.columns
    )
    assert "rew:current" in set(compared["estimand_id"])
    assert content_models.PREV_SELF not in set(compared["estimand_id"])
    assert (
        summaries / "values__over_animals__animal__joint_vs_joint_prev.parquet"
    ).exists()
    assert (
        summaries / "clock_curves__over_animals__animal__joint_vs_joint_prev.parquet"
    ).exists()
    truth = pd.read_parquet(sp.truth_path(run_dir, "chimi"))
    of = truth[
        (truth["name"] == content_models.PREV_SELF) & (truth["fit_by"] == "animal")
    ]
    assert set(of.loc[of["kind"] == "SWR", "truth"]) == {0.0}
    assert of.loc[of["kind"] == "No SWR", "truth"].isna().all()


def test_the_rates_stage_stores_the_shares_and_the_content_weighted_rates(
    simulated, tmp_path
):
    """Per animal and kind, the observed shares on both clocks and the
    content-weighted rates on the rate design's bins; the summarize stage
    puts each over the animals. The two-way rates add up to the event rate,
    and every event of the cohort is counted once on each axis."""
    run_dir = _plan(tmp_path)
    _run(run_dir, fit_script, "cohort", "fit")
    _run(run_dir, read_script, "read", "rates", "summarize")
    for animal in ("chimi", "j16"):
        for kind, name in rs.KINDS.items():
            if kind not in rs.RATE_KINDS:
                continue
            folder = run_dir / "readings" / f"{animal}__{kind}"
            cohort = content_family.read_content_cohort(
                sp.cohort_path(run_dir, animal, kind)
            )["cohort"]
            n_events = sum(rows[cc.UNIT].nunique() for rows in cohort.values())
            shares = pd.read_parquet(folder / "observed_shares.parquet")
            assert set(shares["axis"]) == {*ps.AXES, ps.LENGTH}
            assert set(shares["kind"]) == {name} and set(shares["fit_by"]) == {"animal"}
            for _, of in shares[shares["state"] == "all"].groupby("axis"):
                assert of["events"].sum() + of["events_without_clock"].iloc[0] == (
                    n_events
                )
            rates = pd.read_parquet(folder / "content_weighted_rates.parquet")
            assert set(rates["axis"]) == {"arrival", "leaving"}
            two_way = rates[rates["grouping"] == "two_way"]
            keys = ["axis", "state", "cell"]
            summed = two_way.groupby(keys)["content_events"].sum()
            events = two_way.groupby(keys)["events"].first()
            np.testing.assert_allclose(summed, events, atol=1e-9)
            with_rate = two_way[two_way["why_no_rate"] == ""]
            np.testing.assert_allclose(
                with_rate.groupby(keys)["rate"].sum(),
                with_rate.groupby(keys)["event_rate"].first(),
            )
            for axis in ("arrival", "leaving"):
                of = two_way[
                    (two_way["axis"] == axis) & (two_way["content"] == "current")
                ]
                assert of["events"].sum() == n_events
    summaries = run_dir / "summaries"
    shares = pd.read_parquet(
        summaries / "observed_shares__over_animals__animal.parquet"
    )
    assert set(shares["kind"]) == {"SWR", "No SWR"}
    assert set(shares["axis"]) == {*ps.AXES, ps.LENGTH}
    assert not shares["partial"].any()
    recency = pd.read_parquet(
        summaries / "observed_recency_shares__over_animals__animal.parquet"
    )
    assert set(recency["kind"]) == {"SWR", "No SWR"}
    # the cells of plain_shares.recency_cells (equal on a linear axis)
    np.testing.assert_allclose(
        recency.drop_duplicates("cell").sort_values("cell")["point"],
        ps.recency_cells()[0],
    )
    rates = pd.read_parquet(
        summaries / "content_weighted_rates__over_animals__animal.parquet"
    )
    assert set(rates["grouping"]) == {"two_way", "classes"}
    assert set(rates["kind"]) == {"SWR", "No SWR"}
    assert (rates["n_animals"] + rates["n_animals_without_rate"] == 2).all()
    # how often a well is replayed by the visits since its last visit
    for name in ("well_replay_rates", "well_replay_slopes"):
        replay = pd.read_parquet(summaries / f"{name}__over_animals__animal.parquet")
        assert set(replay["kind"]) == {"SWR", "No SWR", "SWR minus No SWR"}
        assert not replay["partial"].any()
        units = pd.read_parquet(summaries / f"{name}.parquet")
        assert set(units["animal"]) == {"chimi", "j16"}


def test_the_summarize_stage_needs_the_rates_stage(simulated, tmp_path):
    run_dir = _plan(tmp_path, "--kinds", "no_swr")
    _run(run_dir, fit_script, "cohort", "fit")
    _run(run_dir, read_script, "read")
    with pytest.raises(SystemExit):
        read_script.main(["summarize", "--run-dir", str(run_dir)])
    status = json.loads((run_dir / "pieces" / "summarize" / "all.json").read_text())
    assert "rates" in status["error"]


def _variant_plan(tmp_path, variant, *fit_by):
    """A run of the joint model and a variant of it: one animal, one kind,
    every effect drawn."""
    return _plan(
        tmp_path,
        "--kinds",
        "no_swr",
        "--animals",
        "chimi",
        "--fit-by",
        *fit_by,
        response="simulated:every_effect:5",
        models=("joint", variant),
    )


def _assert_every_piece_ok(stages):
    for name, record in stages.items():
        assert record["planned"] > 0, name
        assert record["ok"] == record["planned"], (name, record)


@pytest.mark.slow
@pytest.mark.parametrize("variant", content_models.VARIANTS)
def test_a_run_of_joint_and_a_variant_goes_from_the_fits_to_the_checks(
    simulated, tmp_path, variant
):
    """Every stage but the held-out ones, of a run with the joint model and a
    variant of it, ends ok at the animal and the day (the variant's fits on
    the joint model's terms reach every reading). One variant a test, so that
    they can run at the same time."""
    run_dir = _variant_plan(tmp_path, variant, "animal", "day")
    _run(run_dir, fit_script, "cohort", "fit")
    _run(run_dir, read_script, "read", "rates", "summarize")
    _run(run_dir, assess_script, "checks", "checks_summary")
    stages = rs.manifest(run_dir)["stages"]
    # the held-out stages are not run here
    _assert_every_piece_ok(
        {n: r for n, r in stages.items() if not n.startswith("heldout")}
    )
    readings = run_dir / "readings"
    if variant == "joint:value-smooth":
        smooth = readings / "chimi__no_swr__joint_value-smooth__animal"
        assert (smooth / "value_curves.parquet").exists()
    # each coded place's level plus each clock's curve, read and summarized
    assert (
        readings / "chimi__no_swr__joint__day" / "place_clock_curves.parquet"
    ).exists()
    summaries = run_dir / "summaries"
    for name in (
        "place_clock_curves__over_animals__animal",
        "place_clock_curves__spread_over_days",
    ):
        assert (summaries / f"{name}.parquet").exists(), name
    if variant == "joint:evidence":
        evidence = pd.read_parquet(
            readings / "chimi__no_swr__joint_evidence__animal" / "values.parquet"
        )
        assert "evidence_visited_arm" in set(evidence["estimand_id"])


@pytest.mark.slow
@pytest.mark.parametrize("fit_by", ["animal", "day"])
@pytest.mark.parametrize("variant", content_models.VARIANTS)
def test_a_run_of_joint_and_a_variant_has_a_held_out_gain(
    longer_simulated, tmp_path, variant, fit_by
):
    """The held-out stages of a run with the joint model and a variant of it
    end ok, with every training fit made and a gain for the variant. The
    folds choose their own penalties and read no stored fit, so the run has no
    fit stage. One variant and one unit of the fit a test, so that they can
    run at the same time; both units in one summary are in
    ``test_a_tiny_run_goes_from_the_plan_to_the_held_out_summary``."""
    run_dir = _variant_plan(tmp_path, variant, fit_by)
    _run(run_dir, fit_script, "cohort")
    common = [
        "--run-dir",
        str(run_dir),
        "--models",
        "joint",
        variant,
        "--block-visits",
        "2",
        # two folds, not the default five: each fold refits every model with
        # REML (most of the test's time), and what is asserted, that both
        # stages end ok and the variant has a gain, does not depend on the
        # number of folds
        "--n-folds",
        "2",
    ]
    assess_script.main(["heldout", *common])
    assess_script.main(["heldout_summary", *common])
    # the stages run under their settings' tag; the untagged entry is the
    # default settings' plan, not run here
    stages = {
        n: r
        for n, r in rs.manifest(run_dir)["stages"].items()
        if n.startswith("heldout") and "__" in n
    }
    assert len(stages) == 2
    _assert_every_piece_ok(stages)
    (folder,) = (run_dir / "heldout").iterdir()
    scores = pd.read_parquet(folder / "summary" / "scores.parquet")
    assert sc.refused_fold_fits(scores) == {}
    gains = pd.read_parquet(folder / "summary" / "gains.parquet")
    assert set(gains["fit_by"]) == {fit_by}
    assert f"{variant} against joint" in set(gains["comparison"])
