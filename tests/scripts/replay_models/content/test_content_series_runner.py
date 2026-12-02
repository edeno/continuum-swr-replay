"""The content series runner: the rate series runner's plan, pieces and run
folder serving a second family, on simulated sessions."""

from __future__ import annotations

import json
from functools import partial

import pandas as pd
import pytest

from continuum_swr_replay.analysis.regression.record import PenaltySet
from continuum_swr_replay.analysis.replay_models.content import content_series as cs
from continuum_swr_replay.data_loaders import epoch_register
from scripts.replay_models.content import assess_content_series as assess_script
from scripts.replay_models.content import fit_content_series as fit_script
from scripts.replay_models.content import read_content_series as read_script
from scripts.replay_models.rate import _rate_series_run as rs
from tests.analysis.replay_models.content.content_tables import synthetic_sessions
from tests.scripts.replay_models.rate.conftest import COMMIT, KEYS, write_register


@pytest.fixture(scope="module")
def tables() -> fit_script.ContentTables:
    table, experiences, visits = synthetic_sessions(
        tuple(KEYS), n_visits=50, seed=8, no_overlap=True
    )
    event_arms = {
        tuple(str(v) for v in key): part
        for key, part in table.groupby(["animal", "session_date", "epoch"])
    }
    by_session = {
        tuple(key): part
        for key, part in visits.groupby(["animal", "session_date", "epoch"])
    }
    return fit_script.ContentTables(
        event_arms=event_arms,
        experiences_of=lambda key: experiences[key],
        visits_of=lambda key: by_session[key],
        not_at_risk_of=partial(_not_at_risk, event_arms),
        inputs={},
    )


def _not_at_risk(event_arms, key, kind) -> pd.DataFrame:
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


def test_the_cohort_leaves_out_the_events_the_rate_design_does_not_count(
    simulated, tmp_path
):
    run_dir = _plan(tmp_path, "--animals", "chimi", models=("joint:prev",))
    _run(run_dir, fit_script, "cohort")
    key = tuple(KEYS[0])
    table = simulated.event_arms[key]
    first = table.loc[~table["is_swr"].astype(bool), "event_start_s"].min()
    stored = pd.read_pickle(rs.cohort_path(run_dir, "chimi", "no_swr"))
    rows = stored["cohort"][key]
    assert first not in set(rows[cs.EVENT_START])
    left = stored[cs.NOT_AT_RISK_LEFT_OUT]
    assert left["/".join(key)] == {"events": 1, "by_reason": {"stop_start": 1}}
    assert all(v["events"] == 0 for k, v in left.items() if k != "/".join(key))
    swr = pd.read_pickle(rs.cohort_path(run_dir, "chimi", "swr"))
    assert all(v["events"] == 0 for v in swr[cs.NOT_AT_RISK_LEFT_OUT].values())
    in_table = table.loc[~table["is_swr"].astype(bool)]
    in_table = in_table[in_table["visit_context"].isin(["in_visit", "spans_visit_end"])]
    assert rows[cs.UNIT].nunique() == in_table["event_id"].nunique() - 1


def test_the_rate_designs_list_is_read_from_the_rate_tables():
    from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr
    from tests.support._event_history_simulation import simulate_session

    s = simulate_session(tuple(KEYS[0]), n_visits=20, seed=3)
    tables = rs.Tables(
        stops={tuple(KEYS[0]): s.stop_table},
        events={tuple(KEYS[0]): s.events},
        excluded={tuple(KEYS[0]): s.excluded_intervals},
        qvals=None,
        experiences_of=lambda key: s.port_experiences,
        inputs={},
    )
    for kind in ("SWR", "No SWR"):
        listed = fit_script.session_not_at_risk(tables, tuple(KEYS[0]), kind)
        counts = vr.cohort_rows(
            s.stop_table,
            s.events,
            s.port_experiences,
            kind=kind,
            excluded_intervals=s.excluded_intervals,
        ).counts
        assert len(listed) == counts["starts_not_at_risk"]
        assert list(listed.columns) == ["event_start_s", "reason", "in_default_set"]


@pytest.fixture
def simulated(tables, monkeypatch, tmp_path_factory):
    register = tmp_path_factory.mktemp("register") / "epoch_register.csv"
    monkeypatch.setattr(epoch_register, "REGISTER_PATH", write_register(register))
    monkeypatch.setattr(fit_script, "load_tables", lambda: tables)
    monkeypatch.setattr(rs, "code_state", lambda: {"commit": COMMIT, "dirty": False})
    fit_script._TABLES.clear()
    return tables


def _plan(tmp_path, *extra, response="simulated:nothing:3", models=("C1",)):
    return fit_script.make_plan(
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
    run_dir = _plan(tmp_path, models=("C1", "C1:len"))
    plan = rs.read_plan(run_dir)
    assert plan.family == "content"
    assert run_dir.name == "t__response-simulated-nothing-3"
    assert [p.name for p in rs.pieces(plan, "cohort")] == ["chimi", "j16"]
    fits = [p.name for p in rs.pieces(plan, "fit")]
    assert fits == [
        f"{a}__{k}__{m}"
        for a in ("chimi", "j16")
        for k in ("swr", "no_swr")
        for m in ("C1", "C1_len")
    ]
    reads = rs.pieces(plan, "read")
    assert len(reads) == len(fits) * 2  # the animal and the day
    assert [p.name for p in rs.pieces(plan, "summarize")] == ["all"]
    for stage in ("rates", "checks"):
        assert rs.pieces(plan, stage) == []  # no model checked (C6, joint)
    # the held-out scores: one piece per animal, kind and unit of the fit
    assert len(rs.pieces(plan, "heldout")) == 2 * 2 * 2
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
    run_dir = _plan(tmp_path, "--kinds", "no_swr")
    _run(run_dir, fit_script, "cohort", "fit")
    _run(run_dir, read_script, "read", "summarize")
    status = json.loads(
        (run_dir / "pieces" / "fit" / "chimi__no_swr__C1.json").read_text()
    )
    assert status["status"] == "ok"
    stored = pd.read_pickle(rs.cohort_path(run_dir, "chimi", "no_swr"))
    rows = pd.concat(stored["cohort"].values())
    assert set(rows["animal"]) == {"chimi"}
    sums = rows.groupby(["session_date", cs.UNIT])[cs.RESPONSE].sum()
    assert (sums.round(9) == 1).all()
    # the reference duration is the whole cohort's, the same for each animal
    other = pd.read_pickle(rs.cohort_path(run_dir, "j16", "no_swr"))
    assert other["reference_log_duration"] == stored["reference_log_duration"]
    # the day fits are of one day each (that they hold the animal fit's curve
    # penalties: test_a_tiny_run_goes_from_the_fits_to_the_checks_summary)
    day = pd.read_pickle(rs.fit_path(run_dir, "chimi", "no_swr", "C1", "day"))
    assert [r.fit_by for r in day.records] == ["day", "day"]
    animal = pd.read_pickle(rs.fit_path(run_dir, "chimi", "no_swr", "C1", "animal"))
    assert any(n.startswith("role[current]@") for n in animal.records[0].coef_names)
    values = pd.read_parquet(
        run_dir / "readings" / "chimi__no_swr__C1__animal" / "values.parquet"
    )
    current = values[
        (values["estimand_id"] == "role_current") & (values["scale"] == "per_row_sd")
    ]
    (row,) = current.itertuples()
    truth = pd.read_parquet(rs.truth_path(run_dir, "chimi"))
    assert set(truth["kind"]) == {"No SWR"} and set(truth["fit_by"]) == {
        "animal",
        "day",
    }
    assert set(truth["scenario"]) == {"nothing"} and set(truth["seed"]) == {3}
    (planted,) = truth.loc[
        (truth["fit_by"] == "animal")
        & (truth["reading"] == "values")
        & (truth["name"] == "role_current")
        & (truth["scale"] == "per_row_sd")
        & (truth["variant"] == "unadjusted"),
        "truth",
    ]
    assert abs(row.estimate - planted) < 4 * row.se
    assert row.copies_left_out == 0 and row.response == "simulated:nothing:3"
    days = pd.read_parquet(
        run_dir / "readings" / "chimi__no_swr__C1__animal" / "day_levels.parquet"
    )
    assert len(days) == 4  # two levels on each of two days
    summary = pd.read_parquet(run_dir / "summaries" / "values.parquet")
    assert set(summary["animal"]) == {"chimi", "j16"}
    assert not summary["partial"].any()
    manifest = rs.manifest(run_dir)
    assert set(manifest["stages"]) == {
        "cohort",
        "fit",
        "read",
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
    from scripts.replay_models.rate import launch_rate_series as launch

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
    monkeypatch.setattr(launch.os, "sched_getaffinity", lambda pid: set(range(64)))
    with pytest.raises(SystemExit, match="does not have"):
        launch.main(["--run-dir", str(run_dir), "--stages", "rates"])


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
    path = rs.plan_path(run_dir)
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
    assert plan.settings == {"weak_prior_sd": 2.0, "axis_constant_s": 0.05}
    help_text = rs.plan_parser("content").format_help()
    assert "content_series_simulation" in help_text
    assert "forward on the real visits" not in help_text


def test_the_checks_are_planned_for_the_base_and_the_joint_model(simulated, tmp_path):
    run_dir = _plan(tmp_path, models=("C1", "C6", "joint"))
    plan = rs.read_plan(run_dir)
    checks = {(p.model, p.fit_by) for p in rs.pieces(plan, "checks")}
    assert checks == {(m, f) for m in ("C6", "joint") for f in ("animal", "day")}
    assert len(rs.pieces(plan, "checks")) == 2 * 2 * 2 * 2  # animals, kinds
    assert [p.name for p in rs.pieces(plan, "checks_summary")] == ["all"]


def test_a_tiny_run_goes_from_the_fits_to_the_checks_summary(simulated, tmp_path):
    run_dir = _plan(tmp_path, "--kinds", "no_swr", models=("C6",))
    _run(run_dir, fit_script, "cohort", "fit")
    # each day fit holds every curve penalty its animal's fit chose
    (animal,) = pd.read_pickle(
        rs.fit_path(run_dir, "chimi", "no_swr", "C6", "animal")
    ).records
    chosen = {
        term: animal.penalty(term).log_penalty
        for term in animal.log_penalty
        if animal.penalty(term).set == PenaltySet.REML
    }
    assert chosen  # C6's curves
    days = pd.read_pickle(rs.fit_path(run_dir, "chimi", "no_swr", "C6", "day"))
    assert len(days.records) == 2
    for record in days.records:
        for term, value in chosen.items():
            entry = record.penalty(term)
            assert entry.set == PenaltySet.HELD_FROM_ANIMAL, (term, entry)
            assert entry.log_penalty == value
    _run(run_dir, assess_script, "checks", "checks_summary")
    piece = run_dir / "checks" / "chimi__no_swr__C6__animal"
    for name in assess_script.TABLES:
        table = pd.read_parquet(piece / f"{name}.parquet")
        assert set(table["run_id"]) == {"t"}
        assert (piece / f"{name}.provenance.json").exists()
    summary = pd.read_parquet(run_dir / "checks" / "summary" / "units.parquet")
    assert set(summary["animal"]) == {"chimi", "j16"}
    assert set(summary["fit_by"]) == {"animal", "day"}
    assert not summary["partial"].any()
    assert (summary["why_no_check"] == "").all()
    cells = pd.read_parquet(run_dir / "checks" / "summary" / "cells.parquet")
    assert {"role", "arm", cs.ARRIVAL, "earlier_visits"} <= set(cells["axis"])
    dispersion = pd.read_parquet(run_dir / "checks" / "summary" / "dispersion.parquet")
    all_events = dispersion[dispersion["by"] == "all"]
    assert len(all_events) == 2 + 4  # two animal fits, four day fits


def test_a_tiny_run_goes_from_the_plan_to_the_held_out_summary(simulated, tmp_path):
    """Plan, cohort, fit, heldout and heldout_summary of two models: the
    stored fits are the full-data fits; the shared stages write the scores
    and the gains under the run folder, by settings."""
    run_dir = _plan(tmp_path, "--kinds", "no_swr", models=("C0", "C1"))
    _run(run_dir, fit_script, "cohort", "fit")
    common = ["--run-dir", str(run_dir), "--models", "C0", "C1", "--block-visits", "2"]
    assess_script.main(["heldout", *common])
    assess_script.main(["heldout_summary", *common])
    manifest = rs.manifest(run_dir)["stages"]
    tagged = [name for name in manifest if name.startswith("heldout") and "__" in name]
    assert len(tagged) == 2
    assert all(manifest[n]["ok"] == manifest[n]["planned"] for n in tagged)
    assert manifest[tagged[0]]["planned"] + manifest[tagged[1]]["planned"] == 4 + 1
    (folder,) = (run_dir / "heldout").iterdir()
    assert folder.name == rs.heldout_tag(5, 2, "held", ["C0", "C1"], "content")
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
    _run(run_dir, read_script, "read", "summarize")
    _run(run_dir, assess_script, "checks", "checks_summary")
    readings = run_dir / "readings" / "chimi__no_swr__C4__animal"
    curves = pd.read_parquet(readings / "reward_effect_curves.parquet")
    assert curves["time_since_arrival_s"].is_monotonic_increasing
    assert "events_rewarded_after_pump" in curves and "events_omission" in curves
    assert (curves["why_no_value"] == "").all()
    values = pd.read_parquet(readings / "values.parquet")
    at_events = values[values["estimand_id"] == "rew_at_event_times"]
    assert len(at_events) == 2  # the two scales
    assert (at_events["why_no_value"] == "").all()
    assert at_events["se"].gt(0).all()
    # C3 has no reward-effect curve and no value at the events' times
    c3 = run_dir / "readings" / "chimi__no_swr__C3__animal"
    assert not (c3 / "reward_effect_curves.parquet").exists()
    c3_values = pd.read_parquet(c3 / "values.parquet")
    assert "rew_at_event_times" not in set(c3_values["estimand_id"])
    assert "rew:cur" in set(c3_values["estimand_id"])
    summaries = run_dir / "summaries"
    over = pd.read_parquet(
        summaries / "reward_effect_curves__over_animals__animal.parquet"
    )
    assert set(over["model"]) == {"C4", "C6"}
    truth = pd.read_parquet(rs.truth_path(run_dir, "chimi"))
    assert {"reward_effect_curves"} <= set(truth["reading"])
    assert "rew_at_event_times" in set(truth["name"])
    cells = pd.read_parquet(run_dir / "checks" / "summary" / "cells.parquet")
    axis = cells[cells["axis"] == cs.REWARD_AXIS]
    assert len(axis) and axis["in_model"].all()  # C6 is checked, and has it


def test_a_content_plan_without_its_models_terms_is_refused(simulated, tmp_path):
    run_dir = _plan(tmp_path, models=("C1", "C4"))
    path = rs.plan_path(run_dir)
    record = json.loads(path.read_text())
    assert record["model_terms"]["C4"] == list(cs.MODELS["C4"].terms)
    # a plan written before the steps were renamed records no terms
    del record["model_terms"]
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    with pytest.raises(SystemExit, match="records no model terms"):
        fit_script.main(["cohort", "--run-dir", str(run_dir)])
    # a planned model whose terms changed
    record["model_terms"] = {
        "C1": list(cs.MODELS["C1"].terms),
        "C4": list(cs.MODELS["C5"].terms[:-2]) + ["s(t_leave, by = cur)"],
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
    _run(run_dir, read_script, "read", "summarize")
    _run(run_dir, assess_script, "checks", "checks_summary")
    stored = pd.read_pickle(rs.cohort_path(run_dir, "chimi", "no_swr"))["cohort"]
    rows = pd.concat(stored.values(), ignore_index=True)
    assert {cs.PREV_SELF, cs.PREV_OTHER, cs.PREV_SELF_LAG} <= set(rows.columns)
    assert (rows[cs.PREV_SELF] > 0).any() and (rows[cs.PREV_OTHER] > 0).any()
    values = pd.read_parquet(
        run_dir / "readings" / "chimi__no_swr__joint_prev__animal" / "values.parquet"
    )
    prev = values[values["estimand_id"].isin([cs.PREV_SELF, cs.PREV_OTHER])]
    assert len(prev) == 4 and (prev["why_no_value"] == "").all()
    summaries = run_dir / "summaries"
    compared = pd.read_parquet(summaries / "values__joint_vs_joint_prev.parquet")
    assert {"estimate_joint", "se_joint", "estimate_joint_prev", "difference"} <= set(
        compared.columns
    )
    assert "rew:cur" in set(compared["estimand_id"])
    assert cs.PREV_SELF not in set(compared["estimand_id"])
    assert (
        summaries / "values__over_animals__animal__joint_vs_joint_prev.parquet"
    ).exists()
    assert (
        summaries / "clock_curves__over_animals__animal__joint_vs_joint_prev.parquet"
    ).exists()
    truth = pd.read_parquet(rs.truth_path(run_dir, "chimi"))
    of = truth[(truth["name"] == cs.PREV_SELF) & (truth["fit_by"] == "animal")]
    assert set(of.loc[of["kind"] == "SWR", "truth"]) == {0.0}
    assert of.loc[of["kind"] == "No SWR", "truth"].isna().all()
