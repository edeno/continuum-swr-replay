"""The event rasters by condition (``draw_condition_rasters.py``) drawn from a
small run of simulated sessions: the pinned run read when called, its
``views/condition_rasters/`` folder by default, the tables its pages are
drawn from, and its record of the rules and of the run's staleness."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from continuum_swr_replay import paths, pinned_runs
from continuum_swr_replay.analysis.replay_models import series_runner as rs
from continuum_swr_replay.analysis.replay_models.rate import condition_rasters as cr
from continuum_swr_replay.analysis.replay_models.rate import io as rate_io
from continuum_swr_replay.runs import series_pieces as sp
from continuum_swr_replay.runs.io import rel
from scripts.replay_models.rate import draw_condition_rasters as script
from tests.support._event_history_simulation import simulate_session, simulated_cohort
from tests.support._visit_rate_cohorts import with_visit_covariates

KEYS = [("a1", "20200101", "02_r1"), ("a2", "20200102", "04_r2")]
RUN = "t__response-real"
KINDS = ("swr", "no_swr")
RULES = {"format": 1, "visit_end": "last_nose_poke"}
PAGES = (
    "over_visit", "reward", "previous_reward", "value", "surprise", "uncertainty",
    "session", "rule_change", "patch_switch", "before_switch", "wells", "after_event",
)  # fmt: skip


@pytest.fixture
def pinned_run(processed_data_root, monkeypatch):
    """A run of two animals' simulated sessions, pinned: its plan and each
    animal's stored cohorts of the two rate kinds, with synthetic visit
    covariates (no fit)."""
    run_dir = paths.rate_series_root() / RUN
    rs.write_plan(
        run_dir,
        rs.Plan(
            run_id="t", response="real", sessions={k[0]: [list(k)] for k in KEYS},
            kinds=["swr", "no_swr"], models=["B0"], fit_bys=["animal"], settings={},
        ),
    )  # fmt: skip
    for i, key in enumerate(KEYS):
        session = simulate_session(key, n_visits=30, seed=i)
        for kind, name in (("swr", "SWR"), ("no_swr", "No SWR")):
            cohort = simulated_cohort([session], name)
            rows = cohort[key]
            cohort[key] = type(rows)(
                rows.kind, with_visit_covariates(rows.rows, 10 + i), rows.counts
            )
            rate_io.save_cohort(
                sp.cohort_path(run_dir, key[0], kind), cohort, rules=RULES
            )
    monkeypatch.setattr(pinned_runs, "RATE_SERIES_RUN", RUN)
    rs._COHORT.clear()
    return run_dir


def test_the_pages_of_the_pinned_run(pinned_run):
    script.main(["--per-animal", "6"])
    out = pinned_run / "views" / "condition_rasters"
    for page in PAGES:
        for extension in ("png", "pdf"):
            assert (out / f"raster_{page}.{extension}").stat().st_size > 0
    assert (out / "condition_rasters.pdf").stat().st_size > 0

    stored = []
    for key in KEYS:
        swr, no_swr = (
            rate_io.read_cohort(sp.cohort_path(pinned_run, key[0], kind))["cohort"]
            for kind in KINDS
        )
        stored.append(cr.animal_tables(swr, no_swr))
    expected = cr.join_animals(stored)
    for name in cr.TABLES:
        written = pd.read_parquet(out / "tables" / f"{name}.parquet")
        pd.testing.assert_frame_equal(written, expected[name], check_exact=True)
    assert set(expected["visits"]["animal"]) == {"a1", "a2"}
    assert len(expected["after_event_pairs"]) > 0

    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["rules"] == RULES
    assert manifest["details"] == {
        "rate_series_run": RUN,
        "per_animal": 6,
        "seed": cr.SEED,
    }
    # a run with no stored fit is stale; it is drawn and the reason recorded
    assert "stores no cohort or fit header" in manifest["run_staleness"]
    assert [entry["path"] for entry in manifest["inputs"]] == [
        rel(sp.plan_path(pinned_run)),
        *(rel(sp.cohort_path(pinned_run, k[0], kind)) for k in KEYS for kind in KINDS),
    ]


def test_cohorts_of_other_rules_are_refused(pinned_run, tmp_path):
    other = {**RULES, "visit_end": "final_beam_break"}
    cohort = rate_io.read_cohort(sp.cohort_path(pinned_run, "a2", "no_swr"))["cohort"]
    rate_io.save_cohort(sp.cohort_path(pinned_run, "a2", "no_swr"), cohort, rules=other)
    with pytest.raises(SystemExit, match="different rules"):
        script.main(["--run-dir", str(pinned_run), "--output-dir", str(tmp_path / "o")])
    assert not (tmp_path / "o").exists()
