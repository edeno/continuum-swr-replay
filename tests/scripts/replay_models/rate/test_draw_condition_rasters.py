"""The event rasters by condition (``draw_condition_rasters.py``) drawn from a
small run of simulated sessions: the pinned run read when called, its
``views/condition_rasters/`` folder by default, the tables its pages are
drawn from, its record (the rules, the draft and why, the visits on no row of
each page, every file written with its sha256), and the refusal of a stale run
without ``--draft``."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay import paths, pinned_runs
from continuum_swr_replay.analysis.replay_models import series_runner as rs
from continuum_swr_replay.analysis.replay_models.rate import condition_rasters as cr
from continuum_swr_replay.analysis.replay_models.rate import io as rate_io
from continuum_swr_replay.runs import series_pieces as sp
from continuum_swr_replay.runs.io import rel
from continuum_swr_replay.visualization import condition_raster_pages as crp
from continuum_swr_replay.visualization import publication_style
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


#: Why the simulated run is stale: it stores no fit.
STALE = "stores no cohort or fit header"


@pytest.fixture
def drawn(pinned_run, monkeypatch):
    """The pinned run drawn as a draft into its own folder; the pages that
    were marked."""
    marked = []
    mark = publication_style.draw_draft_mark
    monkeypatch.setattr(
        publication_style,
        "draw_draft_mark",
        lambda fig, note: marked.append(note) or mark(fig, note),
    )
    script.main(["--per-animal", "6", "--draft"])
    return pinned_run / "views" / "condition_rasters", marked


def test_the_pages_of_the_pinned_run(pinned_run, drawn):
    out, _ = drawn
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
    assert [entry["path"] for entry in manifest["inputs"]] == [
        rel(sp.plan_path(pinned_run)),
        *(rel(sp.cohort_path(pinned_run, k[0], kind)) for k in KEYS for kind in KINDS),
    ]


def test_a_draft_marks_every_page_and_records_why(drawn):
    out, marked = drawn
    assert marked == [script.DRAFT_NOTE] * len(PAGES)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["draft"] is True
    assert len(manifest["stale"]) == 1 and STALE in manifest["stale"][0]


def test_a_stale_run_is_refused_without_draft(pinned_run, tmp_path):
    with pytest.raises(ValueError, match=STALE):
        script.main(["--output-dir", str(tmp_path / "o")])
    assert not (tmp_path / "o").exists()


def test_the_record_of_the_files_and_the_pages(pinned_run, drawn):
    out, _ = drawn
    manifest = json.loads((out / "manifest.json").read_text())
    written = {
        str(path.relative_to(out))
        for path in out.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    }
    assert set(manifest["files"]) == written
    assert len(written) == 2 * len(PAGES) + 1 + len(cr.TABLES)
    for name, sha256 in manifest["files"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == sha256
    visits = pd.read_parquet(out / "tables" / "visits.parquet")
    pages = cr.condition_pages(visits)
    assert manifest["pages"] == {
        p.name: {"visits_on_no_row": p.n_on_no_row()} for p in pages
    }
    # every animal's first visit of an epoch is on no row of the previous reward
    first = visits.groupby("epoch_id")["visit_index"].transform("min")
    assert manifest["pages"]["previous_reward"]["visits_on_no_row"] >= int(
        (visits["visit_index"] == first).sum()
    )


def test_an_earlier_record_is_removed_first(pinned_run, tmp_path, monkeypatch):
    out = tmp_path / "o"
    out.mkdir()
    (out / "manifest.json").write_text("{}")

    def fail(*args, **kwargs):
        raise RuntimeError("stopped while drawing")

    monkeypatch.setattr(crp, "draw_after_event_page", fail)
    with pytest.raises(RuntimeError, match="stopped"):
        script.main(["--output-dir", str(out), "--per-animal", "6", "--draft"])
    assert not (out / "manifest.json").exists()


def test_the_sample_follows_the_seed(pinned_run, tmp_path):
    files = {}
    for name, seed in (("a", "1"), ("b", "1"), ("c", "2")):
        out = tmp_path / name
        script.main(
            ["--output-dir", str(out), "--per-animal", "3", "--seed", seed, "--draft"]
        )
        files[name] = json.loads((out / "manifest.json").read_text())["files"]
    raster = "raster_reward.png"
    assert files["a"][raster] == files["b"][raster] != files["c"][raster]
    # the tables do not depend on the sample
    for table in cr.TABLES:
        path = f"tables/{table}.parquet"
        assert np.unique([files[n][path] for n in files]).size == 1


def test_cohorts_of_other_rules_are_refused(pinned_run, tmp_path):
    other = {**RULES, "visit_end": "final_beam_break"}
    cohort = rate_io.read_cohort(sp.cohort_path(pinned_run, "a2", "no_swr"))["cohort"]
    rate_io.save_cohort(sp.cohort_path(pinned_run, "a2", "no_swr"), cohort, rules=other)
    with pytest.raises(SystemExit, match="different rules"):
        script.main(
            [
                "--run-dir",
                str(pinned_run),
                "--output-dir",
                str(tmp_path / "o"),
                "--draft",
            ]
        )
    assert not (tmp_path / "o").exists()
