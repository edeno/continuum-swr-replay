"""Shared pieces of the rate series runner's tests: simulated sessions as
the runner's tables, a plan on them, and the pieces' status. The code state
is fixed (a clean tree at one commit), so that a test does not depend on the
checkout it runs in."""

from __future__ import annotations

import json

import pytest

from scripts.replay_models.rate import _rate_series_run as rs
from scripts.replay_models.rate import fit_rate_series as fit_script
from tests.support._event_history_simulation import simulate_session

#: The commit the tests' code state names.
COMMIT = "c0ffee" + "0" * 34

KEYS = [
    ("chimi", "20200101", "02_r1"),
    ("chimi", "20200102", "02_r1"),
    ("j16", "20200101", "02_r1"),
    ("j16", "20200102", "02_r1"),
]


@pytest.fixture(scope="module")
def tables() -> rs.Tables:
    sessions = {
        key: simulate_session(key, n_visits=30, seed=i) for i, key in enumerate(KEYS)
    }
    return rs.Tables(
        stops={k: s.stop_table for k, s in sessions.items()},
        events={k: s.events for k, s in sessions.items()},
        # the last session has no excluded time: no row, as in the real table
        excluded={
            k: s.excluded_intervals for k, s in sessions.items() if k != KEYS[-1]
        },
        qvals=None,
        experiences_of=lambda key: sessions[key].port_experiences,
        inputs={},
    )


@pytest.fixture
def simulated(tables, monkeypatch):
    monkeypatch.setattr(rs, "load_tables", lambda: tables)
    monkeypatch.setattr(rs, "code_state", lambda: {"commit": COMMIT, "dirty": False})
    fit_script._TABLES.clear()
    fit_script._COHORT.clear()
    fit_script._DESIGNS.clear()
    return tables


def _plan(
    tmp_path, *extra, response="simulated:nothing_planted:3", models=("B0", "B2")
):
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


def _status(run_dir, stage):
    return {
        p.stem: json.loads(p.read_text())
        for p in (run_dir / "pieces" / stage).glob("*.json")
    }
