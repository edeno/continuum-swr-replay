"""Shared pieces of the rate series runner's tests: simulated sessions as
the runner's tables, an epoch register that analyzes them, a plan on them, and
the pieces' status. The code state is fixed (a clean tree at one commit), so
that a test does not depend on the checkout it runs in."""

from __future__ import annotations

import csv
import json

import pytest

from continuum_swr_replay.analysis.replay_models import series_runner as rs
from continuum_swr_replay.analysis.replay_models.rate import (
    rate_series_family as rate_family,
)
from continuum_swr_replay.analysis.replay_models.rate import visit_tables as vt
from continuum_swr_replay.data_loaders import epoch_register
from continuum_swr_replay.runs import series_pieces as sp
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
def tables() -> vt.Tables:
    sessions = {
        key: simulate_session(key, n_visits=30, seed=i) for i, key in enumerate(KEYS)
    }
    return vt.Tables(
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


def write_register(path, first_exposure=None):
    """An epoch register that analyzes every session of :data:`KEYS`, or
    excludes `first_exposure` (a key of KEYS) for ``FIRST_EXPOSURE``."""
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(epoch_register.COLUMNS)
        for key in KEYS:
            row = [f"{key[0]}{key[1]}_.nwb", key[2], "analyzed", "", "", "False"]
            if key == first_exposure:
                row[2:] = ["excluded", "FIRST_EXPOSURE", "p(R) 1 then 0.5", "True"]
            writer.writerow(row)
    return path


@pytest.fixture
def simulated(tables, monkeypatch, tmp_path_factory):
    register = tmp_path_factory.mktemp("register") / "epoch_register.csv"
    monkeypatch.setattr(epoch_register, "REGISTER_PATH", write_register(register))
    monkeypatch.setattr(vt, "load_tables", lambda: tables)
    monkeypatch.setattr(rs, "code_state", lambda: {"commit": COMMIT, "dirty": False})
    sp._COHORT.clear()
    rate_family._DESIGNS.clear()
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
