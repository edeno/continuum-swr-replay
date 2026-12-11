"""The content series runner plans the sessions the epoch register analyzes,
and reports those with no row of the event-arm table and, per kind, those
with no event of the kind."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models import series_runner as rs
from continuum_swr_replay.analysis.replay_models import visit_tables as vt
from continuum_swr_replay.analysis.replay_models.content import (
    family as content_family,
)
from continuum_swr_replay.data_loaders import epoch_register
from continuum_swr_replay.runs import series_pieces as sp
from continuum_swr_replay.runs.fit_provenance import fit_provenance_path
from scripts.replay_models.content import fit_content_series as fit_script
from tests.scripts.replay_models.rate.conftest import COMMIT, KEYS, write_register
from tests.support._content_series_tables import synthetic_sessions

#: Analyzed by the register but absent from the event-arm table.
ABSENT = tuple(KEYS[1])
#: In the table with no SWR event.
NO_SWR_ONLY = tuple(KEYS[2])


@pytest.fixture
def gappy(monkeypatch, tmp_path_factory):
    table, experiences, visits = synthetic_sessions(
        tuple(KEYS), n_visits=50, seed=8, no_overlap=True
    )
    event_arms = {
        tuple(str(v) for v in key): part
        for key, part in table.groupby(["animal", "session_date", "epoch"])
    }
    del event_arms[ABSENT]
    part = event_arms[NO_SWR_ONLY]
    event_arms[NO_SWR_ONLY] = part[~part["is_swr"].astype(bool)]
    by_session = {
        tuple(key): part
        for key, part in visits.groupby(["animal", "session_date", "epoch"])
    }
    none = pd.DataFrame({"event_start_s": [], "reason": [], "in_default_set": []})
    tables = vt.ContentTables(
        event_arms=event_arms,
        experiences_of=lambda key: experiences[key],
        visits_of=lambda key, exclusions=None: by_session[key],
        not_at_risk_of=lambda key, kind, cap, exclusions=None: none,
        inputs={},
    )
    register = tmp_path_factory.mktemp("register") / "epoch_register.csv"
    monkeypatch.setattr(epoch_register, "REGISTER_PATH", write_register(register))
    monkeypatch.setattr(vt, "load_content_tables", lambda: tables)
    monkeypatch.setattr(rs, "code_state", lambda: {"commit": COMMIT, "dirty": False})
    return tables


def test_the_register_sets_the_planned_sessions_and_the_gaps_are_reported(
    gappy, tmp_path
):
    run_dir = content_family.make_plan(
        [
            "plan",
            "--run-id",
            "t",
            "--response",
            "simulated:nothing:3",
            "--output-root",
            str(tmp_path),
            "--models",
            "C1",
        ]
    )
    plan = rs.read_plan(run_dir)
    assert ABSENT in plan.session_keys("chimi")
    without_rows = plan.source[vt.WITHOUT_EVENT_ARM_ROWS]
    assert without_rows == {"sessions": ["/".join(ABSENT)], "n": 1}
    fit_script.main(["cohort", "--run-dir", str(run_dir)])
    for animal, kind, expected in (
        ("chimi", "swr", [ABSENT]),
        ("chimi", "no_swr", [ABSENT]),
        ("j16", "swr", [NO_SWR_ONLY]),
        ("j16", "no_swr", []),
    ):
        path = sp.cohort_path(run_dir, animal, kind)
        stored = content_family.read_content_cohort(path)
        names = ["/".join(k) for k in expected]
        assert stored["sessions_without_events"] == names
        sidecar = json.loads(fit_provenance_path(path).read_text())
        assert sidecar["sessions_without_events"] == names
        assert sidecar["n_sessions_without_events"] == len(names)
