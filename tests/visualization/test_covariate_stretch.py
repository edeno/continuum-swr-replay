"""The content diagram's stretch search relaxes its criteria only when no
stretch qualifies, not on any other error."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS
from continuum_swr_replay.visualization import content_covariate_diagram as ccd
from continuum_swr_replay.visualization import covariate_stretch as cst
from continuum_swr_replay.visualization import rate_covariate_diagram as diagram

KEY = ("a1", "20200101", "02_r1")


@pytest.fixture
def run_dir(tmp_path, monkeypatch):
    folder = tmp_path / cst.COHORTS
    folder.mkdir()
    for kind in ("swr", "no_swr"):
        pd.to_pickle(
            {"cohort": {KEY: SimpleNamespace(rows=pd.DataFrame())}},
            folder / f"a1__{kind}.pkl",
        )
    frame = pd.DataFrame({"x": [1]})
    monkeypatch.setattr(diagram, "visit_table", lambda swr, no_swr: frame)
    monkeypatch.setattr(ccd, "event_summary", lambda rows: frame)
    monkeypatch.setattr(ccd, "visit_history", lambda rows: frame)
    return tmp_path


def test_an_error_other_than_no_stretch_is_not_read_as_no_stretch(run_dir, monkeypatch):
    def broken(*args, **kwargs):
        raise ValueError("a column is missing")

    monkeypatch.setattr(ccd, "choose_content_stretch", broken)
    with pytest.raises(ValueError, match="a column is missing"):
        cst.read_content_stretch(run_dir, "a1", lambda key: pd.DataFrame({"x": [1]}))


def test_no_qualifying_stretch_after_every_relaxation_is_refused(run_dir, monkeypatch):
    calls = []

    def none_found(visits, events, history, settings):
        calls.append(settings)
        raise ValueError(f"{cst.NO_STRETCH}: the criteria")

    monkeypatch.setattr(ccd, "choose_content_stretch", none_found)
    with pytest.raises(ValueError, match="no stretch qualifies"):
        cst.read_content_stretch(run_dir, "a1", lambda key: pd.DataFrame({"x": [1]}))
    assert len(calls) == 1 + len(ccd.RELAXATIONS)


def test_the_diagrams_own_no_stretch_error_is_recognized():
    empty = pd.DataFrame(columns=[*SESSION_COLUMNS, "visit_index"])
    with pytest.raises(cst.NoStretchError):
        cst._choose_content_stretch(empty, empty, empty, ccd.StretchSettings())
