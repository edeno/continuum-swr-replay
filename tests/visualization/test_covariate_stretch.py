"""The content diagram's stretch search relaxes its criteria only when no
stretch qualifies, not on any other error."""

from __future__ import annotations

import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_definition.analysis_rules import (
    analysis_rules,
)
from continuum_swr_replay.analysis.replay_models.rate import io as rate_io
from continuum_swr_replay.analysis.replay_models.visit_cohort import CohortRows
from continuum_swr_replay.runs.series_pieces import cohort_path
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS
from continuum_swr_replay.visualization import content_covariate_diagram as ccd
from continuum_swr_replay.visualization import covariate_stretch as cst
from continuum_swr_replay.visualization import rate_covariate_diagram as diagram

KEY = ("a1", "20200101", "02_r1")


@pytest.fixture
def run_dir(tmp_path, monkeypatch):
    for kind, name in (("swr", "SWR"), ("no_swr", "No SWR")):
        rate_io.save_cohort(
            cohort_path(tmp_path, "a1", kind),
            {KEY: CohortRows(kind=name, rows=pd.DataFrame({"x": [0.0]}), counts={})},
            rules=analysis_rules(),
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


def test_a_found_stretch_keeps_the_content_rows_of_its_visits(run_dir, monkeypatch):
    """The stretch found is returned with the content rows of its visits only
    (the window's visits, read by the window's visit column)."""
    window = pd.DataFrame(
        {**dict(zip(SESSION_COLUMNS, KEY, strict=True)), "well_visit_id": [7, 8]}
    )
    monkeypatch.setattr(
        ccd, "choose_content_stretch", lambda *args: (window, window.iloc[:1])
    )
    monkeypatch.setattr(diagram, "stretch_of", lambda swr, no_swr, w: "stretch")
    content = pd.DataFrame({"well_visit_id": [6, 7, 8, 9], "x": [0, 1, 2, 3]})
    stretch, rows, read, record = cst.read_content_stretch(
        run_dir, "a1", lambda key: content
    )
    assert stretch == "stretch"
    assert rows["x"].tolist() == [1, 2]
    assert record["searched"] == "animal"
