"""Every assembled table carries a valid well-visit label and, with a run of
analysis-only intervals pinned, its analysis exclusions.

The tables of one small session are built by the real builders, one label is
changed, and each step that joins or gates the tables must refuse it.
"""

from __future__ import annotations

import pandas as pd
import pytest

from continuum_swr_replay import pinned_runs
from continuum_swr_replay.analysis.event_definition.analysis_exclusions import (
    LABEL_COLUMN,
)
from continuum_swr_replay.analysis.event_tables import table_runner
from continuum_swr_replay.analysis.event_tables.arm_patch_tables import (
    build_event_patch_table,
)
from continuum_swr_replay.analysis.event_tables.prepare_data import (
    assemble_canonical_tables,
)
from scripts.tables import write_regeneration_manifest as manifest
from tests.analysis.event_tables.test_replay_tables import (
    _location_contract_session,
    build_event_arm_table,
    build_event_table,
    build_stop_table,
)


def _unknown_label(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.assign(visit_context=["hallway", *frame["visit_context"].iloc[1:]])


def _no_label(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.drop(columns="visit_context")


def _in_visit_off_the_well(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.assign(visit_context="in_visit")


CHANGES = pytest.mark.parametrize(
    ("change", "message"),
    [
        (_unknown_label, "unknown visit_context"),
        (_no_label, "lacks required column"),
        (_in_visit_off_the_well, "not at_well"),
    ],
)
GRAINS = pytest.mark.parametrize("grain", ["event", "stop"])


@pytest.fixture
def tables() -> dict[str, pd.DataFrame]:
    """The event, event x arm and stop tables of a session of three events."""
    dot, env, trials, graph = _location_contract_session()
    events = build_event_table(dot, env, trials, graph)
    return {
        "event": events,
        "event_arm": build_event_arm_table(events, dot, env, trials, graph),
        "stop": build_stop_table(dot, trials, graph),
    }


def _assemble(tables: dict[str, pd.DataFrame]) -> tuple:
    return assemble_canonical_tables(
        [tables["event"]], [tables["event_arm"]], [tables["stop"]], []
    )


def test_tables_with_valid_labels_are_assembled(tables):
    events, arms, patches, stops, _ = _assemble(tables)

    assert (len(events), len(arms), len(patches), len(stops)) == (3, 27, 9, 3)


@GRAINS
@CHANGES
def test_the_assembly_refuses_a_table_with_a_bad_visit_label(
    tables, grain, change, message
):
    tables[grain] = change(tables[grain])

    with pytest.raises(ValueError, match=rf"^{grain} .*{message}"):
        _assemble(tables)


@GRAINS
def test_the_assembly_refuses_a_table_without_exclusions_while_a_run_is_pinned(
    tables, grain, monkeypatch
):
    """The other tables carry the column, so only `grain`'s is missing."""
    for name in {"event", "event_arm", "stop"} - {grain}:
        tables[name] = tables[name].assign(**{LABEL_COLUMN: ""})
    monkeypatch.setattr(pinned_runs, "ANALYSIS_ONLY_INTERVALS_RUN", "a_run")

    with pytest.raises(ValueError, match=rf"^{grain} has no '{LABEL_COLUMN}' column"):
        _assemble(tables)


@GRAINS
def test_the_regeneration_gate_refuses_a_table_with_a_bad_visit_label(
    tables, grain, monkeypatch, tmp_path
):
    stored = {
        "event_table": tables["event"],
        "event_arm_table": tables["event_arm"],
        "event_patch_table": build_event_patch_table(
            tables["event"], tables["event_arm"]
        ),
        "stop_table": tables["stop"],
        "event_sequence_table": pd.DataFrame(),
        "qvals_table": pd.DataFrame(),
    }
    stored[f"{grain}_table"] = _unknown_label(stored[f"{grain}_table"])
    monkeypatch.setattr(manifest, "read_table", lambda path: stored[path.stem])

    with pytest.raises(ValueError, match=f"^{grain} .*unknown visit_context"):
        manifest._validate_replay(tmp_path, expected_sessions=1)


def test_the_stop_only_build_refuses_a_stop_table_with_a_bad_visit_label(
    tables, monkeypatch, tmp_path
):
    """The stop-only table is not assembled, so its own build checks it."""
    monkeypatch.setattr(table_runner, "read_dot_with_swr_source", lambda path: None)
    monkeypatch.setattr(table_runner, "validate_dot_event_contract", lambda dot: None)
    monkeypatch.setattr(
        table_runner,
        "load_behavioral_context",
        lambda session, **kwargs: (pd.DataFrame(), pd.DataFrame(), object(), True),
    )
    monkeypatch.setattr(
        table_runner, "prepare_port_experiences", lambda frame, *, visit_end: frame
    )
    monkeypatch.setattr(
        table_runner, "build_stop_table", lambda *args: _unknown_label(tables["stop"])
    )
    session = {"dot_file": None, "nwb_file_name": "test1_.nwb", "epoch_name": "02_r1"}

    with pytest.raises(ValueError, match="^stop .*unknown visit_context"):
        table_runner.build_stop_table_scope(
            [session], from_cache=True, output_dir=tmp_path, visit_end="last_nose_poke"
        )
    assert not list(tmp_path.iterdir())
