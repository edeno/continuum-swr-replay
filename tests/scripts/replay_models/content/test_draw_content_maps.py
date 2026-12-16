"""The content maps made end to end on one tiny synthetic epoch: the analyzed
events only, a file for every page of both frames and both weightings, the
tables drawn from and a manifest with the rules and the session-cache record.
The event table's reader, the epoch's visits and the drawing of a page are
stubbed; the frame and the values are tested in
``tests/analysis/replay_models/content``, the pages in
``tests/visualization/test_content_map_panels.py``."""

from __future__ import annotations

import json
import types

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_definition.analysis_rules import (
    analysis_rules,
)
from continuum_swr_replay.decoding.files import decode_paths
from continuum_swr_replay.paths import (
    CONTENT_MASS_ALONG_ARMS_DIR,
    processed_data_dir,
    replay_content_dir,
    table_path,
)
from continuum_swr_replay.runs.io import files_sha256, sha256_file
from continuum_swr_replay.tables.io import write_table
from continuum_swr_replay.visualization import content_map_panels
from scripts.replay_models.content import draw_content_maps as script
from tests.support._analyzed_epochs import analyze
from tests.support._figure03_tables import spider_track
from tests.support._port_experience_fixtures import PORT_EXPERIENCE_COLUMNS
from tests.support._rules import with_current_rules
from tests.support._session_cache_fixtures import write_session_cache_entries

EPOCH = "j1620210706_02_r1_HPC"
PORTS = [0, 1, 2, 3, 0]
"""The visits' wells: two in patch 1, a switch to patch 2, back to patch 1."""


def _visits() -> pd.DataFrame:
    arrival = 10.0 * np.arange(len(PORTS))
    visits = pd.DataFrame(
        {
            "experience_id": np.arange(len(PORTS)),
            "movement_trial_number": pd.array([pd.NA, 0, 1, 2, 3], dtype="Int64"),
            "is_initial_experience": [True] + [False] * 4,
            "is_boundary_derived": False,
            "outcome_observed": True,
            "port": PORTS,
            "patch": [1 + p // 2 for p in PORTS],
            "arrival_time": arrival,
            "departure_time": arrival + 8.0,
            "reward_on_time": np.where([1, 0, 1, 0, 1], arrival + 1.0, np.nan),
            "is_reward": [True, False, True, False, True],
        }
    )
    visits["outcome_known_time"] = arrival + 1.0
    return visits[[*PORT_EXPERIENCE_COLUMNS]]


def _events() -> pd.DataFrame:
    """Two events per visit after the first, one of each kind, and an event on
    the track, which no map reads."""
    visit = np.repeat(np.arange(1, len(PORTS)), 2)
    start = 10.0 * visit + np.tile([1.5, 3.0], len(PORTS) - 1)
    table = pd.DataFrame(
        {
            "event_id": pd.Series(np.arange(1, visit.size + 1), dtype="uint64"),
            "animal": "j16",
            "session_date": 20210706,
            "epoch": "02_r1",
            "is_swr": np.tile([False, True], len(PORTS) - 1),
            "event_start_s": start,
            "event_end_s": start + 0.1,
            "event_duration_s": 0.1,
            "time_since_visit_start_s": start - 10.0 * visit,
            "time_until_visit_end_s": 10.0 * visit + 8.0 - start,
            "is_rewarded_outcome": [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0],
            "well_visit_id": pd.array(visit, dtype="Int64"),
            "occupancy_well_arm": np.asarray(PORTS)[visit],
            "visit_context": "in_visit",
        }
    )
    track = table.iloc[[0]].assign(
        event_id=pd.Series([99], dtype="uint64"),
        event_start_s=9.0,
        event_end_s=9.1,
        visit_context="track_center",
    )
    return pd.concat([table, track], ignore_index=True)


def _mass(events: pd.DataFrame) -> pd.DataFrame:
    """Each event's content: one place bin of its own arm and one of arm 7."""
    rows = []
    for event_id, arm in zip(
        events["event_id"], events["occupancy_well_arm"], strict=True
    ):
        rows += [(event_id, 1.0, arm, 2, 10), (event_id, 0.5, 7, 5, 10)]
    return pd.DataFrame(
        rows, columns=["event_id", "weight", "arm", "place_bin", "n_place_bins"]
    )


@pytest.fixture
def inputs(processed_data_root, monkeypatch):
    events = _events()
    event_table = table_path("event_table", replay_content_dir())
    event_table.parent.mkdir(parents=True, exist_ok=True)
    write_table(with_current_rules(pd.DataFrame({"a": [1]})), event_table)
    monkeypatch.setattr(script, "read_swr_table", lambda path: events.copy())
    mass = processed_data_root / CONTENT_MASS_ALONG_ARMS_DIR
    mass.mkdir(parents=True)
    _mass(events).to_parquet(mass / f"{EPOCH}.parquet")
    (mass / "manifest.json").write_text(
        json.dumps({"event_table": {"sha256": sha256_file(event_table)}})
    )
    files = decode_paths(EPOCH, processed_data_root)
    files.environment.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(
        types.SimpleNamespace(track_graph=spider_track()[0]), files.environment
    )
    time = np.arange(0.0, 50.0, 0.002)
    pd.to_pickle(
        pd.DataFrame(
            {"head_position_x": 177.0, "head_position_y": 50.0},
            index=pd.Index(time, name="time"),
        ),
        files.data_over_time,
    )
    monkeypatch.setattr(
        script, "prepared_port_experiences", lambda identifier, visit_end: _visits()
    )
    analyze(monkeypatch, [EPOCH])
    # the pages are drawn in tests/visualization/test_content_map_panels.py
    for name in ("draw_page", "draw_animal_page"):
        monkeypatch.setattr(
            content_map_panels, name, lambda *args: plt.figure(figsize=(1, 1))
        )
    return write_session_cache_entries([EPOCH])


def test_the_maps_are_drawn_from_the_analyzed_events(inputs):
    script.main([])
    out = processed_data_dir() / script.CONTENT_MAPS_DIR
    table = pd.read_parquet(out / "events.parquet")
    assert table["event_id"].tolist() == list(range(1, 9))  # not the event on the track
    assert table["epoch_id"].unique().tolist() == [EPOCH]
    # at the first visit after the switch (well 2), patch 1 is the patch just left
    after = table[table["well_visit_id"] == 2]
    assert after["left_patch"].tolist() == [1, 1] and after[
        "visits_since_patch_switch"
    ].tolist() == [0, 0]
    assert table["visits_until_patch_switch"].tolist() == [0, 0, 1, 1, 0, 0, -1, -1]
    assert np.load(out / "content.npy").shape == (8, 9, 20)
    for prefix in ("means", "strict"):
        for suffix in ("", "_by_events"):
            assert (out / f"content_maps_{prefix}{suffix}.pdf").is_file()
            assert (out / f"content_maps_{prefix}{suffix}_by_animal.pdf").is_file()
            with np.load(
                out / f"drawn_{prefix}{suffix}.npz", allow_pickle=False
            ) as drawn:
                names = [
                    key.removesuffix(".log") for key in drawn if key.endswith(".log")
                ]
                assert sorted(drawn) == sorted(
                    f"{n}.{f}" for n in names for f in ("titles", "log")
                )
                # the kinds by the roles by the 20 segments, one map per column
                assert drawn["all_visits.log"].shape == (
                    len(drawn["all_visits.titles"]),
                    2,
                    9,
                    20,
                )
            # the strict frame draws the four pages about history once per side
            assert len(names) == {"means": 11, "strict": 15}[prefix]
            for name in names:
                assert (out / f"{prefix}_{name}{suffix}.png").is_file()
            with np.load(
                out / f"by_animal_{prefix}{suffix}.npz", allow_pickle=False
            ) as animal:
                assert animal["animals"].tolist() == ["j16"]
                assert animal["all_visits.by_animal"].shape[2] == 1
                # one event of each kind in each visit with a patch just left:
                # visits 2 to 4, not visit 1, before the first switch
                assert animal["all_visits.counts"].sum(axis=0).tolist() == [[3], [3]]
                assert not any(key.startswith("recent_visits") for key in animal)
    assert any((out / "by_animal").glob("means_all_visits_0*.png"))
    readings = pd.read_csv(out / "readings_per_animal.csv")
    assert set(readings["weighting"]) == {"epochs", "events"}
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["rules"] == analysis_rules(visits_of=[EPOCH])
    assert manifest["session_cache"]["sha256"] == files_sha256(inputs)
    assert (manifest["n_events"], manifest["epochs"], manifest["draft"]) == (
        8,
        [EPOCH],
        False,
    )
    assert "stale" not in manifest


def test_a_content_mass_run_of_another_event_table_is_refused(inputs):
    mass = processed_data_dir() / CONTENT_MASS_ALONG_ARMS_DIR
    (mass / "manifest.json").write_text(
        json.dumps({"event_table": {"sha256": "other"}})
    )
    with pytest.raises(ValueError, match="--draft"):
        script.main(["--output-dir", str(processed_data_dir() / "elsewhere")])
    assert not (processed_data_dir() / "elsewhere").exists()
