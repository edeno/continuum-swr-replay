"""The content maps made end to end on one tiny synthetic epoch
(``tests/support/_content_map_epoch.py``): the analyzed events only, the
frames' diagram and a file for every page of both frames and both weightings
(the diagram first in each combined PDF), the tables drawn from and
a manifest, written last, with the rules, the session-cache record and every
file written. The event table's reader, the epoch's visits, its session cache
entry's track graph and the drawing of a page are stubbed; the frame and the
values are tested in ``tests/analysis/replay_models/content``, the pages in
``tests/visualization/test_content_map_panels.py``."""

from __future__ import annotations

import json
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_definition.analysis_rules import (
    analysis_rules,
)
from continuum_swr_replay.analysis.replay_models.content.map_frame import ROLES
from continuum_swr_replay.decoding.files import decode_paths
from continuum_swr_replay.paths import (
    CONTENT_MASS_ALONG_ARMS_DIR,
    processed_data_dir,
    replay_content_dir,
    table_path,
)
from continuum_swr_replay.runs.io import files_sha256, sha256_file
from continuum_swr_replay.tables.io import write_table
from continuum_swr_replay.visualization import content_map_panels, draft_inputs
from scripts.replay_models.content import draw_content_maps as script
from tests.support._analyzed_epochs import analyze
from tests.support._content_map_epoch import (
    epoch_events,
    epoch_head,
    epoch_mass,
    epoch_visits,
)
from tests.support._figure03_tables import spider_track
from tests.support._rules import with_current_rules
from tests.support._session_cache_fixtures import write_session_cache_entries

EPOCH = "j1620210706_02_r1_HPC"


def _write_decode_frame(path) -> None:
    """The decode frame's position columns ``read_epoch_position`` reads: the
    head near well 0, projected onto well 0's arm."""
    time = np.arange(0.0, 50.0, 0.002)
    head = epoch_head(time)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(
        pd.DataFrame(
            {
                "head_position_x": head[:, 0],
                "head_position_y": head[:, 1],
                "head_orientation": 0.0,
                "projected_x_position": 177.0,
                "projected_y_position": 50.0,
                "track_segment_id": 0.0,
            },
            index=pd.Index(time, name="time"),
        ),
        path,
    )


@pytest.fixture
def inputs(processed_data_root, monkeypatch):
    events = epoch_events()
    event_table = table_path("event_table", replay_content_dir())
    event_table.parent.mkdir(parents=True, exist_ok=True)
    write_table(with_current_rules(pd.DataFrame({"a": [1]})), event_table)
    monkeypatch.setattr(script, "read_swr_table", lambda path: events.copy())
    mass = processed_data_root / CONTENT_MASS_ALONG_ARMS_DIR
    mass.mkdir(parents=True)
    epoch_mass(events).to_parquet(mass / f"{EPOCH}.parquet")
    (mass / "manifest.json").write_text(
        json.dumps({"event_table": {"sha256": sha256_file(event_table)}})
    )
    _write_decode_frame(decode_paths(EPOCH, processed_data_root).data_over_time)
    monkeypatch.setattr(
        script, "cached_entry", lambda identifier: {"track_graph": spider_track()[0]}
    )
    monkeypatch.setattr(
        script,
        "prepared_port_experiences",
        lambda identifier, visit_end: epoch_visits(),
    )
    analyze(monkeypatch, [EPOCH])
    # the pages are drawn in tests/visualization/test_content_map_panels.py
    for name in ("draw_page", "draw_animal_page"):
        monkeypatch.setattr(
            content_map_panels, name, lambda *args: plt.figure(figsize=(1, 1))
        )
    return write_session_cache_entries([EPOCH])


def test_the_maps_are_drawn_from_the_analyzed_events(inputs):
    out = processed_data_dir() / script.CONTENT_MAPS_DIR
    script.main([])
    table = pd.read_parquet(out / "events.parquet")
    assert table["event_id"].tolist() == list(range(1, 9))  # not the event on the track
    assert table["epoch_id"].unique().tolist() == [EPOCH]
    # at the first visit after the switch (well 2), patch 1 is the patch just left
    after = table[table["well_visit_id"] == 2]
    assert after["left_patch"].tolist() == [1, 1]
    assert after["visits_since_patch_switch"].tolist() == [0, 0]
    assert table["visits_until_patch_switch"].tolist() == [0, 0, 1, 1, 0, 0, -1, -1]
    content = np.load(out / "content.npy")
    assert content.shape == (8, 9, 20)
    # every event: 34 time bins on its own arm, 17 on arm 7, which is its patch's
    # trunk at wells 2 and 3 (visits 2 and 3) and the trunk of the patch just
    # left at well 0 (visit 4); at well 1 (visit 1) no patch is left yet and
    # arm 7 is the trunk of the patch next to the well
    per_role = content.sum(axis=2)
    np.testing.assert_allclose(per_role[:, ROLES.index("leaf_current")], 34, rtol=1e-6)
    trunk = {
        "trunk_current": [0, 0, 17, 17, 17, 17, 0, 0],
        "trunk_left": [17, 17, 0, 0, 0, 0, 17, 17],
    }
    for role, expected in trunk.items():
        np.testing.assert_allclose(per_role[:, ROLES.index(role)], expected, atol=1e-5)
    assert per_role.sum() == pytest.approx(8 * 51)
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
                    f"{n}.{f}" for n in names for f in ("titles", "log", "mark")
                )
                # the kinds by the roles by the 20 segments, one map per column
                assert drawn["all_visits.log"].shape == (
                    len(drawn["all_visits.titles"]), 2, 9, 20,
                )  # fmt: skip
                # each map's animal: its median, 2.5th and 97.5th percentiles
                assert drawn["all_visits.mark"].shape == (
                    len(drawn["all_visits.titles"]), 2, 3, 2,
                )  # fmt: skip
            # the strict frame draws the four pages about history once per side
            assert len(names) == {"means": 11, "strict": 15}[prefix]
            # the frames' diagram, then the pages
            combined = (out / f"content_maps_{prefix}{suffix}.pdf").read_bytes()
            assert len(re.findall(rb"/Type /Page\b", combined)) == 1 + len(names)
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
    for ext in ("png", "pdf"):
        assert (out / f"frame_diagram.{ext}").stat().st_size > 0
    readings = pd.read_csv(out / "readings_per_animal.csv")
    assert set(readings["weighting"]) == {"epochs", "events"}
    assert set(readings["animal"]) == {"j16"}
    manifest = json.loads((out / "manifest.json").read_text())
    assert {"git_commit", "inputs", "details", "draft", "produced_by"} <= set(manifest)
    assert manifest["rules"] == analysis_rules(visits_of=[EPOCH])
    assert manifest["session_cache"]["sha256"] == files_sha256(inputs)
    assert manifest["draft"] is False and "stale" not in manifest
    details = manifest["details"]
    assert (details["n_events"], details["epochs"]) == (8, [EPOCH])
    # visit 1's two events have no patch just left; visit 4's no later switch
    assert details["n_events_on_no_page"] == 2
    assert details["n_events_without_later_switch"] == 2
    # the decode frame read is among the inputs
    decode = decode_paths(EPOCH, processed_data_dir()).data_over_time
    assert any(
        entry.get("sha256") == sha256_file(decode) for entry in manifest["inputs"]
    )
    # every file written, with its sha256 (the manifest itself last, not in it)
    written = {
        p.relative_to(out).as_posix()
        for p in out.rglob("*")
        if p.is_file() and p.name != "manifest.json"
    }
    assert set(manifest["outputs"]) == written
    assert manifest["outputs"]["events.parquet"] == sha256_file(out / "events.parquet")


def test_a_draft_records_its_stale_inputs_and_marks_every_page(inputs, monkeypatch):
    mass = processed_data_dir() / CONTENT_MASS_ALONG_ARMS_DIR
    (mass / "manifest.json").write_text(
        json.dumps({"event_table": {"sha256": "other"}})
    )
    marked = []
    monkeypatch.setattr(
        draft_inputs, "draw_draft_mark", lambda fig, note: marked.append(note)
    )
    out = processed_data_dir() / "elsewhere"
    script.main(["--output-dir", str(out), "--draft"])
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["draft"] is True and manifest["stale"]
    pages = [p for p in manifest["outputs"] if p.endswith(".png")]
    assert len(marked) == len(pages) > 0


def test_a_content_mass_run_of_another_event_table_is_refused(inputs):
    mass = processed_data_dir() / CONTENT_MASS_ALONG_ARMS_DIR
    (mass / "manifest.json").write_text(
        json.dumps({"event_table": {"sha256": "other"}})
    )
    with pytest.raises(ValueError, match="--draft"):
        script.main(["--output-dir", str(processed_data_dir() / "elsewhere")])
    assert not (processed_data_dir() / "elsewhere").exists()


def test_an_epoch_with_no_content_mass_file_is_refused_by_name(inputs):
    """``collect`` names the epoch (the readers of the run refuse a missing
    analyzed epoch before; this guards an epoch of the events outside them)."""
    with pytest.raises(ValueError, match=f"^{EPOCH}: no file in the content-mass run"):
        script.collect(epoch_events(on_track=False), {})


def test_the_data_are_checked_before_a_file_is_written(inputs, monkeypatch):
    """The pump 2 s after arrival: the events 1.5 s after arrival on rewarded
    visits start before it, and the reward page refuses them, before a file
    is written, and the earlier manifest is not left in place."""
    visits = epoch_visits()
    visits["reward_on_time"] = visits["arrival_time"].where(visits["is_reward"]) + 2.0
    visits["outcome_known_time"] = visits["arrival_time"] + 2.0
    monkeypatch.setattr(
        script, "prepared_port_experiences", lambda identifier, visit_end: visits
    )
    out = processed_data_dir() / "elsewhere"
    with pytest.raises(ValueError, match="before the pump's onset"):
        script.main(["--output-dir", str(out)])
    assert not out.exists()


def test_a_run_that_fails_while_writing_leaves_no_manifest(inputs, monkeypatch):
    out = processed_data_dir() / "elsewhere"
    out.mkdir()
    (out / "manifest.json").write_text("{}")

    def fail(*args):
        raise RuntimeError("drawing failed")

    monkeypatch.setattr(content_map_panels, "draw_page", fail)
    with pytest.raises(RuntimeError, match="drawing failed"):
        script.main(["--output-dir", str(out)])
    assert not (out / "manifest.json").exists()


def _read(out):
    from continuum_swr_replay.analysis.replay_models.content.map_outputs import (
        read_content_maps,
    )

    return read_content_maps(out, table_path("event_table", replay_content_dir()))


def test_a_figure_reads_the_stored_maps_by_name(inputs):
    """The drawn values of the frame by history, each page's columns by their
    titles, with each column's animal marks; the manifest names the event
    table and the content-mass run the maps were made from."""
    out = processed_data_dir() / script.CONTENT_MAPS_DIR
    script.main([])
    maps = _read(out)
    assert maps.titles["since_arrival"][0] == "under 2 s\nafter arrival"
    logs, marks = maps.column("since_arrival", "under 2 s\nafter arrival")
    assert logs.shape == (2, 9, 20) and marks.shape == (2, 3, 2)
    with np.load(out / "drawn_means.npz", allow_pickle=False) as drawn:
        c = drawn["across_switch.titles"].tolist().index("last visit\nbefore the move")
        np.testing.assert_array_equal(
            maps.column("across_switch", "last visit\nbefore the move")[1],
            drawn["across_switch.mark"][c],
        )
    with pytest.raises(KeyError, match="has no column 'in a minute'"):
        maps.column("since_arrival", "in a minute")
    manifest = json.loads((out / "manifest.json").read_text())
    event_table = table_path("event_table", replay_content_dir())
    assert manifest["event_table"]["sha256"] == sha256_file(event_table)
    mass = processed_data_dir() / CONTENT_MASS_ALONG_ARMS_DIR
    assert manifest[CONTENT_MASS_ALONG_ARMS_DIR]["sha256"] == sha256_file(
        mass / "manifest.json"
    )


def _edit_manifest(out, change):
    manifest = json.loads((out / "manifest.json").read_text())
    change(manifest)
    (out / "manifest.json").write_text(json.dumps(manifest))


@pytest.mark.parametrize(
    ("spoil", "message"),
    [
        (lambda out: (out / "manifest.json").unlink(), "has no manifest.json"),
        (
            lambda out: _edit_manifest(out, lambda m: m.update(draft=True)),
            "is a draft",
        ),
        (
            lambda out: _edit_manifest(
                out, lambda m: m["details"].update(epochs=[EPOCH, "other_02_r1_HPC"])
            ),
            "other_02_r1_HPC",
        ),
        (
            lambda out: _edit_manifest(
                out, lambda m: m["rules"].update(visit_end="final_beam_break")
            ),
            "visit_end",
        ),
        (
            lambda out: _edit_manifest(out, lambda m: m.pop("event_table")),
            "records no event_table",
        ),
        (
            lambda out: _edit_manifest(
                out, lambda m: m["event_table"].update(sha256="other")
            ),
            "another event table",
        ),
        (
            lambda out: (
                processed_data_dir() / CONTENT_MASS_ALONG_ARMS_DIR / "manifest.json"
            ).write_text(json.dumps({"event_table": {"sha256": "other"}})),
            "content-mass run",
        ),
        (
            lambda out: np.savez(out / "drawn_means.npz", x=np.zeros(1)),
            "drawn_means.npz is not the file its run wrote",
        ),
    ],
)
def test_stale_or_incomplete_maps_are_refused(inputs, spoil, message):
    out = processed_data_dir() / script.CONTENT_MAPS_DIR
    script.main([])
    _read(out)  # current: read
    spoil(out)
    with pytest.raises(ValueError, match=message):
        _read(out)


def test_maps_without_animal_marks_are_refused(inputs):
    """A values file of maps alone (stored before the marks were) is refused,
    even when its manifest records it."""
    out = processed_data_dir() / script.CONTENT_MAPS_DIR
    script.main([])
    with np.load(out / "drawn_means.npz", allow_pickle=False) as drawn:
        kept = {k: drawn[k] for k in drawn if not k.endswith(".mark")}
    np.savez(out / "drawn_means.npz", **kept)
    _edit_manifest(
        out,
        lambda m: m["outputs"].update(
            {"drawn_means.npz": sha256_file(out / "drawn_means.npz")}
        ),
    )
    with pytest.raises(ValueError, match="holds no animal marks"):
        _read(out)
