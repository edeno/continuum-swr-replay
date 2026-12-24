"""Every analysis that reads SWR labels or times reads them from the one source.

Each consumer's own entry point is run on a decode frame whose stored
``SWR_event`` (the decode's ``RippleTimesV1`` labels) marks a ripple the source
does not have, and the source's inventory marks three the frame does not, one
of which the configured artifact run masks. What reaches the consumer must be
the source's two kept SWRs: the frame a builder gets, the labels a loader
returns. No consumer passes the artifacts; the source resolves them, so every
consumer gets the same ones. Where a consumer
reads the frame and then needs Spyglass or a decode the test cannot supply,
the next call it makes is replaced by a recorder that keeps the frame and stops
it there.

Every table built from these labels is published with the source's stamp, and
every reader that combines a shipped table's SWR columns with the source's live
labels refuses a table stamped with another source.

The static checks at the end keep it that way: no module outside the decode
writers and an explained list reads the stored ripples or a decode frame's
pickle directly.

Offline: the inventory and register are written under ``tmp_path``; scripts
that import ``load_data`` are imported with ``spyglass`` stubbed.
"""

from __future__ import annotations

import ast
import importlib
import re
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_definition import analyzed_time, swr_source
from continuum_swr_replay.analysis.event_definition.analysis_rules import (
    analysis_rules,
)
from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    swr_event_labels,
)
from continuum_swr_replay.analysis.event_definition.classified_table import (
    build_classified_nonlocal_event_table,
)
from continuum_swr_replay.analysis.event_definition.swr_source import SwrSourceError
from continuum_swr_replay.data_loaders import epoch_register
from continuum_swr_replay.intervals import interval_mask
from continuum_swr_replay.tables.io import read_table, write_table
from tests.support._rules import with_current_rules
from tests.support._swr_inventory_fixtures import (
    stamp_event_rules,
    use_swr_source,
    write_artifact_run,
    write_swr_inventory,
)

REPO = Path(__file__).resolve().parents[3]
NWB = "j1620210706_.nwb"
EPOCH = "02_r1"
EPOCH_ID = "j1620210706_02_r1_HPC"
TIME = np.round(100.0 + np.arange(2000) / 500.0, 6)
"""A 500 Hz decode grid, 100.000-103.998 s."""
SOURCE_SWRS = [(100.50, 100.56), (101.00, 101.04), (102.00, 102.10)]
ARTIFACT = ("spk", 102.15, 102.15)
"""The configured artifact run's one core, a spike-only line: padded by 0.1 s
(``PADDING_S``) it covers [102.05, 102.25] and drops the third source
SWR."""
KEPT_SWRS = SOURCE_SWRS[:2]
"""The source's SWRs every consumer must see: the artifact-overlapping one is
dropped by the source itself, so no consumer passes artifacts."""
STORED_SWR = (103.00, 103.10)
"""The decode's stored ripple, which the source does not have."""


class _Stop(Exception):
    """Raised by a recorder once the consumer has handed it the frame."""


@pytest.fixture
def source(tmp_path, monkeypatch):
    """The source's configured inventory and artifact run are synthetic ones
    under ``tmp_path``."""
    inventory = write_swr_inventory(tmp_path, {EPOCH_ID: SOURCE_SWRS})
    artifacts = write_artifact_run(tmp_path, {EPOCH_ID: [ARTIFACT]})
    use_swr_source(monkeypatch, inventory, artifacts)
    return inventory


@pytest.fixture
def register(tmp_path, monkeypatch):
    path = tmp_path / "epoch_register.csv"
    pd.DataFrame(
        [[NWB, EPOCH, "analyzed", "", "", "False"]],
        columns=list(epoch_register.COLUMNS),
    ).to_csv(path, index=False)
    monkeypatch.setattr(epoch_register, "REGISTER_PATH", path)


def source_labels() -> np.ndarray:
    return swr_event_labels(TIME, EPOCH_ID, speed=np.zeros(TIME.size))


def stored_labels() -> np.ndarray:
    labels = np.zeros(TIME.size, dtype=int)
    labels[(TIME >= STORED_SWR[0]) & (TIME <= STORED_SWR[1])] = 1
    return labels


def decode_frame(**columns) -> pd.DataFrame:
    """A decode's ``data_over_time``, as ``get_data_over_time`` saves it."""
    frame = pd.DataFrame(
        {
            "non_local_event": 0,
            "SWR_event": stored_labels(),
            "MUA_event": 0,
            "Non-Local_Continuous_prob": 0.0,
            "Non-Local_Fragmented_prob": 0.0,
            "ahead_behind_distance": 0.0,
            "head_speed": 0.0,
            "n_SWR": 1,
            "animal": "j16",
            "day": 20210706,
            "epoch": EPOCH,
            "nwb_file_name": NWB,
            **columns,
        },
        index=pd.Index(TIME, name="time"),
    )
    return stamp_event_rules(frame)


def assert_source_labels(frame: pd.DataFrame) -> None:
    labels = frame["SWR_event"].to_numpy()
    np.testing.assert_array_equal(labels, source_labels())
    assert sorted(set(labels) - {0}) == [1, 2]  # the artifact dropped SWR 3
    assert "n_SWR" not in frame.columns
    # excluded time (the mask widened by 0.3 s) is not analyzed: neither SWR
    # nor non-SWR
    ((start, end),) = analyzed_time.excluded_intervals(EPOCH_ID).to_numpy()
    in_excluded = (TIME >= start) & (TIME <= end)
    assert in_excluded.any()
    np.testing.assert_array_equal(frame["swr_observed"].to_numpy(), ~in_excluded)


def recorder(seen: list):
    def record(frame, *args, **kwargs):
        seen.append(frame)
        raise _Stop

    return record


@pytest.fixture
def offline(monkeypatch):
    """Import a script with ``spyglass`` stubbed; forget it afterward."""
    common = types.ModuleType("spyglass.common")
    common.PositionIntervalMap = type("PositionIntervalMap", (), {})
    monkeypatch.setitem(sys.modules, "spyglass", types.ModuleType("spyglass"))
    monkeypatch.setitem(sys.modules, "spyglass.common", common)
    data_loaders = importlib.import_module("continuum_swr_replay.data_loaders")
    load_data_was_cached = "load_data" in vars(data_loaders)
    bound = ("continuum_swr_replay.data_loaders.bandit_task",)
    fresh_bound = [name for name in bound if name not in sys.modules]
    imported: list[str] = []

    def load(name: str):
        if name not in sys.modules:
            imported.append(name)
        return importlib.import_module(name)

    yield load

    for name in [*imported, *fresh_bound]:
        sys.modules.pop(name, None)
        parent, _, child = name.rpartition(".")
        if parent in sys.modules:
            vars(sys.modules[parent]).pop(child, None)
    if not load_data_was_cached:
        vars(data_loaders).pop("load_data", None)


# --------------------------------------------------------------------------
# The canonical event table's is_swr
# --------------------------------------------------------------------------


def test_the_event_tables_is_swr_follows_the_source(source):
    """One non-local event inside a source SWR, one inside the stored ripple."""
    nonlocal_event = np.zeros(TIME.size, dtype=int)
    nonlocal_event[(TIME >= 101.01) & (TIME <= 101.03)] = 1
    nonlocal_event[(TIME >= 103.02) & (TIME <= 103.06)] = 2
    probability = np.where(nonlocal_event > 0, 0.95, 0.0)
    dot = decode_frame(
        non_local_event=nonlocal_event, **{"Non-Local_Continuous_prob": probability}
    )

    stored = build_classified_nonlocal_event_table(dot)
    new = build_classified_nonlocal_event_table(analyzed_time.with_swr_source(dot))

    assert stored["is_swr"].tolist() == [False, True]
    assert new["is_swr"].tolist() == [True, False]
    assert new["matched_swr_event"].tolist()[0] == 2


# --------------------------------------------------------------------------
# The table builders' per-session reads
# --------------------------------------------------------------------------


@pytest.fixture
def saved_decode(tmp_path):
    path = tmp_path / f"{EPOCH_ID}_80_data_over_time.pkl"
    decode_frame().to_pickle(path)
    results = tmp_path / f"{EPOCH_ID}_results.nc"
    results.write_bytes(b"")
    return {
        "nwb_file_name": NWB,
        "epoch_name": EPOCH,
        "session_id": EPOCH_ID,
        "brain_area": "HPC",
        "dot_file": path,
        "env_file": tmp_path / f"{EPOCH_ID}_environment.pkl",
        "results_file": results,
    }


def test_the_replay_tables_build_on_the_sources_labels(
    source, saved_decode, monkeypatch
):
    from continuum_swr_replay.analysis.event_tables import prepare_data

    seen: list = []
    monkeypatch.setattr(prepare_data, "validate_dot_event_contract", recorder(seen))

    with pytest.raises(_Stop):
        prepare_data.build_session_tables(saved_decode, visit_end="last_nose_poke")

    assert_source_labels(seen[0])


def test_the_stop_only_bootstrap_builds_on_the_sources_labels(
    source, saved_decode, monkeypatch, tmp_path, offline
):
    script = offline("continuum_swr_replay.analysis.event_tables.table_runner")
    seen: list = []
    monkeypatch.setattr(script, "validate_dot_event_contract", recorder(seen))

    with pytest.raises(_Stop):
        script.build_stop_table_scope(
            [saved_decode],
            from_cache=True,
            output_dir=tmp_path / "out",
            visit_end="last_nose_poke",
        )

    assert_source_labels(seen[0])


# --------------------------------------------------------------------------
# The QA and content scans of decode frames
# --------------------------------------------------------------------------


def test_the_spike_evidence_scan_reads_the_sources_labels(
    source, monkeypatch, tmp_path
):
    from continuum_swr_replay.analysis.event_evidence import spike_evidence_epoch

    decode_frame().to_pickle(tmp_path / f"{EPOCH_ID}_80_data_over_time.pkl")
    seen: list = []
    monkeypatch.setattr(
        spike_evidence_epoch, "validate_dot_event_contract", recorder(seen)
    )

    with pytest.raises(_Stop):
        spike_evidence_epoch.analyze_session(EPOCH_ID, tmp_path, n_sample=1)

    assert_source_labels(seen[0])


# --------------------------------------------------------------------------
# Every table built from the source carries its stamp; mixers refuse others
# --------------------------------------------------------------------------

STALE = "kay@an_earlier_run+artifacts@none"


def _stop_frame(stamp: str | None = None) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "animal": ["j16"],
            "session_date": [20210706],
            "epoch": [EPOCH],
            "stop_id": [1],
            "occupancy_state": ["in_transit"],
            "visit_context": ["track_center"],
            "n_selected_events": [0],
        }
    )
    if stamp is not None:
        frame.attrs["swr_source"] = stamp
    return frame


def test_the_replay_tables_are_published_with_the_sources_stamp(
    source, monkeypatch, tmp_path, offline
):
    script = offline("continuum_swr_replay.analysis.event_tables.table_runner")
    published: dict = {}
    monkeypatch.setattr(
        script,
        "publish_swr_table",
        lambda frame, path, *, table, basename: published.setdefault(
            basename, dict(frame.attrs)
        ),
    )

    script.publish_replay_tables(
        (
            ("stop_table", "stop", _stop_frame()),
            ("event_table", "event", _stop_frame()),
        ),
        tmp_path,
        rules=analysis_rules(selects=False, intervals_run="run_X"),
    )

    assert {name: attrs["swr_source"] for name, attrs in published.items()} == {
        "stop_table": swr_source.swr_source_name(),
        "event_table": swr_source.swr_source_name(),
    }
    assert [attrs["rules"] for attrs in published.values()] == [
        analysis_rules(selects=False, intervals_run="run_X")
    ] * 2


def test_the_stop_only_bootstrap_publishes_with_the_sources_stamp(
    source, saved_decode, monkeypatch, tmp_path, offline
):
    script = offline("continuum_swr_replay.analysis.event_tables.table_runner")
    monkeypatch.setattr(
        script,
        "load_behavioral_context",
        lambda session, from_cache, cache_dir, classify_bouts: (
            pd.DataFrame(),
            pd.DataFrame(),
            object(),
            True,
        ),
    )
    monkeypatch.setattr(
        script, "prepare_port_experiences", lambda frame, *, visit_end: frame
    )
    monkeypatch.setattr(
        script, "build_stop_table", lambda *args, **kwargs: _stop_frame()
    )
    # the record of the rules reads no session cache entry here
    monkeypatch.setattr(
        script,
        "table_rules",
        lambda sessions, visit_end, cache_dir: analysis_rules(
            selects=False, visit_end=visit_end
        ),
    )

    script.build_stop_table_scope(
        [saved_decode],
        from_cache=True,
        output_dir=tmp_path / "out",
        visit_end="last_nose_poke",
    )

    stop = read_table(tmp_path / "out" / "stop_table")
    assert stop.attrs["swr_source"] == swr_source.swr_source_name()


@pytest.mark.parametrize("stale_shard", [False, True], ids=["current", "stale"])
def test_the_stop_shard_assembly_needs_every_shard_from_the_source(
    source, monkeypatch, offline, tmp_path, stale_shard
):
    assemble_replay_stop_shards = offline(
        "scripts.tables.assemble_replay_content_shards"
    ).assemble_replay_stop_shards

    shards = []
    for index, stamp in enumerate(
        (swr_source.swr_source_name(), STALE if stale_shard else None)
    ):
        shard = tmp_path / f"shard{index}"
        shard.mkdir()
        frame = _stop_frame(stamp or swr_source.swr_source_name())
        frame["epoch"] = f"0{2 * index + 2}_r{index + 1}"
        frame["stop_id"] = index + 1
        write_table(with_current_rules(frame), shard / "stop_table.parquet")
        shards.append(shard)

    if stale_shard:
        with pytest.raises(SwrSourceError, match="shard1"):
            assemble_replay_stop_shards(
                shards, output_dir=tmp_path / "out", expected_sessions=2
            )
    else:
        assemble_replay_stop_shards(
            shards, output_dir=tmp_path / "out", expected_sessions=2
        )
        assembled = read_table(tmp_path / "out" / "stop_table")
        assert assembled.attrs["swr_source"] == swr_source.swr_source_name()


def test_the_widloski_runner_stamps_its_table(source):
    # The runner stamps its events table as the canonical tables are stamped;
    # its own run is tested in test_run_memoryless_detection.py.
    text = (REPO / "scripts/detection/run_memoryless_detection.py").read_text()

    assert "stamp_swr_source(detection.table)" in text


# --------------------------------------------------------------------------
# The figures draw and select the source's intervals
# --------------------------------------------------------------------------


#: Each figure's reading (the file and its functions that read the figure's
#: ``data``), the file that builds its ``data``, and the call there.
FIGURE_SCRIPTS = (
    (
        "src/continuum_swr_replay/visualization/events_figure_inputs.py",
        ("read_figure02_inputs", "read_session", "overlap_example_windows"),
        "src/continuum_swr_replay/analysis/detector_comparison/example_session.py",
        "read_example_decode(",
    ),
)


def _function_sources(path: Path, names: tuple[str, ...]) -> str:
    """The source of the top-level functions ``names`` of the file ``path``."""
    source = path.read_text()
    return "\n".join(
        ast.get_source_segment(source, node)
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name in names
    )


@pytest.mark.parametrize(("script", "functions", "builder", "call"), FIGURE_SCRIPTS)
def test_the_figures_draw_the_sources_intervals(script, functions, builder, call):
    text = _function_sources(REPO / script, functions)
    built = (REPO / builder).read_text()

    # The plotted ``data["ripple_times"]`` is the session's source intervals from
    # the source-read frame, before anything draws or gates it: Figure 2, which
    # reads stored outputs alone, takes its ``data`` from ``example_session.read_example_decode``,
    # which builds it with them ...
    if call is not None:
        assert call in text
    assert re.search(
        r'(data\["ripple_times"\] = |"ripple_times": )swr_intervals\(', built
    )
    # ... and load_data's stored ripples are never re-gated or unpickled around it.
    for source in (text, built):
        assert not re.search(
            r'build_speed_eligible_event_cohort\(\s*data\["ripple_times"\]', source
        )
        assert "pd.read_pickle(" not in source


# --------------------------------------------------------------------------
# Static: nothing else reads the stored ripples or a decode frame's pickle
# --------------------------------------------------------------------------

#: Files that may name the stored Spyglass ripples, and why each is not an analysis read.
STORED_RIPPLE_READERS = {
    "src/continuum_swr_replay/data_loaders/lfp.py": "the loader itself",
    "src/continuum_swr_replay/data_loaders/bandit_task.py": "load_data's decode input",
    "src/continuum_swr_replay/data_loaders/utils.py": (
        "get_training_timepoints: the PFC decoders' no_ripple encoding mask (the "
        "HPC decoders' comes from the source, decode_masks.hpc_decode_masks)"
    ),
    "src/continuum_swr_replay/data_loaders/constants.py": "register evidence, prose",
    "src/continuum_swr_replay/analysis/event_definition/swr_source.py": (
        "prose naming what it replaces"
    ),
    "src/continuum_swr_replay/analysis/event_definition/analyzed_time.py": (
        "prose naming what it replaces"
    ),
    "src/continuum_swr_replay/data_types.py": "load_data's return types",
    "src/continuum_swr_replay/analysis/detection/nonlocal_events.py": (
        "get_data_over_time: the stored labels, which an HPC decode replaces "
        "with the source's (organize_results)"
    ),
    "src/continuum_swr_replay/analysis/event_definition/nonlocal_event_rule.py": (
        "generic overlap classifiers; 'ripple_times' is a parameter name"
    ),
    "src/continuum_swr_replay/analysis/event_definition/classified_table.py": (
        "assert_drawn_class_matches_ripples, a parameter of Figure 2's check"
    ),
    "src/continuum_swr_replay/visualization/plots.py": "decode-session plots",
    "src/continuum_swr_replay/visualization/animation.py": "docstring example",
    "src/continuum_swr_replay/visualization/__init__.py": "docstring example",
    "scripts/detection/run_swr_detection.py": "the Kay version check against it",
    "scripts/checks/check_data_availability.py": "which decode inputs load",
    # Figure 2a's overview draws ``data["ripple_times"]``, set from the source
    # before drawing (test_the_figures_draw_the_sources_intervals pins that).
    "src/continuum_swr_replay/visualization/example_event_panels.py": (
        "replaced by swr_intervals"
    ),
    # Figure 2's reading: panel b's Local SWR is one of the example session's
    # ``ripple_times``, ``swr_intervals`` of the source-read frame
    "src/continuum_swr_replay/visualization/events_figure_inputs.py": (
        "replaced by swr_intervals"
    ),
    # the example session of the example-event columns (Figure 3's supplement):
    # its ``ripple_times`` is ``swr_intervals`` of the source-read frame
    "src/continuum_swr_replay/analysis/detector_comparison/example_session.py": (
        "replaced by swr_intervals"
    ),
}

#: Files that unpickle a decode frame without the source, and why none of them reads its SWRs.
DECODE_FRAME_READERS = {
    "src/continuum_swr_replay/analysis/event_definition/analyzed_time.py": "the reader",
    "src/continuum_swr_replay/analysis/event_evidence/state_evidence/epoch.py": (
        "reads it through with_swr_source, and keeps the decoder's own non-local "
        "labels so every decoded event stays out of the running-only encodings"
    ),
    "src/continuum_swr_replay/analysis/event_evidence/heldout_events_epoch.py": (
        "reads it through with_swr_source, twice: as saved (the canonical events "
        "its rule must reproduce) and with the held-out labels and non-local "
        "probabilities put in, so the analyzed-time rule and the source's SWRs "
        "apply to the held-out events"
    ),
    "scripts/checks/diagnose_trial_detection.py": "position and trials",
    "scripts/detector_comparison/run_inventory_comparison.py": (
        "reads it through with_swr_source; artifact_event_drops of the frame as "
        "saved, from the one read its sha256 names"
    ),
    "src/continuum_swr_replay/analysis/event_definition/visit_rule_inputs.py": (
        "read_epoch_position: the head position, projected position and track "
        "segment the visit rules read, and the grid's first and last time; no "
        "event label"
    ),
    "src/continuum_swr_replay/analysis/detection/detection_inputs.py": (
        "decode_marks: the grid's first and last time, the span the marks are "
        "loaded over"
    ),
    "src/continuum_swr_replay/analysis/detector_comparison/feature_epoch.py": (
        "reads it through with_swr_source; its events are the comparison's tables"
    ),
    "scripts/event_properties/measure_event_start_and_rest_theta.py": (
        "reads it through with_swr_source; read_pickle reads the environment"
    ),
    "scripts/event_properties/measure_content_along_arms.py": (
        "reads it through with_swr_source; read_pickle reads the environment"
    ),
    "scripts/event_properties/measure_content_mass_along_arms.py": (
        "reads it through with_swr_source; read_pickle reads the environment"
    ),
    "scripts/event_properties/measure_event_speed.py": (
        "reads it through with_swr_source; read_pickle reads the environment"
    ),
    "src/continuum_swr_replay/visualization/example_visits.py": (
        "read_decode, for Figure 6a: reads it through "
        "read_dot_with_swr_source (the animal's projected place); read_pickle "
        "reads the environment"
    ),
    "src/continuum_swr_replay/visualization/covariate_stretch.py": (
        "read_decode_frame, for Figures S4a and S5a: reads it through "
        "read_dot_with_swr_source (position, speed, non-local probability, ripple "
        "power and the source's SWRs); read_pickle reads the environment and the "
        "cohort files"
    ),
    # the frame-remake check compares the stored labels of the old and the
    # remade frame, which the SWR source would replace: it reads both raw, in
    # one function (read_raw_frame_for_check) that only the --check path calls
    # (test_the_remake_check_alone_reads_a_raw_frame)
    "src/continuum_swr_replay/analysis/detection/frame_remake.py": (
        "read_raw_frame_for_check, for --check of --remake-frames only: the "
        "stored and the remade frame as saved, compared label by label; no "
        "analysis"
    ),
    "src/continuum_swr_replay/analysis/replay_models/mpfc/family.py": (
        "reads it through with_swr_source (the time grid, head speed and the "
        "source's SWRs of an mPFC day's epochs); artifact_event_drops of the frame "
        "as saved; read_pickle also reads the day's stored cohort file"
    ),
}


def _python_files() -> list[Path]:
    """Every module under src/ and scripts/."""
    return [
        path for folder in ("src", "scripts") for path in (REPO / folder).rglob("*.py")
    ]


def test_only_the_listed_modules_name_the_stored_ripples():
    pattern = re.compile(r"ripple_times|RippleTimesV1|get_ripple\(")
    found = {
        str(path.relative_to(REPO))
        for path in _python_files()
        if pattern.search(path.read_text())
    }

    assert found - set(STORED_RIPPLE_READERS) == set()


def test_only_the_listed_modules_unpickle_a_decode_frame():
    found = {
        str(path.relative_to(REPO))
        for path in _python_files()
        if "read_pickle(" in (text := path.read_text())
        and re.search(r"data_over_time|dot_file", text)
    }

    assert found - set(DECODE_FRAME_READERS) == set()


def test_the_remake_check_alone_reads_a_raw_frame():
    """In the frame remake's module, ``read_pickle`` is called only inside
    ``read_raw_frame_for_check``, and that function is called only by
    ``check_epoch_frame`` (the ``--check`` path), so the allowance above
    cannot serve an analysis."""
    tree = ast.parse(
        (
            REPO / "src/continuum_swr_replay/analysis/detection/frame_remake.py"
        ).read_text()
    )
    pickle_in, callers = set(), set()
    for function in tree.body:
        if not isinstance(function, ast.FunctionDef):
            continue
        for node in ast.walk(function):
            if isinstance(node, ast.Call):
                name = getattr(node.func, "attr", getattr(node.func, "id", ""))
                if name == "read_pickle":
                    pickle_in.add(function.name)
                elif name == "read_raw_frame_for_check":
                    callers.add(function.name)
    assert pickle_in == {"read_raw_frame_for_check"}
    assert callers == {"check_epoch_frame"}
    # and none outside a top-level function (a method or the module's body)
    everywhere = sum(
        isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "read_pickle"
        for n in ast.walk(tree)
    )
    assert everywhere == 1


def test_the_spike_evidence_baseline_lies_outside_excluded_time(source):
    """The null's matched non-event windows are analyzed time too: none may
    touch excluded time [101.75, 102.55] (the configured mask widened by
    0.3 s)."""
    from continuum_swr_replay.analysis.event_evidence import spike_evidence

    probability = np.full(TIME.size, 0.5)
    windows = [(100.20, 100.24), (101.72, 101.76), (102.20, 102.24), (103.00, 103.04)]
    for start, end in windows:  # short, clearly local stretches
        probability[(TIME >= start) & (TIME <= end)] = 0.0
    dot = analyzed_time.with_swr_source(
        decode_frame(**{"Non-Local_Continuous_prob": probability})
    )

    events = spike_evidence.build_session_events(dot)

    baseline = events[events.group == "baseline"]
    # the stretch at 101.72 is cut where excluded time begins; the one at
    # 102.20 lies in it and is gone
    np.testing.assert_allclose(TIME[baseline.s.to_numpy()], [100.20, 101.72, 103.00])
    excluded = analyzed_time.excluded_intervals(EPOCH_ID)
    for s, e in zip(baseline.s, baseline.e, strict=True):
        assert not interval_mask(TIME[s : e + 1], excluded).any()
