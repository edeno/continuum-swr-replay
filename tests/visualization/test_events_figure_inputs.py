"""The inputs of the event figures (``visualization/events_figure_inputs.py``):
each figure's reading of its stored inputs and its panels' readers."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from continuum_swr_replay import paths, session_cache
from continuum_swr_replay.analysis.decode_quality.quality_metrics import (
    STATE_PROBABILITY_COLUMNS,
)
from continuum_swr_replay.analysis.event_definition import analyzed_time
from continuum_swr_replay.analysis.event_evidence import heldout_runs
from continuum_swr_replay.analysis.event_properties.event_statistics import (
    overlap_class_statistics,
)
from continuum_swr_replay.paths import default_inputs
from continuum_swr_replay.tables.io import write_table
from continuum_swr_replay.visualization import draft_inputs
from continuum_swr_replay.visualization import events_figure_inputs as inputs_module
from continuum_swr_replay.visualization.draft_inputs import (
    DraftReading,
    analyzed_rows,
    refuse_stale_panel,
)
from continuum_swr_replay.visualization.events_figure_inputs import SUPP_FIGURE02
from tests.support._event_property_tables import stored_window_rows
from tests.support._figure02_tables import figure02_events
from tests.support._figure03_tables import figure03_state_events
from tests.support._tetrode_holdout_tables import run_table

SUPP_FIGURE02_LETTERS = dict(
    zip(
        (
            "state_calibration", "no_spike_mua", "nonlocal_probability",
            "decoded_distance", "state_fractions", "rule_sweep", "boundary_timing",
            "nonlocal_mua", "left_out_split", "outside_distance", "event_traces",
            "hpd", "four_decoders", "detector_agreement",
        ),
        "abcdefghijklmn",
        strict=True,
    )
)  # fmt: skip

"""Supplementary Figure S2's panels and letters, in its order (the script's
``LETTERS``)."""


TRIAL_FOLD_SETTINGS = {"n_folds": 5, "fold_design": "trials"}


def test_the_traces_are_read_from_the_stored_windows(monkeypatch):
    """The No-Spike trace and the traces panel's lines come from the stored
    windows (the selected events' windows, every period's); stored windows
    that are not current are refused, naming the panel and the runner."""
    rows = stored_window_rows()
    epochs = pd.DataFrame({"animal": ["a", "b"], "no_spike_level": [0.0, 2.0]})
    monkeypatch.setattr(
        inputs_module, "read_trigger_windows", lambda folder, draft: (rows, epochs)
    )
    events = pd.DataFrame(
        {"animal": ["a"], "session_date": 1, "epoch": "02_r1", "non_local_event": [3]}
    )
    traces = inputs_module.read_traces(Path("windows"), events, "b")
    np.testing.assert_allclose(traces["no_spike_mua"]["median"], [3.0, 1.0, -1.0])
    assert traces["no_spike_mua"]["level"] == pytest.approx(1.0)
    # only a's SWR event 3 is selected
    assert list(traces["event_traces"]["overlap"]["MUA_zscore"].columns) == ["a"]

    def stale(folder, draft):
        raise ValueError("the trigger windows were made from other visits")

    monkeypatch.setattr(inputs_module, "read_trigger_windows", stale)
    with pytest.raises(
        ValueError, match="panel b is not drawn: the trigger"
    ) as refused:
        inputs_module.read_traces(Path("windows"), events, "b")
    assert "measure_trigger_windows.py" in str(refused.value)


def test_the_agreement_panel_reads_the_features_run_as_figure_2e_does(monkeypatch):
    """The matrix is of the event features run's memberships, over the selected
    non-local events and each ok epoch's visits from the session cache."""
    seen = {}
    monkeypatch.setattr(
        inputs_module, "read_manifest", lambda run: {"epochs": {"e": {"status": "ok"}}}
    )
    monkeypatch.setattr(
        inputs_module, "ok_epochs", lambda manifest: list(manifest["epochs"])
    )
    monkeypatch.setattr(
        inputs_module, "well_visit_times", lambda epoch, **_: ("in", "out")
    )
    monkeypatch.setattr(inputs_module, "read_directional", lambda run: "directional")
    monkeypatch.setattr(
        inputs_module,
        "read_memberships",
        lambda *args: seen.setdefault("read", args) and "memberships",
    )
    monkeypatch.setattr(
        inputs_module, "agreement_matrix", lambda memberships: memberships
    )
    events = pd.DataFrame({"event_id": [3, 4]})
    assert inputs_module.read_detector_agreement("run", events) == "memberships"
    run, directional, visits, event_ids = seen["read"]
    assert (run, directional, visits) == ("run", "directional", {"e": ("in", "out")})
    assert list(event_ids) == [3, 4]


class _HeldoutRestriction:
    """What ``read_heldout_restriction`` gives, with every note None but those
    given."""

    def __init__(self, **notes):
        self.events = pd.DataFrame({"heldout_event_id": [0, 1]})
        self.time_sums = pd.DataFrame({"n": range(3)})
        self.bin_s = pd.Series({"e": 0.002})
        for name in (
            "restriction_run",
            "bin_facts_run",
            "session_cache",
            "event_table",
        ):
            setattr(self, name, notes.get(name))


def _patch_reading(monkeypatch, stored, seen, heldout=None, note=None):
    for name, value in {
        "read_output_manifest": lambda folder: {"settings": TRIAL_FOLD_SETTINGS},
        "read_swr_table": lambda path: stored["table"],
        "events_in_table": lambda events: {"No SWR": len(events), "SWR": 0},
        "event_table_epochs": lambda table, source: ["e"],
        "window_scores": lambda table: seen.setdefault("tetrode", []).append(table)
        or table,
        "holdout_statistics": lambda windows, kind, column: seen.setdefault(
            "split", windows
        ),
        "read_nonlocal_probability": lambda folder, reading, letter: "probability",
        "read_decoded_distance": lambda folder, reading: "distance",
        "read_state_fractions": lambda folder, reading, letter: "fractions",
        "outside_swr_statistics": lambda sums, bin_s, events: seen.setdefault(
            "restriction", (sums, bin_s, events)
        ),
        "read_traces": lambda folder, events, letter, draft: {
            "no_spike_mua": "trace",
            "event_traces": "traces",
        },
        "hpd_distribution": lambda events: seen.setdefault("hpd", events),
        "read_mua_shares": lambda folder, letter, draft: "mua",
        "read_mua_states": lambda folder, letter, draft: "mua_states",
        "read_rule_sweep": lambda folder, table, reading, letter: "sweep",
        "read_state_calibration": lambda folder, reading, letter: "calibration",
        "read_detector_agreement": lambda run, events, draft: seen.setdefault(
            "agreement", events
        ),
        "swr_allowed_statistics": lambda events, sums, bin_s: seen.setdefault(
            "four_decoders", (events, sums, bin_s)
        ),
        "outside_swr_subset_statistics": lambda sums, bin_s, subsets: pd.DataFrame(
            {
                "subset": ["beyond_swr_margin"],
                "threshold_s": [0.1],
                "family": ["filter"],
                "measure": ["gain_per_spike"],
            }
        ),
    }.items():
        monkeypatch.setattr(inputs_module, name, value)
    # the held-out event run is read by the shared reader
    for name, value in {
        "sha256_file": lambda path: "0" * 64,
        "read_heldout_restriction": lambda *args, **kwargs: heldout
        or _HeldoutRestriction(),
        "restriction_inputs_note": lambda folder, epochs: note,
    }.items():
        monkeypatch.setattr(heldout_runs, name, value)
    # the held-out tetrode run is read by its own reader: every column the
    # runner writes, the stored events' rows
    monkeypatch.setattr(
        heldout_runs,
        "read_output_manifest",
        lambda folder: {"settings": TRIAL_FOLD_SETTINGS},
    )
    monkeypatch.setattr(
        heldout_runs,
        "read_complete_run",
        lambda folder, name, epochs, **kwargs: run_table(
            event_id=stored["scores"]["event_id"],
            kind=stored["scores"].get("kind", "event"),
        ),
    )


def test_the_figure_reads_the_held_out_runs_over_the_events_that_start_in_a_visit(
    monkeypatch,
):
    """The stored held-out tetrode run (held out in
    folds of whole trials) scores every event; the figure, like the events
    summary, reads the rows (every tetrode's) of the events that start inside a
    well visit (panel h, the events alone), and the held-out event run's
    events and time sums by the summary's reader."""
    inside = figure02_events().assign(event_id=range(8))
    outside = inside.iloc[[3]].assign(event_id=99, visit_context="track_leaf_arm")
    stored = {
        "table": pd.concat([inside, outside]),
        "scores": pd.DataFrame(
            {"event_id": [0, 0, *range(1, 8), 99, 99], "kind": "event"}
        ),
    }
    seen = {}
    _patch_reading(monkeypatch, stored, seen)
    inputs = inputs_module.read_supp_figure02_inputs(SUPP_FIGURE02_LETTERS)
    # the held-out tetrode run (panel h)
    assert [list(t["event_id"]) for t in seen["tetrode"]] == [[0, 0, *range(1, 8)]]
    assert list(seen["split"]["event_id"]) == [0, 0, *range(1, 8)]
    sums, bin_s, events = seen["restriction"]
    assert len(sums) == 3 and bin_s.to_dict() == {"e": 0.002} and len(events) == 2
    assert seen["hpd"]["event_id"].tolist() == list(range(8))
    assert seen["agreement"]["event_id"].tolist() == list(range(8))
    assert list(inputs) == [*SUPP_FIGURE02_LETTERS, "events_by_kind", "record"]
    # the legend's counts are of the selected events
    assert sum(inputs["events_by_kind"].values()) == 8
    defaults = default_inputs()
    assert inputs["record"] == [
        defaults.event_table,
        *(getattr(defaults, name) for name in inputs_module.SUPP_FIGURE02_INPUTS),
    ]
    events, sums, bin_s = seen["four_decoders"]
    assert len(sums) == 3 and bin_s.to_dict() == {"e": 0.002} and len(events) == 2


@pytest.mark.parametrize(
    ("notes", "inputs_note", "rerun"),
    [
        ({}, "the restriction run records another SWR source", "score_nonlocal"),
        ({"restriction_run": "made from another restriction run"}, None, "detect"),
        ({"bin_facts_run": "made from another bin_facts run"}, None, "detect"),
        ({"session_cache": "other well visits than the current"}, None, "measure_bin"),
    ],
    ids=["decodes or SWR source", "restriction run", "bin facts", "session cache"],
)
def test_the_figure_refuses_a_held_out_event_run_that_is_not_current(
    monkeypatch, notes, inputs_note, rerun
):
    """Panel i is refused as Figure 2k is: from a restriction run off
    the current decodes or SWR source, or a held-out event run not made from
    the current restriction run, per-bin facts run or session cache."""
    stored = {
        "table": figure02_events().assign(event_id=range(8)),
        "scores": pd.DataFrame({"event_id": [0]}),
    }

    def refuse(*args):
        raise AssertionError("drawn from inputs that are not current")

    _patch_reading(
        monkeypatch, stored, {}, heldout=_HeldoutRestriction(**notes), note=inputs_note
    )
    monkeypatch.setattr(inputs_module, "outside_swr_statistics", refuse)
    with pytest.raises(ValueError, match="panel j is not drawn") as refused:
        inputs_module.read_supp_figure02_inputs(SUPP_FIGURE02_LETTERS)
    assert rerun in str(refused.value)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"n_folds": 5, "margin_bins": 2}, "fold_design None, not 'trials'"),
        (
            {"n_folds": 5, "fold_design": "contiguous"},
            "fold_design 'contiguous', not 'trials'",
        ),
    ],
    ids=["no fold design", "another design"],
)
def test_the_figure_refuses_a_held_out_run_not_on_trial_folds(
    monkeypatch, settings, message
):
    """A held-out tetrode run of an older fold design is refused by the
    reader, as the events summary refuses it, and panel i is not drawn."""
    stored = {
        "table": figure02_events().assign(event_id=range(8)),
        "scores": pd.DataFrame({"event_id": [0]}),
    }
    _patch_reading(monkeypatch, stored, {})
    monkeypatch.setattr(
        heldout_runs, "read_output_manifest", lambda folder: {"settings": settings}
    )

    def drawn(*args):
        raise AssertionError("panel i was computed from a run off trial folds")

    monkeypatch.setattr(inputs_module, "window_scores", drawn)
    monkeypatch.setattr(inputs_module, "holdout_statistics", drawn)
    with pytest.raises(ValueError, match=message) as refused:
        inputs_module.read_supp_figure02_inputs(SUPP_FIGURE02_LETTERS)
    assert "event_tetrode_holdout is not held out in folds of whole trials" in str(
        refused.value
    )


def test_a_draft_keeps_why_an_input_is_stale_instead_of_refusing_it(monkeypatch):
    """With the draft reading, a held-out event run that is not current is
    drawn and its reason kept for the record; a stale stored output is kept
    the same way, and refused, naming its panel, in full."""
    from continuum_swr_replay.analysis.event_definition.swr_source import (
        event_epoch_ids,
    )
    from continuum_swr_replay.visualization.draft_inputs import DraftReading

    stored = {
        "table": figure02_events().assign(event_id=range(8)),
        "scores": pd.DataFrame({"event_id": range(8)}),
    }
    _patch_reading(
        monkeypatch,
        stored,
        {},
        heldout=_HeldoutRestriction(session_cache="other well visits"),
    )
    monkeypatch.setattr(
        "continuum_swr_replay.visualization.draft_inputs.analyzed_epoch_ids",
        lambda: sorted(set(event_epoch_ids(stored["table"]))),
    )
    reading = DraftReading(draft=True)
    inputs = inputs_module.read_supp_figure02_inputs(SUPP_FIGURE02_LETTERS, reading)
    assert list(inputs) == [*SUPP_FIGURE02_LETTERS, "events_by_kind", "record"]
    assert reading.stale_reasons == ["other well visits"]

    monkeypatch.setattr(
        draft_inputs, "output_staleness", lambda folder, **kwargs: "stale"
    )
    refuse_stale_panel(reading, Path("sweep"), SUPP_FIGURE02, "f", "sweep.py")
    assert reading.stale_reasons[-1] == "stale"
    with pytest.raises(ValueError, match="panel f is not drawn: stale"):
        refuse_stale_panel(
            DraftReading(), Path("sweep"), SUPP_FIGURE02, "f", "sweep.py"
        )


def test_a_draft_reads_the_analyzed_epochs_part_of_each_table(monkeypatch):
    """A per-epoch table is read over the analyzed epochs; the calibration
    bins, a summary over their epochs, are read as stored, the epochs outside
    the cohort kept as a reason, and a missing analyzed epoch refused."""
    from continuum_swr_replay.visualization.draft_inputs import DraftReading

    monkeypatch.setattr(draft_inputs, "analyzed_epoch_ids", lambda: ["a", "b"])
    table = pd.DataFrame({"epoch_id": ["a", "b", "c"]})
    reading = DraftReading(draft=True)
    assert list(analyzed_rows(table, reading)["epoch_id"]) == ["a", "b"]
    assert len(analyzed_rows(table, DraftReading())) == 3

    held = {"epochs": {"a": {}, "b": {}, "c": {}}}
    monkeypatch.setattr(inputs_module, "read_output_manifest", lambda folder: held)
    monkeypatch.setattr(draft_inputs, "output_staleness", lambda folder, **kwargs: None)
    monkeypatch.setattr(
        inputs_module,
        "coverage_refusal",
        lambda epochs, source, ignore_outside=False: next(
            (
                reason
                for reason, applies in (
                    ("an epoch missing", set(epochs) < {"a", "b"}),
                    ("an epoch outside", not ignore_outside and "c" in epochs),
                )
                if applies
            ),
            None,
        ),
    )
    monkeypatch.setattr(pd, "read_csv", lambda path: "bins")
    assert (
        inputs_module.read_state_calibration(Path("calibration"), reading, "a")
        == "bins"
    )
    assert reading.stale_reasons == ["an epoch outside"]
    held["epochs"] = {"a": {}}
    with pytest.raises(ValueError, match="an epoch missing"):
        inputs_module.read_state_calibration(Path("calibration"), reading, "a")


def test_the_state_fractions_are_read_as_the_summary_reads_them(monkeypatch, tmp_path):
    """The decoder-quality run's sessions, over the analyzed epochs: a stale
    run is refused in full and kept as a reason in a draft, and a missing
    analyzed epoch is refused."""
    from continuum_swr_replay.visualization.draft_inputs import DraftReading

    sessions = pd.DataFrame(
        {
            "animal": ["a", "a", "b"],
            "day": [1, 1, 1],
            "epoch": ["02_r1", "04_r2", "02_r1"],
            "epoch_id": ["a1", "a2", "b1"],
        }
    )
    for movement in ("moving", "immobile"):
        for column in STATE_PROBABILITY_COLUMNS:
            sessions[f"{movement}_{column}"] = 0.0
    sessions["moving_Local_prob"] = [1.0, 0.5, 0.2]
    sessions.to_parquet(tmp_path / "sessions.parquet")
    monkeypatch.setattr(draft_inputs, "analyzed_epoch_ids", lambda: ["a1", "b1"])
    seen = {}
    monkeypatch.setattr(
        inputs_module,
        "require_analyzed_epochs",
        lambda epochs, source: seen.setdefault("epochs", list(epochs)),
    )
    monkeypatch.setattr(
        draft_inputs, "output_staleness", lambda folder, **kwargs: "stale"
    )
    with pytest.raises(ValueError, match="panel e is not drawn: stale"):
        inputs_module.read_state_fractions(tmp_path, DraftReading(), "e")
    reading = DraftReading(draft=True)
    animals = inputs_module.read_state_fractions(tmp_path, reading, "e")
    assert seen["epochs"] == ["a1", "b1"] and reading.stale_reasons == ["stale"]
    np.testing.assert_allclose(animals[("moving", "Local_prob")], [1.0, 0.2])


# ---------------------------------------------------------------------------
# Figure 2
# ---------------------------------------------------------------------------

FIGURE02_LETTERS = dict(
    zip(
        (
            "overview", "examples", "swr_content", "event_overlap",
            "detector_overlap", "boundary_offsets", "event_traces", "participation",
            "nonlocal_ripple_power", "left_out", "decoder_comparison",
        ),
        "abcdefghijk",
        strict=True,
    )
)  # fmt: skip
"""Figure 2's panels and letters, in its order (the script's ``LETTERS``)."""

FIGURE02_SCRIPT = Path(__file__).parents[2] / "scripts/figures/generate_figure02.py"
"""The script whose record a test makes."""


FRAME_COUNTS = {"swr": 3, "non_swr": 5, "total": 8}
"""The decode frames' event counts by SWR overlap that agree with
``figure02_events``'s overlap classes."""


def test_the_record_names_each_input_with_its_digest(processed_data_root):
    """The record holds the example session and every input the figure reads,
    a file with its sha256 and a folder with its manifest's."""
    from continuum_swr_replay.runs.io import sha256_file

    inputs = paths.default_inputs()
    inputs.event_table.parent.mkdir(parents=True, exist_ok=True)
    inputs.event_table.write_bytes(b"a table")
    inputs.trigger_windows.mkdir(parents=True)
    (inputs.trigger_windows / "manifest.json").write_text("{}")
    from continuum_swr_replay.visualization.figure_utilities import figure_record

    read = inputs_module.figure02_inputs("x_.nwb", "02_r1")
    assert read["details"]["example_session"] == {
        "nwb_file_name": "x_.nwb",
        "epoch_name": "02_r1",
    }
    assert read["inputs"] == [getattr(inputs, n) for n in inputs_module.FIGURE02_INPUTS]
    record = figure_record("figure02", FIGURE02_SCRIPT, read["inputs"])
    by_path = {entry["path"]: entry for entry in record["inputs"]}
    assert by_path["$CSR_PROCESSED_DATA_DIR/replay_content/event_table.parquet"] == {
        "path": "$CSR_PROCESSED_DATA_DIR/replay_content/event_table.parquet",
        "sha256": sha256_file(inputs.event_table),
    }
    (windows,) = [p for p in by_path if p.endswith(inputs.trigger_windows.name)]
    assert by_path[windows]["manifest_sha256"] == sha256_file(
        inputs.trigger_windows / "manifest.json"
    )


def test_the_examples_are_checked_rows_of_the_event_table():
    """Panel b: each example is the one row of its event_id, of the subclass it
    is drawn as, a partial one running past its SWR on its title's side alone;
    the Local SWR is the source's, empty of events, and mostly Local."""
    ids = [event_id for event_id, _ in inputs_module.FIGURE02_EXAMPLES.values()]
    subclasses = [subclass for _, subclass in inputs_module.FIGURE02_EXAMPLES.values()]
    nan = np.nan
    events = pd.DataFrame(
        {
            "event_id": [*ids, 1],
            "overlap_subclass": [*subclasses, "no_overlap"],
            "event_start_s": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "event_end_s": [10.1, 20.1, 30.1, 40.1, 50.1, 60.1],
            "matched_swr_start": [9.9, 20.05, 29.9, nan, nan, nan],
            "matched_swr_end": [10.2, 20.2, 30.05, nan, nan, nan],
        }
    )
    start = inputs_module.LOCAL_SWR_START_S
    ripples = pd.DataFrame({"start_time": [start], "end_time": [start + 0.1]})

    def results(local: float) -> xr.Dataset:
        time = start + np.arange(-0.05, 0.15, 0.002)
        states = ["Local", "No-Spike", "Non-Local Continuous", "Non-Local Fragmented"]
        probabilities = np.tile([local, 1 - local, 0.0, 0.0], (time.size, 1))
        return xr.Dataset(
            {"acausal_state_probabilities": (("time", "states"), probabilities)},
            coords={"time": time, "states": states},
        )

    windows = inputs_module.overlap_example_windows(events, ripples, results(0.95))
    assert list(windows) == [*inputs_module.FIGURE02_EXAMPLES, "SWR, mostly Local"]
    assert windows["Inside SWR"] == (10.0, 10.1)
    assert windows["SWR, mostly Local"] == (start, start + 0.1)

    wrong = events.assign(
        overlap_subclass=["no_overlap", *events["overlap_subclass"][1:]]
    )
    with pytest.raises(AssertionError, match="Inside SWR"):
        inputs_module.overlap_example_windows(wrong, ripples, results(0.95))
    both = events.assign(matched_swr_end=[10.2, 20.08, 30.05, *[np.nan] * 3])
    with pytest.raises(AssertionError, match="Starts before SWR.*start alone"):
        inputs_module.overlap_example_windows(both, ripples, results(0.95))
    with pytest.raises(AssertionError, match="not one of the source's"):
        inputs_module.overlap_example_windows(
            events, ripples.assign(start_time=start + 1.0), results(0.95)
        )
    overlapping = pd.concat(
        [
            events,
            pd.DataFrame(
                {
                    "event_id": [2],
                    "overlap_subclass": ["swr_contains_event"],
                    "event_start_s": [start + 0.01],
                    "event_end_s": [start + 0.05],
                }
            ),
        ]
    )
    with pytest.raises(AssertionError, match="overlaps the Local SWR"):
        inputs_module.overlap_example_windows(overlapping, ripples, results(0.95))
    with pytest.raises(AssertionError, match="not mostly Local"):
        inputs_module.overlap_example_windows(events, ripples, results(0.5))


def test_an_event_table_that_is_not_the_frames_is_refused():
    """Panel d's counts come from the event table the summary cites, and the
    figure is refused when that table's event counts by SWR overlap are not the
    decode frames', or the table holds an event that is not immobile."""
    events = figure02_events()
    classes = overlap_class_statistics(events)
    inputs_module.check_table_against_frames(classes, FRAME_COUNTS)
    with pytest.raises(ValueError, match="counts by SWR overlap are not"):
        inputs_module.check_table_against_frames(
            classes, {**FRAME_COUNTS, "non_swr": 6, "total": 9}
        )
    moving = events.assign(whole_event_speed_eligible=[True] * 7 + [False])
    with pytest.raises(ValueError, match="not whole-event immobile"):
        overlap_class_statistics(moving)


def _write_event_table(events: pd.DataFrame) -> None:
    """``events`` as the canonical event table of the data root."""
    path = paths.default_inputs().event_table
    path.parent.mkdir(parents=True, exist_ok=True)
    write_table(
        session_cache.stamp_visit_end(
            analyzed_time.stamp_swr_source(events), session_cache.VISIT_END
        ),
        path,
    )


def _stored_inputs(monkeypatch, frames: dict) -> None:
    """The stored windows with ``frames`` as the frames' event counts (one
    epoch), the example session and the detector comparison stubbed."""
    epochs = pd.DataFrame(
        {
            "epoch_id": ["e"],
            "animal": ["a"],
            "no_spike_level": [0.0],
            "n_swr": [frames["swr"]],
            "n_non_swr": [frames["non_swr"]],
            "n_events": [frames["total"]],
        }
    )
    monkeypatch.setattr(
        inputs_module,
        "read_windows",
        lambda folder, letter, draft=False: (None, epochs),
    )
    data = {"ripple_times": pd.DataFrame(columns=["start_time", "end_time"])}
    monkeypatch.setattr(
        inputs_module, "read_session", lambda *args: {"data": data, "results": None}
    )
    monkeypatch.setattr(
        inputs_module,
        "detector_comparison",
        lambda events, draft=False: dict.fromkeys(
            ("kay", "kay_content_animals", "overlap", "with_nonlocal")
        ),
    )
    monkeypatch.setattr(
        inputs_module, "stored_windows_of", lambda windows, events: None
    )
    monkeypatch.setattr(inputs_module, "stored_triggered_curves", lambda windows: None)


def test_the_event_table_is_checked_against_the_frames_counts(
    processed_data_root, monkeypatch
):
    """The event table is checked against the frames' event counts the stored
    windows record."""
    _write_event_table(figure02_events())
    # the frames give one more non-SWR event than the table holds
    _stored_inputs(monkeypatch, {**FRAME_COUNTS, "non_swr": 6, "total": 9})
    with pytest.raises(ValueError, match="counts by SWR overlap are not"):
        inputs_module.read_figure02_inputs(FIGURE02_LETTERS, epoch_name="e1")


def test_the_whole_table_is_checked_and_the_selected_events_drawn(
    processed_data_root, monkeypatch
):
    """Two non-SWR events on the track, between two visits: the frames hold
    them, so the check against the frames counts them; every panel is read
    from the other eight, the events that start inside a well visit."""
    outside = figure02_events().iloc[[3, 4]].assign(visit_context="track_leaf_arm")
    _write_event_table(pd.concat([figure02_events(), outside], ignore_index=True))
    _stored_inputs(monkeypatch, {**FRAME_COUNTS, "non_swr": 7, "total": 10})
    seen = []
    counted = inputs_module.overlap_class_statistics

    def count(table):
        seen.append(len(table))
        return counted(table)

    class Read(Exception):
        pass

    def stop(table, analyzed):
        seen.append(table)
        raise Read

    monkeypatch.setattr(inputs_module, "overlap_class_statistics", count)
    monkeypatch.setattr(inputs_module, "event_table_epochs", stop)
    monkeypatch.setattr(inputs_module, "parse_nwb_filename", lambda name: ("a", "d1"))
    with pytest.raises(Read):
        inputs_module.read_figure02_inputs(FIGURE02_LETTERS, epoch_name="e1")
    # the check saw all ten
    assert seen[0] == 10
    assert len(seen[1]) == 10


class _Read(Exception):
    """Stops the inputs at the read under test."""


def _one_event_outside(root: Path, monkeypatch):
    """The figure with its eight events in a visit and a ninth on the track,
    every reader before the held-out tetrode run's stubbed, a held-out tetrode
    run held out in folds of whole trials, and a per-bin facts run made from
    the current session cache, all under the data root ``root``."""
    from continuum_swr_replay import session_cache
    from continuum_swr_replay.paths import (
        EVENT_BIN_FACTS_DIR,
        EVENT_TETRODE_HOLDOUT_DIR,
        HELDOUT_EVENTS_NAME,
        HELDOUT_TIME_SUMS_NAME,
    )

    inside = figure02_events().assign(event_id=range(8))
    outside = inside.iloc[[3]].assign(event_id=99, visit_context="track_leaf_arm")
    _write_event_table(pd.concat([inside, outside]))
    _stored_inputs(monkeypatch, {**FRAME_COUNTS, "non_swr": 6, "total": 9})
    entry = session_cache.behavioral_context_cache_path({"session_id": "e"})
    entry.parent.mkdir(parents=True)
    entry.write_bytes(b"the visits")
    (root / EVENT_TETRODE_HOLDOUT_DIR).mkdir(parents=True)
    (root / EVENT_TETRODE_HOLDOUT_DIR / "manifest.json").write_text(
        json.dumps({"settings": {"n_folds": 5, "fold_design": "trials"}})
    )
    (root / EVENT_BIN_FACTS_DIR).mkdir()
    (root / EVENT_BIN_FACTS_DIR / "manifest.json").write_text(
        json.dumps(
            {
                "inputs": {"session_cache": session_cache.session_cache_record(["e"])},
                "epochs": {"e": {"status": "ok"}},
            }
        )
    )
    # each stored per-event table holds a row of every event, the ninth too;
    # the held-out event run is read by the shared reader, the held-out
    # tetrode run (with every column the runner writes) by its own
    rows = pd.DataFrame({"event_id": [*range(8), 99]})

    def read_complete_run(folder, name, *args, **kwargs):
        if name in (HELDOUT_EVENTS_NAME, HELDOUT_TIME_SUMS_NAME):
            return rows.assign(starts_in_well_visit=1)
        return run_table(event_id=[*range(8), 99])

    monkeypatch.setattr(heldout_runs, "read_complete_run", read_complete_run)
    for name, value in {
        "parse_nwb_filename": lambda name: ("a", "d1"),
        "overlap_example_windows": lambda *args: {},
        "read_checked": lambda folder, name, file="counts.parquet", **kwargs: None,
        "reference_medians": lambda *args: None,
        "animal_nonlocal_shares": lambda *args: None,
        "state_distribution": lambda *args: None,
        "event_table_epochs": lambda *args: ["e"],
        "window_scores": lambda table: table.assign(kind="event"),
        "holdout_statistics": lambda windows, kind, column: None,
        "read_participation": lambda inputs, epochs, event_ids, letter, draft: (
            None,
            [],
        ),
        "well_visit_times": lambda identifier, **_: None,
        "check_visit_context_starts": lambda table, visits: None,
    }.items():
        monkeypatch.setattr(inputs_module, name, value)
    monkeypatch.setattr(heldout_runs, "restriction_inputs_note", lambda *args: None)


def _heldout_events_run(
    root: Path, facts_sha256=None, restriction_sha256=None, restriction_settings=None
) -> None:
    """A restriction run's manifest (the fold fit on whole trials, or
    ``restriction_settings``) and a held-out event run's manifest that records
    the current per-bin facts and restriction runs' digests (or
    ``facts_sha256``, ``restriction_sha256``)."""
    from continuum_swr_replay.paths import (
        EVENT_BIN_FACTS_DIR,
        EVENT_NONLOCAL_RESTRICTION_DIR,
        EVENT_NONLOCAL_RESTRICTION_HELDOUT_EVENTS_DIR,
    )
    from continuum_swr_replay.runs.io import sha256_file

    restriction = root / EVENT_NONLOCAL_RESTRICTION_DIR
    restriction.mkdir()
    settings = restriction_settings or {"fit": "folds", "fold_design": "trials"}
    (restriction / "manifest.json").write_text(json.dumps({"settings": settings}))
    folder = root / EVENT_NONLOCAL_RESTRICTION_HELDOUT_EVENTS_DIR
    folder.mkdir()
    facts = facts_sha256 or sha256_file(root / EVENT_BIN_FACTS_DIR / "manifest.json")
    restriction_digest = restriction_sha256 or sha256_file(
        restriction / "manifest.json"
    )
    (folder / "manifest.json").write_text(
        json.dumps(
            {
                "inputs": {
                    "bin_facts": {"sha256": facts},
                    "nonlocal_restriction": {"sha256": restriction_digest},
                },
                "epochs": {"e": {"status": "ok", "bin_s": 0.002}},
            }
        )
    )


def test_the_held_out_tetrode_run_is_read_over_the_selected_events(
    processed_data_root, monkeypatch
):
    """Panel j is over the events that start inside a visit: the held-out
    tetrode run's rows of the ninth event (on the track) are not read."""
    _one_event_outside(processed_data_root, monkeypatch)
    seen = []

    def stop(windows):
        seen.append(windows)
        raise _Read

    monkeypatch.setattr(inputs_module, "window_scores", stop)
    with pytest.raises(_Read):
        inputs_module.read_figure02_inputs(FIGURE02_LETTERS, epoch_name="e1")
    assert sorted(seen[0]["event_id"]) == list(range(8))


def test_a_held_out_tetrode_run_not_on_trial_folds_is_refused(
    processed_data_root, monkeypatch
):
    """Panel j, as the events summary: a held-out tetrode run whose folds are
    not whole trials is refused before it is read."""
    from continuum_swr_replay.paths import EVENT_TETRODE_HOLDOUT_DIR

    _one_event_outside(processed_data_root, monkeypatch)
    (processed_data_root / EVENT_TETRODE_HOLDOUT_DIR / "manifest.json").write_text(
        json.dumps({"settings": {"n_folds": 5, "fold_design": "blocks"}})
    )

    def refuse(*args):
        raise AssertionError("the held-out tetrode run was read without its check")

    monkeypatch.setattr(inputs_module, "window_scores", refuse)
    with pytest.raises(ValueError, match="whole trials"):
        inputs_module.read_figure02_inputs(FIGURE02_LETTERS, epoch_name="e1")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            {"restriction_sha256": "0" * 64},
            "made from another nonlocal_restriction run than the current one",
        ),
        ({"restriction_settings": {"n_folds": 5}}, "is not the fold fit"),
        (
            {"restriction_settings": {"fit": "folds", "fold_design": "contiguous"}},
            "not 'trials'",
        ),
    ],
    ids=["another restriction run", "not the fold fit", "contiguous blocks"],
)
def test_a_heldout_event_run_not_from_the_current_fold_fit_is_refused(
    processed_data_root, monkeypatch, change, message
):
    """Panel k draws only the fold fit on whole trials, from a held-out event
    run made from the restriction run as it is now."""
    _one_event_outside(processed_data_root, monkeypatch)
    _heldout_events_run(processed_data_root, **change)

    def refuse(*args):
        raise AssertionError("panel k was drawn from another restriction run")

    monkeypatch.setattr(inputs_module, "restriction_figure_statistics", refuse)
    with pytest.raises(ValueError, match=message) as refused:
        inputs_module.read_figure02_inputs(FIGURE02_LETTERS, epoch_name="e1")
    assert "detect_heldout_events.py" in str(refused.value)


def test_a_restriction_run_off_the_current_decodes_or_swr_source_is_refused(
    processed_data_root, monkeypatch
):
    """Panel k is not drawn from a restriction run made from other decode
    frames or another SWR source than the current ones: the summary's reason,
    and the runner to make again."""
    _one_event_outside(processed_data_root, monkeypatch)
    _heldout_events_run(processed_data_root)
    seen = []

    def note(folder, epochs):
        seen.append((folder.name, list(epochs)))
        return "the restriction run records another SWR source; rerun x before citing"

    def refuse(*args):
        raise AssertionError("panel k was drawn from other decodes")

    monkeypatch.setattr(heldout_runs, "restriction_inputs_note", note)
    monkeypatch.setattr(inputs_module, "restriction_figure_statistics", refuse)
    with pytest.raises(ValueError) as refused:
        inputs_module.read_figure02_inputs(FIGURE02_LETTERS, epoch_name="e1")
    assert str(refused.value) == (
        f"Figure 2: panel {FIGURE02_LETTERS['decoder_comparison']} is not drawn: "
        "the restriction run records another SWR source. "
        "Rerun scripts/event_evidence/score_nonlocal_restriction.py and the runs "
        "made from it."
    )
    assert seen == [("event_nonlocal_restriction", ["e"])]


def test_the_heldout_events_that_start_inside_a_visit_are_read(
    processed_data_root, monkeypatch
):
    """Panel k reads the held-out event run: its events that start inside a
    well visit (not the two planted outside one) and its time sums whole."""
    _one_event_outside(processed_data_root, monkeypatch)
    _heldout_events_run(processed_data_root)
    heldout = pd.DataFrame(
        {"heldout_event_id": range(5), "starts_in_well_visit": [1, 0, 1, 1, 0]}
    ).astype({"starts_in_well_visit": bool})
    read = {"heldout_events": heldout, "heldout_time_sums": pd.DataFrame(range(9))}
    read_other = heldout_runs.read_complete_run
    monkeypatch.setattr(
        heldout_runs,
        "read_complete_run",
        lambda folder, name, epochs, draft=False: (
            read[name] if name in read else read_other(folder, name, epochs)
        ),
    )
    seen = []

    def stop(windows, time_sums, bin_s):
        seen.append((windows, time_sums, bin_s))
        raise _Read

    monkeypatch.setattr(inputs_module, "restriction_figure_statistics", stop)
    with pytest.raises(_Read):
        inputs_module.read_figure02_inputs(FIGURE02_LETTERS, epoch_name="e1")
    windows, time_sums, bin_s = seen[0]
    assert windows["heldout_event_id"].tolist() == [0, 2, 3]
    assert len(time_sums) == 9  # the time sums are read whole
    assert bin_s.to_dict() == {"e": 0.002}


@pytest.mark.parametrize("problem", ["no session cache", "another session cache"])
def test_bin_facts_made_from_other_visits_are_refused(
    processed_data_root, monkeypatch, problem
):
    """Panel k's time inside a well visit is the per-bin facts' flag: a facts
    run that records no session cache (made before it did) or another than the
    current one is refused, naming the runs to make again."""
    from continuum_swr_replay.paths import EVENT_BIN_FACTS_DIR

    _one_event_outside(processed_data_root, monkeypatch)
    path = processed_data_root / EVENT_BIN_FACTS_DIR / "manifest.json"
    manifest = json.loads(path.read_text())
    if problem == "no session cache":
        manifest["inputs"].pop("session_cache")
    else:
        manifest["inputs"]["session_cache"] = {"sha256": "0" * 64}
    path.write_text(json.dumps(manifest))
    _heldout_events_run(processed_data_root)
    note = {
        "no session cache": "records no session-cache SHA-256",
        "another session cache": "other well visits than the current",
    }[problem]

    def refuse(*args):
        raise AssertionError("panel k was drawn from the facts without their check")

    monkeypatch.setattr(inputs_module, "restriction_figure_statistics", refuse)
    with pytest.raises(ValueError, match=f"{EVENT_BIN_FACTS_DIR}.*{note}") as refused:
        inputs_module.read_figure02_inputs(FIGURE02_LETTERS, epoch_name="e1")
    message = str(refused.value)
    # what is not current, then the runners to make again, in that order
    assert "before citing" not in message
    assert message.endswith(
        ". Rerun scripts/event_evidence/measure_bin_facts.py, then "
        "scripts/event_evidence/detect_heldout_events.py."
    )


def test_a_heldout_event_run_not_made_from_the_current_bin_facts_is_refused(
    processed_data_root, monkeypatch
):
    """Panel k draws the held-out event run, whose events' start and time sums
    take their well visits from the per-bin facts: a run that recorded another
    facts run than the current one is refused, naming the run to make again."""
    _one_event_outside(processed_data_root, monkeypatch)
    _heldout_events_run(processed_data_root, facts_sha256="0" * 64)

    def refuse(*args):
        raise AssertionError("panel k was drawn from another facts run's events")

    monkeypatch.setattr(inputs_module, "restriction_figure_statistics", refuse)
    with pytest.raises(
        ValueError, match="made from another bin_facts run than the current one"
    ) as refused:
        inputs_module.read_figure02_inputs(FIGURE02_LETTERS, epoch_name="e1")
    assert "detect_heldout_events.py" in str(refused.value)


def test_every_events_label_is_checked_against_the_visits(
    processed_data_root, monkeypatch
):
    """The ninth event (on the track, starting at 3 s) is labeled outside every
    visit; visits that hold it make the figure refuse the table."""
    from continuum_swr_replay.analysis.event_definition import cohort_selection

    _one_event_outside(processed_data_root, monkeypatch)
    monkeypatch.setattr(
        inputs_module,
        "check_visit_context_starts",
        cohort_selection.check_visit_context_starts,
    )
    monkeypatch.setattr(
        inputs_module, "event_table_epochs", lambda table, source: ["ad1_e1_HPC"]
    )
    visits = (np.array([-1.0]), np.array([10.0]))
    monkeypatch.setattr(
        inputs_module, "well_visit_times", lambda identifier, **_: visits
    )
    monkeypatch.setattr(
        cohort_selection, "event_epoch_ids", lambda t: pd.Series("ad1_e1_HPC", t.index)
    )
    with pytest.raises(ValueError, match="1 of 9 events' visit_context disagrees"):
        inputs_module.read_figure02_inputs(FIGURE02_LETTERS, epoch_name="e1")


@pytest.mark.parametrize(
    ("manifest", "message"),
    [
        ({"event_table": {"sha256": "0" * 64}}, "another event table"),
        ({"settings": {}}, "not made over the analyzed events"),
    ],
    ids=["another event table", "no subset"],
)
def test_a_participation_run_the_summary_marks_pending_is_refused(
    processed_data_root, monkeypatch, manifest, message
):
    """Panel h is refused when the events summary marks its values pending:
    the participation run was made from another event table, or not over the
    analyses' subset."""
    from continuum_swr_replay.paths import EVENT_PARTICIPATION_DIR
    from continuum_swr_replay.runs.io import sha256_file

    _write_event_table(figure02_events())
    inputs = paths.default_inputs()
    current = {"event_table": {"sha256": sha256_file(inputs.event_table)}}
    folder = processed_data_root / EVENT_PARTICIPATION_DIR
    folder.mkdir()
    (folder / "manifest.json").write_text(json.dumps({**current, **manifest}))

    def refuse(*args):
        raise AssertionError("panel h was read from a run the summary pends")

    monkeypatch.setattr(inputs_module, "read_complete_run", refuse)
    with pytest.raises(ValueError, match=message) as refused:
        inputs_module.read_participation(inputs, ["e"], pd.Series([0]), "h")
    assert str(refused.value).startswith(
        f"Figure 2: panel {FIGURE02_LETTERS['participation']} is not drawn: "
    )
    assert str(refused.value).endswith(
        "Rerun scripts/event_evidence/measure_event_participation.py."
    )


def test_a_stored_session_that_is_not_current_refuses_panel_a(monkeypatch):
    """Panels a and b read the stored example session; one that is not current
    is refused as panel a, naming the runner."""
    inputs = sys.modules[inputs_module.read_example_decode.__module__]
    epoch = "wilbur20210329_02_r1_HPC"
    monkeypatch.setattr(
        inputs,
        "read_manifest",
        lambda run: {"epochs": {epoch: {"decode": {"sha256": "d" * 64}}}},
    )

    def stale(folder, epoch_id, decode_sha256):
        assert (folder.name, epoch_id, decode_sha256) == (epoch, epoch, "d" * 64)
        raise inputs.ExampleSessionNotCurrent("it was made from another decode frame")

    monkeypatch.setattr(inputs, "read_example_session", stale)
    with pytest.raises(ValueError) as refused:
        inputs_module.read_session("wilbur20210329_.nwb", "02_r1", "a")
    assert str(refused.value) == (
        f"Figure 2: panel {FIGURE02_LETTERS['overview']} is not drawn: it was made "
        "from another decode frame. Rerun scripts/decoding/store_example_session.py."
    )


def test_an_error_of_the_decode_read_is_not_refused_as_panel_a(monkeypatch):
    """Only the stored-session check is refused as panel a; another ValueError
    of the reader keeps its own message."""

    def bad_decode(nwb_file_name, epoch_name):
        raise ValueError("the decode frame is off contract")

    monkeypatch.setattr(inputs_module, "read_example_decode", bad_decode)
    with pytest.raises(ValueError, match="^the decode frame is off contract$"):
        inputs_module.read_session("wilbur20210329_.nwb", "02_r1", "a")


# ---------------------------------------------------------------------------
# Figure 3
# ---------------------------------------------------------------------------


def _speed_inputs(monkeypatch, tmp_path):
    """Events of eight epochs (two animals, two days, two epochs), a speed
    file for each in one folder, and a register that analyzes seven of them:
    the folder holds an epoch more."""
    events = figure03_state_events().assign(
        epoch=lambda e: np.where(e.index % 4 < 2, "e1", "e2")
    )
    events["event_id"] = [f"ev{k}" for k in range(len(events))]
    events["session_date"] = np.where(events.index % 3 == 0, "d2", "d1")
    folder = tmp_path / "event_speed"
    folder.mkdir()
    ids = []
    for (animal, date, epoch), rows in events.groupby(
        ["animal", "session_date", "epoch"]
    ):
        epoch_id = f"{animal}{date}_{epoch}_HPC"
        ids.append(epoch_id)
        rows[["event_id", "map_line_fit_speed_cm_s"]].assign(
            transport_slope_speed_cm_s=1.0
        ).to_parquet(folder / f"{epoch_id}.parquet")
    analyzed = sorted(ids)[:-1]
    speeds = events.drop(columns="map_line_fit_speed_cm_s")
    # the speed run was made from the current event table, over the subset
    from continuum_swr_replay.analysis.event_definition.cohort_selection import (
        analyzed_subset,
    )
    from continuum_swr_replay.runs.io import sha256_file

    write_table(
        session_cache.stamp_visit_end(
            pd.DataFrame({"a": [1]}), session_cache.VISIT_END
        ),
        tmp_path / "events.parquet",
    )
    (folder / "manifest.json").write_text(
        json.dumps(
            {
                "event_table": {"sha256": sha256_file(tmp_path / "events.parquet")},
                "subset": analyzed_subset(),
            }
        )
    )
    monkeypatch.setattr(
        inputs_module,
        "default_inputs",
        lambda: SimpleNamespace(
            event_table=tmp_path / "events.parquet", event_speed=folder
        ),
    )
    monkeypatch.setattr(inputs_module, "read_swr_table", lambda path: speeds)
    # every event starts in a visit
    monkeypatch.setattr(inputs_module, "select_analyzed_events", lambda table: table)
    _analyze(monkeypatch, analyzed)
    return events, analyzed


def _analyze(monkeypatch, analyzed):
    """The register analyzes ``analyzed``."""
    from continuum_swr_replay.data_loaders import epoch_register
    from continuum_swr_replay.visualization import draft_inputs

    for module in (epoch_register, draft_inputs):
        monkeypatch.setattr(module, "analyzed_epoch_ids", lambda: analyzed)


def test_without_draft_inputs_of_other_epochs_are_refused(monkeypatch, tmp_path):
    _speed_inputs(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="holds 8 epochs, not the 7 analyzed ones"):
        inputs_module.read_figure03_inputs()


def test_a_draft_reads_only_the_analyzed_epochs_and_says_so(monkeypatch, tmp_path):
    """With --draft the events and the speed files of the register's epochs
    only are read; the record names the mark's sentence and the epochs."""
    from continuum_swr_replay.analysis.event_definition.swr_source import (
        event_epoch_ids,
    )

    events, analyzed = _speed_inputs(monkeypatch, tmp_path)
    reading = DraftReading(True)
    inputs = inputs_module.read_figure03_inputs(reading)
    kept = events[event_epoch_ids(events).isin(analyzed).to_numpy()]
    assert sorted(inputs["events"]["event_id"]) == sorted(kept["event_id"])
    assert len(kept) < len(events)
    assert reading.stale_reasons == []
    assert reading.details() == {
        "draft_note": "Draft: event inputs made before the table rebuild "
        "(the 7 analyzed epochs)",
        "epochs_read": analyzed,
    }
    plt.close("all")


def test_a_stale_speed_run_is_refused_without_draft_and_recorded_with_it(
    monkeypatch, tmp_path
):
    """The speed run's manifest is checked as the events summary checks it
    (``cohort_selection.output_staleness``): made from another event table, it
    is refused without --draft; a draft reads it and records why it is stale."""
    events, analyzed = _speed_inputs(monkeypatch, tmp_path)
    write_table(
        session_cache.stamp_visit_end(
            pd.DataFrame({"a": [2]}), session_cache.VISIT_END
        ),
        tmp_path / "events.parquet",
    )
    # every epoch analyzed: the folder holds the cohort, only the run is stale
    _analyze(
        monkeypatch,
        sorted(p.stem for p in (tmp_path / "event_speed").glob("*.parquet")),
    )
    with pytest.raises(ValueError, match="made from another event table.*--draft"):
        inputs_module.read_figure03_inputs()
    reading = DraftReading(True)
    inputs_module.read_figure03_inputs(reading)
    stale = reading.stale_reasons
    assert len(stale) == 1 and "made from another event table" in stale[0]


def test_without_draft_other_epochs_content_files_are_refused(monkeypatch, tmp_path):
    """The content-mass folder holds an epoch the register does not analyze:
    refused without --draft; with it, only the analyzed epochs' files are
    handed to the reader."""
    folder = tmp_path / "content_mass_along_arms"
    folder.mkdir()
    for epoch_id in ("ad1_e1_HPC", "ad1_e2_HPC", "bd1_e1_HPC"):
        pd.DataFrame({"event_id": ["x"]}).to_parquet(folder / f"{epoch_id}.parquet")
    events = pd.DataFrame(
        {"animal": ["a", "a", "b"], "session_date": ["d1"] * 3,
         "epoch": ["e1", "e2", "e1"], "is_swr": [True, False, True]}
    )  # fmt: skip
    monkeypatch.setattr(
        inputs_module,
        "default_inputs",
        lambda: SimpleNamespace(
            event_table=tmp_path / "e.parquet", content_mass_along_arms=folder
        ),
    )
    monkeypatch.setattr(inputs_module, "read_swr_table", lambda path: events)
    # the content-mass run was made from the current event table
    from continuum_swr_replay.runs.io import sha256_file

    write_table(
        session_cache.stamp_visit_end(
            pd.DataFrame({"a": [1]}), session_cache.VISIT_END
        ),
        tmp_path / "e.parquet",
    )
    (folder / "manifest.json").write_text(
        json.dumps({"event_table": {"sha256": sha256_file(tmp_path / "e.parquet")}})
    )
    from continuum_swr_replay.data_loaders import epoch_register

    monkeypatch.setattr(inputs_module, "select_analyzed_events", lambda table: table)
    for module in (epoch_register, draft_inputs):
        monkeypatch.setattr(
            module, "analyzed_epoch_ids", lambda: ["ad1_e1_HPC", "ad1_e2_HPC"]
        )
    with pytest.raises(ValueError, match="holds 3 epochs, not the 2 analyzed ones"):
        inputs_module.read_figure03_content_inputs()
    # the event table of the analyzed epochs: the folder's extra file is refused
    monkeypatch.setattr(inputs_module, "read_swr_table", lambda path: events.iloc[:2])
    with pytest.raises(
        ValueError, match=r"content_mass_along_arms/\*\.parquet holds 3 epochs"
    ):
        inputs_module.read_figure03_content_inputs()
    monkeypatch.setattr(inputs_module, "read_swr_table", lambda path: events)

    class Read(Exception):
        pass

    def reader(selected, paths):
        raise Read(sorted(p.name for p in paths), sorted(selected["animal"]))

    monkeypatch.setattr(inputs_module, "content_mass_along_arms", reader)
    with pytest.raises(Read) as read:
        inputs_module.read_figure03_content_inputs(DraftReading(True))
    assert read.value.args == (
        ["ad1_e1_HPC.parquet", "ad1_e2_HPC.parquet"],
        ["a", "a"],
    )


# ---------------------------------------------------------------------------
# Figure 3 and Supplementary Figure S3: the events that start in a visit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("read", "reader"),
    [
        ("read_figure03_inputs", "with_event_speed"),
        ("read_figure03_content_inputs", "content_mass_along_arms"),
        ("read_supp_figure03_inputs", "with_event_speed"),
    ],
)
def test_figure03_and_the_gamma_figure_read_the_events_that_start_in_a_visit(
    monkeypatch, read, reader
):
    """An event between two visits is in the table and in no panel: the first
    function given the events sees only those that start inside a visit."""
    outside = figure02_events().iloc[[3]].assign(visit_context="after_visit_at_well")
    table = pd.concat([figure02_events(), outside], ignore_index=True)
    seen = []

    class Read(Exception):
        pass

    def stop(events, *args):
        seen.append(events)
        raise Read

    monkeypatch.setattr(inputs_module, "read_swr_table", lambda path: table)
    monkeypatch.setattr(inputs_module, reader, stop)
    # the register analyzes the table's epochs, and each holds a file
    from continuum_swr_replay.analysis.event_definition.swr_source import (
        event_epoch_ids,
    )
    from continuum_swr_replay.data_loaders import epoch_register
    from continuum_swr_replay.visualization import draft_inputs

    epochs = sorted(set(event_epoch_ids(table)))
    monkeypatch.setattr(epoch_register, "analyzed_epoch_ids", lambda: epochs)
    monkeypatch.setattr(
        draft_inputs,
        "analyzed_epoch_files",
        lambda folder, pattern="*.parquet", draft=False: [folder] * len(epochs),
    )
    # (the stored runs' staleness is tested with each figure)
    monkeypatch.setattr(inputs_module, "output_staleness", lambda *args, **kwargs: None)
    monkeypatch.setattr(inputs_module, "sha256_file", lambda path: "0" * 64)
    with pytest.raises(Read):
        getattr(inputs_module, read)()
    assert len(seen[0]) == len(table) - 1
    assert set(seen[0]["visit_context"]) == {"in_visit"}


@pytest.mark.parametrize("problem", ["subset", "session_cache"])
def test_the_gamma_levels_refuse_a_reference_not_made_over_the_subset(
    monkeypatch, tmp_path, processed_data_root, problem
):
    """Quiet rest is the rest inside a well visit: a gamma reference whose
    manifest records another subset, or none, or another session cache's
    visits than the current one, is refused."""
    import dataclasses

    from continuum_swr_replay import session_cache
    from continuum_swr_replay.analysis.event_definition.cohort_selection import (
        analyzed_subset,
    )
    from tests.support._analyzed_epochs import analyze

    analyze(monkeypatch, ["e"])
    entry = session_cache.behavioral_context_cache_path({"session_id": "e"})
    entry.parent.mkdir(parents=True)
    entry.write_bytes(b"the visits")
    current = session_cache.session_cache_record(["e"])
    folder = tmp_path / "event_gamma"
    folder.mkdir()
    inputs = dataclasses.replace(inputs_module.default_inputs(), event_gamma=folder)
    pd.DataFrame({"epoch_id": ["e"]}).to_parquet(folder / "reference.parquet")
    monkeypatch.setattr(
        inputs_module, "reference_medians", lambda table, signals: table
    )

    def record(**manifest):
        (folder / "manifest.json").write_text(json.dumps(manifest))

    manifest = {"subset": analyzed_subset(), "session_cache": current}
    record(**{k: v for k, v in manifest.items() if k != problem})
    note = "was not made over" if problem == "subset" else "records no session-cache"
    with pytest.raises(ValueError, match=f"event_gamma.* {note}"):
        inputs_module.read_gamma_levels(inputs)
    # a draft accepts it and says why it is stale
    reading = DraftReading(True)
    levels = inputs_module.read_gamma_levels(inputs, reading)
    assert levels["epoch_id"].tolist() == ["e"]
    stale = reading.stale_reasons
    assert len(stale) == 1 and note in stale[0]
    record(**manifest)
    reading = DraftReading()
    levels = inputs_module.read_gamma_levels(inputs, reading)
    assert levels["epoch_id"].tolist() == ["e"] and reading.stale_reasons == []
    # a cache refreshed since the reference was made is refused too
    entry.write_bytes(b"other visits")
    with pytest.raises(ValueError, match="other well visits than the current"):
        inputs_module.read_gamma_levels(inputs)


def test_supp_figure03_examples_are_checked_against_the_event_table():
    """Panel a's examples: three events with no SWR, then three with one, each
    titled with its kind and duration and drawn over its own start and end; an
    example missing from the table, or of the other kind, is refused."""
    ids = [
        *inputs_module.SUPP_FIGURE03_EXAMPLES[False],
        *inputs_module.SUPP_FIGURE03_EXAMPLES[True],
    ]
    events = pd.DataFrame(
        {
            "event_id": ids,
            "is_swr": [False] * 3 + [True] * 3,
            "event_start_s": np.arange(6, dtype=float),
            "event_duration_s": 0.05 + 0.01 * np.arange(6),
        }
    )
    events["event_end_s"] = events["event_start_s"] + events["event_duration_s"]
    windows = inputs_module.kind_example_windows(events)
    assert list(windows) == [
        "No SWR, 50 ms", "No SWR, 60 ms", "No SWR, 70 ms",
        "SWR, 80 ms", "SWR, 90 ms", "SWR, 100 ms",
    ]  # fmt: skip
    assert windows["SWR, 80 ms"] == (3.0, 3.08)
    with pytest.raises(AssertionError, match="matches 0 rows"):
        inputs_module.kind_example_windows(events.iloc[1:])
    with pytest.raises(AssertionError, match="not of its kind"):
        inputs_module.kind_example_windows(events.assign(is_swr=True))
