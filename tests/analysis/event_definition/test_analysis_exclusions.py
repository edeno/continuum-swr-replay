"""Analysis exclusions (``event_definition.analysis_exclusions``): the reasons,
the active set, the one labeling rule, the stored run and the pinned read.

What these pin: a window carries a reason when it touches that reason's
interval widened by its reach (0.3 s for N2, none for the behavioral reasons);
labels name the reasons in a fixed order, ``""`` for none; the default active
set is every approved reason, not the tails; with no run pinned there is no
interval, no label and a table without labels passes, with a run pinned a table
without labels is refused; a run is written and read as the other per-epoch
runs. Offline: every run is written under ``tmp_path``.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay import pinned_runs
from continuum_swr_replay.analysis.event_definition import analysis_exclusions as ax
from continuum_swr_replay.analysis.event_definition import analysis_rules
from continuum_swr_replay.analysis.event_definition.analysis_exclusions import (
    INTERVAL_COLUMNS,
    AnalysisOnlyRunError,
    empty_intervals,
    intervals_path,
    make_intervals,
    read_epoch_intervals,
    stored_intervals,
    write_intervals,
)
from tests.support._swr_inventory_fixtures import (
    ANALYSIS_ONLY_RUN_ID,
    use_analysis_only_run,
    write_analysis_only_run,
)

EPOCH = "j1620210706_02_r1_HPC"


def _intervals(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["start_time", "end_time", "reason"])


# ---------------------------------------------------------------- the rule


def test_the_reasons_their_order_reach_and_the_default_active_set():
    assert ax.REASONS == (
        "lost_tracking_at_first_poke",
        "lost_tracking_moved",
        "camera_gap",
        "head_never_at_port",
        "time_away",
        "noise_n2",
        "before_first_poke_in",
        "after_last_poke_out",
    )
    assert ax.REACH_S["noise_n2"] == 0.3
    assert all(ax.REACH_S[r] == 0.0 for r in ax.REASONS if r != "noise_n2")
    # the tails and the rule awaiting approval are labeled but not active
    assert ax.DEFAULT_ACTIVE_REASONS == (
        "lost_tracking_at_first_poke",
        "lost_tracking_moved",
        "camera_gap",
        "time_away",
        "noise_n2",
    )
    assert ax.active_reasons(None) == ax.DEFAULT_ACTIVE_REASONS
    assert ax.active_reasons(["time_away", "camera_gap"]) == ("camera_gap", "time_away")
    assert ax.active_reasons([]) == ()
    with pytest.raises(ValueError, match="unknown"):
        ax.active_reasons(["handling"])


EXCLUSIONS = ax.widened(
    _intervals(
        [
            (20.0, 21.0, "noise_n2"),  # widened to [19.7, 21.3]
            (30.0, 31.0, "lost_tracking_moved"),
            (30.5, 40.0, "time_away"),
            (0.0, 5.0, "before_first_poke_in"),
        ]
    )
)


def test_a_window_carries_each_reason_it_touches_in_the_fixed_order():
    windows = np.array(
        [
            (21.2, 21.25),  # within N2's reach
            (21.4, 21.5),  # past it
            (30.8, 30.9),  # two reasons
            (31.0, 31.0),  # an instant on an interval's end: touching counts
            (41.0, 42.0),  # none
            (4.0, 6.0),  # runs out of the time before the first poke-in
        ]
    )
    labels = ax.exclusion_labels(windows[:, 0], windows[:, 1], EXCLUSIONS)
    assert list(labels) == [
        "noise_n2",
        "",
        "lost_tracking_moved+time_away",
        "lost_tracking_moved+time_away",
        "",
        "before_first_poke_in",
    ]
    assert list(ax.carries_active(labels)) == [True, False, True, True, False, False]
    assert list(ax.carries_active(labels, ["before_first_poke_in"])) == [
        False,
        False,
        False,
        False,
        False,
        True,
    ]
    assert not ax.carries_active(labels, []).any()


def test_each_label_is_read_by_itself_whatever_the_column_holds():
    """Every set of reasons, repeated and shuffled, with missing labels: row by
    row the label names an active reason or not."""
    every = [
        ax.LABEL_SEPARATOR.join(r for k, r in enumerate(ax.REASONS) if bits >> k & 1)
        for bits in range(2 ** len(ax.REASONS))
    ]
    labels = np.random.default_rng(0).permutation(
        np.array([*every, *every, None, np.nan, pd.NA, "other"], dtype=object)
    )
    for active in (None, [], ["time_away"], list(ax.REASONS)):
        chosen = set(ax.active_reasons(active))
        expected = [
            bool(chosen & set(str(label).split(ax.LABEL_SEPARATOR))) for label in labels
        ]
        shuffled_index = pd.Series(labels, index=np.arange(labels.size)[::-1])
        for given in (labels, list(labels), iter(labels), shuffled_index):
            got = ax.carries_active(given, active)
            assert got.dtype == bool
            assert got.tolist() == expected
    for empty in ([], pd.Series(dtype=object), pd.Series(dtype=float)):
        got = ax.carries_active(empty)
        assert got.shape == (0,) and got.dtype == bool


def test_samples_carry_an_active_reason_by_the_same_rule():
    times = np.array([19.7, 19.69, 35.0, 2.0])
    exclusions = ax.ActiveExclusions(EXCLUSIONS, ax.active_reasons(None))
    assert list(exclusions.mask(times)) == [True, False, True, False]
    assert not ax.NO_EXCLUSIONS.mask(times).any()


def test_labels_are_added_and_no_row_is_dropped():
    table = pd.DataFrame(
        {
            "epoch_id": [EPOCH, EPOCH, "other"],
            "start": [20.5, 50.0, 20.5],
            "end": [20.6, 50.1, 20.6],
        }
    )
    out = ax.with_exclusion_labels(
        table,
        "start",
        "end",
        {EPOCH: EXCLUSIONS, "other": ax.NO_EXCLUSIONS.intervals},
        table["epoch_id"],
    )
    assert out[ax.LABEL_COLUMN].tolist() == ["noise_n2", "", ""]
    pd.testing.assert_frame_equal(out.drop(columns=ax.LABEL_COLUMN), table)


def test_a_table_without_labels_passes_only_while_no_run_is_pinned(
    tmp_path, monkeypatch
):
    table = pd.DataFrame({"x": [1]})
    assert pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN is None
    ax.require_labels_when_pinned(table, "the event table")
    use_analysis_only_run(monkeypatch, write_analysis_only_run(tmp_path, {EPOCH: []}))
    with pytest.raises(ValueError, match="ANALYSIS_ONLY_INTERVALS_RUN.*rebuild"):
        ax.require_labels_when_pinned(table, "the event table")
    ax.require_labels_when_pinned(table.assign(**{ax.LABEL_COLUMN: ""}), "the table")


def test_the_pinned_run_is_read_widened_and_none_pinned_is_empty(tmp_path, monkeypatch):
    assert ax.epoch_exclusions(EPOCH).empty
    use_analysis_only_run(
        monkeypatch,
        write_analysis_only_run(
            tmp_path, {EPOCH: [(20.0, 21.0, "noise_n2"), (5.0, 6.0, "camera_gap")]}
        ),
    )
    read = ax.epoch_exclusions(EPOCH)
    np.testing.assert_allclose(
        read[["start_time", "end_time"]].to_numpy(), [[5.0, 6.0], [19.7, 21.3]]
    )
    with pytest.raises(AnalysisOnlyRunError, match="not in"):
        ax.epoch_exclusions("chimi20200212_02_r1_HPC")
    assert ax.analysis_only_run_dir().name == ANALYSIS_ONLY_RUN_ID


def test_an_epochs_intervals_are_read_once_until_a_file_or_the_pin_changes(
    tmp_path, monkeypatch
):
    """A second read of the same run's epoch opens no file; a rewritten run, or
    another pinned run, is read afresh; the caller gets its own copy."""
    reads = []
    real_read = pd.read_parquet

    def counted(path, *args, **kwargs):
        reads.append(path)
        return real_read(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", counted)
    first = write_analysis_only_run(tmp_path, {EPOCH: [(5.0, 6.0, "camera_gap")]})
    use_analysis_only_run(monkeypatch, first)
    once = ax.epoch_exclusions(EPOCH)
    assert len(reads) == 1
    once.loc[0, "start_time"] = -1.0  # the caller's copy
    again = ax.epoch_exclusions(EPOCH)
    assert len(reads) == 1
    assert again["start_time"].tolist() == [5.0]

    write_analysis_only_run(tmp_path, {EPOCH: [(7.0, 8.0, "camera_gap")]})
    assert ax.epoch_exclusions(EPOCH)["start_time"].tolist() == [7.0]
    assert len(reads) == 2

    other = write_analysis_only_run(
        tmp_path, {EPOCH: [(9.0, 10.0, "camera_gap")]}, run_id="run_other"
    )
    use_analysis_only_run(monkeypatch, other)
    assert ax.epoch_exclusions(EPOCH)["start_time"].tolist() == [9.0]
    assert len(reads) == 3


# ---------------------------------------------------------------- the run


def test_a_run_is_read_back_as_written(tmp_path, monkeypatch):
    directory = write_analysis_only_run(
        tmp_path,
        {
            EPOCH: [(105.0, 106.0, "camera_gap"), (101.0, 102.0, "time_away")],
            "chimi20200212_02_r1_HPC": [],
        },
    )
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["run_id"] == ANALYSIS_ONLY_RUN_ID

    table = read_epoch_intervals(directory, EPOCH)
    assert list(table.columns) == list(INTERVAL_COLUMNS)
    assert list(table["reason"]) == ["camera_gap", "time_away"]
    assert (table["visit"] == -1).all() and (table["tetrodes"] == "").all()
    assert read_epoch_intervals(directory, "chimi20200212_02_r1_HPC").empty

    read = stored_intervals(directory, EPOCH)
    np.testing.assert_allclose(
        read[["start_time", "end_time"]].to_numpy(), [[101, 102], [105, 106]]
    )
    assert list(read["reason"]) == ["time_away", "camera_gap"]
    assert stored_intervals(None, EPOCH).empty


def test_a_malformed_table_is_not_written(tmp_path):
    table = make_intervals({"start_s": [2.0], "end_s": [1.0], "reason": ["time_away"]})
    with pytest.raises(AnalysisOnlyRunError, match="ends before"):
        write_intervals(table, tmp_path / "x.parquet", stamp={})
    unknown = make_intervals({"start_s": [1.0], "end_s": [2.0], "reason": ["other"]})
    with pytest.raises(AnalysisOnlyRunError, match="not known"):
        write_intervals(unknown, tmp_path / "x.parquet", stamp={})
    assert not (tmp_path / "x.parquet").exists()
    assert list(empty_intervals().columns) == list(INTERVAL_COLUMNS)


def test_a_run_that_cannot_serve_an_epoch_is_refused(tmp_path):
    directory = write_analysis_only_run(tmp_path, {EPOCH: [(1.0, 2.0, "camera_gap")]})
    with pytest.raises(AnalysisOnlyRunError, match="not in"):
        read_epoch_intervals(directory, "chimi20200212_02_r1_HPC")

    path = intervals_path(directory, EPOCH)
    write_intervals(
        make_intervals({"start_s": [1.0], "end_s": [3.0], "reason": ["camera_gap"]}),
        path,
        stamp={},
    )
    with pytest.raises(AnalysisOnlyRunError, match="sha256"):
        read_epoch_intervals(directory, EPOCH)

    manifest = json.loads((directory / "manifest.json").read_text())
    manifest["epochs"][EPOCH]["status"] = "failed"
    (directory / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(AnalysisOnlyRunError, match="'failed'"):
        read_epoch_intervals(directory, EPOCH)

    moved = directory.rename(directory.parent / "another")
    with pytest.raises(AnalysisOnlyRunError, match="not the folder"):
        read_epoch_intervals(moved, EPOCH)


# ---------------------------------------------------------------- the run's rules


def test_a_run_made_with_other_rules_reads_stale_and_is_still_read(
    tmp_path, monkeypatch
):
    """A run records its rules (its visit end and every rule constant); a
    pinned run whose record is not the code's now is stale in every output's
    staleness (the record's comparison, output_staleness), and its intervals are
    still read, as a finished series run whose rules differ reads stale, not
    refused."""
    from continuum_swr_replay import session_cache
    from continuum_swr_replay.analysis.event_definition import cohort_selection as cs

    assert analysis_rules.intervals_run_staleness() is None  # no run pinned
    other = analysis_rules.intervals_run_rules(ANALYSIS_ONLY_RUN_ID)
    other["visit_end"] = session_cache.VISIT_END_FINAL_BEAM_BREAK
    other["intervals_rules"]["visit_rules"]["excursion_distance_cm"] = 999.0
    del other["intervals_rules"]["noise_rules"]["n2_core"]
    directory = write_analysis_only_run(
        tmp_path, {EPOCH: [(10.0, 12.0, "time_away")]}, rules=other
    )
    use_analysis_only_run(monkeypatch, directory)

    note = analysis_rules.intervals_run_staleness()
    assert note == (
        f"the analysis-only intervals run {ANALYSIS_ONLY_RUN_ID} was made under "
        "other rules than the code's: intervals_rules.noise_rules.n2_core: not "
        "recorded, now 15.0 (noise_rules.N2_CORE); "
        "intervals_rules.visit_rules.excursion_distance_cm: 999.0, now 50.0 "
        "(visit_rules.EXCURSION_DISTANCE_CM); visit_end: 'final_beam_break', now "
        "'last_nose_poke' (session_cache.VISIT_END); rerun it and rebuild the "
        "tables before citing"
    )
    assert len(ax.epoch_exclusions(EPOCH)) == 1  # read, not refused
    manifest = {"rules": analysis_rules.analysis_rules()}
    assert note in analysis_rules.rules_staleness(manifest["rules"], "out")
    folder = tmp_path / "output"
    folder.mkdir()
    (folder / "manifest.json").write_text(json.dumps(manifest))
    assert note in cs.output_staleness(folder)

    current_run = write_analysis_only_run(tmp_path, {EPOCH: []}, run_id="run_current")
    use_analysis_only_run(monkeypatch, current_run)
    assert analysis_rules.intervals_run_staleness() is None
    current = analysis_rules.analysis_rules()
    assert analysis_rules.rules_staleness(current, "out") is None
    # the code's setting moves: the run that matched it is stale
    monkeypatch.setattr(
        session_cache, "VISIT_END", session_cache.VISIT_END_FINAL_BEAM_BREAK
    )
    assert "visit_end: 'last_nose_poke', now 'final_beam_break'" in (
        analysis_rules.intervals_run_staleness()
    )


def test_a_run_that_records_no_rules_reads_stale(tmp_path, monkeypatch):
    directory = write_analysis_only_run(tmp_path, {EPOCH: []})
    manifest = json.loads((directory / "manifest.json").read_text())
    del manifest["rules"]
    (directory / "manifest.json").write_text(json.dumps(manifest))
    use_analysis_only_run(monkeypatch, directory)
    assert analysis_rules.intervals_run_staleness() == (
        f"the analysis-only intervals run {ANALYSIS_ONLY_RUN_ID} was made before "
        "the rules were recorded; rerun it and rebuild the tables before citing"
    )
