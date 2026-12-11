"""The one record of the analysis rules and the one comparison
(``event_definition.analysis_rules``)."""

from __future__ import annotations

import pickle

import pytest

from continuum_swr_replay import session_cache as sc
from continuum_swr_replay.analysis import constants
from continuum_swr_replay.analysis.event_definition import (
    analysis_exclusions,
    analysis_rules,
    visit_rules,
)
from continuum_swr_replay.analysis.event_definition.analysis_rules import (
    analysis_rules as record_now,
)
from continuum_swr_replay.analysis.event_definition.analysis_rules import (
    rules_staleness,
    selection_disagreement,
)


def test_the_record_holds_every_rule_at_the_papers_defaults():
    record = record_now()
    assert record == {
        "format": analysis_rules.RULES_FORMAT,
        "visit_end": sc.VISIT_END,
        "visit_end_rules": {
            "turned_around_distance_cm": visit_rules.TURNED_AROUND_DISTANCE_CM,
            "turned_around_angle_deg": visit_rules.TURNED_AROUND_ANGLE_DEG,
            "port_point_min_rewarded_bouts": visit_rules.PORT_POINT_MIN_REWARDED_BOUTS,
            "port_point_min_any_bouts": visit_rules.PORT_POINT_MIN_ANY_BOUTS,
        },
        "intervals_run": None,
        "intervals_rules": None,
        "intervals_files": None,
        "exclusion_reach_s": dict(analysis_exclusions.REACH_S),
        "selection": {
            "visit_contexts": list(constants.STARTS_IN_WELL_VISIT),
            "active_reasons": list(analysis_exclusions.DEFAULT_ACTIVE_REASONS),
            "kept_in_history": ["time_away"],
            "visit_time_cap_s": constants.VISIT_TIME_CAP_S,
            "arrival_range_s": constants.ARRIVAL_RANGE_S,
        },
    }
    assert "selection" not in record_now(selects=False)


def test_the_intervals_run_records_no_reach():
    """Its intervals are stored unwidened: another reach makes the tables
    stale, not the run."""
    assert "exclusion_reach_s" not in analysis_rules.intervals_run_rules("a_run")


def test_a_runs_settings_overlay_the_selection():
    record = record_now(
        {"visit_time_cap_s": None, "arrival_range_s": 20.0, "analysis_exclusions": ()}
    )
    assert record["selection"]["visit_time_cap_s"] is None
    assert record["selection"]["arrival_range_s"] == 20.0
    assert record["selection"]["active_reasons"] == []


def test_a_missing_record_was_made_before_the_rules_were_recorded():
    assert rules_staleness(None, "the output") == (
        "the output was made before the rules were recorded; rerun it before citing"
    )


def test_each_differing_leaf_is_named_with_its_source_constant(monkeypatch):
    stored = record_now()
    assert rules_staleness(stored, "the output") is None
    monkeypatch.setattr(sc, "VISIT_END", sc.VISIT_END_FINAL_BEAM_BREAK)
    monkeypatch.setattr(visit_rules, "TURNED_AROUND_DISTANCE_CM", 20.0)
    note = rules_staleness(stored, "the output", advice="rebuild")
    assert note == (
        "the output was made under other rules than the paper's: "
        "visit_end: 'last_nose_poke', now 'final_beam_break' "
        "(session_cache.VISIT_END); "
        "visit_end_rules.turned_around_distance_cm: 12.0, now 20.0 "
        "(visit_rules.TURNED_AROUND_DISTANCE_CM); rebuild"
    )


def test_a_leaf_only_one_side_has_is_named():
    stored = record_now()
    del stored["selection"]["arrival_range_s"]
    stored["extra"] = 1
    note = rules_staleness(stored, "x")
    assert "extra: 1, now none" in note
    assert (
        "selection.arrival_range_s: not recorded, now 60.0 "
        "(analysis.constants.ARRIVAL_RANGE_S)" in note
    )


def test_report_mode_reads_a_sensitivity_run_as_stale_and_continue_mode_does_not():
    settings = {"visit_time_cap_s": 20.0, "arrival_range_s": 20.0}
    stored = record_now(settings)
    report = rules_staleness(stored, "the run")
    assert report.startswith("the run was made under other rules than the paper's: ")
    assert (
        "selection.visit_time_cap_s: 20.0, now 60.0 "
        "(analysis.constants.VISIT_TIME_CAP_S)" in report
    )
    assert rules_staleness(stored, "the run", run_settings=settings) is None
    other = rules_staleness(record_now(), "the run", run_settings=settings)
    assert other.startswith("the run was made under other rules than its run's: ")


def test_a_record_is_compared_with_a_given_one():
    first = record_now()
    second = record_now({"visit_time_cap_s": 20.0})
    assert rules_staleness(first, "x", against=first) is None
    note = rules_staleness(
        second, "the fit", against=first, against_what="its cohort's"
    )
    assert note.startswith("the fit was made under other rules than its cohort's: ")


def test_a_table_record_has_no_selection():
    stored = record_now(selects=False)
    assert rules_staleness(stored, "the table", selects=False) is None
    assert "selection.visit_time_cap_s" in rules_staleness(stored, "the table")


def test_the_selection_must_say_what_the_settings_say():
    settings = {"visit_time_cap_s": 20.0, "arrival_range_s": 20.0}
    assert selection_disagreement(record_now(settings), settings) == []
    differ = selection_disagreement(record_now(), settings)
    assert [line.split(":")[0] for line in differ] == [
        "selection.visit_time_cap_s",
        "selection.arrival_range_s",
    ]
    assert selection_disagreement(record_now(selects=False), settings) == [
        "the rules record no selection"
    ]


def _entry(cache_dir, epoch_id, rules):
    path = sc.behavioral_context_cache_path(
        {"session_id": epoch_id}, cache_dir=cache_dir
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {} if rules is None else {sc.VISIT_END_RULES: rules}
    path.write_bytes(pickle.dumps(entry))


def test_the_visit_end_rules_are_the_cache_entries(tmp_path):
    code = visit_rules.visit_end_rule_constants()
    _entry(tmp_path, "a_HPC", code)
    _entry(tmp_path, "b_HPC", code)
    assert (
        record_now(visits_of=["a_HPC", "b_HPC"], cache_dir=tmp_path)["visit_end_rules"]
        == code
    )
    _entry(tmp_path, "c_HPC", None)
    old = record_now(visits_of=["a_HPC", "c_HPC"], cache_dir=tmp_path)
    assert old["visit_end_rules"] is None
    note = rules_staleness(old, "the output")
    assert (
        "visit_end_rules.turned_around_angle_deg: not recorded, now 90.0 "
        "(visit_rules.TURNED_AROUND_ANGLE_DEG)" in note
    )
    _entry(tmp_path, "d_HPC", {**code, "turned_around_distance_cm": 1.0})
    mixed = record_now(visits_of=["a_HPC", "d_HPC"], cache_dir=tmp_path)
    assert "different visit-end rules" in mixed["visit_end_rules"]
    with pytest.raises(FileNotFoundError):
        record_now(visits_of=["missing_HPC"], cache_dir=tmp_path)


def test_the_pinned_runs_rules_are_copied_and_its_own_record_is_checked(
    tmp_path, monkeypatch
):
    """The record copies the pinned intervals run's rules from its manifest
    (a run id can be reused: the run is kept by id and by value), and the
    comparison adds the run's own check against the code."""
    from tests.support._swr_inventory_fixtures import (
        use_analysis_only_run,
        write_analysis_only_run,
    )

    run = write_analysis_only_run(tmp_path, {}, run_id="run_X")
    use_analysis_only_run(monkeypatch, run)
    stored = record_now()
    assert stored["intervals_run"] == "run_X"
    assert stored["intervals_rules"] == analysis_rules.intervals_run_settings()
    assert rules_staleness(stored, "the output") is None

    # the same run id made again with another excursion distance
    other = analysis_rules.intervals_run_rules("run_X")
    other["intervals_rules"]["visit_rules"]["excursion_distance_cm"] = 999.0
    write_analysis_only_run(tmp_path, {}, run_id="run_X", rules=other)
    note = rules_staleness(stored, "the output")
    assert note.startswith(
        "the output was made under other rules than the paper's: "
        "intervals_rules.visit_rules.excursion_distance_cm: 50.0, now 999.0 "
        "(visit_rules.EXCURSION_DISTANCE_CM); the analysis-only intervals run "
        "run_X was made under other rules than the code's: "
        "intervals_rules.visit_rules.excursion_distance_cm: 999.0, now 50.0"
    )
    assert note.endswith("; rerun it before citing")


def test_a_run_made_again_with_other_intervals_makes_the_record_stale(
    tmp_path, monkeypatch
):
    """The same run id and the same rule constants, one interval moved: the
    tables' labels are of the old interval, the exposure would be of the new."""
    from tests.support._swr_inventory_fixtures import (
        use_analysis_only_run,
        write_analysis_only_run,
    )

    epoch = "testrat20990101_02_r1_HPC"
    gap = {epoch: [(10.0, 11.0, "camera_gap")]}
    use_analysis_only_run(
        monkeypatch, write_analysis_only_run(tmp_path, gap, run_id="run_X")
    )
    stored = record_now(selects=False)
    write_analysis_only_run(tmp_path, gap, run_id="run_X")
    assert rules_staleness(stored, "the table", selects=False) is None

    moved = {epoch: [(20.0, 21.0, "camera_gap")]}
    write_analysis_only_run(tmp_path, moved, run_id="run_X")
    note = rules_staleness(stored, "the table", selects=False)
    assert "intervals_files: " in note and "intervals_rules" not in note
