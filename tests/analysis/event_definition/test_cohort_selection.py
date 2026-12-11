"""Tests for the stop-interval helpers of ``cohort_selection``."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    events_in_stops,
    output_staleness,
)

# ---------------------------------------------------------------------------
# events_in_stops
# ---------------------------------------------------------------------------


def _two_stops() -> pd.DataFrame:
    """Two disjoint stops, deliberately given out of chronological order."""
    return pd.DataFrame(
        {
            "stop_id": ["s1", "s0"],
            "stop_start": [30.0, 10.0],
            "stop_end": [31.0, 12.0],
        }
    )


def test_events_in_stops_marks_the_samples_inside_a_stop():
    times = np.array([9.0, 10.5, 12.5, 30.5, 40.0])

    mask = events_in_stops(times, _two_stops())

    np.testing.assert_array_equal(mask, [False, True, False, True, False])


def test_events_in_stops_includes_both_edges():
    times = np.array([9.999, 10.0, 11.0, 12.0, 12.001])

    mask = events_in_stops(times, _two_stops())

    np.testing.assert_array_equal(mask, [False, True, True, True, False])


def test_events_in_stops_with_no_stops_marks_nothing():
    stops = pd.DataFrame({"stop_start": [], "stop_end": []})

    mask = events_in_stops(np.array([1.0, 2.0, 3.0]), stops)

    assert mask.dtype == bool
    np.testing.assert_array_equal(mask, [False, False, False])


def test_events_in_stops_rejects_overlapping_stops():
    stops = pd.DataFrame({"stop_start": [10.0, 11.0], "stop_end": [12.0, 13.0]})

    with pytest.raises(ValueError, match="overlap"):
        events_in_stops(np.array([10.5]), stops)


def test_events_in_stops_rejects_an_inverted_stop():
    stops = pd.DataFrame({"stop_start": [10.0], "stop_end": [9.0]})

    with pytest.raises(ValueError, match="stop_end >= stop_start"):
        events_in_stops(np.array([10.5]), stops)


def test_events_in_stops_raises_without_the_bound_columns():
    stops = pd.DataFrame({"start_time": [10.0], "end_time": [12.0]})

    with pytest.raises(ValueError, match="stop_start"):
        events_in_stops(np.array([10.5]), stops)


def test_events_in_stops_agrees_with_the_naive_any_interval_test():
    rng = np.random.default_rng(0)
    starts = np.cumsum(rng.uniform(0.5, 2.0, size=40))
    stops = pd.DataFrame(
        {"stop_start": starts, "stop_end": starts + rng.uniform(0.05, 0.4, size=40)}
    )
    times = rng.uniform(0.0, starts[-1] + 1.0, size=500)

    mask = events_in_stops(times, stops)

    naive = np.array(
        [
            bool(
                (
                    (stops["stop_start"].to_numpy() <= t)
                    & (t <= stops["stop_end"].to_numpy())
                ).any()
            )
            for t in times
        ]
    )
    np.testing.assert_array_equal(mask, naive)


def test_events_in_stops_keys_on_the_onset_only():
    # The second event begins inside the first stop and ends after it; the
    # third begins outside every stop.
    event_starts = np.array([11.0, 11.9, 20.0])

    keep = events_in_stops(event_starts, _two_stops())

    np.testing.assert_array_equal(keep, [True, True, False])


CURRENT = "a" * 64


def _manifest_folder(tmp_path, manifest: dict):
    folder = tmp_path / "out"
    folder.mkdir()
    (folder / "manifest.json").write_text(json.dumps(manifest))
    return folder


def test_output_staleness_composes_the_rules_in_one_order(tmp_path):
    """The event table first, then the subset (or, given epochs, the time mask)."""
    from continuum_swr_replay.analysis.event_definition.cohort_selection import (
        analyzed_subset,
    )

    current = {"event_table": {"path": "x", "sha256": CURRENT}}
    fresh = _manifest_folder(tmp_path, {**current, "subset": analyzed_subset()})
    assert output_staleness(fresh, event_table_sha256=CURRENT) is None

    (tmp_path / "other").mkdir()
    other = tmp_path / "other"
    (other / "manifest.json").write_text(
        json.dumps({"event_table": {"sha256": "b" * 64}})
    )
    reason = output_staleness(other, event_table_sha256=CURRENT)
    assert "made from another event table" in reason
    # without the event table, the subset is the first reason; it can be left out
    assert "not made over the analyzed events" in output_staleness(other)
    assert output_staleness(other, subset=False) is None


def _table(path, visit_end=None):
    import pandas as pd

    from continuum_swr_replay.analysis.event_definition.analysis_rules import (
        analysis_rules,
    )
    from continuum_swr_replay.analysis.event_definition.cohort_selection import (
        stamp_table_rules,
    )
    from continuum_swr_replay.tables.io import write_table

    frame = pd.DataFrame({"a": [1]})
    if visit_end is not None:
        stamp_table_rules(frame, analysis_rules(selects=False, visit_end=visit_end))
    return write_table(frame, path)


def test_a_table_built_under_other_rules_reads_stale(tmp_path, monkeypatch):
    """The present tables (no record) were made before the rules were
    recorded; a table recording the last nose poke reads stale under the
    final beam break, its note naming the leaf and its constant."""
    from continuum_swr_replay import session_cache
    from continuum_swr_replay.analysis.event_definition.cohort_selection import (
        analyzed_subset,
        table_staleness,
    )

    present = _table(tmp_path / "present.parquet")
    nose = _table(tmp_path / "nose.parquet", "last_nose_poke")
    assert session_cache.VISIT_END == "last_nose_poke"
    assert table_staleness(nose) == []
    (note,) = table_staleness(present)
    assert note.endswith(
        "present.parquet was made before the rules were recorded; rebuild the "
        "tables before citing"
    )
    folder = _manifest_folder(
        tmp_path,
        {"event_table": {"path": "x", "sha256": CURRENT}, "subset": analyzed_subset()},
    )
    assert (
        output_staleness(folder, event_table_sha256=CURRENT, event_table=nose) is None
    )
    assert (
        output_staleness(folder, event_table_sha256=CURRENT, event_table=present)
        == table_staleness(present)[0]
    )

    monkeypatch.setattr(session_cache, "VISIT_END", "final_beam_break")
    (note,) = table_staleness(nose)
    assert note.endswith(
        "nose.parquet was made under other rules than the paper's: visit_end: "
        "'last_nose_poke', now 'final_beam_break' (session_cache.VISIT_END); "
        "rebuild the tables before citing"
    )


def test_shards_built_under_different_rules_are_refused():
    import pandas as pd
    import pytest

    from continuum_swr_replay.analysis.event_definition.analysis_rules import (
        analysis_rules,
    )
    from continuum_swr_replay.analysis.event_definition.cohort_selection import (
        stamp_table_rules,
    )
    from continuum_swr_replay.analysis.event_tables.table_runner import (
        shards_rules,
    )

    nose = stamp_table_rules(pd.DataFrame(), analysis_rules(selects=False))
    beam = stamp_table_rules(
        pd.DataFrame(), analysis_rules(selects=False, visit_end="final_beam_break")
    )
    assert shards_rules([{"stop_table": nose}])["visit_end"] == "last_nose_poke"
    with pytest.raises(ValueError, match="visit_end: 'final_beam_break', now"):
        shards_rules([{"stop_table": nose}, {"stop_table": beam}])
    with pytest.raises(ValueError, match="made before the rules were recorded"):
        shards_rules([{"stop_table": nose}, {"stop_table": pd.DataFrame()}])
