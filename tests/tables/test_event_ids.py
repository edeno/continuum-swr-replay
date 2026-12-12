"""The ``event_id`` of a non-local event: a hash of its session and its first
sample's time, not of its label.

A label is the event's place in its epoch's numbering, so it changes when an
earlier event is added or removed (a changed event rule, a changed cohort). An
id made from it would then name another event, and a stale per-event output
would join every row to the wrong event. The first sample's time does not
change, and two events of one epoch never share it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.tables.event_ids import hash_event_id

# the decode's clock: timestamps near 1.6e9 s, 2 ms apart
GRID = 1.6e9 + 0.002 * np.arange(10_000)


def events(first_rows, *, animal="chimi", day=20200212, epoch="02_r1"):
    """One row per event, labeled 1..n in time order, with its first sample's time."""
    first_rows = np.sort(np.asarray(first_rows))
    return pd.DataFrame(
        {
            "animal": animal,
            "session_date": day,
            "epoch": epoch,
            "non_local_event": np.arange(1, first_rows.size + 1),
            "event_start_s": GRID[first_rows],
        }
    )


def event_ids(table: pd.DataFrame) -> np.ndarray:
    return hash_event_id(table, table["event_start_s"])


def label_hash(table: pd.DataFrame) -> np.ndarray:
    """The id before 2026-11-30: a hash of the session and the label."""
    keys = table[["animal", "session_date", "epoch", "non_local_event"]]
    return (pd.util.hash_pandas_object(keys, index=False) % (2**63)).to_numpy()


def test_removing_an_event_leaves_every_other_id_unchanged():
    before = events([10, 50, 90, 130, 170])
    after = events([10, 90, 130, 170])  # the second removed; later labels shift
    ids_before = pd.Series(event_ids(before), index=before["event_start_s"])
    ids_after = pd.Series(event_ids(after), index=after["event_start_s"])
    pd.testing.assert_series_equal(ids_after, ids_before.loc[ids_after.index])
    # a label-based id would hand the removed event's id to the next one
    assert label_hash(after)[1] == label_hash(before)[1]
    assert event_ids(after)[1] != event_ids(before)[1]


def test_two_epochs_never_share_an_id():
    rows = np.arange(5, 9_000, 37)
    tables = [
        events(rows, epoch="02_r1"),
        events(rows, epoch="04_r2"),
        events(rows, day=20200213),
        events(rows, animal="j16"),
    ]
    ids = np.concatenate([event_ids(t) for t in tables])
    assert np.unique(ids).size == ids.size


def test_new_ids_are_disjoint_from_the_label_ids():
    table = events(np.arange(5, 9_000, 7))
    assert not set(event_ids(table)) & set(label_hash(table))


def test_the_id_is_the_same_when_the_table_is_built_twice_or_reordered():
    table = events(np.arange(5, 9_000, 11))
    first = event_ids(table)
    np.testing.assert_array_equal(event_ids(table.copy()), first)
    shuffled = table.sample(frac=1.0, random_state=0)
    np.testing.assert_array_equal(
        event_ids(shuffled), pd.Series(first, index=table.index)[shuffled.index]
    )


def test_the_id_reads_the_exact_time_and_the_date_by_value():
    table = events([10, 20])
    nudged = table.assign(event_start_s=np.nextafter(table["event_start_s"], np.inf))
    assert not set(event_ids(nudged)) & set(event_ids(table))
    as_day = table.rename(columns={"session_date": "day"})
    np.testing.assert_array_equal(event_ids(as_day), event_ids(table))


def test_the_id_keeps_its_type_and_width():
    ids = event_ids(events(np.arange(5, 9_000, 13)))
    assert ids.dtype == np.uint64
    assert (ids < 2**63).all()


def test_a_missing_first_sample_is_refused():
    table = events([10, 20])
    table.loc[0, "event_start_s"] = np.nan
    with pytest.raises(ValueError, match="first sample"):
        event_ids(table)


def test_the_ids_are_the_ones_the_stored_tables_hold():
    """A change of what is hashed, or of how, renumbers every stored table."""
    assert event_ids(events([10, 50, 90])).tolist() == [
        5154896580437595444,
        3428019683457095470,
        6716377034646271756,
    ]
