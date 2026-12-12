"""The readers of the content runs (``content_runs``): each reads the rows of
the selected events only and refuses rows that do not cover them."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    select_analyzed_events,
)
from continuum_swr_replay.analysis.event_properties import content_runs
from tests.reported.events.test_events_summary_subset import _labeled


def test_content_bins_are_read_for_the_selected_events_only(tmp_path: Path):
    events = select_analyzed_events(_labeled())
    rows = []
    for event_id in [*events["event_id"], 100 + 5]:  # 105 is not selected
        rows += [{"event_id": event_id, "epoch_id": "e", "arm": 1}] * 2
    pd.DataFrame(rows).to_parquet(tmp_path / "e.parquet")

    bins = content_runs.content_along_arms_bins(
        events, [tmp_path / "e.parquet"], ["arm"]
    )

    assert set(bins["event_id"]) == set(events["event_id"])
    assert len(bins) == 2 * len(events)
    with pytest.raises(ValueError, match="do not cover"):
        content_runs.content_along_arms_bins(
            events.iloc[:-1].assign(
                event_id=lambda t: t["event_id"].where(t.index > 0, 999)
            ),
            [tmp_path / "e.parquet"],
            ["arm"],
        )


def test_the_content_mass_is_summed_over_the_selected_events(tmp_path):
    """Each event of the run has two rows on one place (weights 1 and 3, the
    animal 10 and 30 cm away); the unselected event's rows are not read, and
    the rows of an epoch, animal and kind are one row per place and side."""
    events = select_analyzed_events(_labeled())
    rows = [
        {
            "event_id": event_id,
            "epoch_id": "e",
            "arm": 1,
            "arm_length_cm": 50.0,
            "place_bin": 3,
            "n_place_bins": 26,
            "distance_to_well_cm": 40.0,
            "far": True,
            "weight": weight,
            "distance_to_animal_cm": distance,
        }
        for event_id in [*events["event_id"], 100 + 5]  # 105 is not selected
        for weight, distance in ((1.0, 10.0), (3.0, 30.0))
    ]
    pd.DataFrame(rows).to_parquet(tmp_path / "e.parquet")

    bins = content_runs.content_mass_along_arms(events, [tmp_path / "e.parquet"])

    n_events = events.groupby(["animal", "is_swr"]).size()
    by_kind = bins.set_index(["animal", "is_swr"])
    # one place and one side, so one row per animal and kind
    assert len(bins) == len(n_events)
    for key, n in n_events.items():
        assert by_kind.loc[key, "weight"] == 4.0 * n
        assert by_kind.loc[key, "distance_to_animal_cm"] == pytest.approx(25.0)
    with pytest.raises(ValueError, match="do not cover"):
        content_runs.content_mass_along_arms(
            events.iloc[:-1].assign(
                event_id=lambda t: t["event_id"].where(t.index > 0, 999)
            ),
            [tmp_path / "e.parquet"],
        )


def test_the_content_mass_run_is_read_once_for_the_selected_events(tmp_path):
    """Every event of the run has, on arm 2 (patch 2), 1 time bin at a remote
    well, 1 at its own well and 2 far off the wells. The selected events get
    shares 0.5, 0.25 and 0.25 (named apart from the table's own at_well), one
    well and one patch; the content by patch is one row per kind, animal and
    distance to the well; the unselected event is not read."""
    events = select_analyzed_events(_labeled()).assign(current_patch=1)
    rows = [
        {
            "event_id": event_id,
            "epoch_id": "e",
            "arm": 2,
            "arm_length_cm": 100.0,
            "place_bin": place_bin,
            "n_place_bins": 50,
            "distance_to_well_cm": d_well,
            "far": far,
            "weight": weight,
            "distance_to_animal_cm": 150.0 if far else 5.0,
        }
        for event_id in [*events["event_id"], 100 + 5]  # 105 is not selected
        for far, weight, d_well, place_bin in (
            (True, 1.0, 5.0, 0),
            (False, 1.0, 5.0, 0),
            (True, 2.0, 60.0, 30),
        )
    ]
    pd.DataFrame(rows).to_parquet(tmp_path / "e.parquet")

    tables = content_runs.content_mass_tables(events, [tmp_path / "e.parquet"])

    joined = tables["events"]
    assert joined["event_id"].tolist() == events["event_id"].tolist()
    assert (joined["content_at_well"] == 0.5).all()
    assert (joined["content_remote_well"] == 0.25).all()
    assert (joined["content_own_well"] == 0.25).all()
    # half of each event's content time is at arm 2's well: one well, one patch
    assert (joined["content_n_wells"] == 1).all()
    assert (joined["content_n_patches"] == 1).all()
    assert (joined["epoch_id"] == "e").all()
    along = content_runs.content_mass_along_arms(events, [tmp_path / "e.parquet"])
    pd.testing.assert_frame_equal(tables["along"], along)
    by_patch = tables["by_patch"]
    assert set(by_patch["current_patch"]) == {1}
    n = events.groupby(["animal", "is_swr"]).size()
    at_well = by_patch[by_patch["distance_to_well_cm"] == 5.0].set_index(
        ["animal", "is_swr"]
    )["weight"]
    assert (at_well == 2.0 * n).all()
    assert by_patch["weight"].sum() == 4.0 * len(events)
    with pytest.raises(ValueError, match="no current patch"):
        content_runs.content_mass_tables(
            events.assign(current_patch=np.nan), [tmp_path / "e.parquet"]
        )
    with pytest.raises(ValueError, match="no row"):
        content_runs.content_mass_tables(
            pd.concat([events, events.iloc[[0]].assign(event_id=999)]),
            [tmp_path / "e.parquet"],
        )


def test_each_selected_event_gets_where_its_content_starts_and_ends(tmp_path):
    """Every event's content is 5 cm from the animal at its first time bin and
    at a well 150 cm away at its last."""
    events = select_analyzed_events(_labeled())
    rows = [
        {
            "event_id": event_id,
            "epoch_id": "e",
            "time": time,
            "distance_to_animal_cm": d_animal,
            "distance_to_well_cm": d_well,
        }
        for event_id in [*events["event_id"], 100 + 5]  # 105 is not selected
        for time, d_animal, d_well in ((0.0, 5.0, 5.0), (0.002, 150.0, 4.0))
    ]
    pd.DataFrame(rows).to_parquet(tmp_path / "e.parquet")

    joined = content_runs.with_event_start_end(events, [tmp_path / "e.parquet"])

    assert len(joined) == len(events)
    assert joined["starts_near_animal"].all() and joined["ends_at_remote_well"].all()
    assert not joined["ends_near_animal"].any()
