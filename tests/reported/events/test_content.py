"""The events summary's builder ``reported/events/content.py``: where the events' content sits on the track.

Each test calls one builder function on a hand-made input whose statistics all
differ, so a value filed under a neighboring key (the other class, the other
bound, the other detector) fails.
"""

from __future__ import annotations

import pandas as pd
import pytest

from continuum_swr_replay.reported.events import (
    content,
)
from tests.support._events_values import (
    _by_key,
    _numbers,
)


def test_content_occupancy_values_name_each_group_and_place():
    # Remote: over 20 cm from the animal; at a well: under 20 cm from one.
    # The track: a leaf arm (0) and a trunk arm (6), each of 25 2-cm place bins.
    def rows(animal, epoch, is_swr, d_animal, d_well, arm=0):
        return pd.DataFrame(
            {
                "event_id": 0,
                "animal": animal,
                "epoch_id": epoch,
                "is_swr": is_swr,
                "distance_to_animal_cm": d_animal,
                "distance_to_well_cm": d_well,
                "arm": arm,
                "arm_length_cm": 48.0,
                "n_place_bins": 25,
            }
        )

    bins = pd.concat(
        [
            # a, no SWR: e1 a remote well; e2 its own well and a remote path:
            # epoch shares remote well 1, 0; own well 0, 0.5; remote path 0, 0.5.
            rows("a", "e1", False, [100.0], [5.0]),
            rows("a", "e2", False, [5.0, 100.0], [5.0, 50.0]),
            # a, SWR: a remote path. b, no SWR: a remote well; b, SWR: near the
            # animal off the wells.
            rows("a", "e1", True, [100.0], [50.0], arm=6),
            rows("b", "e3", False, [100.0], [5.0]),
            rows("b", "e3", True, [5.0], [50.0], arm=6),
        ],
        ignore_index=True,
    )
    values = content.content_occupancy_values(bins, "s")
    shown = {
        value.key: value.figures
        for value in values
        if value.figures and "_ci_" not in value.key and "difference" not in value.key
    }
    assert shown == {
        "occupancy_epochs": ("3f",),
        "non_swr_content_at_well_fraction": ("3f",),
        "swr_content_at_well_fraction": ("3f",),
        "animals_non_swr_more_at_well": ("3f",),
        "even_content_at_well_fraction": ("3f",),
        # the wells by the animal's side: the supplement's panel c
        "non_swr_content_remote_well_fraction": ("S3c",),
        "non_swr_content_own_well_fraction": ("S3c",),
        "swr_content_remote_well_fraction": ("S3c",),
        "swr_content_own_well_fraction": ("S3c",),
    }
    # each of the three shares at a well has its interval and its difference
    extra = {
        key: value
        for key, value in _by_key(values).items()
        if "_ci_" in key or key.endswith("_difference")
    }
    assert len(extra) == 3 * (2 * 2 + 3)
    # the difference is of an epoch's two shares: only a's e1 has both kinds
    # (no SWR all at a remote well, SWR none)
    assert extra["content_remote_well_fraction_difference"].value == pytest.approx(1.0)
    assert extra["content_at_well_fraction_difference"].figures == ("3f",)
    assert extra["non_swr_content_remote_well_fraction_ci_low"].figures == ("S3c",)
    low, high = (
        extra[f"non_swr_content_remote_well_fraction_ci_{b}"].value
        for b in ("low", "high")
    )
    assert 0.0 <= low <= 0.75 <= high <= 1.0
    values = [value for value in values if value.key not in extra]
    assert _numbers(values) == {
        "occupancy_epochs": 3,
        # no SWR: a (0.5, 0.25, 0.25, 0), b (1, 0, 0, 0); the animals' mean
        "non_swr_content_remote_well_fraction": pytest.approx(0.75),
        "non_swr_content_own_well_fraction": pytest.approx(0.125),
        "non_swr_content_at_well_fraction": pytest.approx(0.875),
        "non_swr_content_remote_path_fraction": pytest.approx(0.125),
        "non_swr_content_near_off_fraction": pytest.approx(0.0),
        # SWR: a on a remote path, b near the animal off the wells
        "swr_content_remote_well_fraction": pytest.approx(0.0),
        "swr_content_own_well_fraction": pytest.approx(0.0),
        "swr_content_at_well_fraction": pytest.approx(0.0),
        "swr_content_remote_path_fraction": pytest.approx(0.5),
        "swr_content_near_off_fraction": pytest.approx(0.5),
        "animals_non_swr_more_at_well": 2,
        # 20 cm of the 50 cm leaf arm, of each animal's 100 cm track
        "even_content_at_well_fraction": pytest.approx(0.2),
        # the 50 cm arms the place bins cover (48 cm between 25 bin centers)
        "arm_length_mean_cm": pytest.approx(50.0),
    }


def test_content_zone_values_read_each_zone_against_even():
    # Nine arms of 13 1-cm place bins (13 segments of 1 cm): a 117 cm track.
    # Both kinds, every epoch: one bin at segments 0, 6 and 12 of arms 0 (a
    # leaf) and 6 (a trunk), so every zone has content. Then SWR: one bin at
    # the center end of each trunk arm (9 bins); non-SWR: one at the well end
    # of each leaf arm (12 bins).
    def rows(animal, epoch, is_swr, arms, place_bin):
        return pd.DataFrame(
            {
                "event_id": 0, "animal": animal, "epoch_id": epoch,
                "is_swr": is_swr, "arm": arms, "place_bin": place_bin,
                "n_place_bins": 13, "arm_length_cm": 12.0,
            }
        )  # fmt: skip

    background = ([0, 0, 0, 6, 6, 6], [0, 6, 12, 0, 6, 12])
    bins = pd.concat(
        [
            part
            for animal, epoch in (("a", "e1"), ("a", "e2"), ("b", "e3"))
            for part in (
                rows(animal, epoch, True, *background),
                rows(animal, epoch, False, *background),
                rows(animal, epoch, True, [6, 7, 8], 0),
                rows(animal, epoch, False, [0, 1, 2, 3, 4, 5], 12),
            )
        ],
        ignore_index=True,
    )
    values = _by_key(content.content_zone_values(bins, "s"))
    # the center zone: 2 segments of the 3 trunk arms, 6 of 117 cm; SWR 4 of
    # its 9 bins there, non-SWR 1 of 12
    assert values["content_zone_center_swr"].value == pytest.approx(4 / 9 * 117 / 6)
    assert values["content_zone_center_non_swr"].value == pytest.approx(
        1 / 12 * 117 / 6
    )
    assert values["content_zone_center_ratio"].value == pytest.approx(16 / 3)
    assert values["content_zone_center_ratio_animals_in_direction"].value == 2
    # the well ends: 2 segments of the 6 leaf arms, 12 of 117 cm
    assert values["content_zone_well_end_non_swr"].value == pytest.approx(
        7 / 12 * 117 / 12
    )
    assert values["content_zone_well_end_swr"].value == pytest.approx(1 / 9 * 117 / 12)
    assert values["content_zone_well_end_non_swr_animals_in_direction"].value == 2
    assert values["content_zone_junction_swr"].figures == ("3e", "3f")
    assert values["content_zone_junction_swr"].questions == ("2d.1",)
    assert len(values) == 7 * 3 * 5
