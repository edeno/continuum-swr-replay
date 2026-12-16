"""The readings of the content maps, animal by animal, on stored values made
by hand."""

from __future__ import annotations

import numpy as np
import pytest

from continuum_swr_replay.analysis.replay_models.content.map_frame import ROLES
from continuum_swr_replay.analysis.replay_models.content.map_readings import (
    across_switch_per_animal,
    readings_per_animal,
)

ANIMALS = ["a", "b"]
PAGES = (
    "all_visits", "since_arrival", "until_leaving", "place", "place_until_leaving",
    "until_patch_switch", "since_patch_switch", "first_visit",
    "first_visit_from_beside_well", "first_visit_from_beside_other", "across_switch", "reward",
)  # fmt: skip


def _stores(n_columns=8, n_segments=2):
    """Every page with zeros: (titles, values (n_columns, 2 kinds, 2 animals,
    9, n_segments), counts)."""

    def store():
        return {
            page: (
                [f"column {c}" for c in range(n_columns)],
                np.zeros((n_columns, 2, len(ANIMALS), 9, n_segments)),
                np.ones((n_columns, 2, len(ANIMALS)), int),
            )
            for page in PAGES
        }

    return {
        (f, w): store() for f in ("history", "strict") for w in ("epochs", "events")
    }


def test_a_reading_gives_each_animal_and_how_many_agree():
    stores = _stores()
    values = stores["history", "epochs"]["all_visits"][1]
    trunks = [ROLES.index(r) for r in ("trunk_current", "trunk_left", "trunk_third")]
    values[0, 0, 0, trunks] = -1.0  # a: No SWR below even on the trunk arms
    values[0, 0, 1, trunks] = 0.5  # b: above
    # SWR, current arm: a's junction half above its well half, b's below
    values[0, 1, 0, ROLES.index("leaf_current")] = [1.0, -1.0]
    values[0, 1, 1, ROLES.index("leaf_current")] = [-0.5, 0.5]
    table = readings_per_animal(stores, ANIMALS)
    rows = table.set_index(["reading", "weighting"])
    below = rows.loc[("all visits, No SWR: trunk arms below even", "epochs")]
    assert (below["a"], below["b"], below["mean"]) == (-1.0, 0.5, -0.25)
    assert below["stated"] == "below" and below["agree"] == "1 of 2"
    halves = rows.loc[
        ("all visits, SWR: current arm, junction half above well half", "epochs")
    ]
    assert (halves["a"], halves["b"], halves["agree"]) == (2.0, -1.0, "1 of 2")
    # the other weighting's values are its own (all zero here): no sign
    other = rows.loc[("all visits, No SWR: trunk arms below even", "events")]
    assert (other["a"], other["agree"]) == (0.0, "0 of 2")
    assert set(table["weighting"]) == {"epochs", "events"}


def test_an_animal_without_a_value_is_not_counted():
    stores = _stores()
    stores["history", "epochs"]["place"][1][0, 0, 1] = np.nan  # b: no event
    stores["history", "epochs"]["place"][1][0, 0, 0, ROLES.index("leaf_current")] = 1.0
    with np.errstate(all="ignore"):
        table = readings_per_animal(stores, ANIMALS)
    row = table.set_index(["reading", "weighting"]).loc[
        ("place, No SWR: current arm above the same arm in another patch", "epochs")
    ]
    assert row["a"] == 1.0 and np.isnan(row["b"]) and row["agree"] == "1 of 1"


def test_across_a_switch_each_patch_is_read_over_the_third():
    stores = _stores()
    values = stores["strict", "epochs"]["across_switch"][1]
    moved_to = [
        ROLES.index(r) for r in ("trunk_left", "leaf_left_near", "leaf_left_far")
    ]
    values[0, 0, 0, moved_to] = 1.0  # a: twice the content per cm on the patch moved to
    table = across_switch_per_animal(stores)
    first = table[(table["column"] == "column 0") & (table["kind"] == "No SWR")]
    assert first["over the third patch"].tolist() == [
        "patch moved to next",
        "the animal's patch (about to be left)",
    ]
    # the third patch and the patch moved to have the same drawn length
    assert first["epochs"].tolist() == ["+1.00 +0.00", "+0.00 +0.00"]
    assert first["epochs: above"].tolist() == ["1 of 2", "0 of 2"]
    after = table[table["column"] == "column 4"]["over the third patch"].tolist()
    assert after[:2] == ["the animal's patch (moved to)", "patch just left"]
    assert len(table) == 8 * 2 * 2
    assert first["events"].tolist() == ["+0.00 +0.00"] * 2
    assert pytest.approx(0.5) == float(first["epochs: mean"].iloc[0])
