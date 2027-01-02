"""The readings of the content maps, animal by animal, on stored values made
by hand, and their summaries."""

from __future__ import annotations

import numpy as np
import pytest

from continuum_swr_replay.analysis.replay_models.content.map_frame import (
    ROLE_ARM_CM,
    ROLES,
)
from continuum_swr_replay.analysis.replay_models.content.map_readings import (
    across_switch_per_animal,
    readings_per_animal,
    summarize_readings,
)
from continuum_swr_replay.analysis.replay_models.content.map_values import (
    ACROSS_SWITCH,
    ALL_VISITS,
    FIRST_VISIT_TITLES,
    REWARD_TITLES,
    SINCE_ARRIVAL,
    SINCE_SWITCH,
    UNTIL_LEAVING,
    UNTIL_SWITCH,
)

ANIMALS = ["a", "b"]
_STEPS = {
    "all_visits": ALL_VISITS, "since_arrival": SINCE_ARRIVAL, "until_leaving": UNTIL_LEAVING,
    "place": ALL_VISITS, "place_until_leaving": UNTIL_LEAVING,
    "until_patch_switch": UNTIL_SWITCH, "since_patch_switch": SINCE_SWITCH,
}  # fmt: skip
TITLES = {
    **{page: [title for *_, title in steps[1]] for page, steps in _STEPS.items()},
    **{page: list(FIRST_VISIT_TITLES) for page in (
        "first_visit", "first_visit_from_beside_well", "first_visit_from_beside_other")},
    "reward": list(REWARD_TITLES),
    "across_switch": [title for *_, title in ACROSS_SWITCH],
}  # fmt: skip


def _stores(n_segments=2):
    """Every page, its real column titles, with zeros: (titles, values
    (n_columns, 2 kinds, 2 animals, 9, n_segments), counts)."""

    def store():
        return {
            page: (
                titles,
                np.zeros((len(titles), 2, len(ANIMALS), 9, n_segments)),
                np.ones((len(titles), 2, len(ANIMALS)), int),
            )
            for page, titles in TITLES.items()
        }

    return {
        (f, w): store() for f in ("history", "strict") for w in ("epochs", "events")
    }


def _values(stores, page, title, frame="history", weighting="epochs"):
    """The values of one column: (2 kinds, 2 animals, 9, n_segments)."""
    return stores[frame, weighting][page][1][TITLES[page].index(title)]


def _row(table, reading, weighting="epochs"):
    rows = table[(table["reading"] == reading) & (table["weighting"] == weighting)]
    return rows.set_index("animal")["value"].to_dict(), rows["stated"].iloc[0]


def _summary(table, reading, weighting="epochs"):
    summary = summarize_readings(table)
    return summary[
        (summary["reading"] == reading) & (summary["weighting"] == weighting)
    ].iloc[0]


def test_a_reading_gives_each_animal_and_how_many_agree():
    stores = _stores()
    values = _values(stores, "all_visits", "all visits")
    trunks = [ROLES.index(r) for r in ("trunk_current", "trunk_left", "trunk_third")]
    values[0, 0, trunks] = -1.0  # a: No SWR below even on the trunk arms
    values[0, 1, trunks] = 0.5  # b: above
    # SWR, current arm: a's junction half above its well half, b's below
    values[1, 0, ROLES.index("leaf_current")] = [1.0, -1.0]
    values[1, 1, ROLES.index("leaf_current")] = [-0.5, 0.5]
    table = readings_per_animal(stores, ANIMALS)
    assert list(table.columns) == ["reading", "stated", "weighting", "animal", "value"]
    trunk = "all visits, No SWR: trunk arms below even"
    assert _row(table, trunk) == ({"a": -1.0, "b": 0.5}, "below")
    summary = _summary(table, trunk)
    assert (summary["mean"], summary["n_animals"], summary["n_agree"]) == (-0.25, 2, 1)
    halves = "all visits, SWR: current arm, junction half above well half"
    assert _row(table, halves) == ({"a": 2.0, "b": -1.0}, "above")
    # the other weighting's values are its own (all zero here): no sign
    assert _row(table, trunk, "events")[0] == {"a": 0.0, "b": 0.0}
    assert _summary(table, trunk, "events")["n_agree"] == 0


def test_a_reading_of_swr_minus_no_swr():
    """SWR over No SWR on the trunk arms: each animal's SWR value less its
    No SWR value, averaged over the three trunk arms."""
    stores = _stores()
    values = _values(stores, "all_visits", "all visits")
    values[1, 0, ROLES.index("trunk_current")] = 3.0  # a: SWR
    values[0, 0, ROLES.index("trunk_left")] = -3.0  # a: No SWR
    values[1, 1, ROLES.index("trunk_third")] = -1.5  # b: SWR
    table = readings_per_animal(stores, ANIMALS)
    values_by_animal, stated = _row(
        table, "all visits, SWR over No SWR: trunk arms above 1"
    )
    assert stated == "above"
    assert values_by_animal == pytest.approx({"a": 2.0, "b": -0.5})


def test_a_reading_in_the_strict_frame():
    """The near well of the patch next to the current well over its mirror,
    the near well of the patch next to the other well, on their well halves
    (segment 1 of 2), read from the strict frame only."""
    stores = _stores()
    values = _values(stores, "all_visits", "all visits", frame="strict")
    values[0, 0, ROLES.index("leaf_left_near"), 1] = 1.5
    values[0, 1, ROLES.index("leaf_third_near"), 1] = 0.5
    values[0, 0, ROLES.index("leaf_left_near"), 0] = 9.0  # the junction half: unread
    _values(stores, "all_visits", "all visits")[0, 0, ROLES.index("leaf_left_near")] = (
        9.0
    )
    table = readings_per_animal(stores, ANIMALS)
    reading = (
        "strict frame, all visits, No SWR: near well of the patch next to the "
        "current well above its mirror (well halves)"
    )
    assert _row(table, reading) == ({"a": 1.5, "b": -0.5}, "above")


def test_an_animal_without_a_value_is_not_counted():
    stores = _stores()
    values = _values(stores, "place", "all visits")
    values[0, 1] = np.nan  # b: no event
    values[0, 0, ROLES.index("leaf_current")] = 1.0
    table = readings_per_animal(stores, ANIMALS)
    reading = "place, No SWR: current arm above the same arm in another patch"
    values_by_animal, _ = _row(table, reading)
    assert values_by_animal["a"] == 1.0 and np.isnan(values_by_animal["b"])
    summary = _summary(table, reading)
    assert (summary["mean"], summary["n_animals"], summary["n_agree"]) == (1.0, 1, 1)


def test_a_missing_column_title_is_refused():
    stores = _stores()
    page = stores["history", "epochs"]["until_leaving"]
    stores["history", "epochs"]["until_leaving"] = (["a", "b", "c", "d"], *page[1:])
    with pytest.raises(ValueError, match="under 0.5 s"):
        readings_per_animal(stores, ANIMALS)


def _across(stores, title, weighting="epochs"):
    return _values(stores, "across_switch", title, "strict", weighting)


def test_across_a_switch_each_patch_is_read_over_the_third():
    stores = _stores()
    moved_to = [
        ROLES.index(r) for r in ("trunk_left", "leaf_left_near", "leaf_left_far")
    ]
    bottom = [ROLES.index(r) for r in ("trunk_current", "leaf_current", "leaf_sibling")]
    column = ACROSS_SWITCH[0][-1]
    # a: twice the content per cm on the patch moved to; b: twice on the
    # animal's own patch, at the bottom, and less than even on the patch moved
    # to (not even: rounding would decide the sign of a log2 ratio of 0)
    _across(stores, column)[0, 0, moved_to] = 1.0
    _across(stores, column)[0, 1, bottom] = 1.0
    _across(stores, column)[0, 1, moved_to] = -0.5
    table = across_switch_per_animal(stores, ANIMALS)
    assert list(table.columns) == [
        "column", "kind", "over the third patch", "stated", "weighting", "animal", "value",
    ]  # fmt: skip
    first = table[
        (table["column"] == column.replace("\n", " "))
        & (table["kind"] == "No SWR")
        & (table["weighting"] == "epochs")
    ]
    by_patch = first.groupby("over the third patch", sort=False)["value"].apply(list)
    # the third patch and the other two have the same drawn length; the values
    # are log2 ratios of weighted means, exact only to rounding
    assert list(by_patch.index) == [
        "patch moved to next", "the animal's patch (about to be left)",
    ]  # fmt: skip
    assert by_patch.iloc[0] == pytest.approx([1.0, -0.5])
    assert by_patch.iloc[1] == pytest.approx([0.0, 1.0])
    after = table[table["column"] == ACROSS_SWITCH[4][-1].replace("\n", " ")]
    assert after["over the third patch"].unique().tolist() == [
        "the animal's patch (moved to)", "patch just left",
    ]  # fmt: skip
    # 8 columns, 2 kinds, 2 patches, 2 weightings, 2 animals
    assert len(table) == 8 * 2 * 2 * 2 * 2
    summary = summarize_readings(table)
    row = summary[
        (summary["column"] == column.replace("\n", " "))
        & (summary["kind"] == "No SWR")
        & (summary["over the third patch"] == "patch moved to next")
        & (summary["weighting"] == "epochs")
    ].iloc[0]
    assert row["mean"] == pytest.approx(0.25)
    assert (row["n_animals"], row["n_agree"]) == (2, 1)


def test_a_patch_with_no_content_is_left_out_of_both_counts():
    """Animal b has no content on the third patch (log2 of 0 is -inf), so its
    patches over the third are inf: it is counted neither among the animals
    with a value nor among those above, and the mean is a's alone."""
    stores = _stores()
    third = [
        ROLES.index(r) for r in ("trunk_third", "leaf_third_near", "leaf_third_far")
    ]
    column = ACROSS_SWITCH[0][-1]
    _across(stores, column)[0, 0, ROLES.index("trunk_left")] = 1.0
    _across(stores, column)[0, 1, third] = -np.inf
    table = across_switch_per_animal(stores, ANIMALS)
    moved = table[
        (table["column"] == column.replace("\n", " "))
        & (table["kind"] == "No SWR")
        & (table["over the third patch"] == "patch moved to next")
        & (table["weighting"] == "epochs")
    ]["value"].tolist()
    # a: the trunk arm of the patch moved to at twice an even spread, its two
    # well arms at one; the third patch at one throughout
    trunk, leaf = (
        ROLE_ARM_CM[ROLES.index("trunk_left")],
        ROLE_ARM_CM[ROLES.index("leaf_left_near")],
    )
    assert moved[0] == pytest.approx(
        np.log2((2 * trunk + 2 * leaf) / (trunk + 2 * leaf))
    )
    assert np.isposinf(moved[1])
    row = summarize_readings(table).iloc[0]
    assert row["over the third patch"] == "patch moved to next"
    assert (row["mean"], row["n_animals"], row["n_agree"]) == (moved[0], 1, 1)
