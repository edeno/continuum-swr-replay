"""The values of the content maps: the two weightings of the animals' shares,
the mean of the animals with an event and its flag, the reference of the same
arm in another patch, and the pages' order."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models.content.map_frame import ROLES
from continuum_swr_replay.analysis.replay_models.content.map_values import (
    against_even,
    against_same_arm,
    animals_in_cell,
    content_map_pages,
    content_shares,
    map_events,
)
from tests.support._content_map_events import (
    ARMS_AT_WELL_0,
    ARMS_AT_WELL_2,
    four_events,
    frame_events,
)


def _events(animals, epochs) -> pd.DataFrame:
    return pd.DataFrame({"animal": animals, "epoch_id": epochs})


def _one_place(n_events, role, segment, n_segments=2):
    """Each event's content time, 1, all in one segment of one role."""
    content = np.zeros((n_events, 9, n_segments), dtype=np.float32)
    content[:, role, segment] = 1
    return content


def test_each_epoch_counts_the_same_or_each_event_does():
    # one animal: an epoch of one event with its content in segment 0, an
    # epoch of three events with theirs in segment 1
    events = _events(["a"] * 4, ["e1", "e2", "e2", "e2"])
    content = np.concatenate([_one_place(1, 0, 0), _one_place(3, 0, 1)])
    rows = np.ones(4, bool)
    by_epoch, counts = content_shares(events, content, rows, "epochs")
    pooled, _ = content_shares(events, content, rows, "events")
    assert counts == {"a": 4}
    np.testing.assert_allclose(by_epoch["a"][0], [0.5, 0.5])
    np.testing.assert_allclose(pooled["a"][0], [0.25, 0.75])
    # against even, the two segments of one arm have the same even share:
    # their difference is the log ratio of the shares
    epochs = against_even(events, content, rows, "epochs", ["a"])
    events_pooled = against_even(events, content, rows, "events", ["a"])
    assert epochs.log[0, 1] - epochs.log[0, 0] == pytest.approx(0.0)
    assert events_pooled.log[0, 1] - events_pooled.log[0, 0] == pytest.approx(
        np.log2(3)
    )
    with pytest.raises(ValueError, match="weighting"):
        content_shares(events, content, rows, "animals")


def test_a_mean_over_fewer_than_all_animals_is_flagged():
    events = _events(["a", "a", "b"], ["e1", "e1", "e2"])
    content = np.concatenate([_one_place(2, 1, 0), _one_place(1, 4, 1)])
    cell = against_even(
        events, content, np.array([True, True, False]), "epochs", ["a", "b"]
    )
    assert cell.counts.tolist() == [2, 0]
    assert animals_in_cell(cell) == 1
    assert np.isnan(cell.by_animal[1]).all()  # the animal with no event
    np.testing.assert_array_equal(cell.log, cell.by_animal[0])  # the mean is a's
    both = against_even(events, content, np.ones(3, bool), "epochs", ["a", "b"])
    assert animals_in_cell(both) == 2
    # with no event at all, every value is missing
    none = against_even(events, content, np.zeros(3, bool), "epochs", ["a", "b"])
    assert np.isnan(none.log).all() and animals_in_cell(none) == 0


def test_content_on_an_arm_is_read_against_the_same_arm_in_another_patch():
    """Event 1 at well 0 has all its content on its own arm (arm 0, role
    leaf_current); event 2 at well 2 has half of its content on arm 0, in the
    patch just left (role leaf_left_far), and half on its own arm (arm 2).
    Arm 0's share in the role is 1, in another patch's role 1/2: log2 2 = 1.
    Arm 2 has no content in another patch's role (in event 1): no ratio, so
    the role's value is arm 0's."""
    arms = [ARMS_AT_WELL_0, ARMS_AT_WELL_2]
    events = frame_events(arms, [0, 2], [3, 1], False)
    coarse = np.zeros((2, 9, 1))
    coarse[0, 1, 0] = 1.0
    coarse[1, 5, 0] = coarse[1, 1, 0] = 0.5
    data = map_events(events, coarse, np.zeros((2, 2)))
    for weighting in ("epochs", "events"):
        cell = against_same_arm(
            data, coarse, np.asarray(arms), np.ones(2, bool), weighting
        )
        assert cell.log[ROLES.index("leaf_current"), 0] == pytest.approx(1.0)
        assert cell.counts.tolist() == [2]


def test_the_pages_come_in_the_order_of_figure_5():
    """A tiny set of events gives every page, in both frames, the pages
    about history once per side in the strict frame."""
    data = four_events()
    history = content_map_pages(data, "history", "epochs")
    names = [page.name for page in history]
    assert names == [
        "all_visits", "since_arrival", "until_leaving", "place", "place_until_leaving",
        "recent_visits", "until_patch_switch", "since_patch_switch", "first_visit",
        "across_switch", "reward",
    ]  # fmt: skip
    strict = content_map_pages(data, "strict", "events")
    assert [page.name for page in strict][5:9] == [
        "recent_visits_from_beside_well", "until_patch_switch_from_beside_well",
        "since_patch_switch_from_beside_well", "first_visit_from_beside_well",
    ]  # fmt: skip
    # all visits: each kind's content is on its own arm's segment 3 of 20
    all_visits = history[0].columns[0]
    for swr in (False, True):
        finite = np.isfinite(all_visits[swr].log)
        assert finite.sum() == 1 and finite[1, 3] and all_visits[swr].log[1, 3] > 0
        assert all_visits[swr].counts.tolist() == [2]
