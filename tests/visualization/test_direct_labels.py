"""Groups named on the panel in place of a legend: ``visualization.direct_labels``."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from continuum_swr_replay.visualization.direct_labels import (
    groups_of,
    label_groups,
)


@pytest.fixture
def two_lines():
    fig, ax = plt.subplots(figsize=(3, 2))
    ax.plot([0, 1, 2], [0, 1, 4], color="#882255", lw=2, label="No SWR (n = 10 events)")
    ax.plot([0, 1, 2], [0, 1, 4.2], color="#882255", lw=0.5, alpha=0.4)
    ax.plot([0, 1, 2], [1, 2, 3.8], color="#D55E00", lw=2, label="SWR (n = 20 events)")
    ax.plot([0, 1, 2], [1, 1, 1], color="0.2", ls="--", label="dashed")
    legend = ax.legend()
    yield fig, ax, legend
    plt.close(fig)


def test_a_legends_entries_are_groups_without_their_counts(two_lines):
    _, _, legend = two_lines
    groups = groups_of(legend)
    assert [g.name for g in groups] == ["No SWR", "SWR", "dashed"]
    assert groups[2].color is None  # a neutral line: told by its style


def test_each_group_is_named_at_its_main_lines_end_and_apart(two_lines):
    fig, ax, legend = two_lines
    labels = label_groups([ax], groups_of(legend))
    by_name = {label.get_text(): label for label in labels}
    assert set(by_name) == {"No SWR", "SWR", "dashed"}
    assert by_name["No SWR"].xy == (1.0, 4.0)  # the thick line, not the thin
    assert by_name["dashed"].xy == (1.0, 1.0)
    fig.draw_without_rendering()
    boxes = sorted(
        (label.get_window_extent() for label in labels), key=lambda box: -box.y0
    )
    for upper, lower in zip(boxes, boxes[1:], strict=False):
        assert lower.y1 < upper.y0  # pushed apart down the edge


def test_a_group_named_on_an_axis_is_not_labeled(two_lines):
    fig, ax, legend = two_lines
    ax.set_xticks([0, 2], ["No SWR", "SWR"])
    labels = label_groups([ax], groups_of(legend))
    assert [label.get_text() for label in labels] == ["dashed"]
