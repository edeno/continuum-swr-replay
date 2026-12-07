"""Groups named on the panel in place of a legend: ``visualization.direct_labels``."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest
from matplotlib.colors import to_rgba

from continuum_swr_replay.visualization.direct_labels import (
    Group,
    broken,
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


def test_a_sample_mark_copies_its_lines_style_and_moves_with_its_label(two_lines):
    fig, ax, legend = two_lines
    labels = label_groups([ax], groups_of(legend), marks=True)
    marks = {
        str(line.get_gid()).split("|")[1]: line
        for line in ax.lines
        if str(line.get_gid()).endswith("|mark")
    }
    assert set(marks) == {"No SWR", "SWR", "dashed"}
    assert marks["dashed"].get_linestyle() == "--"
    assert marks["No SWR"].get_linewidth() == 2
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    for label in labels:
        mark = marks[label.get_text()].get_window_extent(renderer)
        text = label.get_window_extent(renderer)
        assert mark.x1 < text.x0  # before the name
        assert text.y0 < 0.5 * (mark.y0 + mark.y1) < text.y1  # at its height


def test_a_name_in_breaks_is_shown_on_two_lines(two_lines):
    fig, ax, legend = two_lines
    labels = label_groups([ax], groups_of(legend), breaks=("No SWR",))
    assert "No\nSWR" in [label.get_text() for label in labels]
    assert broken("SWR without a non-local event") == "SWR without a\nnon-local event"


def test_a_label_at_a_line_of_no_width_gets_a_solid_sample():
    fig, ax = plt.subplots()
    ax.stairs([1, 3, 2], [0, 1, 2, 3], color="#882255", lw=2)
    ax.plot([0, 3], [0, 3], color="#882255", lw=0)  # an invisible helper line
    label_groups([ax], [Group("No SWR", to_rgba("#882255"), "-")], marks=True)
    (mark,) = [line for line in ax.lines if str(line.get_gid()).endswith("|mark")]
    assert mark.get_linewidth() > 0 and mark.get_linestyle() == "-"
    plt.close(fig)
