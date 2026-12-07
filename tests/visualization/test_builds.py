"""A panel in steps, frame first: ``visualization.builds``."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from continuum_swr_replay.visualization.builds import build_steps
from continuum_swr_replay.visualization.direct_labels import groups_of, label_groups
from continuum_swr_replay.visualization.palettes import EVENT_KINDS
from continuum_swr_replay.visualization.presentation_style import darkened

NO_SWR, SWR = (color for _, color in EVENT_KINDS.values())


def test_the_frame_then_each_kind_thin_lines_first_then_the_rest():
    fig, (left, right) = plt.subplots(1, 2)
    zero = left.axhline(0, color="0.5")  # a reference mark: in the frame
    thin = left.plot([0, 1], [0, 1], color=NO_SWR, lw=0.5, alpha=0.4)[0]
    main = left.plot([0, 1], [0, 2], color=darkened(NO_SWR, 4.5), lw=2)[0]
    swr = right.plot([0, 1], [1, 0], color=SWR, lw=2)[0]
    mean = right.plot([0.5], [0.5], "k+")[0]
    steps = build_steps([left, right])
    assert [words for words, _ in steps] == [
        "The axes, their labels and reference marks, without data.",
        "No SWR events: each animal's line.",
        "No SWR events: the summary.",
        "SWR events.",
        "The rest of the data.",
    ]
    assert [artists for _, artists in steps][1:] == [[thin], [main], [swr], [mean]]
    assert all(zero not in artists for _, artists in steps)
    plt.close(fig)


def test_rows_go_top_to_bottom_and_a_single_group_has_two_steps():
    fig, (top, bottom) = plt.subplots(2, 1)
    top.set_ylabel("Top")
    bottom.set_ylabel("Bottom")
    bottom.plot([0, 1], [0, 1], color="k")
    top.plot([0, 1], [1, 0], color="k")
    fig.draw_without_rendering()
    words = [words for words, _ in build_steps([bottom, top], "rows")]
    assert words[1:] == ["Adds Top.", "Adds Bottom."]
    assert len(build_steps([bottom, top])) == 2
    plt.close(fig)


def test_a_direct_labels_sample_mark_comes_in_its_labels_step():
    fig, ax = plt.subplots()
    line = ax.plot([0, 1], [0, 1], color=SWR, lw=2, label="SWR")[0]
    label_groups([ax], groups_of(ax.legend()), marks=True)
    mark = next(a for a in ax.lines if str(a.get_gid()).endswith("|mark"))
    steps = build_steps([ax])
    assert all(mark not in artists for artists in [steps[0][1]])
    swr = next(artists for words, artists in steps if words == "SWR events.")
    assert line in swr and mark in swr
    plt.close(fig)


def test_named_rows_name_their_step_and_a_value_at_a_point_comes_with_the_data():
    fig, (top, rows) = plt.subplots(2, 1)
    top.set_ylabel("Top")
    top.plot([0, 1], [1, 0], color="k")
    rows.set_yticks([0, 1], ["Simulated", "Reported"])
    rows.barh([0, 1], [1, 2], color="k")
    ratio = rows.annotate("1.2×", (2, 1), xytext=(2, 0), textcoords="offset points")
    note = rows.text(0.5, 0.5, "note", transform=rows.transAxes)
    fig.draw_without_rendering()
    steps = build_steps([top, rows], "rows")
    assert steps[2][0] == "Adds the rows Simulated, Reported."
    assert ratio in steps[2][1] and all(note not in a for _, a in steps)
    plt.close(fig)
