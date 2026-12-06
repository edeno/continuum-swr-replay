"""The checks a paper figure passes: Cell Press's limits and the placement of
its texts and panels."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from continuum_swr_replay.visualization.publication_style import (
    check_journal_limits,
)


def _figure(width_in: float = 3.0, fontsize: float = 7.0, linewidth: float = 1.0):
    fig, ax = plt.subplots(figsize=(width_in, 2.0), layout="none")
    ax.plot([0, 1], [0, 1], linewidth=linewidth)
    ax.set_xlabel("Time (s)", fontsize=fontsize)
    ax.tick_params(labelsize=6)
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
    return fig


def test_a_figure_within_the_limits_passes():
    fig = _figure()
    check_journal_limits(fig)
    plt.close(fig)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"width_in": 10.0}, "saved size"),
        ({"fontsize": 5.0}, "is 5 pt"),
        ({"fontsize": 9.0}, "is 9 pt"),
        ({"linewidth": 0.3}, "0.3 pt wide"),
        ({"linewidth": 2.0}, "2 pt wide"),
    ],
)
def test_a_figure_outside_a_limit_is_refused(change, message):
    fig = _figure(**change)
    with pytest.raises(ValueError, match=message):
        check_journal_limits(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Placement: no text over another, no panel into another
# ---------------------------------------------------------------------------


def _texts(gaps):
    return {frozenset((gap.first.get_text(), gap.second.get_text())) for gap in gaps}


def test_crowded_texts_names_the_texts_that_run_into_each_other():
    from continuum_swr_replay.visualization.publication_style import crowded_texts

    fig, ax = plt.subplots(figsize=(3, 2), layout="none")
    ax.axis("off")
    ax.text(0.50, 0.5, "first", ha="left")
    ax.text(0.53, 0.5, "second", ha="left")
    ax.text(0.05, 0.9, "apart")
    assert _texts(crowded_texts(fig)) == {frozenset({"first", "second"})}
    plt.close(fig)


def test_an_empty_line_of_a_text_is_no_rectangle():
    """A label with an empty line ("one\\n\\ntwo") has a line of zero width,
    which draws nothing: it is measured against no text (it gave a rectangle
    with no sides, and a division by zero), and the label's other lines are."""
    import warnings

    from continuum_swr_replay.visualization.publication_style import crowded_texts

    fig, ax = plt.subplots(figsize=(3, 2), layout="none")
    ax.axis("off")
    ax.text(0.50, 0.5, "one\n\ntwo", ha="left")
    ax.text(0.53, 0.5, "second", ha="left")
    ax.text(0.05, 0.9, "apart")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gaps = crowded_texts(fig)
    assert _texts(gaps) == {frozenset({"one\n\ntwo", "second"})}
    plt.close(fig)


def test_slanted_labels_that_do_not_touch_are_not_overlapping():
    """Two slanted tick labels side by side: their upright bounding boxes
    overlap, the texts do not. Slanted the other way into each other, they do."""
    from continuum_swr_replay.visualization.publication_style import crowded_texts

    # Sizes given here, not left to the defaults another test may have set: the
    # ticks are 0.45 in apart and the labels 9 pt.
    fig = plt.figure(figsize=(1.5, 2), dpi=100, layout="none")
    ax = fig.add_axes([0.3, 0.5, 0.6, 0.4])
    ax.set_yticks([])
    ax.set_xlim(-0.5, 1.5)
    ax.set_xticks(
        [0, 1], ["Continuous", "Fragmented"], rotation=30, ha="right", fontsize=9
    )
    fig.draw_without_rendering()
    first, second = (label.get_window_extent() for label in ax.get_xticklabels())
    assert first.overlaps(second)
    assert crowded_texts(fig) == []

    ax.get_xticklabels()[1].set_rotation(-30)
    assert _texts(crowded_texts(fig)) == {frozenset({"Continuous", "Fragmented"})}
    plt.close(fig)


def test_a_tick_label_outside_the_view_is_not_drawn_so_cannot_overlap():
    from continuum_swr_replay.visualization.publication_style import (
        crowded_texts,
        drawn_texts,
    )

    fig, ax = plt.subplots(figsize=(3, 2), layout="none")
    ax.set_yticks([])
    ax.set_xticks([0, 1, 5], ["zero", "one", "five"])
    ax.set_xlim(0, 1)
    # a text right on the last drawn label, wherever the defaults put it
    fig.draw_without_rendering()
    on_one = ax.get_xticklabels()[1].get_window_extent()
    ax.text(on_one.x0, on_one.y0, "here", transform=None, ha="left", va="bottom")
    assert {text.get_text() for text in drawn_texts(fig)} == {"zero", "one", "here"}
    assert _texts(crowded_texts(fig)) == {frozenset({"one", "here"})}
    plt.close(fig)


def test_check_placement_names_overlapping_texts_and_panels():
    from continuum_swr_replay.visualization.publication_style import check_placement

    fig = plt.figure(figsize=(4, 2), layout="none")
    left = fig.add_axes([0.10, 0.2, 0.30, 0.6])
    right = fig.add_axes([0.60, 0.2, 0.30, 0.6])
    check_placement(fig, {"a": [left], "b": [right]})  # nothing meets

    right.set_ylabel("a label that is drawn\nwell into the panel before it", x=0)
    right.yaxis.set_label_coords(-1.2, 0.5)
    with pytest.raises(ValueError, match="panels a and b"):
        check_placement(fig, {"a": [left], "b": [right]})
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3, 2), layout="none")
    ax.axis("off")
    ax.text(0.5, 0.5, "first", ha="left")
    ax.text(0.53, 0.5, "second", ha="left")
    with pytest.raises(ValueError, match="'first' and 'second' \\(panel a\\)"):
        check_placement(fig, {"a": [ax]})
    plt.close(fig)


@pytest.mark.parametrize(
    ("saved_cm", "passes"), [(17.0, False), (17.3, True), (17.6, False)]
)
def test_check_full_width_takes_only_the_journals_full_width(saved_cm, passes):
    """The saved width (the figure cropped to what it draws, with the saving
    margin) must lie within 17.2 to 17.4 cm."""
    import matplotlib.pyplot as plt

    from continuum_swr_replay.visualization.publication_style import (
        FULL_WIDTH_RANGE_CM,
        check_full_width,
        saved_size_cm,
    )

    margin = 2 * float(plt.rcParams["savefig.pad_inches"])
    fig = plt.figure(figsize=(saved_cm / 2.54 - margin, 2.0))
    # a frame of the figure's whole size: the saved size is the figure's plus
    # the saving margin
    fig.patches.append(
        plt.Rectangle((0, 0), 1, 1, transform=fig.transFigure, fill=False, lw=0.6)
    )
    width = saved_size_cm(fig)[0]
    assert width == pytest.approx(saved_cm, abs=0.01)
    low, high = FULL_WIDTH_RANGE_CM
    assert bool(low <= width <= high) == passes
    if passes:
        check_full_width(fig)
    else:
        with pytest.raises(ValueError, match="full width"):
            check_full_width(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------
# The stricter placement: multi-line texts, a gap between texts, texts on lines
# ---------------------------------------------------------------------------


def test_two_multi_line_labels_that_overlap_are_seen():
    """A text with a line break is drawn line by line, without the text
    artist handed to the renderer; it is still checked."""
    from continuum_swr_replay.visualization.publication_style import (
        crowded_texts,
        drawn_texts,
    )

    fig, ax = plt.subplots(figsize=(3, 2), layout="none")
    ax.axis("off")
    ax.text(0.50, 0.5, "first\nlabel", ha="left")
    ax.text(0.53, 0.5, "second\nlabel", ha="left")
    assert {text.get_text() for text in drawn_texts(fig)} == {
        "first\nlabel",
        "second\nlabel",
    }
    assert _texts(crowded_texts(fig)) == {frozenset({"first\nlabel", "second\nlabel"})}
    plt.close(fig)


def _beside(fig, ax, first, gap_pt):
    """A text on ``first``'s baseline, ``gap_pt`` right of it."""
    fig.draw_without_rendering()
    box = first.get_window_extent()
    return ax.text(
        box.x1 + gap_pt * fig.dpi / 72, box.y0, "second", transform=None, va="bottom"
    )


@pytest.mark.parametrize(("gap_pt", "crowded"), [(0.5, True), (3.0, False)])
def test_two_texts_closer_than_the_gap_are_crowded(gap_pt, crowded):
    """Texts that nearly touch are flagged, with the gap between them in
    points; texts a few points apart are not."""
    from continuum_swr_replay.visualization.publication_style import crowded_texts

    fig = plt.figure(figsize=(3, 2), dpi=100, layout="none")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    first = ax.text(0.2, 0.5, "first", va="bottom")
    _beside(fig, ax, first, gap_pt)
    gaps = crowded_texts(fig)
    assert bool(gaps) == crowded
    if crowded:
        (gap,) = gaps
        assert gap.gap_pt == pytest.approx(gap_pt, abs=0.05)
    plt.close(fig)


@pytest.mark.parametrize(("gap_pt", "crowded"), [(0.2, True), (1.0, False)])
def test_two_numbers_need_less_room_than_words(gap_pt, crowded):
    """Numbers (tick labels) are read one by one: side by side, they need
    only a thin gap, not a space between words."""
    from continuum_swr_replay.visualization.publication_style import crowded_texts

    fig = plt.figure(figsize=(3, 2), dpi=100, layout="none")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    first = ax.text(0.2, 0.5, "100", va="bottom")
    fig.draw_without_rendering()
    box = first.get_window_extent()
    ax.text(box.x1 + gap_pt * fig.dpi / 72, box.y0, "\u2212200", transform=None)
    assert bool(crowded_texts(fig)) == crowded
    plt.close(fig)


def test_each_line_of_a_text_is_its_own_rectangle():
    """Beside a short second line, a text of two lines leaves room: another
    text may sit there, off its longer first line."""
    from continuum_swr_replay.visualization.publication_style import crowded_texts

    fig = plt.figure(figsize=(3, 2), dpi=100, layout="none")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    first = ax.text(0.2, 0.5, "a much longer line\nshort", va="bottom")
    fig.draw_without_rendering()
    box = first.get_window_extent()
    ax.text(box.x0 + 0.5 * box.width, box.y0, "beside", transform=None)
    assert crowded_texts(fig) == []
    plt.close(fig)


def test_a_text_over_a_plotted_line_is_found_and_a_reference_line_is_not():
    """A note drawn across a curve of its axes is found; a note beside the
    curve is not, nor one on a reference line drawn across the axes."""
    from continuum_swr_replay.visualization.publication_style import texts_on_lines

    fig, ax = plt.subplots(figsize=(3, 2), layout="none")
    ax.plot([0, 1], [0, 1])
    ax.axhline(0.2, linestyle="--")
    ax.text(0.5, 0.5, "on the curve", ha="center", va="center")
    ax.text(0.05, 0.9, "beside it", ha="left", va="center")
    ax.text(0.95, 0.2, "threshold", ha="right", va="center")
    assert [(text.get_text(), line) for text, line in texts_on_lines(fig)] == [
        ("on the curve", ax.lines[0])
    ]
    plt.close(fig)


def test_texts_laid_out_together_or_letters_are_held_to_overlap_only():
    """A legend's entries, the words of one composed label and a panel letter
    above its panel's title sit close on purpose: they are not crowded unless
    they overlap."""
    from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea

    from continuum_swr_replay.visualization.panel_layout import place_letters
    from continuum_swr_replay.visualization.publication_style import crowded_texts

    fig = plt.figure(figsize=(4, 3), dpi=100, layout="none")
    ax = fig.add_axes([0.2, 0.2, 0.6, 0.5])
    ax.plot([0, 1], [0, 1], label="one")
    ax.plot([0, 1], [1, 0], label="two")
    ax.legend(labelspacing=0.0, handlelength=1, loc="lower center")
    words = [TextArea(word) for word in ("SWR", "and", "No SWR")]
    ax.add_artist(
        AnchoredOffsetbox(
            "upper center",
            child=HPacker(children=words, pad=0, sep=0, align="baseline"),
            frameon=False,
        )
    )
    ax.set_title("A title")
    fig.draw_without_rendering()
    place_letters(fig, {"a": [ax]})
    assert crowded_texts(fig) == []
    plt.close(fig)


def test_check_placement_names_each_crowded_pair_its_panel_and_gap():
    from continuum_swr_replay.visualization.publication_style import check_placement

    fig = plt.figure(figsize=(3, 2), dpi=100, layout="none")
    ax = fig.add_axes([0.1, 0.1, 0.8, 0.8])
    ax.axis("off")
    first = ax.text(0.2, 0.5, "first", va="bottom")
    _beside(fig, ax, first, 0.5)
    with pytest.raises(
        ValueError, match=r"'first' and 'second' \(panel a\) are 0\.5 pt apart"
    ):
        check_placement(fig, {"a": [ax]})
    plt.close(fig)


def test_check_placement_warns_of_a_line_through_a_text():
    from continuum_swr_replay.visualization.publication_style import check_placement

    fig, ax = plt.subplots(figsize=(3, 2), layout="none")
    ax.plot([0, 1], [0, 1])
    ax.text(0.5, 0.5, "on the curve", ha="center", va="center")
    with pytest.warns(UserWarning, match=r"'on the curve' \(panel a\)"):
        check_placement(fig, {"a": [ax]})
    plt.close(fig)


def test_check_placement_not_strict_keeps_the_earlier_check():
    """Not strict: texts of one line held only to not overlapping, as before
    2026-12-05 (Figure 7 and Supplementary Figure S2 until their labels are
    apart)."""
    from continuum_swr_replay.visualization.publication_style import check_placement

    fig = plt.figure(figsize=(3, 2), dpi=100, layout="none")
    ax = fig.add_axes([0.1, 0.1, 0.8, 0.8])
    ax.axis("off")
    first = ax.text(0.2, 0.5, "first", va="bottom")
    _beside(fig, ax, first, 0.5)
    ax.text(0.20, 0.2, "one\nlabel")
    ax.text(0.23, 0.2, "two\nlabel")
    check_placement(fig, {"a": [ax]}, strict=False)
    with pytest.raises(ValueError, match="'first' and 'second'"):
        check_placement(fig, {"a": [ax]})
    plt.close(fig)
