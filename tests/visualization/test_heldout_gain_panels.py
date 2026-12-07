"""Figure 2j and k, the held-out gains (``visualization/heldout_gain_panels.py``)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba

from continuum_swr_replay.visualization import (
    heldout_gain_panels,
)
from tests.support._figure02_tables import (
    GAIN_OVER_ANIMAL,
    GAIN_OVER_OTHER,
    IN_EVENTS,
    INSIDE,
    OUTSIDE,
    OUTSIDE_EVENTS,
    assert_spread_about,
    dots_at,
    gain_statistics,
    has_zero_line,
    means_at,
    restriction_statistics,
    texts,
)
from tests.support._paper_style import paper_style  # noqa: F401


def test_the_left_out_panel_draws_both_comparisons_on_one_axis():
    """Panel j: the drawing of the test under the heading; then one axis with
    the fit to the decoded place over 1, the animal's place and 2, another
    event's place, each for no-SWR then SWR events (a dot per animal in the
    group's color, the mean with its interval beside them), the comparisons
    named under the axis, a dashed zero line named "equal fit" and the y
    label; the groups are named above the figure, not in the panel."""
    from continuum_swr_replay.visualization import evidence_drawings

    fig, (ax_drawing, ax) = plt.subplots(1, 2)
    statistics = {
        "animal": gain_statistics(*GAIN_OVER_ANIMAL),
        "other": gain_statistics(*GAIN_OVER_OTHER),
    }
    heldout_gain_panels.draw_left_out_fit(ax_drawing, ax, statistics)
    fig.canvas.draw()
    animals = {"animal": GAIN_OVER_ANIMAL, "other": GAIN_OVER_OTHER}
    colors = heldout_gain_panels.GROUP_COLORS
    for (comparison, group), x in heldout_gain_panels.FIT_X.items():
        values = animals[comparison][list(colors).index(group)]
        dots = dots_at(ax, x)
        np.testing.assert_allclose(sorted(dots.get_offsets()[:, 1]), sorted(values))
        np.testing.assert_allclose(dots.get_facecolors()[0], to_rgba(colors[group]))
        assert np.allclose(means_at(ax, x), np.mean(values))
    assert has_zero_line(ax)
    assert [t.get_text() for t in ax.get_xticklabels()] == list(
        heldout_gain_panels.FIT_GROUPS.values()
    )
    assert "equal fit" in texts(ax)
    assert not {"No SWR", "SWR"} & set(texts(ax))
    assert ax.get_ylabel() == heldout_gain_panels.FIT_YLABEL
    drawn = texts(ax_drawing)
    assert heldout_gain_panels.LEFT_OUT_HEADING in drawn
    assert set(evidence_drawings.LEFT_OUT_TEXTS.values()) <= set(drawn)
    plt.close(fig)


def test_the_decoder_comparison_draws_its_test_and_two_axes():
    """Panel k: the drawing of the two decoders under the heading; then the
    full minus the SWR-only decoder on two axes, "All immobility time" (inside
    SWRs, outside SWRs) and, on its own scale, "Outside SWRs" (the no-SWR
    held-out events, the other time): dark gray dots spread about each column,
    the mean with its interval beside them, a dashed zero line named "equal
    fit", one y label."""
    from continuum_swr_replay.visualization import evidence_drawings

    fig, (ax_drawing, ax_time, ax_outside) = plt.subplots(1, 3)
    heldout_gain_panels.draw_decoder_need(
        ax_drawing, ax_time, ax_outside, restriction_statistics()
    )
    fig.canvas.draw()
    for ax, columns in (
        (ax_time, ((0.0, INSIDE), (1.0, OUTSIDE))),
        (ax_outside, ((0.0, IN_EVENTS), (1.0, OUTSIDE_EVENTS))),
    ):
        for x, values in columns:
            dots = dots_at(ax, x)
            np.testing.assert_allclose(sorted(dots.get_offsets()[:, 1]), sorted(values))
            assert_spread_about(dots, x)
            np.testing.assert_allclose(
                dots.get_facecolors()[0], to_rgba(heldout_gain_panels.NEUTRAL_DOTS)
            )
            assert np.allclose(means_at(ax, x), np.mean(values))
        assert has_zero_line(ax)
        assert texts(ax) == ["equal fit"]
    assert ax_time.get_ylim()[0] < min(INSIDE)
    assert [t.get_text() for t in ax_time.get_xticklabels()] == [
        "Inside\nSWRs",
        "Outside\nSWRs",
    ]
    assert [t.get_text() for t in ax_outside.get_xticklabels()] == [
        "No-SWR\nevents",
        "Other\ntime",
    ]
    assert (ax_time.get_title(), ax_outside.get_title()) == (
        "All immobility time",
        "Outside SWRs",
    )
    assert ax_time.get_ylabel() == heldout_gain_panels.DECODER_YLABEL
    assert ax_outside.get_ylabel() == ""
    drawn = texts(ax_drawing)
    assert heldout_gain_panels.DECODER_HEADING in drawn
    assert set(evidence_drawings.RESTRICTION_TEXTS.values()) <= set(drawn)
    plt.close(fig)
