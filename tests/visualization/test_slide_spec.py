"""Where a panel sits on a slide and whether it meets the spec:
``visualization.slide_spec``."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from continuum_swr_replay.visualization.slide_spec import (
    enlargement,
    measure,
    placement,
    spec_failures,
)


def test_a_wide_panel_is_placed_full_and_a_square_one_half():
    assert placement(6.6, 1.5) == "full"
    assert placement(3.0, 2.0) == "half"


def test_the_enlargement_fills_the_box_as_far_as_it_allows():
    assert enlargement(3.0, 1.0, "half") == pytest.approx(2.0)
    assert enlargement(1.0, 3.0, "half") == pytest.approx(2.0)
    assert enlargement(6.15, 1.0, "full") == pytest.approx(2.0)


def test_sizes_are_measured_at_the_placed_size():
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], lw=1.0, color="k")
    ax.plot([0, 1], [1, 0], lw=0.5, color="0.5", marker="o", ms=3)
    ax.set_xlabel("x", fontsize=7)
    ax.tick_params(labelsize=6, width=0.4)
    for spine in ax.spines.values():
        spine.set_linewidth(0.4)
    sizes = measure(fig, [ax], 3.0)
    assert sizes["tick_min_pt"] == pytest.approx(18)
    assert sizes["label_min_pt"] == pytest.approx(21)
    assert sizes["line_main_pt"] == pytest.approx(3)
    assert sizes["line_thin_pt"] == pytest.approx(1.5)
    assert sizes["axis_line_pt"] == pytest.approx(1.2)
    assert sizes["tick_width_pt"] == pytest.approx(1.2)
    assert sizes["marker_min_pt"] == pytest.approx(9)
    assert spec_failures(sizes) == []
    plt.close(fig)


def test_what_misses_the_spec_is_named():
    failures = spec_failures(
        {
            "text_min_pt": 12,
            "line_main_pt": 1.0,
            "axis_line_pt": 1.2,
            "marker_min_pt": 5,
        }
    )
    assert "smallest text 12 pt" in failures
    assert "data line not thicker than the axes" in failures
    assert "smallest marker 5 pt" in failures
