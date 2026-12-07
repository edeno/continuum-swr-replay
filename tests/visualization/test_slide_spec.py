"""Where a panel sits on a slide and whether it meets the spec:
``visualization.slide_spec``."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from continuum_swr_replay.visualization.slide_spec import (
    choose_render,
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


def test_the_render_nearest_the_target_is_chosen_and_a_small_panel_placed_smaller():
    rows = [
        {"presentation_scale": s, "enlargement": 2.0, "dpi": 300, "text_min_pt": 12 * s,
         "placed_width_in": 6.0, "placed_height_in": 3.0, "meets_slide_spec": False}
        for s in (1.0, 1.5, 2.0)
    ]  # fmt: skip
    assert choose_render(rows)["presentation_scale"] == 1.5
    small = [{**rows[0], "enlargement": 4.0, "text_min_pt": 24.0}]
    chosen = choose_render(small)
    assert chosen["enlargement"] == pytest.approx(3.0)
    assert chosen["placed_width_in"] == pytest.approx(4.5)
    assert chosen["text_min_pt"] == pytest.approx(18.0)
    assert chosen["dpi"] == 400


def test_a_panel_whose_only_miss_is_a_thick_line_is_placed_smaller():
    row = {
        "presentation_scale": 1.0, "enlargement": 3.0, "dpi": 300,
        "text_min_pt": 18.0, "line_main_pt": 4.2, "placed_width_in": 6.0,
        "placed_height_in": 3.0, "meets_slide_spec": False,
    }  # fmt: skip
    chosen = choose_render([row])
    assert chosen["meets_slide_spec"]
    assert chosen["line_main_pt"] == pytest.approx(4.0)
    assert chosen["text_min_pt"] == pytest.approx(18 * 4 / 4.2, abs=0.01)


def test_a_half_file_failing_only_by_size_may_stand_tall():
    from continuum_swr_replay.visualization.slide_spec import choose_render

    row = {
        "presentation_scale": 1.0,
        "enlargement": 2.0,
        "placement": "half",
        "placed_width_in": 2.5,
        "placed_height_in": 6.0,
        "dpi": 600,
        "text_min_pt": 15.0,
        "meets_slide_spec": False,
        "fails": "smallest text 15 pt",
    }
    best = choose_render([row])
    assert best["placement"] == "tall" and best["meets_slide_spec"]
    assert best["placed_height_in"] == 7.0 and best["text_min_pt"] == 17.5
    assert choose_render([{**row, "text_min_pt": 12.0}])["placement"] == "half"
