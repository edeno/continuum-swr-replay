"""A figure drawn for a talk: ``visualization.presentation_style``.

The style is process-wide, so each test runs it in a fresh interpreter."""

from __future__ import annotations

import subprocess
import sys
import textwrap


def _run(code: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_without_the_style_nothing_is_scaled():
    _run(
        """
        from continuum_swr_replay.visualization import presentation_style
        assert presentation_style.presentation_scale() is None
        """
    )


def test_every_font_size_is_scaled_once():
    _run(
        """
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from continuum_swr_replay.visualization.publication_style import (
            set_publication_style,
        )
        from continuum_swr_replay.visualization.presentation_style import (
            presentation_scale, use_presentation_style,
        )
        set_publication_style()
        width = plt.rcParams["xtick.major.width"]
        use_presentation_style(2.0)
        assert presentation_scale() == 2.0
        from continuum_swr_replay.visualization.presentation_style import (
            AXIS_WIDTH_RATIO,
        )
        assert plt.rcParams["xtick.major.width"] == 2 * width * AXIS_WIDTH_RATIO
        fig, ax = plt.subplots()
        text = ax.text(0, 0, "x", fontsize=6)
        assert text.get_fontsize() == 12
        ax.set_title("t")
        assert ax.title.get_fontsize() == 14  # axes.titlesize 7
        ax.plot([0, 1], label="line")
        legend = ax.legend()
        assert legend.get_texts()[0].get_fontsize() == 12
        fig.draw_without_rendering()
        assert ax.get_xticklabels()[0].get_fontsize() == 12
        """
    )


def test_lines_are_thickened_and_ticks_left_alone():
    _run(
        """
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from continuum_swr_replay.visualization.presentation_style import (
            AXIS_WIDTH_RATIO, thicken_lines,
        )
        plt.rcParams["lines.linewidth"] = 0.9
        fig, ax = plt.subplots()
        (line,) = ax.plot([0, 1], lw=1.0, marker="o", ms=3)
        other = fig.add_axes((0.6, 0.6, 0.2, 0.2))
        (thin,) = other.plot([0, 1], lw=0.3)
        (thinner,) = other.plot([0, 1], lw=0.15)
        dots = ax.scatter([0], [0], s=10, lw=0.5)
        fig.draw_without_rendering()
        tick = ax.xaxis.get_ticklines()[0]
        tick_width = tick.get_markeredgewidth()
        spine = ax.spines["left"].get_linewidth()
        thicken_lines(fig, 2.0)
        assert line.get_linewidth() == 2.0
        # an axes of thin data lines is brought up to the paper's data line
        assert abs(thin.get_linewidth() - 0.9 * 2) < 1e-9
        assert abs(thinner.get_linewidth() - 0.45 * 2) < 1e-9
        # dots held within MARKER_RANGE_PT before the scale (3 * 1.6 > 3.6)
        assert abs(line.get_markersize() - 3.6 * 2) < 1e-9
        assert abs(dots.get_sizes()[0] - (3.6 * 2) ** 2) < 1e-9
        assert dots.get_linewidths()[0] == 1.0
        assert abs(ax.spines["left"].get_linewidth() - 2 * spine * AXIS_WIDTH_RATIO) < 1e-9
        assert tick.get_markeredgewidth() == tick_width
        """
    )


def test_the_journal_limits_are_not_checked_in_a_presentation_render_only():
    _run(
        """
        import warnings
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pytest
        from continuum_swr_replay.visualization.publication_style import (
            check_journal_limits,
        )
        from continuum_swr_replay.visualization.presentation_style import (
            use_presentation_style,
        )
        fig, ax = plt.subplots(figsize=(2, 2))
        ax.text(0, 0, "big", fontsize=20)
        with pytest.raises(ValueError, match="20 pt"):
            check_journal_limits(fig)
        use_presentation_style(1.5)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            check_journal_limits(fig)
        assert any("presentation" in str(w.message) for w in caught)
        """
    )


def test_a_figure_is_made_taller_by_the_scale_and_only_in_the_style():
    _run(
        """
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from continuum_swr_replay.visualization.presentation_style import (
            use_presentation_style,
        )
        assert tuple(plt.figure(figsize=(4, 3)).get_size_inches()) == (4, 3)
        use_presentation_style(1.5)
        assert tuple(plt.figure(figsize=(4, 3)).get_size_inches()) == (4, 4.5)
        """
    )


def test_a_figure_may_be_made_taller_by_its_own_height_factor():
    _run(
        """
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from continuum_swr_replay.visualization.presentation_style import (
            use_presentation_style,
        )
        use_presentation_style(2.0, height=1.5)
        fig, ax = plt.subplots(figsize=(4, 3))
        assert tuple(fig.get_size_inches()) == (4, 4.5)
        assert ax.text(0, 0, "x", fontsize=6).get_fontsize() == 12
        """
    )


def test_light_text_and_data_are_darkened_to_their_floors():
    _run(
        """
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from continuum_swr_replay.visualization.presentation_style import (
            contrast, enforce_contrast,
        )
        fig, ax = plt.subplots()
        word = ax.text(0, 0, "Local", color="#a6cee3")
        note = ax.text(0, 1, "note", color="0.6")
        black = ax.text(0, 2, "kept", color="k")
        (main,) = ax.plot([0, 1], color="#fdbf6f")
        (thin,) = ax.plot([0, 1], color="#f0f0f0", alpha=0.3)
        enforce_contrast(fig)
        assert contrast(word.get_color()) >= 4.5
        assert contrast(note.get_color()) >= 7
        assert black.get_color() in ("k", (0.0, 0.0, 0.0, 1.0))
        assert contrast(main.get_color()) >= 3
        assert contrast((*matplotlib.colors.to_rgb(thin.get_color()), 0.3)) >= 1.5
        assert thin.get_alpha() == 0.3
        """
    )


def test_a_text_on_a_heatmaps_cell_keeps_its_color_and_is_measured_on_the_cell():
    _run(
        """
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from continuum_swr_replay.visualization.presentation_style import (
            enforce_contrast, text_background, text_contrast,
        )
        fig, ax = plt.subplots()
        ax.imshow([[0.0, 1.0]], cmap="gray", vmin=0, vmax=1)
        dark = ax.text(0, 0, "0", color="white", ha="center", va="center")
        light = ax.text(1, 0, "100", color="black", ha="center", va="center")
        outside = ax.text(0.5, 1.2, "note", color="white", transform=ax.transAxes)
        fig.draw_without_rendering()
        assert text_background(dark)[:3] == (0.0, 0.0, 0.0)
        assert text_background(light)[:3] == (1.0, 1.0, 1.0)
        assert text_background(outside) is None
        enforce_contrast(fig)
        assert dark.get_color() == "white"  # not darkened against white
        assert text_contrast(dark) == 21.0 and text_contrast(light) == 21.0
        assert text_contrast(outside) < 4.5 or outside.get_color() != "white"
        """
    )
