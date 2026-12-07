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
        assert plt.rcParams["xtick.major.width"] == 2 * width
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
            thicken_lines,
        )
        fig, ax = plt.subplots()
        (line,) = ax.plot([0, 1], lw=1.0, marker="o", ms=3)
        dots = ax.scatter([0], [0], s=10, lw=0.5)
        fig.draw_without_rendering()
        tick = ax.xaxis.get_ticklines()[0]
        tick_width = tick.get_markeredgewidth()
        spine = ax.spines["left"].get_linewidth()
        thicken_lines(fig, 2.0)
        assert line.get_linewidth() == 2.0 and line.get_markersize() == 6
        assert dots.get_sizes()[0] == 40 and dots.get_linewidths()[0] == 1.0
        assert ax.spines["left"].get_linewidth() == 2 * spine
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
