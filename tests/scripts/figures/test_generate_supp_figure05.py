"""The supplement to Figure 5 draws its panel a from made-up content rows, a
made-up posterior and the made-up stretch of the supplement to Figure 4's
tests, in the paper style and the font of a machine without Arial."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from continuum_swr_replay.reported.questions import FIGURES  # noqa: E402
from continuum_swr_replay.visualization import (  # noqa: E402
    content_covariate_diagram as ccd,
)
from continuum_swr_replay.visualization import figure_utilities  # noqa: E402
from continuum_swr_replay.visualization.publication_style import (  # noqa: E402
    check_journal_limits,
    set_publication_style,
)
from scripts.figures import generate_supp_figure05 as figure  # noqa: E402
from tests.support._content_rows import content_rows, posterior  # noqa: E402
from tests.support._covariate_rows import session_behavior, stretch  # noqa: E402


@pytest.fixture(scope="module")
def drawn():
    """The figure drawn once in the paper style with DejaVu Sans;
    ``generate_figure`` runs ``check_placement``."""
    the_stretch = stretch()
    behavior = session_behavior()
    with matplotlib.rc_context():
        figure_utilities.set_figure_defaults(context="paper")
        set_publication_style()
        matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        fig = figure.generate_figure(
            the_stretch,
            content_rows(the_stretch),
            behavior,
            posterior(behavior, the_stretch),
        )
        yield fig
    plt.close(fig)


def test_one_panel_lettered_a_at_the_top_left_inside_the_limits(drawn):
    letters = [
        t
        for t in drawn.texts
        if len(t.get_text()) == 1 and t.get_fontweight() == "bold"
    ]
    assert [t.get_text() for t in letters] == ["a"]
    x, y = letters[0].get_position()
    assert x < 0.05 and y > 0.9
    check_journal_limits(drawn)


def test_every_row_is_drawn_top_to_bottom_on_one_time_axis(drawn):
    rows = [ax for ax in drawn.axes if ax.get_label().count("|") == 1]
    assert [ax.get_label() for ax in rows] == [f"a|{n}" for n, _, _ in ccd.TRACKS]
    tops = [ax.get_position().y1 for ax in rows]
    assert tops == sorted(tops, reverse=True)
    assert len({ax.get_xlim() for ax in rows}) == 1
    texts = [t.get_text() for t in drawn.findobj(matplotlib.text.Text)]
    for _, label, _ in ccd.TRACKS:
        if label is not None:
            assert label in texts
    assert not [t for t in texts if "Figure S4a" in t or "no rows" in t]
    bottom = drawn.axes[[ax.get_label() for ax in drawn.axes].index("a|left_patch")]
    label_bottom = bottom.xaxis.label.get_window_extent().y0
    assert not [
        t for t in drawn.findobj(matplotlib.text.Text)
        if t.get_text().strip() and t.get_visible()
        and t.get_window_extent().y1 < label_bottom
    ]  # fmt: skip


def test_the_figure_list_names_the_supplement_with_its_one_panel():
    assert FIGURES["S5"].panels == "a"
    assert FIGURES["S5"].script == "scripts/figures/generate_supp_figure05.py"
