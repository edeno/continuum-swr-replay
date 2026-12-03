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


def test_the_figure_list_names_the_supplement_and_its_panels():
    assert FIGURES["S5"].panels == "abcdefghi"
    assert FIGURES["S5"].script == "scripts/figures/generate_supp_figure05.py"


@pytest.fixture(scope="module")
def summary_tables():
    from tests.support._content_series_summaries import calibration, heldout_tables
    from tests.support._content_series_summaries import (
        summary_tables as tables,
    )

    return (
        tables()
        | {figure.CALIBRATION: calibration()}
        | heldout_tables(figure.SPLIT_TERMS)
    )


@pytest.fixture(scope="module")
def second_page(summary_tables):
    """The second page drawn once, as the first; ``generate_summary_figure``
    runs ``check_placement``."""
    with matplotlib.rc_context():
        figure_utilities.set_figure_defaults(context="paper")
        set_publication_style()
        matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        fig = figure.generate_summary_figure(summary_tables)
        yield fig
    plt.close(fig)


def _cell(fig, name):
    from continuum_swr_replay.visualization.rate_series_panels import cell_axes

    return cell_axes(fig, figure.SUMMARY_LAYOUT, name)


def test_the_second_page_is_lettered_b_to_j_by_row_inside_the_limits(second_page):
    letters = {
        t.get_text(): t.get_position()
        for t in second_page.texts
        if len(t.get_text()) == 1 and t.get_fontweight() == "bold"
    }
    assert sorted(letters) == list("bcdefghij")
    for row in ("cd", "fgh"):
        assert len({letters[k][1] for k in row}) == 1, row
    tops = [letters[k][1] for k in "bcefij"]
    assert tops == sorted(tops, reverse=True) and len(set(tops)) == 6
    check_journal_limits(second_page)


def test_panel_j_draws_the_two_way_rates_by_reward_state(second_page, summary_tables):
    """j (Figure 5a of the seventh draft): each kind's rate of content about
    the current arm and the remote arms, rewarded solid, unrewarded dashed,
    four cells close on one log y axis labeled once."""
    import numpy as np

    from tests.support._rate_series_summaries import artist

    over = summary_tables["content_weighted_rates__over_animals__animal"]
    cells = []
    for stem, kind in (("no_swr", "No SWR"), ("swr", "SWR")):
        for content in ("current", "remote"):
            ax = _cell(second_page, f"weighted_{stem}_{content}")
            cells.append(ax)
            for state in ("rewarded", "unrewarded"):
                rows = over[
                    (over["kind"] == kind)
                    & (over["axis"] == "arrival")
                    & (over["grouping"] == "two_way")
                    & (over["content"] == content)
                    & (over["state"] == state)
                    & np.isfinite(over["estimate"])
                ].sort_values("point")
                line = artist(ax, f"{kind}|{content}|{state}|mean")
                np.testing.assert_allclose(line.get_ydata(), rows["estimate"])
                assert line.get_linestyle() == ("-" if state == "rewarded" else "--")
            assert ax.get_yscale() == "log" and ax.get_xlim() == (0, 10)
    assert len({ax.get_ylim() for ax in cells}) == 1
    assert cells[0].get_ylabel() == (
        "Rate of content about the arm class\n(events per second)"
    )
    gaps = [
        b.get_position().x0 - a.get_position().x1
        for a, b in zip(cells[:-1], cells[1:], strict=True)
    ]
    assert max(gaps) < 0.03  # close together


def test_the_second_page_draws_the_stored_rows(second_page, summary_tables):
    from tests.support._rate_series_summaries import (
        assert_curve,
        assert_values,
    )

    assert_values(
        _cell(second_page, "reward_level"),
        summary_tables,
        "rew_at_event_times",
        "per_raw_unit",
        "joint",
    )
    for kind in ("No SWR", "SWR"):
        assert_curve(
            _cell(second_page, "familiarity"),
            summary_tables,
            "familiarity_curves",
            "lag",
            kind,
        )
    # b: the six classes stacked, the top the kind's whole rewarded rate
    ax = _cell(second_page, "rates_swr")
    assert len(ax.collections) == 6
    # f: one line per animal of the joint model, the cells with a value only
    ax = _cell(second_page, "calibration_no_swr")
    animal_lines = [line for line in ax.lines if line.get_gid()]
    assert len(animal_lines) == 3
    assert all(len(line.get_xdata()) == 4 for line in animal_lines)


def test_the_moved_clock_curves_are_drawn_over_the_stored_range(
    second_page, summary_tables
):
    """g: each kind's leaving curve over every point the stored curve has,
    as Figure 4 draws its curves (no clipping to the observed cells)."""
    from continuum_swr_replay.analysis.replay_models.content import (
        content_series as cs,
    )
    from tests.support._rate_series_summaries import assert_curve

    for kind in ("No SWR", "SWR"):
        assert_curve(
            _cell(second_page, "clock_leaving"),
            summary_tables,
            "clock_curves",
            "point",
            kind,
            axis=cs.LEAVING,
        )


def test_panel_i_splits_each_question_alone_and_adjusted(second_page):
    """Recency, uncertainty and patch switch each apart, open alone and
    filled with every other term (decision C12)."""
    ax = _cell(second_page, "heldout_split")
    for label in ("Recency", "Uncertainty", "Patch switch"):
        entry = dict(figure.SPLIT_TERMS)[label]
        assert [hollow for _, hollow in entry] == [True, False]
        for comparison, _ in entry:
            gid = f"{label}|SWR|{comparison}|animals"
            assert gid in [c.get_gid() for c in ax.collections]
