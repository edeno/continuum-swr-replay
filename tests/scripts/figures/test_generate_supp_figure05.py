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
    assert FIGURES["S5"].panels == "abcdefghij"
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
    # b and c share the first row (b's classes named between them); d and e
    # the second (e, Figure 5c until 2026-12-03, beside the slow curves)
    for row in ("bc", "de", "fgh"):
        assert len({letters[k][1] for k in row}) == 1, row
    tops = [letters[k][1] for k in "bdfij"]
    assert tops == sorted(tops, reverse=True) and len(set(tops)) == 5
    check_journal_limits(second_page)


def test_panel_i_draws_the_two_way_rates_by_reward_state(second_page, summary_tables):
    """i (Figure 5a of the seventh draft): each kind's rate of content about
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
            assert ax.get_yscale() == "log" and ax.get_xlim() == (0, 8)
    assert len({ax.get_ylim() for ax in cells}) == 1
    assert cells[0].get_ylabel() == (
        "Rate of content\nabout the arm class\n(events per second)"
    )
    gaps = [
        b.get_position().x0 - a.get_position().x1
        for a, b in zip(cells[:-1], cells[1:], strict=True)
    ]
    assert max(gaps) < 0.03  # close together


def test_the_second_page_draws_the_stored_rows(second_page, summary_tables):
    from tests.support._rate_series_summaries import (
        assert_curve,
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
    for label in ("Recency", figure.UNCERTAINTY, "Patch switch"):
        entry = dict(figure.SPLIT_TERMS)[label]
        assert [hollow for _, hollow in entry] == [True, False]
        for comparison, _ in entry:
            gid = f"{label}|SWR|{comparison}|animals"
            assert gid in [c.get_gid() for c in ax.collections]


#: The variants of the joint model and the entries of panel h that draw
#: them: the uncertainty (with its alone reading), on the visited arms, the
#: value as a smooth and the evidence count (the lead, 2026-12-03).
VARIANT_ENTRIES = {
    "joint:unc against joint": figure.UNCERTAINTY,
    "joint:unc-visited against joint": figure.UNCERTAINTY_VISITED,
    "joint:value-smooth against joint": "Value as a smooth",
    "joint:evidence against joint": "Evidence count",
}


def test_panel_h_draws_each_variant_of_the_joint_model_filled(second_page):
    """A run with the variants: each variant against ``joint`` filled, a dot
    per animal and kind, in its entry; the group of the two terms after
    "Rule change"; every variant of the series has its entry."""
    from continuum_swr_replay.analysis.replay_models.content import content_series as cs

    ax = _cell(second_page, "heldout_split")
    gids = [c.get_gid() for c in ax.collections]
    assert set(VARIANT_ENTRIES) == {f"{name} against joint" for name in cs.VARIANTS}
    for comparison, label in VARIANT_ENTRIES.items():
        assert (comparison, False) in dict(figure.SPLIT_TERMS)[label]
        for kind in ("No SWR", "SWR"):
            assert f"{label}|{kind}|{comparison}|animals" in gids
    labels = [t.get_text().replace("\n", " ") for t in ax.get_xticklabels()]
    at = labels.index("Rule change")
    assert labels[at + 1] == "Arms not visited recently"
    assert "joint against joint without Q-uncertainty" not in {
        c for _, entry in figure.SPLIT_TERMS for c, _ in entry
    }


def test_a_run_without_the_variants_draws_their_entries_empty(summary_tables):
    """A run made before 2026-12-03 (no variant; its group's question the
    group of three terms): the variants' entries keep their places and
    labels with no dot; the uncertainty keeps its alone reading only."""
    gains = summary_tables["heldout_gains"]
    summary = summary_tables["heldout_gain_summary"]
    old = summary[~summary["comparison"].isin(VARIANT_ENTRIES)].copy()
    group = old["comparison"] == "joint against joint without arms not visited recently"
    old.loc[group, "question"] = (
        "the recency curve, the uncertainty slope and the patch switch"
    )
    with matplotlib.rc_context():
        fig = figure.generate_summary_figure(
            {
                **summary_tables,
                "heldout_gains": gains[~gains["comparison"].isin(VARIANT_ENTRIES)],
                "heldout_gain_summary": old,
            }
        )
    try:
        ax = _cell(fig, "heldout_split")
        labels = [t.get_text().replace("\n", " ") for t in ax.get_xticklabels()]
        assert labels == [label.replace("\n", " ") for label, _ in figure.SPLIT_TERMS]
        gids = [c.get_gid() or "" for c in ax.collections]
        for label in [*VARIANT_ENTRIES.values(), "Arms not visited recently"]:
            drawn = [g for g in gids if g.startswith(f"{label}|")]
            if label == figure.UNCERTAINTY:
                assert {g.split("|")[2] for g in drawn} == {
                    "Q-uncertainty against Q-drift"
                }
            else:
                assert drawn == [], label
    finally:
        plt.close(fig)


def test_panel_h_labels_are_slanted_and_do_not_touch(second_page):
    """Eighteen entries: each label on one line, slanted, none running into
    the next."""
    ax = _cell(second_page, "heldout_split")
    renderer = second_page.canvas.get_renderer()
    labels = ax.get_xticklabels()
    assert {t.get_rotation() for t in labels} == {figure.SPLIT_LABEL_ROTATION}
    assert not any("\n" in t.get_text() for t in labels)
    boxes = [t.get_window_extent(renderer) for t in labels]
    # parallel slanted labels: each one's right end left of the next one's
    assert all(a.x1 < b.x1 for a, b in zip(boxes, boxes[1:], strict=False))


def test_the_observed_axes_follow_the_means_and_mark_an_animals_excursion(
    summary_tables,
):
    """g and i: an animal's value far above the means in one cell does not
    raise the axis (from 0, or i's log floor, to the means' largest value
    times the headroom); its line is marked once where it leaves (the lead,
    2026-12-03)."""
    import numpy as np

    shares = summary_tables["observed_shares"].copy()
    where = (
        (shares["animal"] == "a2")
        & (shares["kind"] == "SWR")
        & (shares["axis"] == "length")
        & (shares["state"] == "all")
        & (shares["point"] > 0.1)
        & (shares["point"] < 0.15)
    )
    shares.loc[where, "share_current"] = 5.0
    with matplotlib.rc_context():
        fig = figure.generate_summary_figure(
            {**summary_tables, "observed_shares": shares}
        )
    try:
        cells = {
            "g": ["length"],
            "i": list(figure.SUMMARY_LAYOUT[-1]),
        }
        for letter, names in cells.items():
            axes = [_cell(fig, n) for n in names]
            top = max(
                y
                for ax in axes
                for line in ax.lines
                if (line.get_gid() or "").endswith("|mean")
                for x, y in zip(line.get_xdata(), line.get_ydata(), strict=True)
                if np.isfinite(y) and x <= ax.get_xlim()[1]
            )
            headroom = figure.LENGTH_HEADROOM if letter == "g" else figure.RATE_HEADROOM
            low = 0 if letter == "g" else figure.RATE_FLOOR
            for ax in axes:
                assert ax.get_ylim() == (low, pytest.approx(headroom * top)), letter
        gids = [line.get_gid() or "" for line in _cell(fig, "length").lines]
        assert gids.count("SWR|current|all|a2|off axis") == 1
    finally:
        plt.close(fig)


def test_panel_e_draws_the_previous_arm_ratio_as_figure_5_did(
    second_page, summary_tables
):
    """e (Figure 5c until the lead moved it here, 2026-12-03): each kind's
    stored ratio, a line per animal and the mean, on a log axis from the
    floor, the dashed line at 1; a1's first SWR value (0.01, below the
    floor) marked by a triangle at the floor; the title it had."""
    import numpy as np

    from tests.support._rate_series_summaries import artist

    ax = _cell(second_page, "previous_ratio")
    over = summary_tables["previous_arm_ratio__over_animals__animal"]
    for kind in ("No SWR", "SWR"):
        rows = over[(over["kind"] == kind) & np.isfinite(over["point"])].sort_values(
            "point"
        )
        np.testing.assert_allclose(
            artist(ax, f"{kind}|mean").get_ydata(), rows["ratio"]
        )
    assert ax.get_yscale() == "log" and ax.get_ylim()[0] == figure.RATIO_FLOOR
    marks = artist(ax, "SWR|a1|below the floor")
    np.testing.assert_allclose(marks.get_ydata(), [figure.RATIO_FLOOR])
    assert ax.get_xlim() == (0, 8)
    assert ax.get_ylabel() == "Share relative to\nanother well arm"
    assert ax.get_title() == "Arm of the previous well,\nover the visit"
    assert any(
        line.get_linestyle() == "--" and list(line.get_ydata()) == [1, 1]
        for line in ax.lines
    )
    assert figure.PREVIOUS_RATIO in figure.RATE_TABLES


def test_the_default_reward_row_keeps_the_second_page(summary_tables):
    assert figure.REWARD_ROW == "present"
    assert figure.summary_layout() == (
        figure.SUMMARY_LAYOUT,
        figure.SUMMARY_JOINED,
        figure.CLOSE,
    )


def test_variant_b_draws_the_previous_arm_s_reward_pair_as_k(summary_tables):
    """With Figure 5's variant B the previous well's arm's reward pair is the
    last panel, k, beside j: the share per arm by the time since arrival in
    1 s cells, rewarded and unrewarded, its title the class's; the other
    letters stay."""
    import numpy as np

    from continuum_swr_replay.visualization.rate_series_panels import cell_axes
    from tests.support._rate_series_summaries import artist

    with matplotlib.rc_context():
        figure_utilities.set_figure_defaults(context="paper")
        set_publication_style()
        matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        fig = figure.generate_summary_figure(summary_tables, "B")
    try:
        letters = {
            t.get_text(): t.get_position()
            for t in fig.texts
            if len(t.get_text()) == 1 and t.get_fontweight() == "bold"
        }
        assert sorted(letters) == list("bcdefghijk")
        assert letters["j"][1] == letters["k"][1]
        rows, _, _ = figure.summary_layout("B")
        ax = cell_axes(fig, rows, "share_swr_previous")
        over = summary_tables["observed_shares_by_second__over_animals__animal"]
        rows_ = over[
            (over["kind"] == "SWR")
            & (over["state"] == "rewarded")
            & over["point"].notna()
            & over["share_per_arm_previous"].notna()
        ].sort_values("point")
        np.testing.assert_allclose(
            artist(ax, "SWR|previous|rewarded|mean").get_ydata(),
            rows_["share_per_arm_previous"],
        )
        first = cell_axes(fig, rows, "share_no_swr_previous")
        assert "Arm of the previous well" in [t.get_text() for t in first.texts]
        check_journal_limits(fig)
    finally:
        plt.close(fig)
