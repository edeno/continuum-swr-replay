"""Figure 5 draws what the content series run's summary tables hold, on
made-up tables (``tests/support/_content_series_summaries.py``), in the paper
style and the font of a machine without Arial."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from continuum_swr_replay.analysis.replay_models.content import (  # noqa: E402
    content_series as cs,
)
from continuum_swr_replay.visualization import figure_utilities  # noqa: E402
from continuum_swr_replay.visualization.publication_style import (  # noqa: E402
    check_journal_limits,
    set_publication_style,
)
from scripts.figures import generate_figure05 as figure  # noqa: E402
from tests.support._content_series_summaries import (  # noqa: E402
    ANIMALS,
    heldout_tables,
    summary_tables,
)
from tests.support._rate_series_summaries import (  # noqa: E402
    artist,
    assert_values,
    write_run,
)


def _entries():
    """Panel j's entries, each with its one comparison, as stored."""
    return tuple((label, ((c, False),)) for label, c in figure.HELDOUT_ENTRIES)


@pytest.fixture(scope="module")
def tables():
    return summary_tables() | heldout_tables(_entries())


@pytest.fixture(scope="module")
def drawn(tables):
    """The figure drawn once in the paper style with DejaVu Sans;
    ``generate_figure`` runs ``check_placement``."""
    with matplotlib.rc_context():
        figure_utilities.set_figure_defaults(context="paper")
        set_publication_style()
        matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        fig = figure.generate_figure(tables)
        yield fig
    plt.close(fig)


def _letters(fig):
    return {
        t.get_text(): t.get_position()
        for t in fig.texts
        if len(t.get_text()) == 1 and t.get_fontweight() == "bold"
    }


def test_nine_letters_in_the_order_of_the_steps_inside_the_limits(drawn):
    """a to i in the order of the six steps: a, b (across the visit: the
    shares, the model's curve and levels; the previous well's arm over the
    visit, c before, is the supplement's e since 2026-12-03), c (reward,
    the data), d (reward, the model) and e (before leaving), f, g and h
    (successive events, the previous event's model, the longer history), i
    the held-out gains across the width; the letters of a row at one
    height."""
    letters = _letters(drawn)
    assert sorted(letters) == list("abcdefghi")
    from continuum_swr_replay.reported.questions import FIGURES

    assert FIGURES["5"].panels == "abcdefghi"
    for row in ("ab", "de", "fgh"):
        assert len({letters[k][1] for k in row}) == 1, row
    tops = [letters[k][1] for k in "acdfi"]
    assert tops == sorted(tops, reverse=True) and len(set(tops)) == 5
    assert len({letters[k][0] for k in "acdfi"}) == 1
    assert "previous_ratio" not in [c for row in figure.LAYOUT for c in row]
    heldout = figure.panel_axes(drawn, "heldout").get_position()
    first = figure.panel_axes(drawn, "arrival_current").get_position()
    assert heldout.x0 == pytest.approx(first.x0)
    assert drawn.get_figwidth() == 6.5
    check_journal_limits(drawn)


def test_panel_g_draws_successive_events_against_chance(drawn, tables):
    """g: each kind's stored overlap less chance, 0 to 2 s, the dashed line
    at 0; h the model's two cells beside it."""
    ax = figure.panel_axes(drawn, "successive")
    over = tables["successive_overlap__over_animals__animal"]
    for kind in ("No SWR", "SWR"):
        rows = over[(over["kind"] == kind) & np.isfinite(over["point"])].sort_values(
            "point"
        )
        np.testing.assert_allclose(
            artist(ax, f"{kind}|mean").get_ydata(), rows["difference"]
        )
    assert ax.get_xlim() == (0, 2)
    assert ax.get_ylabel() == "Content overlap with the\nprevious event, less chance"
    for name in ("previous_same", "previous_other"):
        figure.panel_axes(drawn, name)  # both model cells stay in Figure 5


def test_panel_d_draws_the_models_reward_effect(drawn, tables):
    """d: the stored reward-effect curve of each kind (moved from the
    supplement) on the arrival clock, 0 to 8 s, and the effect at the
    events' times."""
    from tests.support._rate_series_summaries import assert_curve, assert_values

    ax = figure.panel_axes(drawn, "reward_curve")
    for kind in ("No SWR", "SWR"):
        assert_curve(ax, tables, "reward_effect_curves", "time_since_arrival_s", kind)
    assert ax.get_xlim() == (0, 8)
    assert_values(
        figure.panel_axes(drawn, "reward_level"),
        tables,
        "rew_at_event_times",
        "per_raw_unit",
        "joint",
    )


def test_the_three_class_titles_are_the_same_in_every_row(drawn):
    """The classes' titles of a, b (the model's levels) and e, and c's pair
    titles, are :data:`SHARE_CLASSES`'."""
    names = {k: v.replace("\n", " ") for k, v in figure.SHARE_CLASSES.items()}
    for prefix in ("arrival", "leaving"):
        for klass, name in names.items():
            title = figure.panel_axes(drawn, f"{prefix}_{klass}").get_title()
            assert title.replace("\n", " ") == name
    for name, klass in (("role_current", "current"), ("role_previous", "previous")):
        title = figure.panel_axes(drawn, name).get_title()
        assert title.replace("\n", " ") == names[klass]
    texts = {t.get_text().replace("\n", " ") for ax in drawn.axes for t in ax.texts}
    assert set(names.values()) <= texts


def test_the_kinds_are_named_above_the_panels_and_each_class_has_its_cell(drawn):
    (kinds,) = drawn.legends
    assert [t.get_text() for t in kinds.get_texts()] == [
        "No SWR (n = 60 events)",
        "SWR (n = 600 events)",
    ]
    for axis in ("arrival", "leaving"):
        titles = [
            figure.panel_axes(drawn, f"{axis}_{klass}").get_title()
            for klass in figure.SHARE_CLASSES
        ]
        # the same words (a's narrow cells break them over more lines)
        assert [t.replace("\n", " ") for t in titles] == [
            t.replace("\n", " ") for t in figure.SHARE_CLASSES.values()
        ]


@pytest.mark.parametrize("klass", ["current", "leaf_other_patches"])
def test_panel_a_draws_each_animal_and_the_summary_where_every_animal_has_one(
    drawn, tables, klass
):
    """a: the share per arm of the class (``share_per_arm_<class>``; the
    arms of the other patches' wells are four in the made-up tables, so the
    summed share would show), each animal and the mean over the animals."""
    ax = figure.panel_axes(drawn, f"arrival_{klass}")
    over = tables["observed_shares__over_animals__animal"]
    column = f"share_per_arm_{klass}"
    rows = over[
        (over["kind"] == "SWR")
        & (over["axis"] == "arrival")
        & (over["state"] == "all")
        & over["point"].notna()
        & over[column].notna()
    ].sort_values("point")
    line = artist(ax, f"SWR|{klass}|all|mean")
    np.testing.assert_allclose(line.get_xdata(), rows["point"])
    np.testing.assert_allclose(line.get_ydata(), rows[column])
    # the first cell has too few events: no animal's line or mean is there
    for animal in ANIMALS:
        drawn_line = artist(ax, f"SWR|{klass}|all|{animal}")
        assert len(drawn_line.get_xdata()) == len(rows)


def test_a_d_and_f_draw_the_even_share_per_arm_named_once(drawn):
    """Every cell of a, d and f has the dashed line at 1/9, the share per arm
    of content spread evenly over the nine arms; "even" is written once, in
    a's middle cell; a's and f's y labels, and d's, say the share is per arm."""
    cells = [
        f"{axis}_{klass}"
        for axis in ("arrival", "leaving")
        for klass in figure.SHARE_CLASSES
    ] + [
        f"share_{k}_{stem}"
        for _, stem, _ in figure.REWARD_PAIRS
        for k in ("no_swr", "swr")
    ]
    named = []
    for name in cells:
        ax = figure.panel_axes(drawn, name)
        line = artist(ax, "even share")
        assert line.get_linestyle() == "--"
        np.testing.assert_allclose(line.get_ydata(), [1 / 9, 1 / 9])
        named += [t for t in ax.texts if t.get_gid() == "even share|label"]
    (label,) = named
    assert label.get_text() == "even"
    assert label.axes is figure.panel_axes(drawn, "arrival_previous")
    for name in ("arrival_current", "leaving_current", "share_no_swr_current"):
        assert (
            figure.panel_axes(drawn, name).get_ylabel() == "Share of content\nper arm"
        )


def test_panel_a_draws_both_states_alike_for_two_classes(drawn, tables):
    """a: for b's three classes, in b's order, a pair of cells (No SWR, SWR)
    from the 1 s table: rewarded solid and unrewarded dashed, each with
    every animal's line and the mean; an animal's missing cell a gap in its
    line; one y axis from 0 for the six cells holding every line, labeled at
    the first cell only; the time axis 0 to 8 s; a title over each pair, b's
    title for the class."""
    from tests.support._content_series_summaries import GAP

    over = tables["observed_shares_by_second__over_animals__animal"]
    assert [k for k, _, _ in figure.REWARD_PAIRS] == list(figure.SHARE_CLASSES)
    every = []
    for klass, stem, title in figure.REWARD_PAIRS:
        assert title.replace("\n", " ") == figure.SHARE_CLASSES[klass].replace(
            "\n", " "
        )
        cells = [
            figure.panel_axes(drawn, f"share_{k}_{stem}") for k in ("no_swr", "swr")
        ]
        for ax, kind in zip(cells, ("No SWR", "SWR"), strict=True):
            for state, style in (("rewarded", "-"), ("unrewarded", "--")):
                column = f"share_per_arm_{klass}"
                rows = over[
                    (over["kind"] == kind)
                    & (over["state"] == state)
                    & over["point"].notna()
                    & over[column].notna()
                ].sort_values("point")
                line = artist(ax, f"{kind}|{klass}|{state}|mean")
                np.testing.assert_allclose(line.get_xdata(), rows["point"])
                np.testing.assert_allclose(line.get_ydata(), rows[column])
                assert line.get_linestyle() == style
                for animal in ANIMALS:
                    thin = artist(ax, f"{kind}|{klass}|{state}|{animal}")
                    assert thin.get_linestyle() == style
            # the gap: a1's unrewarded third cell has no share, not joined over
            gap = artist(ax, f"{kind}|{klass}|{GAP[1]}|{GAP[0]}")
            assert np.isnan(np.asarray(gap.get_ydata(), dtype=float)[GAP[2]])
            assert not any("band" in (a.get_gid() or "") for a in ax.get_children())
            assert ax.get_xlim() == (0, figure.REWARD_AXIS[0])
            assert ax.get_xscale() == "linear"
        # the pair titles are on the pair's first cell (part of the panel)
        assert title in [t.get_text() for ax in drawn.axes for t in ax.texts]
        every += cells
    low, high = every[0].get_ylim()
    assert low == 0 and {ax.get_ylim() for ax in every} == {(low, high)}
    # to just above the means within the time axis (the lead, 2026-12-03)
    assert high == pytest.approx(figure.HEADROOM * _mean_top(every))
    assert every[0].get_ylabel() == "Share of content\nper arm"
    for ax in every[1:]:
        assert not ax.yaxis.get_tick_params()["labelleft"]
        assert ax.get_ylabel() == ""


def test_the_model_panels_draw_the_joint_models_rows(drawn, tables):
    assert_values(
        figure.panel_axes(drawn, "role_current"),
        tables,
        "role_current",
        "per_raw_unit",
        "joint",
    )
    assert_values(
        figure.panel_axes(drawn, "previous_same"),
        tables,
        cs.PREV_SELF,
        "per_raw_unit",
        "joint:prev",
    )
    # e: each kind's observed recency share, the mean where every animal has one
    over = tables["observed_recency_shares__over_animals__animal"]
    for kind in ("No SWR", "SWR"):
        # the open last cell (no point) is not drawn
        rows = over[
            (over["kind"] == kind)
            & np.isfinite(over["share"])
            & np.isfinite(over["point"])
        ]
        line = artist(figure.panel_axes(drawn, "recency"), f"{kind}|mean")
        np.testing.assert_allclose(line.get_xdata(), rows.sort_values("point")["point"])
        np.testing.assert_allclose(line.get_ydata(), rows.sort_values("point")["share"])


#: The prefixes of the rates stage's tables.
RATES = ("observed", "content", "previous_arm_ratio", "successive_overlap")


def test_a_rates_table_not_read_whole_is_refused(tables, tmp_path):
    run = {k: v for k, v in tables.items() if not k.startswith(RATES + ("heldout",))}
    run_dir = write_run(tmp_path / "run", run)
    folder = run_dir / "heldout" / "settings" / "summary"
    folder.mkdir(parents=True)
    tables["heldout_gains"].to_parquet(folder / "gains.parquet")
    tables["heldout_gain_summary"].to_parquet(folder / "gain_summary.parquet")
    rates = {k: v.copy() for k, v in tables.items() if k.startswith(RATES)}
    rates["observed_shares"]["partial"] = True
    rates_dir = write_run(tmp_path / "rates", rates)
    read = figure.read_inputs(
        run_dir,
        write_run(
            tmp_path / "whole",
            {k: v for k, v in tables.items() if k.startswith(RATES)},
        ),
    )
    assert set(figure.TABLES) | set(figure.RATE_TABLES) | {
        figure.HELDOUT_GAINS,
        figure.HELDOUT_SUMMARY,
        figure.CURRENT_ARM_CURVES,
        f"{figure.CURRENT_ARM_CURVES}__over_animals__animal",
    } == set(read)
    with pytest.raises(ValueError, match="partial"):
        figure.read_inputs(run_dir, rates_dir)
    with pytest.raises(FileNotFoundError, match="lacks the summary"):
        figure.read_inputs(run_dir)  # the run has no rates stage


def test_panel_g_draws_one_marker_per_animal_and_its_entries_in_groups(drawn, tables):
    """One filled dot per animal and kind for each stored entry; the y axis
    linear within 0.001 of zero with ticks at its edges; partial named."""
    import pandas as pd

    ax = figure.panel_axes(drawn, "heldout")
    labels = [t.get_text().replace("\n", " ") for t in ax.get_xticklabels()]
    assert labels == [label for label, _ in figure.HELDOUT_ENTRIES]
    for label, comparison in figure.HELDOUT_ENTRIES:
        for kind in ("No SWR", "SWR"):
            (dots,) = [
                c for c in ax.collections
                if c.get_gid() == f"{label}|{kind}|{comparison}|animals"
            ]  # fmt: skip
            assert dots.get_facecolors()[:, 3].min() > 0  # filled
            assert len(dots.get_offsets()) == len(ANIMALS)
    centers = ax.get_xticks()
    steps = np.diff(centers)
    ends = list(figure.HELDOUT_GROUP_ENDS)
    assert (steps[ends] > np.delete(steps, ends).max()).all()  # group gaps
    assert ax.get_yscale() == "symlog"
    assert {-figure.GAIN_LINEAR, 0, figure.GAIN_LINEAR} <= set(ax.get_yticks())
    assert "partial" in ax.get_title()
    del pd


def test_the_group_of_arms_not_visited_recently_is_drawn_only_when_stored():
    """Decision C12's group of two terms: read when the summary has its
    comparison with the series' question, an empty entry without it; the
    group of a run made before 2026-12-03 (three terms, the uncertainty
    slope with them, under the same name) is not read as it."""
    import pandas as pd

    from continuum_swr_replay.analysis.replay_models.content import (
        content_series_comparison as csc,
    )

    name = "joint against joint without arms not visited recently"
    (declared,) = [c for c in csc.COMPARISONS if c.name == name]
    old = (
        "Are the arms not visited recently represented more: the recency curve, "
        "the uncertainty slope and the patch-switch curve together?"
    )
    for comparison, question, expected in (
        ("C1 against C0", csc.COMPARISONS[0].question, ()),
        (name, old, ()),
        (name, declared.question, ((name, False),)),
    ):
        summary = pd.DataFrame({"comparison": [comparison], "question": [question]})
        terms = dict(figure.heldout_terms(summary))
        assert terms["Arms not visited recently"] == expected


def test_a_run_without_the_group_draws_its_entry_empty_with_its_label(tables):
    """A summary of a run made before 2026-12-03 (the group's question is
    the old one): the entry keeps its place and label, with no dot."""
    summary = tables["heldout_gain_summary"].copy()
    group = summary["comparison"] == figure.NOT_VISITED_RECENTLY[1]
    summary.loc[group, "question"] = "the group of three terms"
    with matplotlib.rc_context():
        fig = figure.generate_figure({**tables, "heldout_gain_summary": summary})
    try:
        ax = figure.panel_axes(fig, "heldout")
        labels = [t.get_text().replace("\n", " ") for t in ax.get_xticklabels()]
        assert labels == [label for label, _ in figure.HELDOUT_ENTRIES]
        label = figure.NOT_VISITED_RECENTLY[0]
        assert not any(
            (c.get_gid() or "").startswith(f"{label}|") for c in ax.collections
        )
    finally:
        plt.close(fig)


def _mean_top(axes) -> float:
    """The largest value of the axes' mean lines within their x limits."""
    return max(
        y
        for ax in axes
        for line in ax.lines
        if (line.get_gid() or "").endswith("|mean")
        for x, y in zip(line.get_xdata(), line.get_ydata(), strict=True)
        if np.isfinite(y) and x <= ax.get_xlim()[1]
    )


def test_the_observed_axes_follow_the_means_and_mark_an_animals_excursion(tables):
    """a and f (one axis) and d: an animal's share far above the means in one
    cell does not raise the axis (the means' largest value times the
    headroom); its line is marked once where it leaves (the lead,
    2026-12-03)."""
    shares = tables["observed_shares"].copy()
    by_second = tables["observed_shares_by_second"].copy()
    for table, state in ((shares, "all"), (by_second, "rewarded")):
        where = (
            (table["animal"] == "a2")
            & (table["kind"] == "SWR")
            & (table["axis"] == "arrival")
            & (table["state"] == state)
            & (table["point"] > 3)
            & (table["point"] < 4)
        )
        table.loc[where, "share_per_arm_current"] = 5.0
    with matplotlib.rc_context():
        fig = figure.generate_figure(
            {
                **tables,
                "observed_shares": shares,
                "observed_shares_by_second": by_second,
            }
        )
    try:
        a_f = [
            figure.panel_axes(fig, n) for n in (*figure.JOINED[0], *figure.JOINED[4])
        ]
        d = [figure.panel_axes(fig, n) for n in figure.JOINED[2]]
        for cells, name, state in (
            (a_f, "arrival_current", "all"),
            (d, "share_swr_current", "rewarded"),
        ):
            top = figure.HEADROOM * _mean_top(cells)
            for ax in cells:
                assert ax.get_ylim() == (0, pytest.approx(top))
            ax = figure.panel_axes(fig, name)
            gids = [line.get_gid() or "" for line in ax.lines]
            assert gids.count(f"SWR|current|{state}|a2|off axis") == 1, name
    finally:
        plt.close(fig)


def test_d_names_the_reward_states_once_where_the_lines_leave_room(drawn):
    legends = [ax.get_legend() for ax in drawn.axes if ax.get_legend()]
    (legend,) = legends
    assert legend.axes is figure.panel_axes(drawn, "share_swr_previous")
    assert [t.get_text() for t in legend.get_texts()] == ["Rewarded", "Unrewarded"]


# --- panel b's curve of the current arm ---------------------------------------------


def test_panel_b_draws_the_current_arm_curve_before_its_dots(drawn, tables):
    """b: a curve cell first (the current arm's odds against another well
    arm by the time since arrival, each kind's animals, mean and band, on a
    log axis with the line at 1), titled in the row's style, the panel's y
    label once; then the two dot cells as before, unlabeled."""
    from tests.support._rate_series_summaries import assert_curve

    assert figure.LAYOUT[0][3:6] == ("current_curve", "role_current", "role_previous")
    assert figure.JOINED[1] == figure.LAYOUT[0][3:6]
    ax = figure.panel_axes(drawn, "current_curve")
    for kind in ("No SWR", "SWR"):
        assert_curve(
            ax, tables, figure.CURRENT_ARM_CURVES, "point", kind, axis=figure.cs.ARRIVAL
        )
    assert ax.get_yscale() == "log" and ax.get_xlim() == (0, 8)
    assert ax.get_title() == "Model: current arm,\nover the visit"
    assert ax.get_ylabel() == figure.ODDS_LABEL
    for name in ("role_current", "role_previous"):
        assert figure.panel_axes(drawn, name).get_ylabel() == ""
    # a and b share the first row
    letters = _letters(drawn)
    assert letters["a"][1] == letters["b"][1]


def test_a_run_without_the_current_arm_curve_draws_its_cell_empty(tables, tmp_path):
    """A run made before the curve was stored: read without it, and the cell
    keeps its axes and title with a note."""
    name = figure.CURRENT_ARM_CURVES
    old = {k: v for k, v in tables.items() if not k.startswith(name)}
    with matplotlib.rc_context():
        fig = figure.generate_figure(old)
    try:
        ax = figure.panel_axes(fig, "current_curve")
        assert not ax.lines[:-1] or all(
            (line.get_gid() or "").startswith("not") or line.get_linestyle() == "--"
            for line in ax.lines
        )
        assert [t.get_text() for t in ax.texts if t.get_gid() == "not in this run"] == [
            "Not in\nthis run"
        ]
        assert ax.get_title() == "Model: current arm,\nover the visit"
    finally:
        plt.close(fig)
    # read_inputs reads it only when the run has it
    run = {k: v for k, v in tables.items() if k in figure.TABLES or k.startswith(name)}
    run_dir = write_run(tmp_path / "run", run)
    folder = run_dir / "heldout" / "settings" / "summary"
    folder.mkdir(parents=True)
    tables["heldout_gains"].to_parquet(folder / "gains.parquet")
    tables["heldout_gain_summary"].to_parquet(folder / "gain_summary.parquet")
    rates = write_run(tmp_path / "rates", {k: tables[k] for k in figure.RATE_TABLES})
    assert name in figure.read_inputs(run_dir, rates)
    for suffix in ("", "__over_animals__animal"):
        (run_dir / "summaries" / f"{name}{suffix}.parquet").unlink()
    assert name not in figure.read_inputs(run_dir, rates)


# --- the reward row's layouts (the lead, 2026-12-03) ---------------------------------


def test_the_default_reward_row_is_the_present_layout():
    layout = figure.figure_layout()
    assert figure.REWARD_ROW == "present"
    assert layout.rows is figure.LAYOUT and layout.joined is figure.JOINED
    assert layout.pairs == figure.REWARD_PAIRS
    with pytest.raises(ValueError, match="reward_row"):
        figure.figure_layout("C")


def test_d_follows_b_s_form(drawn):
    """d: the curve first, then the dots, on the curve's odds axis, the y
    label once and the dots without tick labels, the two cells close."""
    curve = figure.panel_axes(drawn, "reward_curve")
    dots = figure.panel_axes(drawn, "reward_level")
    assert curve.get_ylim() == dots.get_ylim() == (0.25, 4)
    assert curve.get_ylabel() and dots.get_ylabel() == ""
    assert not dots.yaxis.get_tick_params()["labelleft"]
    assert ("reward_curve", "reward_level") in figure.CLOSE
    assert dots.get_position().x0 > curve.get_position().x1


@pytest.mark.parametrize("reward_row", ["A", "B"])
def test_each_reward_row_variant_builds_with_c_and_d_on_one_row(tables, reward_row):
    """A and B: c's pairs (all three in A; the current arm's and the other
    patches' in B) and d on one row, the letters a to i in reading order,
    inside the journal's limits; ``generate_figure`` checks the placement."""
    with matplotlib.rc_context():
        figure_utilities.set_figure_defaults(context="paper")
        set_publication_style()
        matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        fig = figure.generate_figure(tables, reward_row)
    try:
        layout = figure.figure_layout(reward_row)
        stems = ["current", "previous", "other"] if reward_row == "A" else [
            "current", "other"
        ]  # fmt: skip
        assert layout.rows[1] == (
            *(f"share_{k}_{s}" for s in stems for k in ("no_swr", "swr")),
            "reward_curve",
            "reward_level",
        )
        letters = _letters(fig)
        assert sorted(letters) == list("abcdefghi")
        assert letters["c"][1] == letters["d"][1]
        assert letters["e"][1] == letters["f"][1]
        check_journal_limits(fig)
        for name in layout.rows[1]:
            figure.panel_axes(fig, name, reward_row)
    finally:
        plt.close(fig)
