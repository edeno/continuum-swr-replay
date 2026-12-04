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
    """Panel h's entries, each with its one comparison, as stored."""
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


def test_eight_letters_top_to_bottom_inside_the_limits(drawn):
    """a (where the content is), b (each class), c (reward), d (the model's
    summaries in one row), e, f and g (successive events, the previous
    event's model, the longer history), h the held-out gains across the
    width (the lead, 2026-12-04): a row's letters at one height, the rows'
    first letters in one column."""
    letters = _letters(drawn)
    assert sorted(letters) == list("abcdefgh")
    from continuum_swr_replay.reported.questions import FIGURES

    assert FIGURES["5"].panels == "abcdefgh"
    assert [len(row) for row in figure.LAYOUT] == [5, 6, 6, 4, 4, 1]
    assert len({letters[k][1] for k in "efg"}) == 1
    tops = [letters[k][1] for k in "abcdeh"]
    assert tops == sorted(tops, reverse=True) and len(set(tops)) == 6
    assert len({letters[k][0] for k in "abcdeh"}) == 1
    heldout = figure.panel_axes(drawn, "heldout").get_position()
    first = figure.panel_axes(drawn, figure.LAYOUT[0][0]).get_position()
    assert heldout.x0 == pytest.approx(first.x0)
    assert drawn.get_figwidth() == 6.5
    check_journal_limits(drawn)


def test_panel_e_draws_successive_events_against_chance(drawn, tables):
    """e: each kind's stored overlap less chance, 0 to 2 s, the dashed line
    at 0; f the model's two cells beside it."""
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
    assert ax.get_ylabel() == "Overlap with the\nprevious event,\nless chance"
    for name in ("previous_same", "previous_other"):
        figure.panel_axes(drawn, name)  # both model cells stay in Figure 5


def test_d_is_one_row_of_the_models_summaries(drawn, tables):
    """d: the two role levels (close, one odds axis labeled once), the
    leaving contrast and the reward effect at the events' times, each on the
    curves' odds axis with its own label (the curves by the clocks are the
    supplement's, S5k to m)."""
    assert figure.LAYOUT[3] == (
        "role_current",
        "role_previous",
        "leaving_level",
        "reward_level",
    )
    assert figure.JOINED[3] == figure.LAYOUT[3] and figure.LAYOUT[3][:2] in figure.CLOSE
    for name, estimand in (
        ("role_current", "role_current"),
        ("role_previous", "role_previous"),
        ("leaving_level", "leaving_quarter_s_vs_2_s"),
        ("reward_level", "rew_at_event_times"),
    ):
        ax = figure.panel_axes(drawn, name)
        assert ax.get_ylim() == figure.CURVE_ODDS[:2]
        assert_values(ax, tables, estimand, "per_raw_unit", "joint")
    roles = [figure.panel_axes(drawn, n) for n in figure.LAYOUT[3][:2]]
    assert roles[0].get_ylabel() == figure.ODDS_LABEL and not roles[1].get_ylabel()
    assert not roles[1].yaxis.get_tick_params()["labelleft"]
    assert figure.panel_axes(drawn, "reward_level").get_ylabel() == (
        figure.REWARD_ODDS_LABEL
    )
    leaving = figure.panel_axes(drawn, "leaving_level")
    assert leaving.get_ylabel() == "Odds ratio"
    assert leaving.get_title() == "Last 0.25 s vs\n2 s before leaving"
    names = {c for row in figure.LAYOUT for c in row}
    for moved in ("current_curve", "current_difference", "reward_curve"):
        assert moved not in names


def test_the_class_titles_are_the_same_in_b_c_and_d(drawn):
    """b's group titles, c's pair titles and d's role titles name the classes
    in the same words (:data:`SHARE_CLASSES`; b's on one line, the other
    patches'); each group's title of b and c in the class's color."""
    names = {k: v.replace("\n", " ") for k, v in figure.SHARE_CLASSES.items()}
    texts = {t.get_text().replace("\n", " ") for ax in drawn.axes for t in ax.texts}
    assert set(names.values()) <= texts
    for klass, stem, title in figure.B_GROUPS:
        assert title.startswith(names[klass])
        assert title in texts
        for cell, gid in (
            (f"class_{stem}_arrival", f"{stem}|group title"),
            (f"share_no_swr_{stem}", f"{stem}|pair title"),
        ):
            (text,) = [
                t for t in figure.panel_axes(drawn, cell).texts if t.get_gid() == gid
            ]
            assert (
                matplotlib.colors.to_hex(text.get_color())
                == figure.ARM_CLASS_COLORS[klass]
            )
    for name, klass in (("role_current", "current"), ("role_previous", "previous")):
        title = figure.panel_axes(drawn, name).get_title()
        assert title.replace("\n", " ") == names[klass]


def _merged(tables):
    return figure.merged_share_tables(tables)


def test_the_first_cells_are_merged_by_the_rule_in_every_share_table(tables):
    """The made-up tables hold 5 events per animal in a clock's first cell
    and 30 in the others: the first cells merge to 1 s after arrival (0.5 s
    cells, 8 s drawn), 0.5 s before leaving (0.25 s cells, 3 s drawn) and 2 s
    in c's cells of 1 s; the fitted shares in the data's cells."""
    merged = _merged(tables)
    ends = merged["first_cell_ends"]
    for table, axis, end in (
        ("observed_shares", "arrival", 1.0),
        ("observed_shares", "leaving", 0.5),
        ("observed_shares_by_second", "arrival", 2.0),
    ):
        rows = ends[(ends["table"] == table) & (ends["axis"] == axis)]
        assert set(rows["first_cell_end_s"]) == {end}, (table, axis)
        for name in (table, table.replace("observed", "fitted")):
            first = merged[name]
            first = first[(first["axis"] == axis) & (first["cell_start_s"] == 0)]
            assert set(first["cell_end_s"]) == {end}
    # the length axis is no clock: not merged
    length = merged["observed_shares"]
    assert (length.loc[length["axis"] == "length", "cells_merged"] == 1).all()


def test_panel_a_stacks_the_six_classes_per_kind_and_clock(drawn, tables):
    """a: for each kind and clock the six classes stacked
    (``plain_shares.stacked_class_shares`` of the merged shares, every
    event), in their colors, the first cell flat from the clock's zero; the y
    axis 0 to 1, labeled at the first cell; the legend names the six classes,
    top band first."""
    from continuum_swr_replay.analysis.replay_models.content import plain_shares as ps

    merged = _merged(tables)
    stacked = ps.stacked_class_shares(merged["observed_shares"])
    for kind, key in (("No SWR", "no_swr"), ("SWR", "swr")):
        for clock in ("arrival", "leaving"):
            ax = figure.panel_axes(drawn, f"stack_{key}_{clock}")
            areas = [
                c for c in ax.collections if (c.get_gid() or "").endswith("|stacked")
            ]
            assert [a.get_gid() for a in areas] == [
                f"{kind}|{c}|{clock}|stacked" for c in figure.ARM_CLASS_COLORS
            ]
            for area, color in zip(
                areas, figure.ARM_CLASS_COLORS.values(), strict=True
            ):
                assert matplotlib.colors.to_hex(area.get_facecolor()[0]) == color
            rows = stacked[
                (stacked["kind"] == kind)
                & (stacked["state"] == "all")
                & (stacked["axis"] == clock)
                & stacked["point"].notna()
            ]
            total = rows[[f"share_{c}" for c in ps.ARM_CLASSES]].sum(axis=1)
            top = areas[-1].get_paths()[0].vertices[:, 1].max()
            assert top == pytest.approx(total.max())
            xs = areas[0].get_paths()[0].vertices[:, 0]
            assert xs.min() == 0  # the merged first cell drawn from zero
            assert ax.get_ylim() == (0, 1)
    assert figure.panel_axes(drawn, "stack_no_swr_arrival").get_ylabel() == (
        "Share of content"
    )
    legend = figure.panel_axes(drawn, figure.LAYOUT[0][3]).get_legend()
    assert [t.get_text() for t in legend.get_texts()] == [
        figure.CLASS_NAMES[c] for c in reversed(figure.ARM_CLASS_COLORS)
    ]


@pytest.mark.parametrize(
    "klass,stem", [("current", "current"), ("leaf_other_patches", "other")]
)
def test_panel_b_draws_each_class_share_in_merged_cells(drawn, tables, klass, stem):
    """b: the share of content on the class (``share_<class>``: the arms of
    wells in the other patches together, four in the made-up tables, so
    the per-arm share would show), each animal and the mean over the
    animals of the merged tables, the first cell flat from the clock's zero;
    the model thin and dark."""
    merged = _merged(tables)
    over = merged["observed_shares__over_animals__animal"]
    fitted = merged["fitted_shares__over_animals__animal"]
    column = f"share_{klass}"
    for clock in ("arrival", "leaving"):
        ax = figure.panel_axes(drawn, f"class_{stem}_{clock}")
        for kind in ("No SWR", "SWR"):
            for table, end in ((over, "mean"), (fitted, "model")):
                rows = table[
                    (table["kind"] == kind)
                    & (table["axis"] == clock)
                    & (table["state"] == "all")
                    & table["point"].notna()
                    & table[column].notna()
                ].sort_values("point")
                line = artist(ax, f"{kind}|{klass}|all|{end}")
                x, y = line.get_xdata(), line.get_ydata()
                first = rows.iloc[0]
                np.testing.assert_allclose(x[:2], [0, first["cell_end_s"]])
                np.testing.assert_allclose(y[:2], [first[column]] * 2)
                np.testing.assert_allclose(x[2:], rows["point"].iloc[1:])
                np.testing.assert_allclose(y[2:], rows[column].iloc[1:])
            mean = artist(ax, f"{kind}|{klass}|all|mean")
            model = artist(ax, f"{kind}|{klass}|all|model")
            assert model.get_color() == figure.MODEL_COLOR
            assert model.get_linewidth() < mean.get_linewidth() / 1.5
            for animal in ANIMALS:
                artist(ax, f"{kind}|{klass}|all|{animal}")


def test_b_and_c_draw_each_classs_even_share(drawn):
    """b's and c's cells: the dashed even share of the class, its mean
    number of arms over nine (four arms for the other patches' wells in the
    made-up tables: 4/9); "even" named in b's arrival cells where its level
    is new (the first group and the other patches' arms);
    one y axis for b from 0 to at least 0.75, labeled once."""
    level = {"current": 1 / 9, "previous": 1 / 9, "other": 4 / 9}
    named = []
    for _, stem, _ in figure.B_GROUPS:
        cells = [f"class_{stem}_{clock}" for clock in ("arrival", "leaving")]
        cells += [f"share_{k}_{stem}" for k in ("no_swr", "swr")]
        for name in cells:
            ax = figure.panel_axes(drawn, name)
            line = artist(ax, "even share")
            assert line.get_linestyle() == "--"
            np.testing.assert_allclose(line.get_ydata(), [level[stem]] * 2)
            named += [ax for t in ax.texts if t.get_gid() == "even share|label"]
    assert named == [
        figure.panel_axes(drawn, f"class_{stem}_arrival")
        for stem in ("current", "other")
    ]
    b = [figure.panel_axes(drawn, n) for n in figure.LAYOUT[1]]
    assert {ax.get_ylim() for ax in b} == {b[0].get_ylim()}
    assert b[0].get_ylim()[0] == 0 and b[0].get_ylim()[1] >= figure.B_TOP
    assert b[0].get_ylabel() == "Share of content"
    assert all(not ax.get_ylabel() for ax in b[1:])


def test_b_and_c_shade_the_first_second_named_once(drawn):
    shaded = [
        name
        for name in (*figure.LAYOUT[1], *figure.LAYOUT[2])
        if any(
            p.get_gid() == "few events" for p in figure.panel_axes(drawn, name).patches
        )
    ]
    assert shaded == [
        *(n for n in figure.LAYOUT[1] if n.endswith("arrival")),
        *figure.LAYOUT[2],
    ]
    notes = [
        t for ax in drawn.axes for t in ax.texts if t.get_gid() == "few events|label"
    ]
    assert len(notes) == 1 and notes[0].get_text().strip() == "few events"


def test_panel_c_draws_both_states_alike_for_each_class(drawn, tables):
    """c: for b's three classes, in b's order, a pair of cells (No SWR, SWR)
    from the 1 s table merged: rewarded solid and unrewarded dashed, each
    with every animal's line and the mean, the first cell flat; an animal's
    missing cell a gap in its line; one y axis from 0 for the six cells
    holding every line, labeled at the first cell only; the time axis 0 to
    8 s; a title over each pair, the class's."""
    from tests.support._content_series_summaries import GAP

    over = _merged(tables)["observed_shares_by_second__over_animals__animal"]
    assert [k for k, _, _ in figure.REWARD_PAIRS] == list(figure.SHARE_CLASSES)
    every = []
    for klass, stem, title in figure.REWARD_PAIRS:
        assert title == figure.SHARE_CLASSES[klass]
        cells = [
            figure.panel_axes(drawn, f"share_{k}_{stem}") for k in ("no_swr", "swr")
        ]
        for ax, kind in zip(cells, ("No SWR", "SWR"), strict=True):
            for state, style in (("rewarded", "-"), ("unrewarded", "--")):
                column = f"share_{klass}"
                rows = over[
                    (over["kind"] == kind)
                    & (over["state"] == state)
                    & over["point"].notna()
                    & over[column].notna()
                ].sort_values("point")
                line = artist(ax, f"{kind}|{klass}|{state}|mean")
                np.testing.assert_allclose(line.get_xdata()[2:], rows["point"].iloc[1:])
                np.testing.assert_allclose(line.get_ydata()[1:], rows[column])
                assert line.get_xdata()[0] == 0
                assert line.get_linestyle() == style
                for animal in ANIMALS:
                    thin = artist(ax, f"{kind}|{klass}|{state}|{animal}")
                    assert thin.get_linestyle() == style
            # the gap: a1's unrewarded third cell (the second after the merged
            # first) has no share, not joined over
            gap = artist(ax, f"{kind}|{klass}|{GAP[1]}|{GAP[0]}")
            assert np.isnan(np.asarray(gap.get_ydata(), dtype=float)).any()
            assert ax.get_xlim() == (0, figure.REWARD_AXIS[0])
            assert ax.get_title() == kind  # the narrow cells name the kind
        every += cells
    low, high = every[0].get_ylim()
    assert low == 0 and {ax.get_ylim() for ax in every} == {(low, high)}
    assert high == pytest.approx(figure.HEADROOM * _mean_top(every))
    assert every[0].get_ylabel() == "Share of content"
    for ax in every[1:]:
        assert not ax.yaxis.get_tick_params()["labelleft"]
    labeled = [ax for ax in every if ax.get_xlabel()]
    assert [ax.get_xlabel() for ax in labeled] == ["Time since arrival (s)"]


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
        *figure.FITTED_TABLES,
        *figure.FITTED_RECENCY_TABLES,
    } == set(read)
    with pytest.raises(ValueError, match="partial"):
        figure.read_inputs(run_dir, rates_dir)
    with pytest.raises(FileNotFoundError, match="lacks the summary"):
        figure.read_inputs(run_dir)  # the run has no rates stage


def test_panel_h_draws_one_marker_per_animal_and_its_entries_in_groups(drawn, tables):
    """One filled dot per animal and kind for each stored entry; the y axis
    linear within 0.001 of zero with ticks at its edges; no "partial" in the
    title, though the summary is marked partial (the made-up day units are
    not scored): the panel draws the animal units, and the drawing refuses
    one without its value."""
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
    assert tables[figure.HELDOUT_SUMMARY]["partial"].all()
    assert ax.get_title() == "Prediction of held-out events"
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
    """b (from 0 to just above the means, at least 0.75) and c (to just
    above the means): an animal's share far above the means in one cell
    raises the axis only as far as it raises the mean;
    its line is marked once where it leaves (the lead, 2026-12-03)."""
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
        table.loc[where, "share_current"] = 5.0
    with matplotlib.rc_context():
        fig = figure.generate_figure(
            {
                **tables,
                "observed_shares": shares,
                "observed_shares_by_second": by_second,
            }
        )
    try:
        b = [figure.panel_axes(fig, n) for n in figure.LAYOUT[1]]
        c = [figure.panel_axes(fig, n) for n in figure.LAYOUT[2]]
        for cells, name, state, top in (
            (
                b,
                "class_current_arrival",
                "all",
                max(figure.B_TOP, figure.HEADROOM * _mean_top(b)),
            ),
            (c, "share_swr_current", "rewarded", figure.HEADROOM * _mean_top(c)),
        ):
            for ax in cells:
                assert ax.get_ylim() == (0, pytest.approx(top))
            ax = figure.panel_axes(fig, name)
            gids = [line.get_gid() or "" for line in ax.lines]
            assert gids.count(f"SWR|current|{state}|a2|off axis") == 1, name
    finally:
        plt.close(fig)


def test_c_names_the_reward_states_once_off_the_data(drawn):
    """c's key: once, under its last cell's axis (no line passes there), at
    c's right end."""
    last = figure.panel_axes(drawn, "share_swr_other")
    legend = last.get_legend()
    assert legend.axes is last
    assert [t.get_text() for t in legend.get_texts()] == [
        "Rewarded",
        "Unrewarded",
        "Model",
    ]
    drawn.draw_without_rendering()
    box = legend.get_window_extent()
    cell = last.get_window_extent()
    assert box.y1 < cell.y0 and box.x1 == pytest.approx(cell.x1, abs=2)


def test_a_and_b_pairs_sit_close_and_e_f_g_read_in_one_row(drawn):
    """a's and b's pairs of clocks: the time since arrival wider than until
    leaving, the two close (the leaving cell without a y axis of its own);
    e close to f, f farther from g; e's, f's and g's titles near one
    height."""
    for row in (figure.LAYOUT[0][:4], figure.LAYOUT[1]):
        for arrival, leaving in zip(row[::2], row[1::2], strict=True):
            pa, pl = (
                figure.panel_axes(drawn, n).get_position() for n in (arrival, leaving)
            )
            assert pa.width > pl.width
            assert pl.x0 - pa.x1 < 0.3 * pl.width
            ax = figure.panel_axes(drawn, leaving)
            assert not ax.spines["left"].get_visible()
            assert ax.get_xlim() == (3, 0)
    e, f0, f1, g = (
        figure.panel_axes(drawn, n).get_position() for n in figure.LAYOUT[4]
    )
    assert f0.x0 - e.x1 < g.x0 - f1.x1
    titles = [
        figure.panel_axes(drawn, n).title.get_window_extent().y0
        for n in figure.LAYOUT[4][:3]
    ]
    assert max(titles) - min(titles) < 1


# --- the model's fitted share beside the data (the lead, 2026-12-03) ---------------


def _model_line(ax, gid):
    return artist(ax, gid)


def test_c_draws_the_model_s_fitted_share_of_each_state(drawn, tables):
    """c: in each kind's cell the fitted share of each reward state, thin
    dark gray, rewarded solid and unrewarded dashed, in the data's merged
    cells; "Model" named once in b's key and once in c's."""
    by_second = _merged(tables)["fitted_shares_by_second__over_animals__animal"]
    for klass, stem, _ in figure.REWARD_PAIRS:
        for key, kind in (("no_swr", "No SWR"), ("swr", "SWR")):
            ax = figure.panel_axes(drawn, f"share_{key}_{stem}")
            for state, style in (("rewarded", "-"), ("unrewarded", "--")):
                rows = by_second[
                    (by_second["kind"] == kind)
                    & (by_second["state"] == state)
                    & by_second["point"].notna()
                    & by_second[f"share_{klass}"].notna()
                ].sort_values("point")
                line = artist(ax, f"{kind}|{klass}|{state}|model")
                np.testing.assert_allclose(line.get_ydata()[1:], rows[f"share_{klass}"])
                assert line.get_linestyle() == style
                assert line.get_color() == figure.MODEL_COLOR
                assert line.get_linewidth() < 1.0
    texts = [
        t.get_text()
        for ax in drawn.axes
        if ax.get_legend()
        for t in ax.get_legend().get_texts()
    ]
    assert texts.count("Model") == 2  # b's key and c's


def test_a_run_without_the_fitted_shares_draws_the_data_and_a_note(tables):
    old = {k: v for k, v in tables.items() if not k.startswith("fitted_")}
    with matplotlib.rc_context():
        fig = figure.generate_figure(old)
    try:
        lines = [line.get_gid() or "" for ax in fig.axes for line in ax.lines]
        assert not [g for g in lines if g.endswith("|model")]
        ax = figure.panel_axes(fig, "class_previous_leaving")
        assert [t.get_gid() for t in ax.texts if t.get_gid()] == [
            "model not in this run"
        ]
    finally:
        plt.close(fig)


def test_g_draws_the_model_s_fitted_recency_share_beside_the_data(drawn, tables):
    """g: each kind's fitted share over the animals in the observed recency
    cells (``fitted_recency_shares``), thin in a darker shade of the kind;
    a run without the table draws the data alone."""
    ax = figure.panel_axes(drawn, "recency")
    over = tables["fitted_recency_shares__over_animals__animal"]
    for kind in ("No SWR", "SWR"):
        rows = over[
            (over["kind"] == kind) & over["share"].notna() & over["point"].notna()
        ].sort_values("point")
        line = artist(ax, f"{kind}|model")
        np.testing.assert_allclose(line.get_ydata(), rows["share"])
        assert line.get_color() == figure.model_shade(figure.KINDS[kind])
        assert line.get_linewidth() < artist(ax, f"{kind}|mean").get_linewidth() / 1.5
    old = {k: v for k, v in tables.items() if not k.startswith("fitted_recency")}
    with matplotlib.rc_context():
        fig = figure.generate_figure(old)
    try:
        ax = figure.panel_axes(fig, "recency")
        assert not [
            line for line in ax.lines if (line.get_gid() or "").endswith("model")
        ]
    finally:
        plt.close(fig)
