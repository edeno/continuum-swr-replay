"""The content series' panels of Figures 5 and 6 and of the supplement S5
(``content_series_panels``) draw what the content series run's summary tables
hold, on made-up tables (``tests/support/_content_series_summaries.py``),
in the paper style and the font of a machine without Arial. The panels are
drawn on a gallery (``GALLERY``), a row each: the stack (S5r), the classes
by each visit clock (Figure 5b and 5c, the data), S5o (reward, the data), the
places' levels and reward (S5u, S5v) with the current arm's leaving curve
(Figure 5b, the model), the recency data (S5n), S5p (the held-out gains), the
shares around a patch switch (S5t) and the first-visit step (Figure 5a, the
model). Figure 5's own cells (the shares since a switch, a band's held-out
entry) are tested with its layout
(``tests/scripts/figures/test_generate_figure05.py``)."""

from __future__ import annotations

import types

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from continuum_swr_replay.analysis.replay_models.content import (
    comparison as csc,
)
from continuum_swr_replay.visualization import (
    content_series_panels,
    figure_utilities,
    series_figure_standards,
)
from continuum_swr_replay.visualization.publication_style import (
    set_publication_style,
)
from continuum_swr_replay.visualization.series_figure_standards import (
    cell_axes,
    grid_figure,
)
from tests.support._content_series_summaries import (
    ANIMALS,
    heldout_tables,
    summary_tables,
)
from tests.support._rate_series_summaries import (
    artist,
    assert_values,
)

P = content_series_panels
SFS = series_figure_standards

#: The classes' cells, the three by the time since arrival, then the three
#: by the time until leaving.
CLASS_CELLS = tuple(
    f"class_{stem}_{clock}" for clock in P.CLOCKS for stem in P.SHARE_STEMS
)

GALLERY = (
    (*P.STACK_CELLS, None),
    CLASS_CELLS,
    P.REWARD_SHARE_CELLS,
    (*P.PLACE_CELLS, P.REWARD_MODEL_CELL, "leaving_curve"),
    ("recency",),
    ("heldout",),
    P.SWITCH_CELLS,
    P.FIRST_VISIT_CELLS,
)
"""Every content panel of the gallery, one row each."""

JOINED = (
    P.STACK_CELLS,
    CLASS_CELLS[:3],
    CLASS_CELLS[3:],
    P.REWARD_SHARE_CELLS,
    P.PLACE_CELLS,
    P.SWITCH_CELLS,
    P.FIRST_VISIT_CELLS,
)
CLOSE = (
    *P.pairs(P.STACK_CELLS),
    CLASS_CELLS[:3],
    CLASS_CELLS[3:],
    *P.pairs(P.REWARD_SHARE_CELLS),
    P.PLACE_CELLS,
    *P.pairs(P.SWITCH_CELLS),
    P.FIRST_VISIT_CELLS,
)


def generate_gallery(tables):
    """Every moved content panel drawn once on :data:`GALLERY`, from the
    shares read in merged first cells (``merged_share_tables``)."""
    tables = P.merged_share_tables(tables)
    fig, axes = grid_figure(
        GALLERY,
        axes_height=0.6,
        row_gap=0.9,
        pair_gaps=dict.fromkeys(
            (
                *P.pairs(P.STACK_CELLS),
                *P.pairs(P.REWARD_SHARE_CELLS),
                *P.pairs(P.SWITCH_CELLS),
            ),
            0.22,
        ),
        cell_widths={0: (1.45, 1.0, 1.45, 1.0, 1.75)},
        joined=CLOSE,
    )
    P.draw_where(axes, tables)
    for k, clock in enumerate(P.CLOCKS):
        cells = [axes[name] for name in CLASS_CELLS[3 * k : 3 * k + 3]]
        P.draw_class_shares(cells, tables, clock)
    P.draw_reward_shares(axes, tables)
    P.draw_places(axes, tables)
    P.draw_clock_model(axes["leaving_curve"], tables, "leaving")
    P.draw_reward_model(axes, tables)
    P.draw_recency(axes["recency"], tables)
    P.draw_heldout_entries(axes["heldout"], tables)
    P.draw_switch_shares(axes, tables)
    P.draw_first_visit_places(axes, tables)
    return fig


#: The module's names, the gallery's layout and drawing, as the tests read
#: them (``figure.<name>``).
figure = types.SimpleNamespace(
    **{k: getattr(P, k) for k in dir(P) if not k.startswith("__")}
    | {
        "LAYOUT": GALLERY,
        "JOINED": JOINED,
        "CLOSE": CLOSE,
        "generate_figure": generate_gallery,
        "panel_axes": lambda fig, panel: cell_axes(fig, GALLERY, panel),
    }
)


def _entries():
    """S5p's entries, each with its one comparison, as stored."""
    return tuple((label, ((c, False),)) for label, c in P.HELDOUT_ENTRIES)


@pytest.fixture(scope="module")
def tables():
    return summary_tables() | heldout_tables(_entries())


@pytest.fixture(scope="module")
def drawn(tables):
    """The gallery drawn once in the paper style with DejaVu Sans."""
    with matplotlib.rc_context():
        figure_utilities.set_figure_defaults(context="paper")
        set_publication_style()
        matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        fig = generate_gallery(tables)
        yield fig
    plt.close(fig)


def test_f_is_one_row_of_the_models_summaries(drawn, tables):
    """S5u: the levels of the three places of the current patch (the current
    well's arm, the other well's arm, the trunk arm), each against the same
    arm in another patch (the lead, 2026-12-13), close on one odds axis
    (0.25 to 16) labeled once; S5v, the reward effect on the current arm at
    the events' times, on its own labeled odds axis (0.25 to 4); each title
    the contrast in plain words; the value cells' third group "Ratio, SWR to
    No SWR". Each place's own rows are drawn. Figure 5b's model cell: the
    current arm's curve by the time until leaving on the levels' odds axis,
    labeled as a value cell, the clock on one line."""
    from tests.support._rate_series_summaries import assert_curve

    assert figure.PLACE_CELLS == (
        "place_current_typical",
        "place_near_well_typical",
        "place_near_trunk",
    )
    assert figure.REWARD_MODEL_CELL == "reward_level"
    assert figure.PLACE_CELLS in figure.CLOSE
    cells = [figure.panel_axes(drawn, n) for n in figure.PLACE_CELLS]
    reward = figure.panel_axes(drawn, "reward_level")
    for ax in cells:
        assert ax.get_ylim() == figure.SUMMARY_ODDS[:2] == (0.25, 16)
    assert reward.get_ylim() == (0.25, 4)
    assert cells[0].get_ylabel() == reward.get_ylabel() == "Odds ratio\nof content"
    assert not cells[1].get_ylabel() and not cells[2].get_ylabel()
    for ax in (cells[0], reward):
        assert ax.yaxis.get_tick_params()["labelleft"]
    for ax in cells[1:]:
        assert not ax.yaxis.get_tick_params()["labelleft"]
    for name, estimand in (
        ("place_current_typical", "place_current_typical"),
        ("place_near_well_typical", "place_near_well_typical"),
        ("place_near_trunk", "place_near_trunk"),
        ("reward_level", "rew_at_event_times:current"),
    ):
        ax = figure.panel_axes(drawn, name)
        assert_values(ax, tables, estimand, "per_raw_unit", "joint")
        assert [t.get_text() for t in ax.get_xticklabels()][-1] == (
            "Ratio,\nSWR to\nNo SWR"
        )
    # the curve: the current arm's leaving clock, each kind, as S5l draws it
    curve = figure.panel_axes(drawn, "leaving_curve")
    for kind in ("No SWR", "SWR"):
        assert_curve(
            curve, tables, figure.PLACE_CURVES, "point", kind,
            **{figure.CLOCK: figure.MODEL_CLOCKS["leaving"], "place": "current"},
        )  # fmt: skip
    assert curve.get_xlim() == (3, 0)
    assert curve.get_ylim() == figure.SUMMARY_ODDS[:2]
    assert curve.get_xlabel() == "Until leaving (s)"
    assert curve.get_ylabel() == SFS.VALUE_YLABELS["content"]
    assert curve.get_title() == "Model: arm of\nthe current well"
    assert cells[0].get_ylabel() == SFS.VALUE_YLABELS["content"]
    # one name per place (the lead, 2026-12-13): the classes' names of b
    assert [ax.get_title() for ax in (*cells, reward)] == [
        "Arm of the current well\nvs same arm, other patch",
        "Other well's arm, this patch\nvs same arm, other patch",
        "Trunk arm, this patch vs\nsame arm, other patch",
        "Arm of the current well:\nreward vs no reward",
    ]
    assert not hasattr(figure, "draw_leaving_level")
    assert not hasattr(figure, "draw_roles")
    names = {c for row in figure.LAYOUT for c in row}
    for moved in ("current_curve", "current_difference", "reward_curve"):
        assert moved not in names
    assert "role_previous" not in names


def test_the_class_titles_are_the_same_in_b_c_and_d(drawn):
    """The cells' titles of Figure 5b and 5c and S5o's pair titles name the
    classes in the same words (:data:`SHARE_CLASSES`, on two lines), each in
    the class's color. (S5u's titles state its contrasts,
    ``SUMMARY_TITLES``.)"""
    names = {k: v.replace("\n", " ") for k, v in figure.SHARE_CLASSES.items()}
    texts = {t.get_text().replace("\n", " ") for ax in drawn.axes for t in ax.texts}
    assert set(names.values()) <= texts
    for klass, stem, title in figure.B_GROUPS:
        assert title.startswith(names[klass])
        for clock in ("arrival", "leaving"):
            cell = figure.panel_axes(drawn, f"class_{stem}_{clock}")
            assert cell.get_title() == figure.SHARE_CLASSES[klass]
            assert (
                matplotlib.colors.to_hex(cell.title.get_color())
                == figure.ARM_CLASS_COLORS[klass]
            )
        (text,) = [
            t
            for t in figure.panel_axes(drawn, f"share_no_swr_{stem}").texts
            if t.get_gid() == f"{stem}|pair title"
        ]
        assert (
            matplotlib.colors.to_hex(text.get_color()) == figure.ARM_CLASS_COLORS[klass]
        )


def _merged(tables):
    return figure.merged_share_tables(tables)


def test_the_first_cells_are_merged_by_the_rule_in_every_share_table(tables):
    """The made-up tables hold 5 events per animal in a clock's first cell
    and 30 in the others: the first cells merge to 1 s after arrival (0.5 s
    cells, 8 s drawn), 0.5 s before leaving (0.25 s cells, 3 s drawn) and 2 s
    in S5o's cells of 1 s; S5o's fitted shares in the data's cells (the
    fitted shares by the visit clocks are drawn nowhere: not merged)."""
    merged = _merged(tables)
    ends = merged["first_cell_ends"]
    for table, axis, end in (
        ("observed_shares", "arrival", 1.0),
        ("observed_shares", "leaving", 0.5),
        ("observed_shares_by_second", "arrival", 2.0),
    ):
        rows = ends[(ends["table"] == table) & (ends["axis"] == axis)]
        assert set(rows["first_cell_end_s"]) == {end}, (table, axis)
        names = [table]
        if table == "observed_shares_by_second":
            names.append("fitted_shares_by_second")
        for name in names:
            first = merged[name]
            first = first[(first["axis"] == axis) & (first["cell_start_s"] == 0)]
            assert set(first["cell_end_s"]) == {end}
    # the length axis is no clock: not merged
    length = merged["observed_shares"]
    assert (length.loc[length["axis"] == "length", "cells_merged"] == 1).all()


def test_panel_a_stacks_the_five_places_per_kind_and_clock(drawn, tables):
    """a: for each kind and clock the five classes, the places, stacked
    (``plain_shares.stacked_class_shares`` of the merged shares, every
    event), in their colors, the first cell flat from the clock's zero; the y
    axis 0 to 1, labeled at the first cell; the legend names the five
    classes, top band first."""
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
    "klass,stem",
    [("current", "current"), ("near_well", "near_well"), ("far_well", "far_well")],
)
def test_panel_b_draws_each_class_share_in_merged_cells(drawn, tables, klass, stem):
    """b: the share of content on the class (``share_<class>``: the arms of
    wells in the other patches together, four in the made-up tables, so
    the per-arm share would show), each animal and the mean over the
    animals of the merged tables, the first cell flat from the clock's zero;
    the data alone: no model line (the lead, 2026-12-04)."""
    merged = _merged(tables)
    over = merged["observed_shares__over_animals__animal"]
    column = f"share_{klass}"
    for clock in ("arrival", "leaving"):
        ax = figure.panel_axes(drawn, f"class_{stem}_{clock}")
        assert not [
            line for line in ax.lines if (line.get_gid() or "").endswith("|model")
        ]
        assert ax.get_legend() is None
        for kind in ("No SWR", "SWR"):
            for table, end in ((over, "mean"),):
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
            for animal in ANIMALS:
                artist(ax, f"{kind}|{klass}|all|{animal}")


def test_b_and_c_draw_each_classs_even_share(drawn):
    """b's and c's cells: the dashed even share of the class, its mean
    number of arms over nine (four arms for the other patches' wells in the
    made-up tables: 4/9) in every cell, not named in these cells (the
    caption names it; S5t names it once); one y axis for each clock's three
    cells, from 0 to at least 0.75, labeled once."""
    level = {"current": 1 / 9, "near_well": 1 / 9, "far_well": 4 / 9}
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
    assert named == []
    for cells in (CLASS_CELLS[:3], CLASS_CELLS[3:]):
        b = [figure.panel_axes(drawn, n) for n in cells]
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
    assert [ax.get_xlabel() for ax in labeled] == ["Since\narrival (s)"]


def test_the_model_panels_draw_the_joint_models_rows(drawn, tables):
    assert_values(
        figure.panel_axes(drawn, "place_current_typical"),
        tables,
        "place_current_typical",
        "per_raw_unit",
        "joint",
    )
    # e: each kind's observed recency share, the mean where every animal has
    # one, by the visits since the arm's last visit (the stored count less 1)
    over = tables["observed_recency_shares__over_animals__animal"]
    for kind in ("No SWR", "SWR"):
        # the open last cell (no point) is not drawn
        rows = over[
            (over["kind"] == kind)
            & np.isfinite(over["share"])
            & np.isfinite(over["point"])
        ]
        line = artist(figure.panel_axes(drawn, "recency"), f"{kind}|mean")
        np.testing.assert_allclose(
            line.get_xdata(), rows.sort_values("point")["point"] - 1
        )
        np.testing.assert_allclose(line.get_ydata(), rows.sort_values("point")["share"])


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
    linear, limits, ticks = SFS.HELDOUT_AXIS
    assert list(ax.get_yticks()) == list(ticks) and ax.get_ylim() == limits
    assert {-linear, 0, linear} <= set(ax.get_yticks())
    assert ax.get_ylabel() == SFS.HELDOUT_YLABEL
    assert tables[figure.HELDOUT_SUMMARY]["partial"].all()
    assert ax.get_title() == "Prediction of held-out events"
    del pd


def test_the_group_of_arms_not_visited_recently_is_drawn_only_when_stored():
    """Decision C12's group (since 2026-12-11 Q-recency-and-switch's adjusted
    reading): read when the summary has its comparison with the series'
    question, an empty entry without it; a group stored with another question
    under the same name is not read as it."""
    import pandas as pd

    from continuum_swr_replay.analysis.replay_models.content import (
        comparison as csc,
    )

    name = csc.NOT_VISITED_RECENTLY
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
        assert terms["Recent visits and patch switch"] == expected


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
        b = [figure.panel_axes(fig, n) for n in CLASS_CELLS[:3]]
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
            assert not any(gid.endswith("|off axis") for gid in gids), name
            assert f"SWR|current|{state}|a2" in gids, name
    finally:
        plt.close(fig)


def test_c_names_the_reward_states_once_off_the_data(drawn):
    """c's key: once, under its last cell's axis (no line passes there), at
    c's right end."""
    last = figure.panel_axes(drawn, "share_swr_far_well")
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


def test_the_pairs_of_clocks_sit_close(drawn):
    """The stacked shares' pairs of clocks: the time since arrival wider than
    until leaving, the two close (the leaving cell without a y axis of its
    own)."""
    for row in (figure.LAYOUT[0][:4],):
        for arrival, leaving in zip(row[::2], row[1::2], strict=True):
            pa, pl = (
                figure.panel_axes(drawn, n).get_position() for n in (arrival, leaving)
            )
            assert pa.width > pl.width
            assert pl.x0 - pa.x1 < 0.3 * pl.width
            ax = figure.panel_axes(drawn, leaving)
            assert not ax.spines["left"].get_visible()
            assert ax.get_xlim() == (3, 0)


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
    assert texts.count("Model") == 1  # S5o's key; Figure 5b has none


def test_a_run_without_the_fitted_shares_draws_the_data(tables):
    """S5o draws its model lines only when the run has the fitted shares by
    the second; without them the data alone, and no "Model" in its key."""
    old = {k: v for k, v in tables.items() if not k.startswith("fitted_")}
    with matplotlib.rc_context():
        fig = figure.generate_figure(old)
    try:
        lines = [line.get_gid() or "" for ax in fig.axes for line in ax.lines]
        assert not [g for g in lines if g.endswith("|model")]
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
        np.testing.assert_allclose(line.get_xdata(), rows["point"] - 1)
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


def test_each_figures_subset_of_entries_is_in_the_full_list():
    """Figure 5's entries, one in each of its panels a to d: the first-visit
    step (not one of S5p's), then three entries of ``HELDOUT_ENTRIES``
    (S5p's) with their comparisons; Figure 6g's are the two terms of S5p's
    previous-event entry, each a comparison of the series, against
    ``joint:prev`` without the term."""
    full = dict(P.HELDOUT_ENTRIES)
    labels = [
        "First visit in a new patch",
        "Until leaving",
        "Since arrival",
        P.NOT_VISITED_RECENTLY[0],
    ]
    assert [label for label, _ in csc.FIGURE5_HELDOUT_ENTRIES] == labels
    assert csc.FIGURE5_HELDOUT_ENTRIES[0] == csc.FIRST_VISIT_ENTRY
    assert csc.FIRST_VISIT_ENTRY[1] == csc.FIRST_VISIT_STEP.name
    assert csc.FIRST_VISIT_ENTRY[0] not in full
    assert all(full[label] == c for label, c in csc.FIGURE5_HELDOUT_ENTRIES[1:])
    names = {comparison.name for comparison in csc.COMPARISONS}
    assert all(c in names for _, c in csc.FIGURE5_HELDOUT_ENTRIES)
    assert [label for label, _ in csc.PREVIOUS_EVENT_TERM_ENTRIES] == [
        "The arms the previous event of the same kind represented",
        "The arms the previous event of the other kind represented",
    ]
    for (_, c), column in zip(
        csc.PREVIOUS_EVENT_TERM_ENTRIES,
        ("prev_self_arm", "prev_other_arm"),
        strict=True,
    ):
        assert c == f"joint:prev against joint:prev without {column}"
        assert c in names


def test_e_draws_each_class_share_by_the_visits_around_a_patch_switch(drawn, tables):
    """Figure 5e: for each class of b, the visits until a switch (0 at the
    right) then since, each kind's animals and the mean over the animals of
    the stored count shares, at their values, and a point on the mean at the
    first visit after the switch; the even share dashed in every cell, named
    once, right of the first group's second cell; one y axis of its own (not
    b's: the lead, 2026-12-13) from 0 to just above the mean lines, labeled
    once."""
    from continuum_swr_replay.visualization.series_figure_standards import (
        PATCH_COUNT_CELLS,
    )

    over = tables["observed_count_shares__over_animals__animal"]
    level = {"current": 1 / 9, "near_well": 1 / 9, "far_well": 4 / 9}
    named = []
    for klass, stem, _ in figure.B_GROUPS:
        for count in PATCH_COUNT_CELLS:
            ax = figure.panel_axes(drawn, f"switch_{stem}_{count}")
            for kind in ("No SWR", "SWR"):
                rows = over[(over["kind"] == kind) & (over["count"] == count)]
                rows = rows.sort_values("n")
                line = artist(ax, f"{kind}|{klass}|{count}|mean")
                np.testing.assert_allclose(line.get_xdata(), rows["n"])
                np.testing.assert_allclose(line.get_ydata(), rows[f"share_{klass}"])
                for animal in ANIMALS:
                    artist(ax, f"{kind}|{klass}|{count}|{animal}")
                points = [
                    line for line in ax.lines
                    if line.get_gid() == f"{kind}|{klass}|{count}|first visit"
                ]  # fmt: skip
                if "since" in count:
                    (point,) = points
                    first = rows[rows["n"] == 0]
                    np.testing.assert_allclose(point.get_xdata(), [0])
                    np.testing.assert_allclose(
                        point.get_ydata(), first[f"share_{klass}"]
                    )
                    assert point.get_color() == SFS.KINDS[kind]
                else:
                    assert not points
            even = artist(ax, "even share")
            np.testing.assert_allclose(even.get_ydata(), [level[klass]] * 2)
            named += [ax for t in ax.texts if t.get_gid() == "even share|label"]
            assert ax.get_xlim() == ((20, 0) if "until" in count else (0, 20))
    second = list(PATCH_COUNT_CELLS)[1]
    assert named == [figure.panel_axes(drawn, f"switch_current_{second}")]
    e = [figure.panel_axes(drawn, n) for n in figure.SWITCH_CELLS]
    top = max(
        y
        for ax in e
        for line in ax.lines
        if (line.get_gid() or "").endswith("|mean")
        for x, y in zip(line.get_xdata(), line.get_ydata(), strict=True)
        if min(ax.get_xlim()) <= x <= max(ax.get_xlim())
    )
    ((low, high),) = {ax.get_ylim() for ax in e}
    assert low == 0 and high == pytest.approx(figure.HEADROOM * top)
    assert e[0].get_ylabel() == "Share of content"
    assert all(not ax.get_ylabel() for ax in e[1:])


def test_f_draws_the_first_visit_steps_rows_by_place(drawn, tables):
    """Figure 5f: each place's first-visit step from joint:first-visit, a dot
    per animal and the summary for No SWR, SWR and their ratio, on one odds
    axis that holds them, labeled once."""
    from continuum_swr_replay.analysis.replay_models.content.models import (
        FIRST_VISIT_KEYS,
        FIRST_VISIT_MODEL,
    )

    cells = [figure.panel_axes(drawn, n) for n in figure.FIRST_VISIT_CELLS]
    for ax, estimand in zip(cells, FIRST_VISIT_KEYS.values(), strict=True):
        assert_values(ax, tables, estimand, "per_raw_unit", FIRST_VISIT_MODEL)
        assert ax.get_ylim() == pytest.approx(figure.FIRST_VISIT_ODDS[:2])
    assert cells[0].get_ylabel() and all(not ax.get_ylabel() for ax in cells[1:])
