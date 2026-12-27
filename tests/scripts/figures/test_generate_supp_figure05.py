"""The supplement to Figure 5 draws its panel a from made-up content rows, a
made-up posterior and the made-up stretch of the supplement to Figure 4's
tests, in the paper style and the font of a machine without Arial."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from continuum_swr_replay.reported.questions import FIGURES
from continuum_swr_replay.visualization import (
    content_covariate_diagram as ccd,
)
from continuum_swr_replay.visualization import (
    content_supplement_panels as panels,
)
from continuum_swr_replay.visualization.publication_style import (
    check_full_width,
)
from scripts.figures import generate_supp_figure05 as figure
from tests.support._content_rows import content_rows, posterior
from tests.support._covariate_rows import session_behavior, stretch


@pytest.fixture(scope="module")
def drawn(summary_tables):
    """The first page drawn once in the paper style with DejaVu Sans;
    ``generate_figure`` runs ``check_placement``."""
    the_stretch = stretch()
    behavior = session_behavior()
    with matplotlib.rc_context():
        matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        fig = figure.generate_figure(
            the_stretch,
            content_rows(the_stretch),
            behavior,
            posterior(behavior, the_stretch),
            summary_tables,
        )
        yield fig
    plt.close(fig)


def test_panels_a_and_r_lettered_at_one_left_edge_inside_the_limits(drawn):
    letters = {
        t.get_text(): t.get_position()
        for t in drawn.texts
        if len(t.get_text()) == 1 and t.get_fontweight() == "bold"
    }
    assert sorted(letters) == ["a", "r"]
    assert letters["a"][0] < 0.05 and letters["a"][1] > 0.9
    assert letters["r"][0] == pytest.approx(letters["a"][0])
    assert letters["r"][1] < letters["a"][1]
    check_full_width(drawn)
    assert drawn.get_figheight() * 2.54 <= 20.0


def test_panel_a_keeps_its_place_from_the_top_and_r_lies_under_it(drawn):
    """r is added under a: a's rows stand where they stood before, from the
    page's top, and every cell of r lies below a's drawn extent."""
    from continuum_swr_replay.visualization.panel_layout import drawn_extent

    height = drawn.get_figheight()
    rows = [ax for ax in drawn.axes if ax.get_label().count("|") == 1
            and ax.get_label().startswith("a|")]  # fmt: skip
    top = figure.TOP_IN
    for ax, (_, _, h) in zip(rows, ccd.TRACKS, strict=True):
        assert (1 - ax.get_position().y1) * height == pytest.approx(top)
        top += h + figure.GAP_IN
    cells = [ax for ax in drawn.axes if ax.get_label().startswith("r|")]
    assert [ax.get_label() for ax in cells] == [
        f"r|{name}" for name in figure.STACK_CELLS
    ]
    assert max(ax.get_position().y1 for ax in cells) < drawn_extent(drawn, rows).y0


def test_panel_r_stacks_the_five_places_per_kind_and_clock(drawn, summary_tables):
    """r draws ``draw_where``'s stack of the merged shares: in each cell the
    five places in order, the stack's top at the places' summed shares (one
    on real shares; the made-up ones need not sum to one)."""
    from continuum_swr_replay.analysis.replay_models.content import (
        plain_shares as ps,
    )
    from continuum_swr_replay.visualization.content_series_panels import (
        ARM_CLASS_COLORS,
        merged_share_tables,
    )

    stacked = ps.stacked_class_shares(
        merged_share_tables(summary_tables)["observed_shares"]
    )
    for kind in ("No SWR", "SWR"):
        for clock in ("arrival", "leaving"):
            key = "no_swr" if kind == "No SWR" else "swr"
            (ax,) = [a for a in drawn.axes if a.get_label() == f"r|stack_{key}_{clock}"]
            gids = [c.get_gid() for c in ax.collections
                    if (c.get_gid() or "").endswith("|stacked")]  # fmt: skip
            assert gids == [f"{kind}|{c}|{clock}|stacked" for c in ARM_CLASS_COLORS]
            rows = stacked[(stacked["kind"] == kind) & (stacked["state"] == "all")
                           & (stacked["axis"] == clock)
                           & stacked["point"].notna()]  # fmt: skip
            total = rows[[f"share_{c}" for c in ARM_CLASS_COLORS]].sum(axis=1)
            top = [c for c in ax.collections if c.get_gid() == gids[-1]][0]
            highest = max(p.vertices[:, 1].max() for p in top.get_paths())
            assert highest == pytest.approx(total.max())
            assert ax.get_ylim() == (0, 1)


def test_every_row_is_drawn_top_to_bottom_on_one_time_axis(drawn):
    rows = [
        ax
        for ax in drawn.axes
        if ax.get_label().count("|") == 1 and ax.get_label().startswith("a|")
    ]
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
    # panel a's texts end at its time label; r's are under it
    stacked = [ax for ax in drawn.axes if ax.get_label().startswith("r|")]
    assert not [
        t for t in drawn.findobj(matplotlib.text.Text)
        if t.get_text().strip() and t.get_visible() and t.get_text() != "r"
        and t.get_window_extent().y1 < label_bottom
        and not any(t in ax.findobj(matplotlib.text.Text) for ax in stacked)
    ]  # fmt: skip


def test_the_figure_list_names_the_supplement_and_its_panels():
    assert FIGURES["S5"].panels == "abcdefghijklmnopqrstuv"
    assert FIGURES["S5"].script == "scripts/figures/generate_supp_figure05.py"


@pytest.fixture(scope="module")
def summary_tables():
    from tests.support._content_series_summaries import calibration, heldout_tables
    from tests.support._content_series_summaries import (
        summary_tables as tables,
    )

    return (
        tables()
        | {panels.CALIBRATION: calibration()}
        | heldout_tables(panels.SPLIT_TERMS)
    )


@pytest.fixture(scope="module")
def second_page(summary_tables):
    """The second page drawn once, as the first; ``generate_summary_figure``
    runs ``check_placement``."""
    with matplotlib.rc_context():
        matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        fig = figure.generate_summary_figure(summary_tables)
        yield fig
    plt.close(fig)


def _cell(fig, name):
    from continuum_swr_replay.visualization.series_figure_standards import cell_axes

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
    check_full_width(second_page)


@pytest.mark.parametrize("page", ["second_page", "third_page"])
def test_the_kinds_are_named_with_the_content_fits_numbers(
    page, summary_tables, request
):
    """Both pages count each kind's events in the joint model's animal fits,
    the run's ``units`` table, as before the split."""
    from continuum_swr_replay.visualization.content_series_panels import (
        events_in_fits,
    )

    n = events_in_fits(summary_tables["units"], figure.JOINT)
    (legend,) = request.getfixturevalue(page).legends
    assert [t.get_text() for t in legend.get_texts()] == [
        f"{kind} (n = {n[kind]:,} events)" for kind in ("No SWR", "SWR")
    ]


def test_panel_i_draws_the_two_way_rates_by_reward_state(second_page, summary_tables):
    """i (Figure 5a of the seventh draft): each kind's rate of content about
    the current well's arm and every other arm, rewarded solid, unrewarded dashed,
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
        # d: each curve of its place, not the table's other place (the
        # models by place, the lead, 2026-12-11)
        for cell, name, point, place in (
            ("drift", "drift_curves", "point", "current"),
            (
                "patch_switch",
                "count_effect_curves_visits_since_patch_entry",
                "visits_since_patch_entry",
                "left_patch",
            ),
            (
                "rule_change",
                "count_effect_curves_trials_since_block_change",
                "trials_since_block_change",
                "current",
            ),
        ):
            assert_curve(
                _cell(second_page, cell), summary_tables, name, point, kind,
                place=place,
            )  # fmt: skip
    # b: the five classes (the places) stacked, the top the kind's whole
    # rewarded rate
    ax = _cell(second_page, "rates_swr")
    assert len(ax.collections) == 5
    # f: one line per animal of the joint model, the cells with a value only
    ax = _cell(second_page, "calibration_no_swr")
    animal_lines = [line for line in ax.lines if line.get_gid()]
    assert len(animal_lines) == 3
    assert all(len(line.get_xdata()) == 4 for line in animal_lines)


def test_the_moved_clock_curves_are_drawn_over_the_stored_range(
    second_page, summary_tables
):
    """g: each kind's leaving curve over every point the stored curve has,
    as Figure 5 draws its curves (no clipping to the observed cells)."""
    from continuum_swr_replay.analysis.replay_models import content_cohort
    from tests.support._rate_series_summaries import assert_curve

    for kind in ("No SWR", "SWR"):
        assert_curve(
            _cell(second_page, "clock_leaving"),
            summary_tables,
            "clock_curves",
            "point",
            kind,
            axis=content_cohort.LEAVING,
            place="current",
        )


def test_panel_i_splits_each_question_alone_and_adjusted(second_page):
    """Familiarity, value, uncertainty and the recent visits and patch switch
    (the recency and patch-switch curves, one question since 2026-12-11),
    each open alone and filled with every other term (decision C12)."""
    ax = _cell(second_page, "heldout_split")
    for label in (
        "Familiarity",
        "Value",
        panels.UNCERTAINTY,
        panels.NOT_VISITED_RECENTLY[0],
    ):
        entry = dict(panels.SPLIT_TERMS)[label]
        assert [hollow for _, hollow in entry] == [True, False]
        for comparison, _ in entry:
            gid = f"{label}|SWR|{comparison}|animals"
            assert gid in [c.get_gid() for c in ax.collections]


#: The variants of the joint model and the entries of panel h that draw
#: them: the uncertainty (with its alone reading), on the visited arms, the
#: value as a smooth and the evidence count (the lead, 2026-12-03), the first
#: visit as a step and the curve before a switch (2026-12-11).
VARIANT_ENTRIES = {
    "joint:unc against joint": panels.UNCERTAINTY,
    "joint:unc-visited against joint": panels.UNCERTAINTY_VISITED,
    "joint:value-smooth against joint": "Value as a smooth",
    "joint:evidence against joint": "Evidence count",
    "joint:first-visit against joint": "First visit, as a step",
    "joint:before-switch against joint": "Before a switch",
    "joint:relative-value against joint": "Relative value",
}


def test_panel_h_draws_each_variant_of_the_joint_model_filled(second_page):
    """A run with the variants: each variant against ``joint`` filled, a dot
    per animal and kind, in its entry; the group of the two terms after
    "Rule change"; every variant of the series has its entry."""
    from continuum_swr_replay.analysis.replay_models.content import (
        models as content_models,
    )

    ax = _cell(second_page, "heldout_split")
    gids = [c.get_gid() for c in ax.collections]
    assert set(VARIANT_ENTRIES) == {
        f"{name} against joint" for name in content_models.VARIANTS
    }
    for comparison, label in VARIANT_ENTRIES.items():
        assert (comparison, False) in dict(panels.SPLIT_TERMS)[label]
        for kind in ("No SWR", "SWR"):
            assert f"{label}|{kind}|{comparison}|animals" in gids
    labels = [t.get_text().replace("\n", " ") for t in ax.get_xticklabels()]
    at = labels.index("Rule change")
    assert labels[at + 1] == panels.NOT_VISITED_RECENTLY[0]
    assert "joint against joint without Q-uncertainty" not in {
        c for _, entry in panels.SPLIT_TERMS for c, _ in entry
    }


def test_a_run_without_the_variants_draws_their_entries_empty(summary_tables):
    """A run made before 2026-12-03 (no variant; its group's question the
    group of three terms): the variants' entries keep their places and
    labels with no dot; the uncertainty keeps its alone reading only."""
    gains = summary_tables["heldout_gains"]
    summary = summary_tables["heldout_gain_summary"]
    old = summary[~summary["comparison"].isin(VARIANT_ENTRIES)].copy()
    group = old["comparison"] == panels.NOT_VISITED_RECENTLY[1]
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
        assert labels == [label.replace("\n", " ") for label, _ in panels.SPLIT_TERMS]
        gids = [c.get_gid() or "" for c in ax.collections]
        for label in [*VARIANT_ENTRIES.values(), panels.NOT_VISITED_RECENTLY[0]]:
            drawn = [g for g in gids if g.startswith(f"{label}|")]
            if label == panels.UNCERTAINTY:
                assert {g.split("|")[2] for g in drawn} == {
                    "Q-uncertainty against Q-drift"
                }
            elif label == panels.NOT_VISITED_RECENTLY[0]:
                assert {g.split("|")[2] for g in drawn} == {
                    "Q-recency-and-switch against C6"
                }
            else:
                assert drawn == [], label
    finally:
        plt.close(fig)


def _slanted_outline(text, renderer) -> np.ndarray:
    """The four corners (display units) of a tick label drawn slanted with
    ``ha="right"``, ``va="top"`` and ``rotation_mode="anchor"``: its upright
    box, as wide and tall as the text unslanted, turned about its top right
    corner, which is the top of the slanted box's extent, ``height x sin`` left
    of its right end."""
    angle = np.deg2rad(text.get_rotation())
    upright = text.get_rotation()
    text.set_rotation(0)
    width, height = (lambda b: (b.width, b.height))(text.get_window_extent(renderer))
    text.set_rotation(upright)
    extent = text.get_window_extent(renderer)
    anchor = np.array([extent.x1 - height * np.sin(angle), extent.y1])
    corners = np.array([[0, 0], [-width, 0], [-width, -height], [0, -height]])
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return anchor + corners @ turn.T


def test_panel_h_labels_are_slanted_and_do_not_touch(second_page):
    """Seventeen entries, slanted, none running into the next (their turned
    boxes do not overlap); each on one line but the shared label of the
    previous event's arms (``SPLIT_TWO_LINE_LABELS``), on two."""
    from matplotlib.path import Path

    ax = _cell(second_page, "heldout_split")
    renderer = second_page.canvas.get_renderer()
    labels = ax.get_xticklabels()
    assert {t.get_rotation() for t in labels} == {panels.SPLIT_LABEL_ROTATION}
    two_lines = [t.get_text() for t in labels if "\n" in t.get_text()]
    assert [t.replace("\n", " ") for t in two_lines] == sorted(
        panels.SPLIT_TWO_LINE_LABELS
    )
    assert all(t.count("\n") == 1 for t in two_lines)
    corners = [_slanted_outline(t, renderer) for t in labels]
    outlines = [Path(np.vstack([c, c[:1]]), closed=True) for c in corners]
    for a, b in zip(outlines, outlines[1:], strict=False):
        assert not a.intersects_path(b, filled=True)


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
            headroom = panels.LENGTH_HEADROOM if letter == "g" else panels.RATE_HEADROOM
            low = 0 if letter == "g" else panels.RATE_FLOOR
            for ax in axes:
                assert ax.get_ylim() == (low, pytest.approx(headroom * top)), letter
        gids = [line.get_gid() or "" for line in _cell(fig, "length").lines]
        assert not any(gid.endswith("|off axis") for gid in gids)
        assert "SWR|current|all|a2" in gids
    finally:
        plt.close(fig)


def test_panel_e_draws_the_model_curve_of_the_other_wells_arm(
    second_page, summary_tables
):
    """e (the lead, 2026-12-13, in place of the previous well's arm, a place
    the models by place do not have): each kind's stored curve of the place
    ``near_well`` (``place_clock_curves`` on the arrival clock: animals, mean,
    band), not the table's other place, on S5k's odds axis, the place named
    in the title as Figure 5 names it; the previous-arm ratio is gone."""
    from tests.support._rate_series_summaries import assert_curve

    ax = _cell(second_page, "near_well_curve")
    for kind in ("No SWR", "SWR"):
        assert_curve(
            ax, summary_tables, "place_clock_curves", "point", kind,
            axis="time_since_visit_start_s", place="near_well",
        )  # fmt: skip
    assert ax.get_yscale() == "log" and ax.get_ylim() == (0.25, 4)
    assert ax.get_xlim() == (0, 8)
    assert ax.get_title() == "Model: other well's\narm, this patch"
    assert "previous_ratio" not in {c for row in figure.SUMMARY_LAYOUT for c in row}
    assert not any("previous" in name for name in figure.RATE_TABLES)
    assert not hasattr(panels, "draw_previous_ratio")


def test_every_title_names_its_place_as_figure_5_does(second_page, third_page):
    """The titles that name a place read its name from
    ``content_series_panels.CLASS_NAMES`` (``LEFT_PATCH_NAME``,
    ``OTHER_ARMS_NAME``; the lead, 2026-12-13), and no title, label or
    legend of the two pages uses the older words."""
    import re

    from continuum_swr_replay.visualization import content_series_panels as csp

    current = csp.CLASS_NAMES["current"]
    titles = {
        cell: _cell(second_page, cell).get_title()
        for cell in (
            "familiarity", "drift", "patch_switch", "rule_change",
            "near_well_curve", "clock_arrival", "clock_leaving", "length",
            "weighted_no_swr_current", "weighted_swr_remote",
        )
    } | {
        cell: _curve_cell(third_page, cell).get_title()
        for cell in ("current_curve", "leaving_curve", "reward_curve")
    }  # fmt: skip
    assert titles == {
        "familiarity": "Earlier visit exists\n(well arms, other patches)",
        "drift": f"{current},\nover the session",
        "patch_switch": "Well arms,\npatch just left",
        "rule_change": f"{current},\nafter a rule change",
        "near_well_curve": "Model: other well's\narm, this patch",
        "clock_arrival": "Model: arm of\nthe current well",
        "clock_leaving": "Model: arm of\nthe current well",
        "length": "Arm of the\ncurrent well",
        "weighted_no_swr_current": "No SWR, arm of the current well",
        "weighted_swr_remote": f"SWR, {csp.in_sentence(csp.OTHER_ARMS_NAME)}",
        "current_curve": "Model: arm of\nthe current well",
        "leaving_curve": "Model: arm of\nthe current well",
        "reward_curve": "Reward: arm of\nthe current well",
    }
    for name in (*csp.CLASS_NAMES.values(), csp.LEFT_PATCH_NAME):
        assert csp.on_two_lines(name).replace("\n", " ") == name
    older = re.compile(
        r"current arm|previous (arm|well)|other well arm|remote|"
        r"Trunk, this patch|Trunks",
        re.IGNORECASE,
    )
    for fig in (second_page, third_page):
        texts = [t.get_text() for t in fig.findobj(matplotlib.text.Text)]
        assert not [t for t in texts if older.search(t)]


# --- the third page: the model's curves Figure 5 b and d drew until the lead
# moved them here (2026-12-03) -----------------------------------------------------


@pytest.fixture(scope="module")
def third_page(summary_tables):
    """The third page drawn once, as the others; ``generate_curves_figure``
    runs ``check_placement``."""
    with matplotlib.rc_context():
        matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        fig = figure.generate_curves_figure(summary_tables, _recency_columns())
        yield fig
    plt.close(fig)


def _recency_columns():
    """Made-up stored recency maps (``content_map_panels.RECENCY_BLOCK``),
    with no animal mark, as the stored page has none."""
    from continuum_swr_replay.visualization.content_map_panels import RECENCY_BLOCK
    from tests.support._content_map_events import strip_columns

    columns = strip_columns(n_segments=10, blocks=(RECENCY_BLOCK,))
    for _, marks in columns.values():
        marks[:] = np.nan
    return columns


def _curve_cell(fig, name):
    from continuum_swr_replay.visualization.series_figure_standards import cell_axes

    return cell_axes(fig, figure.CURVES_LAYOUT, name)


def test_the_third_page_is_lettered_k_to_q_and_s_inside_the_limits(third_page):
    """k to m in one row, n under k; o (reward, the data by class of arm)
    and p (the held-out gains), Figure 5c and h until the lead regrouped the
    figures (2026-12-04), appended under them, each a row of its own; q,
    value, a row of its own after p (the lead, 2026-12-04)."""
    letters = {
        t.get_text(): t.get_position()
        for t in third_page.texts
        if len(t.get_text()) == 1 and t.get_fontweight() == "bold"
    }
    assert sorted(letters) == list("klmnopqs")
    assert len({letters[k][1] for k in "klm"}) == 1
    # s, the recency maps, after q, at n's height
    assert letters["s"][1] == letters["n"][1]
    assert letters["s"][0] > letters["n"][0]
    tops = [letters[k][1] for k in "knopq"]
    assert tops == sorted(tops, reverse=True) and len(set(tops)) == 5
    assert len({letters[k][0] for k in "knopq"}) == 1
    check_full_width(third_page)


def test_o_and_p_are_the_moved_panels(third_page, summary_tables):
    """o: for each class a pair of cells (No SWR, SWR), rewarded solid and
    unrewarded dashed, one y axis labeled once; p: one dot per animal and
    kind for each held-out entry, across the page's width."""
    from continuum_swr_replay.visualization import content_series_panels as csp

    assert figure.CURVES_LAYOUT[2] == csp.REWARD_SHARE_CELLS
    first = _curve_cell(third_page, csp.REWARD_SHARE_CELLS[0])
    assert first.get_ylabel() == csp.SHARE_LABEL
    for name in csp.REWARD_SHARE_CELLS[1:]:
        ax = _curve_cell(third_page, name)
        assert ax.get_ylim() == first.get_ylim() and not ax.get_ylabel()
    ax = _curve_cell(third_page, "share_swr_current")
    styles = {line.get_gid(): line.get_linestyle() for line in ax.lines}
    assert styles["SWR|current|rewarded|mean"] == "-"
    assert styles["SWR|current|unrewarded|mean"] == "--"
    heldout = _curve_cell(third_page, figure.HELDOUT_ENTRIES_CELL)
    labels = [t.get_text().replace("\n", " ") for t in heldout.get_xticklabels()]
    assert labels == [label for label, _ in csp.HELDOUT_ENTRIES]
    left = _curve_cell(third_page, "current_curve").get_position().x0
    assert heldout.get_position().x0 == pytest.approx(left)


_CURVES = (
    # cell, its difference, table, point, where, clock, x limits, y limits
    (
        "current_curve", "current_difference", "place_clock_curves", "point",
        {"axis": "time_since_visit_start_s", "place": "current"}, (0, 8),
        (0.25, 4),
    ),
    (
        "leaving_curve", "leaving_difference", "place_clock_curves", "point",
        {"axis": "time_until_visit_end_s", "place": "current"}, (3, 0),
        (0.25, 16),
    ),
    (
        "reward_curve", "reward_difference", "reward_effect_curves",
        "time_since_arrival_s", {"place": "current"}, (0, 8), (0.25, 4),
    ),
)  # fmt: skip


@pytest.mark.parametrize(
    ("cell", "difference", "name", "point", "where", "xlim", "ylim"), _CURVES
)
def test_each_curve_is_drawn_beside_its_swr_over_no_swr(
    third_page, summary_tables, cell, difference, name, point, where, xlim, ylim
):
    """k, l and m: each kind's stored curve (animals, mean, band), then each
    animal's SWR curve less its No SWR curve and the stored difference
    (``kind`` "SWR minus No SWR"), as ratios on one log axis, the y label
    once, the time named once; l on the reversed time until leaving."""
    import numpy as np

    from tests.support._rate_series_summaries import artist, assert_curve

    ax = _curve_cell(third_page, cell)
    for kind in ("No SWR", "SWR"):
        assert_curve(ax, summary_tables, name, point, kind, **where)
    over = summary_tables[f"{name}__over_animals__animal"]
    over = over[(over["kind"] == "SWR minus No SWR") & (over["model"] == "joint")]
    for k, v in where.items():
        over = over[over[k] == v]
    other = _curve_cell(third_page, difference)
    np.testing.assert_allclose(
        artist(other, "SWR minus No SWR|over animals").get_ydata(),
        np.exp(over.sort_values(point)["estimate"]),
    )
    for a in (ax, other):
        assert a.get_xlim() == xlim and a.get_ylim() == ylim
        assert a.get_yscale() == "log"
    assert ax.get_ylabel() and not other.get_ylabel()
    assert ax.get_xlabel() and not other.get_xlabel()
    assert other.get_title() == "Ratio,\nSWR to No SWR"
    # the reversed axis' cue, once, under l's second cell
    cues = [t for a in third_page.axes for t in a.texts if t.get_gid() == "leaves"]
    assert [t.axes for t in cues] == [_curve_cell(third_page, "leaving_difference")]


def test_a_run_without_the_place_curves_or_the_difference_draws_notes(
    summary_tables,
):
    """A run made before the places' curves were stored: its cells keep
    their axes and titles with a note; a run summarized before the
    difference existed: the difference cells too."""
    name = "place_clock_curves"
    old = {k: v for k, v in summary_tables.items() if not k.startswith(name)}
    over = old["reward_effect_curves__over_animals__animal"]
    old["reward_effect_curves__over_animals__animal"] = over[
        over["kind"] != "SWR minus No SWR"
    ]
    with matplotlib.rc_context():
        fig = figure.generate_curves_figure(old, _recency_columns())
    try:
        for cell in (*panels.CURRENT_CELLS, *panels.LEAVING_CELLS, "reward_difference"):
            ax = _curve_cell(fig, cell)
            assert [
                t.get_text() for t in ax.texts if t.get_gid() == "not in this run"
            ] == ["Not in\nthis run"], cell
    finally:
        plt.close(fig)


def test_the_place_curves_are_read_only_when_the_run_has_them(summary_tables, tmp_path):
    from tests.support._rate_series_summaries import write_run

    name = "place_clock_curves"
    run = {
        k: v
        for k, v in summary_tables.items()
        if k in figure.TABLES or k.startswith(name)
    }
    run_dir = write_run(tmp_path / "run", run)
    folder = run_dir / "checks" / "summary"
    folder.mkdir(parents=True)
    summary_tables[panels.CALIBRATION].to_parquet(
        folder / f"{panels.CALIBRATION}.parquet"
    )
    held = run_dir / "heldout" / "settings" / "summary"
    held.mkdir(parents=True)
    summary_tables["heldout_gains"].to_parquet(held / "gains.parquet")
    summary_tables["heldout_gain_summary"].to_parquet(held / "gain_summary.parquet")
    rates = write_run(
        tmp_path / "rates", {k: summary_tables[k] for k in figure.RATE_TABLES}
    )
    assert name in figure.read_summary_inputs(
        run_dir, rates, run_dir / "heldout" / "settings"
    )
    for suffix in ("", "__over_animals__animal"):
        (run_dir / "summaries" / f"{name}{suffix}.parquet").unlink()
    assert name not in figure.read_summary_inputs(
        run_dir, rates, run_dir / "heldout" / "settings"
    )


def test_n_draws_the_recency_data_beside_the_models_ratio(third_page, summary_tables):
    """n: the observed recency share with the model's fitted share (Figure
    5d, then 4g, until the lead made it the model's curve, 2026-12-04), then
    the model curve's SWR over No SWR on its own odds axis, labeled; the
    model's curve itself is Figure 5d's. Both are drawn by the visits since
    the arm's last visit, the stored count less 1 (the lead, 2026-12-13)."""
    import numpy as np

    from tests.support._rate_series_summaries import artist

    data, ratio = (_curve_cell(third_page, n) for n in panels.RECENCY_CELLS)
    over = summary_tables["observed_recency_shares__over_animals__animal"]
    for kind in ("No SWR", "SWR"):
        rows = over[
            (over["kind"] == kind)
            & np.isfinite(over["share"])
            & np.isfinite(over["point"])
        ].sort_values("point")
        mean = artist(data, f"{kind}|mean")
        np.testing.assert_allclose(mean.get_ydata(), rows["share"])
        np.testing.assert_allclose(mean.get_xdata(), rows["point"] - 1)
    assert data.get_xlim() == ratio.get_xlim() == (0, 50)
    assert ratio.get_ylim() == (0.25, 4) and ratio.get_ylabel() == "Odds ratio"
    assert ratio.get_title() == "Model ratio,\nSWR to No SWR"
    curves = summary_tables["recency_curves__over_animals__animal"]
    curves = curves[
        (curves["kind"] == "SWR minus No SWR")
        & (curves["model"] == "joint")
        # the grid's first point, the count 2, holds no row: not drawn
        & (curves["point"] > 2)
    ].sort_values("point")
    line = artist(ratio, "SWR minus No SWR|over animals")
    np.testing.assert_allclose(line.get_ydata(), np.exp(curves["estimate"]))
    np.testing.assert_allclose(line.get_xdata(), curves["point"] - 1)


def test_q_draws_value_alone_and_with_every_term_as_the_summary_reads_them(
    third_page, summary_tables
):
    """q: ``value_arm`` per raw unit, value alone (``Q-value``) then with
    every other term (``joint``), each a value cell of the figures' width on
    one odds axis labeled once; the drawn mean and interval of each group are
    the stored summary's row the behavior summary reads
    (``reported.behavior.content_series``: ``as_ratio`` of the row of
    ``VALUE_TABLES[model]``), so the dots' mean is the reported number."""
    from continuum_swr_replay.analysis.replay_models.series_readings import (
        as_ratio,
    )
    from continuum_swr_replay.reported.behavior import content_series as reported
    from continuum_swr_replay.visualization.series_figure_standards import (
        VALUE_CELL_WIDTH_IN,
    )
    from tests.support._rate_series_summaries import assert_values, errorbar

    assert panels.VALUE_CELLS == {
        "value_alone": reported.VALUE_ONLY,
        "value_joint": reported.JOINT,
    }
    cells = [_curve_cell(third_page, name) for name in panels.VALUE_CELLS]
    for ax, model in zip(cells, panels.VALUE_CELLS.values(), strict=True):
        assert_values(ax, summary_tables, "value_arm", reported.SCALE, model)
        over = summary_tables[reported.VALUE_TABLES[model]]
        for tested in ("No SWR", "SWR", "SWR minus No SWR"):
            (row,) = over[
                (over["estimand_id"] == "value_arm")
                & (over["scale"] == reported.SCALE)
                & (over["tested"] == tested)
            ].to_dict("records")
            ratio = as_ratio(row)
            got = errorbar(ax, f"{tested}|over animals")
            assert got == pytest.approx(
                (ratio["estimate"], ratio["low"], ratio["high"])
            )
        width = ax.get_position().width * third_page.get_figwidth()
        # laid out at VALUE_CELL_WIDTH_IN, then the width's fit (a few percent:
        # 3.3 % since p's last label, "Arms the previous event represented",
        # overhangs its axis' end)
        assert width == pytest.approx(VALUE_CELL_WIDTH_IN, rel=0.04)
    assert cells[0].get_ylabel() and not cells[1].get_ylabel()
    assert cells[0].get_ylim() == cells[1].get_ylim()


def test_s_draws_the_recency_maps_right_of_n_in_its_row(third_page):
    """s: the stored recency page's five columns, No SWR over SWR, right of
    n's cells and within n's row (between the first row's cells and o's),
    the dot at the current well in every map, the key and the color bar;
    the page within the journal's height."""
    from continuum_swr_replay.analysis.replay_models.content.map_frame import (
        FRAME_NODES,
    )
    from continuum_swr_replay.visualization.content_map_panels import RECENCY_BLOCK

    maps = [ax for ax in third_page.axes if ax.get_label().startswith("recent_visits|")]
    assert [ax.get_label() for ax in maps] == [
        f"recent_visits|{stored}|{kind}"
        for stored, _ in RECENCY_BLOCK.columns
        for kind in ("No SWR", "SWR")
    ]
    n_right = _curve_cell(third_page, panels.RECENCY_CELLS[-1]).get_position().x1
    first_row = _curve_cell(third_page, figure.CURVES_LAYOUT[0][0]).get_position()
    o_top = _curve_cell(third_page, figure.CURVES_LAYOUT[2][0]).get_position().y1
    for ax in maps:
        box = ax.get_position()
        assert box.x0 > n_right
        assert o_top < box.y0 and box.y1 < first_row.y0
        (dot,) = [line for line in ax.lines if line.get_gid() == "animal"]
        assert dot.get_xydata()[0].tolist() == pytest.approx(
            FRAME_NODES["well_current"].tolist()
        )
    labels = [ax.get_label() for ax in third_page.axes]
    assert "key" in labels and "color bar" in labels
    # what the page draws (it is saved cropped to it) stays within 20 cm
    drawn = third_page.get_tightbbox(third_page.canvas.get_renderer())
    assert drawn.height * 2.54 < 20.0


# --- the fourth page: the panels that left Figure 5 when it became one panel
# for each effect (the lead, 2026-12-19) ------------------------------------------


@pytest.fixture(scope="module")
def fourth_page(summary_tables):
    """The fourth page drawn once, as the others; ``generate_moved_figure``
    runs ``check_placement``."""
    with matplotlib.rc_context():
        matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        fig = figure.generate_moved_figure(summary_tables)
        yield fig
    plt.close(fig)


def test_the_fourth_page_draws_t_to_v_inside_the_limits(fourth_page, summary_tables):
    """t, the shares around a patch switch, a row of its own: for each of
    three classes the visits until the next switch (20 to 0) and since the
    last one (0 to 20), each kind's mean at the stored values; under it u,
    the levels of the three places of the current patch, value cells on one
    odds axis labeled once, and v, the reward effect on the current well's
    arm, on its own labeled axis; the value cells the standard width; the
    kinds named above."""
    from continuum_swr_replay.visualization.content_series_panels import (
        PLACE_CELLS,
        REWARD_MODEL_CELL,
        SUMMARY_ODDS,
        SWITCH_CELLS,
    )
    from continuum_swr_replay.visualization.series_figure_standards import (
        VALUE_CELL_WIDTH_IN,
        cell_axes,
    )

    def cell(name):
        return cell_axes(fourth_page, figure.MOVED_LAYOUT, name)

    letters = {
        t.get_text(): t.get_position()
        for t in fourth_page.texts
        if len(t.get_text()) == 1 and t.get_fontweight() == "bold"
    }
    assert sorted(letters) == list("tuv")
    assert letters["t"][1] > letters["u"][1] == letters["v"][1]
    assert letters["t"][0] == letters["u"][0] < letters["v"][0]

    over = summary_tables["observed_count_shares__over_animals__animal"]
    assert len(SWITCH_CELLS) == 6
    for name in SWITCH_CELLS:
        ax = cell(name)
        until = "until" in name
        assert ax.get_xlim() == ((20, 0) if until else (0, 20))
        means = [line for line in ax.lines if (line.get_gid() or "").endswith("|mean")]
        assert len(means) == 2
        for line in means:
            kind, klass, count, _ = line.get_gid().split("|")
            rows = over[(over["kind"] == kind) & (over["count"] == count)]
            np.testing.assert_allclose(
                line.get_ydata(), rows.sort_values("n")[f"share_{klass}"]
            )
    places = [cell(name) for name in PLACE_CELLS]
    reward = cell(REWARD_MODEL_CELL)
    for ax in places:
        assert ax.get_ylim() == SUMMARY_ODDS[:2]
        for tested in ("No SWR", "SWR", "SWR minus No SWR"):
            assert [c for c in ax.collections if c.get_gid() == f"{tested}|animals"]
    assert places[0].get_ylabel() and reward.get_ylabel()
    assert not places[1].get_ylabel() and not places[2].get_ylabel()
    for ax in (*places, reward):
        width = ax.get_position().width * fourth_page.get_figwidth()
        assert width == pytest.approx(VALUE_CELL_WIDTH_IN, rel=0.04)
        assert ax.get_position().y1 < cell(SWITCH_CELLS[0]).get_position().y0
    (legend,) = fourth_page.legends
    assert [t.get_text().split(" (")[0] for t in legend.get_texts()] == [
        "No SWR",
        "SWR",
    ]
    check_full_width(fourth_page)
