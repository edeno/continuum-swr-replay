"""The rate series' panels of Figures 4 and 6 and of the supplement S4
(``rate_series_panels``) draw what the rate series run's
summary tables hold, on made-up tables
(``tests/support/_rate_series_summaries.py``), in the paper style and the
font of a machine without Arial."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from continuum_swr_replay.analysis.replay_models import (
    series_comparison as sc,
)
from continuum_swr_replay.analysis.replay_models import (
    series_run_reader as reader,
)
from continuum_swr_replay.analysis.replay_models.rate import (
    comparison as rsc,
)
from continuum_swr_replay.analysis.replay_models.rate import (
    models as rate_models,
)
from continuum_swr_replay.visualization import figure_utilities
from continuum_swr_replay.visualization import (
    rate_series_panels as figure,
)
from continuum_swr_replay.visualization import (
    series_figure_standards as sfs,
)
from continuum_swr_replay.visualization.palettes import COLORS
from continuum_swr_replay.visualization.publication_style import (
    set_publication_style,
)
from tests.support._rate_series_summaries import (
    ANIMALS,
    RUN_PLAN,
    artist,
    assert_curve,
    dots,
    errorbar,
    heldout_scores,
    summary_tables,
    write_plan,
    write_run,
)

#: Every rate panel, laid out as the figures lay them out: Figure 4a's two
#: clocks, 3f's two kinds and 3g; the supplement's waiting panels; a cell of
#: Figure 6b and one of 6c; the held-out gains across the width.
GALLERY = (
    ("arrival_rates", "leaving_rates", "no_swr_rates", "swr_rates", "reward_events"),
    ("leaving", "reward_history", "drift"),
    ("pairing", "next_kind"),
    ("heldout",),
)


@pytest.fixture(scope="module")
def tables():
    return summary_tables() | rsc.heldout_tables(
        heldout_scores(), 0, 0, figure.HELDOUT_TERMS
    )


def draw_gallery(tables):
    """Every rate panel drawn once on :data:`GALLERY`; the figure and each
    cell's axes."""
    fig, axes = sfs.grid_figure(
        GALLERY,
        joined=(
            ("arrival_rates", "leaving_rates"),
            ("no_swr_rates", "swr_rates"),
        ),
    )
    figure.draw_visit_rates([axes["arrival_rates"], axes["leaving_rates"]], tables)
    figure.draw_rates(axes, tables)
    figure.draw_reward_events(axes["reward_events"], tables)
    figure.draw_leaving(axes["leaving"], tables)
    figure.draw_reward_history(axes["reward_history"], tables)
    figure.draw_drift(axes["drift"], tables)
    figure.draw_pairing(axes["pairing"], tables, "No SWR", "SWR")
    figure.draw_next_kind(axes["next_kind"], tables, "SWR")
    figure.mark_next_kind_direction(axes["next_kind"])
    figure.draw_heldout(axes["heldout"], tables)
    return fig, axes


@pytest.fixture(scope="module")
def drawn(tables):
    """The panels drawn once, in the paper style with DejaVu Sans."""
    with matplotlib.rc_context():
        figure_utilities.set_figure_defaults(context="paper")
        set_publication_style()
        matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        fig, axes = draw_gallery(tables)
        yield axes
    plt.close(fig)


def _ax(axes, panel):
    return axes[panel]


def test_the_visit_rates_overlay_the_kinds_over_every_visit(drawn, tables):
    """Figure 4a: each kind's stored observed rate over every visit together
    (state ``all``), a thin line per animal and the mean, the two kinds on one
    axis, 0 to 8 s; the second cell the same by the time until leaving, 3 s
    to 0."""
    summary = tables["observed_rates__over_animals__animal"]
    for panel, axis, xlim in (
        ("arrival_rates", "arrival", (0, 8)),
        ("leaving_rates", "leaving", (3, 0)),
    ):
        ax = _ax(drawn, panel)
        for kind in ("No SWR", "SWR"):
            over = summary[
                (summary["kind"] == kind)
                & (summary["state"] == "all")
                & (summary["axis"] == axis)
                & np.isfinite(summary["estimate"])
            ].sort_values("cell")
            line = artist(ax, f"{kind}|all|mean")
            np.testing.assert_allclose(line.get_ydata(), over["estimate"])
            assert line.get_color() == COLORS[kind]
            for animal in ANIMALS:
                artist(ax, f"{kind}|all|{animal}")
        assert ax.get_xlim() == xlim and ax.get_ylim()[0] == 0


def test_the_reward_model_draws_the_reward_effect_at_the_events_times(drawn, tables):
    """Figure 4c: the joint model's rew_at_event_times, animal fits, drawn as
    every value cell (``draw_values``)."""
    from tests.support._rate_series_summaries import assert_values

    ax = _ax(drawn, "reward_events")
    assert_values(ax, tables, "rew_at_event_times", "per_raw_unit", "joint")
    assert ax.get_yscale() == "log"


def test_the_visit_rates_share_one_y_axis_labeled_once(drawn):
    """Figure 4a's two clocks: one y axis from 0 to the headroom over the
    means of both cells, labeled at the first; the leaving cell has no y axis
    of its own (its spine and ticks hidden), as S5r's pairs."""
    arrival, leaving = drawn["arrival_rates"], drawn["leaving_rates"]
    assert arrival.get_ylim() == leaving.get_ylim()
    low, high = arrival.get_ylim()
    assert low == 0
    assert high == pytest.approx(
        figure.RATE_HEADROOM * max(_means(arrival), _means(leaving))
    )
    assert arrival.get_ylabel() == "Events per second"
    assert leaving.get_ylabel() == ""
    assert not leaving.spines["left"].get_visible()
    assert not [
        t for t in leaving.get_yticklabels() if t.get_visible() and t.get_text()
    ]
    # no titles: the x labels name the clocks (the review, 2026-12-04)
    assert [arrival.get_title(), leaving.get_title()] == ["", ""]


def test_labels_start_with_a_capital(drawn):
    for ax in drawn.values():
        for text in (ax.get_xlabel(), ax.get_ylabel(), ax.get_title()):
            assert not text or text[0].isupper() or text[0].isdigit(), text


RATE_PANELS = {"no_swr_rates": "No SWR", "swr_rates": "SWR"}


def _observed(tables):
    rates = tables["observed_rates"]
    summary = tables["observed_rates__over_animals__animal"]
    return rates[rates["axis"] == "arrival"], summary[summary["axis"] == "arrival"]


@pytest.mark.parametrize(("panel", "kind"), RATE_PANELS.items())
def test_the_rate_panels_draw_the_observed_rates(drawn, tables, panel, kind):
    """Panels a and b: the observed events per second of one kind, rewarded
    solid and unrewarded dashed in the kind's color, the mean over the
    animals that have a rate thick, at every cell where one does, and each
    animal of each state thin over its cells with a rate, in the state's
    style (``plain_rates.summarize_observed_rates``: no threshold; the
    project's standard, an animal line for every state drawn, the lead,
    2026-12-05); the time before the pump is not drawn."""
    rates, summary = _observed(tables)
    ax = _ax(drawn, panel)
    for state, style in (("rewarded", "-"), ("unrewarded", "--")):
        over = summary[(summary["kind"] == kind) & (summary["state"] == state)]
        over = over[np.isfinite(over["estimate"])].sort_values("cell")
        assert len(over) > 0
        line = artist(ax, f"{kind}|{state}|mean")
        np.testing.assert_allclose(line.get_xdata(), over["point"])
        np.testing.assert_allclose(line.get_ydata(), over["estimate"])
        assert line.get_linestyle() == style and line.get_color() == COLORS[kind]
        for animal in ("a1", "a2", "a3"):
            mine = rates[
                (rates["kind"] == kind)
                & (rates["state"] == state)
                & (rates["animal"] == animal)
                & rates["cell"].isin(over["cell"])
                & np.isfinite(rates["rate"])
            ].sort_values("cell")
            thin = artist(ax, f"{kind}|{state}|{animal}")
            np.testing.assert_allclose(thin.get_ydata(), mine["rate"])
            assert thin.get_linestyle() == style
            assert thin.get_linewidth() < line.get_linewidth()
    # a1's 10 s of omission at the first two cells give it a rate there: no
    # threshold cuts the unrewarded line, which runs to the first cell
    unrewarded = artist(ax, f"{kind}|unrewarded|mean").get_xdata()
    assert min(unrewarded) == min(artist(ax, f"{kind}|rewarded|mean").get_xdata())
    assert not [a for a in ax.lines if "before the pump" in (a.get_gid() or "")]
    assert ax.get_title() == f"{kind} events"
    # one y axis for b's two cells, labeled at the first
    assert ax.get_ylabel() == ("Events per second" if kind == "No SWR" else "")
    assert ax.get_xlabel() == "Since\narrival (s)"
    # linear, 0 to 10 s, each point its cell's middle (the lead, 2026-12-02)
    assert ax.get_xscale() == "linear" and ax.get_yscale() == "linear"
    assert ax.get_xlim() == (0, 8)


def test_the_rate_panels_share_their_y_limits_from_zero(drawn):
    limits = {_ax(drawn, panel).get_ylim() for panel in RATE_PANELS}
    assert len(limits) == 1
    ((low, high),) = limits
    assert low == 0 and high > 0
    assert high == pytest.approx(
        figure.RATE_HEADROOM * max(_means(_ax(drawn, p)) for p in RATE_PANELS)
    )


def _means(ax) -> float:
    """The largest value of ``ax``'s mean lines within its x limits."""
    return max(
        y
        for line in ax.lines
        if line.get_gid().endswith("|mean")
        for x, y in zip(line.get_xdata(), line.get_ydata(), strict=True)
        if min(ax.get_xlim()) <= x <= max(ax.get_xlim())
    )


def test_an_observed_axis_follows_the_means_and_marks_no_excursion(tables):
    """Figure 4a and b: an animal's rate far above the means in one cell does not
    raise the axis (the means' largest value times the headroom; the lead,
    2026-12-03); its line is kept, cut by the axis, with no mark (the lead,
    2026-12-20)."""
    rates = tables["observed_rates"].copy()
    where = (
        (rates["animal"] == "a2")
        & (rates["kind"] == "SWR")
        & (rates["axis"] == "arrival")
        & (rates["point"] > 3)
        & (rates["point"] < 4)
    )
    rates.loc[where, "rate"] = 50.0
    with matplotlib.rc_context():
        fig, axes = draw_gallery({**tables, "observed_rates": rates})
    try:
        for panel, state in (("arrival_rates", "all"), ("swr_rates", "rewarded")):
            ax = axes[panel]
            cells = (
                RATE_PANELS
                if panel == "swr_rates"
                else ("arrival_rates", "leaving_rates")
            )
            top = max(_means(axes[p]) for p in cells)
            assert ax.get_ylim()[1] == pytest.approx(figure.RATE_HEADROOM * top)
            gids = [line.get_gid() or "" for line in ax.lines]
            assert not any(gid.endswith("|off axis") for gid in gids), panel
            (line,) = (li for li in ax.lines if li.get_gid() == f"SWR|{state}|a2")
            assert np.nanmax(line.get_ydata()) > ax.get_ylim()[1], panel
    finally:
        plt.close(fig)


def test_the_reward_states_are_named_once_off_the_data(drawn):
    """One legend, of Figure 4b's No SWR cell, in one row above the two
    cells' titles, off the data: rewarded solid, unrewarded dashed."""
    legends = [
        ax.get_legend() for ax in drawn.values()
        if ax.get_legend() and ax.get_legend().get_texts()[0].get_text() == "Rewarded"
    ]  # fmt: skip
    assert len(legends) == 1
    (legend,) = legends
    assert legend.axes is _ax(drawn, "no_swr_rates")
    assert [t.get_text() for t in legend.get_texts()] == ["Rewarded", "Unrewarded"]
    assert [h.get_linestyle() for h in legend.legend_handles] == ["-", "--"]
    no_swr, swr = (_ax(drawn, p) for p in RATE_PANELS)
    no_swr.figure.draw_without_rendering()
    box = legend.get_window_extent()
    for ax in (no_swr, swr):
        assert box.y0 > ax.title.get_window_extent().y1


def test_the_clocks_and_the_history_axes_are_linear(drawn):
    """c counts down from 5 s to 0 at the right; f, g and h run from the
    past event's end to 1 s (the lead, 2026-12-02: "show me everything
    linear")."""
    leaving = _ax(drawn, "leaving")
    assert leaving.get_xscale() == "linear" and leaving.get_xlim() == (3, 0)
    assert leaving.get_xlabel() == "Until\nleaving (s)"
    for panel in ("pairing", "next_kind"):
        ax = _ax(drawn, panel)
        assert ax.get_xscale() == "linear"
        assert ax.get_xlim() == (0, figure.HISTORY_END_S)


@pytest.mark.parametrize(
    ("panel", "name", "point", "where"),
    [
        ("leaving", "clock_curves", "point", {"term": rate_models.LEAVING_TERM}),
        ("reward_history", "lag_curves", "lag", {}),
        ("drift", "drift_curves", "point", {}),
    ],
)
def test_a_curve_panel_draws_both_kinds_of_the_model_with_every_term(
    drawn, tables, panel, name, point, where
):
    for kind in ("SWR", "No SWR"):
        assert_curve(_ax(drawn, panel), tables, name, point, kind, **where)
        assert (
            artist(_ax(drawn, panel), f"{kind}|over animals").get_color()
            == (COLORS[kind])
        )


@pytest.mark.parametrize("past", ["SWR", "No SWR"])
@pytest.mark.parametrize("kind", ["SWR", "No SWR"])
def test_a_pairing_cell_draws_its_kinds_history_curve_of_the_past_kind(
    tables, kind, past
):
    """Figure 6b's cell of a pairing: ``kind``'s model's history curve of the
    same kind (``kind`` is ``past``) or of the other kind, those rows exactly
    (``assert_curve``), no other curve, in ``kind``'s color, named "<kind>
    after <past>" in that color over "same kind" or "other kind"."""
    fig, ax = plt.subplots()
    same = kind == past
    figure.draw_pairing(ax, tables, kind, past)
    assert_curve(
        ax, tables, "history_curves", "lag_s", kind,
        past_kind="same" if same else "other",
    )  # fmt: skip
    assert {line.get_gid().split("|")[0] for line in ax.lines if line.get_gid()} == {
        kind
    }
    assert artist(ax, f"{kind}|over animals").get_color() == COLORS[kind]
    texts = {t.get_gid(): t for t in ax.texts}
    assert texts["pairing"].get_text() == f"{kind} after {past}"
    assert texts["pairing"].get_color() == COLORS[kind]
    assert texts["same or other"].get_text() == ("same kind" if same else "other kind")
    assert ax.get_ylabel() == ""
    assert ax.get_xlabel() == "Time since the past\nevent's end (s)"
    plt.close(fig)


def test_the_leaving_panel_draws_the_mean_drop_over_the_animals(drawn, tables):
    """The dashed line of each kind is ``exp`` of the mean over the animals of
    their centered drops (made up as ``-(i + 1)(k + 1) x``: the mean over
    three animals is ``-2 (k + 1) x``), named in the panel."""
    ax = _ax(drawn, "leaving")
    for k, kind in enumerate(("SWR", "No SWR")):
        line = artist(ax, f"{kind}|event rule")
        assert line.get_linestyle() == "--"
        x = np.asarray(line.get_xdata())
        np.testing.assert_allclose(line.get_ydata(), np.exp(-2 * (k + 1) * x))
        assert len(x) == 8
    assert "Dashed: event\nrule alone" in [t.get_text() for t in ax.texts]


@pytest.mark.parametrize("past", ["SWR", "No SWR"])
def test_the_kind_cell_draws_the_kind_model_after_a_past_kind(tables, past):
    """Figure 6c's cell of a past kind: the kind model's odds of a SWR event
    after a past event of that kind, its mean exactly the stored curve, in
    near black (no kind's color), on its own odds axis and time ticks."""
    fig, ax = plt.subplots()
    figure.draw_next_kind(ax, tables, past)
    rows = tables["history_curves__over_animals__animal"]
    rows = rows[
        (rows["kind"] == "SWR given an event") & (rows["past_kind"] == past)
    ].sort_values("lag_s")
    line = artist(ax, "SWR given an event|over animals")
    assert line.get_color() == figure.NEXT_KIND_COLOR
    np.testing.assert_allclose(line.get_ydata(), np.exp(rows["estimate"]))
    assert not {str(a.get_color()) for a in ax.lines} & set(COLORS.values())
    assert ax.get_ylabel() == figure.NEXT_KIND_LABEL
    assert ax.get_ylim() == pytest.approx(figure.NEXT_KIND_ODDS[:2])
    np.testing.assert_allclose(ax.get_xticks(), [0, 0.25, 0.5])
    plt.close(fig)


def test_the_kind_cell_notes_the_reading_of_its_odds(drawn):
    """The direction notes sit at the top and the bottom of the cell."""
    texts = [t for t in _ax(drawn, "next_kind").texts if t.get_gid() == "direction"]
    assert [t.get_text() for t in texts] == [
        "\u2191 more often\nSWR",
        "\u2193 more often\nNo SWR",
    ]
    assert [t.get_va() for t in texts] == ["top", "bottom"]


# --- The prediction of held-out visits (Figure 4j until 2026-12-04; waits
# for the supplement's regrouping) ---------------------------------------


def _gains(tables, comparison, kind):
    rows = tables["heldout_gains"]
    rows = rows[
        (rows["comparison"] == comparison)
        & (rows["kind"] == kind)
        & (rows["fit_by"] == "animal")
    ]
    return rows.set_index("animal")["gain_per_event"].sort_index()


def test_the_heldout_terms_are_declared_once_in_order():
    # one mapping, shared with the behavior summary (reported/behavior/rate.py)
    assert figure.HELDOUT_TERMS is rsc.HELDOUT_TERMS
    assert figure.HELDOUT_TERMS == (
        ("Time since arrival", "B1 against B0"),
        ("Reward on this visit", "B3 against B1"),
        ("Time until leaving", "B4 against B3"),
        ("Clustering, same kind", "B5 against B4"),
        ("Other kind's events", "B6 against B5"),
        ("Reward history", "Q-history against B7"),
        ("Slow changes, group", "B7 with the slow curves against B7"),
        ("Wells", "B7 against B6"),
        ("Value", "Q-value against B7"),
    )


def test_each_term_draws_its_comparisons_gains_and_summary(drawn, tables):
    """For each term, No SWR then SWR: a dot per animal at the animal unit's
    gain per held-out event, and the summary's estimate from ``low`` to
    ``high``; the terms labeled on the x axis in order, No SWR left of SWR."""
    ax = _ax(drawn, "heldout")
    summary = tables["heldout_gain_summary"]
    for label, comparison in figure.HELDOUT_TERMS:
        x = {}
        for kind in ("No SWR", "SWR"):
            gid = f"{label}|{kind}"
            np.testing.assert_allclose(
                np.sort(dots(ax, f"{gid}|animals")),
                np.sort(_gains(tables, comparison, kind).to_numpy()),
            )
            (row,) = summary[
                (summary["comparison"] == comparison)
                & (summary["kind"] == kind)
                & (summary["fit_by"] == "animal")
            ].itertuples()
            np.testing.assert_allclose(
                errorbar(ax, f"{gid}|over animals"), (row.estimate, row.low, row.high)
            )
            (collection,) = [
                c for c in ax.collections if c.get_gid() == f"{gid}|animals"
            ]
            assert tuple(collection.get_facecolor()[0][:3]) == pytest.approx(
                matplotlib.colors.to_rgb(COLORS[kind])
            )
            x[kind] = collection.get_offsets()[:, 0].mean()
        assert x["No SWR"] < x["SWR"], label
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert [label.replace("\n", " ") for label in labels] == [
        label for label, _ in figure.HELDOUT_TERMS
    ]
    assert ax.get_title() == "Prediction of held-out visits"
    assert ax.get_ylabel() == sfs.HELDOUT_YLABEL
    assert ax.get_yscale() == "symlog"
    assert list(ax.get_yticks()) == list(sfs.HELDOUT_AXIS[2])
    assert ax.get_ylim() == sfs.HELDOUT_AXIS[1]
    assert any(
        line.get_linestyle() == "--" and list(line.get_ydata()) == [0, 0]
        for line in ax.lines
    )


def _drawn_heldout(tables):
    with matplotlib.rc_context():
        fig, axes = draw_gallery(tables)
    return fig, axes["heldout"]


def test_a_changed_gain_moves_its_own_dot_only(tables):
    """Change the SWR gain of a2 for the reward on this visit: that dot moves
    to the new value, and no other term's dots change."""
    gains = tables["heldout_gains"].copy()
    where = (
        (gains["comparison"] == "B3 against B1")
        & (gains["kind"] == "SWR")
        & (gains["fit_by"] == "animal")
        & (gains["animal"] == "a2")
    )
    assert where.sum() == 1
    gains.loc[where, "gain_per_event"] = 0.2
    fig, ax = _drawn_heldout({**tables, "heldout_gains": gains})
    try:
        for label, comparison in figure.HELDOUT_TERMS:
            for kind in ("No SWR", "SWR"):
                expected = _gains({"heldout_gains": gains}, comparison, kind)
                drawn_y = np.sort(dots(ax, f"{label}|{kind}|animals"))
                np.testing.assert_allclose(drawn_y, np.sort(expected.to_numpy()))
        assert 0.2 in dots(ax, "Reward on this visit|SWR|animals")
        assert 0.2 not in dots(ax, "Reward on this visit|No SWR|animals")
    finally:
        plt.close(fig)


def _without(table, **where):
    keep = np.ones(len(table), dtype=bool)
    for column, value in where.items():
        keep &= table[column].to_numpy() == value
    return table[~keep]


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (
            lambda t: {
                "heldout_gains": _without(
                    t["heldout_gains"], comparison="B4 against B3"
                )
            },
            "B4 against B3",
        ),
        (
            lambda t: {
                "heldout_gains": _without(
                    t["heldout_gains"], comparison="Q-value against B7", animal="a3"
                )
            },
            "a3",
        ),
        (
            lambda t: {
                "heldout_gains": t["heldout_gains"].assign(
                    gain_per_event=np.where(
                        t["heldout_gains"]["comparison"] == "B5 against B4",
                        np.nan,
                        t["heldout_gains"]["gain_per_event"],
                    )
                )
            },
            "not finite",
        ),
        (
            lambda t: {
                "heldout_gain_summary": t["heldout_gain_summary"].assign(n_animals=2)
            },
            "are not those the summary",
        ),
    ],
    ids=["missing comparison", "missing animal", "gain not finite", "n_animals"],
)
def test_the_heldout_panel_refuses(tables, change, match):
    with pytest.raises(ValueError, match=match):
        _drawn_heldout({**tables, **change(tables)})


def test_a_term_whose_comparison_the_series_does_not_have_is_refused():
    with pytest.raises(ValueError, match="B9 against B1"):
        rsc.heldout_tables(heldout_scores(), 0, 0, (("Made up", "B9 against B1"),))


def test_the_heldout_tables_are_the_animal_units_gains_of_the_comparisons():
    """``heldout_tables`` gives each term's comparison over the animal units
    only (no day fit), from the scores by ``heldout_gains`` and
    ``gain_summary``; the fixture's gain is ``0.01 d (i + 1) (k + 1)`` per
    fold of 10 events, ``d`` the comparison's number of own terms."""
    held = rsc.heldout_tables(heldout_scores(), 0, 0, figure.HELDOUT_TERMS)
    gains = held["heldout_gains"]
    assert set(gains["fit_by"]) == {"animal"}
    assert list(gains["comparison"].unique()) == [c for _, c in figure.HELDOUT_TERMS]
    reward = _gains(held, "B3 against B1", "SWR")
    np.testing.assert_allclose(
        reward.to_numpy(), [0.01 * 2 * (i + 1) * 2 / 10 for i in range(len(ANIMALS))]
    )


def test_the_heldout_stage_of_other_fits_is_refused(tmp_path):
    run = write_plan(write_run(tmp_path / "run", summary_tables()))
    other = write_plan(tmp_path / "other", {**RUN_PLAN, "models": ["B0"]})
    with pytest.raises(ValueError, match="differ in models"):
        reader.check_same_fits(run, other)


def test_each_figures_subset_of_terms_is_in_the_full_list():
    """Figure 4f's and 6d's terms are terms of ``HELDOUT_TERMS`` (S4p's) or,
    Figure 4f's last, of ``PATCH_SWITCH_HELDOUT_TERMS``, with their
    comparisons, in the text's order; a label the full list does not have is
    refused."""
    full = dict(rsc.HELDOUT_TERMS) | dict(rsc.PATCH_SWITCH_HELDOUT_TERMS)
    for subset, labels in (
        (
            rsc.FIGURE4_HELDOUT_TERMS,
            [
                "Time since arrival",
                "Time until leaving",
                "Reward on this visit",
                "Patch switch",
            ],
        ),
        (rsc.FIGURE6_HELDOUT_TERMS, ["Clustering, same kind", "Other kind's events"]),
    ):
        assert [label for label, _ in subset] == labels
        assert all(full[label] == comparison for label, comparison in subset)
    with pytest.raises(ValueError, match="Renamed term"):
        sc.select_terms(rsc.HELDOUT_TERMS, ("Renamed term",))


def test_a_subset_is_drawn_as_the_full_panel_draws_it(tables):
    """``draw_heldout`` with a subset draws only its terms, each as the full
    panel draws it."""
    with matplotlib.rc_context():
        fig, ax = plt.subplots()
        held = tables | rsc.heldout_tables(
            heldout_scores(), 0, 0, rsc.FIGURE4_HELDOUT_TERMS
        )
        figure.draw_heldout(ax, held, rsc.FIGURE4_HELDOUT_TERMS)
    labels = [t.get_text().replace("\n", " ") for t in ax.get_xticklabels()]
    assert labels == [label for label, _ in rsc.FIGURE4_HELDOUT_TERMS]
    assert ax.get_title() == "Prediction of held-out visits"
    plt.close(fig)
