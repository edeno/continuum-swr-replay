"""Figure 4 draws what the rate series run's summary tables hold, on made-up
tables (``tests/support/_rate_series_summaries.py``), in the paper style and
the font of a machine without Arial."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from continuum_swr_replay import paths  # noqa: E402
from continuum_swr_replay.analysis.replay_models.rate import (  # noqa: E402
    rate_series_comparison as rsc,
)
from continuum_swr_replay.analysis.replay_models.rate import (  # noqa: E402
    visit_rate as vr,
)
from continuum_swr_replay.visualization import figure_utilities  # noqa: E402
from continuum_swr_replay.visualization.palettes import COLORS  # noqa: E402
from continuum_swr_replay.visualization.publication_style import (  # noqa: E402
    check_journal_limits,
    set_publication_style,
)
from scripts.figures import generate_figure04 as figure  # noqa: E402
from tests.support._rate_series_summaries import (  # noqa: E402
    ANIMALS,
    HELDOUT_SETTINGS,
    RUN_PLAN,
    artist,
    assert_curve,
    dots,
    errorbar,
    heldout_scores,
    summary_tables,
    write_heldout,
    write_plan,
    write_run,
)


@pytest.fixture(scope="module")
def tables():
    return summary_tables() | figure.heldout_tables(
        heldout_scores(), 0, 0, figure.HELDOUT_TERMS
    )


@pytest.fixture(scope="module")
def drawn(tables):
    """The figure drawn once, in the paper style with DejaVu Sans (wider than
    Arial: a layout that clears it clears Arial). ``generate_figure`` refuses
    a figure whose texts or panels run into each other (``check_placement``),
    so the figure existing is that check passing."""
    with matplotlib.rc_context():
        figure_utilities.set_figure_defaults(context="paper")
        set_publication_style()
        matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        fig = figure.generate_figure(tables)
        yield fig
    plt.close(fig)


def _ax(fig, panel):
    return figure.panel_axes(fig, panel)


def test_the_letters_sit_by_row_and_column_and_the_figure_is_inside_the_limits(
    drawn,
):
    """Ten panels in the order of the six steps: a, b (two cells), c; d (two
    cells), e, f; g, h, i; j across the width; the letters of a row at one
    height and of a column at one left edge; the saved size within the
    journal's and as wide as the other figures (6.5 in)."""
    letters = {
        t.get_text(): t.get_position() for t in drawn.texts if len(t.get_text()) == 1
    }
    assert sorted(letters) == list("abcdefghij")
    for row in ("abc", "def", "ghi"):
        assert len({letters[k][1] for k in row}) == 1, row
    assert letters["a"][1] > letters["d"][1] > letters["g"][1] > letters["j"][1]
    heldout = _ax(drawn, "heldout").get_position()
    assert heldout.x0 == pytest.approx(_ax(drawn, "all_rates").get_position().x0)
    assert heldout.x1 == pytest.approx(_ax(drawn, "reward_events").get_position().x1)
    for column in ("adgj",):
        assert len({letters[k][0] for k in column}) == 1, column
    assert letters["a"][0] < letters["b"][0] < letters["c"][0]
    # b's cells close, the panels apart
    no_swr, swr = (_ax(drawn, n).get_position() for n in ("no_swr_rates", "swr_rates"))
    gap_b = swr.x0 - no_swr.x1
    gap_ab = no_swr.x0 - _ax(drawn, "all_rates").get_position().x1
    assert gap_b < gap_ab / 2
    assert drawn.get_figwidth() == 6.5
    check_journal_limits(drawn)


def test_panel_a_overlays_the_kinds_over_every_visit(drawn, tables):
    """a: each kind's stored observed rate over every visit together (state
    ``all``), a thin line per animal and the mean, the two kinds on one axis,
    0 to 8 s; d's first cell the same by the time until leaving, 3 s to 0."""
    summary = tables["observed_rates__over_animals__animal"]
    for panel, axis, xlim in (
        ("all_rates", "arrival", (0, 8)),
        ("leaving_observed", "leaving", (3, 0)),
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


def test_panel_c_draws_the_reward_effect_at_the_events_times(drawn, tables):
    """c: the joint model's rew_at_event_times, animal fits, as Figure 5's
    level panels (``draw_values``)."""
    from tests.support._rate_series_summaries import assert_values

    ax = _ax(drawn, "reward_events")
    assert_values(ax, tables, "rew_at_event_times", "per_raw_unit", "joint")
    assert ax.get_yscale() == "log"


def test_the_kinds_are_named_above_the_panels_with_their_events(drawn):
    """One strip, No SWR first, each kind's events summed over the animal
    units of ``plain_rates`` (60 and 600), as Figure 3's legend."""
    (legend,) = drawn.legends
    assert [t.get_text() for t in legend.get_texts()] == [
        "No SWR (n = 60 events)",
        "SWR (n = 600 events)",
    ]


def test_labels_start_with_a_capital(drawn):
    for ax in drawn.axes:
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
    animal thin over its cells with a rate
    (``plain_rates.summarize_observed_rates``: no threshold); the time
    before the pump is not drawn."""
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
    assert ax.get_xlabel() == "Time since arrival (s)"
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
        if x <= ax.get_xlim()[1]
    )


def test_an_observed_axis_follows_the_means_and_marks_an_animals_excursion(tables):
    """a and b: an animal's rate far above the means in one cell does not
    raise the axis (the means' largest value times the headroom); its line is
    kept and marked once where it leaves the axis (the lead, 2026-12-03)."""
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
        fig = figure.generate_figure({**tables, "observed_rates": rates})
    try:
        for panel, state in (("all_rates", "all"), ("swr_rates", "rewarded")):
            ax = _ax(fig, panel)
            cells = RATE_PANELS if panel == "swr_rates" else [panel]
            top = max(_means(_ax(fig, p)) for p in cells)
            assert ax.get_ylim()[1] == pytest.approx(figure.RATE_HEADROOM * top)
            marks = [
                line.get_gid()
                for line in ax.lines
                if (line.get_gid() or "").endswith("|off axis")
            ]
            assert marks.count(f"SWR|{state}|a2|off axis") == 1, panel
    finally:
        plt.close(fig)


def test_the_reward_states_are_named_once_off_the_data(drawn):
    """One legend, in panel b's No SWR cell (its lower right): rewarded solid,
    unrewarded dashed."""
    legends = [ax.get_legend() for ax in drawn.axes if ax.get_legend()]
    assert len(legends) == 1
    (legend,) = legends
    assert legend.axes is _ax(drawn, "no_swr_rates")
    assert [t.get_text() for t in legend.get_texts()] == ["Rewarded", "Unrewarded"]
    assert [h.get_linestyle() for h in legend.legend_handles] == ["-", "--"]


def test_the_clocks_and_the_history_axes_are_linear(drawn):
    """c counts down from 5 s to 0 at the right; f, g and h run from the
    past event's end to 1 s (the lead, 2026-12-02: "show me everything
    linear")."""
    leaving = _ax(drawn, "leaving")
    assert leaving.get_xscale() == "linear" and leaving.get_xlim() == (3, 0)
    assert leaving.get_xlabel() == "Time until leaving (s)"
    for panel in ("after_swr", "after_no_swr", "next_kind"):
        ax = _ax(drawn, panel)
        assert ax.get_xscale() == "linear"
        assert ax.get_xlim() == (0, figure.HISTORY_END_S)


@pytest.mark.parametrize(
    ("panel", "name", "point", "where"),
    [
        ("leaving", "clock_curves", "point", {"term": vr.LEAVING_TERM}),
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


@pytest.mark.parametrize(
    ("panel", "past", "curves"),
    [
        ("after_swr", "SWR", {"SWR": "same", "No SWR": "other"}),
        ("after_no_swr", "No SWR", {"No SWR": "same", "SWR": "other"}),
    ],
)
def test_the_history_panels_are_grouped_by_the_past_event(
    drawn, tables, panel, past, curves
):
    """f, after a SWR event: the SWR model's same-kind curve and the No SWR
    model's other-kind curve; g, after a No SWR event: the No SWR model's
    same-kind curve and the SWR model's other-kind curve. Each kind's lines
    are those rows exactly (``assert_curve``), and no other curve is drawn."""
    ax = _ax(drawn, panel)
    for kind, past_kind in curves.items():
        assert_curve(ax, tables, "history_curves", "lag_s", kind, past_kind=past_kind)
    assert {line.get_gid().split("|")[0] for line in ax.lines if line.get_gid()} == {
        "SWR",
        "No SWR",
    }
    assert ax.get_title() == f"After a {past} event"
    assert ax.get_xlabel() == "Time since the past\nevent's end (s)"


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


def test_the_kind_panel_draws_the_kind_model_after_each_kind(drawn, tables):
    """Panel h: the odds of a SWR event after a No SWR event and after a SWR
    event, each in the color of the past event's kind and named in it."""
    ax = _ax(drawn, "next_kind")
    for past in ("SWR", "No SWR"):
        rows = tables["history_curves__over_animals__animal"]
        rows = rows[
            (rows["kind"] == "SWR given an event") & (rows["past_kind"] == past)
        ].sort_values("lag_s")
        (line,) = [
            a
            for a in ax.lines
            if a.get_gid() == "SWR given an event|over animals"
            and a.get_color() == COLORS[past]
        ]
        np.testing.assert_allclose(line.get_ydata(), np.exp(rows["estimate"]))
    assert ax.get_ylabel() == "Odds ratio of a SWR event\n(vs no past event)"
    assert [t.get_text() for t in ax.texts] == [
        "After SWR",
        "After No SWR",
    ]


def test_a_missing_table_is_refused_by_name(tmp_path, tables):
    run = write_run(
        tmp_path / "run", {k: v for k, v in tables.items() if k != "lag_curves"}
    )
    with pytest.raises(FileNotFoundError, match="'lag_curves'"):
        figure.read_inputs(run)
    with pytest.raises(FileNotFoundError, match="no summaries"):
        figure.read_inputs(tmp_path / "no_run")


def test_main_reads_the_pinned_run_and_records_what_it_read(
    processed_data_root, monkeypatch, tmp_path
):
    run = paths.rate_series_root() / "trial__response-real"
    write_plan(write_run(run, summary_tables()))
    monkeypatch.setattr(paths, "RATE_SERIES_RUN", run.name)
    heldout = paths.rate_series_root() / "trial-heldout__response-real"
    write_heldout(write_plan(heldout), heldout_scores())
    monkeypatch.setattr(paths, "RATE_SERIES_HELDOUT", (heldout.name, HELDOUT_SETTINGS))
    with matplotlib.rc_context():
        figure.main(["--output-dir", str(tmp_path / "out")])
    assert (tmp_path / "out" / "figure04.pdf").is_file()
    assert (tmp_path / "out" / "figure04.png").is_file()
    record = json.loads((tmp_path / "out" / "figure04.provenance.json").read_text())
    assert record["produced_by"] == "scripts/figures/generate_figure04.py"
    assert record["rate_series_run"] == run.name
    assert set(record["tables"]) == set(figure.TABLES)
    assert record["tables"]["lag_curves"]["git_hash"] == "commit-of-lag_curves"
    # panels a and b's tables, of the run's own rates stage by default
    assert record["rates"]["folder"] == run.name
    assert set(record["rates"]["tables"]) == set(figure.OBSERVED_TABLES)
    assert record["heldout"] == {
        "run": heldout.name,
        "settings": HELDOUT_SETTINGS,
        "scores": {
            "sha256": record["heldout"]["scores"]["sha256"],
            "git_hash": "commit-of-scores",
        },
    }


# --- Panel i: the prediction of held-out visits ---------------------------------------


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
        ("Time course of a visit", "B1 against B0"),
        ("Reward on this visit", "B3 against B1"),
        ("Before leaving", "B4 against B3"),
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
    assert ax.get_ylabel() == "Gain in held-out prediction\n(nats per event)"
    assert ax.get_yscale() == "symlog"
    assert list(ax.get_yticks()) == list(figure.GAIN_TICKS)
    assert any(
        line.get_linestyle() == "--" and list(line.get_ydata()) == [0, 0]
        for line in ax.lines
    )


def _drawn_heldout(tables):
    with matplotlib.rc_context():
        fig = figure.generate_figure(tables)
    ax = _ax(fig, "heldout")
    return fig, ax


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
        figure.heldout_tables(heldout_scores(), 0, 0, (("Made up", "B9 against B1"),))


def test_the_heldout_tables_are_the_animal_units_gains_of_the_comparisons():
    """``heldout_tables`` gives each term's comparison over the animal units
    only (no day fit), from the scores by ``heldout_gains`` and
    ``gain_summary``; the fixture's gain is ``0.01 d (i + 1) (k + 1)`` per
    fold of 10 events, ``d`` the comparison's number of own terms."""
    held = figure.heldout_tables(heldout_scores(), 0, 0, figure.HELDOUT_TERMS)
    gains = held["heldout_gains"]
    assert set(gains["fit_by"]) == {"animal"}
    assert list(gains["comparison"].unique()) == [c for _, c in figure.HELDOUT_TERMS]
    reward = _gains(held, "B3 against B1", "SWR")
    np.testing.assert_allclose(
        reward.to_numpy(), [0.01 * 2 * (i + 1) * 2 / 10 for i in range(len(ANIMALS))]
    )


def test_the_heldout_stage_of_other_fits_is_refused(tmp_path, tables):
    run = write_plan(write_run(tmp_path / "run", summary_tables()))
    other = write_plan(tmp_path / "other", {**RUN_PLAN, "models": ["B0"]})
    folder = write_heldout(other, heldout_scores())
    with pytest.raises(ValueError, match="differ in models"):
        figure.read_inputs(run, folder)
