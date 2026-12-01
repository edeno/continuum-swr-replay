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
    visit_rate as vr,
)
from continuum_swr_replay.analysis.replay_models.rate.plain_rates import (  # noqa: E402
    observed_rates,
    summarize_observed_rates,
)
from continuum_swr_replay.visualization import figure_utilities  # noqa: E402
from continuum_swr_replay.visualization.palettes import COLORS  # noqa: E402
from continuum_swr_replay.visualization.publication_style import (  # noqa: E402
    check_journal_limits,
    set_publication_style,
)
from scripts.figures import generate_figure04 as figure  # noqa: E402
from tests.support._rate_series_summaries import (  # noqa: E402
    artist,
    assert_curve,
    summary_tables,
    write_run,
)


@pytest.fixture(scope="module")
def tables():
    return summary_tables()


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
    """Two rows of four panels, no empty cell; the letters of a row at one
    height and of a column at one left edge; the saved size within the
    journal's and as wide as the other figures (6.5 in)."""
    letters = {
        t.get_text(): t.get_position() for t in drawn.texts if len(t.get_text()) == 1
    }
    assert sorted(letters) == list("abcdefgh")
    for row in ("abcd", "efgh"):
        assert len({letters[k][1] for k in row}) == 1, row
    assert letters["a"][1] > letters["e"][1]
    for column in ("ae", "bf", "cg", "dh"):
        assert len({letters[k][0] for k in column}) == 1, column
    assert letters["a"][0] < letters["b"][0] < letters["c"][0] < letters["d"][0]
    assert drawn.get_figwidth() == 6.5
    check_journal_limits(drawn)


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
    rates = observed_rates(tables["reward_effect_curves"])
    return rates, summarize_observed_rates(rates)


@pytest.mark.parametrize(("panel", "kind"), RATE_PANELS.items())
def test_the_rate_panels_draw_the_observed_rates(drawn, tables, panel, kind):
    """Panels a and b: the observed events per second of one kind, rewarded
    solid and unrewarded dashed in the kind's color, the mean over the
    animals thick and each animal thin, at the cells where every animal has
    a rate (``plain_rates.summarize_observed_rates``); the time before the
    pump is not drawn."""
    rates, summary = _observed(tables)
    ax = _ax(drawn, panel)
    for state, style in (("rewarded", "-"), ("unrewarded", "--")):
        over = summary[(summary["kind"] == kind) & (summary["state"] == state)]
        over = over[np.isfinite(over["estimate"])].sort_values("cell")
        assert len(over) > 0
        line = artist(ax, f"{kind}|{state}|mean")
        np.testing.assert_allclose(line.get_xdata(), over["time_since_arrival_s"])
        np.testing.assert_allclose(line.get_ydata(), over["estimate"])
        assert line.get_linestyle() == style and line.get_color() == COLORS[kind]
        for animal in ("a1", "a2", "a3"):
            mine = rates[
                (rates["kind"] == kind)
                & (rates["state"] == state)
                & (rates["animal"] == animal)
                & rates["cell"].isin(over["cell"])
            ].sort_values("cell")
            thin = artist(ax, f"{kind}|{state}|{animal}")
            np.testing.assert_allclose(thin.get_ydata(), mine["rate"])
            assert thin.get_linestyle() == style
            assert thin.get_linewidth() < line.get_linewidth()
    # a1 has 10 s of omission at the first two cells: no unrewarded mean there
    unrewarded = artist(ax, f"{kind}|unrewarded|mean").get_xdata()
    assert min(unrewarded) > min(artist(ax, f"{kind}|rewarded|mean").get_xdata())
    assert not [a for a in ax.lines if "before the pump" in (a.get_gid() or "")]
    assert ax.get_title() == f"{kind} events"
    assert ax.get_ylabel() == "Events per second"
    assert ax.get_xlabel() == "Time since arrival (s)"
    assert ax.get_xscale() == "log" and ax.get_yscale() == "linear"


def test_the_rate_panels_share_their_y_limits_from_zero(drawn):
    limits = {_ax(drawn, panel).get_ylim() for panel in RATE_PANELS}
    assert len(limits) == 1
    ((low, high),) = limits
    assert low == 0 and high > 0
    for panel in RATE_PANELS:
        for line in _ax(drawn, panel).lines:
            assert max(line.get_ydata()) <= high


def test_the_reward_states_are_named_once_off_the_data(drawn):
    """One legend, in panel b (its upper left is empty): rewarded solid,
    unrewarded dashed."""
    legends = [ax.get_legend() for ax in drawn.axes if ax.get_legend()]
    assert len(legends) == 1
    (legend,) = legends
    assert legend.axes is _ax(drawn, "swr_rates")
    assert [t.get_text() for t in legend.get_texts()] == ["Rewarded", "Unrewarded"]
    assert [h.get_linestyle() for h in legend.legend_handles] == ["-", "--"]


def test_a_missing_animal_in_the_counts_is_refused(tables):
    curves = tables["reward_effect_curves"]
    short = {
        **tables,
        "reward_effect_curves": curves[
            ~((curves["animal"] == "a3") & (curves["kind"] == "SWR given an event"))
        ],
    }
    with pytest.raises(ValueError, match="a3"):
        figure.generate_figure(short)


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
    processed_data_root, monkeypatch, tmp_path, tables
):
    run = paths.rate_series_root() / "trial__response-real"
    write_run(run, tables)
    monkeypatch.setattr(paths, "RATE_SERIES_RUN", run.name)
    with matplotlib.rc_context():
        figure.main(["--output-dir", str(tmp_path / "out")])
    assert (tmp_path / "out" / "figure04.pdf").is_file()
    assert (tmp_path / "out" / "figure04.png").is_file()
    record = json.loads((tmp_path / "out" / "figure04.provenance.json").read_text())
    assert record["produced_by"] == "scripts/figures/generate_figure04.py"
    assert record["rate_series_run"] == run.name
    assert set(record["tables"]) == set(figure.TABLES)
    assert record["tables"]["lag_curves"]["git_hash"] == "commit-of-lag_curves"
