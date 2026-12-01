"""The supplement to Figure 4 draws what the rate series run's summary tables
hold, on made-up tables (``tests/support/_rate_series_summaries.py``), in the
paper style and the font of a machine without Arial."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from continuum_swr_replay import paths  # noqa: E402
from continuum_swr_replay.analysis.replay_models.rate import (  # noqa: E402
    visit_rate as vr,
)
from continuum_swr_replay.visualization import figure_utilities  # noqa: E402
from continuum_swr_replay.visualization.palettes import COLORS  # noqa: E402
from continuum_swr_replay.visualization.publication_style import (  # noqa: E402
    check_journal_limits,
    set_publication_style,
)
from scripts.figures import generate_supp_figure04 as figure  # noqa: E402
from tests.support._rate_series_summaries import (  # noqa: E402
    assert_curve,
    assert_support,
    assert_values,
    assert_wells,
    summary_tables,
    write_run,
)


@pytest.fixture(scope="module")
def tables():
    return summary_tables()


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


def test_the_letters_sit_by_row_and_column_and_the_figure_is_inside_the_limits(
    drawn,
):
    """A row of four panels and a row of three, left-aligned: the letters of a
    row at one height, of a column at one left edge."""
    letters = {
        t.get_text(): t.get_position() for t in drawn.texts if len(t.get_text()) == 1
    }
    assert sorted(letters) == list("abcdefg")
    for row in ("abcd", "efg"):
        assert len({letters[k][1] for k in row}) == 1, row
    assert letters["a"][1] > letters["e"][1]
    for column in ("ae", "bf", "cg"):
        assert len({letters[k][0] for k in column}) == 1, column
    assert letters["a"][0] < letters["b"][0] < letters["c"][0] < letters["d"][0]
    assert drawn.get_figwidth() == 6.5
    (legend,) = drawn.legends
    assert [t.get_text() for t in legend.get_texts()] == [
        "No SWR (n = 60 events)",
        "SWR (n = 600 events)",
    ]
    check_journal_limits(drawn)


def test_a_row_of_four_and_a_row_of_three_panels_of_one_width(drawn):
    panels = [[panel for panel in row if panel] for row in figure.LAYOUT]
    assert [len(row) for row in panels] == [4, 3]
    assert [row[0] for row in figure.LAYOUT] == ["reward", "rule_change"]
    widths = {
        round(figure.panel_axes(drawn, panel).get_position().width, 6)
        for row in panels
        for panel in row
    }
    assert len(widths) == 1, widths


def test_the_reward_panel_draws_the_models_reward_effect_curve(drawn, tables):
    """Panel a: rewarded over unrewarded by the time since arrival, from the
    model with every term (main panel a before decision D51), each animal,
    the mean over the animals and its band."""
    ax = figure.panel_axes(drawn, "reward")
    for kind in ("SWR", "No SWR"):
        assert_curve(ax, tables, "reward_effect_curves", "time_since_arrival_s", kind)
    assert ax.get_title() == "Reward on this visit, model\n(rewarded over unrewarded)"
    assert ax.get_xlabel() == "Time since arrival (s)"
    assert ax.get_xscale() == ax.get_yscale() == "log"


def test_the_reward_panel_marks_where_both_reward_states_have_events(drawn, tables):
    """Under the axis, each kind's mark covers the points where every animal
    has events of that kind with and without reward, and no other point."""
    ax = figure.panel_axes(drawn, "reward")
    assert_support(ax, tables)
    for kind in ("SWR", "No SWR"):
        for line in ax.lines:
            if line.get_gid() == f"{kind}|support":
                assert line.get_color() == COLORS[kind]
                assert not line.get_clip_on()


def test_the_arrival_panel_draws_the_models_time_course(drawn, tables):
    """Panel b: the time course of a visit (main panel b before D51)."""
    ax = figure.panel_axes(drawn, "arrival")
    for kind in ("SWR", "No SWR"):
        assert_curve(ax, tables, "clock_curves", "point", kind, term=vr.ARRIVAL_TERM)
    assert ax.get_title() == "Time course of a visit\n(model)"


@pytest.mark.parametrize(
    ("panel", "name", "point"),
    [
        (
            "rule_change",
            "count_effect_curves_trials_since_block_change",
            "trials_since_block_change",
        ),
        (
            "patch_stay",
            "count_effect_curves_visits_since_patch_entry",
            "visits_since_patch_entry",
        ),
    ],
)
def test_a_curve_panel_draws_both_kinds_of_the_model_with_every_term(
    drawn, tables, panel, name, point
):
    for kind in ("SWR", "No SWR"):
        assert_curve(figure.panel_axes(drawn, panel), tables, name, point, kind)


def test_the_wells_panel_draws_each_animals_well_levels(drawn, tables):
    """Panel g: one line per animal and kind at exp of each well's level, and
    no summary over the animals."""
    ax = figure.panel_axes(drawn, "wells")
    assert_wells(ax, tables)
    assert not [
        line for line in ax.lines if (line.get_gid() or "").endswith("over animals")
    ]
    assert ax.get_title() == "Wells"
    assert ax.get_xlabel() == "Well"


def test_the_value_panel_draws_the_value_only_model(drawn, tables):
    assert_values(
        figure.panel_axes(drawn, "value"), tables, vr.VALUE, "per_visit_sd", "Q-value"
    )


def test_the_uncertainty_panel_draws_the_model_with_every_term(drawn, tables):
    assert_values(
        figure.panel_axes(drawn, "uncertainty"),
        tables,
        vr.UNCERTAINTY,
        "per_visit_sd",
        "joint",
    )


def test_a_missing_table_is_refused_by_name(tmp_path, tables):
    name = "values__over_animals__animal__Q-value"
    run = write_run(tmp_path / "run", {k: v for k, v in tables.items() if k != name})
    with pytest.raises(FileNotFoundError, match=f"'{name}'"):
        figure.read_inputs(run)


def test_main_reads_the_pinned_run_and_records_what_it_read(
    processed_data_root, monkeypatch, tmp_path, tables
):
    run = paths.rate_series_root() / "trial__response-real"
    write_run(run, tables)
    monkeypatch.setattr(paths, "RATE_SERIES_RUN", run.name)
    with matplotlib.rc_context():
        figure.main(["--output-dir", str(tmp_path / "out")])
    assert (tmp_path / "out" / "supp_figure04.pdf").is_file()
    assert (tmp_path / "out" / "supp_figure04.png").is_file()
    record = json.loads(
        (tmp_path / "out" / "supp_figure04.provenance.json").read_text()
    )
    assert record["produced_by"] == "scripts/figures/generate_supp_figure04.py"
    assert set(record["tables"]) == set(figure.TABLES)
