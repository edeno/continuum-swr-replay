"""The supplement to Figure 4 draws what the rate series run's summary tables
hold, on made-up tables (``tests/support/_rate_series_summaries.py``), in the
paper style and the font of a machine without Arial."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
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
from tests.support._covariate_rows import session_behavior, session_rows  # noqa: E402
from tests.support._covariate_rows import stretch as made_up_stretch  # noqa: E402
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
def stretch():
    return made_up_stretch()


@pytest.fixture(scope="module")
def behavior():
    return session_behavior()


@pytest.fixture(scope="module")
def drawn(tables, stretch, behavior):
    """The figure drawn once in the paper style with DejaVu Sans;
    ``generate_figure`` runs ``check_placement``."""
    with matplotlib.rc_context():
        figure_utilities.set_figure_defaults(context="paper")
        set_publication_style()
        matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        fig = figure.generate_figure(tables, stretch, behavior)
        yield fig
    plt.close(fig)


def test_the_letters_sit_by_row_and_column_and_the_figure_is_inside_the_limits(
    drawn,
):
    """The diagram across the top, then a row of four panels and a row of
    three across the full width (no empty cell): the letters of a row at one
    height; the rows' first letters at one left edge."""
    letters = {
        t.get_text(): t.get_position()
        for t in drawn.texts
        if len(t.get_text()) == 1 and t.get_fontweight() == "bold"
    }
    assert sorted(letters) == list("abcdefgh")
    for row in ("bcde", "fgh"):
        assert len({letters[k][1] for k in row}) == 1, row
    assert letters["a"][1] > letters["b"][1] > letters["f"][1]
    assert letters["b"][0] == letters["f"][0]
    assert letters["b"][0] < letters["c"][0] < letters["d"][0] < letters["e"][0]
    assert drawn.get_figwidth() == 6.5
    (legend,) = drawn.legends
    assert [t.get_text() for t in legend.get_texts()] == [
        "No SWR (n = 60 events)",
        "SWR (n = 600 events)",
    ]
    check_journal_limits(drawn)


def test_a_row_of_four_and_a_row_of_three_each_of_one_width(drawn):
    """No empty cell: four panels, then three across the full width, the
    panels of a row of one width."""
    assert [len(row) for row in figure.LAYOUT] == [4, 3]
    assert all(panel for row in figure.LAYOUT for panel in row)
    assert [row[0] for row in figure.LAYOUT] == ["reward", "rule_change"]
    for row in figure.LAYOUT:
        widths = {
            round(figure.panel_axes(drawn, panel).get_position().width, 6)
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
    # a linear time axis, 0 to 10 s (the lead, 2026-12-02); the ratio on log
    assert ax.get_xscale() == "linear" and ax.get_xlim() == (0, 8)
    assert ax.get_yscale() == "log"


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


def write_cohorts(run, animals=("aa",)) -> None:
    """Made-up cohort rows of each animal, as the run's cohort step stores
    them, with their provenance sidecars."""
    (run / "cohorts").mkdir(parents=True, exist_ok=True)
    for animal in animals:
        swr, no_swr = session_rows(animal=animal)
        for kind, rows in (("swr", swr), ("no_swr", no_swr)):
            key = (animal, "20200101", "02_r1")
            cohort = vr.CohortRows(
                kind={"swr": "SWR", "no_swr": "No SWR"}[kind], rows=rows, counts={}
            )
            path = run / "cohorts" / f"{animal}__{kind}.pkl"
            pd.to_pickle({"cohort": {key: cohort}}, path)
            path.with_suffix(".provenance.json").write_text(
                json.dumps({"git_hash": "x"})
            )


def test_the_diagram_draws_the_stretch_above_the_summaries(drawn, stretch):
    """Panel a is drawn from the stretch, across the figure's width above the
    summary panels: a box per visit of the stretch, and the animal's position
    on top."""
    visits = figure.diagram_axes(drawn, "a|visits")
    boxes = [p for p in visits.patches if (p.get_gid() or "").startswith("visits|")]
    assert len(boxes) == len(stretch.visits)
    top = figure.diagram_axes(drawn, "a|position").get_position()
    bottom = figure.diagram_axes(drawn, "a|earlier").get_position()
    assert top.y0 > bottom.y1 > figure.panel_axes(drawn, "reward").get_position().y1
    assert top.width > 0.7
    texts = [t.get_text() for t in drawn.findobj(matplotlib.text.Text)]
    assert not [t for t in texts if "held" in t.lower()]


def test_the_stretch_is_read_from_the_runs_cohorts_in_animal_order(tmp_path):
    run = tmp_path / "run"
    write_cohorts(run, animals=("bb", "aa"))
    stretch, read = figure.read_stretch(run)
    assert stretch.visits["animal"].iloc[0] == "aa"
    assert [p.name for p in read] == ["aa__swr.pkl", "aa__no_swr.pkl"]


def test_a_run_without_cohorts_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="no cohort rows"):
        figure.read_stretch(tmp_path)


def test_main_reads_the_pinned_run_and_records_what_it_read(
    processed_data_root, monkeypatch, tmp_path, tables
):
    run = paths.rate_series_root() / "trial__response-real"
    write_run(run, tables)
    write_cohorts(run)
    monkeypatch.setattr(paths, "RATE_SERIES_RUN", run.name)
    monkeypatch.setattr(
        figure, "read_behavior", lambda stretch: (session_behavior(), {"made": "up"})
    )
    with matplotlib.rc_context():
        figure.main(["--output-dir", str(tmp_path / "out")])
    assert (tmp_path / "out" / "supp_figure04.pdf").is_file()
    assert (tmp_path / "out" / "supp_figure04.png").is_file()
    record = json.loads(
        (tmp_path / "out" / "supp_figure04.provenance.json").read_text()
    )
    assert record["produced_by"] == "scripts/figures/generate_supp_figure04.py"
    assert set(record["tables"]) == set(figure.TABLES)
    assert record["stretch"]["visit_indices"] == list(range(30, 42))
    assert set(record["cohorts"]) == {"aa__swr.pkl", "aa__no_swr.pkl"}
    assert record["behavior"] == {"made": "up"}
    # the second page, from the run's own rates stage by default
    assert (tmp_path / "out" / "supp_figure04_page2.pdf").is_file()
    assert set(record["rates"]["tables"]) == set(figure.RASTER_TABLES)


@pytest.fixture(scope="module")
def second_page(tables):
    with matplotlib.rc_context():
        figure_utilities.set_figure_defaults(context="paper")
        set_publication_style()
        matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        fig = figure.generate_raster_figure(tables)
        yield fig
    plt.close(fig)


def test_the_second_page_draws_the_stored_rasters(second_page, tables):
    """i and j: each kind's stored density (rewarded block above unrewarded,
    the gap between) as an image, NaN where no visit is at risk; k: the
    rule's session, a line at each of its starts; letters i, j, k."""
    import numpy as np

    from continuum_swr_replay.analysis.replay_models.rate import event_rasters as er

    letters = {t.get_text() for t in second_page.texts if len(t.get_text()) == 1}
    assert letters == {"i", "j", "k"}
    images = [im for ax in second_page.axes for im in ax.get_images()]
    assert len(images) == 4  # two clocks by two kinds
    density = tables["raster_density__arrival"]
    swr = density[(density["kind"] == "SWR") & density["rewarded"]]
    expected = swr.pivot(index="row_bin", columns="cell", values="rate").to_numpy()
    drawn = np.ma.filled(images[1].get_array().astype(float), np.nan)[: len(expected)]
    np.testing.assert_allclose(drawn, expected)
    visits = tables["raster_visits"].drop_duplicates(
        ["animal", "session_date", "epoch", "visit"]
    )
    key = er.choose_example_session(visits, tables["raster_events"])
    events = tables["raster_events"]
    mine = events[
        (events["animal"] == key[0])
        & (events["session_date"] == key[1])
        & (events["kind"] == "SWR")
    ]
    (starts,) = [
        c for ax in second_page.axes for c in ax.collections
        if c.get_gid() == "SWR|starts"
    ]  # fmt: skip
    assert len(starts.get_segments()) == len(mine)
    check_journal_limits(second_page)
