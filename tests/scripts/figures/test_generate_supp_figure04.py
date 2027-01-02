"""The supplement to Figure 4 draws what the rate series run's summary tables
hold, on made-up tables (``tests/support/_rate_series_summaries.py``), in the
paper style and the font of a machine without Arial."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from continuum_swr_replay import paths, pinned_runs
from continuum_swr_replay.analysis.event_definition.analysis_rules import (
    analysis_rules,
)
from continuum_swr_replay.analysis.replay_models.rate import io as rate_io
from continuum_swr_replay.analysis.replay_models.rate import (
    models as rate_models,
)
from continuum_swr_replay.analysis.replay_models.rate.comparison import (
    heldout_tables,
)
from continuum_swr_replay.runs import series_pieces as sp
from continuum_swr_replay.runs.fit_provenance import fit_provenance_path
from continuum_swr_replay.visualization.palettes import COLORS
from continuum_swr_replay.visualization.publication_style import (
    check_full_width,
)
from continuum_swr_replay.visualization.series_figure_standards import (
    HELDOUT_AXIS,
)
from scripts.figures import generate_supp_figure04 as figure
from tests.support._covariate_rows import session_behavior, session_rows
from tests.support._covariate_rows import stretch as made_up_stretch
from tests.support._rate_series_summaries import (
    ANIMALS,
    HELDOUT_SETTINGS,
    RUN_PLAN,
    assert_curve,
    assert_support,
    assert_values,
    assert_wells,
    errorbar,
    heldout_scores,
    summary_tables,
    write_heldout,
    write_plan,
    write_run,
)

#: The supplement's held-out terms: each variant of the joint model against it.
VARIANTS = figure.SUPPLEMENT_HELDOUT_TERMS


def _variant_gains(scores):
    return heldout_tables(scores, 0, 0, VARIANTS)


def _without_variants(scores):
    """The scores of a run made before 2026-12-03: no variant was fitted."""
    return scores[~scores["model"].isin(rate_models.VARIANTS)]


@pytest.fixture(scope="module")
def tables():
    """A run with the variants of the joint model."""
    return summary_tables() | _variant_gains(heldout_scores())


@pytest.fixture(scope="module")
def old_tables():
    """A run made before 2026-12-03: no ``joint:unc`` values, no variant
    scored."""
    tables = summary_tables() | _variant_gains(_without_variants(heldout_scores()))
    del tables[figure.values_over_animals(figure.UNCERTAINTY_MODEL)]
    return tables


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
        matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        fig = figure.generate_figure(tables, stretch, behavior)
        yield fig
    plt.close(fig)


def test_the_letters_sit_by_row_and_column_and_the_figure_is_inside_the_limits(
    drawn, tables
):
    """The diagram across the top, then two rows of four panels across the
    full width (no empty cell): the letters of a row at one height; the
    rows' first letters at one left edge."""
    letters = {
        t.get_text(): t.get_position()
        for t in drawn.texts
        if len(t.get_text()) == 1 and t.get_fontweight() == "bold"
    }
    assert sorted(letters) == list("abcdefghi")
    for row in ("bcde", "fghi"):
        assert len({letters[k][1] for k in row}) == 1, row
    assert letters["a"][1] > letters["b"][1] > letters["f"][1]
    assert letters["b"][0] == letters["f"][0]
    assert letters["b"][0] < letters["c"][0] < letters["d"][0] < letters["e"][0]
    n = figure.events_by_kind(tables["plain_rates"])
    (legend,) = drawn.legends
    assert [t.get_text() for t in legend.get_texts()] == [
        f"{kind} (n = {n[kind]:,} events)" for kind in ("No SWR", "SWR")
    ]
    check_full_width(drawn)


def test_two_rows_of_four_each_of_one_width(drawn):
    """No empty cell: two rows of four panels across the full width, the
    panels of a row of one width; the held-out panel last."""
    assert [len(row) for row in figure.LAYOUT] == [4, 4]
    assert figure.LAYOUT[-1][-1] == "heldout"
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
    assert ax.get_xlabel() == "Since\narrival (s)"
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
        assert_curve(
            ax, tables, "clock_curves", "point", kind, term=rate_models.ARRIVAL_TERM
        )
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
        figure.panel_axes(drawn, "value"),
        tables,
        rate_models.VALUE,
        "per_visit_sd",
        "Q-value",
    )


def test_the_uncertainty_panel_draws_the_joint_model_with_it(drawn, tables):
    """e: the uncertainty slope of ``joint:unc`` (the uncertainty left the
    joint model, the lead's decision of 2026-12-03), titled so."""
    ax = figure.panel_axes(drawn, "uncertainty")
    assert_values(ax, tables, rate_models.UNCERTAINTY, "per_visit_sd", "joint:unc")
    assert ax.get_title() == "Uncertainty\n(joint model with it)"
    assert "joint:unc" in rate_models.VARIANTS


def _held_out_labels(ax):
    return [t.get_text().replace("\n", " ") for t in ax.get_xticklabels()]


def test_the_heldout_panel_draws_each_variant_against_joint(drawn, tables):
    """i: for each variant, No SWR then SWR, a dot per animal at its gain and
    the mean over the animals from ``low`` to ``high``, on Figure 4j's axis."""
    ax = figure.panel_axes(drawn, "heldout")
    assert [c for _, c in VARIANTS] == [
        f"{name} against joint"
        for name in (
            "joint:unc",
            "joint:value-smooth",
            "joint:evidence",
            "joint:relative-value",
        )
    ]
    assert _held_out_labels(ax) == [label for label, _ in VARIANTS]
    gains = tables["heldout_gains"]
    summary = tables["heldout_gain_summary"]
    for label, comparison in VARIANTS:
        for kind in ("No SWR", "SWR"):
            rows = gains[(gains["comparison"] == comparison) & (gains["kind"] == kind)]
            (collection,) = [
                c for c in ax.collections if c.get_gid() == f"{label}|{kind}|animals"
            ]
            assert sorted(collection.get_offsets()[:, 1]) == pytest.approx(
                sorted(rows["gain_per_event"])
            )
            assert len(rows) == len(ANIMALS)
            (row,) = summary[
                (summary["comparison"] == comparison) & (summary["kind"] == kind)
            ].itertuples()
            assert errorbar(ax, f"{label}|{kind}|over animals") == pytest.approx(
                (row.estimate, row.low, row.high)
            )
    assert ax.get_yscale() == "symlog"
    assert list(ax.get_yticks()) == list(HELDOUT_AXIS[2])


def test_a_run_without_the_variants_draws_their_places_empty(
    old_tables, stretch, behavior
):
    """A run made before 2026-12-03: e keeps its axes and title with a note
    and no dot; i keeps every variant's place and label with no dot."""
    with matplotlib.rc_context():
        fig = figure.generate_figure(old_tables, stretch, behavior)
    try:
        e = figure.panel_axes(fig, "uncertainty")
        assert not e.collections
        assert [t.get_text() for t in e.texts if t.get_gid() == "not in this run"] == [
            "Not in this run\n(no joint:unc fit)"
        ]
        assert e.get_title() == "Uncertainty\n(joint model with it)"
        i = figure.panel_axes(fig, "heldout")
        assert _held_out_labels(i) == [label for label, _ in VARIANTS]
        assert not i.collections
        assert [t.get_text() for t in i.texts if t.get_gid() == "not in this run"] == [
            "Not in this run\n(no variant scored)"
        ]
    finally:
        plt.close(fig)


def _heldout(tmp_path, scores):
    return write_heldout(write_plan(tmp_path / "heldout"), scores)


def test_a_missing_table_is_refused_by_name(tmp_path, tables):
    name = "values__over_animals__animal__Q-value"
    run = write_run(tmp_path / "run", {k: v for k, v in tables.items() if k != name})
    write_plan(run)
    with pytest.raises(FileNotFoundError, match=f"'{name}'"):
        figure.read_inputs(run, _heldout(tmp_path, heldout_scores()))


def test_the_inputs_read_the_variants_when_the_run_has_them(tmp_path, tables):
    """The ``joint:unc`` values are read when stored, not required; the
    gains are those of the variants the held-out stage scored; a held-out
    stage of other fits is refused."""
    name = figure.values_over_animals(figure.UNCERTAINTY_MODEL)
    whole = {k: v for k, v in tables.items() if not k.startswith("heldout")}
    run = write_plan(write_run(tmp_path / "run", whole))
    read = figure.read_inputs(run, _heldout(tmp_path, heldout_scores()))
    assert name in read
    assert set(read["heldout_gains"]["comparison"]) == {c for _, c in VARIANTS}
    old = write_plan(
        write_run(tmp_path / "old", {k: v for k, v in whole.items() if k != name})
    )
    read = figure.read_inputs(
        old,
        write_heldout(write_plan(tmp_path / "h2"), _without_variants(heldout_scores())),
    )
    assert name not in read and read["heldout_gains"].empty
    other = write_plan(tmp_path / "other", {**RUN_PLAN, "models": ["B0"]})
    with pytest.raises(ValueError, match="differ in models"):
        figure.read_inputs(run, write_heldout(other, heldout_scores()))


def write_cohorts(run, animals=("aa",)) -> None:
    """Made-up cohort rows of each animal, as the run's cohort step stores
    them, with their provenance sidecars."""
    (run / "cohorts").mkdir(parents=True, exist_ok=True)
    for animal in animals:
        swr, no_swr = session_rows(animal=animal)
        for kind, rows in (("swr", swr), ("no_swr", no_swr)):
            key = (animal, "20200101", "02_r1")
            cohort = rate_models.CohortRows(
                kind={"swr": "SWR", "no_swr": "No SWR"}[kind], rows=rows, counts={}
            )
            path = sp.cohort_path(run, animal, kind)
            rate_io.save_cohort(path, {key: cohort}, rules=analysis_rules())
            fit_provenance_path(path).write_text(json.dumps({"git_hash": "x"}))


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
    assert not [t for t in texts if "held at" in t.lower()]


def test_the_stretch_is_read_from_the_runs_cohorts_in_animal_order(tmp_path):
    run = tmp_path / "run"
    write_cohorts(run, animals=("bb", "aa"))
    stretch, read = figure.read_stretch(run)
    assert stretch.visits["animal"].iloc[0] == "aa"
    assert [p.name for p in read] == ["aa__swr.cohort.json", "aa__no_swr.cohort.json"]


def test_a_run_without_cohorts_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="no cohort rows"):
        figure.read_stretch(tmp_path)


def test_main_reads_the_pinned_run_and_records_what_it_read(
    processed_data_root, monkeypatch, tmp_path, tables
):
    run = paths.rate_series_root() / "trial__response-real"
    write_plan(write_run(run, tables))
    write_cohorts(run)
    monkeypatch.setattr(pinned_runs, "RATE_SERIES_RUN", run.name)
    heldout = paths.rate_series_root() / "trial-heldout__response-real"
    write_heldout(write_plan(heldout), heldout_scores())
    monkeypatch.setattr(
        pinned_runs, "RATE_SERIES_HELDOUT", (heldout.name, HELDOUT_SETTINGS)
    )
    monkeypatch.setattr(
        figure,
        "read_behavior_with_dio",
        lambda stretch: (session_behavior(), {"made": "up"}, []),
    )
    with matplotlib.rc_context():
        figure.main(["--output-dir", str(tmp_path / "out")])
    assert (tmp_path / "out" / "supp_figure04.pdf").is_file()
    assert (tmp_path / "out" / "supp_figure04.png").is_file()
    record = json.loads(
        (tmp_path / "out" / "supp_figure04.provenance.json").read_text()
    )
    assert record["produced_by"] == "scripts/figures/generate_supp_figure04.py"
    details = record["details"]
    by_name = {entry["path"].rsplit("/", 1)[1]: entry for entry in record["inputs"]}
    read = {
        *figure.TABLES,
        figure.values_over_animals(figure.UNCERTAINTY_MODEL),
        *figure.PAGE3_TABLES,
        *figure.RASTER_TABLES,
    }
    assert {f"{name}.parquet" for name in read} <= set(by_name)
    assert details["heldout"]["run"] == heldout.name
    assert by_name["scores.parquet"]["git_hash"] == "commit-of-scores"
    assert details["heldout"]["comparisons"] == sorted(c for _, c in VARIANTS)
    assert details["stretch"]["visit_indices"] == list(range(30, 42))
    assert {"aa__swr.cohort.json", "aa__no_swr.cohort.json"} <= set(by_name)
    assert details["behavior"] == {"made": "up"}
    # the second page, from the run's own rates stage by default
    assert (tmp_path / "out" / "supp_figure04_page2.pdf").is_file()
    # the third page, from the run and its held-out stage
    assert (tmp_path / "out" / "supp_figure04_page3.png").is_file()
    assert details["page3"]["tables"] == list(figure.PAGE3_TABLES)
    assert details["page3"]["comparisons"] == sorted(c for _, c in figure.HELDOUT_TERMS)


@pytest.fixture(scope="module")
def second_page(tables):
    with matplotlib.rc_context():
        matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        fig = figure.generate_raster_figure(tables)
        yield fig
    plt.close(fig)


def test_the_second_page_draws_the_stored_rasters(second_page, tables):
    """j and k: each kind's stored density (rewarded block above unrewarded,
    the gap between) as an image, NaN where no visit is at risk; l: the
    rule's session, a line at each of its starts; letters j, k, l (the
    first page ends at i)."""
    import numpy as np

    from continuum_swr_replay.analysis.replay_models.rate import event_rasters as er

    letters = {t.get_text() for t in second_page.texts if len(t.get_text()) == 1}
    assert letters == {"j", "k", "l"}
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
    check_full_width(second_page)


@pytest.fixture(scope="module")
def third_page():
    tables = summary_tables() | heldout_tables(
        heldout_scores(), 0, 0, figure.HELDOUT_TERMS
    )
    with matplotlib.rc_context():
        matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        fig = figure.generate_page3_figure(tables)
        yield fig, tables
    plt.close(fig)


def test_the_third_page_names_the_kinds_with_the_rate_series_numbers(third_page):
    fig, tables = third_page
    n = figure.events_by_kind(tables["plain_rates"])
    (legend,) = fig.legends
    assert [t.get_text() for t in legend.get_texts()] == [
        f"{kind} (n = {n[kind]:,} events)" for kind in ("No SWR", "SWR")
    ]


def test_the_third_page_draws_the_rate_panels_no_main_figure_draws(third_page):
    """m (the model's leaving curve with the event rule's drop), n (the
    reward on earlier visits) and o (over the session) in one row, p (the
    held-out gains of each term) across the width under them, lettered from
    m (the second page ends at l; the lead, 2026-12-04); within the
    journal's limits."""
    from continuum_swr_replay.reported.questions import FIGURES

    fig, tables = third_page
    letters = {
        t.get_text(): t.get_position()
        for t in fig.texts
        if len(t.get_text()) == 1 and t.get_fontweight() == "bold"
    }
    assert sorted(letters) == list("mnop")
    assert FIGURES["S4"].panels.endswith("mnop")
    assert len({letters[k][1] for k in "mno"}) == 1
    assert letters["m"][1] > letters["p"][1] and letters["m"][0] == letters["p"][0]
    axes = {n: figure.cell_axes(fig, figure.PAGE3_LAYOUT, n)
            for row in figure.PAGE3_LAYOUT for n in row}  # fmt: skip
    for kind in ("SWR", "No SWR"):
        assert_curve(axes["leaving"], tables, "clock_curves", "point", kind,
                     term=rate_models.LEAVING_TERM)  # fmt: skip
        assert_curve(axes["reward_history"], tables, "lag_curves", "lag", kind)
        assert_curve(axes["drift"], tables, "drift_curves", "point", kind)
    labels = [
        t.get_text().replace("\n", " ") for t in axes["heldout_terms"].get_xticklabels()
    ]
    assert labels == [label for label, _ in figure.HELDOUT_TERMS]
    check_full_width(fig)
