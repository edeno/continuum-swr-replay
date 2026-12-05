"""Figure 6 (from one event to the next) draws the rate series' history panels
and the content series' panels of successive events on made-up tables
(``tests/support/_rate_series_summaries.py``,
``_content_series_summaries.py``), in the paper style and the font of a
machine without Arial."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from continuum_swr_replay import paths  # noqa: E402
from continuum_swr_replay.analysis.replay_models.content import (  # noqa: E402
    content_series as cs,
)
from continuum_swr_replay.reported.questions import FIGURES  # noqa: E402
from continuum_swr_replay.visualization import figure_utilities  # noqa: E402
from continuum_swr_replay.visualization.publication_style import (  # noqa: E402
    check_full_width,
    check_journal_limits,
    set_publication_style,
)
from scripts.figures import generate_figure06 as figure  # noqa: E402
from tests.support import _content_series_summaries as content_support  # noqa: E402
from tests.support._rate_series_summaries import (  # noqa: E402
    HELDOUT_SETTINGS,
    artist,
    assert_curve,
    assert_values,
    heldout_scores,
    summary_tables,
    write_heldout,
    write_plan,
    write_run,
)


@pytest.fixture(scope="module")
def tables():
    from continuum_swr_replay.analysis.replay_models.rate.rate_series_comparison import (
        heldout_tables,
    )

    rate = summary_tables() | heldout_tables(
        heldout_scores(), 0, 0, figure.FIGURE6_HELDOUT_TERMS
    )
    content = content_support.summary_tables() | content_support.heldout_tables(
        tuple((label, ((c, False),)) for label, c in figure.FIGURE6_HELDOUT_ENTRIES)
    )
    return rate, content


def _write_content_heldout(run_dir, tables):
    """The content tables' held-out gains as the run's one held-out stage."""
    folder = run_dir / "heldout" / "settings" / "summary"
    folder.mkdir(parents=True)
    tables["heldout_gains"].to_parquet(folder / "gains.parquet")
    tables["heldout_gain_summary"].to_parquet(folder / "gain_summary.parquet")
    return run_dir


@pytest.fixture(scope="module")
def drawn(tables):
    """The figure drawn once in the paper style with DejaVu Sans;
    ``generate_figure`` runs ``check_placement``."""
    with matplotlib.rc_context():
        figure_utilities.set_figure_defaults(context="paper")
        set_publication_style()
        matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        fig = figure.generate_figure(*tables)
        yield fig
    plt.close(fig)


def _letters(fig):
    return {
        t.get_text(): t.get_position()
        for t in fig.texts
        if len(t.get_text()) == 1 and t.get_fontweight() == "bold"
    }


def test_five_letters_in_three_rows_inside_the_limits(drawn):
    """a (two cells) and b; c and d (two cells), the lead's order of
    2026-12-04; e, the held-out gains of the terms the text tests (two
    cells): a row's letters at one height, the rows' first letters in one
    column; every row fills the width."""
    letters = _letters(drawn)
    assert sorted(letters) == list("abcde") == list(FIGURES["6"].panels)
    assert letters["a"][1] == letters["b"][1] > letters["c"][1] == letters["d"][1]
    assert letters["d"][1] > letters["e"][1]
    assert letters["a"][0] == letters["c"][0] == letters["e"][0]
    for row in figure.LAYOUT:
        first = figure.panel_axes(drawn, row[0]).get_position()
        last = figure.panel_axes(drawn, row[-1]).get_position()
        assert first.x0 == pytest.approx(
            figure.panel_axes(drawn, "after_swr").get_position().x0
        )
        assert last.x1 == pytest.approx(
            figure.panel_axes(drawn, "next_kind").get_position().x1
        )
    assert drawn.get_figheight() < 6.5
    check_journal_limits(drawn)
    check_full_width(drawn)


def test_the_cells_of_a_panel_sit_closer_than_the_panels(drawn):
    for left, right, after in (
        ("after_swr", "after_no_swr", "next_kind"),
        ("previous_same", "previous_other", None),
    ):
        a, b = (figure.panel_axes(drawn, n).get_position() for n in (left, right))
        inner = b.x0 - a.x1
        if after:
            assert (
                inner < (figure.panel_axes(drawn, after).get_position().x0 - b.x1) / 2
            )
        else:
            c = figure.panel_axes(drawn, "successive").get_position()
            assert inner < (a.x0 - c.x1) / 2


@pytest.mark.parametrize(
    ("panel", "past", "curves"),
    [
        ("after_swr", "SWR", {"SWR": "same", "No SWR": "other"}),
        ("after_no_swr", "No SWR", {"No SWR": "same", "SWR": "other"}),
    ],
)
def test_a_draws_the_rate_after_each_past_kind(drawn, tables, panel, past, curves):
    ax = figure.panel_axes(drawn, panel)
    for kind, past_kind in curves.items():
        assert_curve(
            ax, tables[0], "history_curves", "lag_s", kind, past_kind=past_kind
        )
    assert ax.get_title() == f"After a {past} event"


def test_a_shares_one_y_axis_labeled_once_and_names_its_time_once(drawn):
    first, second = (figure.panel_axes(drawn, n) for n in ("after_swr", "after_no_swr"))
    assert first.get_ylim() == second.get_ylim()
    assert first.get_ylabel() == "Rate ratio" and second.get_ylabel() == ""
    assert first.get_xlabel() and not second.get_xlabel()


def test_b_draws_the_kind_model_in_neutral_grays_named_by_the_past_kind(drawn, tables):
    """b: color names the kind of the event whose rate is drawn (a's), so
    b's two curves, both the odds of a SWR event, are drawn in neutral grays
    with two line styles and named "after a SWR event" and "after a No SWR
    event" in the panel."""
    from continuum_swr_replay.visualization.rate_series_panels import PAST_KIND_STYLES
    from continuum_swr_replay.visualization.series_figure_standards import KINDS

    ax = figure.panel_axes(drawn, "next_kind")
    assert ax.get_title() == "Kind of the next event"
    assert [t.get_text() for t in ax.get_legend().get_texts()] == [
        "after a SWR event",
        "after a No SWR event",
    ]
    means = [
        line for line in ax.lines if line.get_gid() == "SWR given an event|over animals"
    ]
    assert [(line.get_color(), line.get_linestyle()) for line in means] == [
        (PAST_KIND_STYLES["SWR"][0], "-"),
        (PAST_KIND_STYLES["No SWR"][0], "--"),
    ]
    assert not {line.get_color() for line in ax.lines} & set(KINDS.values())


def test_c_draws_successive_events_against_chance(drawn, tables):
    """c: each kind's stored overlap less chance, 0 to 2 s, the dashed line at
    0."""
    ax = figure.panel_axes(drawn, "successive")
    over = tables[1]["successive_overlap__over_animals__animal"]
    for kind in ("No SWR", "SWR"):
        rows = over[(over["kind"] == kind) & np.isfinite(over["point"])].sort_values(
            "point"
        )
        np.testing.assert_allclose(
            artist(ax, f"{kind}|mean").get_ydata(), rows["difference"]
        )
    assert ax.get_xlim() == (0, 2)
    assert ax.get_ylabel() == "Overlap with the previous\nevent, above chance"
    assert [t.get_text() for t in ax.texts] == ["chance"]


def test_d_draws_the_previous_events_model(drawn, tables):
    """d: ``joint:prev``'s odds for the previous event's arm, same kind and
    other kind, on one odds axis labeled once."""
    for name, estimand in (
        ("previous_same", cs.PREV_SELF),
        ("previous_other", cs.PREV_OTHER),
    ):
        ax = figure.panel_axes(drawn, name)
        assert_values(ax, tables[1], estimand, "per_raw_unit", figure.PREVIOUS_EVENT)
    assert figure.panel_axes(drawn, "previous_other").get_ylabel() == ""


def test_e_draws_each_familys_held_out_gains_on_one_axis(drawn):
    """e: the rate models' clustering and other kind's events (held-out
    visits) and the content model's previous event (held-out events), two
    close cells on one symmetric log axis, labeled once, each family named in
    its cell's title; a dot per animal and kind."""
    rate, content = (figure.panel_axes(drawn, n) for n in figure.LAYOUT[2])
    assert [t.get_text().replace("\n", " ") for t in rate.get_xticklabels()] == [
        "Clustering, same kind",
        "Other kind's events",
    ]
    assert [t.get_text().replace("\n", " ") for t in content.get_xticklabels()] == [
        "Previous event"
    ]
    from continuum_swr_replay.visualization.series_figure_standards import (
        HELDOUT_AXIS,
        HELDOUT_TITLES,
        HELDOUT_YLABEL,
    )

    assert rate.get_ylim() == content.get_ylim() == HELDOUT_AXIS[1]
    assert rate.get_yscale() == content.get_yscale() == "symlog"
    assert rate.get_ylabel() == HELDOUT_YLABEL and not content.get_ylabel()
    assert rate.get_title() == "Rate of events:\n" + _lower_first(
        HELDOUT_TITLES["rate"]
    )
    assert content.get_title() == "Content:\n" + _lower_first(HELDOUT_TITLES["content"])
    for ax, terms in (
        (
            rate,
            [
                (label, f"{label}|{{kind}}|animals")
                for label, _ in figure.FIGURE6_HELDOUT_TERMS
            ],
        ),
        (
            content,
            [
                (label, f"{label}|{{kind}}|{c}|animals")
                for label, c in figure.FIGURE6_HELDOUT_ENTRIES
            ],
        ),
    ):
        for _, gid in terms:
            for kind in ("No SWR", "SWR"):
                (dots,) = [
                    c for c in ax.collections if c.get_gid() == gid.format(kind=kind)
                ]
                assert len(dots.get_offsets()) == 3
    gap = content.get_position().x0 - rate.get_position().x1
    assert 0 < gap < 0.3 * content.get_position().width


def _lower_first(text):
    return text[0].lower() + text[1:]


def test_the_kinds_are_named_with_the_rate_series_numbers(drawn, tables):
    """The legend counts each kind's events in the rate series' rows
    (``plain_rates``), as before the split."""
    from continuum_swr_replay.visualization.series_figure_standards import (
        events_by_kind,
    )

    n = events_by_kind(tables[0]["plain_rates"])
    (legend,) = drawn.legends
    assert [t.get_text() for t in legend.get_texts()] == [
        f"{kind} (n = {n[kind]:,} events)" for kind in ("No SWR", "SWR")
    ]


def test_a_missing_table_is_refused_by_name(tmp_path, tables):
    rate = write_run(
        tmp_path / "rate",
        {k: v for k, v in tables[0].items() if k != "history_curves"},
    )
    content = write_run(tmp_path / "content", tables[1])
    with pytest.raises(FileNotFoundError, match="'history_curves'"):
        figure.read_inputs(rate, content, None, rate / "heldout", content / "heldout")


def test_main_reads_both_runs_and_records_what_it_read(
    processed_data_root, monkeypatch, tmp_path, tables
):
    rate = write_plan(
        write_run(paths.rate_series_root() / "trial__response-real", tables[0])
    )
    content = _write_content_heldout(
        write_run(paths.content_series_root() / "trial__response-real", tables[1]),
        tables[1],
    )
    heldout = paths.rate_series_root() / "trial-heldout__response-real"
    write_heldout(write_plan(heldout), heldout_scores())
    monkeypatch.setattr(paths, "RATE_SERIES_HELDOUT", (heldout.name, HELDOUT_SETTINGS))
    monkeypatch.setattr(paths, "RATE_SERIES_RUN", rate.name)
    monkeypatch.setattr(paths, "CONTENT_SERIES_RUN", content.name)
    monkeypatch.setattr(paths, "CONTENT_SERIES_HELDOUT", (content.name, "settings"))
    with matplotlib.rc_context():
        figure.main(["--output-dir", str(tmp_path / "out")])
    assert (tmp_path / "out" / "figure06.png").is_file()
    record = json.loads((tmp_path / "out" / "figure06.provenance.json").read_text())
    assert record["produced_by"] == "scripts/figures/generate_figure06.py"
    assert record["rate_series_run"] == rate.name
    assert set(record["tables"]) == set(figure.RATE_TABLES)
    assert record["content_series_run"] == content.name
    assert set(record["content_tables"]) == set(figure.CONTENT_TABLES)
    assert set(record["content_rates"]["tables"]) == set(figure.CONTENT_RATE_TABLES)
    assert record["heldout"]["run"] == heldout.name
    assert record["content_heldout"]["settings"] == "settings"
