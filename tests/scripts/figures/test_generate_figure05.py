"""Figure 5 (from one event to the next) draws the rate series' history panels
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
    check_journal_limits,
    set_publication_style,
)
from scripts.figures import generate_figure05 as figure  # noqa: E402
from tests.support import _content_series_summaries as content_support  # noqa: E402
from tests.support._rate_series_summaries import (  # noqa: E402
    artist,
    assert_curve,
    assert_values,
    summary_tables,
    write_run,
)


@pytest.fixture(scope="module")
def tables():
    return summary_tables(), content_support.summary_tables()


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


def test_four_letters_in_two_rows_inside_the_limits(drawn):
    """a (two cells) and b; c and d (two cells), the lead's order of
    2026-12-04: a row's letters at one height, the rows' first letters in one
    column; both rows fill the width; a short figure."""
    letters = _letters(drawn)
    assert sorted(letters) == list("abcd") == list(FIGURES["5"].panels)
    assert letters["a"][1] == letters["b"][1] > letters["c"][1] == letters["d"][1]
    assert letters["a"][0] == letters["c"][0]
    for row in figure.LAYOUT:
        first = figure.panel_axes(drawn, row[0]).get_position()
        last = figure.panel_axes(drawn, row[-1]).get_position()
        assert first.x0 == pytest.approx(
            figure.panel_axes(drawn, "after_swr").get_position().x0
        )
        assert last.x1 == pytest.approx(
            figure.panel_axes(drawn, "next_kind").get_position().x1
        )
    assert drawn.get_figwidth() == 6.5 and drawn.get_figheight() < 4.5
    check_journal_limits(drawn)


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


def test_b_draws_the_kind_model(drawn, tables):
    ax = figure.panel_axes(drawn, "next_kind")
    assert ax.get_title() == "Kind of the next event"
    assert [t.get_text() for t in ax.texts] == ["After SWR", "After No SWR"]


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
    assert ax.get_ylabel() == "Overlap with the\nprevious event,\nless chance"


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


def test_the_kinds_are_named_with_the_rate_series_events(drawn):
    (legend,) = drawn.legends
    assert [t.get_text() for t in legend.get_texts()] == [
        "No SWR (n = 60 events)",
        "SWR (n = 600 events)",
    ]


def test_a_missing_table_is_refused_by_name(tmp_path, tables):
    rate = write_run(
        tmp_path / "rate",
        {k: v for k, v in tables[0].items() if k != "history_curves"},
    )
    content = write_run(tmp_path / "content", tables[1])
    with pytest.raises(FileNotFoundError, match="'history_curves'"):
        figure.read_inputs(rate, content)


def test_main_reads_both_runs_and_records_what_it_read(
    processed_data_root, monkeypatch, tmp_path, tables
):
    rate = write_run(paths.rate_series_root() / "trial__response-real", tables[0])
    content = write_run(paths.content_series_root() / "trial__response-real", tables[1])
    monkeypatch.setattr(paths, "RATE_SERIES_RUN", rate.name)
    monkeypatch.setattr(paths, "CONTENT_SERIES_RUN", content.name)
    with matplotlib.rc_context():
        figure.main(["--output-dir", str(tmp_path / "out")])
    assert (tmp_path / "out" / "figure05.png").is_file()
    record = json.loads((tmp_path / "out" / "figure05.provenance.json").read_text())
    assert record["produced_by"] == "scripts/figures/generate_figure05.py"
    assert record["rate_series_run"] == rate.name
    assert set(record["tables"]) == set(figure.RATE_TABLES)
    assert record["content_series_run"] == content.name
    assert set(record["content_tables"]) == set(figure.CONTENT_TABLES)
    assert set(record["content_rates"]["tables"]) == set(figure.CONTENT_RATE_TABLES)
