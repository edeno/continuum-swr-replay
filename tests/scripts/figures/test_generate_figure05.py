"""Figure 5 draws what the content series run's summary tables hold, on
made-up tables (``tests/support/_content_series_summaries.py``), in the paper
style and the font of a machine without Arial."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from continuum_swr_replay.analysis.replay_models.content import (  # noqa: E402
    content_series as cs,
)
from continuum_swr_replay.visualization import figure_utilities  # noqa: E402
from continuum_swr_replay.visualization.publication_style import (  # noqa: E402
    check_journal_limits,
    set_publication_style,
)
from scripts.figures import generate_figure05 as figure  # noqa: E402
from tests.support._content_series_summaries import (  # noqa: E402
    ANIMALS,
    summary_tables,
)
from tests.support._rate_series_summaries import (  # noqa: E402
    artist,
    assert_curve,
    assert_values,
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


def _letters(fig):
    return {
        t.get_text(): t.get_position()
        for t in fig.texts
        if len(t.get_text()) == 1 and t.get_fontweight() == "bold"
    }


def test_eight_letters_one_per_panel_by_row_inside_the_limits(drawn):
    """a to h, the cells of a joined panel under one letter, the last slot
    lettered and empty; the letters of a row at one height."""
    letters = _letters(drawn)
    assert sorted(letters) == list("abcdefgh")
    for row in ("ab", "cd", "ef", "gh"):
        assert len({letters[k][1] for k in row}) == 1, row
    assert letters["a"][1] > letters["c"][1] > letters["e"][1] > letters["g"][1]
    for column in ("aceg",):
        assert len({letters[k][0] for k in column}) == 1
    slot = figure.panel_axes(drawn, "open_slot")
    assert not slot.lines and not slot.collections
    assert drawn.get_figwidth() == 6.5
    check_journal_limits(drawn)


def test_the_kinds_and_the_classes_are_named_above_the_panels(drawn):
    kinds, classes = drawn.legends
    assert [t.get_text() for t in kinds.get_texts()] == [
        "No SWR (n = 60 events)",
        "SWR (n = 600 events)",
    ]
    assert [t.get_text() for t in classes.get_texts()][0] == "Current arm"


def test_panel_a_draws_each_animal_and_the_summary_where_every_animal_has_one(
    drawn, tables
):
    ax = figure.panel_axes(drawn, "arrival_swr")
    over = tables["observed_shares__over_animals__animal"]
    rows = over[
        (over["kind"] == "SWR")
        & (over["axis"] == "arrival")
        & (over["state"] == "all")
        & over["point"].notna()
        & over["share_current"].notna()
    ].sort_values("point")
    line = artist(ax, "SWR|current|all|mean")
    np.testing.assert_allclose(line.get_xdata(), rows["point"])
    np.testing.assert_allclose(line.get_ydata(), rows["share_current"])
    # the first cell has too few events: no animal's line or mean is there
    for animal in ANIMALS:
        drawn_line = artist(ax, f"SWR|current|all|{animal}")
        assert len(drawn_line.get_xdata()) == len(rows)


def test_panel_c_draws_the_two_way_rates_by_reward_state(drawn, tables):
    ax = figure.panel_axes(drawn, "rates_no_swr")
    over = tables["content_weighted_rates__over_animals__animal"]
    for content in ("current", "remote"):
        for state in ("rewarded", "unrewarded"):
            rows = over[
                (over["kind"] == "No SWR")
                & (over["axis"] == "arrival")
                & (over["grouping"] == "two_way")
                & (over["content"] == content)
                & (over["state"] == state)
                & np.isfinite(over["estimate"])
            ].sort_values("point")
            line = artist(ax, f"No SWR|{content}|{state}|mean")
            np.testing.assert_allclose(line.get_ydata(), rows["estimate"])
            assert line.get_linestyle() == ("-" if state == "rewarded" else "--")


def test_the_model_panels_draw_the_joint_models_rows(drawn, tables):
    assert_values(
        figure.panel_axes(drawn, "role_current"),
        tables,
        "role_current",
        "per_raw_unit",
        "joint",
    )
    assert_values(
        figure.panel_axes(drawn, "previous_same"),
        tables,
        cs.PREV_SELF,
        "per_raw_unit",
        "joint:prev",
    )
    for kind in ("No SWR", "SWR"):
        assert_curve(
            figure.panel_axes(drawn, "clock_leaving"),
            tables,
            "clock_curves",
            "point",
            kind,
            axis=cs.LEAVING,
        )


def test_a_rates_table_not_read_whole_is_refused(tables, tmp_path):
    run = {k: v for k, v in tables.items() if not k.startswith(("observed", "content"))}
    run_dir = write_run(tmp_path / "run", run)
    rates = {
        k: v.copy() for k, v in tables.items() if k.startswith(("observed", "content"))
    }
    rates["observed_shares"]["partial"] = True
    rates_dir = write_run(tmp_path / "rates", rates)
    read = figure.read_inputs(
        run_dir,
        write_run(
            tmp_path / "whole",
            {k: v for k, v in tables.items() if k.startswith(("observed", "content"))},
        ),
    )
    assert set(figure.TABLES) | set(figure.RATE_TABLES) == set(read)
    with pytest.raises(ValueError, match="partial"):
        figure.read_inputs(run_dir, rates_dir)
    with pytest.raises(FileNotFoundError, match="lacks the summary"):
        figure.read_inputs(run_dir)  # the run has no rates stage
