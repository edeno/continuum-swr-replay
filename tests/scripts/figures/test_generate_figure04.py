"""Figure 4 (what the events represent) lays out where the content lies on
the track and the content series' panels, on made-up content along the arms
and made-up content tables (``tests/support/_content_series_summaries.py``),
in the paper style and the font of a machine without Arial. The panels'
drawings are tested where they live
(``tests/visualization/test_content_series_panel_drawings.py``,
``tests/scripts/figures/test_figure_script_fixes.py``)."""

from __future__ import annotations

import importlib
import json
import sys
import types

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from continuum_swr_replay import paths  # noqa: E402
from continuum_swr_replay.reported.questions import FIGURES  # noqa: E402
from continuum_swr_replay.visualization import figure_utilities  # noqa: E402
from continuum_swr_replay.visualization.content_along_arms_panels import (  # noqa: E402
    N_SEGMENTS,
)
from continuum_swr_replay.visualization.publication_style import (  # noqa: E402
    check_journal_limits,
    set_publication_style,
)
from tests.scripts.figures.test_figure_script_fixes import (  # noqa: E402
    _distance,
    _spider_track,
)
from tests.support._content_series_summaries import (  # noqa: E402
    heldout_tables,
    summary_tables,
)
from tests.support._rate_series_summaries import write_run  # noqa: E402


@pytest.fixture(scope="module")
def figure():
    stubbed = {
        "spyglass": types.ModuleType("spyglass"),
        "spyglass.common": types.ModuleType("spyglass.common"),
    }
    stubbed["spyglass.common"].PositionIntervalMap = type("PositionIntervalMap", (), {})
    saved = {name: sys.modules.get(name) for name in stubbed}
    sys.modules.update(stubbed)
    try:
        yield importlib.import_module("scripts.figures.generate_figure04")
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def _events():
    """Made-up inputs of panels a to c."""
    graph, edge_order = _spider_track()
    against = pd.Series(
        np.linspace(-3, 3, 2 * 9 * N_SEGMENTS),
        index=pd.MultiIndex.from_product(
            [[False, True], range(9), range(N_SEGMENTS)],
            names=["is_swr", "arm", "segment"],
        ),
    )
    index = pd.MultiIndex.from_product(
        [[False, True], ["trunk", "leaf"], range(N_SEGMENTS)],
        names=["is_swr", "arm_type", "segment"],
    )
    profiles = pd.DataFrame({"density_per_cm": 0.003}, index=index)
    animals = pd.concat(
        dict.fromkeys(("a", "b"), profiles), names=["animal"]
    ).reorder_levels(["is_swr", "animal", "arm_type", "segment"])
    return {
        "distance": _distance(),
        "place_shares": pd.DataFrame({"at_well": [0.5, 0.2]}, index=[False, True]),
        "profiles": profiles,
        "animal_profiles": animals,
        "even": {
            "density_per_cm": 0.002,
            "at_well_fraction": 0.25,
            "leaf_arm_fraction": 0.4,
            "trunk_arm_fraction": 0.3,
        },
        "against_even": against,
        "track_graph": graph,
        "edge_order": edge_order,
    }


def _content(figure):
    """The made-up content tables Figure 4 reads."""
    tables = summary_tables()
    names = (*figure.TABLES, *figure.RATE_TABLES)
    return {name: tables[name] for name in names} | _heldout(figure)


def _heldout(figure):
    """The made-up held-out gains of h's entries (as stored)."""
    return heldout_tables(
        tuple((label, ((c, False),)) for label, c in figure.FIGURE4_HELDOUT_ENTRIES)
    )


def _write_heldout(run_dir, tables):
    """``tables``' held-out gains as the run's one held-out stage."""
    folder = run_dir / "heldout" / "settings" / "summary"
    folder.mkdir(parents=True)
    tables["heldout_gains"].to_parquet(folder / "gains.parquet")
    tables["heldout_gain_summary"].to_parquet(folder / "gain_summary.parquet")
    return run_dir


@pytest.fixture(scope="module")
def drawn(figure):
    """The figure drawn once, in the paper style with DejaVu Sans;
    ``generate_figure`` refuses texts or panels that run into each other."""
    with matplotlib.rc_context():
        figure_utilities.set_figure_defaults(context="paper")
        set_publication_style()
        matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        fig = figure.generate_figure(_events(), _content(figure))
        yield fig
    plt.close(fig)


def _letters(fig):
    return {
        t.get_text(): t.get_position()
        for t in fig.texts
        if len(t.get_text()) == 1 and t.get_fontweight() == "bold"
    }


def test_nine_letters_in_five_rows_inside_the_limits(figure, drawn):
    """a to c, where the content is on the track; d, the stack; e, the
    classes; f, the current well's arm, g, the arms visited recently, h,
    reward (the lead's order of 2026-12-04); i, the held-out gains of the
    terms the text tests: a row's letters at one height, the rows' first
    letters in one column; the model row and i fill the width; within the
    journal's height."""
    letters = _letters(drawn)
    assert sorted(letters) == list("abcdefghi") == list(FIGURES["4"].panels)
    assert len({letters[k][1] for k in "abc"}) == 1
    assert letters["f"][1] == letters["g"][1] == letters["h"][1]
    tops = [letters[k][1] for k in "adefi"]
    assert tops == sorted(tops, reverse=True) and len(set(tops)) == 5
    assert len({letters[k][0] for k in "adefi"}) == 1
    heldout = figure.panel_axes(drawn, "heldout").get_position()
    assert heldout.x0 == pytest.approx(0.095) and heldout.x1 == pytest.approx(0.99)
    first = figure.panel_axes(drawn, figure.LAYOUT[2][0]).get_position()
    last = figure.panel_axes(drawn, figure.REWARD_MODEL_CELL).get_position()
    assert first.x0 == pytest.approx(0.095) and last.x1 == pytest.approx(0.99)
    assert drawn.get_figwidth() == 6.5
    check_journal_limits(drawn)


def test_a_starts_under_its_letter_and_keeps_a_gap_to_b(figure, drawn):
    """a's drawn content (the two tracks, their names, their color bars)
    starts at the left edge of the lower rows' y labels, and b's y label sits
    ``A_B_GAP_IN`` right of it (the lead, 2026-12-04: a was shifted right);
    the tracks keep equal axes."""
    drawn.draw_without_rendering()
    renderer = drawn.canvas.get_renderer()
    to_figure = drawn.transFigure.inverted()

    def left_right(artists):
        boxes = [a.get_tightbbox(renderer).transformed(to_figure) for a in artists]
        return min(b.x0 for b in boxes), max(b.x1 for b in boxes)

    tracks = [ax for ax in drawn.axes if ax.get_aspect() == 1.0]
    bars = [ax for ax in drawn.axes if ax.get_label() == "<colorbar>"]
    assert len(tracks) == 2 and len(bars) == 2
    a_left, a_right = left_right([*tracks, *bars])
    d_label = left_right([figure.panel_axes(drawn, figure.STACK_CELLS[0]).yaxis])[0]
    assert a_left == pytest.approx(d_label, abs=0.005)
    (ax_b,) = [
        ax for ax in drawn.axes if ax.get_title() == "Content time along the arms"
    ]
    b_label = left_right([ax_b.yaxis])[0]
    gap_in = (b_label - a_right) * drawn.get_figwidth()
    assert gap_in == pytest.approx(figure.A_B_GAP_IN, abs=0.02)


def test_h_draws_the_held_out_gains_of_the_entries_the_text_tests(figure, drawn):
    """h: the subset of the content series' entries, in the text's order,
    one dot per animal and kind, as S5p draws them."""
    ax = figure.panel_axes(drawn, "heldout")
    labels = [t.get_text().replace("\n", " ") for t in ax.get_xticklabels()]
    assert labels == [
        "Arm role",
        "Since arrival",
        "Until leaving",
        "Arms not visited recently",
        "Reward on this visit",
    ]
    for label, comparison in figure.FIGURE4_HELDOUT_ENTRIES:
        for kind in ("No SWR", "SWR"):
            (dots,) = [
                c for c in ax.collections
                if c.get_gid() == f"{label}|{kind}|{comparison}|animals"
            ]  # fmt: skip
            assert len(dots.get_offsets()) == 3
    assert ax.get_title() == "Prediction of held-out events"


def test_f_is_the_current_arm_g_the_arms_visited_recently_h_reward(figure, drawn):
    """f: the current well's arm, two close cells on one y axis; g: the
    previous well's arm's level, then the recency curve, each on its own
    labeled y axis; h: the reward cell alone on its own labeled odds axis,
    0.25 to 4 (the lead, 2026-12-04); the panels apart."""
    f = [figure.panel_axes(drawn, n).get_position() for n in figure.SUMMARY_CELLS]
    g = [figure.panel_axes(drawn, n).get_position() for n in figure.RECENT_CELLS]
    h = figure.panel_axes(drawn, figure.REWARD_MODEL_CELL)
    inner_f = f[1].x0 - f[0].x1
    assert g[0].x0 - f[-1].x1 > 2 * inner_f
    assert h.get_position().x0 - g[-1].x1 > 2 * inner_f
    assert h.get_ylim() == (0.25, 4) and h.get_ylabel() == "Odds ratio\nof content"
    assert h.get_title() == "Current well's arm:\nreward vs no reward"
    for name in figure.RECENT_CELLS:
        ax = figure.panel_axes(drawn, name)
        assert ax.get_ylabel() and ax.yaxis.get_tick_params()["labelleft"]


def test_g_draws_the_models_recency_curve(figure, drawn):
    """g: the model's recency curve (``recency_curves``, ``joint``), each
    kind's animals, mean and band, odds against the visited arms' mean, 0 to
    20 trials, on its own log axis 0.4 to 2.5 (the lead, 2026-12-04: f and g
    the model's results, g to 20 trials); the data are S5n."""
    from tests.support._content_series_summaries import summary_tables as made_up
    from tests.support._rate_series_summaries import assert_curve

    ax = figure.panel_axes(drawn, "recency")
    # the curve is drawn only where the model has rows: the grid's first
    # point, 2 trials, holds none (the made-up table as the real one), and
    # the model's value there is an extrapolation
    tables = made_up()
    units = tables["recency_curves"]
    assert (units.loc[units["point"] == 2, "rows"] == 0).all()
    over = tables["recency_curves__over_animals__animal"]
    supported = {
        **tables,
        "recency_curves": units[units["point"] > 2],
        "recency_curves__over_animals__animal": over[over["point"] > 2],
    }
    for kind in ("No SWR", "SWR"):
        assert_curve(ax, supported, "recency_curves", "point", kind)
    assert ax.get_xlim() == (0, 20) and ax.get_ylim() == (0.4, 2.5)
    assert ax.get_ylabel() == "Odds ratio vs the\nvisited arms' mean"
    assert ax.get_title() == "Another well's arm,\nby trials since visit"
    assert not [line for line in ax.lines if (line.get_gid() or "").endswith("|model")]


def test_the_kinds_are_named_with_the_content_fits_events(drawn):
    (legend,) = drawn.legends
    assert [t.get_text() for t in legend.get_texts()] == [
        "No SWR (n = 60 events)",
        "SWR (n = 600 events)",
    ]


def test_the_rows_of_panels_d_to_g_are_the_moved_cells(figure):
    assert figure.LAYOUT == (
        (*figure.STACK_CELLS, None),
        figure.CLASS_CELLS,
        (*figure.SUMMARY_CELLS, *figure.RECENT_CELLS, figure.REWARD_MODEL_CELL),
        ("heldout",),
    )
    assert "successive" not in {c for row in figure.LAYOUT for c in row}


def test_a_rates_table_not_read_whole_is_refused(figure, tmp_path):
    tables = _content(figure)
    run_dir = _write_heldout(write_run(tmp_path / "run", tables), tables)
    read = figure.read_content_inputs(run_dir)
    assert set(read) == set(tables)
    rates = {k: tables[k].copy() for k in figure.RATE_TABLES}
    rates["observed_shares"]["partial"] = True
    with pytest.raises(ValueError, match="partial"):
        figure.read_content_inputs(run_dir, write_run(tmp_path / "rates", rates))


def test_main_records_the_content_run_it_read(
    figure, processed_data_root, monkeypatch, tmp_path
):
    run = _write_heldout(
        write_run(
            paths.content_series_root() / "trial__response-real", _content(figure)
        ),
        _content(figure),
    )
    monkeypatch.setattr(paths, "CONTENT_SERIES_RUN", run.name)
    monkeypatch.setattr(figure, "read_event_inputs", _events)
    with matplotlib.rc_context():
        figure.main(["--output-dir", str(tmp_path / "out")])
    assert (tmp_path / "out" / "figure04.png").is_file()
    record = json.loads((tmp_path / "out" / "figure04.provenance.json").read_text())
    assert record["produced_by"] == "scripts/figures/generate_figure04.py"
    assert record["content_series_run"] == run.name
    assert set(record["tables"]) == set(figure.TABLES)
    assert set(record["rates"]["tables"]) == set(figure.RATE_TABLES)
    assert record["heldout"]["settings"] == "settings"
