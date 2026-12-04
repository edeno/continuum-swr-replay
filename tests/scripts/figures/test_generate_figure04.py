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
from tests.support._content_series_summaries import summary_tables  # noqa: E402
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
    names = (*figure.TABLES, *figure.RATE_TABLES, *figure.FITTED_TABLES)
    names += tuple(figure.FITTED_RECENCY_TABLES)
    return {name: tables[name] for name in names}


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


def test_seven_letters_in_four_rows_inside_the_limits(figure, drawn):
    """a to c, where the content is on the track; d, the stack; e, the
    classes; f, the model's summaries, and g (the lead's order of
    2026-12-04): a row's letters at one height, the rows' first letters in
    one column; f and g's row fills the width."""
    letters = _letters(drawn)
    assert sorted(letters) == list("abcdefg") == list(FIGURES["4"].panels)
    assert len({letters[k][1] for k in "abc"}) == 1
    assert letters["f"][1] == letters["g"][1]
    tops = [letters[k][1] for k in "adef"]
    assert tops == sorted(tops, reverse=True) and len(set(tops)) == 4
    assert len({letters[k][0] for k in "adef"}) == 1
    first = figure.panel_axes(drawn, figure.LAYOUT[2][0]).get_position()
    last = figure.panel_axes(drawn, "recency").get_position()
    assert first.x0 == pytest.approx(0.095) and last.x1 == pytest.approx(0.99)
    assert drawn.get_figwidth() == 6.5
    check_journal_limits(drawn)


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
        (*figure.SUMMARY_CELLS, "recency"),
    )
    assert "successive" not in {c for row in figure.LAYOUT for c in row}


def test_a_rates_table_not_read_whole_is_refused(figure, tmp_path):
    tables = _content(figure)
    run_dir = write_run(tmp_path / "run", tables)
    read = figure.read_content_inputs(run_dir)
    assert set(read) == set(tables)
    rates = {k: tables[k].copy() for k in figure.RATE_TABLES}
    rates["observed_shares"]["partial"] = True
    with pytest.raises(ValueError, match="partial"):
        figure.read_content_inputs(run_dir, write_run(tmp_path / "rates", rates))


def test_main_records_the_content_run_it_read(
    figure, processed_data_root, monkeypatch, tmp_path
):
    run = write_run(
        paths.content_series_root() / "trial__response-real", _content(figure)
    )
    monkeypatch.setattr(paths, "CONTENT_SERIES_RUN", run.name)
    monkeypatch.setattr(figure, "read_event_inputs", _events)
    with matplotlib.rc_context():
        figure.main(["--output-dir", str(tmp_path / "out")])
    assert (tmp_path / "out" / "figure04.png").is_file()
    record = json.loads((tmp_path / "out" / "figure04.provenance.json").read_text())
    assert record["produced_by"] == "scripts/figures/generate_figure04.py"
    assert record["content_series_run"] == run.name
    assert set(record["tables"]) == {
        *figure.TABLES,
        *figure.FITTED_TABLES,
        *figure.FITTED_RECENCY_TABLES,
    }
    assert set(record["rates"]["tables"]) == set(figure.RATE_TABLES)
