"""Figure 3 (what the events are, and when they occur in a visit) lays out the
single event's panels and the rate series' visit panels, on made-up events
and made-up rate tables (``tests/support/_rate_series_summaries.py``), in the
paper style and the font of a machine without Arial."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from continuum_swr_replay import paths  # noqa: E402
from continuum_swr_replay.reported.questions import FIGURES  # noqa: E402
from continuum_swr_replay.visualization import figure_utilities  # noqa: E402
from continuum_swr_replay.visualization.publication_style import (  # noqa: E402
    check_journal_limits,
    set_publication_style,
)
from tests.scripts.figures.test_figure_script_fixes import (  # noqa: E402
    _figure03_events,
)
from tests.support._rate_series_summaries import (  # noqa: E402
    summary_tables,
    write_run,
)


def _events():
    """Made-up events with each one's mean state probabilities."""
    events = _figure03_events(n=800)
    rng = np.random.default_rng(1)
    return events.assign(
        continuous_prob_mean=rng.uniform(0.5, 0.9, len(events)),
        fragmented_prob_mean=rng.uniform(0.0, 0.3, len(events)),
    )


@pytest.fixture(scope="module")
def figure(offline_module):
    return offline_module


@pytest.fixture(scope="module")
def offline_module():
    import importlib
    import sys
    import types

    # the script's data loaders need no lab database here
    stubbed = {
        "spyglass": types.ModuleType("spyglass"),
        "spyglass.common": types.ModuleType("spyglass.common"),
    }
    stubbed["spyglass.common"].PositionIntervalMap = type("PositionIntervalMap", (), {})
    saved = {name: sys.modules.get(name) for name in stubbed}
    sys.modules.update(stubbed)
    try:
        yield importlib.import_module("scripts.figures.generate_figure03")
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


@pytest.fixture(scope="module")
def drawn(figure):
    """The figure drawn once, in the paper style with DejaVu Sans;
    ``generate_figure`` refuses texts or panels that run into each other
    (``check_placement``)."""
    with matplotlib.rc_context():
        figure_utilities.set_figure_defaults(context="paper")
        set_publication_style()
        matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        fig = figure.generate_figure({"events": _events()}, summary_tables())
        yield fig
    plt.close(fig)


def _letters(fig):
    return {
        t.get_text(): t.get_position()
        for t in fig.texts
        if len(t.get_text()) == 1 and t.get_fontweight() == "bold"
    }


def test_seven_letters_in_two_rows_inside_the_limits(figure, drawn):
    """a to d, the single event; e to g, when the events occur in a visit
    (the lead's order of 2026-12-04): a row's letters at one height, a and e
    in one column; the lower row fills the width."""
    letters = _letters(drawn)
    assert sorted(letters) == list("abcdefg") == list(FIGURES["3"].panels)
    assert len({letters[k][1] for k in "abcd"}) == 1
    assert len({letters[k][1] for k in "efg"}) == 1
    assert letters["a"][1] > letters["e"][1]
    assert letters["a"][0] == letters["e"][0]
    first = figure.panel_axes(drawn, figure.RATE_ROW[0]).get_position()
    last = figure.panel_axes(drawn, figure.RATE_ROW[-1]).get_position()
    assert first.x0 == pytest.approx(0.095) and last.x1 == pytest.approx(0.99)
    assert drawn.get_figwidth() == 6.5
    check_journal_limits(drawn)


def test_e_and_f_are_two_joined_cells_each_closer_than_the_panels(figure, drawn):
    """e's two clocks and f's two kinds: each pair close on one y axis,
    labeled once; the gaps between the panels wider."""
    cells = {n: figure.panel_axes(drawn, n).get_position() for n in figure.RATE_ROW}
    e0, e1, f0, f1, g = (cells[n] for n in figure.RATE_ROW)
    inner = max(e1.x0 - e0.x1, f1.x0 - f0.x1)
    assert inner < (f0.x0 - e1.x1) / 2 and inner < (g.x0 - f1.x1) / 2
    for left, right in figure.JOINED:
        a, b = figure.panel_axes(drawn, left), figure.panel_axes(drawn, right)
        assert a.get_ylim() == b.get_ylim()
        assert a.get_ylabel() == "Events per second" and b.get_ylabel() == ""


def test_e_names_its_clocks_and_f_its_time_once(figure, drawn):
    arrival, leaving = (figure.panel_axes(drawn, n) for n in figure.JOINED[0])
    assert arrival.get_xlabel() == "Since\narrival (s)"
    assert leaving.get_xlabel() == "Until\nleaving (s)"
    no_swr, swr = (figure.panel_axes(drawn, n) for n in figure.JOINED[1])
    assert no_swr.get_xlabel() == "Time since arrival (s)" and swr.get_xlabel() == ""


def test_the_kinds_are_named_with_the_event_tables_events(drawn):
    (legend,) = drawn.legends
    events = _events()
    assert [t.get_text() for t in legend.get_texts()] == [
        f"No SWR (n = {int((~events['is_swr']).sum()):,} events)",
        f"SWR (n = {int(events['is_swr'].sum()):,} events)",
    ]


def test_a_missing_rate_table_is_refused_by_name(figure, tmp_path):
    run = write_run(
        tmp_path / "run",
        {k: v for k, v in summary_tables().items() if k != "observed_rates"},
    )
    with pytest.raises(FileNotFoundError, match="'observed_rates'"):
        figure.read_rate_inputs(run)


def test_main_records_the_rate_run_it_read(
    figure, processed_data_root, monkeypatch, tmp_path
):
    run = write_run(paths.rate_series_root() / "trial__response-real", summary_tables())
    monkeypatch.setattr(paths, "RATE_SERIES_RUN", run.name)
    monkeypatch.setattr(figure, "read_inputs", lambda: {"events": _events()})
    with matplotlib.rc_context():
        figure.main(["--output-dir", str(tmp_path / "out")])
    assert (tmp_path / "out" / "figure03.png").is_file()
    record = json.loads((tmp_path / "out" / "figure03.provenance.json").read_text())
    assert record["produced_by"] == "scripts/figures/generate_figure03.py"
    assert record["rate_series_run"] == run.name
    assert set(record["tables"]) == set(figure.RATE_TABLES)
    assert set(record["rates"]["tables"]) == set(figure.OBSERVED_TABLES)
