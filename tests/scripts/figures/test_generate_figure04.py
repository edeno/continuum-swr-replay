"""Figure 4 (where the content lies on the track) lays out its one row on
made-up content along the arms, in the paper style and the font of a machine
without Arial. The panels' drawings are tested where they live
(``tests/scripts/figures/test_figure_script_fixes.py``)."""

from __future__ import annotations

import importlib
import sys
import types

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from continuum_swr_replay.reported.questions import FIGURES  # noqa: E402
from continuum_swr_replay.visualization import figure_utilities  # noqa: E402
from continuum_swr_replay.visualization.content_along_arms_panels import (  # noqa: E402
    N_SEGMENTS,
)
from continuum_swr_replay.visualization.publication_style import (  # noqa: E402
    check_full_width,
    check_journal_limits,
    set_publication_style,
)
from tests.scripts.figures.test_figure_script_fixes import (  # noqa: E402
    _distance,
    _spider_track,
)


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
        "events_by_kind": {"No SWR": 1234, "SWR": 567},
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


@pytest.fixture(scope="module")
def drawn(figure):
    """The figure drawn once, in the paper style with DejaVu Sans;
    ``generate_figure`` refuses texts or panels that run into each other."""
    with matplotlib.rc_context():
        figure_utilities.set_figure_defaults(context="paper")
        set_publication_style()
        matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        fig = figure.generate_figure(_events())
        yield fig
    plt.close(fig)


def _letters(fig):
    return {
        t.get_text(): t.get_position()
        for t in fig.texts
        if len(t.get_text()) == 1 and t.get_fontweight() == "bold"
    }


def test_three_letters_in_one_row_inside_the_limits(drawn):
    """a, b and c in one row at one height (the lead's split of 2026-12-04:
    the track row is a figure of its own), within the journal's size."""
    letters = _letters(drawn)
    assert sorted(letters) == list("abc") == list(FIGURES["4"].panels)
    assert len({letters[k][1] for k in "abc"}) == 1
    check_journal_limits(drawn)
    check_full_width(drawn)


def test_a_starts_at_its_left_edge_and_keeps_a_gap_to_b(figure, drawn):
    """a's drawn content (the two tracks, their names, their color bars)
    starts ``A_LEFT_IN`` from the figure's left edge, and b's y label sits
    ``A_B_GAP_IN`` right of it; the tracks keep equal axes."""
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
    assert a_left * 6.5 == pytest.approx(figure.A_LEFT_IN, abs=0.02)
    (ax_b,) = [
        ax for ax in drawn.axes if ax.get_title() == "Content time along the arms"
    ]
    b_label = left_right([ax_b.yaxis])[0]
    gap_in = (b_label - a_right) * drawn.get_figwidth()
    assert gap_in == pytest.approx(figure.A_B_GAP_IN, abs=0.02)


def test_b_names_its_zones_and_c_its_lines_and_its_distance(drawn):
    """The review's fixes (2026-12-04): b's gray bars named once ("within 20
    cm"); c's two dotted lines named ("20 cm", "100 cm") and its title says
    what the distance is."""
    from continuum_swr_replay.visualization.content_along_arms_panels import (
        DISTANCE_TITLE,
        ZONE_LABEL,
    )

    (ax_b,) = [
        ax for ax in drawn.axes if ax.get_title() == "Content time along the arms"
    ]
    assert (
        [t.get_text() for t in ax_b.texts if t.get_gid() == "zone label"]
        == [ZONE_LABEL]
        == ["within 20 cm"]
    )
    (ax_c,) = [ax for ax in drawn.axes if ax.get_title() == DISTANCE_TITLE]
    assert [t.get_text() for t in ax_c.texts if t.get_gid() == "distance cut"] == [
        "20 cm",
        "100 cm",
    ]


def test_the_kinds_are_named_with_the_event_tables_numbers(drawn):
    (legend,) = drawn.legends
    assert [t.get_text() for t in legend.get_texts()] == [
        "No SWR (n = 1,234 events)",
        "SWR (n = 567 events)",
    ]


def test_the_inputs_count_each_kind_in_the_event_table():
    from continuum_swr_replay.visualization.rate_series_panels import (
        events_in_table,
    )

    events = pd.DataFrame({"is_swr": [True, False, False, True, False]})
    assert events_in_table(events) == {"No SWR": 3, "SWR": 2}


def test_main_saves_the_figure(figure, monkeypatch, tmp_path):
    monkeypatch.setattr(figure, "read_event_inputs", _events)
    with matplotlib.rc_context():
        figure.main(["--output-dir", str(tmp_path / "out")])
    assert (tmp_path / "out" / "figure04.png").is_file()
