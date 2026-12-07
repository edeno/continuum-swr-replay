"""Figure 3 (what a single event is: its form and where its content lies)
lays out the single event's panels and the track row on made-up events and
made-up content along the arms, in the paper style and the font of a machine
without Arial. The panels' drawings are tested where they live
(``tests/scripts/figures/test_figure_script_fixes.py``)."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.reported.questions import FIGURES
from continuum_swr_replay.visualization import (
    draft_inputs,
    event_property_panels,
    figure_utilities,
)
from continuum_swr_replay.visualization.content_along_arms_panels import (
    N_SEGMENTS,
)
from continuum_swr_replay.visualization.publication_style import (
    check_full_width,
    draft_note,
)
from continuum_swr_replay.visualization.series_figure_standards import (
    events_in_table,
)
from tests.scripts.figures.test_figure_script_fixes import (
    _distance,
    _spider_track,
)
from tests.support._figure03_tables import figure03_state_events


def _content():
    """Made-up inputs of panels e to g, over the events of ``figure03_state_events``."""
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
        "events_by_kind": events_in_table(figure03_state_events()),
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
        matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        fig = figure.generate_figure({"events": figure03_state_events()}, _content())
        yield fig
    plt.close(fig)


def _letters(fig):
    return {
        t.get_text(): t.get_position()
        for t in fig.texts
        if len(t.get_text()) == 1 and t.get_fontweight() == "bold"
    }


def test_seven_letters_in_two_rows_inside_the_limits(drawn):
    """a to d, the event's form; e to g, where its content lies (the lead,
    2026-12-06: one figure for what a single event is): a row's letters at
    one height, a and e in one column."""
    letters = _letters(drawn)
    assert sorted(letters) == list("abcdefg") == list(FIGURES["3"].panels)
    assert len({letters[k][1] for k in "abcd"}) == 1
    assert len({letters[k][1] for k in "efg"}) == 1
    assert letters["a"][1] > letters["e"][1]
    assert letters["a"][0] == letters["e"][0]
    assert drawn.get_figheight() <= 4.5
    check_full_width(drawn)


def test_the_first_row_follows_the_text(figure, drawn):
    """a duration, b spatial extent, c replay speed (two stacked axes), d the
    mean state probabilities, the narrow panel at the row's right (the lead,
    2026-12-04: the text cites them in that order)."""
    upper = [ax for ax in drawn.axes if ax.get_position().y0 > 0.55]
    upper.sort(key=lambda ax: (round(ax.get_position().x0, 3), -ax.get_position().y0))
    labels = [ax.get_xlabel() for ax in upper]
    assert labels[:2] == ["Duration (ms)", "Spatial extent (cm)"]
    assert labels[2:4] == ["", "Replay speed (cm/s)"]  # the stacked speed axes
    state = upper[-1]
    assert [t.get_text() for t in state.get_xticklabels()] == [
        "Continuous",
        "Fragmented",
    ]
    assert state.get_position().width < upper[0].get_position().width


def test_e_starts_at_its_left_edge_and_keeps_a_gap_to_f(figure, drawn):
    """e's drawn content (the two tracks, their names, their color bars)
    starts ``TRACK_LEFT_IN`` from the figure's left edge, and f's y label sits
    ``E_F_GAP_IN`` right of it; the tracks keep equal axes."""
    drawn.draw_without_rendering()
    renderer = drawn.canvas.get_renderer()
    to_figure = drawn.transFigure.inverted()

    def left_right(artists):
        boxes = [a.get_tightbbox(renderer).transformed(to_figure) for a in artists]
        return min(b.x0 for b in boxes), max(b.x1 for b in boxes)

    tracks = [ax for ax in drawn.axes if ax.get_aspect() == 1.0]
    bars = [ax for ax in drawn.axes if ax.get_label() == "<colorbar>"]
    assert len(tracks) == 2 and len(bars) == 2
    e_left, e_right = left_right([*tracks, *bars])
    assert e_left * 6.5 == pytest.approx(figure.TRACK_LEFT_IN, abs=0.02)
    (ax_f,) = [
        ax for ax in drawn.axes if ax.get_title() == "Content time along the arms"
    ]
    f_label = left_right([ax_f.yaxis])[0]
    gap_in = (f_label - e_right) * drawn.get_figwidth()
    assert gap_in == pytest.approx(figure.E_F_GAP_IN, abs=0.02)


def test_f_names_its_zones_and_g_its_lines_and_its_distance(drawn):
    """The review's fixes (2026-12-04): f's gray bars named once ("within 20
    cm"); g's two dotted lines named ("20 cm", "100 cm") and its title says
    what the distance is."""
    from continuum_swr_replay.visualization.content_along_arms_panels import (
        DISTANCE_TITLE,
        ZONE_LABEL,
    )

    (ax_f,) = [
        ax for ax in drawn.axes if ax.get_title() == "Content time along the arms"
    ]
    assert (
        [t.get_text() for t in ax_f.texts if t.get_gid() == "zone label"]
        == [ZONE_LABEL]
        == ["within 20 cm"]
    )
    (ax_g,) = [ax for ax in drawn.axes if ax.get_title() == DISTANCE_TITLE]
    assert [t.get_text() for t in ax_g.texts if t.get_gid() == "distance cut"] == [
        "20 cm",
        "100 cm",
    ]


def test_the_median_marks_are_keyed_once(figure, drawn):
    """The review's fix (2026-12-04): the histograms' triangle and ticks
    keyed once, in the legend strip, not over a panel."""
    kinds, medians = drawn.legends
    assert [t.get_text() for t in medians.get_texts()] == [
        label for _, label in event_property_panels.MEDIAN_KEY
    ]


def test_the_kinds_are_named_with_the_event_tables_numbers(drawn):
    """The legend counts each kind's events in the event table, which every
    panel reads."""
    events = figure03_state_events()
    n = {
        kind: int((events["is_swr"] == (kind == "SWR")).sum())
        for kind in ("No SWR", "SWR")
    }
    legend = drawn.legends[0]
    assert [t.get_text() for t in legend.get_texts()] == [
        f"No SWR (n = {n['No SWR']:,} events)",
        f"SWR (n = {n['SWR']:,} events)",
    ]


def test_rows_that_do_not_count_the_same_events_are_refused(figure):
    """The legend's numbers are every panel's: content inputs over other
    events than a to d's are refused, not drawn under one legend."""
    content = _content() | {"events_by_kind": {"No SWR": 1, "SWR": 2}}
    with pytest.raises(ValueError, match="one selection is drawn"):
        figure.generate_figure({"events": figure03_state_events()}, content)
    plt.close("all")


def test_the_inputs_count_each_kind_in_the_event_table():
    events = pd.DataFrame({"is_swr": [True, False, False, True, False]})
    assert events_in_table(events) == {"No SWR": 3, "SWR": 2}


def _read(reading=None):
    """Made-up content inputs as ``read_content_inputs`` returns them."""
    return _content() | {
        "record": {
            "inputs": [{"path": "event_table.parquet", "sha256": "s"}],
            "details": {"track_epoch": "x_HPC"},
        }
    }


def _stub_inputs(figure, monkeypatch):
    """Both readers return the made-up inputs."""
    monkeypatch.setattr(
        figure,
        "read_figure03_inputs",
        lambda reading: {"events": figure03_state_events()},
    )
    monkeypatch.setattr(figure, "read_figure03_content_inputs", _read)


def test_main_saves_the_figure_and_what_it_read(figure, monkeypatch, tmp_path):
    _stub_inputs(figure, monkeypatch)
    with matplotlib.rc_context():
        figure.main(["--output-dir", str(tmp_path / "out")])
    assert (tmp_path / "out" / "figure03.png").is_file()
    record = json.loads((tmp_path / "out" / "figure03.provenance.json").read_text())
    assert record["figure"] == "figure03"
    assert record["produced_by"] == "scripts/figures/generate_figure03.py"
    event_table, event_speed = record["inputs"]
    assert event_table == {"path": "event_table.parquet", "sha256": "s"}
    assert event_speed["path"].endswith("event_speed")
    assert "manifest_sha256" in event_speed
    assert record["details"] == {"track_epoch": "x_HPC"}
    assert "git_commit" in record and record["draft"] is False


# --- --draft: the event inputs made before the table rebuild ------------------


def test_a_draft_carries_its_mark_and_records_it(figure, monkeypatch, tmp_path):
    """The figure of a draft carries the sentence small and gray under
    everything it draws, inside the saved page; its provenance records the
    sentence and the epochs read. One reading serves both rows' inputs."""
    from continuum_swr_replay.visualization.publication_style import (
        DRAFT_MARK_COLOR,
        SMALL_SIZE,
    )

    seen = []

    def read_inputs(reading):
        seen.append(reading)
        return {"events": figure03_state_events()}

    def read_content_inputs(reading):
        seen.append(reading)
        return _read()

    monkeypatch.setattr(figure, "read_figure03_inputs", read_inputs)
    monkeypatch.setattr(figure, "read_figure03_content_inputs", read_content_inputs)
    monkeypatch.setattr(draft_inputs, "analyzed_epoch_ids", lambda: ["x_HPC"])
    saved = {}
    monkeypatch.setattr(
        figure_utilities,
        "save_figure",
        lambda fig, name, base_dir: saved.update(fig=fig),
    )
    with matplotlib.rc_context():
        figure.main(["--output-dir", str(tmp_path / "out"), "--draft"])
    assert seen[0] is seen[1] and seen[0].draft
    fig = saved["fig"]
    (mark,) = [t for t in fig.texts if t.get_gid() == "draft mark"]
    assert mark.get_text() == draft_note(1)
    assert mark.get_fontsize() == SMALL_SIZE and mark.get_color() == DRAFT_MARK_COLOR
    fig.draw_without_rendering()
    box = mark.get_window_extent()
    for ax in fig.axes:
        assert ax.get_tightbbox().y0 > box.y1
    assert fig.get_tightbbox().y0 * fig.dpi <= box.y0 + 1
    check_full_width(fig)
    record = json.loads((tmp_path / "out" / "figure03.provenance.json").read_text())
    assert record["draft"] is True and record["stale"] == []
    assert record["details"]["draft_note"] == draft_note(1)
    assert record["details"]["epochs_read"] == ["x_HPC"]
    plt.close(fig)


def test_the_kinds_legend_and_the_median_key_do_not_touch(figure, drawn):
    """The kinds' legend, long with its numbers, stays at least
    MEDIAN_KEY_GAP_PT left of the key of a to c's marks, on one row."""
    kinds, medians = drawn.legends
    drawn.draw_without_rendering()
    left, right = kinds.get_window_extent(), medians.get_window_extent()
    assert (
        right.x0 - left.x1
        >= event_property_panels.MEDIAN_KEY_GAP_PT * drawn.dpi / 72 - 0.5
    )
    assert left.y0 < (right.y0 + right.y1) / 2 < left.y1
