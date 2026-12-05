"""Figure 4 (where the content lies on the track) lays out its one row on
made-up content along the arms, in the paper style and the font of a machine
without Arial. The panels' drawings are tested where they live
(``tests/scripts/figures/test_figure_script_fixes.py``)."""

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

from continuum_swr_replay.reported.questions import FIGURES  # noqa: E402
from continuum_swr_replay.visualization import figure_utilities  # noqa: E402
from continuum_swr_replay.visualization.content_along_arms_panels import (  # noqa: E402
    N_SEGMENTS,
)
from continuum_swr_replay.visualization.publication_style import (  # noqa: E402
    check_full_width,
    check_journal_limits,
    draft_note,
    set_publication_style,
)
from scripts.figures import _draft_inputs  # noqa: E402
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
    from continuum_swr_replay.visualization.series_figure_standards import (
        events_in_table,
    )

    events = pd.DataFrame({"is_swr": [True, False, False, True, False]})
    assert events_in_table(events) == {"No SWR": 3, "SWR": 2}


def _read(reading=None):
    """Made-up inputs as ``read_event_inputs`` returns them."""
    return _events() | {"record": {"event_table": {"path": "event_table.parquet"}}}


def test_main_saves_the_figure_and_what_it_read(figure, monkeypatch, tmp_path):
    monkeypatch.setattr(figure, "read_event_inputs", _read)
    with matplotlib.rc_context():
        figure.main(["--output-dir", str(tmp_path / "out")])
    assert (tmp_path / "out" / "figure04.png").is_file()
    record = json.loads((tmp_path / "out" / "figure04.provenance.json").read_text())
    assert record["produced_by"] == "scripts/figures/generate_figure04.py"
    assert record["event_table"] == {"path": "event_table.parquet"}
    assert "git_commit" in record and "draft" not in record


def test_a_draft_carries_its_mark_and_records_it(figure, monkeypatch, tmp_path):
    monkeypatch.setattr(figure, "read_event_inputs", _read)
    monkeypatch.setattr(_draft_inputs, "analyzed_epoch_ids", lambda: ["x_HPC"])
    with matplotlib.rc_context():
        figure.main(["--output-dir", str(tmp_path / "out"), "--draft"])
    record = json.loads((tmp_path / "out" / "figure04.provenance.json").read_text())
    assert record["draft"] == draft_note(1)
    assert record["epochs_read"] == ["x_HPC"]


def test_the_draft_mark_is_drawn_under_the_panels(figure, monkeypatch):
    monkeypatch.setattr(_draft_inputs, "analyzed_epoch_ids", lambda: ["x_HPC"])
    with matplotlib.rc_context():
        figure_utilities.set_figure_defaults(context="paper")
        set_publication_style()
        fig = figure.generate_figure(_read())
        _draft_inputs.DraftReading(True).finish(fig, {})
    (mark,) = [t for t in fig.texts if t.get_gid() == "draft mark"]
    assert mark.get_text() == draft_note(1)
    fig.draw_without_rendering()
    assert all(ax.get_tightbbox().y0 > mark.get_window_extent().y1 for ax in fig.axes)
    check_journal_limits(fig)
    check_full_width(fig)
    plt.close(fig)


def test_without_draft_other_epochs_content_files_are_refused(
    figure, monkeypatch, tmp_path
):
    """The content-mass folder holds an epoch the register does not analyze:
    refused without --draft; with it, only the analyzed epochs' files are
    handed to the reader."""
    from types import SimpleNamespace

    folder = tmp_path / "content_mass_along_arms"
    folder.mkdir()
    for epoch_id in ("ad1_e1_HPC", "ad1_e2_HPC", "bd1_e1_HPC"):
        pd.DataFrame({"event_id": ["x"]}).to_parquet(folder / f"{epoch_id}.parquet")
    events = pd.DataFrame(
        {"animal": ["a", "a", "b"], "session_date": ["d1"] * 3,
         "epoch": ["e1", "e2", "e1"], "is_swr": [True, False, True]}
    )  # fmt: skip
    monkeypatch.setattr(
        figure,
        "default_inputs",
        lambda: SimpleNamespace(
            event_table=tmp_path / "e.parquet", content_mass_along_arms=folder
        ),
    )
    monkeypatch.setattr(figure, "read_swr_table", lambda path: events)
    # the content-mass run was made from the current event table
    from continuum_swr_replay.runs.io import sha256_file

    (tmp_path / "e.parquet").write_bytes(b"the event table")
    (folder / "manifest.json").write_text(
        json.dumps({"event_table": {"sha256": sha256_file(tmp_path / "e.parquet")}})
    )
    from continuum_swr_replay.data_loaders import epoch_register

    monkeypatch.setattr(figure, "select_visit_context", lambda table: table)
    for module in (epoch_register, _draft_inputs):
        monkeypatch.setattr(
            module, "analyzed_epoch_ids", lambda: ["ad1_e1_HPC", "ad1_e2_HPC"]
        )
    with pytest.raises(ValueError, match="holds 3 epochs, not the 2 analyzed ones"):
        figure.read_event_inputs()
    # the event table of the analyzed epochs: the folder's extra file is refused
    monkeypatch.setattr(figure, "read_swr_table", lambda path: events.iloc[:2])
    with pytest.raises(
        ValueError, match=r"content_mass_along_arms/\*\.parquet holds 3 epochs"
    ):
        figure.read_event_inputs()
    monkeypatch.setattr(figure, "read_swr_table", lambda path: events)

    class Read(Exception):
        pass

    def reader(selected, paths):
        raise Read(sorted(p.name for p in paths), sorted(selected["animal"]))

    monkeypatch.setattr(figure, "content_mass_along_arms", reader)
    with pytest.raises(Read) as read:
        figure.read_event_inputs(_draft_inputs.DraftReading(True))
    assert read.value.args == (
        ["ad1_e1_HPC.parquet", "ad1_e2_HPC.parquet"],
        ["a", "a"],
    )
