"""Supplementary Figure S3's assembly: the saved width, the kinds' legend with
their counts, the draft's mark and the record. The panels' drawings are tested
in ``test_figure_script_fixes.py``; here they are stubbed with axes that draw a
line and a label."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_properties.gamma_power import GAMMA_BANDS
from continuum_swr_replay.visualization.heldout_gain_panels import (
    GROUP_COLORS,
)

COUNTS = {"No SWR": 36738, "SWR": 29787}


def _label(ax, *args) -> None:
    """A stub panel: a line and the labels of a real one."""
    ax.plot([0, 1], [0, 1])
    ax.set_yticks([0, 1])
    ax.set_xlabel("x label")
    ax.set_ylabel("y label")
    ax.set_title("A title")


@pytest.fixture
def figure(offline, monkeypatch):
    """The module with its panels' drawings stubbed."""
    module = offline("scripts.figures.generate_supp_figure03")

    def examples(fig, spec, session, windows, max_pos):
        ax = fig.add_subplot(spec)
        _label(ax)
        return [(ax,)]

    monkeypatch.setattr(module, "draw_examples", examples)
    for name in (
        "draw_transport_speed",
        "draw_well_shares",
        "draw_kind_class_bars",
        "draw_remote_well_by_extent",
    ):
        monkeypatch.setattr(module, name, _label)
    monkeypatch.setattr(
        module, "draw_gamma", lambda axes, curves, levels: [_label(ax) for ax in axes]
    )
    return module


def _inputs(figure) -> dict:
    """What ``events_figure_inputs.read_supp_figure03_inputs`` gives, with the stubbed panels' inputs empty."""
    levels = pd.DataFrame(
        {"rest": [0.3, 0.35], "running": [0.7, 0.75]}, index=list(GAMMA_BANDS)
    )
    position = pd.DataFrame({"linear_position": np.linspace(0, 300, 5)})
    inputs = dict.fromkeys(("gamma", "speed", "places", "place_intervals", "by_extent"))
    inputs |= {key: None for key, *_ in figure.CLASS_PANELS.values()}
    inputs |= {
        "session": {"data": {"position_info": position}},
        "examples": {},
        "gamma_levels": levels,
        "events_by_kind": COUNTS,
        "record": {"inputs": [{"path": "t", "sha256": "s"}], "details": {}},
    }
    return inputs


def test_the_figure_is_saved_at_the_journals_full_width(figure):
    """The saved width is 17.2 to 17.4 cm, in DejaVu Sans too, and the page at
    most 20 cm tall."""
    from continuum_swr_replay.visualization.publication_style import (
        check_full_width,
        saved_size_cm,
    )

    for font in ("sans-serif", "DejaVu Sans"):
        with matplotlib.rc_context({"font.family": font}):
            fig = figure.generate_figure(_inputs(figure))
            width, height = saved_size_cm(fig)
            check_full_width(fig)
        assert 17.2 <= width <= 17.4 and height <= 20.0
        plt.close(fig)


def test_the_kinds_are_named_once_above_the_panels_with_their_counts(figure):
    """One legend above every panel and letter names the kinds with their
    numbers of events."""
    fig = figure.generate_figure(_inputs(figure))
    (legend,) = fig.legends
    assert [t.get_text() for t in legend.get_texts()] == [
        "No SWR (n = 36,738 events)",
        "SWR (n = 29,787 events)",
    ]
    renderer = fig.canvas.get_renderer()
    top = max(
        [ax.get_tightbbox(renderer).y1 for ax in fig.axes]
        + [t.get_window_extent(renderer).y1 for t in fig.texts]
    )
    assert legend.get_window_extent(renderer).y0 > top
    plt.close(fig)


def test_the_speed_and_well_panels_do_not_name_the_kinds(offline):
    """Panels b and c draw the kinds in their colors; the legend above the
    figure names them."""
    module = offline("scripts.figures.generate_supp_figure03")
    distribution = pd.DataFrame(
        {
            "animal": ["a", "a"],
            "group": list(GROUP_COLORS),
            "bin_high": [10.0, 10.0],
            "percent": [100.0, 100.0],
        }
    )
    index = pd.MultiIndex.from_product(
        [[False, True], ["a"]], names=["is_swr", "animal"]
    )
    shares = pd.DataFrame({"remote_well": [0.4, 0.3], "own_well": [0.1, 0.1]}, index)
    fig, (ax_b, ax_c) = plt.subplots(1, 2)
    module.draw_transport_speed(ax_b, distribution)
    module.draw_well_shares(ax_c, shares)
    for ax in (ax_b, ax_c):
        assert not {"No SWR", "SWR"} & {t.get_text() for t in ax.texts}
    plt.close(fig)


def test_main_saves_the_record_and_a_draft_its_mark(figure, monkeypatch, tmp_path):
    """The record holds the commit and every input read; a draft carries its
    mark under the panels and records its sentence, epochs and stale inputs."""
    from continuum_swr_replay.visualization import draft_inputs
    from continuum_swr_replay.visualization.publication_style import draft_note

    monkeypatch.setattr(
        figure, "read_supp_figure03_inputs", lambda reading: _inputs(figure)
    )
    monkeypatch.setattr(draft_inputs, "analyzed_epoch_ids", lambda: ["e_HPC"])
    figure.main(["--output-dir", str(tmp_path), "--draft"])
    record = json.loads((tmp_path / "supp_figure03.provenance.json").read_text())
    assert record["produced_by"] == "scripts/figures/generate_supp_figure03.py"
    assert record["git_commit"] and record["inputs"] == [{"path": "t", "sha256": "s"}]
    assert record["draft"] is True and record["stale"] == []
    assert record["details"]["draft_note"] == draft_note(1)
    assert record["details"]["epochs_read"] == ["e_HPC"]
    fig = figure.generate_figure(_inputs(figure))
    draft_inputs.DraftReading(True).finish(fig)
    (mark,) = [t for t in fig.texts if t.get_gid() == "draft mark"]
    renderer = fig.canvas.get_renderer()
    lowest = min(ax.get_tightbbox(renderer).y0 for ax in fig.axes)
    assert mark.get_window_extent(renderer).y1 < lowest
    plt.close(fig)
