"""The presentation mode's per-panel placement check (the lead's decision of
2026-12-07) is reached only with ``--presentation``: a paper render keeps the
whole-figure check, and the paper export never runs the per-panel one."""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from continuum_swr_replay.visualization import panel_export, presentation_style
from continuum_swr_replay.visualization.panel_export import (
    PanelExport,
    add_panel_options,
)
from continuum_swr_replay.visualization.publication_style import check_placement


def test_the_paper_mode_has_no_presentation_style():
    assert presentation_style.presentation_scale() is None


def test_a_paper_render_still_refuses_overlapping_panels():
    fig = plt.figure(figsize=(4, 3))
    a = fig.add_axes((0.1, 0.1, 0.5, 0.5))
    b = fig.add_axes((0.3, 0.3, 0.5, 0.5))
    fig.draw_without_rendering()
    with pytest.raises(ValueError, match="panels a and b overlap"):
        check_placement(fig, {"a": [a], "b": [b]})
    plt.close(fig)


def test_the_paper_export_never_runs_the_per_panel_check(tmp_path, monkeypatch):
    from continuum_swr_replay.visualization import panel_catalog
    from continuum_swr_replay.visualization.panel_catalog import (
        CatalogPage,
        PanelEntry,
    )
    from continuum_swr_replay.visualization.panel_layout import place_letters

    def refuse(*args, **kwargs):
        raise AssertionError("the per-panel check ran in the paper mode")

    monkeypatch.setattr(PanelExport, "_crowded_alone", staticmethod(refuse))
    page = CatalogPage(
        "fig09", 1, {"a": PanelEntry("one", "One."), "b": PanelEntry("two", "Two.")}
    )
    monkeypatch.setitem(panel_catalog.PAGES, "figure09", page)
    monkeypatch.setattr(panel_export, "PAGES", panel_catalog.PAGES)
    fig = plt.figure(figsize=(6, 3))
    a = fig.add_axes((0.1, 0.2, 0.35, 0.6))
    b = fig.add_axes((0.6, 0.2, 0.35, 0.6))
    fig.draw_without_rendering()
    place_letters(fig, {"a": [a], "b": [b]}, ["ab"])
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(tmp_path))
    add_panel_options(parser)
    args = parser.parse_args(
        ["--panels-dir", str(tmp_path / "p"), "--panels-dpi", "50"]
    )
    files = PanelExport(args, "scripts/figures/generate_figure09.py").export(
        fig, "figure09"
    )
    assert len(files) == 2
    plt.close(fig)
