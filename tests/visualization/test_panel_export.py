"""Each panel of a figure saved as its own PNG: ``visualization.panel_export``."""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.transforms import Bbox
from PIL import Image

from continuum_swr_replay.visualization import panel_catalog, panel_export
from continuum_swr_replay.visualization.panel_catalog import (
    CatalogPage,
    PanelEntry,
    SharedEntry,
)
from continuum_swr_replay.visualization.panel_export import (
    PanelExport,
    add_panel_options,
    clipped_by_crop,
    collect_slide_panels,
    figure_parts,
    file_name,
    hidden_texts,
    neighbors_in_crop,
    pins_in_record,
    read_slide_choices,
    record_slide_choices,
)
from continuum_swr_replay.visualization.panel_layout import place_letters
from continuum_swr_replay.visualization.publication_style import (
    PANEL_LETTER_GID,
    draw_draft_mark,
)
from continuum_swr_replay.visualization.series_figure_standards import (
    KIND_LEGEND_GID,
    draw_kind_legend,
)

PAGE = CatalogPage(
    label="fig09",
    page=1,
    panels={
        "a": PanelEntry("red-line", "A red line."),
        "b": PanelEntry("blue-dots", "Blue dots."),
    },
    shared={
        KIND_LEGEND_GID: SharedEntry("legend", "event-kinds", "The kinds.", "ab"),
    },
)
"""The synthetic figure's catalog entry."""

SCRIPT = "scripts/figures/generate_figure09.py"
"""A figure script's path, as the export records it."""

RED, BLUE = (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)


@pytest.fixture
def catalog(monkeypatch):
    monkeypatch.setitem(panel_catalog.PAGES, "figure09", PAGE)
    monkeypatch.setattr(panel_export, "PAGES", panel_catalog.PAGES)


@pytest.fixture
def figure():
    """Two lettered panels side by side (a: a red line, b: blue dots), the
    kinds' legend above them and a draft mark below."""
    fig = plt.figure(figsize=(6, 3))
    ax_a = fig.add_axes((0.1, 0.2, 0.35, 0.6))
    ax_b = fig.add_axes((0.6, 0.2, 0.35, 0.6))
    ax_a.plot([0, 1], [0, 1], color=RED, lw=3)
    ax_a.set_title("Red")
    ax_b.scatter([0.2, 0.8], [0.5, 0.5], color=BLUE, s=200)
    ax_b.set_ylabel("Blue")
    fig.draw_without_rendering()
    place_letters(fig, {"a": [ax_a], "b": [ax_b]}, ["ab"])
    draw_kind_legend(fig, {"No SWR": 10, "SWR": 20})
    draw_draft_mark(fig, "Draft")
    yield fig
    plt.close(fig)


def _options(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="out")
    add_panel_options(parser)
    return parser.parse_args(argv)


def test_the_options_default_to_no_export_and_the_paper_style():
    args = _options([])
    assert args.panels_dir is None
    assert args.panels_transparent is False
    assert args.panels_dpi == panel_export.PANEL_DPI
    assert args.presentation is None


def test_the_options_are_read(tmp_path):
    args = _options(
        ["--panels-dir", str(tmp_path), "--panels-transparent", "--panels-dpi", "100"]
    )
    assert args.panels_dir == tmp_path
    assert args.panels_transparent
    assert args.panels_dpi == 100


def test_a_presentation_render_is_not_saved_under_paper():
    from continuum_swr_replay.paths import repository_root

    paper = repository_root() / "paper" / "figures" / "figure09"
    args = _options(["--presentation", "1.3", "--output-dir", str(paper)])
    with pytest.raises(ValueError, match="not saved under paper"):
        PanelExport(args, SCRIPT)


def test_without_the_option_nothing_is_written(figure, tmp_path, catalog):
    assert PanelExport(_options([]), SCRIPT).export(figure, "figure09") == []


def test_parts_are_the_lettered_panels_the_shared_legend_and_the_hidden_marks(
    figure,
):
    parts = figure_parts(figure, [KIND_LEGEND_GID])
    assert sorted(parts.panels) == ["a", "b"]
    assert list(parts.shared) == [KIND_LEGEND_GID]
    gids = sorted(artist.get_gid() for artist in parts.hidden)
    assert gids == [panel_export.DRAFT_MARK_GID, PANEL_LETTER_GID, PANEL_LETTER_GID]


def test_an_unnamed_figure_artist_outside_every_panel_stops_the_export(figure):
    figure.text(0.5, 0.05, "a note under both panels")
    with pytest.raises(ValueError, match="belongs to 0 panels"):
        figure_parts(figure, [KIND_LEGEND_GID])


def test_a_figure_artist_inside_a_panel_goes_with_it(figure):
    note = figure.text(0.2, 0.5, "inside a")
    parts = figure_parts(figure, [KIND_LEGEND_GID])
    assert any(artist is note for artist in parts.panels["a"])


def _colors(path):
    pixels = np.asarray(Image.open(path).convert("RGB")).reshape(-1, 3) / 255
    return pixels


def _has(pixels, color):
    return bool(np.any(np.all(np.abs(pixels - color) < 0.05, axis=1)))


def test_each_panel_is_saved_alone_without_its_letter(figure, tmp_path, catalog):
    export = PanelExport(
        _options(["--panels-dir", str(tmp_path), "--panels-dpi", "100"]), SCRIPT
    )
    files = export.export(figure, "figure09", {"git_commit": "abc", "draft": True})
    names = sorted(path.name for path in files)
    assert names == [
        "fig09_a_red-line.png",
        "fig09_b_blue-dots.png",
        "fig09_legend_event-kinds.png",
    ]
    red = _colors(tmp_path / "fig09_a_red-line.png")
    blue = _colors(tmp_path / "fig09_b_blue-dots.png")
    assert _has(red, RED) and not _has(red, BLUE)
    assert _has(blue, BLUE) and not _has(blue, RED)
    # the letters are back on the figure after the export, and absent from
    # every export: a panel's PNG is no taller than its drawing and the pad
    letters = [t for t in figure.texts if t.get_gid() == PANEL_LETTER_GID]
    assert all(t.get_visible() for t in letters)
    a_height = Image.open(tmp_path / "fig09_a_red-line.png").size[1]
    figure.draw_without_rendering()
    drawn = figure.axes[0].get_tightbbox().height / figure.dpi * 100
    assert a_height <= drawn + 2 * panel_export.PANEL_PAD_PT / 72 * 100 + 2


def test_the_letters_are_absent_from_the_exports(figure, tmp_path, catalog):
    """A letter drawn in a color of its own shows in no export."""
    green = (0.0, 0.8, 0.0)
    for text in figure.texts:
        if text.get_gid() == PANEL_LETTER_GID:
            text.set_color(green)
    PanelExport(
        _options(["--panels-dir", str(tmp_path), "--panels-dpi", "100"]), SCRIPT
    ).export(figure, "figure09")
    for path in tmp_path.glob("*.png"):
        assert not _has(_colors(path), green), path.name


def test_the_manifest_lists_every_file(figure, tmp_path, catalog):
    PanelExport(
        _options(["--panels-dir", str(tmp_path), "--panels-dpi", "100"]), SCRIPT
    ).export(figure, "figure09", {"git_commit": "abc", "draft": True})
    rows = json.loads((tmp_path / "manifest.json").read_text())
    assert [row["file"] for row in rows] == sorted(row["file"] for row in rows)
    by_panel = {row["panel"]: row for row in rows}
    assert set(by_panel) == {"a", "b", "legend"}
    assert by_panel["a"]["needs"] == "fig09_legend_event-kinds.png"
    assert by_panel["a"]["figure"] == "Figure 9"
    assert by_panel["a"]["git_commit"] == "abc"
    assert by_panel["a"]["draft"] is True
    assert by_panel["a"]["description"] == "A red line."
    width, height = Image.open(tmp_path / by_panel["b"]["file"]).size
    assert (by_panel["b"]["width_px"], by_panel["b"]["height_px"]) == (width, height)
    header = (tmp_path / "manifest.csv").read_text().splitlines()[0]
    assert header.split(",") == list(panel_export.MANIFEST_COLUMNS)
    # a second export of the page replaces its rows
    PanelExport(
        _options(["--panels-dir", str(tmp_path), "--panels-dpi", "100"]), SCRIPT
    ).export(figure, "figure09")
    assert len(json.loads((tmp_path / "manifest.json").read_text())) == 3


def test_a_page_whose_letters_are_not_the_catalogs_is_refused(
    figure, tmp_path, monkeypatch
):
    page = CatalogPage("fig09", 1, {"a": PAGE.panels["a"]}, PAGE.shared)
    monkeypatch.setitem(panel_catalog.PAGES, "figure09", page)
    export = PanelExport(_options(["--panels-dir", str(tmp_path)]), SCRIPT)
    with pytest.raises(ValueError, match="letters drawn"):
        export.export(figure, "figure09")


def test_saving_the_figure_is_unchanged_by_an_export(figure, tmp_path, catalog):
    """The figure saved after an export is the figure saved before it."""
    figure.savefig(tmp_path / "before.png", dpi=100)
    PanelExport(
        _options(["--panels-dir", str(tmp_path / "panels"), "--panels-dpi", "100"]),
        SCRIPT,
    ).export(figure, "figure09")
    figure.savefig(tmp_path / "after.png", dpi=100)
    before = np.asarray(Image.open(tmp_path / "before.png"))
    after = np.asarray(Image.open(tmp_path / "after.png"))
    assert np.array_equal(before, after)


def test_a_neighbor_in_a_crop_is_named():
    crop = Bbox.from_extents(0, 0, 10, 10)
    others = {
        "b": Bbox.from_extents(9, 0, 20, 10),
        "c": Bbox.from_extents(10, 0, 20, 10),  # touches only
    }
    assert neighbors_in_crop(crop, others) == ["b"]


def test_a_crop_that_cuts_the_drawing_is_found(figure):
    figure.draw_without_rendering()
    ink = figure.get_tightbbox().transformed(figure.dpi_scale_trans)
    assert not clipped_by_crop(figure, ink.padded(1))
    assert clipped_by_crop(figure, ink.shrunk(0.5, 0.5))


@pytest.mark.parametrize(
    ("label", "panel", "slug", "ok"),
    [
        ("fig03", "c", "event-rate-by-time-since-arrival", True),
        ("figS4-p2", "b", "raster-example-visits", True),
        ("fig05", "legend", "event-kinds", True),
        ("fig5", "c", "rate", False),
        ("fig03", "C", "rate", False),
        ("fig03", "c", "Event_rate", False),
        ("fig03", "c", "rate by time", False),
    ],
)
def test_names_follow_the_pattern(label, panel, slug, ok):
    if ok:
        assert file_name(label, panel, slug) == f"{label}_{panel}_{slug}.png"
    else:
        with pytest.raises(ValueError, match="name pattern"):
            file_name(label, panel, slug)


def test_the_pins_a_record_names_are_found(monkeypatch):
    from continuum_swr_replay import pinned_runs

    monkeypatch.setattr(pinned_runs, "CONTENT_SERIES_RUN", "run-a")
    monkeypatch.setattr(pinned_runs, "CONTENT_SERIES_HELDOUT", ("run-a", "folds5"))
    record = {"inputs": [{"path": "x/run-a/heldout/folds5/gains.parquet"}]}
    found = pins_in_record(record)
    assert "CONTENT_SERIES_RUN" in found and "CONTENT_SERIES_HELDOUT" in found
    assert "RATE_SERIES_RUN" not in found
    assert pins_in_record({"inputs": [{"path": "x/run-ab/y"}]}) == []


def test_every_catalog_name_follows_the_pattern():
    for page in panel_catalog.PAGES.values():
        for letter, entry in page.panels.items():
            file_name(page.label, letter, entry.slug)
            assert entry.description.endswith(".")
        for entry in page.shared.values():
            file_name(page.label, entry.role, entry.slug)
            assert set(entry.needed_by) <= set(page.panels)


def test_a_panel_running_into_another_stops_the_export(figure, tmp_path, catalog):
    """A panel whose drawing reaches into a neighbor's is refused, naming it."""
    ax_a, ax_b = figure.axes[:2]
    ax_b.set_position((0.3, 0.2, 0.35, 0.6))
    export = PanelExport(_options(["--panels-dir", str(tmp_path)]), SCRIPT)
    with pytest.raises(ValueError, match="runs into the drawing of b"):
        export.export(figure, "figure09")


def test_an_axis_label_longer_than_its_axis_is_inside_the_drawn_box():
    """matplotlib's axes extent collapses a long axis label; the export's does
    not, so the crop holds the whole label."""
    fig = plt.figure(figsize=(4, 3))
    ax = fig.add_axes((0.4, 0.3, 0.2, 0.4))
    label = ax.set_xlabel("a very long x label that overhangs the axes")
    fig.draw_without_rendering()
    box, text = panel_export.drawn_box([ax]), label.get_window_extent()
    assert box.x0 <= text.x0 and box.x1 >= text.x1
    plt.close(fig)


def test_ink_at_a_panels_edge_is_found():
    blank = Image.new("RGB", (20, 20), "white")
    assert not panel_export.ink_at_edge(blank)
    cut = blank.copy()
    cut.putpixel((19, 10), (0, 0, 0))
    assert panel_export.ink_at_edge(cut)
    clear = Image.new("RGBA", (20, 20), (0, 0, 0, 0))
    assert not panel_export.ink_at_edge(clear)


def test_a_text_under_a_later_axes_or_outside_its_clip_box_is_found():
    fig = plt.figure(figsize=(4, 2))
    left = fig.add_axes((0.1, 0.2, 0.3, 0.7))
    right = fig.add_axes((0.6, 0.2, 0.3, 0.7))
    left.annotate(
        "even", (1.0, 0.5), xycoords=left.get_yaxis_transform(),
        xytext=(3, 0), textcoords="offset points",
    )  # fmt: skip
    fig.draw_without_rendering()
    whole = fig.get_tightbbox().transformed(fig.dpi_scale_trans).padded(2)
    assert not hidden_texts(fig, whole)  # the gap holds it
    left.texts[0].set_text("evenly spread over the arms")
    fig.draw_without_rendering()
    whole = fig.get_tightbbox().transformed(fig.dpi_scale_trans).padded(2)
    assert hidden_texts(fig, whole) == [
        "'evenly spread over the arms' under a later axes' frame"
    ]
    right.set_visible(False)
    assert not hidden_texts(fig, whole)
    right.set_visible(True)
    clipped = right.text(0.2, 0.5, "clipped", clip_on=True)
    clipped.set_x(0.9)  # runs past the axes' right edge, inside the crop
    assert hidden_texts(fig, fig.bbox) == [
        "'evenly spread over the arms' under a later axes' frame",
        "'clipped' outside its clip box",
    ]
    plt.close(fig)


def test_tick_labels_of_neighboring_axes_that_read_as_one_number_are_found():
    fig = plt.figure(figsize=(4, 2))
    left = fig.add_axes((0.1, 0.3, 0.4, 0.6))
    right = fig.add_axes((0.505, 0.3, 0.4, 0.6))
    for ax in (left, right):
        ax.set_xlim(0, 0.5)
        ax.set_xticks([0, 0.5], ["0", "0.5"])
        ax.set_yticks([])
    fig.draw_without_rendering()
    assert hidden_texts(fig, fig.bbox) == ["'0.5' and '0' read as one number"]
    right.set_position((0.65, 0.3, 0.3, 0.6))
    fig.draw_without_rendering()
    assert not hidden_texts(fig, fig.bbox)
    plt.close(fig)


def test_word_tick_labels_of_one_axes_that_read_as_one_phrase_are_found():
    fig, ax = plt.subplots(figsize=(1.2, 1.5))
    ax.set_xticks([0, 1, 2], ["No SWR", "SWR", "Ratio"])
    ax.set_yticks([])
    fig.draw_without_rendering()
    assert any("read as one phrase" in t for t in hidden_texts(fig, fig.bbox))
    fig.set_size_inches(6, 1.5)
    fig.draw_without_rendering()
    assert not any("phrase" in t for t in hidden_texts(fig, fig.bbox))
    plt.close(fig)


def _slide_row(folder, file, scale, meets=True, height=""):
    """A presentation render's manifest row of ``file`` at ``scale``, and its PNG."""
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (40, 20), "white").save(folder / file)
    return {
        "file": file,
        "presentation_scale": scale,
        "presentation_height": height,
        "enlargement": 2.9,
        "dpi": 300,
        "meets_slide_spec": meets,
        "fails": "" if meets else "text 15 pt",
    }


def _renders(tmp_path, rows_by_scale):
    for scale, rows in rows_by_scale.items():
        folder = tmp_path / "renders" / f"x{scale}" / "fig09"
        made = [_slide_row(folder, *row) for row in rows]
        (folder / "manifest.json").write_text(json.dumps(made))
    return tmp_path / "renders"


def test_a_rerun_takes_each_panel_from_its_recorded_factor(tmp_path):
    renders = _renders(
        tmp_path,
        {1.0: [("fig09_a_x.png", 1.0)], 1.5: [("fig09_a_x.png", 1.5)]},
    )
    choices = {"fig09": {"fig09_a_x.png": {"scale": 1.5, "height": None}}}
    rows = collect_slide_panels(renders, tmp_path / "slides", None, choices)
    assert rows[0]["presentation_scale"] == 1.5
    searched = collect_slide_panels(renders, tmp_path / "s2", None, None)
    assert searched[0]["presentation_scale"] == 1.0  # nearest the target
    changes = record_slide_choices(searched, ["fig09"], tmp_path / "c.json")
    assert changes == [
        "fig09_a_x.png: None -> "
        "{'scale': 1.0, 'height': None, 'meets_slide_spec': True}"
    ]
    assert (
        read_slide_choices(tmp_path / "c.json")["fig09"]["fig09_a_x.png"]["scale"]
        == 1.0
    )


@pytest.mark.parametrize(
    ("choice", "reason"),
    [
        ({"scale": 1.2, "height": None}, "fig09_a_x.png: not exported at"),
        ({"scale": 1.0, "height": None, "meets_slide_spec": True}, "misses the spec"),
    ],
)
def test_a_panel_off_its_recorded_factor_fails_by_name(tmp_path, choice, reason):
    renders = _renders(tmp_path, {1.0: [("fig09_a_x.png", 1.0, False)]})
    with pytest.raises(ValueError, match=reason):
        collect_slide_panels(
            renders, tmp_path / "slides", None, {"fig09": {"fig09_a_x.png": choice}}
        )


def test_a_heading_over_several_examples_is_shown_over_each_alone():
    from matplotlib.transforms import offset_copy

    from continuum_swr_replay.visualization.panel_export import group_headings

    fig, (left, right) = plt.subplots(1, 2, figsize=(4, 2))
    span = (right.get_position().x1 - left.get_position().x0) / (
        left.get_position().width
    )
    up = offset_copy(left.transAxes, fig=fig, y=10, units="points")
    rule = left.plot([0, span], [1, 1], transform=up, clip_on=False)[0]
    heading = left.text(span / 2, 1.0, "Both", transform=offset_copy(
        left.transAxes, fig=fig, y=18, units="points"), ha="center")  # fmt: skip
    fig.draw_without_rendering()
    for k, ax in enumerate((left, right)):
        with group_headings([[left], [right]], k):
            copies = [t for t in ax.texts if t.get_text() == "Both" and t.get_visible()]
            assert len(copies) == 1 and copies[0] is not heading
            assert rule.get_visible() is (k == 1)
            fig.draw_without_rendering()
            box = copies[0].get_window_extent()
            assert ax.bbox.x0 < 0.5 * (box.x0 + box.x1) < ax.bbox.x1
    assert [t.get_text() for t in right.texts] == [] and heading.get_visible()
    plt.close(fig)
