"""Figure 5 (how the content changes over a visit and with experience) lays
out the content series' panels on made-up content tables
(``tests/support/_content_series_summaries.py``), in the paper style and the
font of a machine without Arial. The panels' drawings are tested where they
live (``tests/visualization/test_content_series_panel_drawings.py``)."""

from __future__ import annotations

import importlib
import json
import sys
import types

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from continuum_swr_replay import paths, pinned_runs
from continuum_swr_replay.reported.questions import FIGURES
from continuum_swr_replay.runs.io import sha256_file
from continuum_swr_replay.visualization.publication_style import (
    MAX_FIGURE_SIZE_CM,
    check_full_width,
    saved_size_cm,
)
from tests.support._content_map_events import strip_columns
from tests.support._content_series_summaries import (
    heldout_tables,
    summary_tables,
)
from tests.support._rate_series_summaries import write_run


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
        yield importlib.import_module("scripts.figures.generate_figure05")
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def _content(figure):
    """The made-up content tables Figure 5 reads."""
    tables = summary_tables()
    names = (*figure.TABLES, *figure.RATE_TABLES)
    return {name: tables[name] for name in names} | _heldout(figure)


def _heldout(figure):
    """The made-up held-out gains of the bands' entries (as stored)."""
    return heldout_tables(
        tuple((label, ((c, False),)) for label, c in figure.FIGURE5_HELDOUT_ENTRIES)
    )


def _columns(figure):
    """Made-up stored maps of every column of the bands' blocks."""
    return strip_columns(blocks=[band.block for band in figure.BANDS.values()])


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
        matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        fig = figure.generate_figure(_content(figure), _columns(figure))
        yield fig
    plt.close(fig)


def _letters(fig):
    return {
        t.get_text(): t.get_position()
        for t in fig.texts
        if len(t.get_text()) == 1 and t.get_fontweight() == "bold"
    }


def test_four_letters_one_band_each_inside_the_limits(figure, drawn):
    """a, after a patch switch; b, until leaving; c, since arrival; d, the
    visits since an arm's well was last visited (the lead, 2026-12-19: one
    panel for each effect, in the order of how much the kinds differ): each
    letter at the left of its band's rule, 1 pt above it, the letters in one
    column; each band's heading beside its letter; the model cells and the
    held-out cells each in one column; within the journal's width and its
    20 cm height (``check_full_width``)."""
    from continuum_swr_replay.visualization.panel_layout import LETTER_GAP_PT
    from continuum_swr_replay.visualization.publication_style import drawn_extent

    letters = _letters(drawn)
    assert sorted(letters) == list("abcd") == list(FIGURES["5"].panels)
    assert list(figure.BANDS) == ["switch", "leaving", "arrival", "recency"]
    assert len({x for x, _ in letters.values()}) == 1
    tops = [letters[k][1] for k in "abcd"]
    assert tops == sorted(tops, reverse=True) and len(set(tops)) == 4
    gap = LETTER_GAP_PT / 72 / drawn.get_figheight()
    for letter, (name, band) in zip("abcd", figure.BANDS.items(), strict=True):
        rule = figure.panel_axes(drawn, f"{name}|rule")
        assert letters[letter][1] == pytest.approx(drawn_extent(drawn, [rule]).y1 + gap)
        (heading,) = rule.texts
        assert heading.get_text() == band.heading
        assert heading.get_fontweight() == "bold"
        box = heading.get_window_extent().transformed(drawn.transFigure.inverted())
        assert box.x0 > letters[letter][0] and box.y0 > rule.get_position().y1
        # everything of the band lies under its rule
        for ax in drawn.axes:
            label = ax.get_label()
            if label.startswith(band.block.page + "|") or label in (
                *figure.DATA_CELLS[name],
                figure.HELDOUT_CELLS[name],
            ):
                assert ax.get_position().y1 < rule.get_position().y0
    for cells in (figure.MODEL_CELLS, figure.HELDOUT_CELLS):
        boxes = [figure.panel_axes(drawn, c).get_position() for c in cells.values()]
        assert len({round(b.x0, 6) for b in boxes}) == 1
        assert len({round(b.width, 6) for b in boxes}) == 1
    check_full_width(drawn)
    assert saved_size_cm(drawn)[1] <= MAX_FIGURE_SIZE_CM[1]


def test_each_band_draws_its_held_out_entry_with_the_difference(figure, drawn):
    """Each band's held-out cell: its one entry
    (``content.comparison.FIGURE5_HELDOUT_ENTRIES``: the first-visit step,
    until leaving, since arrival, the recent visits and the patch switch), a
    dot per animal for No SWR, SWR and SWR minus No SWR in dark gray, the
    summary's row of each, on the shared held-out axis; its three columns
    named under the axis, the quantity in its title, no y label and no key
    in the cell."""
    from matplotlib.colors import to_rgba

    from continuum_swr_replay.analysis.replay_models.content import comparison as csc
    from continuum_swr_replay.visualization.series_figure_standards import (
        DIFFERENCE_COLOR,
        HELDOUT_AXIS,
        HELDOUT_YLABEL,
    )

    assert [band.heldout for band in figure.BANDS.values()] == [
        csc.FIRST_VISIT_ENTRY,
        ("Until leaving", "C5 against C4"),
        ("Since arrival", "C2 against C1"),
        csc.NOT_VISITED_RECENTLY_ENTRY,
    ]
    for name, band in figure.BANDS.items():
        ax = figure.panel_axes(drawn, figure.HELDOUT_CELLS[name])
        label, comparison = band.heldout
        x = []
        for kind in ("No SWR", "SWR", "SWR minus No SWR"):
            gid = f"{label}|{kind}|{comparison}"
            (dots,) = [c for c in ax.collections if c.get_gid() == f"{gid}|animals"]
            assert len(dots.get_offsets()) == 3
            assert [
                line for line in ax.lines if line.get_gid() == f"{gid}|over animals"
            ]
            x.append(dots.get_offsets()[:, 0].mean())
        assert tuple(dots.get_facecolors()[0]) == to_rgba(DIFFERENCE_COLOR)
        assert x == sorted(x)
        ticks = ax.get_xticks()
        assert [t.get_text() for t in ax.get_xticklabels()] == [
            "No\nSWR",
            "SWR",
            "Diff.",
        ]
        assert all(dot < tick for dot, tick in zip(x, ticks, strict=True))
        assert ax.get_title() == HELDOUT_YLABEL and not ax.get_ylabel()
        assert ax.get_legend() is None
        assert ax.get_ylim() == HELDOUT_AXIS[1]


def test_b_and_c_draw_the_classes_and_the_current_arms_curve(figure, drawn):
    """b and c: for each of the three classes a cell of the share by the
    band's clock (b: until leaving, 3 s to 0; c: since arrival, 0 to 8 s,
    the first second shaded), each kind's animals and mean, the class's even
    share dashed, titled in the class's color, one y axis labeled once, the
    clock named once on one line; then the model's curve of the current
    well's arm by the same clock, on one odds axis in both bands, labeled as
    a value cell."""
    from continuum_swr_replay.visualization.content_series_panels import (
        B_GROUPS,
        CLOCK,
        MODEL_CLOCKS,
        PLACE_CURVES,
        SHARE_CLASSES,
        SHARE_LABEL,
        SUMMARY_ODDS,
    )
    from continuum_swr_replay.visualization.palettes import ARM_CLASS_COLORS
    from continuum_swr_replay.visualization.series_figure_standards import (
        VALUE_YLABELS,
    )
    from tests.support._rate_series_summaries import assert_curve

    limits = {"leaving": (3, 0), "arrival": (0, 8)}
    labels = {"leaving": "Until leaving (s)", "arrival": "Since arrival (s)"}
    for clock in ("leaving", "arrival"):
        cells = [figure.panel_axes(drawn, c) for c in figure.DATA_CELLS[clock]]
        assert len(cells) == len(B_GROUPS)
        for ax, (klass, _, _) in zip(cells, B_GROUPS, strict=True):
            assert ax.get_xlim() == limits[clock]
            assert ax.get_title() == SHARE_CLASSES[klass]
            assert (
                matplotlib.colors.to_hex(ax.title.get_color())
                == (ARM_CLASS_COLORS[klass])
            )
            gids = {line.get_gid() for line in ax.lines}
            assert "even share" in gids
            for kind in ("No SWR", "SWR"):
                assert {
                    f"{kind}|{klass}|all|{a}" for a in ("mean", "a1", "a2", "a3")
                } <= gids
            shaded = [p for p in ax.patches if p.get_gid() == "few events"]
            assert len(shaded) == (clock == "arrival")
        assert [ax.get_ylabel() for ax in cells] == [SHARE_LABEL, "", ""]
        assert [ax.get_xlabel() for ax in cells] == ["", labels[clock], ""]
        assert len({ax.get_ylim() for ax in cells}) == 1
        model = figure.panel_axes(drawn, figure.MODEL_CELLS[clock])
        for kind in ("No SWR", "SWR"):
            assert_curve(
                model, _content(figure), PLACE_CURVES, "point", kind,
                **{CLOCK: MODEL_CLOCKS[clock], "place": "current"},
            )  # fmt: skip
        assert model.get_xlim() == limits[clock]
        assert model.get_ylim() == SUMMARY_ODDS[:2]
        assert model.get_xlabel() == labels[clock]
        assert model.get_ylabel() == VALUE_YLABELS["content"]
        assert model.get_title() == "Model: arm of\nthe current well"
        assert model.get_position().x0 > cells[-1].get_position().x1
    notes = [
        t for ax in drawn.axes for t in ax.texts if t.get_gid() == "few events|label"
    ]
    assert len(notes) == 1


def test_d_draws_the_recency_data_and_the_models_recency_curve(figure, drawn):
    """d: the observed share on a visited well arm of another patch by the
    visits since its last visit, each kind's animals and mean, no fitted
    line; then the model's recency curve (``recency_curves``, ``joint``),
    each kind's animals, mean and band, odds against the visited arms' mean;
    both 0 to 20 visits (the model's count less 1), the curve on its own log
    axis 0.4 to 2.5 (the lead, 2026-12-04: to 20)."""
    from tests.support._content_series_summaries import summary_tables as made_up
    from tests.support._rate_series_summaries import assert_curve

    data = figure.panel_axes(drawn, "recency_data")
    assert data.get_xlim() == (0, 20)
    assert data.get_title() == "Visited well arm,\nother patch"
    assert data.get_ylabel() == "Share of content\non the arm"
    assert data.get_xlabel() == "Visits since the\narm's last visit"
    assert not [
        line for line in data.lines if (line.get_gid() or "").endswith("|model")
    ]
    assert (
        len([line for line in data.lines if (line.get_gid() or "").endswith("|mean")])
        == 2
    )

    ax = figure.panel_axes(drawn, "recency")
    # the curve is drawn only where the model has rows: the grid's first
    # point, the model's count 2, holds none in the made-up table (an animal
    # may have no row there), and the model's value there is an
    # extrapolation; the counts are drawn less 1, as the visits since the
    # arm's last visit (the lead, 2026-12-13)
    tables = made_up()
    units = tables["recency_curves"]
    assert (units.loc[units["point"] == 2, "rows"] == 0).all()
    over = tables["recency_curves__over_animals__animal"]
    supported = {
        **tables,
        "recency_curves": units[units["point"] > 2].assign(
            point=lambda t: t["point"] - 1
        ),
        "recency_curves__over_animals__animal": over[over["point"] > 2].assign(
            point=lambda t: t["point"] - 1
        ),
    }
    for kind in ("No SWR", "SWR"):
        assert_curve(ax, supported, "recency_curves", "point", kind)
    assert ax.get_xlim() == (0, 20) and ax.get_ylim() == (0.4, 2.5)
    assert ax.get_ylabel() == "Odds ratio vs the\nvisited arms' mean"
    assert ax.get_title() == "Model: well arm,\nother patch"
    assert ax.get_xlabel() == "Visits since the\narm's last visit"


def test_the_kinds_are_named_with_the_content_fits_numbers(figure, drawn):
    """The legend counts each kind's events in the joint model's animal fits,
    the content run's ``units`` table (``events_in_fits``), and names the
    held-out cells' third column after the kinds."""
    from continuum_swr_replay.visualization.content_series_panels import (
        events_in_fits,
    )

    n = events_in_fits(_content(figure)["units"], figure.JOINT)
    (legend,) = drawn.legends
    assert [t.get_text() for t in legend.get_texts()] == [
        *(f"{kind} (n = {n[kind]:,} events)" for kind in ("No SWR", "SWR")),
        "Diff.: SWR minus No SWR",
    ]


def test_a_draws_the_shares_since_a_patch_switch(figure, drawn):
    """a's data: for each of the three classes one cell, the visits since a
    patch switch, 0 to 20, each kind's animals and mean (the stored
    ``observed_count_shares`` and its summary) and a point on the mean at
    the first visit after the switch, the class's even share dashed, titled
    in the class's color, one y axis labeled once, the count named once on
    one line; the visits until the next switch are not drawn (S5t)."""
    from continuum_swr_replay.analysis.replay_models.visit_covariates import (
        SINCE_PATCH_SWITCH,
        UNTIL_PATCH_SWITCH,
    )
    from continuum_swr_replay.visualization.content_series_panels import (
        B_GROUPS,
        SHARE_CLASSES,
        SHARE_LABEL,
    )

    summary = _content(figure)["observed_count_shares__over_animals__animal"]
    cells = [figure.panel_axes(drawn, name) for name in figure.DATA_CELLS["switch"]]
    assert len(cells) == len(B_GROUPS)
    for ax, (klass, _, _) in zip(cells, B_GROUPS, strict=True):
        assert ax.get_xlim() == (0, 20)
        assert ax.get_title() == SHARE_CLASSES[klass]
        gids = {line.get_gid() for line in ax.lines}
        assert "even share" in gids
        assert not [g for g in gids if g and UNTIL_PATCH_SWITCH in g]
        for kind in ("No SWR", "SWR"):
            stem = f"{kind}|{klass}|{SINCE_PATCH_SWITCH}"
            (mean,) = [line for line in ax.lines if line.get_gid() == f"{stem}|mean"]
            assert [
                line for line in ax.lines if line.get_gid() == f"{stem}|first visit"
            ]
            rows = summary[
                (summary["kind"] == kind) & (summary["count"] == SINCE_PATCH_SWITCH)
            ].sort_values("n")
            assert list(mean.get_ydata()) == pytest.approx(list(rows[f"share_{klass}"]))
            assert {f"{stem}|{a}" for a in ("a1", "a2", "a3")} <= gids
    assert [ax.get_ylabel() for ax in cells] == [SHARE_LABEL, "", ""]
    assert [ax.get_xlabel() for ax in cells] == ["", "Visits since a patch switch", ""]
    assert len({ax.get_ylim() for ax in cells}) == 1


def test_a_draws_the_first_visit_step_by_place(figure, drawn):
    """a's model: the step on the first visit after a patch switch on each of
    its five places, value cells close on one odds axis labeled once, the
    step named over them (the lead, 2026-12-13), under a's maps and data;
    the cells ``STEP_CELL_IN`` wide, narrower than the other figures' value
    cells, beside a's held-out cell."""
    from continuum_swr_replay.analysis.replay_models.content.models import (
        FIRST_VISIT_KEYS,
    )
    from continuum_swr_replay.visualization.content_series_panels import (
        FIRST_VISIT_ODDS,
        FIRST_VISIT_TITLE,
        FIRST_VISIT_TITLES,
    )
    from continuum_swr_replay.visualization.series_figure_standards import (
        VALUE_CELL_WIDTH_IN,
        VALUE_YLABELS,
    )

    cells = [figure.panel_axes(drawn, name) for name in figure.FIRST_VISIT_CELLS]
    assert [ax.get_title() for ax in cells] == [
        FIRST_VISIT_TITLES[place] for place in FIRST_VISIT_KEYS
    ]
    assert figure.STEP_CELL_IN < VALUE_CELL_WIDTH_IN
    for ax in cells:
        assert ax.get_ylim() == pytest.approx(FIRST_VISIT_ODDS[:2])
        for tested in ("No SWR", "SWR", "SWR minus No SWR"):
            assert [c for c in ax.collections if c.get_gid() == f"{tested}|animals"]
        width = ax.get_position().width * drawn.get_figwidth()
        # laid out at STEP_CELL_IN, then the width's fit (a few percent)
        assert width == pytest.approx(figure.STEP_CELL_IN, rel=0.03)
    assert cells[0].get_ylabel() == VALUE_YLABELS["content"]
    assert all(not ax.get_ylabel() for ax in cells[1:])
    assert [t.get_text() for t in cells[0].texts] == [FIRST_VISIT_TITLE]
    data = figure.panel_axes(drawn, figure.DATA_CELLS["switch"][0])
    heldout = figure.panel_axes(drawn, figure.HELDOUT_CELLS["switch"])
    assert cells[0].get_position().y1 < data.get_position().y0
    assert heldout.get_position().x0 > cells[-1].get_position().x1
    assert heldout.get_position().y0 == pytest.approx(cells[0].get_position().y0)


def test_a_rates_table_not_read_whole_is_refused(figure, tmp_path):
    tables = _content(figure)
    run_dir = _write_heldout(write_run(tmp_path / "run", tables), tables)
    heldout = run_dir / "heldout" / "settings"
    read = figure.read_content_inputs(run_dir, None, heldout)
    assert set(read) == set(tables)
    rates = {k: tables[k].copy() for k in figure.RATE_TABLES}
    rates["observed_shares"]["partial"] = True
    with pytest.raises(ValueError, match="partial"):
        figure.read_content_inputs(
            run_dir, write_run(tmp_path / "rates", rates), heldout
        )


def test_main_records_the_content_run_it_read(
    figure, processed_data_root, monkeypatch, tmp_path
):
    run = _write_heldout(
        write_run(
            paths.content_series_root() / "trial__response-real", _content(figure)
        ),
        _content(figure),
    )
    monkeypatch.setattr(pinned_runs, "CONTENT_SERIES_RUN", run.name)
    monkeypatch.setattr(pinned_runs, "CONTENT_SERIES_HELDOUT", (run.name, "settings"))
    maps_dir = paths.processed_data_dir() / paths.CONTENT_MAPS_DIR
    maps_dir.mkdir()
    (maps_dir / "manifest.json").write_text("{}")
    (maps_dir / "drawn_means.npz").write_bytes(b"maps")
    read = []

    def read_maps(folder, event_table):
        read.append(folder)
        return _stored(_columns(figure))

    monkeypatch.setattr(figure, "read_content_maps", read_maps)
    with matplotlib.rc_context():
        figure.main(["--output-dir", str(tmp_path / "out")])
    assert read == [maps_dir]
    assert (tmp_path / "out" / "figure05.png").is_file()
    record = json.loads((tmp_path / "out" / "figure05.provenance.json").read_text())
    assert record["produced_by"] == "scripts/figures/generate_figure05.py"
    assert record["details"]["content_series_run"] == run.name
    assert record["details"]["heldout"]["settings"] == "settings"
    read = {entry["path"].rsplit("/", 1)[1] for entry in record["inputs"]}
    names = {*figure.TABLES, *figure.RATE_TABLES, "gains", "gain_summary"}
    assert read == {f"{name}.parquet" for name in names} | {
        "content_maps",
        "drawn_means.npz",
    }
    (folder,) = [e for e in record["inputs"] if e["path"].endswith("content_maps")]
    assert folder["manifest_sha256"] == sha256_file(maps_dir / "manifest.json")


def _stored(columns):
    """``columns`` (by page and stored title) as the reader returns them."""
    from continuum_swr_replay.analysis.replay_models.content.map_outputs import (
        StoredMaps,
    )

    pages: dict = {}
    for (page, title), value in columns.items():
        pages.setdefault(page, []).append((title, value))
    return StoredMaps(
        titles={p: tuple(t for t, _ in v) for p, v in pages.items()},
        logs={p: np.array([x[0] for _, x in v]) for p, v in pages.items()},
        marks={p: np.array([x[1] for _, x in v]) for p, v in pages.items()},
    )


def test_each_band_draws_its_block_of_content_maps(figure, drawn):
    """Each band's maps, by name (each column's page and stored title, No
    SWR then SWR), in the bands' order, at the band's left, left of its data
    cells, at the cells' height; a's stand right of the frame's key, with
    the color bar under the key; every column the reader is asked for is one
    the content maps store."""
    from continuum_swr_replay.analysis.replay_models.content import map_values

    maps = [ax for ax in drawn.axes if ax.get_label().count("|") == 2]
    assert [ax.get_label() for ax in maps] == [
        f"{band.block.page}|{stored}|{kind}"
        for band in figure.BANDS.values()
        for stored, _ in band.block.columns
        for kind in ("No SWR", "SWR")
    ]
    assert [len(band.block.columns) for band in figure.BANDS.values()] == [4, 2, 2, 5]
    for name, band in figure.BANDS.items():
        mine = [ax for ax in maps if ax.get_label().startswith(band.block.page + "|")]
        data = figure.panel_axes(drawn, figure.DATA_CELLS[name][0]).get_position()
        assert max(ax.get_position().x1 for ax in mine) < data.x0
        assert max(ax.get_position().y1 for ax in mine) == pytest.approx(
            data.y1, abs=2e-3
        )
        assert min(ax.get_position().y0 for ax in mine) == pytest.approx(
            data.y0, abs=2e-3
        )
        width = mine[0].get_position().width * drawn.get_figwidth()
        assert width == pytest.approx(figure.MAP_CM / 2.54, rel=0.03)
    key = figure.panel_axes(drawn, "key")
    bar = figure.panel_axes(drawn, "color bar")
    first = figure.panel_axes(drawn, maps[0].get_label())
    assert key.get_position().x1 < first.get_position().x0
    assert bar.get_position().y1 < key.get_position().y0
    stored = {
        "since_arrival": [t for *_, t in map_values.SINCE_ARRIVAL[1]],
        "until_leaving": [t for *_, t in map_values.UNTIL_LEAVING[1]],
        "across_switch": [t for *_, t in map_values.ACROSS_SWITCH],
    }
    for band in figure.BANDS.values():
        if band.block.page in stored:
            titles = {title for title, _ in band.block.columns}
            assert titles <= set(stored[band.block.page])
    columns = _columns(figure)
    assert set(figure.strip_columns(_stored(columns))) == set(columns)
