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
from continuum_swr_replay.visualization.series_figure_standards import (
    LEFT,
    RIGHT,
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
    """The made-up held-out gains of f's entries (as stored)."""
    return heldout_tables(
        tuple((label, ((c, False),)) for label, c in figure.FIGURE5_HELDOUT_ENTRIES)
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
        matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        fig = figure.generate_figure(_content(figure), strip_columns())
        yield fig
    plt.close(fig)


def _letters(fig):
    return {
        t.get_text(): t.get_position()
        for t in fig.texts
        if len(t.get_text()) == 1 and t.get_fontweight() == "bold"
    }


def test_eight_letters_in_six_rows_inside_the_limits(figure, drawn):
    """a, the strip of content maps; b, the classes; c, the current well's arm, d, the arms
    visited recently; e, the shares around a patch switch; f, the
    first-visit step; g, reward, h, the held-out gains of the terms the text
    tests (the lead, 2026-12-13: the panels after a patch switch before
    reward and the held-out gains): a row's letters at one height, the rows'
    first letters in one column; the model rows fill the width; every row's
    axes ``AXES_HEIGHT`` tall (0.515 in since the lead kept all eight panels,
    2026-12-13); within the journal's width and its 20 cm height
    (``check_full_width``)."""
    letters = _letters(drawn)
    assert sorted(letters) == list("abcdefgh") == list(FIGURES["5"].panels)
    assert letters["c"][1] == letters["d"][1] and letters["g"][1] == letters["h"][1]
    tops = [letters[k][1] for k in "abcefg"]
    assert tops == sorted(tops, reverse=True) and len(set(tops)) == 6
    assert len({letters[k][0] for k in "bcefg"}) == 1
    for row in figure.LAYOUT[1:]:
        first = figure.panel_axes(drawn, row[0]).get_position()
        last = figure.panel_axes(drawn, row[-1]).get_position()
        assert first.x0 == pytest.approx(LEFT) and last.x1 == pytest.approx(RIGHT)
    for name in (
        figure.CLASS_CELLS[0],
        *figure.SUMMARY_CELLS,
        "heldout",
        figure.SWITCH_CELLS[0],
        figure.FIRST_VISIT_CELLS[0],
    ):
        height = figure.panel_axes(drawn, name).get_position().height
        assert height * drawn.get_figheight() == pytest.approx(figure.AXES_HEIGHT)
    check_full_width(drawn)
    assert saved_size_cm(drawn)[1] <= MAX_FIGURE_SIZE_CM[1]


def test_h_draws_the_held_out_gains_of_the_entries_the_text_tests(figure, drawn):
    """h: the subset of the content series' entries, in the text's order,
    one dot per animal and kind, as S5p draws them."""
    ax = figure.panel_axes(drawn, "heldout")
    labels = [t.get_text().replace("\n", " ") for t in ax.get_xticklabels()]
    assert labels == [
        "Place",
        "Since arrival",
        "Until leaving",
        "Recent visits and patch switch",
        "Reward on this visit",
    ]
    for label, comparison in figure.FIGURE5_HELDOUT_ENTRIES:
        for kind in ("No SWR", "SWR"):
            (dots,) = [
                c for c in ax.collections
                if c.get_gid() == f"{label}|{kind}|{comparison}|animals"
            ]  # fmt: skip
            assert len(dots.get_offsets()) == 3
    assert ax.get_title() == "Prediction of held-out events"


def test_h_draws_swr_minus_no_swr_after_swr(figure, drawn):
    """h's third column (the lead, 2026-12-13): each entry's SWR gain less its
    No SWR gain, a dark gray dot per animal right of SWR and the summary's
    row of SWR minus No SWR, named in h's key; on the shared held-out axis."""
    from matplotlib.colors import to_rgba

    from continuum_swr_replay.visualization.series_figure_standards import (
        DIFFERENCE_COLOR,
        DIFFERENCE_KEY,
        HELDOUT_AXIS,
    )

    ax = figure.panel_axes(drawn, "heldout")
    for label, comparison in figure.FIGURE5_HELDOUT_ENTRIES:
        gid = f"{label}|SWR minus No SWR|{comparison}"
        (dots,) = [c for c in ax.collections if c.get_gid() == f"{gid}|animals"]
        assert len(dots.get_offsets()) == 3
        assert tuple(dots.get_facecolors()[0]) == to_rgba(DIFFERENCE_COLOR)
        (swr,) = [
            c for c in ax.collections
            if c.get_gid() == f"{label}|SWR|{comparison}|animals"
        ]  # fmt: skip
        assert dots.get_offsets()[:, 0].min() > swr.get_offsets()[:, 0].max()
        assert [line for line in ax.lines if line.get_gid() == f"{gid}|over animals"]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == [DIFFERENCE_KEY]
    assert ax.get_ylim() == HELDOUT_AXIS[1]


def test_c_is_the_current_arm_d_the_places_visited_recently_g_reward(figure, drawn):
    """c: the current well's arm, two close cells on one y axis; d: the
    levels of the other well's arm and the trunk arm of the current patch
    against a well arm of another patch, two close value cells on one y axis
    with c's limits and no y label (the same quantity; the lead, 2026-12-13),
    then the recency curve on its own labeled axis; g: the reward cell on its
    own labeled odds axis, 0.25 to 4; each place named as in b (the lead,
    2026-12-13); the value cells all
    ``VALUE_CELL_WIDTH_IN`` wide; no panel or text runs into another."""
    from continuum_swr_replay.visualization.series_figure_standards import (
        VALUE_CELL_WIDTH_IN,
        VALUE_YLABELS,
    )

    assert figure.RECENT_CELLS == (*figure.NEAR_CELLS, "recency")
    assert figure.NEAR_CELLS in figure.CLOSE
    c = [figure.panel_axes(drawn, n) for n in figure.SUMMARY_CELLS]
    d = [figure.panel_axes(drawn, n) for n in figure.RECENT_CELLS]
    g = figure.panel_axes(drawn, figure.REWARD_MODEL_CELL)
    inner_c = c[1].get_position().x0 - c[0].get_position().x1
    inner_d = d[1].get_position().x0 - d[0].get_position().x1
    assert d[0].get_position().x0 - c[-1].get_position().x1 > 2 * inner_c
    assert d[2].get_position().x0 - d[1].get_position().x1 > 2 * inner_d
    assert c[0].get_ylabel() == g.get_ylabel() == VALUE_YLABELS["content"]
    assert not c[1].get_ylabel() and not d[0].get_ylabel() and not d[1].get_ylabel()
    assert d[2].get_ylabel()
    assert d[0].get_ylim() == d[1].get_ylim() == c[0].get_ylim()
    assert d[0].yaxis.get_tick_params()["labelleft"]
    assert not d[1].yaxis.get_tick_params()["labelleft"]
    assert [ax.get_title() for ax in (*c, *d[:2])] == [
        "Arm of the current well\nvs same arm, other patch",
        "Arm of the current well,\nby time until leaving",
        "Other well's arm, this patch\nvs same arm, other patch",
        "Trunk arm, this patch vs\nsame arm, other patch",
    ]
    assert g.get_ylim() == (0.25, 4)
    assert g.get_title() == "Arm of the current well:\nreward vs no reward"
    for ax in (c[0], d[0], d[1], g):
        width = ax.get_position().width * drawn.get_figwidth()
        # laid out at VALUE_CELL_WIDTH_IN, then the width's fit (a few percent)
        assert width == pytest.approx(VALUE_CELL_WIDTH_IN, rel=0.03)


def test_d_draws_the_models_recency_curve(figure, drawn):
    """d: the model's recency curve (``recency_curves``, ``joint``), each
    kind's animals, mean and band, odds against the visited arms' mean, 0 to
    20 visits since the arm's last visit (the model's count less 1; one per
    well visit, as e's counts:
    "visits" in both labels, the lead, 2026-12-13), on its own log axis 0.4 to
    2.5 (the lead, 2026-12-04: to 20); the data are S5n."""
    from tests.support._content_series_summaries import summary_tables as made_up
    from tests.support._rate_series_summaries import assert_curve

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
    assert ax.get_title() == "Well arm, other patch,\nby visits since its last"
    assert ax.get_xlabel() == "Visits since the\narm's last visit"
    assert not [line for line in ax.lines if (line.get_gid() or "").endswith("|model")]


def test_the_kinds_are_named_with_the_content_fits_numbers(figure, drawn):
    """The legend counts each kind's events in the joint model's animal fits,
    the content run's ``units`` table (``events_in_fits``)."""
    from continuum_swr_replay.visualization.content_series_panels import (
        events_in_fits,
    )

    n = events_in_fits(_content(figure)["units"], figure.JOINT)
    (legend,) = drawn.legends
    assert [t.get_text() for t in legend.get_texts()] == [
        f"{kind} (n = {n[kind]:,} events)" for kind in ("No SWR", "SWR")
    ]


def test_the_rows_are_the_content_figures_panels(figure):
    assert figure.LAYOUT == (
        figure.CLASS_CELLS,
        (*figure.SUMMARY_CELLS, *figure.RECENT_CELLS),
        figure.SWITCH_CELLS,
        figure.FIRST_VISIT_CELLS,
        (figure.REWARD_MODEL_CELL, "heldout"),
    )
    assert "successive" not in {c for row in figure.LAYOUT for c in row}


def test_e_draws_the_shares_around_a_patch_switch(figure, drawn):
    """e: for each class of b, the visits until a patch switch (counting down
    to 0) then the visits since, 0 to 20 visits, each kind's animals and mean
    (the stored ``observed_count_shares`` and its summary) and a point on the
    mean at the first visit after the switch, the class's even share dashed,
    b's titles in the classes' colors, one y axis of its own (not b's)
    labeled once (the lead, 2026-12-13)."""
    from continuum_swr_replay.analysis.replay_models.visit_covariates import (
        SINCE_PATCH_SWITCH,
        UNTIL_PATCH_SWITCH,
    )
    from continuum_swr_replay.visualization.content_series_panels import (
        B_GROUPS,
        SHARE_LABEL,
    )

    summary = _content(figure)["observed_count_shares__over_animals__animal"]
    cells = [figure.panel_axes(drawn, name) for name in figure.SWITCH_CELLS]
    assert len(cells) == 2 * len(B_GROUPS)
    for g, (klass, stem, _) in enumerate(B_GROUPS):
        until, since = cells[2 * g : 2 * g + 2]
        assert until.get_xlim() == (20, 0) and since.get_xlim() == (0, 20)
        assert until.get_xlabel() == "Visits until\na patch switch"
        for ax, count in ((until, UNTIL_PATCH_SWITCH), (since, SINCE_PATCH_SWITCH)):
            gids = {line.get_gid() for line in ax.lines}
            assert "even share" in gids
            for kind in ("No SWR", "SWR"):
                (mean,) = [
                    line for line in ax.lines
                    if line.get_gid() == f"{kind}|{klass}|{count}|mean"
                ]  # fmt: skip
                first = [
                    line for line in ax.lines
                    if line.get_gid() == f"{kind}|{klass}|{count}|first visit"
                ]  # fmt: skip
                assert len(first) == (count == SINCE_PATCH_SWITCH)
                rows = summary[
                    (summary["kind"] == kind) & (summary["count"] == count)
                ].sort_values("n")
                assert list(mean.get_ydata()) == pytest.approx(
                    list(rows[f"share_{klass}"])
                )
                assert {
                    f"{kind}|{klass}|{count}|{a}" for a in ("a1", "a2", "a3")
                } <= gids
        texts = [
            t.get_text() for t in until.texts if t.get_gid() == f"{stem}|switch title"
        ]
        assert texts == [B_GROUPS[g][2]]
    assert cells[0].get_ylabel() == SHARE_LABEL
    assert all(not ax.get_ylabel() for ax in cells[1:])
    assert len({ax.get_ylim() for ax in cells}) == 1


def test_f_draws_the_first_visit_step_by_place(figure, drawn):
    """f: the step on the first visit after a patch switch on each of its five
    places, value cells close on one odds axis labeled once, the panel's
    title over them (the lead, 2026-12-13)."""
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
    for ax in cells:
        assert ax.get_ylim() == pytest.approx(FIRST_VISIT_ODDS[:2])
        for tested in ("No SWR", "SWR", "SWR minus No SWR"):
            assert [c for c in ax.collections if c.get_gid() == f"{tested}|animals"]
        width = ax.get_position().width * drawn.get_figwidth()
        assert width == pytest.approx(VALUE_CELL_WIDTH_IN, rel=0.03)
    assert cells[0].get_ylabel() == VALUE_YLABELS["content"]
    assert all(not ax.get_ylabel() for ax in cells[1:])
    assert [t.get_text() for t in cells[0].texts] == [FIRST_VISIT_TITLE]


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
        return _stored(strip_columns())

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


def test_a_is_the_strip_of_content_maps_above_b(figure, drawn):
    """a: the strip's maps in the blocks' order, by name (each column's page
    and stored title, No SWR then SWR), above b's titles, the last map's
    right edge at the rows' right edge; every strip column the reader is
    asked for is one the content maps store."""
    from continuum_swr_replay.analysis.replay_models.content import map_values
    from continuum_swr_replay.visualization.content_map_panels import STRIP_BLOCKS

    maps = [ax for ax in drawn.axes if ax.get_label().count("|") == 2]
    assert [ax.get_label() for ax in maps] == [
        f"{block.page}|{stored}|{kind}"
        for block in STRIP_BLOCKS
        for stored, _ in block.columns
        for kind in ("No SWR", "SWR")
    ]
    b = figure.panel_axes(drawn, figure.CLASS_CELLS[0])
    assert min(ax.get_position().y0 for ax in maps) > b.get_position().y1
    assert maps[-1].get_position().x1 == pytest.approx(RIGHT, abs=1e-3)
    stored = {
        "since_arrival": [t for *_, t in map_values.SINCE_ARRIVAL[1]],
        "until_leaving": [t for *_, t in map_values.UNTIL_LEAVING[1]],
        "across_switch": [t for *_, t in map_values.ACROSS_SWITCH],
    }
    for block in STRIP_BLOCKS:
        assert {title for title, _ in block.columns} <= set(stored[block.page])
    assert set(figure.strip_columns(_stored(strip_columns()))) == set(strip_columns())
    # a's letter sits at the key's height (1 pt above it), beside the headings
    from continuum_swr_replay.visualization.panel_layout import LETTER_GAP_PT
    from continuum_swr_replay.visualization.publication_style import drawn_extent

    (key,) = [ax for ax in drawn.axes if ax.get_label() == "key"]
    key_top = drawn_extent(drawn, [key]).y1
    a_y = _letters(drawn)["a"][1]
    assert a_y == pytest.approx(key_top + LETTER_GAP_PT / 72 / drawn.get_figheight())
    assert a_y < drawn_extent(drawn, maps).y1
