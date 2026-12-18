"""Figure 6 (from one event to the next) draws an example visit, the rate
series' history panels and the content series' panels of successive events,
around the four pairings of kinds, on made-up tables
(``tests/support/_rate_series_summaries.py``,
``_content_series_summaries.py``) and made-up visits
(``_example_visits.py``), in the paper style and the font of a machine
without Arial."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from continuum_swr_replay import paths, pinned_runs
from continuum_swr_replay.analysis.replay_models.content import (
    models as content_models,
)
from continuum_swr_replay.analysis.replay_models.content.comparison import (
    FIGURE6_HELDOUT_ENTRIES,
)
from continuum_swr_replay.reported.questions import FIGURES
from continuum_swr_replay.visualization import example_visits
from continuum_swr_replay.visualization.publication_style import (
    check_full_width,
)
from scripts.figures import generate_figure06 as figure
from tests.support import _content_series_summaries as content_support
from tests.support import _example_visits as visit_support
from tests.support._rate_series_summaries import (
    HELDOUT_SETTINGS,
    artist,
    assert_curve,
    dots,
    errorbar,
    heldout_scores,
    summary_tables,
    write_heldout,
    write_plan,
    write_run,
)


@pytest.fixture(scope="module")
def tables():
    from continuum_swr_replay.analysis.replay_models.rate.comparison import (
        heldout_tables,
    )

    rate = summary_tables() | heldout_tables(
        heldout_scores(), 0, 0, figure.FIGURE6_HELDOUT_TERMS
    )
    content = content_support.summary_tables() | content_support.heldout_tables(
        tuple((label, ((c, False),)) for label, c in FIGURE6_HELDOUT_ENTRIES)
    )
    return rate, content


def _write_content_heldout(run_dir, tables):
    """The content tables' held-out gains as the run's one held-out stage."""
    folder = run_dir / "heldout" / "settings" / "summary"
    folder.mkdir(parents=True)
    tables["heldout_gains"].to_parquet(folder / "gains.parquet")
    tables["heldout_gain_summary"].to_parquet(folder / "gain_summary.parquet")
    return run_dir


@pytest.fixture(scope="module")
def visits():
    """The made-up example visit with its decode."""
    return visit_support.example_visits()


@pytest.fixture(scope="module")
def drawn(tables, visits):
    """The figure drawn once in the paper style with DejaVu Sans;
    ``generate_figure`` runs ``check_placement``."""
    with matplotlib.rc_context():
        matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        fig = figure.generate_figure(*tables, visits)
        yield fig
    plt.close(fig)


def _letters(fig):
    return {
        t.get_text(): t.get_position()
        for t in fig.texts
        if len(t.get_text()) == 1 and t.get_fontweight() == "bold"
    }


def _ax(fig, name):
    return figure.panel_axes(fig, name)


def test_six_letters_in_four_rows_inside_the_limits(drawn):
    """a, the example visit, the full width; b (a 2 x 2 grid) and c; d and
    e; f, the held-out gains of the terms the text tests: a row's letters at
    one height, a, b, d and f in one column and c and e in another; every
    row fills the width; the figure is within the page (17.2 to 17.4 cm by
    at most 20 cm)."""
    letters = _letters(drawn)
    assert sorted(letters) == list("abcdef") == list(FIGURES["6"].panels)
    assert letters["a"][1] > letters["b"][1] == letters["c"][1]
    assert letters["c"][1] > letters["d"][1] == letters["e"][1] > letters["f"][1]
    assert letters["a"][0] == letters["b"][0] == letters["d"][0] == letters["f"][0]
    assert letters["c"][0] == letters["e"][0]
    first_x0 = _ax(drawn, figure.LAYOUT[0][0]).get_position().x0
    last_x1 = _ax(drawn, figure.LAYOUT[0][-1]).get_position().x1
    for row in (*figure.LAYOUT[:2], figure.LAYOUT[3], figure.LAYOUT[4]):
        assert _ax(drawn, row[0]).get_position().x0 == pytest.approx(first_x0)
        assert _ax(drawn, row[-1]).get_position().x1 == pytest.approx(last_x1)
    check_full_width(drawn)


def test_a_draws_the_visit_in_one_band_a_track_per_event(drawn, visits):
    """a: one band the full width, the visit's VISIT_ROW_IN tall; a track
    per event of the visit, each with its leader, under the strip; the
    decode's key once, in the margin left of the band."""
    ((visit, _),) = visits
    ax = _ax(drawn, figure.VISIT_CELL)
    height = ax.get_position().height * drawn.get_figheight()
    assert height == pytest.approx(example_visits.VISIT_ROW_IN)
    strip, *tracks = ax.child_axes[: 1 + len(visit.visit)]
    assert len(tracks) == len(visit.visit) == len(visit_support.EVENTS)
    assert all(t.get_position().y1 < strip.get_position().y0 for t in tracks)
    leaders = [line for line in ax.lines if line.get_gid().endswith(" leader")]
    assert len(leaders) == len(visit.visit)
    (key,) = [c for c in ax.child_axes if c.get_gid() == "probability key"]
    assert key.get_position().x1 < ax.get_position().x0


def test_the_cells_line_up_and_c_spans_as_two_rows(drawn):
    """b's and d's columns line up, e sits under c, and c's cells reach from
    b's top row's top to its bottom row's bottom."""
    a = {k: _ax(drawn, n).get_position() for k, n in figure.B_CELLS.items()}
    for past, c_name in zip(("SWR", "No SWR"), figure.D_CELLS, strict=True):
        c = _ax(drawn, c_name).get_position()
        for kind in ("SWR", "No SWR"):
            assert a[kind, past].x0 == pytest.approx(c.x0)
            assert a[kind, past].x1 == pytest.approx(c.x1)
    b = [_ax(drawn, n).get_position() for n in figure.C_CELLS]
    d = _ax(drawn, "previous_event").get_position()
    assert d.x0 == pytest.approx(b[0].x0) and d.x1 == pytest.approx(b[1].x1)
    for box in b:
        assert box.y1 == pytest.approx(a["SWR", "SWR"].y1)
        assert box.y0 == pytest.approx(a["No SWR", "SWR"].y0)


def test_the_cells_of_a_panel_sit_closer_than_the_panels(drawn):
    a_left, a_right = (
        _ax(drawn, figure.B_CELLS["SWR", past]).get_position()
        for past in ("SWR", "No SWR")
    )
    b_left = _ax(drawn, figure.C_CELLS[0]).get_position()
    assert a_right.x0 - a_left.x1 < (b_left.x0 - a_right.x1) / 2
    c_left, c_right = (_ax(drawn, n).get_position() for n in figure.D_CELLS)
    d = _ax(drawn, "previous_event").get_position()
    assert c_right.x0 - c_left.x1 < (d.x0 - c_right.x1) / 2


@pytest.mark.parametrize("past", ["SWR", "No SWR"])
@pytest.mark.parametrize("kind", ["SWR", "No SWR"])
def test_b_draws_each_pairing_in_its_cell(drawn, tables, kind, past):
    """b: the drawn kind's history curve of the same or the other kind, in
    its row (SWR on top) and the past kind's column, named in the cell;
    the top row titled by the past kind."""
    ax = _ax(drawn, figure.B_CELLS[kind, past])
    same = kind == past
    assert_curve(
        ax, tables[0], "history_curves", "lag_s", kind,
        past_kind="same" if same else "other",
    )  # fmt: skip
    texts = {t.get_gid(): t.get_text() for t in ax.texts}
    assert texts["pairing"] == f"{kind} after {past}"
    assert texts["same or other"] == ("same kind" if same else "other kind")
    assert ax.get_title() == (f"After a {past} event" if kind == "SWR" else "")


def test_b_shares_one_y_axis_labeled_once_and_names_its_time_once(drawn):
    cells = {k: _ax(drawn, n) for k, n in figure.B_CELLS.items()}
    assert len({ax.get_ylim() for ax in cells.values()}) == 1
    labels = {k: (ax.get_ylabel(), ax.get_xlabel()) for k, ax in cells.items()}
    assert labels == {
        ("SWR", "SWR"): ("Rate ratio (vs no past event)", ""),
        ("SWR", "No SWR"): ("", ""),
        ("No SWR", "SWR"): ("", "Time since the past event's end (s)"),
        ("No SWR", "No SWR"): ("", ""),
    }
    top, bottom = cells["SWR", "SWR"], cells["No SWR", "SWR"]
    drawn.draw_without_rendering()
    label = top.yaxis.label.get_window_extent()
    middle = (top.get_window_extent().y1 + bottom.get_window_extent().y0) / 2
    assert (label.y0 + label.y1) / 2 == pytest.approx(middle, abs=1)


def test_c_draws_the_kind_model_after_each_past_kind_in_near_black(drawn, tables):
    """c: the odds of a SWR event after each past kind, one cell each (b's
    columns), near black, on one axis labeled once, the reading noted in
    the right cell."""
    from continuum_swr_replay.visualization.rate_series_panels import (
        NEXT_KIND_COLOR,
        NEXT_KIND_LABEL,
    )

    cells = [_ax(drawn, n) for n in figure.C_CELLS]
    over = tables[0]["history_curves__over_animals__animal"]
    for ax, past in zip(cells, ("SWR", "No SWR"), strict=True):
        rows = over[
            (over["kind"] == "SWR given an event") & (over["past_kind"] == past)
        ].sort_values("lag_s")
        line = artist(ax, "SWR given an event|over animals")
        assert line.get_color() == NEXT_KIND_COLOR
        np.testing.assert_allclose(line.get_ydata(), np.exp(rows["estimate"]))
        assert ax.get_title() == f"After a {past} event"
    assert cells[0].get_ylim() == cells[1].get_ylim()
    assert cells[0].get_ylabel() == NEXT_KIND_LABEL and not cells[1].get_ylabel()
    assert not [t for t in cells[0].texts if t.get_gid() == "direction"]
    assert len([t for t in cells[1].texts if t.get_gid() == "direction"]) == 2


def test_d_draws_the_overlap_with_the_previous_event_of_each_kind(drawn, tables):
    """d: in each past kind's cell, both drawn kinds' stored overlap less
    chance, 0 to 2 s; one y axis holding every animal's line, labeled once;
    the dashed line at 0 named "chance" at the right cell's end."""
    over = tables[1]["successive_overlap__over_animals__animal"]
    animals = tables[1]["successive_overlap"]
    cells = [_ax(drawn, n) for n in figure.D_CELLS]
    for ax, past in zip(cells, ("SWR", "No SWR"), strict=True):
        for kind in ("No SWR", "SWR"):
            rows = over[
                (over["kind"] == kind)
                & (over["past_kind"] == past)
                & np.isfinite(over["point"])
            ].sort_values("point")
            np.testing.assert_allclose(
                artist(ax, f"{kind}|mean").get_ydata(), rows["difference"]
            )
            mine = animals[
                (animals["kind"] == kind)
                & (animals["past_kind"] == past)
                & animals["cell"].isin(rows["cell"])
            ]
            low, high = ax.get_ylim()
            assert low <= mine["difference"].min() and mine["difference"].max() <= high
        assert ax.get_xlim() == (0, 2)
        assert ax.get_title() == f"After a {past} event"
    assert cells[0].get_ylim() == cells[1].get_ylim()
    assert cells[0].get_ylabel() == "Overlap with the\nprevious event,\nabove chance"
    assert not cells[1].get_ylabel()
    assert [t.get_text() for t in cells[1].texts] == ["chance"]
    assert cells[0].get_xlabel() and not cells[1].get_xlabel()


def test_e_draws_the_four_pairings_on_one_axis(drawn, tables):
    """e: ``joint:prev``'s odds ratio for the arms the previous event
    represented, the same kind's term or the other kind's, for each pairing:
    a dot per animal at ``exp`` of its value and the mean with its interval,
    grouped by the previous event's kind, SWR then No SWR in each group."""
    ax = _ax(drawn, "previous_event")
    values = tables[1]["values"]
    over = tables[1]["values__over_animals__animal__joint:prev"]
    order = []
    for past in ("SWR", "No SWR"):
        for kind in ("SWR", "No SWR"):
            estimand = (
                content_models.PREV_SELF if kind == past else content_models.PREV_OTHER
            )
            mine = values[
                (values["kind"] == kind)
                & (values["model"] == figure.PREVIOUS_EVENT)
                & (values["fit_by"] == "animal")
                & (values["estimand_id"] == estimand)
                & (values["scale"] == "per_raw_unit")
            ]
            gid = f"{kind} after {past}"
            np.testing.assert_allclose(
                np.sort(dots(ax, f"{gid}|animals")), np.sort(np.exp(mine["estimate"]))
            )
            (row,) = over[
                (over["estimand_id"] == estimand)
                & (over["scale"] == "per_raw_unit")
                & (over["tested"] == kind)
            ].itertuples()
            np.testing.assert_allclose(
                errorbar(ax, f"{gid}|over animals"),
                np.exp([row.estimate, row.low, row.high]),
            )
            order.append(f"{kind}\n({'same' if kind == past else 'other'})")
    assert [t.get_text() for t in ax.get_xticklabels()] == order
    assert [t.get_text() for t in ax.texts] == [
        "after a SWR event",
        "after a No SWR event",
    ]
    assert ax.get_title() == "Arms the previous event represented"
    assert ax.get_ylabel() == "Odds ratio\nof content"


def test_f_draws_each_familys_held_out_gains_on_one_axis(drawn):
    """f: the rate models' clustering and other kind's events (held-out
    visits) and the content model's two terms of e, the arms the previous
    event of the same kind and of the other kind represented (held-out
    events; each term's adjusted reading), named together under their ticks
    by e's title; two close cells on one symmetric log axis, labeled once,
    each family named in its cell's title; a dot per animal and kind."""
    rate, content = (figure.panel_axes(drawn, n) for n in figure.F_CELLS)
    assert [t.get_text().replace("\n", " ") for t in rate.get_xticklabels()] == [
        "Clustering, same kind",
        "Other kind's events",
    ]
    assert [t.get_text().replace("\n", " ") for t in content.get_xticklabels()] == [
        "Same kind",
        "Other kind",
    ]
    assert [c for _, c in FIGURE6_HELDOUT_ENTRIES] == [
        "joint:prev against joint:prev without prev_self_arm",
        "joint:prev against joint:prev without prev_other_arm",
    ]
    (group,) = [t for t in content.texts if t.get_gid() == "previous event's terms"]
    assert group.get_text() == "Arms the previous event represented"
    renderer = drawn.canvas.get_renderer()
    ticks = [t.get_window_extent(renderer) for t in content.get_xticklabels()]
    box = group.get_window_extent(renderer)
    # under both tick labels, centered between them
    assert box.y1 < min(t.y0 for t in ticks)
    assert box.x0 < ticks[0].x1 and box.x1 > ticks[1].x0
    from continuum_swr_replay.visualization.series_figure_standards import (
        HELDOUT_AXIS,
        HELDOUT_TITLES,
        HELDOUT_YLABEL,
    )

    assert rate.get_ylim() == content.get_ylim() == HELDOUT_AXIS[1]
    assert rate.get_yscale() == content.get_yscale() == "symlog"
    assert rate.get_ylabel() == HELDOUT_YLABEL and not content.get_ylabel()
    assert rate.get_title() == "Rate of events:\n" + _lower_first(
        HELDOUT_TITLES["rate"]
    )
    assert content.get_title() == "Content:\n" + _lower_first(HELDOUT_TITLES["content"])
    for ax, terms in (
        (
            rate,
            [
                (label, f"{label}|{{kind}}|animals")
                for label, _ in figure.FIGURE6_HELDOUT_TERMS
            ],
        ),
        (
            content,
            [
                (label, f"{label}|{{kind}}|{c}|animals")
                for label, c in FIGURE6_HELDOUT_ENTRIES
            ],
        ),
    ):
        for _, gid in terms:
            for kind in ("No SWR", "SWR"):
                (dots,) = [
                    c for c in ax.collections if c.get_gid() == gid.format(kind=kind)
                ]
                assert len(dots.get_offsets()) == 3
    gap = content.get_position().x0 - rate.get_position().x1
    assert 0 < gap < 0.3 * content.get_position().width


def _lower_first(text):
    return text[0].lower() + text[1:]


def test_the_kinds_are_named_with_the_rate_series_numbers(drawn, tables):
    """The legend counts each kind's events in the rate series' rows
    (``plain_rates``), as before the split."""
    from continuum_swr_replay.visualization.series_figure_standards import (
        events_by_kind,
    )

    n = events_by_kind(tables[0]["plain_rates"])
    (legend,) = drawn.legends
    assert [t.get_text() for t in legend.get_texts()] == [
        f"{kind} (n = {n[kind]:,} events)" for kind in ("No SWR", "SWR")
    ]


def test_a_missing_table_is_refused_by_name(tmp_path, tables):
    rate = write_run(
        tmp_path / "rate",
        {k: v for k, v in tables[0].items() if k != "history_curves"},
    )
    content = write_run(tmp_path / "content", tables[1])
    with pytest.raises(FileNotFoundError, match="'history_curves'"):
        figure.read_inputs(rate, content, None, rate / "heldout", content / "heldout")


def test_main_reads_both_runs_and_records_what_it_read(
    processed_data_root, monkeypatch, tmp_path, tables
):
    rate = write_plan(
        write_run(paths.rate_series_root() / "trial__response-real", tables[0])
    )
    content = _write_content_heldout(
        write_run(paths.content_series_root() / "trial__response-real", tables[1]),
        tables[1],
    )
    heldout = paths.rate_series_root() / "trial-heldout__response-real"
    write_heldout(write_plan(heldout), heldout_scores())
    monkeypatch.setattr(
        pinned_runs, "RATE_SERIES_HELDOUT", (heldout.name, HELDOUT_SETTINGS)
    )
    monkeypatch.setattr(pinned_runs, "RATE_SERIES_RUN", rate.name)
    monkeypatch.setattr(pinned_runs, "CONTENT_SERIES_RUN", content.name)
    monkeypatch.setattr(
        pinned_runs, "CONTENT_SERIES_HELDOUT", (content.name, "settings")
    )
    cohorts = visit_support.write_cohorts(content)
    decode_files = []

    class Reader:
        """Made-up decodes for the clarity criterion, naming what it read."""

        def __init__(self):
            self.read = []

        def __call__(self, visit):
            self.read.append(f"{visit.visit['animal'].iloc[0]}_results.nc")
            return visit_support.visit_decode(visit)

        def close(self):
            pass

    def with_animal_position(visit, decode):
        """The decode as it is, and two made-up files read for it."""
        name = visit.visit["animal"].iloc[0]
        root = paths.processed_data_dir()
        read = [root / f"{name}_data_over_time.pkl", root / f"{name}_environment.pkl"]
        for path in read:
            path.write_text(name)
        decode_files.extend(read)
        return decode, read, {"decode_results": name}

    monkeypatch.setattr(example_visits, "VisitDecodeReader", Reader)
    monkeypatch.setattr(example_visits, "with_animal_position", with_animal_position)
    with matplotlib.rc_context():
        figure.main(["--output-dir", str(tmp_path / "out")])
    assert (tmp_path / "out" / "figure06.png").is_file()
    record = json.loads((tmp_path / "out" / "figure06.provenance.json").read_text())
    assert record["produced_by"] == "scripts/figures/generate_figure06.py"
    details = record["details"]
    assert details["rate_series_run"] == rate.name
    assert details["content_series_run"] == content.name
    assert details["heldout"]["run"] == heldout.name
    assert details["content_heldout"]["settings"] == "settings"
    visits = details["example_visits"]
    assert visits["n_candidates"] == visits["n_clear_candidates"] == 2
    assert visits["clarity_read"] == [f"{a}_results.nc" for a in visit_support.ANIMALS]
    rule = example_visits.EXAMPLE_VISIT_RULE
    (chosen,) = visits["visits"]
    assert chosen["least_clarity"] >= rule.min_clarity
    assert chosen["animal"] == visit_support.ANIMALS[0]
    assert len(chosen["event_ids"]) == len(visit_support.EVENTS)
    assert visits["decodes"] == [{"decode_results": visit_support.ANIMALS[0]}]
    assert visits["rule"] == example_visits.EXAMPLE_VISIT_RULE.criteria()
    read = [entry["path"] for entry in record["inputs"]]
    for path in (*cohorts, *decode_files):
        assert any(p.endswith(path.name) for p in read), path.name
    for run, names in (
        (rate, figure.RATE_TABLES),
        (content, (*figure.CONTENT_TABLES, *figure.CONTENT_RATE_TABLES)),
    ):
        for name in names:
            assert any(
                p.endswith(f"{run.name}/summaries/{name}.parquet") for p in read
            ), name
