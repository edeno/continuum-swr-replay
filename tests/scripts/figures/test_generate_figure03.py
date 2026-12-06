"""Figure 3 (what the events are, and when they occur in a visit) lays out the
single event's panels and the rate series' visit panels, on made-up events
and made-up rate tables (``tests/support/_rate_series_summaries.py``), in the
paper style and the font of a machine without Arial."""

from __future__ import annotations

import json
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from continuum_swr_replay import paths  # noqa: E402
from continuum_swr_replay.reported.questions import FIGURES  # noqa: E402
from continuum_swr_replay.visualization import figure_utilities  # noqa: E402
from continuum_swr_replay.visualization.draft_inputs import DraftReading  # noqa: E402
from continuum_swr_replay.visualization.publication_style import (  # noqa: E402
    check_full_width,
    set_publication_style,
)
from continuum_swr_replay.visualization.series_figure_standards import (  # noqa: E402
    LEFT,
    RIGHT,
)
from tests.scripts.figures.test_figure_script_fixes import (  # noqa: E402
    _figure03_events,
)
from tests.support._rate_series_summaries import (  # noqa: E402
    HELDOUT_SETTINGS,
    heldout_scores,
    summary_tables,
    write_heldout,
    write_plan,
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
        fig = figure.generate_figure({"events": _events()}, _rates(figure))
        yield fig
    plt.close(fig)


def _rates(figure):
    """The made-up rate tables with h's held-out gains."""
    from continuum_swr_replay.analysis.replay_models.rate.rate_series_comparison import (
        heldout_tables,
    )

    return summary_tables() | heldout_tables(
        heldout_scores(), 0, 0, figure.FIGURE3_HELDOUT_TERMS
    )


def _letters(fig):
    return {
        t.get_text(): t.get_position()
        for t in fig.texts
        if len(t.get_text()) == 1 and t.get_fontweight() == "bold"
    }


def test_eight_letters_in_three_rows_inside_the_limits(figure, drawn):
    """a to d, the single event; e and f, the data, sharing the second row;
    g and h, the model's summaries, the third (the lead, 2026-12-04): a
    row's letters at one height, a, e and g in one column; the lower rows
    fill the width; no taller than before."""
    letters = _letters(drawn)
    assert sorted(letters) == list("abcdefgh") == list(FIGURES["3"].panels)
    assert len({letters[k][1] for k in "abcd"}) == 1
    assert letters["e"][1] == letters["f"][1] > letters["g"][1] == letters["h"][1]
    assert letters["a"][1] > letters["e"][1]
    assert letters["a"][0] == letters["e"][0] == letters["g"][0]
    for row in (figure.DATA_ROW, figure.MODEL_ROW):
        first = figure.panel_axes(drawn, row[0]).get_position()
        last = figure.panel_axes(drawn, row[-1]).get_position()
        assert first.x0 == pytest.approx(LEFT) and last.x1 == pytest.approx(RIGHT)
    # the page size before the regrouping of rows 2 and 3 was 5.95 in (saved, 5.8)
    assert drawn.get_figheight() <= 5.9
    check_full_width(drawn)


def test_the_first_row_follows_the_text(figure, drawn):
    """a duration, b spatial extent, c replay speed (two stacked axes), d the
    mean state probabilities, the narrow panel at the row's right (the lead,
    2026-12-04: the text cites them in that order)."""
    upper = [ax for ax in drawn.axes if ax.get_position().y0 > 0.6]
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


def test_e_and_f_are_two_joined_cells_each_closer_than_the_panels(figure, drawn):
    """e's two clocks and f's two kinds: each pair close on one y axis,
    labeled once; the gap between the panels wider; g narrower than h and a
    clear gap between them."""
    cells = {n: figure.panel_axes(drawn, n).get_position() for n in figure.DATA_ROW}
    e0, e1, f0, f1 = (cells[n] for n in figure.DATA_ROW)
    inner = max(e1.x0 - e0.x1, f1.x0 - f0.x1)
    assert inner < (f0.x0 - e1.x1) / 2
    g, h = (figure.panel_axes(drawn, n).get_position() for n in figure.MODEL_ROW)
    assert g.width < h.width / 2 and h.x0 - g.x1 > inner
    for left, right in figure.JOINED:
        a, b = figure.panel_axes(drawn, left), figure.panel_axes(drawn, right)
        assert a.get_ylim() == b.get_ylim()
        assert a.get_ylabel() == "Events per second" and b.get_ylabel() == ""


def test_e_names_its_clocks_and_f_its_time_once(figure, drawn):
    arrival, leaving = (figure.panel_axes(drawn, n) for n in figure.JOINED[0])
    assert arrival.get_xlabel() == "Since\narrival (s)"
    assert leaving.get_xlabel() == "Until\nleaving (s)"
    assert not arrival.get_title() and not leaving.get_title()
    no_swr, swr = (figure.panel_axes(drawn, n) for n in figure.JOINED[1])
    assert no_swr.get_xlabel() == "Since\narrival (s)" and swr.get_xlabel() == ""


def test_the_off_axis_marks_and_the_median_marks_are_keyed_once(figure, drawn):
    """The review's fixes (2026-12-04): the marks of an animal's line above
    an observed panel's axis keyed once, above e; the histograms' triangle
    and ticks keyed once, in the legend strip, not over a panel."""
    from continuum_swr_replay.visualization.rate_series_panels import OFF_AXIS_KEY

    keys = [
        ax.get_legend() for ax in drawn.axes
        if ax.get_legend() is not None and ax.get_legend().get_gid() == "off axis key"
    ]  # fmt: skip
    assert len(keys) == 1 and keys[0].axes is figure.panel_axes(drawn, "arrival_rates")
    assert [t.get_text() for t in keys[0].get_texts()] == [OFF_AXIS_KEY]
    kinds, medians = drawn.legends
    assert [t.get_text() for t in medians.get_texts()] == [
        label for _, label in figure.MEDIAN_KEY
    ]


def test_f_draws_each_animals_line_of_both_states(figure, drawn):
    """f: a thin line per animal of the rewarded and of the unrewarded state
    (dashed), beside the two means, in both cells: the project's standard,
    an animal line for every state drawn (the lead, 2026-12-05)."""
    from continuum_swr_replay.visualization.rate_series_panels import RATE_PANELS
    from continuum_swr_replay.visualization.series_figure_standards import ANIMAL_LW

    for name in figure.JOINED[1]:
        kind = RATE_PANELS[name]
        lines = {
            line.get_gid(): line
            for line in figure.panel_axes(drawn, name).lines
            if line.get_gid() and not line.get_gid().endswith("off axis")
        }
        for state, style in (("rewarded", "-"), ("unrewarded", "--")):
            animals = [
                line for gid, line in lines.items()
                if gid.startswith(f"{kind}|{state}|") and not gid.endswith("|mean")
            ]  # fmt: skip
            assert len(animals) >= 2, (name, state)
            assert all(line.get_linestyle() == style for line in animals)
            assert all(line.get_linewidth() == ANIMAL_LW for line in animals)
            assert f"{kind}|{state}|mean" in lines


def test_h_draws_the_held_out_gains_of_the_terms_the_text_tests(figure, drawn):
    """h: the subset of the rate series' terms, in the text's order (timing,
    then reward), drawn as S4p draws its terms (a dot per animal and kind)."""
    from continuum_swr_replay.analysis.replay_models.rate import (
        rate_series_comparison as rsc,
    )

    assert figure.FIGURE3_HELDOUT_TERMS is rsc.FIGURE3_HELDOUT_TERMS
    ax = figure.panel_axes(drawn, "heldout")
    labels = [t.get_text().replace("\n", " ") for t in ax.get_xticklabels()]
    assert labels == [
        "Time course of a visit",
        "Before leaving",
        "Reward on this visit",
    ]
    for label in labels:
        for kind in ("No SWR", "SWR"):
            (dots,) = [
                c for c in ax.collections if c.get_gid() == f"{label}|{kind}|animals"
            ]
            assert len(dots.get_offsets()) == 3
    assert ax.get_title() == "Prediction of held-out visits"


def test_the_kinds_are_named_with_the_event_tables_numbers(drawn):
    """The legend counts each kind's events in the event table a to d read,
    as before the split."""
    events = _events()
    n = {
        kind: int((events["is_swr"] == (kind == "SWR")).sum())
        for kind in ("No SWR", "SWR")
    }
    legend = drawn.legends[0]
    assert [t.get_text() for t in legend.get_texts()] == [
        f"No SWR (n = {n['No SWR']:,} events)",
        f"SWR (n = {n['SWR']:,} events)",
    ]


def test_a_missing_rate_table_is_refused_by_name(figure, tmp_path):
    run = write_run(
        tmp_path / "run",
        {k: v for k, v in summary_tables().items() if k != "observed_rates"},
    )
    with pytest.raises(FileNotFoundError, match="'observed_rates'"):
        figure.read_rate_inputs(run, None, run / "heldout" / "none")


def test_main_records_the_rate_run_it_read(
    figure, processed_data_root, monkeypatch, tmp_path
):
    run = write_plan(
        write_run(paths.rate_series_root() / "trial__response-real", summary_tables())
    )
    monkeypatch.setattr(paths, "RATE_SERIES_RUN", run.name)
    heldout = paths.rate_series_root() / "trial-heldout__response-real"
    write_heldout(write_plan(heldout), heldout_scores())
    monkeypatch.setattr(paths, "RATE_SERIES_HELDOUT", (heldout.name, HELDOUT_SETTINGS))
    monkeypatch.setattr(figure, "read_inputs", lambda reading: {"events": _events()})
    with matplotlib.rc_context():
        figure.main(["--output-dir", str(tmp_path / "out")])
    assert (tmp_path / "out" / "figure03.png").is_file()
    record = json.loads((tmp_path / "out" / "figure03.provenance.json").read_text())
    assert record["produced_by"] == "scripts/figures/generate_figure03.py"
    assert record["rate_series_run"] == run.name
    assert set(record["tables"]) == set(figure.RATE_TABLES)
    assert set(record["rates"]["tables"]) == set(figure.OBSERVED_TABLES)
    assert record["heldout"]["run"] == heldout.name
    assert record["heldout"]["scores"]["git_hash"] == "commit-of-scores"


# --- --draft: the event inputs made before the table rebuild ------------------


def _speed_inputs(figure, monkeypatch, tmp_path):
    """Events of eight epochs (two animals, two days, two epochs), a speed
    file for each in one folder, and a register that analyzes seven of them:
    the folder holds an epoch more."""
    events = _events().assign(epoch=lambda e: np.where(e.index % 4 < 2, "e1", "e2"))
    events["event_id"] = [f"ev{k}" for k in range(len(events))]
    events["session_date"] = np.where(events.index % 3 == 0, "d2", "d1")
    folder = tmp_path / "event_speed"
    folder.mkdir()
    ids = []
    for (animal, date, epoch), rows in events.groupby(
        ["animal", "session_date", "epoch"]
    ):
        epoch_id = f"{animal}{date}_{epoch}_HPC"
        ids.append(epoch_id)
        rows[["event_id", "map_line_fit_speed_cm_s"]].assign(
            transport_slope_speed_cm_s=1.0
        ).to_parquet(folder / f"{epoch_id}.parquet")
    analyzed = sorted(ids)[:-1]
    speeds = events.drop(columns="map_line_fit_speed_cm_s")
    # the speed run was made from the current event table, over the subset
    from continuum_swr_replay.analysis.event_definition.cohort_selection import (
        ANALYZED_SUBSET,
    )
    from continuum_swr_replay.runs.io import sha256_file

    (tmp_path / "events.parquet").write_bytes(b"the event table")
    (folder / "manifest.json").write_text(
        json.dumps(
            {
                "event_table": {"sha256": sha256_file(tmp_path / "events.parquet")},
                "subset": ANALYZED_SUBSET,
            }
        )
    )
    monkeypatch.setattr(
        figure,
        "default_inputs",
        lambda: SimpleNamespace(
            event_table=tmp_path / "events.parquet", event_speed=folder
        ),
    )
    monkeypatch.setattr(figure, "read_swr_table", lambda path: speeds)
    # every event starts in a visit
    monkeypatch.setattr(figure, "select_visit_context", lambda table: table)
    _analyze(monkeypatch, analyzed)
    return events, analyzed


def _analyze(monkeypatch, analyzed):
    """The register analyzes ``analyzed``."""
    from continuum_swr_replay.data_loaders import epoch_register
    from continuum_swr_replay.visualization import draft_inputs

    for module in (epoch_register, draft_inputs):
        monkeypatch.setattr(module, "analyzed_epoch_ids", lambda: analyzed)


def test_without_draft_inputs_of_other_epochs_are_refused(
    figure, monkeypatch, tmp_path
):
    _speed_inputs(figure, monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="holds 8 epochs, not the 7 analyzed ones"):
        figure.read_inputs()


def test_a_draft_reads_only_the_analyzed_epochs_and_says_so(
    figure, monkeypatch, tmp_path
):
    """With --draft the events and the speed files of the register's epochs
    only are read; the record names the mark's sentence and the epochs."""
    from continuum_swr_replay.analysis.event_definition.swr_source import (
        event_epoch_ids,
    )

    events, analyzed = _speed_inputs(figure, monkeypatch, tmp_path)
    reading = DraftReading(True)
    inputs = figure.read_inputs(reading)
    kept = events[event_epoch_ids(events).isin(analyzed).to_numpy()]
    assert sorted(inputs["events"]["event_id"]) == sorted(kept["event_id"])
    assert len(kept) < len(events)
    record = {}
    reading.finish(plt.figure(), record)
    assert record == {
        "draft": "Draft: event inputs made before the table rebuild "
        "(the 7 analyzed epochs)",
        "epochs_read": analyzed,
        "stale": [],
    }
    plt.close("all")


def test_a_stale_speed_run_is_refused_without_draft_and_recorded_with_it(
    figure, monkeypatch, tmp_path
):
    """The speed run's manifest is checked as the events summary checks it
    (``reported.inputs.output_staleness``): made from another event table, it
    is refused without --draft; a draft reads it and records why it is stale."""
    events, analyzed = _speed_inputs(figure, monkeypatch, tmp_path)
    (tmp_path / "events.parquet").write_bytes(b"another event table")
    # every epoch analyzed: the folder holds the cohort, only the run is stale
    _analyze(
        monkeypatch,
        sorted(p.stem for p in (tmp_path / "event_speed").glob("*.parquet")),
    )
    with pytest.raises(ValueError, match="made from another event table.*--draft"):
        figure.read_inputs()
    reading = DraftReading(True)
    figure.read_inputs(reading)
    stale = reading.stale_reasons
    assert len(stale) == 1 and "made from another event table" in stale[0]


def test_a_draft_carries_its_mark_and_records_it(
    figure, processed_data_root, monkeypatch, tmp_path
):
    """The figure of a draft carries the sentence small and gray under
    everything it draws, inside the saved page; its provenance records the
    sentence and the epochs read."""
    from continuum_swr_replay.visualization import draft_inputs
    from continuum_swr_replay.visualization.publication_style import (
        DRAFT_MARK_COLOR,
        SMALL_SIZE,
        draft_note,
    )

    run = write_plan(
        write_run(paths.rate_series_root() / "trial__response-real", summary_tables())
    )
    monkeypatch.setattr(paths, "RATE_SERIES_RUN", run.name)
    heldout = paths.rate_series_root() / "trial-heldout__response-real"
    write_heldout(write_plan(heldout), heldout_scores())
    monkeypatch.setattr(paths, "RATE_SERIES_HELDOUT", (heldout.name, HELDOUT_SETTINGS))
    seen = []

    def read_inputs(reading):
        seen.append(reading.draft)
        return {"events": _events()}

    monkeypatch.setattr(figure, "read_inputs", read_inputs)
    monkeypatch.setattr(draft_inputs, "analyzed_epoch_ids", lambda: ["x_HPC"])
    saved = {}
    monkeypatch.setattr(
        figure_utilities,
        "save_figure",
        lambda fig, name, base_dir: saved.update(fig=fig),
    )
    with matplotlib.rc_context():
        figure.main(["--output-dir", str(tmp_path / "out"), "--draft"])
    assert seen == [True]
    fig = saved["fig"]
    (mark,) = [t for t in fig.texts if t.get_gid() == "draft mark"]
    assert mark.get_text() == draft_note(1)
    assert mark.get_fontsize() == SMALL_SIZE and mark.get_color() == DRAFT_MARK_COLOR
    fig.draw_without_rendering()
    box = mark.get_window_extent()
    for ax in fig.axes:
        assert ax.get_tightbbox().y0 > box.y1
    assert fig.get_tightbbox().y0 * fig.dpi <= box.y0 + 1
    record = json.loads((tmp_path / "out" / "figure03.provenance.json").read_text())
    assert record["draft"] == draft_note(1)
    assert record["epochs_read"] == ["x_HPC"]
    plt.close(fig)


def test_the_kinds_legend_and_the_median_key_do_not_touch(figure, drawn):
    """The kinds' legend, long with its numbers, stays at least
    MEDIAN_KEY_GAP_PT left of the key of a to c's marks, on one row."""
    kinds, medians = drawn.legends
    drawn.draw_without_rendering()
    left, right = kinds.get_window_extent(), medians.get_window_extent()
    assert right.x0 - left.x1 >= figure.MEDIAN_KEY_GAP_PT * drawn.dpi / 72 - 0.5
    assert left.y0 < (right.y0 + right.y1) / 2 < left.y1
