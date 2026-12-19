"""Figure 4 (when the events occur in a visit) lays out the rate series'
visit panels on made-up rate tables
(``tests/support/_rate_series_summaries.py``), in the paper style and the font
of a machine without Arial."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from continuum_swr_replay import paths, pinned_runs
from continuum_swr_replay.reported.questions import FIGURES
from continuum_swr_replay.visualization.publication_style import (
    check_full_width,
)
from continuum_swr_replay.visualization.series_figure_standards import (
    LEFT,
    RIGHT,
    events_by_kind,
)
from tests.support._rate_series_summaries import (
    HELDOUT_SETTINGS,
    heldout_scores,
    summary_tables,
    write_heldout,
    write_plan,
    write_run,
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
        yield importlib.import_module("scripts.figures.generate_figure04")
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
        fig = figure.generate_figure(_rates(figure))
        yield fig
    plt.close(fig)


def _rates(figure):
    """The made-up rate tables with f's held-out gains."""
    from continuum_swr_replay.analysis.replay_models.rate.comparison import (
        heldout_tables,
    )

    return summary_tables() | heldout_tables(
        heldout_scores(), 0, 0, figure.FIGURE4_HELDOUT_TERMS
    )


def _letters(fig):
    return {
        t.get_text(): t.get_position()
        for t in fig.texts
        if len(t.get_text()) == 1 and t.get_fontweight() == "bold"
    }


def test_six_letters_in_two_rows_inside_the_limits(figure, drawn):
    """a to c, the data, sharing the first row; d to f, the models, the
    second, each model below its data (the lead, 2026-12-13): a row's letters
    at one height, a and d in one column; the rows fill the width."""
    letters = _letters(drawn)
    assert sorted(letters) == list("abcdef") == list(FIGURES["4"].panels)
    assert letters["a"][1] == letters["b"][1] == letters["c"][1] > letters["d"][1]
    assert letters["d"][1] == letters["e"][1] == letters["f"][1]
    assert letters["a"][0] == letters["d"][0]
    for row in (figure.DATA_ROW, figure.MODEL_ROW):
        first = figure.panel_axes(drawn, row[0]).get_position()
        last = figure.panel_axes(drawn, row[-1]).get_position()
        assert first.x0 == pytest.approx(LEFT) and last.x1 == pytest.approx(RIGHT)
    assert drawn.get_figheight() <= 4.3
    check_full_width(drawn)


def test_the_data_panels_are_joined_cells_each_closer_than_the_panels(figure, drawn):
    """a's two clocks, b's two kinds and c's two counts: each pair close on
    one y axis, labeled once; the gaps between the panels wider; d and e the
    value cells' width, f wider, each clearly apart."""
    cells = {n: figure.panel_axes(drawn, n).get_position() for n in figure.DATA_ROW}
    a0, a1, b0, b1, c0, c1 = (cells[n] for n in figure.DATA_ROW)
    inner = max(a1.x0 - a0.x1, b1.x0 - b0.x1, c1.x0 - c0.x1)
    assert inner < (b0.x0 - a1.x1) / 2 and inner < (c0.x0 - b1.x1) / 2
    d, e, f = (figure.panel_axes(drawn, n).get_position() for n in figure.MODEL_ROW)
    assert e.width == pytest.approx(d.width) and d.width < f.width / 2
    assert e.x0 - d.x1 > inner and f.x0 - e.x1 > inner
    for left, right in figure.JOINED:
        first, second = (figure.panel_axes(drawn, n) for n in (left, right))
        assert first.get_ylim() == second.get_ylim()
        assert first.get_ylabel() == "Events per second"
        assert second.get_ylabel() == ""


def test_a_names_its_clocks_and_b_its_time_once(figure, drawn):
    arrival, leaving = (figure.panel_axes(drawn, n) for n in figure.JOINED[0])
    assert arrival.get_xlabel() == "Since\narrival (s)"
    assert leaving.get_xlabel() == "Until\nleaving (s)"
    assert not arrival.get_title() and not leaving.get_title()
    no_swr, swr = (figure.panel_axes(drawn, n) for n in figure.JOINED[1])
    assert no_swr.get_xlabel() == "Since\narrival (s)" and swr.get_xlabel() == ""


def test_c_draws_each_kind_by_the_visits_until_and_since_a_patch_switch(figure, drawn):
    """c (the lead, 2026-12-13): the visits until a switch counting down to 0
    at the right, then the visits since one from 0, linear axes to 20 visits;
    in each cell both kinds, a thin line per animal and the mean."""
    from continuum_swr_replay.analysis.replay_models.visit_covariates import (
        SINCE_PATCH_SWITCH,
        UNTIL_PATCH_SWITCH,
    )
    from continuum_swr_replay.visualization.series_figure_standards import ANIMAL_LW

    until, since = (figure.panel_axes(drawn, n) for n in figure.JOINED[2])
    assert until.get_xlim() == (20, 0) and since.get_xlim() == (0, 20)
    assert until.get_xscale() == since.get_xscale() == "linear"
    assert "until" in until.get_xlabel() and "since" in since.get_xlabel()
    for ax, count in ((until, UNTIL_PATCH_SWITCH), (since, SINCE_PATCH_SWITCH)):
        gids = {line.get_gid(): line for line in ax.lines if line.get_gid()}
        for kind in ("No SWR", "SWR"):
            assert f"{kind}|{count}|mean" in gids
            animals = [
                line for gid, line in gids.items()
                if gid.startswith(f"{kind}|{count}|")
                and gid.split("|")[2] not in ("mean", "off axis")
                and not gid.endswith("off axis")
            ]  # fmt: skip
            assert len(animals) >= 2
            assert all(line.get_linewidth() == ANIMAL_LW for line in animals)


def test_the_off_axis_marks_are_keyed_once(figure, drawn):
    """The review's fix (2026-12-04): the marks of an animal's line above
    an observed panel's axis keyed once, above a."""
    from continuum_swr_replay.visualization.rate_series_panels import OFF_AXIS_KEY

    keys = [
        ax.get_legend() for ax in drawn.axes
        if ax.get_legend() is not None and ax.get_legend().get_gid() == "off axis key"
    ]  # fmt: skip
    assert len(keys) == 1 and keys[0].axes is figure.panel_axes(drawn, "arrival_rates")
    assert [t.get_text() for t in keys[0].get_texts()] == [OFF_AXIS_KEY]


def test_b_draws_each_animals_line_of_both_states(figure, drawn):
    """b: a thin line per animal of the rewarded and of the unrewarded state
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


def test_f_draws_the_held_out_gains_of_the_terms_the_text_tests(figure, drawn):
    """f: the subset of the rate series' terms, in the text's order (timing,
    then reward, then the patch switch), drawn as S4p draws its terms (a dot
    per animal and kind)."""
    from continuum_swr_replay.analysis.replay_models.rate import (
        comparison as rsc,
    )

    assert figure.FIGURE4_HELDOUT_TERMS is rsc.FIGURE4_HELDOUT_TERMS
    ax = figure.panel_axes(drawn, "heldout")
    labels = [t.get_text().replace("\n", " ") for t in ax.get_xticklabels()]
    assert labels == [
        "Time since arrival",
        "Time until leaving",
        "Reward on this visit",
        "Patch switch",
    ]
    for label in labels:
        for kind in ("No SWR", "SWR"):
            (dots,) = [
                c for c in ax.collections if c.get_gid() == f"{label}|{kind}|animals"
            ]
            assert len(dots.get_offsets()) == 3
    assert ax.get_title() == "Prediction of held-out visits"
    # no column of SWR minus No SWR (Figure 5's held-out cells' alone) and no key for it
    assert not [c for c in ax.collections if "SWR minus No SWR" in (c.get_gid() or "")]
    assert ax.get_legend() is None


def test_e_draws_the_first_visit_step_as_d_draws_reward(figure, drawn):
    """e: the step on the first visit after a patch switch, in the joint model
    with that step (the lead, 2026-12-13), drawn as d's value cell: a dot per
    animal and the mean for No SWR, SWR and their ratio, on a log ratio
    axis."""
    from continuum_swr_replay.visualization.series_figure_standards import (
        VALUE_GROUPS,
    )

    d, e = (figure.panel_axes(drawn, n) for n in ("reward_events", "first_visit"))
    assert e.get_yscale() == "log" and e.get_ylabel() == d.get_ylabel()
    assert "patch" in e.get_title()
    for tested, *_ in VALUE_GROUPS:
        (dots,) = [c for c in e.collections if c.get_gid() == f"{tested}|animals"]
        assert len(dots.get_offsets()) >= 2


def test_the_kinds_are_named_with_the_series_numbers_of_events(drawn):
    """The legend counts each kind's events in the rate series' rows, which
    every panel reads (as Figure 6's), not the event table's."""
    n = events_by_kind(summary_tables()["plain_rates"])
    (legend,) = drawn.legends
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
    monkeypatch.setattr(pinned_runs, "RATE_SERIES_RUN", run.name)
    heldout = paths.rate_series_root() / "trial-heldout__response-real"
    write_heldout(write_plan(heldout), heldout_scores())
    monkeypatch.setattr(
        pinned_runs, "RATE_SERIES_HELDOUT", (heldout.name, HELDOUT_SETTINGS)
    )
    with matplotlib.rc_context():
        figure.main(["--output-dir", str(tmp_path / "out")])
    assert (tmp_path / "out" / "figure04.png").is_file()
    record = json.loads((tmp_path / "out" / "figure04.provenance.json").read_text())
    assert record["produced_by"] == "scripts/figures/generate_figure04.py"
    details = record["details"]
    assert details["rate_series_run"] == run.name
    assert details["heldout"]["run"] == heldout.name
    by_path = {entry["path"]: entry for entry in record["inputs"]}
    prefix = f"$CSR_PROCESSED_DATA_DIR/{run.relative_to(processed_data_root)}/summaries"
    for name in (*figure.RATE_TABLES, *figure.OBSERVED_TABLES):
        assert f"{prefix}/{name}.parquet" in by_path
    (scores,) = [p for p in by_path if p.endswith("summary/scores.parquet")]
    assert by_path[scores]["git_hash"] == "commit-of-scores"


def test_the_figure_has_no_draft_option(figure, tmp_path):
    """Every panel reads the rate series run, no per-epoch event input made
    before the table rebuild: there is nothing to render as a draft."""
    with pytest.raises(SystemExit):
        figure.main(["--output-dir", str(tmp_path / "out"), "--draft"])
