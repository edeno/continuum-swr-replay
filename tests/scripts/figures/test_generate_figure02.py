"""Figure 2: what it draws, from which values, and what it refuses."""

from __future__ import annotations

import json
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.collections
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from matplotlib.colors import to_rgba

from continuum_swr_replay.analysis.detector_comparison import (
    nonlocal_comparison,
)
from continuum_swr_replay.analysis.event_properties.event_statistics import (
    animal_signal_shares,
    boundary_offset_distribution,
    boundary_offsets,
    overlap_class_animal_shares,
    overlap_class_statistics,
)
from continuum_swr_replay.analysis.event_properties.nonlocal_by_signal import (
    RIPPLE_POWER_EDGES,
    nonlocal_counts,
)
from continuum_swr_replay.analysis.event_properties.triggered_analysis import (
    TRIGGERED_SIGNALS,
)
from continuum_swr_replay.data_loaders.epoch_register import (
    analyzed_animals,
)
from continuum_swr_replay.reported.questions import FIGURES
from continuum_swr_replay.visualization import (
    draft_inputs,
    events_figure_inputs,
    figure_utilities,
    heldout_gain_panels,
)
from continuum_swr_replay.visualization.publication_style import (
    check_full_width,
    draft_note,
)
from continuum_swr_replay.visualization.series_figure_standards import events_in_table
from tests.support._figure02_tables import (
    GAIN_SPLIT,
    IN_EVENTS,
    INSIDE,
    OUTSIDE,
    OUTSIDE_EVENTS,
    assert_spread_about,
    dots_at,
    figure02_events,
    gain_statistics,
    has_zero_line,
    means_at,
    restriction_statistics,
    texts,
)


@pytest.fixture
def figure02(offline):
    """The figure's module, imported with ``spyglass`` stubbed."""
    return offline("scripts.figures.generate_figure02")


# ---------------------------------------------------------------------------
# The whole figure, from small inputs
# ---------------------------------------------------------------------------


def _track() -> tuple[nx.Graph, list[tuple[int, int]]]:
    """A track of three arms from a center (3) to three wells (0, 1, 2), each
    arm's ``distance`` its length (cm), and its arms in drawing order."""
    positions = {0: (0.0, 100.0), 1: (90.0, -50.0), 2: (-90.0, -50.0), 3: (0.0, 0.0)}
    graph = nx.Graph()
    for node, position in positions.items():
        graph.add_node(node, pos=position)
    order = [(3, 0), (3, 1), (3, 2)]
    for arm, (first, second) in enumerate(order):
        distance = float(np.hypot(*np.subtract(positions[first], positions[second])))
        graph.add_edge(first, second, distance=distance, edge_id=arm)
    return graph, order


def _session(figure02) -> dict:
    """An example session over panel a's run and rest: the animal runs and
    rests on a three-arm track, five tetrodes spike, the decode is Local but
    for one non-local stretch, and two SWRs."""
    start = figure02.OVERVIEW_START_S - 1.0
    time = start + np.arange(0, figure02.OVERVIEW_DURATION_S + 2.0, 0.002)
    graph, order = _track()
    centers = np.arange(5.0, 330.0, 10.0)
    states = ["Local", "No-Spike", "Non-Local Continuous", "Non-Local Fragmented"]
    probabilities = np.tile([0.9, 0.04, 0.03, 0.03], (time.size, 1))
    nonlocal_time = (time > start + 9.0) & (time < start + 9.2)
    probabilities[nonlocal_time] = [0.02, 0.02, 0.9, 0.06]
    position = 160.0 + 150.0 * np.sin(2 * np.pi * (time - start) / 8.0)
    position[time > start + 7.0] = 300.0
    speed = np.where(time > start + 7.0, 1.0, 30.0)
    bins = [
        (state, center) for state in states if state != "No-Spike" for center in centers
    ]
    posterior = np.full((time.size, len(bins)), 1.0 / len(centers))
    results = xr.Dataset(
        {
            "acausal_posterior": (("time", "state_bins"), posterior),
            "acausal_state_probabilities": (("time", "states"), probabilities),
        },
        coords={
            "time": time,
            "states": states,
            "state_bins": pd.MultiIndex.from_tuples(bins, names=["state", "position"]),
        },
    )
    angle = np.deg2rad(position)
    position_info = pd.DataFrame(
        {
            "linear_position": position,
            "head_speed": speed,
            "head_position_x": 50 * np.cos(angle),
            "head_position_y": 50 * np.sin(angle),
        },
        index=pd.Index(time, name="time"),
    )
    ripple = pd.Series(
        np.where((time > start + 8.0) & (time < start + 8.1), 6.0, 0.0), index=time
    )
    rng = np.random.default_rng(0)
    data = {
        "track_graph": graph,
        "linear_edge_order": order,
        "linear_edge_spacing": 15.0,
        "position_info": position_info,
        "zscored_ripple_consensus_trace": ripple,
        "ripple_times": pd.DataFrame(
            {
                "start_time": [start + 8.0, start + 10.0],
                "end_time": [start + 8.1, start + 10.05],
            }
        ),
        "spike_times": {
            "HPC": [np.sort(rng.uniform(time[0], time[-1], 500)) for _ in range(5)]
        },
    }
    env = SimpleNamespace(
        place_bin_centers_=centers, is_track_interior_=np.ones(centers.size, bool)
    )
    return {
        "data": data,
        "results": results,
        "detector": SimpleNamespace(encoding_model_={}),
        "env": env,
    }


def _examples(figure02) -> dict[str, tuple[float, float]]:
    """Panel b's windows: one event a second in the rest."""
    start = figure02.OVERVIEW_START_S - 1.0
    titles = [*events_figure_inputs.FIGURE02_EXAMPLES, "SWR, mostly Local"]
    return {
        title: (start + 8.0 + 0.6 * k, start + 8.1 + 0.6 * k)
        for k, title in enumerate(titles)
    }


def _detector_shares(scale: float) -> pd.DataFrame:
    """``nonlocal_events_overlapped``' rows: each figure detector's share."""
    detectors = nonlocal_comparison.FIGURE_DETECTORS
    shares = scale * np.linspace(0.3, 0.9, len(detectors))
    return pd.DataFrame(
        {
            "animal_mean": shares,
            "animals": [share + np.linspace(-0.05, 0.05, 5) for share in shares],
        },
        index=pd.Index(detectors, name="detector"),
    )


def _ripple_power_counts() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The stored counts by ripple power of every analyzed animal, and the
    states by ripple power: 8 non-local bins below the lowest finite edge, 4
    above the highest, and 4 just above the threshold for every animal after
    the first; Local time at -1 z, non-local time at 3 z."""
    low, high = RIPPLE_POWER_EDGES[:-1], RIPPLE_POWER_EDGES[1:]
    animals = list(analyzed_animals())
    epochs = []
    for i, animal in enumerate(animals):
        n_nonlocal = np.zeros(len(low), dtype=int)
        n_nonlocal[0], n_nonlocal[-1] = 8, 4
        n_nonlocal[np.flatnonzero(low == 2.0)[0]] = 4 * i
        # each signal bin's non-local bins in the last probability bin, the rest
        # in the first
        for probability_low, n in ((0.0, 20 - n_nonlocal), (0.8, n_nonlocal)):
            epochs.append(
                pd.DataFrame(
                    {
                        "epoch_id": f"{animal}_e",
                        "animal": animal,
                        "signal": "ripple_power",
                        "signal_low": low,
                        "signal_high": high,
                        "probability_low": probability_low,
                        "probability_high": probability_low + 0.2,
                        "n_bins": n,
                    }
                )
            )
    counts = pd.concat(epochs, ignore_index=True)
    states = pd.DataFrame(
        [
            {"state": state, "animal": animal, "signal_low": lo, "signal_high": hi,
             "percent": 100.0 * (lo == peak)}
            for state, peak in (("local", -1.0), ("non_local", 3.0))
            for animal in animals
            for lo, hi in zip(low, high, strict=True)
        ]
    )  # fmt: skip
    return counts, states


def _triggered() -> tuple[dict, pd.DataFrame]:
    """Panel g's curves (each signal's quartiles by SWR overlap, a rise at the
    start) and the brain-state reference's levels."""
    time = np.linspace(-0.15, 0.15, 151)
    rise = np.where(time > 0, 1.0, 0.0)
    curves = {
        signal: {
            "time": time,
            **{
                f"{kind}_{name}": scale * rise + offset
                for kind, scale in (("overlap", 3.0), ("no_overlap", 1.5))
                for name, offset in (("q25", -0.5), ("median", 0.0), ("q75", 0.5))
            },
        }
        for signal in TRIGGERED_SIGNALS
    }
    reference = pd.DataFrame(
        {"rest": [0.0, 0.0, -0.2], "running": [np.nan, np.nan, 1.5]},
        index=["ripple", "mua", "theta"],
    )
    return curves, reference


PARTICIPATION = {
    ("no SWR", "control"): [0.3, 0.35, 0.4, 0.27, 0.33],
    ("no SWR", "event"): [0.5, 0.55, 0.6, 0.45, 0.48],
    ("SWR", "control"): [0.45, 0.5, 0.36, 0.48, 0.42],
    ("SWR", "event"): [0.7, 0.8, 0.66, 0.72, 0.68],
}
"""The participation panel's animals: each group's controls and events."""


def _participation() -> pd.DataFrame:
    """``participation_statistics``' rows indexed by group and kind."""
    rows = {
        key: {
            "participation_animals": np.asarray(values),
            "animal_names": np.array(list("abcde")),
        }
        for key, values in PARTICIPATION.items()
    }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.names = ["group", "kind"]
    return table


GAIN_OVER_ANIMAL = GAIN_SPLIT["gain_per_spike"]
GAIN_OVER_OTHER = ([0.2, 0.1, 0.35, 0.15, 0.18], [0.22, 0.3, 0.14, 0.25, 0.2])
"""The left-out panel: each comparison's animals, no SWR then SWR."""


def _inputs(figure02) -> dict:
    """What ``events_figure_inputs.read_figure02_inputs`` gives, each panel's from a small table."""
    events = figure02_events()
    counts, states = _ripple_power_counts()
    kay = pd.Series(
        {
            "no_nonlocal_fraction_animal_mean": 0.6,
            "mostly_local_fraction_animal_mean": 0.4,
            "n_events": 1234,
        }
    )
    content = pd.DataFrame(
        {
            "with_nonlocal": np.linspace(0.35, 0.45, 5),
            "mostly_local": np.linspace(0.35, 0.45, 5),
            "other": np.linspace(0.15, 0.25, 5),
        }
    )
    session = _session(figure02)
    return {
        "events_by_kind": events_in_table(events),
        "record": {"inputs": [], "details": {}},
        "session": session,
        "overview": pd.DataFrame(
            {
                "event_start_s": [figure02.OVERVIEW_START_S + 8.0],
                "event_end_s": [figure02.OVERVIEW_START_S + 8.2],
            }
        ),
        "examples": _examples(figure02),
        "swr_content": (kay, content),
        "event_overlap": (
            overlap_class_statistics(events),
            overlap_class_animal_shares(events),
        ),
        "detector_overlap": (_detector_shares(1.0), _detector_shares(0.8)),
        "boundary_offsets": boundary_offset_distribution(
            boundary_offsets(events), events
        ),
        "event_traces": _triggered(),
        "participation": _participation(),
        "nonlocal_ripple_power": (
            animal_signal_shares(nonlocal_counts(counts, "ripple_power")),
            states,
        ),
        "left_out": {
            "animal": gain_statistics(*GAIN_OVER_ANIMAL),
            "other": gain_statistics(*GAIN_OVER_OTHER),
        },
        "decoder_comparison": restriction_statistics(),
    }


@pytest.fixture
def drawn(figure02):
    """The figure drawn from :func:`_inputs`."""
    fig = figure02.generate_figure(_inputs(figure02))
    yield fig
    plt.close(fig)


def test_the_figure_draws_its_panels_in_the_cited_order(figure02, drawn):
    """The panels a to k in the layout's order, each row's letters at one
    height and each column's at one left edge, inside the journal's limits;
    the layout is the question list's Figure 2."""
    assert figure02.PANELS == (
        "overview", "examples", "swr_content", "event_overlap", "detector_overlap",
        "boundary_offsets", "event_traces", "participation", "nonlocal_ripple_power",
        "left_out", "decoder_comparison",
    )  # fmt: skip
    assert list(events_figure_inputs.read_figure02_inputs.__annotations__) == [
        "letters",
        "nwb_file_name",
        "epoch_name",
        "reading",
        "return",
    ]
    letters = {t.get_text(): t.get_position() for t in drawn.texts}
    assert list(letters) == list(figure02.LETTERS.values())
    assert "".join(letters) == FIGURES["2"].panels
    assert FIGURES["2"].script == "scripts/figures/generate_figure02.py"
    rows = [letters[row[0]][1] for row in figure02.LETTER_ROWS]
    assert rows == sorted(rows, reverse=True)
    for row in figure02.LETTER_ROWS:
        assert len({letters[k][1] for k in row}) == 1, row
    for column in figure02.LETTER_COLUMNS:
        assert len({letters[k][0] for k in column}) == 1, column
    assert figure02.LETTER_ROWS == ("a", "b", "cdef", "ghi", "jk")
    assert figure02.LETTER_COLUMNS == ("abcgj", "d", "ehk", "fi")
    # saved at the journal's full width, 17.2 to 17.4 cm
    check_full_width(drawn)


def test_the_figure_is_placed_in_the_font_of_a_machine_without_arial(figure02):
    """The figure settles and passes ``check_placement`` (in
    :func:`generate_figure`) in DejaVu Sans too, the font matplotlib falls back
    to (the continuous-integration machine's), whose glyphs are wider, and is
    saved at the journal's full width."""
    with matplotlib.rc_context({"font.family": "DejaVu Sans"}):
        fig = figure02.generate_figure(_inputs(figure02))
        check_full_width(fig)
    plt.close(fig)


def test_the_kinds_are_named_once_above_the_panels_with_their_counts(figure02, drawn):
    """One legend above the panels names No SWR and SWR with their numbers of
    selected events; no panel names the two kinds (panel g keeps the name of
    its dashed line, panel j none)."""
    (legend,) = drawn.legends
    counts = events_in_table(figure02_events())
    assert [t.get_text() for t in legend.get_texts()] == [
        f"{kind} (n = {n:,} events)" for kind, n in counts.items()
    ]
    named = [
        text.get_text()
        for ax in drawn.axes
        for text in [
            *ax.texts,
            *(ax.get_legend().get_texts() if ax.get_legend() else []),
        ]
    ]
    assert "No SWR" not in named and "SWR" not in named
    assert "between events" in named
    renderer = drawn.canvas.get_renderer()
    panels_top = max(ax.get_tightbbox(renderer).y1 for ax in drawn.axes)
    assert legend.get_window_extent(renderer).y0 > panels_top


def test_main_refuses_inputs_outside_the_cohort_without_draft(
    figure02, monkeypatch, tmp_path
):
    """Without ``--draft`` the inputs are read in full (and refused when they
    hold other epochs than the cohort); with it the draft reading is asked
    for, and the figure carries the mark under its panels and records it."""
    asked = []

    def read(letters, nwb_file_name, epoch_name, reading):
        assert letters == figure02.LETTERS
        asked.append(reading.draft)
        if not reading.draft:
            raise ValueError("holds 242 epochs, not the 238 analyzed ones")
        reading.stale("a reason")
        return _inputs(figure02)

    saved = []

    def save(fig, name, base_dir):
        # the draft's mark under everything the figure draws
        renderer = fig.canvas.get_renderer()
        (mark,) = [t for t in fig.texts if t.get_gid() == "draft mark"]
        lowest = min(ax.get_tightbbox(renderer).y0 for ax in fig.axes)
        assert mark.get_window_extent(renderer).y1 < lowest
        saved.append(mark.get_text())

    monkeypatch.setattr(figure02, "read_figure02_inputs", read)
    monkeypatch.setattr(figure_utilities, "save_figure", save)
    monkeypatch.setattr(draft_inputs, "analyzed_epoch_ids", lambda: ["e_HPC"])
    with pytest.raises(ValueError, match="not the 238 analyzed"):
        figure02.main(["--output-dir", str(tmp_path / "out")])
    figure02.main(["--output-dir", str(tmp_path / "out"), "--draft"])
    sentence = draft_note(1)
    assert asked == [False, True] and saved == [sentence]
    record = json.loads((tmp_path / "out" / "figure02.provenance.json").read_text())
    assert record["produced_by"] == "scripts/figures/generate_figure02.py"
    assert "git_commit" in record and record["inputs"] == []
    assert record["draft"] is True and record["stale"] == ["a reason"]
    assert record["details"] == {"draft_note": sentence, "epochs_read": ["e_HPC"]}


def test_each_panels_values_carry_its_letter(figure02):
    """The events summary tags each panel's values with the panel's letter, as
    the figure places it; the restriction panel draws the summary's own
    definitions."""
    from continuum_swr_replay.analysis.event_evidence import restriction_totals
    from continuum_swr_replay.reported.events.common import TAGS

    letter = {panel: f"2{figure02.LETTERS[panel]}" for panel in figure02.PANELS}
    for tag, panel in {
        "swr_content": "swr_content",
        "cohort": "event_overlap",
        "nonlocal_found": "detector_overlap",
        "boundaries": "boundary_offsets",
        "ripple": "event_traces",
        "mua": "event_traces",
        "theta": "event_traces",
        "participation": "participation",
        "nonlocal_power": "nonlocal_ripple_power",
        "tetrode_holdout_extra_figure": "left_out",
        "nonlocal_restriction_figure": "decoder_comparison",
    }.items():
        assert TAGS[tag].figures == (letter[panel],), tag
    # the gain over local coding is the supplement's too
    assert TAGS["tetrode_holdout"].figures[0] == letter["left_out"]
    assert TAGS["shared_content"].figures == ()
    # one definition of the drawn statistic and its choices, in the analysis
    # layer, used by both
    assert (
        events_figure_inputs.restriction_figure_statistics
        is restriction_totals.restriction_figure_statistics
    )
    for name in (
        "RESTRICTION_FIGURE_EVENT_GROUP",
        "RESTRICTION_FIGURE_FAMILY",
        "RESTRICTION_FIGURE_INSIDE_SWR",
        "RESTRICTION_FIGURE_OUTSIDE_EVENTS",
        "RESTRICTION_FIGURE_OUTSIDE_SWR",
    ):
        assert getattr(figure02, name) is getattr(restriction_totals, name), name
    # panel e's detectors are the analysis layer's
    assert list(figure02.DETECTOR_LABELS) == list(nonlocal_comparison.FIGURE_DETECTORS)


# ---------------------------------------------------------------------------
# The panels
# ---------------------------------------------------------------------------


def test_the_event_overlap_panel_prints_the_digits_of_the_events_summary(figure02):
    """Panel d: the bars are the mean over animals of the animals' dots, their
    percents rounded by the summary's rule (a half rounds away from zero: 12.5
    % is 13), the title gives the count of every event, and each animal is one
    dot per bar."""
    from continuum_swr_replay.reported.events.cohort import event_cohort_values
    from continuum_swr_replay.reported.formatting import formatted

    events = figure02_events()
    animals = overlap_class_animal_shares(events)
    fig, ax = plt.subplots()
    figure02.draw_events_bars(ax, overlap_class_statistics(events), animals)
    assert [t.get_text() for t in ax.texts] == ["13%", "25%", "63%"]
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert labels == ["No SWR", "Partly in SWR", "Inside SWR"]  # bottom to top
    assert ax.get_title(loc="right") == "Non-local events (n = 8)"
    assert all(len(dots.get_offsets()) == len(animals) for dots in ax.collections)
    widths = [bar.get_width() for bar in ax.patches]  # top to bottom
    np.testing.assert_allclose(
        widths, 100 * animals[list(figure02.OVERLAP_CLASSES)].mean().to_numpy()
    )
    cohort = {v.key: v for v in event_cohort_values(events, "s")}
    assert formatted(cohort["non_swr_fraction_animal_mean"]) == "63 %"
    plt.close(fig)


def test_the_participation_panel_joins_each_animals_rest_to_its_events(figure02):
    """Panel h: for no-SWR then SWR events, one line per animal from its
    Local-rest controls to its events, the controls in the Local state's color
    and the events in their class's, in percent."""
    fig, ax = plt.subplots()
    figure02.draw_participation(ax, _participation())
    for group, color in heldout_gain_panels.GROUP_COLORS.items():
        rest_x, event_x = figure02.REST_EVENT_X[group]
        for x, kind, dot_color in (
            (rest_x, "control", figure02.COLORS["Local"]),
            (event_x, "event", color),
        ):
            (dots,) = [
                c for c in ax.collections
                if isinstance(c, matplotlib.collections.PathCollection)
                and np.allclose(c.get_offsets()[:, 0], x)
            ]  # fmt: skip
            np.testing.assert_allclose(
                dots.get_offsets()[:, 1], 100 * np.asarray(PARTICIPATION[(group, kind)])
            )
            np.testing.assert_allclose(dots.get_facecolor()[0], to_rgba(dot_color))
        pairs = [
            line for line in ax.lines
            if np.allclose(line.get_xdata(), (rest_x, event_x))
        ]  # fmt: skip
        assert len(pairs) == 5
    assert ax.get_ylabel() == "Tetrodes active (%)"
    assert [t.get_text() for t in ax.get_xticklabels()] == [
        "Matched\nlocal\nrest", "No\nSWR", "Matched\nlocal\nrest", "SWR",
    ]  # fmt: skip
    plt.close(fig)


def test_the_ripple_power_panel_writes_the_share_the_events_summary_gives(figure02):
    """Panel i: the share of non-local time below the SWR threshold is the
    events summary's value (the animals' mean, the bins beyond the axis
    counted), rounded by the summary's rule; each animal is one line on the
    bottom axis, with the animals' mean."""
    from matplotlib.offsetbox import AnchoredOffsetbox

    from continuum_swr_replay.reported.events.class_structure import (
        nonlocal_power_values,
    )
    from continuum_swr_replay.reported.formatting import formatted
    from continuum_swr_replay.visualization import signal_share_panels

    counts, states = _ripple_power_counts()
    n_animals = len(analyzed_animals())
    fig, (ax_spread, ax_share) = plt.subplots(2, 1, sharex=True)
    figure02.draw_share_by_power(
        ax_spread,
        ax_share,
        animal_signal_shares(nonlocal_counts(counts, "ripple_power")),
        states,
    )
    value = {v.key: v for v in nonlocal_power_values(counts, "s")}[
        "nonlocal_time_below_swr_threshold_fraction"
    ]
    # 8 / (12 + 4 i) over i = 0..4: mean 0.4371, although no bin on the axis
    # below the threshold holds a non-local bin
    assert formatted(value) == "44 %"
    assert "44% below\nthreshold" in texts(ax_spread)
    # the top strip: the two classes' means and the threshold; the bottom: the
    # animals, their mean and the threshold
    assert len(ax_spread.lines) == 3
    assert len(ax_share.lines) == n_animals + 2
    local, nonlocal_ = ax_spread.lines[:2]
    assert local.get_xdata()[np.argmax(local.get_ydata())] == pytest.approx(-0.875)
    assert nonlocal_.get_xdata()[np.argmax(nonlocal_.get_ydata())] == pytest.approx(
        3.125
    )
    (title,) = [a for a in ax_spread.artists if isinstance(a, AnchoredOffsetbox)]
    words = title.get_child().get_children()
    assert [w.get_text() for w in words] == ["Local", "and", "non-local", "time"]
    for word, (_, state) in zip(words, signal_share_panels.STRIP_TITLE, strict=True):
        if state is not None:  # a class's name takes its curve's color
            assert word._text.get_color() == signal_share_panels.readable_text_color(
                signal_share_panels.STATE_STYLES[state][1]
            )
    for ax in (ax_spread, ax_share):
        assert ax.get_xlim() == (-2.0, 10.0)
    plt.close(fig)


def test_the_left_out_panel_draws_both_comparisons_on_one_axis(figure02):
    """Panel j: the drawing of the test under the heading; then one axis with
    the fit to the decoded place over 1, the animal's place and 2, another
    event's place, each for no-SWR then SWR events (a dot per animal in the
    group's color, the mean with its interval beside them), the comparisons
    named under the axis, a dashed zero line named "equal fit" and the y
    label; the groups are named above the figure, not in the panel."""
    from continuum_swr_replay.visualization import evidence_drawings

    fig, (ax_drawing, ax) = plt.subplots(1, 2)
    statistics = {
        "animal": gain_statistics(*GAIN_OVER_ANIMAL),
        "other": gain_statistics(*GAIN_OVER_OTHER),
    }
    figure02.draw_left_out_fit(ax_drawing, ax, statistics)
    fig.canvas.draw()
    animals = {"animal": GAIN_OVER_ANIMAL, "other": GAIN_OVER_OTHER}
    colors = heldout_gain_panels.GROUP_COLORS
    for (comparison, group), x in figure02.FIT_X.items():
        values = animals[comparison][list(colors).index(group)]
        dots = dots_at(ax, x)
        np.testing.assert_allclose(sorted(dots.get_offsets()[:, 1]), sorted(values))
        np.testing.assert_allclose(dots.get_facecolors()[0], to_rgba(colors[group]))
        assert np.allclose(means_at(ax, x), np.mean(values))
    assert has_zero_line(ax)
    assert [t.get_text() for t in ax.get_xticklabels()] == list(
        figure02.FIT_GROUPS.values()
    )
    assert "equal fit" in texts(ax)
    assert not {"No SWR", "SWR"} & set(texts(ax))
    assert ax.get_ylabel() == figure02.FIT_YLABEL
    drawn = texts(ax_drawing)
    assert figure02.LEFT_OUT_HEADING in drawn
    assert set(evidence_drawings.LEFT_OUT_TEXTS.values()) <= set(drawn)
    plt.close(fig)


def test_the_decoder_comparison_draws_its_test_and_two_axes(figure02):
    """Panel k: the drawing of the two decoders under the heading; then the
    full minus the SWR-only decoder on two axes, "All immobility time" (inside
    SWRs, outside SWRs) and, on its own scale, "Outside SWRs" (the no-SWR
    held-out events, the other time): dark gray dots spread about each column,
    the mean with its interval beside them, a dashed zero line named "equal
    fit", one y label."""
    from continuum_swr_replay.visualization import evidence_drawings

    fig, (ax_drawing, ax_time, ax_outside) = plt.subplots(1, 3)
    figure02.draw_decoder_need(
        ax_drawing, ax_time, ax_outside, restriction_statistics()
    )
    fig.canvas.draw()
    for ax, columns in (
        (ax_time, ((0.0, INSIDE), (1.0, OUTSIDE))),
        (ax_outside, ((0.0, IN_EVENTS), (1.0, OUTSIDE_EVENTS))),
    ):
        for x, values in columns:
            dots = dots_at(ax, x)
            np.testing.assert_allclose(sorted(dots.get_offsets()[:, 1]), sorted(values))
            assert_spread_about(dots, x)
            np.testing.assert_allclose(
                dots.get_facecolors()[0], to_rgba(heldout_gain_panels.NEUTRAL_DOTS)
            )
            assert np.allclose(means_at(ax, x), np.mean(values))
        assert has_zero_line(ax)
        assert texts(ax) == ["equal fit"]
    assert ax_time.get_ylim()[0] < min(INSIDE)
    assert [t.get_text() for t in ax_time.get_xticklabels()] == [
        "Inside\nSWRs",
        "Outside\nSWRs",
    ]
    assert [t.get_text() for t in ax_outside.get_xticklabels()] == [
        "No-SWR\nevents",
        "Other\ntime",
    ]
    assert (ax_time.get_title(), ax_outside.get_title()) == (
        "All immobility time",
        "Outside SWRs",
    )
    assert ax_time.get_ylabel() == figure02.DECODER_YLABEL
    assert ax_outside.get_ylabel() == ""
    drawn = texts(ax_drawing)
    assert figure02.DECODER_HEADING in drawn
    assert set(evidence_drawings.RESTRICTION_TEXTS.values()) <= set(drawn)
    plt.close(fig)
