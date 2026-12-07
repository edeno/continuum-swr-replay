"""Fixes to the figure scripts found in the R7a figure run (tasks 26b and 26c).

- Figure 3 panel a's relative-time ticks sit on round steps and each label is
  its tick's exact relative time (task 26c).
- Figure 3 panels c and e draw the events summary's ripple and speed values.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.reported.formatting import format_number
from continuum_swr_replay.visualization import content_along_arms_panels
from continuum_swr_replay.visualization.palettes import EVENT_KINDS

REPO = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------
# Figure 3: what a reader can read off the axes
# ---------------------------------------------------------------------------


def _spider_track():
    """The task's track: a center (9), three patch junctions (6, 7, 8) and six
    wells (0-5), at one epoch's positions (cm); arms 0-5 are the leaf arms, 6-8
    the trunk arms. Returns the graph and its arms in drawing order."""
    import networkx as nx

    positions = {
        0: (177.0, 45.1), 1: (223.7, 122.3), 2: (181.7, 202.5), 3: (87.9, 204.2),
        4: (40.9, 126.5), 5: (86.2, 45.1), 6: (179.6, 98.7), 7: (135.4, 178.0),
        8: (86.5, 99.6), 9: (134.6, 124.8),
    }  # fmt: skip
    arms = {0: (6, 0), 1: (6, 1), 2: (7, 2), 3: (7, 3), 4: (8, 4), 5: (8, 5),
            6: (9, 6), 7: (9, 7), 8: (9, 8)}  # fmt: skip
    graph = nx.Graph()
    for node, position in positions.items():
        graph.add_node(node, pos=position)
    for arm, (first, second) in arms.items():
        graph.add_edge(first, second, edge_id=arm)
    return graph, [arms[arm] for arm in (6, 0, 1, 7, 2, 3, 8, 4, 5)]


def test_figure03_content_track_bands_meet_at_a_junction_without_overlapping(offline):
    """Where three arms meet, each arm's band ends on the lines halfway to its
    neighbors: every point of the track lies in exactly one segment's band, at
    the junctions as along the arms, and no segment is left without a band."""
    from matplotlib.path import Path

    from continuum_swr_replay.visualization import (
        content_along_arms_panels as figure03,
    )

    graph, edge_order = _spider_track()
    values = pd.Series(
        0.0,
        index=pd.MultiIndex.from_product([range(9), range(figure03.N_SEGMENTS)]),
    )
    polygons, shown = figure03.track_bands(graph, edge_order, values)
    assert len(polygons) == len(shown) == 9 * figure03.N_SEGMENTS
    assert all(len(polygon) >= 3 for polygon in polygons)

    half = figure03.ARM_HALF_WIDTH_CM
    rng = np.random.default_rng(0)
    # points around every junction and the center, and over the whole track
    near = np.concatenate(
        [
            np.asarray(graph.nodes[node]["pos"]) + rng.uniform(-25, 25, (2000, 2))
            for node in (6, 7, 8, 9)
        ]
    )
    points = np.concatenate([near, rng.uniform((20, 30), (245, 220), (6000, 2))])
    in_band = np.zeros(len(points), dtype=bool)
    for first, second in edge_order:
        start = np.asarray(graph.nodes[first]["pos"])
        along = np.asarray(graph.nodes[second]["pos"]) - start
        length = np.hypot(*along)
        offset = points - start
        forward = offset @ along / length
        sideways = np.abs(offset @ np.array([-along[1], along[0]]) / length)
        in_band |= (forward >= 0) & (forward <= length) & (sideways <= half)
    n_holding = sum(Path(polygon).contains_points(points) for polygon in polygons)
    assert in_band.sum() > 3000
    assert (n_holding[in_band] == 1).all()
    assert (n_holding[~in_band] == 0).all()


def test_figure03_content_density_tracks_draw_each_kind_against_even(offline):
    """Figure 3e: one track per kind, each segment colored by the kind's density
    against even content, on a scale that saturates and says so at its ends."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    from continuum_swr_replay.visualization import (
        content_along_arms_panels as figure03,
    )

    graph, edge_order = _spider_track()
    index = pd.MultiIndex.from_product(
        [[False, True], range(9), range(figure03.N_SEGMENTS)],
        names=["is_swr", "arm", "segment"],
    )
    against_even = pd.Series(np.linspace(-3, 3, len(index)), index=index)
    against_even[(False, 6, 0)] = -np.inf  # a segment without content
    fig, axes = plt.subplots(1, 2)
    figure03.draw_density_tracks(axes, graph, edge_order, against_even)
    limit = figure03.DENSITY_LIMIT_LOG2
    for ax, (is_swr, (name, _)) in zip(axes, EVENT_KINDS.items(), strict=True):
        assert ax.get_title() == name
        (bands,) = [c for c in ax.collections if isinstance(c, PolyCollection)]
        _, values = figure03.track_bands(graph, edge_order, against_even.loc[is_swr])
        np.testing.assert_allclose(bands.get_array(), np.clip(values, -limit, limit))
        assert np.isfinite(bands.get_array()).all()
    bars = [ax for ax in fig.axes if ax not in list(axes)]
    assert len(bars) == 2
    for bar in bars:
        assert [t.get_text() for t in bar.get_xticklabels()] == ["≤¼×", "even", "≥4×"]
    plt.close(fig)


def test_figure03_content_track_map_names_the_center_a_junction_and_a_well(offline):
    """The profile's axis runs from the center to a junction to a well; the
    track map says where those are. Each name belongs to a node of its sort and
    sits beside it, with no line to it; at the map's printed size no name lies
    over a band or over another name."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.path import Path

    from continuum_swr_replay.visualization import (
        content_along_arms_panels as figure03,
    )
    from continuum_swr_replay.visualization.publication_style import crowded_texts

    graph, edge_order = _spider_track()
    values = pd.Series(
        0.0,
        index=pd.MultiIndex.from_product([range(9), range(figure03.N_SEGMENTS)]),
    )
    polygons, _ = figure03.track_bands(graph, edge_order, values)
    fig = plt.figure(figsize=(6.5, 4.3), layout="none")
    ax = fig.add_axes([0.08, 0.15, 0.17, 0.33])  # one map, at its size in the figure
    ax.add_collection(PolyCollection(polygons))
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.axis("off")
    figure03.label_track(ax, graph)

    named = {text.get_text(): text for text in ax.texts}
    assert sorted(named) == ["center", "junction", "well"]
    position = {node: np.asarray(graph.nodes[node]["pos"]) for node in graph}
    np.testing.assert_allclose(named["center"].xy, position[9])
    assert any(np.allclose(named["junction"].xy, position[n]) for n in (6, 7, 8))
    assert any(np.allclose(named["well"].xy, position[n]) for n in range(6))
    assert all(text.arrow_patch is None for text in named.values())

    fig.draw_without_rendering()
    bands = [Path(ax.transData.transform(polygon)) for polygon in polygons]
    for text in named.values():
        box = text.get_window_extent()
        outline = Path(
            [(box.x0, box.y0), (box.x1, box.y0), (box.x1, box.y1), (box.x0, box.y1)]
        )
        assert not any(outline.intersects_path(band, filled=True) for band in bands)
        # and beside its node: within two band widths of it
        node = ax.transData.transform(text.xy)
        nearest = np.hypot(
            np.clip(node[0], box.x0, box.x1) - node[0],
            np.clip(node[1], box.y0, box.y1) - node[1],
        )
        two_widths = 4 * figure03.ARM_HALF_WIDTH_CM
        assert nearest <= np.hypot(
            *(ax.transData.transform((two_widths, 0)) - ax.transData.transform((0, 0)))
        )
    assert crowded_texts(fig) == []
    plt.close(fig)


def percent_text_of(share):
    return format_number(share, "pctnum")


def test_figure03_content_profiles_carry_the_even_content_line(offline):
    """Figure 3f draws what content spread evenly over the track would give: one
    density across both halves, labeled, and its share at a well beside the two
    kinds' shares."""
    import matplotlib.pyplot as plt

    from continuum_swr_replay.visualization import (
        content_along_arms_panels as figure03,
    )

    index = pd.MultiIndex.from_product(
        [[False, True], ["trunk", "leaf"], range(figure03.N_SEGMENTS)],
        names=["is_swr", "arm_type", "segment"],
    )
    profiles = pd.DataFrame({"density_per_cm": 0.003}, index=index)
    shares = pd.DataFrame({"at_well": [0.5, 0.2]}, index=[False, True])
    even = {
        "density_per_cm": 0.002,
        "at_well_fraction": 0.25,
        "leaf_arm_fraction": 0.4,
        "trunk_arm_fraction": 0.3,
    }
    fig, ax = plt.subplots()
    figure03.draw_profiles(ax, profiles, shares, even, percent_text=percent_text_of)
    # the zones 20 cm from the center, from a patch junction and from a well
    zones = [patch for patch in ax.patches if patch.get_gid() == "zone"]
    spans = [(round(p.get_x(), 6), round(p.get_x() + p.get_width(), 6)) for p in zones]
    assert spans == [(0, 0.3), (0.7, 1.4), (1.6, 2.0)]
    (line,) = [line for line in ax.lines if line.get_gid() == "even"]
    np.testing.assert_allclose(line.get_ydata(), 0.2)  # % per cm
    texts = [text.get_text() for text in ax.texts]
    assert "even" in texts
    assert "even: 25%" in texts
    assert not [line for line in ax.lines if line.get_gid() == "animal"]
    # with each animal's profiles: a thin line per animal, kind and arm type
    animals = pd.concat(
        dict.fromkeys(("a", "b", "c"), profiles), names=["animal"]
    ).reorder_levels(["is_swr", "animal", "arm_type", "segment"])
    figure03.draw_profiles(
        ax, profiles, shares, even, animals, percent_text=percent_text_of
    )
    thin = [line for line in ax.lines if line.get_gid() == "animal"]
    assert len(thin) == 3 * 2 * 2
    np.testing.assert_allclose(thin[0].get_ydata(), 0.3)
    plt.close(fig)


def test_figure03_draws_seven_panels_and_figure04_four(offline):
    """Figure 3 is a to g (what a single event is: its form, a to d, and
    where its content lies, e to g) and Figure 4 a to d (when the events
    occur in a visit): a figure for each respect in which the text compares
    the kinds (the lead, 2026-12-06), and the scripts' letters are the
    question list's."""
    from continuum_swr_replay.reported.questions import FIGURES

    figure03 = offline("scripts.figures.generate_figure03")
    assert "".join(figure03.LETTER_ROWS) == FIGURES["3"].panels == "abcdefg"
    # a and e share the left column; the others are placed by their rows
    assert figure03.LETTER_COLUMNS == ("ae",)
    assert hasattr(figure03, "draw_histogram")
    assert hasattr(figure03, "draw_track_row")
    assert not hasattr(figure03, "read_rate_inputs")
    figure04 = offline("scripts.figures.generate_figure04")
    assert "".join(figure04.LETTER_ROWS) == FIGURES["4"].panels == "abcd"
    assert figure04.LETTER_COLUMNS == ("ac",)
    assert not hasattr(figure04, "draw_histogram")


def _distance() -> pd.DataFrame:
    """``content_distance_distribution`` of the distance test's events."""
    from continuum_swr_replay.analysis.event_properties.event_statistics import (
        content_distance_distribution,
    )
    from tests.analysis.event_properties.test_event_statistics import (
        _distance_events,
    )

    return content_distance_distribution(_distance_events())


def test_the_figure03_distance_panel_draws_the_content_distance_of_each_class(
    offline,
):
    """Figure 3g: for each class, the percent of events within each distance (the bins
    summed), a thin line per animal and their mean in bold, in the class's
    color, on a log x axis; dotted lines at 20 cm and 100 cm; the classes
    named in their colors; a y axis from 0 to 100."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba

    from continuum_swr_replay.visualization import (
        content_along_arms_panels as figure,
    )
    from continuum_swr_replay.visualization import heldout_gain_panels as panels

    distribution = _distance()
    fig, ax = plt.subplots()
    figure.draw_content_distance(ax, distribution)
    n_bins = len(figure.DISTANCE_BIN_EDGES_CM) - 1
    curves = [line for line in ax.lines if len(line.get_xdata()) == n_bins]
    assert len(curves) == 2 * (2 + 1)  # two animals and their mean, per class
    for group, color in panels.GROUP_COLORS.items():
        mine = [c for c in curves if to_rgba(c.get_color()) == to_rgba(color)]
        mean = max(mine, key=lambda c: c.get_linewidth())
        within = (
            distribution[distribution["group"] == group]
            .pivot(index="bin_high", columns="animal", values="percent")
            .cumsum()
        )
        np.testing.assert_allclose(mean.get_xdata(), within.index.to_numpy())
        np.testing.assert_allclose(mean.get_ydata(), within.mean(axis=1).to_numpy())
        assert (np.diff(mean.get_ydata()) >= 0).all()
    assert ax.get_xscale() == "log"
    assert ax.get_ylim() == (0, 100)
    cuts = [line.get_xdata()[0] for line in ax.lines if line.get_linestyle() == ":"]
    assert cuts == [20.0, 100.0]
    assert {"No SWR", "SWR"} <= {t.get_text() for t in ax.texts}
    plt.close(fig)


def test_supp_figure03_draws_how_many_wells_an_event_represents(offline):
    """Panel f: per class (none, one, two or more) a bar per kind at the
    animals' mean, in the kind's color, with a dot per animal."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba

    from continuum_swr_replay.visualization.palettes import EVENT_KINDS

    figure = offline("scripts.figures.generate_supp_figure03")
    index = pd.MultiIndex.from_product(
        [[False, True], ["a", "b"]], names=["is_swr", "animal"]
    )
    shares = pd.DataFrame(
        {
            "none": [0.4, 0.5, 0.6, 0.7],
            "one": [0.5, 0.45, 0.35, 0.28],
            "two or more": [0.1, 0.05, 0.05, 0.02],
        },
        index=index,
    )
    fig, ax = plt.subplots()
    content_along_arms_panels.draw_kind_class_bars(
        ax, shares, *figure.CLASS_PANELS["d"][1:]
    )
    heights = [round(bar.get_height(), 6) for bar in ax.patches]
    assert heights == [45.0, 47.5, 7.5, 65.0, 31.5, 3.5]
    colors = {to_rgba(bar.get_facecolor()) for bar in ax.patches[:3]}
    assert colors == {to_rgba(EVENT_KINDS[False][1])}
    assert sum(len(c.get_offsets()) for c in ax.collections) == 2 * 3 * 2
    assert ax.get_ylim() == (0, 100)
    plt.close(fig)


@pytest.mark.parametrize(
    ("panel", "classes", "groups"),
    [
        (
            "e",
            (
                "own_patch_wells",
                "own_patch_elsewhere",
                "other_patch_wells",
                "other_patch_elsewhere",
            ),
            ["own patch", "other patches"],
        ),
        ("f", ("one", "two", "three"), []),
        (
            "g",
            (
                "starts_near_animal",
                "ends_near_animal",
                "starts_at_remote_well",
                "ends_at_remote_well",
            ),
            ["near the animal", "at a remote well"],
        ),
    ],
)
def test_supp_figure03_class_panels_draw_a_bar_per_class_and_kind(
    offline, panel, classes, groups
):
    """Panels e, f and g: per class a bar per kind at the animals' mean, with a
    dot per animal, the classes named under the axis and, where the classes
    are two groups, the groups named under them."""
    import matplotlib.pyplot as plt

    figure = offline("scripts.figures.generate_supp_figure03")
    index = pd.MultiIndex.from_product(
        [[False, True], ["a", "b"]], names=["is_swr", "animal"]
    )
    values = np.linspace(0.1, 0.4, 4)
    shares = pd.DataFrame(
        {name: values + 0.1 * k for k, name in enumerate(classes)}, index=index
    )
    labels = figure.CLASS_PANELS[panel][1]
    fig, ax = plt.subplots()
    content_along_arms_panels.draw_kind_class_bars(
        ax, shares, *figure.CLASS_PANELS[panel][1:]
    )
    assert [t.get_text() for t in ax.texts] == groups
    assert len(ax.patches) == 2 * len(classes)
    assert ax.patches[0].get_height() == pytest.approx(100 * values[:2].mean())
    assert [t.get_text() for t in ax.get_xticklabels()] == labels
    assert sum(len(c.get_offsets()) for c in ax.collections) == 2 * 2 * len(classes)
    plt.close(fig)
