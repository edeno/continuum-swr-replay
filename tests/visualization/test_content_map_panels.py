"""The pages of the content maps drawn: each layout, in each frame, and pages
animal by animal, on a tiny set of events, with the kinds in rows and the
columns of its page; and the diagram of the two frames, each arm at its
role's place."""

from __future__ import annotations

import dataclasses

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

from continuum_swr_replay.analysis.replay_models.content.map_frame import (
    FRAME_NODES,
    ROLES,
    track_roles,
)
from continuum_swr_replay.analysis.replay_models.content.map_values import (
    MapPage,
    RecencyPage,
    content_map_pages,
    frame_note,
)
from continuum_swr_replay.visualization import content_map_panels
from continuum_swr_replay.visualization.content_map_panels import (
    APART_COLOR,
    MAP_STYLE,
    X_CM,
    _count_text,
    animal_page_title,
    draw_animal_page,
    draw_frame_diagram,
    draw_page,
    draw_track,
    frame_examples,
)
from tests.support._content_map_events import four_events
from tests.support._figure03_tables import spider_track

matplotlib.use("Agg")


def _maps(fig) -> int:
    """The axes that hold a map of the track (its frame's limits)."""
    return sum(ax.get_xlim() == (-X_CM, X_CM) for ax in fig.axes)


def _texts(fig) -> list[str]:
    return [t.get_text() for ax in fig.axes for t in ax.texts] + [
        t.get_text() for t in fig.texts
    ]


@pytest.fixture(scope="module")
def pages():
    return {
        frame: {
            page.name: page
            for page in content_map_pages(four_events(), frame, "epochs")
        }
        for frame in ("history", "strict")
    }


def _draw(page, frame="history", n_animals=1):
    with plt.rc_context(MAP_STYLE):
        return draw_page(page, frame_note(frame, "epochs"), n_animals=n_animals)


def test_a_count_names_its_animals_only_when_fewer_than_all_have_events():
    assert _count_text(np.array([3, 0, 2]), 3) == "5\nevents\n2 animals"
    assert _count_text(np.array([3, 1, 2]), 3) == "6\nevents"
    assert _count_text(np.array([0, 0, 0]), 3) == "0\nevents"
    assert _count_text(np.array([4, 0]), 2, unit="") == "4\n1 animals"


@pytest.mark.parametrize(
    ("frame", "name"),
    [
        ("history", "since_arrival"),
        ("history", "place"),
        ("history", "first_visit"),
        ("history", "across_switch"),
        ("strict", "until_patch_switch_from_beside_well"),
        ("strict", "first_visit_from_beside_well"),
        ("strict", "across_switch"),
    ],
)
def test_each_layout_draws_the_kinds_in_rows_and_its_columns(pages, frame, name):
    page = pages[frame][name]
    fig = _draw(page, frame)
    try:
        assert _maps(fig) == 3 * len(page.titles)  # No SWR, SWR, SWR over No SWR
        assert any(page.heading in text for text in _texts(fig))
        # each kind's events in every column but a contrast's change
        counted = 2 if page.layout == "contrast" else len(page.titles)
        assert sum(t.endswith("events") for t in _texts(fig)) == 2 * counted
    finally:
        plt.close(fig)


def test_a_mean_over_fewer_animals_is_flagged_on_the_page(pages):
    fig = _draw(pages["history"]["all_visits"], n_animals=2)
    try:
        assert "2\nevents\n1 animals" in _texts(fig)
    finally:
        plt.close(fig)


def test_the_recency_page_is_drawn_by_its_own_function(pages, monkeypatch):
    page = pages["history"]["recent_visits"]
    assert isinstance(page, RecencyPage)
    fig = _draw(page)
    try:
        assert _maps(fig) == 3 * len(page.titles)
        # each other leaf arm's count of events, at its well: 2 a visit ago
        texts = _texts(fig)
        assert texts.count("2") == 2 * 5  # two kinds, five arms, first column
        assert texts.count("0") == 2 * 5 * (len(page.titles) - 1)
    finally:
        plt.close(fig)
    calls = []
    monkeypatch.setattr(
        content_map_panels,
        "_draw_recency_page",
        lambda page, note, n_animals: calls.append(page.name),
    )
    draw_page(page, "", n_animals=1)
    assert calls == ["recent_visits"]


@pytest.mark.parametrize(
    ("frame", "name", "column"),
    [
        ("history", "since_arrival", 0),
        ("history", "first_visit", 2),
        ("history", "across_switch", 4),
        ("strict", "across_switch", 0),
    ],
)
def test_a_page_animal_by_animal_has_a_column_per_animal_and_their_mean(
    pages, frame, name, column
):
    page = pages[frame][name]
    assert isinstance(page, MapPage) and page.by_animal
    with plt.rc_context(MAP_STYLE):
        fig = draw_animal_page(page, column, ["a"], frame_note(frame, "epochs"))
    try:
        assert _maps(fig) == 3 * 2  # the kinds by (animal a, the mean)
        title = animal_page_title(page, column)
        assert any(f"{title[1:]}, animal by animal" in t for t in _texts(fig))
        if page.styles[column] == "change":
            assert title.endswith("(events: the smaller set)")
        # the frame's upper patches are named as in the column's half
        upper = page.animal_uppers[column][0]
        assert upper in _texts(fig)
    finally:
        plt.close(fig)


def test_an_unknown_layout_is_refused(pages):
    page = dataclasses.replace(pages["history"]["since_arrival"], layout="grid")
    with (
        plt.rc_context(MAP_STYLE),
        pytest.raises(ValueError, match="unknown page layout"),
    ):
        draw_page(page, "", n_animals=1)
    plt.close("all")


def test_a_roles_first_segment_is_drawn_at_the_arms_inner_end():
    """Content only in segment 0 of 4 of each role: a trunk arm's colored
    segment touches the center (0, 0) and reaches a quarter of the 54 cm to
    its junction; a leaf arm's touches its patch junction (54 cm out) and
    reaches a quarter of the way to its well (95 cm out)."""
    values = np.full((9, 4), np.nan)
    values[:, 0] = np.arange(9)  # each role's own value, to find its segment
    fig, ax = plt.subplots()
    try:
        coll = draw_track(ax, values, plt.get_cmap("viridis"), 0.0, 8.0)
        colored = {
            int(value): segment
            for segment, value in zip(
                coll.get_segments(), coll.get_array(), strict=True
            )
            if np.isfinite(value)
        }
        assert sorted(colored) == list(range(9))
        for r, role in enumerate(ROLES):
            inner, outer = colored[r]
            if role.startswith("trunk"):
                np.testing.assert_allclose(inner, [0, 0], atol=1e-9)
                assert np.hypot(*outer) == pytest.approx(54.0 / 4)
            else:
                assert np.hypot(*inner) == pytest.approx(54.0)
                token = role.split("_")[1]  # current, sibling, left or third
                patch = "current" if token == "sibling" else token
                junction = FRAME_NODES[f"junction_{patch}"]
                np.testing.assert_allclose(inner, junction)
                well = FRAME_NODES[role.replace("leaf", "well")]
                np.testing.assert_allclose(outer, junction + (well - junction) / 4)
    finally:
        plt.close(fig)


def _well_drawn_at(ax, node: str) -> str:
    """The id written nearest the frame's well ``node``."""
    ids = [t for t in ax.texts if t.get_text().isdigit()]
    return min(
        ids, key=lambda t: np.hypot(*(np.array(t.get_position()) - FRAME_NODES[node]))
    ).get_text()


def _diagram(graph):
    with plt.rc_context(MAP_STYLE):
        fig = draw_frame_diagram(graph, "a track")
    return fig, np.array(fig.axes).reshape(3, 3)


def _notes(axes) -> list[list[str]]:
    """The line under each frame, by row: the last text written on its axes."""
    return [[ax.texts[-1].get_text() for ax in row[1:]] for row in axes]


def test_the_diagrams_events_are_one_well_from_each_side_and_its_other_well():
    # around the spider track the wells run 5, 0, 1, 2, 3, 4: patch 3 (wells
    # 4, 5) is next to well 0, patch 2 (wells 2, 3) next to well 1
    _, roles = track_roles(spider_track()[0])
    assert frame_examples(roles) == [(0, 3), (0, 2), (1, 2)]


def test_the_frame_diagram_places_each_arm_by_its_role():
    fig, axes = _diagram(spider_track()[0])
    try:
        assert [ax.texts[-1].get_text() for ax in axes[:, 0]] == [
            "Animal at well 0, just left patch 3\n(the patch next to its current well)",
            "Animal at well 0, just left patch 2\n(the patch next to its other well)",
            "Animal at well 1, just left patch 2\n(the patch next to its current well)",
        ]
        wells = ("well_current", "well_sibling", "well_left_near", "well_left_far",
                 "well_third_near", "well_third_far")  # fmt: skip
        drawn = [
            ["".join(_well_drawn_at(ax, node) for node in wells) for ax in row[1:]]
            for row in axes
        ]
        assert drawn == [
            # patch 3 just left, next to well 0: both frames the same
            ["015423", "015423"],
            # patch 2 just left: at the upper left by history, its near well 2
            # (next to well 1) there; in the strict frame at the upper right
            ["012354", "015423"],
            # at well 1 the other well is 0, patch 2 is next to well 1, and
            # patch 3's near well is 5, next to well 0
            ["102354", "102354"],
        ]
        image, mirror = "the track, rotated", "the track, rotated and mirrored"
        assert _notes(axes) == [
            [image, image],
            ["not an image of the track:\nthe two other patches are exchanged", image],
            [mirror, mirror],
        ]
        # only the frame by history of the second event draws neighbors apart:
        # wells 5 and 0, and wells 1 and 2
        apart = [
            [sum(line.get_color() == APART_COLOR for line in ax.lines) for ax in row]
            for row in axes
        ]
        assert apart == [[0, 0, 0], [0, 2, 0], [0, 0, 0]]
    finally:
        plt.close(fig)


def test_a_mirrored_track_is_drawn_with_the_other_handedness():
    graph = spider_track()[0].copy()
    for node, (x, y) in graph.nodes(data="pos"):
        graph.nodes[node]["pos"] = (-x, y)
    fig, axes = _diagram(graph)
    try:
        image, mirror = "the track, rotated", "the track, rotated and mirrored"
        assert _notes(axes)[0] == [mirror, mirror]
        assert _notes(axes)[2] == [image, image]
    finally:
        plt.close(fig)
