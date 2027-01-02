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
from tests.support._content_map_events import four_events, strip_columns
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


def _small_map(values, animal, width_cm=content_map_panels.SMALL_MAP_CM):
    fig = plt.figure(figsize=(2, 2))
    ax = fig.add_axes((0.1, 0.1, 0.8, 0.8))
    track = content_map_panels.draw_small_map(ax, values, animal, width_cm)
    return fig, ax, track


def test_a_small_map_draws_the_outline_the_track_and_the_animal():
    """The outline under the track (gray, :data:`OUTLINE_PT` wider each
    side), the track's segments in their values' colors (one per segment,
    clipped to the scale; missing in the colormap's missing color), the
    junctions as draw_track colors them, and the animal's magenta dot where
    asked; cropped to the track."""
    from matplotlib.collections import PatchCollection, PolyCollection
    from matplotlib.colors import to_rgba

    from continuum_swr_replay.analysis.replay_models.content.map_frame import (
        FRAME_NODES,
        ROLES,
    )

    values = np.full((9, 5), np.nan)
    leaf = ROLES.index("leaf_current")
    values[leaf] = [-5.0, -1.0, 0.0, 1.0, 5.0]
    fig, ax, track = _small_map(values, FRAME_NODES["well_current"])
    outline, junction_outline = ax.collections[:2]
    assert isinstance(outline, PolyCollection) and len(outline.get_paths()) == 9
    assert isinstance(junction_outline, PatchCollection)
    assert tuple(outline.get_facecolor()[0]) == to_rgba(content_map_panels.OUTLINE_GRAY)
    assert outline.get_zorder() < track.get_zorder()
    assert len(track.get_paths()) == 9 * 5
    lim = content_map_panels.LIM
    drawn = np.asarray(track.get_array()).reshape(9, 5)
    assert drawn[leaf].tolist() == [-lim, -1.0, 0.0, 1.0, lim]
    assert np.isnan(drawn[0]).all()
    # the outline reaches past the track by OUTLINE_PT on the page
    half = content_map_panels.small_map_half_extent()
    outline_cm = (
        content_map_panels.OUTLINE_PT
        / (content_map_panels.SMALL_MAP_CM / 2.54 * 72)
        * 2
        * half[0]
    )
    leaf_track = track.get_paths()[leaf * 5].vertices
    leaf_outline = outline.get_paths()[leaf].vertices
    track_width = np.hypot(*(leaf_track[0] - leaf_track[3]))
    outline_width = np.hypot(*(leaf_outline[0] - leaf_outline[3]))
    assert track_width == pytest.approx(content_map_panels.TRACK_CM)
    assert outline_width == pytest.approx(track_width + 2 * outline_cm)
    (dot,) = [line for line in ax.lines if line.get_gid() == "animal"]
    assert dot.get_xydata()[0].tolist() == pytest.approx(
        FRAME_NODES["well_current"].tolist()
    )
    assert dot.get_markersize() == content_map_panels.ANIMAL_DOT_PT
    assert to_rgba(dot.get_color()) == to_rgba("magenta")
    assert ax.get_xlim() == pytest.approx((-half[0], half[0]))
    assert ax.get_ylim() == pytest.approx((-half[1], half[1]))
    plt.close(fig)
    fig, ax, _ = _small_map(values, None)
    assert not [line for line in ax.lines if line.get_gid() == "animal"]
    plt.close(fig)


def test_a_small_maps_junctions_are_colored_as_the_pages_are():
    """The junction values are draw_track's: the mean of the ends that meet."""
    values = np.arange(9 * 2, dtype=float).reshape(9, 2) / 10
    xy, ends = content_map_panels._junction_values(values)
    assert ends.tolist() == pytest.approx(
        [
            np.mean([values[0, 0], values[3, 0], values[6, 0]]),
            np.mean([values[0, 1], values[1, 0], values[2, 0]]),
            np.mean([values[3, 1], values[4, 0], values[5, 0]]),
            np.mean([values[6, 1], values[7, 0], values[8, 0]]),
        ]
    )
    fig, ax, _ = _small_map(values, None)
    junctions = ax.collections[-1]
    assert np.asarray(junctions.get_array()).tolist() == pytest.approx(ends.tolist())
    plt.close(fig)


def test_the_strip_draws_its_maps_in_order_by_name():
    """The strip's maps, No SWR over SWR, in the blocks' order, each
    labeled by its page and stored title, its values coarsened to
    :data:`STRIP_SEGMENTS`; the animal's dot at its stored median, none
    where the stored mark is missing; the titles and the headings, a rule
    under each heading over its block's maps; the key, the color bar; the last map's right edge where asked."""
    from continuum_swr_replay.analysis.replay_models.content.map_frame import ROLES

    fig = plt.figure(figsize=(6.81, 3))
    columns = strip_columns()
    axes = content_map_panels.draw_map_strip(
        fig,
        columns,
        top_in=0.8,
        right_in=6.7,
        key_left_in=0.2,
        blocks=content_map_panels.STRIP_BLOCKS,
    )
    key, bar, *maps = axes
    assert key.get_label() == "key" and bar.get_label() == "color bar"
    expected = [
        f"{block.page}|{stored}|{kind}"
        for block in content_map_panels.STRIP_BLOCKS
        for stored, _ in block.columns
        for kind in ("No SWR", "SWR")
    ]
    assert [ax.get_label() for ax in maps] == expected
    assert len(maps) == 16
    leaf = ROLES.index("leaf_current")
    for k, (no_swr, swr) in enumerate(zip(maps[::2], maps[1::2], strict=True)):
        track = no_swr.collections[2]
        drawn = np.asarray(track.get_array()).reshape(9, -1)
        assert drawn.shape[1] == content_map_panels.STRIP_SEGMENTS
        assert drawn[leaf] == pytest.approx(k / 10)
        (dot,) = [line for line in no_swr.lines if line.get_gid() == "animal"]
        assert dot.get_xydata()[0].tolist() == [k, 0.0]
        assert not [line for line in swr.lines if line.get_gid() == "animal"]
        assert no_swr.get_position().y0 > swr.get_position().y1
    right = maps[-1].get_position().x1 * fig.get_figwidth()
    assert right == pytest.approx(6.7)
    texts = [t.get_text() for ax in maps for t in ax.texts]
    for block in content_map_panels.STRIP_BLOCKS:
        assert block.heading in texts
        assert all(title in texts for _, title in block.columns)
    assert [t.get_text() for t in maps[0].texts if t.get_rotation() == 90] == ["No SWR"]
    # a rule under each heading, from its block's first map to its last
    rules = {line.get_gid(): line for line in fig.artists}
    by_block = iter(maps[::2])
    for block in content_map_panels.STRIP_BLOCKS:
        block_maps = [next(by_block) for _ in block.columns]
        x0, x1 = rules[f"{block.page}|rule"].get_xdata()
        assert x0 == pytest.approx(block_maps[0].get_position().x0)
        assert x1 == pytest.approx(block_maps[-1].get_position().x1)
    assert bar.get_xlabel() == content_map_panels.STRIP_BAR_LABEL
    assert [t.get_text() for t in bar.get_xticklabels()] == ["1/8", "1", "8"]
    plt.close(fig)


def test_the_strip_refuses_a_missing_column():
    columns = strip_columns()
    columns.pop(next(iter(columns)))
    fig = plt.figure(figsize=(6.81, 3))
    with pytest.raises(KeyError):
        content_map_panels.draw_map_strip(
            fig,
            columns,
            top_in=0.8,
            right_in=6.7,
            key_left_in=0.2,
            blocks=content_map_panels.STRIP_BLOCKS,
        )
    plt.close(fig)


def test_a_block_of_maps_is_drawn_at_the_size_and_place_asked():
    """A block alone (Figure 5's bands): its columns side by side from the
    left edge asked, No SWR over SWR, each map the width asked; the titles
    and the kinds' names only when given; the key and its color bar beside
    it, at the size asked."""
    block = content_map_panels.STRIP_BLOCKS[-1]
    columns = strip_columns(blocks=(block,))
    fig = plt.figure(figsize=(6.81, 3))
    maps, track = content_map_panels.draw_map_block(
        fig, columns, block, left_in=1.5, top_in=0.8, map_cm=1.0
    )
    assert [ax.get_label() for ax in maps] == [
        f"{block.page}|{stored}|{kind}"
        for stored, _ in block.columns
        for kind in ("No SWR", "SWR")
    ]
    assert not [t for ax in maps for t in ax.texts]
    box = maps[0].get_position()
    assert box.x0 * fig.get_figwidth() == pytest.approx(1.5)
    assert (1 - box.y1) * fig.get_figheight() == pytest.approx(0.8)
    assert box.width * fig.get_figwidth() == pytest.approx(1.0 / 2.54)
    assert maps[2].get_position().x0 > box.x1
    assert maps[1].get_position().y1 < box.y0
    plt.close(fig)

    fig = plt.figure(figsize=(6.81, 3))
    titles = [title for _, title in block.columns]
    maps, track = content_map_panels.draw_map_block(
        fig, columns, block, 1.5, 0.8, titles=titles, kinds_size=6
    )
    assert [t.get_text() for ax in maps[2::2] for t in ax.texts] == titles[1:]
    assert [t.get_text() for t in maps[0].texts] == [titles[0], "No SWR"]
    assert [t.get_text() for t in maps[1].texts] == ["SWR"]
    key, bar = content_map_panels.draw_frame_key(fig, track, 0.3, 0.8, key_cm=1.2)
    assert key.get_label() == "key" and bar.get_label() == "color bar"
    assert key.get_position().width * fig.get_figwidth() == pytest.approx(1.2 / 2.54)
    assert bar.get_position().y1 < key.get_position().y0
    assert bar.get_xlabel() == content_map_panels.STRIP_BAR_LABEL
    assert [t.get_text() for t in bar.get_xticklabels()] == ["1/8", "1", "8"]
    plt.close(fig)


def test_the_strip_draws_other_blocks_with_the_dot_at_the_current_well():
    """Given the recency block (S5s), the strip draws its five columns, No
    SWR over SWR, at the strip's size (``SMALL_MAP_CM``), the key and the color
    bar; the page stores no animal mark, so every map's dot is the frame's
    current well; its width is the block's own."""
    from continuum_swr_replay.analysis.replay_models.content.map_frame import (
        FRAME_NODES,
    )

    block = content_map_panels.RECENCY_BLOCK
    columns = strip_columns(blocks=(block,))
    for _, marks in columns.values():
        marks[:] = np.nan
    fig = plt.figure(figsize=(6.81, 3))
    key, bar, *maps = content_map_panels.draw_map_strip(
        fig, columns, top_in=0.8, right_in=6.7, key_left_in=2.0, blocks=(block,)
    )
    assert [ax.get_label() for ax in maps] == [
        f"recent_visits|{stored}|{kind}"
        for stored, _ in block.columns
        for kind in ("No SWR", "SWR")
    ]
    for ax in maps:
        (dot,) = [line for line in ax.lines if line.get_gid() == "animal"]
        assert dot.get_xydata()[0].tolist() == pytest.approx(
            FRAME_NODES["well_current"].tolist()
        )
    width_in = maps[0].get_position().width * fig.get_figwidth()
    assert width_in == pytest.approx(content_map_panels.SMALL_MAP_CM / 2.54)
    left = maps[0].get_position().x0 * fig.get_figwidth()
    strip_w = content_map_panels.strip_size_cm((block,))[0] / 2.54
    assert left == pytest.approx(6.7 - strip_w)
    texts = [t.get_text() for ax in maps for t in ax.texts]
    assert block.heading in texts
    assert all(title in texts for _, title in block.columns)
    assert bar.get_xlabel() == content_map_panels.STRIP_BAR_LABEL
    plt.close(fig)


def test_the_recency_block_names_the_stored_pages_columns(pages):
    """The block reads the stored page by its columns' titles: each is a
    title of the recency page."""
    page = pages["history"][content_map_panels.RECENCY_BLOCK.page]
    assert isinstance(page, RecencyPage)
    assert [s for s, _ in content_map_panels.RECENCY_BLOCK.columns] == list(page.titles)
