"""The pages of the content maps drawn: each layout, in each frame, and pages
animal by animal, on a tiny set of events, with the kinds in rows and the
columns of its page."""

from __future__ import annotations

import dataclasses

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

from continuum_swr_replay.analysis.replay_models.content.map_values import (
    MapPage,
    RecencyPage,
    content_map_pages,
    frame_note,
)
from continuum_swr_replay.visualization import content_map_panels
from continuum_swr_replay.visualization.content_map_panels import (
    MAP_STYLE,
    X_CM,
    _count_text,
    animal_page_title,
    draw_animal_page,
    draw_page,
)
from tests.support._content_map_events import four_events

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
