"""The pages of the content maps drawn: one page of each layout and one page
animal by animal, on a tiny set of events. Every page of the real maps is
checked against a reference render when the maps are made; here each layout
draws, with the kinds in rows and the columns of its page."""

from __future__ import annotations

import dataclasses

import matplotlib
import matplotlib.pyplot as plt
import pytest

from continuum_swr_replay.analysis.replay_models.content.map_values import (
    content_map_pages,
    frame_note,
)
from continuum_swr_replay.visualization.content_map_panels import (
    MAP_STYLE,
    X_CM,
    animal_page_title,
    draw_animal_page,
    draw_page,
)
from tests.support._content_map_events import four_events

matplotlib.use("Agg")


def _maps(fig) -> int:
    """The axes that hold a map of the track (its frame's limits)."""
    return sum(ax.get_xlim() == (-X_CM, X_CM) for ax in fig.axes)


@pytest.fixture(scope="module")
def pages():
    return {
        page.name: page
        for page in content_map_pages(four_events(), "history", "epochs")
    }


@pytest.mark.parametrize(
    "name", ["since_arrival", "recent_visits", "first_visit", "across_switch"]
)
def test_each_layout_draws_the_kinds_in_rows_and_its_columns(pages, name):
    page = pages[name]
    with plt.rc_context(MAP_STYLE):
        fig = draw_page(page, frame_note("history", "epochs"), n_animals=1)
    try:
        assert _maps(fig) == 3 * len(page.titles)  # No SWR, SWR, SWR over No SWR
        assert any(page.heading in text.get_text() for text in fig.texts)
    finally:
        plt.close(fig)


def test_a_page_animal_by_animal_has_a_column_per_animal_and_their_mean(pages):
    page = pages["since_arrival"]
    assert page.by_animal
    with plt.rc_context(MAP_STYLE):
        fig = draw_animal_page(page, 0, ["a"], frame_note("history", "epochs"))
    try:
        assert _maps(fig) == 3 * 2  # the kinds by (animal a, the mean)
        title = animal_page_title(page, 0)
        assert any(f"{title[1:]}, animal by animal" in t.get_text() for t in fig.texts)
    finally:
        plt.close(fig)


def test_an_unknown_layout_is_refused(pages):
    page = pages["since_arrival"]
    page = dataclasses.replace(page, layout="grid")
    with (
        plt.rc_context(MAP_STYLE),
        pytest.raises(ValueError, match="unknown page layout"),
    ):
        draw_page(page, "", n_animals=1)
    plt.close("all")
