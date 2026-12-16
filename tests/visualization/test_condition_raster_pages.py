"""The pages of event rasters by condition (``condition_raster_pages``): the
shades of a progression, a past-event kind with no event, a progression of
another form, and the note's window."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest

from continuum_swr_replay.analysis.replay_models.rate import condition_rasters as cr
from continuum_swr_replay.visualization import condition_raster_pages as crp
from tests.analysis.replay_models.rate.test_condition_rasters import _cohorts


@pytest.fixture(scope="module")
def tables():
    """The hand tables: one past SWR event and no past No SWR event."""
    return cr.join_animals([cr.animal_tables(*_cohorts())])


def test_lightness_of_black_gray_and_white():
    rgb = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [1.0, 1.0, 1.0]])
    np.testing.assert_allclose(crp.lightness(rgb), [0.0, 53.39, 100.0], atol=0.01)


@pytest.mark.parametrize("kind", cr.KINDS)
def test_shades_step_evenly_over_the_lightness(kind):
    dark_first = crp.shades(kind, 4, dark_first=True)
    got = crp.lightness(dark_first)
    # the first of 1024 colors from black to white at or above each step,
    # within one of their steps (under 1 L*)
    steps = np.linspace(*crp.LIGHTNESS, 4)
    assert np.all(got >= steps) and np.all(got - steps < 1.0)
    np.testing.assert_array_equal(
        crp.shades(kind, 4, dark_first=False), dark_first[::-1]
    )


def test_a_kind_with_no_past_event_draws_empty_panels(tables):
    assert set(tables["after_event_references"]["kind"]) == {"SWR"}
    with crp.page_style():
        fig = crp.draw_after_event_page(tables, per_animal=5, seed=0)
    texts = [t.get_text() for t in fig.findobj(plt.Text)]
    # the note's window is the past event's window of the tables
    assert any(f"within {cr.LAG_END_S:g} s before it" in t for t in texts)
    plt.close(fig)


def test_a_progression_of_another_form_is_refused(tables):
    page = cr.condition_pages(tables["visits"])[-3]  # the page after a move
    assert page.darkest == "first"
    object.__setattr__(page, "darkest", "middle")
    with pytest.raises(ValueError, match="darkest is one of"):
        crp.draw_condition_page(tables, page)
