"""The events' property panels (``visualization/event_property_panels.py``):
Figure 3a to d's histograms, cumulative speed and state composition."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.visualization import (
    event_property_panels,
)
from continuum_swr_replay.visualization.palettes import EVENT_KINDS
from tests.support._figure03_tables import figure03_events
from tests.support._paper_style import paper_style  # noqa: F401


def _tick_labels(fig, ax):
    """The drawn x tick labels of an axis, left to right, with their extents."""
    fig.draw_without_rendering()
    labels = [
        label
        for label in ax.get_xticklabels()
        if label.get_visible() and label.get_text()
    ]
    labels.sort(key=lambda label: label.get_window_extent().x0)
    return labels


@pytest.mark.parametrize("key", ["duration", "extent", "speed"])
def test_figure03_histogram_tick_labels_do_not_collide(key):
    """At the panel's printed width, no x tick label runs into the next one."""

    fig = plt.figure(figsize=(6.5, 4.3))  # as wide as Figure 3
    ax = fig.add_axes([0.1, 0.6, 0.12, 0.2])  # a row-1 panel's size
    event_property_panels.draw_histogram(ax, figure03_events(), key)
    extents = [label.get_window_extent() for label in _tick_labels(fig, ax)]
    assert len(extents) >= 2
    for left, right in zip(extents[:-1], extents[1:], strict=True):
        assert left.x1 < right.x0
    plt.close(fig)


def test_figure03_histogram_labels_the_ends_that_hold_clipped_events():
    """An end bin that holds the events beyond the axis says so on its tick; an
    end with no such label holds none, and the panel is not drawn if it would."""

    events = figure03_events()
    fig, (ax_duration, ax_speed, ax_extent) = plt.subplots(1, 3)
    event_property_panels.draw_histogram(ax_duration, events, "duration")
    assert _tick_labels(fig, ax_duration)[-1].get_text() == "≥400"
    event_property_panels.draw_histogram(ax_speed, events, "speed")
    assert _tick_labels(fig, ax_speed)[-1].get_text() == "≥1500"

    too_wide = events.assign(spatial_extent_cm=300.0)
    with pytest.raises(ValueError, match="beyond the axis, unmarked"):
        event_property_panels.draw_histogram(ax_extent, too_wide, "extent")
    plt.close(fig)


def test_figure03_histogram_marks_each_animal_s_median():
    """Under each kind's median, one tick per animal at the animal's own median
    (``event_statistics.animal_class_medians``), in the kind's color."""
    from matplotlib.collections import LineCollection
    from matplotlib.colors import to_rgba

    from continuum_swr_replay.analysis.event_properties.event_statistics import (
        animal_class_medians,
    )

    events = figure03_events()
    fig, ax = plt.subplots()
    event_property_panels.draw_histogram(ax, events, "extent")
    expected = animal_class_medians(events, "spatial_extent_cm")
    ticks = [c for c in ax.collections if isinstance(c, LineCollection)]
    assert len(ticks) == 2
    for (_, color), word, drawn in zip(
        EVENT_KINDS.values(), ("non_swr", "swr"), ticks, strict=True
    ):
        x = [segment[0, 0] for segment in drawn.get_segments()]
        np.testing.assert_allclose(x, expected[word])
        np.testing.assert_allclose(drawn.get_colors()[0], to_rgba(color))
    plt.close(fig)


def test_figure03_cumulative_is_the_share_of_events_at_or_below():
    """Panel d's lower axis: each kind's curve is the share of its events at or
    below each speed, so it crosses 50 % at the kind's median and ends short of
    100 % by the share of events beyond the axis; an event without a value
    raises, as in the histogram above it."""

    events = figure03_events(n=2400)
    column, _, _, edges, _ = event_property_panels.HISTOGRAMS["speed"]
    fig, ax = plt.subplots()
    event_property_panels.draw_cumulative(ax, events, "speed")
    curves = [line for line in ax.lines if len(line.get_xdata()) > 2]
    assert len(curves) == 2
    for is_swr, curve in zip(EVENT_KINDS, curves, strict=True):
        speed, share = curve.get_xdata(), curve.get_ydata()
        values = events.loc[events["is_swr"] == is_swr, column].to_numpy()
        assert (np.diff(share) >= 0).all()
        assert share[-1] == pytest.approx(100 * (values <= edges[-1]).mean())
        assert share[-1] < 100  # some events lie beyond the axis
        median = np.median(values)
        assert share[speed <= median][-1] <= 50 <= share[speed >= median][0]
    assert ax.get_xlim() == (edges[0], edges[-1])

    missing = events.assign(
        map_line_fit_speed_cm_s=events[column].where(events.index > 0)
    )
    with pytest.raises(ValueError, match="an event has no value"):
        event_property_panels.draw_cumulative(ax, missing, "speed")
    plt.close(fig)


def test_figure03_histograms_refuse_an_event_without_a_value():
    """A histogram is not drawn from fewer events than the caption counts:
    an event without a value raises."""

    events = figure03_events(n=2400)
    fig, ax = plt.subplots()
    missing = events.assign(
        spatial_extent_cm=events["spatial_extent_cm"].where(events.index > 0)
    )
    with pytest.raises(ValueError, match="an event has no value"):
        event_property_panels.draw_histogram(ax, missing, "extent")
    plt.close(fig)


def test_figure03_histograms_are_the_mean_of_the_animals_distributions():
    """Animal a has one epoch with 9 no-SWR events at 10 ms and 1 at 30 ms;
    animal b one epoch with 1 event at 30 ms. Pooled, 82 % lie in the first
    bin; each animal weighing the same, (90 + 0) / 2 = 45 %."""
    events = pd.DataFrame(
        {
            "animal": ["a"] * 11 + ["b"] * 2,
            "session_date": "d",
            "epoch": "e",
            "is_swr": [False] * 10 + [True] + [False, True],
            "duration": [10.0] * 9 + [30.0, 10.0, 30.0, 30.0],
        }
    )
    percent = event_property_panels._mean_percent(events, "duration", [0.0, 20.0, 40.0])
    assert percent["No SWR"].tolist() == pytest.approx([45.0, 55.0])
    assert percent["SWR"].tolist() == pytest.approx([50.0, 50.0])
