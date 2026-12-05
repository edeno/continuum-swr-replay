"""The per-bin figure panels leave excluded time out (task 26b, items 2 and 6).

Each panel that summarizes bins draws the same thing on a frame with excluded
time as on the same frame with those rows removed, and something else when the
excluded rows are counted. The frames are ``tests/support/_excluded_time_frames.py``'s.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from continuum_swr_replay.analysis.event_properties import (
    content_occupancy,  # noqa: E402
)
from continuum_swr_replay.visualization import figure_panels  # noqa: E402
from scripts.figures import generate_supp_decoder_validation as supp  # noqa: E402
from tests.support._excluded_time_frames import (  # noqa: E402
    rows_removed,
    two_sessions,
    unfiltered,
)


def _drawn(plot, frame: pd.DataFrame) -> list[np.ndarray]:
    """The bars, histogram bins and lines a panel draws."""
    fig, ax = plt.subplots()
    plot(frame, ax=ax)
    drawn = [
        np.array([p.get_x(), p.get_y(), p.get_width(), p.get_height()])
        for p in ax.patches
    ] + [np.asarray(line.get_ydata(), dtype=float) for line in ax.get_lines()]
    plt.close(fig)
    return drawn


def _same(left: list[np.ndarray], right: list[np.ndarray]) -> bool:
    return len(left) == len(right) and all(
        a.shape == b.shape and np.allclose(a, b, equal_nan=True)
        for a, b in zip(left, right, strict=True)
    )


PANELS = {
    "B2 plot_swr_zscore_by_state": figure_panels.plot_swr_zscore_by_state,
    "B5 plot_state_fractions_by_movement": (
        figure_panels.plot_state_fractions_by_movement
    ),
    "B3 supp panel a": lambda frame, ax: supp.plot_non_local_prob_distribution(
        frame, ax
    ),
}


@pytest.mark.parametrize("name", PANELS)
def test_a_panel_draws_what_it_draws_without_the_excluded_rows(name):
    plot = PANELS[name]
    frame = two_sessions()

    drawn = _drawn(plot, frame)

    assert _same(drawn, _drawn(plot, rows_removed(frame)))
    assert not _same(drawn, _drawn(plot, unfiltered(frame)))


@pytest.mark.parametrize(
    "plot",
    [
        figure_panels.plot_swr_zscore_by_state,
        figure_panels.plot_state_fractions_by_movement,
    ],
)
def test_a_panel_refuses_a_frame_not_read_through_the_source(plot):
    frame = two_sessions().drop(columns="in_excluded_time")

    with pytest.raises(ValueError, match="in_excluded_time"):
        _drawn(plot, frame)


def test_the_immobile_bar_leaves_out_bins_at_the_speed_threshold():
    """Immobile is speed strictly below 4 cm/s, and moving is above it, so a
    bin at exactly 4 cm/s is in neither bar: the panel draws what it draws with
    those rows removed. Bins 950-969 of session ``b`` are immobile and local."""
    frame = two_sessions()
    at_threshold = (
        (frame["animal"] == "b").to_numpy()
        & (np.tile(np.arange(1000), 2) >= 950)
        & (np.tile(np.arange(1000), 2) < 970)
    )
    frame.loc[at_threshold, "head_speed"] = 4.0
    frame.loc[at_threshold, "Local_prob"] = 0.0
    frame.loc[at_threshold, "Non-Local_Continuous_prob"] = 1.0

    drawn = _drawn(figure_panels.plot_state_fractions_by_movement, frame)

    assert _same(
        drawn,
        _drawn(figure_panels.plot_state_fractions_by_movement, frame[~at_threshold]),
    )


STRICT = {
    **PANELS,
    "B8 well positions": lambda frame, ax: content_occupancy.well_positions(frame),
}


@pytest.mark.parametrize("name", STRICT)
def test_a_filter_refuses_a_column_that_is_not_boolean(name):
    """The same check as the quality metrics (``analyzed_time.analyzed_bins``).
    Cast to bool, a None would read as analyzed and a NaN as excluded."""
    frame = two_sessions()
    frame["in_excluded_time"] = frame["in_excluded_time"].astype(object)
    frame.iloc[:10, frame.columns.get_loc("in_excluded_time")] = None

    with pytest.raises(TypeError, match="in_excluded_time"):
        _drawn(STRICT[name], frame)
