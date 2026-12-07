"""Figure 2i, the non-local time over ripple power
(``visualization/signal_share_panels.py``)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from continuum_swr_replay.analysis.event_properties.event_statistics import (
    animal_signal_shares,
)
from continuum_swr_replay.analysis.event_properties.nonlocal_by_signal import (
    nonlocal_counts,
)
from continuum_swr_replay.data_loaders.epoch_register import analyzed_animals
from continuum_swr_replay.reported.formatting import format_number
from continuum_swr_replay.visualization import (
    signal_share_panels,
)
from tests.support._figure02_tables import figure02_ripple_power_counts, texts
from tests.support._paper_style import paper_style  # noqa: F401


def test_the_ripple_power_panel_writes_the_share_the_events_summary_gives():
    """Panel i: the share of non-local time below the SWR threshold is the
    events summary's value (the animals' mean, the bins beyond the axis
    counted), rounded by the summary's rule; each animal is one line on the
    bottom axis, with the animals' mean."""
    from matplotlib.offsetbox import AnchoredOffsetbox

    from continuum_swr_replay.reported.events.class_structure import (
        nonlocal_power_values,
    )
    from continuum_swr_replay.reported.formatting import formatted

    counts, states = figure02_ripple_power_counts()
    n_animals = len(analyzed_animals())
    fig, (ax_spread, ax_share) = plt.subplots(2, 1, sharex=True)
    signal_share_panels.draw_share_by_power(
        ax_spread,
        ax_share,
        animal_signal_shares(nonlocal_counts(counts, "ripple_power")),
        states,
        percent_text=lambda share: format_number(share, "pctnum"),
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
