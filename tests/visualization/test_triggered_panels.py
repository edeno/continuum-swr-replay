"""The panels of signals around event starts
(``visualization/triggered_panels.py``): Supplementary Figure S3's gamma."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from continuum_swr_replay.visualization import (
    triggered_panels,
)
from continuum_swr_replay.visualization.palettes import EVENT_KINDS
from tests.support._paper_style import paper_style  # noqa: F401


def test_the_gamma_panels_draw_each_kind_s_trace_and_the_two_levels():
    """The supplement's gamma panels: per band, each kind's median trace
    around event starts in the kind's color over its quartile band, and the
    band's quiet-rest and running levels as dashed lines."""
    from matplotlib.colors import to_rgba

    time = np.array([-0.002, 0.0, 0.002])
    curves, levels = {}, {}
    for k, (band, _) in enumerate(triggered_panels.SIGNALS):
        curves[f"{band}_z"] = {"time": time}
        for j, kind in enumerate(triggered_panels.WINDOW_KINDS):
            for i, label in enumerate(("q25", "median", "q75")):
                curves[f"{band}_z"][f"{kind}_{label}"] = np.full(3, k + j + 0.1 * i)
        levels[band] = {"rest": -1.0 - k, "running": 3.0 + k}
    levels = pd.DataFrame(levels).T

    fig, axes = plt.subplots(1, 2)
    triggered_panels.draw_gamma(axes, curves, levels)
    assert [ax.get_title() for ax in axes] == [
        "Slow gamma (25–55 Hz)",
        "Fast gamma (65–100 Hz)",
    ]
    for k, ax in enumerate(axes):
        traces = [line for line in ax.lines if len(line.get_xdata()) == 3]
        assert len(traces) == 2 and len(ax.collections) == 2
        for (kind, is_swr), line in zip(
            triggered_panels.WINDOW_KINDS.items(), traces, strict=True
        ):
            band = triggered_panels.SIGNALS[k][0]
            np.testing.assert_allclose(line.get_xdata(), [-2.0, 0.0, 2.0])
            np.testing.assert_allclose(
                line.get_ydata(), curves[f"{band}_z"][f"{kind}_median"]
            )
            assert to_rgba(line.get_color()) == to_rgba(EVENT_KINDS[is_swr][1])
        dashed = sorted(
            line.get_ydata()[0] for line in ax.lines if line.get_linestyle() == "--"
        )
        assert dashed == [-1.0 - k, 3.0 + k]
    plt.close(fig)
