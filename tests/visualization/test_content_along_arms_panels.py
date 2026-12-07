"""Supplementary Figure S3's panels of where the content lies
(``visualization/content_along_arms_panels.py``)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from continuum_swr_replay.visualization import (
    content_along_arms_panels,
)
from tests.support._paper_style import paper_style  # noqa: F401


def test_supp_figure03_draws_the_shares_at_a_remote_and_at_the_own_well():
    """Panel d: per place, each animal's no-SWR and SWR share joined by a line,
    dots in the kinds' colors, and the animals' mean as a bar."""

    index = pd.MultiIndex.from_product(
        [[False, True], ["a", "b", "c"]], names=["is_swr", "animal"]
    )
    shares = pd.DataFrame(
        {
            "remote_well": [0.4, 0.3, 0.5, 0.2, 0.1, 0.3],
            "own_well": [0.1, 0.1, 0.1, 0.05, 0.05, 0.05],
        },
        index=index,
    )
    fig, ax = plt.subplots()
    content_along_arms_panels.draw_well_shares(ax, shares)
    joined = [line for line in ax.lines if len(line.get_xdata()) == 2]
    # three animals and two mean bars, per place
    assert len(joined) == 2 * (3 + 2)
    means = sorted(
        round(float(line.get_ydata()[0]), 6)
        for line in joined
        if line.get_linewidth() == 1.5
    )
    assert means == [5.0, 10.0, 20.0, 40.0]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["remote well", "own well"]
    # with the intervals: one line per place and kind, from low to high
    intervals = pd.DataFrame(
        {"ci_low": 0.1, "ci_high": 0.6},
        index=pd.MultiIndex.from_product(
            [["non_swr", "swr"], ["remote_well", "own_well"]], names=["group", "place"]
        ),
    )
    content_along_arms_panels.draw_well_shares(ax, shares, intervals)
    drawn = [line for line in ax.lines if line.get_gid() == "interval"]
    assert len(drawn) == 4
    np.testing.assert_allclose(drawn[0].get_ydata(), [10.0, 60.0])
    plt.close(fig)


def test_supp_figure03_draws_the_remote_well_share_by_extent():
    """Panel e: per kind a thin line per animal and their mean in bold, over
    the extent classes; a class an animal has no event in leaves a gap."""

    rows = [
        (is_swr, animal, k, 0.1 * (k + 1) + 0.1 * (animal == "b"))
        for is_swr in (False, True)
        for animal in ("a", "b")
        for k in range(5)
        if not (animal == "b" and k == 4)
    ]
    by_extent = pd.DataFrame(
        rows, columns=["is_swr", "animal", "extent_class", "remote_well"]
    ).set_index(["is_swr", "animal", "extent_class"])
    fig, ax = plt.subplots()
    content_along_arms_panels.draw_remote_well_by_extent(ax, by_extent)
    bold = [line for line in ax.lines if line.get_linewidth() == 1.2]
    assert len(bold) == 2 and len(ax.lines) == 2 * (2 + 1)
    np.testing.assert_allclose(bold[0].get_ydata(), [15, 25, 35, 45, 50])
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert labels == ["<10", "10–20", "20–50", "50–100", "≥100"]
    plt.close(fig)
