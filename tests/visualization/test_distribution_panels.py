"""The cumulative drawer: a thin line per animal and the animals' mean in bold."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from continuum_swr_replay.visualization.distribution_panels import (
    draw_cumulative_by_animal,
)
from continuum_swr_replay.visualization.heldout_gain_panels import GROUP_COLORS


def test_the_lines_are_each_animals_cumulative_percent_and_their_mean():
    rng = np.random.default_rng(0)
    rows = [
        (animal, group, k, k + 1, rng.random())
        for animal in "abc"
        for group in GROUP_COLORS
        for k in range(10)
    ]
    columns = ["animal", "group", "bin_low", "bin_high", "percent"]
    distribution = pd.DataFrame(rows, columns=columns).sample(frac=1, random_state=1)
    fig, ax = plt.subplots()
    draw_cumulative_by_animal(ax, distribution)
    drawn = [line.get_ydata() for line in ax.lines]
    plt.close(fig)
    expected = []
    for group in GROUP_COLORS:
        mine = distribution[distribution["group"] == group]
        within = mine.pivot(index="bin_high", columns="animal", values="percent")
        within = within.cumsum()
        expected += [within[a].to_numpy() for a in "abc"]
        expected.append(within.mean(axis=1).to_numpy())
    assert len(drawn) == len(expected) == 8
    for got, want in zip(drawn, expected, strict=True):
        np.testing.assert_array_equal(got, want)
