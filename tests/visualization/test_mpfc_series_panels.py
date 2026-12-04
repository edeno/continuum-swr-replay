"""Figure 6's panels (``mpfc_series_panels``)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.path import Path  # noqa: E402

from continuum_swr_replay.visualization.mpfc_series_panels import (  # noqa: E402
    draw_lag_rates,
)


def test_a_lag_bin_without_data_is_a_gap_not_a_bar_at_zero():
    """The observed rate's histogram leaves a bin with a NaN rate out: its
    steps break into two pieces there, as they do not for a rate of 0."""
    observed = pd.DataFrame(
        {
            "lo": [-0.02, 0.0, 0.02],
            "hi": [0.0, 0.02, 0.04],
            "observed_hz": [2.0, np.nan, 3.0],
        }
    )
    fig, ax = plt.subplots()
    draw_lag_rates(ax, {"SWR": observed}, {})
    for gid in ("SWR|observed", "SWR|bins"):
        (patch,) = [p for p in ax.patches if p.get_gid() == gid]
        codes = patch.get_path().codes
        assert (codes == Path.MOVETO).sum() == 2, gid
    plt.close(fig)
