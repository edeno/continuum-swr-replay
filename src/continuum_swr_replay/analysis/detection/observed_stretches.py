"""Where a detector could detect, as the detection runners write it.

``stretch_table`` lays out stretches of samples, ``[start, stop)`` row indices
on a time axis, as one table: ``scope``, and ``start_s`` and ``end_s``, the
times of a stretch's first and last sample. The SWR runner writes its
``swr_observed`` file (scopes ``"stored_band"`` and ``"zugaro"``,
``swr_epoch.observation_table``) and the Carey runner its ``carey_observed``
file (scope ``"carey"``) through it.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from numpy.typing import NDArray

__all__ = ["stretch_table"]


def stretch_table(time: NDArray, stretches: Mapping[str, NDArray]) -> pd.DataFrame:
    """One row per stretch, scope by scope.

    Parameters
    ----------
    time : NDArray, shape (n_time,)
        Sample times in seconds.
    stretches : Mapping of str to NDArray, each shape (n_stretches, 2)
        By scope, in the order the rows are written, the ``[start, stop)``
        row indices of each stretch, as ``gap_free_stretches`` returns them.

    Returns
    -------
    pd.DataFrame
        ``scope``, and ``start_s`` and ``end_s``, the times of a stretch's
        first and last sample.
    """
    rows = [
        (scope, time[start], time[stop - 1])
        for scope, scope_stretches in stretches.items()
        for start, stop in scope_stretches
    ]
    return pd.DataFrame(rows, columns=["scope", "start_s", "end_s"]).astype(
        {"scope": object, "start_s": np.float64, "end_s": np.float64}
    )
