"""Hand-made per-unit curve rows of an mPFC series run, for the tests of the
series' summaries and of the tables built from them. No real data."""

from __future__ import annotations

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.replay_models import series_form as sf
from continuum_swr_replay.analysis.replay_models.mpfc import models as mpfc_models
from continuum_swr_replay.analysis.replay_models.mpfc import rows as mr

GRID = np.array([-0.01, 0.0, 0.01])
NOT_KEPT = sf.no_value(sf.FIT_NOT_KEPT, "no finite maximum")
LEFT_OUT = sf.no_value(sf.TERM_LEFT_OUT, "k(E_swr): support")


def curve_rows(
    cells: list[dict], term: str = "k(E_swr)", model: str = "Q-kinds"
) -> pd.DataFrame:
    """A per-cell curve table in ``readings.kernel_curves``' columns: one
    entry per cell with ``animal``, ``day``, ``cell``, and ``estimate`` (one
    per grid point, or None for a cell without a value, then ``why``),
    optionally ``se``, ``low``, ``high``."""
    rows = []
    for c in cells:
        estimate = (
            np.full(GRID.size, np.nan)
            if c.get("estimate") is None
            else np.asarray(c["estimate"], dtype=float)
        )
        se = np.asarray(c.get("se", np.full(GRID.size, 0.1)), dtype=float)
        low = np.asarray(c.get("low", estimate - 2 * se), dtype=float)
        high = np.asarray(c.get("high", estimate + 2 * se), dtype=float)
        why = "" if c.get("estimate") is not None else c["why"]
        for j, lag in enumerate(GRID):
            rows.append(
                {
                    "animal": c["animal"],
                    "session_date": c["day"],
                    "epoch": "",
                    "fit_by": "day",
                    mr.CELL: c["cell"],
                    "kind": mpfc_models.KIND,
                    "model": model,
                    "settings": "s0",
                    "term": term,
                    "event_set": "E_swr",
                    "weight": "",
                    "lag_s": lag,
                    "estimate": estimate[j],
                    "se": np.nan if why else se[j],
                    "low": np.nan if why else low[j],
                    "high": np.nan if why else high[j],
                    "why_no_value": why,
                }
            )
    return pd.DataFrame(rows)


def cell_row(animal, day, cell, level=None, why=NOT_KEPT, **kwargs) -> dict:
    """A cell whose curve is ``level`` plus ten times the lag (None: no value)."""
    estimate = None if level is None else level + 10 * GRID
    return (
        {"animal": animal, "day": day, "cell": cell, "estimate": estimate}
        | ({"why": why} if level is None else {})
        | kwargs
    )
