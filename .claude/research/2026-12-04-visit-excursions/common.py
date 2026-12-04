"""Shared helpers for the visit-excursion study (read-only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
PER_EPOCH = OUT / "per_epoch"
TABLES = OUT / "tables"
PLOTS = OUT / "plots"
for _d in (TABLES, PLOTS):
    _d.mkdir(exist_ok=True)
DT = 0.02  # s, the samples' spacing (every 10th 2 ms frame sample)
SPEED_THRESHOLD = 4.0  # cm/s, the project's immobility threshold
DIST_GRID = np.array([10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 70, 80, 100])


def epochs() -> list[str]:
    return sorted(p.name[: -len("_visits.parquet")] for p in PER_EPOCH.glob("*_visits.parquet"))


def meta() -> pd.DataFrame:
    """Epoch -> animal, date, training day, from the long-visit study's visit table."""
    v = pd.read_parquet(OUT / "inputs" / "all_visits.parquet",
                        columns=["epoch_id", "animal", "date", "epoch", "training_day"])
    return v.drop_duplicates("epoch_id").set_index("epoch_id")


def runs(mask: np.ndarray) -> np.ndarray:
    """(n_runs, 2) start/stop indices (stop exclusive) of the True runs of ``mask``."""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return np.c_[np.flatnonzero(d == 1), np.flatnonzero(d == -1)]


def longest_run(mask: np.ndarray) -> int:
    r = runs(mask)
    return int((r[:, 1] - r[:, 0]).max()) if len(r) else 0
