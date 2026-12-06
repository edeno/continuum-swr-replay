"""What the inventory comparison's report uses beside its tables.

What ``scripts/detector_comparison/report_inventory_comparison.py`` uses: the
quantile wording and reading a run's tables. Sessions are pooled within an animal by
``analysis.detector_comparison.pooling``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.detector_comparison.pooling import (
    session_names,
)
from continuum_swr_replay.analysis.detector_comparison.schema import typed_table
from continuum_swr_replay.runs.io import ok_table_paths, read_manifest
from continuum_swr_replay.tables.io import read_table
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS_DAY

_SESSION = list(SESSION_COLUMNS_DAY)

QUANTILES: Mapping[str, float] = MappingProxyType(
    {"q10": 0.1, "q25": 0.25, "median": 0.5, "q75": 0.75, "q90": 0.9}
)
QUANTILE_COLUMNS = (
    "Each distribution is given as its count of finite values (_n), its 10th, "
    "25th, 50th, 75th and 90th percentiles and its maximum."
)


def distribution(
    frame: pd.DataFrame, keys: Sequence[str], columns: Sequence[str], count: str
) -> pd.DataFrame:
    """Per ``keys`` group, the row count and each column's percentiles.

    ``count`` is the group's number of rows; for each column, ``<column>_n`` is
    its number of non-missing values, ``<column>_<label>`` its quantile at each
    of :data:`QUANTILES` by pandas' linear rule (missing values left out), and
    ``<column>_max`` its maximum. The quantiles are taken with grouped
    quantiles, with no Python call per group. A categorical key keeps its
    order and only its observed values.
    """
    named = [count, *(f"{c}_{s}" for c in columns for s in ("n", *QUANTILES, "max"))]
    if frame.empty:
        return pd.DataFrame(columns=[*keys, *named])
    values = frame[list(columns)].astype(np.float64)
    grouped = values.groupby([frame[key] for key in keys], observed=True, sort=True)
    quantiles = grouped.quantile(list(QUANTILES.values()))
    present, top = grouped.count(), grouped.max()
    parts: dict[str, pd.Series] = {count: grouped.size()}
    for column in columns:
        parts[f"{column}_n"] = present[column]
        for label, q in QUANTILES.items():
            parts[f"{column}_{label}"] = quantiles[column].xs(q, level=-1)
        parts[f"{column}_max"] = top[column]
    return pd.DataFrame(parts).reset_index()


def read_run(
    run_dir: Path, table_dtypes: Mapping[str, Mapping[str, object]]
) -> tuple[dict, dict[str, pd.DataFrame]]:
    """The run's manifest and every table of its ``ok`` epochs, concatenated.

    The manifest and its ``ok`` epochs' tables are read by
    ``runs.io.read_manifest`` and ``runs.io.ok_table_paths``.

    Parameters
    ----------
    run_dir : Path
    table_dtypes : mapping
        Each table's columns and dtypes, as the runner that wrote the run
        declares them (``run_inventory_comparison.TABLE_DTYPES``, say).

    Returns
    -------
    manifest : dict
    tables : dict of str to DataFrame
        By name, with the runner's columns and dtypes.
    """
    manifest = read_manifest(run_dir)
    tables = {
        name: typed_table(map(read_table, ok_table_paths(run_dir, name)), dtypes)
        for name, dtypes in table_dtypes.items()
    }
    return manifest, tables


def per_session(frame: pd.DataFrame) -> pd.DataFrame:
    """``frame`` with each row's session name after the session columns."""
    return frame.assign(session=session_names(frame))[
        [*_SESSION, "session", *(c for c in frame.columns if c not in _SESSION)]
    ]
