"""What the two detection-comparison reports share: a detector's label and the
distribution of a column per group."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.detector_comparison.report_inputs import (
    QUANTILES,
    distribution,
    label,
)
from continuum_swr_replay.analysis.detector_comparison.schema import (
    MEMORYLESS,
    MEMORYLESS_CRITERIA,
    STATE_SPACE,
)


def test_a_pending_detectors_label_carries_the_dagger():
    assert label(MEMORYLESS) == f"{MEMORYLESS}†"
    assert label(MEMORYLESS_CRITERIA) == f"{MEMORYLESS_CRITERIA}†"
    assert label(STATE_SPACE) == STATE_SPACE


def per_group_distribution(
    frame: pd.DataFrame, keys: Sequence[str], columns: Sequence[str], count: str
) -> pd.DataFrame:
    """The reference definition, one Python call per group: per ``keys`` group,
    the row count and each column's percentiles."""
    named: dict = {count: (columns[0], "size")}
    for column in columns:
        named[f"{column}_n"] = (column, "count")
        for name, q in QUANTILES.items():
            named[f"{column}_{name}"] = (column, lambda x, q=q: x.quantile(q))
        named[f"{column}_max"] = (column, "max")
    if frame.empty:
        return pd.DataFrame(columns=[*keys, *named])
    return frame.groupby(list(keys)).agg(**named).reset_index()


def row_of(table: pd.DataFrame, **values: object) -> pd.Series:
    """The one row of ``table`` with ``values``."""
    mask = np.ones(len(table), dtype=bool)
    for column, value in values.items():
        mask &= (table[column] == value).to_numpy()
    assert mask.sum() == 1, (values, int(mask.sum()))
    return table[mask].iloc[0]


def test_the_distribution_is_the_per_group_definition():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "g": rng.integers(0, 7, 500).astype(str),
            "x": rng.normal(size=500),
            "y": pd.array(
                np.where(rng.random(500) < 0.2, None, rng.integers(0, 9, 500)),
                dtype="Int64",
            ),
        }
    )
    frame.loc[frame.index[::5], "x"] = np.nan

    fast = distribution(frame, ["g"], ["x", "y"], "n_events")
    slow = per_group_distribution(frame, ["g"], ["x", "y"], "n_events")

    assert list(fast.columns) == list(slow.columns)
    pd.testing.assert_frame_equal(
        fast, slow.astype(fast.dtypes.to_dict()), check_exact=False, rtol=1e-12
    )
    assert list(distribution(frame.iloc[:0], ["g"], ["x"], "n").columns) == list(
        per_group_distribution(frame.iloc[:0], ["g"], ["x"], "n").columns
    )

    # one-element and all-NaN groups, two keys, one of them categorical
    edge = pd.DataFrame(
        {
            "g": ["a", "a", "b", "c", "c"],
            "s": pd.Categorical(
                ["late", "early", "late", "early", "early"],
                categories=["late", "early"],
                ordered=True,
            ),
            "x": [1.0, 2.0, 3.0, np.nan, np.nan],
        }
    )
    fast = distribution(edge, ["g", "s"], ["x"], "n")
    slow = per_group_distribution(
        edge.assign(s=edge.s.astype(str)), ["g", "s"], ["x"], "n"
    )
    assert fast.s.tolist() == ["late", "early", "late", "early"]
    order = ["g", "s"]
    pd.testing.assert_frame_equal(
        fast.assign(s=fast.s.astype(str)).sort_values(order, ignore_index=True),
        slow.sort_values(order, ignore_index=True).astype(
            fast.dtypes.to_dict() | {"s": object}
        ),
        check_exact=False,
        rtol=1e-12,
    )
    lone = row_of(fast, g="b")
    assert (lone.n, lone.x_n, lone.x_median, lone.x_max) == (1, 1, 3.0, 3.0)
    empty = row_of(fast, g="c")
    assert (empty.n, empty.x_n) == (2, 0)
    assert np.isnan(empty.x_median) and np.isnan(empty.x_max)
