"""Checks of the event-history columns of a rate design, on a generic bin frame.

A history term gives each bin columns for the past events at each lag (a count
or an indicator per lag) and, after a basis, a block of basis columns. These
checks read only such columns of a bin frame; the caller names them:

- :func:`lag_support`: how many event starts each lag's coefficient is estimated
  from if history had no effect.
- :func:`anchor_collinearity`: how nearly one block of columns (the history
  counted from the past events' starts) spans the same space as another (counted
  from their ends).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from continuum_swr_replay.tables.columns import require_columns

__all__ = ["anchor_collinearity", "lag_support"]

#: A singular value below this share of the largest is a direction the block
#: does not span.
RANK_TOLERANCE = 1e-8


def lag_support(
    bins: pd.DataFrame,
    lag_columns: Mapping[str, Sequence[str]],
    *,
    count: str = "count",
    exposure: str = "exposure",
) -> dict[str, np.ndarray]:
    """Expected event starts at each lag of each history block.

    The frame's mean rate (all events over all exposure) times the exposure of
    the bins that have a past event at that lag (a lag value above zero): how
    many starts the lag's coefficient is estimated from if history had no
    effect. When the bins inside an ongoing event are not at risk, a short lag
    from an event's start has almost no support (the event that began then is
    usually still ongoing), and its coefficient is not identified.

    Parameters
    ----------
    bins : pd.DataFrame, shape (n_bins, n_columns)
        The bins of one fit, with the ``count`` and ``exposure`` columns and
        every lag column that ``lag_columns`` names.
    lag_columns : mapping of str to sequence of str
        Block name -> its lag columns, shortest lag first. A block with no
        column gives no entry.
    count, exposure : str
        The names of the event-count and exposure (s) columns.

    Returns
    -------
    dict
        Block name -> shape ``(n_lags,)`` expected starts, for each block with
        at least one column (``n_lags`` is the block's own number of lags).
    """
    named = [c for cols in lag_columns.values() for c in cols]
    require_columns(bins, [count, exposure, *named], "bins (lag support)")
    rate = bins[count].sum() / bins[exposure].sum()
    weights = bins[exposure].to_numpy(dtype=float)
    out = {}
    for name, cols in lag_columns.items():
        if len(cols):
            present = bins[list(cols)].to_numpy() > 0  # (n_bins, n_lags)
            out[name] = rate * (weights @ present)
    return out


def anchor_collinearity(
    bins: pd.DataFrame,
    blocks: Mapping[str, tuple[Sequence[str], Sequence[str]]],
) -> dict[str, float]:
    """How nearly the span of one block of columns contains another's.

    For each pair of blocks: the first canonical correlation between them, over
    the bins with a value other than zero in either block. When every event has
    the same duration, a history counted from the events' ends is the history
    counted from their starts shifted by a fixed lag, so some combination of one
    block nearly reproduces one of the other and the correlation nears 1 (the
    two anchors cannot be told apart); durations that vary lower it. The basis
    columns within one block are correlated by construction, which this
    measure, unlike a VIF over the columns of both blocks, does not count.

    Parameters
    ----------
    bins : pd.DataFrame, shape (n_bins, n_columns)
        The bins of one fit, with every column that ``blocks`` names.
    blocks : mapping of str to (sequence of str, sequence of str)
        Result name -> the columns of the two blocks (for example the
        start-anchored and the end-anchored basis columns of one history term).

    Returns
    -------
    dict
        Result name -> the first canonical correlation, in [0, 1].
    """
    named = [c for pair in blocks.values() for cols in pair for c in cols]
    require_columns(bins, named, "bins (anchor collinearity)")
    out = {}
    for name, (first, second) in blocks.items():
        a, b = (bins[list(cols)].to_numpy(dtype=float) for cols in (first, second))
        rows = (a != 0).any(axis=1) | (b != 0).any(axis=1)
        bases = []
        for x in (a[rows], b[rows]):
            u, s, _ = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
            bases.append(u[:, s > s[0] * RANK_TOLERANCE])
        out[name] = float(np.linalg.svd(bases[0].T @ bases[1], compute_uv=False)[0])
    return out
