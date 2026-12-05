"""The lowest and highest of one number over groups (:func:`group_range`).

The across-session coefficient statistics of the older behavior model families
were here; they were retired on 2026-12-05
(``docs/history/2026-12-retired-model-families.md``). :func:`group_range` stays
because the older mPFC summary (``reported/mpfc/population.py``) reads it.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


def group_range(
    values: Mapping[str, float], excluded: Mapping[str, bool] | None = None
) -> dict[str, float | str]:
    """The lowest and highest of one number over groups, and the groups that
    hold them.

    Parameters
    ----------
    values : mapping of str to float
        The number, by group (a population, a rung).
    excluded : mapping of str to bool, optional
        By group, whether to leave it out of the range (a time-course peak on
        the edge of its interval bounds the peak rather than locating it).

    Returns
    -------
    statistics : dict
        ``low`` and ``high``, the lowest and highest over the groups kept;
        ``low_group`` and ``high_group``, the groups that hold them (the first
        in the order of ``values`` when several tie); ``n_excluded``, the groups
        left out.

    Raises
    ------
    ValueError
        If no group is kept, or a kept group's number is missing (the lowest
        and highest would then depend on the order of the groups).
    """
    kept = {
        group: value
        for group, value in values.items()
        if not (excluded and excluded[group])
    }
    if not kept:
        raise ValueError("no group is left to take a range over")
    missing = [group for group, value in kept.items() if np.isnan(value)]
    if missing:
        raise ValueError(f"no number to take a range over for {missing}")
    low, high = min(kept, key=kept.__getitem__), max(kept, key=kept.__getitem__)
    return {
        "low": kept[low],
        "low_group": low,
        "high": kept[high],
        "high_group": high,
        "n_excluded": len(values) - len(kept),
    }
