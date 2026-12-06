"""The observed cells of the visit clocks, nothing fitted: the cohort's bins
binned into cells of the arrival and leaving clocks and reward states, each
animal's totals and rates in a cell, and the helpers that walk a table of one
row per animal and cell.

The plain tables of both behavior series read them: the rate series' observed
rates (``rate.plain_rates``), the content series' observed shares and
content-weighted rates (``content.plain_shares``,
``content.content_weighted_rates``) and the content series' checks. The
readings of a fit are in ``series_readings``.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from continuum_swr_replay.columns import require_columns

from .series_form import (
    ARRIVAL,
    LEAVING,
    STATES,
    UNIT,
    cell_index,
    observed_cells,
    state_index,
)
from .visit_cohort import EXPOSURE, RESPONSE

__all__ = [
    "AXES",
    "MIN_AT_RISK_S",
    "NO_AT_RISK_TIME_IN_CELL",
    "OBSERVED_STATES",
    "OPEN_ENDED_CELL",
    "animals_without",
    "axis_cells",
    "bin_cells",
    "cell_totals",
    "cells_over_animals",
    "interval_columns",
    "no_rate_reasons",
    "with_rates",
]


def cells_over_animals(
    table: pd.DataFrame,
    keys: Sequence[str],
    first: Sequence[str] = (),
    *,
    sort: bool = False,
    dropna: bool = True,
) -> Iterator[tuple[dict[str, Any], pd.DataFrame]]:
    """Each cell of a table with one row per animal and cell (an observed
    table of a series, before its summary over the animals): the cell's
    ``keys`` and the ``first`` columns' values (its first row's), and its
    rows indexed by ``animal``. The cells are those of
    ``table.groupby(keys)``, ``sort`` and ``dropna`` as there."""
    for key, rows in table.groupby(list(keys), sort=sort, dropna=dropna):
        rows = rows.set_index("animal")
        entry = dict(zip(keys, key, strict=True))
        entry.update({c: rows[c].iloc[0] for c in first})
        yield entry, rows


def interval_columns(
    summary: Mapping[str, float], name: str | None = None
) -> dict[str, float]:
    """A summary's ``estimate``, ``low`` and ``high``
    (``shared_statistics.animal_mean_interval``,
    :func:`.series_readings.as_ratio`) as the columns ``name``, ``name_low``
    and ``name_high``; as ``estimate``, ``low`` and ``high`` without ``name``."""
    parts = ("estimate", "low", "high")
    names = parts if name is None else (name, f"{name}_low", f"{name}_high")
    return {n: summary[p] for n, p in zip(names, parts, strict=True)}


def animals_without(
    animals: Sequence[str], with_value: Sequence[str], noun: str = "value"
) -> dict[str, Any]:
    """The animals of a cell's summary: ``n_animals`` and
    ``n_animals_with_value`` (``animals`` that are in ``with_value``),
    ``n_animals_without_<noun>`` and ``animals_without_<noun>`` (the others,
    sorted and comma-separated). Each table passes its own rule: the animals
    of the whole table or of the cell, and which of them have a value."""
    without = sorted(set(animals) - set(with_value))
    n = len(animals) - len(without)
    return {
        "n_animals": n,
        "n_animals_with_value": n,
        f"n_animals_without_{noun}": len(without),
        f"animals_without_{noun}": ",".join(without),
    }


# --- The observed cells of the visit clocks (nothing fitted) ----------------

#: The fewest at-risk seconds of a reward state in a cell for an animal's
#: observed rate there (the one setting of ``plain_rates.observed_rates``). By default
#: none: any positive at-risk time gives a rate (0 with no event), so the
#: lines run to the arrival and the leaving point (the lead, 2026-12-02); a
#: caller that wants a threshold passes one.
MIN_AT_RISK_S = 0.0


#: The reward states of the observed rates and their columns' state
#: (``series_form.STATES``): rewarded is a rewarded visit from its pump onset
#: on, unrewarded a visit with no reward (an omission); the time of a rewarded
#: visit before its pump onset is its own state, reported and not drawn.
OBSERVED_STATES: dict[str, str] = {
    "rewarded": "rewarded_after_pump",
    "unrewarded": "omission",
    "rewarded before the pump": "rewarded_before_pump",
}


#: Why an animal has no observed rate in the last cell.
OPEN_ENDED_CELL = "open-ended cell"


#: The visit clocks of the observed rates: name -> the clock column of the
#: cohort rows.
AXES: dict[str, str] = {"arrival": ARRIVAL, "leaving": LEAVING}


#: Each place in ``series_form.STATES`` -> its name in :data:`OBSERVED_STATES`.
_STATE_NAMES = {STATES.index(v): k for k, v in OBSERVED_STATES.items()}


#: Why an animal has no observed rate in a cell with no at-risk time.
NO_AT_RISK_TIME_IN_CELL = "no at-risk time"


def _too_little_time(min_at_risk_s: float) -> str:
    return f"fewer than {min_at_risk_s:g} at-risk seconds"


def no_rate_reasons(at_risk: np.ndarray, open_ended: np.ndarray, min_at_risk_s: float):
    """Each cell's reason for no rate (``""`` with a rate): open-ended, no
    at-risk time, or fewer than ``min_at_risk_s`` at-risk seconds."""
    return np.where(
        open_ended,
        OPEN_ENDED_CELL,
        np.where(
            ~(at_risk > 0),
            NO_AT_RISK_TIME_IN_CELL,
            np.where(~(at_risk >= min_at_risk_s), _too_little_time(min_at_risk_s), ""),
        ),
    )


def with_rates(
    table: pd.DataFrame, numerators: Mapping[str, str], min_at_risk_s: float
) -> pd.DataFrame:
    """``table`` (cells with ``at_risk_s`` and ``cell_end_s``), in place,
    with each cell's ``why_no_rate`` (:func:`no_rate_reasons`) and, for each
    rate column of ``numerators`` (rate column -> its numerator column), the
    numerator per at-risk second (NaN without a rate)."""
    at_risk = table["at_risk_s"].to_numpy(dtype=float)
    open_ended = ~np.isfinite(table["cell_end_s"].to_numpy(dtype=float))
    table["why_no_rate"] = no_rate_reasons(at_risk, open_ended, min_at_risk_s)
    has = table["why_no_rate"].to_numpy() == ""
    for column, numerator in numerators.items():
        table[column] = np.divide(
            table[numerator].to_numpy(dtype=float),
            at_risk,
            out=np.full(len(table), np.nan),
            where=has,
        )
    return table


def axis_cells(axis: str) -> tuple[np.ndarray, np.ndarray]:
    """An axis' points and cells (s), those of ``plain_rates.observed_rates``
    (``series_form.observed_cells``: equal cells on a linear axis, the last
    open-ended, its point NaN).

    Parameters
    ----------
    axis : {"arrival", "leaving"}

    Returns
    -------
    points : np.ndarray, shape (n_cells,)
    edges : np.ndarray, shape (n_cells + 1,)
    """
    if axis not in AXES:
        raise ValueError(f"axis must be one of {sorted(AXES)}: {axis!r}")
    return observed_cells(AXES[axis])


def bin_cells(rows: pd.DataFrame, edges: np.ndarray, clock: str) -> pd.DataFrame:
    """One session's cohort rows (bins), each with its cell of ``clock``
    (cell ``j`` is ``[edges[j], edges[j + 1])``) and its reward state (its
    place in ``series_form.STATES``): ``cell``, ``state``, ``visit``,
    ``at_risk_s`` and ``events`` (its counted starts), one row per bin."""
    require_columns(rows, [EXPOSURE, RESPONSE, UNIT, clock], "the cohort rows")
    return pd.DataFrame(
        {
            "cell": cell_index(rows[clock].to_numpy(dtype=float), edges, name=clock),
            "state": state_index(rows),
            "visit": rows[UNIT].to_numpy(),
            "at_risk_s": rows[EXPOSURE].to_numpy(dtype=float),
            "events": rows[RESPONSE].to_numpy(dtype=float),
        }
    )


def cell_totals(
    sessions: list[pd.DataFrame], points: np.ndarray, edges: np.ndarray
) -> pd.DataFrame:
    """An animal's counts in every reward state and cell, summed over its
    sessions' :func:`bin_cells` (a cell with no bin has zeros): ``state``
    (the name in :data:`OBSERVED_STATES`), ``cell``, ``point``,
    ``cell_start_s``, ``cell_end_s``, ``at_risk_s``, ``visits`` (each
    session's visits apart) and ``events``."""
    bins = pd.concat([b.assign(session=i) for i, b in enumerate(sessions)])
    full = pd.MultiIndex.from_product(
        [range(len(STATES)), range(points.size)], names=["state", "cell"]
    )
    at = bins.groupby(["state", "cell"])[["at_risk_s", "events"]].sum()
    at = at.reindex(full, fill_value=0.0)
    visits = (
        bins.groupby(["state", "cell", "session"])["visit"]
        .nunique()
        .groupby(["state", "cell"])
        .sum()
        .reindex(full, fill_value=0)
    )
    cell = full.get_level_values("cell").to_numpy()
    return pd.DataFrame(
        {
            "state": [_STATE_NAMES[k] for k in full.get_level_values("state")],
            "cell": cell,
            "point": points[cell],
            "cell_start_s": edges[cell],
            "cell_end_s": edges[cell + 1],
            "at_risk_s": at["at_risk_s"].to_numpy(),
            "visits": visits.to_numpy(dtype=int),
            "events": at["events"].to_numpy(),
        }
    )
