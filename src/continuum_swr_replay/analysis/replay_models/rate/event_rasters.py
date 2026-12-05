"""Event rasters of the rate series' rows: each well visit's events, the way
spike rasters are drawn, and the visits pooled into a density image (the
lead, 2026-12-02: "a raster plot like representation ... to show the real
data"; Mallory et al. 2025 draw replay counts by trial and time this way).
Nothing is modeled.

The rows are the rate series' cohort rows (``visit_cohort.cohort_rows``) of one
event kind: the in-visit bins at risk (15 ms), each with the time since the
visit's first poke-in and until its final poke-out, its reward state and
its counted starts. From them:

- :func:`visit_events`: each visit's length (its bins' time since arrival
  plus time until leaving, the largest), whether it is rewarded, its pump
  onset (the time since arrival of its first bin with ``reward_this_visit``
  1), and each counted start at its bin's clocks (a bin of two starts gives
  two rows);
- :func:`pool_density`: one reward block's visits sorted by length and
  pooled into row-bins of equal numbers of visits, the clock in cells of
  equal width; each pixel the events of a kind starting in the cell over the
  row-bin's visits still at the well at the cell's start, per second;
- :func:`choose_example_session`: the session a single-session raster shows,
  by a stated rule.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.sessions import SessionKey
from continuum_swr_replay.columns import require_columns
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

from ..series_form import ARRIVAL, LEAVING, REWARD, UNIT, VISIT_REWARDED
from .visit_rate import RESPONSE, CohortRows

__all__ = [
    "CLOCKS",
    "DENSITY_CELL_S",
    "DENSITY_ROWS",
    "choose_example_session",
    "pool_density",
    "visit_events",
]

#: The clocks: name -> the column of the event table, and the axis' end (s).
CLOCKS: dict[str, tuple[str, float]] = {
    "arrival": ("since_s", 8.0),
    "leaving": ("until_s", 3.0),
}
#: The density image's cells (s) and row-bins per reward block.
DENSITY_CELL_S, DENSITY_ROWS = 0.25, 200


def visit_events(
    cohort: Mapping[SessionKey, CohortRows],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Each visit and each counted start of one event kind's cohort rows.

    Parameters
    ----------
    cohort : mapping of (animal, session_date, epoch) to CohortRows
        Each session's rows of one event kind.

    Returns
    -------
    visits : pd.DataFrame
        One row per visit: ``animal``, ``session_date``, ``epoch``,
        ``visit``, ``length_s``, ``rewarded`` (bool), ``pump_s`` (NaN on an
        unrewarded visit or one with no bin after its pump onset).
    events : pd.DataFrame
        One row per counted start: the session's keys, ``visit``, ``kind``,
        ``since_s`` and ``until_s`` (its bin's clocks).
    """
    visits, events = [], []
    for key, rows in cohort.items():
        bins = rows.rows
        require_columns(
            bins, [UNIT, ARRIVAL, LEAVING, REWARD, VISIT_REWARDED, RESPONSE],
            "the cohort rows",
        )  # fmt: skip
        fields = dict(zip(SESSION_COLUMNS, key, strict=True))
        visit = bins[UNIT].to_numpy()
        length = (bins[ARRIVAL] + bins[LEAVING]).groupby(visit).max()
        rewarded = bins[VISIT_REWARDED].groupby(visit).max() == 1
        pump = (
            bins.loc[bins[REWARD] == 1, ARRIVAL].groupby(visit[bins[REWARD] == 1]).min()
        )
        visits.append(
            pd.DataFrame(
                {
                    **fields,
                    "visit": length.index.to_numpy(),
                    "length_s": length.to_numpy(dtype=float),
                    "rewarded": rewarded.reindex(length.index).to_numpy(dtype=bool),
                    "pump_s": pump.reindex(length.index).to_numpy(dtype=float),
                }
            )
        )
        count = bins[RESPONSE].to_numpy(dtype=int)
        at = np.repeat(np.arange(len(bins)), count)
        events.append(
            pd.DataFrame(
                {
                    **fields,
                    "visit": visit[at],
                    "kind": rows.kind,
                    "since_s": bins[ARRIVAL].to_numpy(dtype=float)[at],
                    "until_s": bins[LEAVING].to_numpy(dtype=float)[at],
                }
            )
        )
    return pd.concat(visits, ignore_index=True), pd.concat(events, ignore_index=True)


def pool_density(
    visits: pd.DataFrame,
    events: pd.DataFrame,
    clock: str,
    *,
    n_rows: int = DENSITY_ROWS,
    width: float = DENSITY_CELL_S,
) -> pd.DataFrame:
    """The density image of each reward block and kind.

    Each block's visits (rewarded, unrewarded), sorted by length (ties by
    their keys), are split into ``n_rows`` row-bins of equal numbers of
    visits (``numpy.array_split``: they differ by one at most); the clock is
    in cells of ``width`` from 0 to its end (:data:`CLOCKS`). A pixel (row-
    bin, cell): the starts of the kind in the cell in the row-bin's visits,
    over the visits still at the well at the cell's start (length beyond the
    cell's start), over ``width``: events per second per visit at risk; NaN
    where no visit of the row-bin is at risk.

    Parameters
    ----------
    visits, events : pd.DataFrame
        :func:`visit_events`' tables (every animal's, one row per visit).
    clock : {"arrival", "leaving"}
    n_rows, width : int, float

    Returns
    -------
    pd.DataFrame
        One row per kind, block, row-bin and cell: ``clock``, ``kind``,
        ``rewarded``, ``row_bin``, ``n_visits`` (in the row-bin),
        ``mean_length_s`` (its visits' mean length: the leaving edge),
        ``cell``, ``cell_start_s``, ``cell_end_s``, ``at_risk`` (visits),
        ``events`` and ``rate`` (NaN with none at risk).
    """
    column, end = CLOCKS[clock]
    edges = np.arange(round(end / width) + 1) * width
    keys = [*SESSION_COLUMNS, "visit"]
    out = []
    for kind, mine in events.groupby("kind", sort=True):
        times = mine.groupby(keys)[column].apply(np.asarray)
        for rewarded in (True, False):
            block = visits[visits["rewarded"] == rewarded].sort_values(
                ["length_s", *keys], kind="stable"
            )
            index = block.set_index(keys).index
            for r, group in enumerate(np.array_split(np.arange(len(block)), n_rows)):
                if not group.size:
                    continue
                length = block["length_s"].to_numpy()[group]
                at_risk = (length[:, None] > edges[None, :-1]).sum(axis=0)
                held = [times[k] for k in index[group] if k in times.index]
                counts = np.histogram(
                    np.concatenate(held) if held else np.zeros(0), edges
                )[0]
                out.append(
                    pd.DataFrame(
                        {
                            "clock": clock,
                            "kind": kind,
                            "rewarded": rewarded,
                            "row_bin": r,
                            "n_visits": group.size,
                            "mean_length_s": float(length.mean()),
                            "cell": np.arange(edges.size - 1),
                            "cell_start_s": edges[:-1],
                            "cell_end_s": edges[1:],
                            "at_risk": at_risk,
                            "events": counts,
                            "rate": np.where(
                                at_risk > 0,
                                counts / np.maximum(at_risk, 1) / width,
                                np.nan,
                            ),
                        }
                    )
                )
    return pd.concat(out, ignore_index=True)


def choose_example_session(visits: pd.DataFrame, events: pd.DataFrame) -> tuple:
    """The session of a single-session raster: the middle animal (the one
    whose number of visits is the median of the animals': with an even
    number, the upper middle), then its session nearest that animal's
    medians, the smallest sum over the numbers of visits and of starts of
    each kind of ``|n - median| / median`` (ties: the first in key order).

    Returns
    -------
    tuple
        ``(animal, session_date, epoch)``.
    """
    per_session = (
        visits.groupby(list(SESSION_COLUMNS)).size().rename("visits").to_frame()
    )
    for kind, mine in events.groupby("kind"):
        per_session[kind] = mine.groupby(list(SESSION_COLUMNS)).size()
    per_session = per_session.fillna(0).reset_index()
    per_animal = (
        per_session.groupby("animal")["visits"].sum().sort_values(kind="stable")
    )
    animal = per_animal.index[len(per_animal) // 2]
    mine = per_session[per_session["animal"] == animal].sort_values(
        list(SESSION_COLUMNS)
    )
    columns = [c for c in mine.columns if c not in SESSION_COLUMNS]
    score = sum((mine[c] - mine[c].median()).abs() / mine[c].median() for c in columns)
    best = mine.loc[score.idxmin()]
    return tuple(best[k] for k in SESSION_COLUMNS)
