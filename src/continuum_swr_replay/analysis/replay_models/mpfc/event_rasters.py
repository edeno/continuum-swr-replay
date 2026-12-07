"""One mPFC cell's spikes around the events of a set, event by event: what
Figure 7's example rasters draw (``scripts/figures/generate_figure07.py``).

- :func:`event_raster`: for each event of a set, the cell's spikes in each
  2 ms lag cell from -250 to +250 ms around the event's start, and whether
  a row of the cell's fit lies there. Which rows an event reaches is the
  model's one rule, ``design.kernel_pairs`` (the rows of the event's
  epoch whose center is strictly within 250 ms of its start), so a raster
  row shows exactly the spikes a kernel reads. A lag with no row (the
  animal was not at a well, the time was excluded, the epoch is out of the
  fit) is no data, not "no spike".
- :func:`rows_in_cell_fit`: the rows of a day that a cell's fit holds (an
  epoch in which the cell is silent is out of its fit, ``DayFit.silent_epochs``);
  :func:`cell_fit_slices`: each epoch's rows among them.
- :func:`events_reaching_by_epoch`: per epoch, the events of a set that reach
  a row (a cell's count is the sum over the epochs of its fit).
- :func:`lag_rates`: the observed and the model's expected firing rate at
  each 10 ms lag cell of an event set's axis, from the goodness-of-fit
  residual table (``checks``: a row is in the lag cell of its
  NEAREST event of the set, so a row near two events counts once).

- :func:`joined_lag_rates`: the observed rate in bins of neighboring lag
  cells (a peri-event histogram).
- :func:`fitted_lag_rate`: the model's smooth rate around a kind's events, a
  baseline times the kernel's rate change.
- :func:`make_example`: one cell as panel a draws it (:class:`Example`), of
  the two kinds (:data:`EVENT_SETS`, :data:`KERNELS`) or of the three with
  the SWRs without a non-local event (:data:`RIPPLE_SETS`,
  :data:`RIPPLE_KERNELS`); :func:`kinds_reaching_by_epoch`: each kind's
  events reaching a row of a day, per epoch.

Nothing here is fitted.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from continuum_swr_replay.analysis.replay_models.mpfc import design as mpfc_design
from continuum_swr_replay.analysis.replay_models.mpfc import rows as mr
from continuum_swr_replay.analysis.replay_models.mpfc import summaries as mss
from continuum_swr_replay.analysis.replay_models.mpfc.checks import (
    OUT_OF_REACH,
)
from continuum_swr_replay.columns import require_columns
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

__all__ = [
    "DIFFERENCE",
    "EVENT_SETS",
    "HISTOGRAM_CELLS",
    "KERNELS",
    "OUT_OF_REACH",
    "RIPPLE_KERNELS",
    "RIPPLE_ONLY",
    "RIPPLE_SETS",
    "EventRaster",
    "Example",
    "cell_fit_slices",
    "event_raster",
    "events_reaching_by_epoch",
    "fitted_lag_rate",
    "joined_lag_rates",
    "kinds_reaching_by_epoch",
    "lag_rates",
    "make_example",
    "rows_in_cell_fit",
    "silent_epochs",
]

#: How far (a share of a row) the rows' lengths may differ from their median.
_STEP_TOLERANCE = 1e-3


@dataclass(frozen=True)
class EventRaster:
    """One cell's spikes around each event of a set (:func:`event_raster`).

    Attributes
    ----------
    events : pd.DataFrame
        The events that reach at least one row of the cell's fit, in time
        order: the session columns, ``event_id``, the start column and
        ``n_rows`` (the rows it reaches).
    lag_edges : NDArray, shape (n_lags + 1,)
        The lag cells' edges (s), one row's length apart, from
        ``-KERNEL_HALF_WIDTH_S``.
    spikes : NDArray of int, shape (n_events, n_lags)
        The cell's spikes on the row in each lag cell of each event (0 where
        there is no row).
    has_row : NDArray of bool, shape (n_events, n_lags)
        Whether a row of the cell's fit lies in the lag cell.
    n_events_without_rows : int
        The events of the set that reach no row of the cell's fit (not in
        ``events``).
    """

    events: pd.DataFrame
    lag_edges: NDArray
    spikes: NDArray
    has_row: NDArray
    n_events_without_rows: int


def silent_epochs(stored: str) -> list[tuple[str, str, str]]:
    """The epochs a cell is silent in, from the cell table's ``silent_epochs``
    (a JSON object keyed ``"<animal>/<date>/<epoch>"``)."""
    return [tuple(key.split("/")) for key in json.loads(stored or "{}")]


def rows_in_cell_fit(
    rows: pd.DataFrame, silent: list[tuple[str, str, str]]
) -> NDArray[np.bool_]:
    """Whether each row of a day is in a cell's fit: every row but those of
    the epochs the cell is silent in.

    Parameters
    ----------
    rows : pd.DataFrame
        The day's rows (``design.PreparedDay.rows``), with the session
        columns.
    silent : list of tuple
        :func:`silent_epochs`.

    Returns
    -------
    NDArray of bool, shape (n_rows,)
    """
    require_columns(rows, list(SESSION_COLUMNS), "the day's rows")
    keys = pd.MultiIndex.from_frame(rows[list(SESSION_COLUMNS)].astype(str))
    return ~keys.isin(pd.MultiIndex.from_tuples(silent, names=SESSION_COLUMNS))


def cell_fit_slices(
    slices: Mapping[tuple, slice], silent: Iterable[tuple[str, str, str]]
) -> dict[tuple, slice]:
    """Each epoch's rows among the rows of a cell's fit (:func:`rows_in_cell_fit`),
    from each epoch's rows of the day (``design.PreparedDay.slices``):
    the epochs the cell is silent in left out, the others moved up in place
    of them (each epoch's rows lie together, in the day's order).

    Parameters
    ----------
    slices : mapping of tuple to slice
        The day's epochs, in the order of their rows.
    silent : iterable of tuple
        :func:`silent_epochs`.

    Returns
    -------
    dict of tuple to slice
        As ``design.kernel_pairs`` takes them for the rows of the fit.
    """
    silent = set(silent)
    out, start = {}, 0
    for epoch, rows in slices.items():
        if epoch in silent:
            continue
        n = rows.stop - rows.start
        out[epoch] = slice(start, start + n)
        start += n
    return out


def _row_step(rows: pd.DataFrame) -> float:
    """The rows' one length (s)."""
    length = (rows["bin_end_s"] - rows["bin_start_s"]).to_numpy(dtype=float)
    step = float(np.median(length))
    if not np.allclose(length, step, rtol=_STEP_TOLERANCE, atol=0):
        raise ValueError("the rows do not all have one length")
    return step


def event_raster(
    rows: pd.DataFrame,
    counts: NDArray,
    events: pd.DataFrame,
    start_column: str = "event_start_s",
    slices: Mapping[tuple, slice] | None = None,
) -> EventRaster:
    """One cell's spikes around each event of a set, in lag cells of one row.

    Parameters
    ----------
    rows : pd.DataFrame, shape (n_rows, ...)
        The rows of the cell's fit (:func:`rows_in_cell_fit` of the prepared
        day's rows), each epoch's together in time order: the session
        columns, ``bin_start_s`` and ``bin_end_s``, all of one length.
    counts : NDArray, shape (n_rows,)
        The cell's spikes on each row.
    events : pd.DataFrame
        The set's events: the session columns, ``event_id`` and
        ``start_column``.
    start_column : str, optional
    slices : mapping of tuple to slice, optional
        Each epoch's rows of ``rows`` (:func:`cell_fit_slices`), when the
        caller has them (``design.kernel_pairs``); made from ``rows``
        when None. The result is the same.

    Returns
    -------
    EventRaster
        A row of the cell's fit in the reach of an event
        (``design.kernel_pairs``) is put in the lag cell of its center
        less the event's start; the lag cells are one row long, so each holds
        at most one row of an event.

    Raises
    ------
    ValueError
        If ``counts`` does not match ``rows``, the rows have more than one
        length, or two rows of an event fall in one lag cell.
    """
    require_columns(
        rows, [*SESSION_COLUMNS, "bin_start_s", "bin_end_s"], "the cell's rows"
    )
    require_columns(events, [*SESSION_COLUMNS, "event_id", start_column], "the events")
    counts = np.asarray(counts)
    if counts.shape != (len(rows),):
        raise ValueError(f"counts of shape {counts.shape} for {len(rows)} rows")
    rows = rows.reset_index(drop=True)
    step = _row_step(rows)
    half = mr.KERNEL_HALF_WIDTH_S
    n_lags = int(round(2 * half / step))
    edges = -half + step * np.arange(n_lags + 1)
    events = events.sort_values(start_column, kind="stable").reset_index(drop=True)
    starts = events[start_column].to_numpy(dtype=float)
    row, event, lag = mpfc_design.kernel_pairs(rows, events, starts, slices=slices)
    reached = np.bincount(event, minlength=len(events))
    keep = np.flatnonzero(reached > 0)
    place = np.full(len(events), -1)
    place[keep] = np.arange(keep.size)
    cell = np.clip(np.floor((lag + half) / step).astype(int), 0, n_lags - 1)
    spikes = np.zeros((keep.size, n_lags), dtype=np.int64)
    has_row = np.zeros((keep.size, n_lags), dtype=bool)
    if np.any(np.bincount(place[event] * n_lags + cell) > 1):
        raise ValueError("two rows of one event fall in one lag cell")
    has_row[place[event], cell] = True
    spikes[place[event], cell] = counts[row]
    out = events.loc[keep, [*SESSION_COLUMNS, "event_id", start_column]].assign(
        n_rows=reached[keep]
    )
    return EventRaster(
        events=out.reset_index(drop=True),
        lag_edges=edges,
        spikes=spikes,
        has_row=has_row,
        n_events_without_rows=int(len(events) - keep.size),
    )


def events_reaching_by_epoch(
    rows: pd.DataFrame,
    events: pd.DataFrame,
    slices: Mapping[tuple, slice] | None = None,
) -> pd.Series:
    """The events of a set that reach at least one row
    (``design.kernel_pairs``), per epoch.

    Parameters
    ----------
    rows : pd.DataFrame
        A day's rows (session columns, ``bin_start_s``, ``bin_end_s``).
    events : pd.DataFrame
        The set's events (session columns, ``event_start_s``).
    slices : mapping of tuple to slice, optional
        Each epoch's rows (``design.PreparedDay.slices``), when the
        caller has them; their epochs are ``rows``' epochs. Made from
        ``rows`` when None. The result is the same.

    Returns
    -------
    pd.Series of int
        By epoch (a tuple of the session columns), every epoch of ``rows``.
    """
    rows = rows.reset_index(drop=True)
    starts = events["event_start_s"].to_numpy(float)
    _, event, _ = mpfc_design.kernel_pairs(rows, events, starts, slices=slices)
    reached = events.iloc[np.unique(event)]
    if slices is not None:
        epochs = list(slices)
    else:
        epochs = list(
            rows[list(SESSION_COLUMNS)]
            .astype(str)
            .drop_duplicates()
            .itertuples(index=False, name=None)
        )
    counts = reached[list(SESSION_COLUMNS)].astype(str).value_counts()
    return pd.Series({epoch: int(counts.get(epoch, 0)) for epoch in epochs}, dtype=int)


def lag_rates(residuals: pd.DataFrame, event_set: str) -> pd.DataFrame:
    """One cell's observed and expected firing rate at each lag cell of an
    event set's axis.

    Parameters
    ----------
    residuals : pd.DataFrame
        One cell's rows of a checks piece's ``residuals`` table (one model):
        ``axis``, ``state``, ``cell``, ``lo``, ``hi``, ``point``, ``rows``,
        ``seconds``, ``observed``, ``expected``.
    event_set : str
        The set, such as ``"E_swr"``: its axis is ``lag_<event_set>``.

    Returns
    -------
    pd.DataFrame
        One row per lag cell in the reach (the cell of the rows out of reach
        left out), by ``point``: ``lo``, ``hi``, ``point`` (s), ``rows``,
        ``seconds``, ``observed`` and ``expected`` (spikes),
        ``observed_hz`` and ``expected_hz`` (spikes over seconds; NaN with
        no second).

    Raises
    ------
    ValueError
        If the table holds more than one cell's or model's rows of the axis,
        or none.
    """
    axis = residuals[
        (residuals["axis"] == f"lag_{event_set}") & (residuals["state"] == "all")
    ]
    for column in ("cell_id", "model"):
        if column in axis and axis[column].nunique() > 1:
            raise ValueError(f"the residuals of more than one {column}")
    within = axis[axis["cell"] != OUT_OF_REACH]
    if within.empty:
        raise ValueError(f"no lag cell of lag_{event_set} in the residuals")
    seconds = within["seconds"].to_numpy(dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        observed = np.where(seconds > 0, within["observed"] / seconds, np.nan)
        expected = np.where(seconds > 0, within["expected"] / seconds, np.nan)
    columns = ["lo", "hi", "point", "rows", "seconds", "observed", "expected"]
    return (
        within[columns]
        .assign(observed_hz=observed, expected_hz=expected)
        .sort_values("point")
        .reset_index(drop=True)
    )


def fitted_lag_rate(rates: pd.DataFrame, curve: pd.DataFrame) -> pd.DataFrame:
    """The model's smooth firing rate around a kind's events: one baseline
    (Hz) times the fitted kernel's rate change, ``baseline * exp(k(lag))``.

    The baseline is the one level that reproduces the model's expected spikes
    summed over the lag cells: ``sum(expected) / sum(seconds * exp(k(point)))``.
    So the curve's shape is the kernel's alone; everything else the model
    holds (the visit clocks, reward, the well, the epoch's level, the cell's
    own history, which follows its observed spikes) is averaged into the
    baseline over the rows near the events and does not shape the curve.
    The kernel's band is carried the same way (``baseline * exp(low)``,
    ``baseline * exp(high)``); the baseline's own uncertainty is not in it.

    Parameters
    ----------
    rates : pd.DataFrame
        :func:`lag_rates` of one cell and set: ``point`` (s), ``seconds``,
        ``expected`` (the model's expected spikes in the lag cell).
    curve : pd.DataFrame
        The same cell's kernel of that set (``kernel_curves`` rows):
        ``lag_s``, ``estimate``, ``low``, ``high`` (log rate change).

    Returns
    -------
    pd.DataFrame
        By ``point``: ``baseline_hz``, ``fitted_hz``, ``low_hz``, ``high_hz``.

    Raises
    ------
    ValueError
        If the kernel has no value at a lag cell's point.
    """
    at = curve.assign(_ms=np.round(1e3 * curve["lag_s"].to_numpy(float)).astype(int))
    at = at.set_index("_ms")
    rates = rates.sort_values("point").reset_index(drop=True)
    points = np.round(1e3 * rates["point"].to_numpy(float)).astype(int)
    missing = sorted(set(points) - set(at.index))
    if missing:
        raise ValueError(f"no kernel value at the lag cells {missing} ms")
    kernel = at.loc[points]
    seconds = rates["seconds"].to_numpy(float)
    change = np.exp(kernel["estimate"].to_numpy(float))
    baseline = float(rates["expected"].sum() / np.sum(seconds * change))
    return pd.DataFrame(
        {
            "point": rates["point"].to_numpy(float),
            "baseline_hz": baseline,
            "fitted_hz": baseline * change,
            "low_hz": baseline * np.exp(kernel["low"].to_numpy(float)),
            "high_hz": baseline * np.exp(kernel["high"].to_numpy(float)),
        }
    )


def joined_lag_rates(rates: pd.DataFrame, n: int) -> pd.DataFrame:
    """The observed rate in bins of ``n`` neighboring stored lag cells: their
    spikes summed over their seconds (nothing recomputed from spikes).

    Parameters
    ----------
    rates : pd.DataFrame
        :func:`lag_rates` of one cell and set: ``lo``, ``hi``, ``point``,
        ``seconds``, ``observed``.
    n : int
        Lag cells per bin, joined from the first cell; the last bin holds
        the cells left (fewer than ``n`` when their number does not divide).

    Returns
    -------
    pd.DataFrame
        One row per bin: ``lo`` and ``hi`` (s, the first cell's ``lo`` and
        the last's ``hi``), ``n_cells``, ``seconds``, ``observed``,
        ``observed_hz`` (NaN with no second).
    """
    rates = rates.sort_values("point").reset_index(drop=True)
    group = np.arange(len(rates)) // n
    joined = rates.groupby(group).agg(
        lo=("lo", "first"),
        hi=("hi", "last"),
        n_cells=("point", "size"),
        seconds=("seconds", "sum"),
        observed=("observed", "sum"),
    )
    seconds = joined["seconds"].to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        hz = np.where(seconds > 0, joined["observed"] / seconds, np.nan)
    return joined.assign(observed_hz=hz).reset_index(drop=True)


# --- Figure 7's examples ---------------------------------------------------------------

#: The SWRs without a non-local event (``E_lfp_only``): their name among the
#: kinds Figure 7 draws.
RIPPLE_ONLY = "SWR without a non-local event"
#: Each kind's kernel term, and the kinds' difference (``summaries``' terms).
KERNELS = {"No SWR": mss.NO_SWR_KERNEL, "SWR": mss.SWR_KERNEL}
DIFFERENCE = mss.KIND_DIFFERENCE
#: Each kind's event set.
EVENT_SETS = {"No SWR": "E_noswr", "SWR": "E_swr"}
#: The three kinds of the ripple-only examples (model ``joint``): each one's
#: event set and kernel.
RIPPLE_SETS = {**EVENT_SETS, RIPPLE_ONLY: "E_lfp_only"}
RIPPLE_KERNELS = {**KERNELS, RIPPLE_ONLY: mss.LFP_ONLY_KERNEL}
#: Lag cells of the checks (10 ms) joined into one bin of panel a's
#: histogram: 20 ms bins (at 10 ms the low-rate cells' bins hold 0 to 3
#: spikes and swing widely).
HISTOGRAM_CELLS = 2


@dataclass
class Example:
    """One cell as panel a draws it."""

    animal: str
    session_date: str
    cell_id: int
    pattern: str
    n_spikes: int
    rasters: dict[str, EventRaster]
    observed: dict[str, pd.DataFrame]
    rates: dict[str, pd.DataFrame]
    curves: dict[str, pd.DataFrame]


def kinds_reaching_by_epoch(day: mpfc_design.PreparedDay) -> dict[str, pd.Series]:
    """Each kind's events that reach a row of the day, per epoch
    (``event_rasters.events_reaching_by_epoch``)."""
    return {
        kind: events_reaching_by_epoch(day.rows, day.events[s], day.slices)
        for kind, s in RIPPLE_SETS.items()
    }


def make_example(
    day: mpfc_design.PreparedDay,
    row: pd.Series,
    summaries: Mapping[str, pd.DataFrame],
    residuals: pd.DataFrame,
    ripple: bool = False,
) -> Example:
    """One cell's rasters, rates and kernels (:class:`Example`): of the two
    kinds and ``Q-kinds``, or with ``ripple`` of the three kinds and
    ``joint`` (its cells, kernels and checks), one model for every row."""
    cell = int(row["cell_id"])
    sets = RIPPLE_SETS if ripple else EVENT_SETS
    kernels = RIPPLE_KERNELS if ripple else KERNELS
    cells = summaries["joint_cells" if ripple else "cells"]
    info = cells[
        (cells["animal"] == row["animal"])
        & (cells["session_date"] == row["session_date"])
        & (cells["cell_id"] == cell)
    ].iloc[0]
    silent = silent_epochs(info["silent_epochs"])
    if silent:
        keep = rows_in_cell_fit(day.rows, silent)
        rows, counts = day.rows.loc[keep], np.asarray(day.counts)[keep, cell]
    else:  # every row of the day: no copy
        rows, counts = day.rows, np.asarray(day.counts)[:, cell]
    slices = cell_fit_slices(day.slices, silent)
    curves = summaries["joint_kernel_curves" if ripple else "kernel_curves"]
    mine = curves[
        (curves["animal"] == row["animal"])
        & (curves["session_date"] == row["session_date"])
        & (curves["cell_id"] == cell)
    ]
    cell_residuals = residuals[residuals["cell_id"] == cell]
    return Example(
        animal=row["animal"],
        session_date=row["session_date"],
        cell_id=cell,
        pattern=row["pattern"],
        n_spikes=int(info["n_spikes"]),
        rasters={
            kind: event_raster(rows, counts, day.events[s], slices=slices)
            for kind, s in sets.items()
        },
        observed={
            kind: joined_lag_rates(lag_rates(cell_residuals, s), HISTOGRAM_CELLS)
            for kind, s in sets.items()
        },
        rates={
            kind: fitted_lag_rate(
                lag_rates(cell_residuals, s), mine[mine["term"] == kernels[kind]]
            )
            for kind, s in sets.items()
        },
        curves={kind: mine[mine["term"] == t] for kind, t in kernels.items()},
    )
