"""Observed firing around the events, with nothing fitted: the model-free
companion of the mPFC series' kernels.

The rate series shows its curves beside the observed rates
(``rate.plain_rates``) and the content series beside the observed shares
(``content.plain_shares``, the pattern here; the families do not import each
other). This module gives, per cell of a day and event set
(``mpfc_rows.EVENT_SETS``), on the rows the models use (``mpfc_rows.DayRows``:
inside a well visit, in a stop, outside the reach of excluded time):

**The observed rate around the events** (:func:`peri_event_rates`): at each
lag cell of the kernel's reading grid (``mpfc_series.KERNEL_GRID_S``, each
point the middle of its cell, the outer cells to +/-250 ms), the cell's
spikes over the seconds of the rows at that lag from an event's start (the
row's center less the start, as the kernel measures it; ``E_swr@lfp`` at its
ripple start), over the events of the set; a row near several events is
counted at each. Each lag holds the events with a row there, the (row, event)
pairs, the seconds and the spikes. An event reaches the rows of its epoch
within the half-width, rows of another visit among them (the kernel's reach).

**The same around matched control windows** (:func:`matched_windows`): one
window per event, of the event's duration (end less start), placed at a
row's left edge in the event's own visit so that the window lies within one
piece of the visit's rows (a run of consecutive rows: in a stop, outside the
reach of excluded time), and so that it overlaps no event of any set and no
kernel window of one (each event's ``[start - 250 ms, max(end, start + 250
ms)]``, with ``E_swr@lfp``'s ripple start as a start too). The onset is drawn
uniformly over the legal row edges with a stream keyed by the seed, the day,
the set, the epoch and the event's id, so an event's window does not depend
on the order or the number of the other events drawn. An event with no legal
window is counted and listed with its reason (:data:`NO_WINDOW_REASONS`). The
control's rate is read around each window's start as around an event's.

What differs from the older rule (``analysis.pfc.matched_control``):

- the window lies in the event's VISIT, inside one piece of the series' rows,
  not in the contiguous run of the older fit mask that holds the event's
  onset;
- it keeps clear of every event's span and of its kernel window (250 ms each
  side of its start), not only of the events' spans;
- each event's draw is its own seeded stream; two events may draw the same
  onset (the older rule matched the events jointly to distinct onset bins
  over 50 attempts, with one seed per session);
- the window must end by its piece's last row's right edge (the older rule:
  by the last sample's time);
- windows are drawn for every event set, not for the non-local events only.

The reading (:func:`plain_differences`): per cell, set, reward state and lag,
the event rate less the control rate and the log ratio of the two, on all the
events and on the matchable events (those with a window) both, the controls
always on their windows. The band is +/- 1.96 standard errors from the
counts, assuming the spikes at a lag on each side are a Poisson count given
its seconds, the two sides independent: ``se(difference) = sqrt(S_e / T_e^2 +
S_c / T_c^2)``, ``se(log ratio) = sqrt(1 / S_e + 1 / S_c)``. A row counted at
several events, and a response that differs between events, make the counts
more variable than that, so the band is narrow where events crowd or the
response varies. No lag is dropped for few events: each has its counts.
:func:`plain_curves` makes it a curve table of cells for
``mpfc_series_statistics`` (cell -> day -> animal).

**Split by reward state**: each event's state (``series_form.STATES``) is
that of the row of its visit nearest its start (by the row's center); the
two kinds are the sets ``E_swr`` and ``E_noswr`` themselves.

**Theta-phase modulation** (:func:`theta_phase_modulation`): per cell of a
day and epoch, the theta-phase modulation of its spikes during running, by
the older analysis' own computation (``analysis.pfc.fit.test_theta_modulation``,
as ``analysis.pfc.session.process_neuron`` calls it), keyed by the cell's day
identity.

Choices that set what a number means (each the simplest reading; the
alternative named):

- a control window keeps clear of every event's kernel window around its
  START, but the rows read around the control's start can reach rows within
  an event's kernel window at long lags (alternative: the control's own
  +/-250 ms clear of every event too, which few dense visits allow);
- an event's reward state is that of its visit's row nearest its start
  (alternative: the state at the start from the visit's pump time);
- theta-phase modulation is computed per epoch, as the older analysis does
  (alternative: one fit per cell over the day's epochs).
"""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import norm

from continuum_swr_replay.analysis.pfc.design import build_theta_design
from continuum_swr_replay.analysis.pfc.fit import (
    test_theta_modulation as _theta_modulation,
)
from continuum_swr_replay.intervals import get_spikecount_per_time_bin, interval_mask
from continuum_swr_replay.parameters import DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

from .. import series_form as sf
from . import mpfc_rows as mr
from . import mpfc_series as ms

__all__ = [
    "MatchedWindows",
    "NO_WINDOW_REASONS",
    "OBSERVED",
    "event_states",
    "matched_windows",
    "peri_event_rates",
    "plain_curves",
    "plain_differences",
    "theta_phase_modulation",
]

#: The ``model`` label of the observed tables (nothing fitted).
OBSERVED = "observed"

#: Why an event has no matched window: no start (an ``E_swr@lfp`` event
#: without a matched ripple start), no row in its visit, no legal onset.
NO_WINDOW_REASONS: tuple[str, ...] = (
    "no start",
    "no row in the event's visit",
    "no legal onset in the event's visit",
)

_Z = float(norm.ppf(0.975))


def _day(rows: pd.DataFrame) -> tuple[str, str]:
    days = rows[["animal", "session_date"]].astype(str).drop_duplicates()
    if len(days) != 1:
        raise ValueError(f"the rows of one recording day, not {len(days)}")
    return tuple(days.iloc[0])


def _epochs(rows: pd.DataFrame) -> tuple[list[tuple], np.ndarray]:
    codes, uniques = pd.factorize(
        pd.MultiIndex.from_frame(rows[list(SESSION_COLUMNS)].astype(str))
    )
    return [tuple(u) for u in uniques], codes.astype(np.int64)


def _event_epochs(events: pd.DataFrame, sessions: list[tuple]) -> np.ndarray:
    keys = events[list(SESSION_COLUMNS)].astype(str).itertuples(index=False)
    return np.array(
        [sessions.index(tuple(k)) if tuple(k) in sessions else -1 for k in keys],
        dtype=np.int64,
    )


def _start(event_set: str) -> str:
    return ms.KernelTerm(event_set).start_column


# --- Matched windows ---------------------------------------------------------------


class MatchedWindows(NamedTuple):
    """The matched control windows of a day (:func:`matched_windows`).

    Attributes
    ----------
    windows : pd.DataFrame
        One row per event of every set: the session columns, ``event_set``,
        ``event_id``, ``event_start_s`` (the set's start: ``lfp_start_s`` for
        ``E_swr@lfp``), ``duration_s``, ``well_visit_id``, ``n_legal_onsets``,
        ``window_start_s``, ``window_end_s`` (NaN without a window) and
        ``why_no_window`` (empty, or one of :data:`NO_WINDOW_REASONS`).
    counts : pd.DataFrame
        One row per set: ``n_events``, ``n_with_window``, and the events
        without one for each reason (``n_<reason with underscores>``), and
        ``share_without_window``.
    """

    windows: pd.DataFrame
    counts: pd.DataFrame


def _occupied(day: mr.DayRows, half_width_s: float) -> dict[int, np.ndarray]:
    """Each epoch's time no control window may overlap: every event's span
    and kernel window, merged, shape ``(n_intervals, 2)`` per epoch."""
    sessions, _ = _epochs(day.rows)
    starts: list[np.ndarray] = []
    ends: list[np.ndarray] = []
    epochs: list[np.ndarray] = []
    for event_set, events in day.events.items():
        if not len(events):
            continue
        epoch = _event_epochs(events, sessions)
        end = events["event_end_s"].to_numpy(dtype=float)
        for column in {"event_start_s", _start(event_set)}:
            s = events[column].to_numpy(dtype=float)
            ok = np.isfinite(s)
            starts.append(s[ok] - half_width_s)
            ends.append(
                np.maximum(np.where(np.isfinite(end), end, s), s + half_width_s)[ok]
            )
            epochs.append(epoch[ok])
    out = {}
    if not starts:
        return out
    s, e, ep = map(np.concatenate, (starts, ends, epochs))
    for k in np.unique(ep):
        mine = ep == k
        order = np.argsort(s[mine], kind="stable")
        a, b = s[mine][order], e[mine][order]
        merged = []
        lo, hi = a[0], b[0]
        for x, y in zip(a[1:], b[1:], strict=True):
            if x <= hi:
                hi = max(hi, y)
            else:
                merged.append((lo, hi))
                lo, hi = x, y
        merged.append((lo, hi))
        out[int(k)] = np.asarray(merged, dtype=float)
    return out


def _rng(seed: int, day: tuple[str, str], event_set: str, epoch: str, event: object):
    parts = "/".join((*day, event_set, epoch, str(event)))
    return np.random.default_rng([int(seed), zlib.crc32(parts.encode())])


def matched_windows(
    day: mr.DayRows,
    *,
    seed: int,
    sets: Sequence[str] | None = None,
    half_width_s: float = ms.KERNEL_HALF_WIDTH_S,
) -> MatchedWindows:
    """One control window per event of each set, in the event's visit (module
    docstring).

    Parameters
    ----------
    day : mpfc_rows.DayRows
        The rows (each epoch's together, in time order), and the event sets.
    seed : int
        The draws' seed; an event's draw is keyed by the seed, the day, the
        set, the epoch and the event's id.
    sets : sequence of str, optional
        The sets drawn for (every set of the day by default). Every set's
        events are kept clear of in any case.
    half_width_s : float
        The kernel's half-width (s).

    Returns
    -------
    MatchedWindows
    """
    rows = day.rows
    key = _day(rows)
    sessions, epoch_of_row = _epochs(rows)
    start_s = rows["bin_start_s"].to_numpy(dtype=float)
    end_s = rows["bin_end_s"].to_numpy(dtype=float)
    visit = rows[sf.UNIT].to_numpy(dtype=np.int64)
    bins = rows["bin"].to_numpy(dtype=np.int64)
    new = np.ones(len(rows), dtype=bool)
    new[1:] = (
        (epoch_of_row[1:] != epoch_of_row[:-1])
        | (visit[1:] != visit[:-1])
        | (bins[1:] != bins[:-1] + 1)
    )
    piece = np.cumsum(new) - 1
    piece_end = end_s[np.r_[np.flatnonzero(new)[1:] - 1, len(rows) - 1]][piece]
    occupied = _occupied(day, half_width_s)
    by_visit = (
        pd.Series(np.arange(len(rows)))
        .groupby([epoch_of_row, visit])
        .apply(lambda s: s.to_numpy())
        .to_dict()
    )
    out, counts = [], []
    for event_set in sets if sets is not None else list(day.events):
        events = day.events[event_set]
        column = _start(event_set)
        start = events[column].to_numpy(dtype=float)
        duration = (events["event_end_s"] - events["event_start_s"]).to_numpy(
            dtype=float
        )
        epoch = _event_epochs(events, sessions)
        ev_visit = events[sf.UNIT].to_numpy(dtype=float)
        reasons = []
        for e in range(len(events)):
            label = "/".join(sessions[epoch[e]]) if epoch[e] >= 0 else ""
            entry = {
                **dict(
                    zip(
                        SESSION_COLUMNS,
                        events.iloc[e][list(SESSION_COLUMNS)],
                        strict=True,
                    )
                ),
                "event_set": event_set,
                "event_id": events["event_id"].iloc[e],
                "event_start_s": start[e],
                "duration_s": duration[e],
                sf.UNIT: ev_visit[e],
                "n_legal_onsets": 0,
                "window_start_s": np.nan,
                "window_end_s": np.nan,
                "why_no_window": "",
            }
            mine = by_visit.get((int(epoch[e]), int(ev_visit[e])))
            if not np.isfinite(start[e]):
                entry["why_no_window"] = NO_WINDOW_REASONS[0]
            elif mine is None or epoch[e] < 0:
                entry["why_no_window"] = NO_WINDOW_REASONS[1]
            else:
                t = start_s[mine]
                legal = t + duration[e] <= piece_end[mine] + 1e-9
                busy = occupied.get(int(epoch[e]))
                if busy is not None and len(busy):
                    # the last occupied interval starting before each window's end
                    j = np.searchsorted(busy[:, 0], t + duration[e], side="left") - 1
                    hit = (j >= 0) & (busy[np.maximum(j, 0), 1] > t)
                    legal &= ~hit
                candidates = t[legal]
                entry["n_legal_onsets"] = int(candidates.size)
                if candidates.size:
                    rng = _rng(seed, key, event_set, label, entry["event_id"])
                    onset = float(candidates[rng.integers(candidates.size)])
                    entry["window_start_s"] = onset
                    entry["window_end_s"] = onset + duration[e]
                else:
                    entry["why_no_window"] = NO_WINDOW_REASONS[2]
            reasons.append(entry["why_no_window"])
            out.append(entry)
        n = len(events)
        count = {
            "event_set": event_set,
            "n_events": n,
            "n_with_window": reasons.count(""),
            **{
                f"n_{r.replace(' ', '_').replace(chr(39), '')}": reasons.count(r)
                for r in NO_WINDOW_REASONS
            },
        }
        count["share_without_window"] = (
            (n - count["n_with_window"]) / n if n else np.nan
        )
        counts.append(count)
    return MatchedWindows(pd.DataFrame(out), pd.DataFrame(counts))


# --- The rates around events ---------------------------------------------------------


def _lag_cells() -> tuple[np.ndarray, np.ndarray]:
    points = ms.KERNEL_GRID_S
    h = ms.KERNEL_HALF_WIDTH_S
    return points, np.concatenate([[-h], (points[:-1] + points[1:]) / 2, [h]])


def _pairs(
    rows: pd.DataFrame, starts: np.ndarray, epoch: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The (row, event) pairs within the kernel's reach: the event's epoch,
    the row's center strictly within the half-width of the start.

    Returns
    -------
    row, event : np.ndarray of int, shape (n_pairs,)
    lag : np.ndarray, shape (n_pairs,)
    """
    h = ms.KERNEL_HALF_WIDTH_S
    center = (
        rows["bin_start_s"].to_numpy(dtype=float)
        + rows["bin_end_s"].to_numpy(dtype=float)
    ) / 2
    _, codes = _epochs(rows)
    row_parts, event_parts = [], []
    for k in np.unique(epoch[epoch >= 0]):
        mine = np.flatnonzero(codes == k)
        c = center[mine]
        es = np.flatnonzero((epoch == k) & np.isfinite(starts))
        lo = np.searchsorted(c, starts[es] - h, side="right")
        hi = np.searchsorted(c, starts[es] + h, side="left")
        width = hi - lo
        row_parts.append(mine[np.repeat(lo, width) + _within(width)])
        event_parts.append(np.repeat(es, width))
    if not row_parts:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, np.zeros(0)
    row, event = np.concatenate(row_parts), np.concatenate(event_parts)
    return row, event, center[row] - starts[event]


def _within(width: np.ndarray) -> np.ndarray:
    total = int(width.sum())
    return np.arange(total) - np.repeat(np.cumsum(width) - width, width)


def event_states(
    day: mr.DayRows, events: pd.DataFrame, start_column: str
) -> np.ndarray:
    """Each event's reward state (``series_form.STATES``): that of the row of
    its visit nearest its start (by the row's center); ``""`` for an event
    with no start or no row in its visit, shape ``(n_events,)``."""
    rows = day.rows
    sessions, codes = _epochs(rows)
    states = np.asarray(sf.STATES, dtype=object)[sf.state_index(rows)]
    center = (
        rows["bin_start_s"].to_numpy(dtype=float)
        + rows["bin_end_s"].to_numpy(dtype=float)
    ) / 2
    visit = rows[sf.UNIT].to_numpy(dtype=np.int64)
    epoch = _event_epochs(events, sessions)
    start = events[start_column].to_numpy(dtype=float)
    ev_visit = events[sf.UNIT].to_numpy(dtype=float)
    out = np.full(len(events), "", dtype=object)
    groups = pd.Series(np.arange(len(rows))).groupby([codes, visit]).indices
    for e in range(len(events)):
        mine = groups.get((int(epoch[e]), int(ev_visit[e])))
        if mine is None or not np.isfinite(start[e]):
            continue
        out[e] = states[mine[np.argmin(np.abs(center[mine] - start[e]))]]
    return out


def _side_table(
    day: mr.DayRows,
    starts: np.ndarray,
    epoch: np.ndarray,
    chosen: np.ndarray,
    cell_chunk: int,
) -> dict[str, np.ndarray]:
    """The counts at each lag cell over the events ``chosen`` (bool), for
    every cell: ``n_events``, ``n_rows``, ``seconds`` (n_lags,) and
    ``spikes`` (n_lags, n_cells)."""
    points, edges = _lag_cells()
    n_lags = points.size
    rows = day.rows
    row, event, lag = _pairs(rows, np.where(chosen, starts, np.nan), epoch)
    cell = sf.cell_index(lag, edges, name="the lag") if lag.size else lag.astype(int)
    seconds = (rows["bin_end_s"] - rows["bin_start_s"]).to_numpy(dtype=float)
    pairs = np.unique(cell.astype(np.int64) * (len(starts) + 1) + event)
    n_events = np.bincount(pairs // (len(starts) + 1), minlength=n_lags)
    weights = sparse.csr_matrix(
        (np.ones(row.size), (cell, row)), shape=(n_lags, len(rows))
    )
    counts = np.asarray(day.counts)
    spikes = np.zeros((n_lags, counts.shape[1]))
    for i in range(0, counts.shape[1], cell_chunk):
        spikes[:, i : i + cell_chunk] = weights @ counts[:, i : i + cell_chunk].astype(
            float
        )
    return {
        "n_events": n_events,
        "n_rows": np.bincount(cell, minlength=n_lags),
        "seconds": np.bincount(cell, weights=seconds[row], minlength=n_lags),
        "spikes": spikes,
    }


def peri_event_rates(
    day: mr.DayRows,
    windows: MatchedWindows,
    *,
    sets: Sequence[str] | None = None,
    cell_chunk: int = 64,
) -> pd.DataFrame:
    """The observed rate of every cell around the events of each set and
    around their matched windows, at each lag cell (module docstring).

    Parameters
    ----------
    day : mpfc_rows.DayRows
    windows : MatchedWindows
        :func:`matched_windows` of the same day.
    sets : sequence of str, optional
        The sets read (those of ``windows`` by default).
    cell_chunk : int
        Cells summed at once (memory).

    Returns
    -------
    pd.DataFrame
        One row per cell, set, ``state`` (``"all"`` and each of
        ``series_form.STATES``), ``events`` (``"all"``: every event of the
        set; ``"matchable"``: those with a window), ``side`` (``"event"`` or
        ``"control"``, the control only for ``"matchable"``) and lag cell:
        the day's key (``epoch`` empty, ``fit_by`` ``"day"``), ``cell_id``,
        ``event_set``, ``state``, ``events``, ``side``, ``lag_s``, ``lo``,
        ``hi``, ``n_events``, ``n_rows`` ((row, event) pairs), ``seconds``,
        ``spikes``, ``rate_hz`` (NaN with no row).
    """
    key = _day(day.rows)
    sessions, _ = _epochs(day.rows)
    points, edges = _lag_cells()
    cell_ids = day.cells[mr.CELL].to_numpy(dtype=np.int64)
    table = windows.windows
    out = []
    for event_set in (
        sets if sets is not None else list(dict.fromkeys(table["event_set"]))
    ):
        events = day.events[event_set]
        mine = table[table["event_set"] == event_set]
        if len(mine) != len(events):
            raise ValueError(f"the windows of {event_set} are not of these events")
        column = _start(event_set)
        starts = events[column].to_numpy(dtype=float)
        epoch = _event_epochs(events, sessions)
        matchable = (mine["why_no_window"] == "").to_numpy()
        controls = mine["window_start_s"].to_numpy(dtype=float)
        state = event_states(day, events, column)
        for which in ("all", *sf.STATES):
            in_state = np.ones(len(events), bool) if which == "all" else state == which
            sides = (
                ("all", "event", starts, in_state),
                ("matchable", "event", starts, in_state & matchable),
                ("matchable", "control", controls, in_state & matchable),
            )
            for events_label, side, s, chosen in sides:
                found = _side_table(day, s, epoch, chosen, cell_chunk)
                with np.errstate(divide="ignore", invalid="ignore"):
                    rate = found["spikes"] / found["seconds"][:, None]
                n_cells, n_lags = cell_ids.size, points.size
                out.append(
                    pd.DataFrame(
                        {
                            "animal": key[0],
                            "session_date": key[1],
                            "epoch": "",
                            "fit_by": "day",
                            mr.CELL: np.repeat(cell_ids, n_lags),
                            "event_set": event_set,
                            "state": which,
                            "events": events_label,
                            "side": side,
                            "lag_s": np.tile(points, n_cells),
                            "lo": np.tile(edges[:-1], n_cells),
                            "hi": np.tile(edges[1:], n_cells),
                            "n_events": np.tile(found["n_events"], n_cells),
                            "n_rows": np.tile(found["n_rows"], n_cells),
                            "seconds": np.tile(found["seconds"], n_cells),
                            "spikes": found["spikes"].T.ravel(),
                            "rate_hz": rate.T.ravel(),
                        }
                    )
                )
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def plain_differences(rates: pd.DataFrame) -> pd.DataFrame:
    """The event rate less the control rate, and their log ratio, per cell,
    set, state, ``events`` and lag, with bands from the counts (module
    docstring).

    Parameters
    ----------
    rates : pd.DataFrame
        :func:`peri_event_rates`.

    Returns
    -------
    pd.DataFrame
        One row per cell, set, state, ``events`` (``"all"`` or
        ``"matchable"``: the events side; the controls are always the
        matchable events' windows) and lag: the keys, ``lag_s``, the counts of
        both sides (``n_events``, ``n_rows``, ``seconds``, ``spikes``, ``rate_hz``
        with ``_event`` and ``_control``), ``difference_hz`` with ``se``,
        ``low``, ``high``, ``log_ratio`` with ``log_ratio_se``,
        ``log_ratio_low``, ``log_ratio_high``, and ``why_no_value`` (no row at
        the lag on a side, or no spike on a side for the log ratio,
        ``why_no_log_ratio``).
    """
    keys = ["animal", "session_date", "epoch", "fit_by", mr.CELL, "event_set", "state"]
    measures = ["n_events", "n_rows", "seconds", "spikes", "rate_hz"]
    control = rates[rates["side"] == "control"][[*keys, "lag_s", *measures]]
    out = []
    for events_label in ("all", "matchable"):
        event = rates[(rates["side"] == "event") & (rates["events"] == events_label)]
        merged = event[[*keys, "events", "lag_s", *measures]].merge(
            control,
            on=[*keys, "lag_s"],
            suffixes=("_event", "_control"),
            validate="one_to_one",
        )
        out.append(merged)
    table = pd.concat(out, ignore_index=True)
    se_, te = table["spikes_event"], table["seconds_event"]
    sc, tc = table["spikes_control"], table["seconds_control"]
    with np.errstate(divide="ignore", invalid="ignore"):
        table["difference_hz"] = table["rate_hz_event"] - table["rate_hz_control"]
        table["se"] = np.sqrt(se_ / te**2 + sc / tc**2)
        table["log_ratio"] = np.log(table["rate_hz_event"] / table["rate_hz_control"])
        table["log_ratio_se"] = np.sqrt(1 / se_ + 1 / sc)
    both = (te > 0) & (tc > 0)
    spikes = both & (se_ > 0) & (sc > 0)
    for c in ("difference_hz", "se"):
        table.loc[~both, c] = np.nan
    for c in ("log_ratio", "log_ratio_se"):
        table.loc[~spikes, c] = np.nan
    table["low"] = table["difference_hz"] - _Z * table["se"]
    table["high"] = table["difference_hz"] + _Z * table["se"]
    table["log_ratio_low"] = table["log_ratio"] - _Z * table["log_ratio_se"]
    table["log_ratio_high"] = table["log_ratio"] + _Z * table["log_ratio_se"]
    no_row = sf.no_value(sf.VALUE_NOT_FINITE, "no row at the lag on a side")
    table["why_no_value"] = np.where(both, "", no_row)
    table["why_no_log_ratio"] = np.where(
        spikes,
        "",
        np.where(
            both,
            sf.no_value(sf.VALUE_NOT_FINITE, "no spike at the lag on a side"),
            no_row,
        ),
    )
    return table


def plain_curves(
    differences: pd.DataFrame, value: str = "difference_hz"
) -> pd.DataFrame:
    """A per-cell curve table of :func:`plain_differences` for
    ``mpfc_series_statistics`` (``cell_curves_by_day``, ``cell_sd_by_day``,
    ``curves_over_animals``): ``kind`` (``mpfc_series.KIND``), ``model``
    (:data:`OBSERVED`), ``settings`` (empty: nothing fitted), ``term``
    (``"<value>(<set>; <state>; <events> events)"``, so the readings of a
    state and an events choice are reduced apart), ``event_set``,
    ``weight`` (empty), ``lag_s``, ``estimate``, ``se``, ``low``, ``high``
    and ``why_no_value``.

    Parameters
    ----------
    differences : pd.DataFrame
        :func:`plain_differences`.
    value : {"difference_hz", "log_ratio"}
    """
    if value == "difference_hz":
        cols, why = ("difference_hz", "se", "low", "high"), "why_no_value"
    elif value == "log_ratio":
        cols = ("log_ratio", "log_ratio_se", "log_ratio_low", "log_ratio_high")
        why = "why_no_log_ratio"
    else:
        raise ValueError(f"value must be difference_hz or log_ratio: {value!r}")
    t = differences
    return pd.DataFrame(
        {
            "animal": t["animal"],
            "session_date": t["session_date"],
            "epoch": t["epoch"],
            "fit_by": t["fit_by"],
            mr.CELL: t[mr.CELL],
            "kind": ms.KIND,
            "model": OBSERVED,
            "settings": "",
            "term": value
            + "("
            + t["event_set"]
            + "; "
            + t["state"]
            + "; "
            + t["events"]
            + " events)",
            "event_set": t["event_set"],
            "weight": "",
            "lag_s": t["lag_s"],
            "estimate": t[cols[0]],
            "se": t[cols[1]],
            "low": t[cols[2]],
            "high": t[cols[3]],
            "why_no_value": t[why],
        }
    )


# --- Theta-phase modulation ----------------------------------------------------------


def theta_phase_modulation(
    cells: pd.DataFrame,
    spike_times: Sequence[np.ndarray],
    session: tuple[str, str, str],
    time: np.ndarray,
    head_speed: np.ndarray,
    theta_phase: pd.Series,
    excluded_intervals: pd.DataFrame | None = None,
    *,
    immobility_threshold: float = DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC,
) -> pd.DataFrame:
    """Each cell's theta-phase modulation during running in one epoch, as the
    older analysis computes it.

    The computation is ``analysis.pfc.fit.test_theta_modulation``, as
    ``analysis.pfc.session.process_neuron`` calls it: the cell's spikes
    binned on the epoch's time axis
    (``intervals.get_spikecount_per_time_bin``), a Poisson GLM of the counts
    on ``1 + cos(phase) + sin(phase)`` over the running bins with a theta
    phase (``head_speed`` not below the immobility threshold; the phase
    reindexed onto the time axis within one sample), its modulation the
    length of the cos and sin coefficients and its preferred phase their
    angle. As the older session does, the theta phase is set to NaN inside
    excluded time first, so no running bin there is read.

    Parameters
    ----------
    cells : pd.DataFrame
        The day's cells (``mpfc_rows.day_cells``), in the order of
        ``spike_times``.
    spike_times : sequence of np.ndarray
        Each cell's spike times (s), the day's list.
    session : (animal, session_date, epoch)
    time : np.ndarray, shape (n_time,)
        The epoch's bins' left edges (s).
    head_speed : np.ndarray, shape (n_time,)
        cm/s.
    theta_phase : pd.Series
        Theta phase (radians), indexed by time (s), on its own clock.
    excluded_intervals : pd.DataFrame, optional
        ``start_time``, ``end_time`` (s, closed).
    immobility_threshold : float
        cm/s.

    Returns
    -------
    pd.DataFrame
        One row per cell: the session columns, ``cell_id``,
        ``sort_group_id``, ``unit_id``, ``theta_mod``,
        ``theta_preferred_phase`` (radians, -pi to pi), ``n_running_bins``
        (with a theta phase), ``n_spikes_running`` and ``why_no_value``
        (``value not finite`` for a cell with no spike in those bins, which
        has no finite maximum).
    """
    time = np.asarray(time, dtype=float)
    if len(spike_times) != len(cells):
        raise ValueError("one spike train per cell")
    phase = theta_phase.copy()
    if excluded_intervals is not None and len(excluded_intervals):
        phase.loc[
            interval_mask(phase.index.to_numpy(dtype=float), excluded_intervals)
        ] = np.nan
    is_immobile = pd.Series(
        np.asarray(head_speed, dtype=float) < immobility_threshold, index=time
    )
    sampling_frequency = 1.0 / float(np.median(np.diff(time)))
    design = build_theta_design(
        phase, is_immobile, sampling_frequency=sampling_frequency
    )
    mask = design[0]
    out = []
    for c, spikes in zip(cells.itertuples(index=False), spike_times, strict=True):
        counts = get_spikecount_per_time_bin(np.asarray(spikes, dtype=float), time)
        n_spikes = int(counts[mask].sum())
        mod = preferred = np.nan
        why = sf.no_value(sf.VALUE_NOT_FINITE, "no spike in the running bins")
        if n_spikes:
            mod, preferred = _theta_modulation(
                phase, is_immobile, counts, sampling_frequency, design=design
            )
            why = ""
        out.append(
            {
                **dict(zip(SESSION_COLUMNS, session, strict=True)),
                mr.CELL: int(getattr(c, mr.CELL)),
                "sort_group_id": c.sort_group_id,
                "unit_id": c.unit_id,
                "theta_mod": float(mod),
                "theta_preferred_phase": float(preferred),
                "n_running_bins": int(mask.sum()),
                "n_spikes_running": n_spikes,
                "why_no_value": why,
            }
        )
    return pd.DataFrame(out)
