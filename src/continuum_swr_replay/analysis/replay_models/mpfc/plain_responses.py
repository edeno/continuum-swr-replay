"""Observed firing around the events, with nothing fitted: the model-free
companion of the mPFC series' kernels.

The rate series shows its curves beside the observed rates
(``rate.plain_rates``) and the content series beside the observed shares
(``content.plain_shares``, the pattern here; the families do not import each
other). This module gives, per cell of a day and event set
(``rows.EVENT_SETS``), on the rows the models use (``rows.DayRows``:
inside a well visit, in a stop, outside the reach of excluded time):

**The observed rate around the events** (:func:`peri_event_rates`): at each
lag cell of the kernel's reading grid (``models.KERNEL_GRID_S``, each
point the middle of its cell, the outer cells to +/-250 ms), the cell's
spikes over the seconds of the rows at that lag from an event's start (the
row's center less the start, as the kernel measures it; ``E_swr@lfp`` at its
ripple start), over the events of the set; a row near several events is
counted at each. Each lag holds the events with a row there, the (row, event)
pairs, the seconds and the spikes. An event reaches the rows of its epoch
within the half-width, rows of another visit among them (the kernel's reach).

**The same around matched control windows** (:func:`matched_windows`): one
window per event, of the event's duration (its samples times the decode's
sample, ``parameters.DECODE_SAMPLE_S``: an event's end is its last sample,
so the duration is end less start plus one sample), placed at a
row's left edge in the event's own visit so that the window lies within one
piece of the visit's rows (a run of consecutive rows: in a stop, outside the
reach of excluded time), and so that it overlaps no event of any set and no
kernel window of one (each event's ``[start - 250 ms, max(end + one sample,
start + 250 ms)]``, the event occupying its last sample's interval too, with
``E_swr@lfp``'s ripple start as a start too), nor the span of an event the
analyzed-time rule dropped or left out for the cap or an active analysis
exclusion (``DayRows.dropped_windows``, events in no set, each to its end
plus one sample). The onset is drawn
uniformly over the legal row edges with a stream keyed by the seed, the day,
the set, the epoch and the event's id, so an event's window does not depend
on the order or the number of the other events drawn. An event with no legal
window is counted and listed with its reason (:data:`NO_WINDOW_REASONS`). The
control's rate is read around each window's start as around an event's.

Also part of the rule:

- each event's draw is its own seeded stream, so two events may draw the
  same onset;
- the window must end by its piece's last row's right edge;
- windows are drawn for every event set.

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
``summaries`` (cell -> day -> animal).

**Split by reward state**: each event's state (``series_form.STATES``) is
that of the row of its visit nearest its start (by the row's center); the
two kinds are the sets ``E_swr`` and ``E_noswr`` themselves.

**Theta-phase modulation** (:func:`theta_phase_modulation`): per cell of a
day and epoch, the theta-phase modulation of its spikes during running
(:func:`fit_theta_modulation`: a Poisson GLM of the running bins' counts on
the cosine and sine of the theta phase), keyed by the cell's day identity.

Choices that set what a number means (each the simplest reading; the
alternative named):

- a control window keeps clear of every event's kernel window around its
  START, but the rows read around the control's start can reach rows within
  an event's kernel window at long lags (alternative: the control's own
  +/-250 ms clear of every event too, which few dense visits allow);
- an event's reward state is that of its visit's row nearest its start
  (alternative: the state at the start from the visit's pump time);
- theta-phase modulation is computed per epoch (alternative: one fit per
  cell over the day's epochs).
"""

from __future__ import annotations

import warnings
import zlib
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from numpy.typing import NDArray
from patsy import dmatrix
from scipy import sparse
from scipy.stats import norm

from continuum_swr_replay.analysis.event_definition.immobility import is_running
from continuum_swr_replay.intervals import (
    get_spikecount_per_time_bin,
    interval_mask,
    merge_intervals,
)
from continuum_swr_replay.parameters import (
    DECODE_SAMPLE_S,
    DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC,
    SAMPLING_FREQUENCY,
)
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

from .. import series_form as sf
from . import design as mpfc_design
from . import models as mpfc_models
from . import rows as mr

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
    (to its end, its last sample, plus one sample) and kernel window, merged,
    shape ``(n_intervals, 2)`` per epoch."""
    sessions, _ = mr.epoch_codes(day.rows)
    starts: list[np.ndarray] = []
    ends: list[np.ndarray] = []
    epochs: list[np.ndarray] = []
    for event_set, events in day.events.items():
        if not len(events):
            continue
        epoch = mr.event_epochs(events, sessions)
        # an event's end is its last sample: it occupies that sample's
        # interval too
        end = events["event_end_s"].to_numpy(dtype=float) + DECODE_SAMPLE_S
        for column in {"event_start_s", mpfc_models.start_column_of(event_set)}:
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


def _with_dropped(
    occupied: dict[int, np.ndarray], dropped: pd.DataFrame, sessions: list[tuple]
) -> dict[int, np.ndarray]:
    """Each epoch's occupied time (:func:`_occupied`) with the spans of the
    dropped windows merged in (``start_time``,
    ``end_time``, the session columns; ``end_time`` the last sample, so a span
    runs to it plus one sample)."""
    epoch = mr.event_epochs(dropped, sessions)
    out = dict(occupied)
    for k in np.unique(epoch[epoch >= 0]).tolist():
        mine = dropped[epoch == k]
        span = mine[["start_time", "end_time"]].to_numpy(dtype=float, copy=True)
        span[:, 1] += DECODE_SAMPLE_S
        spans = np.vstack([out.get(k, np.empty((0, 2))), span])
        out[k] = merge_intervals(spans[:, 0], spans[:, 1])
    return out


def _rng(seed: int, day: tuple[str, str], event_set: str, epoch: str, event: object):
    parts = "/".join((*day, event_set, epoch, str(event)))
    return np.random.default_rng([int(seed), zlib.crc32(parts.encode())])


def matched_windows(
    day: mr.DayRows,
    *,
    seed: int,
    sets: Sequence[str] | None = None,
    half_width_s: float = mpfc_models.KERNEL_HALF_WIDTH_S,
    dropped_windows: pd.DataFrame | None = None,
) -> MatchedWindows:
    """One control window per event of each set, in the event's visit (module
    docstring), clear of the spans of the events the analyzed-time rule
    dropped too.

    Parameters
    ----------
    day : rows.DayRows
        The rows (each epoch's together, in time order), and the event sets.
    seed : int
        The draws' seed; an event's draw is keyed by the seed, the day, the
        set, the epoch and the event's id.
    sets : sequence of str, optional
        The sets drawn for (every set of the day by default). Every set's
        events are kept clear of in any case.
    half_width_s : float
        The kernel's half-width (s).
    dropped_windows : pd.DataFrame, optional
        The events in no set the day treats as dropped (the analyzed-time
        rule's, and those left out for the cap or an active analysis
        exclusion): the session columns, ``start_time``, ``end_time`` (s). A window overlaps
        none of their spans. The day's (``DayRows.dropped_windows``) when None;
        none when the day has none recorded.

    Returns
    -------
    MatchedWindows
    """
    rows = day.rows
    key = mr.day_of(rows)
    sessions, epoch_of_row = mr.epoch_codes(rows)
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
    if dropped_windows is None:
        dropped_windows = day.dropped_windows
    if dropped_windows is not None and len(dropped_windows):
        occupied = _with_dropped(occupied, dropped_windows, sessions)
    by_visit = (
        pd.Series(np.arange(len(rows)))
        .groupby([epoch_of_row, visit])
        .apply(lambda s: s.to_numpy())
        .to_dict()
    )
    out, counts = [], []
    for event_set in sets if sets is not None else list(day.events):
        events = day.events[event_set]
        column = mpfc_models.start_column_of(event_set)
        start = events[column].to_numpy(dtype=float)
        # the event's duration: its samples times the sample interval, one
        # sample more than its end (its last sample) less its start
        duration = (
            events["event_end_s"] - events["event_start_s"] + DECODE_SAMPLE_S
        ).to_numpy(dtype=float)
        epoch = mr.event_epochs(events, sessions)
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
    windows = pd.DataFrame(out)
    if len(windows):
        # the non-local sets' ids are unsigned 64-bit hashes and the LFP sets'
        # small signed integers: one unsigned column, not objects of two types
        # (which no parquet file holds)
        ids = windows["event_id"]
        if (ids.map(int) < 0).any():
            raise ValueError("an event id is negative: the ids are not one column")
        windows["event_id"] = np.array([int(i) for i in ids], dtype=np.uint64)
    return MatchedWindows(windows, pd.DataFrame(counts))


# --- The rates around events ---------------------------------------------------------


def event_states(
    day: mr.DayRows, events: pd.DataFrame, start_column: str
) -> np.ndarray:
    """Each event's reward state (``series_form.STATES``): that of the row of
    its visit nearest its start (by the row's center); ``""`` for an event
    with no start or no row in its visit, shape ``(n_events,)``."""
    rows = day.rows
    sessions, codes = mr.epoch_codes(rows)
    states = np.asarray(sf.STATES, dtype=object)[sf.state_index(rows)]
    center = mr.row_centers(rows)
    visit = rows[sf.UNIT].to_numpy(dtype=np.int64)
    epoch = mr.event_epochs(events, sessions)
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


def _lag_pairs(
    rows: pd.DataFrame,
    events: pd.DataFrame,
    starts: np.ndarray,
    slices: dict[tuple, slice],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The (row, event) pairs of every event with a finite start placed at
    ``starts`` (``design.kernel_pairs``, in its order) and each pair's lag
    cell: ``row``, ``event``, ``cell``, each shape ``(n_pairs,)``. A side
    table over some of the events keeps their pairs, in the same order."""
    _, edges = mpfc_models.lag_cells()
    row, event, lag = mpfc_design.kernel_pairs(rows, events, starts, slices=slices)
    cell = sf.cell_index(lag, edges, name="the lag") if lag.size else lag.astype(int)
    return row, event, cell


def _side_table(
    day: mr.DayRows,
    pairs: tuple[np.ndarray, np.ndarray, np.ndarray],
    chosen: np.ndarray,
    seconds: np.ndarray,
) -> dict:
    """The counts at each lag cell over the events ``chosen`` (bool, shape
    ``(n_events,)``) of ``pairs`` (:func:`_lag_pairs`): ``n_events``,
    ``n_rows``, ``seconds`` (n_lags,) and ``weights`` (sparse, n_lags,
    n_rows: the pairs of each lag cell on each row), from which
    :func:`_spikes` gives every cell's spikes. ``seconds`` is each row's
    length, shape ``(n_rows,)``."""
    points, _ = mpfc_models.lag_cells()
    n_lags = points.size
    keep = chosen[pairs[1]]
    row, event, cell = (p[keep] for p in pairs)
    seen = np.unique(cell.astype(np.int64) * (len(chosen) + 1) + event)
    n_events = np.bincount(seen // (len(chosen) + 1), minlength=n_lags)
    weights = sparse.csr_matrix(
        (np.ones(row.size), (cell, row)), shape=(n_lags, len(day.rows))
    )
    return {
        "n_events": n_events,
        "n_rows": np.bincount(cell, minlength=n_lags),
        "seconds": np.bincount(cell, weights=seconds[row], minlength=n_lags),
        "weights": weights,
    }


def _spikes(
    weights: Sequence[sparse.csr_matrix], counts: np.ndarray, cell_chunk: int
) -> list[np.ndarray]:
    """Each side table's spikes at each lag cell, for every cell, shape
    ``(n_lags, n_cells)`` per table: the weights (:func:`_side_table`) times
    the day's counts ``(n_rows, n_cells)``. The counts are converted to float
    once per chunk of ``cell_chunk`` cells (in row-major order, as the sparse
    product reads them) and every table's weights applied in one product.
    The spikes are sums of integer counts, so the order of the sums does not
    change them."""
    stacked = sparse.vstack(weights, format="csr")
    counts = np.asarray(counts)
    spikes = np.zeros((stacked.shape[0], counts.shape[1]))
    for i in range(0, counts.shape[1], cell_chunk):
        chunk = np.ascontiguousarray(counts[:, i : i + cell_chunk], dtype=float)
        spikes[:, i : i + cell_chunk] = stacked @ chunk
    return np.split(spikes, np.cumsum([w.shape[0] for w in weights])[:-1])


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
    day : rows.DayRows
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
    key = mr.day_of(day.rows)
    points, edges = mpfc_models.lag_cells()
    cell_ids = day.cells[mr.CELL].to_numpy(dtype=np.int64)
    rows = day.rows
    # the epochs' rows and each row's length, once for the day; each side's
    # pairs once for every event of the set, each table keeping its events';
    # the spikes of every table in one pass over the counts (_spikes)
    slices = mpfc_design.epoch_slices(rows)
    seconds = (rows["bin_end_s"] - rows["bin_start_s"]).to_numpy(dtype=float)
    table = windows.windows
    found = []
    for event_set in (
        sets if sets is not None else list(dict.fromkeys(table["event_set"]))
    ):
        events = day.events[event_set]
        mine = table[table["event_set"] == event_set]
        if len(mine) != len(events):
            raise ValueError(f"the windows of {event_set} are not of these events")
        column = mpfc_models.start_column_of(event_set)
        starts = events[column].to_numpy(dtype=float)
        matchable = (mine["why_no_window"] == "").to_numpy()
        controls = mine["window_start_s"].to_numpy(dtype=float)
        state = event_states(day, events, column)
        pairs = {
            "event": _lag_pairs(rows, events, starts, slices),
            "control": _lag_pairs(rows, events, controls, slices),
        }
        for which in ("all", *sf.STATES):
            in_state = np.ones(len(events), bool) if which == "all" else state == which
            sides = (
                ("all", "event", in_state),
                ("matchable", "event", in_state & matchable),
                ("matchable", "control", in_state & matchable),
            )
            for events_label, side, chosen in sides:
                labels = (event_set, which, events_label, side)
                found.append((labels, _side_table(day, pairs[side], chosen, seconds)))
    if not found:
        return pd.DataFrame()
    spikes = _spikes([f["weights"] for _, f in found], day.counts, cell_chunk)
    n_cells, n_lags = cell_ids.size, points.size
    out = []
    for ((event_set, which, events_label, side), f), s in zip(
        found, spikes, strict=True
    ):
        with np.errstate(divide="ignore", invalid="ignore"):
            rate = s / f["seconds"][:, None]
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
                    "n_events": np.tile(f["n_events"], n_cells),
                    "n_rows": np.tile(f["n_rows"], n_cells),
                    "seconds": np.tile(f["seconds"], n_cells),
                    "spikes": s.T.ravel(),
                    "rate_hz": rate.T.ravel(),
                }
            )
        )
    return pd.concat(out, ignore_index=True)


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
    ``summaries`` (``cell_curves_by_day``, ``cell_sd_by_day``,
    ``curves_over_animals``): ``kind`` (``models.KIND``), ``model``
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
            "kind": mpfc_models.KIND,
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


def reindex_by(
    df: pd.Series | pd.DataFrame,
    index: pd.Index,
    tolerance: float | None = None,
) -> pd.Series | pd.DataFrame:
    """Reindex pandas object to new index using nearest neighbor.

    Uses pd.merge_asof for efficient O(n log n) nearest-neighbor matching.
    The original pd.reindex(method='nearest') can use O(n*m) memory when
    source and target indices have different sampling rates.

    Parameters
    ----------
    df : pd.Series | pd.DataFrame
        Data to reindex. Index must be sorted.
    index : pd.Index
        Target index to align to. Must be sorted.
    tolerance : float | None, optional
        Maximum distance for nearest neighbor match (in index units, typically
        seconds for time indices). If None, uses unlimited matching which may
        match to distant points. Recommended to set this to the sampling period
        (e.g., 0.002 seconds for 500 Hz data) to prevent spurious matches.

    Returns
    -------
    pd.Series | pd.DataFrame
        Reindexed data with values from nearest time point within tolerance.
        Values outside tolerance will be NaN.

    """
    if tolerance is None:
        warnings.warn(
            "reindex_by called with tolerance=None; nearest neighbor matching will "
            "match to arbitrarily distant points. Consider setting tolerance to the "
            "sampling period (e.g., 0.002 for 500 Hz data) to prevent spurious matches.",
            UserWarning,
            stacklevel=2,
        )

    target_df = pd.DataFrame(index=index)
    source_df = df.copy() if isinstance(df, pd.DataFrame) else df.to_frame()

    # Ensure index dtypes match for merge_asof (empty Series may have int index)
    if len(source_df) == 0:
        source_df.index = source_df.index.astype(target_df.index.dtype)

    merged = pd.merge_asof(
        target_df,
        source_df,
        left_index=True,
        right_index=True,
        direction="nearest",
        tolerance=tolerance,
    )

    if isinstance(df, pd.Series):
        return merged.iloc[:, 0].rename(df.name)
    return merged


#: The three-column theta design, as a patsy formula.
THETA_FORMULA = "1 + np.cos(theta_phase) + np.sin(theta_phase)"


def build_theta_design(
    theta_phase: pd.Series,
    running: pd.Series,
    sampling_frequency: float = SAMPLING_FREQUENCY,
) -> tuple[NDArray, NDArray]:
    """The running-bin mask and theta design the theta fit reads.

    Split out of :func:`fit_theta_modulation` so an epoch can build the one
    design every unit shares once, and fit every unit against it.

    Parameters
    ----------
    theta_phase : pd.Series, shape (n_lfp_samples,)
        Theta phase timeseries (radians), on its own clock.
    running : pd.Series, shape (n_time,)
        Whether the animal runs in each time bin
        (``immobility.is_running``: a finite speed above the threshold; a bin
        with no speed is neither running nor still).
    sampling_frequency : float
        Sampling frequency in Hz, used to set the reindex tolerance.

    Returns
    -------
    joint_mask : NDArray of bool, shape (n_time,)
        Running AND theta phase available.
    design_matrix : NDArray, shape (n_joint, 3)
        Intercept, cosine and sine of theta phase on those bins.
    """
    reindexed_theta = reindex_by(
        theta_phase,
        running.index,
        tolerance=1.0 / sampling_frequency,
    )
    # Joint mask: running AND theta phase available
    valid = reindexed_theta.notna().to_numpy().ravel()
    joint_mask = running.to_numpy(dtype=bool) & valid

    design_matrix = dmatrix(
        THETA_FORMULA,
        {"theta_phase": reindexed_theta[joint_mask]},
        return_type="dataframe",
    )
    return joint_mask, design_matrix.values


def fit_theta_modulation(
    theta_phase: pd.Series,
    running: pd.Series,
    neuron_spike_count: NDArray,
    sampling_frequency: float = SAMPLING_FREQUENCY,
    *,
    design: tuple[NDArray, NDArray] | None = None,
) -> tuple[float, float]:
    """Theta modulation depth and preferred phase of a unit's running bins.

    A ridge-regularized fit (``alpha=1e-20``, ``L1_wt=0``) supplies both:
    statsmodels' coordinate descent lands ~1e-4 from the unregularized MLE, so
    ``theta_mod`` and ``theta_preferred_phase`` are that estimator's, and
    swapping in another IRLS must not quietly change them. No hypothesis test
    is read off the fit.

    Parameters
    ----------
    theta_phase : pd.Series, shape (n_lfp_samples,)
        Theta phase timeseries (radians). May have different sampling
        rate from ``running``; reindexed internally.
    running : pd.Series, shape (n_time,)
        Whether the animal runs in each time bin (:func:`build_theta_design`).
    neuron_spike_count : NDArray, shape (n_time,)
        Binned spike counts aligned to ``running.index``.
    sampling_frequency : float
        Sampling frequency in Hz, used to set reindex tolerance.
    design : tuple, optional
        ``(joint_mask, design_matrix)`` from :func:`build_theta_design`. The
        design is the same for every unit of an epoch and reindexing the theta
        phase onto the time axis is not free, so an epoch builds it once and
        passes it here; omitted, it is built from ``theta_phase``.

    Returns
    -------
    modulation : float
        Theta modulation strength (sqrt of sum of squared cos/sin coefficients).
    preferred_phase : float
        Preferred theta phase in radians (-pi to pi).
    """
    if design is None:
        design = build_theta_design(
            theta_phase, running, sampling_frequency=sampling_frequency
        )
    joint_mask, design_matrix = design

    theta_glm_results = sm.GLM(
        neuron_spike_count[joint_mask],
        design_matrix,
        family=sm.families.Poisson(),
    ).fit_regularized(alpha=1e-20, L1_wt=0.0)

    modulation = np.sqrt(
        theta_glm_results.params[1] ** 2 + theta_glm_results.params[2] ** 2
    )
    preferred_phase = np.arctan2(
        theta_glm_results.params[2], theta_glm_results.params[1]
    )

    return modulation, preferred_phase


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
    """Each cell's theta-phase modulation during running in one epoch.

    The computation is :func:`fit_theta_modulation`: the cell's spikes
    binned on the epoch's time axis
    (``intervals.get_spikecount_per_time_bin``), a Poisson GLM of the counts
    on ``1 + cos(phase) + sin(phase)`` over the running bins with a theta
    phase (``immobility.is_running`` of ``head_speed``: finite and above the
    threshold; a bin with no speed is neither running nor still; the phase
    reindexed onto the time axis within one sample), its modulation the
    length of the cos and sin coefficients and its preferred phase their
    angle. The theta phase is set to NaN inside
    excluded time first, so no running bin there is read.

    Parameters
    ----------
    cells : pd.DataFrame
        The day's cells (``rows.day_cells``), in the order of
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
        cm/s (``immobility.is_running``'s threshold).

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
    running = pd.Series(is_running(head_speed, immobility_threshold), index=time)
    sampling_frequency = 1.0 / float(np.median(np.diff(time)))
    design = build_theta_design(phase, running, sampling_frequency=sampling_frequency)
    mask = design[0]
    out = []
    for c, spikes in zip(cells.itertuples(index=False), spike_times, strict=True):
        counts = get_spikecount_per_time_bin(np.asarray(spikes, dtype=float), time)
        n_spikes = int(counts[mask].sum())
        mod = preferred = np.nan
        why = sf.no_value(sf.VALUE_NOT_FINITE, "no spike in the running bins")
        if n_spikes:
            mod, preferred = fit_theta_modulation(
                phase, running, counts, sampling_frequency, design=design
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
