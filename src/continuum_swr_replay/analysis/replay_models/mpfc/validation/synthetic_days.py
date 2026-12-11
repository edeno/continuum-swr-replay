"""Synthetic recording days for the mPFC series' tests and its check against
mgcv (``scripts/checks/compare_mpfc_series_to_mgcv.py``): the rows, event sets
and cells ``rows.day_rows`` gives, made by hand, and Poisson spike counts
drawn from planted terms. No real table is read (the simulated response of a
run, drawn on the real rows, is ``simulation``)."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from continuum_swr_replay.data_loaders.constants import (
    LEAF_ARMS,
    PATCH_TO_TRUNK_ARM,
    TRACK_SEGMENT_TO_PATCH,
    TRUNK_ARMS,
)

from ... import series_form as sf
from .. import rows as mr

DAY = ("a1", "20200101")
EPOCHS = ("02_r1", "04_r2")
STEP = 0.002


def day_rows(
    seed: int = 0,
    *,
    n_visits: int = 30,
    visit_s: float = 1.2,
    epochs: Sequence[str] = EPOCHS,
    events_per_visit: int = 3,
    n_cells: int = 4,
    ripple_lead_s: float | tuple[float, float] = 0.02,
    matched: bool = True,
) -> mr.DayRows:
    """A day of ``len(epochs)`` epochs, each of ``n_visits`` visits of
    ``visit_s`` seconds of contiguous 2 ms rows (3 s apart), at wells
    ``visit % 6``, every other visit rewarded with its pump 0.4 s after
    arrival. Each visit has ``events_per_visit`` non-local events, alternately
    SWR and No SWR, with the weights ``rows.ARM_WEIGHTS`` and ``rew`` (an epoch's first visit's events with no previous well, ``prev``
    NaN) and the nine shares ``rows.ARM_SHARES`` that agree with them
    (:func:`_arm_shares`), and each SWR event's ripple starts ``ripple_lead_s``
    before it and lasts 80 ms: a constant (20 ms by default), or a pair
    ``(low, high)`` from which each SWR event draws its own lead, uniform, from
    a stream of its own (keyed by ``seed``; the day's other draws do not
    change). ``E_lfp`` is those ripples and one ripple of no event per visit.
    The counts are zero (:func:`with_counts` draws them), and the lead-in
    (:func:`lead_in`) holds no spike. With ``matched`` the matched-count
    sets are added (``rows.with_matched_sets``, ``seed`` as the run's
    seed); they change no other set."""
    rng = np.random.default_rng(seed)
    if np.ndim(ripple_lead_s) == 0:
        lead_of = lambda: float(ripple_lead_s)  # noqa: E731
    else:
        lead_rng = np.random.default_rng([seed, 20])
        low, high = ripple_lead_s
        lead_of = lambda: float(lead_rng.uniform(low, high))  # noqa: E731
    rows, events = [], []
    lfp = []
    n_bins = int(round(visit_s / STEP))
    for epoch in epochs:
        key = (*DAY, epoch)
        for v in range(n_visits):
            arrival = 1.0 + v * (visit_s + 3.0)
            first_bin = int(round(arrival / STEP))
            bins = first_bin + np.arange(n_bins)
            start = bins * STEP
            center = start + STEP / 2
            rewarded = v % 2 == 0
            rows.append(
                pd.DataFrame(
                    {
                        "animal": key[0],
                        "session_date": key[1],
                        "epoch": key[2],
                        "bin": bins,
                        "bin_start_s": start,
                        "bin_end_s": start + STEP,
                        sf.UNIT: v,
                        sf.ARRIVAL: center - arrival,
                        sf.LEAVING: arrival + visit_s - center,
                        sf.REWARD: (rewarded & (start >= arrival + 0.4)).astype(float),
                        sf.VISIT_REWARDED: float(rewarded),
                        sf.WELL: v % 6,
                    }
                )
            )
            times = np.sort(
                rng.uniform(arrival + 0.15, arrival + visit_s - 0.15, events_per_visit)
            )
            for i, t in enumerate(times):
                kind = "SWR" if (i + v) % 2 == 0 else "No SWR"
                lead = lead_of() if kind == "SWR" else np.nan
                events.append(
                    {
                        "animal": key[0],
                        "session_date": key[1],
                        "epoch": key[2],
                        "event_id": len(events),
                        "kind": kind,
                        "event_start_s": t,
                        "event_end_s": t + 0.05,
                        sf.UNIT: v,
                        "visit_context": "in_visit",
                        "cur": rng.uniform(),
                        # the stream's next draw was an event length (removed,
                        # 2026-12-03): drawn and dropped, so the day's other draws do
                        # not change
                        "_": rng.normal(0.0, 0.5),
                        "rew": float(rewarded and t >= arrival + 0.4),
                        "lfp_start_s": t - lead,
                    }
                )
                if kind == "SWR":
                    lfp.append((key, t - lead, t + (0.08 - lead), v, False))
            only = rng.uniform(arrival + 0.15, arrival + visit_s - 0.15)
            lfp.append((key, only, only + 0.05, v, True))
    frame = pd.concat(rows, ignore_index=True)
    ev = pd.DataFrame(events).drop(columns="_")
    # the shares on the previous well's arm and the trunk arms of the other
    # patches and of the current patch, from streams of their own (the day's
    # other draws do not change): the rest of 1 less ``cur`` split at random
    # over them and the reference class (the other leaf arms), the current
    # patch's trunk a part of the remainder (M44, the content figures' classes);
    # an event of an epoch's first visit has no previous well (``prev`` NaN)
    split = np.random.default_rng([seed, 21]).dirichlet(np.ones(3), len(ev))
    rest = 1.0 - ev["cur"].to_numpy()
    ev["prev"] = np.where(ev[sf.UNIT].to_numpy() == 0, np.nan, rest * split[:, 0])
    ev["trunk_cur"] = (
        rest * split[:, 2] * np.random.default_rng([seed, 22]).uniform(size=len(ev))
    )
    ev["trunk_oth"] = rest * split[:, 1]
    # rec a share (0 to 0.6) times a centered log recency, 0 on an epoch's
    # first visit (no arm visited yet)
    recency = np.random.default_rng([seed, 23])
    ev["rec"] = np.where(
        ev[sf.UNIT].to_numpy() == 0,
        0.0,
        recency.uniform(0.0, 0.6, len(ev)) * recency.normal(0.0, 1.0, len(ev)),
    )
    ev = _arm_shares(ev, seed)
    sets = {
        "E_swr": ev[ev["kind"] == "SWR"].reset_index(drop=True),
        "E_noswr": ev[ev["kind"] == "No SWR"].reset_index(drop=True),
        "E_nonlocal": ev,
    }
    sets["E_swr@lfp"] = sets["E_swr"].copy()
    lfp_frame = pd.DataFrame(
        [
            {
                "animal": k[0],
                "session_date": k[1],
                "epoch": k[2],
                "event_id": i,
                "event_start_s": s,
                "event_end_s": e,
                sf.UNIT: v,
                "only": o,
            }
            for i, (k, s, e, v, o) in enumerate(lfp)
        ]
    )
    sets["E_lfp"] = lfp_frame.drop(columns="only")
    sets["E_lfp_only"] = (
        lfp_frame[lfp_frame["only"]].drop(columns="only").reset_index(drop=True)
    )
    cells = pd.DataFrame(
        {
            mr.CELL: np.arange(n_cells),
            "sort_group_id": 0,
            "unit_id": np.arange(n_cells),
            "n_spikes_day": 0,
        }
    )
    counts = np.zeros((len(frame), n_cells), dtype=np.uint8)
    lead = lead_in(frame)
    day = mr.DayRows(
        cells=cells,
        rows=frame,
        counts=counts,
        events=sets,
        lead_in=lead,
        lead_in_counts=np.zeros((len(lead), n_cells), dtype=np.uint8),
    )
    return mr.with_matched_sets(day, seed) if matched else day


def _arm_shares(events: pd.DataFrame, seed: int) -> pd.DataFrame:
    """The events with their share on each of the nine arms
    (``rows.ARM_SHARES``), consistent with their class weights as the content
    rows make them: ``cur`` on the arm of the visit's well (``visit % 6``),
    ``prev`` on the arm of the previous visit's well (none on an epoch's first
    visit), ``trunk_cur`` on the trunk arm of the current well's patch,
    ``trunk_oth`` split over the two other trunk arms, and the rest (the
    reference class) over the leaf arms that are neither the current nor the
    previous well's. The splits are drawn from streams of their own (keyed by
    ``seed``), so the day's other draws do not change. The nine shares of an
    event sum to 1."""
    n = len(events)
    visit = events[sf.UNIT].to_numpy().astype(int)
    current = visit % 6
    has_prev = visit > 0
    previous = (visit - 1) % 6
    cur = events["cur"].to_numpy(dtype=float)
    prev = np.nan_to_num(events["prev"].to_numpy(dtype=float))
    trunk_cur = events["trunk_cur"].to_numpy(dtype=float)
    trunk_oth = events["trunk_oth"].to_numpy(dtype=float)
    reference = 1.0 - cur - prev - trunk_cur - trunk_oth
    shares = np.zeros((n, len(LEAF_ARMS) + len(TRUNK_ARMS)))
    rows = np.arange(n)
    shares[rows, current] += cur
    shares[rows[has_prev], previous[has_prev]] += prev[has_prev]
    patch = np.array([TRACK_SEGMENT_TO_PATCH[int(a)] for a in current])
    here = np.array([PATCH_TO_TRUNK_ARM[int(p)] for p in patch])
    shares[rows, here] += trunk_cur
    # trunk_oth over the two other trunk arms
    split = np.random.default_rng([seed, 24]).uniform(size=n)
    for i in range(n):
        others = [a for a in TRUNK_ARMS if a != here[i]]
        shares[i, others[0]] += trunk_oth[i] * split[i]
        shares[i, others[1]] += trunk_oth[i] * (1.0 - split[i])
    # the reference class over the leaf arms that are not the current or the
    # previous well's
    weights = np.random.default_rng([seed, 25]).dirichlet(np.ones(5), n)
    for i in range(n):
        taken = {int(current[i])} | ({int(previous[i])} if has_prev[i] else set())
        leaves = [a for a in LEAF_ARMS if a not in taken]
        w = weights[i, : len(leaves)] / weights[i, : len(leaves)].sum()
        shares[i, leaves] += reference[i] * w
    return events.assign(**{name: shares[:, k] for k, name in enumerate(mr.ARM_SHARES)})


def spikeless_lead_in(rows: pd.DataFrame, n_cells: int) -> dict:
    """``lead_in`` and ``lead_in_counts`` of a ``DayRows`` on ``rows``: the
    rows' lead-in bins (:func:`lead_in`) with no spike of any of ``n_cells``
    cells."""
    lead = lead_in(rows)
    return {
        "lead_in": lead,
        "lead_in_counts": np.zeros((len(lead), n_cells), dtype=np.uint8),
    }


def lead_in(rows: pd.DataFrame) -> pd.DataFrame:
    """The lead-in bins of rows on an axis of :data:`STEP` bins from 0 s
    (``rows.lead_in_bins`` of each epoch's rows, bin ``i`` starting at
    ``i STEP``), in ``rows.LEAD_IN_COLUMNS``."""
    n_lags = mr.history_lags(STEP)
    frames = []
    for key, of_epoch in rows.groupby(["animal", "session_date", "epoch"], sort=False):
        bins = mr.lead_in_bins(of_epoch["bin"].to_numpy(), n_lags)
        frames.append(
            pd.DataFrame(
                {
                    "animal": key[0],
                    "session_date": key[1],
                    "epoch": key[2],
                    "bin": bins,
                    "bin_start_s": bins * STEP,
                    "bin_end_s": bins * STEP + STEP,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def bump(
    center: float, width: float, height: float
) -> Callable[[np.ndarray], np.ndarray]:
    """A Gaussian bump over the lags (s), zero to rounding at +/-250 ms when
    it lies well inside."""
    return lambda lag: height * np.exp(-0.5 * ((lag - center) / width) ** 2)


def summed_kernel(
    day: mr.DayRows,
    event_set: str,
    f: Callable[[np.ndarray], np.ndarray],
    start: str = "event_start_s",
) -> np.ndarray:
    """``sum_e f(center - start_e)`` over the set's events of the same epoch
    within 250 ms of each row's center, shape ``(n_rows,)``: the planted
    term by brute force."""
    rows = day.rows
    center = ((rows["bin_start_s"] + rows["bin_end_s"]) / 2).to_numpy()
    epoch = rows["epoch"].to_numpy()
    out = np.zeros(len(rows))
    events = day.events[event_set]
    for e in events.itertuples(index=False):
        t = getattr(e, start)
        if not np.isfinite(t):
            continue
        near = (epoch == e.epoch) & (np.abs(center - t) < 0.25)
        out[near] += f(center[near] - t)
    return out


def with_counts(
    day: mr.DayRows,
    eta: Callable[[int], np.ndarray],
    n_cells: int,
    seed: int,
) -> mr.DayRows:
    """The day with ``n_cells`` cells whose counts are Poisson of
    ``exp(eta(cell))`` on each row (``eta`` the log mean per row), and no
    spike on the lead-in bins."""
    rng = np.random.default_rng(seed)
    n = len(day.rows)
    counts = np.column_stack(
        [rng.poisson(np.exp(np.broadcast_to(eta(b), n))) for b in range(n_cells)]
    )
    cells = pd.DataFrame(
        {
            mr.CELL: np.arange(n_cells),
            "sort_group_id": 0,
            "unit_id": np.arange(n_cells),
            "n_spikes_day": counts.sum(axis=0),
        }
    )
    return mr.DayRows(
        cells=cells,
        rows=day.rows,
        counts=counts.astype(np.uint16),
        events=day.events,
        lead_in=day.lead_in,
        lead_in_counts=np.zeros((len(day.lead_in), n_cells), dtype=np.uint16),
        recency_center=day.recency_center,
    )


def close_visits(day: mr.DayRows, gap_s: float) -> mr.DayRows:
    """The day with each epoch's visits ``gap_s`` apart instead of 3 s
    (visit ``v`` moved ``v (3 - gap_s)`` s earlier, its events with it) and
    the lead-in bins of the moved rows, with no spike; each visit's rows keep
    their clocks. With ``gap_s`` below 150 ms, a piece's lead-in holds the
    end of the visit before."""
    shift = day.rows[sf.UNIT].to_numpy() * (3.0 - gap_s)
    rows = day.rows.copy()
    rows["bin"] = rows["bin"].to_numpy() - np.round(shift / STEP).astype(int)
    rows["bin_start_s"] = rows["bin"] * STEP
    rows["bin_end_s"] = rows["bin_start_s"] + STEP
    events = {}
    for name, frame in day.events.items():
        frame = frame.copy()
        moved = frame[sf.UNIT].to_numpy() * (3.0 - gap_s)
        for column in ("event_start_s", "event_end_s", "lfp_start_s"):
            if column in frame:
                frame[column] = frame[column] - moved
        events[name] = frame
    return mr.DayRows(
        cells=day.cells,
        rows=rows,
        counts=day.counts,
        events=events,
        **spikeless_lead_in(rows, len(day.cells)),
    )


def planted_day(seed: int, eta_of_kernels, n_cells: int = 30, **kwargs) -> mr.DayRows:
    """A day of two epochs of 20 visits of 1 s with four events each (by
    default), whose cells have a baseline between 10 and 30 Hz and the log
    mean ``eta_of_kernels(day)`` added on every row."""
    kwargs = {"n_visits": 20, "visit_s": 1.0, "events_per_visit": 4} | kwargs
    day = day_rows(seed, **kwargs)
    term = eta_of_kernels(day)
    rng = np.random.default_rng(seed + 100)
    rates = rng.uniform(10.0, 30.0, n_cells)
    return with_counts(
        day, lambda b: np.log(rates[b] * STEP) + term, n_cells, seed + 200
    )
