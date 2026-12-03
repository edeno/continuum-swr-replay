"""Synthetic recording days for the mPFC series' tests: the rows, event sets
and cells ``mpfc_rows.day_rows`` gives, made by hand, and Poisson spike counts
drawn from planted terms."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.replay_models import series_form as sf
from continuum_swr_replay.analysis.replay_models.mpfc import mpfc_rows as mr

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
) -> mr.DayRows:
    """A day of ``len(epochs)`` epochs, each of ``n_visits`` visits of
    ``visit_s`` seconds of contiguous 2 ms rows (3 s apart), at wells
    ``visit % 6``, every other visit rewarded with its pump 0.4 s after
    arrival. Each visit has ``events_per_visit`` non-local events, alternately
    SWR and No SWR, and each SWR event's ripple starts ``ripple_lead_s``
    before it and lasts 80 ms: a constant (20 ms by default), or a pair
    ``(low, high)`` from which each SWR event draws its own lead, uniform, from
    a stream of its own (keyed by ``seed``; the day's other draws do not
    change). ``E_lfp`` is those ripples and one ripple of no event per visit.
    The counts are zero (:func:`with_counts` draws them)."""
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
                        "len": rng.normal(0.0, 0.5),
                        "rew": float(rewarded and t >= arrival + 0.4),
                        "lfp_start_s": t - lead,
                    }
                )
                if kind == "SWR":
                    lfp.append((key, t - lead, t + (0.08 - lead), v, False))
            only = rng.uniform(arrival + 0.15, arrival + visit_s - 0.15)
            lfp.append((key, only, only + 0.05, v, True))
    frame = pd.concat(rows, ignore_index=True)
    ev = pd.DataFrame(events)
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
    return mr.DayRows(cells=cells, rows=frame, counts=counts, events=sets)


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
    ``exp(eta(cell))`` on each row (``eta`` the log mean per row)."""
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
        cells=cells, rows=day.rows, counts=counts.astype(np.uint16), events=day.events
    )
