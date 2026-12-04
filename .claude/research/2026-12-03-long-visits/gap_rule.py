"""Measure the beam-only "gap rule": the analyzed visit ends at the last poke-out
before the first within-visit gap (beam unbroken between two bouts at the
visit's port) longer than G s. Read-only; writes gap/<epoch>_*.parquet:
- gaps: every within-visit gap (length, start since arrival, max projected
  distance from the well node during it);
- bouts: every bout's duration;
- visits: per visit and per G, the new end and what is removed (same base and
  definitions as table G), plus a 20 s and 60 s cap alone and after the rule;
- events: per G, the kept events of touched visits with their old and new
  time until the visit's end.

Usage: python gap_rule.py EPOCH_ID [...]
"""

from __future__ import annotations

import pickle
import sys

import numpy as np
import pandas as pd
from common import OUT, SPEED_THRESHOLD, dot_path

from continuum_swr_replay.analysis.constants import STARTS_IN_WELL_VISIT
from continuum_swr_replay.analysis.event_definition.analyzed_time import read_dot_with_swr_source
from continuum_swr_replay.analysis.event_tables.prepare_data import (
    behavioral_context_cache_path,
    cached_port_experiences,
)
from per_epoch import _tables

GAP = OUT / "gap"
GAP.mkdir(exist_ok=True)
GS = (1.0, 2.0, 3.0, 5.0, 10.0, 20.0)


def run_epoch(epoch_id: str, animal: str, date: int, epoch: str, nwb: str, gs=GS) -> None:
    pe = cached_port_experiences(epoch_id).reset_index(drop=True)
    with behavioral_context_cache_path({"session_id": epoch_id}).open("rb") as f:
        graph = pickle.load(f)["track_graph"]
    frame = read_dot_with_swr_source(dot_path(epoch_id))
    t = frame.index.to_numpy(float)
    dt = float(np.median(np.diff(t)))
    analyzed = ~frame["in_excluded_time"].to_numpy(bool)
    ia = (frame["head_speed"].to_numpy(float) < SPEED_THRESHOLD) & analyzed
    px, py = frame["projected_x_position"].to_numpy(float), frame["projected_y_position"].to_numpy(float)
    swr = frame["SWR_event"].to_numpy()
    ids, first = np.unique(swr, return_index=True)
    swr_start = np.zeros(len(t), bool)
    swr_start[first[ids > 0]] = True
    ev_all, st_all = _tables()
    ek = (ev_all.animal == animal) & (ev_all.session_date == date) & (ev_all.epoch == epoch)
    ev = ev_all.loc[ek]
    ev = ev[ev.visit_context.isin(STARTS_IN_WELL_VISIT)]
    ev_t, ev_swr = ev.event_start_s.to_numpy(), ev.is_swr.to_numpy()
    sk = (st_all.animal == animal) & (st_all.session_date == date) & (st_all.epoch == epoch)
    st = st_all.loc[sk]
    st = st[st.visit_context.isin(STARTS_IN_WELL_VISIT)]
    s_start, s_end = st.stop_start.to_numpy(), st.stop_end.to_numpy()
    dio = pd.read_parquet(OUT / "dio" / f"{nwb.replace('_.nwb', '')}_pokes.parquet")
    dio["port"] = dio.event_name.str[4:].astype(int) - 1

    def removal(start, stop):
        if stop <= start:
            return dict(analyzed_s=0.0, immobile_s=0.0, swr=0, nl_swr=0, nl_noswr=0,
                        stops_started=0, stops_touched=0)
        i0, i1 = np.searchsorted(t, [start, stop], side="left")
        e = (ev_t >= start) & (ev_t < stop)
        return dict(analyzed_s=analyzed[i0:i1].sum() * dt, immobile_s=ia[i0:i1].sum() * dt,
                    swr=int((swr_start[i0:i1] & analyzed[i0:i1]).sum()),
                    nl_swr=int((e & ev_swr).sum()), nl_noswr=int((e & ~ev_swr).sum()),
                    stops_started=int(((s_start >= start) & (s_start < stop)).sum()),
                    stops_touched=int(((s_start < stop) & (s_end > start)).sum()))

    gaps, bouts, vrows, erows = [], [], [], []
    for v in range(len(pe)):
        a, d, port = float(pe.arrival_time[v]), float(pe.departure_time[v]), int(pe.port[v])
        rew = bool(pe.is_reward[v])
        wx, wy = graph.nodes[port]["pos"]
        b = dio[(dio.port == port) & (dio.start_time >= a - 1e-6) & (dio.start_time <= d + 1e-6)].sort_values("start_time")
        bs, be = b.start_time.to_numpy(), b.end_time.to_numpy()
        for x0, x1 in zip(bs, be):
            bouts.append((v, port, rew, x1 - x0, x0 - a))
        glen = bs[1:] - be[:-1]
        for k, gl in enumerate(glen):
            i0, i1 = np.searchsorted(t, [be[k], bs[k + 1]])
            dmax = np.hypot(px[i0:i1] - wx, py[i0:i1] - wy).max() if i1 > i0 else np.nan
            gaps.append((v, port, rew, gl, be[k] - a, dmax, k))
        rec = dict(visit=v, port=port, is_reward=rew, arrival=a, departure=d, span=d - a, n_bouts=len(b),
                   max_gap=glen.max() if len(glen) else 0.0)
        for name, val in removal(a, d).items():
            rec[f"base_{name}"] = val
        for cap in (20, 60):
            for name, val in removal(a + cap, d).items():
                rec[f"cap{cap}_{name}"] = val
        for G in gs:
            over = np.flatnonzero(glen > G)
            E = float(be[over[0]]) if len(over) else d
            tag = f"G{G:g}"
            rec[f"{tag}_new_end"] = E
            rec[f"{tag}_touched"] = bool(len(over))
            for name, val in removal(E, d).items():
                rec[f"{tag}_{name}"] = val
            for cap in (20, 60):
                for name, val in removal(a + cap, E).items():
                    rec[f"{tag}_cap{cap}after_{name}"] = val
            if len(over):
                m = (ev_t >= a) & (ev_t < E)
                if m.any():
                    erows.append(pd.DataFrame(dict(G=G, visit=v, shift=d - E, old_until=d - ev_t[m])))
        vrows.append(rec)
    for name, rows, cols in (("gaps", gaps, ["visit", "port", "is_reward", "gap_s", "gap_start_rel", "gap_max_proj", "k"]),
                             ("bouts", bouts, ["visit", "port", "is_reward", "bout_s", "bout_start_rel"])):
        df = pd.DataFrame(rows, columns=cols)
        df.insert(0, "epoch_id", epoch_id)
        df.to_parquet(GAP / f"{epoch_id}_{name}.parquet")
    pd.DataFrame(vrows).assign(epoch_id=epoch_id).to_parquet(GAP / f"{epoch_id}_visits.parquet")
    if erows:
        pd.concat(erows).assign(epoch_id=epoch_id).to_parquet(GAP / f"{epoch_id}_events.parquet")


def main(ids: list[str]) -> None:
    from common import cohort

    c = cohort().set_index("epoch_id")
    gs = GS
    if ids and ids[0].startswith("--extra="):
        gs = GS + tuple(float(x) for x in ids[0].split("=")[1].split(","))
        ids = ids[1:]
    for e in ids:
        r = c.loc[e]
        try:
            run_epoch(e, r.animal, int(r.date), r.epoch, r.nwb_file_name, gs)
            print("done", e, flush=True)
        except Exception as exc:  # noqa: BLE001
            print("FAILED", e, repr(exc), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
