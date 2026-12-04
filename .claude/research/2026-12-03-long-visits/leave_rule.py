"""Measure the "leave rule": the analyzed visit ends when the animal first leaves the well.

Leaving = the projected position more than VISIT_WELL_RADIUS_CM (10 cm) from the
visit's well node for at least T s in a row (T in 1, 2, 5), the run starting
inside [arrival, departure) and counted up to departure. New visit end:
  (a) the last poke-out of the visit's port at or before the run's start; if
      the run starts before the first poke-out, the first poke-out (the visit
      keeps its first bout; flagged);
  (b) the run's start.
Visits without such a run keep their end. Read-only; writes leave/<epoch>_*.parquet.

Usage: python leave_rule.py EPOCH_ID [...]
"""

from __future__ import annotations

import pickle
import sys

import numpy as np
import pandas as pd
from common import OUT, SPEED_THRESHOLD, dot_path

from continuum_swr_replay.analysis.constants import STARTS_IN_WELL_VISIT, VISIT_WELL_RADIUS_CM
from continuum_swr_replay.analysis.event_definition.analyzed_time import read_dot_with_swr_source
from continuum_swr_replay.analysis.event_tables.prepare_data import (
    behavioral_context_cache_path,
    cached_port_experiences,
)
from per_epoch import _runs, _tables

LEAVE = OUT / "leave"
TS = (1.0, 2.0, 5.0)


def run_epoch(epoch_id: str, animal: str, date: int, epoch: str, nwb: str) -> None:
    pe = cached_port_experiences(epoch_id).reset_index(drop=True)
    with behavioral_context_cache_path({"session_id": epoch_id}).open("rb") as f:
        graph = pickle.load(f)["track_graph"]
    frame = read_dot_with_swr_source(dot_path(epoch_id))
    t = frame.index.to_numpy(float)
    dt = float(np.median(np.diff(t)))
    speed = frame["head_speed"].to_numpy(float)
    analyzed = ~frame["in_excluded_time"].to_numpy(bool)
    immobile = speed < SPEED_THRESHOLD
    ia = immobile & analyzed
    px, py = frame["projected_x_position"].to_numpy(float), frame["projected_y_position"].to_numpy(float)
    hx, hy = frame["head_position_x"].to_numpy(float), frame["head_position_y"].to_numpy(float)
    seg = frame["track_segment_id"].to_numpy()
    # projected-position speed between consecutive samples (cm/s)
    pstep = np.r_[0.0, np.hypot(np.diff(px), np.diff(py)) / np.diff(t)]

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

    dio = pd.read_parquet(OUT / "dio" / f"{nwb.replace('_.nwb', '')}_pokes.parquet")
    dio["port"] = dio.event_name.str[4:].astype(int) - 1

    arrival, departure = pe.arrival_time.to_numpy(float), pe.departure_time.to_numpy(float)
    rows, bouts_out, kept_events, allv = [], [], [], []

    def removal(start, stop):
        """Removal counts for time [start, stop) of one visit (events/stops by start)."""
        if stop <= start:
            return dict(analyzed_s=0.0, immobile_s=0.0, swr=0, nl_swr=0, nl_noswr=0, stops_started=0, stops_touched=0)
        i0, i1 = np.searchsorted(t, [start, stop], side="left")
        e = (ev_t >= start) & (ev_t < stop)
        return dict(analyzed_s=analyzed[i0:i1].sum() * dt, immobile_s=ia[i0:i1].sum() * dt,
                    swr=int((swr_start[i0:i1] & analyzed[i0:i1]).sum()),
                    nl_swr=int((e & ev_swr).sum()), nl_noswr=int((e & ~ev_swr).sum()),
                    stops_started=int(((st.stop_start >= start) & (st.stop_start < stop)).sum()),
                    stops_touched=int(((st.stop_start < stop) & (st.stop_end > start)).sum()))
    for v in range(len(pe)):
        a, d, port = arrival[v], departure[v], int(pe.port[v])
        wx, wy = graph.nodes[port]["pos"]
        b = dio[(dio.port == port) & (dio.start_time >= a - 1e-6) & (dio.start_time <= d + 1e-6)].sort_values("start_time")
        lo, hi = np.searchsorted(t, [a, d], side="left")
        sl = slice(lo, hi)
        dp = np.hypot(px[sl] - wx, py[sl] - wy)
        dh = np.hypot(hx[sl] - wx, hy[sl] - wy)
        # distances during pokes (beam broken)
        in_bout = np.zeros(hi - lo, bool)
        for _, bb in b.iterrows():
            in_bout |= (t[sl] >= bb.start_time) & (t[sl] <= bb.end_time)
            m = (t[sl] >= bb.start_time) & (t[sl] <= bb.end_time)
            if m.any():
                bouts_out.append((v, port, np.median(dp[m]), np.median(dh[m]), np.max(dp[m]), m.sum() * dt))
        fp_out = float(pe.first_poke_out_time[v])
        base = dict(visit=v, port=port, arrival=a, departure=d, span=d - a, n_bouts_cache=int(pe.n_physical_poke_bouts[v]),
                    n_bouts_dio=len(b), dist_at_arrival=dp[0] if len(dp) else np.nan,
                    beyond_10_in_first_bout=bool((dp[t[sl] <= fp_out] > VISIT_WELL_RADIUS_CM).any()) if len(dp) else False,
                    is_first_visit=v == 0, is_last_visit=v == len(pe) - 1,
                    time_left_after=t[-1] - d, time_before=a - t[0])
        runs = _runs(dp > VISIT_WELL_RADIUS_CM)
        E_primary = d
        for T in TS:
            ok = [r for r in runs if (r[1] - r[0]) * dt >= T]
            if not ok:
                continue
            r0, r1 = ok[0]
            cut_b = t[lo + r0]
            before = b[b.end_time <= cut_b]
            run_before_first_out = before.empty
            cut_a = float(before.end_time.max()) if not before.empty else fp_out
            w = slice(lo + r0, lo + r1)
            ww = slice(max(lo + r0 - 125, 0), lo + r1 + 125)  # run +- 0.25 s
            on = slice(max(lo + r0 - 125, 0), lo + r0 + 250)  # onset: -0.25 s to +0.5 s
            head_poke = np.median(dh[in_bout]) if in_bout.any() else np.nan
            diag = dict(run_onset_max_proj_step_speed=pstep[on].max(),
                        run_onset_segment_changes=int((np.diff(seg[on]) != 0).sum()),
                        head_dist_during_pokes=head_poke,
                        run_head_excess=np.median(dh[r0:r1]) - head_poke,
                        run_start_rel=cut_b - a, run_start=cut_b, run_s=(r1 - r0) * dt, run_max_proj=dp[r0:r1].max(),
                        run_median_head=np.median(dh[r0:r1]), run_max_head=dh[r0:r1].max(),
                        run_max_proj_step_speed=pstep[ww].max(), run_segment_changes=int((np.diff(seg[ww]) != 0).sum()),
                        run_max_head_speed=np.nanmax(speed[w]), run_median_head_speed=np.nanmedian(speed[w]),
                        run_before_first_poke_out=run_before_first_out)
            for var, E in (("a", cut_a), ("b", cut_b)):
                k = t[sl] >= E
                rm = np.zeros(len(t), bool)
                rm[lo:hi] = k
                rec = dict(base, T=T, variant=var, new_end=E, new_span=E - a, time_cut=d - E,
                           pokes_after_cut=int((b.start_time >= E).sum()),
                           time_away_after_cut=(dp[k] > VISIT_WELL_RADIUS_CM).sum() * dt,
                           max_dist_after_cut=dp[k].max() if k.any() else np.nan,
                           rm_analyzed_s=(rm & analyzed).sum() * dt, rm_immobile_s=(rm & ia).sum() * dt,
                           rm_swr=int((swr_start & rm & analyzed).sum()),
                           rm_nl_swr=int(((ev_t >= E) & (ev_t < d) & ev_swr).sum()),
                           rm_nl_noswr=int(((ev_t >= E) & (ev_t < d) & ~ev_swr).sum()),
                           rm_stops_started=int(((st.stop_start >= E) & (st.stop_start < d)).sum()),
                           rm_stops_touched=int(((st.stop_start < d) & (st.stop_end > E)).sum()),
                           **diag)
                rows.append(rec)
                if T == 2.0 and var == "a":
                    E_primary = E
                    m = (ev_t >= a) & (ev_t < E)
                    kept_events.append(pd.DataFrame(dict(visit=v, event_start_s=ev_t[m], old_until=d - ev_t[m],
                                                         new_until=E - ev_t[m], is_swr=ev_swr[m])))
        rec = dict(visit=v, port=port, span=d - a, new_span=E_primary - a, n_bouts_cache=base["n_bouts_cache"],
                   n_bouts_dio=len(b))
        new_span = E_primary - a
        for name, (s0, s1) in {"leave": (E_primary, d), "cap20_after": (a + 20, E_primary),
                               "cap60_after": (a + 60, E_primary),
                               "whole60_after": (a, E_primary if new_span > 60 else a),
                               "base": (a, d)}.items():
            for k2, val in removal(s0, s1).items():
                rec[f"{name}_{k2}"] = val
        allv.append(rec)
    out = pd.DataFrame(rows)
    out.insert(0, "epoch_id", epoch_id)
    pd.DataFrame(allv).assign(epoch_id=epoch_id).to_parquet(LEAVE / f"{epoch_id}_allvisits.parquet")
    out.to_parquet(LEAVE / f"{epoch_id}_touched.parquet")
    bo = pd.DataFrame(bouts_out, columns=["visit", "port", "proj_med", "head_med", "proj_max", "bout_s"])
    bo.insert(0, "epoch_id", epoch_id)
    bo.to_parquet(LEAVE / f"{epoch_id}_bouts.parquet")
    if kept_events:
        ke = pd.concat(kept_events, ignore_index=True)
        ke.insert(0, "epoch_id", epoch_id)
        ke.to_parquet(LEAVE / f"{epoch_id}_events_kept.parquet")
    # bout count check
    chk = pd.DataFrame(dict(epoch_id=[epoch_id], n_visits=[len(pe)],
                            bout_mismatch=[int(sum(r["n_bouts_cache"] != r["n_bouts_dio"] for r in allv))]))
    chk.to_parquet(LEAVE / f"{epoch_id}_check.parquet")


def main(ids: list[str]) -> None:
    from common import cohort

    c = cohort().set_index("epoch_id")
    for e in ids:
        r = c.loc[e]
        try:
            run_epoch(e, r.animal, int(r.date), r.epoch, r.nwb_file_name)
            print("done", e, flush=True)
        except Exception as exc:  # noqa: BLE001
            print("FAILED", e, repr(exc), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
