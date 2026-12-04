"""Per-epoch pass over the decode frame: per-visit facts, rule removals, rates.

Read-only. For each epoch it reads
- the session cache's port experiences and track graph (the well visits);
- the decode frame through ``analyzed_time.read_dot_with_swr_source`` (the
  analysis read: kept SWR labels, ``in_excluded_time``, ``head_speed`` on the
  2 ms grid);
- the canonical event and stop tables (rows of this epoch);
and writes to ``per_epoch/<epoch_id>_*.parquet``:
- ``visits``: one row per visit (span, analyzed and immobile seconds, speed
  and distance summaries, events, SWRs, and what each candidate rule removes);
- ``stops``: one row per stop starting in a visit, with the immobile analyzed
  seconds each rule removes;
- ``state``: seconds and event counts by time since the last movement and by
  time since arrival, in and out of visits (immobile analyzed time only);
- ``trace``: 20 ms traces of visits longer than 20 s (for the plots).

"Movement" is a 2 ms bin with ``head_speed >= 4`` cm/s (the frame's speed: the
Spyglass position speed linearly interpolated onto the decode grid; no further
smoothing). Time since the last movement at a bin is its time minus the time
of the latest movement bin at or before it; before the epoch's first movement
it is the time since the frame's first sample (a lower bound, flagged).

Usage: python per_epoch.py EPOCH_ID [EPOCH_ID ...]
"""

from __future__ import annotations

import pickle
import sys

import numpy as np
import pandas as pd
from common import PER_EPOCH, SPEED_THRESHOLD, dot_path

from continuum_swr_replay.analysis.constants import STARTS_IN_WELL_VISIT
from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    read_dot_with_swr_source,
)
from continuum_swr_replay.analysis.event_tables.prepare_data import (
    behavioral_context_cache_path,
    cached_port_experiences,
)
from continuum_swr_replay.paths import replay_content_dir

TSLM_EDGES = np.array([0, 2, 7, 20, 60, np.inf])
TSLM_LABELS = ["0-2", "2-7", "7-20", "20-60", "60+"]
TSA_EDGES = np.array([0, 2, 5, 10, 20, 30, 60, 120, 300, np.inf])
TSA_LABELS = ["0-2", "2-5", "5-10", "10-20", "20-30", "30-60", "60-120", "120-300", "300+"]
RULES = {
    "tslm_gt_60": ("tslm", 60.0),
    "tslm_gt_20": ("tslm", 20.0),
    "tslm_gt_7": ("tslm", 7.0),
    "arrival_gt_10": ("tsa", 10.0),
    "arrival_gt_20": ("tsa", 20.0),
    "arrival_gt_30": ("tsa", 30.0),
    "arrival_gt_60": ("tsa", 60.0),
    "visit_gt_20": ("span", 20.0),
    "visit_gt_60": ("span", 60.0),
    "visit_gt_120": ("span", 120.0),
}
EVENT_TABLE = None
STOP_TABLE = None


def _tables():
    global EVENT_TABLE, STOP_TABLE
    if EVENT_TABLE is None:
        root = replay_content_dir()
        EVENT_TABLE = pd.read_parquet(
            root / "event_table.parquet",
            columns=["animal", "session_date", "epoch", "event_id", "visit_context",
                     "is_swr", "event_start_s", "event_end_s"],
        )
        STOP_TABLE = pd.read_parquet(
            root / "stop_table.parquet",
            columns=["animal", "session_date", "epoch", "stop_id", "visit_context",
                     "stop_start", "stop_end", "immobility_duration_s"],
        )
    return EVENT_TABLE, STOP_TABLE


def _runs(mask: np.ndarray) -> np.ndarray:
    """(n_runs, 2) start/stop indices (stop exclusive) of True runs."""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return np.c_[np.flatnonzero(d == 1), np.flatnonzero(d == -1)]


def run_epoch(epoch_id: str, animal: str, date: int, epoch: str) -> None:
    pe = cached_port_experiences(epoch_id).reset_index(drop=True)
    with behavioral_context_cache_path({"session_id": epoch_id}).open("rb") as f:
        graph = pickle.load(f)["track_graph"]
    frame = read_dot_with_swr_source(dot_path(epoch_id))
    t = frame.index.to_numpy(dtype=float)
    dt = float(np.median(np.diff(t)))
    speed = frame["head_speed"].to_numpy(dtype=float)
    excluded = frame["in_excluded_time"].to_numpy(dtype=bool)
    analyzed = ~excluded
    immobile = speed < SPEED_THRESHOLD  # NaN -> False, as the project rule
    moving = speed >= SPEED_THRESHOLD
    idx = np.arange(len(t))
    last_move = np.maximum.accumulate(np.where(moving, idx, -1))
    tslm = np.where(last_move >= 0, t - t[np.maximum(last_move, 0)], t - t[0])
    before_first_move = last_move < 0

    arrival = pe["arrival_time"].to_numpy(float)
    departure = pe["departure_time"].to_numpy(float)
    # visit index of each bin: [arrival, departure)
    vi = np.searchsorted(arrival, t, side="right") - 1
    in_visit = (vi >= 0) & (t < departure[np.clip(vi, 0, None)])
    vi = np.where(in_visit, vi, -1)
    tsa = np.where(in_visit, t - arrival[np.clip(vi, 0, None)], np.nan)
    span = departure - arrival
    span_bin = np.where(in_visit, span[np.clip(vi, 0, None)], np.nan)

    hx = frame["head_position_x"].to_numpy(float)
    hy = frame["head_position_y"].to_numpy(float)
    px = frame["projected_x_position"].to_numpy(float)
    py = frame["projected_y_position"].to_numpy(float)
    well_xy = np.array([graph.nodes[int(p)]["pos"] for p in pe["port"]], float)
    wxy = well_xy[np.clip(vi, 0, None)]
    dist_head = np.where(in_visit, np.hypot(hx - wxy[:, 0], hy - wxy[:, 1]), np.nan)
    dist_proj = np.where(in_visit, np.hypot(px - wxy[:, 0], py - wxy[:, 1]), np.nan)

    # SWR starts (kept labels, first sample of each label)
    swr = frame["SWR_event"].to_numpy()
    swr_ids, swr_first = np.unique(swr, return_index=True)
    swr_first = swr_first[swr_ids > 0]
    swr_start_bin = np.zeros(len(t), bool)
    swr_start_bin[swr_first] = True

    ev_all, st_all = _tables()
    key = (ev_all.animal == animal) & (ev_all.session_date == date) & (ev_all.epoch == epoch)
    ev = ev_all.loc[key].copy()
    ev = ev[ev.visit_context.isin(STARTS_IN_WELL_VISIT)]
    ev_bin = np.clip(np.searchsorted(t, ev.event_start_s.to_numpy(), side="left"), 0, len(t) - 1)
    ev["bin"] = ev_bin
    ev["visit"] = vi[ev_bin]
    n_ev_outside = int((ev["visit"] < 0).sum())
    skey = (st_all.animal == animal) & (st_all.session_date == date) & (st_all.epoch == epoch)
    st = st_all.loc[skey].copy()
    st = st[st.visit_context.isin(STARTS_IN_WELL_VISIT)]
    st_bin = np.clip(np.searchsorted(t, st.stop_start.to_numpy(), side="left"), 0, len(t) - 1)
    st["visit"] = vi[st_bin]

    ev_nl_swr = np.zeros(len(t), np.int32)
    ev_nl_noswr = np.zeros(len(t), np.int32)
    np.add.at(ev_nl_swr, ev_bin[ev.is_swr.to_numpy()], 1)
    np.add.at(ev_nl_noswr, ev_bin[~ev.is_swr.to_numpy()], 1)

    rule_masks = {}
    for name, (kind, thr) in RULES.items():
        if kind == "tslm":
            m = in_visit & (tslm > thr)
        elif kind == "tsa":
            m = in_visit & (tsa > thr)
        else:
            m = in_visit & (span_bin > thr)
        rule_masks[name] = m

    rows = []
    for v in range(len(pe)):
        lo, hi = np.searchsorted(t, [arrival[v], departure[v]], side="left")
        sl = slice(lo, hi)
        n = hi - lo
        a = analyzed[sl]
        im = immobile[sl]
        ia = im & a
        s = speed[sl]
        dh = dist_head[sl]
        dp = dist_proj[sl]
        r = dict(
            visit=v,
            n_bins=n,
            covered_s=n * dt,
            analyzed_s=a.sum() * dt,
            excluded_s=(~a).sum() * dt,
            immobile_s=im.sum() * dt,
            immobile_analyzed_s=ia.sum() * dt,
            speed_nan_s=np.isnan(s).sum() * dt,
            speed_median=np.nanmedian(s) if n else np.nan,
            speed_p95=np.nanpercentile(s, 95) if n else np.nan,
            longest_immobile_run_s=(np.diff(_runs(im), axis=1).max() * dt) if im.any() else 0.0,
            n_moving_runs=len(_runs(~im & ~np.isnan(s))) if n else 0,
            max_tslm_s=np.nanmax(tslm[sl]) if n else np.nan,
            tslm_before_first_move=bool(before_first_move[sl].any()) if n else False,
            dist_head_median=np.nanmedian(dh) if n else np.nan,
            dist_head_max=np.nanmax(dh) if n else np.nan,
            dist_proj_max=np.nanmax(dp) if n else np.nan,
            s_beyond_10cm_proj=(dp > 10).sum() * dt,
            s_beyond_20cm_proj=(dp > 20).sum() * dt,
            s_beyond_10cm_head=(dh > 10).sum() * dt,
            n_excursions_10cm_proj=len(_runs(dp > 10)) if n else 0,
            n_swr=int(swr_start_bin[sl][a].sum()),
            n_swr_immobile=int(swr_start_bin[sl][ia].sum()),
            n_nl_swr=int(ev_nl_swr[sl].sum()),
            n_nl_noswr=int(ev_nl_noswr[sl].sum()),
            n_stops=int((st["visit"] == v).sum()),
        )
        for name, m in rule_masks.items():
            mm = m[sl]
            r[f"rm_{name}_analyzed_s"] = (mm & a).sum() * dt
            r[f"rm_{name}_immobile_s"] = (mm & ia).sum() * dt
            r[f"rm_{name}_swr"] = int(swr_start_bin[sl][mm & a].sum())
            r[f"rm_{name}_nl_swr"] = int(ev_nl_swr[sl][mm].sum())
            r[f"rm_{name}_nl_noswr"] = int(ev_nl_noswr[sl][mm].sum())
        rows.append(r)
    visits = pd.concat([pe, pd.DataFrame(rows)], axis=1)
    visits.insert(0, "epoch_id", epoch_id)
    visits["frame_start"] = t[0]
    visits["frame_end"] = t[-1]
    visits["n_events_not_in_visit"] = n_ev_outside
    visits.to_parquet(PER_EPOCH / f"{epoch_id}_visits.parquet")

    # stops: seconds each rule removes from the stop's immobile analyzed time in its visit
    srows = []
    for _, sr in st.iterrows():
        lo, hi = np.searchsorted(t, [sr.stop_start, sr.stop_end], side="left")
        sl = slice(lo, hi + 1)
        base = immobile[sl] & analyzed[sl] & in_visit[sl]
        d = dict(stop_id=sr.stop_id, visit=int(sr.visit), stop_start=sr.stop_start,
                 stop_end=sr.stop_end, immobility_duration_s=sr.immobility_duration_s,
                 in_visit_immobile_s=base.sum() * dt)
        for name, m in rule_masks.items():
            d[f"rm_{name}_s"] = (m[sl] & base).sum() * dt
        srows.append(d)
    stops = pd.DataFrame(srows)
    stops.insert(0, "epoch_id", epoch_id)
    stops.to_parquet(PER_EPOCH / f"{epoch_id}_stops.parquet")

    # state table: immobile analyzed bins, by in_visit x tslm bin and by tsa bin
    ia = immobile & analyzed
    mua = frame["MUA_zscore"].to_numpy(float)
    theta = frame["theta_power_zscore"].to_numpy(float)
    nl_start = ev_nl_swr + ev_nl_noswr
    # all events (any visit context) for the out-of-visit rates
    ev_any = ev_all.loc[key]
    any_bin = np.clip(np.searchsorted(t, ev_any.event_start_s.to_numpy()), 0, len(t) - 1)
    nl_any = np.zeros(len(t), np.int32)
    np.add.at(nl_any, any_bin, 1)
    tslm_cat = np.digitize(tslm, TSLM_EDGES[1:-1])
    tsa_cat = np.where(in_visit, np.digitize(np.nan_to_num(tsa), TSA_EDGES[1:-1]), -1)
    df = pd.DataFrame(dict(
        in_visit=in_visit[ia], tslm_bin=tslm_cat[ia], tsa_bin=tsa_cat[ia],
        long_visit=(span_bin[ia] > 20), swr=swr_start_bin[ia].astype(int),
        nl_any=nl_any[ia], nl_visit=nl_start[ia], nl_swr=ev_nl_swr[ia],
        nl_noswr=ev_nl_noswr[ia], mua=mua[ia], theta=theta[ia],
        theta_ok=np.isfinite(theta[ia]).astype(int),
    ))
    df["theta"] = df["theta"].fillna(0.0)
    agg = dict(n_bins=("swr", "size"), swr=("swr", "sum"), nl_any=("nl_any", "sum"),
               nl_visit=("nl_visit", "sum"), nl_swr=("nl_swr", "sum"),
               nl_noswr=("nl_noswr", "sum"), mua_sum=("mua", "sum"),
               theta_sum=("theta", "sum"), theta_n=("theta_ok", "sum"))
    s1 = df.groupby(["in_visit", "long_visit", "tslm_bin"]).agg(**agg).reset_index()
    s1["grouping"] = "tslm"
    s2 = df[df.in_visit].groupby(["long_visit", "tsa_bin"]).agg(**agg).reset_index()
    s2["grouping"] = "tsa"
    state = pd.concat([s1, s2], ignore_index=True)
    state["dt"] = dt
    state.insert(0, "epoch_id", epoch_id)
    state.to_parquet(PER_EPOCH / f"{epoch_id}_state.parquet")

    # epoch-wide seconds for the tslm rules (whole epoch, immobile analyzed)
    ep = dict(epoch_id=epoch_id, dt=dt, frame_s=len(t) * dt,
              analyzed_s=analyzed.sum() * dt, immobile_analyzed_s=ia.sum() * dt,
              in_visit_analyzed_s=(analyzed & in_visit).sum() * dt,
              in_visit_immobile_analyzed_s=(ia & in_visit).sum() * dt,
              n_swr_all=int(swr_start_bin[analyzed].sum()),
              n_swr_in_visit=int(swr_start_bin[analyzed & in_visit].sum()),
              n_events_table=int(key.sum()), n_events_selected=len(ev),
              n_events_not_in_visit=n_ev_outside, n_stops_selected=len(st),
              speed_nan_frac=float(np.isnan(speed).mean()))
    for thr in (7, 20, 60):
        ep[f"epoch_tslm_gt_{thr}_immobile_analyzed_s"] = (ia & (tslm > thr)).sum() * dt
    pd.DataFrame([ep]).to_parquet(PER_EPOCH / f"{epoch_id}_epoch.parquet")

    # traces of visits over 20 s, every 10th bin (20 ms)
    long_v = np.flatnonzero(span > 20)
    tr = []
    for v in long_v:
        lo, hi = np.searchsorted(t, [arrival[v] - 30, departure[v] + 30])
        sl = slice(lo, hi, 10)
        well = well_xy[v]
        tr.append(pd.DataFrame(dict(
            visit=v, t=t[sl], t_rel=t[sl] - arrival[v], speed=speed[sl],
            dist_head=np.hypot(hx[sl] - well[0], hy[sl] - well[1]),
            dist_proj=np.hypot(px[sl] - well[0], py[sl] - well[1]),
            hx=hx[sl], hy=hy[sl], excluded=excluded[sl], tslm=tslm[sl],
            mua=mua[sl], theta=theta[sl],
        )))
        # exact event and SWR starts in the window (not downsampled)
        w = (t >= arrival[v] - 30) & (t <= departure[v] + 30)
        tr.append(pd.DataFrame(dict(
            visit=v, kind="swr", t=t[w & swr_start_bin]),
        ))
        ew = ev_any[(ev_any.event_start_s >= arrival[v] - 30) & (ev_any.event_start_s <= departure[v] + 30)]
        tr.append(pd.DataFrame(dict(
            visit=v, kind=np.where(ew.is_swr, "nl_swr", "nl_noswr"), t=ew.event_start_s.to_numpy()),
        ))
    if tr:
        trace = pd.concat(tr, ignore_index=True)
        trace.insert(0, "epoch_id", epoch_id)
        trace.to_parquet(PER_EPOCH / f"{epoch_id}_trace.parquet")


def main(epoch_ids: list[str]) -> None:
    from common import cohort

    c = cohort().set_index("epoch_id")
    for e in epoch_ids:
        row = c.loc[e]
        try:
            run_epoch(e, row.animal, int(row.date), row.epoch)
            print("done", e, flush=True)
        except Exception as exc:  # noqa: BLE001 - logged and listed in the report
            print("FAILED", e, repr(exc), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
