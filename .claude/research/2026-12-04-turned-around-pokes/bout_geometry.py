"""Head geometry during every poke (beam-break) bout of one epoch (read-only).

Inputs (all read-only):
- the decode frame ``<epoch>_80_data_over_time.pkl`` (2 ms grid): head position (cm),
  head_orientation (rad, the position pipeline's), head speed;
- the session cache entry (track graph: well nodes 0-5 and junctions, cm);
- the Poke DIO fragments already read from Spyglass by the long-visit study
  (``long-visits/dio/<nwb stem>_pokes.parquet``), merged into physical bouts with the
  project's own ``trials.get_poke_in_poke_out_times`` (touching fragments only);
- the visits of ``long-visits/tables/all_visits.parquet`` (cached port experiences).

Per bout: port, start, end, the visit it belongs to (by time and port), and, over the
frame samples inside the bout: head distance from the well node (median, min, at start),
head direction relative to the "into the port" direction (the leaf arm's direction from
its patch junction to the well), as a circular mean and the median absolute angle.
Also writes a 20 ms-stride per-sample table of in-bout samples.

Writes per_epoch/<epoch>_bouts.parquet and per_epoch/<epoch>_samples.parquet.

Usage: python bout_geometry.py EPOCH_ID [...]
"""

from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from continuum_swr_replay.data_loaders.trials import (
    POKE_EVENT_TO_WELL,
    get_poke_in_poke_out_times,
)

HERE = Path(__file__).resolve().parent
PER_EPOCH = HERE / "per_epoch"
PER_EPOCH.mkdir(exist_ok=True)
LV = Path(
    "/cumulus/edeno/continuum-swr-replay-long-visits/.claude/research/2026-12-03-long-visits"
)
PROC = Path("/cumulus/edeno/continuum-swr-replay/Processed-Data")
CACHE = PROC / "replay_content/_session_cache/comrie_photogate_trials_v4"
WELL_JUNCTION = {0: 6, 1: 6, 2: 7, 3: 7, 4: 8, 5: 8}
SAMPLE_STRIDE = 10  # 2 ms bins -> 20 ms per stored sample


def wrap(a: np.ndarray) -> np.ndarray:
    return np.angle(np.exp(1j * a))


def run(epoch_id: str, visits: pd.DataFrame) -> None:
    t0 = time.time()
    v = visits[visits.epoch_id == epoch_id].sort_values("arrival_time")
    nwb = v.nwb_file_name.iloc[0]
    f = pd.read_pickle(PROC / f"{epoch_id}_80_data_over_time.pkl")[
        ["head_position_x", "head_position_y", "head_orientation", "head_speed",
         "head_velocity_x", "head_velocity_y"]
    ]
    t = f.index.to_numpy(float)
    hx, hy = f.head_position_x.to_numpy(), f.head_position_y.to_numpy()
    ho, spd = f.head_orientation.to_numpy(), f.head_speed.to_numpy()
    # orientation check: during fast running, head direction should match movement direction
    fast = (spd > 20) & np.isfinite(ho)
    dmove = wrap(ho[fast] - np.arctan2(f.head_velocity_y.to_numpy()[fast], f.head_velocity_x.to_numpy()[fast]))
    z = np.exp(1j * dmove).mean()
    ori_offset, ori_R = float(np.angle(z)), float(abs(z))

    with open(CACHE / f"{epoch_id}.pkl", "rb") as fh:
        graph = pickle.load(fh)["track_graph"]
    pos = {n: np.asarray(graph.nodes[n]["pos"], float) for n in graph.nodes}
    into = {w: np.arctan2(*(pos[w] - pos[WELL_JUNCTION[w]])[::-1]) for w in range(6)}

    dio = pd.read_parquet(LV / "dio" / f"{nwb.replace('_.nwb', '')}_pokes.parquet")
    bouts = get_poke_in_poke_out_times(dio[["event_name", "start_time", "end_time"]])
    bouts["port"] = bouts.event_name.map(POKE_EVENT_TO_WELL).astype(int)
    bouts = bouts.sort_values("start_time").reset_index(drop=True)

    # assign each bout to a visit of this epoch (same port, inside [arrival, departure])
    bouts["visit"] = -1
    for r in v.itertuples():
        m = (bouts.port == r.port) & (bouts.start_time >= r.arrival_time - 1e-9) & (
            bouts.end_time <= r.departure_time + 1e-9)
        bouts.loc[m, "visit"] = r.visit
    bouts = bouts[bouts.visit >= 0].reset_index(drop=True)
    nb = bouts.groupby("visit").size()
    exp = v.set_index("visit").n_physical_poke_bouts
    mismatch = int((nb.reindex(exp.index, fill_value=0) != exp).sum())

    rows, samples = [], []
    for i, b in bouts.iterrows():
        w = int(b.port)
        lo, hi = np.searchsorted(t, b.start_time), np.searchsorted(t, b.end_time, side="right")
        if hi <= lo:  # bout shorter than a bin: nearest sample
            lo = int(np.clip(np.searchsorted(t, b.start_time), 0, len(t) - 1))
            hi = lo + 1
        sl = slice(lo, hi)
        d = np.hypot(hx[sl] - pos[w][0], hy[sl] - pos[w][1])
        a = wrap(ho[sl] - into[w])
        ok = np.isfinite(d) & np.isfinite(a)
        zz = np.exp(1j * a[ok]).mean() if ok.any() else np.nan
        rows.append(dict(
            bout_idx=i, n_samples=int(ok.sum()),
            dist_median=float(np.median(d[ok])) if ok.any() else np.nan,
            head_x_median=float(np.median(hx[sl][ok])) if ok.any() else np.nan,
            head_y_median=float(np.median(hy[sl][ok])) if ok.any() else np.nan,
            dist_min=float(d[ok].min()) if ok.any() else np.nan,
            dist_start=float(d[ok][0]) if ok.any() else np.nan,
            angle_mean=float(np.angle(zz)) if ok.any() else np.nan,
            angle_R=float(abs(zz)) if ok.any() else np.nan,
            abs_angle_median=float(np.median(np.abs(a[ok]))) if ok.any() else np.nan,
            speed_median=float(np.nanmedian(spd[sl])),
            in_frame=bool(b.start_time >= t[0] and b.end_time <= t[-1]),
        ))
        k = np.arange(lo, hi, SAMPLE_STRIDE)
        if len(k):
            samples.append(pd.DataFrame(dict(
                bout_idx=i, time=t[k], x=hx[k], y=hy[k], dist=np.hypot(hx[k] - pos[w][0], hy[k] - pos[w][1]),
                angle=wrap(ho[k] - into[w]), speed=spd[k])))
    out = pd.concat([bouts, pd.DataFrame(rows).set_index("bout_idx")], axis=1)
    out.insert(0, "epoch_id", epoch_id)
    vv = v.set_index("visit")
    out["arrival_time"] = out.visit.map(vv.arrival_time)
    out["departure_time"] = out.visit.map(vv.departure_time)
    out["is_reward"] = out.visit.map(vv.is_reward)
    out["reward_on_time"] = out.visit.map(vv.reward_on_time)
    out["bout_in_visit"] = out.groupby("visit").cumcount()
    out["n_bouts_visit"] = out.visit.map(nb)
    out["well_x"] = out.port.map(lambda w: pos[w][0])
    out["well_y"] = out.port.map(lambda w: pos[w][1])
    out["into_angle"] = out.port.map(into)
    out["ori_offset"], out["ori_R"], out["bout_count_mismatch"] = ori_offset, ori_R, mismatch
    out.to_parquet(PER_EPOCH / f"{epoch_id}_bouts.parquet")
    s = pd.concat(samples, ignore_index=True)
    s.insert(0, "epoch_id", epoch_id)
    s.to_parquet(PER_EPOCH / f"{epoch_id}_samples.parquet")
    print(epoch_id, len(out), "bouts", len(s), "samples", "mismatch", mismatch,
          f"ori_offset {ori_offset:.2f} R {ori_R:.2f}", f"{time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    visits = pd.read_parquet(LV / "tables/all_visits.parquet")
    ids = sys.argv[1:] or sorted(visits.epoch_id.unique())
    for e in ids:
        if (PER_EPOCH / f"{e}_bouts.parquet").exists():
            continue
        run(e, visits)
