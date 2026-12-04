"""G sensitivity: 'time since the last movement' when a movement must last >= M s.

Uses the 20 ms traces of visits over 20 s (per_epoch/*_trace.parquet), with the
trace window starting 30 s before arrival (so tslm values are lower bounds
when stillness started earlier). M = 0 reproduces the base rule (any sample
>= 4 cm/s). Writes tables/G_tslm_sensitivity_long_visits.csv.
"""

import numpy as np
import pandas as pd
from common import PER_EPOCH, SPEED_THRESHOLD, TABLES


def tslm_with_min_move(t, speed, min_move):
    moving = speed >= SPEED_THRESHOLD
    if min_move > 0:
        d = np.diff(np.r_[0, moving.astype(np.int8), 0])
        starts, stops = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        keep = np.zeros_like(moving)
        for s, e in zip(starts, stops):
            if t[e - 1] - t[s] >= min_move:
                keep[s:e] = True
        moving = keep
    idx = np.arange(len(t))
    last = np.maximum.accumulate(np.where(moving, idx, -1))
    return np.where(last >= 0, t - t[np.maximum(last, 0)], t - t[0])


rows = []
for f in sorted(PER_EPOCH.glob("*_trace.parquet")):
    tr = pd.read_parquet(f)
    tr = tr[tr["kind"].isna()]
    for v, g in tr.groupby("visit"):
        g = g.sort_values("t")
        inside = (g.t_rel >= 0).to_numpy()
        span_end = g.t_rel.max() - 30
        inside &= (g.t_rel <= span_end).to_numpy()
        dt = float(np.median(np.diff(g.t)))
        for m in (0.0, 0.1, 0.25, 0.5, 1.0):
            ts = tslm_with_min_move(g.t.to_numpy(), g.speed.to_numpy(), m)
            immobile = (g.speed < SPEED_THRESHOLD).to_numpy()
            r = dict(epoch_id=f.name.replace("_trace.parquet", ""), visit=v, min_move_s=m)
            for thr in (7, 20, 60):
                r[f"s_tslm_gt_{thr}"] = ((ts > thr) & inside & immobile).sum() * dt
            rows.append(r)
o = pd.DataFrame(rows)
o.to_csv(TABLES / "G_tslm_sensitivity_long_visits_by_visit.csv", index=False)
s = o.groupby("min_move_s")[["s_tslm_gt_7", "s_tslm_gt_20", "s_tslm_gt_60"]].sum()
s["visits_with_any_gt_60"] = o.assign(x=o.s_tslm_gt_60 > 0).groupby("min_move_s").x.sum()
s.to_csv(TABLES / "G_tslm_sensitivity_long_visits.csv")
print(s.round(1))
