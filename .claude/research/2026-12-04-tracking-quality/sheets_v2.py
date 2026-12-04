"""Video rows for the revised rule's checks (read-only). One row per case, one cropped frame per
requested time; the band shows only the tile's letter (a, b, c, ...), not the time or whether the
raw frame was rejected, so each frame is judged on what it shows. The key (letter -> moment) is in
tables/v2_video_cases.csv. Marks as sheets.py: magenta = analysis head, yellow = raw NWB LEDs
(not the position source in DLC epochs), cyan = wells, thick = the poked well.

Cases (seeded where sampled, seed 20261207):
- B2: every filled-in stretch holding a far first poke (one row per stretch): 1 s before its
  start, start, poke, middle, end, 1 s after its end; far first pokes in no stretch: poke - 2,
  -1, 0, +1, +3, +5 s.
- C: every impossible-speed event not inside an A or B interval: -3, -1.5, -0.5, 0, +0.5, +1.5, +3 s.
- L: filled-in stretches with a later poke bout > 10 cm from the port not in A or B: 6 of 26
  (one per epoch first, seeded): -3, -1, bout, stretch end + 1, +3 s.
Writes sheets/v2_<group>_<k>.png (10 rows each). Usage: python sheets_v2.py [N_WORKERS]
"""

from __future__ import annotations

import json
import string
import sys
from multiprocessing import get_context

import cv2
import numpy as np
import pandas as pd
from common import FRAMES, SHEETS, TABLES

TILE = 250
ROWS = 10


def make_cases() -> pd.DataFrame:
    rng = np.random.default_rng(20261207)
    rows = []
    b2 = pd.read_csv(TABLES / "v2_b2_stretches.csv")
    ins = b2[b2.in_stretch].drop_duplicates(["epoch_id", "stretch_start_s"])
    for k, r in enumerate(ins.itertuples()):
        s, e, p = r.stretch_start_s, r.stretch_end_s, r.arrival_time
        rows.append(dict(case=f"B2_{k:02d}", group="B2", epoch_id=r.epoch_id, port=r.port,
                         label=f"visit {r.visit} dist {r.head_dist_at_poke:.0f} cm dur {r.stretch_duration_s:.1f} s",
                         keys=["start-1", "start", "poke", "middle", "end", "end+1"],
                         times=[s - 1, s, p, (s + e) / 2, e, e + 1]))
    for k, r in enumerate(b2[~b2.in_stretch].itertuples()):
        p = r.arrival_time
        rows.append(dict(case=f"B2x_{k:02d}", group="B2", epoch_id=r.epoch_id, port=r.port,
                         label=f"visit {r.visit} dist {r.head_dist_at_poke:.0f} cm NOT in a stretch",
                         keys=["poke-2", "poke-1", "poke", "poke+1", "poke+3", "poke+5"],
                         times=[p - 2, p - 1, p, p + 1, p + 3, p + 5]))
    c = pd.read_csv(TABLES / "v2_c_events.csv")
    for k, r in enumerate(c[~c.in_A_or_B].itertuples()):
        off = [-3, -1.5, -0.5, 0, 0.5, 1.5, 3]
        rows.append(dict(case=f"C_{k:02d}", group="C", epoch_id=r.epoch_id, port=-1, label=r.what,
                         keys=[f"{o:+g}" for o in off], times=[r.t0 + o for o in off]))
    lp = pd.read_csv(TABLES / "v2_later_poke_stretches.csv")
    lp = lp[~lp.in_A_or_B].drop_duplicates(["epoch_id", "stretch_start"])
    pick = [int(rng.choice(g.index)) for _, g in lp.groupby("epoch_id")]
    pick = [pick[i] for i in sorted(rng.choice(len(pick), size=min(6, len(pick)), replace=False))]
    for k, i in enumerate(pick):
        r = lp.loc[i]
        rows.append(dict(case=f"L_{k:02d}", group="L", epoch_id=r.epoch_id, port=int(r.port),
                         label=f"bout {int(r.bout_in_visit)} dist {r.dist_start:.0f} cm {r.bout_class} "
                               f"stretch {r.stretch_duration:.2f} s",
                         keys=["-3", "-1", "bout", "end+1", "+3"],
                         times=[r.bout_start - 3, r.bout_start - 1, r.bout_start, r.stretch_end + 1, r.bout_start + 3]))
    d = pd.DataFrame(rows)
    d["letters"] = [list(string.ascii_lowercase[: len(t)]) for t in d.times]
    out = d.copy()
    for col in ("keys", "times", "letters"):
        out[col] = out[col].map(json.dumps)
    out.to_csv(TABLES / "v2_video_cases.csv", index=False)
    return d


def case_row(case: dict) -> np.ndarray:
    import sheets

    ep = sheets.load_epoch(case["epoch_id"])
    ft = ep["frame_t"]
    idx = [int(np.argmin(np.abs(ft - t))) for t in case["times"]]
    imgs = sheets.grab(ep, set(idx))
    k, f, s = ep["px_per_cm"], ep["frame"], sheets.SCALE
    tiles = []
    for letter, i in zip(case["letters"], idx):
        j = int(np.clip(np.searchsorted(f.index.to_numpy(), ft[i]), 0, len(f) - 1))
        pts = [np.array([f.head_position_x.iloc[j], f.head_position_y.iloc[j]]) * k]
        if case["port"] >= 0:
            pts.append(np.array(ep["wells"][case["port"]]) * k)
        r = int(np.clip(np.searchsorted(ep["traw"], ft[i]), 0, len(ep["traw"]) - 1))
        mid = (ep["l1"][r] + ep["l2"][r]) / 2
        if np.isfinite(mid).all():
            pts.append(mid)
        pts = np.array(pts)
        frame = sheets.tile(imgs[i], ep, ft[i], ft[i], int(case["port"]))[22:]
        lo, hi = pts.min(0) * s, pts.max(0) * s
        half = max(420 * s / 2, (hi - lo).max() / 2 + 130 * s)
        cx, cy = (lo + hi) / 2
        H, W = frame.shape[:2]
        x0 = int(np.clip(cx - half, 0, max(W - 2 * half, 0)))
        y0 = int(np.clip(cy - half, 0, max(H - 2 * half, 0)))
        crop = cv2.resize(frame[y0:y0 + int(2 * half), x0:x0 + int(2 * half)], (TILE, TILE),
                          interpolation=cv2.INTER_AREA)
        cv2.putText(crop, letter, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(crop)
    row = np.hstack([np.pad(t, ((1, 1), (1, 1), (0, 0)), constant_values=255) for t in tiles])
    head = np.full((20, row.shape[1], 3), 235, np.uint8)
    cv2.putText(head, f"{case['case']} {case['epoch_id']} {case['label']}"[:140], (4, 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([head, row])


if __name__ == "__main__":
    cases = make_cases()
    recs = cases.to_dict("records")
    with get_context("spawn").Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as pool:
        rows = pool.map(case_row, recs)
    for grp in cases.group.unique():
        ix = [i for i, r in enumerate(recs) if r["group"] == grp]
        for k in range(0, len(ix), ROWS):
            part = [rows[i] for i in ix[k:k + ROWS]]
            w = max(p.shape[1] for p in part)
            part = [np.pad(p, ((3, 3), (0, w - p.shape[1]), (0, 0)), constant_values=255) for p in part]
            name = SHEETS / f"v2_{grp}_{k // ROWS}.png"
            cv2.imwrite(str(name), np.vstack(part))
            print(name.name, flush=True)
