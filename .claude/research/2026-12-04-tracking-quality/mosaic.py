"""One review image per signature: each sampled case is a row of 5 cropped frames
(times 0, 2, 4, 6, 8 of the case's 9 sheet times), from the frames sheets.py cached.

Crop: square around the analysis head, the raw LED midpoint and the poked well (at
least 400 px, 120 px margin), resized to 300 px. Same marks as sheets.py. Writes
sheets/mosaic_<signature>[_<k>].png. Usage: python mosaic.py [N_WORKERS]
"""

from __future__ import annotations

import json
import sys
from multiprocessing import get_context

import cv2
import numpy as np
import pandas as pd
from common import FRAMES, SHEETS, TABLES

TILE = 300
PICK = [0, 2, 4, 6, 8]
ROWS_PER_IMAGE = 10


def case_row(case: dict) -> np.ndarray:
    import sheets

    ep = sheets.load_epoch(case["epoch_id"])
    ft = ep["frame_t"]
    times = json.loads(case["times"])
    k = ep["px_per_cm"]
    f = ep["frame"]
    tiles = []
    for t in [times[i] for i in PICK]:
        i = int(np.argmin(np.abs(ft - t)))
        img = cv2.imread(str(FRAMES / case["epoch_id"] / f"{i:07d}.jpg"))
        j = int(np.clip(np.searchsorted(f.index.to_numpy(), ft[i]), 0, len(f) - 1))
        pts = [np.array([f.head_position_x.iloc[j], f.head_position_y.iloc[j]]) * k]
        r = int(np.clip(np.searchsorted(ep["traw"], ft[i]), 0, len(ep["traw"]) - 1))
        mid = (ep["l1"][r] + ep["l2"][r]) / 2
        if np.isfinite(mid).all():
            pts.append(mid)
        if case["port"] >= 0:
            pts.append(np.array(ep["wells"][case["port"]]) * k)
        pts = np.array(pts)
        full = sheets.tile(img, ep, ft[i], case["t_ref"], int(case["port"]))  # band + scaled frame
        band, frame = full[:22], full[22:]
        s = sheets.SCALE
        lo, hi = pts.min(0) * s, pts.max(0) * s
        half = max(400 * s / 2, (hi - lo).max() / 2 + 120 * s)
        cx, cy = (lo + hi) / 2
        H, W = frame.shape[:2]
        x0, y0 = int(np.clip(cx - half, 0, max(W - 2 * half, 0))), int(np.clip(cy - half, 0, max(H - 2 * half, 0)))
        crop = frame[y0:y0 + int(2 * half), x0:x0 + int(2 * half)]
        crop = cv2.resize(crop, (TILE, TILE), interpolation=cv2.INTER_AREA)
        band = cv2.resize(band, (TILE, 22)) if band.shape[1] != TILE else band
        b = np.full((22, TILE, 3), 255, np.uint8)
        b[:, : min(TILE, band.shape[1])] = band[:, :TILE]
        tiles.append(np.vstack([b, crop]))
    row = np.hstack([np.pad(t, ((1, 1), (1, 1), (0, 0)), constant_values=255) for t in tiles])
    head = np.full((20, row.shape[1], 3), 235, np.uint8)
    cv2.putText(head, f"{case['case_id']} {case['epoch_id']} {case['title']}"[:150], (4, 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([head, row])


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    cases = pd.read_csv(TABLES / "video_cases.csv")
    recs = cases.to_dict("records")
    with get_context("spawn").Pool(n) as pool:
        rows = pool.map(case_row, recs)
    for sig in cases.signature.unique():
        idx = [i for i, r in enumerate(recs) if r["signature"] == sig]
        for k in range(0, len(idx), ROWS_PER_IMAGE):
            part = [rows[i] for i in idx[k:k + ROWS_PER_IMAGE]]
            img = np.vstack([np.pad(r, ((3, 3), (0, 0), (0, 0)), constant_values=255) for r in part])
            name = f"mosaic_{sig}" + (f"_{k // ROWS_PER_IMAGE}" if len(idx) > ROWS_PER_IMAGE else "") + ".png"
            cv2.imwrite(str(SHEETS / name), img)
            print(name, flush=True)
