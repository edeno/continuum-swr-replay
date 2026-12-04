"""Blind video check of the turned-around rule (READ-ONLY Spyglass / NWB / video).

``sample``: a seeded sample (seed 20261204) of poke bouts from tables/bouts_all.parquet:
  F  flagged turned-around: 8 per animal;
  R  not flagged, random: 5 per animal;
  H  not flagged, hard (head 6-12 cm from the port point or |angle| 60-90 deg): 4 per animal;
  N  far (> 12 cm) but not reversed (|angle| <= 90 deg): up to 3 per animal.
Each gets a blind code (C001...) in shuffled order; the key is tables/video_sample.csv.

``sheets``: for every sampled bout two frames (bout start + 0.03 s and bout middle),
cropped around the port, drawn with the port (cyan circle) and the raw LEDs (yellow +)
only, labeled with the code alone (no distance, angle or class). Frames are decoded per
epoch in parallel (one process per epoch, --jobs). Sheets: video/blind_sheets/*.png.

``sample2``: a second, fresh sample (seed 20261205) for the final rule (classify.py),
excluding every bout of the first sample: T turned_around, 5 per animal; X excluded by
the refinements (position_interpolated or candidate_no_prior_real), 2 per animal; Q
real but hard (as H), 2 per animal. Codes D001...; key tables/video_sample_2.csv.

Usage: python validate_video.py sample | sample2
       python validate_video.py sheets [--jobs N] [--second]
"""

from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TABLES = HERE.parent / "tables"
TILES = HERE / "tiles"
SEED = 20261204


def sample():
    b = pd.read_parquet(TABLES / "bouts_all.parquet")
    rng = np.random.default_rng(SEED)
    hard = (~b.ta_candidate) & (((b.dist_port_median > 6) & (b.dist_port_median <= 12))
                                 | ((b.abs_angle_deg > 60) & (b.abs_angle_deg <= 90)))
    groups = {"F": (b.ta_candidate, 8), "R": (~b.ta_candidate & ~hard & ~b.far_not_reversed, 5),
              "H": (hard & ~b.far_not_reversed, 4), "N": (b.far_not_reversed, 3)}
    picks = []
    for g, (m, n) in groups.items():
        for a, sub in b[m].groupby("animal"):
            k = min(n, len(sub))
            idx = rng.choice(sub.index.to_numpy(), size=k, replace=False)
            picks.append(b.loc[idx].assign(group=g))
    s = pd.concat(picks)
    s = s.iloc[rng.permutation(len(s))].reset_index(drop=True)
    s["code"] = [f"C{i + 1:03d}" for i in range(len(s))]
    cols = ["code", "group", "epoch_id", "animal", "visit", "port", "bout_idx", "bout_in_visit", "n_bouts_visit",
            "start_time", "end_time", "dur", "arrival_time", "dist_port_median", "abs_angle_deg", "ta_candidate",
            "is_reward"]
    s[cols].to_csv(TABLES / "video_sample.csv", index=False)
    print(s.groupby(["group", "animal"]).size().unstack(fill_value=0))
    print("epochs", s.epoch_id.nunique())


def sample2():
    b = pd.read_parquet(TABLES / "bouts_classified.parquet")
    first = pd.read_csv(TABLES / "video_sample.csv")
    b = b[~b.set_index(["epoch_id", "bout_idx"]).index.isin(first.set_index(["epoch_id", "bout_idx"]).index)]
    rng = np.random.default_rng(SEED + 1)
    hard = b.bout_class.eq("real") & (((b.dist_port_median > 6) & (b.dist_port_median <= 12))
                                      | ((b.abs_angle_deg > 60) & (b.abs_angle_deg <= 90)))
    groups = {"T": (b.turned_around, 5),
              "X": (b.bout_class.isin(["position_interpolated", "candidate_no_prior_real"]), 2),
              "Q": (hard, 2)}
    picks = []
    for g, (m, n) in groups.items():
        for a, sub in b[m].groupby("animal"):
            k = min(n, len(sub))
            idx = rng.choice(sub.index.to_numpy(), size=k, replace=False)
            picks.append(b.loc[idx].assign(group=g))
    s = pd.concat(picks)
    s = s.iloc[rng.permutation(len(s))].reset_index(drop=True)
    s["code"] = [f"D{i + 1:03d}" for i in range(len(s))]
    cols = ["code", "group", "bout_class", "epoch_id", "animal", "visit", "port", "bout_idx", "bout_in_visit",
            "n_bouts_visit", "start_time", "end_time", "dur", "arrival_time", "dist_port_median", "abs_angle_deg",
            "lin_rms_cm", "is_reward"]
    s[cols].to_csv(TABLES / "video_sample_2.csv", index=False)
    print(s.groupby(["group", "animal"]).size().unstack(fill_value=0))
    print("epochs", s.epoch_id.nunique())


def epoch_tiles(args):
    epoch_id, rows = args
    sys.path.insert(0, str(HERE))
    import video_sheets as vs

    vs.FRAMES = HERE / "frames"
    try:
        ep = vs.load_epoch(epoch_id)
        A, info = vs.fit_cm_to_px(ep)
    except Exception as ex:  # report and go on: the sheet shows the code as missing
        print("FAILED", epoch_id, repr(ex), flush=True)
        return epoch_id, None
    ft = ep["frame_t"]
    want = {}
    for r in rows.itertuples():
        for tag, t in (("start", r.start_time + min(0.03, r.dur / 2)), ("mid", (r.start_time + r.end_time) / 2)):
            want[(r.code, tag)] = int(np.argmin(np.abs(ft - t)))
    imgs = vs.extract_frames(ep, set(want.values()))
    TILES.mkdir(exist_ok=True)
    for r in rows.itertuples():
        port = int(r.port)
        pw = vs.to_px(A, *ep["graph"].nodes[port]["pos"])
        cxc = vs.to_px(A, *ep["graph"].nodes[9]["pos"])
        center = pw + (cxc - pw) * 0.25
        bouts = vs.bouts_of(ep, port, r.start_time - 5, r.end_time + 5)
        for tag in ("start", "mid"):
            i = want[(r.code, tag)]
            img = vs.stretch(imgs[i])
            # draw port and raw LEDs only; no analysis position (blind)
            img = img.copy()
            cv2.circle(img, (int(round(pw[0])), int(round(pw[1]))), 12, (255, 255, 0), 1, cv2.LINE_AA)
            for led, (ts, xy, _, _) in ep["leds"].items():
                j = int(np.clip(np.searchsorted(ts, ft[i]), 0, len(ts) - 1))
                if np.isfinite(xy[j]).all() and (xy[j] > 0).all():
                    cv2.drawMarker(img, (int(xy[j][0]), int(xy[j][1])), (0, 255, 255), cv2.MARKER_TILTED_CROSS, 5, 1)
            H, W = img.shape[:2]
            half = 130
            x0 = int(max(0, min(W - 2 * half, center[0] - half)))
            y0 = int(max(0, min(H - 2 * half, center[1] - half)))
            tile = cv2.resize(img[y0:y0 + 2 * half, x0:x0 + 2 * half], (255, 255), interpolation=cv2.INTER_CUBIC)
            band = np.full((24, 255, 3), 255, np.uint8)
            beam = vs.beam_at(bouts, ft[i])
            cv2.putText(band, f"{r.code} {tag} {'BEAM' if beam else 'no beam'}", (4, 17), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 0, 220) if beam else (0, 0, 0), 1, cv2.LINE_AA)
            cv2.imwrite(str(TILES / f"{r.code}_{tag}.png"), np.vstack([band, tile]))
    print("done", epoch_id, len(rows), f"fit residual {info['residual_px_median']:.1f}px", flush=True)
    return epoch_id, len(rows)


def sheets(jobs, name="video_sample.csv", out=None):
    s = pd.read_csv(TABLES / name)
    todo = [(e, g) for e, g in s.groupby("epoch_id")]
    todo.sort(key=lambda x: -len(x[1]))
    with Pool(jobs) as pool:
        for res in pool.imap_unordered(epoch_tiles, todo):
            print(res, flush=True)
    assemble(name, out)


def assemble(name="video_sample.csv", out=None):
    s = pd.read_csv(TABLES / name)
    OUT = out or HERE / "blind_sheets"
    OUT.mkdir(exist_ok=True)
    blank = np.full((279, 255, 3), 255, np.uint8)
    per_row, rows_per_sheet = 3, 5
    codes = list(s.code)
    for k in range(0, len(codes), per_row * rows_per_sheet):
        rows = []
        chunk = codes[k:k + per_row * rows_per_sheet]
        for r in range(0, len(chunk), per_row):
            tiles = []
            for c in chunk[r:r + per_row]:
                for tag in ("start", "mid"):
                    p = TILES / f"{c}_{tag}.png"
                    tiles.append(cv2.imread(str(p)) if p.exists() else blank)
            while len(tiles) < 2 * per_row:
                tiles.append(blank)
            rows.append(np.hstack([np.pad(t, ((3, 3), (3 if i % 2 == 0 else 0, 12 if i % 2 else 0), (0, 0)),
                                          constant_values=255) for i, t in enumerate(tiles)]))
        cv2.imwrite(str(OUT / f"blind_{k // (per_row * rows_per_sheet) + 1:02d}.png"), np.vstack(rows))


if __name__ == "__main__":
    if sys.argv[1] == "sample":
        sample()
    elif sys.argv[1] == "sample2":
        sample2()
    elif sys.argv[1] == "assemble":
        assemble()
    else:
        jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 4
        if "--second" in sys.argv:
            sheets(jobs, "video_sample_2.csv", HERE / "blind_sheets_2")
        else:
            sheets(jobs)
