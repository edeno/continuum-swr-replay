"""Contact sheets of video frames for puzzling well visits (READ-ONLY Spyglass / NWB).

For each case (an epoch's visit and a set of times) this reads the epoch's run-camera
video (``spyglass.common.VideoFile``), the video's per-frame timestamps (the NWB
ImageSeries whose object id ``VideoFile`` names), the raw LED positions in pixels (the
NWB ``behavior/position`` spatial series covering the epoch), the analysis head and
projected position in cm (the decode frame), the visit's well (track graph node) and the
Poke DIO bouts (``dio/<nwb>_pokes.parquet``). Frame index -> time is the position of
the frame in the timestamp array; the decoded frame count is checked against the
number of timestamps (written to ``frames/<epoch>/count.json``).

cm -> pixel: an affine map fitted (least squares) from the analysis head position (cm,
interpolated at the LED times) to the midpoint of the two raw LEDs (pixels); its
residual is printed and stored. The port (well node) and the analysis head position
are drawn with it: port = cyan circle, analysis head = magenta dot, raw LEDs = yellow
crosses. Nothing is written to the database.

Usage: python video_sheets.py EPOCH_ID [...]   (cases of those epochs; all if none)
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
# Copied from the long-visit study (read-only inputs stay there; frames are cached here).
ROOT = Path("/cumulus/edeno/continuum-swr-replay-long-visits/.claude/research/2026-12-03-long-visits")
FRAMES = HERE / "frames"
SHEETS = HERE / "sheets"
PROC = Path("/cumulus/edeno/continuum-swr-replay/Processed-Data")

# (group, epoch_id, visit, extra)
CASES = [
    ("A", "peanut20201125_14_r7_HPC", 147, {}),
    ("A", "j1620210707_14_r7_HPC", 105, {}),
    ("A", "chimi20200214_02_r1_HPC", 42, {}),
    ("A", "senor20201105_11_r5_HPC", 127, {}),
    ("A", "wilbur20210403_06_r3_HPC", 42, {}),
    ("A", "chimi20200214_04_r2_HPC", 119, {}),
    ("B", "wilbur20210326_03_r1_HPC", 82, {}),
    ("B", "chimi20200221_08_r4_HPC", 0, {}),
    ("B", "j1620210708_14_r7_HPC", 4, {}),
    ("C", "j1620210706_12_r6_HPC", 129, {}),
    ("C", "chimi20200214_04_r2_HPC", 121, {}),
    ("C", "chimi20200214_04_r2_HPC", 114, {}),
    ("C", "chimi20200213_06_r3_HPC", 238, {}),
    ("D", "j1620210707_16_r8_HPC", 70, {}),
    ("D", "senor20201105_04_r2_HPC", 86, {}),
    ("E", "j1620210706_12_r6_HPC", 38, {}),
    ("E", "j1620210706_12_r6_HPC", 62, {}),
    ("E", "chimi20200214_04_r2_HPC", 24, {}),
    ("E", "chimi20200214_04_r2_HPC", 26, {}),
    ("E", "peanut20201125_14_r7_HPC", 83, {}),
    ("E", "peanut20201125_14_r7_HPC", 122, {}),
]


# ----------------------------------------------------------------------------- epoch data
def load_epoch(epoch_id: str) -> dict:
    """Everything one epoch's sheets need, read-only."""
    from spyglass.common import Nwbfile, VideoFile
    import pynwb

    v = pd.read_parquet(ROOT / "tables/all_visits.parquet")
    v = v[v.epoch_id == epoch_id].set_index("visit")
    nwb_file_name = v.nwb_file_name.iloc[0]
    epoch_num = int(v.epoch_number.iloc[0])
    vf = (VideoFile & {"nwb_file_name": nwb_file_name, "epoch": epoch_num}).fetch(as_dict=True)
    assert len(vf) <= 1, vf
    io = pynwb.NWBHDF5IO(Nwbfile.get_abs_path(nwb_file_name), "r", load_namespaces=True)
    nwb = io.read()
    if vf:
        series = nwb.objects[vf[0]["video_file_object_id"]]
        frame_t = np.asarray(series.timestamps[:], float)
        # VideoFile.get_abs_path's copy under /stelmo/nwb/video (the external_file path may be unreadable)
        video_path = str(Path("/stelmo/nwb/video") / Path(series.external_file[0]).name)
        if not Path(video_path).exists():
            video_path = series.external_file[0]
    else:
        # No VideoFile row and no ImageSeries (senor20201030, senor20201104): the run video
        # by its file name; frame times from the LED series overlapping the decode frame
        # (one LED sample per video frame; the decoded frame count is checked against it).
        stem = nwb_file_name.replace("_.nwb", "")
        animal, date = stem[:-8], stem[-8:]
        video_path = f"/stelmo/nwb/video/{date}_{animal}_{v.epoch.iloc[0]}.1.h264"
        assert Path(video_path).exists(), video_path
        f0, f1 = float(v.frame_start.iloc[0]), float(v.frame_end.iloc[0])
        frame_t = None
        for name, sser in nwb.processing["behavior"]["position"].spatial_series.items():
            ts = np.asarray(sser.timestamps[:], float)
            if np.nanmin(ts) <= f0 + 60 and np.nanmax(ts) >= f1 - 60:
                frame_t = ts
                break
        assert frame_t is not None, "no LED series covers the epoch"
    # raw LED pixel positions: the spatial series overlapping the video's time span
    pos = nwb.processing["behavior"]["position"].spatial_series
    leds = {}
    for name, s in pos.items():
        ts = np.asarray(s.timestamps[:], float)
        fin = ts[np.isfinite(ts)]
        if len(fin) and fin[0] < frame_t[-1] and fin[-1] > frame_t[0] and abs(fin[0] - frame_t[0]) < 60:
            led = name.split("_series")[0]
            xy = np.asarray(s.data[:], float)
            if xy.shape[1] == 6:
                # peanut20201202: one series per epoch with columns video_frame_ind,
                # non_repeat_timestamp_labels, xloc, yloc, xloc2, yloc2 -> two LEDs
                leds[led + "_led1"] = (ts, xy[:, 2:4], float(s.conversion), name + "[2:4]")
                leds[led + "_led2"] = (ts, xy[:, 4:6], float(s.conversion), name + "[4:6]")
            else:
                leds[led] = (ts, xy, float(s.conversion), name)
    io.close()
    # Frame time: the LED series' timestamps when it has one sample per video frame (Trodes
    # tracked the LEDs on these frames, and the analysis position uses these times); a NaN
    # timestamp is filled by linear interpolation over the index. Otherwise the ImageSeries'.
    frame_t_video = frame_t
    led_ts = next(iter(leds.values()))[0]
    if len(led_ts) == len(frame_t_video):
        k = np.arange(len(led_ts))
        ok = np.isfinite(led_ts)
        frame_t = np.interp(k, k[ok], led_ts[ok])
        time_source = "led_series"
    else:
        time_source = "image_series"
    for name in list(leds):
        ts, xy, conv, sname = leds[name]
        ok = np.isfinite(ts)
        leds[name] = (ts[ok], xy[ok], conv, sname)
    frame = pd.read_pickle(PROC / f"{epoch_id}_80_data_over_time.pkl")[
        ["head_position_x", "head_position_y", "projected_x_position", "projected_y_position", "head_speed"]
    ]
    with open(PROC / "replay_content/_session_cache/comrie_photogate_trials_v4" / f"{epoch_id}.pkl", "rb") as f:
        graph = pickle.load(f)["track_graph"]
    dio = pd.read_parquet(ROOT / "dio" / f"{nwb_file_name.replace('_.nwb', '')}_pokes.parquet")
    dio["port"] = dio.event_name.str[4:].astype(int) - 1
    return dict(epoch_id=epoch_id, visits=v, video_path=video_path, frame_t=frame_t, frame_t_video=frame_t_video,
                time_source=time_source, leds=leds, frame=frame,
                graph=graph, dio=dio, nwb_file_name=nwb_file_name, epoch_num=epoch_num)


def fit_cm_to_px(ep: dict) -> tuple[np.ndarray, dict]:
    """Affine map [x_cm, y_cm, 1] @ A -> [x_px, y_px] from analysis head (cm) to LED midpoint (px)."""
    names = sorted(ep["leds"])
    ts = ep["leds"][names[0]][0]
    pts = [ep["leds"][n][1] for n in names if len(ep["leds"][n][0]) == len(ts)]
    mid = np.nanmean(np.stack(pts), axis=0)
    t = ep["frame"].index.to_numpy(float)
    hx = np.interp(ts, t, ep["frame"].head_position_x.to_numpy(), left=np.nan, right=np.nan)
    hy = np.interp(ts, t, ep["frame"].head_position_y.to_numpy(), left=np.nan, right=np.nan)
    ok = np.isfinite(hx) & np.isfinite(hy) & np.isfinite(mid).all(1) & (mid > 0).all(1)
    X = np.c_[hx[ok], hy[ok], np.ones(ok.sum())]
    A, *_ = np.linalg.lstsq(X, mid[ok], rcond=None)
    res = np.linalg.norm(X @ A - mid[ok], axis=1)
    # refit without gross outliers (LED misdetections)
    keep = res < np.percentile(res, 90)
    A, *_ = np.linalg.lstsq(X[keep], mid[ok][keep], rcond=None)
    res = np.linalg.norm(X @ A - mid[ok], axis=1)
    conv = ep["leds"][names[0]][2]
    info = dict(n=int(ok.sum()), residual_px_median=float(np.median(res)), residual_px_p90=float(np.percentile(res, 90)),
                A=A.tolist(), px_per_cm_from_conversion=1 / (conv * 100), led_series=[ep["leds"][n][3] for n in names])
    return A, info


# ----------------------------------------------------------------------------- frames
def extract_frames(ep: dict, wanted: set[int]) -> dict[int, np.ndarray]:
    """Decode the video sequentially once; keep the wanted frames (cached as JPEG); count frames."""
    d = FRAMES / ep["epoch_id"]
    d.mkdir(parents=True, exist_ok=True)
    have = {int(p.stem) for p in d.glob("*.jpg")}
    count_file = d / "count.json"
    todo = set(wanted) - have
    if todo or not count_file.exists():
        cap = cv2.VideoCapture(ep["video_path"])
        i = 0
        last = max(todo) if todo and count_file.exists() else None
        while True:
            ok = cap.grab()
            if not ok:
                break
            if i in todo:
                ok, img = cap.retrieve()
                cv2.imwrite(str(d / f"{i:07d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            i += 1
            if last is not None and i > last:
                break
        cap.release()
        if last is None:
            assert i > 0, f"no frame decoded from {ep['video_path']}"
            if i != len(ep["frame_t"]):
                print("FRAME COUNT MISMATCH", ep["epoch_id"], i, len(ep["frame_t"]), flush=True)
            count_file.write_text(json.dumps(dict(decoded_frames=i, timestamps=len(ep["frame_t"]),
                                                  video=ep["video_path"])))
    return {i: cv2.imread(str(d / f"{i:07d}.jpg")) for i in wanted}


# ----------------------------------------------------------------------------- times per case
def bouts_of(ep, port, a, d):
    b = ep["dio"]
    return b[(b.port == port) & (b.end_time >= a) & (b.start_time <= d)].sort_values("start_time")


def beam_at(bouts, t):
    return bool(((bouts.start_time <= t) & (bouts.end_time >= t)).any())


def dists(ep, port, times):
    wx, wy = ep["graph"].nodes[port]["pos"]
    f = ep["frame"]
    i = np.clip(np.searchsorted(f.index.to_numpy(), times), 0, len(f) - 1)
    r = f.iloc[i]
    return (np.hypot(r.head_position_x - wx, r.head_position_y - wy).to_numpy(),
            np.hypot(r.projected_x_position - wx, r.projected_y_position - wy).to_numpy(),
            r.head_position_x.to_numpy(), r.head_position_y.to_numpy(), r.head_speed.to_numpy())


def case_times(group, ep, visit):
    """Requested times (absolute s) as a list of (section, time)."""
    r = ep["visits"].loc[visit]
    a, d, port = float(r.arrival_time), float(r.departure_time), int(r.port)
    b = bouts_of(ep, port, a - 1, d + 1)
    f = ep["frame"].loc[a:d]
    tt = f.index.to_numpy()
    beam = np.zeros(len(tt), bool)
    for s, e in zip(b.start_time, b.end_time):
        beam |= (tt >= s) & (tt <= e)
    hd, pdist, *_ = dists(ep, port, tt) if len(tt) else (np.array([]),) * 2
    out = []
    notes = {}
    if group == "A":
        m = beam & (hd > 15) & (pdist > 15)
        if not m.any():
            m = beam & (hd > 15)
        t_star = float(tt[np.argmax(m)]) if m.any() else a + (d - a) / 2
        notes["puzzle_t_rel"] = t_star - a
        out += [("context", x) for x in (a - 1.0, a, a + 0.5)]
        out += [("dense", x) for x in np.arange(t_star - 1.0, t_star + 2.01, 0.15)]
        out += [("context", x) for x in (d, d + 1.0)]
    elif group == "B":
        end = min(d, a + 4.6)
        out += [("dense", x) for x in np.arange(a - 0.4, end + 0.41, 0.2)]
        if d > end + 0.4:
            out += [("after", x) for x in np.linspace(end + 1, d + 0.5, 5)]
    elif group == "C":
        step = max(15.0, (d - a) / 24)
        out += [("overview", x) for x in np.arange(a, d + 0.1, step)] + [("overview", d + 2.0)]
        # dense 1: middle of the longest beam break (if any), dense 2: middle of the longest
        # immobile stretch without a beam break
        if len(b):
            bb = b.assign(dur=b.end_time.clip(upper=d) - b.start_time.clip(lower=a)).sort_values("dur")
            c1 = float((bb.start_time.iloc[-1] + bb.end_time.iloc[-1]) / 2)
            notes["dense_beam_center_rel"] = c1 - a
            notes["longest_break_s"] = float(bb.dur.iloc[-1])
            out += [("dense_beam", x) for x in np.arange(c1 - 5, c1 + 5, 1.0)]
        nb = ~beam
        runs, start = [], None
        for i, x in enumerate(nb):
            if x and start is None:
                start = i
            if (not x or i == len(nb) - 1) and start is not None:
                runs.append((start, i))
                start = None
        if runs:
            s0, s1 = max(runs, key=lambda r: r[1] - r[0])
            c2 = float((tt[s0] + tt[s1]) / 2)
            notes["dense_nobeam_center_rel"] = c2 - a
            notes["longest_nobeam_s"] = float(tt[s1] - tt[s0])
            out += [("dense_nobeam", x) for x in np.arange(c2 - 5, c2 + 5, 1.0)]
    elif group == "D":
        step = max(2.0, (d - a) / 30)
        out += [("excursion", x) for x in np.arange(a - 2, d + 2.1, step)]
    elif group == "E":
        out += [("ref", x) for x in np.arange(a - 1.5, d + 1.01, 0.25)]
    return out, notes


# ----------------------------------------------------------------------------- drawing
def stretch(img):
    """Brighten the dark run-camera frames: gamma 0.5 (LEDs saturate either way)."""
    return (255 * (img.astype(float) / 255) ** 0.5).astype(np.uint8)


def to_px(A, x, y):
    return np.array([x, y, 1.0]) @ A


def draw_tile(img, ep, A, port, t, a, bouts, crop_center, half, tile_w, label_extra="", show_crop=False):
    img = img.copy()
    wx, wy = ep["graph"].nodes[port]["pos"]
    pw = to_px(A, wx, wy)
    hd, pdist, hx, hy, spd = dists(ep, port, np.array([t]))
    ph = to_px(A, hx[0], hy[0])
    cv2.circle(img, (int(round(pw[0])), int(round(pw[1]))), 12, (255, 255, 0), 1, cv2.LINE_AA)
    for led, (ts, xy, _, _) in ep["leds"].items():
        j = int(np.clip(np.searchsorted(ts, t), 0, len(ts) - 1))
        if np.isfinite(xy[j]).all() and (xy[j] > 0).all():
            cv2.drawMarker(img, (int(xy[j][0]), int(xy[j][1])), (0, 255, 255), cv2.MARKER_TILTED_CROSS, 5, 1)
    if np.isfinite(ph).all():
        cv2.circle(img, (int(round(ph[0])), int(round(ph[1]))), 2, (255, 0, 255), -1, cv2.LINE_AA)
    H, W = img.shape[:2]
    if show_crop:
        cx, cy = crop_center
        cv2.rectangle(img, (int(cx - half), int(cy - half)), (int(cx + half), int(cy + half)), (0, 200, 0), 2)
        tile = cv2.resize(img, (tile_w, int(round(tile_w * H / W))))
    else:
        cx, cy = crop_center
        x0, y0 = int(max(0, min(W - 2 * half, cx - half))), int(max(0, min(H - 2 * half, cy - half)))
        tile = cv2.resize(img[y0:y0 + 2 * half, x0:x0 + 2 * half], (tile_w, tile_w), interpolation=cv2.INTER_CUBIC)
    broken = beam_at(bouts, t)
    band = np.full((44, tile.shape[1], 3), 255, np.uint8)
    col = (0, 0, 220) if broken else (0, 0, 0)
    cv2.putText(band, f"{t - a:+.2f} s  {'BEAM' if broken else 'no beam'}{label_extra}", (4, 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    cv2.putText(band, f"head {hd[0]:.0f} cm  proj {pdist[0]:.0f} cm  v {spd[0]:.0f}", (4, 37),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1, cv2.LINE_AA)
    return np.vstack([band, tile])


def make_sheet(ep, A, group, visit, sections, notes, out, contrast):
    r = ep["visits"].loc[visit]
    a, d, port = float(r.arrival_time), float(r.departure_time), int(r.port)
    bouts = bouts_of(ep, port, a - 10, d + 10)
    ft = ep["frame_t"]
    idx = [int(np.clip(np.searchsorted(ft, t), 1, len(ft) - 1)) for _, t in sections]
    idx = [i - 1 if abs(ft[i - 1] - t) < abs(ft[i] - t) else i for i, (_, t) in zip(idx, sections)]
    imgs = extract_frames(ep, set(idx))
    wx, wy = ep["graph"].nodes[port]["pos"]
    pw = to_px(A, wx, wy)
    half = {"A": 130, "B": 140, "C": 110, "D": 300, "E": 100}[group]
    # crop: C on the port itself; otherwise shifted toward the track centre so the arm is in view
    cxc = to_px(A, *ep["graph"].nodes[9]["pos"])
    center = pw + (cxc - pw) * {"C": 0.0, "D": 0.5}.get(group, 0.25)
    ncol, tile_w = 6, 255
    tiles = []
    first = imgs[idx[0]]
    full = first if not contrast else stretch(first)
    tiles.append(draw_tile(full, ep, A, port, ft[idx[0]], a, bouts, center, half, tile_w, "  FULL", show_crop=True))
    # the same crop at a moment when the animal is far (> 80 cm) from this port: the empty port
    ref_i = empty_port_frame(ep, port, a)
    if ref_i is not None:
        img = extract_frames(ep, {ref_i})[ref_i]
        img = img if not contrast else stretch(img)
        tiles.append(draw_tile(img, ep, A, port, ft[ref_i], a, bouts, center, half, tile_w, "  EMPTY-PORT REF"))
    prev_sec = None
    for (sec, _), i in zip(sections, idx):
        img = imgs[i] if not contrast else stretch(imgs[i])
        extra = f"  [{sec}]" if sec != prev_sec else ""
        prev_sec = sec
        tiles.append(draw_tile(img, ep, A, port, ft[i], a, bouts, center, half, tile_w, extra))
    th = max(t.shape[0] for t in tiles)
    tiles = [np.vstack([t, np.full((th - t.shape[0], tile_w, 3), 255, np.uint8)]) if t.shape[0] < th else t for t in tiles]
    while len(tiles) % ncol:
        tiles.append(np.full((th, tile_w, 3), 255, np.uint8))
    rows = [np.hstack([np.pad(t, ((3, 3), (3, 3), (0, 0)), constant_values=255) for t in tiles[k:k + ncol]])
            for k in range(0, len(tiles), ncol)]
    grid = np.vstack(rows)
    title = (f"{group}: {ep['epoch_id']} visit {visit}  port {port}  {'rewarded' if r.is_reward else 'omission'}  "
             f"span {d - a:.1f} s  bouts {int(r.n_physical_poke_bouts)}  crop {2 * half}px sq"
             f"{'  contrast-stretched' if contrast else ''}")
    sub = ("cyan circle = port (well node); magenta = analysis head position; yellow + = raw LEDs; "
           "time from arrival; BEAM = this port's beam broken at the frame. " +
           "  ".join(f"{k}={v:.1f}" for k, v in notes.items()))
    head = np.full((56, grid.shape[1], 3), 255, np.uint8)
    cv2.putText(head, title, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(head, sub[:220], (6, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 60, 60), 1, cv2.LINE_AA)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack([head, grid]))
    return dict(frames=idx)


def empty_port_frame(ep, port, a):
    """A frame index within 300 s of arrival when the head is > 80 cm from the port (nearest in time)."""
    f = ep["frame"].iloc[::50]
    wx, wy = ep["graph"].nodes[port]["pos"]
    far = np.hypot(f.head_position_x - wx, f.head_position_y - wy) > 80
    t = f.index.to_numpy()[far.to_numpy()]
    t = t[np.abs(t - a) < 300]
    if not len(t):
        return None
    return int(np.argmin(np.abs(ep["frame_t"] - t[np.argmin(np.abs(t - a))])))


CONTRAST = True  # set after looking at raw frames: the run-camera frames are dark


def run(epoch_ids):
    for epoch_id in epoch_ids:
        cases = [c for c in CASES if c[1] == epoch_id]
        ep = load_epoch(epoch_id)
        A, info = fit_cm_to_px(ep)
        print(epoch_id, "fit", json.dumps({k: (v if k != "A" else np.round(v, 3).tolist()) for k, v in info.items()}),
              flush=True)
        # all frames of this epoch in one decoding pass
        plan = []
        for group, _, visit, _ in cases:
            sections, notes = case_times(group, ep, visit)
            plan.append((group, visit, sections, notes))
        ft = ep["frame_t"]
        allidx = set()
        for _, _, sections, _ in plan:
            for _, t in sections:
                allidx.add(int(np.argmin(np.abs(ft - t))))
        # 60 frames of fast running spread over the epoch, for check_alignment.py
        sp = ep["frame"].head_speed.iloc[::250]
        fast = sp.index.to_numpy()[(sp > 30).to_numpy()]
        for t in fast[np.linspace(0, len(fast) - 1, 60).astype(int)] if len(fast) else []:
            allidx.add(int(np.argmin(np.abs(ft - t))))
        for group, _, visit, _ in cases:
            r = ep["visits"].loc[visit]
            ref_i = empty_port_frame(ep, int(r.port), float(r.arrival_time))
            if ref_i is not None:
                allidx.add(ref_i)
        extract_frames(ep, allidx | {0})
        for group, visit, sections, notes in plan:
            if group == "C":
                ov = [s for s in sections if s[0] == "overview"]
                dn = [s for s in sections if s[0] != "overview"]
                make_sheet(ep, A, group, visit, ov, notes, SHEETS / f"{group}_{epoch_id}_v{visit}_overview.png", CONTRAST)
                make_sheet(ep, A, group, visit, dn, notes, SHEETS / f"{group}_{epoch_id}_v{visit}_dense.png", CONTRAST)
            else:
                make_sheet(ep, A, group, visit, sections, notes, SHEETS / f"{group}_{epoch_id}_v{visit}.png", CONTRAST)
            print(" sheet", group, visit, notes, flush=True)
        (FRAMES / epoch_id / "fit.json").write_text(json.dumps(info))
        print(epoch_id, "count", (FRAMES / epoch_id / "count.json").read_text(), flush=True)


if __name__ == "__main__":
    ids = sys.argv[1:] or sorted({c[1] for c in CASES})
    run(ids)
