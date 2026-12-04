"""Contact sheets of run-camera frames for sampled flagged intervals and controls (read-only).

Adapted from the long-visit analysis's ``video/video_sheets.py``. For each case
(``tables/video_cases.csv``, made by ``sample_cases.py``) it reads the epoch's video
(``spyglass.common.VideoFile`` -> the NWB ImageSeries -> the .h264 file), the
per-frame times (the raw LED series' timestamps when it has one sample per video
frame, else the ImageSeries'), the raw LEDs (pixels) and the analysis head position
(cm, the decode frame). cm -> pixel is the raw series' conversion
(px = cm / (conversion * 100)), exact because the analysis position is the scaled
LED centroid (``per_epoch.py`` reproduces it to < 0.01 cm median).

Drawn on each full frame (gamma 0.5, scaled 0.6): magenta filled circle = analysis
head position; yellow crosses = the two raw LEDs; cyan circles = the six wells, the
poked well thick. The band gives time from the case's reference time, the analysis
speed, the distance between the analysis head and the raw LED midpoint, and REJ when
the raw frame was rejected (interpolated) upstream.

Writes ``sheets/<signature>_<n>_<epoch_id>.png``. Nothing is written to the database.
Usage: python sheets.py [N_WORKERS]
"""

from __future__ import annotations

import json
import pickle
import sys
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from common import FRAMES, SHEETS, TABLES, dot_path

SCALE = 0.6
NCOL = 3


def load_epoch(epoch_id: str) -> dict:
    import h5py
    import pynwb
    from spyglass.common import Nwbfile, VideoFile

    from continuum_swr_replay.analysis.event_tables.prepare_data import behavioral_context_cache_path
    from per_epoch import load_raw, reproduce

    src = pd.read_csv(TABLES / "position_sources.csv").set_index("epoch_id").loc[epoch_id]
    nwb_file_name = src.nwb_file_name
    epoch_num = int(src.epoch.split("_")[0])
    vf = (VideoFile & {"nwb_file_name": nwb_file_name, "epoch": epoch_num}).fetch(as_dict=True)
    path = Nwbfile.get_abs_path(nwb_file_name)
    traw, l1, l2, conv, layout = load_raw(path, src.raw_series.split(";"))
    if len(vf) == 1:
        with pynwb.NWBHDF5IO(path, "r", load_namespaces=True) as io:
            series = io.read().objects[vf[0]["video_file_object_id"]]
            frame_t = np.asarray(series.timestamps[:], float)
            ext = series.external_file[0]
        video = Path("/stelmo/nwb/video") / Path(ext).name
        video = str(video) if video.exists() else ext
        time_source = "image_series"
    else:
        # no VideoFile row (senor20201030, senor20201104): the video by its name; frame i at the raw LED
        # series' sample i, accepted only if the decoded frame count equals the LED sample count
        assert len(vf) == 0, vf
        stem = nwb_file_name.replace("_.nwb", "")
        animal, date = stem[:-8], stem[-8:]
        video = f"/stelmo/nwb/video/{date}_{animal}_{src.epoch}.1.h264"
        cap = cv2.VideoCapture(video)
        n = 0
        while cap.grab():
            n += 1
        cap.release()
        assert n == len(traw), (video, n, len(traw))
        frame_t = traw.copy()
        time_source = "led_series_by_count"
    if len(traw) == len(frame_t):
        k = np.arange(len(traw))
        ok = np.isfinite(traw)
        frame_t = np.interp(k, k[ok], traw[ok])
        time_source = "led_series"
    ok = np.isfinite(traw)
    traw, l1, l2 = traw[ok], l1[ok], l2[ok]
    rej = reproduce(traw, l1 * conv * 100, l2 * conv * 100)["rejected"]
    frame = pd.read_pickle(dot_path(epoch_id))[["head_position_x", "head_position_y", "head_speed"]]
    with behavioral_context_cache_path({"session_id": epoch_id}).open("rb") as f:
        graph = pickle.load(f)["track_graph"]
    wells = {n: graph.nodes[n]["pos"] for n in range(6)}
    return dict(epoch_id=epoch_id, video=video, frame_t=frame_t, time_source=time_source, traw=traw, l1=l1, l2=l2,
                rej=rej, px_per_cm=1 / (conv * 100), frame=frame, wells=wells)


def grab(ep: dict, wanted: set[int]) -> dict[int, np.ndarray]:
    d = FRAMES / ep["epoch_id"]
    d.mkdir(parents=True, exist_ok=True)
    todo = {i for i in wanted if not (d / f"{i:07d}.jpg").exists()}
    if todo:
        cap = cv2.VideoCapture(ep["video"])
        i, last = 0, max(todo)
        while i <= last and cap.grab():
            if i in todo:
                _, img = cap.retrieve()
                tmp = d / f"{i:07d}.tmp.jpg"
                cv2.imwrite(str(tmp), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                tmp.rename(d / f"{i:07d}.jpg")
            i += 1
        cap.release()
    return {i: cv2.imread(str(d / f"{i:07d}.jpg")) for i in wanted if (d / f"{i:07d}.jpg").exists()}


def tile(img, ep, t, t_ref, port):
    img = (255 * (img.astype(float) / 255) ** 0.5).astype(np.uint8)
    k = ep["px_per_cm"]
    for n, (x, y) in ep["wells"].items():
        cv2.circle(img, (int(x * k), int(y * k)), 14, (255, 255, 0), 3 if n == port else 1, cv2.LINE_AA)
    j = int(np.clip(np.searchsorted(ep["traw"], t), 0, len(ep["traw"]) - 1))
    for led in (ep["l1"][j], ep["l2"][j]):
        if not np.isfinite(led).all():
            continue
        cv2.drawMarker(img, (int(led[0]), int(led[1])), (0, 255, 255), cv2.MARKER_TILTED_CROSS, 14, 2)
    f = ep["frame"]
    i = int(np.clip(np.searchsorted(f.index.to_numpy(), t), 0, len(f) - 1))
    hx, hy, sp = f.head_position_x.iloc[i], f.head_position_y.iloc[i], f.head_speed.iloc[i]
    cv2.circle(img, (int(hx * k), int(hy * k)), 7, (255, 0, 255), -1, cv2.LINE_AA)
    mid = (ep["l1"][j] + ep["l2"][j]) / 2 / k
    dmid = float(np.hypot(mid[0] - hx, mid[1] - hy))
    img = cv2.resize(img, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    band = np.full((22, img.shape[1], 3), 255, np.uint8)
    txt = f"{t - t_ref:+.2f}s v{sp:.0f} head-LED {dmid:.0f}cm{' REJ' if ep['rej'][j] else ''}"
    cv2.putText(band, txt, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200) if ep["rej"][j] else (0, 0, 0), 1,
                cv2.LINE_AA)
    return np.vstack([band, img])


def epoch_sheets(epoch_id: str) -> list[str]:
    try:
        return _epoch_sheets(epoch_id)
    except Exception as err:  # report and go on with the other epochs
        return [f"FAILED {epoch_id}: {err!r}"]


def _epoch_sheets(epoch_id: str) -> list[str]:
    cases = pd.read_csv(TABLES / "video_cases.csv")
    cases = cases[cases.epoch_id == epoch_id]
    ep = load_epoch(epoch_id)
    ft = ep["frame_t"]
    plans = []
    for c in cases.itertuples():
        times = json.loads(c.times)
        idx = [int(np.argmin(np.abs(ft - t))) for t in times]
        plans.append((c, times, idx))
    imgs = grab(ep, {i for _, _, idx in plans for i in idx})
    out = []
    for c, times, idx in plans:
        tiles = [tile(imgs[i], ep, ft[i], c.t_ref, int(c.port) if c.port >= 0 else -1) for i in idx if i in imgs]
        while len(tiles) % NCOL:
            tiles.append(np.full_like(tiles[0], 255))
        rows = [np.hstack([np.pad(t, ((2, 2), (2, 2), (0, 0)), constant_values=255) for t in tiles[k:k + NCOL]])
                for k in range(0, len(tiles), NCOL)]
        grid = np.vstack(rows)
        head = np.full((40, grid.shape[1], 3), 255, np.uint8)
        cv2.putText(head, f"{c.case_id}: {c.signature} {epoch_id} {c.title}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(head, "magenta=analysis head  yellow x=raw LEDs  cyan=wells (thick=poked)  REJ=raw frame "
                    f"interpolated upstream; frame times: {ep['time_source']}", (6, 34), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (60, 60, 60), 1, cv2.LINE_AA)
        p = SHEETS / f"{c.case_id}_{epoch_id}.png"
        cv2.imwrite(str(p), np.vstack([head, grid]))
        out.append(str(p))
    return out


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    ids = sorted(pd.read_csv(TABLES / "video_cases.csv").epoch_id.unique())
    with get_context("spawn").Pool(n) as pool:  # forked workers could not decode the video
        for paths in pool.imap_unordered(epoch_sheets, ids):
            print("\n".join(paths), flush=True)
