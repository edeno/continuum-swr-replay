"""Check the frame-index -> time alignment of the decoded video (read-only).

Trodes tracked the head LEDs on these same video frames, so decoded frame i must show
the LEDs where the raw LED series says they are. For every cached frame taken while the
animal moves fast (head speed > 20 cm/s), detect the LED blob (saturated red or green
pixels within 60 px of the tracked LED midpoint) and compare its centroid with the LED
midpoint (a) at LED sample i + k (by index) and (b) at the LED sample nearest the
frame's ImageSeries timestamp, shifted by k samples, for k = -15..15. The k with the
smallest median distance is the offset (0 = aligned). Also reports LED-series minus
ImageSeries timestamps.

Usage: python check_alignment.py EPOCH_ID [...]
"""

from __future__ import annotations

import json
import sys

import cv2
import numpy as np

from video_sheets import CASES, FRAMES, load_epoch


def led_centroid(img, guess, radius=60):
    b, g, r = [img[..., c].astype(int) for c in range(3)]
    mask = ((r > 200) & (r - g > 60)) | ((g > 200) & (g - r > 60))
    yy, xx = np.nonzero(mask)
    near = np.hypot(xx - guess[0], yy - guess[1]) < radius
    if near.sum() < 5:
        return None
    return np.array([xx[near].mean(), yy[near].mean()])


def check(epoch_id):
    """Index offset between decoded frames and LED samples, and the two timestamp arrays' offset."""
    ep = load_epoch(epoch_id)
    names = sorted(ep["leds"])
    ts = ep["leds"][names[0]][0]
    mid = np.nanmean(np.stack([ep["leds"][n][1] for n in names]), axis=0)
    fv = ep["frame_t_video"]
    n = min(len(ts), len(fv))
    dt_ts = ts[:n] - fv[:n]
    sp = ep["frame"].head_speed
    ks = np.arange(-15, 16)
    e_idx, e_time = [], []
    for p in sorted((FRAMES / epoch_id).glob("*.jpg")):
        i = int(p.stem)
        if i < 15 or i >= min(len(ts), len(fv)) - 15:
            continue
        j = int(np.clip(np.searchsorted(sp.index.to_numpy(), fv[i]), 0, len(sp) - 1))
        if not sp.iloc[j] > 20:
            continue
        lt = int(np.argmin(np.abs(ts - fv[i])))  # LED sample nearest the frame's ImageSeries time
        if not np.isfinite(mid[lt]).all():
            continue
        c = led_centroid(cv2.imread(str(p)), mid[lt])
        if c is None:
            continue
        e_idx.append([np.hypot(*(mid[i + k] - c)) for k in ks])
        e_time.append([np.hypot(*(mid[min(max(lt + k, 0), len(mid) - 1)] - c)) for k in ks])
    def summ(e):
        e = np.array(e)
        med = np.nanmedian(e, axis=0) if len(e) else np.full(len(ks), np.nan)
        return np.round(med, 2).tolist(), (int(ks[np.nanargmin(med)]) if len(e) else None)
    mi, bi = summ(e_idx)
    mt, bt = summ(e_time)
    out = dict(epoch_id=epoch_id, n_led_samples=len(ts), n_video_timestamps=len(fv), time_source=ep["time_source"],
               led_minus_video_ts_s=dict(min=float(np.nanmin(dt_ts)), median=float(np.nanmedian(dt_ts)),
                                         max=float(np.nanmax(dt_ts))),
               n_frames=len(e_idx), offsets=ks.tolist(),
               by_index_median_px=mi, best_index_offset=bi,
               by_image_series_time_median_px=mt, best_time_offset_frames=bt)
    print(json.dumps(out), flush=True)
    (FRAMES / epoch_id / "alignment.json").write_text(json.dumps(out))


if __name__ == "__main__":
    for e in sys.argv[1:] or sorted({c[1] for c in CASES}):
        check(e)
