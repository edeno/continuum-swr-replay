"""Per-epoch pass: tracking-quality features of one epoch (read-only).

Reads, for one epoch:
- the raw LED positions (pixels, ~30 Hz) from the raw NWB file with h5py
  (``processing/behavior/position``, the series named in
  ``tables/position_sources.csv``; two layouts: two 2-column ``led_0/led_1``
  series, or one 6-column series ``video_frame_ind, non_repeat_timestamp_labels,
  xloc, yloc, xloc2, yloc2``);
- the decode frame through ``analyzed_time.read_dot_with_swr_source`` (2 ms grid:
  head and projected position in cm, head speed, ``in_excluded_time``);
- the session cache's port experiences (well visits) and track graph.

It reproduces the upstream rule that made the analysis position
(``spyglass.common.common_position.IntervalPositionInfo.calculate_position_info``
with ``default_decoding``: LED pairs >= 9 cm apart and LED speed > 300 cm/s set to
NaN, NaN (missing) LED samples and these linearly interpolated with no length limit, 0.125 s trailing moving
average, linear upsampling to 500 Hz, centroid of the LEDs) and checks the
reproduction against the decode frame's head position.

Writes ``per_epoch/<epoch_id>_*.parquet``:
- ``raw_runs``: runs of rejected raw frames (the stretches the upstream rule
  interpolated over), runs of frozen raw frames (both LEDs pixel-identical to the
  previous frame), camera timestamp gaps;
- ``raw_steps``: single-frame steps of the accepted LED midpoint over 10 cm, and
  head-direction flips over 150 degrees between accepted frames;
- ``frame_runs``: runs on the 2 ms grid of head speed > 100 cm/s, of the stored position
  more than 5 cm from the reproduction (``source_mismatch``), and of head more
  than 10 cm from its projection on the track graph;
- ``visits``: each visit's first poke: head and projected distance from the well at
  the first poke-in, and the nearest head distance within 1 s after it;
- ``state``: the 2 ms grid decimated to 20 ms: analyzed, immobile, moving, in a visit;
- ``check``: reproduction residuals and counts.

Layouts: two 2-column series, one 4-column (xloc, yloc, xloc2, yloc2) or one 6-column series.

Usage: python per_epoch.py EPOCH_ID [EPOCH_ID ...]
"""

from __future__ import annotations

import json
import pickle
import sys
import time as _time

import bottleneck
import h5py
import numpy as np
import pandas as pd
from common import PER_EPOCH, SPEED_THRESHOLD, TABLES, cohort, dot_path
from position_tools import get_angle, get_distance, get_speed, interpolate_nan

from continuum_swr_replay.analysis.event_definition.analyzed_time import read_dot_with_swr_source
from continuum_swr_replay.analysis.event_tables.prepare_data import (
    behavioral_context_cache_path,
    cached_port_experiences,
)

MAX_SEP_CM = 9.0  # default_decoding max_separation
MAX_SPEED = 300.0  # default_decoding max_speed (cm/s)
SPEED_SIGMA = 0.1  # default_decoding speed_smoothing_std_dev (s)
SMOOTH_S = 0.125  # default_decoding position_smoothing_duration (s)
STEP_CM = 10.0
FLIP_DEG = 150.0
FAST_CMS = 100.0
OFF_TRACK_CM = 10.0
DECIMATE = 10  # 2 ms -> 20 ms for the state table
RESID_CM = 5.0  # stored analysis position vs the reproduction from the raw LEDs
POKE_FAR_CM = 10.0  # head distance from the well at a visit's first poke-in


def runs(mask: np.ndarray) -> np.ndarray:
    """(n_runs, 2) start/stop indices (stop exclusive) of True runs."""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return np.c_[np.flatnonzero(d == 1), np.flatnonzero(d == -1)]


def load_raw(nwb_path: str, series: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, str]:
    """Frame times (s), LED 1 and LED 2 (pixels, (n, 2)), conversion (m/px), layout."""
    with h5py.File(nwb_path, "r") as f:
        g = f["processing/behavior/position"]
        if len(series) == 1:
            s = g[series[0]]
            d = s["data"][:].astype(float)
            desc = s.attrs["description"]
            assert desc.endswith("xloc, yloc, xloc2, yloc2") and d.shape[1] in (4, 6), (desc, d.shape)
            j = d.shape[1] - 4
            return (s["timestamps"][:], d[:, j:j + 2], d[:, j + 2:j + 4], float(s["data"].attrs["conversion"]),
                    f"{d.shape[1]}col")
        a, b = (g[n] for n in sorted(series))
        ta, tb = a["timestamps"][:], b["timestamps"][:]
        assert np.array_equal(ta, tb, equal_nan=True)
        ca, cb = float(a["data"].attrs["conversion"]), float(b["data"].attrs["conversion"])
        assert ca == cb
        return ta, a["data"][:].astype(float), b["data"][:].astype(float), ca, "2x2col"


def reproduce(t: np.ndarray, l1: np.ndarray, l2: np.ndarray) -> dict:
    """The upstream rule (IntervalPositionInfo.calculate_position_info), with its masks."""
    fs = 1 / np.median(np.diff(t))
    l1, l2 = l1.copy(), l2.copy()
    missing = ~(np.isfinite(l1).all(1) & np.isfinite(l2).all(1))
    sep = get_distance(l1, l2)
    too_sep = sep >= MAX_SEP_CM
    l1[too_sep] = np.nan
    l2[too_sep] = np.nan
    s1 = get_speed(l1, t, sigma=SPEED_SIGMA, sampling_frequency=fs)
    s2 = get_speed(l2, t, sigma=SPEED_SIGMA, sampling_frequency=fs)
    too_fast = (s1 > MAX_SPEED) | (s2 > MAX_SPEED)
    l1[too_fast] = np.nan
    l2[too_fast] = np.nan
    l1i, l2i = interpolate_nan(l1), interpolate_nan(l2)
    w = int(SMOOTH_S * fs)
    l1s = bottleneck.move_mean(l1i, window=w, axis=0, min_count=1)
    l2s = bottleneck.move_mean(l2i, window=w, axis=0, min_count=1)
    return dict(sep=sep, missing=missing, too_sep=too_sep, too_fast=too_fast & ~too_sep & ~missing,
                rejected=too_sep | too_fast | missing,
                centroid=(l1s + l2s) / 2)


def run_epoch(epoch_id: str, nwb_file_name: str, series: list[str]) -> dict:
    t_start = _time.time()
    frame = read_dot_with_swr_source(dot_path(epoch_id))
    tf = frame.index.to_numpy(float)
    hx, hy = frame.head_position_x.to_numpy(float), frame.head_position_y.to_numpy(float)
    px, py = frame.projected_x_position.to_numpy(float), frame.projected_y_position.to_numpy(float)
    speed = frame.head_speed.to_numpy(float)
    excluded = frame.in_excluded_time.to_numpy(bool)
    dtf = float(np.median(np.diff(tf)))

    pe = cached_port_experiences(epoch_id).reset_index(drop=True)
    with behavioral_context_cache_path({"session_id": epoch_id}).open("rb") as f:
        graph = pickle.load(f)["track_graph"]
    arrival, departure = pe.arrival_time.to_numpy(float), pe.departure_time.to_numpy(float)
    vi = np.searchsorted(arrival, tf, side="right") - 1
    in_visit = (vi >= 0) & (tf < departure[np.clip(vi, 0, None)])

    # ---------------------------------------------------------------- raw
    from spyglass.common import Nwbfile  # path lookup only

    traw, l1px, l2px, conv, layout = load_raw(Nwbfile.get_abs_path(nwb_file_name), series)
    ok_t = np.isfinite(traw)
    n_nan_t = int((~ok_t).sum())
    traw, l1px, l2px = traw[ok_t], l1px[ok_t], l2px[ok_t]
    k = conv * 100  # px -> cm
    l1, l2 = l1px * k, l2px * k
    rep = reproduce(traw, l1, l2)
    # reproduction vs the decode frame (the stored IntervalPositionInfo interpolated onto the decode grid)
    cx = np.interp(tf, traw, rep["centroid"][:, 0])
    cy = np.interp(tf, traw, rep["centroid"][:, 1])
    resid = np.hypot(cx - hx, cy - hy)

    win = (traw >= tf[0] - 1) & (traw <= tf[-1] + 1)
    ti, rej = traw[win], rep["rejected"][win]
    too_sep, too_fast, missing = rep["too_sep"][win], rep["too_fast"][win], rep["missing"][win]
    L1, L2, L1px, L2px = l1[win], l2[win], l1px[win], l2px[win]
    mid = (L1 + L2) / 2
    dt_raw = float(np.median(np.diff(ti)))

    # analysis head at raw frame times
    hxi = np.interp(ti, tf, hx, left=np.nan, right=np.nan)
    hyi = np.interp(ti, tf, hy, left=np.nan, right=np.nan)

    rows = []
    # rejected runs (interpolated by the upstream rule)
    for a, b in runs(rej):
        pre, post = max(a - 1, 0), min(b, len(ti) - 1)
        disp = float(np.hypot(*(mid[post] - mid[pre]))) if not (rej[pre] or rej[post]) else np.nan
        rows.append(dict(kind="rejected", start_s=ti[a], end_s=ti[b - 1] + dt_raw, n_frames=b - a,
                         duration_s=ti[b - 1] + dt_raw - ti[a], frac_too_sep=too_sep[a:b].mean(),
                         frac_missing=missing[a:b].mean(),
                         displacement_cm=disp, median_sep_cm=float(np.median(rep["sep"][win][a:b])),
                         frozen_frac=float(np.mean(np.all(np.diff(np.c_[L1px, L2px][max(a - 1, 0):b], axis=0) == 0, 1)))
                         if b - a > 0 else np.nan))
    # frozen runs: both LEDs identical to the previous frame
    same = np.r_[False, np.all(np.diff(np.c_[L1px, L2px], axis=0) == 0, axis=1)]
    for a, b in runs(same):
        s0 = a - 1  # the frame they repeat
        post = min(b, len(ti) - 1)
        release = float(np.hypot(*(mid[post] - mid[s0]))) if b < len(ti) else np.nan
        rows.append(dict(kind="frozen", start_s=ti[s0], end_s=ti[b - 1] + dt_raw, n_frames=b - s0,
                         duration_s=ti[b - 1] + dt_raw - ti[s0], frac_rejected=float(rej[s0:b].mean()),
                         release_step_cm=release, median_sep_cm=float(rep["sep"][win][s0]),
                         head_move_cm=float(np.nanmax(np.hypot(hxi[s0:b] - hxi[s0], hyi[s0:b] - hyi[s0])))))
    # camera timestamp gaps
    gaps = np.flatnonzero(np.diff(ti) > 3 * dt_raw)
    for g in gaps:
        rows.append(dict(kind="ts_gap", start_s=ti[g], end_s=ti[g + 1], n_frames=0, duration_s=ti[g + 1] - ti[g]))
    raw_runs = pd.DataFrame(rows)

    # steps and flips between consecutive accepted frames
    acc = np.flatnonzero(~rej)
    st = []
    if len(acc) > 1:
        d = np.hypot(*(mid[acc[1:]] - mid[acc[:-1]]).T)
        gap_s = ti[acc[1:]] - ti[acc[:-1]]
        for j in np.flatnonzero((d > STEP_CM) & (acc[1:] - acc[:-1] == 1)):
            st.append(dict(kind="step", t_s=ti[acc[j + 1]], step_cm=d[j], gap_s=gap_s[j],
                           after_frozen=bool(same[acc[j]]),
                           head_cm_after=float(np.hypot(hxi[acc[j + 1]] - mid[acc[j + 1], 0],
                                                        hyi[acc[j + 1]] - mid[acc[j + 1], 1]))))
        ang = get_angle(L2, L1)  # back -> front (led 1 front, as default_decoding)
        da = np.degrees(np.abs(np.angle(np.exp(1j * (ang[acc[1:]] - ang[acc[:-1]])))))
        for j in np.flatnonzero((da > FLIP_DEG) & (acc[1:] - acc[:-1] == 1)):
            st.append(dict(kind="flip", t_s=ti[acc[j + 1]], step_cm=d[j], gap_s=gap_s[j], flip_deg=da[j]))
    raw_steps = pd.DataFrame(st)

    # ---------------------------------------------------------------- 2 ms grid
    off = np.hypot(hx - px, hy - py)
    fr = []
    for name, m, val in (("fast", speed > FAST_CMS, speed), ("off_track", off > OFF_TRACK_CM, off),
                         ("source_mismatch", resid > RESID_CM, resid)):
        for a, b in runs(m):
            fr.append(dict(kind=name, start_s=tf[a], end_s=tf[b - 1] + dtf, duration_s=(b - a) * dtf,
                           max_value=float(np.nanmax(val[a:b])),
                           analyzed_frac=float((~excluded[a:b]).mean())))
    frame_runs = pd.DataFrame(fr)

    # first poke of each visit: distance from the well
    wxy = np.array([graph.nodes[int(p)]["pos"] for p in pe.port], float)
    i0 = np.clip(np.searchsorted(tf, arrival), 0, len(tf) - 1)
    i1 = np.clip(np.searchsorted(tf, arrival + 1.0), 0, len(tf) - 1)
    near1 = np.array([np.min(np.hypot(hx[a:b + 1] - w[0], hy[a:b + 1] - w[1])) for a, b, w in zip(i0, i1, wxy)])
    visits = pd.DataFrame(dict(
        visit=np.arange(len(pe)), port=pe.port.to_numpy(int), arrival_time=arrival, departure_time=departure,
        n_bouts=pe.n_physical_poke_bouts.to_numpy(),
        in_frame=(arrival >= tf[0]) & (arrival <= tf[-1]),
        head_dist_at_poke=np.hypot(hx[i0] - wxy[:, 0], hy[i0] - wxy[:, 1]),
        proj_dist_at_poke=np.hypot(px[i0] - wxy[:, 0], py[i0] - wxy[:, 1]),
        head_dist_min_1s=near1,
        excluded_at_poke=excluded[i0],
    ))
    # the stretch around a far first poke during which the head stays > POKE_FAR_CM from that well
    far_start, far_end = np.full(len(pe), np.nan), np.full(len(pe), np.nan)
    for v in np.flatnonzero(visits.head_dist_at_poke.to_numpy() > POKE_FAR_CM):
        lo, hi = np.searchsorted(tf, [arrival[v] - 60, arrival[v] + 60])
        far = np.hypot(hx[lo:hi] - wxy[v, 0], hy[lo:hi] - wxy[v, 1]) > POKE_FAR_CM
        j = i0[v] - lo
        a = j - np.argmin(far[j::-1]) if not far[:j + 1].all() else 0
        b = j + np.argmin(far[j:]) if not far[j:].all() else len(far)
        far_start[v], far_end[v] = tf[lo + a], tf[lo + b - 1] + dtf
    visits["far_start_s"], visits["far_end_s"] = far_start, far_end

    # ---------------------------------------------------------------- state (20 ms)
    sl = slice(0, None, DECIMATE)
    state = pd.DataFrame(dict(
        t=tf[sl], analyzed=~excluded[sl], immobile=(speed < SPEED_THRESHOLD)[sl],
        moving=(speed >= SPEED_THRESHOLD)[sl], in_visit=in_visit[sl],
    ))

    acc_frames = ~rej
    check = dict(
        epoch_id=epoch_id, layout=layout, conversion=conv, n_raw_frames=int(win.sum()), n_nan_timestamps=n_nan_t,
        raw_dt_s=dt_raw, frame_dt_s=dtf, frame_s=float(tf[-1] - tf[0] + dtf),
        resid_median_cm=float(np.nanmedian(resid)), resid_p99_cm=float(np.nanpercentile(resid, 99)),
        resid_max_cm=float(np.nanmax(resid)),
        frac_rejected=float(rej.mean()), frac_too_sep=float(too_sep.mean()), frac_too_fast=float(too_fast.mean()), frac_missing=float(missing.mean()),
        frac_frozen=float(same.mean()),
        raw_vs_head_median_cm=float(np.nanmedian(np.hypot(*(mid[acc_frames] - np.c_[hxi, hyi][acc_frames]).T))),
        n_visits=len(pe), seconds=_time.time() - t_start,
    )
    for name, df in (("raw_runs", raw_runs), ("raw_steps", raw_steps), ("frame_runs", frame_runs),
                     ("visits", visits), ("state", state)):
        df.insert(0, "epoch_id", epoch_id) if len(df) or name in ("visits", "state") else None
        df.to_parquet(PER_EPOCH / f"{epoch_id}_{name}.parquet")
    (PER_EPOCH / f"{epoch_id}_check.json").write_text(json.dumps(check))
    return check


def main(ids: list[str]) -> None:
    src = pd.read_csv(TABLES / "position_sources.csv").set_index("epoch_id")
    for e in ids:
        r = src.loc[e]
        series = r.raw_series.split(";")
        # a 2x2col epoch names its two run-epoch LED series; a 6col epoch one series
        print(json.dumps(run_epoch(e, r.nwb_file_name, series)), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or cohort().epoch_id.tolist())
