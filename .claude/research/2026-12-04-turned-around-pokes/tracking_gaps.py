"""Is the head position during a bout interpolated across a tracking gap? (read-only)

The decode frame's head position is the position pipeline's samples (about one per
video frame), linearly interpolated onto the 2 ms grid; samples dropped upstream (NaN)
leave straight-line stretches. A raw sample shows as a "knot": a 2 ms bin where the
second difference of x or y is non-zero (> 1e-4 cm). For each bout this finds the
knot-free stretch containing the bout's midpoint and stores its length
(``gap_s``; about 0.03 s when tracking is normal) and the largest knot-free stretch
overlapping the bout (``max_gap_in_bout_s``).

The knots cannot see a gap the position pipeline filled before the frame was made
(the upstream position is already interpolated at the camera rate). That shows as a
perfectly straight head path: ``lin_rms_cm`` is the RMS residual of a straight-line
fit of head x and y against time over [start - 1 s, end + 1 s]. Normal tracking gives
> 0.1 cm (jitter and movement); an interpolated stretch gives < 0.01 cm.
``interpolated`` = lin_rms_cm < 0.02.

Writes tables/bout_tracking_gaps.parquet (epoch_id, bout_idx, gap_s, max_gap_in_bout_s).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROC = Path("/cumulus/edeno/continuum-swr-replay/Processed-Data")


def main():
    b = pd.read_parquet(HERE / "tables/bouts_all.parquet", columns=["epoch_id", "bout_idx", "start_time", "end_time"])
    out = []
    for e, g in b.groupby("epoch_id"):
        f = pd.read_pickle(PROC / f"{e}_80_data_over_time.pkl")[["head_position_x", "head_position_y"]]
        t = f.index.to_numpy(float)
        d2 = np.abs(np.diff(f.head_position_x.to_numpy(), 2)) + np.abs(np.diff(f.head_position_y.to_numpy(), 2))
        knots = t[1:-1][d2 > 1e-4]
        knots = np.r_[t[0], knots, t[-1]]
        mid = (g.start_time.to_numpy() + g.end_time.to_numpy()) / 2
        i = np.clip(np.searchsorted(knots, mid), 1, len(knots) - 1)
        gap = knots[i] - knots[i - 1]
        # largest knot-free stretch overlapping [start, end]
        lo = np.clip(np.searchsorted(knots, g.start_time.to_numpy()), 1, len(knots) - 1)
        hi = np.clip(np.searchsorted(knots, g.end_time.to_numpy()), 1, len(knots) - 1)
        gaps = np.diff(knots)
        mx = np.array([gaps[a - 1:c].max() for a, c in zip(lo, hi)])
        X = f.to_numpy()
        lo1 = np.searchsorted(t, g.start_time.to_numpy() - 1.0)
        hi1 = np.searchsorted(t, g.end_time.to_numpy() + 1.0)
        rms = np.empty(len(g))
        for k, (a, c) in enumerate(zip(lo1, hi1)):
            tt = t[a:c] - t[a:c].mean()
            A = np.c_[tt, np.ones_like(tt)]
            co, *_ = np.linalg.lstsq(A, X[a:c], rcond=None)
            rms[k] = np.sqrt(((A @ co - X[a:c]) ** 2).sum(1).mean())
        out.append(pd.DataFrame(dict(epoch_id=e, bout_idx=g.bout_idx.to_numpy(), gap_s=gap, max_gap_in_bout_s=mx,
                                     lin_rms_cm=rms, interpolated=rms < 0.02,
                                     median_knot_interval_s=np.median(gaps))))
        print(e, f"median knot interval {np.median(gaps) * 1000:.1f} ms", flush=True)
    pd.concat(out, ignore_index=True).to_parquet(HERE / "tables/bout_tracking_gaps.parquet")


if __name__ == "__main__":
    main()
