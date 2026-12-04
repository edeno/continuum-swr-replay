"""The turned-around rule, final form (diagnostic).

Reads tables/bouts_all.parquet (geometry.py: the geometric candidate) and
tables/bout_tracking_gaps.parquet (tracking_gaps.py). Each bout gets one class:

  position_interpolated   the head path over [start - 1 s, end + 1 s] is a straight line
                          (lin_rms_cm < 0.02): tracking was lost and position is made up;
                          the geometry cannot be read.
  turned_around           geometric candidate (head > 12 cm from the port point and head
                          direction > 90 deg from "into the port") AND an earlier bout of
                          the same visit was a real poke (class real), i.e. the animal
                          poked nose-first and then turned on the platform.
  candidate_no_prior_real geometric candidate without an earlier real bout in the visit
                          (the first bout, or every earlier bout also a candidate or
                          interpolated): in the first video sample these were nose pokes
                          with mis-tracked position, not turned-around animals.
  far_not_reversed        head > 12 cm from the port point, direction <= 90 deg.
  real                    everything else (head within 12 cm of the port point).

The two refinements (interpolated position; a prior real bout) were made after the
first blind video sample (video_validation.csv) and checked on a second, fresh sample
(video_validation_2.csv).

Writes tables/bouts_classified.parquet and tables/flagged_bouts.csv (every
turned_around bout: epoch, animal, day, well, visit, start, end, ...).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
T = HERE / "tables"


def turned(b: pd.DataFrame, dist_thr: float = 12.0, angle_thr: float = 90.0):
    """(candidate, turned_around) for given thresholds; b sorted by epoch and start."""
    cand = (b.dist_port_median > dist_thr) & (b.abs_angle_deg > angle_thr) & ~b.interpolated
    real = (b.dist_port_median <= dist_thr) & ~b.interpolated
    # an earlier real bout in the same visit
    prior_real = (real.astype(int).groupby([b.epoch_id, b.visit]).cumsum() - real.astype(int)) > 0
    return cand, cand & prior_real


def classify() -> pd.DataFrame:
    b = pd.read_parquet(T / "bouts_all.parquet")
    g = pd.read_parquet(T / "bout_tracking_gaps.parquet")
    n = len(b)
    b = b.merge(g, on=["epoch_id", "bout_idx"], how="left", validate="one_to_one")
    assert len(b) == n and b.interpolated.notna().all()
    b = b.sort_values(["epoch_id", "start_time"]).reset_index(drop=True)
    _, ta = turned(b)
    cls = np.select(
        [b.interpolated, ta, b.ta_candidate, b.far_not_reversed],
        ["position_interpolated", "turned_around", "candidate_no_prior_real", "far_not_reversed"],
        default="real")
    b["bout_class"] = cls
    b["turned_around"] = b.bout_class.eq("turned_around")
    b["day"] = b.epoch_id.str[:-10]
    b["t_since_arrival"] = b.start_time - b.arrival_time
    b.to_parquet(T / "bouts_classified.parquet")
    cols = ["epoch_id", "animal", "day", "port", "visit", "bout_in_visit", "n_bouts_visit", "start_time",
            "end_time", "dur", "t_since_arrival", "dist_port_median", "abs_angle_deg", "lin_rms_cm", "is_reward"]
    b[b.turned_around][cols].to_csv(T / "flagged_bouts.csv", index=False)
    tab = pd.crosstab(b.animal, b.bout_class, margins=True)
    tab.to_csv(T / "bout_classes_by_animal.csv")
    print(tab.to_string())
    print("beam s by class:", b.groupby("bout_class").dur.sum().round(1).to_dict())
    # threshold sensitivity
    rows = []
    for d in (8, 10, 12, 15, 18):
        for a in (60, 90, 120):
            _, t = turned(b, d, a)
            last = t & (b.bout_in_visit == b.n_bouts_visit - 1)
            rows.append(dict(dist_thr_cm=d, angle_thr_deg=a, bouts=int(t.sum()), beam_s=round(b.dur[t].sum(), 1),
                             visits=b[t].groupby(["epoch_id", "visit"]).ngroups, visit_ends=int(last.sum())))
    sens = pd.DataFrame(rows)
    sens.to_csv(T / "threshold_sensitivity.csv", index=False)
    print(sens.to_string(index=False))
    return b


if __name__ == "__main__":
    classify()
