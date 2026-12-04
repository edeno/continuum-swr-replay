"""Second video sample, appended to tables/video_cases.csv (round 1 kept as reviewed).

- later_poke_far (added after round 1): up to 8 intervals, one per animal first.
- interpolated_gap_long: interpolated gaps >= 3 s outside the 17 epochs whose stored
  position does not come from the NWB's raw LEDs (check.json resid_median_cm > 0.01),
  up to 8, one per animal first.
Seed 20261205. Usage: python sample_round2.py
"""

from __future__ import annotations

import glob
import json

import numpy as np
import pandas as pd
from common import PER_EPOCH, TABLES
from sample_cases import tiles

SEED = 20261205


def pick(g: pd.DataFrame, n: int, rng) -> list[int]:
    out = []
    for a in sorted(g.animal.unique()):
        out.append(int(rng.choice(g.index[g.animal == a])))
    rest = [i for i in g.index if i not in out]
    while len(out) < n and rest:
        out.append(rest.pop(int(rng.integers(len(rest)))))
    return out[:n] if len(out) > n else out


def main() -> None:
    rng = np.random.default_rng(SEED)
    iv = pd.read_parquet(TABLES / "intervals.parquet")
    ck = pd.DataFrame([json.load(open(f)) for f in glob.glob(str(PER_EPOCH / "*_check.json"))])
    mismatch = set(ck.epoch_id[ck.resid_median_cm > 0.01])
    sel = {
        "later_poke_far": iv[iv.signature == "later_poke_far"],
        "interpolated_gap_long": iv[(iv.signature == "interpolated_gap") & (iv.duration_s >= 3)
                                    & ~iv.epoch_id.isin(mismatch)],
    }
    cases = pd.read_csv(TABLES / "video_cases.csv")
    cases = cases[~cases.signature.isin(sel)]
    rows = []
    for sig, g in sel.items():
        for n, i in enumerate(pick(g, 8, rng)):
            r = g.loc[i]
            rows.append(dict(case_id=f"{sig}_{n:02d}", signature=sig, epoch_id=r.epoch_id, animal=r.animal,
                             start_s=r.start_s, end_s=r.end_s, t_ref=r.start_s, port=-1,
                             title=f"[0, {r.end_s - r.start_s:+.1f}] s sev {r.severity:.1f} {r.severity_unit} "
                                   f"{r.detail}", times=json.dumps(tiles(r.start_s, r.end_s))))
    out = pd.concat([cases, pd.DataFrame(rows)], ignore_index=True)
    out.to_csv(TABLES / "video_cases.csv", index=False)
    print(out.groupby("signature").size())


if __name__ == "__main__":
    main()
