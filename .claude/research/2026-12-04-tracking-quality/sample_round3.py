"""Third video sample: a fresh check of the refined interpolated-gap rule, appended to
tables/video_cases.csv.

Refined rule (set from rounds 1-2): an interpolated gap of >= 2 s whose ends are
>= 10 cm apart, outside the 17 epochs whose stored position does not come from the
NWB's raw LEDs. 'gap_rule_fresh': up to 8 such gaps not shown in rounds 1-2.
'gap_rule_fail': up to 6 gaps of >= 1 s that fail the rule (the misses it would make),
not shown before. Seed 20261206. Usage: python sample_round3.py
"""

from __future__ import annotations

import glob
import json

import numpy as np
import pandas as pd
from common import PER_EPOCH, TABLES
from sample_cases import tiles
from sample_round2 import pick

SEED = 20261206


def main() -> None:
    rng = np.random.default_rng(SEED)
    iv = pd.read_parquet(TABLES / "intervals.parquet")
    ck = pd.DataFrame([json.load(open(f)) for f in glob.glob(str(PER_EPOCH / "*_check.json"))])
    mismatch = set(ck.epoch_id[ck.resid_median_cm > 0.01])
    cases = pd.read_csv(TABLES / "video_cases.csv")
    seen = set(zip(cases.epoch_id, cases.start_s.round(3)))
    g = iv[(iv.signature == "interpolated_gap") & ~iv.epoch_id.isin(mismatch)].copy()
    g["disp"] = g.detail.str.extract(r"displacement ([\d.na]+)")[0].astype(float)
    g = g[[(e, round(s, 3)) not in seen for e, s in zip(g.epoch_id, g.start_s)]]
    rule = (g.duration_s >= 2) & (g.disp >= 10)
    sel = {"gap_rule_fresh": (g[rule], 8), "gap_rule_fail": (g[~rule & (g.duration_s >= 1)], 6)}
    cases = cases[~cases.signature.isin(sel)]
    rows = []
    for sig, (h, n) in sel.items():
        for k, i in enumerate(pick(h, n, rng)):
            r = h.loc[i]
            rows.append(dict(case_id=f"{sig}_{k:02d}", signature=sig, epoch_id=r.epoch_id, animal=r.animal,
                             start_s=r.start_s, end_s=r.end_s, t_ref=r.start_s, port=-1,
                             title=f"[0, {r.end_s - r.start_s:+.1f}] s {r.detail}",
                             times=json.dumps(tiles(r.start_s, r.end_s))))
    out = pd.concat([cases, pd.DataFrame(rows)], ignore_index=True)
    out.to_csv(TABLES / "video_cases.csv", index=False)
    print(out.groupby("signature").size())


if __name__ == "__main__":
    main()
