"""Candidate condition E (epoch start lock): from the decode frame's first sample to the first poke
bout whose start has the head within 10 cm of the poked port, when an earlier bout (any, first or
later) had the head > 25 cm from its port. Bouts: the turned-around-pokes study's
bouts_classified.parquet (read-only). Writes tables/v2_epoch_start.csv. Usage: python epoch_start.py"""

import pandas as pd
from common import PER_EPOCH, TABLES, cohort
from rule_v2 import FIRST_EXPOSURE
from later_pokes import B

b = pd.read_parquet(B).sort_values("start_time")
rows = []
for e in cohort().epoch_id:
    if e in FIRST_EXPOSURE:
        continue
    t0 = pd.read_parquet(PER_EPOCH / f"{e}_state.parquet", columns=["t"]).t.iloc[0]
    g = b[b.epoch_id == e]
    ok = g[g.dist_start <= 10]
    if not len(ok):
        continue
    tc = ok.start_time.iloc[0]
    before = g[g.start_time < tc]
    if (before.dist_start > 25).any():
        rows.append(dict(epoch_id=e, start_s=t0, end_s=tc, duration_s=tc - t0, n_far_bouts=int((before.dist_start > 25).sum()),
                         max_dist=before.dist_start.max()))
d = pd.DataFrame(rows)
d.to_csv(TABLES / "v2_epoch_start.csv", index=False, float_format="%.3f")
print(d.round(1).to_string(), "\ntotal s", d.duration_s.sum().round(1))
