"""Task 3: filled-in stretches that contain a later (not first) poke bout with the head > 10 cm
from the port, and that are not already masked by A or B. Bouts: the turned-around-pokes study's
tables/bouts_classified.parquet (read-only); filled-in stretches: tables/v2_filled_stretches.parquet.
Writes tables/v2_later_poke_stretches.csv. Usage: python later_pokes.py"""

import numpy as np
import pandas as pd
from common import TABLES
from rule_v2 import FIRST_EXPOSURE

B = "/cumulus/edeno/continuum-swr-replay-turned-around-pokes/.claude/research/2026-12-04-turned-around-pokes/tables/bouts_classified.parquet"
b = pd.read_parquet(B)
b = b[~b.epoch_id.isin(FIRST_EXPOSURE) & (b.bout_in_visit > 0) & (b.dist_start > 10)]
fill = pd.read_parquet(TABLES / "v2_filled_stretches.parquet")
iv = pd.read_parquet(TABLES / "v2_intervals.parquet")
ab = iv[iv.cond.isin(["A", "B1", "B2"])]
rows = []
for r in b.itertuples():
    m = fill[(fill.epoch_id == r.epoch_id) & (fill.start_s <= r.start_time) & (fill.end_s >= r.start_time)]
    if not len(m):
        continue
    s = m.iloc[0]
    in_ab = bool(((ab.epoch_id == r.epoch_id) & (ab.start_s < s.end_s) & (ab.end_s > s.start_s)).any())
    rows.append(dict(epoch_id=r.epoch_id, bout_start=r.start_time, port=r.port, visit=r.visit,
                     bout_in_visit=r.bout_in_visit, dist_start=r.dist_start, bout_class=r.bout_class,
                     stretch_start=s.start_s, stretch_end=s.end_s, stretch_duration=s.duration_s,
                     stretch_disp=s.displacement_cm, source=s.source, in_A_or_B=in_ab))
d = pd.DataFrame(rows)
d.to_csv(TABLES / "v2_later_poke_stretches.csv", index=False, float_format="%.3f")
print("later bouts >10 cm:", len(b), "of them in a filled stretch:", len(d))
u = d.drop_duplicates(["epoch_id", "stretch_start"])
print("distinct stretches", len(u), "already in A/B", u.in_A_or_B.sum(), "new", (~u.in_A_or_B).sum())
n = u[~u.in_A_or_B]
print(n[["epoch_id", "stretch_duration", "stretch_disp", "dist_start", "bout_class", "source"]].round(2).to_string())
print("new stretch seconds", n.stretch_duration.sum())
