"""Pick the extra (A) away_beam, (B) tracking and (E) reference visits for the video check.

(A) 3 more `away_beam` visits (T = 2 s, variant a), (B) 2 more `tracking` visits, drawn
with seed 20261203 from animals not already among the named cases where possible.
(E) ordinary visits from epochs of named cases: rewarded 5-8 s and omissions of about 1 s,
one bout, no excursion. Prints the picks; read-only.
"""

import numpy as np
import pandas as pd
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(20261203)
t = pd.read_csv(HERE / "tables/leave/touched_visits.csv")
s = t[(t["T"] == 2) & (t.variant == "a")]
named_a = {("peanut20201125_14_r7_HPC", 147), ("j1620210707_14_r7_HPC", 105), ("chimi20200214_02_r1_HPC", 42)}
named_b = {("wilbur20210326_03_r1_HPC", 82)}


def pick(judgment, named, n):
    pool = s[(s.judgment == judgment) & ~s.apply(lambda r: (r.epoch_id, int(r.visit)) in named, axis=1)]
    used = {e.split("2")[0] for e, _ in named}  # animal prefixes of named cases
    animals = [a for a in sorted(pool.animal.unique()) if not any(a.startswith(u[:4]) for u in used)]
    animals += [a for a in sorted(pool.animal.unique()) if a not in animals]
    out = []
    for a in animals[:n]:
        g = pool[pool.animal == a]
        r = g.iloc[rng.integers(len(g))]
        out.append((r.epoch_id, int(r.visit)))
    return out


print("A", pick("away_beam", named_a, 3))
print("B", pick("tracking", named_b, 2))
v = pd.read_parquet(HERE / "tables/all_visits.parquet")
ref_epochs = ["j1620210706_12_r6_HPC", "chimi20200214_04_r2_HPC", "peanut20201125_14_r7_HPC"]
for e in ref_epochs:
    g = v[(v.epoch_id == e) & (v.n_physical_poke_bouts == 1) & (v.s_beyond_10cm_proj == 0)]
    rw = g[g.is_reward & g.span.between(5, 8)]
    om = g[~g.is_reward & g.span.between(0.7, 1.5)]
    print("E", e, "reward", int(rw.visit.iloc[rng.integers(len(rw))]) if len(rw) else None,
          "omission", int(om.visit.iloc[rng.integers(len(om))]) if len(om) else None)
