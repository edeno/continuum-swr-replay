"""The natural break: how far does each visit go for at least T s with the beam off?

For every visit, the sustained distance d*(T) = the largest d (1 cm steps) such
that the animal stays beyond d along the track for at least T s in a row with
this port's beam not broken. Histogram over visits (log counts) for T = 1 s and
0.5 s, per animal, with the primary D (50 cm) and the leaf-arm length (about
55 cm). Writes tables/sustained_distance.csv and plots/1b_sustained_distance.png.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import DT, PER_EPOCH, PLOTS, TABLES, epochs, longest_run, meta

GRID = np.arange(0, 201, 1.0)
m = meta()
rows = []
for e in epochs():
    s = pd.read_parquet(PER_EPOCH / f"{e}_samples.parquet", columns=["visit", "d_track", "beam"])
    d = np.where(s.beam.to_numpy(), -1.0, np.nan_to_num(s.d_track.to_numpy(), nan=-1.0))
    vis = s.visit.to_numpy()
    brk = np.r_[0, np.flatnonzero(np.diff(vis) != 0) + 1, len(vis)]
    for lo, hi in zip(brk[:-1], brk[1:]):
        dk = d[lo:hi]
        r = dict(epoch_id=e, visit=int(vis[lo]), animal=m.loc[e, "animal"])
        for T in (0.5, 1.0):
            n = int(round(T / DT))
            best = 0.0
            if dk.max() > 5:
                for g in GRID[GRID < dk.max()]:
                    if longest_run(dk > g) >= n:
                        best = g
                    else:
                        break
            r[f"dstar_T{T}"] = best
        rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(TABLES / "sustained_distance.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for a, T in zip(ax, (1.0, 0.5)):
    x = df[f"dstar_T{T}"]
    bins = np.arange(5, 171, 2.5)
    for an, g in df.groupby("animal"):
        a.hist(g[f"dstar_T{T}"], bins, histtype="step", label=an)
    a.hist(x, bins, histtype="step", color="k", lw=2, label="all")
    a.axvline(50, color="tab:blue", ls="--", lw=1, label="D = 50 cm")
    a.axvline(35, color="tab:blue", ls=":", lw=1, label="D = 35 cm")
    a.axvspan(52, 57, color="grey", alpha=0.2, label="patch junction (leaf arm 52-57 cm)")
    a.set(yscale="log", xlabel=f"distance held for >= {T} s with the beam off (cm)", ylabel="visits",
          title=f"Visits going beyond 5 cm: {(x > 5).sum()} of {len(x)}")
    a.legend(fontsize=7)
fig.tight_layout()
fig.savefig(PLOTS / "1b_sustained_distance.png", dpi=130)
for T in (0.5, 1.0):
    print(T, np.histogram(df[f"dstar_T{T}"], [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 80, 100, 200])[0])
