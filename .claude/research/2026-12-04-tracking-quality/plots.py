"""Diagnostic plots: flagged analyzed seconds per epoch (sorted, colored by animal) and
observed vs expected non-local events in flagged time by signature. Usage: python plots.py"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import PLOTS, TABLES

u = pd.read_csv(TABLES / "agg_union_by_epoch.csv")
d = pd.read_csv(TABLES / "agg_by_epoch_signature.csv")
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
cols = dict(zip(sorted(u.animal.unique()), plt.cm.tab10.colors))
u = u.sort_values("flagged_analyzed_s", ascending=False).reset_index(drop=True)
ax[0].bar(np.arange(len(u)), u.flagged_analyzed_s, color=[cols[a] for a in u.animal], width=1.0)
ax[0].set(xlabel="epoch (sorted)", ylabel="flagged analyzed s (union)", xlim=(-1, 60),
          title=f"{(u.flagged_analyzed_s > 0).sum()} of {len(u)} epochs flagged")
from matplotlib.patches import Patch

ax[0].legend(handles=[Patch(color=c, label=a) for a, c in cols.items()], frameon=False)
sh = d.flagged_an_immobile_visit_s / d.an_immobile_visit_s
sigs = ["first_poke_far", "interpolated_gap_long", "frozen_accepted", "union"]
x = np.arange(len(sigs))
for k, (kind, off) in enumerate((("swr", -0.2), ("noswr", 0.2))):
    obs = [d[d.signature == s][f"n_ev_visit_start_flagged_{kind}"].sum() for s in sigs]
    exp = [(sh.fillna(0) * d[f"n_ev_visit_{kind}"])[d.signature == s].sum() for s in sigs]
    ax[1].bar(x + off, obs, width=0.35, color=["C3", "C0"][k], label=f"{'SWR' if kind == 'swr' else 'No SWR'} observed")
    ax[1].scatter(x + off, exp, marker="_", s=400, color="k", zorder=3, label="expected" if k else None)
ax[1].set_xticks(x, sigs, rotation=15)
ax[1].set(ylabel="in-visit non-local events starting in flagged time", title="observed vs expected from immobile in-visit time")
ax[1].legend(frameon=False)
fig.tight_layout()
fig.savefig(PLOTS / "flagged_by_epoch_and_event_excess.png", dpi=120)
print(PLOTS / "flagged_by_epoch_and_event_excess.png")
