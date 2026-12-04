"""How far from its well does the animal go inside a visit? (all 44,592 visits)

Reads per_epoch/*_samples.parquet (20 ms in-visit samples). Writes
- tables/visit_distance_summary.parquet: one row per visit: max distance
  (along the track, head, projected), and for each distance d of DIST_GRID the
  seconds beyond d and the longest continuous run beyond d (s);
- tables/time_at_distance.csv: in-visit seconds by 1-cm bin of track distance,
  per animal, split by moving/immobile and by head heading (toward / away from
  the well);
- plots/1_distance_distributions.png.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import DIST_GRID, DT, PER_EPOCH, PLOTS, SPEED_THRESHOLD, TABLES, epochs, longest_run, meta

BINS = np.arange(0, 131, 1.0)


def main() -> None:
    m = meta()
    vrows, hist = [], []
    for e in epochs():
        s = pd.read_parquet(PER_EPOCH / f"{e}_samples.parquet")
        v = pd.read_parquet(PER_EPOCH / f"{e}_visits.parquet")
        d = s.d_track.to_numpy()
        dfin = np.nan_to_num(d, nan=-1.0)
        bounds = np.searchsorted(s.visit.to_numpy(), np.arange(len(v) + 1))
        for k in range(len(v)):
            lo, hi = bounds[k], bounds[k + 1]
            dk = dfin[lo:hi]
            r = dict(epoch_id=e, visit=k, port=int(v.port[k]), span=float(v.departure_time[k] - v.arrival_time[k]),
                     is_reward=bool(v.is_reward[k]), n_samples=hi - lo,
                     max_track=float(dk.max()) if hi > lo else np.nan,
                     max_head=float(s.d_head.to_numpy()[lo:hi].max()) if hi > lo else np.nan,
                     max_proj=float(s.d_proj.to_numpy()[lo:hi].max()) if hi > lo else np.nan,
                     nan_track_s=float(np.isnan(d[lo:hi]).sum() * DT))
            for g in DIST_GRID:
                b = dk > g
                r[f"s_gt{g}"] = b.sum() * DT
                r[f"run_gt{g}"] = longest_run(b) * DT
            vrows.append(r)
        immobile = s.speed.to_numpy() < SPEED_THRESHOLD
        toward = s.head_cos.to_numpy() >= 0
        for lab, mm in (("immobile_toward", immobile & toward), ("immobile_away", immobile & ~toward),
                        ("moving_toward", ~immobile & toward), ("moving_away", ~immobile & ~toward)):
            h, _ = np.histogram(d[mm & np.isfinite(d)], BINS)
            hist.append(pd.DataFrame(dict(epoch_id=e, animal=m.loc[e, "animal"], kind=lab,
                                          bin_lo=BINS[:-1], seconds=h * DT)))
    vs = pd.DataFrame(vrows).merge(m[["animal", "date", "training_day"]], left_on="epoch_id", right_index=True)
    vs.to_parquet(TABLES / "visit_distance_summary.parquet")
    ht = pd.concat(hist).groupby(["animal", "kind", "bin_lo"], as_index=False).seconds.sum()
    ht.to_csv(TABLES / "time_at_distance.csv", index=False)
    print("visits", len(vs), "with no samples", int((vs.n_samples == 0).sum()))

    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    a = ax[0, 0]
    for an, g in vs.groupby("animal"):
        a.hist(g.max_track.clip(0, 129), BINS, histtype="step", label=f"{an} ({len(g)})")
    a.hist(vs.max_track.clip(0, 129), BINS, histtype="step", color="k", lw=2, label="all")
    a.set_yscale("log"); a.set_xlabel("max distance from the well along the track within the visit (cm)")
    a.set_ylabel("visits"); a.legend(fontsize=7); a.set_title("Maximum distance per visit")
    a = ax[0, 1]
    tot = ht.groupby(["kind", "bin_lo"]).seconds.sum().unstack(0)
    for c in tot.columns:
        a.step(tot.index, tot[c], where="post", label=c)
    a.step(tot.index, tot.sum(axis=1), where="post", color="k", lw=2, label="all")
    a.set_yscale("log"); a.set_xlabel("distance from the well along the track (cm)"); a.set_ylabel("in-visit seconds per cm")
    a.legend(fontsize=7); a.set_title("Time at each distance (all in-visit samples)")
    a = ax[1, 0]
    for T in (0.5, 1, 2, 5, 10, 30):
        a.plot(DIST_GRID, [(vs[f"run_gt{g}"] >= T).sum() for g in DIST_GRID], "o-", label=f">= {T} s in a row")
    a.set_yscale("log"); a.set_xlabel("distance d (cm)"); a.set_ylabel("visits")
    a.legend(fontsize=7); a.set_title("Visits that stay beyond d for at least T s in a row")
    a = ax[1, 1]
    sub = vs[vs.max_track > 10]
    a.scatter(sub.max_track, sub.run_gt10.clip(lower=0.02), s=3, alpha=0.4)
    a.set_yscale("log"); a.set_xlabel("max distance along the track (cm)"); a.set_ylabel("longest run beyond 10 cm (s)")
    a.set_title(f"Visits that go beyond 10 cm ({len(sub)})")
    for x in (55,):
        for aa in (ax[0, 0], ax[0, 1], ax[1, 1]):
            aa.axvline(x, color="grey", ls=":", lw=1)
    fig.tight_layout()
    fig.savefig(PLOTS / "1_distance_distributions.png", dpi=130)


if __name__ == "__main__":
    main()
