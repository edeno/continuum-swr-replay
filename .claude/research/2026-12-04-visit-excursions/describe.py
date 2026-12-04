"""Describe the primary excursions: per animal, day and well; shares of time and events.

Reads tables/excursions.csv, tables/excursion_sensitivity_by_epoch.parquet (the
in-visit totals per epoch), tables/visit_distance_summary.parquet and
per_epoch/*_samples.parquet (traces). Writes
- tables/describe_by_animal.csv, describe_by_day.csv, describe_by_well.csv;
- plots/2_excursions_overview.png (when, how long, how far);
- plots/3_excursion_traces.png (distance from the well and beam, every excursion visit).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import PER_EPOCH, PLOTS, TABLES
from excursions import PRIMARY


def group_table(ex: pd.DataFrame, vs: pd.DataFrame, tot: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    nv = vs.groupby(keys).size().rename("visits")
    g = ex.groupby(keys)
    out = pd.concat([
        nv,
        g.apply(lambda x: x.groupby(["epoch_id", "visit"]).ngroups).rename("visits_with_excursion"),
        g.size().rename("excursions"),
        g.away_s.sum().rename("away_s_total"), g.away_s.median().rename("away_s_median"),
        g.max_track_cm.median().rename("max_track_cm_median"),
        g.apply(lambda x: (x.other_well_reached >= 0).sum()).rename("n_reach_other_well"),
        g.own_junction_reached.sum().rename("n_reach_own_junction"),
        g.center_reached.sum().rename("n_reach_center"),
        g.immobile_frac.median().rename("immobile_frac_median"),
        g.leave_after_arrival_s.median().rename("leave_after_arrival_s_median"),
        g.stay_after_return_s.median().rename("stay_after_return_s_median"),
        g.first_part_rewarded.sum().rename("n_first_part_rewarded"),
        g.away_immobile_s.sum().rename("away_immobile_s"),
        g.after_immobile_s.sum().rename("after_immobile_s"),
        g.away_nl_swr.sum().rename("away_nl_swr"), g.away_nl_noswr.sum().rename("away_nl_noswr"),
        g.after_nl_swr.sum().rename("after_nl_swr"), g.after_nl_noswr.sum().rename("after_nl_noswr"),
        g.away_swr.sum().rename("away_swr"), g.after_swr.sum().rename("after_swr"),
    ], axis=1)
    if tot is not None:
        out = out.join(tot)
        out["away_pct_in_visit_s"] = 100 * out.away_s_total / out.in_visit_s
        out["away_pct_immobile_s"] = 100 * out.away_immobile_s / out.in_visit_immobile_s
        out["after_pct_immobile_s"] = 100 * out.after_immobile_s / out.in_visit_immobile_s
        out["away_pct_nl_swr"] = 100 * out.away_nl_swr / out.n_ev_swr
        out["away_pct_nl_noswr"] = 100 * out.away_nl_noswr / out.n_ev_noswr
        out["after_pct_nl_swr"] = 100 * out.after_nl_swr / out.n_ev_swr
        out["after_pct_nl_noswr"] = 100 * out.after_nl_noswr / out.n_ev_noswr
    return out.fillna({"visits_with_excursion": 0, "excursions": 0})


def main() -> None:
    ex = pd.read_csv(TABLES / "excursions.csv")
    vs = pd.read_parquet(TABLES / "visit_distance_summary.parquet")
    vs["well"] = vs.port
    sv = pd.read_parquet(TABLES / "excursion_sensitivity_by_epoch.parquet")
    sv = sv[(sv["D"] == PRIMARY["D"]) & (sv["T"] == PRIMARY["T"]) & (sv["R_IN"] == PRIMARY["R_IN"])]
    tot_cols = ["in_visit_s", "in_visit_immobile_s", "n_ev_swr", "n_ev_noswr"]
    ta = sv.groupby("animal")[tot_cols].sum()
    t_all = sv[tot_cols].sum()
    a = group_table(ex, vs, ta, ["animal"])
    ex_all = ex.assign(all="all")
    a_all = group_table(ex_all, vs.assign(all="all"), pd.DataFrame([t_all], index=["all"]), ["all"])
    a_all.index = ["all"]
    a = pd.concat([a, a_all])
    a.to_csv(TABLES / "describe_by_animal.csv")
    sv2 = sv.merge(vs[["epoch_id", "date"]].drop_duplicates(), on="epoch_id")
    td = sv2.groupby(["animal", "date"])[tot_cols].sum()
    group_table(ex, vs, td, ["animal", "date"]).to_csv(TABLES / "describe_by_day.csv")
    group_table(ex, vs, None, ["animal", "well"]).to_csv(TABLES / "describe_by_well.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(a.round(3).T.to_string())

    # overview plot
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    cols = dict(zip(sorted(ex.animal.unique()), plt.cm.tab10.colors))
    for an, g in ex.groupby("animal"):
        ax[0].scatter(g.leave_after_arrival_s, g.away_s, s=8 + g.max_track_cm, color=cols[an], label=an, alpha=0.8)
        ax[1].scatter(g.max_track_cm, g.away_s, color=cols[an], label=an)
        ax[2].scatter(g.away_s, g.stay_after_return_s.clip(lower=0.1), color=cols[an], label=an)
    ax[0].set(xscale="log", yscale="log", xlabel="leave, s after arrival", ylabel="time away (s)",
              title="When and how long (size = max distance)")
    ax[1].set(yscale="log", xlabel="max distance along the track (cm)", ylabel="time away (s)", title="How far")
    ax[1].axvline(55, color="grey", ls=":")
    ax[2].set(xscale="log", yscale="log", xlabel="time away (s)", ylabel="stay after return until final poke-out (s)",
              title="After the return")
    ax[0].legend(fontsize=7)
    fig.suptitle(f"{len(ex)} excursions (D {PRIMARY['D']:.0f} cm, T {PRIMARY['T']:.0f} s, R_IN {PRIMARY['R_IN']:.0f} cm)")
    fig.tight_layout()
    fig.savefig(PLOTS / "2_excursions_overview.png", dpi=130)

    # traces
    vis = ex.drop_duplicates(["epoch_id", "visit"])
    n = len(vis)
    ncol = 5
    fig, axs = plt.subplots(int(np.ceil(n / ncol)), ncol, figsize=(18, 2.6 * np.ceil(n / ncol)), squeeze=False)
    for axx, r in zip(axs.flat, vis.itertuples()):
        s = pd.read_parquet(PER_EPOCH / f"{r.epoch_id}_samples.parquet")
        s = s[s.visit == r.visit]
        tr = s.t - r.arrival
        axx.plot(tr, s.d_track, lw=0.7, color="k")
        axx.plot(tr, s.d_head, lw=0.5, color="tab:orange", alpha=0.7)
        axx.fill_between(tr, 0, 130, where=s.beam, color="tab:red", alpha=0.25, lw=0)
        for x in ex[(ex.epoch_id == r.epoch_id) & (ex.visit == r.visit)].itertuples():
            axx.axvspan(x.leave - r.arrival, x.back - r.arrival, color="tab:blue", alpha=0.15)
        axx.axhline(PRIMARY["D"], color="tab:blue", ls=":", lw=0.8)
        axx.axhline(55, color="grey", ls=":", lw=0.8)
        axx.set_ylim(0, 130)
        axx.set_title(f"{r.epoch_id[:-4]} v{r.visit} w{r.well} {'R' if r.is_reward else 'O'}", fontsize=7)
        axx.tick_params(labelsize=6)
    for axx in list(axs.flat)[n:]:
        axx.axis("off")
    fig.suptitle("Distance from the well along the track (black; head Euclidean orange), beam broken (red), "
                 "excursion (blue); x = s since arrival", fontsize=9)
    fig.tight_layout()
    fig.savefig(PLOTS / "3_excursion_traces.png", dpi=110)


if __name__ == "__main__":
    main()
