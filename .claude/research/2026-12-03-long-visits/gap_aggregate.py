"""Pool gap/*.parquet into the gap-rule tables and plots. Read-only.

Usage: python gap_aggregate.py G_BEST
"""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import OUT, PLOTS, TABLES, cohort

GP = OUT / "gap"
GT = TABLES / "gap"
GT.mkdir(exist_ok=True)
GS = (0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0)
COLS = ["analyzed_s", "immobile_s", "nl_swr", "nl_noswr", "swr", "stops_started", "stops_touched"]
SPAN_BINS, SPAN_LABELS = [0, 5, 10, 20, 60, np.inf], ["0-5", "5-10", "10-20", "20-60", "60+"]
ANIMALS = ["chimi", "j16", "peanut", "senor", "wilbur"]
THR = [10, 20, 30, 60, 120, 300]


def load(kind):
    return pd.concat([pd.read_parquet(f) for f in sorted(GP.glob(f"*_{kind}.parquet"))], ignore_index=True)


def tag(G):
    return f"G{G:g}"


def main(g_best: float) -> None:
    c = cohort()[["epoch_id", "animal", "date"]]
    gaps = load("gaps").merge(c, on="epoch_id")
    bouts = load("bouts").merge(c, on="epoch_id")
    v = load("visits").merge(c, on="epoch_id", validate="many_to_one")
    v["span_bin"] = pd.cut(v.span, SPAN_BINS, labels=SPAN_LABELS, right=False)
    print("epochs", v.epoch_id.nunique(), "visits", len(v), "gaps", len(gaps), "bouts", len(bouts))

    # 1. gaps
    q = [0.5, 0.9, 0.99, 0.999]
    rows = []
    for name, g in [("all", gaps), *[(a, gaps[gaps.animal == a]) for a in ANIMALS],
                    ("rewarded", gaps[gaps.is_reward]), ("omission", gaps[~gaps.is_reward])]:
        r = {"group": name, "n_gaps": len(g), **{f"q{x}": g.gap_s.quantile(x) for x in q}}
        for t_ in (0.3, 0.5, 1, 2, 5, 10, 20, 60):
            r[f"n_over_{t_}s"] = int((g.gap_s > t_).sum())
        rows.append(r)
    pd.DataFrame(rows).to_csv(GT / "1_gap_quantiles.csv", index=False)
    gb = pd.cut(gaps.gap_s, [0, 0.3, 1, 2, 5, 10, 20, np.inf], right=False)
    gaps.groupby(gb, observed=True).agg(n=("gap_s", "size"), median_max_proj=("gap_max_proj", "median"),
                                        p90_max_proj=("gap_max_proj", lambda x: x.quantile(0.9)),
                                        share_beyond_10cm=("gap_max_proj", lambda x: (x > 10).mean()),
                                        share_rewarded_visit=("is_reward", "mean")).to_csv(GT / "1_gap_length_vs_distance.csv")
    sb = pd.cut(gaps.gap_start_rel, [0, 2, 5, 10, 20, np.inf], right=False)
    gaps.groupby(sb, observed=True).gap_s.describe(percentiles=[0.5, 0.9, 0.99]).to_csv(GT / "1_gap_by_time_since_arrival.csv")
    bouts.groupby("is_reward").bout_s.describe(percentiles=[0.1, 0.5, 0.9, 0.99]).to_csv(GT / "1_bout_durations.csv")
    v.groupby("is_reward").n_bouts.describe(percentiles=[0.5, 0.9, 0.99]).to_csv(GT / "1_bouts_per_visit.csv")

    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
    bins = np.logspace(-3, 3.2, 63)
    for a in ANIMALS:
        ax[0, 0].hist(gaps.loc[gaps.animal == a, "gap_s"], bins=bins, histtype="step", label=a)
    ax[0, 0].hist(gaps.gap_s, bins=bins, histtype="step", color="k", lw=2, label="pooled")
    for lab, m in (("rewarded visits", gaps.is_reward), ("omission visits", ~gaps.is_reward)):
        ax[0, 1].hist(gaps.loc[m, "gap_s"], bins=bins, histtype="step", label=lab)
    for lab, m in zip(["0-2", "2-5", "5-10", "10-20", "20+"], [sb.cat.codes == k for k in range(5)]):
        ax[0, 2].hist(gaps.loc[m, "gap_s"], bins=bins, histtype="step", label=f"gap starts {lab} s after arrival")
    for a_ in ax[0]:
        a_.set_xscale("log")
        a_.set_yscale("log")
        a_.set_xlabel("within-visit gap, poke-out to next poke-in (s, log axis)")
        a_.set_ylabel("gaps per log-spaced bin (log axis)")
        a_.legend(fontsize=7)
        for G in (0.5, 2, 20):
            a_.axvline(G, color="0.7", ls=":")
    x = np.sort(gaps.gap_s.to_numpy())
    ax[1, 0].step(x, 1 - np.arange(len(x)) / len(x), where="post", color="k")
    ax[1, 0].set_xscale("log")
    ax[1, 0].set_yscale("log")
    ax[1, 0].set_xlabel("gap (s, log axis)")
    ax[1, 0].set_ylabel("share of gaps longer than x (log axis)")
    for lab, m in (("rewarded", bouts.is_reward), ("omission", ~bouts.is_reward)):
        ax[1, 1].hist(bouts.loc[m, "bout_s"], bins=bins, histtype="step", label=lab)
    ax[1, 1].set_xscale("log")
    ax[1, 1].set_yscale("log")
    ax[1, 1].set_xlabel("bout duration, beam broken (s, log axis)")
    ax[1, 1].set_ylabel("bouts per bin (log axis)")
    ax[1, 1].legend(fontsize=7)
    ok = gaps.gap_max_proj.notna()
    ax[1, 2].scatter(gaps.gap_s[ok], gaps.gap_max_proj[ok].clip(0.1), s=1, alpha=0.2, color="k")
    ax[1, 2].set_xscale("log")
    ax[1, 2].set_yscale("log")
    ax[1, 2].axhline(10, color="tab:red", ls=":")
    ax[1, 2].set_xlabel("gap (s, log axis)")
    ax[1, 2].set_ylabel("largest projected distance from well in the gap (cm, log; floor 0.1)")
    fig.suptitle("Within-visit gaps between poke bouts at the visit's port (all 44,592 visits)")
    fig.tight_layout()
    fig.savefig(PLOTS / "gap_distribution.png", dpi=120)
    plt.close(fig)

    # 2-3. per G
    rows, rem, spans = [], [], []
    for G in GS:
        t = tag(G)
        touched = v[f"{t}_touched"]
        new_span = v[f"{t}_new_end"] - v.arrival
        for name, g in [("all", v), *[(a, v[v.animal == a]) for a in ANIMALS]]:
            m = g[f"{t}_touched"]
            r = dict(G=G, group=name, visits_touched=int(m.sum()), n_visits=len(g))
            for sbn in SPAN_LABELS:
                r[f"touched_{sbn}"] = int((m & (g.span_bin == sbn)).sum())
            r["touched_rewarded"] = int((m & g.is_reward).sum())
            r["touched_omission"] = int((m & ~g.is_reward).sum())
            for k in COLS:
                tot = g[f"base_{k}"].sum()
                r[f"{k}_removed"] = g[f"{t}_{k}"].sum()
                r[f"{k}_share"] = r[f"{k}_removed"] / tot if tot else np.nan
            ns = (g[f"{t}_new_end"] - g.arrival)
            for s_ in THR:
                r[f"new_over_{s_}s"] = int((ns > s_).sum())
            r.update({f"new_q{x}": ns.quantile(x) for x in (0.5, 0.9, 0.99, 0.999)})
            r["new_max"] = ns.max()
            rem.append(r)
        # ordinary visits under 10 s
        for rew in (True, False):
            g = v[(v.span < 10) & (v.is_reward == rew)]
            cut = g.departure - g[f"{t}_new_end"]
            rows.append(dict(G=G, rewarded=rew, n=len(g), share_touched=g[f"{t}_touched"].mean(),
                             cut_s_sum=cut.sum(), cut_s_median_touched=cut[g[f"{t}_touched"]].median(),
                             cut_share_of_span=cut.sum() / g.span.sum()))
    pd.DataFrame(rem).to_csv(GT / "2_by_G.csv", index=False)
    pd.DataFrame(rows).to_csv(GT / "3_ordinary_visits_under_10s.csv", index=False)
    # distance in the cutting gap for ordinary visits (first gap > G)
    rows = []
    for G in GS:
        first = gaps[gaps.gap_s > G].sort_values("k").groupby(["epoch_id", "visit"]).head(1)
        first = first.merge(v[["epoch_id", "visit", "span"]], on=["epoch_id", "visit"])
        for lab, f in (("span<10", first[first.span < 10]), ("span>=10", first[first.span >= 10])):
            rows.append(dict(G=G, visits=lab, n=len(f), median_max_proj_in_cut_gap=f.gap_max_proj.median(),
                             share_beyond_10cm=(f.gap_max_proj > 10).mean()))
    pd.DataFrame(rows).to_csv(GT / "3_distance_in_cutting_gap.csv", index=False)
    # per day at G_best
    t = tag(g_best)
    day = v.groupby(["animal", "date"]).apply(lambda g: pd.Series(
        {"touched": int(g[f"{t}_touched"].sum()),
         **{f"{k}_share": g[f"{t}_{k}"].sum() / max(g[f"base_{k}"].sum(), 1) for k in ("immobile_s", "nl_swr", "nl_noswr")}}),
        include_groups=False).reset_index().sort_values("immobile_s_share", ascending=False)
    day.to_csv(GT / f"2_by_day_G{g_best:g}.csv", index=False)
    # the 26 visits over 60 s
    o = v[v.span > 60][["epoch_id", "visit", "span", "n_bouts", "max_gap", *[f"{tag(G)}_new_end" for G in GS], "arrival"]]
    for G in GS:
        o[f"new_span_{tag(G)}"] = o[f"{tag(G)}_new_end"] - o.arrival
    o = o.drop(columns=[f"{tag(G)}_new_end" for G in GS] + ["arrival"])
    o.merge(pd.read_parquet(TABLES / "all_visits.parquet")[["epoch_id", "visit", "class"]], on=["epoch_id", "visit"]) \
        .sort_values("span", ascending=False).to_csv(GT / "2_visits_over_60s.csv", index=False)

    # 4-5. comparison at G_best
    rows = []
    for name, g in [("all", v), *[(a, v[v.animal == a]) for a in ANIMALS]]:
        def summ(label, parts, touched, new_end):
            r = dict(group=name, rule=label, visits_touched=int(touched.sum()))
            for k in COLS:
                val = sum(g[p_ + k].sum() for p_ in parts) if parts else 0
                r[f"{k}_removed"] = val
                r[f"{k}_share"] = val / g[f"base_{k}"].sum()
            ns = new_end - g.arrival
            r["still_over_20s"] = int((ns > 20).sum())
            r["still_over_60s"] = int((ns > 60).sum())
            return r
        gt = g[f"{t}_touched"]
        e_gap = g[f"{t}_new_end"]
        c20 = np.minimum(g.departure, g.arrival + 20)
        c60 = np.minimum(g.departure, g.arrival + 60)
        rows += [
            summ("none", [], gt & False, g.departure),
            summ(f"gap G={g_best:g}", [f"{t}_"], gt, e_gap),
            summ("cap 20 s", ["cap20_"], g.span > 20, c20),
            summ("cap 60 s", ["cap60_"], g.span > 60, c60),
            summ(f"gap + cap 20", [f"{t}_", f"{t}_cap20after_"], gt | (e_gap - g.arrival > 20), np.minimum(e_gap, c20)),
            summ(f"gap + cap 60", [f"{t}_", f"{t}_cap60after_"], gt | (e_gap - g.arrival > 60), np.minimum(e_gap, c60)),
        ]
    pd.DataFrame(rows).to_csv(GT / f"5_comparison_G{g_best:g}.csv", index=False)

    # 6. time-until-leaving shift
    ev = load("events")
    rows = []
    for G, g in ev.groupby("G"):
        rows.append(dict(G=G, n_events=len(g), n_visits=g.groupby(["epoch_id", "visit"]).ngroups,
                         **{f"shift_q{x}": g["shift"].quantile(x) for x in (0.1, 0.25, 0.5, 0.75, 0.9)},
                         shift_max=g["shift"].max()))
    pd.DataFrame(rows).to_csv(GT / "6_time_until_leaving_shift.csv", index=False)


if __name__ == "__main__":
    main(float(sys.argv[1]))
