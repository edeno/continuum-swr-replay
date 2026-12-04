"""Pool the per-epoch outputs into the question tables (B, C, D-class, E, F, G).

Reads ``per_epoch/*.parquet`` (from per_epoch.py), writes ``tables/*.csv`` and
the distribution plots. Read-only on project data.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import PER_EPOCH, PLOTS, TABLES, cohort

from per_epoch import RULES, TSA_LABELS, TSLM_LABELS

THRESHOLDS = [10, 20, 30, 60, 120, 300]
ANIMALS = ["chimi", "j16", "peanut", "senor", "wilbur"]


def load(kind: str) -> pd.DataFrame:
    files = sorted(PER_EPOCH.glob(f"*_{kind}.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def visits_table() -> pd.DataFrame:
    c = cohort()
    v = load("visits").merge(c, on="epoch_id", how="left", validate="many_to_one")
    v["span"] = v.departure_time - v.arrival_time
    v["epoch_number"] = v.epoch.str[:2].astype(int)
    # order of the epoch within the day, among the cohort's epochs that day
    v["epoch_of_day"] = v.groupby(["animal", "date"]).epoch_number.rank(method="dense").astype(int)
    days = c.groupby("animal").date.apply(lambda d: sorted(d.unique()))
    v["training_day"] = [days[a].index(d) + 1 for a, d in zip(v.animal, v.date)]
    v["n_training_days"] = v.animal.map(days.map(len))
    g = v.groupby("epoch_id")
    v["n_visits_epoch"] = g.visit.transform("size")
    v["is_last_visit"] = v.visit == v.n_visits_epoch - 1
    v["is_first_visit"] = v.visit == 0
    frame_len = v.frame_end - v.frame_start
    v["start_frac_of_epoch"] = (v.arrival_time - v.frame_start) / frame_len
    v["time_left_after_s"] = v.frame_end - v.departure_time
    v["time_before_s"] = v.arrival_time - v.frame_start
    v["prev_is_reward"] = g.is_reward.shift(1)
    v["prev_port"] = g.port.shift(1)
    v["next_port"] = g.port.shift(-1)
    v["next_patch"] = g.patch.shift(-1)
    v["prev_patch"] = g.patch.shift(1)
    v["next_is_patch_change"] = (v.next_patch != v.patch) & v.next_patch.notna()
    v["arrived_by_patch_change"] = (v.prev_patch != v.patch) & v.prev_patch.notna()
    # omissions in a row ending with this visit (0 if rewarded)
    om = []
    for _, gg in v.groupby("epoch_id", sort=False):
        run = 0
        for r in gg.is_reward.to_numpy():
            run = 0 if r else run + 1
            om.append(run)
    v["omission_run"] = pd.Series(om, index=np.concatenate(
        [gg.index.to_numpy() for _, gg in v.groupby("epoch_id", sort=False)]))
    v["gap_to_next_arrival_s"] = g.arrival_time.shift(-1) - v.departure_time
    v["first_bout_s"] = v.first_poke_out_time - v.arrival_time
    v["after_first_bout_s"] = v.departure_time - v.first_poke_out_time
    v["immobile_frac"] = v.immobile_s / v.covered_s
    # any excursion away from the well and back (>= 2 s beyond 10 cm)
    v["has_excursion"] = v.s_beyond_10cm_proj >= 2.0
    return v


def classify(v: pd.DataFrame) -> pd.Series:
    """Class of each visit (meant for long ones); thresholds stated in the report."""
    epoch_end = v.time_left_after_s < 2.0
    mostly_excluded = v.excluded_s > 0.5 * v.covered_s
    # away from the well (projected position > 10 cm from its node) for at least
    # a quarter of the span: the visit rule merged two stays at one well
    left = v.s_beyond_10cm_proj >= 0.25 * v.span
    sitting = v.immobile_frac >= 0.8
    cls = np.select(
        [epoch_end | mostly_excluded, left, sitting, ~sitting],
        ["4_artifact_epoch_end_or_excluded", "3_left_and_returned",
         "1_immobile_at_well", "2_at_well_moving"],
        default="5_other",
    )
    return pd.Series(cls, index=v.index)


def part_a(v: pd.DataFrame) -> None:
    """Mechanisms by span bin, all visits: re-pokes, excursions, epoch end, excluded time."""
    bins = [0, 5, 10, 20, 60, np.inf]
    lab = ["<5", "5-10", "10-20", "20-60", ">60"]
    v = v.assign(span_bin=pd.cut(v.span, bins, labels=lab, right=False))
    t = v.groupby("span_bin", observed=True).agg(
        n=("span", "size"),
        share_multi_bout=("n_physical_poke_bouts", lambda x: (x > 1).mean()),
        median_bouts=("n_physical_poke_bouts", "median"),
        median_after_first_bout_s=("after_first_bout_s", "median"),
        share_has_excursion=("has_excursion", "mean"),
        share_away_quarter=("class", lambda c: (c == "3_left_and_returned").mean()),
        n_closed_by_epoch_end=("time_left_after_s", lambda x: int((x < 2).sum())),
        n_with_excluded_time=("excluded_s", lambda x: int((x > 0).sum())),
        share_rewarded=("is_reward", "mean"),
        median_immobile_frac=("immobile_frac", "median"),
    )
    t.to_csv(TABLES / "A_mechanisms_by_span.csv")


def part_b(v: pd.DataFrame) -> None:
    q = [0.5, 0.9, 0.99, 0.999, 1.0]
    rows = []
    for a, gg in [("all", v), *v.groupby("animal")]:
        r = {"animal": a, "n_visits": len(gg), "n_epochs": gg.epoch_id.nunique()}
        r.update({f"q{int(x * 1000) / 10:g}": gg.span.quantile(x) for x in q})
        r.update({f"n_over_{t}s": int((gg.span > t).sum()) for t in THRESHOLDS})
        r["rewarded_median_s"] = gg.loc[gg.is_reward, "span"].median()
        r["omission_median_s"] = gg.loc[~gg.is_reward, "span"].median()
        r["rewarded_n_over_20s"] = int((gg.is_reward & (gg.span > 20)).sum())
        r["omission_n_over_20s"] = int((~gg.is_reward & (gg.span > 20)).sum())
        rows.append(r)
    pd.DataFrame(rows).to_csv(TABLES / "B_duration_by_animal.csv", index=False)
    for level, keys in [("day", ["animal", "date", "training_day"]),
                        ("epoch", ["animal", "date", "epoch", "epoch_id"])]:
        agg = v.groupby(keys).agg(n_visits=("span", "size"), median_s=("span", "median"),
                                  max_s=("span", "max"))
        for t in THRESHOLDS:
            agg[f"n_over_{t}s"] = v.groupby(keys).span.apply(lambda s, t=t: int((s > t).sum()))
        agg.reset_index().to_csv(TABLES / f"B_counts_by_{level}.csv", index=False)

    # plots: log histogram and survival
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    bins = np.logspace(np.log10(0.05), np.log10(1500), 70)
    for a in ANIMALS:
        s = v.loc[v.animal == a, "span"]
        axes[0].hist(s, bins=bins, histtype="step", label=f"{a} (n={len(s)})")
        x = np.sort(s.to_numpy())
        axes[1].step(x, 1 - np.arange(len(x)) / len(x), where="post", label=a)
    x = np.sort(v.span.to_numpy())
    axes[1].step(x, 1 - np.arange(len(x)) / len(x), where="post", color="k", lw=2, label="pooled")
    for ax in axes[:2]:
        ax.set_xscale("log")
        ax.set_xlabel("visit span, arrival to departure (s, log axis)")
    axes[0].set_ylabel("visits per log-spaced bin (log axis)")
    axes[0].set_yscale("log")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("fraction of visits longer than x (log axis)")
    for t in (20, 60):
        axes[1].axvline(t, color="0.6", ls=":")
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    for lab, m in [("rewarded", v.is_reward), ("omission", ~v.is_reward)]:
        axes[2].hist(v.loc[m, "span"], bins=bins, histtype="step", label=f"{lab} (n={m.sum()})")
    axes[2].set_xscale("log")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("visit span (s, log axis)")
    axes[2].set_ylabel("visits per bin (log axis)")
    axes[2].legend(fontsize=8)
    axes[0].set_title("B. Visit span by animal")
    axes[1].set_title("Survival: share of visits longer than x")
    axes[2].set_title("Rewarded vs omission (all animals)")
    fig.tight_layout()
    fig.savefig(PLOTS / "B_visit_span_distribution.png", dpi=130)
    plt.close(fig)


def part_c(v: pd.DataFrame) -> pd.DataFrame:
    cols = ["epoch_id", "animal", "date", "training_day", "n_training_days", "epoch",
            "epoch_of_day", "visit", "n_visits_epoch", "is_first_visit", "is_last_visit",
            "start_frac_of_epoch", "time_before_s", "time_left_after_s", "span", "port",
            "patch", "is_reward", "n_physical_poke_bouts", "first_bout_s",
            "after_first_bout_s", "prev_is_reward", "omission_run", "arrived_by_patch_change",
            "next_is_patch_change", "gap_to_next_arrival_s", "covered_s", "analyzed_s",
            "excluded_s", "immobile_s", "immobile_analyzed_s", "immobile_frac",
            "longest_immobile_run_s", "max_tslm_s", "n_moving_runs", "speed_median",
            "speed_p95", "dist_head_median", "dist_head_max", "dist_proj_max",
            "s_beyond_10cm_proj", "n_excursions_10cm_proj", "n_swr", "n_nl_swr",
            "n_nl_noswr", "n_stops", "has_excursion", "first_exposure", "class"]
    lv = v.loc[v.span > 20, cols].sort_values("span", ascending=False)
    lv.to_csv(TABLES / "C_D_visits_over_20s.csv", index=False)
    # clustering: are long visits next to each other in an epoch?
    long_idx = v.loc[v.span > 20, ["epoch_id", "visit"]]
    adj = 0
    for e, gg in long_idx.groupby("epoch_id"):
        s = np.sort(gg.visit.to_numpy())
        adj += int((np.diff(s) <= 2).sum())
    summary = {
        "n_over_20": len(lv), "n_over_60": int((lv.span > 60).sum()),
        "n_epochs_with_over_20": lv.epoch_id.nunique(),
        "pairs_within_2_visits": adj,
        "share_last_visit": lv.is_last_visit.mean(),
        "share_first_visit": lv.is_first_visit.mean(),
        "share_rewarded": lv.is_reward.mean(),
        "share_rewarded_all_visits": v.is_reward.mean(),
        "median_start_frac": lv.start_frac_of_epoch.median(),
        "share_next_patch_change": lv.next_is_patch_change.mean(),
        "share_next_patch_change_all": v.next_is_patch_change.mean(),
        "median_omission_run": lv.omission_run.median(),
    }
    pd.Series(summary).to_csv(TABLES / "C_summary_over_20s.csv")
    by_anim = v.assign(o20=v.span > 20, o60=v.span > 60).groupby("animal").agg(
        n_visits=("span", "size"), n_over_20=("o20", "sum"), n_over_60=("o60", "sum"),
        n_days=("date", "nunique"))
    by_anim.to_csv(TABLES / "C_by_animal.csv")
    # where: port and training day
    pd.crosstab([lv.animal], lv.port).to_csv(TABLES / "C_over_20s_by_port.csv")
    pd.crosstab([lv.animal], lv.training_day).to_csv(TABLES / "C_over_20s_by_training_day.csv")
    pd.crosstab([lv.animal], lv.epoch_of_day).to_csv(TABLES / "C_over_20s_by_epoch_of_day.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for a in ANIMALS:
        gg = v[v.animal == a]
        per_day = gg.groupby("training_day").agg(n=("span", "size"),
                                                 k=("span", lambda s: (s > 20).sum()))
        axes[0].plot(per_day.index, 1000 * per_day.k / per_day.n, "o-", label=a, ms=4)
    axes[0].set_xlabel("training day (cohort day number within animal)")
    axes[0].set_ylabel("visits > 20 s per 1000 visits")
    axes[0].legend(fontsize=8)
    axes[0].set_title("C. Long visits across training days")
    for a in ANIMALS:
        gg = lv[lv.animal == a]
        axes[1].scatter(gg.start_frac_of_epoch, gg.span, s=14, label=a)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("arrival time as a fraction of the epoch")
    axes[1].set_ylabel("visit span (s, log axis)")
    axes[1].set_title("Visits > 20 s: when in the epoch")
    axes[1].legend(fontsize=8)
    for a in ANIMALS:
        gg = lv[lv.animal == a]
        axes[2].scatter(gg.epoch_of_day + np.random.default_rng(0).uniform(-.2, .2, len(gg)),
                        gg.span, s=14, label=a)
    axes[2].set_yscale("log")
    axes[2].set_xlabel("epoch of the day (1 = first analyzed run epoch; jittered)")
    axes[2].set_ylabel("visit span (s, log axis)")
    axes[2].set_title("Visits > 20 s: which epoch of the day")
    fig.tight_layout()
    fig.savefig(PLOTS / "C_when_long_visits.png", dpi=130)
    plt.close(fig)
    return lv


def part_d_classes(v: pd.DataFrame) -> None:
    for thr in (20, 60):
        lv = v[v.span > thr]
        t = lv.groupby(["class"]).agg(n=("span", "size"), total_span_s=("span", "sum"),
                                      immobile_analyzed_s=("immobile_analyzed_s", "sum"))
        t.to_csv(TABLES / f"D_classes_over_{thr}s.csv")
        t2 = lv.groupby(["animal", "class"]).agg(n=("span", "size"), total_span_s=("span", "sum"))
        t2.to_csv(TABLES / f"D_classes_over_{thr}s_by_animal.csv")


def part_e_g(v: pd.DataFrame) -> None:
    ep = load("epoch").merge(cohort(), on="epoch_id", validate="one_to_one")
    stops = load("stops").merge(v[["epoch_id", "visit", "span"]], on=["epoch_id", "visit"],
                                how="left", validate="many_to_one")
    # E: long-visit share of what analyses see (visit time only)
    rows = []
    for a, gg in [("all", v), *v.groupby("animal")]:
        for thr in (20, 60):
            m = gg.span > thr
            sg = stops[stops.epoch_id.isin(gg.epoch_id.unique())]
            sm = sg.span > thr
            rows.append({
                "animal": a, "visit_over_s": thr, "n_visits": int(m.sum()),
                "span_s": gg.loc[m, "span"].sum(),
                "analyzed_s": gg.loc[m, "analyzed_s"].sum(),
                "immobile_analyzed_s": gg.loc[m, "immobile_analyzed_s"].sum(),
                "share_in_visit_analyzed_s": gg.loc[m, "analyzed_s"].sum() / gg.analyzed_s.sum(),
                "share_in_visit_immobile_s": gg.loc[m, "immobile_analyzed_s"].sum()
                / gg.immobile_analyzed_s.sum(),
                "nl_swr": int(gg.loc[m, "n_nl_swr"].sum()),
                "share_nl_swr": gg.loc[m, "n_nl_swr"].sum() / gg.n_nl_swr.sum(),
                "nl_noswr": int(gg.loc[m, "n_nl_noswr"].sum()),
                "share_nl_noswr": gg.loc[m, "n_nl_noswr"].sum() / gg.n_nl_noswr.sum(),
                "swr": int(gg.loc[m, "n_swr"].sum()),
                "share_swr": gg.loc[m, "n_swr"].sum() / gg.n_swr.sum(),
                "stops": int(sm.sum()), "share_stops": sm.mean(),
            })
    pd.DataFrame(rows).to_csv(TABLES / "E_long_visit_share.csv", index=False)
    # E per affected day
    day = v.groupby(["animal", "date"]).apply(lambda g: pd.Series({
        "n_over_20": int((g.span > 20).sum()),
        "share_immobile_s_over_20": g.loc[g.span > 20, "immobile_analyzed_s"].sum()
        / g.immobile_analyzed_s.sum(),
        "share_nl_over_20": g.loc[g.span > 20, ["n_nl_swr", "n_nl_noswr"]].sum().sum()
        / g[["n_nl_swr", "n_nl_noswr"]].sum().sum(),
        "share_swr_over_20": g.loc[g.span > 20, "n_swr"].sum() / g.n_swr.sum(),
    }), include_groups=False).reset_index()
    day[day.n_over_20 > 0].sort_values("share_immobile_s_over_20", ascending=False).to_csv(
        TABLES / "E_affected_days.csv", index=False)
    # consistency check: in-visit totals from visits vs epoch pass
    chk = v.groupby("epoch_id").agg(a=("analyzed_s", "sum"), i=("immobile_analyzed_s", "sum"),
                                    n=("n_swr", "sum"))
    chk = chk.join(ep.set_index("epoch_id")[["in_visit_analyzed_s",
                                             "in_visit_immobile_analyzed_s",
                                             "n_swr_in_visit", "n_events_selected",
                                             "n_events_not_in_visit"]])
    chk.to_csv(TABLES / "check_visit_vs_epoch_totals.csv")

    # G: removal per rule, per animal and per day
    base_cols = {"analyzed_s": "analyzed_s", "immobile_s": "immobile_analyzed_s",
                 "swr": "n_swr", "nl_swr": "n_nl_swr", "nl_noswr": "n_nl_noswr"}
    out = []
    for keys, level in [([], "all"), (["animal"], "animal"), (["animal", "date"], "day")]:
        grp = [("all", v)] if not keys else list(v.groupby(keys))
        for k, gg in grp:
            sg = stops[stops.epoch_id.isin(gg.epoch_id.unique())]
            for rule in ["none", *RULES]:
                r = {"level": level, "group": k if isinstance(k, str) else "_".join(map(str, k)),
                     "rule": rule}
                for short, col in base_cols.items():
                    tot = gg[col].sum()
                    rm = 0 if rule == "none" else gg[f"rm_{rule}_{short}"].sum()
                    r[f"{short}_total"] = tot
                    r[f"{short}_removed"] = rm
                    r[f"{short}_removed_share"] = rm / tot if tot else np.nan
                if rule == "none":
                    r["visits_touched"] = 0
                    r["stops_touched"] = 0
                    r["stops_fully_removed"] = 0
                else:
                    r["visits_touched"] = int((gg[f"rm_{rule}_analyzed_s"] > 0).sum())
                    rm_s = sg[f"rm_{rule}_s"]
                    r["stops_touched"] = int((rm_s > 0).sum())
                    r["stops_fully_removed"] = int(
                        ((rm_s >= sg.in_visit_immobile_s - 1e-6) & (sg.in_visit_immobile_s > 0)).sum())
                r["n_stops"] = len(sg)
                r["n_visits"] = len(gg)
                out.append(r)
    g = pd.DataFrame(out)
    g.to_csv(TABLES / "G_rule_removals.csv", index=False)


def part_f() -> None:
    s = load("state")
    s["sec"] = s.n_bins * s.dt
    t = s[s.grouping == "tslm"].copy()
    t["tslm"] = t.tslm_bin.astype(int).map(dict(enumerate(TSLM_LABELS)))
    c = cohort()[["epoch_id", "animal"]]
    t = t.merge(c, on="epoch_id")
    rows = []
    for (a, inv), gg in [(("all", iv), x) for iv, x in t.groupby("in_visit")] + [
            ((a, iv), x) for (a, iv), x in t.groupby(["animal", "in_visit"])]:
        for lab in TSLM_LABELS:
            x = gg[gg.tslm == lab]
            sec = x.sec.sum()
            rows.append({"animal": a, "in_visit": inv, "tslm": lab, "seconds": sec,
                         "nl_per_s": x.nl_any.sum() / sec if sec else np.nan,
                         "nl_swr_per_s_visit": x.nl_swr.sum() / sec if sec else np.nan,
                         "nl_noswr_per_s_visit": x.nl_noswr.sum() / sec if sec else np.nan,
                         "swr_per_s": x.swr.sum() / sec if sec else np.nan,
                         "mua_z_mean": x.mua_sum.sum() / x.n_bins.sum() if sec else np.nan,
                         "theta_z_mean": x.theta_sum.sum() / x.theta_n.sum()
                         if x.theta_n.sum() else np.nan,
                         "n_epochs": x.loc[x.sec > 0, "epoch_id"].nunique()})
    f = pd.DataFrame(rows)
    f.to_csv(TABLES / "F_rates_by_time_since_movement.csv", index=False)
    # time since arrival (in-visit)
    u = s[s.grouping == "tsa"].copy()
    u["tsa"] = u.tsa_bin.astype(int).map(dict(enumerate(TSA_LABELS)))
    u = u.merge(c, on="epoch_id")
    rows = []
    for a, gg in [("all", u), *u.groupby("animal")]:
        for lab in TSA_LABELS:
            x = gg[gg.tsa == lab]
            sec = x.sec.sum()
            rows.append({"animal": a, "tsa": lab, "seconds": sec,
                         "nl_swr_per_s": x.nl_swr.sum() / sec if sec else np.nan,
                         "nl_noswr_per_s": x.nl_noswr.sum() / sec if sec else np.nan,
                         "swr_per_s": x.swr.sum() / sec if sec else np.nan,
                         "mua_z_mean": x.mua_sum.sum() / x.n_bins.sum() if sec else np.nan,
                         "theta_z_mean": x.theta_sum.sum() / x.theta_n.sum()
                         if x.theta_n.sum() else np.nan,
                         "n_epochs": x.loc[x.sec > 0, "epoch_id"].nunique()})
    e = pd.DataFrame(rows)
    e.to_csv(TABLES / "E_rates_by_time_since_arrival.csv", index=False)

    fig, axes = plt.subplots(2, 4, figsize=(18, 7.5))
    for row, (tab, xcol, labs, title) in enumerate([
            (f[f.in_visit], "tslm", TSLM_LABELS, "time since last movement (s), in visits"),
            (e, "tsa", TSA_LABELS, "time since arrival (s), in visits")]):
        for col, (y, ylab) in enumerate([
                ("nl_swr_per_s" if row else "nl_swr_per_s_visit", "non-local with SWR / s"),
                ("nl_noswr_per_s" if row else "nl_noswr_per_s_visit", "non-local, no SWR / s"),
                ("swr_per_s", "SWR / s"), ("mua_z_mean", "mean MUA z")]):
            ax = axes[row, col]
            for a in ANIMALS:
                x = tab[tab.animal == a].set_index(xcol).reindex(labs)
                ax.plot(range(len(labs)), x[y], "o-", ms=4, label=a)
            x = tab[tab.animal == "all"].set_index(xcol).reindex(labs)
            ax.plot(range(len(labs)), x[y], "k-", lw=2, label="pooled")
            ax.set_xticks(range(len(labs)), labs, rotation=45)
            ax.set_xlabel(title)
            ax.set_ylabel(ylab)
        axes[row, 0].legend(fontsize=7)
    fig.suptitle("Immobile analyzed time only (speed < 4 cm/s, outside excluded time)")
    fig.tight_layout()
    fig.savefig(PLOTS / "F_rates_by_time_since_movement_and_arrival.png", dpi=130)
    plt.close(fig)


def main() -> None:
    v = visits_table()
    v["class"] = classify(v)
    v.to_parquet(TABLES / "all_visits.parquet")
    part_a(v)
    part_b(v)
    part_c(v)
    part_d_classes(v)
    part_e_g(v)
    part_f()


if __name__ == "__main__":
    main()
