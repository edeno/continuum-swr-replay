"""Pool leave/*.parquet into the leave-rule tables (questions 1-4, 6, 7). Read-only."""

from __future__ import annotations

import numpy as np
import pandas as pd
from common import OUT, TABLES, cohort

L = OUT / "leave"
LT = TABLES / "leave"
LT.mkdir(exist_ok=True)
SPAN_BINS = [0, 5, 10, 20, 60, np.inf]
SPAN_LABELS = ["0-5", "5-10", "10-20", "20-60", "60+"]
THR = [10, 20, 30, 60, 120, 300]
COLS = ["analyzed_s", "immobile_s", "nl_swr", "nl_noswr", "swr", "stops_touched", "stops_started"]


def load(kind):
    return pd.concat([pd.read_parquet(f) for f in sorted(L.glob(f"*_{kind}.parquet"))], ignore_index=True)


def main() -> None:
    c = cohort()[["epoch_id", "animal", "date", "first_exposure"]]
    tv = load("touched").merge(c, on="epoch_id", validate="many_to_one")
    av = load("allvisits").merge(c, on="epoch_id", validate="many_to_one")
    chk = load("check")
    old = pd.read_parquet(TABLES / "all_visits.parquet")[["epoch_id", "visit", "class", "span"]]
    tv["span_bin"] = pd.cut(tv.span, SPAN_BINS, labels=SPAN_LABELS, right=False)
    tv = tv.merge(old[["epoch_id", "visit", "class"]], on=["epoch_id", "visit"], how="left")
    tv.to_csv(LT / "touched_visits.csv", index=False)
    print("epochs", av.epoch_id.nunique(), "visits", len(av), "bout mismatches", chk.bout_mismatch.sum())

    # 1. counts
    g = tv.groupby(["T", "variant"])
    cnt = pd.concat([g.size().rename("n_touched"),
                     g.time_cut.sum().rename("time_cut_s"),
                     g.pokes_after_cut.apply(lambda x: (x > 0).mean()).rename("share_with_pokes_after_cut")], axis=1)
    cnt.to_csv(LT / "1_touched_counts.csv")
    tv.groupby(["T", "variant", "animal"]).size().unstack("animal").to_csv(LT / "1_touched_by_animal.csv")
    tv.groupby(["T", "variant", "span_bin"], observed=False).size().unstack("span_bin").to_csv(LT / "1_touched_by_span.csv")
    # share of all visits per span bin touched (T=2 a)
    av["span_bin"] = pd.cut(av.span, SPAN_BINS, labels=SPAN_LABELS, right=False)
    p = tv[(tv["T"] == 2) & (tv.variant == "a")]
    share = (p.groupby("span_bin", observed=False).size() / av.groupby("span_bin", observed=False).size()).rename("share_touched_T2a")
    pd.concat([av.groupby("span_bin", observed=False).size().rename("n_visits"), share], axis=1).to_csv(LT / "1_share_touched_by_span_T2a.csv")
    tv.groupby(["T", "variant", "animal", "date"]).size().unstack(["T", "variant"]).fillna(0).astype(int).to_csv(LT / "1_touched_by_day.csv")

    # 2. removals
    base = {k: av[f"base_{k}"].sum() for k in COLS}
    out = []
    for level, keys in [("all", []), ("animal", ["animal"]), ("day", ["animal", "date"])]:
        groups = [("all", av, tv)] if not keys else [
            (k if isinstance(k, str) else "_".join(map(str, k)), a_, tv.merge(a_[keys].drop_duplicates(), on=keys))
            for k, a_ in av.groupby(keys)]
        for name, a_, t_ in groups:
            for (T, var), x in [((T, var), t_[(t_["T"] == T) & (t_.variant == var)])
                                for T in (1.0, 2.0, 5.0) for var in ("a", "b")]:
                r = dict(level=level, group=name, T=T, variant=var, visits_touched=len(x), n_visits=len(a_))
                for k in COLS:
                    tot = a_[f"base_{k}"].sum()
                    rm = x[f"rm_{k}"].sum()
                    r[f"{k}_total"], r[f"{k}_removed"] = tot, rm
                    r[f"{k}_share"] = rm / tot if tot else np.nan
                out.append(r)
    rem = pd.DataFrame(out)
    rem.to_csv(LT / "2_removals.csv", index=False)

    # 3. new spans (T=2 a primary) vs old; per T/variant pooled
    rows = []
    for (T, var) in [(None, None)] + [(T, v) for T in (1.0, 2.0, 5.0) for v in ("a", "b")]:
        ns = av[["epoch_id", "visit", "animal", "span"]].copy()
        if T is not None:
            x = tv[(tv["T"] == T) & (tv.variant == var)][["epoch_id", "visit", "new_span"]]
            ns = ns.merge(x, on=["epoch_id", "visit"], how="left")
            ns["span"] = ns.new_span.fillna(ns.span)
        for a, gg in [("all", ns), *ns.groupby("animal")]:
            r = dict(rule="old" if T is None else f"T{int(T)}{var}", animal=a)
            r.update({f"q{q}": gg.span.quantile(q / 100) for q in (50, 90, 99, 99.9)})
            r["max"] = gg.span.max()
            r.update({f"n_over_{s}": int((gg.span > s).sum()) for s in THR})
            rows.append(r)
    pd.DataFrame(rows).to_csv(LT / "3_new_span_distribution.csv", index=False)
    o60 = old[old.span > 60].merge(p[["epoch_id", "visit", "new_span", "time_cut", "pokes_after_cut",
                                       "run_start_rel", "run_max_proj"]], on=["epoch_id", "visit"], how="left")
    o60["new_span"] = o60.new_span.fillna(o60.span)
    o60.sort_values("span", ascending=False).to_csv(LT / "3_visits_over_60s_after_rule.csv", index=False)

    # 4. combos after leave (T=2 a)
    rows = []
    for a, gg in [("all", av), *av.groupby("animal")]:
        for name in ("leave", "cap20_after", "cap60_after", "whole60_after"):
            r = dict(animal=a, step=name)
            for k in COLS:
                r[k] = gg[f"{name}_{k}"].sum()
                r[f"{k}_share"] = r[k] / gg[f"base_{k}"].sum()
            rows.append(r)
        for combo, parts in (("leave+cap20", ("leave", "cap20_after")), ("leave+cap60", ("leave", "cap60_after")),
                             ("leave+whole60", ("leave", "whole60_after"))):
            r = dict(animal=a, step=combo)
            for k in COLS:
                r[k] = sum(gg[f"{q}_{k}"].sum() for q in parts)
                r[f"{k}_share"] = r[k] / gg[f"base_{k}"].sum()
            rows.append(r)
    pd.DataFrame(rows).to_csv(LT / "4_leave_plus_cap.csv", index=False)
    pd.Series(base).to_csv(LT / "base_totals.csv")

    # 6. edge cases and poke distances
    e = dict(
        n_visits=len(av),
        dist_at_arrival_gt_10=int((tv.query("T==2 and variant=='a'").dist_at_arrival > 10).sum()),
        T2a_run_before_first_poke_out=int(p.run_before_first_poke_out.sum()),
        T2a_beyond10_in_first_bout=int(p.beyond_10_in_first_bout.sum()),
        T2a_first_visit=int(p.is_first_visit.sum()), T2a_last_visit=int(p.is_last_visit.sum()),
        T2a_new_span_zero_or_less=int((p.new_span <= 0).sum()),
    )
    pd.Series(e).to_csv(LT / "6_edge_cases.csv")
    b = load("bouts").merge(c, on="epoch_id")
    w = b.groupby(["animal", "port"]).agg(n_bouts=("proj_med", "size"), proj_median=("proj_med", "median"),
                                          proj_p95=("proj_med", lambda x: x.quantile(0.95)),
                                          share_bouts_proj_gt_10=("proj_med", lambda x: (x > 10).mean()),
                                          head_median=("head_med", "median"))
    w.to_csv(LT / "6_distance_during_pokes_by_animal_well.csv")
    print(w.round(2).to_string())

    # 7. time-until-leaving change for kept events in touched visits
    k = load("events_kept")
    k = k.merge(p[["epoch_id", "visit"]], on=["epoch_id", "visit"])
    ch = k.old_until - k.new_until
    s7 = pd.Series({"n_events_changed": int((ch > 1e-9).sum()), "n_events_total_selected": base["nl_swr"] + base["nl_noswr"],
                    **{f"change_q{q}": ch.quantile(q / 100) for q in (10, 25, 50, 75, 90, 99)}, "change_max": ch.max()})
    s7.to_csv(LT / "7_time_until_leaving_change.csv")
    print(s7.round(2))


if __name__ == "__main__":
    main()
