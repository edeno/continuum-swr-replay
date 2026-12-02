#!/usr/bin/env python
"""Paired table, default fit against ``first_<cut>s`` (SIMULATION numbers).

Default: the finished runs' readings and truth (animal unit, read only).
Cut: out/first_cut. Paired by seed. Per cell (animal, kind), model, cut and
penalty mode, for rew:cur and role_current: mean error and its SE over the
seeds, mean reported SE, SD over seeds / mean reported SE, n seeds; the
counts of unrewarded current-arm events kept and dropped and unrewarded
visits kept. For the curves: the share of points with data inside the
simultaneous band and the share of units at the penalty limit.

Writes out/first_cut_values.csv, out/first_cut_curves.csv.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

IN = common.OUT / "first_cut"
FILE_KIND = {"SWR": "swr", "No SWR": "no_swr"}
CURVE_TABLES = ("clock_curves", "drift_curves", "recency_curves")
TRUTH_NAME = {"drift_curves": "visit_index", "recency_curves": "trials_since_last_visit"}

cut_vals, cut_curves, info = [], [], []
for js in sorted(IN.glob("*.json")):
    i = json.loads(js.read_text())
    stem = str(js.with_suffix(""))
    info.append(i)
    v = pd.read_csv(f"{stem}_values.csv")
    v = v[(v.reading == "values") & (v.scale.isin(["per_row_sd"]))]
    for r in v.itertuples():
        cut_vals.append({**{k: i[k] for k in ("animal", "kind", "model", "seed", "cut", "penalty")},
                         "estimand": r.estimand_id, "estimate": r.estimate, "truth": r.truth, "se": r.se})
    c = pd.read_csv(f"{stem}_curves.csv")
    c = c[c.table.isin(CURVE_TABLES) & (c.events.fillna(1) > 0)]
    for (t, n), g in c.groupby(["table", "truth_name"]):
        at = [b for k, (lp, b) in i["log_penalty"].items() if (("start" in k) == ("start" in n)) and (
            (t == "clock_curves" and "time" in k) or (t == "drift_curves" and "visit_index" in k)
            or (t == "recency_curves" and "trials_since_last_visit" in k))]
        lp = [lp for k, (lp, b) in i["log_penalty"].items() if (("start" in k) == ("start" in n)) and (
            (t == "clock_curves" and "time" in k) or (t == "drift_curves" and "visit_index" in k)
            or (t == "recency_curves" and "trials_since_last_visit" in k))]
        cut_curves.append({**{k: i[k] for k in ("animal", "kind", "model", "seed", "cut", "penalty")},
                           "table": t, "curve": n, "point_inside": g.inside.mean(),
                           "all_inside": bool(g.inside.all()),
                           "log_penalty": lp[0] if lp else np.nan,
                           "at_limit": (lp[0] >= 19.9) if lp and lp[0] is not None else np.nan})
info = pd.DataFrame(info)
cells = info[["animal", "kind", "model"]].drop_duplicates()
seeds = info.groupby(["animal", "kind", "model"])["seed"].apply(lambda s: sorted(set(s)))

dvals, dcurves = [], []
for (animal, kind, model), ss in seeds.items():
    for seed in ss:
        run = common.RUNS / f"validation-core__response-simulated-nothing-{seed}"
        folder = run / "readings" / f"{animal}__{FILE_KIND[kind]}__{model.replace(':', '_')}__animal"
        truth = pd.read_parquet(run / "truth" / f"{animal}.parquet")
        variant = "length_adjusted" if model.endswith(":len") else "unadjusted"
        truth = truth[(truth.fit_by == "animal") & (truth.kind == kind) & truth.variant.isin([variant, "any"])]
        v = pd.read_parquet(folder / "values.parquet")
        v = v[v.scale == "per_row_sd"].merge(
            truth[truth.reading == "values"][["name", "scale", "truth"]],
            left_on=["estimand_id", "scale"], right_on=["name", "scale"], how="left")
        for r in v.itertuples():
            dvals.append({"animal": animal, "kind": kind, "model": model, "seed": seed, "cut": np.inf,
                          "penalty": "reml", "estimand": r.estimand_id, "estimate": r.estimate,
                          "truth": r.truth, "se": r.se})
        for t in CURVE_TABLES:
            f = folder / f"{t}.parquet"
            if not f.exists():
                continue
            c = pd.read_parquet(f)
            c["curve"] = c["axis"] if t == "clock_curves" else TRUTH_NAME[t]
            tt = truth[truth.reading == t][["name", "point", "truth"]].rename(columns={"name": "curve"})
            c = c.merge(tt, on=["curve", "point"], how="left")
            c = c[c.events.fillna(1) > 0]
            c["inside"] = (c.low <= c.truth) & (c.truth <= c.high)
            for n, g in c.groupby("curve"):
                dcurves.append({"animal": animal, "kind": kind, "model": model, "seed": seed, "cut": np.inf,
                                "penalty": "reml", "table": t, "curve": n, "point_inside": g.inside.mean(),
                                "all_inside": bool(g.inside.all()), "log_penalty": g.log_penalty.iloc[0],
                                "at_limit": g.log_penalty.iloc[0] >= 19.9})

vals = pd.concat([pd.DataFrame(dvals), pd.DataFrame(cut_vals)], ignore_index=True)
vals = vals[vals.estimand.isin(["rew:cur", "role_current"])]
vals["error"] = vals.estimate - vals.truth
key = ["animal", "kind", "model", "estimand", "cut", "penalty"]
out = vals.groupby(key).agg(n=("seed", "nunique"), mean_error=("error", "mean"), sd=("estimate", "std"),
                            mean_se=("se", "mean"), mean_truth=("truth", "mean")).reset_index()
out["se_of_mean"] = out.sd / np.sqrt(out.n)
out["sd_over_se"] = out.sd / out.mean_se
cnt = info.groupby(["animal", "kind", "cut"])[["rew0_cur_events_kept", "rew0_cur_events_dropped",
                                                "rew0_visits_full", "rew0_visits_kept"]].first().reset_index()
out = out.merge(cnt, on=["animal", "kind", "cut"], how="left")
# pair: only seeds present in both
out.to_csv(common.OUT / "first_cut_values.csv", index=False)
curves = pd.concat([pd.DataFrame(dcurves), pd.DataFrame(cut_curves)], ignore_index=True)
co = curves.groupby(["animal", "kind", "model", "table", "curve", "cut", "penalty"]).agg(
    n=("seed", "nunique"), point_inside=("point_inside", "mean"), curve_coverage=("all_inside", "mean"),
    share_at_limit=("at_limit", "mean"), mean_log_penalty=("log_penalty", "mean")).reset_index()
co.to_csv(common.OUT / "first_cut_curves.csv", index=False)
with pd.option_context("display.width", 260, "display.max_rows", 500):
    print(out.round(3).to_string(index=False))
    print(co[co.animal.isin(["j16", "chimi"])].round(3).to_string(index=False))
