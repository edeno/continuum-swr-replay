#!/usr/bin/env python
"""Summarize the isolation fits (SIMULATION numbers) in out/isolate/:
per animal, kind, scenario, condition and model, over the seeds: the mean and
SE (over seeds) of each value's estimate less truth (rew:cur, the role
levels), the mean truth, the mean reported SE; for each clock curve the
whole-curve coverage, the points with data outside the simultaneous band and
the mean |bias|/SE; and the clock penalties chosen. Writes
out/isolate_values.csv, out/isolate_curves.csv."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

IN = common.OUT / "isolate"
vals, curves = [], []
for js in sorted(IN.glob("*.json")):
    info = json.loads(js.read_text())
    stem = js.with_suffix("")
    v = pd.read_csv(f"{stem}_values.csv")
    v = v[(v.reading == "values") & (v.scale == "per_row_sd")]
    for r in v.itertuples():
        vals.append(
            {k: info[k] for k in ("animal", "kind", "scenario", "condition", "model", "seed")}
            | {"estimand": r.estimand_id, "estimate": r.estimate, "truth": r.truth, "se": r.se}
        )
    c = pd.read_csv(f"{stem}_curves.csv")
    c = c[(c.table == "clock_curves") & (c.events.fillna(1) > 0)]
    pen = {k: v for k, v in info["log_penalty"].items() if "time" in k}
    for name, g in c.groupby("truth_name"):
        p = [v for k, v in pen.items() if ("start" in k) == ("start" in name)]
        curves.append(
            {k: info[k] for k in ("animal", "kind", "scenario", "condition", "model", "seed")}
            | {
                "curve": name,
                "covered": bool(g.inside.all()),
                "n_fail": int((~g.inside).sum()),
                "n_points": len(g),
                "mean_abs_err_over_se": float(np.mean(np.abs(g.estimate - g.truth) / g.se)),
                "log_penalty": p[0] if p else np.nan,
            }
        )
v = pd.DataFrame(vals)
v["error"] = v.estimate - v.truth
key = ["animal", "kind", "scenario", "condition", "model", "estimand"]
out = (
    v.groupby(key)
    .agg(
        n_seeds=("seed", "nunique"),
        mean_error=("error", "mean"),
        sd_error=("error", "std"),
        mean_truth=("truth", "mean"),
        mean_reported_se=("se", "mean"),
    )
    .reset_index()
)
out["se_of_mean"] = out.sd_error / np.sqrt(out.n_seeds)
out.to_csv(common.OUT / "isolate_values.csv", index=False)
c = pd.DataFrame(curves)
co = (
    c.groupby(["animal", "kind", "scenario", "condition", "model", "curve"])
    .agg(
        n_seeds=("seed", "nunique"),
        curve_coverage=("covered", "mean"),
        mean_fail=("n_fail", "mean"),
        n_points=("n_points", "mean"),
        mean_abs_err_over_se=("mean_abs_err_over_se", "mean"),
        mean_log_penalty=("log_penalty", "mean"),
    )
    .reset_index()
)
co.to_csv(common.OUT / "isolate_curves.csv", index=False)
with pd.option_context("display.width", 250, "display.max_rows", 500):
    print(
        out[out.estimand.isin(["rew:cur", "role_current", "role_previous"])]
        .round(3)
        .to_string(index=False)
    )
    print(co.round(3).to_string(index=False))
