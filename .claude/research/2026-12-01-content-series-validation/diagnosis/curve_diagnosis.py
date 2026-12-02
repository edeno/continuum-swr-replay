#!/usr/bin/env python
"""Defect B on the FINISHED validation runs (SIMULATION numbers; nothing is
fitted; the run folders are only read).

For each curve whose whole-curve coverage fails (the two clocks, the drift,
the recency), per scenario, model, kind and animal (animal unit), over the
seeds, at each point of the curve's grid:

- the truth, the mean estimate, the bias (mean estimate less truth);
- ``sd_over_seeds`` (the SD of the estimate over the seeds) and ``mean_se``
  (the mean pointwise SE the fit reports) and their ratio;
- point coverage of the pointwise and of the simultaneous band, and the
  events in the point's cell;
- the REML log penalty the fit chose (mean, and the share at its boundary).

And per unit: how many points with data fail (outside the simultaneous band),
and where (the points, the side).

Writes out/curves/{points,units,penalties}.csv and one plot per curve
(animal j16 and wilbur) of truth, mean fit, the mean band, and the SD band
of the estimate over seeds.
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

OUT = common.OUT / "curves"
OUT.mkdir(parents=True, exist_ok=True)

#: table -> (truth reading, truth name from the table's 'axis' or fixed)
CURVES = {
    "clock_curves": "clock_curves",
    "drift_curves": "drift_curves",
    "recency_curves": "recency_curves",
}
TRUTH_NAME = {
    "drift_curves": "visit_index",
    "recency_curves": "trials_since_last_visit",
}
SCENARIOS = ("nothing", "every_effect", "recency_only")
MODELS = ("C4", "joint", "Q-drift", "Q-recency")


def runs():
    for run in sorted(glob.glob(str(common.RUNS / "validation-core__response-simulated-*"))):
        scenario, _, seed = Path(run).name.split("simulated-")[1].rpartition("-")
        if scenario not in SCENARIOS or (scenario == "nothing" and seed == "10"):
            continue  # nothing-10 may still be running: leave it alone
        yield Path(run), scenario, int(seed)


parts = []
for run, scenario, seed in runs():
    truth = pd.concat([pd.read_parquet(p) for p in (run / "truth").glob("*.parquet")])
    truth = truth[(truth.fit_by == "animal") & truth.reading.isin(CURVES.values())]
    for folder in sorted((run / "readings").glob("*__animal")):
        animal, kind, model, _ = folder.name.split("__")
        if model not in MODELS:
            continue
        for table in CURVES:
            f = folder / f"{table}.parquet"
            if not f.exists():
                continue
            c = pd.read_parquet(f)
            c["curve"] = c["axis"] if table == "clock_curves" else TRUTH_NAME[table]
            t = truth[(truth.reading == CURVES[table]) & (truth.animal == animal)]
            t = t[t.kind == c.kind.iloc[0]][["name", "point", "truth"]]
            c = c.merge(
                t.rename(columns={"name": "curve"}), on=["curve", "point"], how="left"
            )
            parts.append(c.assign(scenario=scenario, seed=seed, table=table))
d = pd.concat(parts, ignore_index=True)
d = d[np.isfinite(d.estimate) & d.truth.notna()]
d["with_data"] = d.events.fillna(1) > 0
d["inside"] = (d.low <= d.truth) & (d.truth <= d.high)
d["inside_pointwise"] = (d.pointwise_low <= d.truth) & (d.truth <= d.pointwise_high)
d["side"] = np.where(d.truth < d.low, "truth_below", np.where(d.truth > d.high, "truth_above", ""))
key = ["scenario", "model", "kind", "animal", "table", "curve"]

w = d[d.with_data]
points = (
    w.groupby([*key, "point"])
    .agg(
        n_seeds=("seed", "nunique"),
        truth=("truth", "mean"),
        mean_estimate=("estimate", "mean"),
        sd_over_seeds=("estimate", "std"),
        mean_se=("se", "mean"),
        coverage_simultaneous=("inside", "mean"),
        coverage_pointwise=("inside_pointwise", "mean"),
        events=("events", "mean"),
        critical=("critical", "mean"),
    )
    .reset_index()
)
points["bias"] = points.mean_estimate - points.truth
points["sd_over_se"] = points.sd_over_seeds / points.mean_se
points["bias_over_se"] = points.bias / points.mean_se
points.to_csv(OUT / "points.csv", index=False)

units = (
    w.groupby([*key, "seed"])
    .agg(
        n_points=("inside", "size"),
        n_fail=("inside", lambda x: int((~x).sum())),
        fail_points=("point", lambda x: ""),
    )
    .reset_index()
)
fails = w[~w.inside].groupby([*key, "seed"]).apply(
    lambda g: ";".join(f"{p:.3g}:{s}" for p, s in zip(g.point, g.side)),
    include_groups=False,
)
units = units.drop(columns="fail_points").merge(
    fails.rename("fail_points").reset_index(), on=[*key, "seed"], how="left"
)
units.to_csv(OUT / "units.csv", index=False)

pen = (
    d.drop_duplicates([*key, "seed"])
    .groupby(key)
    .agg(
        mean_log_penalty=("log_penalty", "mean"),
        share_at_boundary=("at_boundary", "mean"),
        n=("seed", "size"),
    )
    .reset_index()
)
pen.to_csv(OUT / "penalties.csv", index=False)

summary = (
    points.groupby(key)
    .agg(
        mean_abs_bias_over_se=("bias_over_se", lambda x: float(np.abs(x).mean())),
        median_sd_over_se=("sd_over_se", "median"),
        point_cov=("coverage_simultaneous", "mean"),
    )
    .reset_index()
    .merge(
        units.groupby(key)
        .agg(curve_cov=("n_fail", lambda x: float((x == 0).mean())), mean_fail=("n_fail", "mean"))
        .reset_index(),
        on=key,
    )
    .merge(pen, on=key)
)
summary.to_csv(OUT / "summary.csv", index=False)
with pd.option_context("display.width", 250, "display.max_rows", 400):
    print(summary.round(3).to_string(index=False))

for (scenario, model, kind, animal, table, curve), g in points.groupby(key):
    if animal not in ("j16", "wilbur") or model != "joint":
        continue
    if scenario != ("recency_only" if table == "recency_curves" else "every_effect"):
        continue
    fig, ax = plt.subplots(figsize=(5, 3.2))
    x = g.point.to_numpy()
    ax.plot(x, g.truth, "k-", label="truth")
    ax.plot(x, g.mean_estimate, "C0-", label="mean fit over seeds")
    ax.fill_between(
        x,
        g.mean_estimate - g.critical * g.mean_se,
        g.mean_estimate + g.critical * g.mean_se,
        color="C0",
        alpha=0.2,
        label="mean simultaneous band",
    )
    ax.plot(x, g.mean_estimate - 2 * g.sd_over_seeds, "C1:", label="mean fit +/- 2 SD over seeds")
    ax.plot(x, g.mean_estimate + 2 * g.sd_over_seeds, "C1:")
    if table in ("clock_curves", "recency_curves"):
        ax.set_xscale("log")
    ax.set_xlabel(curve)
    ax.set_ylabel("log share ratio")
    ax.set_title(f"SIMULATION {scenario} {model} {kind} {animal}", fontsize=8)
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / f"{table}_{curve}_{kind.replace(' ', '_')}_{animal}_{scenario}.png", dpi=120)
    plt.close(fig)
