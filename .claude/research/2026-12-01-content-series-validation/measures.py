#!/usr/bin/env python
"""Measure the content series' validation runs (SIMULATION numbers). Nothing
is fitted: every finished simulated run's readings
(``readings/<piece>/<table>.parquet``) are joined to the planted truth
stored beside the run (``truth/<animal>.parquet``) and summarized.

Per scenario, model, kind, unit of the fit and reading (in ``--out``):

- ``values.csv``: each value (estimand and scale, ``rew_at_event_times``
  among them, and ``joint:prev``'s ``prev_self_arm`` and ``prev_other_arm``,
  read like every model's; a value whose truth is unknown, ``truth_unknown``,
  has its mean estimate and ``excludes_zero`` only) and each day level:
  ``n_units``, ``n_data_sets``, the mean of estimate less truth over the
  data sets (each data set's mean over its units) and its SE over the data
  sets, the mean estimate and the mean truth, ``coverage`` (how often the
  95 % interval, estimate +/- 1.96 SE, holds the truth, over every unit of
  every data set), and, for a reading whose truth is zero, ``excludes_zero``
  (how often that interval excludes zero).
- ``curves.csv``: each curve (table and name; the reward effect on the
  current arm, ``reward_effect_curves``, has data at a point where its cell
  holds rows with ``rew:cur`` 1): ``n_units``, the mean over
  the points with data of estimate less truth (mean and SE over the data
  sets), ``point_coverage`` (the share of points with data whose
  simultaneous band holds the truth) and ``curve_coverage`` (the share of
  units whose band holds the truth at every point with data), and, for a
  curve whose truth is zero everywhere, ``excludes_zero`` (the share of
  units whose band excludes zero at some point with data).
- ``group.csv``: for each ``*_only`` scenario and each OTHER term of the
  overlapping group (familiarity, recency, patch switch, uncertainty,
  history, value), per model, kind and unit of the fit: how often its
  interval or band excludes zero and its mean estimate (for a curve, the
  mean over its points with data).
- ``runs.csv``: the runs read, and the ones refused with the reason.

A reading of a model without the length terms is compared with the truth
of variant ``unadjusted``, one of a length-adjusted model (``<model>:len``)
with ``length_adjusted`` (the role levels; every other truth is ``any``).

Usage::

    python measures.py --runs <run folder> [<run folder> ...] --out <folder>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

#: Each curve table -> (the truth's reading, the point column, the column
#: that names the curve in the truth, or a fixed name).
CURVES = {
    "clock_curves": ("clock_curves", "point", "axis"),
    "reward_effect_curves": (
        "reward_effect_curves",
        "time_since_arrival_s",
        "time_since_visit_start_s",
    ),
    "drift_curves": ("drift_curves", "point", "visit_index"),
    "lag_curves": ("lag_curves", "lag", "lag"),
    "familiarity_curves": ("familiarity_curves", "lag", "lag"),
    "recency_curves": ("recency_curves", "point", "trials_since_last_visit"),
    "count_effect_curves_trials_since_block_change": (
        "count_effect_curves",
        "trials_since_block_change",
        "trials_since_block_change",
    ),
    "count_effect_curves_visits_since_patch_entry": (
        "count_effect_curves",
        "visits_since_patch_entry",
        "visits_since_patch_entry",
    ),
}
#: The overlapping group: term -> (table, name, scale) of its reading.
GROUP = {
    "familiarity": ("familiarity_curves", "lag", None),
    "recency": ("recency_curves", "trials_since_last_visit", None),
    "patch_switch": (
        "count_effect_curves_visits_since_patch_entry",
        "visits_since_patch_entry",
        None,
    ),
    "uncertainty": ("values", "uncert_arm", "per_row_sd"),
    "history": ("lag_curves", "lag", None),
    "value": ("values", "value_arm", "per_row_sd"),
}
UNIT = ["animal", "session_date", "epoch", "fit_by", "kind"]
Z = 1.959963984540054


def _variant(model: str) -> str:
    return "length_adjusted" if model.endswith(":len") else "unadjusted"


def _truth(run: Path) -> pd.DataFrame:
    return pd.concat(
        [pd.read_parquet(p) for p in sorted((run / "truth").glob("*.parquet"))],
        ignore_index=True,
    )


def read_run(run: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """One run's values and curve points, each with its truth."""
    plan = json.loads((run / "run.json").read_text())
    _, scenario, seed = plan["response"].split(":")
    truth = _truth(run)
    values, curves = [], []
    for folder in sorted((run / "readings").iterdir()):
        tables = {p.stem: pd.read_parquet(p) for p in folder.glob("*.parquet")}
        if "units" not in tables:
            continue
        model = str(tables["units"]["model"].iloc[0])
        of = truth[truth["variant"].isin([_variant(model), "any"])]
        for name in ("values", "day_levels"):
            if name not in tables:
                continue
            t = tables[name].copy()
            t["scale"] = t["scale"] if "scale" in t else ""
            planted = of[of["reading"] == name][[*UNIT, "name", "scale", "truth"]]
            t = t.merge(
                planted.rename(columns={"name": "estimand_id"}),
                on=[*UNIT, "estimand_id", "scale"],
                how="left",
                validate="many_to_one",
            )
            values.append(t.assign(reading=name, model=model))
        for name, (reading, point, label) in CURVES.items():
            if name not in tables:
                continue
            t = tables[name].copy()
            t["curve"] = t["axis"] if label == "axis" else label
            planted = of[of["reading"] == reading][[*UNIT, "name", "point", "truth"]]
            planted = planted.rename(columns={"name": "curve", "point": "at"})
            t["at"] = t[point].astype(float)
            if name == "reward_effect_curves":
                # a point has data where rewarded rows (rew:cur 1) are
                t["events"] = t["events_rewarded_after_pump"]
            t = t.merge(planted, on=[*UNIT, "curve", "at"], how="left")
            curves.append(t.assign(table=name, model=model))
    info = {"run": str(run), "scenario": scenario, "seed": int(seed)}
    values = pd.concat(values, ignore_index=True).assign(**info)
    curves = pd.concat(curves, ignore_index=True).assign(**info)
    return values, curves, info


KEY = ["scenario", "model", "kind", "fit_by"]


def _over_data_sets(per_set: pd.Series) -> tuple[float, float]:
    n = per_set.notna().sum()
    sd = per_set.std(ddof=1) if n > 1 else np.nan
    return float(per_set.mean()), float(sd / np.sqrt(n)) if n > 1 else np.nan


#: The values whose truth may be unknown (NaN in the truth table): reported
#: with their mean estimate and how often they exclude zero, no bias or
#: coverage (``joint:prev``'s ``prev_self_arm`` of a kind drawn with a visit
#: deviation, where a positive value is expected).
UNKNOWN_TRUTH = ("prev_self_arm", "prev_other_arm")


def value_table(values: pd.DataFrame) -> pd.DataFrame:
    known = values["truth"].notna() | values["estimand_id"].isin(UNKNOWN_TRUTH)
    v = values[np.isfinite(values["estimate"]) & known].copy()
    v["error"] = v["estimate"] - v["truth"]
    low, high = v["estimate"] - Z * v["se"], v["estimate"] + Z * v["se"]
    v["covered"] = ((low <= v["truth"]) & (v["truth"] <= high)).where(
        v["truth"].notna()
    )
    v["excludes"] = (low > 0) | (high < 0)
    out = []
    for key, g in v.groupby([*KEY, "reading", "estimand_id", "scale"], sort=True):
        bias, se = _over_data_sets(g.groupby("seed")["error"].mean())
        unknown = bool(g["truth"].isna().any())
        zero = unknown or bool(np.allclose(g["truth"], 0.0))
        out.append(
            dict(zip([*KEY, "reading", "estimand_id", "scale"], key, strict=True))
            | {
                "n_units": len(g),
                "n_data_sets": g["seed"].nunique(),
                "bias": bias,
                "bias_se": se,
                "mean_estimate": g["estimate"].mean(),
                "mean_truth": g["truth"].mean(),
                "coverage": np.nan if unknown else g["covered"].astype(float).mean(),
                "truth_unknown": unknown,
                "excludes_zero": g["excludes"].mean() if zero else np.nan,
            }
        )
    return pd.DataFrame(out)


def curve_table(curves: pd.DataFrame) -> pd.DataFrame:
    c = curves[np.isfinite(curves["estimate"]) & curves["truth"].notna()].copy()
    c = c[c["events"].fillna(1) > 0]
    c["error"] = c["estimate"] - c["truth"]
    c["covered"] = (c["low"] <= c["truth"]) & (c["truth"] <= c["high"])
    c["excludes"] = (c["low"] > 0) | (c["high"] < 0)
    unit = [*KEY, "table", "curve", "seed", *UNIT[:3]]
    per_unit = c.groupby(unit).agg(
        all_covered=("covered", "all"),
        any_excludes=("excludes", "any"),
        error=("error", "mean"),
        estimate=("estimate", "mean"),
        zero=("truth", lambda t: bool(np.allclose(t, 0.0))),
    )
    per_unit = per_unit.reset_index()
    out = []
    for key, g in c.groupby([*KEY, "table", "curve"], sort=True):
        u = per_unit.set_index([*KEY, "table", "curve"]).loc[[key]]
        bias, se = _over_data_sets(u.groupby("seed")["error"].mean())
        zero = bool(u["zero"].all())
        out.append(
            dict(zip([*KEY, "table", "curve"], key, strict=True))
            | {
                "n_units": len(u),
                "n_data_sets": u["seed"].nunique(),
                "bias": bias,
                "bias_se": se,
                "point_coverage": g["covered"].mean(),
                "curve_coverage": u["all_covered"].mean(),
                "excludes_zero": u["any_excludes"].mean() if zero else np.nan,
            }
        )
    return pd.DataFrame(out), per_unit


def group_table(values: pd.DataFrame, per_unit: pd.DataFrame) -> pd.DataFrame:
    """Each ``*_only`` scenario: every other term of the group (module
    docstring)."""
    v = values[np.isfinite(values["estimate"])].copy()
    v["excludes"] = ((v["estimate"] - Z * v["se"]) > 0) | (
        (v["estimate"] + Z * v["se"]) < 0
    )
    out = []
    for scenario in sorted(set(v["scenario"]) | set(per_unit["scenario"])):
        if not scenario.endswith("_only"):
            continue
        planted = scenario.removesuffix("_only")
        for term, (table, name, scale) in GROUP.items():
            if term == planted:
                continue
            if table == "values":
                g = v[
                    (v["scenario"] == scenario)
                    & (v["reading"] == "values")
                    & (v["estimand_id"] == name)
                    & (v["scale"] == scale)
                ]
                col_ex, col_est = "excludes", "estimate"
            else:
                g = per_unit[
                    (per_unit["scenario"] == scenario)
                    & (per_unit["table"] == table)
                    & (per_unit["curve"] == name)
                ]
                col_ex, col_est = "any_excludes", "estimate"
            for key, h in g.groupby(["model", "kind", "fit_by"]):
                out.append(
                    {"scenario": scenario, "term": term}
                    | dict(zip(["model", "kind", "fit_by"], key, strict=True))
                    | {
                        "n_units": len(h),
                        "excludes_zero": h[col_ex].mean(),
                        "mean_estimate": h[col_est].mean(),
                    }
                )
    return pd.DataFrame(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    values, curves, runs = [], [], []
    for run in args.runs:
        try:
            v, c, info = read_run(run)
        except (FileNotFoundError, ValueError, KeyError) as error:
            runs.append({"run": str(run), "refused": repr(error)})
            continue
        values.append(v)
        curves.append(c)
        runs.append(info | {"refused": ""})
    pd.DataFrame(runs).to_csv(args.out / "runs.csv", index=False)
    values = pd.concat(values, ignore_index=True)
    curves = pd.concat(curves, ignore_index=True)
    vt = value_table(values)
    ct, per_unit = curve_table(curves)
    gt = group_table(values, per_unit)
    for name, table in (("values", vt), ("curves", ct), ("group", gt)):
        table.to_csv(args.out / f"{name}.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 500):
        print(vt.round(3).to_string(index=False))
        print(ct.round(3).to_string(index=False))
        if len(gt):
            print(gt.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
