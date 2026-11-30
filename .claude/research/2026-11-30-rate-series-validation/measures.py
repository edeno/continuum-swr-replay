#!/usr/bin/env python
"""The measures of the rate series' validation, read from stored data sets.

Every number this script writes is a SIMULATION number: each data set is a
run of the rate series runner with a simulated response
(``--response simulated:<scenario>:<seed>``), whose planted truth is stored
beside it (``truth/<animal>.parquet``). Nothing is fitted here: the script
reads each run's stored readings (``readings/<piece>/``) and its summaries
over the animals (``summaries/``), and joins them to the truth.

The measures (D4: both):

- ``exclusion``: for each model, kind, unit of the fit and term whose truth is
  zero everywhere: how many data set x unit pairs have an interval (a value)
  or a band (a curve) that excludes zero, with a Wilson 95 % interval of the
  share. A curve "excludes zero" anywhere along its axis by its simultaneous
  band (``excl_sim``) and by its pointwise band (``excl_pointwise``); the
  pointwise share along the axis is ``pointwise_share``. The readings name
  no rule for curves (``visit_rate_statistics``: "Shown, not tested"); the
  simultaneous band anywhere is the one a reader would use to say a curve
  differs from zero.
- ``recovery``: for every term with a truth: bias, root-mean-square error and
  coverage of the 95 % interval (a value) or, for a curve, those along its
  axis averaged over the points, the largest absolute bias, and the share of
  curves whose simultaneous band holds the whole true curve.
- ``along_axis``: for a curve, at each point: bias, RMSE and pointwise
  coverage.
- ``no_value``: the units without a value, by reason (the first part of
  ``why_no_value``).
- ``over_animals_exclusion`` and ``over_animals_recovery``: the same for the
  summaries over the animals (the interval over animals); the truth there is
  the mean of the animals' truths (at the day unit, of each animal's mean
  over its days).

Usage::

    python measures.py --runs <run folder> [<run folder> ...] --out <folder>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

Z = float(norm.ppf(0.975))
UNIT = ["animal", "session_date", "epoch", "fit_by"]
#: The curve tables and their point column.
CURVES = {
    "reward_effect_curves": "time_since_arrival_s",
    "lag_curves": "lag",
    "history_curves": "lag_s",
    "drift_curves": "point",
    "count_effect_curves_trials_since_block_change": "trials_since_block_change",
    "count_effect_curves_visits_since_patch_entry": "visits_since_patch_entry",
}
GROUP = ["scenario", "model", "kind", "fit_by", "reading", "name", "past_kind"]


def wilson(k: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The Wilson 95 % interval of k successes in n trials (NaN for n 0)."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = k / n
        center = (p + Z**2 / (2 * n)) / (1 + Z**2 / n)
        half = Z * np.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / (1 + Z**2 / n)
    return center - half, center + half


def run_record(run: Path) -> dict:
    """The run's scenario and seed (``run.json``); refuses a run that is not a
    simulated response."""
    plan = json.loads((run / "run.json").read_text())
    kind, scenario, seed = (plan["response"].split(":") + [None, None])[:3]
    if kind != "simulated":
        raise SystemExit(f"{run} is not a simulated response: {plan['response']}")
    return {
        "response": f"simulated-{scenario}-{seed}",
        "run_id": plan["run_id"],
        "scenario": scenario,
        "seed": int(seed),
    }


def _point_key(x: pd.Series) -> pd.Series:
    return x.astype(float).round(9)


def unit_readings(run: Path) -> pd.DataFrame:
    """Every rate piece's values (per raw unit) and curves, one row per unit,
    term and point: ``estimate``, ``low``/``high`` (the simultaneous band of a
    curve, the 95 % interval of a value), ``pointwise_low``/``pointwise_high``
    and ``why_no_value``."""
    parts = []
    for folder in sorted((run / "readings").glob("*__*__*__*")):
        if folder.name.split("__")[1] not in ("swr", "no_swr"):
            continue
        values = folder / "values.parquet"
        if values.exists():
            v = pd.read_parquet(values)
            v = v[v["scale"] == "per_raw_unit"].copy()
            v["low"] = v["estimate"] - Z * v["se"]
            v["high"] = v["estimate"] + Z * v["se"]
            v["pointwise_low"], v["pointwise_high"] = v["low"], v["high"]
            v = v.rename(columns={"estimand_id": "name"})
            parts.append(v.assign(reading="values", past_kind="", point=np.nan))
        for reading, point in CURVES.items():
            path = folder / f"{reading}.parquet"
            if not path.exists():
                continue
            c = pd.read_parquet(path).rename(columns={point: "point"})
            if "past_kind" not in c:
                c["past_kind"] = ""
            parts.append(c.assign(reading=reading, name=""))
    columns = [
        *UNIT,
        "kind",
        "model",
        "reading",
        "name",
        "past_kind",
        "point",
        "estimate",
        "low",
        "high",
        "pointwise_low",
        "pointwise_high",
        "why_no_value",
    ]
    return pd.concat([p[columns] for p in parts], ignore_index=True)


def with_truth(readings: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """The readings joined to their truth (a curve on its reading, past kind
    and point; a value on its estimand id)."""
    truth = truth.copy()
    truth.loc[truth["reading"] != "values", "name"] = ""
    truth["key"] = _point_key(truth["point"].fillna(-1.0))
    readings = readings.assign(key=_point_key(readings["point"].fillna(-1.0)))
    on = [*UNIT, "kind", "reading", "name", "past_kind", "key"]
    out = readings.merge(truth.drop(columns="point"), on=on, how="left")
    if len(out) != len(readings):
        raise ValueError("the truth is not one to one with the readings")
    return out.drop(columns="key")


def per_curve(joined: pd.DataFrame) -> pd.DataFrame:
    """One row per data set, unit, model, kind and term (a value is a curve of
    one point): what each measure reads."""
    j = joined[joined["why_no_value"] == ""].copy()
    j["err"] = j["estimate"] - j["truth"]
    j["excl_sim"] = (j["low"] > 0) | (j["high"] < 0)
    j["excl_pw"] = (j["pointwise_low"] > 0) | (j["pointwise_high"] < 0)
    j["cover_sim"] = (j["low"] <= j["truth"]) & (j["truth"] <= j["high"])
    j["cover_pw"] = (j["pointwise_low"] <= j["truth"]) & (
        j["truth"] <= j["pointwise_high"]
    )
    keys = ["response", "run_id", "seed", *GROUP, "animal", "session_date", "epoch"]
    return (
        j.groupby(keys, dropna=False)
        .agg(
            truth_zero=("truth", lambda t: bool(np.all(t == 0))),
            has_truth=("truth", lambda t: bool(np.all(np.isfinite(t)))),
            excl_sim=("excl_sim", "any"),
            excl_pointwise=("excl_pw", "any"),
            pointwise_share=("excl_pw", "mean"),
            cover_whole=("cover_sim", "all"),
            cover_pointwise=("cover_pw", "mean"),
            bias=("err", "mean"),
            abs_bias_max=("err", lambda e: float(np.max(np.abs(e)))),
            sq_err=("err", lambda e: float(np.mean(e**2))),
        )
        .reset_index()
    )


def exclusion(curves: pd.DataFrame) -> pd.DataFrame:
    """How often a band or an interval excludes zero, for terms whose truth
    is zero."""
    null = curves[curves["truth_zero"]]
    out = (
        null.groupby(GROUP, dropna=False)
        .agg(
            n=("excl_sim", "size"),
            n_excl_sim=("excl_sim", "sum"),
            n_excl_pointwise=("excl_pointwise", "sum"),
            mean_pointwise_share=("pointwise_share", "mean"),
        )
        .reset_index()
    )
    for name in ("sim", "pointwise"):
        out[f"share_excl_{name}"] = out[f"n_excl_{name}"] / out["n"]
        low, high = wilson(out[f"n_excl_{name}"], out["n"])
        out[f"share_excl_{name}_low"], out[f"share_excl_{name}_high"] = low, high
    return out


def recovery(curves: pd.DataFrame) -> pd.DataFrame:
    """Bias, RMSE and coverage of every term with a truth."""
    known = curves[curves["has_truth"]]
    out = (
        known.groupby(GROUP, dropna=False)
        .agg(
            n=("bias", "size"),
            bias=("bias", "mean"),
            abs_bias_max=("abs_bias_max", "max"),
            rmse=("sq_err", lambda s: float(np.sqrt(np.mean(s)))),
            coverage_pointwise=("cover_pointwise", "mean"),
            n_cover_whole=("cover_whole", "sum"),
        )
        .reset_index()
    )
    out["coverage_whole"] = out["n_cover_whole"] / out["n"]
    out["coverage_whole_low"], out["coverage_whole_high"] = wilson(
        out["n_cover_whole"], out["n"]
    )
    return out


def along_axis(joined: pd.DataFrame) -> pd.DataFrame:
    """For each curve, at each point: the truth, the mean estimate, bias, RMSE
    and pointwise coverage over the data sets and units."""
    j = joined[(joined["why_no_value"] == "") & (joined["reading"] != "values")]
    j = j.assign(
        err=j["estimate"] - j["truth"],
        cover=(j["pointwise_low"] <= j["truth"]) & (j["truth"] <= j["pointwise_high"]),
        half_width=(j["high"] - j["low"]) / 2,
    )
    return (
        j.groupby([*GROUP, "point"], dropna=False)
        .agg(
            n=("err", "size"),
            truth=("truth", "mean"),
            estimate=("estimate", "mean"),
            bias=("err", "mean"),
            rmse=("err", lambda e: float(np.sqrt(np.mean(e**2)))),
            coverage_pointwise=("cover", "mean"),
            mean_band_half_width=("half_width", "mean"),
        )
        .reset_index()
    )


def no_value(joined: pd.DataFrame) -> pd.DataFrame:
    """The units without a value, by reason (one count per unit and term)."""
    j = joined.drop_duplicates(
        ["seed", *GROUP, "animal", "session_date", "epoch", "why_no_value"]
    )
    j = j.assign(
        reason=j["why_no_value"].str.split(":").str[0].replace("", "has value")
    )
    return j.groupby([*GROUP, "reason"], dropna=False).size().rename("n").reset_index()


def over_animals(run: Path, record: dict, truth: pd.DataFrame) -> pd.DataFrame:
    """The summaries over the animals joined to the mean of the animals'
    truths: one row per model, kind, term and point."""
    animal_truth = (
        truth.groupby(
            ["animal", "fit_by", "kind", "reading", "name", "past_kind", "point"],
            dropna=False,
        )["truth"]
        .mean()
        .reset_index()
        .groupby(
            ["fit_by", "kind", "reading", "name", "past_kind", "point"], dropna=False
        )["truth"]
        .mean()
        .reset_index()
    )
    animal_truth.loc[animal_truth["reading"] != "values", "name"] = ""
    animal_truth["key"] = _point_key(animal_truth["point"].fillna(-1.0))
    parts = []
    for path in sorted((run / "summaries").glob("values__over_animals__*__*.parquet")):
        v = pd.read_parquet(path)
        v = v[(v["scale"] == "per_raw_unit") & v["tested"].isin(["SWR", "No SWR"])]
        model = path.stem.split("__")[-1]
        parts.append(
            v.rename(columns={"estimand_id": "name", "tested": "kind"}).assign(
                model=model, reading="values", past_kind="", point=np.nan
            )
        )
    for reading, point in CURVES.items():
        for path in sorted(
            (run / "summaries").glob(f"{reading}__over_animals__*.parquet")
        ):
            c = pd.read_parquet(path).rename(columns={point: "point"})
            if "past_kind" not in c:
                c["past_kind"] = ""
            parts.append(c.assign(reading=reading, name=""))
    if not parts:
        return pd.DataFrame()
    cols = [
        "fit_by",
        "kind",
        "model",
        "reading",
        "name",
        "past_kind",
        "point",
        "estimate",
        "low",
        "high",
        "n_animals",
    ]
    s = pd.concat([p[cols] for p in parts], ignore_index=True)
    s["key"] = _point_key(s["point"].fillna(-1.0))
    out = s.merge(
        animal_truth.drop(columns="point"),
        on=["fit_by", "kind", "reading", "name", "past_kind", "key"],
        how="left",
    ).drop(columns="key")
    return out.assign(**record)


def over_animals_measures(s: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exclusion of zero (truth zero) and recovery over the animals."""
    s = s[np.isfinite(s["estimate"]) & np.isfinite(s["low"])].copy()
    if s.empty:  # one animal: no interval over animals
        return pd.DataFrame(), pd.DataFrame()
    s["excl"] = (s["low"] > 0) | (s["high"] < 0)
    s["cover"] = (s["low"] <= s["truth"]) & (s["truth"] <= s["high"])
    s["err"] = s["estimate"] - s["truth"]
    keys = ["seed", *GROUP]
    curve = (
        s.groupby(keys, dropna=False)
        .agg(
            truth_zero=("truth", lambda t: bool(np.all(t == 0))),
            excl=("excl", "any"),
            cover=("cover", "all"),
            bias=("err", "mean"),
            sq_err=("err", lambda e: float(np.mean(e**2))),
        )
        .reset_index()
    )
    null = (
        curve[curve["truth_zero"]]
        .groupby(GROUP, dropna=False)
        .agg(n=("excl", "size"), n_excl=("excl", "sum"))
        .reset_index()
    )
    null["share_excl"] = null["n_excl"] / null["n"]
    null["share_excl_low"], null["share_excl_high"] = wilson(null["n_excl"], null["n"])
    rec = (
        curve.groupby(GROUP, dropna=False)
        .agg(
            n=("bias", "size"),
            bias=("bias", "mean"),
            rmse=("sq_err", lambda e: float(np.sqrt(np.mean(e)))),
            n_cover=("cover", "sum"),
        )
        .reset_index()
    )
    rec["coverage"] = rec["n_cover"] / rec["n"]
    return null, rec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    joined, summaries = [], []
    for run in args.runs:
        record = run_record(run)
        truth = pd.concat(
            [pd.read_parquet(p) for p in sorted((run / "truth").glob("*.parquet"))],
            ignore_index=True,
        )
        truth = truth[[*UNIT, "kind", "reading", "name", "past_kind", "point", "truth"]]
        joined.append(with_truth(unit_readings(run), truth).assign(**record))
        summaries.append(over_animals(run, record, truth))
    joined = pd.concat(joined, ignore_index=True)
    args.out.mkdir(parents=True, exist_ok=True)
    curves = per_curve(joined)
    tables = {
        "exclusion": exclusion(curves),
        "recovery": recovery(curves),
        "along_axis": along_axis(joined),
        "no_value": no_value(joined),
        "per_data_set": curves,
    }
    summaries = [s for s in summaries if len(s)]
    if summaries:
        null, rec = over_animals_measures(pd.concat(summaries, ignore_index=True))
        tables["over_animals_exclusion"] = null
        tables["over_animals_recovery"] = rec
    for name, table in tables.items():
        if "response" not in table:  # a table over data sets: all simulated
            table.insert(0, "response", "simulated (every data set)")
        table.to_csv(args.out / f"{name}.csv", index=False)
    (args.out / "runs.json").write_text(
        json.dumps([str(r) for r in args.runs], indent=1) + "\n"
    )
    print(f"wrote {sorted(tables)} to {args.out}")


if __name__ == "__main__":
    main()
