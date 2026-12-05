"""The control without the visit term against the same scenario with it.

Research command (SIMULATION numbers only). The control scenario
``<scenario>_no_visit_term`` (``simulated_response``) draws the same visits,
seeds and history kernels as ``<scenario>`` but gives no visit its own level.
This command measures the control's runs with ``measures.measure_scenario`` and
puts each reading beside the same reading of the scenario with the visit term
(the tables ``measures.py`` wrote), paired by data set seed:

- ``scalars``: the reward effect (estimate less truth) and the planted slope
  (estimate over truth), with their coverage;
- ``history``: the fitted history curves over their truth at four lags, and
  the whole-curve coverage;
- ``null_terms``: the terms with a truth of zero in the model with every term:
  how often the band or interval excludes zero;
- ``by_animal``: the reward effect and the planted slope per animal (the
  animal fits), mean over the data sets.

Usage::

    python control_compare.py --run-list <runs.txt> --status <status folder> \
        --root <models_rate_series> --core <core tables> --out <control tables>
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location(
    "measures", Path(__file__).with_name("measures.py")
)
ms = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ms)

SUFFIX = "_no_visit_term"
REWARD = "rew"
ARMS = ("with the visit term", "without the visit term")
NOTE = (
    "Paired by data set seed: the same visits, seeds and history kernels; only the "
    "visit's own rate level is drawn or not."
)


def _arms(core: Path, out: Path, scenario: str, name: str) -> dict[str, pd.DataFrame]:
    """The table ``name`` of the scenario with the visit term and of its
    control, on the seeds both have."""
    tables = {
        ARMS[0]: ms._scenario_table(core, scenario, name),
        ARMS[1]: ms._scenario_table(out, scenario + SUFFIX, name),
    }
    seeds = set(tables[ARMS[0]]["seed"]) & set(tables[ARMS[1]]["seed"])
    return {arm: t[t["seed"].isin(seeds)] for arm, t in tables.items()}


def _scalar(readings: pd.DataFrame, as_ratio: bool) -> pd.Series:
    return (
        (1 + readings["bias"] / readings["truth_mean"])
        if as_ratio
        else readings["bias"]
    )


def scalars(core: Path, out: Path, scenario: str) -> pd.DataFrame:
    """The reward effect and the planted slopes: per model, kind and level of
    the fit, each arm's mean over the data sets (a data set: the mean over its
    units), its coverage, and the paired difference (with less without)."""
    arms = _arms(core, out, scenario, "readings.parquet")
    values = {
        arm: ms._with_value(
            t[(t["reading"] == "values") & t["truth_known"].astype(bool)]
        )
        for arm, t in arms.items()
    }
    keys = ["model", "kind", "fit_by", "name"]
    planted = values[ARMS[0]][~values[ARMS[0]]["truth_zero"].astype(bool)]
    rows = []
    for (model, kind, fit_by, name), _ in planted.groupby(keys):
        as_ratio = name != REWARD
        row = {
            "term": ms.term_name("values", name),
            "model": model,
            "kind": kind,
            "fit level": fit_by,
            "shown as": "estimate over truth" if as_ratio else "estimate less truth",
        }
        per_seed = {}
        for arm, table in values.items():
            r = ms._select(table, model, kind, "values", name, fit_by)
            per_seed[arm] = _scalar(r, as_ratio).groupby(r["seed"]).mean()
            row[arm] = ms._mean_se(per_seed[arm])
            row[f"coverage, {arm}"] = ms._k_of_n(r["cover_whole"].sum(), len(r))
        row["with less without"] = ms._mean_se(per_seed[ARMS[0]] - per_seed[ARMS[1]])
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["term", "fit level", "model", "kind"])


def _gap_at_lags(points: pd.DataFrame) -> pd.DataFrame:
    """Per model, kind and past kind: the fitted curve less its truth, mean
    and SD over the data sets, read at ``measures.GAP_LAGS_S`` (linear on log
    lag), as ``measures.history_gap`` does."""
    keys = ["model", "kind", "past_kind"]
    gap = points.assign(gap=points["estimate"] - points["truth"])
    curve = gap.groupby([*keys, "point"])["gap"].agg(["mean", "std"]).reset_index()
    rows = []
    for key, part in curve.groupby(keys):
        part = part.sort_values("point")
        x = np.log(part["point"].to_numpy())
        for lag in ms.GAP_LAGS_S:
            rows.append(
                {
                    **dict(zip(keys, key, strict=True)),
                    "lag_s": lag,
                    "rate_ratio_of_gap": float(
                        np.exp(np.interp(np.log(lag), x, part["mean"]))
                    ),
                    "sd_gap_over_data_sets": float(
                        np.interp(np.log(lag), x, part["std"].fillna(0))
                    ),
                }
            )
    return pd.DataFrame(rows)


def history(core: Path, out: Path, scenario: str) -> pd.DataFrame:
    """Per model, kind and past kind (animal fits): the fitted history curve
    over its truth at four lags (the rate ratio of the mean gap over the data
    sets and the gap's SD over them, log), and the whole-curve coverage of the
    animal fits and of the summary over the animals, for each arm."""
    rows: dict[tuple, dict] = {}
    sources = {ARMS[0]: (core, scenario), ARMS[1]: (out, scenario + SUFFIX)}
    seeds = set(_arms(core, out, scenario, "history_points.parquet")[ARMS[1]]["seed"])
    for arm, (folder, name) in sources.items():
        points = ms._scenario_table(folder, name, "history_points.parquet")
        points = points[points["seed"].isin(seeds) & (points["fit_by"] == "animal")]
        at = _gap_at_lags(points)
        readings = ms._scenario_table(folder, name, "readings.parquet")
        readings = readings[readings["seed"].isin(seeds)]
        over = ms._over_per_data_set(
            ms._scenario_table(folder, name, "over_animals_rows.parquet")
        )
        over = over[over["seed"].isin(seeds)]
        for _, a in at.iterrows():
            key = (a["model"], a["kind"], a["past_kind"])
            row = rows.setdefault(
                key, dict(zip(("model", "kind", "past event"), key, strict=True))
            )
            row[f"fitted over true at {a['lag_s']:g} s, {arm}"] = (
                f"{a['rate_ratio_of_gap']:.3f} (SD {a['sd_gap_over_data_sets']:.3f} log)"
            )
        for key, row in rows.items():
            r = ms._with_value(
                ms._select(
                    readings, key[0], key[1], "history_curves", "", "animal", key[2]
                )
            )
            o = ms._select(over, key[0], key[1], "history_curves", "", "animal", key[2])
            row[f"whole-curve coverage, animal fits, {arm}"] = ms._k_of_n(
                r["cover_whole"].sum(), len(r)
            )
            row[f"whole-curve coverage, over animals, {arm}"] = (
                ms._k_of_n(o["cover"].sum(), len(o)) if len(o) else "no summary"
            )
    table = pd.DataFrame(list(rows.values()))
    first = ["model", "kind", "past event"]
    return table[first + sorted(c for c in table if c not in first)].sort_values(first)


def null_terms(core: Path, out: Path, scenario: str) -> pd.DataFrame:
    """The terms with a truth of zero, model with every term: per level of the
    fit and kind (and pooled), how many bands or intervals exclude zero, for
    each arm (nominal 0.05)."""
    arms = _arms(core, out, scenario, "readings.parquet")
    rows = []
    for fit_by in ("animal", "day"):
        for kind in (*sorted(set(arms[ARMS[0]]["kind"])), "every kind"):
            row = {"fit level": fit_by, "kind": kind}
            for arm, t in arms.items():
                null = ms._with_value(
                    t[
                        (t["model"] == "joint")
                        & (t["fit_by"] == fit_by)
                        & t["truth_zero"].astype(bool)
                        & t["truth_known"].astype(bool)
                        & (t["past_kind"] == "")
                        & ((t["kind"] == kind) | (kind == "every kind"))
                    ]
                )
                row[arm] = ms._k_of_n(null["excl_sim"].sum(), len(null))
            rows.append(row)
    return pd.DataFrame(rows)


def by_animal(core: Path, out: Path, scenario: str) -> pd.DataFrame:
    """The animal fits: per planted scalar term, model, kind and animal, each
    arm's mean over the data sets with its SE, and one fit's mean SE."""
    arms = _arms(core, out, scenario, "readings.parquet")
    parts = []
    for arm, t in arms.items():
        r = ms._with_value(
            t[
                (t["reading"] == "values")
                & (t["fit_by"] == "animal")
                & t["truth_known"].astype(bool)
                & ~t["truth_zero"].astype(bool)
            ]
        )
        ratio = r["name"] != REWARD
        r = r.assign(value=np.where(ratio, 1 + r["bias"] / r["truth_mean"], r["bias"]))
        g = r.groupby(["name", "model", "kind", "animal"])
        part = g["value"].agg(["mean", "std", "size"]).reset_index()
        part[arm] = [
            f"{m:.3f} +/- {s / np.sqrt(n):.3f}"
            for m, s, n in zip(part["mean"], part["std"], part["size"], strict=True)
        ]
        part[f"one fit's SE, {arm}"] = g["se_mean"].mean().round(3).to_numpy()
        parts.append(part.drop(columns=["mean", "std", "size"]))
    table = parts[0].merge(parts[1], on=["name", "model", "kind", "animal"])
    table["shown as"] = np.where(
        table["name"] == REWARD, "estimate less truth", "estimate over truth"
    )
    table["name"] = [ms.term_name("values", n) for n in table["name"]]
    return table.rename(columns={"name": "term"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-list", nargs="*", type=Path, default=[])
    parser.add_argument("--status", nargs="*", type=Path, default=[])
    parser.add_argument("--root", type=Path)
    parser.add_argument("--run-id", default="validation-core")
    parser.add_argument("--core", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scenario", help="Compare stored tables only (no run read).")
    args = parser.parse_args()
    scenarios = [args.scenario] if args.scenario else []
    if args.run_list:
        runs = ms.listed_runs(args.run_list, args.status, args.root, args.run_id)
        grouped: dict[str, list[Path]] = {}
        for run in runs:
            grouped.setdefault(ms.vm.run_record(run)["scenario"], []).append(run)
        refused = []
        for name, members in sorted(grouped.items()):
            good, bad = ms.measure_scenario(members, args.out / name)
            refused += bad
            print(f"{name}: {len(good)} data sets, {len(bad)} refused", flush=True)
            scenarios.append(name.removesuffix(SUFFIX))
        pd.DataFrame(refused, columns=["run", "reason"]).to_csv(
            args.out / "refused.csv", index=False
        )
    for scenario in dict.fromkeys(scenarios):
        folder = args.out / "report" / scenario
        folder.mkdir(parents=True, exist_ok=True)
        for name, build in (
            ("scalars", scalars),
            ("history", history),
            ("null_terms", null_terms),
            ("by_animal", by_animal),
        ):
            ms._write_table(folder, name, build(args.core, args.out, scenario), NOTE)
        print(f"wrote {folder}")


if __name__ == "__main__":
    main()
