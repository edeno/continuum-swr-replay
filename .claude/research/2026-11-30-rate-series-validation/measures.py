#!/usr/bin/env python
"""Write the measures of the rate series' validation for a set of stored
data sets (SIMULATION numbers), per scenario: the tables of
``continuum_swr_replay.analysis.replay_models.rate.validation_measures``
(``exclusion``, ``recovery``, ``along_axis``, ``no_value``, ``per_data_set``,
``over_animals_exclusion``, ``over_animals_recovery``) as CSV in
``<out>/<scenario>/``; the event rule's drop by reward state and time to the
piece's end (``<out>/event_rule_drop.csv``, from each run's drawn events);
and the paired comparison of the event rule on and off
(``<out>/event_rule_paired.csv``): on the seeds that both
``nothing_planted`` and ``nothing_planted_no_event_rule`` have (the same
draws, the rule's drop the only difference), the estimate with the rule on
less the estimate with it off, of ``rew`` and of each point of the history
curves, per model, kind and unit of the fit: each data set's mean over its
units, then the mean and the SD over the data sets; and the fitted history
curves less their truth (``<out>/history_gap.csv`` along the lag,
``<out>/history_gap_at_lags.csv`` at 0.1, 0.3, 1 and 3 s). Nothing is
fitted.

Runs are given as folders (``--runs``) or as a run list and a status folder
(``--run-list``, ``--status``, ``--root``: the lines ``<scenario> <seed>
<models...>`` of the list whose status file ``<scenario>-<seed>`` says
``ok``). A run whose outputs the measures refuse is listed in
``<out>/refused.csv`` with the reason, and the others are measured.

Usage::

    python measures.py --runs <run folder> [...] --out <folder>
    python measures.py --run-list runs.txt --status status/ \\
        --root <models_rate_series> --run-id validation-core --out <folder>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.replay_models.rate import validation_measures as vm

#: The cells of the time from an event's start to its piece's end (s).
TO_END_EDGES = [0.0, 0.25, 0.5, 1.0, 2.0, np.inf]
#: The paired scenarios: the event rule on, and off.
RULE_ON, RULE_OFF = "nothing_planted", "nothing_planted_no_event_rule"


def listed_runs(run_list: Path, status: Path, root: Path, run_id: str) -> list[Path]:
    """The finished runs of a run list (module docstring)."""
    out = []
    for line in run_list.read_text().splitlines():
        if not line.strip():
            continue
        scenario, seed = line.split()[:2]
        flag = status / f"{scenario}-{seed}"
        if flag.exists() and flag.read_text().strip() == "ok":
            out.append(root / f"{run_id}__response-simulated-{scenario}-{seed}")
    return out


def event_rule_drop(runs: list[Path]) -> pd.DataFrame:
    """Per data set, kind, reward state at the start and cell of the time to
    the piece's end (and over the cells, ``all``): the drawn events, those
    that leave their piece (``crosses_piece_end``) and their share."""
    parts = []
    for run in runs:
        record = vm.run_record(run)
        for path in sorted((Path(run) / "truth").glob("*.events.pkl")):
            for events in pd.read_pickle(path).values():
                cell = pd.cut(events["time_to_piece_end_s"], TO_END_EDGES, right=False)
                parts.append(
                    events.assign(
                        animal=path.name.split(".")[0],
                        kind=np.where(events["is_swr"], "SWR", "No SWR"),
                        to_piece_end_s=cell.astype(str),
                        **record,
                    )
                )
    if not parts:
        return pd.DataFrame()
    events = pd.concat(parts, ignore_index=True)
    keys = [
        "response",
        "scenario",
        "seed",
        "animal",
        "kind",
        "rew_at_start",
        "visit_rewarded",
    ]
    out = []
    for by in (keys, [*keys, "to_piece_end_s"]):
        table = (
            events.groupby(by, dropna=False)
            .agg(
                n_drawn=("crosses_piece_end", "size"),
                n_leave=("crosses_piece_end", "sum"),
            )
            .reset_index()
        )
        out.append(table.assign(share_leave=table["n_leave"] / table["n_drawn"]))
    return pd.concat(out, ignore_index=True).fillna({"to_piece_end_s": "all"})


def event_rule_paired(runs: list[Path]) -> pd.DataFrame:
    """The paired comparison of the event rule on and off (module docstring)."""
    by_scenario: dict[str, dict[int, Path]] = {}
    for run in runs:
        record = vm.run_record(run)
        by_scenario.setdefault(record["scenario"], {})[record["seed"]] = run
    seeds = sorted(
        set(by_scenario.get(RULE_ON, {})) & set(by_scenario.get(RULE_OFF, {}))
    )
    if not seeds:
        return pd.DataFrame()
    keys = ["model", "kind", "fit_by", "reading", "name", "past_kind", "point"]
    unit = ["animal", "session_date", "epoch"]
    pairs = []
    for seed in seeds:
        both = []
        for scenario in (RULE_ON, RULE_OFF):
            r = vm.unit_readings(by_scenario[scenario][seed])
            r = r[
                (r["why_no_value"] == "")
                & (
                    ((r["reading"] == "values") & (r["name"] == "rew"))
                    | (r["reading"] == "history_curves")
                )
            ]
            r = r.assign(point=r["point"].fillna(-1.0).round(9))
            both.append(r[[*keys, *unit, "estimate"]].set_index([*keys, *unit]))
        diff = (both[0]["estimate"] - both[1]["estimate"]).dropna()
        per_data_set = diff.groupby(level=keys, dropna=False).agg(["mean", "size"])
        pairs.append(per_data_set.assign(seed=seed))
    table = pd.concat(pairs).reset_index()
    return (
        table.groupby(keys, dropna=False)
        .agg(
            n_data_sets=("seed", "size"),
            n_units=("size", "sum"),
            mean_on_minus_off=("mean", "mean"),
            sd_over_data_sets=("mean", "std"),
        )
        .reset_index()
        .assign(
            seeds=",".join(map(str, seeds)),
            note="estimate with the event rule on less off, same draws; "
            "each data set's mean over its units",
        )
    )


#: The lags (s) of the history gap's short table.
GAP_LAGS_S = (0.1, 0.3, 1.0, 3.0)


def history_gap(runs: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The fitted history curves less their truth, per scenario, model, kind,
    unit of the fit, past event's kind and lag: each data set's mean over its
    units (with a value) of the estimate less the truth, then the mean and
    the SD over the data sets, on the log scale and as a rate ratio
    (``exp``); and the same read at :data:`GAP_LAGS_S` (linear on log lag
    between the grid's points)."""
    keys = ["scenario", "model", "kind", "fit_by", "past_kind", "point"]
    parts = []
    for run in runs:
        record = vm.run_record(run)
        joined = vm.with_truth(vm.unit_readings(run), _truth_of(run)).assign(**record)
        h = joined[
            (joined["reading"] == "history_curves") & (joined["why_no_value"] == "")
        ]
        h = h.assign(gap=h["estimate"] - h["truth"])
        per = h.groupby([*keys, "seed"], dropna=False).agg(
            gap=("gap", "mean"), n_units=("gap", "size")
        )
        parts.append(per.reset_index())
    if not parts:
        return pd.DataFrame(), pd.DataFrame()
    table = pd.concat(parts, ignore_index=True)
    curve = (
        table.groupby(keys, dropna=False)
        .agg(
            n_data_sets=("seed", "size"),
            n_units=("n_units", "sum"),
            mean_gap=("gap", "mean"),
            sd_gap_over_data_sets=("gap", "std"),
        )
        .reset_index()
    )
    curve["rate_ratio_of_gap"] = np.exp(curve["mean_gap"])
    rows = []
    for key, part in curve.groupby(keys[:-1], dropna=False):
        part = part.sort_values("point")
        x = np.log(part["point"].to_numpy())
        for lag in GAP_LAGS_S:
            gap = float(np.interp(np.log(lag), x, part["mean_gap"]))
            sd = float(np.interp(np.log(lag), x, part["sd_gap_over_data_sets"]))
            rows.append(
                {
                    **dict(zip(keys[:-1], key, strict=True)),
                    "lag_s": lag,
                    "mean_gap": gap,
                    "sd_gap_over_data_sets": sd,
                    "rate_ratio_of_gap": float(np.exp(gap)),
                    "n_data_sets": int(part["n_data_sets"].max()),
                    "n_units": int(part["n_units"].max()),
                }
            )
    return curve, pd.DataFrame(rows)


def _truth_of(run: Path) -> pd.DataFrame:
    return pd.concat(
        [pd.read_parquet(p) for p in sorted((Path(run) / "truth").glob("*.parquet"))]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="*", type=Path, default=[])
    parser.add_argument("--run-list", type=Path)
    parser.add_argument("--status", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--run-id", default="validation-core")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs = list(args.runs)
    if args.run_list:
        runs += listed_runs(args.run_list, args.status, args.root, args.run_id)
    by_scenario: dict[str, list[Path]] = {}
    for run in runs:
        by_scenario.setdefault(vm.run_record(run)["scenario"], []).append(run)
    args.out.mkdir(parents=True, exist_ok=True)
    refused, usable = [], []
    for scenario, members in sorted(by_scenario.items()):
        good = []
        for run in members:  # each run alone first, so a refusal names its run
            try:
                vm.tables([run])
                good.append(run)
            except Exception as error:  # listed with its reason; the others go on
                refused.append(
                    {"run": str(run), "reason": f"{type(error).__name__}: {error}"}
                )
        if not good:
            continue
        tables = vm.tables(good)
        usable += good
        folder = args.out / scenario
        folder.mkdir(exist_ok=True)
        for name, table in tables.items():
            if "response" not in table:  # a table over data sets: all simulated
                table.insert(0, "response", "simulated (every data set)")
            table.to_csv(folder / f"{name}.csv", index=False)
        print(f"{scenario}: {len(good)} data sets", flush=True)
    gap, gap_at = history_gap(usable)
    for name, table in (
        ("event_rule_drop", event_rule_drop(usable)),
        ("event_rule_paired", event_rule_paired(usable)),
        ("history_gap", gap),
        ("history_gap_at_lags", gap_at),
    ):
        table.to_csv(args.out / f"{name}.csv", index=False)
    pd.DataFrame(refused, columns=["run", "reason"]).to_csv(
        args.out / "refused.csv", index=False
    )
    (args.out / "runs.json").write_text(
        json.dumps([str(r) for r in usable], indent=1) + "\n"
    )
    print(f"{len(usable)} runs measured, {len(refused)} refused; wrote {args.out}")


if __name__ == "__main__":
    main()
