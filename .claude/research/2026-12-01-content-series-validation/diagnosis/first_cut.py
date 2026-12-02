#!/usr/bin/env python
"""Condition ``first_<cut>s`` (SIMULATION only): the SAME simulated shares as
the validation's default fit, then every event whose time since arrival is
above ``--cut`` s dropped (all nine rows) before the fit.

The shares are read from the finished run's cohort
(``validation-core__response-simulated-nothing-<seed>/cohorts/<animal>__<kind>.pkl``,
read only): the default fit's exact draw, not redrawn. The truth is the
simulator's ``truth_table`` on the kept rows, with the animal context (curve
centres, day deviations) of ALL the animal's rows, as the draw used it.

``--penalty reml``: the curves' penalties chosen by REML on the kept rows (as
the default). ``--penalty held``: held at the values REML chose in the default
fit of the same seed and model (fast on the CPU; isolates the rows from the
smoothing).

Writes out/first_cut/<animal>_<kind>_first<cut>s_<penalty>_<model>_seed<s>_
{values,curves}.csv and a JSON (status, time, penalties chosen, counts of the
unrewarded current-arm events kept and dropped and the unrewarded visits
kept).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import common  # noqa: E402
from gate_fit import compare  # noqa: E402

from continuum_swr_replay.analysis.replay_models.content import (  # noqa: E402
    content_series as cs,
)
from continuum_swr_replay.analysis.replay_models.content import (  # noqa: E402
    content_series_simulation as sim,
)
from scripts.replay_models.content.read_content_series import (  # noqa: E402
    reading_tables,
)

FILE_KIND = {"SWR": "swr", "No SWR": "no_swr"}


def keep_events(sessions: dict, cut: float) -> dict:
    out = {}
    for key, rows in sessions.items():
        keep = rows[cs.ARRIVAL].to_numpy(dtype=float) <= cut
        if keep.any():
            out[key] = rows.loc[keep].reset_index(drop=True)
    return out


def counts(full: dict, kept: dict) -> dict:
    def rew0(sessions):
        p = pd.concat(list(sessions.values()), ignore_index=True)
        c = p[(p[cs.CUR] == 1) & (p[cs.REWARD] == 0)]
        return len(c), c.groupby(["session_date", "epoch", cs.VISIT]).ngroups

    n_full, v_full = rew0(full)
    n_kept, v_kept = rew0(kept)
    n_ev = lambda s: sum(len(r) for r in s.values()) // 9  # noqa: E731
    return {
        "events_full": n_ev(full),
        "events_kept": n_ev(kept),
        "rew0_cur_events_kept": n_kept,
        "rew0_cur_events_dropped": n_full - n_kept,
        "rew0_visits_full": v_full,
        "rew0_visits_kept": v_kept,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--animal", required=True)
    parser.add_argument("--kind", required=True, choices=list(FILE_KIND))
    parser.add_argument("--cut", type=float, default=20.0)
    parser.add_argument("--models", nargs="+", default=["C4", "joint"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--penalty", choices=["reml", "held"], default="held")
    parser.add_argument("--out", type=Path, default=common.OUT / "first_cut")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    real = common.rows(args.animal)[args.kind]
    kind = args.kind.replace(" ", "_")
    for seed in args.seeds:
        if seed == 10:
            raise SystemExit("nothing-10 may still be running: not read")
        run = common.RUNS / f"validation-core__response-simulated-nothing-{seed}"
        drawn = pd.read_pickle(run / "cohorts" / f"{args.animal}__{FILE_KIND[args.kind]}.pkl")[
            "cohort"
        ]
        if sorted(drawn) != sorted(real):
            raise SystemExit("the run's sessions are not the rows' sessions")
        for key in drawn:  # the same rows, only the response differs
            a, b = drawn[key], real[key]
            if len(a) != len(b) or not np.array_equal(
                a[cs.UNIT].to_numpy(), b[cs.UNIT].to_numpy()
            ):
                raise SystemExit(f"rows differ in {key}")
        kept = keep_events(drawn, args.cut)
        kept_real = keep_events(real, args.cut)
        settings = common.settings("animal")
        context = sim.animal_context(real, seed=seed)
        original = sim.animal_context
        sim.animal_context = lambda sessions, seed: context
        try:
            truth = sim.truth_table(
                kept_real, "nothing", seed=seed, settings=settings, fit_bys=("animal",)
            )
        finally:
            sim.animal_context = original
        n = counts(drawn, kept)
        for model in args.models:
            stem = (
                f"{args.animal}_{kind}_first{args.cut:g}s_{args.penalty}_"
                f"{model.replace(':', '_')}_seed{seed}"
            )
            if (args.out / f"{stem}.json").exists():
                continue
            fit_settings = settings
            if args.penalty == "held":
                rec = json.loads(
                    (
                        run
                        / "fits"
                        / f"{args.animal}__{FILE_KIND[args.kind]}__{model.replace(':', '_')}__animal.records.jsonl"
                    )
                    .read_text()
                    .splitlines()[0]
                )
                held = {
                    k: v["log_penalty"]
                    for k, v in rec["log_penalty"].items()
                    if v.get("set") == "reml"
                }
                fit_settings = common.settings("animal", held_log_penalties=held)
            t0 = time.time()
            fit = cs.fit_content_series(
                kept, model=model, kind=args.kind, settings=fit_settings, collinearity=False
            )
            seconds = time.time() - t0
            tables = reading_tables(fit, seed)
            variant = "length_adjusted" if model.endswith(cs.LEN_KEY) else "unadjusted"
            values, curves = compare(tables, truth, variant)
            values.to_csv(args.out / f"{stem}_values.csv", index=False)
            curves.to_csv(args.out / f"{stem}_curves.csv", index=False)
            record = fit.records[0]
            info = {
                "animal": args.animal,
                "kind": args.kind,
                "cut": args.cut,
                "penalty": args.penalty,
                "model": model,
                "seed": seed,
                "status": record.status,
                "fit_s": seconds,
                "log_penalty": {
                    k: [v.get("log_penalty"), v.get("at_boundary")]
                    for k, v in record.log_penalty.items()
                    if v.get("set") not in ("none", "fixed")
                },
                **n,
            }
            (args.out / f"{stem}.json").write_text(json.dumps(info, indent=1) + "\n")
            rew = values[(values.estimand_id == "rew:cur") & (values.scale == "per_row_sd")]
            print(stem, f"{seconds:.0f} s", record.status, rew[["estimate", "se"]].round(3).to_dict("records"), flush=True)


if __name__ == "__main__":
    main()
