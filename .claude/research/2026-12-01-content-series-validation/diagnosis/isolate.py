#!/usr/bin/env python
"""Switch ONE part of the simulated truth or noise at a time and refit
(SIMULATION only; the real response is read only for the simulator's session
baselines, never fitted).

Each condition changes the simulator's module constants INSIDE THIS PROCESS
only (the defaults in ``src/`` are not touched) or the response handed to the
fit:

- ``default``: the validation's draw (scenario ``nothing`` unless --scenario).
- ``no_len``: LENGTH_SLOPES of the kind set to 0.
- ``no_clock``: the planted arrival and leaving curves set to 0.
- ``no_visit``: VISIT_SD of the kind set to 0.
- ``no_day``: ROLE_DAY_SD of the kind set to 0.
- ``one_draw``: every event one categorical draw (noise pi = 1).
- ``expected``: the response is the expected shares themselves, no visit
  deviation, no noise (the population: a fit of the mean only).
- ``expected_visit``: the expected shares WITH the visit deviation (softmax of
  the linear predictor plus v), no noise.
- ``expected_marginal``: the expected shares averaged over 64 draws of the
  visit deviation (the marginal mean over v), no noise.
- ``expected_no_len``, ``expected_no_clock``, ``expected_no_len_no_clock``:
  the expected shares with those parts off.
- ``weak_clock``: the default draw, fitted with the two clock curves' log
  penalties held at --weak-log-penalty (much weaker than REML's choice).
- ``clock_offset``: the default draw with the planted clocks off and nothing
  else changed is ``no_clock``; this is the same draw with the planted clock
  curves (the true ones) and the model's clock terms kept, so it equals
  ``default``; not used.

Writes out/isolate/<animal>_<kind>_<scenario>_<condition>_<model>_seed<s>_
{values,curves}.csv and a JSON with the fit's status, time and penalties.

Usage::

    python isolate.py --animal j16 --kind SWR --condition no_len \\
        --models C3 C4 joint --seeds 1 2 3 4 5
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
    content_series_noise as cn,
)
from continuum_swr_replay.analysis.replay_models.content import (  # noqa: E402
    content_series_simulation as sim,
)
from continuum_swr_replay.analysis.replay_models.content import (  # noqa: E402
    content_series_statistics as css,
)
from scripts.replay_models.content.read_content_series import (  # noqa: E402
    reading_tables,
)

CONDITIONS = (
    "default",
    "no_len",
    "no_clock",
    "no_visit",
    "no_day",
    "one_draw",
    "expected",
    "expected_visit",
    "expected_no_len",
    "expected_no_clock",
    "expected_no_len_no_clock",
    "weak_clock",
    "expected_marginal",
)


def apply(condition: str, kind: str) -> None:
    """Change the simulator's constants in this process for the condition."""
    unknown = set(condition.split("+")) - set(CONDITIONS)
    if unknown:
        raise ValueError(f"unknown conditions {unknown}")
    if "no_len" in condition:
        sim.LENGTH_SLOPES[kind] = dict.fromkeys(sim.LENGTH_SLOPES[kind], 0.0)
    if "no_clock" in condition:
        sim.arrival_curve = lambda t: 0.0 * np.asarray(t, dtype=float)
        sim.leaving_curve = lambda t: 0.0 * np.asarray(t, dtype=float)
    if "no_visit" in condition:
        sim.VISIT_SD[kind] = 0.0
    if "no_day" in condition:
        sim.ROLE_DAY_SD[kind] = dict.fromkeys(sim.ROLE_DAY_SD[kind], 0.0)


def response(sessions, scenario, condition, seed, reference, kind):
    condition = condition.split("+")[0] if condition.startswith("expected") else condition
    if condition.startswith("expected"):
        context = sim.animal_context(sessions, seed=seed)
        out = {}
        for key, rows in sessions.items():
            eta = sim.linear_predictor(rows, sim.SCENARIOS[scenario], context)
            if condition == "expected_visit":
                eta = eta + sim.visit_deviation(rows, seed=seed, kind=kind)
            if condition == "expected_marginal":
                p = np.mean(
                    [
                        sim._softmax(
                            eta + sim.visit_deviation(rows, seed=1000 + j, kind=kind)
                        )
                        for j in range(64)
                    ],
                    axis=0,
                )
                out[key] = p.ravel()
                continue
            out[key] = sim._softmax(eta).ravel()
        return common.with_response(sessions, out)
    noise = None
    if "one_draw" in condition:
        base = cn.CALIBRATED_NOISE[kind]
        noise = cn.NoiseParameters(
            base.log_duration_knots,
            tuple(40.0 for _ in base.logit_pi),
            base.log_concentration,
        )
    return sim.draw_response(
        sessions, scenario, seed=seed, reference_log_duration=reference, noise=noise
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--animal", required=True)
    parser.add_argument("--kind", required=True, choices=["SWR", "No SWR"])
    parser.add_argument("--scenario", default="nothing")
    parser.add_argument("--condition", required=True, help="one of CONDITIONS, or several joined by +")
    parser.add_argument("--models", nargs="+", default=["C3", "C4", "joint"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    parser.add_argument("--weak-log-penalty", type=float, default=-4.0)
    parser.add_argument("--out", type=Path, default=common.OUT / "isolate")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    apply(args.condition, args.kind)
    data = common.rows(args.animal)
    sessions, reference = data[args.kind], data["reference"]
    kind = args.kind.replace(" ", "_")
    for seed in args.seeds:
        drawn = response(
            sessions, args.scenario, args.condition, seed, reference, args.kind
        )
        settings = common.settings("animal")
        truth = sim.truth_table(
            sessions, args.scenario, seed=seed, settings=settings, fit_bys=("animal",)
        )
        for model in args.models:
            stem = (
                f"{args.animal}_{kind}_{args.scenario}_{args.condition}_"
                f"{model.replace(':', '_')}_seed{seed}"
            )
            if (args.out / f"{stem}.json").exists():
                continue
            fit_settings = settings
            if "weak_clock" in args.condition:
                names = [
                    n
                    for n in cs._curve_names(cs._model(model), settings)
                    if n is not None and ("time_since" in n or "time_until" in n)
                ]
                fit_settings = common.settings(
                    "animal",
                    held_log_penalties=dict.fromkeys(names, args.weak_log_penalty),
                )
            t0 = time.time()
            fit = cs.fit_content_series(
                drawn,
                model=model,
                kind=args.kind,
                settings=fit_settings,
                collinearity=False,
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
                "scenario": args.scenario,
                "condition": args.condition,
                "model": model,
                "seed": seed,
                "status": record.status,
                "fit_s": seconds,
                "log_penalty": {
                    k: v.get("log_penalty") for k, v in record.log_penalty.items()
                },
                "edf": {k: v for k, v in record.edf.items() if "time" in k},
            }
            (args.out / f"{stem}.json").write_text(json.dumps(info, indent=1) + "\n")
            rew = values[(values.estimand_id == "rew:cur") & (values.scale == css.SCALES[0])]
            print(
                stem,
                f"{seconds:.0f} s",
                record.status,
                "rew:cur",
                rew[["estimate", "se"]].round(3).to_dict("records"),
                flush=True,
            )


if __name__ == "__main__":
    main()
