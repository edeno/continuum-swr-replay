#!/usr/bin/env python
"""The validation's gate: one real animal and kind, one simulated data set,
one model at the animal unit, every reading against its truth.

The rows are the real ones (``content_series.content_rows`` of the canonical
event-arm table, the session cache's port experiences, the rate series'
visit covariates on bins made with no event); ONLY the response is drawn
(``content_series_simulation.draw_response``). The real response is never
fitted: it is read only for the draw's session arm baselines. Writes, per
scenario, ``gate_outputs/<animal>_<kind>_<scenario>_<model>_seed<seed>_*.csv``
(estimate, truth, SE, z for each value and day level; for each curve point
estimate, truth, the bands and whether the simultaneous band holds the
truth, with the rows along the axis) and a timing JSON.

Usage (one GPU)::

    CUDA_VISIBLE_DEVICES=4 XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        taskset -c 48-67 env -u CSR_PROCESSED_DATA_DIR -u JAX_PLATFORMS \\
        PYTHONPATH=src:. OMP_NUM_THREADS=8 python \\
        .claude/research/2026-12-01-content-series-validation/gate_fit.py \\
        --animal j16 --kind SWR --scenario every_effect --model joint
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))

from timed_fit import KEYS, visit_table  # noqa: E402

from continuum_swr_replay.analysis.replay_models import series_form as sf  # noqa: E402
from continuum_swr_replay.analysis.replay_models.content import (  # noqa: E402
    content_series as cs,
)
from continuum_swr_replay.analysis.replay_models.content import (  # noqa: E402
    content_series_simulation as sim,
)
from continuum_swr_replay.paths import table_path  # noqa: E402
from continuum_swr_replay.tables.io import read_table  # noqa: E402
from scripts.replay_models.content.read_content_series import (  # noqa: E402
    reading_tables,
)

#: Each curve table -> (the truth's reading, the point column, its name in
#: the truth: a fixed name, or the table's column that holds it).
CURVES = {
    "clock_curves": ("clock_curves", "point", "axis"),
    "drift_curves": ("drift_curves", "point", cs.TRIAL),
    "lag_curves": ("lag_curves", "lag", "lag"),
    "familiarity_curves": ("familiarity_curves", "lag", "lag"),
    "recency_curves": ("recency_curves", "point", "trials_since_last_visit"),
    **{
        f"count_effect_curves_{c}": ("count_effect_curves", c, c)
        for c in (cs.SINCE_RULE_CHANGE, cs.SINCE_PATCH_SWITCH)
    },
}


def peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def compare(tables: dict, truth: pd.DataFrame, variant: str) -> tuple:
    """Every value and curve point of the fit's readings against its truth."""
    truth = truth[truth["variant"].isin([variant, sim.ANY_VARIANT])]
    values = []
    v = tables["values"].merge(
        truth[truth["reading"] == "values"][["name", "scale", "truth"]],
        left_on=["estimand_id", "scale"],
        right_on=["name", "scale"],
        how="left",
    )
    values.append(v.assign(reading="values"))
    if "day_levels" in tables:
        d = tables["day_levels"].merge(
            truth[truth["reading"] == "day_levels"][["name", "session_date", "truth"]],
            left_on=["estimand_id", "session_date"],
            right_on=["name", "session_date"],
            how="left",
        )
        values.append(d.assign(reading="day_levels", scale=""))
    values = pd.concat(values, ignore_index=True)
    values["z"] = (values["estimate"] - values["truth"]) / values["se"]
    curves = []
    for table, (reading, point, name) in CURVES.items():
        if table not in tables:
            continue
        c = tables[table].copy()
        c["truth_name"] = c["axis"] if name == "axis" else name
        planted = truth[truth["reading"] == reading][["name", "point", "truth"]]
        c = c.merge(
            planted.rename(columns={"name": "truth_name", "point": point}),
            on=["truth_name", point],
            how="left",
        )
        c["table"] = table
        c["point_value"] = c[point]
        c["inside"] = (c["low"] <= c["truth"]) & (c["truth"] <= c["high"])
        c["excludes_zero"] = (c["low"] > 0) | (c["high"] < 0)
        curves.append(c)
    keep = [
        "table",
        "truth_name",
        "point_value",
        "estimate",
        "truth",
        "se",
        "low",
        "high",
        "inside",
        "excludes_zero",
        "rows",
        "events",
    ]
    curves = pd.concat(curves, ignore_index=True)[keep]
    return values, curves


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--animal", default="j16")
    parser.add_argument("--kind", default="SWR")
    parser.add_argument("--scenario", nargs="+", default=["every_effect"])
    parser.add_argument("--model", default="joint")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    out = HERE / "gate_outputs"
    out.mkdir(exist_ok=True)
    started = time.time()
    table = read_table(table_path("event_arm_table"))
    for c in KEYS:
        table[c] = table[c].astype(str)
    reference = cs.reference_log_duration(table)
    table = table[table["animal"] == args.animal]
    experiences, visits = visit_table(args.animal)
    table = table.merge(visits[KEYS].drop_duplicates(), on=KEYS)
    cohort = cs.content_rows(
        table, experiences, visits, reference_log_duration=reference
    )
    sessions = cohort.kind_rows(args.kind)
    n_events = sum(len(r) for r in sessions.values()) // 9
    print(f"rows: {len(sessions)} sessions, {n_events} events", flush=True)
    settings = sf.VisitRateSettings(fit_by="animal")
    variant = "length_adjusted" if args.model.endswith(cs.LEN_KEY) else "unadjusted"
    for scenario in args.scenario:
        t0 = time.time()
        drawn = sim.draw_response(
            sessions, scenario, seed=args.seed, reference_log_duration=reference
        )
        truth = sim.truth_table(
            sessions, scenario, seed=args.seed, settings=settings, fit_bys=("animal",)
        )
        fit = cs.fit_content_series(
            drawn, model=args.model, kind=args.kind, settings=settings
        )
        fit_s = time.time() - t0
        tables = reading_tables(fit, args.seed, drawn)
        values, curves = compare(tables, truth, variant)
        kind = args.kind.replace(" ", "_")
        stem = f"{args.animal}_{kind}_{scenario}_{args.model}_seed{args.seed}"
        values.to_csv(out / f"{stem}_values.csv", index=False)
        curves.to_csv(out / f"{stem}_curves.csv", index=False)
        record = fit.records[0]
        timing = {
            "scenario": scenario,
            "status": record.status,
            "n_coef": len(record.coef_names),
            "fit_s": fit_s,
            "peak_rss_mb": peak_mb(),
            "left_out": dict(record.left_out),
        }
        (out / f"{stem}_timing.json").write_text(json.dumps(timing, indent=1) + "\n")
        print(json.dumps(timing), flush=True)
        with pd.option_context("display.width", 200):
            print(
                values[
                    [
                        "reading",
                        "estimand_id",
                        "session_date",
                        "scale",
                        "estimate",
                        "truth",
                        "se",
                        "z",
                    ]
                ]
                .round(3)
                .to_string(index=False)
            )
            with_data = curves[curves["events"].fillna(1) > 0]
            print(
                with_data.groupby(["table", "truth_name"])
                .agg(
                    points=("inside", "size"),
                    inside=("inside", "mean"),
                    excludes_zero=("excludes_zero", "mean"),
                    max_abs_truth=("truth", lambda t: float(np.abs(t).max())),
                )
                .round(3)
                .to_string()
            )
    print(f"done in {time.time() - started:.0f} s, peak {peak_mb():.0f} MB")


if __name__ == "__main__":
    main()
