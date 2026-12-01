#!/usr/bin/env python
"""One timed simulated data set of the content series on one real animal, CPU.

The rows are the real ones (``content_series.content_rows`` of the canonical
event-arm table, the session cache's port experiences, the rate series' visit
covariates on bins made with no event); ONLY the response is drawn
(``content_series_simulation.draw_response``, scenario ``every_effect``). The
real response is never fitted: it is read only for the draw's session arm
baselines. Fits C4 and Q-value at the animal unit with the series' own fit,
and prints estimate, truth and SE of the role levels and the value slope, the
wall time and the peak memory of each fit. Writes ``timed_fit_outputs/``.

Usage::

    taskset -c 68-75 env -u CSR_PROCESSED_DATA_DIR PYTHONPATH=src \\
        JAX_PLATFORMS=cpu OMP_NUM_THREADS=8 python \\
        .claude/research/2026-12-01-content-series-validation/timed_fit.py \\
        --animal j16 --kind SWR
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    excluded_intervals_by_session,
    read_swr_table,
)
from continuum_swr_replay.analysis.event_tables import prepare_data
from continuum_swr_replay.analysis.replay_models.content import content_series as cs
from continuum_swr_replay.analysis.replay_models.content import (
    content_series_noise as cn,
)
from continuum_swr_replay.analysis.replay_models.content import (
    content_series_simulation as sim,
)
from continuum_swr_replay.analysis.replay_models.content import (
    content_series_statistics as css,
)
from continuum_swr_replay.analysis.replay_models.rate import visit_covariates as vc
from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr
from continuum_swr_replay.decoding.identifiers import (
    format_epoch_identifier,
    nwb_file_name,
)
from continuum_swr_replay.paths import table_path
from continuum_swr_replay.tables.io import read_table
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

HERE = Path(__file__).resolve().parent
KEYS = list(SESSION_COLUMNS)


def peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def visit_table(animal: str) -> tuple[dict, pd.DataFrame]:
    """The animal's port experiences and the rate series' visit covariates,
    from bins made with no event (``visit_rate.cohort_rows``)."""
    stops = read_swr_table(table_path("stop_table"))
    events = read_swr_table(table_path("event_table"))
    for table in (stops, events):
        for c in KEYS:
            table[c] = table[c].astype(str)
    stops = stops[stops["animal"] == animal]
    excluded = excluded_intervals_by_session(stops)
    excluded = dict(tuple(excluded.groupby(KEYS, sort=False, observed=True)))
    qvals = read_table(table_path("qvals_table"))
    no_events = events.iloc[:0]
    none_excluded = pd.DataFrame(
        {
            **{c: pd.Series(dtype=object) for c in KEYS},
            "start_time": pd.Series(dtype=float),
            "end_time": pd.Series(dtype=float),
        }
    )
    experiences, visits = {}, []
    for key, part in stops.groupby(KEYS, sort=True, observed=True):
        key = tuple(str(v) for v in key)
        pe = prepare_data.cached_port_experiences(
            format_epoch_identifier(nwb_file_name(key[0], key[1]), key[2], "HPC")
        )
        experiences[key] = pe
        rows = vr.cohort_rows(
            part,
            no_events,
            pe,
            kind="SWR",
            excluded_intervals=excluded.get(key, none_excluded),
            qvals=qvals,
        ).rows
        visits.append(
            rows.drop_duplicates(["well_visit_id"])[
                [*KEYS, "well_visit_id", *vc.VISIT_COLUMNS]
            ]
        )
    return experiences, pd.concat(visits, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--animal", default="j16")
    parser.add_argument("--kind", default="SWR")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    out = HERE / "timed_fit_outputs"
    out.mkdir(exist_ok=True)
    started = time.time()
    table = read_table(table_path("event_arm_table"))
    for c in KEYS:
        table[c] = table[c].astype(str)
    table = table[table["animal"] == args.animal]
    experiences, visits = visit_table(args.animal)
    table = table.merge(visits[KEYS].drop_duplicates(), on=KEYS)  # sessions with stops
    cohort = cs.content_rows(table, experiences, visits)
    sessions = cohort.kind_rows(args.kind)
    n_events = sum(len(r) for r in sessions.values()) // 9
    print(
        f"rows: {len(sessions)} sessions, {n_events} {args.kind} events, "
        f"{time.time() - started:.0f} s, peak {peak_mb():.0f} MB",
        flush=True,
    )
    drawn = sim.draw_response(
        sessions,
        "every_effect",
        seed=args.seed,
        reference_log_duration=cohort.reference_log_duration,
    )
    settings = vr.VisitRateSettings(fit_by="animal")
    truth = sim.truth_table(
        sessions, "every_effect", seed=args.seed, settings=settings, fit_bys=("animal",)
    )
    truth.to_csv(out / "truth.csv", index=False)
    # the drawn shares' concentration against the real animal's
    pooled = pd.concat(list(sessions.values()), ignore_index=True)
    sim_pooled = pd.concat(list(drawn.values()), ignore_index=True)
    duration = np.exp(pooled[cs.LEN].to_numpy()[::9] + cohort.reference_log_duration)
    real = cn.concentration_statistics(
        pooled[cs.RESPONSE].to_numpy().reshape(-1, 9), duration
    )
    simulated = cn.concentration_statistics(
        sim_pooled[cs.RESPONSE].to_numpy().reshape(-1, 9), duration
    )
    concentration = real.merge(
        simulated, on=["length_bin", "n_events"], suffixes=("_real", "_simulated")
    )
    concentration.to_csv(out / "concentration.csv", index=False)
    print(concentration.round(3).to_string(index=False), flush=True)

    readings, timing = [], {}
    for model, estimands in (
        ("C4", ("role_current", "role_previous")),
        ("Q-value", ("role_current", "role_previous", "value_arm")),
    ):
        t0 = time.time()
        fit = cs.fit_content_series(
            drawn, model=model, kind=args.kind, settings=settings
        )
        wall = time.time() - t0
        record = fit.records[0]
        timing[model] = {
            "wall_s": wall,
            "peak_rss_mb_so_far": peak_mb(),
            "status": record.status,
            "n_coef": len(record.coef_names),
        }
        print(model, json.dumps(timing[model]), flush=True)
        for estimand in estimands:
            for scale in css.SCALES if estimand == "value_arm" else css.SCALES[:1]:
                (row,) = css.unit_estimands(fit, estimand, scale=scale).itertuples()
                (planted,) = truth.loc[
                    (truth["reading"] == "values")
                    & (truth["name"] == estimand)
                    & (truth["scale"] == scale),
                    "truth",
                ]
                readings.append(
                    {
                        "model": model,
                        "estimand": estimand,
                        "scale": scale,
                        "estimate": row.estimate,
                        "truth": planted,
                        "se": row.se,
                        "z": (row.estimate - planted) / row.se,
                        "why_no_value": row.why_no_value,
                    }
                )
    readings = pd.DataFrame(readings)
    readings.to_csv(out / "readings.csv", index=False)
    print(readings.round(4).to_string(index=False))
    (out / "timing.json").write_text(
        json.dumps(
            {
                "animal": args.animal,
                "kind": args.kind,
                "seed": args.seed,
                "n_sessions": len(sessions),
                "n_events": n_events,
                "fits": timing,
                "total_s": time.time() - started,
                "peak_rss_mb": peak_mb(),
            },
            indent=1,
        )
        + "\n"
    )
    print(f"done in {time.time() - started:.0f} s, peak {peak_mb():.0f} MB")


if __name__ == "__main__":
    main()
