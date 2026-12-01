#!/usr/bin/env python
"""Calibrate the content series' share noise and its day-level role variation
to the real event-arm table (nuisance measurements only; no model is fitted to
the real response).

Reads the canonical ``replay_content/event_arm_table`` (through ``paths``),
keeps the events ``select_visit_context`` keeps by default in the sessions the
epoch register analyzes, and writes, next to this script in
``calibration_outputs/``:

- ``event_lengths.csv``: each kind's event durations (s) at fixed quantiles;
- ``calibration_<kind>.csv``: the calibration table (real statistics, the
  fitted noise's expectation, and one full draw of the fitted noise about the
  same expected shares, with the real bin's standard errors);
- ``role_day_variation.csv`` and ``role_day_sd.json``: the per-day current
  and previous log share ratios (model-free) and the day-level SD after the
  sampling variance is taken out;
- ``noise_parameters.json``: the fitted parameters of each kind.

The expected shares about which the noise is drawn are fit-free: each event's
arm gets the mean share, over the session's events of the kind, of that arm
in the role it has in this event (current, previous, another leaf, trunk),
times ``exp(b_role * (len - mean len))`` (the length slopes below), times the
visit's deviation ``exp(u[visit, arm])``, renormalized over the event's nine
arms.

Also written (model-free, no model fitted):

- ``length_slopes.csv`` / ``length_slopes.json``: per kind, in ten length
  bins (deciles of log duration), the log of the mean share of the current
  arm, of the previous arm (events with one) and of a trunk arm, each over
  the mean share of another leaf arm; the slope over ``len`` (weighted least
  squares, weights the bin's events) is each role's length slope
  (``content_series_simulation.LENGTH_SLOPES``).
- ``visit_dependence.csv`` / ``visit_sd.json``: per kind, the share of pairs
  of successive events of one visit whose largest share is on the same arm,
  real and drawn for a grid of visit-level SDs ``sigma`` (``u[visit, arm] ~
  Normal(0, sigma^2)``, one per visit and arm, pooled over animals); the SD
  whose draw matches the real share (``content_series_simulation.VISIT_SD``).
- ``day_role_support.csv``: per animal, day and kind, the events with a
  current and with a previous arm, and how many day-by-role cells have fewer
  than ``regression.support.MIN_UNITS`` events (a day copy the support rule
  would leave out, dropping that role's rows on that day).
- ``calibration_<kind>.csv`` gains the pair statistic (``same_arm_pairs``)
  beside the three concentration statistics.

Usage::

    taskset -c 68-87 env -u CSR_PROCESSED_DATA_DIR PYTHONPATH=src \\
        JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 python \\
        .claude/research/2026-12-01-content-series-validation/calibrate_content_noise.py
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    select_visit_context,
)
from continuum_swr_replay.analysis.replay_models.content import (
    content_series_noise as cn,
)
from continuum_swr_replay.analysis.replay_models.content import role_content as rc
from continuum_swr_replay.data_loaders.epoch_register import read_register
from continuum_swr_replay.paths import table_path
from continuum_swr_replay.tables.io import read_table

HERE = Path(__file__).resolve().parent
OUT = HERE / "calibration_outputs"
SEED = 20261201
#: Events per kind used for the calibration's grid (a seeded subsample).
GRID_EVENTS = 15000
#: The quantiles of the event lengths reported.
QUANTILES = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
#: A day enters the day-level variation with at least this many events.
MIN_DAY_EVENTS = 20
N_BOOT = 200
COLUMNS = [
    "animal",
    "session_date",
    "epoch",
    "event_id",
    "candidate_arm",
    "arm_fraction",
    "is_swr",
    "visit_context",
    "occupancy_well_arm",
    "prev_arm",
    "event_duration_s",
    "event_start_s",
    "well_visit_id",
]


def analyzed_keys() -> set[tuple[str, str, str]]:
    """The sessions the epoch register analyzes (read from the register only)."""
    register = read_register()
    register = register[register["status"] == "analyzed"].reset_index()
    out = set()
    for nwb, epoch in zip(register["nwb_file_name"], register["epoch"], strict=True):
        match = re.fullmatch(r"([a-z]+\d*?)(\d{8})_\.nwb", nwb)
        out.add((match.group(1), match.group(2), str(epoch)))
    return out


def cohort() -> tuple[pd.DataFrame, Path]:
    path = table_path("event_arm_table")
    table = read_table(path, columns=COLUMNS)
    for c in ("animal", "session_date", "epoch"):
        table[c] = table[c].astype(str)
    keys = analyzed_keys()
    print(f"register: {len(keys)} analyzed sessions")
    on = [
        k in keys
        for k in zip(
            table["animal"], table["session_date"], table["epoch"], strict=True
        )
    ]
    table = select_visit_context(table.loc[on])
    rc.check_candidates(table)
    table = table.sort_values(["event_id", "candidate_arm"], kind="stable")
    table = table.reset_index(drop=True)
    table["role"] = rc.assign_roles(
        table["candidate_arm"].to_numpy(),
        table["occupancy_well_arm"].to_numpy(),
        table["prev_arm"].to_numpy(),
    )
    table["kind"] = np.where(table["is_swr"].astype(bool), "SWR", "No SWR")
    return table, path


def wide(part: pd.DataFrame, column: str) -> np.ndarray:
    """(n_events, 9) of a column, events in order, arms 0..8."""
    return part[column].to_numpy().reshape(-1, 9)


def expected_shares(part: pd.DataFrame) -> np.ndarray:
    """The fit-free expected shares of each event (module docstring)."""
    cell = part.groupby(["animal", "session_date", "epoch", "candidate_arm", "role"])[
        "arm_fraction"
    ].transform("mean")
    p = np.maximum(cell.to_numpy().reshape(-1, 9), 1e-4)
    return p / p.sum(axis=1, keepdims=True)


def day_variation(part: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Per animal and day: the log ratio of the mean share on the current
    (previous) arm to the mean share on another leaf arm, and its bootstrap
    sampling variance over the day's events."""
    shares = wide(part, "arm_fraction")
    role = wide(part, "role")
    events = part.iloc[::9][["animal", "session_date"]].reset_index(drop=True)
    cur = np.where(role == "current", shares, 0).sum(axis=1)
    has_prev = (role == "previous").any(axis=1)
    prev = np.where(role == "previous", shares, 0).sum(axis=1)
    oth_sum = np.where(role == "other_leaf", shares, 0).sum(axis=1)
    oth_n = (role == "other_leaf").sum(axis=1)
    rows = []
    for (animal, day), idx in events.groupby(["animal", "session_date"]).groups.items():
        idx = np.asarray(idx)
        if idx.size < MIN_DAY_EVENTS:
            continue

        def ratios(take: np.ndarray) -> tuple[float, float]:
            oth = oth_sum[take].sum() / oth_n[take].sum()
            p = take[has_prev[take]]
            return (
                float(np.log(cur[take].mean() / oth)),
                float(np.log(prev[p].mean() / oth)) if p.size else np.nan,
            )

        r_cur, r_prev = ratios(idx)
        boot = np.array([ratios(rng.choice(idx, idx.size)) for _ in range(N_BOOT)])
        rows.append(
            {
                "animal": animal,
                "session_date": day,
                "n_events": int(idx.size),
                "log_ratio_current": r_cur,
                "log_ratio_previous": r_prev,
                "sampling_var_current": float(np.nanvar(boot[:, 0], ddof=1)),
                "sampling_var_previous": float(np.nanvar(boot[:, 1], ddof=1)),
            }
        )
    return pd.DataFrame(rows)


def day_sd(days: pd.DataFrame) -> dict:
    """Per animal: the variance of the day ratios less their mean sampling
    variance; pooled: the mean of those over the animals; SD the root
    (0 where negative)."""
    out = {}
    for role in ("current", "previous"):
        per_animal = {}
        for animal, d in days.groupby("animal"):
            between = float(d[f"log_ratio_{role}"].var(ddof=1))
            sampling = float(d[f"sampling_var_{role}"].mean())
            per_animal[animal] = {
                "n_days": int(len(d)),
                "var_between_days": between,
                "mean_sampling_var": sampling,
                "day_var": between - sampling,
                "day_sd": float(np.sqrt(max(between - sampling, 0.0))),
            }
        pooled = float(np.mean([v["day_var"] for v in per_animal.values()]))
        out[role] = {
            "per_animal": per_animal,
            "pooled_day_var": pooled,
            "pooled_day_sd": float(np.sqrt(max(pooled, 0.0))),
        }
    return out


#: The visit-level SDs tried (log share ratio).
VISIT_SD_GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
#: The length bins of the slopes (quantiles of log duration).
N_LENGTH_BINS = 10


def event_len(part: pd.DataFrame, reference: float) -> np.ndarray:
    """Each event's ``len``: log duration less the cohort's ``L0``."""
    return np.log(part["event_duration_s"].to_numpy()[::9]) - reference


def length_slopes(part: pd.DataFrame, length: np.ndarray) -> tuple[pd.DataFrame, dict]:
    """The model-free length slopes of one kind (module docstring)."""
    shares = wide(part, "arm_fraction")
    role = wide(part, "role")

    def per_arm(name):
        on = role == name
        return np.where(on, shares, 0).sum(axis=1), on.sum(axis=1)

    edges = np.quantile(length, np.linspace(0, 1, N_LENGTH_BINS + 1))
    place = np.clip(
        np.searchsorted(edges, length, side="right") - 1, 0, N_LENGTH_BINS - 1
    )
    totals = {r: per_arm(r) for r in ("current", "previous", "other_leaf", "trunk")}
    rows = []
    for b in range(N_LENGTH_BINS):
        on = place == b
        row = {
            "bin": b,
            "n_events": int(on.sum()),
            "mean_len": float(length[on].mean()),
        }
        mean = {}
        for r, (total, count) in totals.items():
            has = on & (count > 0)
            mean[r] = total[has].sum() / count[has].sum()
        for r in ("current", "previous", "trunk"):
            row[f"log_ratio_{r}"] = float(np.log(mean[r] / mean["other_leaf"]))
        rows.append(row)
    table = pd.DataFrame(rows)
    w = table["n_events"].to_numpy(dtype=float)
    x = table["mean_len"].to_numpy()
    slopes = {}
    for r in ("current", "previous", "trunk"):
        y = table[f"log_ratio_{r}"].to_numpy()
        xm, ym = np.average(x, weights=w), np.average(y, weights=w)
        slopes[r] = float(np.sum(w * (x - xm) * (y - ym)) / np.sum(w * (x - xm) ** 2))
    return table, slopes


ROLE_INDEX = {"current": 0, "previous": 1, "trunk": 2}


def tilted(
    p: np.ndarray, role: np.ndarray, length: np.ndarray, slopes: dict
) -> np.ndarray:
    """``p`` times ``exp(b_role * (len - mean len))``, renormalized."""
    centered = (length - length.mean())[:, None]
    log_p = np.log(p)
    for r, b in slopes.items():
        log_p = log_p + np.where(role == r, b * centered, 0.0)
    w = np.exp(log_p - log_p.max(axis=1, keepdims=True))
    return w / w.sum(axis=1, keepdims=True)


def visit_index(part: pd.DataFrame) -> np.ndarray:
    """Each event's visit, a number per (session, visit)."""
    events = part.iloc[::9]
    return pd.factorize(
        pd.MultiIndex.from_frame(
            events[["animal", "session_date", "epoch", "well_visit_id"]].astype(str)
        )
    )[0]


def with_visit_deviation(
    p: np.ndarray, visit: np.ndarray, sd: float, rng: np.random.Generator
) -> np.ndarray:
    """``p`` times ``exp(u[visit, arm])``, ``u ~ Normal(0, sd^2)``, renormalized."""
    if sd == 0:
        return p
    u = rng.normal(0.0, sd, (visit.max() + 1, p.shape[1]))[visit]
    w = np.log(p) + u
    w = np.exp(w - w.max(axis=1, keepdims=True))
    return w / w.sum(axis=1, keepdims=True)


def same_arm_pairs(shares: np.ndarray, visit: np.ndarray, start: np.ndarray) -> float:
    """The share of pairs of successive events of one visit (in time) whose
    largest share is on the same arm."""
    order = np.lexsort((start, visit))
    top = shares[order].argmax(axis=1)
    v = visit[order]
    pair = v[1:] == v[:-1]
    return float(np.mean(top[1:][pair] == top[:-1][pair]))


def day_role_support(table: pd.DataFrame) -> pd.DataFrame:
    """Per animal, day and kind: the events with a current and a previous
    arm, and the day-by-role cells below the support rule's count."""
    from continuum_swr_replay.analysis.regression.support import MIN_UNITS

    events = table.groupby(["animal", "session_date", "kind", "event_id"])["role"]
    has = events.agg(
        current=lambda r: (r == "current").any(),
        previous=lambda r: (r == "previous").any(),
    ).reset_index()
    out = has.groupby(["animal", "session_date", "kind"])[["current", "previous"]].sum()
    out = out.reset_index()
    for r in ("current", "previous"):
        out[f"{r}_below_support"] = out[r] < MIN_UNITS
    out.attrs["min_units"] = MIN_UNITS
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out
    started = time.time()
    out.mkdir(exist_ok=True)
    table, path = cohort()
    print(
        f"cohort: {table['event_id'].nunique()} events in {time.time() - started:.0f} s"
    )
    lengths, parameters, sd_out, all_days = [], {}, {}, []
    slope_tables, slope_out, dependence, visit_sd = [], {}, [], {}
    reference = float(np.median(np.log(table["event_duration_s"].to_numpy()[::9])))
    support = day_role_support(table)
    support.to_csv(out / "day_role_support.csv", index=False)
    for kind, of_kind in support.groupby("kind"):
        print(
            kind,
            "day-by-role cells below the support rule:",
            {
                r: int(of_kind[f"{r}_below_support"].sum())
                for r in ("current", "previous")
            },
            "of",
            len(of_kind),
            "days",
            flush=True,
        )
    for k, (kind, part) in enumerate(table.groupby("kind", sort=True)):
        part = part.reset_index(drop=True)
        rng = np.random.default_rng([SEED, k])
        duration = part["event_duration_s"].to_numpy()[::9]
        q = np.quantile(duration, QUANTILES)
        lengths.append(
            {"kind": kind, "n_events": duration.size}
            | {
                f"q{int(round(p * 100)):02d}": float(v)
                for p, v in zip(QUANTILES, q, strict=True)
            }
        )
        shares = wide(part, "arm_fraction")
        length = event_len(part, reference)
        slope_table, slopes = length_slopes(part, length)
        slope_tables.append(slope_table.assign(kind=kind))
        slope_out[kind] = slopes
        print(kind, "length slopes", json.dumps(slopes), flush=True)
        p = tilted(expected_shares(part), wide(part, "role"), length, slopes)
        visit = visit_index(part)
        start = part["event_start_s"].to_numpy()[::9]
        real_pairs = same_arm_pairs(shares, visit, start)
        target = cn.concentration_statistics(shares, duration)
        sub = rng.choice(duration.size, min(GRID_EVENTS, duration.size), replace=False)
        sub.sort()
        noise, _ = cn.calibrate_noise(
            p[sub], duration[sub], target, seed=SEED + k, n_grid=25
        )
        grid = []
        for sd in VISIT_SD_GRID:
            drawn = cn.draw_shares(
                with_visit_deviation(p, visit, sd, rng), duration, noise, rng
            )
            grid.append(same_arm_pairs(drawn, visit, start))
        dependence.append(
            pd.DataFrame(
                {"kind": kind, "visit_sd": VISIT_SD_GRID, "same_arm_pairs": grid}
            ).assign(real=real_pairs)
        )
        sd = float(np.interp(real_pairs, grid, VISIT_SD_GRID))
        visit_sd[kind] = {
            "visit_sd": sd,
            "real_same_arm_pairs": real_pairs,
            "grid": grid,
        }
        print(kind, "visit sd", json.dumps(visit_sd[kind]), flush=True)
        # the noise again, about expected shares with the visit deviation
        p_visit = with_visit_deviation(p, visit, sd, rng)
        noise, fitted = cn.calibrate_noise(
            p_visit[sub], duration[sub], target, seed=SEED + k, n_grid=25
        )
        drawn = cn.draw_shares(
            with_visit_deviation(p, visit, sd, rng), duration, noise, rng
        )
        simulated = cn.concentration_statistics(drawn, duration)
        sd_real = cn.concentration_sd(shares, duration)
        sd_sim = cn.concentration_sd(drawn, duration)
        table_out = fitted.copy()
        for stat in cn.STATISTICS:
            table_out[f"{stat}_simulated"] = simulated[stat].to_numpy()
            se = np.sqrt(
                (sd_real[stat] ** 2 + sd_sim[stat] ** 2) / target["n_events"]
            ).to_numpy()
            table_out[f"{stat}_diff_se"] = se
            table_out[f"{stat}_diff"] = (
                table_out[f"{stat}_simulated"] - table_out[f"{stat}_target"]
            )
        table_out["same_arm_pairs_target"] = real_pairs
        table_out["same_arm_pairs_simulated"] = same_arm_pairs(drawn, visit, start)
        table_out.to_csv(out / f"calibration_{kind.replace(' ', '_')}.csv", index=False)
        parameters[kind] = {
            "log_duration_knots": list(noise.log_duration_knots),
            "logit_pi": list(noise.logit_pi),
            "log_concentration": list(noise.log_concentration),
        }
        print(kind, json.dumps(parameters[kind]))
        with pd.option_context("display.width", 250, "display.max_columns", 40):
            print(table_out.round(3).to_string(index=False))
        days = day_variation(part, np.random.default_rng([SEED, k, 1]))
        all_days.append(days.assign(kind=kind))
        sd_out[kind] = day_sd(days)
        print(
            kind, json.dumps({r: v["pooled_day_sd"] for r, v in sd_out[kind].items()})
        )
    pd.concat(slope_tables).to_csv(out / "length_slopes.csv", index=False)
    pd.concat(dependence).to_csv(out / "visit_dependence.csv", index=False)
    pd.DataFrame(lengths).to_csv(out / "event_lengths.csv", index=False)
    print(pd.DataFrame(lengths).round(4).to_string(index=False))
    pd.concat(all_days).to_csv(out / "role_day_variation.csv", index=False)
    source = {
        "table": str(path.relative_to(path.parents[2])),
        "n_events": int(table["event_id"].nunique()),
        "seed": SEED,
        "command": ".claude/research/2026-12-01-content-series-validation/calibrate_content_noise.py",
    }
    (out / "noise_parameters.json").write_text(
        json.dumps({"source": source, "parameters": parameters}, indent=1) + "\n"
    )
    (out / "length_slopes.json").write_text(
        json.dumps(
            {
                "source": source,
                "reference_log_duration": reference,
                "slopes": slope_out,
            },
            indent=1,
        )
        + "\n"
    )
    (out / "visit_sd.json").write_text(
        json.dumps({"source": source, "visit_sd": visit_sd}, indent=1) + "\n"
    )
    (out / "role_day_sd.json").write_text(
        json.dumps({"source": source, "day_sd": sd_out}, indent=1) + "\n"
    )
    print(f"done in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
