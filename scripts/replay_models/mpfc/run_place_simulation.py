#!/usr/bin/env python
"""A limited simulated run of the mPFC series' place models on one synthetic
day (the project lead's decisions of 2026-12-11). Run once on 2026-12-11
with the first design of Q-place (one kernel per arm), which failed
(``docs/mpfc_series.md``, "The place models"); not yet run with the
place-difference term.

Not a run of the series' runner, which draws its spikes on the real rows of a
recording day: here the day is synthetic (``validation.synthetic_days``: its
rows, visits and event sets made by hand, with the events' shares on the nine
arms), so no real table is read. Only the spike counts are drawn, by the
series' own simulation (``simulation.draw_response``); the design, the fit,
the readings and the held-out comparison are the series' own functions.

For each planted truth (:data:`SCENARIOS`: no place effect, ``place`` and
``place_only``) the day's cells are drawn, the models :data:`MODELS` are
fitted on the full base B6 (each child's search started from its parent's
fit, as the runner does), their readings and the planted truth are stored,
and the two place comparisons (:data:`COMPARISONS`) are scored on held-out
blocks of visits (``comparison.heldout_scores``, the default ``reml``
penalties) and reduced to gains per cell. CPU only: ``JAX_PLATFORMS`` is
set to ``cpu`` before JAX loads.

Commands:

- ``time``: one fit of one model (default Q-place-content) for one cell on
  the run's day, timed (:func:`one_fit_seconds`); prints the seconds as JSON.
- ``run``: the whole run, written under ``--out-dir`` (:func:`run`).

Example (from the repository root, on a set of idle cores)::

    taskset -c 0-7 python scripts/replay_models/mpfc/run_place_simulation.py \\
        run --out-dir <folder> --seed 0 --n-cells 20
"""

from __future__ import annotations

import os

os.environ["JAX_PLATFORMS"] = "cpu"

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from continuum_swr_replay.analysis.replay_models.mpfc import (
    comparison as mpfc_comparison,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (
    design as mpfc_design,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (
    fit as mpfc_fit,
)
from continuum_swr_replay.analysis.replay_models.mpfc import io as mio
from continuum_swr_replay.analysis.replay_models.mpfc import (
    models as mpfc_models,
)
from continuum_swr_replay.analysis.replay_models.mpfc import rows as mr
from continuum_swr_replay.analysis.replay_models.mpfc import (
    simulation as sim,
)
from continuum_swr_replay.analysis.replay_models.mpfc.validation import (
    synthetic_days as md,
)
from continuum_swr_replay.tables.io import write_table

#: The planted truths: no place effect (the response to every non-local
#: event the same, whatever the arm, the existing ``nonlocal_truth``), an
#: arm-dependent response (``place``) and a response that changes with the
#: share on the current well's arm only (``place_only``).
SCENARIOS: tuple[str, ...] = ("nonlocal_truth", "place", "place_only")

#: The models fitted, on the full base, parents first.
MODELS: tuple[str, ...] = (
    "Q-kinds",
    "Q-content",
    mpfc_models.PLACE,
    mpfc_models.PLACE_CONTENT,
)

#: The two place comparisons on the full base (``comparison.COMPARISONS``).
COMPARISONS: tuple[str, ...] = (
    f"{mpfc_models.PLACE} against Q-kinds",
    f"{mpfc_models.PLACE_CONTENT} against Q-content",
)

#: The synthetic day (``synthetic_days.day_rows``' arguments): two epochs of
#: 80 visits of 2 s at the six wells in turn, six non-local events a visit
#: (480 of each kind), 160,000 rows of 2 ms.
DAY_SHAPE: dict[str, int | float] = {
    "n_visits": 80,
    "visit_s": 2.0,
    "events_per_visit": 6,
}


def synthetic_day(seed: int = 0, n_cells: int = 20) -> mr.DayRows:
    """The run's synthetic day (:data:`DAY_SHAPE`) of ``n_cells`` cells, with
    no spike yet (``simulation.draw_response`` draws them)."""
    return md.day_rows(seed, n_cells=n_cells, **DAY_SHAPE)


def _comparisons() -> list:
    by_name = {c.name: c for c in mpfc_comparison.COMPARISONS}
    return [by_name[name] for name in COMPARISONS]


def one_fit_seconds(
    model: str = mpfc_models.PLACE_CONTENT,
    scenario: str = "place",
    *,
    seed: int = 0,
    n_cells: int = 20,
    nuisance: sim.Nuisance | None = None,
) -> dict:
    """The seconds of one fit of ``model`` for one cell on the run's
    synthetic day (no parent start), and of the steps before it.

    Returns
    -------
    dict
        ``draw_s`` (the day's cells drawn), ``prepare_s``, ``fit_s`` (the
        one cell), ``n_rows``, ``n_columns`` (the design's) and ``status``.
    """
    day = synthetic_day(seed, n_cells)
    clock = time.perf_counter()
    drawn = sim.draw_response(day, scenario, seed=seed, nuisance=nuisance)
    draw_s = time.perf_counter() - clock
    one = mr.DayRows(
        cells=drawn.day.cells.iloc[:1].reset_index(drop=True),
        rows=drawn.day.rows,
        counts=drawn.day.counts[:, :1],
        events=drawn.day.events,
        lead_in=drawn.day.lead_in,
        lead_in_counts=drawn.day.lead_in_counts[:, :1],
        recency_centers=drawn.day.recency_centers,
    )
    clock = time.perf_counter()
    prepared = mpfc_design.prepare_day(one)
    prepare_s = time.perf_counter() - clock
    clock = time.perf_counter()
    fit = mpfc_fit.fit_day(model, prepared)
    fit_s = time.perf_counter() - clock
    return {
        "draw_s": draw_s,
        "prepare_s": prepare_s,
        "fit_s": fit_s,
        "n_rows": int(len(prepared.rows)),
        "n_columns": int(fit.design.n_columns),
        "status": str(fit.status[0]),
    }


def run(
    out_dir: Path,
    *,
    seed: int = 0,
    n_cells: int = 20,
    scenarios: Sequence[str] = SCENARIOS,
    models: Sequence[str] = MODELS,
    nuisance: sim.Nuisance | None = None,
    heldout: bool = True,
) -> dict:
    """The limited run (module docstring), written under ``out_dir``.

    Writes, per scenario ``<s>``: ``<s>/fits/<model>.fit.json`` and its parts
    (``io.save_day_fit``), ``<s>/readings/<model>/<table>.parquet``
    (``io.reading_tables``), ``<s>/truth.parquet`` (``simulation.truth_table``
    over the rows the fits keep), ``<s>/place_shares_left_out.json`` (per
    model with a place-difference term, ``design.place_shares_left_out``), and with
    ``heldout`` ``<s>/heldout_scores.parquet`` and ``<s>/heldout_gains.parquet``
    (the gains of :data:`COMPARISONS` whose two models were fitted); and
    ``seconds.json``, the seconds of each step.

    Returns
    -------
    dict
        The seconds of each step, by scenario.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    day = synthetic_day(seed, n_cells)
    order = [m for m in MODELS if m in models] + [m for m in models if m not in MODELS]
    specs = [mpfc_models.model_of(m) for m in order]
    seconds: dict[str, dict] = {}
    for scenario in scenarios:
        here = out_dir / scenario
        times: dict[str, float] = {}
        clock = time.perf_counter()
        drawn = sim.draw_response(day, scenario, seed=seed, nuisance=nuisance)
        times["draw"] = time.perf_counter() - clock
        prepared = mpfc_design.prepare_day(drawn.day)
        fits: dict[str, mpfc_fit.DayFit] = {}
        left_out = {}
        for name in order:
            parent = mpfc_models.model_of(name).parent
            clock = time.perf_counter()
            fits[name] = mpfc_fit.fit_day(name, prepared, parent=fits.get(parent))
            times[f"fit {name}"] = time.perf_counter() - clock
            mio.save_day_fit(fits[name], here / "fits" / f"{name}.fit.json", prepared)
            for table, frame in mio.reading_tables(
                fits[name], seed=seed, prepared=prepared
            ).items():
                write_table(frame, here / "readings" / name / f"{table}.parquet")
            left = mpfc_design.place_shares_left_out(fits[name].design)
            if left:
                left_out[name] = left
        truth = sim.truth_table(
            drawn.day, drawn.planted, models=list(order), rows=prepared.rows
        )
        write_table(truth.readings, here / "truth.parquet")
        (here / "place_shares_left_out.json").write_text(
            json.dumps(left_out, indent=1, default=str) + "\n"
        )
        if heldout:
            clock = time.perf_counter()
            scores = mpfc_comparison.heldout_scores(drawn.day, specs)
            times["heldout"] = time.perf_counter() - clock
            write_table(scores, here / "heldout_scores.parquet")
            fitted = {s.name for s in specs}
            gains = mpfc_comparison.heldout_gains(
                scores,
                [c for c in _comparisons() if {c.model, c.against} <= fitted],
            )
            write_table(gains, here / "heldout_gains.parquet")
        seconds[scenario] = times
    (out_dir / "seconds.json").write_text(json.dumps(seconds, indent=1) + "\n")
    return seconds


def gains_table(out_dir: Path) -> pd.DataFrame:
    """Every scenario's held-out gains of a finished run, in one table."""
    return pd.concat(
        [
            pd.read_parquet(p).assign(scenario=p.parent.name)
            for p in sorted(Path(out_dir).glob("*/heldout_gains.parquet"))
        ],
        ignore_index=True,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    timed = commands.add_parser("time", help="time one fit of one cell")
    timed.add_argument("--model", default=mpfc_models.PLACE_CONTENT)
    timed.add_argument("--scenario", default="place")
    whole = commands.add_parser("run", help="the whole limited run")
    whole.add_argument("--out-dir", type=Path, required=True)
    whole.add_argument("--no-heldout", action="store_true")
    for sub in (timed, whole):
        sub.add_argument("--seed", type=int, default=0)
        sub.add_argument("--n-cells", type=int, default=20)
    args = parser.parse_args(argv)
    if args.command == "time":
        out = one_fit_seconds(
            args.model, args.scenario, seed=args.seed, n_cells=args.n_cells
        )
    else:
        out = run(
            args.out_dir,
            seed=args.seed,
            n_cells=args.n_cells,
            heldout=not args.no_heldout,
        )
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
