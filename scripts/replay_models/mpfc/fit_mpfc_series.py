#!/usr/bin/env python
"""Fit the models of the mPFC series, and store the fits.

The series is ``mpfc_series.MODELS`` and its variants on the other bases
(``mpfc_series.VARIANTS``): one Poisson model per medial-prefrontal cell per
recording day. The run folder, the plan, the pieces' claims and status, the
response switch, the code state, the manifest and the launcher are the shared
series runner's (``scripts/replay_models/rate/_rate_series_run.py``; the
family ``mpfc``, ``_mpfc_run.py``); this script makes the days and the fits,
and ``read_mpfc_series.py`` the readings.

Commands:

- ``plan``: write the run's ``run.json``: the response, the recording days
  (the epoch register's analyzed epochs of the NWB files with curated
  cortical sorting, ``pfc_sorted_nwb_file_names``, the database read only;
  the days' epochs the register leaves out are listed by reason in
  ``not_analyzed``), the models (default every model of ``MODELS`` and
  ``VARIANTS``, with their terms), the cells (``--cells-per-day N``: N cells
  of each day spread over their firing rates, chosen at the cohort stage with
  ``--cells-seed``; ``--cells <nwb>:<id>,<id>``: the ids given; default every
  cell), the smoothness choice and search (``--choice``: each cell's own,
  the default, or pooled over the day's cells; ``--search``: interleaved,
  the default, or nested; ``--finish``: the exact search after the
  interleaved one, whose answer alone is the default),
  the input tables' hashes, the session cache's and decode frames'
  record, and the code. The run folder is
  ``<data root>/replay_content/models_mpfc_series/<run id>__response-<...>``.
- ``cohort``: per recording day, the day's rows, cells, counts and event sets
  (``mpfc_rows.day_rows`` on the real inputs, ``_mpfc_run.real_day_rows``),
  with each cell's real spikes on the rows and on the lead-in bins (the bins
  within 150 ms before each stretch of rows that the own history reads),
  restricted to the plan's cells (``mpfc_series_io.choose_cells`` or
  ``given_cells``, recorded). With ``simulated:<scenario>:<seed>`` each cell's
  counts are drawn on the real rows and lead-in bins
  (``mpfc_series_simulation.draw_response``) and the planted truth of every
  planned model's readings is stored beside
  (``truth/<animal>__<date>.parquet``, ``.cells.parquet``,
  ``.population.parquet``; ``truth_table`` over the rows the fit keeps).
  Stored as ``cohorts/<animal>__<date>.pkl``: a dict with ``format``
  (``_mpfc_run.COHORT_FORMAT``; a file of another format is refused by every
  stage that reads it), ``day`` (the ``DayRows``, with the real or drawn
  counts on the rows and the lead-in bins, and the matched-count sets drawn
  with the plan's ``seed``, ``mpfc_rows.with_matched_sets``), ``counts`` (``"real"`` or
  ``"drawn"``), ``cell_choice``, ``read`` (the units read) and, for a drawn
  response, ``n_at_max_count``.
- ``fit``: per day and model, ``mpfc_series.fit_day`` over the day's cells,
  the search started from the parent model's stored fit of the same day when
  the plan fits the parent, with the plan's choice and search (a variant's
  parent is in its own chain: ``Q-kinds on B0`` after ``B0``). The piece
  depends on the parent's fit piece (``_mpfc_run.depends_on``): the shared
  worker loop waits while another worker runs the parent, and fails the
  piece, naming the parent, when the parent is not ``ok``. Stored as
  ``fits/<animal>__<date>__<model>.pkl`` (``mpfc_series_io.save_day_fit``:
  the fit without its shared design matrix) and its records as JSON lines
  beside it (without the covariance); the provenance records the parent,
  the search's start and the device's memory limit (``device_bytes_limit``,
  ``responses.device_limit``; None on a CPU).
- ``manifest``, ``clear-claims``: as the shared runner's.

The real response is refused unless ``--allow-real-response`` is given too,
and on a dirty tree.

Usage (from the repository root, with the data root set)::

    python scripts/replay_models/mpfc/fit_mpfc_series.py plan --run-id try1 \\
        --response simulated:nothing:1 --days chimi20200223_.nwb \\
        --cells-per-day 8 --models B0 B1 "Q-kinds on B0"
    python scripts/replay_models/mpfc/fit_mpfc_series.py cohort --run-dir <run>
    python scripts/replay_models/mpfc/fit_mpfc_series.py fit --run-dir <run>
"""

from __future__ import annotations

import argparse
import collections
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from continuum_swr_replay.analysis.regression.responses import (  # noqa: E402
    device_limit,
)
from continuum_swr_replay.analysis.replay_models import (  # noqa: E402
    series_readings as srd,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (  # noqa: E402
    mpfc_rows as mr,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (  # noqa: E402
    mpfc_series as ms,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (  # noqa: E402
    mpfc_series_io as mio,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (  # noqa: E402
    mpfc_series_simulation as sim,
)
from continuum_swr_replay.data_loaders.epoch_register import (  # noqa: E402
    read_register,
)
from continuum_swr_replay.decoding.identifiers import (  # noqa: E402
    nwb_file_name,
    parse_nwb_filename,
)
from continuum_swr_replay.runs.cli import parse_run_id  # noqa: E402
from continuum_swr_replay.runs.fit_provenance import record_inputs  # noqa: E402
from scripts.replay_models.mpfc import _mpfc_run as mrun  # noqa: E402
from scripts.replay_models.rate import _rate_series_run as rs  # noqa: E402

FAMILY = mrun.NAME
#: The stages this script runs.
STAGES = ("cohort", "fit")


# --- The plan -------------------------------------------------------------------------


def _cells_argument(text: str) -> tuple[str, list[int]]:
    """``<nwb file name>:<id>,<id>,...`` (an argparse type)."""
    try:
        nwb, ids = text.rsplit(":", 1)
        return nwb, sorted({int(i) for i in ids.split(",") if i})
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"--cells takes <nwb file name>:<id>,<id>,...: {text!r}"
        ) from error


def plan_parser() -> argparse.ArgumentParser:
    """The options of ``plan``."""
    parser = argparse.ArgumentParser(description="Plan a run of the mPFC series.")
    parser.add_argument("command", choices=["plan"])
    parser.add_argument("--run-id", type=parse_run_id, required=True)
    parser.add_argument(
        "--response",
        type=partial(rs.Response.parse, scenarios=sim.SCENARIOS),
        required=True,
        help=f"'simulated:<scenario>:<seed>' ({rs.FAMILIES[mrun.NAME].response_help}; a "
        f"scenario of {list(sim.SCENARIOS)}) or 'real'.",
    )
    parser.add_argument(rs.ALLOW_REAL, action="store_true")
    parser.add_argument("--animals", nargs="*", default=None, help="Default: all.")
    parser.add_argument(
        "--days", nargs="*", default=None, help="NWB file names (default: all days)."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(ms.ALL_MODELS),
        help="Models of MODELS and VARIANTS (default: all).",
    )
    cells = parser.add_mutually_exclusive_group()
    cells.add_argument(
        "--cells-per-day",
        type=int,
        default=None,
        help="Fit this many cells of each day, spread over their firing rates "
        "(default: every cell).",
    )
    cells.add_argument(
        "--cells",
        type=_cells_argument,
        nargs="+",
        default=None,
        help="Fit only these cells: <nwb file name>:<id>,<id>,... (the days not "
        "named fit every cell).",
    )
    parser.add_argument(
        "--cells-seed", type=int, default=0, help="The seed of --cells-per-day."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Bands, peaks and bootstrap (default: a simulated response's seed, "
        "else 0).",
    )
    parser.add_argument("--n-draws", type=int, default=2000, help="Bootstrap draws.")
    parser.add_argument(
        "--choice",
        choices=(ms.PER_CELL, ms.POOLED),
        default=ms.PER_CELL,
        help="Each cell's own smoothness by its own REML (default), or one per "
        "curve pooled over the day's cells.",
    )
    parser.add_argument(
        "--search",
        choices=(ms.NESTED_SEARCH, ms.INTERLEAVED_SEARCH),
        default=ms.INTERLEAVED_SEARCH,
        help="The smoothness search (default: the interleaved iteration).",
    )
    parser.add_argument(
        "--finish",
        action="store_true",
        help="With the interleaved search: run the exact search from its answer "
        "(default: the interleaved answer alone).",
    )
    parser.add_argument(
        "--nuisance",
        choices=sorted(sim.NUISANCES),
        default="author",
        help="A simulated response's cells: the author's values, or the rate "
        "distribution measured on the real cells.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Default: <data root>/replay_content/models_mpfc_series.",
    )
    return parser


def planned_days(
    sorted_names: Sequence[str],
) -> tuple[list[tuple[str, str, str]], dict[str, list[list[str]]]]:
    """The epoch register's analyzed epochs of the NWB files with cortical
    sorting, as session keys, and those files' other epochs by register
    reason, the reasons in sorted order (the register's split,
    ``_rate_series_run.analyzed_sessions``, of every epoch the register lists
    for those files)."""
    sorted_names = set(sorted_names)
    keys = []
    for nwb, epoch in read_register().index:
        if nwb in sorted_names:
            animal, date = parse_nwb_filename(nwb)
            keys.append((animal, str(date), str(epoch)))
    analyzed, not_analyzed = rs.analyzed_sessions(keys)
    return analyzed, dict(sorted(not_analyzed.items()))


def search_settings(args) -> dict:
    """The plan's settings of the smoothness choice and its search, as
    ``mpfc_series.fit_day`` takes them, and the name of a simulated
    response's nuisance values (``mpfc_series_simulation.NUISANCES``)."""
    return {
        "choice": args.choice,
        "search": args.search,
        "finish": args.finish,
        "nuisance": args.nuisance,
    }


def make_plan(argv: Sequence[str]) -> Path:
    """Write an mPFC series run's plan; returns the run folder."""
    args = plan_parser().parse_args(argv)
    rs.require_response_allowed(args.response, args.allow_real_response)
    table = ms.ALL_MODELS
    unknown = sorted(set(args.models) - set(table))
    if unknown:
        raise SystemExit(f"models not in the mPFC series' table: {unknown}")
    if args.cells_per_day is not None and args.cells_per_day < 1:
        raise SystemExit("--cells-per-day must be at least 1")
    code = rs.code_state()
    if code["dirty"]:
        if args.response.real:
            raise SystemExit(
                "a plan of the real response needs a clean tree: the tree is dirty "
                "(changed files, or untracked files under src/ or scripts/)"
            )
        print("warning: the tree is dirty; the plan records it", file=sys.stderr)
    inputs = mrun.inputs()
    keys, not_analyzed = planned_days(inputs.sorted_nwb_file_names())
    if args.days is not None:
        known = {nwb_file_name(k[0], k[1]) for k in keys}
        missing = sorted(set(args.days) - known)
        if missing:
            raise SystemExit(
                f"days with no analyzed epoch and cortical sorting: {missing}"
            )
        keys = [k for k in keys if nwb_file_name(k[0], k[1]) in set(args.days)]
    if args.animals is not None:
        missing = sorted(set(args.animals) - {k[0] for k in keys})
        if missing:
            raise SystemExit(f"animals with no planned day: {missing}")
        keys = [k for k in keys if k[0] in set(args.animals)]
    planned = {nwb_file_name(k[0], k[1]) for k in keys}
    given = dict(args.cells or [])
    if set(given) - planned:
        raise SystemExit(
            f"--cells names days not planned: {sorted(set(given) - planned)}"
        )
    order = list(table)
    models = sorted(dict.fromkeys(args.models), key=order.index)
    plan = rs.Plan(
        run_id=args.run_id,
        response=args.response.text,
        sessions={
            a: [list(k) for k in keys if k[0] == a]
            for a in sorted({k[0] for k in keys})
        },
        not_analyzed={
            reason: [k for k in left if nwb_file_name(k[0], k[1]) in planned]
            for reason, left in not_analyzed.items()
            if any(nwb_file_name(k[0], k[1]) in planned for k in left)
        },
        kinds=[],
        models=models,
        fit_bys=[],
        settings={
            "cells_per_day": args.cells_per_day,
            "cells": given,
            "cells_seed": args.cells_seed,
            "visit_settings": srd.settings_id(ms.default_settings()),
            "peak_draws": mio.mss.PEAK_DRAWS,
            "likelihood": "poisson",
            **search_settings(args),
        },
        seed=args.seed
        if args.seed is not None
        else (args.response.seed if args.response.simulated else 0),
        n_draws=args.n_draws,
        inputs=record_inputs(inputs.inputs),
        source=inputs.source_of(keys),
        commit=code["commit"],
        code=code,
        created_at=datetime.now(UTC).isoformat(),
        family=FAMILY,
        model_terms={m: list(table[m].terms) for m in models},
    )
    run_dir = rs.run_folder(args.run_id, args.response, args.output_root, FAMILY)
    rs.write_plan(run_dir, plan)
    n_pieces = {
        stage: len(rs.pieces(plan, stage)) for stage in rs.FAMILIES[FAMILY].stages
    }
    print(
        f"run folder: {run_dir}\ndays: {len(mrun.days(plan))} "
        f"({sum(len(k) for k in plan.sessions.values())} epochs; left out of these "
        "days by the epoch register: "
        + ", ".join(f"{r}: {len(k)}" for r, k in plan.not_analyzed.items())
        + f")\nmodels: {len(models)}\npieces per stage: {n_pieces}",
        flush=True,
    )
    return run_dir


# --- The cohort -------------------------------------------------------------------------


def cell_choice(plan: rs.Plan, day, nwb: str) -> mio.CellChoice:
    """The plan's cells of a day (module docstring)."""
    settings = plan.settings
    if nwb in settings["cells"]:
        return mio.given_cells(day, settings["cells"][nwb])
    n = settings["cells_per_day"]
    if n is None:
        n = len(day.cells)
    return mio.choose_cells(day, n, seed=settings["cells_seed"])


def cohort_piece(plan: rs.Plan, piece: rs.Piece, run_dir: Path, args) -> list[Path]:
    """One day's rows, cells, counts and event sets (module docstring)."""
    inputs = mrun.inputs()
    all_keys = [tuple(k) for keys in plan.sessions.values() for k in keys]
    rs.check_inputs(
        plan, SimpleNamespace(inputs=inputs.inputs, source=inputs.source_of(all_keys))
    )
    keys = mrun.day_keys(plan, piece.animal, piece.fit_by)
    nwb = nwb_file_name(piece.animal, piece.fit_by)
    clock = time.perf_counter()
    day, read = inputs.day_rows(keys)
    seconds = {"day_rows": time.perf_counter() - clock}
    choice = cell_choice(plan, day, nwb)
    day = mio.subset_cells(day, choice.cell_ids)
    # the matched-count sets, drawn with the run's seed (the lead, 2026-12-03 16:40 PST)
    day = mr.with_matched_sets(day, plan.seed)
    response = plan.parsed_response
    stored = {"cell_choice": choice.record, "read": read, "counts": "real"}
    outputs = []
    if response.simulated:
        clock = time.perf_counter()
        nuisance = plan.settings.get("nuisance", "author")
        drawn = sim.draw_response(
            day,
            response.scenario,
            seed=response.seed,
            nuisance=sim.NUISANCES[nuisance],
        )
        stored["nuisance"] = nuisance
        seconds["draw"] = time.perf_counter() - clock
        day = drawn.day
        stored |= {"counts": "drawn", "n_at_max_count": drawn.n_at_max_count}
        clock = time.perf_counter()
        # B0's only term, the epochs' baselines, has no reading and no truth
        with_readings = [
            m for m in plan.models if set(ms.model_of(m).terms) != {ms.SESSION_KEY}
        ]
        truth = (
            sim.truth_table(
                day, drawn.planted, models=with_readings, rows=ms.prepare_day(day).rows
            )
            if with_readings
            else sim.TruthTables(pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
        )
        seconds["truth"] = time.perf_counter() - clock
        for part in mrun.TRUTH_PARTS:
            path = mrun.truth_path(run_dir, piece.animal, piece.fit_by, part)
            rs.write_parquet(path, getattr(truth, part), plan)
            rs.provenance(plan, piece, path)
            outputs.append(path)
    path = mrun.cohort_path(run_dir, piece.animal, piece.fit_by)
    clock = time.perf_counter()
    rs.write_pickle(path, {"format": mrun.COHORT_FORMAT, "day": day, **stored})
    seconds["write"] = time.perf_counter() - clock
    rs.provenance(
        plan,
        piece,
        path,
        {
            "n_rows": int(len(day.rows)),
            "n_lead_in": int(len(day.lead_in)),
            "n_cells": int(len(day.cells)),
            "cell_ids": choice.record["cell_ids"],
            "counts": stored["counts"],
            "events": {name: int(len(e)) for name, e in day.events.items()},
            "read": read,
            "seconds": seconds,
        },
    )
    outputs.append(path)
    return outputs


# --- The fit -------------------------------------------------------------------------------


def fit_piece(plan: rs.Plan, piece: rs.Piece, run_dir: Path, args) -> list[Path]:
    """One day's and model's fit over the day's cells (module docstring)."""
    cohort = mrun.cohort_path(run_dir, piece.animal, piece.fit_by)
    rs.require_source(
        run_dir, rs.Piece("cohort", piece.animal, fit_by=piece.fit_by), cohort
    )
    parent_name = mrun.planned_parent(plan, piece.model)
    parent, parent_path = None, None
    if parent_name is not None:
        # the worker loop ran this piece only after its parent's was ok
        # (_mpfc_run.depends_on)
        source = rs.Piece("fit", piece.animal, model=parent_name, fit_by=piece.fit_by)
        parent_path = mrun.fit_path(run_dir, piece.animal, piece.fit_by, parent_name)
        rs.require_source(run_dir, source, parent_path)
        parent = mio.load_day_fit(parent_path)
    prepared = mrun.prepared_day(cohort)
    clock = time.perf_counter()
    fit = ms.fit_day(piece.model, prepared, parent=parent, **mrun.fit_settings(plan))
    seconds = time.perf_counter() - clock
    path = mrun.fit_path(run_dir, piece.animal, piece.fit_by, piece.model)
    mio.save_day_fit(fit, path)
    rs.provenance(
        plan,
        piece,
        path,
        {
            "parent": parent_name,
            "parent_fit": None if parent_path is None else str(parent_path),
            "search": {
                "choice": fit.search.choice,
                "method": fit.search.method,
                "finish": fit.search.finish,
                "start": fit.search.start,
                "n_rounds": fit.search.n_rounds,
                "n_cells_converged": int(fit.search.converged.sum()),
                # fitted cells whose own search did not converge: not kept
                "n_cells_search_not_converged": int(
                    sum(s == ms.SEARCH_NOT_CONVERGED for s in fit.status)
                ),
            },
            "fit_seconds": seconds,
            # the bytes the fitter's chunks are sized to (None on a CPU); the
            # chunk sizes it chose are not on the fit
            "device_bytes_limit": device_limit(),
            "n_cells": int(fit.cell_ids.size),
            "statuses": dict(collections.Counter(fit.status)),
            "cohort": str(cohort),
        },
    )
    return [path]


def main(argv: Sequence[str] | None = None) -> None:
    rs.stage_main(
        argv,
        FAMILY,
        STAGES,
        {"cohort": cohort_piece, "fit": fit_piece},
        description=__doc__.splitlines()[0],
        make_plan=make_plan,
    )


if __name__ == "__main__":
    main()
