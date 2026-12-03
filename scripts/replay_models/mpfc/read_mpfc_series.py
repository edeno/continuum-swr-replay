#!/usr/bin/env python
"""Read the stored fits of an mPFC series run: the per-cell readings and the
readings over cells, days and animals, without a new fit.

Commands (each runs the pieces of one stage, as ``fit_mpfc_series.py``):

- ``read``: per recording day and model, from the stored fit, every reading
  of ``mpfc_series_io.reading_tables`` (``readings/<piece>/<table>.parquet``):
  ``cells`` (each cell's status and reason, spikes, search, silent epochs,
  edf), ``penalties`` (each cell's log penalty of each block, how it was
  set, ``at_boundary``, ``in_null_space``, the choice), ``design`` (each term's columns, the
  terms left out), and those the model has of ``kernel_curves``,
  ``kernel_difference_curves``, ``own_history_curves``, ``clock_curves``,
  ``simple_values`` and ``peak_times``; every table with ``why_no_value``. A
  fit piece that is not ``ok`` is refused.
- ``summarize``: the whole run (``summaries/``): every reading table of every
  piece in one table, the readings over cells, days and animals with each
  model beside its variants (``mpfc_series_io.summary_tables``; among them
  ``penalty_states__by_day`` and ``__over_animals``: per curve, the cells
  whose curve is flat and the quartiles of their log penalties), the cells'
  counts by model, day and status (``cell_counts``) and, for a simulated
  response, the readings joined to their planted truth
  (``truth__cells``: each cell's estimate, bands and truth;
  ``truth__population``: each day's mean, SD and share of responding cells
  with the truth over the day's cells; ``truth__responses``: each cell's
  response class and peak with whether it truly responds and its true peak;
  ``mpfc_series_io.cell_truth``, ``population_truth``, ``response_truth``);
  ``errors.json``. It reads every planned ``read`` piece and refuses when one
  is not ok, unless ``--allow-partial``.

Usage::

    python scripts/replay_models/mpfc/read_mpfc_series.py read --run-dir <run>
    python scripts/replay_models/mpfc/read_mpfc_series.py summarize --run-dir <run>
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from continuum_swr_replay.analysis.replay_models.mpfc import (  # noqa: E402
    mpfc_series_io as mio,
)
from continuum_swr_replay.runs.io import write_json  # noqa: E402
from scripts.replay_models.mpfc import _mpfc_run as mrun  # noqa: E402
from scripts.replay_models.rate import _rate_series_run as rs  # noqa: E402

FAMILY = mrun.NAME
STAGES = ("read", "summarize")


def read_piece(plan: rs.Plan, piece: rs.Piece, run_dir: Path, args) -> list[Path]:
    """One day's and model's readings (module docstring)."""
    path = mrun.fit_path(run_dir, piece.animal, piece.fit_by, piece.model)
    rs.require_source(
        run_dir,
        rs.Piece("fit", piece.animal, model=piece.model, fit_by=piece.fit_by),
        path,
    )
    fit = mio.load_day_fit(path)
    folder = Path(run_dir) / "readings" / piece.name
    outputs = []
    tables = mio.reading_tables(
        fit, seed=plan.seed, peak_draws=plan.settings["peak_draws"]
    )
    for name, table in tables.items():
        out = folder / f"{name}.parquet"
        rs.write_parquet(out, table, plan)
        mrun.provenance(plan, piece, out, {"fit": str(path)})
        outputs.append(out)
    return outputs


def truth_of(run_dir: Path, read: Sequence[rs.Piece]) -> dict[str, pd.DataFrame]:
    """The planted truth of the days of the pieces read, by part, from each
    day's cohort piece (which must be ok and unchanged)."""
    parts: dict[str, list] = {part: [] for part in mrun.TRUTH_PARTS}
    for animal, date in sorted({(p.animal, p.fit_by) for p in read}):
        status = rs.require_source(run_dir, rs.Piece("cohort", animal, fit_by=date))
        recorded = {e["path"] for e in status["outputs"]}
        for part in mrun.TRUTH_PARTS:
            path = mrun.truth_path(run_dir, animal, date, part)
            if str(path) not in recorded:
                raise rs.SourceNotReady(f"{path} is not an output of its cohort piece")
            rs.require_source(run_dir, rs.Piece("cohort", animal, fit_by=date), path)
            parts[part].append(rs.without_labels(pd.read_parquet(path)))
    return {
        part: pd.concat(frames, ignore_index=True) for part, frames in parts.items()
    }


def truth_tables(made: dict, truth: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """A simulated run's readings joined to their truth (module docstring)."""
    out = {"truth__cells": mio.cell_truth(made, truth["readings"])}
    days = {
        n: made[n]
        for n in (
            "kernel_curves__by_day",
            "kernel_difference_curves__by_day",
            "responding_share__by_day",
        )
        if n in made
    }
    if days:
        out["truth__population"] = mio.population_truth(days, truth["population"])
    if "responding_cells" in made:
        out["truth__responses"] = mio.response_truth(
            made["responding_cells"], made.get("peak_times"), truth["cells"]
        )
    return out


def cell_counts(cells: pd.DataFrame) -> pd.DataFrame:
    """The cells by model, day and status."""
    keys = ["model", "animal", "session_date", "status"]
    return cells.groupby(keys, sort=True).size().rename("n_cells").reset_index()


def summarize_piece(plan: rs.Plan, piece: rs.Piece, run_dir: Path, args) -> list[Path]:
    """The run's summaries (module docstring)."""
    read, complete = rs.completeness(run_dir, plan, ("read",), args.allow_partial)
    made, errors = mio.summary_tables(
        rs.gathered(run_dir, read), n_draws=plan.n_draws, seed=plan.seed
    )
    if "cells" in made:
        made["cell_counts"] = cell_counts(made["cells"])
    response = plan.parsed_response
    if response.simulated:
        try:
            made.update(truth_tables(made, truth_of(run_dir, read)))
        except Exception as error:  # listed with the others
            errors["truth"] = f"{type(error).__name__}: {error}"
    folder = Path(run_dir) / "summaries"
    outputs = []
    for name, table in made.items():
        path = folder / f"{name}.parquet"
        columns = dict(complete["columns"])
        if response.simulated:
            columns |= {"scenario": response.scenario, "seed": response.seed}
        rs.write_parquet(path, table.assign(**columns), plan)
        mrun.provenance(
            plan,
            piece,
            path,
            {
                "partial": complete["columns"]["partial"],
                "pieces_not_read": complete["pieces_not_read"],
            },
        )
        outputs.append(path)
    write_json(folder / "errors.json", errors, indent=2)
    rs.record_output(folder / "errors.json")
    if errors:
        raise RuntimeError(f"{len(errors)} summaries failed: {sorted(errors)}")
    return outputs


WORK = {"read": read_piece, "summarize": summarize_piece}


def main(argv: Sequence[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else list(argv)
    args = rs.stage_parser(__doc__.splitlines()[0], STAGES).parse_args(argv)
    rs.start_stage(args, FAMILY)
    counts = rs.run_stage(
        args.run_dir,
        args.stage,
        lambda plan, piece: WORK[args.stage](plan, piece, args.run_dir, args),
        only=args.piece,
        overwrite=args.overwrite,
        overwrite_before=args.overwrite_before,
    )
    rs.exit_on_failure(counts)


if __name__ == "__main__":
    main()
