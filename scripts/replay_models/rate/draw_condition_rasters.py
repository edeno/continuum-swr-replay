#!/usr/bin/env python
"""Draw the event rasters by condition of a rate series run: working views for
the lab, not paper figures.

Reads the run's stored cohort rows of the two rate kinds, animal by animal
(``series_runner.read_cohort``, as the ``rates`` stage of
``read_rate_series.py`` reads them), makes the tables of
``rate.condition_rasters`` and draws twelve pages
(``visualization/condition_raster_pages.py``): the rate over the visit, by the
reward of this visit and of the previous one, by the well's expected reward
(thirds of each animal's visits), by reward and expected reward (halves), by
the uncertainty about the well (thirds), over the session (quarters of each
session's visits), after a rule change, after and before a move to another
patch, at each well, and after a past event of each kind. Each raster shows a
seeded sample of visits (``--per-animal`` of each animal, ``--seed``); the
rates under them are from every visit. Nothing is modeled, and no reported
value is made.

Writes into ``--output-dir`` (default: the run's ``views/condition_rasters/``):
``raster_<page>.png`` and ``.pdf`` for each page, ``condition_rasters.pdf``
(every page), ``tables/<table>.parquet`` (the tables the pages are drawn
from, ``condition_rasters.TABLES``) and ``manifest.json``: what was read
(``figure_utilities.figure_record``), the record of the rules of the run's
cohorts (``rules``) and why the run is stale (``run_staleness``,
``series_run_reader.series_run_staleness``; null when it is not). A stale run
is drawn and its reason recorded and logged, as the readers of a series run
keep a stale run's values and mark them.

Usage::

    python scripts/replay_models/rate/draw_condition_rasters.py
    python scripts/replay_models/rate/draw_condition_rasters.py \\
        --run-dir <run folder> --output-dir <folder>
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from continuum_swr_replay import paths
from continuum_swr_replay.analysis.event_definition.analysis_rules import RULES
from continuum_swr_replay.analysis.replay_models import families  # noqa: F401
from continuum_swr_replay.analysis.replay_models import series_runner as rs
from continuum_swr_replay.analysis.replay_models.rate import condition_rasters as cr
from continuum_swr_replay.analysis.replay_models.series_run_reader import (
    series_run_staleness,
)
from continuum_swr_replay.runs import series_pieces as sp
from continuum_swr_replay.runs.io import write_json
from continuum_swr_replay.tables.io import write_parquet_atomically
from continuum_swr_replay.visualization import condition_raster_pages as crp
from continuum_swr_replay.visualization import figure_utilities

#: The pages' folder in a run's folder.
VIEWS = Path("views") / "condition_rasters"
#: The name of the views' record and of the file of every page.
NAME = "condition_rasters"


def _save(fig: Figure, name: str, output_dir: Path, combined: PdfPages) -> None:
    for extension in ("png", "pdf"):
        fig.savefig(output_dir / f"raster_{name}.{extension}")
    combined.savefig(fig)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)  # the PDF's font subsets
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="The rate series run (default: pinned_runs.RATE_SERIES_RUN).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=f"Where the pages go (default: the run's {VIEWS}/).",
    )
    parser.add_argument("--per-animal", type=int, default=cr.PER_ANIMAL)
    parser.add_argument("--seed", type=int, default=cr.SEED)
    args = parser.parse_args(argv)

    run_dir = args.run_dir if args.run_dir is not None else paths.rate_series_run_dir()
    output_dir = args.output_dir if args.output_dir is not None else run_dir / VIEWS
    plan = rs.read_plan(run_dir, "rate")
    staleness = series_run_staleness(run_dir)
    if staleness is not None:
        logging.warning("the run is stale: %s", staleness)

    parts, inputs, rules = [], [sp.plan_path(run_dir)], []
    for animal in plan.animals:
        cohorts = {}
        for kind in rs.RATE_KINDS:
            cohorts[kind] = rs.read_cohort(plan, run_dir, animal, kind)["cohort"]
            inputs.append(sp.cohort_path(run_dir, animal, kind))
            rules.append(cohorts[kind].rules)
        parts.append(cr.animal_tables(cohorts["swr"], cohorts["no_swr"]))
        logging.info("read %s", animal)
    if any(r != rules[0] for r in rules):
        raise SystemExit(f"{run_dir}: the cohorts record different rules")
    tables = cr.join_animals(parts)

    # the commit is read before any file is written
    record = figure_utilities.figure_record(
        NAME,
        __file__,
        inputs,
        details={
            "rate_series_run": run_dir.name,
            "per_animal": args.per_animal,
            "seed": args.seed,
        },
    )
    (output_dir / "tables").mkdir(parents=True, exist_ok=True)
    for name in cr.TABLES:
        write_parquet_atomically(
            tables[name], output_dir / "tables" / f"{name}.parquet"
        )
    draw = {"per_animal": args.per_animal, "seed": args.seed}
    with crp.page_style(), PdfPages(output_dir / f"{NAME}.pdf") as combined:
        for page in cr.condition_pages(tables["visits"]):
            _save(crp.draw_page(tables, page, **draw), page.name, output_dir, combined)
        _save(
            crp.draw_after_event_page(tables, **draw),
            "after_event",
            output_dir,
            combined,
        )
    write_json(
        output_dir / "manifest.json",
        {**record, RULES: rules[0], "run_staleness": staleness},
        indent=2,
        final_newline=True,
    )
    logging.info("wrote %s", output_dir)


if __name__ == "__main__":
    main()
