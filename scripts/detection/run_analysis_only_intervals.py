#!/usr/bin/env python
"""Build a run of analysis-only intervals for the analyzed epochs, on CPU.

Per analyzed epoch, ``detection.artifacts.analysis_only_run`` reads its inputs
(read only: the decode frame's head position, the session cache's visits and
track graph, the poke bouts, the raw LED frames or the DeepLabCut position,
the raw epoch's bounds, and the marks)
and writes, under ``<output root>/<run id>/``,
``{epoch_id}_analysis_only_intervals.parquet`` (the intervals where the
tracking, visit and noise rules fire, with their reasons and evidence) and its
record ``{epoch_id}_analysis_only_intervals.json``; ``manifest.json`` is
gathered from the records at the end. One process per NWB file (a day), which
reads its marks once.

An epoch that fails is recorded with its error and the others run; the run
then exits with an error naming them. A rerun under the same run id runs every
epoch asked for again. The run id is the code commit's first 12 characters
(with ``-dirty`` when tracked files have uncommitted changes) unless
``--run-id`` is given.

The tables carry a run's labels, and the analyses select by them, only once it
is pinned (``pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN``).

Usage:
    python scripts/detection/run_analysis_only_intervals.py \\
        --epochs chimi20200214_02_r1_HPC --n-workers 1 --output-root <scratch>
    python scripts/detection/run_analysis_only_intervals.py --n-workers 12
"""

import argparse
from pathlib import Path

from continuum_swr_replay.analysis.detection.artifacts import analysis_only_run
from continuum_swr_replay.data_loaders.epoch_register import read_register
from continuum_swr_replay.paths import analysis_only_intervals_root, repository_root
from continuum_swr_replay.runs.batch import run_lock
from continuum_swr_replay.runs.cli import add_run_id_argument
from continuum_swr_replay.runs.io import requested_analyzed
from continuum_swr_replay.runs.per_epoch_run import exit_if_failed
from continuum_swr_replay.runs.provenance import (
    produced_by,
    provenance_record,
)
from continuum_swr_replay.runs.provenance import run_id as run_id_of


def build_parser() -> argparse.ArgumentParser:
    """The command line; its defaults are read when it is built."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--epochs",
        nargs="+",
        default=None,
        help="Analyzed epoch ids to run (default: every analyzed epoch).",
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=8,
        help="Processes, each running one NWB file (a day) at a time (default 8).",
    )
    add_run_id_argument(
        parser,
        help="The run's folder under --output-root. Defaults to the first 12 "
        "characters of git rev-parse HEAD, with -dirty when tracked files have "
        "uncommitted changes.",
    )
    parser.add_argument(
        "--output-root", type=Path, default=analysis_only_intervals_root()
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    provenance = provenance_record(repository_root())
    run_id = run_id_of(provenance, args.run_id)
    output_dir = args.output_root / run_id
    epochs = requested_analyzed(args.epochs)
    jobs = analysis_only_run.day_jobs(read_register(), epochs)
    header = analysis_only_run.run_header(
        run_id, produced_by(__file__), provenance, visits_of=epochs
    )
    with run_lock(output_dir):
        manifest = analysis_only_run.build_run(output_dir, jobs, header, args.n_workers)
    failed = analysis_only_run.failed_epochs(manifest)
    print(f"{output_dir}: {len(manifest['epochs']) - len(failed)} epochs ok")
    exit_if_failed({epoch_id: manifest["epochs"][epoch_id] for epoch_id in failed})


if __name__ == "__main__":
    main()
