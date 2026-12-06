#!/usr/bin/env python
"""Report one inventory comparison run: its counts per session and per animal.

Reads the per-epoch tables ``scripts/detector_comparison/run_inventory_comparison.py`` wrote
for the run's ``ok`` epochs, concatenated, and its ``manifest.json``. Writes
plain tables, one CSV each, to ``<inventory run>/report/`` with a
``report.md`` that captions them. Design:
``docs/design/replay_detection_comparison/03-inventory-comparison.md``
(Reporting).

The tables and their captions are
``analysis/detector_comparison/inventory_report.py``'s. Every table comes per session
(one analyzed epoch, nested in its animal) and per animal. An animal pools its
sessions by summing counts and seconds and takes proportions from those sums,
never by averaging the sessions' proportions. An ``unknown`` membership or label
is counted apart, never as ``unmatched`` or ``non-SWR``.

Every row with a ``memoryless`` or ``memoryless_criteria`` inventory carries
``pending`` = "pending the Phase 2 pilot checks", and every caption says so.
The report states counts only.

Usage:
    python scripts/detector_comparison/report_inventory_comparison.py --run-id <inventory run id>
"""

import argparse
import sys
from pathlib import Path

from continuum_swr_replay.analysis.detector_comparison import inventory_run
from continuum_swr_replay.analysis.detector_comparison.inventory_report import (
    TABLE_CAPTIONS,
    report_tables,
)
from continuum_swr_replay.analysis.detector_comparison.report_inputs import (
    PENDING_SENTENCE,
    read_run,
)
from continuum_swr_replay.data_loaders.epoch_register import (
    analyzed_epoch_ids,
)
from continuum_swr_replay.paths import inventory_comparison_root
from continuum_swr_replay.runs.cli import add_run_id_argument
from continuum_swr_replay.runs.device import default_jax_platforms
from continuum_swr_replay.runs.provenance import produced_by

PRODUCED_BY = produced_by(__file__)


REPORT_DIR = "report"
"""The report's folder inside the inventory run's."""


def write_report(run_dir: Path) -> list[Path]:
    """Write the run's report tables and ``report.md`` to ``run_dir/report/``.

    Returns
    -------
    list of Path
        The tables written.
    """
    manifest, tables = read_run(run_dir, inventory_run.TABLE_DTYPES)
    out = report_tables(manifest, tables)
    run_id = run_dir.name
    outside = len(set(analyzed_epoch_ids()) - set(manifest["epochs"]))
    report_dir = run_dir / REPORT_DIR
    report_dir.mkdir(exist_ok=True)
    table_paths = []
    for name, frame in out.items():
        path = report_dir / f"{name}.csv"
        frame.to_csv(path, index=False, float_format="%.10g")
        table_paths.append(path)

    status = out["epochs"].status.value_counts()
    lines = [
        f"# Inventory comparison report: run {run_id}",
        "",
        f"Written by `{PRODUCED_BY}` from the per-epoch tables of `{run_dir}` "
        f"({status.get('ok', 0)} ok epochs, {status.get('failed', 0)} failed, "
        f"and {outside} analyzed epochs of the epoch register outside the run).",
        "",
        PENDING_SENTENCE,
        "",
        "## Tables",
        "",
    ]
    for name, caption in TABLE_CAPTIONS.items():
        lines += [f"### `{name}.csv` ({len(out[name])} rows)", "", caption, ""]
    (report_dir / "report.md").write_text("\n".join(lines))
    return table_paths


def main(argv: list[str] | None = None) -> None:
    # CPU only: the package imports JAX, which the report never needs
    default_jax_platforms("cpu")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_run_id_argument(
        parser,
        required=True,
        help="The inventory run's folder name, under "
        "replay_detection_comparison/inventory/.",
    )
    args = parser.parse_args(argv)
    run_dir = inventory_comparison_root() / args.run_id
    if not (run_dir / "manifest.json").exists():
        sys.exit(f"No inventory run manifest at {run_dir}.")
    written = write_report(run_dir)
    print(f"{len(written)} tables -> {run_dir / REPORT_DIR}", flush=True)


if __name__ == "__main__":
    main()
