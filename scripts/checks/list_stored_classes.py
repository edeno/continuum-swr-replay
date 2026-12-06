#!/usr/bin/env python
"""List the classes of this package that the model series' stored pickles name.

Scans every ``.pkl`` file under the given run folders (by default the three
pinned runs: ``paths.rate_series_run_dir()``, ``content_series_run_dir()`` and
``mpfc_series_run_dir()``) with ``runs.stored_objects.package_addresses``,
which reads the pickles' opcodes and loads nothing. Prints each address with
the number of files that name it; ``--output`` writes the runs and the
addresses as JSON, the list ``tests/runs/test_stored_addresses.py`` checks
(``tests/runs/data/stored_addresses.json``).

Usage:
    python scripts/checks/list_stored_classes.py
    python scripts/checks/list_stored_classes.py --output tests/runs/data/stored_addresses.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from continuum_swr_replay import paths
from continuum_swr_replay.runs.stored_objects import package_addresses


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "run_dirs",
        nargs="*",
        type=Path,
        help="the run folders to scan (default: the three pinned series runs)",
    )
    parser.add_argument(
        "--output", type=Path, help="write the runs and the addresses as JSON"
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="processes that scan (default: 4)"
    )
    args = parser.parse_args(argv)
    run_dirs = args.run_dirs or [
        paths.rate_series_run_dir(),
        paths.content_series_run_dir(),
        paths.mpfc_series_run_dir(),
    ]
    files = sorted(file for run in run_dirs for file in Path(run).rglob("*.pkl"))
    if not files:
        parser.exit(1, f"no .pkl file under {', '.join(map(str, run_dirs))}\n")
    with ProcessPoolExecutor(
        args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        counts = Counter(
            address
            for found in pool.map(package_addresses, files, chunksize=4)
            for address in found
        )
    print(f"{len(files)} files, {len(counts)} addresses")
    for (module, name), count in sorted(counts.items()):
        print(f"{count:6d}  {module}.{name}")
    if args.output:
        record = {
            "runs": [f"{Path(run).parent.name}/{Path(run).name}" for run in run_dirs],
            "n_files": len(files),
            "addresses": [list(address) for address in sorted(counts)],
        }
        args.output.write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
