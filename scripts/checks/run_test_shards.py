#!/usr/bin/env python
"""Run the test files in parallel shards, one pytest process and one log each.

The files are split over the shards by their time in the last run's JUnit
files in the log folder (``shard_<i>.xml``), a file the last run did not time
by its size, the longest first, each to the shard with the least so far. The
failures of every shard are printed at the end. Extra arguments after ``--``
go to every pytest process.

Usage::

    python scripts/checks/run_test_shards.py --shards 8 --log-dir /tmp/shards \\
        tests/analysis/replay_models -- -m "not real_data"
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

#: Every shard's options: quiet, a summary line per failure, no cache folder.
PYTEST = ("-q", "-rfE", "-p", "no:cacheprovider")


def split_files(weights: dict[str, float], n_shards: int) -> list[list[str]]:
    """The files in `n_shards` lists of near-equal total weight: the heaviest
    file first, each to the lightest shard (ties to the lower index); each
    shard's files sorted."""
    shards: list[list[str]] = [[] for _ in range(n_shards)]
    totals = [0.0] * n_shards
    for name in sorted(weights, key=lambda f: (-weights[f], f)):
        i = totals.index(min(totals))
        shards[i].append(name)
        totals[i] += weights[name]
    return [sorted(s) for s in shards]


def last_times(log_dir: Path) -> dict[str, float]:
    """Each test file's time in the JUnit files of the last run."""
    times: dict[str, float] = defaultdict(float)
    for xml in log_dir.glob("shard_*.xml"):
        for case in ET.parse(xml).iter("testcase"):
            parts = (case.get("classname") or "").split(".")
            files = (
                Path(*parts[:end]).with_suffix(".py")
                for end in range(len(parts), 0, -1)
            )
            found = next((f for f in files if f.is_file()), None)
            if found is not None:
                times[str(found)] += float(case.get("time", 0))
    return times


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cut = argv.index("--") if "--" in argv else len(argv)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="*", default=["tests"])
    parser.add_argument("--shards", type=int, default=8)
    parser.add_argument("--log-dir", type=Path, required=True)
    args = parser.parse_args(argv[:cut])
    paths = map(Path, args.paths)
    files = {
        str(f) for p in paths for f in ([p] if p.is_file() else p.rglob("test_*.py"))
    }
    args.log_dir.mkdir(parents=True, exist_ok=True)
    times = last_times(args.log_dir)
    for old in args.log_dir.glob("shard_*.*"):
        old.unlink()
    weights = {f: times.get(f, Path(f).stat().st_size / 1e4) for f in files}
    runs = []
    for i, shard in enumerate(s for s in split_files(weights, args.shards) if s):
        log = args.log_dir / f"shard_{i}.log"
        command = [sys.executable, "-m", "pytest", *PYTEST, *argv[cut + 1 :], *shard]
        command.append(f"--junitxml={log.with_suffix('.xml')}")
        with log.open("w") as out:
            runs.append((log, subprocess.Popen(command, stdout=out, stderr=out)))
    codes = [process.wait() for _, process in runs]
    for (log, _), code in zip(runs, codes, strict=True):
        lines = log.read_text().splitlines()
        print(f"{log.name}: exit {code}; {lines[-1] if lines else 'no output'}")
        print(
            *(f"  {x}" for x in lines if x.startswith(("FAILED ", "ERROR "))), sep="\n"
        )
    return int(any(code not in (0, 5) for code in codes))


if __name__ == "__main__":
    sys.exit(main())
