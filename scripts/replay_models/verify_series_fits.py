#!/usr/bin/env python
"""Fully check every stored fit of a finished rate, content or mPFC series run.

A read of a fit (the ``read`` stage, the figures) checks only what needs no
matrix of the data's rows; the full check (the support, the columns left
out and the column sums) runs where the matrix is built anyway, in the
``checks`` and ``heldout`` stages (the lead's decision of 2026-12-07, B).
This command runs the full check on every fit of a run
(``series_runner.verify_fits``: ``fits/`` and ``heldout/*/full_fits/``) and
records per fit that it passed in ``<run folder>/verified_fits.json``, so
that "this run's fits were fully checked" is one recorded fact. It exits
with an error naming the fits that failed.

Usage (from the repository root, with the data root set)::

    python scripts/replay_models/verify_series_fits.py --run-dir <run folder>
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from continuum_swr_replay.analysis.replay_models import families  # noqa: F401
from continuum_swr_replay.analysis.replay_models import series_runner as rs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-dir", type=Path, required=True, help="The run folder.")
    parser.add_argument(
        "--family",
        choices=("rate", "content", "mpfc"),
        default=None,
        help="The series; default the plan's (run.json).",
    )
    args = parser.parse_args(argv)
    record = rs.verify_fits(args.run_dir, args.family)
    failed = sorted(name for name, e in record["fits"].items() if not e["passed"])
    print(
        f"{record['n_passed']} of {record['n_fits']} fits fully checked and passed; "
        f"recorded in {args.run_dir / rs.VERIFIED_FITS}"
    )
    if failed:
        print(f"failed: {failed}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
