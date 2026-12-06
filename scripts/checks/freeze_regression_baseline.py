#!/usr/bin/env python
"""Freeze the current canonical tables as a read-only baseline.

The frozen copy is the reference a later refactor is diffed against: any change
that is supposed to preserve results must regenerate to a byte-identical copy of
this baseline (see ``compare_to_golden_baseline.py``). The tables are copied
verbatim and a ``manifest.json`` records each table's sha256 and row count, so
the freeze itself is auditable. (Until 2026-12-05 it also froze the model
directories of the older behavior model families, retired then:
``docs/history/2026-12-retired-model-families.md``.)

Usage:
    uv run python scripts/checks/freeze_regression_baseline.py                 # default label
    uv run python scripts/checks/freeze_regression_baseline.py --label v5      # explicit label
"""

from __future__ import annotations

import argparse
import logging
import shutil
from collections.abc import Sequence
from pathlib import Path

import pyarrow.parquet as pq

from continuum_swr_replay.paths import (
    CANONICAL_TABLE_BASENAMES,
    replay_content_dir,
    table_path,
)
from continuum_swr_replay.runs.io import sha256_file, write_json

logger = logging.getLogger(__name__)


def freeze(label: str) -> Path:
    rc = replay_content_dir()
    out = rc / f"_golden_baseline_{label}"
    if out.exists():
        raise FileExistsError(f"{out} already exists; refusing to overwrite a baseline")
    out.mkdir(parents=True)
    manifest: dict[str, object] = {"tables": {}}

    for name in CANONICAL_TABLE_BASENAMES:
        src = table_path(name, rc)
        if not src.exists():
            raise FileNotFoundError(f"canonical table missing: {src}")
        dst = out / f"{name}.parquet"
        shutil.copy2(src, dst)
        # Row count from the parquet footer -- no whole-file column load.
        n_rows = pq.read_metadata(dst).num_rows
        manifest["tables"][name] = {"sha256": sha256_file(dst), "n_rows": n_rows}
        logger.info("froze %s (%d rows)", name, n_rows)

    write_json(out / "manifest.json", manifest, indent=2, sort_keys=True)
    # Make the baseline read-only so a stray regeneration cannot overwrite it.
    for path in out.rglob("*"):
        if path.is_file():
            path.chmod(0o444)
    logger.info("baseline frozen -> %s", out)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="v5", help="baseline label (dir suffix)")
    args = parser.parse_args(argv)
    freeze(args.label)


if __name__ == "__main__":
    main()
