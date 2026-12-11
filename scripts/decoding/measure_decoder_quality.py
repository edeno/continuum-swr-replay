"""Measure each analyzed epoch's decoder quality: Local-state error, state fractions, calibration.

The inputs of the events summary's decoder-validation values, so the summary
reads them without the decode frames. From each analyzed epoch's decode
(read through the SWR source):

- ``sessions.parquet``, one row per epoch:
  ``quality_metrics.session_decoder_quality`` (the Local-state decoding error
  and the decoder state fractions, moving and immobile; the immobile ones over
  the immobile bins inside a well visit, each epoch's visits from the session
  cache, ``behavior.covariates.visit_intervals.well_visit_times``);
- ``calibration.parquet``, one row per epoch and Local-probability bin:
  ``quality_metrics.compute_calibration_curve``.

Each row carries the epoch id and its decode's sha256. The manifest records
the analyses' subset and the session-cache entries the visits were read from.
Written to
``Processed-Data/decoder_quality/`` (or ``--out-dir``) with a
``manifest.json``.

Usage::

    uv run python scripts/decoding/measure_decoder_quality.py --n-workers 8 \\
        [--epochs wilbur20210329_02_r1_HPC] [--out-dir <folder>]
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import pandas as pd

from continuum_swr_replay import session_cache
from continuum_swr_replay.analysis.behavior.covariates.visit_intervals import (
    well_visit_times,
)
from continuum_swr_replay.analysis.decode_quality.quality_metrics import (
    compute_calibration_curve,
    session_decoder_quality,
)
from continuum_swr_replay.analysis.event_definition import analyzed_time
from continuum_swr_replay.analysis.event_definition.analysis_exclusions import (
    active_epoch_exclusions,
)
from continuum_swr_replay.analysis.event_definition.analysis_rules import analysis_rules
from continuum_swr_replay.analysis.event_definition.well_visits import (
    in_analyzed_visit_time,
)
from continuum_swr_replay.data_loaders.epoch_register import analyzed_decode_files
from continuum_swr_replay.decoding.files import (
    data_over_time_suffix,
    epoch_identifier_of,
)
from continuum_swr_replay.paths import DECODER_QUALITY_DIR, processed_data_dir
from continuum_swr_replay.runs.io import requested_analyzed, sha256_file, write_json
from continuum_swr_replay.runs.per_epoch_run import (
    attempt,
    exit_if_failed,
    sort_attempts,
)
from continuum_swr_replay.runs.provenance import described_commit, produced_by
from continuum_swr_replay.session_cache import (
    session_cache_record,
)
from continuum_swr_replay.tables.io import write_parquet_atomically


def measure_epoch(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One epoch's session row and calibration rows, with its id and decode hash.
    The immobile state fractions are over the immobile bins inside a well
    visit (the epoch's visits from the session cache)."""
    sha256 = sha256_file(path)
    dot = analyzed_time.read_verified_dot_with_swr_source(path, sha256)
    identifier = epoch_identifier_of(path, data_over_time_suffix())
    in_visit = in_analyzed_visit_time(
        dot.index.to_numpy(),
        *well_visit_times(identifier, visit_end=session_cache.VISIT_END),
        exclusions=active_epoch_exclusions(identifier),
    )
    epoch = {"epoch_id": identifier, "decode_sha256": sha256}
    return (
        session_decoder_quality(dot, in_visit=in_visit).assign(**epoch),
        compute_calibration_curve(dot).assign(**epoch),
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-workers", type=int, default=1)
    parser.add_argument(
        "--epochs",
        nargs="+",
        help="measure only these epoch ids (a trial; the events summary refuses "
        "an output that lacks an analyzed epoch)",
    )
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args(argv)
    # a requested epoch the register does not analyze is refused first
    requested = requested_analyzed(args.epochs) if args.epochs else None

    paths = analyzed_decode_files(
        processed_data_dir(), data_over_time_suffix(), require_all=True
    )
    if requested is not None:
        wanted = {f"{epoch}{data_over_time_suffix()}" for epoch in requested}
        paths = [path for path in paths if path.name in wanted]
    with ProcessPoolExecutor(max_workers=args.n_workers) as pool:
        attempts = list(pool.map(partial(attempt, measure_epoch), paths))
    measured, failed = sort_attempts(
        [path.name.removesuffix(data_over_time_suffix()) for path in paths], attempts
    )
    measured = [tables for _, tables in measured]
    sessions = pd.concat([s for s, _ in measured], ignore_index=True)
    calibration = pd.concat([c for _, c in measured], ignore_index=True)

    out_dir = args.out_dir or processed_data_dir() / DECODER_QUALITY_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    write_parquet_atomically(sessions, out_dir / "sessions.parquet")
    write_parquet_atomically(calibration, out_dir / "calibration.parquet")
    write_json(
        out_dir / "manifest.json",
        {
            "produced_by": produced_by(__file__),
            "commit": described_commit(),
            "rules": analysis_rules(visits_of=sessions["epoch_id"]),
            "session_cache": session_cache_record(sessions["epoch_id"]),
            "n_epochs": len(sessions),
            "decodes": dict(
                zip(sessions["epoch_id"], sessions["decode_sha256"], strict=True)
            ),
            "local_error": "time bins with Local_prob above 0.5 outside "
            "excluded time; abs(ahead_behind_distance), cm",
            "state_fractions": "mean state probability over bins faster than "
            "(moving) or at or below (immobile) 4 cm/s, outside excluded time; "
            "the immobile bins only those inside a well visit",
            "calibration": "median abs(ahead_behind_distance) per 0.1-wide "
            "Local_prob bin, outside excluded time",
            **({"failed": failed} if failed else {}),
        },
        indent=1,
        final_newline=True,
    )
    print(f"wrote {len(sessions)} epochs to {out_dir}")
    exit_if_failed(failed)


if __name__ == "__main__":
    main()
