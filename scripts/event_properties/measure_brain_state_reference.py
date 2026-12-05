"""Measure each epoch's theta, ripple and MUA levels during running and during quiet rest.

The references an event's ``theta_z``, ``ripple_power_z`` and ``mua_rate_z`` are
read against (``analysis.event_properties.brain_state_reference``): is a non-local
event at rest a theta-like event, or a quiet-rest one? Quiet rest is the rest
inside a well visit (the epoch's port experiences, read from the session cache:
``event_tables.prepare_data.well_visit_times``); each row records the quiet-rest
bins kept (``n_rest_bins``) and left out as outside every visit
(``n_rest_bins_outside_visit``), and the manifest records the session-cache
entries the visits were read from (``prepare_data.session_cache_record``). One
row per epoch, for
the ``ok`` epochs of an event features run, from the same decodes (each
decode's sha256 must be the one the run recorded), written to
``Processed-Data/brain_state_reference/reference.parquet`` with a
``manifest.json`` beside it.

Usage::

    uv run python scripts/event_properties/measure_brain_state_reference.py \\
        --event-features-run 30cf1cc432e9 --n-workers 8
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import pandas as pd

from continuum_swr_replay.analysis.detector_comparison import inventory_run
from continuum_swr_replay.analysis.event_definition import analyzed_time
from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    ANALYZED_SUBSET,
)
from continuum_swr_replay.analysis.event_definition.well_visits import in_well_visit
from continuum_swr_replay.analysis.event_properties.brain_state_reference import (
    brain_state_reference,
)
from continuum_swr_replay.analysis.event_tables.prepare_data import (
    session_cache_record,
    well_visit_times,
)
from continuum_swr_replay.paths import (
    BRAIN_STATE_REFERENCE_DIR,
    event_features_root,
    processed_data_dir,
)
from continuum_swr_replay.runs.io import analyzed_run_epochs, read_manifest, write_json
from continuum_swr_replay.runs.provenance import described_commit, produced_by
from continuum_swr_replay.tables.io import write_atomically


def _epoch(job: tuple[str, str]) -> dict[str, Any]:
    identifier, expected_sha256 = job
    dot = analyzed_time.read_verified_dot_with_swr_source(
        inventory_run.decode_path(identifier), expected_sha256
    )
    animal, day, epoch = (dot[c].iloc[0] for c in ("animal", "day", "epoch"))
    in_visit = in_well_visit(dot.index.to_numpy(), *well_visit_times(identifier))
    return {
        "epoch_id": identifier,
        "animal": str(animal),
        "session_date": int(day),
        "epoch": str(epoch),
        "decode_sha256": expected_sha256,
        **brain_state_reference(dot, in_visit),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--event-features-run", required=True)
    parser.add_argument("--n-workers", type=int, default=1)
    args = parser.parse_args(argv)
    run = event_features_root() / args.event_features_run
    manifest = read_manifest(run)
    jobs = [
        (identifier, manifest["epochs"][identifier]["decode"]["sha256"])
        for identifier in analyzed_run_epochs(manifest, str(run))
    ]
    with ProcessPoolExecutor(max_workers=args.n_workers) as pool:
        rows = list(pool.map(_epoch, jobs))
    out_dir = processed_data_dir() / BRAIN_STATE_REFERENCE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    write_atomically(
        out_dir / "reference.parquet", lambda path: table.to_parquet(path, index=False)
    )
    write_json(
        out_dir / "manifest.json",
        {
            "produced_by": produced_by(__file__),
            "commit": described_commit(),
            "event_features_run": args.event_features_run,
            "subset": ANALYZED_SUBSET,
            "session_cache": session_cache_record(table["epoch_id"]),
            "n_epochs": len(table),
            "epochs": table["epoch_id"].tolist(),
            "running": "head_speed above 10 cm/s, outside excluded time",
            "rest": "head_speed below 4 cm/s, in no non-local, SWR or MUA event, "
            "inside a well visit (first poke-in to final poke-out), outside "
            "excluded time",
        },
        indent=1,
        final_newline=True,
    )
    print(f"wrote {len(table)} epochs to {out_dir / 'reference.parquet'}")


if __name__ == "__main__":
    main()
