#!/usr/bin/env python
"""Held-out spike evidence of Non-Local bouts, split by SWR coupling.

``run_state_evidence.py`` scores each confident decoder-state bout with
held-out tetrodes but does not split the Non-Local bouts by whether they
coincide with an SWR. This runner labels each Non-Local bout of a finished run,
and its matched window, by its full span
(:func:`~continuum_swr_replay.analysis.event_evidence.state_evidence.split_non_local_by_swr`):
"SWR" when some bin of the bout is in an SWR of the decode frame read through
the SWR source (``read_dot_with_swr_source``), else "no SWR". An immobile bout
counts when its first sample is inside a well visit, a running bout wherever it
happens (running is counted wherever it happens: the animal does not run inside
a visit), and its matched window goes with it
(:func:`~continuum_swr_replay.analysis.event_evidence.state_evidence.mark_bouts_in_well_visits`,
each epoch's visits from ``behavior.covariates.visit_intervals.well_visit_times``).
``bout_statistics`` then runs on each subset of those bouts as on any state
(animal-level interval, the paired bout - matched-window difference) over the
primary metrics, their per-held-out-spike versions and MAP_S's distance from the
animal. The matched windows were drawn from all of the epoch's time in the
bout's regime, so some of the kept bouts' matched windows start outside every
visit; the provenance counts them.

Reads every epoch the run's ``manifest.json`` marks ``ok``. Writes, beside the run:

- ``nl_bouts_by_swr.parquet``: the labeled windows, every bout and its matched
  window, with ``starts_in_well_visit``, ``matched_starts_in_well_visit`` and
  ``in_analyzed_subset``;
- ``nl_bouts_by_swr_stats.csv``: the statistics over the immobile bouts that
  start inside a well visit and every running bout (the events summary reads
  it, question 2c.3);
- ``nl_bouts_by_swr.provenance.json``: the commit, the SWR source, the epochs,
  the record of the rules (``analysis_rules.analysis_rules``), the session-cache entries
  the visits were read from (``session_cache.session_cache_record``) and the
  bouts kept and left out per state, SWR label and regime (``bouts``, from
  ``bout_visit_counts``).

Usage::

    uv run python scripts/event_evidence/split_state_evidence_by_swr.py \\
        Processed-Data/_refresh_20261016/state_evidence
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from continuum_swr_replay import session_cache
from continuum_swr_replay.analysis.behavior.covariates.visit_intervals import (
    well_visit_times,
)
from continuum_swr_replay.analysis.event_definition.analysis_exclusions import (
    active_epoch_exclusions,
)
from continuum_swr_replay.analysis.event_definition.analysis_rules import analysis_rules
from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    read_dot_with_swr_source,
)
from continuum_swr_replay.analysis.event_definition.swr_source import swr_source_name
from continuum_swr_replay.analysis.event_evidence.state_evidence import (
    bout_statistics,
    bout_visit_counts,
    mark_bouts_in_well_visits,
    split_non_local_by_swr,
)
from continuum_swr_replay.decoding.files import decode_paths
from continuum_swr_replay.paths import (
    NL_BOUTS_BY_SWR_STEM,
    processed_data_dir,
    repository_root,
)
from continuum_swr_replay.runs.io import (
    analyzed_run_epochs,
    json_ready,
    read_manifest,
    write_json,
)
from continuum_swr_replay.runs.provenance import produced_by, provenance_record
from continuum_swr_replay.session_cache import (
    session_cache_record,
)
from continuum_swr_replay.tables.io import read_table, write_table

PRODUCED_BY = produced_by(__file__)
METRICS = (
    "runcv_nl_anim_mark",
    "runcv_nl_null_mark",
    "runcv_nl_anim_mark_ps",
    "runcv_nl_null_mark_ps",
    "runcv_mapS_dist_cm",
    "runcv_ns_expected",
)


def label_epoch(run_dir: Path, epoch_id: str, decode_dir: Path) -> pd.DataFrame:
    """One epoch's Non-Local windows labeled by SWR and marked by the well visits."""
    windows = read_table(run_dir / "per_epoch" / f"{epoch_id}_windows.parquet")
    frame = read_dot_with_swr_source(decode_paths(epoch_id, decode_dir).data_over_time)
    try:
        labeled = split_non_local_by_swr(windows, frame["SWR_event"].to_numpy() > 0)
        return mark_bouts_in_well_visits(
            labeled,
            frame.index.to_numpy(dtype=float),
            *well_visit_times(epoch_id, visit_end=session_cache.VISIT_END),
            exclusions=active_epoch_exclusions(epoch_id),
        )
    except ValueError as exc:
        raise ValueError(f"{epoch_id}: {exc}") from exc


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="a run_state_evidence.py output")
    args = parser.parse_args(argv)
    run_dir = args.run_dir.resolve()
    decode_dir = processed_data_dir()

    epochs = analyzed_run_epochs(read_manifest(run_dir), str(run_dir))
    windows = pd.concat(
        [label_epoch(run_dir, e, decode_dir) for e in epochs], ignore_index=True
    )
    kept = windows[windows["in_analyzed_subset"]]
    states = sorted(windows["state"].unique())
    stats = bout_statistics(kept, metrics=dict.fromkeys(states, METRICS))
    counts = bout_visit_counts(windows)

    write_table(windows, run_dir / f"{NL_BOUTS_BY_SWR_STEM}.parquet")
    stats.to_csv(run_dir / f"{NL_BOUTS_BY_SWR_STEM}_stats.csv", index=False)
    write_json(
        run_dir / f"{NL_BOUTS_BY_SWR_STEM}.provenance.json",
        {
            "produced_by": PRODUCED_BY,
            "provenance": provenance_record(repository_root()),
            "swr_source": swr_source_name(),
            "decode_dir": str(decode_dir),
            "epochs": epochs,
            "rules": analysis_rules(visits_of=epochs),
            "session_cache": session_cache_record(epochs),
            "bouts": json_ready(counts.to_dict(orient="records")),
        },
        indent=1,
    )
    print(counts.to_string(index=False))
    print(
        f"{len(epochs)} epochs, {len(kept)} of {len(windows)} windows -> "
        f"{run_dir / NL_BOUTS_BY_SWR_STEM}_stats.csv"
    )


if __name__ == "__main__":
    main()
