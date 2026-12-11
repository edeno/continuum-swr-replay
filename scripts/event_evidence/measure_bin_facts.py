#!/usr/bin/env python
"""Each decode bin's spikes over every tetrode, whether it is inside a well visit,
and whether SWR detection was observed there.

For every epoch of the non-local restriction run (``score_nonlocal_restriction.py``,
its ``ok`` records): load the epoch's spikes (``state_evidence.terms.load_marks_and_training_mask``,
which reads the lab's database through ``load_data``, read only), check that the
loader's time axis is the decode frame's, and read the epoch's well visits from
the session cache of the table builders only (``behavior.covariates.visit_intervals.well_visit_times``;
an epoch without a current cache entry fails instead of being fetched). Then
write the per-bin facts (``event_evidence.bin_facts.bin_facts``: spikes binned
as the decoder bins them, ``in_well_visit``, and ``swr_observed``, the decode
frame's read through the SWR source). The restriction run's record
counts no spikes (the fold fit's likelihood is the library's, which returns no
count), so nothing here ties the spikes to that run; the window run
(``sum_nonlocal_restriction_windows.py``) ties them to the held-out tetrode
run's, window by window, and their time to the restriction run's per-bin table.
No event table is read, and every bin is kept: the facts are not made
over a subset, so the run records none. CPU only.

Writes, under ``processed_data_dir() / EVENT_BIN_FACTS_DIR``:

- ``{epoch_id}_bin_facts.parquet``: one row per decode bin, ``time`` (s),
  ``n_spikes`` (int32), ``in_well_visit`` and ``swr_observed`` (bool);
- ``{epoch_id}_bin_facts.json``: the epoch's record (bins, spikes, well visits,
  bins and spikes inside them, bins where SWR detection was not observed, the
  digests of the decode frame and the
  restriction run's record; provenance);

and ``manifest.json`` gathered from the records. The inputs record the
session-cache entries the visits were read from
(``session_cache.session_cache_record``, over every epoch of the restriction run),
so the events summary and Figure 2 can tell a run made from other visits.

Usage::

    JAX_PLATFORMS=cpu uv run --frozen python scripts/event_evidence/measure_bin_facts.py \\
        --epochs wilbur20210329_02_r1_HPC
    JAX_PLATFORMS=cpu uv run --frozen python scripts/event_evidence/measure_bin_facts.py \\
        --workers 6
"""

from __future__ import annotations

import argparse
import time as clock
from pathlib import Path

from continuum_swr_replay import session_cache
from continuum_swr_replay.analysis.behavior.covariates.visit_intervals import (
    well_visit_times,
)
from continuum_swr_replay.analysis.event_definition.analysis_exclusions import (
    active_epoch_exclusions,
)
from continuum_swr_replay.analysis.event_definition.analysis_rules import analysis_rules
from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    SWR_OBSERVED_COLUMN,
)
from continuum_swr_replay.analysis.event_definition.swr_source import swr_source_name
from continuum_swr_replay.analysis.event_evidence.bin_facts import bin_facts
from continuum_swr_replay.analysis.event_evidence.per_event_run import (
    add_cpu_arguments,
    add_run_arguments,
    configure_logging,
    cpu_pool,
    epoch_inputs,
    file_input,
    gather,
    run,
    select_epochs,
)
from continuum_swr_replay.data_loaders.epoch_register import analyzed_epoch_ids
from continuum_swr_replay.paths import (
    BIN_FACTS_NAME,
    EVENT_BIN_FACTS_DIR,
    EVENT_NONLOCAL_RESTRICTION_DIR,
    NONLOCAL_RESTRICTION_NAME,
    processed_data_dir,
    repository_root,
)
from continuum_swr_replay.runs.epoch_records import record_path
from continuum_swr_replay.runs.io import (
    json_ready,
    output_path,
)
from continuum_swr_replay.runs.provenance import produced_by, provenance_record
from continuum_swr_replay.session_cache import (
    session_cache_record,
)
from continuum_swr_replay.tables.io import write_table

PRODUCED_BY = produced_by(__file__)


def run_epoch(
    epoch_id: str, data_dir: Path, restriction_dir: Path, output: Path
) -> dict:
    """Measure one epoch, write its table and return its record.

    Raises
    ------
    ValueError
        If the loader's time axis is not the decode's (``epoch_inputs``).
    """
    started = clock.time()
    epoch = epoch_inputs(epoch_id, data_dir, detector=False)
    visits = well_visit_times(epoch_id, visit_end=session_cache.VISIT_END)
    table = bin_facts(
        epoch.time,
        epoch.loaded["spike_times"],
        visits,
        epoch.frame[SWR_OBSERVED_COLUMN].to_numpy(dtype=bool),
        exclusions=active_epoch_exclusions(epoch_id),
    )
    n_spikes = int(table["n_spikes"].sum())
    restriction_record = record_path(
        restriction_dir, epoch_id, NONLOCAL_RESTRICTION_NAME
    )
    write_table(table, output_path(epoch_id, output, BIN_FACTS_NAME))
    inside = table["in_well_visit"].to_numpy()
    return json_ready(
        {
            "status": "ok",
            "n_bins": len(table),
            "n_spikes": n_spikes,
            "n_well_visits": len(visits[0]),
            "n_bins_in_well_visit": int(inside.sum()),
            "n_spikes_in_well_visit": int(table.loc[inside, "n_spikes"].sum()),
            "n_bins_swr_not_observed": int((~table["swr_observed"]).sum()),
            "epoch_inputs": {
                "data_over_time": file_input(epoch.paths.data_over_time),
                "restriction_record": file_input(restriction_record),
            },
            "seconds": round(clock.time() - started, 1),
        }
    )


def main(argv: list[str] | None = None) -> None:
    configure_logging()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_run_arguments(parser)
    add_cpu_arguments(parser, workers=6)
    args = parser.parse_args(argv)

    data_dir = args.data_dir or processed_data_dir()
    output = args.output_dir or data_dir / EVENT_BIN_FACTS_DIR
    restriction_dir = data_dir / EVENT_NONLOCAL_RESTRICTION_DIR
    every_epoch = analyzed_epoch_ids()
    header = {
        "produced_by": PRODUCED_BY,
        "provenance": provenance_record(repository_root()),
        "settings": {
            "binning": "np.digitize(t, time[1:-1]), time[0] <= t <= time[-1]",
            "swr_observed": "the decode frame's swr_observed, read through the "
            "SWR source",
            "swr_source": swr_source_name(),
        },
        "rules": analysis_rules(visits_of=every_epoch),
        "inputs": {"session_cache": session_cache_record(every_epoch)},
    }
    if args.gather:
        gather(output, BIN_FACTS_NAME, header)
        return
    max_workers, pool_options = cpu_pool(args)
    run(
        epochs=select_epochs(args.epochs, args.shards, args.n_shards),
        task=run_epoch,
        task_args=(data_dir, restriction_dir, output),
        output=output,
        name=BIN_FACTS_NAME,
        header=header,
        overwrite=args.overwrite,
        max_workers=max_workers,
        pool_options=pool_options,
    )


if __name__ == "__main__":
    main()
