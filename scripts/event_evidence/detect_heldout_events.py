#!/usr/bin/env python
"""Non-local events detected from held-out data, for Figure 2's panel j.

For each epoch of the restriction run (``score_nonlocal_restriction.py``, the
fold fit; its ``ok`` records): read its per-bin table, the epoch's decode frame
as the decoder saved it, the per-bin facts (``measure_bin_facts.py``) and the
canonical event table; check that the three time axes are one; and apply the
canonical event rule (``heldout_events.labeled_frame`` and
``heldout_events.event_rows``) to the ``full`` model's held-out smoothed
non-local probabilities. Each fold's bins were scored under the decoder fit on
the other folds, so these events are chosen without the decoder having seen
their bins. A trial segment (the run to a well and the whole stay there) longer
than ``regression.folds.MAX_SEGMENT_S`` (30 s) is cut into pieces of at most
30 s that can fall in different folds, so a small share of the events span two
folds: their probability trace and per-bin scores come from two fits, each bin
still scored under a fit that did not see it. Then sum the restriction scores over each event
(``restriction_windows.window_table``),
say which held-out and which canonical events share a bin
(``heldout_events.shared_bin_events``), and sum the epoch's bins by category,
well visit, held-out event window, SWR detection observed, margin from the
scoring mask and place sampling (``restriction_totals.restriction_time_sums``).
CPU only: pandas and numpy, nothing is decoded or refit.

The epoch fails (status ``failed``, with the reason) unless the same rule
applied to the canonical decode's own non-local probabilities gives the decode
frame's canonical labels as read through the SWR source exactly, unless
those labels are the event table's events of the epoch, and unless, for each of
those events, the rule's SWR group is the table's ``is_swr`` and its start
inside a well visit is what ``cohort_selection.select_analyzed_events`` gives.

``--restriction-dir`` reads another restriction run (a trial), ``--bin-facts-dir``
another per-bin facts run, and ``--output-dir`` writes elsewhere; by default
the canonical restriction and per-bin facts runs and
``EVENT_NONLOCAL_RESTRICTION_HELDOUT_EVENTS_DIR``.

Writes, under ``processed_data_dir() / EVENT_NONLOCAL_RESTRICTION_HELDOUT_EVENTS_DIR``:

- ``{epoch_id}_heldout_events.parquet``: one row per held-out event,
  ``epoch_id``, ``animal``, ``heldout_event_id`` (``{epoch_id}:{label}``, unique
  over the cohort), ``label``, ``kind`` (``"event"``), ``group`` (``"SWR"`` or
  ``"no SWR"``, by strict overlap with an SWR of the source),
  ``event_start_s``, ``event_end_s``, ``starts_in_well_visit`` (its first bin is
  inside a well visit, by the per-bin facts), ``shares_bin_with_canonical``
  (a canonical event of the epoch, of any well-visit label, holds one of its
  bins), then the columns of the window table of
  ``sum_nonlocal_restriction_windows.py`` (``s``, ``e``, the bins, the six
  summed scores whole and over the bins outside SWRs, ``n_spikes``, and the
  columns from the per-bin facts, ``restriction_windows.BIN_FACT_COLUMNS``);
- ``{epoch_id}_canonical_events_found.parquet``: one row per canonical event of
  the epoch, ``epoch_id``, ``animal``, ``event_id`` (the event table's),
  ``label``, ``group`` (the table's ``is_swr``) and ``shares_bin_with_heldout``
  (a held-out event, of any well-visit start, holds one of its bins);
- ``{epoch_id}_heldout_time_sums.parquet``: the epoch's bins, spikes and six
  summed scores by ``category``, ``in_well_visit``, ``in_event_window``
  (inside a held-out event of either group, wherever it starts),
  ``swr_observed``, ``beyond_swr_margin_s`` and ``place_sampling_at_least_s``
  (``restriction_totals.TIME_SUM_KEYS``, ``restriction_totals.restriction_time_sums``),
  with ``epoch_id`` and ``animal``;
- ``{epoch_id}_heldout_events.json``: the epoch's record (events by group and
  well visit, events found again, the immobile bins outside every SWR where
  SWR detection was not observed, the time step, the digests of the per-bin
  table, the per-bin facts and the decode frame, provenance);

and ``manifest.json`` gathered from the records. The header records the digests
of the event table and of the restriction and per-bin facts runs' manifests.

Usage::

    uv run --frozen python scripts/event_evidence/detect_heldout_events.py \\
        --epochs wilbur20210329_02_r1_HPC
    uv run --frozen python scripts/event_evidence/detect_heldout_events.py \\
        --workers 8
    uv run --frozen python scripts/event_evidence/detect_heldout_events.py --gather
"""

from __future__ import annotations

import argparse

from continuum_swr_replay.analysis.event_evidence import restriction_totals as rt
from continuum_swr_replay.analysis.event_evidence.heldout_events_epoch import (
    HELDOUT_PROBABILITIES,
    run_epoch,
)
from continuum_swr_replay.analysis.event_evidence.per_event_run import (
    add_bin_facts_dir_argument,
    add_cpu_arguments,
    add_restriction_dir_argument,
    add_run_arguments,
    bin_facts_run_dir,
    configure_logging,
    cpu_pool,
    event_table_path,
    file_input,
    gather,
    restriction_run_dir,
    run,
    run_input,
    select_epochs,
)
from continuum_swr_replay.parameters import DEFAULT_NON_LOCAL_THRESHOLD
from continuum_swr_replay.paths import (
    EVENT_NONLOCAL_RESTRICTION_HELDOUT_EVENTS_DIR,
    HELDOUT_EVENTS_NAME,
    processed_data_dir,
    repository_root,
)
from continuum_swr_replay.runs.provenance import produced_by, provenance_record

PRODUCED_BY = produced_by(__file__)


def main(argv: list[str] | None = None) -> None:
    configure_logging()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_run_arguments(parser)
    add_cpu_arguments(parser, workers=8)
    add_restriction_dir_argument(parser)
    add_bin_facts_dir_argument(parser)
    args = parser.parse_args(argv)

    data_dir = args.data_dir or processed_data_dir()
    output = args.output_dir or data_dir / EVENT_NONLOCAL_RESTRICTION_HELDOUT_EVENTS_DIR
    event_table = event_table_path(data_dir)
    restriction = restriction_run_dir(args, data_dir)
    facts_dir = bin_facts_run_dir(args, data_dir)
    header = {
        "produced_by": PRODUCED_BY,
        "provenance": provenance_record(repository_root()),
        "settings": {
            "probabilities": list(HELDOUT_PROBABILITIES),
            "nonlocal_threshold": DEFAULT_NON_LOCAL_THRESHOLD,
            "time_sum_keys": list(rt.TIME_SUM_KEYS),
            "outside_swr_margins_s": list(rt.OUTSIDE_SWR_MARGINS_S),
            "place_sampling_thresholds_s": list(rt.PLACE_SAMPLING_THRESHOLDS_S),
        },
        "inputs": {
            "event_table": file_input(event_table),
            "nonlocal_restriction": run_input(restriction),
            "bin_facts": run_input(facts_dir),
        },
    }
    if args.gather:
        gather(output, HELDOUT_EVENTS_NAME, header)
        return
    max_workers, pool_options = cpu_pool(args)
    run(
        epochs=select_epochs(args.epochs, args.shards, args.n_shards),
        task=run_epoch,
        task_args=(event_table, data_dir, output, restriction, facts_dir),
        output=output,
        name=HELDOUT_EVENTS_NAME,
        header=header,
        overwrite=args.overwrite,
        max_workers=max_workers,
        pool_options=pool_options,
    )


if __name__ == "__main__":
    main()
