"""The analyzed-time and event substrate every table reads.

One rule decides which time is analyzed and which events are kept, and these
modules hold it, below the detection, decode-quality, event-evidence,
event-property, detector-comparison, behavior, event-table, replay-model
and PFC analyses that use it:

- ``swr_source``: the paper's one SWR source, the Kay inventory read with
  its run ids, the artifact mask and the source's name.
- ``analyzed_time``: excluded time and the read point that applies the
  analyzed-time rule to a decode frame (``with_swr_source``,
  ``artifact_event_drops``).
- ``eligibility``: excluded time and which events lie wholly outside it.
- ``immobility``: the whole-event speed rule and labeled event intervals.
- ``nonlocal_event_rule``: the non-local event rule
  (``detect_nonlocal_events``) and SWR-overlap classification.
- ``classified_table``: the canonical per-non-local-event table
  (``build_classified_nonlocal_event_table``).
- ``epoch_normalizers``: an epoch's run-speed baseline, recomputed outside
  the artifact mask at the read point.
- ``artifact_masks``: the artifact padding table and the artifact mask.
- ``artifact_intervals``: the artifact detector's per-epoch cores file and
  run manifest.
- ``decode_masks``: which time the HPC decode trains on and treats as missing,
  from the paper's SWR source and artifact mask.
- ``well_visits``: which times lie inside a well visit (``in_well_visit``).
- ``cohort_selection``: the well-visit selection (the events and stops that
  start inside a well visit), why a stored output is stale for it, and the
  stop-interval masks.
- ``no_spike_periods``: the event rule applied to the No-Spike state.

The package imports only the foundation modules, ``analysis.constants`` and
itself (``tests/repository/test_import_layering.py``). Submodules are imported by
name; nothing is re-exported here.
"""
