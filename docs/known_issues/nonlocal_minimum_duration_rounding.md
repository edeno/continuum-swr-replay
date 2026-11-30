# Non-local events: the 15 ms minimum was 7 samples, not 8

**Status:** fixed 2026-11-30 (branch `event-minimum-8-samples`), at the full rebuild the
lead decided on 2026-10-18. The stored products are fixed when the rebuild is done.
**Affects:** non-local (state-space) events only, in every epoch.

## What

`get_confident_times` (`analysis/event_definition/nonlocal_event_rule.py`) keeps runs of
non-local probability > 0.8 that last at least `minimum_duration=0.015`. Until the fix,
the run length went through `ripple_detection.core.minimum_sample_count`. That function
rounds halves up, so 15 ms at 500 Hz (7.5 samples) is meant to give 8 samples.

On the decode grid the median time step reads 2.0000935 ms, not 2 ms, because
the timestamps are quantized at a ~1.6e9 s clock. So 0.015 s is 7.49965
samples, which rounded to 7. The function's 1e-6 tolerance is about 300× too
small to absorb this. This held in all 242 analyzed epochs.

So the shortest non-local event was 7 samples: a 12 ms span between first and
last sample, or a 14 ms `native_duration_s`.

## Size

859 of 75,675 state-space events in the Phase 3 inventory (`afeb897d850f`) were
exactly 7 samples: 1.1 % overall, 0.7–1.5 % per animal. On the trial of the fix (10
epochs, two per animal; `.claude/research/2026-11-30-event-minimum-8-samples/`), 71 of
the frames' 7,165 events were removed, all of them 7 samples; no other event changed
its first or last sample.

The SWR and MUA detectors are not changed. Their shortest events are far above their
minimums (shortest: Kay 21 ms, Karlsson 22, Yu 22, Carey 20, MUA 34 ms), and Zugaro has
no minimum. The SWR detectors run on the 1 kHz LFP, where 15 and 20 ms are whole numbers
of samples. The MUA detector (`data_loaders/lfp.get_multiunit_hse`) runs on the 2 ms
position grid with the same `minimum_sample_count`, so its 15 ms minimum also computes
to 7 samples; no MUA event is near it (the shortest in the frames checked is 29
samples), so it changes no event. It is not changed here (another detector's rule).

## Fix

`nonlocal_event_rule.minimum_run_samples` counts the samples in this repository. It
rounds half up, and allows the error of a median step read from timestamps that float64
resolves only to one spacing at the largest time. 15 ms is 8 samples on the 2 ms decode
grid (a 14 ms span from the first to the last sample), on an exact 2 ms grid too, and 3
samples on a 5 ms grid. The upstream package is not changed.

A frame made under the old rule is refused where it is read
(`analyzed_time._frame_epoch`, through `validate_nonlocal_event_minimum_contract`): it
must be made again from its decode.

The change drops the 7-sample events and renumbers the non-local labels, so the
`event_id`s of the later events of an epoch change. It needs, as one set:
- `data_over_time` made again for all epochs from the stored decodes (not a re-decode);
- the atomic event table set (`event_table`, `event_arm_table`, `event_patch_table`,
  `event_sequence_table`, `stop_table`, and the qvals/stop joins);
- the refits that read them;
- the state-space parts of the detector comparison (inventory and event features) and
  every product that records a frame's SHA-256.

The runbook is `.claude/research/2026-11-30-event-minimum-8-samples/RUNBOOK.md`.
