# Non-local and MUA events: the 15 ms minimum was 7 samples, not 8

**Status:** fixed 2026-11-30 (branch `event-minimum-8-samples`), at the full rebuild the
lead decided on 2026-10-18. The stored products are fixed when the rebuild is done.
**Affects:** non-local (state-space) events and MUA events, in every epoch.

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

Over the 242 stored frames (2026-11-30): 859 of 75,684 non-local labels have 7
samples, and 43 epochs have none.

The SWR detectors are not changed. They run on the 1 kHz LFP, where their minimums
(15 and 20 ms) are whole numbers of samples; Zugaro has no minimum.

**The MUA detector had the same rounding and takes the same count** (the lead,
2026-11-30: "mua should match and go in the same build"). `data_loaders/lfp.get_multiunit_hse`
runs on the 2 ms position grid with the package's count, so its 15 ms minimum was 7
samples. The minimum applies to the run of the z-scored rate at or above its threshold;
the labeled event is then extended to where the rate returns to its mean, so the labels
are much longer (the shortest of the 242 stored frames has 18 samples) and do not show
the rule. With 8 samples, the MUA detector drops 43 of the 3,255 MUA events of the 10
trial epochs (1.3 %; labels of 27 to 96 samples, each with a run above threshold of
exactly 7 samples) and changes no other one
(`.claude/research/2026-11-30-event-minimum-8-samples/out/`).

## Fix

`intervals.minimum_run_samples` counts the samples in this repository. It
rounds half up, and allows the error of a median step read from timestamps that float64
resolves only to one spacing at the largest time. 15 ms is 8 samples on the 2 ms decode
grid (a 14 ms span from the first to the last sample), on an exact 2 ms grid too, and 3
samples on a 5 ms grid. The non-local event rule counts with it, and the MUA
detector is given a duration that the package counts as the same number of samples
(`intervals.minimum_duration_on_grid`). The upstream package is not changed.

A frame made under the old rules is refused where it is read
(`analyzed_time._frame_epoch`): its stamp of the event rules
(`attrs["event_rules"]`, `tables/versions.py:EVENT_RULES_VERSION`) is missing, and a
7-sample non-local label is refused too (`validate_nonlocal_event_minimum_contract`).
It must be made again from its decode.

The change drops the 7-sample events and renumbers the non-local labels. The
`event_id` was a hash of the label, so a kept event took the old id of another
event; it is now a hash of the session and the event's first-sample time
(`tables/event_ids.py:hash_event_id`), so every id changes once, in this rebuild,
and a stored per-event output made before it matches no current id. (The ContFrag
tables, whose ids were made from labels too, were retired on 2026-12-05.) It needs, as
one set:
- `data_over_time` made again for all epochs from the stored decodes (not a re-decode;
  `scripts/decoding/run_decoding_bandit.py` resumes from the stored results and
  rewrites only `data_over_time`);
- the atomic event table set (`event_table`, `event_arm_table`, `event_patch_table`,
  `event_sequence_table`, `stop_table`, and the qvals/stop joins);
- the refits that read them;
- the state-space parts of the detector comparison (inventory and event features) and
  every product that records a frame's SHA-256.

The trial's runbook is `.claude/research/2026-11-30-event-minimum-8-samples/RUNBOOK.md`
(not tracked). Ported to today's code on 2026-12-07 (branch `rebuild-events`).
