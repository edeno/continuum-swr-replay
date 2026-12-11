# One record of the analysis rules in every stored output (2026-12-10)

Decided by the project lead on 2026-12-08 (one record of the rules in every output,
before the rebuild of the tables and runs), with the lead's decisions of 2026-12-10 on
its open points. The code is `analysis/event_definition/analysis_rules.py`.

## Why

The rules that decide which events, stops and time an analysis covers (where a well
visit ends, the turned-around rule, the analysis-only intervals and their run, the
well-visit labels analyzed, the active exclusions, the cap on the time since arrival,
the range of the arrival clock) were recorded in six shapes: a table's `visit_end` and
`analysis_exclusions_run` stamps, a per-epoch run's `subset` text, a session-cache
record's `visit_end`, the intervals run's `settings`, a series header's `visit_rules`,
and the series' field-by-field check. Each new rule needed a writer and a reader in
each place. Now there is one record and one comparison.

## The record

Every stored output keeps one key, `rules`:

```json
{"format": 1,
 "visit_end": "last_nose_poke",
 "visit_end_rules": {"turned_around_distance_cm": 12.0, "turned_around_angle_deg": 90.0,
                     "port_point_min_rewarded_bouts": 5, "port_point_min_any_bouts": 3},
 "intervals_run": null,
 "intervals_rules": null,
 "intervals_files": null,
 "exclusion_reach_s": {"lost_tracking_at_first_poke": 0.0, "noise_n2": 0.3, "...": 0.0},
 "selection": {"visit_contexts": ["in_visit", "spans_visit_end"],
               "active_reasons": ["lost_tracking_at_first_poke", "lost_tracking_moved",
                                  "camera_gap", "time_away", "noise_n2"],
               "kept_in_history": ["time_away"],
               "visit_time_cap_s": 60.0, "arrival_range_s": 60.0}}
```

- Code-level facts: `format` (bumped by hand when a rule's meaning changes and no
  recorded value does), `visit_end` (`session_cache.VISIT_END`), `visit_end_rules`,
  `intervals_run` (`pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN`), `intervals_rules` and
  `intervals_files`.
- `visit_end_rules`: the turned-around rule's constants
  (`visit_rules.VISIT_END_RULE_CONSTANTS`). They act when the session cache is built,
  so each cache entry stores the values it was made with (`session_cache.VISIT_END_RULES`),
  and an output that read entries copies theirs (null when an entry records none: made
  before they were recorded; a text when the entries differ). An output that read no
  entry records the code's.
- `intervals_rules`: the rules the pinned intervals run was made with, copied from its
  manifest (a run id can be reused, so the run is kept by id and by value).
- `intervals_files`: one SHA-256 over each epoch's status and interval file hash in that
  manifest. A run made again under the same id and the same constants can hold other
  intervals (its code or its inputs changed); the tables' labels and the exposure would
  then come from different intervals, so every output made before reads as stale. The
  intervals run's own record has none (its manifest holds the hashes).
- `exclusion_reach_s`: how far each reason's intervals are widened on each side when
  they are read (`analysis_exclusions.REACH_S`). The intervals run stores them
  unwidened, so its own record does not hold it.
- Run-level facts, under `selection`, only in an output that selects: the labels
  analyzed (`analysis.constants.STARTS_IN_WELL_VISIT`), the active analysis exclusions
  (resolved), the cap (`VISIT_TIME_CAP_S`) and the arrival clock's range
  (`ARRIVAL_RANGE_S`), each the paper's default unless a run's settings give another.

`analysis_rules(settings=None, *, selects=True, ...)` builds it, reading every fact when
called. No id is stored.

## Where it is stored

| Output | Where |
|---|---|
| canonical tables | parquet `attrs["rules"]` (`cohort_selection.stamp_table_rules`), no selection |
| per-epoch runs and the measure scripts' manifests | top-level `rules` |
| the analysis-only intervals run | header and manifest `rules` (its own rules, no selection) |
| a series plan (`run.json`) | `rules`, of the plan's settings |
| a series cohort header | `rules` |
| a series fit header | `rules`, its cohort's; `settings` stays (it rebuilds the fit) |

A header that holds both `settings` and `rules.selection` holds the cap, the range and
the active reasons twice: `series_io.check_rules_selection` refuses a header whose two
disagree, for the rate, content and mPFC stores alike.

## The comparison

`rules_staleness(stored, what, *, selects=True, run_settings=None, against=None, ...)`
compares the leaves of two records by their dotted keys, over the union of their keys,
and names every leaf that differs with its stored value, its value now and the constant
it is read from (`RULE_SOURCES`): "the output was made under other rules than the
paper's: visit_end: 'final_beam_break', now 'last_nose_poke' (session_cache.VISIT_END);
rerun it before citing". A missing record reads "the output was made before the rules
were recorded".

- REPORT mode (no `run_settings`): against the paper's defaults. The readers of stored
  outputs (the events summary, the figures, the series readers): a sensitivity run reads
  as stale, its values pending.
- CONTINUE mode (`run_settings`, a run's own settings): a stage of a series run against
  the run's rules.
- `against`: a given record (a fit with its cohort's, a shard with the first shard's).

When the expected record names an intervals run, that run's own record is checked against
the code too (`intervals_run_staleness`).

## Refusals

These raise instead of marking pending: a series stage's input tables and its plan's
`rules` (`series_runner.check_inputs`); a cohort fitted or held out under other rules than
its run's (`series_io.require_current_rules`); a fit read with a cohort of other rules;
table shards of different rules at assembly; and the event-gamma reuse of an older
reference. A plan without `rules` is refused when its run is continued.

Stored outputs made before the record exist on disk (the current tables, the pinned
draft runs, the cache entries without `visit_end_rules`): they read as stale with the
note above, never as an error; the rebuild remakes them.

## What a new rule costs

A code-level constant: one line in `analysis_rules()` and one `RULE_SOURCES` entry. A
run-level setting: also one field of `VisitRateSettings` and one entry of
`SETTING_OF_SELECTION`. No writer or reader changes.

## The guard

`tests/repository/test_rule_record.py`: (a) every module-level upper-case number,
string or tuple of the rule modules is in `RULE_SOURCES` or in the test's list of
constants not recorded, with the reason; (b) changing each `RULE_SOURCES` constant
changes its leaf of the record; (c) every dict literal that records a `session_cache`
also records `rules`; (d) the names this design removed do not come back.
