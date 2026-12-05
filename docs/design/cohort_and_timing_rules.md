# Cohort rules

**Since 2026-12-05 this page holds only the shared stop cohort.** The rule
(`cohort_selection.select_stop_cohort` and `select_event_cohort`) is read today
by the older mPFC code; the rate and content series select their events and
bins with `select_visit_context` instead (see `docs/development.md`, "One
well-visit label, one selection"). The page's other two sections went: the
covariate timing rule is described, for the code that stays, in
[../rate_series.md](../rate_series.md) ("Covariate timing"), and the
cohort-audit tables were made by the model ladders retired on 2026-12-05
([../history/2026-12-retired-model-families.md](../history/2026-12-retired-model-families.md)).
The section below was written for those ladders, and its runner names are
theirs; the rule itself is unchanged.

## Shared stop cohort

**The rule.** Every rate and content runner selects its population through one
function, `analysis.event_definition.cohort_selection.select_stop_cohort` (stop grain) or
its sibling `select_event_cohort` (event grain), on the canonical
`occupancy_state` column:

| cohort | stop-grain predicate | event-grain predicate | artifacts |
| --- | --- | --- | --- |
| `at_well` (canonical, default) | `occupancy_state in {"at_well", "mixed"}` — *well-anchored* | `occupancy_state == "at_well"` | the unsuffixed names |
| `in_transit` | `occupancy_state == "in_transit"` | `occupancy_state == "in_transit"` | `_intransit` |
| `all_stops` | no occupancy restriction | no occupancy restriction | `_allstops` |

**The two grains need different predicates to mean the same thing.**
`occupancy_state` is not the same statement about a stop as about an event. A
stop is labeled `mixed` whenever its sampled states differ; an event is
`at_well` only when its whole window is at one well. Measured on 2026-09-12 on
the 218-session canonical tables of that date (no script re-derives the counts
in this section), 14,845 of the 107,400 canonical stops were `mixed`, and they
held **18,274 of the 59,699 content events (30.6%)**; today's stop table has
<!--v:behavior.stops_mixed-->16,061<!--/v--> `mixed` stops of
<!--v:behavior.stops_total-->120,320<!--/v-->. So a naive stop-grain `occupancy_state == "at_well"` filter
would make the rate and content cohorts **cross** rather than nest.

In that measurement, those `mixed` stops were at-well bouts. Of the 14,743 (99.3%) that
have a last-well arrival at all, **every one** begins *after* it — median
0.73 s after, p10 0.22 s (the other 102 begin before the session's first
arrival, so they have no clock, not a late one). Their nearest-well distance
over the bout has median 0 cm at both ends and mean 0.28 cm, and is exactly 0
throughout for 81.6% of them, against a 5.2 cm median for `in_transit` stops.
And **96.8%** of their events (18,274 of 18,883) are themselves event-grain
`at_well`. Their first settling samples simply read as in-transit. The
stop-grain predicate is therefore *well-anchored* — a bout that begins after
arriving at a well and sits at it.

**The counts** (measured 2026-09-12 on the canonical tables of that date, schema
`v5_dio_poke_trials`; today's stop table holds
<!--v:behavior.stops_total-->120,320<!--/v--> stops, of which
<!--v:behavior.stops_well_anchored-->93,560<!--/v--> are well-anchored):

- stop table: **107,400** stops → **84,069 well-anchored** (69,224 `at_well` +
  14,845 `mixed`), 22,850 `in_transit`, 481 `unknown`.
- arm event table: **65,913** events → **59,699 at-well** (90.6%).

What reached the rate fits of that date (the old rate models, retired on
2026-11-29) from those 84,069: Family A modeled
**84,064** stops on `R0` (5 dropped for a missing own predictor), Family B
**83,549** over **6,777,953** bins (the same 5, plus 515 with no arrival clock,
which the arrival rungs put into the frozen union). Counts from
`models_per_stop_rate/all_models_cohort_audit.csv` and
`models_per_bin_rate/per_bin_rate_cohort_audit.csv`; the three cohorts are placed
side by side in
[`2026-09-12-rate-cohort-atwell.md`](../../.claude/docs/reviews/2026-09-12-rate-cohort-atwell.md).

**Nesting, and its residual.** Every event in the content cohort lies in a stop
in the rate cohort. The converse does not hold exactly: in the 2026-09-12
measurement, 609 events sat in well-anchored stops without being event-grain `at_well` (446 `in_transit`, 144
`mixed`, 19 `unknown`) — **1.0%** of the 60,308 events those stops hold. So
`content ⊂ rate` holds up to that residual, which is in the rate cohort and not
the content one by design.

**How it is applied.** The stay/leave runner (`run_stay_leave.py`) exposes it as
`--stop-cohort` (the old rate runners did too), applied to the stop
table **before** the `--max-per-animal` smoke subset and **before** the
common-cohort freeze, logged with its counts, written onto every fitted row as
`stop_cohort`, and recorded in the provenance sidecar's `extra`. The two
content runners (`fit_replay_content_models.py`,
`fit_swr_contrast_content.py`) apply the event-grain `at_well` rule
unconditionally — the content ladders are only defined there, since every
location-derived predictor (`is_current_arm` and everything built from it) is
undefined off a well.

`model_comparison.METADATA_COLUMNS` carries `stop_cohort`, so an at-well rung
compared against an all-stops rung is NaN'd with a reason rather than
differenced. That guard is soft on legacy artifacts: fits written before the
flag existed carry no `stop_cohort` at all, and `compare_nested_models`
deliberately treats a missing value as *unknown*, not *different*, so the
`n_stops` / `n_bins` row-count guard is the backstop for those until the
refits land.

Stage 6
(`replay_models/choice/run_stay_leave.py`) applies `select_stop_cohort` at the stop grain before
its per-stop summary, and Stage 5B (`replay_models/choice/run_retrospective_alignment.py`) takes its
at-well membership from `select_event_cohort` at the event grain (keeping its
finite-`occupancy_well_arm` conjunct). Both carry `--stop-cohort`; only
Stage 6 offers `all_stops`.

**Why at-well is the shared cohort.** The rate ladders used to fit every
immobility stop while the content ladders fit only at-well events, so "non-SWR
replay is not reward-gated" (a rate claim) and every content claim about
non-SWR replay were statements about different populations. And the difference
is not neutral: measured on 2026-09-12 on the tables of that date (no script
re-derives it), in-transit stops held **7.0%** of the corpus's immobility time
(9,093 s of 129,997 s) but **11.9%** of the non-SWR non-local onsets (4,690 of
39,510) and only **3.3%** of the SWR-coupled ones (859 of 26,403). Per second
of immobility that is **1.79x** the well-anchored non-SWR onset rate (0.516 vs
0.288 Hz) and **0.45x** the well-anchored SWR-coupled rate (0.094 vs 0.212 Hz).
Pooling those stops into the rate family and not the content family therefore
moves exactly the SWR-vs-non-SWR contrast the two families are compared on.

The all-stops fits remain available as a sensitivity bundle under `_allstops`,
and in-transit stops may be fit as their own bundle under `_intransit`, but an
in-transit population is never pooled with a well-anchored one. The in-transit
population is thin: 50 of the 218 sessions of September 2026 had any (a dated
count, not computed by a summary).

The restriction is not balanced across the SWR contrast (in the same 2026-09-12
measurement, 3.3% of SWR events were off-well against 13.0% of non-SWR events) — expected, since SWR events
concentrate at wells — so the cohort belongs in Methods.

