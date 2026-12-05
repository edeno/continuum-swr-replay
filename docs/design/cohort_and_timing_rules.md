# Cohort and covariate-timing rules

Three cross-cutting rules that every fit runner enforces, moved out of the
model catalog so that file stays a catalog:

1. **Shared stop cohort** — which stops (and therefore which events) the rate
   and content families are both about.
2. **Covariate causal hygiene** — which covariates may be a forward predictor,
   and which rungs are retained only under an explicitly *descriptive* claim.
3. **Cohort-audit tables** — the `<run>_cohort_audit.csv` schema, its
   mutually-exclusive drop buckets, and its reconciliation invariant.

The rungs themselves, in R notation, are in
[`../models_table.md`](../models_table.md); the covariate definitions are in
[`../covariate_dictionary.md`](../covariate_dictionary.md).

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

## Covariate causal hygiene

Every ladder runner enforces covariate timing at model-build via
`analysis.replay_models.covariate_timing.assert_predictor_timing`; a rung whose
predictor is post-outcome or future-referencing must be **declared
descriptive**, else the run fails.

- **Descriptive rungs** are retained under an explicit *association* /
  *peri-switch alignment* claim, **not** a forward prediction. The allowlists
  are `DESCRIPTIVE_CONTENT_RUNGS` in
  `model_specs.py`, and the catalog enumerates them under "Descriptive rungs".
  A new rung that introduces a leaky covariate but is not on an allowlist fails
  the timing assertion rather than being silently promoted to a predictive
  claim. Two kinds of leak are covered:
  - **Future-referencing.** `periswitch_index_trials` and `is_periswitch_post`
    sign toward the *next* switch, so they can only ever be descriptive.
  - **Post-outcome.** `rpe_postoutcome` and
    `reward_belief_mean_update_l1_all_ports_postoutcome` embed the current
    trial's reward. They were relabeled descriptive here rather than gated.
- **Never-visited encoding.** An unvisited leaf's
  `reward_fraction_candidate_arm_last10_visits` is `0.0` (not NaN), while
  `is_candidate_arm_never_visited` explicitly identifies novelty. The two enter
  together wherever recency/reward history is modeled.
- The stay/leave model `is_stay ~ outcome * content`
  (`scripts/replay_models/choice/run_stay_leave.py`) legitimately uses the post-outcome
  `is_omitted_outcome`: its modeled unit (the stay/leave decision) is
  post-outcome by construction, so the timing gate does not apply.

## Cohort-audit tables

The **primary** fit runners emit a `<run>_cohort_audit.csv` next to their
outputs: **one row per (model, population)** stating who entered the model and
who was dropped, so complete-case filtering is visible rather than implied.
Covered runners: `fit_replay_content_models.py` (content base ladder, common
cohort) and `fit_swr_contrast_content.py` (the `is_swr`-contrast ladders). The
emitter is `analysis.replay_models.cohort_audit`. Counts are in the row's
`grain` (`event` for content). Drops are **mutually exclusive**,
assigned by priority:

`n_drop_qvals_gap` (mechanism B — the stop has no `qvals_table` row, the
unmapped stop tail, and one of this model's own qvals-sourced covariates is NaN
there; decided per row, so a qvals column masked on a stop that does have a row
is not the gap) → `n_drop_own_predictor_missing` (this model's own predictor NaN
otherwise, e.g. an early-session reward-history gap) → `n_drop_nonfinite` (a required
value is present but invalid, such as ±Inf) → `n_drop_zero_response`
(Σcount == 0) → `n_drop_common_cohort_other` (union complete-case: dropped only
for *another* rung's predictor) → `n_excluded_session` (data-level
`min_*`/rank gates).

**Reconciliation invariant (asserted, fail-loud):**
`n_in − Σ n_drop_* == n_modeled`. Convergence/separation counts
(`n_sessions_flagged_*`) and the `|coef| >= 10` quasi-separation counts (the
separate `<run>_term_diagnostics.csv`) are **session/term-level** and excluded
from the reconciliation. `scripts/checks/summarize_cohort_audits.py` stacks every
audit CSV and flags low-retention (`n_modeled/n_in < 0.9`) or biased
(mechanism-A early / mechanism-B qvals-tail) drops.

Also covered: `compare_event_source_models.py` maps its native
`common_cohort.freeze_session_cohort` provenance (the patch and **choice**
blocks) onto the standardized schema via
`records_from_common_cohort_provenance`, writing
`*_comparison_fits_cohort_audit.csv`. **This audit is block-grained, not
per-rung:** every model in a block shares ONE frozen common cohort, so it emits
one row per block with `model` = the block/analysis name (`choice`,
`choice_swr_split`, `patch_hierarchy`, …) rather than duplicating identical
counts per rung. The block's up-front selection — e.g. choice's
valid-replay-stop filter — is *definitional*, so `n_in` is the post-selection
candidate count. The qvals-merging auxiliary runner `fit_swr_power_model.py`
(left join + per-session dropna on qvals-derived predictors →
`n_drop_qvals_gap`) emits its own cohort audit.
