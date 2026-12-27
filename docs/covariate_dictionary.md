# Covariate dictionary — canonical definitions

Single source of truth for how each behavioral covariate of the canonical tables is
defined, and which model reads it. The models that read these covariates are the
rate series (`rate.models.MODELS`, [rate_series.md](rate_series.md)) and the content
series (`content.models.MODELS`, [content_series.md](content_series.md)); the mPFC
series' terms are in [mpfc_series.md](mpfc_series.md). A covariate that no model
reads is marked "not used by a model now; kept in the table". Agreed decisions D1–D5 (2026-06-29) are
recorded at the end.

The covariate definitions live in the `analysis/behavior/covariates/` package: `clocks.py`
owns arrival/outcome timing, `context.py` owns time-local trial and location
labels, the `history/` subpackage owns reward, visit, switch, and local
leaky-Q history (`reward_history.py`, `visit_recency.py`, `value_block.py`,
`value_uncertainty.py`, `diagnostics.py`, over a shared `_common.py`),
and `candidate_arm.py` is the single implementation of
the nine-arm predictor block. `definitions.py` provides the machine-readable
scientific catalog (units, grain, clock, support, missingness, and producer),
while `analysis/event_tables/table_contracts.py` (one level above the `covariates/`
package) validates complete candidate sets, response conservation, and
all-or-none leaf support at producer/reducer boundaries. The
package `__init__.py` is the stable public import surface. The candidate-arm
value block (`reward_fraction_candidate_arm_last10_visits`,
`task_reward_probability_candidate_arm`, and
`reward_belief_mean_candidate_arm_preoutcome`) is emitted by the event
builders from the canonical per-stop qvals artifact. The local leaky-Q
comparison uses the fixed α documented below.

## A. Entry-rule contract (forced by estimator type)

A covariate that is constant across arms within an event **cancels** in a
conditional/multinomial model, so it cannot be a main effect there. Hence:

| estimator | series | scalar covariates (reward / value / switch) | arm- or patch-relative covariates |
|---|---|---|---|
| **absolute** | the rate series | **main effects** | — |
| **conditional (content)** | the content series (over the arms) | only through a role of the arm (the current arm, the other leaves) | **main effects** |

"Parallel" therefore means **same construct, same window and units**, entered in
the form each estimator allows — *not* literally the same regressor everywhere. This
makes coefficients **admissible and same-construct**, not numerically interchangeable:
an absolute-rate main effect (log rate ratio) and a conditional-content interaction
(arm-relative log-odds) are different estimands — **interpret within an estimator
class**, compare *direction/consistency* across classes, not raw magnitudes.

## B. Canonical constructs

### 1. Reward memory
Named by **scope + window** so the same word never hides a different definition.

| canonical name | definition | window (N=10) | scope | units | enters |
|---|---|---|---|---|---|
| `known_reward_outcome_lag_{1..10}` | outcome of the j-th most recent port experience whose outcome was observable by the query time; experience 0 enters only when its outcome was physically observed | 10 known outcomes, per-lag | all-port | binary | not used by a model now; kept in the table (the rate series' reward-history curve, `s(log(lag), by = R_past)`, builds its own lags of the visits' outcomes, `series_form.PAST_OUTCOME_COLUMNS`) |
| `reward_fraction_last10_known_trials` | rewarded fraction of the last 10 outcome-known port experiences; experience 0 enters only when its outcome was physically observed | 10 known outcomes | all-port | fraction | not used by a model now; kept in the table |
| `reward_history_rcos_{0,1,2}` | the known-outcome lag vector projected onto three log-spaced raised-cosine bumps: `Σ_j B[k,j]·lag_j / Σ_j B[k,j]`, summed over the lags whose outcome is known at the query time, so each feature is a bump-weighted reward *fraction*. Bump 0 weights lags 1–7 (1.00, 0.79, 0.54, …) — the **immediate** component; bump 1 spans all ten lags and peaks at lag 3; bump 2 spans lags 2–10 and peaks at lag 10. A bump with no known lag in its support is `0.0` and flagged by `reward_history_incomplete`. Producer: `covariates.history.reward_history_basis_features`, evaluated at bout start. | 10 known outcomes, log-spaced smoothing | all-port | weighted reward fraction in [0, 1] | not used by a model now; kept in the table (the stop table) |
| `reward_history_incomplete` | 1 when fewer than two outcomes are known at the query time — the slowest bump then has no finite lag in its support and all three features are zero-filled — else 0. Flagged stops form an unbroken prefix of each epoch (1.296 % of stops, 1.576 % of events). | epoch prefix | all-port | binary indicator | not used by a model now; kept in the table |
| `reward_fraction_candidate_arm_last10_visits` | rewarded fraction of the last 10 **visits to that candidate arm**; an unvisited leaf is encoded `0.0`, while `is_candidate_arm_never_visited` separates novelty from an observed zero. Trunk arms are structurally `0.0`; rows before any known port outcome are NaN. | 10 arm-visits | candidate arm | fraction | not used by a model now; kept in the table (the content series' arm-history curve, `s(log(k), by = R_arm)`, reads the outcomes of the arm's own last ten visits instead) |

The candidate-arm fraction uses a **10-visit** window. The all-port fraction
uses the last 10 outcome-known port experiences. The persisted column names
retain “trial” for artifact continuity, but their canonical source is an
explicit experience stream: starting-port occupancy first, then one destination
per complete physical poke-to-poke movement. Epoch boundaries do not establish
occupancy and enter neither visit nor reward history. No synthetic movement
trial, visit, or outcome is inserted. Trunk arms keep the structural `0.0`;
never-visited leaf arms are `0.0` plus
`is_candidate_arm_never_visited = 1`.

### 2. Value — both nominal and experienced

| canonical name | definition | scope | source | enters |
|---|---|---|---|---|
| `task_reward_probability_chosen_arm` | nominal contingency p(reward) of the realized destination arm; defined once that choice is known | scalar | `qvals_table` (DataJoint) | not used by a model now; kept in the table |
| `task_reward_probability_patch_mean_gap_best_vs_second` | nominal **patch**-level best-minus-second-best: the gap between the highest and second-highest patch mean p(reward). Always >= 0; a global scalar per trial, entered as a main effect only (never `× is_current_patch`) | scalar | `qvals_table` (nominal schedule) | not used by a model now; kept in the table |
| `task_reward_probability_candidate_arm` | nominal contingency p(reward) of each candidate arm | candidate arm | `qvals_table` | not used by a model now; kept in the table |
| `reward_belief_mean_chosen_arm_preoutcome` | Beta-model reward-probability belief selected at the realized destination arm; the belief state itself precedes the outcome, but selecting this scalar requires the choice to be known | scalar | behavior model (`qvals_table`, `beta_stable_withleaf`) | the rate series' `value`, `rew:value` and `s(value)` (`rate.models.MODELS`; its variance, `reward_belief_variance_chosen_arm_preoutcome`, is `uncert`) |
| `reward_belief_mean_candidate_arm_preoutcome` | Beta-model reward-probability belief mean for each candidate arm | candidate arm | behavior model (`beta_stable_withleaf`) | the content series' `value_arm` and `s(value_arm)` (`content.models.MODELS`; its variance, `reward_belief_variance_candidate_arm_preoutcome`, is `uncert_arm` and `uncert_visited_arm`) |
| `leaky_q_value_diff` | pre-update leaky-Q best-minus-second **margin** at the most recently arrived physical movement destination (α=0.3); every earlier observed port outcome updates the state | scalar | `canonical_port_value_history` | not used by a model now; kept in the table |

Migration note: the two event-arm value columns were renamed 2026-08-21 to
`task_reward_probability_candidate_arm` and
`reward_belief_mean_candidate_arm_preoutcome` (old spellings and the full rename
table: [design/2026-08-21-covariate-naming-scheme.md](design/2026-08-21-covariate-naming-scheme.md));
the formerly deferred `nominal_reward_prob` field was removed. The model's native per-port values are
adapted to `reward_belief_mean_port_{0..5}`, and the chosen value is exposed as
`reward_belief_mean_chosen_arm_preoutcome`. **`leaky_q_value_diff` is NOT this** — it is a different local
construct (one pre-update best-minus-second margin per arrived movement destination, α=0.3,
computed from the complete starting-port-plus-destinations experience stream in `covariates/history/`, persisted on stop rows,
and then broadcast to events by `stop_id`). **`rpe_postoutcome` is the model RPE everywhere**
(`reward − reward_belief_mean_chosen_arm_preoutcome`,
from `qvals_table.parquet`; see [behavior_model_covariates.md](behavior_model_covariates.md));
no model reads it now, and the visit covariates refuse it as post-outcome
(`replay_models/visit_covariates.py`).

### 3. Exploration — canonical continuous + retained binary comparison

| canonical name | definition | window | units | enters |
|---|---|---|---|---|
| `patch_switch_fraction_last5_completed_trips` | rolling mean of patch change over the last (up to) 5 completed trips, including the most recently completed trip | 5 completed trips | fraction | not used by a model now; kept in the table (the series' patch-switch curves read `visits_since_patch_entry`, made from the port experiences) |
| `did_last_completed_trip_switch_patch` | the most recently completed trip changed patch | 1 completed trip | binary | behavioral metadata and dedicated switch-cohort selector; **retired as a fitted predictor** because it is often constant within a session cohort |
| `omission_streak` | leading consecutive omissions in `known_reward_outcome_lag_1, known_reward_outcome_lag_2, …`, stopping at the first reward; a NaN truncates the count and unresolved lag 1 yields NaN | up to 10 known outcomes | count | not used by a model now; kept in the table |
| `wsls_deviation` | 0 on win-stay or lose-shift, 1 on win-shift or lose-stay. Reads `completed_trial_reward` (the trip's *realized* outcome, ungated) paired with `is_stay`. `NaN` where no trip has completed, the outcome was not observed, or the outbound choice is unresolved | 1 completed trial | binary | **descriptive only** — embeds the eventual choice, so future-referencing however the outcome is clocked |

(D4 (2026-06-29) kept both; **superseded 2026-08-21**:
`patch_switch_fraction_last5_completed_trips` (renamed 2026-08-21; see the
[naming scheme](design/2026-08-21-covariate-naming-scheme.md)) remains the
canonical graded covariate, but `is_after_switch` is retired as a fitted
predictor — see the row above.)

### 4. Spatial / role — already consistent, no change

**Two spatial constructs.** `occupancy_well_arm` is a *task state*: which well
the animal is visiting, derived
from trip intervals, and **NaN during a trip** — the destination is never named
before arrival, which is what makes it safe as a predictor.
`modal_observed_track_segment_id` is a *position*: the modal track segment the
tracking falls on, always defined,
trunks included. They disagree on 46 of 59,374 at-well events (0.077%), where
the animal is still inside its well-visit interval but a mean 48.4 cm from the
well. Neither is a fallback for the other; a cohort needing occupancy off-well
must state which construct it means.

**Per-event windows.** The event-window-derived task-state fields
(`occupancy_well_arm`, `current_patch`, `is_stay`, `prev_arm`/`next_arm`/
`last_rewarded_arm`, `is_rewarded_outcome`) are computed over the event's own
window, not joined from the stop, so they are not a single stop-level value.

**Scope and support traps, measured 2026-08-19.** Five covariates whose names promise
more than the data delivers:

- **`is_periswitch_post = 0` does not mean "no switch yet".** It means the
  *nearest* switch is ahead rather than behind (`periswitch_index_trials < 0`).
  Of the 35.1% of trials
  labeled 0, **94.75% already had a switch earlier in the session**. It is a
  nearest-neighbor tie-break, not a causal ordering flag.
- **`periswitch_index_trials` is signed and clipped.** 35.1% of trials are negative
  (counting down to a *future* switch) and **26.9% sit exactly on the ±20 clip**, so a
  linear slope is fit partly on a saturation plateau.
- **`candidate_arm_distance_rank` is ranked over all nine arms**, so over the other
  leaves alone (the current arm and the trunks dropped) only ranks **{2, 6, 8}**
  remain. In that set the 2→6 step spans **108 cm** of real distance and the 6→8 step
  spans **1.3 cm**: do not read a slope on it as a distance gradient. No model reads
  it now.
- **A "stop" is an immobility bout, not a well visit.** Median **0.33 s**, 73.5% under
  1 s, and only 22.7% contain any event.
- **`patch_count_hard` includes the patch's trunk**, and trunk arms carry **24.1%** of
  all decoded MAP bins — so every patch-level coefficient is partly about corridor
  representation.

**Per-SD support: leaf-only is SHIPPED.** The candidate-arm belief mean, task
probability, reward fraction, and belief variance are standardized from leaf rows
only — structural-zero trunks cannot shrink the unit of a leaf-defined value or
uncertainty effect. This is materialized: as of the 2026-08-21 leaf-support
regeneration (re-promoted with the 2026-08-25 initial-port-experience corpus),
`standardization_reference.json` carries `"support": "leaf_arms"` on all four
columns and every persisted `_z` reproduces exactly under the **leaf** moments
(e.g. `reward_belief_variance_candidate_arm_preoutcome` std = 0.021175 = leaf SD,
n_reference_rows = 390120 = the leaf-row count). **Every shipped `_z`, and every
coefficient quoted per 1 SD from one, is already on the leaf-support unit — do not
apply any nine-arm→leaf conversion.** (Historical note: before 2026-08-21 the
persisted `_z` used all-nine-arm moments; coefficients quoted from that era read
~2.09× / ~1.62× / ~1.17× / ~1.02× larger for the four columns above,
respectively, and must be divided by those ratios to compare to a current
leaf-support coefficient. The current tables need no such conversion.) The raw
SWR × candidate-arm belief-mean interaction stays on probability units, so it
still must not be compared numerically to a standardized uncertainty coefficient
without an explicit SD conversion.

**`relative_value_switch_minus_stay_preoutcome` (ΔV) is Switch − Stay**, confirmed against the
manuscript (`references/Spatial_bandit_manuscript_v3.2_biorxiv_figs.pdf`, Methods): Stay is
the *upcoming* port within the patch, Switch is the greater of the two alternative patches'
mean port values, and the difference is taken *"without accounting for the cost of Switching
or other biases"*. The shipped column equals Switch − Stay exactly on all 102,975 rows
carrying a finite value (r = 1.000000); 102,975 counts *stop rows*, not distinct trials.
Use the `_mu` variant, not `_Qstem`: the latter is on the decision-value scale and is
negative on 99.90% of rows (99 positive, max +0.755) because it carries the stay bonus.
ΔV is ~ −(the current arm's stay value): r = −0.952 with
`stay_value_preoutcome`, −0.890 with
`reward_belief_mean_chosen_arm_preoutcome`, with near-identical SD
(0.158). A positive
`relative_value_switch_minus_stay_preoutcome_z_x_is_current_arm` coefficient
therefore means content sharpens onto the
current arm when that arm's value is **low**. Earlier labels called it "Stay-vs-Switch",
which inverts the reading; corrected 2026-08-19.

**`in_transit` does not mean "moving".** It labels the trip interval. The
modeled cohort is speed-gated immobility throughout, and off-well events have
a median speed of 1.35 cm/s — they are animals standing still partway through a
trip. The series leave them out because they do not start inside a well visit
(`cohort_selection.select_analyzed_events`), not because of motion; the well-visit
construct is undefined there (so `is_current_arm` and everything derived from it
is NaN).


`is_current_arm`, `is_current_patch`, `is_prev_arm`, `is_prev_patch`,
`is_last_rewarded_noncurrent_arm` / `is_last_rewarded_noncurrent_patch`
(disjoint support), `is_candidate_arm_{0..7}`, and
`candidate_arm_distance_rank`. Definitions are unchanged. The content series
places the arms by their role (the current arm, the previous arm and the other
leaves: its `role` term, from `occupancy_well_arm` and `prev_arm`); the other
indicators of this list are not used by a model now and are kept in the tables.

The two noncurrent last-rewarded indicators fire on 6.1% (arm) and 2.9%
(patch) of events. They are also **omission-only by construction**, which the name does not convey:
a rewarded stop leaves the last-rewarded arm equal to the current arm, so the
residual is identically zero there. Measured: 0.0% firing on rewarded at-well
events, 67.4% on omission ones, and 100% of firing events are omissions. Read
any coefficient as "within omission stops", and note that the ~10% omission
rate — not the location-cohort rule — is the ceiling on their support.

### 5. Time / event history — rate-only

The visit clocks (§F.5) and the event history are terms of the rate model only
(`analysis/replay_models/rate/models.py`; [rate_series.md](rate_series.md));
conditional models access within-stop time only through an explicit current-arm
interaction when a within-stop content effect is tested.

## C. The covariates the series read

| covariate | rate series (`rate.models.MODELS`) | content series (`content.models.MODELS`) |
|---|---|---|
| `reward_belief_mean_chosen_arm_preoutcome` | `value`, `rew:value`, `s(value)` | — |
| `reward_belief_variance_chosen_arm_preoutcome` | `uncert` | — |
| `reward_belief_mean_candidate_arm_preoutcome` | — | `value_arm`, `s(value_arm)` |
| `reward_belief_variance_candidate_arm_preoutcome` | — | `uncert_arm`, `uncert_visited_arm` |
| `visit_recency_trials`, `is_candidate_arm_never_visited` | — | `s(log(since_visit), by = visited:oth)` |
| `occupancy_well_arm`, `prev_arm` | — | `role` |
| `trials_since_block_change` | `s(since_rule_change)` | `s(since_rule_change, by = cur)` |

Two per-visit covariates are made in `visit_covariates.py` and are in no table of this page:
`trials_since_previous_visit_to_well` (with `well_visited_before`), the trials since the visited well's visit
before the present one, counted as `visit_recency_trials` counts the other arms' (the content series' current
arm has the same count, from the same function); and `relative_value_next_choice_preoutcome`, the larger of the
other two patches' mean beliefs less the belief about the other well of the visited patch, for the animal's next
choice. It is not `relative_value_switch_minus_stay_preoutcome`, which is that of the choice that brought the
animal to the well.

The series' other terms (the visit clocks, the visit's outcome, the reward and
visit history of the last ten visits, the patch switch, the well) are made from
the port experiences and the visit time bins (§F.5), in
`analysis/replay_models/series_form.py`, `visit_design.py` and
`visit_covariates.py`. Every other covariate on this page is not used by a model
now and is kept in the table.

## D. Decisions of record (2026-06-29)

- **D1** — recent-reward window standardized to **N = 10** in each construct's
  natural unit: `reward_fraction_last10_known_trials` (10 known outcomes) and
  `reward_fraction_candidate_arm_last10_visits`
  (10 visits, per-arm). Per-arm window changes 5→10. **Caveat:** "10" is not the same
  *real-time* span (a single arm is visited far less often than trials elapse) — it is
  10 in each construct's own unit, not 10 in time.
- **D2** — add candidate-arm nominal value
  `task_reward_probability_candidate_arm` to content and retain it
  for an explicit choice sensitivity — by
  **replacing the formerly-deferred `nominal_reward_prob` column** (renamed and now
  populated), not a new parallel column.
- **D3** — add the chosen/candidate-arm Beta reward-belief mean from qvals,
  not a local leaky-Q learner, as canonical,
  and **keep `leaky_q_value_diff`** (the completed-trial pre-update margin, a
  different local construct) as a *reported comparison*. (Revised from "drop":
  the two are different
  algorithms, and the margin is deliberately kept in the MU dissociation table.)
- **D4** — exploration canonical =
  `patch_switch_fraction_last5_completed_trips`.
  `did_last_completed_trip_switch_patch` is retired as a fitted predictor
  (rank deficiency) and kept only as metadata/cohort selector.
- **D5** — adopt the **entry-rule contract** (§A) as the standing rule.

## E. Notes / non-goals

- Coefficients remain comparable **only within an estimator class**; across classes
  (absolute vs conditional) the same construct is read as a rate ratio vs an
  arm-relative log-odds — interpret accordingly.
- The Q-learner α is fit per animal (not shared), so `q_*` is the animal's own
  learning timescale; report the per-animal α range.
- Everything stays **correlational**; this dictionary harmonizes *definitions*, not
  causal status.
- The full SpatialBanditTask **behavioral-model** latent variables (Beta-Bernoulli
  value, ΔV / Stay / Switch, value updates, Beta variance, beta belief entropy) live
  in a separate per-stop table; see
  [`behavior_model_covariates.md`](behavior_model_covariates.md).
- The models that read these covariates: the rate series' table
  ([`rate_series.md`](rate_series.md)) and the content series' ([`content_series.md`](content_series.md)); §C.

## F. Temporal causality (pre- vs post-outcome) — leakage audit

Each stop-level covariate is broadcast to the non-local events within that stop.
A covariate is safe iff its value is determined by information available **before**
the event it predicts. Classification of the covariates of the tables:

| covariate | class | available before event? |
|---|---|---|
| `task_reward_probability_candidate_arm`, `task_reward_probability_patch_mean_gap_best_vs_second`, `trials_since_block_change` | nominal schedule | yes — fixed by the block, known at trial start |
| `task_reward_probability_chosen_arm`, `reward_belief_mean_chosen_arm_preoutcome` | chosen-arm-selected schedule/belief | **only after the destination choice is known** (`Availability.POST_CHOICE`) |
| candidate-arm reward-belief means, `relative_value_switch_minus_stay_preoutcome`, and reward-belief variance | model, **pre-outcome** belief (row *t* = belief entering trial *t*) | yes |
| destination/visit recency, `did_last_completed_trip_switch_patch`, `patch_switch_fraction_last5_completed_trips` | **arrival clock** | yes — destination and inbound patch change become known at goal arrival |
| reward lags/rates/counts, last-rewarded well | **outcome clock** | yes — advance at first pump onset (reward) or at the latest possible pump latency after arrival, capped at the collapsed task visit's final poke-out (omission) |
| `reward_belief_differential_entropy_leaf_mean_preoutcome` | mean per-leaf Beta differential entropy | yes (pre-outcome posterior) |
| `rpe_postoutcome`, `reward_belief_mean_update_l1_all_ports_postoutcome` | model, **post-outcome** (uses the current trial's realized reward) | **only if the event follows reward delivery** |
| `is_rewarded_outcome` (omission derived as `1 - reward`) | most recently arrived trip's outcome | finite **only after** that outcome is observable; otherwise NaN |
| `is_stay`, `wsls_deviation` | eventual outbound choice | no — future-referencing; descriptive use only |
| `completed_trial_reward` | completed physical trip's realized outcome, **ungated** | no — post-outcome; exists only so `wsls_deviation` can name the outcome the animal just experienced |

**Arrival is not the outcome boundary.** Canonical trials therefore carry two
clocks. `destination_first_poke_in_time` controls destination, visit, and
inbound-switch history.
Consecutive same-port re-pokes are one task experience, matching Comrie: arrival
is its first poke-in and departure is its final poke-out. This task-port context
is deliberately broader than literal photogate engagement during each bout.
`outcome_known_time` is the first pump onset for a rewarded trial. For
an omission it is destination arrival + `OMISSION_KNOWN_LATENCY_SEC` (0.30 s),
capped at the destination task visit's **final** poke-out. A later same-port
physical re-poke does not create a new task experience. A delayed pump anywhere
inside that whole visit is credited to the same experience, matching Comrie's
visit parser; therefore a transient beam release cannot establish an omission.
The 0.30-s latency exceeds every observed rewarded-visit pump latency and does
not otherwise condition the boundary on the animal's dwell duration. Between
arrival and that boundary, arrival-derived fields are populated while all
current reward-bearing fields remain NaN. Older/manual trial frames without a
physical outcome column use `end_time` for both outcomes: conservative for
rewards, but never anticipatory.

Experience 0 is the recorded origin poke preceding the first complete movement.
A recorded pump gives it an exact reward-on clock; a physical poke without a
pump supplies an observed omission at the same operational feedback boundary
used for destination visits. An epoch boundary supplies neither occupancy nor
outcome. Likewise, movement after the final physical poke is not a completed
trial. This prevents left- or right-censored epoch fragments from being
manufactured as visits or omissions.

Outcome-bearing fields remain in `POST_OUTCOME` in `covariate_timing.py` because
their finite values semantically encode the realized current outcome. A model
may use them only with a physical `outcome_known_time` gate
(`retrospective=True`). Future-referencing
outbound-choice fields (`is_stay`, `wsls_deviation`, `next_*`) cannot be repaired
by this gate and require explicitly descriptive use.

**The previously recorded
"0.0 % of events occur before the reward pump" measurement predates the unified
speed gating and the event-location work and must be re-derived** before it is
cited again — the immobility/event-window definition it warned about has since
changed. Re-check this exposure whenever that definition changes.

### F.0 Whose knowledge? Scheduled is not the same as known

Timing-safety answers "was this value determined before the response?" It does
not answer "could the animal have been representing it?" Three classes, and the
distinction matters for what a coefficient licenses you to claim:

| class | covariates | a coefficient means |
| --- | --- | --- |
| **experienced** | current/previous arm indicators, distance, stop time, known reward lags, omission streak, reward count/fraction, last-rewarded arm, completed-trip switch, visit recency, novelty | content covaries with something the animal directly underwent |
| **inferred** (model belief) | candidate/chosen-arm reward-belief means and variance, Beta differential entropy, relative value, local leaky-Q margin, RPE, and belief updates | content covaries with a *hypothesized* internal state, conditional on the belief model being right |
| **scheduled** (experimenter-only) | candidate/current-arm task reward probability, `task_reward_probability_patch_mean_gap_best_vs_second`, `trials_since_block_change` | content covaries with the **programmed contingency** |

The third row is the one that gets over-claimed. The animal never observes a
block boundary or a nominal p(reward); it only ever holds a noisy estimate. A
coefficient on `trials_since_block_change` is informative *insofar as the
animal has learned the schedule* — it is not evidence that the animal
represents trials-since-block-change. Report these as schedule effects, and if
the claim is about representation, use the inferred-belief covariates instead.

(Timing itself is fine in all three: `trials_since_block_change` is a
backward `cumcount` within a block, unlike `periswitch_index_trials`, which is
signed toward the nearest switch — including future ones — and is therefore
future-referencing.)

### F.1 Two clocks can coexist in one design row

The candidate-arm reward-belief mean/variance and task-probability block is
fixed on the qvals row entering the trial. The reward-history block
(`reward_count_candidate_arm_last10_known_trials`,
`reward_fraction_candidate_arm_last10_visits`, and
`known_reward_outcome_lag_{j}` — with the `reward_history_rcos_*` basis built
from that lag vector) advances on
the outcome clock. On **83.9 % of events** (54,537 / 65,020 matched) the event starts after its
trial's `outcome_known_time`, and 54,451 of those trials were rewarded — so
within a single design row the two blocks summarize history through
**different endpoints, differing by the just-received reward**.

> **That 83.9 % must be re-derived.** It was measured against the *previous*
> omission boundary (destination poke-out). The boundary is now poke-in +
> `OMISSION_KNOWN_LATENCY_SEC`, capped at the collapsed visit's final poke-out;
> it is earlier by a median 0.87 s, so more
> events clear it and the share will move — upward. The qualitative claim (the
> two blocks close at different endpoints, differing by the just-received
> reward) is unaffected; only the number is stale.

This is not leakage: the value block carries strictly *less* recent
information than the reward block, never more. It is verified pre-update —
the chosen entry in `reward_belief_mean_port_{0..5}` moves +0.078 after a reward
and −0.091 after an omission on the following trial, and
`rpe_postoutcome == trial_reward − reward_belief_mean_chosen_arm_preoutcome`
exactly.

It is an interpretation hazard. A coefficient on
`reward_belief_mean_candidate_arm_preoutcome` read against one on
`reward_fraction_candidate_arm_last10_visits` is not "value vs. reward history
at the same moment";
the value term is one outcome behind. Say so when the two appear in the same
model.

A related, smaller offset: the value block is frozen at `stop_start` (it is
joined by `stop_id` from the per-stop qvals artifact) while every other
event-arm history covariate is frozen at `event_start`. Median gap 2.39 s. The
practical impact is small — qvals' assigned arm equals the event's own
`occupancy_well_arm` on 100.00 % of at-well events whose stop is `mixed` — but the
two are not the same instant.

### F.2 Scope condition: the at-well cohort is not SWR-neutral

(Event grain throughout this section.)

`is_current_arm` is undefined off-well, so a model containing it fits the
events at a well (see
[`known_issues/current_arm_trunk_fallback.md`](known_issues/current_arm_trunk_fallback.md)).
That exclusion is **not balanced across the SWR contrast**: it removes

| | off-well share |
| --- | --- |
| SWR events | **3.28 %** (866 / 26,403) |
| non-SWR events | **12.98 %** (5,129 / 39,510) |

(χ² = 1800, p ≈ 0; measured 2026-08-17 on the regenerated tables.) The SWR
share of the cohort therefore rises from 40.06 % to 42.62 %, and 5,129 non-SWR
events — disproportionately locomotor-pause, locally-anchored ones — never
enter any SWR-vs-non-SWR contrast.

Two consequences to state wherever those contrasts are reported:

1. The estimand is "SWR vs non-SWR content **among at-well events**", not in
   general. The contrast within the cohort is valid; the generalization is not.
2. The exclusion rate is animal-dependent (senor 4.92 % → chimi 11.64 %), so
   per-animal consistency checks — the "5/5 animals" statements — compare
   differentially restricted populations.

### F.5 The well visit and its clocks

The unit of the analyses is the **well visit**: one port experience, from the
animal's first nose-poke in at a well (`arrival_time`) to its final poke-out
there (`departure_time`). A time is inside a visit when
`arrival_time <= t < departure_time`
(`analysis/event_definition/well_visits.py:well_visit_index`, the one statement
of the rule). The animal is immobile in one or more stops during a visit,
separated by small movements at the well; the last stop of a visit ends with the
animal leaving. An event belongs to the time when it starts: the analyses read
the events that start inside a visit (`in_visit` and `spans_visit_end`,
`analysis.constants.STARTS_IN_WELL_VISIT`), and a stop that crosses the final
poke-out counts up to it.

**Stop table** (`event_tables/visit_context.py:stop_visit_columns`):

- `well_visit_id` — the visit that holds the stop's first analyzed sample, for
  a stop that starts inside a visit (`in_visit`, `spans_visit_end`); missing
  otherwise.
- `overlapping_visit_id` — the visit the stop overlaps at all, so a
  `spans_visit_start` stop (stopped at the well before the first poke-in) is
  placed too; missing when the stop overlaps no visit. A stop overlaps at most
  one visit when the animal moves between wells; a stop that overlaps two (one
  at the start of an epoch, across the first visits at the two wells of a
  patch) is placed in the later one, while its `well_visit_id` is the earlier
  visit, the one it starts in. So the two ids are different columns: do not
  substitute one for the other.
- `visit_first_poke_in_s`, `visit_last_poke_out_s` — that visit's first poke-in
  and final poke-out (absolute session seconds; differences only). They are not
  `last_well_arrival_time_s`, which is read at the stop's first sample: for a
  `spans_visit_start` stop (stopped before the first poke-in) that is the
  previous visit's arrival, and for a stop across two visits the earlier one's.
- `in_visit_immobile_s` — seconds of the stop inside the well visits, less
  excluded time (`analyzed_time.excluded_intervals`); 0.0 for a stop outside
  every visit. A stop that crosses the final poke-out counts up to it; a stop
  that starts before the first poke-in counts from it. Summed over a session's
  stops it is the immobile in-visit time, the rate models' at-risk time before
  the time inside ongoing events is removed.
- `visit_stretch_index` — 0, 1, ... in time order for the stretches of one
  visit: the stops placed in it (`overlapping_visit_id`) that have analyzed
  seconds inside it. A stop with none (one that ends on the first poke-in, or
  lies wholly in excluded time) has no stretch index.
- `stop_end_kind` — `"leaves"` for the last stretch of its visit (no later
  stretch of the visit starts before its final poke-out), `"small_movement"`
  for the visit's other stretches, `"outside_visit"` for a stop that is no
  stretch of a visit (no visit, or no analyzed seconds in it). No position or
  speed threshold is used: the visit ends at the final poke-out. How a stop
  ends is known only afterward, so it is future-referencing.
- A stop across two visits is placed in the later one: its
  `overlapping_visit_id`, poke times, stretch index and end kind are the later
  visit's, the earlier visit gets no stretch from it, and its
  `in_visit_immobile_s` counts its seconds in both.
- `starts_at_first_sample` (stop and event tables, non-local) — True when the
  stop's first sample (`stop_start`) or the event's start (`event_start_s`) is
  the first sample of the epoch's decode frame, the first position sample,
  where analyzed time begins. The true start is then unknown: the animal may
  have stopped, or the event begun, before the position samples. Such a row is
  kept; it can be in a visit (`in_visit`) when the visit began before the first
  position sample. Descriptive, not a covariate.

**Event table** (carried to the event × arm and event ×
patch tables; `event_tables/visit_context.py:event_visit_columns`), for the
events that start inside a visit and missing for the others:

- `time_since_visit_start_s` — event start minus the visit's first poke-in.
- `time_until_visit_end_s` — the visit's final poke-out minus the event start;
  positive for both `in_visit` and `spans_visit_end` events.
- `time_until_stretch_end_s` — the end of the stop that holds the event,
  clipped at the final poke-out, minus the event start. It equals
  `time_until_visit_end_s` only when the visit's last stop runs to the
  poke-out; when the animal moves at the well and then pokes out, the last
  stop ends first.

The two times until are future-referencing (they embed when the animal will
next move or leave): descriptive clocks for the rate and content designs, not
predictive covariates (`covariate_timing.FUTURE_REFERENCING`).

- `n_visits_arrived` — the port experiences whose first poke-in is at or before
  the event start, the starting port included: the trial number in the epoch,
  counted in visits (defined for every event). `completed_trial_id` counts
  completed trials instead.

**Current arm of an event or stop that crosses the final poke-out.** Its
whole-window location is `mixed`, so the window gives no current arm; it starts
inside a visit, so `occupancy_well_arm`, `current_patch` and `is_stay` are those
of the visit's well (`visit_context.assign_visit_current_arm`; the event and stop
tables alike), and the event × arm and event × patch
indicators (`is_current_arm`, `is_same_patch_as_current`,
`is_current_patch`, the distance and rank, the recency spline and the products)
follow. `occupancy_well_id` stays the whole-window location (missing). Every
table's label contract (`table_contracts.require_visit_context_labels`) holds
`in_visit` exactly on the `at_well` rows and the `spans_*` labels only on `mixed`
rows.

**Analysis exclusions** (`event_tables/exclusion_labels.py`,
`event_definition/analysis_exclusions.py`; written only while
`pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN` is set, and then required):

- `analysis_exclusions` — the reasons whose intervals the row's window touches
  (an event's `[event_start_s, event_end_s]`, a stop's `[stop_start, stop_end]`;
  an event's arm and patch rows carry its label), joined by `+` in the fixed order
  `lost_tracking_at_first_poke`, `lost_tracking_moved`, `camera_gap`, `time_away`,
  `noise_n2`, `before_first_poke_in`, `after_last_poke_out`; `""` for none. N2's
  intervals are widened by 0.3 s, the others not. No row is dropped for its
  label: `cohort_selection.select_analyzed_events` leaves out the rows that carry
  an active reason (`DEFAULT_ACTIVE_REASONS`, all but the two tails), and the visit
  time bins touching an active interval are left out after the cap
  (`visit_cohort.cohort_rows`). A stop's seconds (`immobility_duration_s`,
  `in_visit_immobile_s`) do not subtract labeled time.

**Event × arm table: the sample count** (`behavior/covariates/history/reward_history.py:log1p_known_visit_count_all_events`):

- `log1p_n_known_visits_candidate_arm` — log of one plus the visits to the
  candidate arm's well earlier in the epoch whose outcome was known at or before
  the event start (the outcome clock of
  `reward_fraction_candidate_arm_last10_visits`), the starting port included
  when its outcome was observed; 0 before the arm's first known visit and on the
  trunk arms, which are no reward site. It is a drift with the trial number
  unless `n_visits_arrived` is in the model too.

**The visit time bins** (`replay_models/visit_design.py:visit_timebins`, the
design the rate models read, built per session and event kind; not a stored
table). A stop's analyzed time (its span less excluded time) is cut at the visit
boundaries, and `RATE_BIN_S` bins are laid from the start of each piece, the
last one partial, so a bin lies wholly inside or outside a visit and outside
excluded time. Columns:

- `visit_context` — `in_visit` inside a visit; outside, the stop's label, except
  `after_visit_at_well` for the time after the final poke-out of a stop that
  starts inside a visit. `select_visit_context_uncapped(bins)` keeps exactly the in-visit
  bins, and their counts are exactly the events of the default set.
- `well_visit_id` — the visit the bin lies in (also for the in-visit part of a
  `spans_visit_start` stop); missing outside. `visit_stretch_index` — the stop's
  (missing outside a visit).
- `bin_start_s`, `bin_end_s` — the bin's bounds (absolute session seconds).
- `exposure` — at-risk seconds: the bin's length less the time inside an
  ongoing event of either kind; a bin with none left is dropped. The two kinds
  share one risk set, so the SWR and the No SWR designs have the same bins and
  the same exposure. Events that overlap are refused. In-visit exposure plus
  the event time of both kinds inside the in-visit analyzed time is the sum of
  `in_visit_immobile_s`.
- `count` — the starts of the kind's events in the bin, each in the bin that
  holds the at-risk time just before it (a start on a bin edge goes to the bin
  that ends there). An event that starts at the start of a piece of analyzed
  time (a stop's first sample, a first poke-in, a final poke-out, the end of
  excluded time) and fills the piece's first bin, or right after an event of
  either kind that fills the bin before it, has no at-risk time before it and is not
  counted; `attrs["starts_not_at_risk_s"]` lists them and
  `attrs["n_starts_not_at_risk_by_reason"]` counts them by reason.
- `time_since_visit_start_s`, `time_until_visit_end_s`,
  `time_until_stretch_end_s` — the three clocks at the bin's center, defined as
  in the event table; NaN outside a visit. `s + u` is the visit's length;
  `m <= u`, equal only in a stop that runs to the final poke-out (the last stop
  of a visit often ends before it, when the animal moves at the well and then
  pokes out).
- `known_reward_outcome_lag_1..10` — the outcomes of the port experiences
  known at the bin's left edge, most recent first
  (`history.lagged_trial_rewards`, read from the session's port experiences, an
  input of `visit_timebins`). The outcome of the visit a bin lies in is lag 1
  from the first bin that starts at or after it became known, also in a stop
  that began before the visit's first poke-in. Lag 1 is the last known outcome.
  `attrs["n_stops_arrival_spanning"]` counts the stops that contain a first
  poke-in after their start.

The past events of each bin, for history terms, are not columns of the bins:
`visit_design.past_events_in_visit(bins, events, max_lag_s=...)` gives one row
per bin and past event, with the event's kind (`is_swr`), its start and end,
and the lag from its end to the bin's left edge. A past event is an analyzed
event of either kind that starts inside the bin's visit and ended by the bin's
left edge. History does not cross a visit boundary. The rate series' cohort
step joins them to the in-visit bins as two columns of lists of lags (s),
`history_lags_same_kind_s` and `history_lags_other_kind_s`, within 5 s
(`visit_cohort.history_columns`).

## G. Base covariate reference

Definitions for the base (non-interaction) covariates on the canonical tables.
Interactions are products of a canonical base covariate with a modifier
(`is_swr`, `is_mua`, the time course, a current-arm role, or a derived omission)
and are not cataloged separately. `_patch` variants aggregate the per-arm column
to the 3 patches. Value/RL covariates (task reward probability, reward-belief
mean/variance, RPE, relative value, entropy, and choice probability) are in
[`behavior_model_covariates.md`](behavior_model_covariates.md).

**Spatial / trajectory** (per event-arm):
- `occupancy_state` / `at_well` / `occupancy_well_id` — whole-window behavioral
  location. An event is `at_well` only if every bin is at the same well;
  `in_transit`, `mixed`, and `unknown` events remain in the canonical tables so
  analyses can filter them explicitly. The analyses select by `visit_context`
  (`cohort_selection.select_analyzed_events`), not by this column; a `mixed`
  stop is usually one that starts inside a visit and runs past its final
  poke-out (`spans_visit_end`). `modal_observed_track_segment_id` is
  the modal observed track segment, including trunks.
  `occupancy_well_arm` is NaN off-well, except for an event or stop that starts
  inside a visit and crosses its final poke-out (`spans_visit_end`), which takes
  the visit's well (F.5); there is no trunk-to-destination fallback.
  9.10 % of events are off-well on the regenerated tables — see
  [`known_issues/current_arm_trunk_fallback.md`](known_issues/current_arm_trunk_fallback.md).
- `visit_context` / `well_visit_id` / `last_completed_well_visit_id` /
  `time_since_last_poke_out_s` / `time_until_next_poke_in_s` (event, stop,
  event-arm and event-patch tables) —
  where the event or stop lies relative to the well visits, a visit being one port experience from the first nose-poke
  in at a well to the final poke-out there
  (`analysis/event_tables/visit_context.py`; values and radii in
  `analysis/constants.py`, `VISIT_CONTEXTS`). `in_visit` is exactly
  `occupancy_state == "at_well"`; `spans_visit_end` / `spans_visit_start` are
  the `mixed` windows whose first sample is inside / outside a visit;
  `before_first_visit` is `unknown` with samples; `no_analyzed_samples` is a
  stop wholly inside excluded time. An `in_transit` window is placed by the
  projected position at its middle sample: within `VISIT_WELL_RADIUS_CM`
  (10 cm) of the well just left (`after_visit_at_well`), of the next visit's
  well (`before_visit_at_well`) or of another well (`at_other_well`), in that
  order; else within `VISIT_JUNCTION_RADIUS_CM` (10 cm) of a patch junction
  (`track_patch_junction`) or the center (`track_center`); else
  `track_leaf_arm` / `track_trunk_arm` by the observed segment, or
  `track_no_position`. `well_visit_id` is the `experience_id` of the visit that
  holds the window start, for a window that starts inside a visit (`in_visit`,
  `spans_visit_end`; numbered from 0 within the epoch, so it identifies a visit
  only with the session columns; missing otherwise); `last_completed_well_visit_id` the latest
  visit whose final poke-out is at or before the window start. The two times
  (window start less that poke-out; next poke-in after the window end less the
  end) are defined only for windows wholly outside a visit and missing for
  `in_visit`, `spans_*` and `no_analyzed_samples` rows. The tables keep every
  row; an analysis selects with
  `event_definition.cohort_selection.select_analyzed_events`, whose default keeps
  the rows that start inside a well visit (`in_visit` and `spans_visit_end`,
  `STARTS_IN_WELL_VISIT`), and records the kept and dropped counts with
  `count_visit_context`.
- `is_current_arm`, `is_prev_arm`, `is_next_arm` — candidate arm equals the
  animal's at-well / previous-trip-origin / upcoming-trip-destination arm.
  `is_next_arm` is **future-referenced**
  (the destination the animal will run to); used only where a spec includes it, and
  interpreted as forward representation, not a causal predictor.
  `is_current_arm` is **NaN** (not 0) wherever `occupancy_well_arm` is, so any spec
  containing it is fit on the events that start inside a well visit by
  complete-case selection. That is the only set in which "the current arm" is
  defined — it is not an optional sensitivity subset. `is_prev_arm` / `is_next_arm` /
  `is_last_rewarded_arm`
  instead encode an absent reference as 0, because "no previous trip" genuinely
  means no arm qualifies.
- `is_same_patch_as_current` — candidate arm shares a patch with
  `occupancy_well_arm`; NaN wherever current occupancy is undefined.
- `distance_to_candidate_arm_cm` — track-graph distance from the animal's
  current position to the candidate arm; `candidate_arm_distance_rank` is its
  within-event min-rank.

**Reward / value history** (per event-arm, from the port-experience sequence):
- The canonical stream starts with the port occupied before the first movement,
  followed by one destination experience per movement. Spatial visit history
  advances at each experience's arrival. Reward history advances only when its
  outcome is physically available. Movement trials remain a separate table and
  are not renumbered or padded.
- `reward_count_candidate_arm_last10_known_trials` — number of rewards
  received at that candidate arm among the prior
  (up to) 10 outcome-known port experiences; this is a finite-window count, not a
  session-to-date cumulative total.
- `visit_recency_trials` — **port experiences ago** since the animal last visited that
  candidate arm (a discrete
  trial count, not elapsed time), measured at the **event start** using only
  port arrivals completed by then. A reachable arm not yet visited receives the
  time-local right-censored value `n_arrived_experiences + 1`;
  `is_candidate_arm_never_visited` separately marks that state. Appending future trials
  therefore cannot change an earlier event's recency. **Trunk arms carry a
  structural `0.0`** once any history exists — they are not reward sites, so
  "trials since last visit" is undefined for them and zero is a placeholder,
  not "just visited". Any aggregation over arms must mask trunks first
  (`visit_recency_trials_patch` takes its minimum over leaf arms only for exactly
  this reason).
  `visit_recency_trials_event_leaf_centered` subtracts the mean across the **visited** leaf arms
  within that same event (trunks remain structural zero). Never-visited arms
  are excluded from that mean: their value is set by the censoring rule rather
  than measured, and including it would displace every other arm in the event.
  An event with no visited leaf arm is NaN. This is a time-local relative
  recency contrast: appending later events cannot change earlier rows.
  **Caveat on the censored arms themselves.** Excluding them from the *mean*
  does not remove the censoring rule from their own values: a never-visited
  leaf still carries `n_completed + 1` minus the visited mean, which on the
  regenerated tables is 18,897 / 395,478 leaf rows (4.78 %) with mean +9.66 and
  max +163.5 against ~0 for visited arms. A model using
  `visit_recency_trials_event_leaf_centered` without
  `is_candidate_arm_never_visited`, which absorbs that state, would estimate
  roughly 5 % of its slope off the censoring rule. Pair them. (No model reads the
  centered column now; it is kept in the table.)
- **Trunk-arm convention (applies to the value block too).** Trunk arms 6/7/8
  are not reward sites. Candidate-arm reward fraction and visit recency
  document their structural `0.0`; candidate-arm belief mean, task probability,
  and belief variance follow the
  identical convention (structural `0.0` for a mapped stop, `NaN` when the stop
  has no qvals row at all) even though it was previously stated only for the
  first two. Any aggregation over arms must mask trunks first — a structural
  zero entering a `min` or a `mean` is silently wrong, which is why
  `visit_recency_trials_patch` takes its minimum over leaf arms only.
- `is_candidate_arm_never_visited` — 1.0 where the animal has never visited that leaf arm by
  the event start, else 0.0; trunk arms 0.0. Carries the right-censored state
  that `visit_recency_trials`'s fill value can only approximate. The content
  series reads both: its recency curve, `s(log(since_visit), by = visited)`,
  is over `visit_recency_trials` on the arms visited before (§C; the current
  arm's count is from its visit before the present one, made by the series). Because a
  never-visited arm always holds the maximum recency, the two move together by
  construction.
- `visit_recency_trials_patch` / `is_patch_never_visited` — per-patch aggregates,
  both taken as the **minimum over the patch's two leaf arms** (trunks
  excluded). A patch is novel only if both its leaves are novel.
- `reward_fraction_candidate_arm_last10_visits` — rewarded fraction of the
  last 10 outcome-known visits to that candidate arm, including the starting
  port when it is that arm,
  (trunk arms 0.0; a leaf arm not yet visited is also encoded 0.0, *not* NaN —
  only rows with no physically known port outcome stay NaN). See §2.

**Recent-trial context** (per stop, broadcast to the stop's events):
- `is_rewarded_outcome` — the most recently arrived trip's outcome, nullable
  until feedback is known; omission is derived as its complement with the same
  missingness.
- `did_last_completed_trip_switch_patch` — whether the completed inbound
  transition switched patch (available at destination arrival); stay is
  derived only where needed.
- `is_stay` — whether the later outbound trip stays within the patch. This is a
  future-referencing response, not the completed inbound-trip construct.

**Event / state indicators** (per event):
- `is_swr` — event overlaps a sharp-wave ripple (strict positive-duration overlap;
  see the classified-event-table contract in CLAUDE.md).
- `is_mua` — event overlaps a multi-unit-activity population event.
- `non_local_event` — the event is a non-local (replay) event.

**Timing / exposure** (per event unless noted):
- `immobility_duration_s` — stop (immobility bout) duration, less the excluded
  time in it. The rate series' exposure is the at-risk time of the visit time
  bins instead (§F.5).
- `time_since_stop_start_s` — time from the immobility-bout onset to the event:
  the **median over the event's bins**, i.e. the event *midpoint* minus
  `stop_start`.
- `time_since_last_well_arrival_s` — time from the most recent well arrival
  completed by the event start to the event start. An arrival during an event
  never enters this value. It is nonnegative when present; an in-progress trip's future arrival is
  never used.
- `time_since_last_reward_s` — time from the last reward available by event start to
  the event start.

**Stop-grain clocks** (columns on `stop_table`, absolute seconds on the session
clock; both are NaN for a bout with no completed trial, e.g. a pre-trial stop):
- `last_well_arrival_time_s` — arrival at the well occupied at the bout start
  (`_goal_arrival_time` of the completed trial). Clock GOAL_ARRIVAL, timing
  PRE_OUTCOME: it is known the moment the animal reaches the well.
- `outcome_known_time_s` — the moment the trial's outcome became observable: the
  pump onset on a rewarded trial, poke-in + `OMISSION_KNOWN_LATENCY_SEC` on an
  omission. Clock OUTCOME_AVAILABILITY, timing POST_OUTCOME. Finite at bout start
  for 80.1 % of at-well stops; the remaining at-well stops begin inside the
  arrival → outcome window, so their outcome is not yet knowable when they start.
- `event_duration_s`, `event_start_s`, `event_end_s`, `event_midpoint_s` — the event's
  boundary/mid timestamps and inclusive decoded duration:
  `event_end_s - event_start_s + 1 / SAMPLING_FREQUENCY`. Thus a
  one-bin event has one-bin duration rather than zero.

**Decode content** (per event-arm; the content-model response family):
- `arm_fraction` — MAP-based: fraction of decoded timebins assigned to this arm;
  a MAP coordinate exactly at a junction is assigned to its nearest real arm by
  the hard decoder mapping (sums to 1 over the 9 arms when MAP is finite).
- `arm_fraction_posterior` — posterior-mass-based: this arm's summed posterior mass
  over the total real-arm mass (also sums to 1), normalized by
  `nonlocal_probability_sum` (probability-weighted mass).
- `arm_posterior_mass` — summed non-local-probability-weighted posterior mass.
- `arm_count_soft` — non-local-probability-weighted count of timebins whose
  **MAP** arm is this arm; despite the historical “soft” name, it is not a full
  posterior-mass allocation.
- `arm_count_hard` — count of timebins whose MAP arm is this arm.
- `patch_fraction` — the patch analog of `arm_fraction`: the event's share of
  decoded content allocated to this patch, over the same denominator (the
  in-event timebins whose MAP landed on a real arm). A patch fraction is exactly
  the sum of its three arms' fractions, and an event's three patch fractions sum
  to one; NaN when the event has no real-arm bin. `patch_count_hard` is the
  corresponding timebin count.
- `replay_fraction` — mean `arm_fraction` across the events in the stop;
  `replay_fraction_swr` / `replay_fraction_non_swr` restrict to the stop's SWR /
  non-SWR events. Cataloged in `definitions.py`; no table or model makes them
  now (the choice dataset that did was retired on 2026-12-05).

`arm_fraction` is the content series' response (`content/models.py`): each
event contributes one observation of unit mass. `arm_count_hard` /
`patch_count_hard` weight an event by its number of decoded timebins; no model
reads them now.
