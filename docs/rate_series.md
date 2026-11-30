# The visit rate series: its models

This page mirrors the table of models of the rate series,
`visit_rate.MODELS` in `src/continuum_swr_replay/analysis/replay_models/rate/visit_rate.py`, which is the
one source. `tests/repository/test_rate_series_mirrors_the_table.py` fails when this table and the code
differ. The decisions behind the series are in
[design/2026-11-20-regression-convention-and-figure04.md](design/2026-11-20-regression-convention-and-figure04.md),
thirty-second round.

## The form

Every model is a Poisson model of the event starts of one kind (SWR or No SWR) in the in-visit at-risk
bins, with the offset `log(exposure)`, fitted once for each unit of the fit (a recording day or an
animal), each session with its own intercept (`session`). In mgcv notation:

```r
gam(n_start ~ <terms> + offset(log(exposure)), family = poisson)
```

- `t_arr`: the time since the first poke-in; `t_leave`: the time until the final poke-out. Both curves
  are on the log axis `log(t + 0.1 s)`, knots even on that axis. Curves and counts are given in seconds at
  points even on the same axis (dense in the first second; no point at 0, where no bin is); each point's
  count cell is the window around it on the axis.
- `rew`: 1 from the pump onset of this visit on, 0 before it and 0 on a visit with no reward.
- `s(t_arr, by = rew)`: the reward-effect curve, zero where `rew` is 0 and summing to zero over the
  unit's bins where `rew` is 1 (each bin once, not weighted by its at-risk seconds), so that the
  coefficient of `rew` is the mean reward effect over those bins. `rew` 0 holds two states: a rewarded
  visit before its pump onset, and a visit with no reward. The records and each point of the reward
  effect carry the visits and at-risk seconds of the three states. Where no visit with no reward has
  data, the effect compares the rows after the pump only with those before it; where neither has data
  the penalty sets the curve.
- `R_past`: the outcomes of the ten visits before (lag 1 is the visit before), each +1/2 a reward, -1/2
  an omission and 0 where the session has no such visit, so that no bin is dropped and every model runs
  on the same rows. This is the author's way of carrying out the lead's decision "Keep" (an earlier
  outcome that does not exist counts as neutral); on a bin with all ten known it is the 0/1 coding less
  1/2, a constant the session's intercept takes.
- `trial`: the visit's place among the session's port experiences.
- `s(lag, by = H_self)`, `s(lag, by = H_other)`: the event history (below).

An animal's fit chooses each curve's stiffness by REML; a day's (or a session's) fit holds the stiffness
its animal's fit chose (lead, 2026-11-29, 14:47: "Animal stiffness"), and keeps its own coefficients. The
coefficient of `rew` (and of every simple term that is read) has the weak penalty, a Normal prior of mean
0 and SD 2. The bands of a unit are conditional on the chosen stiffness (no correction for its choice),
and the band across units resamples the units' point estimates; a correction is not implemented.

## The table

Each model is its parent's terms and the terms in "Adds". A model is "Built" when every one of its
terms is; the builder refuses the others and names what each missing term needs.

| Model | Layer | Parent | Adds | Built | Question |
| --- | --- | --- | --- | --- | --- |
| B0 | base | - | `session` | yes | How common is each kind? |
| B1 | base | B0 | `s(t_arr)` | yes | Does the rate change over the visit? |
| B2 | base | B1 | `rew` | yes | Is the rate different after a reward? |
| B3 | base | B2 | `s(t_arr, by = rew)` | yes | Does the reward effect change with time since arrival? |
| B4 | base | B3 | `s(t_leave)` | yes | Does the rate change before leaving, beyond what the event rule gives? |
| B5 | base | B4 | `s(lag, by = H_self)` | yes | Do events of a kind come in clusters? |
| B6 | base | B5 | `s(lag, by = H_other)` | yes | Does one kind follow the other? |
| Q-history | question | B6 | `s(log(lag), by = R_past)` | yes | Does reward history beyond this visit's outcome matter? |
| Q-value | question | B6 | `value` | yes | Are events more or less frequent at a well the animal expects to pay? |
| Q-surprise | question | B6 | `value + rew:value` | yes | Does a reward change the rate more when it was not expected? |
| Q-drift | question | B6 | `s(trial)` | yes | Does the rate change slowly over the session? |
| Q-uncertainty | question | B6 | `uncert` | yes | Are events more frequent when the animal is unsure about this well? |
| Q-uncertainty-drift | question | Q-drift | `uncert` | yes | Are events more frequent when the animal is unsure about this well, with the drift over the session in the model? |
| Q-rule-change | question | B6 | `s(since_rule_change)` | yes | Does the rate change after the reward rule changes? |
| Q-patch-switch | question | B6 | `s(since_patch_switch)` | yes | Does the rate differ just after the animal moves to a new patch? |
| joint | joint | B6 | `s(log(lag), by = R_past) + value + rew:value + s(trial) + uncert + s(since_rule_change) + s(since_patch_switch)` | yes | What is each question's effect with every other question's term in the model? |

The three layers: the base (B0 to B6, a chain), one model for each question (the base and that
question's term), and the joint model (the base and every question's term). The base model is B6.

## The event history

B5 and B6 (`analysis/replay_models/rate/event_history.py`). The decisions (lead, 2026-11-29, 18:14 and
18:39): "1. time since event ended is fine" (the lag is from the END of a past event); "3. visit events"
(history counts the past events of the visit, not every past event of the same period of immobility);
"ok" to lags up to 5 s (an event that ended more than 5 s before has no effect in the model).

- The past events of a bin (`visit_design.past_events_in_visit`): the analyzed events of either kind that
  start inside the bin's visit (the selection the models use: `in_visit` and `spans_visit_end`) and ended
  at or before the bin's left edge (tolerance 1e-5 s), at most 5 s before it. An event of another visit,
  or one that starts before the first poke-in (also in the same stop), is not a past event. An event that
  ends inside a bin is history only for the bins after it, so a start in the same bin as the end of the
  event before it (a gap shorter than the rest of that bin) sees no history of that event. The author's
  reading (R15), not the lead's words. History crosses excluded time inside a visit (an event before an
  excluded gap is history for the bins after it); an event dropped by the event rule or by the
  excluded-time rule is in neither the history nor the exposure.
- The axis (the author's reading, R16): a curve over `log(lag + c)`, `c` = one bin, 0.015 s
  (`VisitRateSettings.history_axis_constant_s`; 0.0075 and 0.03 s are the sensitivity pair), a cubic
  P-spline with 20 basis functions (19 coefficients after the zero at 5 s) and knots even on that axis from lag 0 to 5 s, the stiffness chosen by
  REML in an animal's fit and held at a day's. The number of basis functions is the author's.
- The term (`terms.SmoothSum`): a bin's history term is the SUM of the curve over its past events of the
  kind within 5 s; B5 for the past events of the kind modeled (`H_self`), B6 for those of the other kind
  (`H_other`). The design column `b` of a bin is the sum of the basis function `b` over its past events,
  computed by a sparse product (no array of bins by past events by basis functions is formed). A bin with
  no past event has 0.
- What the curve's value means: at a lag `l`, the log rate ratio of a bin with one past event of that kind
  at `l` against a bin with no past event of that kind within 5 s, the other terms equal; two past events
  add their two values. The lag is from the event's end to the bin's LEFT EDGE: the value at `l` is for
  the bin that starts `l` after the event's end. The curve has no sum-to-zero constraint: its level is
  identified against the bins with no past event (every visit's first bins).
- The zero at 5 s (the author's reading of D33, "an event that ended more than 5 s before has no effect in
  the model", decided by the coordinator of the work, not the lead's words): the curve is held at zero at
  5 s, `f(5 s) = 0`, a linear constraint absorbed into the basis (`terms.SmoothSum(..., zero_at=...)`,
  `pspline.point_constraint`; 19 coefficients from 20 basis functions), so the model has no jump at 5 s.
  The second-order penalty then leaves one direction unpenalized, the straight line on the log axis
  through zero at 5 s (REML's null-space dimension is 1). Without the constraint the unpenalized line
  could turn a real short-lag effect into a long-lag effect of the other sign (simulation: a planted
  `0.8 exp(-lag / 0.3)` was fitted as a line from +0.94 at lag 0 to -0.24 at 5 s with a band that
  excluded zero there; mgcv gave the same); with it the band at 4 to 5 s holds zero. The cost: an effect
  that truly lasts to 5 s is pulled to zero near 5 s (simulation: a constant 0.5 is recovered to 2 s and
  fitted as 0.36 at 3 s, 0.18 at 4 s and 0 at 5 s,
  `test_event_history.py::test_an_effect_that_lasts_to_5_s_is_pulled_to_zero_there`). The same fit by
  mgcv (`s(L, by = W, bs = "ps", k = 20, pc = log(5 + c))`) gives the same curve, edf and band.
- The shortest lags: a start in the same 15 ms bin as the end of the event before it sees no history of
  that event, so for a kernel that changes within a bin the curve at lags under about 50 ms is an average
  over the bin, biased toward zero for a sharp kernel. Design counts on the real tables (no fit;
  `.claude/research/2026-11-20-regression-prototypes/rate_at_risk_checks/same_bin_history.py`): of 48,748
  pairs of consecutive analyzed events within a visit, the next start falls in the same bin as the
  previous end in 285 (0.6 %); the gap is at most 15 ms in 832 and at most 30 ms in 2,672; the at-risk
  time after an event's end inside its own bin is 487.8 s of 126,404 in-visit at-risk seconds (0.39 %).
  By the pair of kinds (pairs; same bin; gap at most 15 ms; at most 30 ms): No SWR then No SWR 16,265; 84;
  246; 742. No SWR then SWR 10,231; 22; 82; 379. SWR then No SWR 10,579; 28; 103; 440. SWR then SWR
  11,673; 151; 401; 1,111. Not done: crediting history inside the bin by splitting the bin's exposure at
  the event's end (a possible later refinement).
- The counts along the lag axis, in every record (`cohort_counts["axis_counts"][<term>]`,
  `event_history.history_counts`): for each of 30 cells even on the log axis (in s), the (bin, past event)
  pairs, the bins and their at-risk seconds, the visits and the past events that contribute; and the bins
  (with their at-risk seconds) that have 0, 1, 2, or 3 or more past events of the kind within 5 s.
  `visit_rate_statistics.history_curves` gives each unit's curves with their pointwise and simultaneous
  bands joined to these counts; `history_curve_band` the curve across units.
- The arrival curve and the history: events cluster early in a visit, so with events that excite their own
  kind part of the self-excitation can appear in the arrival curve and the reverse (simulation, 6 seeds,
  self-excitation only: the arrival curve of B4 ran from -0.42 to +0.39, and B6 removed about half of it).
  The arrival curve is read from B4 and from B6 side by side: `clock_curves` of the two fits of one unit
  concatenate into one table (`pd.concat([clock_curves(b4, seed=0), clock_curves(b6, seed=0)])`; every row
  carries its unit's key, `model` and `term`).
- Timing: a past event that ended by the bin's left edge is known at the bin's time; the lag columns are in
  the covariate catalog as known before the outcome on the bin clock (`history_lags_same_kind_s`,
  `history_lags_other_kind_s`), and the design builder checks them.

## The visit covariates

Value, uncertainty, the trials since the rule change and the visits since the patch entry are one value
per well visit (`analysis/replay_models/rate/visit_covariates.py`), joined to the bins one to one by the
cohort step (`visit_rate.cohort_rows(..., qvals=...)`); the visit index comes from
`visit_rate.outcome_columns`, the one producer of `trial`. The qvals row of a visit is its stops' trial at
the visited well. On the bins inside a visit every one of them is known (`covariate_timing`,
`in_visit_bin=True`): value, uncertainty and the visits since the patch entry after the choice, the
others before it, and `rew` on the bin clock (0 until the pump onset); a post-outcome column such as
`rpe_postoutcome` is refused, and at any other grain the default gate refuses `rew`. The design builder
checks every term's timing when it builds it.

- `value`, `uncert`: one slope each, with the weak penalty. The shared fitter enters every continuous
  slope divided by its SD over the unit's bins (the convention's "per SD"), so the prior SD of 2 is in
  that unit. `visit_rate.slope_readings` gives each slope per that SD, per raw unit (probability,
  probability squared) and per SD of the unit's visits, with each SD (the product has no visit SD: `rew`
  is on the bin clock). Which scale is reported is the lead's choice, not made here. Because the weak prior
  acts per SD over the unit's bins, its width in raw units differs between units (value: about 12 to 16 per
  unit of probability across animals, from visit SDs of 0.126 to 0.173).
- `rew:value`: `rew` times the value less the unit's mean value over its visits, the constant recorded in
  each record (`model_settings["covariate_scale"]`): the standard form, the author's choice, so that
  `rew` stays the reward effect at the unit's mean value. It spans the same model as the raw product;
  only `rew`'s coefficient moves, by the constant times the product's slope.
- `s(since_rule_change)`, `s(since_patch_switch)`: curves (D27), the stiffness chosen by REML, on the
  axis `log(1 + n)` with the knots even on it, over 0 to 100 trials or visits, clamped beyond. Each has a
  level as well, a 0/1 term "after the session's first real change" (or switch) with the weak penalty, and the curve is centered over the rows where it applies, as `rew` and the
  reward-effect curve; the total effect (level plus curve) and the level alone are read with
  `visit_rate_statistics.count_effect_curves`. The axis is the author's choice for now, the same idea as log time: most visits and any fast change are in the first
  few trials. Each record holds the counts along the axis (visits, bins and at-risk seconds per cell and
  outcome state, `axis_counts`).
- The visits before the session's first real rule change (about a third of the visits) and before its
  first patch switch (DECIDED, D32 of the plan, lead, 2026-11-29, 18:14: "neutral - the curve applies only
  after a real change."): they stay in the model, and neither the level nor the curve contributes there.
  So the level after a change is told apart from the drift over the session only by the jump at the
  change. The other form considered, the curve from the session's start, is not built: there the
  rule-change count equals the visit index plus a constant in the session's first block (37.4 % of
  visits), so in the joint model `s(since_rule_change)` and `s(trial)` would be the same curve there.
- The models: Q-value, Q-surprise, Q-drift, Q-uncertainty, Q-uncertainty-drift, Q-rule-change and
  Q-patch-switch have the base B6 and build, as the joint model does (every model of the table builds on
  a synthetic unit, `test_visit_rate_covariates.py::test_every_model_of_the_table_builds_on_a_synthetic_unit`).
  Their own terms are also fitted and tested on B4 (`visit_rate.on_b4`, a test path for bins without event
  times, which cannot carry the history terms): on synthetic rows a planted
  slope is recovered, a planted count effect (a lasting level and a fading dip) is recovered as the total
  effect, level included, nothing planted gives a flat estimate, and an independent covariate does not move
  `rew` (`tests/analysis/replay_models/rate/test_visit_rate_covariates.py`). The drift's range is 0 to 300
  visits (the largest visit index is 279), the author's number.
- A unit whose rows cannot give a term (no visit with the covariate, or the covariate the same on every
  visit) gets a record with the reason in `no_fit`; the other units are fitted.

## Missing visit covariates

A visit with no qvals row has no value, uncertainty or rule-change count. These visits are not random:
most are the session's last analyzed visit (`session_final_visit`), and those are almost all omissions,
so the missingness depends on the outcome. Leaving them out would leave out omissions. The author's
reading of the lead's rule, by analogy with D29 ("an earlier outcome that does not exist counts as
neutral"): such a visit stays in every model with the neutral value. Value and uncertainty get the unit's
mean over its visits (so the centered covariate is 0 there); a missing rule-change count gives no
contribution of its curve. Each record counts these visits, bins and at-risk seconds, in all and by reason
(`cohort_counts["neutral_filled"]`); the counts per animal and reason, with the rewarded share, are in the
provenance of the collinearity gate's tables. The filling is not neutral in content: the filled visits are
almost all omissions (99.6 %), and omission visits have a lower mean value than rewarded ones (0.470
against 0.563; design counts of the review), so the filled value is a little high for them; they are about
0.5 % of visits. The filled bins enter the bin SD by which the fitter scales the slope, but not the
centering constant or the visit SD. No indicator term is added. The decisions and the author's readings
are in the thirty-second and thirty-third rounds of
[design/2026-11-20-regression-convention-and-figure04.md](design/2026-11-20-regression-convention-and-figure04.md).

## The collinearity gate

`scripts/replay_models/rate/check_visit_covariate_collinearity.py` reports, per animal and for all
animals, before any fit that reads these terms, on the covariates alone (no event is read): the
within-session correlation of each pair, each covariate's R^2 and VIF from all the others within session
(linear, and with the curve covariates on the model's own bases; the count curves' counts run from the
session's start, without the setting above), and the share of each covariate's
variance that is between sessions. It reports the product of the outcome and the value in the model's
form (centered on the animal's mean) and raw, each as its own rows. It weights each visit once and reads
the whole-visit outcome, while the model weights its bins by their at-risk seconds and reads `rew` on the
bin clock, so the two views differ by that weighting. A visit with a missing covariate is left out of the
gate's measures and counted. Its tables, `models_convention/checks/visit_covariate_gate_{terms,pairs}.parquet`,
are counts and correlations of the design, not results.

## The kind given an event

`analysis/replay_models/rate/event_kind_model.py`. The decision (lead, 2026-11-29, 04:24, D8 of the
plan: "Ok" to "the shared risk set, and the direct model of the kind for the SWR against No SWR
comparison"): beside the two rate models, a Bernoulli model asks, given that an analyzed event starts in a
bin of the series, whether it is an SWR event. In mgcv notation:

```r
gam(is_swr ~ <terms>, family = binomial)
```

- The rules are the series': one fit per unit (each session with its own baseline), the stiffness by REML
  at the animal and held at a day, the weak penalty (SD 2) on every simple coefficient that is read, the
  neutral filling of a missing visit covariate (`fit_event_kind`, which runs `visit_rate.fit_visit_rate`
  with the family `KIND_FAMILY`: Bernoulli, no offset).
- The rows (`kind_cohort_rows`): one row for each event start that the two rate models count, with its
  start bin's columns (the same cohort step and the same bins). So the covariates are those known at the
  start bin's left edge: an event that starts in the bin that holds the pump onset has `rew` 0. The rows
  of a session are the two kinds' counted starts; the cohort step checks it and each record holds
  `rows`, `starts_swr` and `starts_no_swr` (`rows` their sum). A record's `n_rows` is the event rows
  fitted, its `n_events` the response's sum (the SWR events); in its cohort counts `bins_<step>` and
  `events_<step>` count event rows, `visits_rewarded` and `visits_omission` the visits with an event, and
  `design_rows` holds the same counts of the bins.
- The design's constants are the rate models' (the coordinator's decision, 2026-11-29): each unit's
  design is built on the unit's BIN rows, the rows of its two rate fits (`CohortRows.design_rows`; the
  kind family refuses a cohort without them), and applied to its event rows
  (`visit_rate.unit_rows(covariate_scale=...)` applies the bins' unit constants to the events, as the
  held-out score applies the training rows'). So every curve sums to zero over the unit's bins (the
  reward-effect curve over its bins with `rew` 1, a count curve over those where it applies), a missing
  value or uncertainty is filled with the unit's mean over its visits with bins, `rew:value` is centered
  there, and a slope enters per SD over the unit's bins, the unit in which the weak prior acts. So from B3
  on `rew` alone is the mean reward effect over the unit's rewarded bins, as in the rate models, not over
  its rewarded events (simulation, the reviewer's probe: a planted effect of 1.5 in the first 1.5 s is
  0.245 as a mean over bins and 0.562 as a mean over events). The rules before the fit stay on the event
  rows: the support rule (`regression.support`, visits with an event on each side), the reward history's
  identification and the check of a unit with events of one kind only ask whether the EVENT data can
  identify a term.
- Why each term is the difference of the rate models' terms: the two kinds share one risk set, so a bin's
  exposure is the same for both and, given a start in the bin, logit P(SWR) = log rate(SWR) - log
  rate(No SWR); the exposure cancels. With the same constants, each TRUE coefficient and curve of the
  kind model is the SWR rate's less the No SWR rate's: the baselines, the arrival and leaving curves as
  they are (the same centering), `rew` and the reward-effect curve, every slope (per raw unit and per SD
  alike), the count curves' levels and curves, and the history curves. The conditions: the shared risk
  set; both rate models have every term of the kind model (from the history step on); the covariates of
  an event are its start bin's, and the constants the bins'; the two kinds' starts are independent
  Poisson counts given the covariates. Fitted, each of the three fits chooses its own penalties and the
  kind fit reads only the bins with a start, so the estimates agree within their bands, not exactly.
  Where the support rule leaves a term out or drops rows in one fit and not in the others, the identity
  does not hold for that unit: `support_actions` tabulates, per unit, what the rule left out and the rows
  it dropped in a kind fit and the rate fits side by side (it acts more often in the kind fit, which has
  a visit only where an event is). That rule is an open point with the lead for every model; it is not
  changed here.
- The kind of an event is known only when the event ends (an SWR may overlap it at any time up to its
  end). The model gives the kind to the start bin: it describes the share of SWR events among the starts;
  it does not predict the kind at a start.
- The event history is by the past event's kind: the curve of a past SWR event (the series' `H_self`
  term on rows that carry the SWR rate's history) and the curve of a past No SWR event (`H_other`). Each
  is a difference of two rate curves: past SWR = the SWR rate's same-kind curve less the No SWR rate's
  other-kind curve; past No SWR = the SWR rate's other-kind curve less the No SWR rate's same-kind curve.
  Each needs both rate models' B6, so the two curves enter the kind model together, in one step (the
  coordinator's decision, 2026-11-29): the kind model has no B5, whose one curve would be an arbitrary
  one of the two. The models of the kind are in the table below (`event_kind_model.KIND_MODELS`, mirrored
  by `tests/repository/test_kind_series_mirrors_the_table.py`): each has the terms of the rate model of
  the same name and its own question.
- The weak prior on a kind coefficient is SD 2 on the log-odds scale, the series' value (the author's
  choice); it is not the prior that two independent SD 2 priors on the two log rates imply for their
  difference (SD 2.83).
- The readings are those of the rate series (`visit_rate_statistics`, `visit_rate.slope_readings`), on
  the log-odds scale (a log odds ratio of SWR against No SWR). Their counts along each axis are the events
  of each kind (`swr_events`, `no_swr_events`) and the visits (`kind_axis_counts`); the history curves'
  `past_kind` is `SWR` or `No SWR`.
- A unit where no session has events of both kinds gets a record with the reason in `no_fit`
  (`one_kind_only`). In a unit with such a session beside others, the fitter leaves that session's
  baseline out and drops its rows, counted in `rows_dropped` (the fitter's rule).
- The same fit by mgcv (`gam(is_swr ~ session + s(t_arr) + rew + s(t_leave) + s(L, by = W, pc = ...) x 2,
  family = binomial, method = "REML")`, the weak penalty by `paraPen`) gives the same edf, `rew` and
  history curves to 1e-5 on one synthetic unit
  (`test_event_kind_model.py::test_the_kind_model_matches_mgcv`; the fixture is made by
  `.claude/research/2026-11-20-regression-prototypes/rate_event_kind/compare_kind_to_mgcv.py`). The
  clock curves are centered over the bins here and over the events in mgcv, which moves only a constant
  between a curve and the baselines. The reward-effect curve is not in that check: mgcv has no plain form
  of its constraint.
- Not built here: the held-out score of the kind model.

### The models of the kind

| Kind model | Parent | Adds | Question |
| --- | --- | --- | --- |
| B0 | - | `session` | What share of the events are SWR events in each session? |
| B1 | B0 | `s(t_arr)` | Does the share of SWR events change over the visit? |
| B2 | B1 | `rew` | Is the share of SWR events different after a reward? |
| B3 | B2 | `s(t_arr, by = rew)` | Does the reward's effect on the share change with time since arrival? |
| B4 | B3 | `s(t_leave)` | Does the share change before leaving, beyond what the event rule gives? |
| B6 | B4 | `s(lag, by = H_self) + s(lag, by = H_other)` | Does a past event of either kind change which kind the next event is? |
| Q-history | B6 | `s(log(lag), by = R_past)` | Does reward history beyond this visit's outcome change the share of SWR events? |
| Q-value | B6 | `value` | Is the share of SWR events different at a well the animal expects to pay? |
| Q-surprise | B6 | `value + rew:value` | Does a reward change the share more when it was not expected? |
| Q-drift | B6 | `s(trial)` | Does the share of SWR events change slowly over the session? |
| Q-uncertainty | B6 | `uncert` | Is the share of SWR events different when the animal is unsure about this well? |
| Q-uncertainty-drift | Q-drift | `uncert` | Is the share of SWR events different when the animal is unsure about this well, with the drift over the session in the model? |
| Q-rule-change | B6 | `s(since_rule_change)` | Does the share of SWR events change after the reward rule changes? |
| Q-patch-switch | B6 | `s(since_patch_switch)` | Is the share of SWR events different just after the animal moves to a new patch? |
| joint | B6 | `s(log(lag), by = R_past) + value + rew:value + s(trial) + uncert + s(since_rule_change) + s(since_patch_switch)` | What is each question's effect on the share with every other question's term in the model? |
