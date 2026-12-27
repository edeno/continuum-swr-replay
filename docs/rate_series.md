# The visit rate series: its models

This page mirrors the table of models of the rate series,
`models.MODELS` in `src/continuum_swr_replay/analysis/replay_models/rate/models.py`, which is the
one source. `tests/repository/test_rate_series_mirrors_the_table.py` fails when this table and the code
differ. The decisions behind the series are in
`docs/design/2026-11-20-regression-convention-and-figure04.md`,
thirty-second round (in the git history before `38f03a702`).

## The form

Every model is a Poisson model of the event starts of one kind (SWR or No SWR) in the in-visit at-risk
bins, with the offset `log(exposure)`, fitted once for each animal, each session with its own intercept
(`session`). A fit by recording day is available (`--fit-by animal day`) but not run by default: the series is
fitted per animal (the lead's decision, 2026-12-11), and days are to be shrunk toward their animal once the
models are settled. In mgcv notation:

```r
gam(n_start ~ <terms> + offset(log(exposure)), family = poisson)
```

- `exposure`: a bin's at-risk seconds, the time in which an event start can be recorded: the bin's length
  less the time inside an event of either kind and the dead time after each event's end, `[start, end +
  2 ms)` (`visit_design.visit_timebins`; the lead, 2026-11-30, D35 of the plan: "ok take 4 ms out" at
  14:17, then "Okay 2 ms" at 15:57). An event ends at its last sample above the threshold, `t`; the sample
  at `t + 2 ms` is below it, so the earliest sample that can start the next event is `t + 4 ms`
  (`parameters.NON_LOCAL_MIN_GAP_S`, the minimum gap). A start recorded at a sample stands for a crossing
  of the threshold in the sample interval before it, so a start recorded at `t + 4 ms` stands for a
  crossing in `(t + 2, t + 4]` ms: that interval is at-risk time, and only `(t, t + 2]` ms cannot give a
  recorded start (`parameters.NON_LOCAL_DEAD_TIME_S`, one decode sample, the dead time). The 4 ms is the
  minimum gap, not the dead time. The dead time follows an event of either kind (the risk set is shared).
  So a rate is the starts per second of time in which a start can be recorded. Events closer than the
  minimum gap cannot come from the event rule and are refused; a start at exactly the minimum gap is
  counted, with 2 ms of at-risk time before it.

- `t_arr`: the time since the first poke-in; `t_leave`: the time until the final poke-out. Both curves
  are on the log axis `log(t + 0.1 s)`, knots even on that axis (log time is the lead's decision, D21 of
  the plan; the constant 0.1 s and the sensitivity pair 0.05 and 0.25 s are the author's choice, R7).
  Curves and counts are given in seconds at
  points even on the same axis (dense in the first second; no point at 0, where no bin is); each point's
  count cell is the window around it on the axis.
- The cap on the time since arrival (the lead's decision of 2026-12-06, "Lets try 60 to start";
  `analysis.constants.VISIT_TIME_CAP_S`): a bin or an event later than 60 s after the visit's first
  poke-in is not analyzed. A time at the cap is in, a later one out
  (`event_definition.well_visits.within_visit_time_cap`, the one rule). The design cuts each visit's
  analyzed time at the cap, so no bin lies across it; an event that starts exactly at the cap is counted
  in the bin that ends there (`visit_design.visit_timebins`). The cohort step leaves out the bins after
  the cap last (`visit_cohort.cohort_rows`, counted as `bins_after_visit_time_cap` and
  `events_after_visit_time_cap`): the history, the reward history, the trial counter and the visit
  covariates are made before, so an event after the cap still happened, and no visit's place among the
  session's visits changes. `t_leave` is read from the true final poke-out, so the kept rows of a long
  visit stay on the leaving curve's far plateau. The cap is on the time since arrival, not on the
  visit's length: it uses only the past of each row, while dropping long visits would select on an
  outcome. The reason, from a diagnostic of 2026-12-06 on the session cache (in no summary file): visits
  of 20 to 30 s poke as often as visits of 10 to 20 s, poking fades from 30 s on, and the leaving rate
  drops past 60 s. A count of 2026-12-06 on the pinned draft cohorts (`real-draft6`, which had no cap;
  in no summary file): 18 of the 42 recording days have no bin past 20 s; past 60 s lie 11 % of
  chimi's bins and about 17 % of its SWR and 19 % of its No SWR starts, 3 % of j16's bins and 6 % of
  its starts, under 1 % of peanut's and senor's, and none of wilbur's.
- The arrival curve's basis covers 0 to 60 s with 51 basis functions (`series_form.CLOCK_BASES`, the
  range `analysis.constants.ARRIVAL_RANGE_S`): the
  knots are 0.1333 apart on the log axis, as near as a whole number of intervals gives to the 0.1326 of
  the 43 functions over 0 to 20 s before the cap; only the knot at 0 s is where it was. Its grid has 48
  points (`CLOCK_GRID_POINTS`, one per interval). A run's settings carry the cap and the range together
  (`VisitRateSettings.visit_time_cap_s`, `arrival_range_s`; on the plan's command line
  `--visit-time-cap-s` and `--arrival-range-s`, `none` for no cap), and `series_form.clock_basis` gives
  the basis of a range with the same spacing (43 functions at 20 s). The two sensitivity checks are a cap
  of 20 s with a range of 20 s, and no cap with a range of 20 s (the series before the cap: the rows past
  20 s clamped onto the basis's end). A run records its rules (`rules` in its plan, cohort and fit
  headers: the cap, the range, the active exclusions, the visit end and the intervals run;
  `event_definition.analysis_rules`, [design/2026-12-10-rules-record.md](design/2026-12-10-rules-record.md)):
  its stages refuse to continue it under other rules than its own, and the readers mark the values of a
  run made under other rules than the paper's (a sensitivity run) pending
  (`series_run_reader.series_run_staleness`). Many days have no visit longer than 20 s, and a day's fit holds its
  animal's penalty: past a unit's last row the curve is the straight line of the penalty's null space on
  the log axis, and its band widens with the distance from that row; the fit converges and no basis
  function is left out (`tests/analysis/replay_models/rate/test_unsupported_arrival_basis.py`, on
  simulated data). The figures draw the arrival clock to 8 s (`series_form.DRAWN_CLOCK_ENDS_S`).
- `rew`: 1 from the pump onset of this visit on, 0 before it and 0 on a visit with no reward.
- `s(t_arr, by = rew)`: the reward-effect curve, zero where `rew` is 0 and summing to zero over the
  unit's bins where `rew` is 1 (each bin once, not weighted by its at-risk seconds), so that the
  coefficient of `rew` is the mean reward effect over those bins. `rew` 0 holds two states: a rewarded
  visit before its pump onset, and a visit with no reward. The records and each point of the reward
  effect carry the visits and at-risk seconds of the three states. Where no visit with no reward has
  data, the effect compares the rows after the pump only with those before it; where neither has data
  the penalty sets the curve.
  The reward effect is quoted as `rew_at_event_times` (the lead, 2026-12-01, D51): `rew` plus the curve,
  averaged over the unit's events of the kind (each event once, at the time since arrival of the bin it
  starts in; in the kind model every event). `rew` alone is the average of the log ratio over the unit's
  bins, which weights the first second after arrival, where SWR events are rare and the penalty sets the
  curve: between two real runs one animal's `rew` moved from 0.44 to 0.08 while the curve from 2 s on
  did not move (draft values of the runs' summaries). No claim rests on `rew` alone.
- `R_past`: the outcomes of the ten visits before (lag 1 is the visit before), each +1/2 a reward, -1/2
  an omission and 0 where the session has no such visit, so that no bin is dropped and every model runs
  on the same rows. This is the author's way of carrying out the lead's decision "Keep" (an earlier
  outcome that does not exist counts as neutral); on a bin with all ten known it is the 0/1 coding less
  1/2, a constant the session's intercept takes.
- `trial`: the visit's place among the session's port experiences.
- `s(lag, by = H_self)`, `s(lag, by = H_other)`: the event history (below).
- `well`: the visit's well, one level for each of the six wells (below, "The well").

An animal's fit chooses each curve's stiffness by REML; a day's (or a session's) fit holds the stiffness
its animal's fit chose (lead, 2026-11-29, 14:47: "Animal stiffness"), and keeps its own coefficients.
The loop over the units, each unit's design (built on its own rows by the series' builder) and this rule
are the shared fitter's (`regression.sessions.fit_units`, `sessions.PENALTY_RULES`); the rate
simulation fits by the same code. The
coefficient of `rew` (and of every simple term that is read, the well's levels among them) has the weak penalty, a Normal prior of mean
0 and SD 2 (the weak penalty is the lead's decision, D25 of the plan; the value 2 is the author's
choice). The bands of a unit are conditional on the chosen stiffness (no correction for its choice),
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
| B7 | base | B6 | `well` | yes | Does the rate differ between the wells? |
| Q-history | question | B7 | `s(log(lag), by = R_past)` | yes | Does reward history beyond this visit's outcome matter? |
| Q-value | question | B7 | `value` | yes | Are events more or less frequent at a well the animal expects to pay? |
| Q-surprise | question | B7 | `value + rew:value` | yes | Does a reward change the rate more when it was not expected? |
| Q-relative-value | question | Q-value | `rel_value` | yes | Are events more or less frequent when another patch is expected to pay more than the other well of this patch, beyond this well's own value? |
| Q-drift | question | B7 | `s(trial)` | yes | Does the rate change slowly over the session? |
| Q-uncertainty | question | B7 | `uncert` | yes | Are events more frequent when the animal is unsure about this well? |
| Q-uncertainty-drift | question | Q-drift | `uncert` | yes | Are events more frequent when the animal is unsure about this well, with the drift over the session in the model? |
| Q-rule-change | question | B7 | `s(since_rule_change)` | yes | Does the rate change after the reward rule changes? |
| Q-recency | question | B7 | `s(log(since_visit)) + never_visited` | yes | Does the rate depend on how long ago the animal was last at the well? |
| Q-patch-switch | question | B7 | `s(since_patch_switch)` | yes | Does the rate differ just after the animal moves to a new patch? |
| Q-first-visit | question | B7 | `first_visit` | yes | Is the rate different on the first visit after the animal moves to a new patch? |
| joint | joint | B7 | `s(log(lag), by = R_past) + value + rew:value + s(trial) + s(since_rule_change) + s(log(since_visit)) + never_visited + s(since_patch_switch)` | yes | What is each question's effect with every other question's term in the model? |

The three layers: the base (B0 to B7, a chain), one model for each question (the base and that
question's term), and the joint model (the base and every question's term, less the uncertainty,
`Q-first-visit`'s indicator, which is a point of the curve since the patch switch, and the relative value). The
base model is B7. The joint model has 16 terms; the table has 20 models, and with the variants below the series
has 26.

Uncertainty is not in the joint model (the lead, 2026-12-03, decision D53 of the plan, C14 of the content
plan: one decision for both families). In the behavior model a well's uncertainty, the variance of its reward
belief, is exactly value (1 - value) / (n + 1), with n the belief's evidence count; value is in the model, and
for the visited well n follows the visits since the patch switch (which alone explain about 0.83 of the
uncertainty within a session on the fifth draft's rows, a diagnostic count). `Q-uncertainty` and
`Q-uncertainty-drift` stay as question models read alone (`rate.models.SUPPLEMENTAL` names them:
`series_form.series_models` leaves the terms that only they add out of `joint`). Six variants of `joint`
(`rate.models.VARIANTS`, built by `series_form.variant`; `ALL_MODELS` holds the table and the variants), each
compared with `joint` on held-out data (`series_comparison.variant_comparisons`,
`rate.comparison.SUPPLEMENT_HELDOUT_TERMS` and `PATCH_SWITCH_HELDOUT_TERMS`):

| Variant | Against `joint` | Question |
| --- | --- | --- |
| `joint:unc` | adds `uncert` | Does the uncertainty of the visited well add prediction beyond value and the slow curves? |
| `joint:value-smooth` | `s(value)` in place of `value` (a penalized curve whose limit is the straight line, so the gain is read as nested: `Comparison.replaced`) | Is the effect of value a straight line? |
| `joint:evidence` | adds a slope on the standardized log(n + 1) (`visit_covariates.evidence_count`) | Does the evidence count, the one part of uncertainty that is not value, add prediction? |
| `joint:relative-value` | adds `rel_value` | Does the value of the other patches against the other well of this one add prediction, with every question's term in the model? |
| `joint:before-switch` | adds `s(until_patch_switch)`, a level and a curve over the visits until the next patch switch (0 the last visit in the patch), in the stays that a switch ends | Does the rate change over the last visits before the animal moves to another patch? |
| `joint:first-visit` | `first_visit`, one indicator of the first visit after a patch switch, in place of `s(since_patch_switch)` | Is the effect of a move to a new patch a step on the first visit only? |

The last two are about the patch switch (the lead, 2026-12-11). Stays are short, so a visit just after a switch
is often just before the next one: `joint:before-switch` has both curves, and each is read with the other in the
model. Its curve reads the later visits, as the time until leaving does, so it describes and does not predict
(`TermDefinition.descriptive`); the session's last stay, which no switch ends, is neutral
(`visit_covariates.BEFORE_PATCH_SWITCH`), as the visits before the first switch are for the curve since it.
`joint:first-visit` and `joint` are not nested (a step is not a limit of the curve), so their comparison is a
`rival`: a gain near zero says the step describes the effect as well as the curve does. Whether the step itself
helps is read twice: `Q-first-visit` against `B7`, and `joint:first-visit` against `joint without Q-patch-switch`,
with every other question's term in both models (the one to rely on). No figure draws these.

`joint:value-smooth` and `joint:evidence` are experiments (the lead: "for the variants let's do some experiments there and maybe it'll go in
the supplemental"). The kind model has no variants.

## The event history

B5 and B6 (`analysis/replay_models/rate/event_history.py`). The decisions (lead, 2026-11-29, 18:14 and
18:39): "1. time since event ended is fine" (the lag is from the END of a past event); "3. visit events"
(history counts the past events of the visit, not every past event of the same period of immobility);
"ok" to lags up to 5 s (an event that ended more than 5 s before has no effect in the model).

- The past events of a bin (`visit_design.past_events_in_visit`): the analyzed events of either kind that
  start inside the bin's visit (the selection the models use: `in_visit` and `spans_visit_end`) and ended
  at or before the bin's first at-risk instant (tolerance 1e-5 s), at most 5 s before it. The first
  at-risk instant (`risk_start_s`, `visit_design.visit_timebins`) is the bin's left edge, or, when an
  event of either kind or the dead time after it is ongoing at the left edge, the end of the dead time
  after the chain of events from the edge (an event that starts within 1e-5 s of the end of the dead
  time of the one before continues the chain): the bin's exposure is the time after it. So the event
  whose dead time ends inside a bin is a past event of that bin at the lag of the dead time, 2 ms, and a
  start in that bin after it sees it; no lag is shorter than 2 ms. A start is counted only with at-risk
  time just before it (it lies more than 1e-5 s after its bin's first at-risk instant and after the end
  of the dead time of the event before it), so no event in a counted start's history ends after the
  start. The rule uses only the past: at that instant the event
  has ended and its kind is known. An event of another visit, or one that starts before the first poke-in
  (also in the same stop), is not a past event. Every other covariate (`rew` among them) is read at the
  bin's left edge. The visit rule is the author's reading (R15); the first at-risk instant is the author's
  fuller application of the lead's D30 ("time since event ended"), from 2026-11-30. History crosses excluded time inside a visit (an event before an
  excluded gap is history for the bins after it); an event dropped by the event rule or by the
  excluded-time rule is in neither the history nor the exposure. An event left out only because the
  animal was away from the well during the visit (`time_away`) still happened, as one after the visit-time
  cap did: it is not counted, and stays in the history and blocks its own time (the lead, 2026-12-11;
  `analysis_exclusions.KEPT_IN_HISTORY_REASONS`, in the content series too).
- The axis (the author's reading, R16): a curve over `log(lag + c)`, `c` = one bin, 0.015 s
  (`VisitRateSettings.history_axis_constant_s`; 0.0075 and 0.03 s are the sensitivity pair), a cubic
  P-spline with 20 basis functions (19 coefficients after the zero at 5 s) and knots even on that axis
  from the dead time, 2 ms (`visit_cohort.MIN_LAG_S`), to 5 s, the stiffness chosen by REML in an
  animal's fit and held at a day's. The number of basis functions is the author's. Before the dead time
  was taken out (D35) the axis started at lag 0 (`log(0.015)`); it now starts at 2 ms (`log(0.017)`), with
  the same number of basis functions and knots even on the shorter axis, and covers no lag that cannot
  occur. With the dead time counted as at risk, the bins that hold an event's end had a rate low by the
  dead sample's share (simulation, decode-grid draws at a constant rate: 2.91 against 3.94 per s, a log
  ratio of -0.30; with one sample of dead time 3.93 against 3.95;
  `test_event_history.py::test_a_constant_rate_with_the_dead_time_gives_no_dip_at_short_lags`).
- The term (`terms.SmoothSum`): a bin's history term is the SUM of the curve over its past events of the
  kind within 5 s; B5 for the past events of the kind modeled (`H_self`), B6 for those of the other kind
  (`H_other`). The design column `b` of a bin is the sum of the basis function `b` over its past events,
  computed by a sparse product (no array of bins by past events by basis functions is formed). A bin with
  no past event has 0.
- What the curve's value means: at a lag `l`, the log rate ratio of a bin with one past event of that kind
  at `l` against a bin with no past event of that kind within 5 s, the other terms equal; two past events
  add their two values. The lag is from the event's end to the bin's first at-risk instant. The curve has no sum-to-zero constraint: its level is
  identified against the bins with no past event (every visit's first bins).
- The zero at 5 s (the author's reading of D33, "an event that ended more than 5 s before has no effect in
  the model"; the author's choice, R17, not the lead's words): the curve is held at zero at
  5 s, `f(5 s) = 0`, a linear constraint absorbed into the basis (`terms.SmoothSum(..., zero_at=...)`,
  `pspline.point_constraint`; 19 coefficients from 20 basis functions), so the model has no jump at 5 s.
  The second-order penalty then leaves one direction unpenalized, the straight line on the log axis
  through zero at 5 s (REML's null-space dimension is 1). Without the constraint the unpenalized line
  could turn a real short-lag effect into a long-lag effect of the other sign (simulation: a planted
  `0.8 exp(-lag / 0.3)` was fitted as a line from +0.94 at lag 0 to -0.24 at 5 s with a band that
  excluded zero there; mgcv gave the same; run before the history rule of 2026-11-30, on lags drawn
  directly, so the rule of the bins does not enter it). The scripts and outputs of the simulations that
  this page cites for such numbers were made in the project's untracked scratch folder and are not in the
  repository. With the constraint the band at 4 to 5 s holds zero. The cost: an effect
  that truly lasts to 5 s is pulled to zero near 5 s (simulation: a constant 0.5 is recovered to 2 s and
  fitted as 0.37 at 3 s, 0.18 at 4 s and 0 at 5 s,
  `test_event_history.py::test_an_effect_that_lasts_to_5_s_is_pulled_to_zero_there`). The same fit by
  mgcv (`s(L, by = W, bs = "ps", k = 20, pc = log(5 + c))`) gives the same curve, edf and band.
- What remains of the 15 ms bins: a bin's history is fixed over its at-risk time, so the lag inside a
  bin is resolved to the bin (a kernel that changes within 15 ms is averaged over the bin's at-risk time).
  A bin whose at-risk time is in two pieces (an event starts after its first at-risk instant and at-risk
  time follows the end of its chain inside the bin) is read at the first piece: the event in the middle is history only for the bins after it.
  Such bins are counted (`split_at_risk` on each bin, `bins_selected_split_at_risk` in the cohort counts)
  and not split.
- The counts along the lag axis, in every record (`cohort_counts["axis_counts"][<term>]`,
  `event_history.history_counts`): for each of 30 cells even on the log axis (in s; the number of cells is
  the author's choice), the (bin, past event)
  pairs, the bins and their at-risk seconds, the visits and the past events that contribute; and the bins
  (with their at-risk seconds) that have 0, 1, 2, or 3 or more past events of the kind within 5 s.
  `rate.summaries.history_curves` gives each unit's curves with their pointwise and simultaneous
  bands joined to these counts; `rate.summaries.curve_over_animals` the curve over the animals.
- The arrival curve and the history: events cluster early in a visit, so with events that excite their own
  kind part of the self-excitation can appear in the arrival curve and the reverse (simulation, 6 seeds,
  self-excitation only, forward draws in 1 ms steps: the mean arrival curve over the seeds ran from -0.52
  to +0.29 in B4 and from -0.31 to +0.20 in B6; run before the history rule of 2026-11-30, with the
  history read at the bins' left edges, so it is to be measured again in the validation study).
  The arrival curve is read from B4 and from B6 side by side: `clock_curves` of the two fits of one unit
  concatenate into one table (`pd.concat([clock_curves(b4, seed=0), clock_curves(b6, seed=0)])`; every row
  carries its unit's key, `model` and `term`).
- Timing: a past event that ended by the bin's first at-risk instant is known at that instant; the lag
  columns are in the covariate catalog as known before the outcome on the clock of the bin's first at-risk
  instant (`history_lags_same_kind_s`, `history_lags_other_kind_s`), and the design builder checks them.

### How the same-kind curve is read

The models have no term for a visit's own rate level (the lead's decision, 2026-12-01: "Okay option A"). A
visit with a high level has more events, and the model can only say that the rate of a kind is higher after
an event of that kind. So the same-kind curve is described as **events of a kind cluster within a visit**. It
is not described as one event raising the rate of the next: the fitted curve holds both, and these models
cannot tell them apart. The other-kind curves do not have this error.

What the validation on simulated events measured (simulation numbers; the real visits and covariates, the
events drawn with a visit level of the size the nuisance-structure study fitted; the stored tables of
that study are not in the repository), each with the visit level drawn and, on paired data sets, not drawn:

- the same-kind curve over its truth: 1.15 to 1.17 (SWR) and 1.03 to 1.05 (No SWR) with it, 1.00 to 1.03 and
  0.98 to 1.00 without;
- a planted value slope over its truth, in the model that adds only value: 0.90 (SWR) and 0.92 (No SWR) with
  it, 0.98 and 0.98 without;
- a term that is not there, model with every term, 95 % band or interval excluding zero: 9 % of the animal
  fits and 6 % of the day fits with it, 5 % and 5 % without; over the animals 4 to 5 % with it.

Two cautions follow for every reading of these models: a slope is likely to come out about 8 % too small,
and one animal's interval alone is too narrow. Claims rest on the summary over the animals and on the day
fits. The study that gave the visit level's size states that it is too small by about 35 to 40 %, so the
real errors can be larger than these.

## The well

B7 (the lead, 2026-12-01, D46 of the plan: "I think I am being convinced that there should be a
spatial well term in the rate model"; then "lets skip the simulation check"): one level for each well,
as the last step of the base, so that every question's model and the joint model have it. The reason
given to the lead: in the fits of the model with every term, the observed against the expected event
starts by well differed by up to about 9 standard errors within an animal.

- The covariate (`series_form.WELL`, `visit_well`): the visit's well, the `port` of its port experience
  (`series_form.outcome_columns`; a well visit is at one well, and the port experiences' checks refuse a
  port that is not a well, so every in-visit bin has its well). A model with the term counts its bins
  without one (`bins_missing["visit_well"]`, 0 by construction) and would drop them, as any column
  that is not filled.
- The coding (the author's choice): one 0/1 column per well (`rate.models.WELL_COLUMNS`,
  `at_well_0` to `at_well_5`), each with the weak penalty (SD 2), and no reference well. With each
  session's own baseline the six columns sum to the baselines' columns, so the likelihood does not see
  the levels' mean; the weak penalty, the same on each level, sets it to zero (exactly, when every well
  has its level in the unit). A level
  is read as the well's deviation from the mean of the unit's wells with a level, each well once: the
  log rate ratio of a bin at that well against the mean over the wells, the other terms equal
  (`rate.summaries.WELL_LEVEL_ESTIMANDS`, `well_level_<well>`, with the SE of that contrast).
  The levels are fitted per unit (an animal; a day).
- A well with fewer than five visits in a unit is left out by the support rule (`left_out`
  `support`); its rows stay in the fit with no column of their own, so that well becomes the reference
  of the raw well coefficients and the session baselines fit its rows; the readings are still right,
  because they are re-centered on the unit's wells with a level (nothing reads the baselines)
  (`why_no_value` `coefficient left out: support: at_well_<well>` for the well left out). A unit with
  fewer than two wells with a level has no reading.
- How much the wells differ in a unit: the SD of its levels over its wells with a level, each well once
  (population SD; `WELL_SD`, `well_sd`). It has no variance: its interval is that over the animals. The
  SD is biased upward by estimation noise: E[`well_sd`^2] is the true SD squared plus
  `well_sd_noise_floor` squared, the floor being sqrt(mean(diag(C V C'))) over the unit's wells with a
  level (`WELL_SD_NOISE_FLOOR`). The floor is read beside `well_sd` and is not subtracted from it. It
  differs by unit: about 0.1 at the day unit and about 0.03 at the animal unit (the reviewer's estimate
  from the real event counts, 2026-12-01, not a fitted result; simulation with nothing planted at the
  animal scale: 0.033), so a spread over days and an animal's value are not compared without it.
- The readings: in `values` (`unit_estimands`, every scale: per SD over the bins and per raw unit are
  the same for a 0/1 column, and there is no visit SD, as for `rew`), over the animals for each kind and
  their difference (`summarize_estimands`) and the spread over days. The wells are the same six ports in
  every animal as far as the docs say (one track in one room, the ports numbered by their beam-break
  channel, `data_loaders.constants.POKE_EVENT_TO_WELL`, with the same well-to-patch map;
  [task_description.md](task_description.md)), so each well's level is also summarized over the
  animals; the docs do not say that each animal's rig was wired and placed alike, and the wells' reward
  probabilities change between sessions, so a level is of a place, not of a value. The counts at each
  well (visits, bins and at-risk seconds by reward state) are in each record's `axis_counts` (axis
  `visit_well`).
- The collinearity record has an entry for each level. Each level's `r2` is 1 by construction (the six
  columns and the session baselines are linearly dependent; the penalty identifies the split), so it
  says nothing; what the wells take from another term is seen in that term's entry (for example the
  value's `r2` with the wells in the model).
- Simulation (`test_well_term.py`; the waived study of the term is not this): with levels planted on
  three sessions of 60 visits (B4 with the well), 0.95 of 120 intervals held their truth; with nothing
  planted 0.917 held zero. A value slope of 1 planted with well levels that follow each well's mean
  value is read as 1.04 (SE 0.10) with the well term and 2.64 (SE 0.04) without it.

## The readings of every curve and coefficient

`analysis/replay_models/rate/summaries.py`. Every curve of the series is read in the same four
ways, in the same columns. No window and no single reading point is declared (the lead, 2026-11-29: "I
don't think we have to be arbitrarily setting windows here. We can describe the effect and the
variability."), and no unit is left out for few data: a unit with few data stays, with its counts.

- (a) The unit's curve with its pointwise band and its simultaneous band (`estimate`, `se`,
  `pointwise_low`, `pointwise_high`, `low`, `high`, `critical`), from one function for every curve:
  `clock_curves` (arrival, leaving), `reward_effect_curves`, `lag_curves` (reward history),
  `history_curves` (event history), `drift_curves`, `count_effect_curves` and `count_shape_curves` (since the
  rule change, since the patch switch), `recency_curves` (the trials since the well's previous visit, over the
  rows of a well visited before; the level of a well not visited before is the estimand
  `well_never_visited_before`). Every row names its `term`.
- (b) The counts along the axis, joined to each point: the visits, bins and at-risk seconds of the point's
  cell in each state (`visits_<state>`, `bins_<state>`, `at_risk_s_<state>`; on the reward history's lag
  axis the state is the past outcome); the history curves carry the counts of their lag axis (pairs, bins,
  at-risk seconds, visits, past events).
- (c) The curve over the animals (`curve_over_animals`), on the grid of the unit tables (a curve that both
  kinds have on one grid also has a third `kind`, "SWR minus No SWR": each unit's SWR curve less its No SWR
  curve, summarized as a kind's curve is, as the scalar difference is taken; a unit that one kind lacks is
  counted, and no count column is summed for it; the lead, 2026-12-03): at each point the
  mean of the animals' curves (of day fits: the mean over the animals of each animal's mean over its days),
  with the interval over animals that every scalar of the series has (`regression.units.unit_summary` at the
  point) as the pointwise band, a simultaneous band on the same SD with a critical value for the whole
  curve (the larger of `bands.across_session_band`'s and the pointwise t quantile, so that it contains the
  pointwise band at every point; zero width at a point where every unit has the same value), and the counts
  summed over the units. Curves of other settings are read apart (every curve row carries its fit's
  `settings` id). A unit enters when its curve has a value at every point;
  the others are counted (`n_units_without_value`). With fewer than two animals the bands are NaN. This
  rule (the mean of the five animal curves at each point with the interval over animals) is the author's
  choice, not the lead's words.
- (d) The spread over days inside each animal (`spread_over_days`, day fits only, so only from a run with
  `--fit-by animal day`): each day's curve is the
  day fit's own row, and at each point, per animal, the days with a value, their mean, SD, smallest and
  largest. The days of an animal are fitted at the stiffness its animal fit chose.

The clock curves (the arrival and the leaving curve, `clock_curves`, and the reward effect over the time since
arrival, `reward_effect_curves`) are read and banded only inside the ranges the figures draw,
`series_form.DRAWN_CLOCK_ENDS_S`: 0 to 8 s after arrival, 3 s to 0 before leaving (the lead, 2026-12-10). One
rule, `series_form.in_drawn_range`, serves both series: a unit's simultaneous band takes its critical value
over the grid points inside the range (`series_readings.unit_curve_rows` with the curve's `clock`), the band
over the animals likewise (`curve_over_animals`, for a table with `drawn_end_s`, the range's end, which every
clock curve table carries), and the summary builder reads a clock curve only at its grid points inside the
range (`reported/behavior/rate.py`: `Curve.clock`). Past the range the stored curve and its band (the same
critical value on each point's SE or SD) are kept, and nothing reads or draws them. The reason, from a
diagnostic of 2026-12-10 on the session cache (238 epochs, 43,791 visits, 42 recording days; in no summary
file): every day has visits that reach 8 s after arrival (a median of 28 per day), but only 33 of the 42 days
have a visit at 15 s, 24 at 20 s, 21 at 30 s and 10 at 60 s, so a reading past about 10 s averages days whose
curve there is the model's extension, not data, and a critical value over the whole 0 to 60 s grid widens the
band inside the drawn range for points no figure shows. Each point of a clock curve over the animals also
carries the units with data at or past it (`n_days_reaching`, `n_animals_reaching`: a unit has data there
when a count of the point's cell or a later one is positive). At the animal the days are read from the day
fits' summary of the same curve (`series_readings.with_days_reaching`, since an animal fit's counts are
summed over its days), so `n_days_reaching` comes only from a run with day fits; in a run by animal alone
(the default) it is NaN. The curves on other axes (the lag after a past
event, the visit number, the visits since a patch switch, the trials since a rule change, the reward history's
visits back) keep their grids.

The simple coefficients that are read (`rew`, `rew_at_event_times` (read with the cohort's rows; `rew`'s
scales), `value`, `rew:value`, `uncert`, the levels after a change,
and the well's levels with their SD, above) are read the same way: `unit_estimands(fit, estimand, scale=...)` gives each unit's value with its
variance on one of three scales (per SD over the unit's bins, the fitted coefficient; per raw unit; per SD
over the unit's visits, where recorded; which one is reported is the lead's choice, not made here),
`summarize_estimands` the value over the animals for each kind and for the difference between the kinds,
and `spread_over_days` the spread over days.

In a model with both `value` and `rew:value` (Q-surprise, the joint model), the log rate changes with value
by a, the value's coefficient, while no reward has been delivered, and by a + b after it, b the product's
coefficient (the lead, 2026-12-01, D43). The value part is reported as three numbers, each with its interval
and each on the value's scales (per raw unit of value, per SD of the value over the unit's bins, per SD over
its visits): the value slope in rewarded time, a + b (`value_in_rewarded_time`), the value slope in
unrewarded time, a (`value_in_unrewarded_time`), and their difference, b (`value_rewarded_less_unrewarded`).
On every scale the first is the second plus the third. Nearly all events start in rewarded time, so a and b
are each poorly measured and their errors nearly cancel, while a + b is well measured. Its variance is
var(a) + var(b) + 2 cov(a, b) from the fit's covariance. The older `rew:value` rows stay and are per SD of
the product, not of the value. In the kind model each number is the SWR slope less the No SWR slope. A model
with `value` but no `rew:value` (Q-value) has none of the three: its value slope is one slope for all time.

A value that cannot exist has a recorded reason, and no unit is left out silently. Every unit table
(`unit_estimands` and every curve table) has the column `why_no_value`: empty where the unit has a value,
else `"<reason>: <detail>"` with one reason of `series_form.NO_VALUE_REASONS`, the same vocabulary as
`rate.readings.slope_readings`:

- `fit not kept`: the unit's fit did not converge or has a `no_fit` cause (the detail is the status and the
  cause); a day whose first fit ends at the Newton step limit is one (`sessions.fit_units`,
  `record_step_limit`), and the other days are fitted;
- `term left out`: the unit's design leaves the term out (the detail is the design's reason, for example
  the reward-effect curve of a unit with no row of `rew` 1);
- `coefficient left out`: the fitter left out a coefficient the reading uses (the detail is the fitter's
  reason and the coefficients, for example `support`);
- `no visit SD`: the scale per SD over the visits, where the unit step recorded no such SD;
- `value not finite`: a value that is not finite for no other reason;
- `not in the model`: only in `slope_readings`, for a slope the model does not have (the readings of
  `rate.summaries` refuse such a model).

Each summary over units (`summarize_estimands`, `curve_over_animals`, `spread_over_days`) gives
`n_units_without_value` (in `spread_over_days`, `n_days_without_value`) and the same units counted for each
reason, in one column per reason, `n_without_value_<reason>` (`NO_VALUE_COUNT_COLUMNS`: for example
`n_without_value_fit_not_kept`), each present in every summary and 0 where no unit has that reason. In a
curve, a unit's reason is that of its first point without a value. For the difference between the kinds,
a unit that one kind lacks is counted as `no row of a kind`, and another unit without a difference under
the reason of the first kind (SWR, then No SWR) without a value. A unit without a value whose
`why_no_value` is empty is refused.

The readings over units read a table by one written contract (`rate.summaries`):
`UNIT_KEY_COLUMNS` (the unit's key and `fit_by`), `CURVE_IDENTITY_COLUMNS` (`kind`, `model`, `settings`,
`term`) for a curve table or `VALUE_IDENTITY_COLUMNS` (`kind`, `model`, `settings`, `estimand_id`,
`scale`) for a value table, exactly one of `POINT_COLUMNS` in a curve table, and `VALUE_COLUMNS`
(`estimate`, `why_no_value`). A table that lacks one of them is refused (`require_columns`). The labels
`axis` and `past_kind` are carried where a table has them. The counts summed over the units are the
table's columns of `COUNT_COLUMNS`, each named in full (the axis measures of every family in each state,
and the history's measures), and no other column. A curve point with no counts in a unit that has counts
along the axis is refused: the curve's grid and the counts' grid must match exactly.

## Plain rates

`analysis/replay_models/rate/plain_rates.py` (the lead, 2026-11-29, 03:45: "1 is good.", to "How common is
each kind? Events per second at the wells, for SWR and No SWR events, per animal."). The rows are those of
the series (the cohort step, the shared risk set), the rows of B0. A unit's rate (a session, a day or an
animal) is its events over its at-risk seconds (starts per second of time in which a start can be
recorded, the dead time after each event's end left out), with its events, at-risk seconds, visits and
bins (`plain_rates`); a session's rate is `exp` of its baseline in B0 (tested on synthetic rows). A day and an
animal pool their sessions (events over at-risk seconds, so each session weighs by its at-risk seconds):
the author's choice, over the other form considered, a mean of the session or day rates, which weighs every
session alike. Over the
animals, `summarize_plain_rates` gives the mean of the animals' rates with the t interval over the animals
(`units.summarize_units` at the animal; at a day, the animal-balanced mean of the days' rates). A unit with no
at-risk second has no rate and is counted (`n_units_without_value`, `n_without_value_no_at_risk_time`); a
kind with no unit has a row with every entry and no value.
`summarize_rate_ratio` compares the two kinds within each animal: the animal's No SWR rate over its SWR
rate, which share their at-risk seconds, summarized over the animals on the log scale
(`rate_ratio_plain_no_swr_over_swr` of the behavior summary; the lead, 2026-12-11).

The observed rates by the visits until and since a patch switch (`plain_rates.observed_count_rates`, stored
by the `rates` stage beside the rates over a visit; Figure 4c, the lead, 2026-12-13): each animal's events of
a kind over its at-risk seconds in the visits at each count, the whole visit and every reward state
together, over the visits each count's model curve is about (`series_form.curve_applies`); every count is kept.

The observed rates over a visit (`plain_rates.observed_rates`, stored by the `rates` stage): each animal's
events of a kind over its at-risk seconds in each cell of a visit clock, nothing adjusted, for rewarded visits
(from the pump onset), unrewarded visits and every visit together (`ALL_VISITS`). The cells are of equal width
on a linear clock (`series_form.observed_cells`: 0.5 s on the time since arrival, 0.25 s on the time until
leaving), the same cells as the content family's observed shares. No threshold hides a cell
(`MIN_AT_RISK_S = 0`, a setting of the summary): a cell with at-risk time and no event has a rate of 0, a cell
with no at-risk time has no rate, and the summary over the animals is the mean over the animals with a rate,
with their number (`n_animals_with_value`) (the lead, 2026-12-02: the lines run to the arrival and the leaving
point; thin data is explained in the text). The unrewarded visits are short (median under about 1 s), so the
unrewarded cells after about 2 s rest on few visits.

The events as rasters (`rate/event_rasters.py`, stored by the `rates` stage as `raster_visits` and
`raster_events`): every visit with its length, reward and pump onset, and every counted start with its time
since arrival. Figure S4's second page pools them (`pool_density`: the visits of a reward state sorted by
length, in row-bins of equal numbers of visits; a pixel is the starts per second over the visits still at the
well) and draws one session whole, chosen by a stated rule (`choose_example_session`: the middle animal by
visits, its session nearest its medians).

The rasters by condition (`rate/condition_rasters.py`, drawn by
`scripts/replay_models/rate/draw_condition_rasters.py` with `visualization/condition_raster_pages.py`) are
working views of a run for the lab, not paper figures: no summary or reported value reads them. Twelve pages,
one per question: the rate over the visit (B1, B4), by this visit's reward (B2, B3) and the previous visit's
(lag 1), by the well's expected reward before the outcome (thirds of each animal's visits), by reward and
expected reward (halves), by the uncertainty about the well (thirds), over the session (quarters of each
session's visit numbers, not of its visits by rank), by the trials since a rule change, by the visits since a
move to a new patch and until a move to another, at each well (B7), and after a past event of each kind (B5,
B6). The conditions are masks over the visits, defined once in `condition_pages`. A raster's rows are a
seeded sample of each condition's visits (400 per animal by default), sorted by length, a mark at each counted
start at its bin's clocks (the middle of the bin); under them, each animal's starts per second at risk from
every visit of the condition in cells of 0.5 s on both clocks, and the mean of the animals only in the cells
where every animal has time at risk. The axes end 10 s after arrival (8 s on the two pages of a move between
patches) and 6 s before leaving; the tables store each visit's seconds at risk in 0.25 s cells up to 15 s
after arrival and 8 s before leaving, and an axis must end at a whole number of 0.5 s cells within them. The
rate after a past event is on the history terms' own clock, up to 3 s after the past event's end in cells of
0.1 s: the time from the past event's end (the rows' lists of lags, read where a bin's time at risk starts),
a bin's seconds at risk split over the 0.05 s cells they cover (a bin at risk in two pieces, `split_at_risk`,
is refused; the run pinned on 2026-12-12 has none), beside the rate expected from the time since arrival and
the visit's reward alone (each animal's rate in the bin's 0.5 s cell of the time since arrival, on rewarded
or on unrewarded visits). What they do not show: visits with no expected reward (no behavioral-model row)
are on no page of the value, the uncertainty, the surprise or the rule change; an epoch's first visit is not
on the previous-reward page; the visits before a session's first move to another patch are not on the page
after a move, and those of its last patch are not on the page before a move (the manifest counts, per page,
the visits on none of its rows); with thousands of rows the marks overdraw each other; white in a raster is
not all time at risk (the animal must be still and no event in progress). These views differ from the stored
observed rates (`plain_rates.observed_rates`): a condition is a set of whole visits (a rewarded visit counts
from its arrival, not from its pump onset), the leaving clock's cells are 0.5 s, not 0.25 s, and the mean of
the animals needs every animal, not those with a rate. A stale run is refused; `--draft` draws it with every
page marked. The pages, the tables they are drawn from and, written last, a `manifest.json` (what was read,
whether the pages are a draft and why, the record of the rules of the run's cohorts, the visits on no row of
each page, and every file written with its sha256) are written to the run's `views/condition_rasters/` by
default.

### Content-weighted rates

`content/content_weighted_rates.py`: in each cell of time since arrival (or time until leaving) and each reward
state, the events' summed share on a class of arm per at-risk second: the empirical mark-specific intensity,
with nothing fitted. Each event is matched to the bin of the rate design that counts its start, so the
classes' rates add up exactly to the observed rate of [Plain rates](#plain-rates) (the function raises when
an event is matched to no bin or twice, or when a cell's content differs from its event count). Two
groupings: the current arm against everything else, and the six classes of
`content/plain_shares.arm_classes`. The shares are the content series' (the two families analyze the same
events). The content run's `rates` stage stores them
([content_series.md](content_series.md)); Figure S5 b and i draw them.

## The drop before leaving that the event rule gives

`analysis/replay_models/rate/event_rule_drop.py`. An analyzed event is immobile as a whole and outside
excluded time, so an event that starts in a bin is analyzed only if it ends before the bin's limit: the end
of its stop or the start of the next excluded time. (An event that starts inside a visit and ends after the
final poke-out is analyzed, `spans_visit_end`: the limit is the stop's end, not the poke-out.) So the rate
of analyzed events falls in the last moments of a visit even if the rate of starts does not change. The
model's exposure is not corrected for it (the author's reading R5 of the lead's "Keep the event rule");
the drop is drawn beside the fitted leaving curve, whose shape only has a meaning (it sums to zero over its
unit's rows).

The rule also moves the reward effect, and the model is not corrected for that either (the lead's decision,
2026-12-01, D37). On the simulated events of the validation (the real visits; the same draws with the rule
on and off; the report of that study is not in the repository)
the rule dropped 16 % of the SWR events and 9 % of the No SWR events of unrewarded visits and 4 % and 2 % of
those of rewarded visits, with events that behave the same in both: unrewarded visits are shorter, so more
of their time is close to the end. The reward effect came out larger by 0.041 (SWR) and 0.026 (No SWR) in
log rate ratio, 0.02 to 0.09 by animal. These are simulation numbers. The caution for every reading of the
reward effect: it is likely a few percent too large from the rule, for both kinds, so the error works
against a claim that No SWR events do not rise with reward and is kept in mind for a claim of a small rise.

`expected_drop` gives the drop on the leaving clock from the design alone: the bins' room to their limit
(`bin_rooms`) and the durations of the kind's analyzed events (`event_durations`). The share of a bin's
starts that the rule loses is the mean over the durations of the share of the bin from which an event of
that duration ends past the limit (`lost_share`); in each cell the drop of the log rate is `log(1 - s)`,
`s` the share over the cell's bins weighted by their at-risk seconds. By default the cells are the leaving
curve's, so the drop joins `clock_curves` on `point`. It assumes a constant rate of starts and durations
independent of the start time; the durations of analyzed events are a little short of those of every
event that starts, so the drop is a little small.

What the drop leaves out, so that it is a lower bound of the drop's size: the time that a lost event holds.
A non-local run that the rule drops is dropped whole where the events are detected
(`nonlocal_event_rule.detect_nonlocal_events`, through `immobility.filter_event_intervals_by_speed`, which
keeps only a count in its log), so it is in no label, no event table and no list of dropped events; an event
dropped for excluded time is listed only in the decode frames (`analyzed_time.artifact_event_drops`). Its
time and the dead time after it stay in the at-risk seconds while no analyzed event can start in them, and
lost events of both kinds do this. The lost share itself does not depend on the dead time (an event is
analyzed when it ends before the limit; its dead time need not); only the weights, the bins' at-risk
seconds, leave the dead time out. A simulation in the tests (`test_event_rule_drop.py`, 2 events/s of the kind and 4/s of the other)
pins it: the function gives the observed drop when lost events hold no time, and less than the observed
drop when they do. The drop is not modeled from rates. `expected_drop(..., center=True)` puts the drop on
the leaving curve's centering (less its mean over the unit's bins, each bin once). The mean is over the bins
of the cells with a finite drop: a cell that loses every start (a drop of minus infinity) or has no at-risk
second keeps its value, and its bins are counted in `bins_not_centered`.

The values on the real tables are design counts of the real events, so they are not stated here. The
scripts that gave the drop on the real rows were made in the project's untracked scratch folder and are not
in the repository.

## The visit covariates

Value, uncertainty, the trials since the rule change, the visits since the patch entry, the trials since the
well's previous visit and the relative value of the next choice are one value per well visit
(`analysis/replay_models/visit_covariates.py`), joined to the bins one to one by the cohort step
(`visit_cohort.cohort_rows(..., qvals=...)`); the visit index comes from `series_form.outcome_columns`, the one producer of `trial`. The qvals row of a visit is its stops' trial at
the visited well. On the bins inside a visit every one of them is known (`covariate_timing`,
`in_visit_bin=True`): value, uncertainty, the visits since the patch entry, the trials since the well's
previous visit and the relative value after the choice, the others before it, and `rew` on the bin clock (0
until the pump onset); a post-outcome column such as `rpe_postoutcome` is refused, and at any other grain the
default gate refuses `rew`. The design builder checks every term's timing when it builds it.

- `value`, `uncert`: one slope each, with the weak penalty. The shared fitter enters every continuous
  slope divided by its SD over the unit's bins (the convention's "per SD"), so the prior SD of 2 is in
  that unit. `rate.readings.slope_readings` gives each slope per that SD, per raw unit (probability,
  probability squared) and per SD of the unit's visits, with each SD (the product has no visit SD: `rew`
  is on the bin clock). Which scale is reported is the lead's choice, not made here. Because the weak prior
  acts per SD over the unit's bins, its width in raw units differs between units: it is the prior SD over
  the covariate's SD (the visit SDs of the value per animal are design counts in the thirty-fifth round of
  `docs/design/2026-11-20-regression-convention-and-figure04.md`, in the git history before `38f03a702`).
- `rel_value` (`Q-relative-value` beside the value, and `joint:relative-value`; supplemental): one slope with the
  weak penalty on the value of leaving the patch less the value of staying, for the animal's NEXT choice: the
  larger of the other two patches' mean beliefs (each the mean of its two wells') less the belief about the
  other well of the visited patch, every belief from before this visit's outcome
  (`visit_covariates.next_choice_relative_value`; the content series' `design.relative_value`). It is not the
  table's `relative_value_switch_minus_stay_preoutcome`, which is that of the choice that brought the animal to
  this well. The beliefs about the patches not visited return to 0.5 within a few trials, so it is nearly the
  other well's value with its sign turned. It is missing where the value is, and then neutral, as the value.
- `rew:value`: `rew` times the value less the unit's mean value over its visits, the constant recorded in
  each record (`model_settings["covariate_scale"]`): the standard form, the author's choice, so that
  `rew` stays the reward effect at the unit's mean value. It spans the same model as the raw product;
  only `rew`'s coefficient moves, by the constant times the product's slope.
- `s(since_rule_change)`, `s(since_patch_switch)`: curves (the lead's decision, D27), the stiffness chosen
  by REML, on the axis `log(1 + n)` with the knots even on it, over 0 to 100 trials or visits, clamped
  beyond (the axis and the range are the author's choice). Each has a level as well, a 0/1 term "after the
  session's first real change" (or switch) with the weak penalty, and the curve is centered over the rows
  where it applies, as `rew` and the reward-effect curve (the level is the author's form of D32, R15,
  described to the lead before D32); the total effect (level plus curve) and the level alone are read with
  `rate.summaries.count_effect_curves`. The curve is read alone as well, without its level
  (`rate.summaries.count_shape_curves`; the lead, 2026-12-11): each point against the curve's own mean over
  the bins where it applies. The total effect compares a visit with the visits before the first change, so its
  band holds the level's uncertainty too; the curve alone says how the rate changes over a stay in a patch, or
  with the trials since a rule change. The axis is the author's choice for now, the same idea as log time:
  most visits and any fast change are in the first few trials. Each record holds the counts along the axis (visits, bins and at-risk seconds per cell and
  outcome state, `axis_counts`).
- `s(log(since_visit))` and `never_visited` (`Q-recency`, and in the joint model and every variant of it; the
  lead, 2026-12-27): how long ago the animal was last at the well it is at. The count is the trials since the
  well's visit before the present one (`visit_covariates.trials_since_previous_visit`, the content series'
  count: 2 for the well visited just before, 3 when the animal goes back and forth between the two wells of a
  patch). One curve on its log, clipped to 1 to 200 trials, with the basis of the content series' recency curve
  (`series_form.recency_smooth`) and the stiffness chosen by REML, acts on the visits to a well visited before in
  the session and sums to zero over their rows; `never_visited` is a level, with the weak penalty, on the visits
  to a well not visited before, against the curve's mean. While the animal stays in a patch the count hardly
  varies, but on the first and the second visit after a patch switch the well has gone unvisited for a while, so
  without these terms the curve since the switch (and `first_visit`) can take the recency's effect. The two are
  read with the other in the model: `joint`, and on held-out data `joint` against `joint without Q-recency`.
- The visits before the session's first real rule change and before its
  first patch switch (DECIDED, D32 of the plan, lead, 2026-11-29, 18:14: "neutral - the curve applies only
  after a real change."): they stay in the model, and neither the level nor the curve contributes there.
  So the level after a change is told apart from the drift over the session only by the jump at the
  change. The other form considered, the curve from the session's start, is not built: there the
  rule-change count equals the visit index plus a constant in the session's first block, so in the joint
  model `s(since_rule_change)` and `s(trial)` would be the same curve there. The share of the visits
  before the first real rule change is a design count in the thirty-fifth round of the decision record.
- The models: Q-value, Q-surprise, Q-relative-value, Q-drift, Q-uncertainty, Q-uncertainty-drift, Q-rule-change,
  Q-recency, Q-patch-switch and Q-first-visit have the base B7 and build, as the joint model does (every model of the table builds on
  a synthetic unit, `test_visit_rate_covariates.py::test_every_model_of_the_table_builds_on_a_synthetic_unit`).
  Their own terms are also fitted and tested on B4 (`rate.models.on_b4`, a test path for bins without event
  times, which cannot carry the history terms): on synthetic rows a planted
  slope is recovered, a planted count effect (a lasting level and a fading dip) is recovered as the total
  effect, level included, nothing planted gives a flat estimate, and an independent covariate does not move
  `rew` (`tests/analysis/replay_models/rate/test_visit_rate_covariates.py`). The drift's range is 0 to 300
  visits, the author's number, above the largest visit index of the analyzed visits (a design count in the
  thirty-fifth round of the decision record).
- A unit whose rows cannot give a term (no visit with the covariate, or the covariate the same on every
  visit) gets a record with the reason in `no_fit`; the other units are fitted.

## Missing visit covariates

A visit with no qvals row has no value, uncertainty, relative value or rule-change count. These visits are not
random: most are the session's last analyzed visit (`session_final_visit`), and those are almost all omissions
(design counts in the thirty-fifth round of the decision record), so the missingness depends on the
outcome. Leaving them out would leave out omissions. The author's
reading of the lead's rule, by analogy with D29 ("an earlier outcome that does not exist counts as
neutral"): such a visit stays in every model with the neutral value. Value, uncertainty and relative value get the
unit's mean over its visits (so the centered covariate is 0 there); a missing rule-change count gives no
contribution of its curve. Each record counts these visits, bins and at-risk seconds, in all and by reason
(`cohort_counts["neutral_filled"]`); the counts per animal and reason, with the rewarded share, are in the
provenance of the collinearity gate's tables. The filling is not neutral in content: the filled visits are
almost all omissions, and omission visits have a lower mean value than rewarded ones, so the filled value
is a little high for them; they are a small share of the visits (the design counts are in the
thirty-fifth round of the decision record). The filled bins enter the bin SD by which the fitter scales the
slope, but not the centering constant or the visit SD. No indicator term is added (the author's choice).
The decisions and the author's readings
are in the thirty-second and thirty-third rounds of
`docs/design/2026-11-20-regression-convention-and-figure04.md` (in the git history before `38f03a702`).

## The collinearity gate

`scripts/replay_models/rate/check_visit_covariate_collinearity.py` (its computation in
`rate/visit_covariate_gate.py`) reports, per animal and for all animals, before any fit that reads these terms, on the covariates alone (no event is read): the
within-session correlation of each pair, each covariate's R^2 and VIF from all the others within session
(linear, and with the curve covariates on the model's own bases; the count curves' counts run from the
session's start, without the setting above), and the share of each covariate's
variance that is between sessions. It reports the product of the outcome and the value in the model's
form (centered on the animal's mean) and raw, each as its own rows. It weights each visit once and reads
the whole-visit outcome, while the model weights its bins by their at-risk seconds and reads `rew` on the
bin clock, so the two views differ by that weighting. A visit with a missing covariate is left out of the
gate's measures and counted. Its tables, `models_convention/checks/visit_covariate_gate_{terms,pairs}.parquet`,
are counts and correlations of the design, not results.

## The held-out comparison

The harness (the folds, the loop over folds, the rule for a gain, the summaries) is
`analysis/replay_models/series_comparison.py`, shared with the content series;
`rate/comparison.py` is the rate series' part (`RATE`).

`analysis/replay_models/rate/comparison.py` gives each model's held-out log likelihood in
each unit (an animal or a day) and kind, and from it the gains a reader needs to judge each term
(`COMPARISONS`). A gain is the larger model's held-out log likelihood less the smaller model's: a
positive gain means the larger model predicts the held-out bins better. Each gain is the gain of one
question's own term:

- `step`: each step of the base against the step before (B1 against B0, ..., B7 against B6).
- `alone`: each question's model against its parent: the base B7, and for Q-uncertainty-drift the drift's
  model Q-drift (the uncertainty with the drift in the model) and for Q-relative-value the value's model Q-value.
- `adjusted`: the joint model with the question's own terms against the joint model without them
  (`DROP_ONE`). Value adjusted is the joint model without `rew:value` against the joint model without
  `value` and `rew:value` (no product without its main effect); surprise adjusted is the joint model
  against the joint model without `rew:value`. A question none of whose terms is in the joint model
  (the uncertainty, the relative value) has no adjusted reading; each variant of `joint` is read against `joint`
  (`joint:unc against joint`, and so on). The drop-one models are not models of the table above.
- `rival`: Q-value against Q-history (the lead, 2026-12-01, D39: the arm's value and the reward history
  are two descriptions of the same rewards, compared as models on held-out data). The two models are not
  nested, so the gain is the first model's held-out log likelihood less the second's: a positive gain
  means the value describes the held-out visits better than the reward history, a negative gain the
  reverse, and a gain near zero that the two predict equally well. It is not the gain of a term.
- `group`: the three slow curves together (`SLOW_CURVES`: the drift over the session, the curve after a
  rule change and the curve over a stay in a patch; D41), in two forms: the base with the three curves
  against the base, and the joint model against the joint model without them. Each curve's own gain can
  be small while the three together predict better, because each can stand in for the others.

A held-out row's time since arrival is clamped at the largest time since arrival of its unit's training
rows in the fold, before any model reads it, for every compared model alike
(`series_comparison.clamp_arrival_to_training`): past a unit's last training row the arrival curve is held
only by its penalty, so a held-out row there would score an extrapolation. The score rows count, per
session and fold, the rows clamped and the largest clamp (`n_arrival_clamped`, `max_arrival_clamp_s`: new
columns of the scores table since 2026-12-06). With the cap and the basis both at 60 s the clamp fires
only where a unit's training rows in the fold end before its held-out rows do.

How to read the two (the independent review of 2026-12-01):

- The rival is not a fair race in flexibility: the reward history is a curve over lags with several
  effective coefficients, the value one slope. Under `--penalties held` the curve's stiffness comes from
  the fit that saw the held-out rows, which favors Q-history, so the rival is read under `reml` or
  under both.
- The value comes from a behavior model fitted to each whole session, so it has seen the choices and
  rewards of the held-out visits. That favors Q-value by an amount not measured here.
- The slow curves change over tens of visits and a fold holds out blocks of 5 visits in a row, so the
  training rows on each side of a block carry most of a slow curve across it. The group's gain depends
  on the block length; it is not the gain a curve would have in predicting a new session.

No threshold is applied: every unit gets its value with its counts (held-out events, at-risk seconds,
bins, visits), where a value can exist.

- A gain is the gain of the comparison's own terms (the terms of the larger model that the smaller model
  does not have). A fit that does not have an own term is scored as the smaller model, so the
  difference would be 0 for a term that was not fitted. The rule, in plain words: a session-fold has a
  gain only when both models are scored there, the larger model's training fit has each own term, and
  each term of the smaller model is in both fits or in neither. A fit does not have a term when the
  unit's design leaves it out (no row where a count curve applies, no row with `rew` 1) or when the
  fitter leaves out a coefficient of it (the support rule, no finite maximum); a term with only a part
  of its coefficients is not in the fit. The scores carry, for each model, unit, session and fold, the
  terms the fit does not have, with why (`terms_left_out`, one function for both families:
  `series_comparison.terms_left_out`, from each family's pairs of a key and a term). A session-fold without a gain has no
  value, not 0, and its reason is recorded. A unit's gain is over its session-folds with a gain; the
  number of the others and their reasons are beside it (`n_session_folds_with_gain`,
  `n_session_folds_without_gain`, `why_no_gain_by_session_fold`). A unit with no such session-fold
  has no gain, with the reason (`why_no_gain`). The summary over animals counts the units without a
  value (`n_units_without_value`) and by reason, one column each (`GainColumns.no_gain_reasons`:
  `n_without_value_<reason>`; a unit's reason is the first kind of its `why_no_gain`, else "no held-out
  event", else "value not finite"), the units whose value comes from only a part of their
  session-folds, and the session-folds and rows not used.

- The fold fits: every model of a fold is fitted on one design cache (`rate.fit.prepare_cohort`;
  each design column of the fold's training rows is computed once, for all the models that have its
  term, with the same numbers), dropped with the fold. A fold fit is made without the record's
  collinearity (`fit_visit_rate(..., collinearity=False)`): the score reads a fit's coefficients,
  status, penalties and terms left out, never its collinearity, and the fold fits are not stored. Each
  active term's collinearity entry in a fold fit's record is NaN with `not_measured` saying it was not
  computed (`collinearity.NOT_ASKED`).

- The folds (`visit_folds`, `session_folds`), in plain words: in each session the visits, in their
  order in time, are cut into blocks of `block_visits` consecutive visits (the last block may be
  shorter), and the blocks go to the 5 folds in turn, each session starting the rotation at its place
  among the sessions. So every fold holds blocks from all through the session, a whole visit is in one
  fold, and a session of two visits or more has training rows in every fold. In a short session the
  block is shorter: `max(1, min(block_visits, n_visits // 5))` visits, so that a session of 5 visits or
  more has visits in every fold (the author's choice). A session of fewer than 5 visits has one visit
  per block, each in its own fold; the other folds hold none of its visits, and its score there is
  counted as "no held-out rows".
  `block_visits` 1 gives single visits; None gives each fold one contiguous fifth of the session (5
  parts of `n_visits // 5` or one more visits). The
  rule decides what the gain of a slow term means: with single visits, visit-to-visit noise that is
  correlated over a few visits gives a slow curve a positive gain with nothing planted; with one fifth
  per fold the curve must reach across a whole held-out part of the session (a study whose scripts are
  not in the repository). The default, 5 visits, is
  the lead's decision (2026-11-30): in that study it is the shortest block that removes the false
  gain of single visits, and longer blocks lower a slow term's gain further under slow noise. The well balance of the project's fold rule is not
  used: whole blocks in turn cannot be balanced by well.
- The event history counts past events of the same visit only, so no history crosses a fold
  boundary; the outcomes of earlier visits (the reward-history curve) are observed covariates and are
  used as they are, also when that visit is in another fold.
- Each training fit is the series' fit (`rate.fit.fit_visit_rate`): the same designs, weak penalty
  and per-unit centering. All the models of a comparison are trained and scored on the same rows: the
  rows every compared model reads (the others are counted, `n_bins_not_common` and
  `n_train_bins_not_common`). The constants of the design and of the unit step (the curves' centering,
  the SD that scales a slope, the basis constraints, the neutral value of a missing visit covariate,
  the centering constant of `rew:value`) come from the training rows and are applied unchanged to the
  held-out rows.
- Whether a session's baseline is fitted in a fold is the fitter's support rule (a session with no
  event in its training visits gets none): its held-out rows are then not scored, with the reason, and
  counted. A unit with no training rows in a fold is counted the same way, and so is a unit whose training
  fit the fitter refuses (`UnitFitRefused`; the fitter's message is kept in the reason) and, with the
  penalties chosen again on the training rows at the day, a gain whose two models chose their penalties on
  different rows (the shared harness, `series_comparison`; [content_series.md](content_series.md)).
- The score (the author's choice, R18): the Poisson log likelihood of each held-out bin with the exposure
  offset (with `-log y!`; `Likelihood.log_likelihood`), summed, at the training fit's linear predictor
  (`design.Design.linear_predictor`: a coefficient the fit left out adds nothing; any other coefficient
  that is not finite is an error, never a silent 0); the gain is the difference of two models' sums over the session-folds
  scored in both, in nats and in nats per held-out event.
- Over units (`gain_summary`, the author's choice): the mean over the animals with the project's interval
  (`regression.units.summarize_units`, the reduction of every summary of the series; at the day unit each
  animal weighs once) and the number of animals
  with a positive gain; the counts are summed over the units with a finite value, and the units
  without one are counted. `day_spread` gives the spread over the days inside each animal. Every score
  and gain carries the settings that made it (`n_folds`, `block_visits`, `penalties`).
- SWR against No SWR (the lead, 2026-12-13): each comparison that both kinds have also gets a row of
  `kind` "SWR minus No SWR" (`declared_tests.DIFFERENCE`), as the readings take a coefficient's
  difference (`series_readings.summarize_estimands`): each unit's SWR gain less its No SWR gain, the
  units paired by their key, summarized by the same rule (the mean over the animals with the project's
  interval), with `n_animals_positive` the animals whose difference is above zero. A unit without a
  finite difference is counted with its reason: "no row of a kind" (`n_without_value_no_row_of_a_kind`,
  0 in the kinds' rows) when one kind lacks it, else the reason of the first kind without a value. No
  count is summed for the difference (its count columns are empty). The gains of the mPFC series are of
  one kind and get no such row. A `gain_summary` made before 2026-12-13 has no difference row; the
  `heldout_summary` stage makes it again from the stored scores (no fold is refitted).

The settings (`HeldoutSettings`; R18 and R19 of the plan): 5 folds and the score in nats per held-out event
are the author's choices; the penalties of the curves in a training fit are the lead's (2026-12-02, decision
C13 of the content plan, for rate, content and mPFC from the next draft of each): REML chooses them again in
each fold, `penalties="reml"`, the default. The drafts up to `real-draft5` were made with
`penalties="held"`, which stays available: each is held at the value the full-data fit of the unit's animal chose:
one penalized fit per fold, but the full-data fit has seen the held-out rows, so the stiffness is not held
out, and the leak favors the curve terms (simulation of the review, paired null runs with nothing planted:
the drift curve's gain -0.16 nats held against -0.72 with REML in each fold, a paired difference of +0.56
with SE 0.16 over 10 seeds; the value slope's +0.02;
the script is not in the repository; run on the code of the held-out review, before the folds of blocks of 5 visits, so its
size is to be measured again in the validation study). With `penalties="reml"` (the default) REML chooses them in each fold,
and the fold's fit takes nothing from the full-data fit: its search starts where any fit starts (each curve
at `series_form.START_LOG_PENALTY`), so no full-data fit is made or read; at a day the
day holds its animal's fit on the fold's training rows. Until 2026-12-02 a fold's search started at the
full-data fit's values, to save steps. The fitter does not let such a start hold a curve flat against the
training rows (a warm start that ends at the upper bound with the score rising toward it is rejected and the
grid is searched, `sessions._choose_penalties`), and on the pinned cohort the two starts give the same gains to
1.6e-9 (`test_comparison_unchanged.py`); the start was removed so that the claim does not rest on
that rule (the mPFC family's review found the leak in a search without it). `n_curves_reml_in_unit_fit` counts the curves
whose penalty REML chose in the unit's own fold fit (0 at a day under both settings).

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
  neutral filling of a missing visit covariate (`fit_event_kind`, which runs `rate.fit.fit_visit_rate`
  with the family `KIND_FAMILY`: Bernoulli, no offset).
- The rows (`kind_cohort_from`): one row for each event start that the two rate models count, with its
  start bin's columns (the same cohort step and the same bins). So `rew` and the clocks are those of the
  start bin (`rew` at its left edge: an event that starts in the bin that holds the pump onset has `rew`
  0), and its history is read at the bin's first at-risk instant (an event whose dead time ended inside
  the start bin is a past event at the lag of the dead time, 2 ms), as for the rate models. The rows
  of a session are the two kinds' counted starts; the cohort step checks it and each record holds
  `rows`, `starts_swr` and `starts_no_swr` (`rows` their sum). A record's `n_rows` is the event rows
  fitted, its `n_events` the response's sum (the SWR events); in its cohort counts `bins_<step>` and
  `events_<step>` count event rows, `visits_rewarded` and `visits_omission` the visits with an event, and
  `design_rows` holds the same counts of the bins.
- The design's constants are the rate models' (the author's decision, R19 of the plan, 2026-11-30): each unit's
  design is built on the unit's BIN rows, the rows of its two rate fits (`CohortRows.design_rows`; the
  kind family refuses a cohort without them), and applied to its event rows
  (`rate.fit.unit_rows(covariate_scale=...)` applies the bins' unit constants to the events, as the
  held-out score applies the training rows'). So every curve sums to zero over the unit's bins (the
  reward-effect curve over its bins with `rew` 1, a count curve over those where it applies), a missing
  value or uncertainty is filled with the unit's mean over its visits with bins, `rew:value` is centered
  there, and a slope enters per SD over the unit's bins, the unit in which the weak prior acts. So from B3
  on `rew` alone is the mean reward effect over the unit's rewarded bins, as in the rate models, not over
  its rewarded events (simulation, the reviewer's probe: a planted effect of 1.5 in the first 1.5 s is
  0.245 as a mean over bins and 0.562 as a mean over events;
  the probe's script is not in the repository; run before the history rule of 2026-11-30, which does not enter these means). The rules
  before the fit stay on the event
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
  author's decision, R19 of the plan): the kind model has no B5, whose one curve would be an arbitrary
  one of the two; B7 adds the well after it. The models of the kind are in the table below (`event_kind_model.KIND_MODELS`, mirrored
  by `tests/repository/test_kind_series_mirrors_the_table.py`): each has the terms of the rate model of
  the same name and its own question.
- The weak prior on a kind coefficient is SD 2 on the log-odds scale, the series' value (the author's
  choice); it is not the prior that two independent SD 2 priors on the two log rates imply for their
  difference (SD 2.83).
- The readings are those of the rate series (`rate.summaries`, `rate.readings.slope_readings`), on
  the log-odds scale (a log odds ratio of SWR against No SWR). The kind model's reward effect is read from
  the curve (`rew` plus the reward-effect curve) with its counts, not from `rew` alone: `rew` alone is the
  mean over the unit's rewarded bins, which the kind fit determines poorly where events are few (in
  simulation its standard error was large against the effects it must resolve; the author's decision,
  2026-11-30). Their counts along each axis are the events
  of each kind (`swr_events`, `no_swr_events`) and the visits (`kind_axis_counts`); the history curves'
  `past_kind` is `SWR` or `No SWR`.
- A unit where no session has events of both kinds gets a record with the reason in `no_fit`
  (`one_kind_only`). In a unit with such a session beside others, the fitter leaves that session's
  baseline out and drops its rows, counted in `rows_dropped` (the fitter's rule).
- The same fit by mgcv (`gam(is_swr ~ session + s(t_arr) + rew + s(t_leave) + s(L, by = W, pc = ...) x 2,
  family = binomial, method = "REML")`, the weak penalty by `paraPen`) gives the same edf, `rew` and
  history curves to 1e-5 on one synthetic unit
  (`test_event_kind_model.py::test_the_kind_model_matches_mgcv`; the fixture is made by
  `tests/analysis/replay_models/rate/data/make_mgcv_fixtures.py kind`, the command in its `made_by`). The
  clock curves are centered over the bins here and over the events in mgcv, which moves only a constant
  between a curve and the baselines. The reward-effect curve is not in that check: mgcv has no plain form
  of its constraint.
- The rate model has the same kind of check: one synthetic unit of B5 without the reward-effect curve
  (Poisson with the exposure offset, session baselines, both clock curves, the weakly penalized `rew`,
  the same-kind history sum held at zero at 5 s) fitted by mgcv (`gam(..., family = poisson, method =
  "REML")`) gives the same edf, `rew` and curves to 1e-5
  (`test_fit.py::test_the_rate_model_matches_mgcv`; the fixture is made by
  `tests/analysis/replay_models/rate/data/make_mgcv_fixtures.py b5`, the command in its `made_by`).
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
| B7 | B6 | `well` | Does the share of SWR events differ between the wells? |
| Q-history | B7 | `s(log(lag), by = R_past)` | Does reward history beyond this visit's outcome change the share of SWR events? |
| Q-value | B7 | `value` | Is the share of SWR events different at a well the animal expects to pay? |
| Q-surprise | B7 | `value + rew:value` | Does a reward change the share more when it was not expected? |
| Q-relative-value | Q-value | `rel_value` | Is the share of SWR events different when another patch is expected to pay more than the other well of this patch, beyond this well's own value? |
| Q-drift | B7 | `s(trial)` | Does the share of SWR events change slowly over the session? |
| Q-uncertainty | B7 | `uncert` | Is the share of SWR events different when the animal is unsure about this well? |
| Q-uncertainty-drift | Q-drift | `uncert` | Is the share of SWR events different when the animal is unsure about this well, with the drift over the session in the model? |
| Q-rule-change | B7 | `s(since_rule_change)` | Does the share of SWR events change after the reward rule changes? |
| Q-recency | B7 | `s(log(since_visit)) + never_visited` | Does the share of SWR events depend on how long ago the animal was last at the well? |
| Q-patch-switch | B7 | `s(since_patch_switch)` | Is the share of SWR events different just after the animal moves to a new patch? |
| Q-first-visit | B7 | `first_visit` | Is the share of SWR events different on the first visit after the animal moves to a new patch? |
| joint | B7 | `s(log(lag), by = R_past) + value + rew:value + s(trial) + s(since_rule_change) + s(log(since_visit)) + never_visited + s(since_patch_switch)` | What is each question's effect on the share with every other question's term in the model? |

## Goodness of fit

`analysis/replay_models/rate/checks.py` (`series_checks(fit, cohort)`) gives, for every unit
of a fit of a model of the series, the time-rescaling test over the at-risk time of the unit's visits
joined end to end (no discrete-time correction) and the
residuals (observed less expected event starts) in cells along each covariate of the series
(the visit's well among them, one cell per well),
marked by whether the model has a term on it. Nothing is judged: the tables hold the statistic,
the usual band and the counts. Every bin is in one cell of each axis or counted: a value below an
axis's first cell is refused, and a bin with no cell on an axis is counted in `bins_in_no_cell` (per
axis and reward state), never put in a neighbor cell. The checks also give the influence of each well visit on the fit (`visit_influence`,
`replay_models/visit_influence.py`, shared with the content series): the visit's leverage, its distance and,
for each term, the change of the term in standard-error units when the visit is left out, from one Newton
step at the stored fit with the penalties held
([design/regression_fitter.md](design/regression_fitter.md), "Influence"). The table has one row per unit,
visit and term, with the visit's rows, event starts, at-risk seconds and the time since arrival at its end.
It is a screen and nothing is judged or left out by it; a visit whose removal leaves a coefficient free has
its reason and no change. A unit whose fit is not kept has a row of the
time-rescaling table with every column, as NaN, and `why_no_check`. The checks refuse a cohort whose
kind is not the fit's: the cohorts of the two kinds have the same bins and row counts, so only the
kind tells them apart. The method and its behavior for a correct model (simulation) are in
"Point-process checks" below, with the calibration of the history models under events drawn in
continuous time. No real fit is checked yet.

Each row of the time-rescaling table also holds the grid-hazard columns (`model_checks.grid_hazard`,
`model_checks.GRID_HAZARD_KEYS`): the per-sample hazard `q` of the unit's bins (the fitted rate of the
fit's kind times 0.002 s) at the 50, 90, 99 and 99.9 % quantiles and its largest value, over the bins and
over the bins with a start (`q_rows_<p>`, `q_starts_<p>`), the factor `(1 - exp(-q)) / q` at each
(`factor_rows_<p>`, `factor_starts_<p>`), and the share of the starts in bins with `q` above 0.02 (about 1 %
of bias) and above 0.1 (about 5 %) (`share_starts_q_above_0.02`, `share_starts_q_above_0.1`). They say
whether the grid bites in a fit; no bin is dropped and no fit changes. The grid's bias is set by the hazard
of both kinds together, `Q`; one kind's fit sees only its own `q`, so `Q` is the sum of the two kinds'
columns, bin by bin, which needs both fits.

### What the model assumes on the 2 ms grid

The real starts fall on the decode's 2 ms grid: at most one start per sample, a start recorded at a sample
standing for a crossing in the sample interval before it. The model is a Poisson model with the exposure:
a start's sample interval counts as at-risk time whole. At a per-sample hazard of both kinds together
`Q = (rate of SWR + rate of No SWR) x 0.002 s` the chance of a start in a sample is `1 - exp(-Q)`, while the
model's expected count is `Q`: the expected count is too large by the factor `(1 - exp(-Q)) / Q`, about
`1 - Q / 2`, and the rescaled times of the time-rescaling test are quantized in steps of about `Q`, a floor
under its KS statistic. The kind given an event is not affected: the chance that a start is an SWR event
is `rate of SWR / (rate of SWR + rate of No SWR)` on the grid too.

Simulation (events drawn on the grid by `forward_draw.draw_events` at a constant rate of each kind, the
true model, three sessions of 400 visits, 1,300 to 21,000 starts per session):

| Rate of each kind (per s) | `Q` | Observed / expected | `(1 - exp(-Q)) / Q` | True model's KS | KS band |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.004 | 0.98 to 1.00 | 0.998 | 0.015 to 0.021 | 0.036 to 0.039 |
| 10 | 0.04 | 0.97 to 0.99 | 0.98 | 0.020 to 0.023 | 0.014 to 0.015 |
| 50 | 0.2 | 0.90 to 0.91 | 0.906 | 0.095 | 0.010 to 0.011 |
| 200 | 0.8 | 0.68 to 0.69 | 0.69 | 0.33 | about 0.01 |

At the rates of the real events (about 1 per s) the bias is about 0.2 % and the KS floor about 0.002,
far below the bands. Where the rate reaches about 10 per s or more (for example right after an event, if
the history is strong there) the expected counts are too large and the check reports a misfit that the
model form, not the data, makes. `test_model_checks.py::test_the_true_model_on_the_decode_grid_at_a_high_and_a_low_rate`
pins the limit; the grid-hazard columns say, for each real fit, how many starts lie where it bites.

## Point-process checks

`rate/model_checks.py` checks a fitted rate model as a point process, on a
generic bin frame (one row per bin of one fit: the event count, the fitted
expected count, the piece of time a bin belongs to, and the columns that put
the bins in time order; the module docstring states the interface). Nothing
is judged: each check gives its statistic, the usual reference band and its
counts.

- **The time-rescaling test** (Brown et al. 2002; `rescaled_intervals`,
  `time_rescaling_check`). The rescaled time is the running sum of the
  expected counts, `exp(linear predictor) * exposure`, over the bins in time
  order: it runs only through at-risk time, and the time between two visits
  adds nothing. An interval runs from one start to the next, also from the
  last start of a visit into the next visit. Censored intervals are avoided
  by joining the at-risk time of the visits end to end: only the one tail
  after the unit's last start is left out. With a correct model the intervals
  are then exponential with mean 1, and `1 - exp(-interval)` is uniform. The
  other form (intervals inside each visit, with the correction of Wiener 2003
  for the censored ones) needs the intensity after the next event on the path
  without it, which is not observed, and falls outside its band too often
  (simulation; the module docstring gives the rates).
  `time_rescaling_check` gives the two-sided KS statistic `D` and its band
  `1.36 / sqrt(n_intervals)`; the autocorrelation of the rescaled intervals
  (on the normal scale, its mean subtracted, so that a misfit of scale alone
  is not read as dependence) at lag 1 with the band of one lag
  `1.96 / sqrt(n_intervals)`, and its largest absolute value over lags 1 to
  50 with a simultaneous band (the Sidak level over 50 lags, about
  `3.29 / sqrt(n_intervals)`); and the counts (bins, visits, starts,
  intervals, intervals that cross a visit's end, bins with two or more
  starts, at-risk seconds, the mean and largest expected count).
- **Discrete time.** The bin of a start is at risk only up to the start (the
  design's exposure ends where an event begins), so its expected count is the
  integral of the intensity up to the start and the running sum is the
  continuous-time rescaled time. The discrete-time correction of Haslinger,
  Pipa and Brown (2010) is for bins at risk over their whole length; it does
  not apply to these bins and is not implemented (with it, a true model fell
  outside the band in about 0.2 of the data sets at 4 events per s;
  simulation, module docstring). An event that ends in the bin of its own
  start, and two starts in one bin, are negligible in the calibration runs.
- **The cumulative residual** (`cumulative_residuals`): the running sum of the
  event indicator less the expected count, in time order.
- **Residuals in cells** (`binned_residuals`): the observed minus the expected
  count in each cell of a covariate, and that difference over the square root
  of the summed variance (the expected count for a Poisson model; a Bernoulli
  model gives `p (1 - p)`). A bin whose cell is missing is in no cell and is
  counted (`bins_in_no_cell`); a frame with no bin in a cell is refused.

- **The influence of a well visit** (`regression/influence.py`, the table
  `visit_influence` of the series' checks): each visit's leverage, and the
  change of each term when the visit is left out, from one Newton step at
  the stored fit with the penalties held
  ([design/regression_fitter.md](design/regression_fitter.md), "Influence").

`rate/checks.py` binds these checks to a fit of the rate series
(`series_checks(fit, cohort)`, the fit and the cohort rows it was made from):
for every unit of the fit, one row of the time-rescaling test, and the
residuals along the series' covariates (the two clocks, also split by the
reward state; the reward state; the visit index, the axis of time in the
session; the ten past outcomes; value and uncertainty, in deciles of the
visits' values before any fill, the same for every model; the counts since
the rule change and the patch switch; the trials since the well's previous
visit, with a cell for a well not visited before; the lag of the most recent past event
of each kind and the number of past events; whether the bin holds the end of
an event), each marked `in_model` when the model has a term on it, so that a
term the model lacks is seen. The cells are the curve tables' cells where the
series has a grid.

How to read the residual tables (simulation, 200 data sets of a fitted correct
model; the numbers are in the docstring of `rate/checks.py`): the cells
are under-dispersed (mean squared standardized residual about 0.85), because
the fit estimates the levels the cells sum over, so fewer than 5 % of the
cells are beyond +/- 1.96 and the shares of different axes are not
comparable; +/- 1.96 means little in a cell with a small expected count (such
cells stay, with their counts); and a missing term shows on its own axis and
on the axes of covariates that go with it, so an axis does not say which
term is missing. Each table row has `bins_in_no_cell`, the bins of the unit (and
of the state, on a clock axis split by it) that are in no cell of the axis;
with the cells' `bins` it gives every bin. A unit with no kept fit has every
column of the time-rescaling test (`model_checks.TIME_RESCALING_KEYS`) as NaN
and `why_no_check`. A cohort whose kind is not the fit's is refused. A start within 1e-5 s of the end of the dead time after
the event before it has no at-risk time before it in its bin and is not
counted, while the at-risk time is: a process with many starts back to back
fails the check for that reason, not for its intensity. `series_checks` gives each unit's
`starts_not_at_risk` beside its test (on the real tables the rule drops no
start: the design count is in the thirty-fifth round of
`docs/design/2026-11-20-regression-convention-and-figure04.md`, in the git history before `38f03a702`).

### Calibration of the history models

Simulation only. The scripts of these simulations (a calibration script and, for the left-edge rows,
a copy of the code with that rule) were made in the project's untracked scratch folder and are not in the
repository; the two slow tests named below are the tracked part. Both kinds have the base rate `r` and
self-excitation `a exp(-lag / 0.3)` on the log rate from the ends of the past
events of their own kind in the visit: bounded settings, about 1 event per s
(stronger kernels run away: rates of 1e4 per s and starts back to back that
the design cannot count, so they are not evidence). `true` is the true model in
the model's discrete form on the project's columns (one session of 1,000
visits), `B5` and `B6` are fitted at the animal (three sessions of 200 visits).
Each row: 200 data sets (100 or 40 where marked), the share beyond the 95 %
KS band and beyond the lag-1 band with binomial SEs, the share of starts not
at risk, and for the fitted models the cell of the bins that hold the end of
an SWR (`event_end_in_bin` = `same_kind`): mean z, and share beyond +/- 1.96.

| Source of events | a, r | Case | KS beyond band | Lag 1 beyond band | Starts not at risk | End-bin cell |
| --- | --- | --- | --- | --- | --- | --- |
| continuous time (`ct`) | 1.0, 0.5 | true | 0.075 +/- 0.019 | 0.050 +/- 0.015 | 0.0000 | |
| continuous time | 1.0, 0.5 | B5 | 0.000 | 0.045 +/- 0.015 | 0.0000 | -0.09; 0.005 |
| continuous time | 1.0, 0.5 | B6 | 0.000 | 0.050 +/- 0.015 | 0.0000 | -0.09; 0.005 |
| continuous time | 1.5, 0.3 | true | 0.115 +/- 0.023 | 0.070 +/- 0.018 | 0.0005 | |
| continuous time | 1.5, 0.3 | B5 | 0.005 +/- 0.005 | 0.030 +/- 0.012 | 0.0005 | -0.08; 0.000 |
| continuous time | 1.5, 0.3 | B6 | 0.000 | 0.030 +/- 0.012 | 0.0005 | -0.08; 0.000 |
| project, 1 ms steps, no dead time | 1.0, 0.5 | true | 0.060 +/- 0.017 | 0.045 +/- 0.015 | 0.0000 | |
| project, 1 ms steps, no dead time | 1.5, 0.3 | true | 0.060 +/- 0.017 | 0.050 +/- 0.015 | 0.0009 | |
| project, 1 ms steps, 4 ms dead time | 1.0, 0.5 | true | 0.125 +/- 0.023 | 0.070 +/- 0.018 | 0.0000 | |
| project, 1 ms steps, 4 ms dead time | 1.0, 0.5 | B5 | 0.000 | 0.020 +/- 0.010 | 0.0000 | -1.29; 0.180 |
| project, 1 ms steps, 4 ms dead time | 1.0, 0.5 | B6 | 0.000 | 0.020 +/- 0.010 | 0.0000 | -1.29; 0.180 |
| project, bin grid, no dead time | 1.0, 0.5 | true | 0.045 +/- 0.015 | 0.105 +/- 0.022 | 0.0000 | |
| project, bin grid, no dead time | 1.5, 0.3 | true | 0.035 +/- 0.013 | 0.055 +/- 0.016 | 0.0015 | |
| history at the left edge: continuous time | 1.0, 0.5 | true | 0.065 +/- 0.017 | 0.080 +/- 0.019 | 0.0000 | |
| history at the left edge: continuous time | 1.5, 0.3 | true | 0.495 +/- 0.035 | 0.350 +/- 0.034 | 0.0005 | |
| history at the left edge: project, bin grid, no dead time | 1.5, 0.3 | true (100) | 0.930 +/- 0.026 | 0.830 +/- 0.038 | 0.0014 | |
| history at the left edge: project, 1 ms, 4 ms dead time | 1.0, 0.5 | true (40) | 0.025 +/- 0.025 | 0.025 +/- 0.025 | 0.0000 | |
| history at the left edge: project, 1 ms, 4 ms dead time | 1.5, 0.3 | true (40) | 0.150 +/- 0.056 | 0.075 +/- 0.042 | 0.0000 | |

How to read it:

- The fitted history models are within the band (the fitted KS statistic is
  conservative: about half its band on average), and the end-bin cell is
  centered, under events drawn in continuous time.
- The true model in the model's discrete form is above the nominal share at
  `a` = 1.5 in continuous time (0.115): the model holds the kernel at its value
  at each bin's first at-risk instant over the bin's at-risk time, and a kernel
  that falls 5 % within 15 ms then gives a little too much rate right after
  each event (with the kernel read at the middle of the at-risk time instead,
  the share was 0.065 +/- 0.017 at `a` = 1.0 and 0.025 +/- 0.011 at 1.5 in an
  earlier, stronger setting, `diagnose_ctsim*.txt`). The fitted curve takes
  this in as an average over the bin.
- A dead time after each end (the project simulator's `min_gap_s`, 4 ms, the
  shortest gap in the real tables, a design count in the thirty-fifth round
  of the decision record) was a refractory period the model did not have:
  the true model's form was then beyond the band in 0.125, and the fitted
  models showed it in the end-bin cell (mean z -1.29), not in the KS
  statistic. Since 2026-11-30 (the lead: "ok take 4 ms out", then "Okay 2
  ms") the design takes one sample of dead time (2 ms) out of the at-risk
  time and the history axis starts at it, and the simulators draw on the
  2 ms decode grid with the first start two samples after an end, so the
  truth and the model agree. The rows of
  this table were run before that change and are to be measured again in
  the validation study.
- The rule before 2026-11-30 (history at the bins' left edges) fails clearly
  where the kernel is strong at lag 0 (0.495 to 0.930); with a weak kernel
  or the 4 ms dead time it is not seen by the KS statistic. The slow test
  `test_checks.py::test_the_true_history_model_passes_under_continuous_time_draws`
  pins the present rule on three continuous-time sessions (`a` = 1.5): the KS
  statistic and the end-bin cell, which that older rule fails on each seed (its
  end-bin z had mean +9.0 over 100 sessions, against -0.53 for the present
  rule).

**The cross-kind history** (simulation only). The continuous-time simulator
also takes a cross-kind kernel: the log rate of each kind adds
`b exp(-lag / 0.3)` for each past event of the other kind, the lag from that
event's end. One session of 1,000 visits, the SWR rows, the true model in the
model's discrete form on the project's columns (both kernels at the lags of
`history_lags_same_kind_s` and `history_lags_other_kind_s`, read at each bin's
first at-risk instant), 200 sessions (seeds 9100 to 9299) per row (its script is not in the repository). The mutant reads the
other-kind lags at the bin's left edge (an end inside the bin is not yet
history). Columns: events per s of visit; the share beyond the 95 % KS band
with its binomial SE; the end-in-bin cell of the bins that hold the end of a
No SWR event (`other_kind`): mean z and share beyond +/- 3.

| r, a, b | Events per s | Case | KS beyond band | `other_kind` cell |
| --- | --- | --- | --- | --- |
| 0.3, 0.0, 2.0 | 0.86 | true | 0.105 +/- 0.022 | -0.21; 0.010 |
| 0.3, 0.0, 2.0 | 0.86 | mutant | 0.060 +/- 0.017 | +14.54; 1.000 |
| 0.3, 0.5, 1.5 | 0.78 | true | 0.065 +/- 0.017 | -0.19; 0.000 |
| 0.3, 0.5, 1.5 | 0.78 | mutant | 0.040 +/- 0.014 | +7.15; 0.990 |
| 0.3, 1.0, 1.5 | 1.09 | true | 0.125 +/- 0.023 | -0.72; 0.010 |
| 0.3, 1.0, 1.5 | 1.09 | mutant | 0.325 +/- 0.033 | +18.43; 1.000 |

The share of starts not at risk was at most 0.0023 in every row. The KS
statistic does not see the mutant (its share is not above the true model's);
the `other_kind` cell does, on each session at `b` = 2.0. As for the
self-kernel, the true model's form is above the nominal KS share where the
kernels are strong (0.105 and 0.125): the kernel is held over the bin. The
slow test
`test_checks.py::test_the_true_cross_kind_history_passes_under_continuous_time_draws`
pins the rule at `r, a, b` = 0.3, 0.0, 2.0 on three of these sessions.


## Covariate timing

A model may use a covariate only if its value is known at the time it predicts. The catalog of covariates
(`analysis/behavior/covariates/definitions.py`) records, for each one, when its value is known, and
`analysis/replay_models/covariate_timing.py` reads that record. `covariate_timing.assert_predictor_timing`
refuses, when a model is built, every column that would let the outcome or the future into the predictors:

- A column whose value is set by a future event (the next switch, the next arm) is refused under every rule;
  it can be used only to describe, never to predict, and no series model uses one.
- A column known only after the visit's outcome (a value update, a prediction error) is refused, with two
  exceptions on a time bin inside a well visit (`in_visit_bin=True`): the values of the visited well, which
  are known once the animal has arrived, and an outcome on the bin clock (`reward_this_visit`), which is 0
  until the pump starts.
- A raw session clock (an absolute time in the session) is refused under every rule: only differences
  between clocks mean something.
- A derived or product column is checked through the columns it is made from; a column the catalog does not
  classify is refused, so a new covariate cannot pass by its name alone.

The rate series runs the check on the columns of every term it builds (`rate.models.terms_of`, with
`in_visit_bin=True`; a clock that counts down to the visit's end is marked descriptive). The content series
runs it with the default rule on the columns about each candidate arm that it reads from the event-arm
table (`content_cohort.CANDIDATE_ARM_COLUMNS`: the arm's recency, whether it was ever visited, its value and
its uncertainty), in `content_cohort.content_rows`; its other columns it makes itself from the event's roles
and the session's port experiences.

## The run the figures read

`pinned_runs.RATE_SERIES_RUN` names it: `rebuild-20261212__response-real`, the folder
`<data root>/replay_content/models_rate_series/rebuild-20261212__response-real/` (`paths.rate_series_run_dir()`), and its
held-out stage is `heldout/folds5_block5_reml_models4c48258a/` in that folder (`pinned_runs.RATE_SERIES_HELDOUT`,
`paths.series_heldout_dir("rate")`). These read it: Figures 4 and 6 (`generate_figure04.py`,
`generate_figure06.py`), Supplementary Figures S4 and S5 (`generate_supp_figure04.py`, `generate_supp_figure05.py`),
and the behavior summary's rate values (`reported/behavior/rate.py`, `reported/behavior/inputs.py`). It is the run of
the rebuild of 2026-12-12, on the rebuilt tables; its values are reported (the lead, 2026-12-13), each pending only
for its own reason (a stale table, a unit of the fit without a value), and `make release-check` fails if the
manuscript cites a pending one. (The examples under
"How to run" below are simulated runs, which show the stages on a small cohort; the commands here are those of the real
run.)

The run's plan (`run.json`) records these settings, every one the `plan` command's default: all animals, kinds `swr`,
`no_swr` and `kind`, the 23 models the table and the variants had then (without the recency's terms and the relative
value), fits by `animal`, `--weak-prior-sd` 2.0, `--axis-constant-s` 0.1, `--history-axis-constant-s` 0.015, `--seed` 0
and `--n-draws` 2000; it was planned at commit 8467ec2e with a clean tree. The code now has other models, so it reads
this run's tables and refuses its stored fits (`rate.io.family_digest`): the stages that read a fit need a new run.
The plan command itself is not stored, so it is written here from those settings and `fit_rate_series.py plan --help`.
A plan of the real response needs a clean git tree and `--allow-real-response`; `plan` is its own subcommand
(`fit_rate_series.py --help` lists only `cohort` and `fit`).

```bash
S=scripts/replay_models/rate
python $S/fit_rate_series.py plan --run-id rebuild-20261212 --response real --allow-real-response
R=$CSR_PROCESSED_DATA_DIR/replay_content/models_rate_series/rebuild-20261212__response-real
python scripts/replay_models/launch_series.py --run-dir $R --allow-real-response \
    --stages cohort fit read rates summarize checks checks_summary \
    --gpus <free cards> --workers-per-gpu 4 --cores-per-worker 2 --mem-fraction 0.5 --go
python scripts/replay_models/launch_series.py --run-dir $R --allow-real-response \
    --stages heldout heldout_summary \
    --gpus <free cards> --workers-per-gpu 2 --cores-per-worker 2 --mem-fraction 0.45 --go
python scripts/replay_models/verify_series_fits.py --run-dir $R
```

The launcher flags are those the stored launch scripts (`<run>/launch/*.sh`) recorded: two launches, the first up to
`checks_summary` on one card with four workers of two cores and half of the card's memory, the second the held-out stages
on eight cards with two workers each, and `--collinearity measure` for the fit (the default). The cards and the first
core are the host's. The stages' scripts are `fit_rate_series.py` (`cohort`, `fit`), `read_rate_series.py` (`read`,
`rates`, `summarize`) and `assess_rate_series.py` (`heldout`, `heldout_summary`, `checks`, `checks_summary`); the
launcher runs them. The held-out settings are the scripts' defaults (5 folds, blocks of 5 visits, REML in each fold,
every model a gain reads); that is what the settings folder's name `folds5_block5_reml_models4c48258a` records.
`verify_series_fits.py` checked all 315 stored fits in full and recorded it in the run's `verified_fits.json`.

## How to run

The runner fits the series on the canonical tables and stores the fits and their readings, so that the
figures read them without a new fit (`scripts/replay_models/rate/`, `scripts/README.md`). A run is one
folder, `<data root>/replay_content/models_rate_series/<run id>__response-<response>/`
(`paths.rate_series_root()`). Run the commands from the repository root; the data root is
`$CSR_PROCESSED_DATA_DIR` (see the development guide).

THE RESPONSE. `--response simulated:<scenario>:<seed>` fits events drawn forward in time on the real
visits from a planted truth (`rate.simulation`): in each visit, through its bins, the two kinds start
at a rate that is a baseline, an arrival curve, the reward, the planted effects of the visit covariates, a
visit term and the history of the visit's drawn events (smooth kernels through the band values, a visit
SD and event durations of each animal and kind from the nuisance-structure study), drawn on the 2 ms
decode grid with the first possible start two samples after an event's end (the sample interval before
it at risk, as on the real grid). The planted rate is per sample: a start at a sample has the
probability ``1 - exp(-r * 2 ms)``. At a piece's start the first sample that can start an event is the
first with a whole sample interval inside the piece, so up to one sample of a piece's exposure (about
1 ms per edge on average) cannot hold a drawn start; a piece holds starts in [start, end), as the
design does, so a drawn event that starts on the last sample of a piece, its end, never enters the
tables (with the event rule it crosses the end anyway; without the rule it is counted,
`starts_on_piece_end`). The event rule: a drawn event that is not wholly inside one piece of its
stop's analyzed time is dropped from the tables; this stands for the rule's per-sample form, since a
stop is a stretch in which every sample is immobile. A dropped event still blocks the draw and acts as
history in the draw, as in the real process. The cohort step then makes the rows from the drawn events
that enter the tables, as from real ones: the bins at risk, the exposure, the split bins, the lags, the
counts and the durations are all of the drawn events; only the visits, their bins before any event and
the covariates are real.

The truth is that of the planted hazard of drawn starts BEFORE the event rule (`TRUTH_OF`, a column of
the truth table). The rule drops more events in short visits and near the end of a piece, so the kept
starts' rate differs from the planted one by state: the fit is expected to show it (a `rew` above its
truth), and the scenarios `*_no_event_rule` keep every drawn event in the tables, so that the same
seeds with the rule on and off separate the rule's effect from the model's error. The random streams
are those of the data set's seed, the session and the visit, not of the scenario, so scenarios that
differ only in their planted effects or in the rule share their visit terms and their draws of a visit
differ only where their rates differ.

No scenario plants a well effect: each well's level and their SD have the truth 0, so that the
measures count how often a level looks real with nothing planted. The scenarios are
`rate.simulation.SCENARIOS`: `nothing_planted`; `all_planted` (the effect of every term of the joint model, so not the uncertainty,
at a rate ratio of 1.25, both kinds; `rate.simulation.JOINT_EFFECTS`); `alone_<term>` (one effect; the rows of the confusion
table); `nothing_planted_no_event_rule` and `all_planted_no_event_rule`; `kind_difference` (the joint model's effects
for SWR only, so that the difference between the kinds and the kind model's terms have a truth); and
`nothing_planted_independent` and `all_planted_independent` (no history and no visit term; not in the
core set); and the controls `<scenario>_no_visit_term` of `nothing_planted`, `all_planted` and each
`alone_<term>` (the history is drawn and is the truth, and no visit has its own level; the same random
streams as the scenario with the visit term). The cohort stage stores the planted truth beside the data set, `truth/<animal>.parquet`
(each planted term on the scale and axis of its reading, per unit and kind, the two rates and the kind
model, with `response`, `run_id`, `scenario`, `seed`, `event_rule` and `truth_of`), and every drawn event,
`truth/<animal>.events.parquet` (with whether it enters the tables, the reward state at its start and the
time to its piece's end). A simulated run's bands draw from the data set's seed unless `--seed` is
given. Its outputs are simulation numbers. `--response real` fits the real event starts. It is refused
unless `--allow-real-response` is given as well, at the plan, at every stage and at the launcher. The
response is in the folder's name, in `run.json` and in every output's `.provenance.json` (`response`,
`response_is_real`, `simulated`).

The stages, in order (each piece is one process step; many workers can run one stage at once):

| Stage | Script | One piece | Writes |
| --- | --- | --- | --- |
| `plan` | `fit_rate_series.py` | the run | `run.json`: the response, the animals and their sessions, the kinds, the models, the units, the settings, the input tables' hashes |
| `cohort` | `fit_rate_series.py` | an animal | `cohorts/<animal>__<kind>.cohort.json` and its parts (`.rows.parquet`, the kind model's `.design_rows.parquet`, `.rooms.parquet`, `.arrays.nc`; no pickle, `rate.io.save_cohort`): each session's cohort rows of the kind, made once (the kind model's from the two rates' rows, `event_kind_model.kind_cohort_from`), each bin's room to its limit and the events' durations |
| `fit` | `fit_rate_series.py` | an animal, kind and model | `fits/<animal>__<kind>__<model>__<unit>.fit.json` and its parts (`.units.parquet`, `.records.jsonl`, `.arrays.nc`; no pickle, `series_io.save_fit` with the family's header; a day fit's header names its animal fit's file; each unit's design is built again from the cohort and its terms checked when the fit is read, `rate.io.load_fit`; the full check, which builds the matrix of the rows, in the `checks` and `heldout` stages and in `scripts/replay_models/verify_series_fits.py`, which records per fit that it passed in `verified_fits.json`); the animal first, then (with `--fit-by animal day`) each day holding the animal fit's penalties; a worker keeps one design cache for the animal it fits (both rate kinds) |
| `read` | `read_rate_series.py` | an animal, kind, model and unit | `readings/<piece>/`: `units`, `axis_counts`, `values` (every simple coefficient on every scale), and each curve table the model has, with `why_no_value` |
| `rates` | `read_rate_series.py` | an animal and rate kind | `readings/<piece>/`: `plain_rates`, `observed_rates` (both clocks), `observed_count_rates` (the visits until and since a patch switch), `raster_visits` and `raster_events`, `event_rule_drop` (plain and centered, at the animal and, with day fits, the day) |
| `summarize` | `read_rate_series.py` | the run | `summaries/`: each unit table of every piece in one table, each curve over the animals and (with day fits) its spread over days, the values over the animals (each model, both kinds and their difference) and (with day fits) their spread over days, the plain rates over the animals; `errors.json` |
| `heldout` | `assess_rate_series.py` | an animal, rate kind, unit and fold; under `--penalties held` only, also the full-data animal fit of each compared model that the plan does not hold (an animal, rate kind and model), made once, for which the fold pieces wait (`Family.depends_on`) | `heldout/<settings>/<piece>__fold<k>.parquet`: the fold's held-out scores; under `held`, `heldout/<settings>/full_fits/<animal>__<kind>__<model>.fit.json`; `heldout/<settings>/models.json` (`--n-folds`, default 5; `--block-visits`, default 5; `--penalties`, default `reml`; `--models`, default every model a gain reads; the launcher passes one of these to the workers only when it is given, so the workers' own defaults name the settings folder) |
| `heldout_summary` | `assess_rate_series.py` | the run | `heldout/<settings>/summary/`: the scores of every fold, the gains, their summary over animals and (with day fits) their spread over days. An animal, kind and unit enters with every one of its folds or not at all; a model with no training fit in any fold of one (`series_comparison.refuse_models_never_fitted`) refuses the summary |
| `checks` | `assess_rate_series.py` | an animal, rate kind, model and unit | `checks/<piece>/`: the time-rescaling test, the residual tables and the visit-influence table |
| `checks_summary` | `assess_rate_series.py` | the run | `checks/summary/` |

The stage functions are one set for every family (`series_runner.fit_piece`, `read_piece`,
`summarize_piece`, `checks_piece`, `checks_summary_piece`, run by `stage_main`): a family is a `Family` record
that names its models, its fit, how a fit is stored and read, its reading and checks tables, its scripts and
its planted truth files; a stage whose field the family leaves empty refuses, naming the field. A family may
give its own pieces for a stage (`Family.pieces(plan, stage, tag)`) and say which pieces of the same stage a
piece waits for (`Family.depends_on(plan, piece, tag)`): a worker runs a piece only after the pieces it
depends on are ok, and fails it, naming the parent, when a parent failed, is not planned or has a dead claim.

The rules of resume and failure, as the runner applies them:

- Each piece writes its status, `pieces/<stage>/<piece>.json`: `running` when it starts, then `ok`, or
  `failed` with the error and its traceback; its start and end, the process's peak memory, the device
  (the backend JAX computes on, checked against `--device`), the code (`code`: the commit, and
  `dirty` when a tracked file differs or an untracked file is under `src/` or `scripts/`) and the
  response. Each output is recorded in the status as it is written, with its size, time and SHA-256.
- A piece first removes the outputs its last status records (each by its name, with its provenance
  sidecar and a fit's records), so that a failed rerun leaves no old output to be read.
- A piece reads a source piece (a fit reads its cohort; a reading, the held-out comparison and the
  checks read their fit and cohort) only if the source's status is `ok`, it finished before this piece
  started, and the file is the one its status recorded (the same size and time). Otherwise the reading
  piece fails, and its error names the source piece.
- A finished piece is skipped; `--overwrite` runs it again, once per launch. A failed piece runs again;
  it does not stop the other pieces of its stage, but the stage command then ends with exit status 1,
  and the launcher's driver stops before the next stage.
- A summary (`summarize`, `heldout_summary`, `checks_summary`) reads every planned piece of the stages
  it summarizes and refuses when one is not `ok`, with the list. `--allow-partial` makes a partial
  summary: every summary table then has `partial` true, `animals_planned` and `animals_read` (the
  animals all of whose planned pieces are read), and its provenance lists the pieces not read. A partial
  held-out summary leaves out, whole, an animal, kind and unit with a fold piece not read or with a model
  never fitted, and lists it with why (`units_left_out`): a gain is always over every fold of its unit.
- The plan records the code it was written with (`code`). A run of the real response refuses a dirty
  tree, at the plan and at every stage, and, in the stages that make fits (`cohort`, `fit`, `heldout`), a
  commit other than the plan's; any other response warns and records. The stages that only read what a
  run stored (`read`, `rates`, `summarize`, `checks`, `checks_summary`, `heldout_summary`:
  `STAGES_OF_STORED_OUTPUTS`) may run at a later clean commit, so that a new reading does not force a
  refit (the lead, 2026-12-03); the stage says so and each piece records its commit. `manifest.json`
  lists the distinct code states of the pieces (`code`) beside the plan's.
- A cohort piece refuses input tables or a session cache whose record differs from the plan's.
- Every reading and summary table carries `response` and `run_id`, so that a table copied out of its
  folder still says what it is. The readings are made from the stored fits only.
- `clear-claims --stale-only` removes the claims of this host whose process is gone (the launcher does
  this before each stage); a claim of another host is kept.

One animal, one kind, two models, on the CPU:

```bash
S=scripts/replay_models/rate
python $S/fit_rate_series.py plan --run-id try1 --response simulated:nothing_planted:1 \
    --animals j16 --kinds swr --models B6 joint
R=Processed-Data/replay_content/models_rate_series/try1__response-simulated-nothing_planted-1
python $S/fit_rate_series.py cohort --run-dir $R
taskset -c 0-3 env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    python $S/fit_rate_series.py fit --run-dir $R --device cpu
python $S/read_rate_series.py read --run-dir $R
python $S/read_rate_series.py summarize --run-dir $R
```

Everything, in tmux (`launch_series.py` prints what it will run; `--go` starts it):

```bash
python $S/fit_rate_series.py plan --run-id all1 --response simulated:all_planted:1
R=Processed-Data/replay_content/models_rate_series/all1__response-simulated-all_planted-1
python scripts/replay_models/launch_series.py --run-dir $R --stages cohort fit read rates summarize \
    --workers 16 --cores-per-worker 4 --go
python scripts/replay_models/launch_series.py --run-dir $R --stages fit --gpus 2 3 8 9 --go
python scripts/replay_models/launch_series.py --run-dir $R --stages heldout heldout_summary checks checks_summary \
    --workers 16 --cores-per-worker 4 --go
```

The devices. On the CPU, each worker is pinned to its cores (`taskset`) with `OMP_NUM_THREADS`,
`MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` set to their number; JAX makes its CPU threads from the
cores it is allowed. 2 to 4 cores per process is the efficient size: run more workers, not more cores
per worker. On a GPU (`--device gpu --gpu <index>`; the launcher's `--gpus`), each worker takes one card
(`runs.device.configure_jax_gpu`: `CUDA_VISIBLE_DEVICES` the card's uuid,
`XLA_PYTHON_CLIENT_PREALLOCATE=false`, `--mem-fraction` of the card, 0.5 by default); the launcher
refuses a card in use or with less than `--min-free-gib` free. On a simulated cohort the GPU fit gives
the CPU fit's coefficients to 5e-12 relative (simulation, B6 at the animal and the day).

Workers per card. A fit keeps a card busy for a small part of its time (7 % to 36 % utilization
measured), so the launcher's `--workers-per-gpu N` (1 to 4, default 1) starts N workers on each listed
card, each on its own cores and claiming one slot of the card (`configure_jax_gpu(..., slots=N)`: a
card a whole-card worker such as a decoder holds is refused, and the reverse). The numbers are the same:
each concurrent fit's coefficients equal the single fit's to the bit. Measured on one A100 (synthetic
animal, 2.05 million bins; timings of a simulation): B6 at the animal, 1.14 fits per minute alone, 3.59
with four at once; the joint model, 0.69 alone, 1.35 with two. Above two workers a card the launcher
sets `XLA_PYTHON_CLIENT_ALLOCATOR=platform`: the default allocator keeps about 34 GiB per joint-model fit
(three did not fit on an 80 GB card), the platform allocator holds what is in use (four joint fits in
44 GiB, 2.08 fits per minute) at about 20 % more time per fit. Before it starts, the launcher refuses a
card without room for its N workers (`--gib-per-worker`; by default 34 GiB with the default allocator,
11 GiB with the platform one), naming what uses the card. Each piece status records `workers_per_card`
and `allocator` under `device`.

The collinearity record. `fit_rate_series.py fit --collinearity skip` fits without the records'
collinearity (each term's entry is NaN with `not_measured` saying it was not computed; the piece status
`options` and the provenance say `skip`); every other field of a stored fit is the same, to the bit. No
reading, summary, check or held-out score of the series reads it. A run of the real response refuses
`skip`: the paper's fits keep the diagnostic. The default is `measure`.

What is built once, and what at each fit. A fit's design is built on each unit's own rows (the
standardizations, the sum-to-zero constraints and the knots are the unit's), so a day's or a fold's
design is not rows of the animal's. Within one set of rows, a design column depends only on its term
and on the values of the columns it reads: `rate.fit.PreparedCohort` (`prepare_cohort`) carries a
design cache (`design.DesignCache`) that keeps each smooth's constraint and each term's columns, keyed
by the term and a digest of those values, so a column is computed once for all the models that have
its term, for both kinds where it does not read the kind (the two kinds' rows are the same bins; the
history terms and the response read the kind), and for a unit's design rows and fit rows; a model
whose rows differ (a column it reads is missing on some bins) computes its own. The numbers are those
of the plain cohort, to the bit. A fit given the plain cohort makes a cache for itself, so its pooled
design check and its units' fits read each column once. What each fit still pays: the model rows, the unit step, assembling
its design from the cached columns, the support rule, the fit, the padding and transfer of its design
to the device, and the record (its collinearity reads the fitted weights).

The cost, measured on 2026-11-30 on the real rows of the largest animal (j16, 58 sessions, 2.14 million
SWR bins) with counts drawn on the real rows (an earlier response mode, since removed), on a host shared with other jobs: the cohort piece (all kinds)
33 s and 2.9 GB; a fit piece of B6 (the animal, then its 8 days) 16 min on 4 CPU cores and 4.1 min on
one A100 (13.7 GB of the card), the joint model 35 min on 4 cores and 5.3 min on the card; each piece
21 to 26 GB of host memory; reading a fit 3 to 5 s. Each fit is 0.6 to 6 MB on disk, a cohort file
0.8 GB per kind. The held-out comparison fits each compared model again in each of the 5 folds, so it
costs several times the fit stage (not measured).

THE MEASURES of a validation are read from the stored readings, summaries and truth of many simulated
runs, with no new fit (`rate/validation/measures.py`, tested; a measuring script that takes the run folders and an output folder):
per scenario, model, kind (the two rates, their difference over the animals, and the kind model), unit
and term, never pooled over models, with `n` the data sets x units or the data sets: the share of
readings whose band or interval excludes zero where the truth is zero (`exclusion`, the simultaneous
band anywhere, the pointwise band anywhere and the pointwise share, with Wilson intervals); bias, error,
pointwise and whole-curve coverage and, where the truth is not zero, the detection at the planted size
(`recovery`); the same along the axis (`along_axis`), the readings without a value by reason
(`no_value`) and the same over the animals against the mean truth of the units the summary used. A
curve's measures are on the points with data, beside the whole grid (`grid_`). The command also writes
the event rule's drop by reward state and time to the piece's end (`event_rule_drop`); `check_draw.py`
checks the drawn events and `plot_measures.py` draws one figure per model.

What the summaries are for the kind model (the rows of `kind` "SWR given an event"):
`<curve table>__over_animals__<unit>` is `rate.summaries.curve_over_animals` of the kind model's
unit curves, each on the log-odds scale of SWR against No SWR (for example the clock curves, each
summing to zero over its unit's bins, and the reward effect, `rew` plus its curve), the mean of the
animals' curves with the interval over the animals; `<curve table>__spread_over_days` and
`values__spread_over_days` are `spread_over_days` of the kind model's day fits (a run with
`--fit-by animal day` only). These are the readings
(c) and (d) of the series, which the kind model has as the rate models do. The kind model's simple
coefficients have no value over the animals: `summarize_estimands` is defined for the two rate kinds and
their difference, and the runner writes none for one kind. What the lead would have to decide for it:
whether the kind model's coefficients (`rew` and the slopes, on the log-odds scale) are summarized over
the animals at all, and if so, with the series' interval over animals (`units.unit_summary`) as each rate
kind is, or not (the rate kinds' difference already answers the same question by another estimate).

What the runner does not do: a held-out score of the kind model (not built) and the checks of the kind
model (not built). The held-out comparison of a piece reads one animal's sessions: the folds' rotation
starts at each session's place among the animal's sessions.

## Reported values

`reported/behavior/rate.py` adds the rate series' results to the behavior summary
(`paper/reported/behavior.json`, keys `rate_*`). It reads the stored summaries of the pinned run
(`pinned_runs.RATE_SERIES_RUN`, `summaries/`) and the held-out stage's `gain_summary`
(`pinned_runs.RATE_SERIES_HELDOUT`); it picks rows and counts its inputs, and computes nothing. A value is
pending when a table it reads was made on other tables than the current ones, or when its summary row has a unit of
the fit without a value; `make release-check` fails if the manuscript cites a pending value. The run is no longer
marked as a draft (the lead, 2026-12-13: it is the run of the rebuilt tables). The reward
on this visit is given as `rew_at_event_times` (D51). A curve is read at a few declared grid points
(`rate.CURVES`, with the reason for each set): places to read a curve, not analysis windows; the bounds are
those of the simultaneous band. A curve on a visit clock declares its clock and is read only at its grid points
inside the clock's drawn range (above, "The readings of every curve and coefficient"): its first, middle and
last point are those of the drawn range, and a time is read at the nearest grid point inside it; a run
summarized before 2026-12-10 (no `drawn_end_s`) is refused as an older design. The held-out terms of S4p (Figure 4j until the figures were regrouped on 2026-12-04) are declared once
(`rate.comparison.HELDOUT_TERMS`; the variants of `joint` against `joint` in
`SUPPLEMENT_HELDOUT_TERMS`, for the supplement), for the figure and the summary; Figure 4f and Figure 6d
(Figure 6f until 2026-12-17, Figure 5e until 2026-12-04) draw the terms their text tests (`FIGURE4_HELDOUT_TERMS`, `FIGURE6_HELDOUT_TERMS`);
Figure 4f also draws the curve over the visits since a patch switch in the joint model (`joint` against
`joint without Q-patch-switch`, the first of `PATCH_SWITCH_HELDOUT_TERMS`), with Figure 4e's step on the first
visit after a switch (`joint:first-visit`) and Figure 4c's observed rates by the visits until and since a
switch (`plain_rates.observed_count_rates`, the `rates` stage; the lead, 2026-12-13). Two numbers the text will need are
not in a stored table yet: the event rule's drop over the animals (`event_rule_drop.drop_over_animals`, to be
written at the `summarize` stage) and the held-out gain of B3 against B1 in a stored `gain_summary` (the
stored one predates that comparison; `rate_heldout_terms_not_stored` names it).

Each held-out term is read for each kind (`rate_heldout_<word>_swr`, `_no_swr`) and for SWR less No SWR
(`rate_heldout_<word>_difference`, with `_low`, `_high`, `_animals_positive` and `_animals`: each animal's
difference in held-out gain, then summarized, the summary's "SWR minus No SWR" row). A stored
`gain_summary` without that row (made before 2026-12-13) gives the kinds' values; the terms whose
difference it lacks are counted and named in `rate_heldout_differences_not_stored`, as a term the summary
lacks is.
