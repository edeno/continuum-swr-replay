# Phase 5c — The rate series: one model step for each question

[← back to PLAN.md](PLAN.md) · [overview](overview.md) · [designs](designs.md#rate-design)

Branch: `rate-reward-form` (worktree `/cumulus/edeno/continuum-swr-replay-rate-form`, tip 21b04ddc when this
was written), or a branch from it. CPU only. One task = one worker = a few small commits.

This phase replaces the reading of Phase 5a's model A (declared window tests) by a **series of models**, each
step added for one question. It brings forward what Phase 5b planned for the uncertainty covariates and what
Phase 11 planned for the event-history terms. Where this file and those phases disagree, this file holds.

## Requirement of the whole phase (lead, 2026-11-29, 05:32 PST)

"We really need to make sure we are removing old models and that our definitions are consistent with the
content models so that we are asking and answering scientific questions that the reader understands and isn't
deceived by"

How this phase carries it out (the author's reading, NOT the lead's words):

- (a) One shared table of definitions that the rate series and the content model both read: task 0, before any
  design builder.
- (b) Retiring the old rate models is a **gate** of the phase (task 12), enforced by a check, not an optional
  last task.
- (c) Every curve and number the series reports carries, in its name and in its figure, what it measures and
  its known limit: the clocks that count down use the future and describe only; the drop expected from the
  event rule; where the data are (counts along the axis); value and uncertainty that cannot be told apart if
  the collinearity gate says so. Tasks 7, 8, 9 and the figure apply it; a reported value without its limit in
  its description fails review.

## Decisions this phase applies (lead, 2026-11-29, PST)

The quoted words are the lead's. Do not paraphrase them in a decision record; copy them.

| # | Decision | The lead's words |
| --- | --- | --- |
| D1 | Nothing is left out before the last step; a threshold is a setting of the final summary, default none | 01:55: "First, let's not exclude anything until the end so that we can change our mind with thresholds. I prefer not to exclude if at still y possible" (a typo; read "if at all possible") |
| D2 | No declared time windows for the reward effect: the curve and its variability | 02:56: "I don't think we have to be arbitrarily setting windows here. We can describe the effect and the variability." |
| D3 | The same for the rise after arrival and the drop before leaving | 03:00: "Yes" (to: "Should they get the same treatment: show the curve and its variability, with no window?") |
| D4 | Simulations are judged both by how often an interval excludes zero and by recovery of the planted curve and band | 03:03: "I think both work" |
| D5 | The work is on the rate model; the content model is on hold | 03:33: "Let's focus on the rate model" |
| D6 | Plain rates of each kind are reported | 03:45: "1 is good." (1 = "How common is each kind? Events per second at the wells, for SWR and No SWR events, per animal.") |
| D7 | History terms are in the same model family as the clocks and the outcome, not a separate family | 03:57: "One model is fine." |
| D8 | One risk set shared by both kinds, and the SWR against No SWR comparison also asked by a model of the kind given an event | 04:24: "Ok" (to: "the shared risk set, and the direct model of the kind for the SWR against No SWR comparison") |
| D9 | The event rule (an event is immobile as a whole) is not changed | 05:12: "Keep the event rule" |
| D10 | A series of models by question; the old rate models may be retired | 05:22: "I'm open to retiring the old model but I think best practice is to build a series of models based on the questions we are interested in" |
| D11 | The series below, with value and uncertainty added | 05:25: "This list sounds good. We should probably understand how uncertainty and value affect rate as well"; 05:30: "This makes sense" (to steps 8 to 10) |
| D12 | The outcome of a bin is THIS visit's outcome, acting from the moment it is known (a reward: the pump onset; an omission: arrival + 0.30 s or the final poke-out, whichever is first). Earlier outcomes belong to the reward history (step 7) | "this makes sense" (to that statement; after the lead asked "Is it standard for this visits outcome to be what people mean? What do they do in RL?") |
| D13 | The series in the form shown to the lead (the R notation below), with step 3 = the shared arrival curve plus a reward-effect curve | "ok, lets use this set of models" |
| D14 | Simulations on the real covariates, not the real outcomes, are used to learn whether the effects can be told apart and whether the covariates are the right ones | "lets think about how the simulation can be used to help us understand if we can distinguish effects (using the real data, but not the real outcomes) and whether we have the right covariates. If we have severely collinear covariates for example that wouldn't help us understand the effects." |
| D15 | Planning simulations are short | "the trickiest ones are the arrival outcome interactions and the uncertainty, value etc ones. We also need to make sure these simulations don't take forever, we just want to use them for planning and understanding the models" |
| D16 | Both fitters may be used in the studies | "we aren't we using our own fitter?", then "you can use our fitter and mgcv" |
| D17 | The long REML comparison is stopped; the nuisance structure of the real events (how strongly events cluster, how much the rate differs between visits) may be fitted to make the synthetic noise realistic. The author's stated scope: no effect of reward, value or time is read from that fit | 08:17: "Stop reml, you can fit the nuisance structure" |
| D18 | The stiffness of a curve is chosen by the fit (REML), not fixed by a target of the author | 10:19: "Agree with reml, Log times makes sense if we expect a sharp rise? is that right?" (REML agreed; the log time axis was a question back, answered by the author; it is decided only when the lead says so) |
| D19 | A drift over the session (a smooth of the trial number) is its own step of the series, before uncertainty; the uncertainty step is reported with and without it | 10:19: "own step" (to: "its own step with both readings reported, or no drift term?") |
| D20 | Events that follow each other after a short gap are not joined: the events stay as the event rule makes them | 10:19: "events stay as they are" |
| D21 | The curves over time since arrival (the shared curve and the reward-effect curve) and over time until leaving are fitted on a log time axis, and log time is the DEFAULT of the series: every reported fit, curve and simulation uses it | 10:24: "Okay let's try log time"; 10:36: "No make log time the default" (after the author had written that plain time "stays one setting away": the author's framing as a trial was wrong) |
| D22 | The old rate code is retired now; it does not wait for the series' real fits | 11:10: "I want to retire the old code" (after the author reported that the old per-bin rate ladder still has one risk set per kind and was only "on the list to retire when the series replaces it") |
| D23 | Of the old analyses whose question no step asks (the author's list of six, 11:40): rates outside the well visits are retired; the clock "time since the animal became still" is retired; the old task variables and the old forms of value and uncertainty are to be considered for a question worth asking; the rate of the events of the SWR detector and the MUA detector is kept as a comparison; the dwell question is kept | 11:59: "1. Retire 2. Retire 3. Let's consider if anything is worth asking 4. Let's consider if anything is worth asking 5. This is an interesting comparison 6. Ok" (a seventh line was left empty) |
| D24 | Two more questions are asked: does the rate change after the reward rule changes (trials since the covert change), and on the first visits after a patch switch | 12:08: "Both questions make sense to ask" |
| D25 | The weak penalty stays on the reward level and on every simple coefficient that is read (the decision of 2026-11-23 holds) | 12:08: "I think weak penalty is good to keep things bounded to plausible levels and stable" |
| D26 | The models are not one chain that grows term by term. Three layers: a base model (the structure of a visit), one model for each question (the base plus that question's term), and one joint model with every term; each effect is reported alone and adjusted for the others | 12:08: "I guess one question is if all of these need to keep growing the same model? Is it best to have one big model?"; 12:13: "Ok" (to the author's three layers and "Do you want this structure?") |
| D27 | The two new terms are curves: a curve over the trials since the reward rule changed, and a curve over the trials since a patch switch | 12:45: "Curve for both new terms" (to: the form "can be a straight slope, a step, or a short curve") |
| D28 | The fit of one recording day takes the stiffness of each curve from the fit of its animal (same model, same kind); the day keeps its own curve | 14:47: "Animal stiffness" (to: "for the fit of one recording day, its own stiffness or its animal's?") |
| D29 | The first ten visits of a session stay in every model; an earlier outcome that does not exist counts as neutral, neither reward nor omission | 15:07: "Keep" (to: "Drop them: every model leaves out the first ten visits of each session" or "Keep them: every model uses all visits, and an earlier outcome that does not exist counts as neutral, neither reward nor omission") |
| D30 | In the event-history terms the time is measured from the END of a past event | 18:14: "1. time since event ended is fine" |
| D31 | The event-history terms count the past events of the VISIT, not every past event of the same period of immobility | 18:14: "3. visit events" (to: "every past event in the same period of immobility, also one that happened just before the animal poked in. The other option is to count only events inside the visit.") |
| D32 | For the rule-change and patch-switch terms, the visits before the first real change of a session are neutral | 18:14: "neutral - the curve applies only after a real change." (after the author had described neutral as two parts: a level after a real change, and the curve) |
| D33 | The event-history curves cover lags up to 5 s; an event that ended more than 5 s before has no effect in the model | 18:14: "2. would 10 s be longer than most stops?"; 18:39: "ok" (to the author's counts, 31 % of visits longer than 5 s and 1.4 % longer than 10 s, and "Do you agree with 5 s?") |
| D34 | The held-out comparison holds out short blocks of 5 consecutive visits, spread over each session | 2026-11-30 03:39: "Short blocks of 5 is fine" (to the author's table of the gain with nothing planted for single visits, blocks of 5, 10 and 20 and one long piece, and the recommendation of blocks of 5) |
| D35 | After an event's end, the first decode sample (2 ms) is not at-risk time, after an event of either kind: only it cannot give a recorded start, since a start recorded at the next possible sample (4 ms after the end) stands for a crossing of the threshold in the 2 ms before it. The 4 ms is the minimum gap between events (a closer start is refused), not the dead time. The history curves start at 2 ms | 2026-11-30 14:17: "ok take 4 ms out" (to the question of 07:10 on the 4 ms after an event's end in which no start can be recorded); 15:57: "Okay 2 ms" (to the author's finding that with 4 ms taken out a start exactly 4 ms after an end has no at-risk time before it and is not counted, and that one sample is the time the decode grid cannot start an event) |
| D36 | The rate models get no term for a visit's own rate level now. The same-kind history curve is described as "events cluster within a visit", not as "one event raises the rate of the next"; the paper states two cautions from the simulation (slopes come out about 8 % too small; one animal's interval alone is too narrow); claims rest on the summary over the 5 animals and on the day fits. A visit term in the model is a later option, needed only for a claim that an event raises the rate of the next | 2026-12-01 02:54: "Okay run the control" (to: 5 simulated data sets with the visit level switched off); 03:44: "Okay option A" (to: A, keep the model, change the words, state the cautions, claims on the summary over animals and the day fits; B, add a level for each visit to the model first and run the validation again; after the control showed, on simulated data, that the unmodeled visit level gives the same-kind history error, most of the shrink of the value slope and the false positives of the animal fits) |
| D37 | The exposure is not corrected for the event rule (the author's reading R5 is now the lead's decision). The paper states the caution from the simulation: the event rule drops more events in unrewarded visits, so the reward effect comes out a few percent too large (about 4 % for SWR and 3 % for No SWR as a rate ratio, 2 to 9 % by animal, on simulated events). The error pushes both kinds up: it works against a claim that No SWR events do not rise with reward and is kept in mind for a claim of a small rise. Decided before any real fit is read | 2026-12-01 03:50: "A" (to: A, keep the model and state the caution; B, correct each moment's at-risk time by the share of events the rule would drop there, with a check on simulated data first, under the assumption that event durations do not depend on reward) |
| D38 | The rate models get no term for the well for now. The residuals of the real-data trial by well are kept as a diagnostic, and the caution is stated: value and uncertainty are quantities of a well, so a plain difference between wells can pass as their effect | 2026-12-01 05:20: "1. I don't want a well term for now" (to the author's proposal to add a level for each well to the base model, after the trial on one animal, peanut, showed observed against expected starts by well up to 8.8 standard errors apart in the model with every term; a diagnostic of one animal) |
| D39 | Value and reward history are read as two descriptions of one thing: each is reported alone, the two question models are compared on held-out data, and the value slope of the model with every term is called "value beyond the last 10 rewards". The held-out comparison is checked on simulated data before it carries a claim | 2026-12-01 05:26: "2b. A", "2c. A", "2d. A", "3. B" (to the author's options of 05:22) |
| D40 | The uncertainty is reported from the model with every term only, as "uncertainty beyond time in the patch, time since a rule change, drift, value and recent rewards". The uncertainty-only models are not reported as an uncertainty effect (their numbers may stand in a supplementary table, marked as not readable alone): on simulated data they report an uncertainty effect in nearly every animal fit when value, reward x value, the reward history or the patch-switch effect is the only true one | 2026-12-01 05:26: "2b. A", "2c. A", "2d. A", "3. B" (to the author's options of 05:22) |
| D41 | The three slow curves (drift over the session, trials since a rule change, visits since a patch switch) are also read as a group: one comparison on held-out data of the model with the three against the model without them; the single curves are described without a claim of which one carries the effect | 2026-12-01 05:26: "2b. A", "2c. A", "2d. A", "3. B" (to the author's options of 05:22) |
| D42 | Many tests: a Benjamini-Hochberg correction over the question terms and the three outcomes (SWR, No SWR, their difference) at the summary over animals; the raw and the corrected values are both shown. OPEN: the p-value of a curve is not defined yet (the author brings it as its own question) | 2026-12-01 05:26: "2b. A", "2c. A", "2d. A", "3. B" (to the author's options of 05:22) |
| D43 | The value part of a model with `rew:value` is reported as three numbers, each with its interval: the value slope in rewarded time (the coefficient of value plus that of the product), the value slope in unrewarded time (the coefficient of value) and their difference (the coefficient of the product). The fit is not changed. The paper says where a slope is poorly measured (for SWR events, the slope in unrewarded time and the difference: few SWR events start without a reward) | 2026-12-01 05:34: "do A for 2a" (to: A, report the three; B, keep "value" and "reward x value"; after the real-data trial on one animal showed the two reported coefficients' errors cancel almost exactly, a diagnostic) |
| D44 | The first-exposure sessions (the epoch register's `first_exposure`: every well pays with certainty for 100 trials, then with probability 0.5 for 100) are left out of the paper's cohort (every analysis, not the behavior models only), for comparability. A learning effect beyond them (a change of the event rate over the days after the first exposure) is to be captured if it is there | 2026-12-01 07:38: "1. agree on leaving out the first exposure sessions where reward is guaranteed for comparability. if there's a learning effect on top of that, that would be interesting to capture" (after the report that the misfit of the first recording day in chimi, j16 and wilbur is the first-exposure session, in which the SWR rate is high and falls within the session; descriptive numbers of the draft tables); 07:42: "we should be consistent about which sessions we analyze throughout the paper" (to the author's first plan to leave them out of the behavior models only): so the rule is a cohort rule of the whole paper, made in the epoch register, and the event tables, the figures and the reported numbers follow it at the rebuild |
| D45 | Sustained low-amplitude noise on a subset of tetrodes, as in the first 60 s of senor 2020-11-02 epoch 10_r5 (the decode sits on two fixed places and flips between local and non-local; the artifact mask marks only two instants there), is caught by the artifact detector at the rebuild; the tables are not changed by hand before it | 2026-12-01 07:38: "2. lets catch this kind of noise on rebuild" (to: mask the 60 s by hand now, or extend the artifact detector in the rebuild with these 60 s as its test case) |
| D46 | The rate models get a term for the well: one level for each well, as a new step of the base model after the event history, so that every question model and the model with every term has it (this replaces D38). It is built and fitted without a simulation check of its own | 2026-12-01 07:43: "I think I am being convinced that there should be a spatial well term in the rate model"; 07:45: "lets skip the simulation check" (to the author's plan: one level per well fitted per animal and per day with the weak penalty of the simple coefficients, as a new base step, checked first on simulated data with planted well levels) |
| D47 | The artifact detector gets two rules at the rebuild (D45): (1) a rule on the reference electrode itself (its spike-band level far above its usual level masks the time for every tetrode referenced to it); (2) rule N2 for faults not on a reference (per tetrode and second, the count of marks that are the same size on all four channels, on at least the step rule's number of tetrodes, for at least 5 s), with a threshold of 15 per second; the three reference-set SWRs inside the known noise of senor 2020-11-02 10_r5 are left out of N2's calibration. The tetrodes that carry such marks all day are sized as a separate question. Before the rules are built the lead wants to know how much they exclude across all sessions and whether each flagged stretch is believed to be noise | 2026-12-01 08:17: "1. ok 2. ok 3. 15 4. ok" and "I want to know how much this rule would exclude across all the sessions and whether we believe it is noise" (after the wide-band check showed the noise of senor 2020-11-02 10_r5 is on reference electrode 17) |
| D48 | The sizing of D47's two rules over all sessions was shown (diagnostic counts of the scan, scratch `noise_rules_cohort/`: 76 s of 310,906 s of analyzed time, 104 events, two analyzed epochs, all in senor; each of the four flagged stretches judged noise) and the rules stand for the rebuild. The reference rule as sized: the reference's 600 to 6000 Hz robust SD per 1 s window over its day median; a core of 5 or more windows in a row at 2 times or more, extended while at 1.5 times or more, blocks 2 or fewer windows apart merged, the block widened by 1 s, masked for every tetrode on that reference (the thresholds are the author's proposal from the distribution over 1.17 million windows: the 99.9th percentile is 1.82). In addition, chimi 2020-02-23 tetrodes 1, 3, 7 and 8, whose marks are the reference electrode's signal for the whole day (0.90 to 0.98 of each mark's value is the reference; 71 to 94 % of marks coincide across tetrodes), are left out of that day's decode at the rebuild (18 of 22 tetrodes remain) | 2026-12-01 09:16: "For chimi, option A" (to: leave the four tetrodes out of that day's decode at the rebuild, or keep them) |
| D49 | Tests: work is not held for whole-suite runs; the tests of what changed are run and the work goes on | 2026-12-01 09:08: "Let's not delay based on the tests. Just run the targeted tests" |
| D50 | Figure 4 shows the reward effect on this visit as its curve over time since arrival (rewarded over unrewarded, each kind), in the main figure; no claim rests on the single reward level, which averages the log ratio over the whole visit, the first second included, where there are almost no SWR events and the curve is not determined (between the runs real-draft1 and real-draft3 the level of one animal moved from 0.44 to 0.08 while the curve from 2 s on did not move; draft values of the runs' summaries) | 2026-12-01 10:28: "yes" (to: "I propose to show the reward effect in the main figure as this curve, in place of or beside panel a. You moved that curve to the supplement this morning ... Do you agree?") |
| D51 | Figure 4's first two panels show the observed event rates (events per at-risk second) over time since arrival, rewarded against unrewarded visits, one panel for each kind; they replace the reward ratio curve and the time-course panel. The other panels stay ratios from the model (an effect that is small, or tangled with another, needs the model). The model's reward ratio curve is in the supplement. The single reward level (the level at the center of the reward-by-time curve) is drawn nowhere; the one number quoted in the text is the reward curve averaged over the times at which events of the kind start (a new reading of the same fits; no time window) | 2026-12-01 10:38: "I think the problem with a is that it looks quite noisy and hard to interpret"; 10:37: "I don't know if we should move the single level to the supplement"; 10:42: "would all the figure show the raw rate? is the ratio more effective for some of them?"; 10:43: "ok" (to the proposal: raw rates in panels a and b, ratios elsewhere, the model's version in the supplement, one number in the text defined over the events' times and the present level not drawn) |
| D52 | The long stays at a well and the visit rule stay as they are (a well visit runs from the first poke-in to the final poke-out at the well; nothing is cut, split or left out). The cross-validation panel shows every held-out visit, and the text notes that one animal's negative gain for the reward on this visit comes from one long stay. Shown to the lead before the decision (diagnostics): the two odd session-folds are single visits of 17 and 18 minutes at one well (j16 2021-07-06 12_r6, chimi 2020-02-14 06_r3), checked on the video (the animal is at the well throughout; still in the first, moving in place in the last third of the second); the model's arrival clock is flat past 20 s; 26 of 43,791 visits are longer than 60 s and hold 8 % of the events (most of them chimi's); 68 visits have more than 1 s further than 25 cm from the well, and 175 of 66,525 events start there | 2026-12-01 14:30: "I think C is fine. we can just note the cause is a long stay." (C was: "Change nothing, state it in the methods"; for the panel: "the left panel with that caption note") |
| D53 | The uncertainty slope leaves the rate series' main model (`joint`) and the kind model's; it stays as a supplemental comparison (`joint:unc`), with the experimental variants `joint:value-smooth` and `joint:evidence`. The decision and its reasons are the content plan's C14 (one decision for both families) | 2026-12-03 02:36 (C14 of `phase-6c-content-series.md`) |
| D54 | The rebuild does not decode every session again. A stored decode is kept when its own inputs are unchanged (its artifact mask and its tetrodes); only the sessions that the noise rules (D47) or the tetrode exclusion (D48) change are decoded again. This needs a change of the resume check (`event_definition/decode_masks.require_saved_decode_masks`, which today refuses a decode made with another artifact or SWR run): the check compares the session's own mask and tetrode set | 2026-12-03 02:48: "I don't want to re decode all." (to: all 238 sessions, about 84 GPU-hours recorded for the last full decode, or only the sessions that change) |
| D55 | Figures 2 and 3 (and the events summary) use the same events as the rate and content regressions. Today they differ in two ways (counts on the present tables, diagnostic): the four first-exposure sessions (2,675 of the figures' 69,200 events; D44 takes them out of the whole paper at the rebuild), and 28 No SWR events that start at a still period's first instant, which the rate design cannot count (reason `stop_start`) and the content series therefore leaves out; the regressions' 66,497 events (29,787 SWR, 36,710 No SWR) are all among the figures'. The form (the author's proposal, confirmed by the lead 2026-12-03 03:06, "Shared event makes sense"): one shared selection of "the events the paper analyzes" (starts inside a well visit, in an analyzed session, counted by the rate design), recorded in the canonical event table at the rebuild and used by the figures, the summaries and both series, with a test that the sets are equal | 2026-12-03 02:48: "We should make sure figure 2,3 use the same events as the rate and content regressions" |

**The author's readings (NOT the lead's words; state them as such wherever they are written):**

- R19. From the four reviews of step 2 (2026-11-29/30), the author's decisions in the fix rounds:
  (a) HISTORY RULE CHANGED: a bin's history is taken at the bin's first at-risk instant, not at its left edge,
  so the event that ends inside a bin is a past event of that bin at lag 0 (D30 applied fully; told to the lead
  2026-11-30 00:15 as a correction of the "stated and kept" of 21:50; evidence, simulation: with excitation at
  short lags and events drawn at 1 ms the true model in the old form failed the time-rescaling check in 62 of
  100 data sets, 4 of 100 on the bin grid). (b) The kind model takes every design constant (centering, means,
  SDs) from the unit's BIN rows, as the rate fits do, so each term has one definition in both; in the kind
  model the two history curves enter together as one step (no B5 for the kind). (c) Held-out gains: each gain
  is the gain of the question's own term (value adjusted = joint without `rew:value` against joint without
  `value` and `rew:value`); both models of a gain are trained on the same rows; the default of the penalties in
  a fold ("held" or a warm-started REML search) is decided from the measured cost. (d) The time-rescaling
  check runs over the at-risk time of the visits joined end to end, with no discrete-time correction
  (confirmed by the review's derivation and its runs with the true model: 0.050 +/- 0.011 rejected at 0.5/s,
  simulation). (e) The drop that the event rule gives before leaving also has a blocking part (a lost event
  still occupies at-risk time): counted if the lost events' times can be read, else stated as a lower bound.
  The fold rule was the lead's to decide: D34 (blocks of 5 visits; `block_visits`).
- R18. Step 2's readings (2026-11-29, the briefs of the four workers; each is a setting or one function, told
  to the lead when its first table is shown): 5 folds; a fold's fit holds the penalties of the full-data fit of
  the unit's animal (the rule of R12; a setting allows the REML search in each fold); the held-out score is nats
  per held-out event; "adjusted" for value leaves out `value` and `rew:value` together, for surprise `rew:value`
  only; a unit's plain rate is its events over its at-risk seconds, and over animals the mean of the five
  animals' rates with the project's interval; a curve over animals is the mean of the animals' curves at each
  grid point with that interval, the spread over days is each day's curve and the SD over days per animal; in
  the kind model the history terms are by the past event's kind (past SWR, past No SWR).
- R17. D33 in the code after the review of the history terms: the history curve is HELD AT ZERO at 5 s
  (`SmoothSum(zero_at=)`, `pspline.point_constraint`; mgcv's `pc=` gives the same curve). Reason: without it
  the model steps from f(5 s) to 0, and where REML chose the straight line a planted short-lag effect gave a
  false effect of the opposite sign at long lags (simulation: -0.24 +/- 0.12 at 5 s). Cost, stated in the
  docs: an effect that truly lasts to 5 s is pulled to zero there (simulation, constant 0.5 planted: 0.36 at
  3 s, 0.18 at 4 s). Told to the lead 2026-11-29 21:50. Also from that review: a start in the same 15 ms bin
  as the previous event's end sees no history of it (the left-edge rule; design counts: 285 of 48,748
  consecutive pairs; 0.39 % of at-risk time), so below about 50 ms a sharp effect is attenuated (kept,
  documented, pinned by a slow test); self-excitation leaks into the arrival curve, so the arrival curve is
  read from B4 and from B6 side by side.
- R15. D31 in the code: a past event counts as history for a bin when it is an analyzed event of the same
  visit (it starts inside the visit: the selection the models already use) and it ended at or before the bin's
  left edge; `visit_design.past_events_in_stop` (history within a stop, task 1) is changed to this rule and
  renamed. D32 in the code: a 0/1 level "after a real change" with the weak penalty plus the curve centered on
  the rows where it applies (the review of the wired terms showed that the curve alone hides a lasting shift).
- R16. D33 with D30 and D31: the history curve is a function of log(lag + c) from the past event's end, c = one
  bin (0.015 s; the author's number, with 0.0075 and 0.03 s as the sensitivity pair), knots even on that axis
  to 5 s, stiffness by REML; a bin's history term is the sum of the curve over the past events of its visit.

- R13. D29 in the code: a past outcome is coded +1/2 (reward), -1/2 (omission), 0 (does not exist or is not
  known), so "neutral" is exactly halfway; on bins with all ten lags known this is the 0/1 coding up to a
  constant in the session's intercept. Every model of the series runs on the same rows; the counts record how
  many bins and visits have a known outcome at each lag.
- R14. From the review of the layers (2026-11-29): a unit with no omission visit still gets a reward-effect
  curve (the bins before the pump on rewarded visits are `rew` = 0 too). By D1 nothing is refused; every record
  stores the visits and at-risk seconds along the axis in three states (rewarded after the pump, rewarded
  before the pump, omission visit). The bands of one unit are conditional on the penalties REML chose (no
  correction is implemented); the docs say so.

- R12. D28 in the code: the animal's fit of a model chooses the penalties by REML; each of its days (and a
  session fit, if one is run) is then fitted with those log penalties held (`VisitRateSettings.held_log_penalties`),
  and the record says where they came from. Evidence the lead had (simulation): with about 500 events in a
  session REML made the curve nearly a straight line on the log axis. This also answers the OPEN row on
  day-to-day variability in part: the spread over days is the spread of separate day fits at one stiffness.

- R10. With D25, each unit's curves are centered on that unit's own rows (not on the rows of every session in
  the run), so that a unit's fit does not depend on the other units (the review of task 2, H1). This is how
  the design is built, not a change of the model; task 3 does it and pins it with the test that today documents
  the dependence. The new columns of D24 (`trials_since_block_change`, `is_periswitch_post`) are stored in
  `qvals_table`; their steps get the timing check, the collinearity gate and the planning simulation of task 5.
- R11. D26's layers are as in "The series" below; which terms are in the base is the author's proposal that the
  lead accepted as a list (12:13 "Ok"): session, arrival curve, reward-effect curve, leaving curve, event history.

- R9. D23 retires the old CODE of all five old rate models (D22); what D23 keeps is questions. Item 5: the
  series is fitted, with the same steps and the same visits, to the events of the SWR detector and of the MUA
  detector as a comparison (a task to add after task 11; the old per-stop code for it goes). Item 6: the dwell
  values (`stop_statistics.dwell_statistics`, `still_immobile_fraction`, 8 values) stay until they are rebuilt
  at the visit grain. Items 3 and 4: covariates-only evidence (2026-11-29; within-session R^2 of each old
  variable on the series' covariates, 43,116 trials, no event read): switch-minus-stay value 0.91, absolute
  surprise 1.00, size of the belief update 0.80, programmed reward probability of the well 0.48 (these are
  the series' value, surprise and outcome in other words); trials since the reward rule changed 0.06 (0.32
  with the drift), just after a patch switch 0.16, mean uncertainty over all wells 0.04 but 88 % of its
  variance is between sessions. The author's candidates for a new step, for the lead to decide: after the
  reward rule changes; the first visits after a patch switch.

- R8. D22's scope is every old rate model of task 12 (the per-stop family, the per-bin ladder, the history
  models, the SWR-contrast rate model, the uncertainty rate model) with its specs, runners, reported values,
  docs and figure panels; a value or panel that loses its source becomes pending until a step of the series
  gives it (the lead, 2026-11-20: "pending is fine"). Task 12's removal is brought forward: the inventory
  first, then the removal, before tasks 3 to 11. What the new series reuses is moved, not deleted (the
  point-process checks for task 13, the lag basis for task 4). An old analysis whose question no step of the
  series asks is listed for the lead before it is removed (the lead, 2026-10-17: uncited is not unneeded).
  The content model's old code is not in this scope (D5).

- R7. D21's axis is `log(t + c)` with c = 0.1 s, and c = 0.05 and 0.25 s as the sensitivity check (the author's
  numbers, from `.claude/research/2026-11-20-regression-prototypes/rate_logtime_penalty/REPORT.md`: simulation,
  the constant matters little in that range). The axis is a setting of task 3 whose default is log time (D21); no plain-time reading is reported beside it
  unless the lead asks for one.

- R1. Value = the belief about the visited well before the outcome: `reward_belief_mean_chosen_arm_preoutcome`
  (`tables/covariate_registry.py:234`). Not the value of switching minus staying. `model_specs.py:1045-1046`
  records that this column and the switch-minus-stay value are collinear at r = 0.90: the gate of task 5 reports it.
- R2. Uncertainty = the variance of that same belief: `reward_belief_variance_chosen_arm_preoutcome`
  (`covariate_registry.py:306-311`), the quantity the content model reads per candidate arm.
- R3. Step 10 is the product of the outcome and value (`rew:value`), as in the series the lead accepted (D13).
  The stored surprise (`rpe_postoutcome`, `covariate_registry.py:232`) equals the outcome minus value exactly on
  these visits (measured: `.claude/research/2026-11-20-regression-prototypes/rate_value_collinearity/`), so beside
  the outcome and value it is no column of its own.
- R4. A step is judged by held-out likelihood with folds that are **blocks of trials within each session**
  (`regression/folds.py: trial_folds`), and both gains are reported: step-wise (against the step before) and
  drop-one (against the full model). Folds over whole sessions are wrong here: each session has its own
  baseline, so a held-out session has no baseline to be scored with (the author's first wording was wrong;
  corrected with the lead).
- R5. D9 is read as: the drop expected from the event rule is drawn beside the fitted leaving curve, and the
  exposure is not corrected in the model (told to the lead, 05:12; not contradicted).
- R6. D1's scope is the models' thresholds, not the cohort rules (excluded epochs, which visits are analyzed).

## The series

Same bins (in-visit, C4), same shared risk set (task 1), same fitting rules for every model; one fit per unit
(`fit_by` animal and day) and per kind. Three layers (D26). Curves over time are on the log time axis (D21),
their stiffness is chosen by REML (D18); every simple coefficient that is read has the weak penalty (D25); each
unit's curves are centered on the unit's own rows (R10).

**Layer 1, the base: the structure of a visit.** A short chain; each step needs the ones before it.

| Step | Term added | Question |
| --- | --- | --- |
| B0 | session baseline only | How common is each kind? |
| B1 | curve of time since arrival, `s(t_arr)` | Does the rate change over the visit? |
| B2 | outcome `rew` (D12), one constant ratio | Is the rate different after a reward? |
| B3 | the reward-effect curve `s(t_arr, by = rew)` (replaces B2's one number; D13) | Does the reward effect change with time since arrival? |
| B4 | curve of time until leaving, `s(t_leave)` | Does the rate change before leaving, beyond what the event rule gives? |
| B5 | history of the same kind, `s(lag, by = H_self)` | Do events of a kind come in clusters? |
| B6 | history of the other kind, `s(lag, by = H_other)` | Does one kind follow the other? |

The base model is B6 (all of the above).

**Layer 2, one model for each question: the base plus that question's term.**

| Model | Term added to the base | Question |
| --- | --- | --- |
| Q-history | curve over the last ten outcomes, `s(log(lag), by = R_past)` | Does reward history beyond this visit's outcome matter? |
| Q-value | value of the visited well (R1) | Are events more or less frequent at a well the animal expects to pay? |
| Q-surprise | value and `rew:value` (R3) | Does a reward change the rate more when it was not expected? |
| Q-drift | drift over the session, `s(trial)` (D19) | Does the rate change slowly over the session? |
| Q-uncertainty | uncertainty of the belief about the visited well (R2); also fitted with the drift (D19) | Are events more frequent when the animal is unsure about this well? |
| Q-rule-change | a curve over the trials since the reward rule changed, `s(since_rule_change)` (D24, D27; column `trials_since_block_change`) | Does the rate change after the reward rule changes? |
| Q-patch-switch | a curve over the trials since the animal moved to the present patch, `s(since_patch_switch)` (D24, D27) | Does the rate differ just after the animal moves to a new patch? |

**Layer 3, the joint model:** the base plus every term of layer 2.

For each question the reader gets two readings of the same term: alone (its layer 2 model) and adjusted for the
others (the joint model), each with its held-out gain (against the base; and the loss when the term is left
out of the joint model). Where the two differ, the text names the covariate that takes the effect (the
collinearity gate of task 5 and the planning simulation's confusion table say which).

Beside the series: the model of the kind given an event (task 8), with the same layers.

The form the lead accepted on 2026-11-29 (D13), in mgcv notation, was a chain M0 to M10; D26 regroups the same
terms (M0 to M6 are B0 to B6; M7 is Q-history; M8 Q-value; M8b Q-drift; M9 Q-uncertainty; M10 Q-surprise):

```r
gam(n_start ~ <terms> + offset(log(exposure)), family = poisson)
base:            session + s(t_arr) + s(t_arr, by = rew) + s(t_leave) + s(lag, by = H_self) + s(lag, by = H_other)
Q-history:       base + s(log(lag), by = R_past)
Q-value:         base + value
Q-surprise:      base + value + rew:value
Q-drift:         base + s(trial)
Q-uncertainty:   base + uncert            # and: base + s(trial) + uncert
Q-rule-change:   base + s(since_rule_change)
Q-patch-switch:  base + s(since_patch_switch)
joint:           base + every term above
# the kind, on events only:
gam(is_swr ~ <terms>, family = binomial)
```

`n_start`: event starts of the kind in a bin. `exposure`: seconds of the bin with no non-local event of either
kind ongoing. `t_arr`: time since the first poke-in, `t_leave`: time until the final poke-out, both on the log
axis `log(t + 0.1 s)` (R7). `rew`: 1 from the pump onset of this visit on, else 0 (D12). `H_self`, `H_other`:
past events. `R_past`: the outcomes of the ten visits before (lag 1 = the visit before). `value`, `uncert`: R1, R2.
Q-rule-change and Q-patch-switch are curves (D27), with the stiffness chosen by REML as for every curve. The
author's readings: the patch-switch curve runs over the trials AFTER the switch only (the trials before a switch
use the future and belong to the stay-or-leave model); its axis is the count of trials since the animal entered
the present patch, to be built or read (`periswitch_index_trials` is stored for a window around a switch: task
5 checks its range and builds the full count if needed); the range and scale of both axes are settled with the
counts along the axis and the planning simulation.

What the planning simulation showed (simulation numbers, not results;
`.claude/research/2026-11-20-regression-prototypes/rate_series_planning_sim/`): the slopes (value, uncertainty,
history, `rew:value`) are recovered and the two fitters agree; the value term also takes a planted effect of
switch-minus-stay or of recent reward at the same well; the uncertainty term also takes a planted effect of the
number of visits to the well or of a drift over the session; a reward level is recovered; a timing effect of the
reward (a later start, a late effect) is seen in only 2 to 3 of 5 animals at a ratio of 1.25.

## OPEN: not built until decided (ask the lead; do not pick)

| Open point | State | What waits for it |
| --- | --- | --- |
| How the value and uncertainty steps are named | the author's recommendation: each keeps its name and carries what it cannot exclude (value: switch-minus-stay, recent reward at the same well; uncertainty: the number of visits to the well); explained to the lead, not answered | task 5, the figure, the text |
| Whether the paper asks "a level or a timing" of the reward effect | the author's recommendation: show the curve and the size of a timing effect that could have been detected; do not promise the answer; explained to the lead, not answered | step 3's question, task 7 |
| Noise that the series does not model (events cluster; visits differ in rate) | study done: `rate_nuisance_structure/REPORT.md` (D17). With that noise the intervals inside one fit are about 10 to 20 % too narrow; history terms or a visit term recover part. Open: how the band of one unit is made honest (a visit-level term, a robust variance, or only the interval over animals is read); not asked yet. Short gaps between events (17.5 % under 0.1 s) stay as they are (D20), so the history steps' shortest lag carries them | tasks 4, 7, 10, 11 |
| Step 7 beside the outcome term: added to it, or in its place | not asked yet | task 3 |
| A trend over the days of learning | no step has it; not asked yet | the series |
| Day-to-day variability: separate day fits, or day deviations inside the animal's fit | waits for the penalty answer | task 7's "spread over days" |
| The weak penalty on the outcome coefficient (`visit_rate.py:258` `WEAK_PRIOR_SD`) | with no tested window it only keeps the fit finite; not decided | task 2 keeps it as it is and says so |
| The fitter's rule before the fit (`regression/support.py:77` `MIN_UNITS`; `regression/sessions.py:223` `_drop_level`) | against D1; it removed nothing in the real-row rate fits at day and animal units; a proposal is owed to the lead | no task here changes it |

## Inputs to read first

- `docs/design/2026-11-20-regression-convention-and-figure04.md`: the twenty-sixth round (superseded in part by
  D2, D3) and the thirtieth round (D1). `docs/design/2026-11-24-unit-of-fit.md`, section 7.
- `src/continuum_swr_replay/analysis/replay_models/visit_design.py:31-35` (at-risk time: "Events of the other
  kind do not reduce it"), `:297` (`visit_timebins`), `:454-471` (events of the kind, `exposure`).
- `.../replay_models/rate/visit_rate.py:184-209` (`RATE_ESTIMANDS`, `WINDOW_TESTS`, `WINDOW_TEST_UNIT`,
  `is_declared_test`, `SECONDARY_ESTIMAND`), `:308` (`TIME_RANGE_CAPS_S`), `:329` (`REWARD_FORMS`), `:364`
  (`VisitRateSettings`), `:537` (`ARRIVAL_CENTER_S`), `:546` (`model_terms`), `:576` (`center_on=`), `:621`
  (`build_visit_rate_design`), `:668` (`curve_rows`), `:715-960` (window contrasts, `window_support`,
  the difference curve), `:1076` (`cohort_rows`), `:1256` (`fit_visit_rate`), `:1373` (`calibrate_log_penalty`).
- `.../rate/visit_rate_statistics.py:145` (`unit_estimands`), `:266` (`_passes`), `:314`
  (`summarize_estimands`), `:454-543` (`lag_curves`, `difference_curves`, the bands).
- `.../rate/visit_rate_simulation.py:223` (`SCENARIOS`), `:254` (`VALIDATION_COHORT`), `:502` (`real_cohort`),
  `:759` (`estimand_support`), `:856` (`calibrate_clocks`), `:1025` (`simulation`).
- `.../replay_models/declared_tests.py:142` (`OutcomeWindowContrast`), `:214-219` (`Q2_WINDOW_S`,
  `ONSET_WINDOW_S`), `:225` (`ESTIMANDS`).
- `src/continuum_swr_replay/analysis/regression/`: `terms.py:261-311` (`Smooth`, `center_on`), `:315`
  (`LinearFunctional`), `:354` (`Slope`); `sessions.py:687` (`fit_sessions`); `reml.py:2032`
  (`select_penalties`); `bands.py:132`, `:220`; `folds.py:273` (`trial_folds`: folds over time, not over
  sessions; session folds are new, task 6); `simulation.py:153` (`Model`), `:1041` (`SUMMARY_COLUMNS`).
- The old history design: `.../rate/duration_aware_history.py:109` (`attach_event_ends`), `:169`
  (`at_risk_events`), `:201` (`build_design`), `:415` (`onset_offset_collinearity`);
  `replay_models/per_bin_design.py:366` (`aggregate_to_timebins`); `behavior/history_basis.py:16`;
  `behavior/design_constants.py:132-141` (10 lags of 15 ms, 4 bumps; the long cross window 67 lags, 6 bumps);
  `model_specs.py:1096-1186`; `rate/history_kernel_statistics.py:35` (`HISTORY_MIN_SUPPORT = 3.0`, against D1).
- The value covariates: `model_specs.py:1035-1066` (`MU_UNCERTAINTY_*`), `rate/uncertainty_rate.py:263`
  (`join_uncertainty_qvals`), `replay_models/covariate_timing.py:54-71`, `:183` (`assert_predictor_timing`).
- Measurements (design counts, not results): `.claude/research/2026-11-20-regression-prototypes/rate_at_risk_checks/`
  and `rate_describe_sketch/` (the layout the lead saw, from synthetic data).

**Contracts referenced:** [C1](shared-contracts.md#c1-running-code-and-tests),
[C2](shared-contracts.md#c2-data-the-database-git-hygiene),
[C4](shared-contracts.md#c4-the-selection-function-is-the-only-filter),
[C5](shared-contracts.md#c5-the-convention), [C7](shared-contracts.md#c7-the-fit-row-record),
[C13](shared-contracts.md#c13-no-legacy-left-behind). C8 (the declared family of tests) no longer applies to
the rate model: its rate members are removed by task 2.

## Rules for every worker (in addition to C1, C2)

- Never `uv run` in the worktree. From the worktree root:
  `env -u CSR_PROCESSED_DATA_DIR PYTHONPATH=src JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /cumulus/edeno/continuum-swr-replay/.venv/bin/python -m pytest <paths> -q -p no:cacheprovider`.
  Ruff: `/cumulus/edeno/continuum-swr-replay/.venv/bin/ruff format src scripts tests` and `ruff check` (judge
  by exit code). `scripts/checks/write_pipeline_map.py --check`.
- A behavior change starts with a failing test. A refactor captures the output before and shows it unchanged.
- Stage path by path (never `git add -A` or `git add .`; never a `Processed-Data` link). End every commit with
  `Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>` and
  `Claude-Session: https://claude.ai/code/session_01KFtJm5LJcVyD5mXspXkcoY`. Push the work branch; never merge
  into master.
- Never write to the Spyglass database. No GPU. Long runs in `tmux`, the session named in the report. Never
  `rm` with a shell variable in the path.
- No real result (a fitted rate, curve, gain or kind share on the real response) is computed, printed or
  plotted before task 11's validation has been shown to the lead. Real rows are used for covariates only, with a
  synthetic response.
- Replace, do not keep beside: no compatibility branch for a removed rule (C13). Do not remove an analysis that
  has no replacement; list it for the lead.
- Docs and docstrings: Simplified Technical English, American spelling; code and tests do not name this plan.
- A choice that changes what a model is or what a number means goes to the lead before it is built. Report it;
  do not pick.

## Tasks (in dependency order)

| # | Task | Files | Failing test first | Verification | Removes |
| --- | --- | --- | --- | --- | --- |
| 0 | **Shared definitions (requirement a).** ONE table in code, the single source, that the rate series and the content model both read: the analyzed events, the two kinds, a well visit, the outcome and when it is known, value, uncertainty, reward history, recency, the clock "time until leaving", the unit of the fit, the scale an effect is reported on; each with its stored column and its timing (pre-outcome, post-outcome, uses the future). A doc mirrors it. Where the families differ today the task LISTS the difference as a line for the lead and resolves none: uncertainty (the old rate model: `reward_belief_differential_entropy_leaf_mean_preoutcome`, `model_specs.py:1057`; the content model: a per-arm belief variance, `behavior/covariates/candidate_arm.py:259`), the weak prior SD (rate 2, content 8), the rule for curve stiffness, per-day levels (content only) | new `replay_models/definitions.py` (name is the worker's), `replay_models/declared_tests.py`, `covariate_timing.py`, `docs/models_table.md` or a new doc, `tests/analysis/replay_models/test_definitions.py`, `tests/repository/` (the doc mirror) | a model that reads another column for a named concept fails the test (rate and content designs are checked against the table) | both families' current designs pass or are listed as a difference; the list of differences is in the worker's report, for the lead | scattered column constants that name the same concept twice (`visit_rate.py:163-174`, `declared_tests.py:210-223`) |
| 1 | **Shared risk set.** A bin's exposure is its length less the time inside an ongoing non-local event of EITHER kind (D8). The bins also carry what the history terms need: each event's end, and history that resets at a stop (piece) boundary | `replay_models/visit_design.py` (`visit_timebins`, `_covered_by_bin`), `tests/analysis/replay_models/test_visit_design.py` | a No SWR event of 60 ms inside a visit: the SWR bins it covers have exposure 0 and are dropped; the SWR count is unchanged | hand case; then on real rows (covariates only) the exposure removed equals the design counts of `rate_at_risk_checks/m1_*.csv` (1.9 % of SWR and 2.7 % of No SWR at-risk seconds) | the sentence "Events of the other kind do not reduce it" and the one-kind exposure |
| 2 | **No windows.** Remove the window estimands (Q1, Q2, Q2-onset, Q7a's windows), `window_support`, `min_visits`, `WINDOW_TESTS`, `WINDOW_TEST_UNIT`, `ARRIVAL_CENTER_S` and `center_on` in the rate model (the curves return to the default centering); remove the time cap (`TIME_RANGE_CAPS_S`: no cap, D1). Keep, for every curve, the data counts along its axis (visits and at-risk seconds per grid point and outcome). Decision record: a new round quoting D2, D3 | `rate/visit_rate.py`, `visit_rate_statistics.py`, `visit_rate_simulation.py`, `replay_models/declared_tests.py`, `regression/simulation.py` (`Model.support`, `below_support`, `share_below_support` if nothing else uses them), their tests, `docs/design/...-regression-convention-and-figure04.md`, `docs/design/regression_fitter.md`, `docs/rate_models.md` | the difference curve of a fit is unchanged by the centering within 1e-8 when the outcome coefficient is unpenalized; the count table along the axis matches a hand case | outside-use check (`.claude/research/2026-11-20-regression-prototypes/jax_fitter/simplify/check_outside_uses.py <worktree>`); `Smooth.center_on` in `regression/terms.py` is removed only if no model uses it (the content model does not) | the listed names; the thirtieth round's `min_visits` machinery; the secondary "coefficient form" becomes step 2 |
| 3 | **The steps in one place.** A table of steps (name, question, terms, parent) and one design builder that takes a step; `model_terms` builds from it. The penalty rule is one setting (fixed declared, or REML) so that the OPEN answer changes no step | `rate/visit_rate.py` (or a new `rate/rate_series.py`), `test_visit_rate.py` | each step's design has exactly its parent's columns plus its term's (step 3 replaces step 1's curve); step 4's design at the old settings equals today's by-outcome model A column for column | records of every step carry the step name (C7) | `REWARD_FORMS`, models "A"/"D" as names (D is step 7) |
| 4 | **History terms.** Self and cross history, each anchored to the start and to the end of past events, as penalized terms under the convention (a curve over lag; basis from `behavior/history_basis.py`), counted within a stop | `rate/visit_rate.py` or `rate/rate_series.py`, `visit_design.py`, tests | a planted refractory dip and a planted cross excitation are recovered on synthetic rows; history does not cross a stop boundary; with the shared risk set the cross term at the shortest lags is not suppressed when nothing is planted | start- against end-anchored collinearity recorded per unit (as `duration_aware_history.py:415` does); cost: `rate_at_risk_checks/` measured +8 to +20 columns, about +4 GB | nothing yet (task 12); no `HISTORY_MIN_SUPPORT` rule in the new code |
| 5 | **Value, uncertainty, surprise.** Join R1, R2, R3 to the bins by visit; value and uncertainty are pre-outcome and enter every in-visit bin; surprise enters only bins at or after the outcome is known (the cohort step restricts and counts; the fitter drops nothing). A collinearity gate on the covariates alone: value, uncertainty, outcome, trial number, day of training | `rate/visit_rate.py`/`rate_series.py`, `covariate_timing.py` (registration), `regression/collinearity.py` (use, do not copy), tests | `assert_predictor_timing` refuses surprise on a pre-outcome bin; a planted slope is recovered and does not leak to the outcome term | the gate's table (pairwise and multiple R^2, per animal) is shown to the lead BEFORE any fit that reads these steps; no value is dropped by the gate (D1): it reports | nothing yet |
| 6 | **Held-out likelihood by step.** Folds are blocks of trials within each session (`regression/folds.py: trial_folds`; R4), so every session's baseline is fitted on its training blocks; score the held-out blocks' log likelihood per event; the step-wise gain and the drop-one gain, per unit, with the animals that have a positive gain | a new `rate/rate_series_comparison.py`, tests | with nothing planted the gain of an added term is not positive on average; with a planted term it is; history at the start of a held-out block uses the true past events (state the rule) | synthetic cohort, then real covariates with a synthetic response | `ridge_history_cv.nested_cv` is not reused |
| 7 | **Curve statistics.** For each term's curve from the fullest step that has it: per unit with its band, across animals with its band, the spread over days, the counts along the axis; for the leaving curve the drop expected from the event rule on the same axes (R5) | `rate/visit_rate_statistics.py`, tests | the expected-drop function reproduces `rate_at_risk_checks/m2c_lost_share.csv` on its inputs (design counts: log rate -0.87 SWR and -0.49 No SWR at 0 to 0.1 s before the final poke-out; -0.39 and -0.17 at 0.1 to 0.25 s; -0.09 and -0.05 at 0.25 to 0.5 s) | the sketch layout of `rate_describe_sketch/draw_sketch.py` redrawn from these functions on synthetic data | the `summarize_estimands` window summaries |
| 8 | **The kind given an event.** A Bernoulli model on the events that start in the model's time: SWR or not, with the series' terms, per unit; its curves are the SWR minus No SWR difference of the rate curves (exact under the shared risk set) | new `rate/event_kind_model.py`, tests | on synthetic data from two Poisson streams with a shared risk set, the kind model's curve equals the difference of the two rate fits' curves within their intervals | the kind is known only when the event ends: say so in the module docstring | the unit-by-unit kind difference of window values; `swr_contrast_rate` at task 12 |
| 9 | **Plain rates.** Events per at-risk second for each kind, per session, day and animal (step 0's baseline in plain units), with the mean and interval over animals | `rate/visit_rate_statistics.py` or `rate/stop_statistics.py`, tests | hand case | values equal step 0's fitted baselines within tolerance | the per-stop family at task 12 (it is step 0 in another form) |
| 10 | **Simulation of every step.** Scenarios through the project's engine (only the response is drawn): nothing planted, and each step's term planted alone and with the others; both measures (D4): how often a band or interval excludes zero with nothing planted, and bias, error and band coverage of the planted curve along its axis, shown with the counts | `rate/visit_rate_simulation.py`, `rate/visit_rate_scenarios.py`, `scripts/checks/run_simulations.py`, tests | a scenario's planted curve is the curve the engine reports as truth | the number of data sets is chosen from the precision needed and stated; the noise is realistic (clustering and visit-to-visit variation as measured in `rate_nuisance_structure/`, D17), with the independent-Poisson case beside it; a confusion table (plant one effect, read every term; D14) | the window scenarios' estimand tables |
| 11 | **Validation on the real covariates, shown to the lead.** Task 10 on the real rows with a synthetic response, at the animal and day units, both kinds; a short report under the ADEMP headings (aims, data-generating mechanisms, estimands, methods, performance measures) with the tables and one figure per step, made by scripts in the repository. The lead sees it before any real fit is read | a study folder under `.claude/research/`, no `src/` change | not applicable | smoke test one animal, measure time and memory, extrapolate, then launch in `tmux` | nothing |
| 12 | **GATE: the old rate models are retired (requirement b).** (i) Inventory, started with task 0 and kept current: every old rate model (the per-stop family, the per-bin ladder, the history models, the SWR-contrast rate model, the uncertainty rate model) with its code, specs, runner, stored outputs, reported values, question-list entries, docs and figures; each row REMOVE (name the step that covers its question) or ASK (no replacement: listed for the lead, not removed). (ii) Rule: once a step covers a question, no number in `paper/reported/` and no figure comes from an old rate model. (iii) A check enforces it: a repository test that fails when a reported value's builder or a figure script reads an old rate model's output that the inventory marks REMOVE. (iv) Remove the REMOVE rows when the series' real fits exist; the phase is not done while one remains | `legacy-inventory.md` (a new section), `tests/repository/` (the check), `reported/behavior/rate.py`, `history.py`, `inputs.py`, `scripts/replay_models/rate/`, `scripts/figures/`, the listed modules | the check fails on today's tree for every REMOVE row whose value is still built | `git grep -n -w <name>` gives no match for a removed name (dated records exempt, C13); the old-against-new comparison of each reported value, for the lead | `per_bin_rate_*`, `duration_aware_history`, `ridge_history_cv`, `history_kernel_statistics`, `swr_contrast_rate`, `uncertainty_rate`, `per_stop_rate_model`, their specs, runners, values and figures |
| 13 | **Goodness of fit.** Checks of the fullest step per unit that a reader expects of a point-process model: the time-rescaling test, and residuals against each covariate and against time in the session; on synthetic data first (a planted misfit is found, a correct model passes), on the real fits only after task 11 | `rate/` (reuse the point-process checks that `docs/rate_models.md` names for the per-bin ladder before task 12 removes that ladder), tests | a model without a planted term fails the check on data that have it | synthetic cohort, then real covariates with a synthetic response | nothing |

**State, 2026-11-30 07:10 (work branch `rate-reward-form`, tip 1d55ce77, pushed; master unchanged):** tasks 1
to 9, 13 and the removal of the old code (task 12, R8) are built, each with an independent review, a fix round,
the orchestrator's test groups and its merge; the summaries are current (0 numbers changed). On the branch: the
series (`visit_rate.py`), the event history read at each bin's first at-risk instant (R19a), the readings
(`visit_rate_statistics.py`, `plain_rates.py`, `event_rule_drop.py`), the held-out comparison with blocks of 5
visits (`rate_series_comparison.py`, D34), the kind model (`event_kind_model.py`) and the goodness-of-fit checks
(`model_checks.py`, `series_checks.py`). Next, by the lead's request (2026-11-29 19:51):
`/pr-review-toolkit:review-pr` and `/simplify` on the work branch, the full tests again, then tasks 10 and 11
(validation, shown to the lead before any real fit is read). Task 0 (the shared definitions table) is not
started. For the validation step, collected from the reviews: the reward-effect curve against the arrival
curve (a planted arrival effect with no reward effect); the fold table on real covariates; one animal at 5 ms
bins; the kind model's bands under visit-level noise; the support rule's actions (`support_actions`); the
D28 rule and forward-in-time history inside the simulation engine. The time after an event's end in which no
start can be recorded: decided (D35, 2026-11-30 14:17 and 15:57) and built on the branch `rate-dead-time`:
one decode sample of dead time (`parameters.NON_LOCAL_DEAD_TIME_S`, 2 ms; `visit_design.visit_timebins`
takes `[start, end + 2 ms)` out of the at-risk time), the minimum gap of two samples
(`parameters.NON_LOCAL_MIN_GAP_S`, 4 ms; a closer start is refused, one at exactly 4 ms is counted),
`event_history.MIN_LAG_S` (2 ms) the lower end of the history axis, and the forward draw on the 2 ms decode
grid (`forward_draw.draw_events`). Closed.

Task 0 comes first (with task 12's inventory). Tasks 1 and 2 are independent of each other and of the OPEN
points. Task 3 needs 0 and 2. Tasks 4, 5 need 1 and 3.
Tasks 6, 7, 8, 9 need 3. Task 10 needs 4 to 9. Task 11 needs 10 and the penalty answer. Task 13 needs 3 and comes before any real fit is read. Task 12's removal is last; its inventory and check are early.

## Deliberately not in this phase

- The content model and every other family (D5).
- A change of the event rule (D9), of the cohort rules, or of the fitter's rule before the fit (OPEN).
- A correction of the exposure for the event rule's edge effect (R5).
- Reading any real result (after task 11 and the lead's go).

## Validation slice

| Test | Asserts |
| --- | --- |
| `tests/analysis/replay_models/test_definitions.py::test_models_read_the_shared_column_of_each_concept` | task 0 |
| `tests/repository/test_no_value_from_a_retired_rate_model.py` | task 12's check |
| `tests/analysis/replay_models/test_visit_design.py::test_exposure_subtracts_events_of_both_kinds` | task 1's hand case |
| `test_visit_design.py::test_history_resets_at_a_stop_boundary` | a past event in another stop gives no history |
| `tests/analysis/replay_models/rate/test_visit_rate.py::test_each_step_adds_exactly_its_term` | task 3 |
| `test_visit_rate.py::test_no_window_names_remain` | task 2: the removed names are not importable |
| `test_visit_rate_statistics.py::test_counts_along_the_axis_by_hand` | task 2's and 7's count tables |
| `test_visit_rate_statistics.py::test_expected_drop_from_the_event_rule` | task 7 |
| `test_rate_series_comparison.py::test_gain_is_null_without_a_planted_term` | task 6 |
| `test_event_kind_model.py::test_kind_curve_is_the_difference_of_the_rate_curves` | task 8 |

## Exit criteria

Every step has a design, a simulation that passes on both measures, a held-out gain and a curve statistic;
the lead has seen task 11's report; no window, no early threshold and no one-kind exposure is left in the
rate code; both families read the shared definitions, with every remaining difference listed for the lead;
task 12's check passes with no REMOVE row left, and every ASK row has the lead's answer; every reported curve
and number names what it measures and its limit.

## Review

Before any merge request: the full six test groups run by the orchestrator, an independent
`scientific-code-reviewer` review of the diff, a fix round, and the lead's explicit yes.
