# Phase 6c — The content series (the content models in the rate series' form)

[← back to PLAN.md](PLAN.md) · [the rate series](phase-5c-rate-series.md) · [the earlier content design](phase-6a-content-models.md)

Replaces the model set of Phase 6a (one main model and one uncertainty model, twelve fixed tests) with a
series in the rate series' form: a base built in steps, one model for each question, and one model with
every term. The cohort step, the roles, the grouped softmax and the simulation tools of Phase 6a (branch
`content-unit-of-fit`, e8331ea9: `content/role_content.py`, `role_content_statistics.py`,
`role_content_scenarios.py`, `role_content_simulation.py`) are the starting material.

## The lead's decisions (their words quoted; 2026-12-01 PST)

| Id | Decision | Words |
| --- | --- | --- |
| C1 | The unit of content is the nine arms, for SWR and No SWR events alike. Not wells for one kind; not the well arms split in two | 09:15: "For content: A. Nine arms / B. I don't think this is right but explain / C. No" |
| C2 | The set of questions: reward on this visit, an arm's reward history, an arm's value as the rival description of the history (compared on held-out events), time since the arm was last visited, an arm's uncertainty (read only from the model with every term); time since arrival and time until leaving for the current arm in the base; event length reported both ways; the next choice and the previous-goal term later, separately | 09:25: "I agree with your set." |
| C3 | The models of the table below, as written (reward on this visit as a step of the base; the reward history as a curve over the arm's own past visits; the drift term) | 09:40: "For content those models are good." |
| C4 | The patch switch and the rule change are added, each as its own question model and in the model with every term | 09:40: "I think we should account for patch switch or rule switch. But give me pros and cons"; 09:52, after the pros and cons and the two forms: "Okay add both" |
| C5 | A validation pass comes before a real content fit is read, and its simulated data match the real data's event lengths and variability | 09:59: "Validation pass would be good. Let's match some of the event length distributions and variability of the real data" |
| C6 | A familiarity curve goes into the base, on the other leaf arms only: a curve over "how many visits back" on whether that earlier visit to the arm exists. The reward-history curve then compares rewarded with unrewarded visits among visits that happened; the never-visited term is folded into the familiarity curve; the validation must be able to test it | 11:17: "curve makes sense I think - explain what you mean more"; 11:22: "how would this interact with other covariates? any concerns?"; 11:29, to "Do you agree with the familiarity curve in the base, on the other arms only?": "lets try that and make sure the validation can test it" |
| C7 | Reward on this visit gets a curve over time since arrival on the current arm, `s(t_arr, by = rew:cur)`, as a step of the base after `rew:cur`: the rate series' step B3 in the content series. It is read as the rate's reward effect is (D50, D51 of the rate plan): the curve is shown, the number for the text is the reward effect averaged over the times at which the unit's events start, and the figure shows observed shares on the current arm, rewarded against unrewarded. A term for the content of the previous event of the visit (the counterpart of the rate's event-history steps) is NOT added: the lead is hesitant; it stays a candidate | 2026-12-02 03:04, after the validation (the reward number reads +0.04 to +0.09 with nothing planted; the unrewarded side is thin and late) and my comparison with the rate series: "Term 2 definitely yes / I'm still more hesitant about term 1" |
| C8 | One alternative full model, `joint:prev`: the model with every term plus two numbers, the share that the previous event of the same kind in the same well visit put on the arm, and the same for the previous event of the other kind. It is not in the base and not in `joint`; every main reading is put beside the same reading of `joint:prev`. Validation: the simple one only (nothing planted about previous events: the two numbers read zero for SWR events, the same-kind number positive for No SWR events, whose simulated visits vary together); no draw of a visit's events in order | 2026-12-02 03:30: "For adding dependence on past events, maybe this should be a term for an alternative full model? I'm interested, just worried about the complexity"; 03:33, on that proposal: "Yes, just simple validation." (and, in the same message, that the work can now move to the real fits) |
| C9 | The content models analyze the events the rate models count: an event that starts with no at-risk time before it (in the real cohort: on the first sample of a stop; 28 No SWR events and no SWR event inside the well visits) is left out of the content rows through the rate design's own list and counted per session and kind; it stays available as a "previous event" | 2026-12-02 03:56: "Find the cause of the 28 events" (the rate fits hold 66,497 events, the content rows held 66,525); my application of the stated rule "the rate and the content models analyze the same events" (`docs/development.md`), told to the lead 04:05 with the offer to reverse it |
| C10 | The main readings come from the full model (`joint`): the total effect of each term, including any part that passes through the event's length. The length-adjusted model (`joint:len`) is shown beside it in the supplement, and a claim is made only where both agree. The event's length is decided together with its content, so fixing it conditions on part of the outcome. | The lead, 2026-12-02 (on my recommendation) |
| C11 | The recency curve acts on the visited other leaf arms only. An arm never visited in the session has no "trials since its last visit" (the covariate holds a stand-in, the experiences so far plus one, on 4 to 9 % of the other-arm rows); its level is the familiarity curve's (C6), and the recency curve is zero there. The comparison of uncertainty with recency is on the visited other arms. | The lead, 2026-12-02 11:22: "recency curve on visited arms only yes" |
| C12 | One group comparison on held-out events for the three overlapping terms, the recency curve, the uncertainty slope and the patch switch together (the model with every term against it without the three): "arms not visited recently". The main figure's panel of held-out gains shows the group as one entry; how the three split it (each alone, each with the others in the model) is in the supplement. The held-out gains are in the main figure, as the rate figure's are. | The lead, 2026-12-02 12:02 ("I think the cross validation could live in the main figure") and 12:08 ("do your suggestion for the single group comparison") |
| C13 | In the held-out comparison each training fit chooses its smoothness again on its own training rows (`penalties="reml"`); the smoothness of the full fit is not carried into the folds, since that fit has seen the held-out visits. This holds for the rate, content and mPFC families alike, from the next draft run of each (the runs in progress keep the held smoothness and serve as a comparison). Choosing a tuning value is part of fitting the model, so it is repeated inside every fold (Hastie, Tibshirani and Friedman, The Elements of Statistical Learning, section 7.10.2; Cawley and Talbot 2010). | The lead, 2026-12-02 19:10 (mPFC: "Should the mPFC folds choose smoothness again in each fold - yes, I think this is the right way to do cross validation") and 19:12 ("yes to switching both families") |
| C14 | The uncertainty slope leaves the main model (`joint`) of the content series AND of the rate series (one decision for both families; the mPFC family follows it). In the behavior model uncertainty is exactly value (1 - value) / (evidence count + 1); value is in the models and the evidence count is mostly recency (content: recency cells explain about 0.8 of uncertainty on the visited other arms, with value about 0.87) or the visits since a patch switch (rate: about 0.83 of the visited well's uncertainty; diagnostic numbers on the fourth content draft's and the fifth rate draft's rows). Uncertainty stays as a supplemental comparison against the main model (`joint:unc`, and content's direct test `joint:unc-visited`). Two more variants are built for experiments and may reach the supplement: value as a penalized smooth (`joint:value-smooth`) and the evidence count (`joint:evidence`). The group "arms not visited recently" (C12) becomes the recency curve and the patch switch | 2026-12-03 02:36, to "dropping uncertainty from the main model in both families, and whether to add the value-smooth and evidence-count variants. I recommend yes to all three": "Yes, and for the variants let's do some experiments there and maybe it'll go in the supplemental"; before it: "The uncertainty decision applies to both rate and content" and "once you account for value and recency, you basically have uncertainty (although this assumes a certain form right?)" |
| - | NOT built, by the lead's decision of 2026-12-02 03:44: a rewrite of the per-day role levels as deviations from the animal's level, standard errors clustered by visit, bands that include the uncertainty of the smoothness, a split-sample bias correction ("I don't want the small rewrite (unless there's a good reason), standard errors clustered by visit, bands with smoothness uncertainty, and the split-sample correction"). Long stays (the 20 s limit, extending the clocks, or leaving long waits out): decided after the real content fits, one treatment for the rate and the content models ("we should be consistent with the rate and content models") | |

Earlier decisions that stay: the recency curve is on the visited other leaf arms only (C11; it was on every other leaf arm) and the familiarity curve on the other leaf arms
(Phase 6a, option B, 2026-11-23); one fit per animal and per day, each session with its own baseline, the
tested terms shared in the unit (design C, 2026-11-24); the role levels are per day inside an animal's fit and
the animal's value is the mean of its day values (R1, 2026-11-27: "Agree on r1."); the families follow one
convention (2026-11-27: "Remember that we want to have consistency between the rate, contract, etc models");
no exclusion before the last step; no declared time windows; the claims rest on the summary over the animals
and the day fits; Benjamini-Hochberg over the question terms at the over-animals level (D42).

**The author's readings (NOT the lead's words):**

- The uncertainty is one measure, the belief variance (`uncert_arm`), as in the rate series. The lead was
  asked A (belief variance only) or B (with the number of samples) at 09:27 and answered by accepting the
  table, which has `uncert_arm` only. The number of samples is a later check in both families.
- The forms of C4 (given to the lead at 09:42 before "Okay add both"): the patch switch acts on the arms of
  the patch just left; the rule change acts on the current arm.
- How C5's match is made (told to the lead at 10:05): the simulation uses the real rows, so the events'
  durations are the real ones; the outcome's noise within an event (how concentrated its content is) is
  measured again on the current tables by kind and by event length; the variability of the levels between
  days is estimated from the real data as background structure, without reading a tested effect. Scope
  proposed and not objected to: about 10 data sets with nothing planted and about 10 with every effect
  planted, both kinds, 5 animals, fits per animal and per day; the first data set is timed and the cost
  reported before the rest.
- Why C6 (the independent review of the model code, 2026-12-01, real rows, no fit): `R_arm` codes an arm
  with no visit k back as 0, between +1/2 (reward) and -1/2 (omission); 9 % of leaf rows have no visit 1
  back, 34 % none 3 back, 67 % none 10 back, so "visited or not" leaked into the history curve. Told to the
  lead with the overlaps: the familiarity curve is close to the number of samples of an arm (so the
  uncertainty in the model with every term reads as "mixed outcomes"), and it overlaps with the recency curve
  and the patch switch on the arms of the patch just left (read as a group). On the current and previous arm
  nearly every earlier visit exists, so the curve is on the other leaf arms only, as the recency curve is.
  It is the base's LAST step (C6 since the reward curve became C4 and the leaving curve C5), as the well step
  is the rate base's last.
- The reward history as a curve over the arm's own past visits replaces Phase 6a's reward fraction over the
  arm's last ten visits (a fixed window). It has not been simulated.

## Notation

One row for each event and each of the nine arms. The outcome `share` is the event's share of content on
the arm (`arm_fraction`); the nine shares of an event sum to 1. The model is a multinomial logit within the
event (the grouped softmax, one event per group): `share ~ terms | event`. A term that is the same on the
nine rows of an event cancels, so an event-level covariate enters only as a product with an arm indicator.
SWR and No SWR events are fitted separately; the kinds are compared by the difference of their fits.

| Name | Meaning |
| --- | --- |
| `role` | current, previous, other (the reference: another arm that ends in a well), trunk |
| `cur`, `oth` | 1 on the current arm's row; 1 on the other-leaf rows |
| `left_patch` | 1 on the leaf arms of the patch the animal was in before its last patch switch, when that is not the current patch |
| `rew`, `t_arr`, `t_leave`, `trial`, `since_patch_switch`, `since_rule_change` | the visit's covariates, as in the rate series (`rate/visit_covariates.py`) |
| `R_arm` at `k` | +1/2 when the k-th most recent earlier visit to this arm's well was rewarded, -1/2 when it was not, 0 when there is no such visit (the current visit is not counted) |
| `value_arm`, `uncert_arm` | the behavior model's belief about this arm's well before the outcome: its mean and its variance |
| `V_arm` at `k` | 1 when a k-th most recent earlier visit to this arm's well exists (the current visit is not counted) |
| `since_visit` | trials since this arm's well was last visited (an arm never visited has no `V_arm` at any `k`; the familiarity curve carries it) |
| `oth_visited` | 1 on an other leaf arm whose well was visited earlier in the session, 0 elsewhere (the rows the recency curve and `uncert_visited_arm` act on) |
| `len` | log event duration less the median log duration over the cohort's events of both kinds |

## The models

| Model | Layer | Parent | Adds | Question |
| --- | --- | --- | --- | --- |
| C0 | base | - | `arm:session` | Which arms does content favor in each session? |
| C1 | base | C0 | `role` (a level per day in an animal's fit) | Is the current arm, or the arm just visited, represented more than another arm? |
| C2 | base | C1 | `s(t_arr, by = cur)` | Does the current arm's share change over the visit? |
| C3 | base | C2 | `rew:cur` | Does a reward on this visit change the current arm's share? |
| C4 | base | C3 | `s(t_arr, by = rew:cur)` | Does the reward effect on the current arm change with time since arrival? |
| C5 | base | C4 | `s(t_leave, by = cur)` | Does the current arm's share change before leaving? |
| C6 | base | C5 | `s(log(k), by = V_arm:oth)` | Is another arm represented more when the animal has visited it recently and often? |
| Q-history | question | C6 | `s(log(k), by = R_arm)` | Is an arm represented less after it paid on its recent visits? |
| Q-value | question | C6 | `value_arm` | Is an arm the animal expects to pay represented more or less? |
| Q-recency | question | C6 | `s(log(since_visit), by = visited:oth)` (visited other leaf arms only, decision C11) | Is an arm represented more when it has not been visited for long? |
| Q-drift | question | C6 | `s(trial, by = cur)` | Does the current arm's share change slowly over the session? |
| Q-uncertainty | question | Q-drift | `uncert_arm` | Is an arm the animal is unsure about represented more? |
| Q-patch-switch | question | C6 | `s(since_patch_switch, by = left_patch)` | After a move to a new patch, are the arms of the patch just left represented more, and for how long? |
| Q-rule-change | question | C6 | `s(since_rule_change, by = cur)` | After the reward rule changes, does content move away from the current arm? |
| joint | joint | C6 | every question's term | What is each effect with every other term in the model? |
| joint:prev | joint (an alternative full model; the code's layer is `joint`) | joint | `prev_self_arm + prev_other_arm` | Do events repeat or avoid the content of the visit's previous event, and does a main reading move when that is in the model? |
| joint:unc-visited | joint (an alternative full model) | joint | `joint` with the uncertainty slope on the visited other leaf arms only (`uncert_visited_arm`) | Does the uncertainty predict content beyond the trials since the arm's last visit and the visits' count? Held out: against `joint` without the uncertainty slope; with the group "arms not visited recently" (C12) and the rival reading of the uncertainty against the recency |

The base model is C6. Comparisons on held-out events, as in the rate series: each step of the base, each
question alone (against its parent), each question adjusted (the joint model with and without its terms), the
rival reading Q-value against Q-history, and the slow terms (drift, patch switch, rule change) as a group.
Every model is fitted a second time with `:len` on each role level and each slope (the length-adjusted
variant); both are reported.

## Order of work

1. The series' rows and models: the event-by-arm rows with every covariate of the table, the model table,
   the design of each model from the shared terms (`analysis/regression/`), the fit per animal and per day
   with the session baselines and the role levels per day, the readings (levels, slopes, curves with
   simultaneous bands), tests on simulated outcomes and on hand cases. No real fit.
2. The runner stages (cohort, fit, read, summarize, held-out, checks), in the rate series runner's form.
3. Validation on real rows with the outcome drawn (the lead decides the scope before a real fit is read).
4. The real fits, the checks, the held-out comparison; the panels for Figure 4.
