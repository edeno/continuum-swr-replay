# Phase 8c — The mPFC series (the mPFC unit models in the rate and content series' form)

[← back to PLAN.md](PLAN.md) · [the handoff](phase-8-mpfc-handoff.md) · [the earlier plan](phase-8-mpfc.md) ·
[the rate series](phase-5c-rate-series.md) · [the content series](phase-6c-content-series.md)

Branch `mpfc-series` (worktree `/cumulus/edeno/continuum-swr-replay-mpfc-series`), made from `content-series`
612f8a39 on 2026-12-02. Nothing of it is in master. No merge into master without the lead's explicit yes.

The process (the lead, 2026-12-02 07:34 PST): understand; decide with the lead; build as a third family on the
shared code; simulate; validate and show the lead before any real fit is read; a first real fit as a draft from
a frozen copy of the code; check the real fit (goodness of fit, the cross-validated comparison, model-free
observed quantities); figure, supplement and reported values; an independent review; then ask about master.

## The lead's decisions (their words quoted; times PST)

| Id | Decision | Words |
| --- | --- | --- |
| M1 | An SWR event and a No SWR event are those of the rate and content models (non-local events that start inside a well visit, split by SWR overlap). Beside the models of the two kinds: a comparison model that has only the SWR events as the LFP detects them, and one model that has both, so that the non-local events are read with the LFP's SWRs controlled for | 2026-12-02 07:55: "a SWR event and a non-swr event should be consistent with the content and rate models. But we also wanted to compare against a model that only had swr events as detected by the lfp and also in one model control for this as well. Does that make sense?" |
| M2 | One fit per cell per recording day (over the day's epochs, each epoch with its own baseline), on the condition that it is the same cell: the day's epochs were sorted together. To be checked | 2026-12-02 08:07: "one fit per cell per recording day is fine if we know it is the same cell (if it was sorted together). We should check" |
| M3 | A kernel's smoothness is chosen by REML pooled over the cells of a day | 2026-12-02 08:07: "kernel smoothness can be by reml pooled over the day" |
| M4 | What the base should control for is not settled, so every event model is fitted on two bases: the session term only, and the visit base the author proposed (session, time since arrival, reward and its curve, time until leaving, well). Both sets are read side by side | 2026-12-02 08:12: "I'm not sure about the base model or what we should control for there. We could probably fit just the session term for one set and the base you suggested for another" |
| M5 | The "depends on" questions asked now: the event's content on the current arm, the event's length, reward on this visit. The value and the uncertainty of the represented arm, and the place in a burst, wait until the content model is settled. (Ripple power was offered as optional and not taken up: not built unless the lead asks) | 2026-12-02 08:13: "yeah agree on the question 3 of 4 decisions, we should wait for the content model to be settled." |
| M6 | The cell's own spike history is the last step of the visit base: B6 = B5 + `s(lag, by = own_spikes)`, built as a block of its own for each cell on the shared fitter (not nemos). Read as proposed: the event models on the session base and on the full base with the history; Q-kinds once more on the visit terms without the history (B5), to say which of the two moves a kernel | 2026-12-02 08:13: "It does seem like we should control for self history in the base model?"; 08:20: "I thought nemos had a way of doing everything together?"; 08:23, to the proposal (B6 as the last base step, a per-cell block on our fitter, nemos at most as an independent check that would be asked for first): "ok" |

| M7 | Of the older design: the proposal table below is accepted with these answers on the four pieces that have no replacement. Deferred, not removed (their code and stored outputs stay, unread): the marked family's event strength, ripple power and MUA rate; the stop context's next patch switch. Theta-phase modulation is useful and is computed. The marked kernels' code is kept, it may be useful later | 2026-12-02 08:24: "lets defer on 1 and 2 for now / the theta phase modulation is useful, so compute it / marked kernels, may be useful later" |

| M8 | A thing to establish: the non-local events predict mPFC activity better than the SWR events of the LFP | 2026-12-02 08:36: "one thing we want to establish is that using the non-local events as opposed to the swr (from lfp) events is a better predictor" |

| M9 | How M8 is tested. The headline is the rival comparison on held-out visits of Q-event (one kernel on the non-local events) against Q-lfp (one kernel on the LFP's SWRs), same rows and base. Beside it, the three sources of a gain: events the LFP misses (Q-control against Q-lfp), events only the LFP has (Q-lfp-only against Q-kinds), and timing on the shared events, by a new model Q-lfp-start (Q-kinds with each SWR-overlapping non-local event aligned to the start of its own ripple). A simulated scenario plants the response on the LFP's SWRs only, where the comparison must favor Q-lfp | 2026-12-02 08:39: "ok" (to: "1. Q-event against Q-lfp as the headline, with the three sources reported beside it. 2. Add Q-lfp-start to the table.") |

| M10 | In `E_swr@lfp`, two non-local events that share one ripple are both kept (each at that ripple's start), for now; the affected events are counted | 2026-12-02 08:54: "I think we can keep both for now" (to: count each ripple once, recommended, or keep both; on chimi 2020-02-23, 18 of 533 `E_swr` events share 9 ripples, a design count) |

| M11 | A cell that is silent in one epoch is still fitted | 2026-12-02 10:03: "1. I agree that a cell silent in one epoch should still be fitted." (and "2. ok", "3. ok" to: the well term and clock curves stay a marked copy until the regression session moves them into the shared module; the lowered recovery threshold of one test is unverified until the validation measures coverage) |

| M12 | The whole process is made efficient: the models will be fitted several times, and a fast run helps iteration | 2026-12-02 10:21: "we should make an effort to make the whole process efficient since we will probably fit this several times and it will help us iterate" |

| M13 | The lead is consulted before the validation step is run, to size it (it is not useful if it takes a long time; perhaps it is done for a couple of neurons only), and before the real data are fitted | 2026-12-02 10:35: "definitely consult me before running the validation step (so we can size it appropriately, it won't be useful if it takes a long time, perhaps we only do it for a couple of neurons) and the real data" |

| M14 | The mPFC fits can also be compared against mgcv (the environment `csr-mgcv` the other session installed) | 2026-12-02 11:35: "remember that we can also compare against mgcv (the other session had installed it)" |

| M15 | The kernel's knots are every 25 ms (21 coefficients for a kernel, from 11), the smoothness still by REML | 2026-12-02 13:51: "25 ms knows are fine" (to: 25 ms knots, or both spacings shown in the validation first; after the simulation's recovery check, where with 50 ms knots a planted response 15 to 40 ms wide was read about 40 % too small at its peak and its band held the whole curve for 10 of 20 cells, a simulation number) |

| M16 | The interleaved smoothness search of mgcv's `bam` is implemented (as proposed: the interleaved iteration to convergence, then the exact Laplace REML search from its answer, so that the final optimum is today's; how far the interleaved answer alone is from the exact one, and the time of each, are reported; dropping the exact finish later would be the lead's decision) | 2026-12-02 14:24: "tell me the details first"; 14:33: "lets wait" (for the measured cost of the nested search); 14:53, after the numbers at the smaller real-day size (a search step 13.8 s of which the derivatives 9.1 s; a search 173 to 242 s; simulation timings): "bam's interleaved search - actually start an agent implementing it" |

| M17 | Each cell chooses its own smoothness by REML, for every curve of its model (this replaces M3, the choice pooled over the day's cells). The pooled choice stays in the code as an option, with its tests | 2026-12-02 15:51: "Do A" (to: A, each cell its own smoothness, recommended; B, a fixed declared smoothness for the kernels; C, keep pooling and state the caution; after a simulated day of 10 cells with 3 weak responders, on which the pooled score's best log penalty was 10 from every start (the author's own rerun of the scan) and the responders' kernels read 0.04 to 0.21 of their planted peaks against 0.21 to 0.57 under each cell's own REML (the worker's table, one seed): a kernel is held at zero at both ends, so its penalty pulls the whole kernel to zero, and the cells with no response set the pooled value) |

| M18 | The default search of the smoothness is the interleaved one alone, the search of mgcv's `bam` (option A). The nested search of mgcv's `gam` (option C) stays in the code as a tested option, one setting away, also for a later standalone use of the code or a change of mind; every stored fit records which search made it | 2026-12-02 16:49: "what does mgcv do for the search?"; 16:52: "A and C are options we could pick? (in case we make this code available as a standalone later or we change our mind?)"; 16:54: "do A" (to: "Shall I record A as the default, with C kept as a tested option?"; after the measured table on synthetic data: at 1.1 million rows by 166 cells the interleaved search alone 29 s against 234 s nested, its readings within 0.033 standard errors of the exact optimum on every case, and its answer equal to `bam(discrete = TRUE)` to 5e-9) |
| M19 | In the held-out comparison, each fold chooses its smoothness again on its training rows (`penalties="reml"`); the fold does not hold the smoothness the full-day fit chose, and (since the independent review of 2026-12-02, finding F1 of the assessment review: a search started at the full fit's values left every kernel the full fit had flattened flat in the fold, 140 of 140) the fold's search takes nothing from the full-day fit: it starts where a fit with no parent starts. This differs from the rate and content series' default (`"held"`); the regression session is told the lead's words and the evidence | 2026-12-02 19:10: "Should the mPFC folds choose smoothness again in each fold - yes, I think this is the right way to do cross validation" (to my question with the evidence, simulation, diagnostic: with nothing planted and one smoothness per cell, the gain of Q-event on B0 against B0 was +0.0006 nats per held-out spike held, positive on 5 of 5 days, and -0.0001 with mixed signs chosen again, at about 1.6 times the time; `scratchpad/verify_leak.py`, seeds 31-35, 10 cells per day) |
| M20 | Every run fits every cell of every day and every model of the table: no sample of cells and no reduced model list while iterating. The fitter is frozen (no more speed work) only once the obvious speed options have been explored. More work runs in parallel, and a run uses more cards | 2026-12-02 19:46, to my five speed-up options (1 a sample of about 50 cells per day while iterating; 2 only the four headline models while iterating; 3 freeze the fitter; 4 shorter, parallel hand-offs; 5 more cards): "1. no we will fit all 2. all models 3. if we have explored all the obvious options 4. could do more in parallel 5. more cards yes" |
| M21 | No separate timing run. The first step of the validation is one simulated data set on one real day (real rows, planted spikes, every cell, every model, the folds) on one card, with a profile of one fit; from it come the cost of a full run, where the time goes, and the sizing options for the rest of the validation (M13) | 2026-12-02 19:47: "why do you need to do timing again?"; 19:54: "ok" (to: "Drop the separate timing. Run one simulated data set on one real day (real rows, planted spikes, all cells, all models, with the folds) on card 9, with the profiler on ... This run is the first step of the validation, and you asked to be consulted before that. Shall I run it?") |
| M22 | The own history reads the cell's real spikes in the 150 ms before each stretch of rows (the plan's wording, "the cell's spikes before the bin"), not only its spikes on the analyzed rows: a spike the cell fired just before a stretch starts counts | 2026-12-03 01:34: "2. B" (to my question after the independent review's finding F5: the model read past spikes only from the analyzed rows; on the real rows of chimi 2020-02-23, a design count, 1,537 stretches of median length 0.35 s, and 10.0 % of the rows within 150 ms of a stretch start; options (a) leave it and say so, (b) read the cell's real spikes from the 150 ms before each stretch, (c) drop the first 150 ms of every stretch; I recommended (b)) |
| M23 | The ripple set `E_lfp` keeps the ripples that match the non-local events left out as not at risk (at most 0.23 % of event starts), while `E_nonlocal` leaves those events out as the rate and content series do; the asymmetry is left and stated in the methods | 2026-12-03 01:34: "3. Leave it" (to: "Options: leave it and state it, or drop those ripples too. I recommend leaving it and stating it.") |
| M24 | Permissions: each real cell's spikes per epoch may be counted (rates only, no model fit, no event alignment) to make the simulated cells realistic; my diagnostic run folders `gate1` to `gate3` under `models_mpfc_series` may be deleted | 2026-12-03 01:34: "Permissions yes" (to the two permissions asked: real firing rates for the simulation; housekeeping) |
| M25 | M18 is open again: the lead leans to the exact search everywhere (the interleaved search followed by the exact finish, in the full-day fits and in the folds); before it is settled, the exact and the fast search are compared on a simulation whose cells have the real cells' firing rates (sparse cells included), against the planted truth | 2026-12-03 01:41: "I'm leaning exact everywhere but we could compare this to fast on the real rates simulation" (to my three options with the real-size numbers of 2026-12-02 23:33: fast 9.5 s and 125 s per fit, exact 17.7 s and 298 s; readings within 0.035 band half-widths where neither is flat; flat flags 74 and 72 against 81 and 76; one cell of 166 not converged under the fast search; a small test with 1 to 40 spikes off by 0.13 to 0.77 standard errors) |
| M26 | The search of the smoothness is the fast one (the interleaved answer alone) everywhere: the full-day fits and the folds. No exact finish, also not as a fallback for a cell whose fast search does not converge: such a cell has no value, with its reason. This settles M18 and M25; the exact finish and the nested search stay tested options, and one day is fitted with the exact search as a sensitivity check in the draft | 2026-12-03 02:59: "Fast everywhere, no exact finish" (to the comparison on a simulated day with the real cells' rate distribution, diagnostic: joint model fast 741 s against exact 1,445 s; cells with a fit 158 against 159 of 166; false calls 8 of 1,019 against 8 of 1,028; planted responses detected 117 against 118 of 403; kernel error against the truth equal for well-sampled cells and 0.106 against 0.155 for cells of 300 to 1,000 spikes; truth in the pointwise band 0.92 to 0.95 against 0.89 to 0.95; and to my question whether the exact finish should run for the cells the fast search does not converge) |
| M27 | A light ridge over every covariate of the mPFC models: every coefficient (the epochs' baselines, the visit curves, the kernels, the own history, reward and the wells) has a weak Normal prior of mean 0 and ONE standard deviation, the same everywhere in this series, beside the smoothness penalties. The value is set by judgment, not from the real cells. Working value SD 3 (a rate change of about 360-fold either way in the 95 % prior range); before it is the default the simulated day with the real cells' rate distribution is fitted with SD 2, 3 and 4 side by side and shown to the lead. It replaces my proposal to leave the own history out for a cell where it cannot be estimated (the 7 sparsest of 166 simulated cells had no finite maximum in the own-history models) | 2026-12-03 03:03: "Would a small ridge penalty with realistic bounds on firing rate changes help here?"; 03:13: "Does sd 2 make sense biologically?"; 03:19: "Don't want to do it from data" (to my request to set the bound from the real cells' autocorrelograms); 03:19: "Also I was thinking of a light ridge over all covariates"; 03:22: "Same sd everywhere for the mpfc, trade-offs of sd 2 vs 3 vs 4?"; 03:26: "Ok" (to: "Shall I build it with SD 3 as the working value and bring you that comparison?") |
| M28 | The full validation (stage 5 of the process: ten or more simulated data sets, each scenario, bias, coverage, false calls and the confusion of terms) is skipped after the gate: the gate (one simulated day of one animal through every stage, with the real cells' rate distribution) and the comparisons already shown stand in for it. What this leaves unmeasured is written in the "Order of work" section, and the real fit is still consulted first (M13) | 2026-12-03 03:36: "I think we will skip full validation after this" (to my note that I would bring the sizing of the full validation, with the measured cost per day on several cards, before going beyond the gate day) |
| M29 | The form of M27's ridge: a weak prior on every direction that no smoothness penalty touches (the straight-line part of the own history and of each visit curve), plus reward and the wells, with one SD (working value 3; 2, 3 and 4 compared before a default). The kernels (a full-rank penalty) and the epochs' baselines get none. A ridge on literally every coefficient is not built: the fitter takes one penalty per coefficient | 2026-12-03 03:41: "Option 1" (to my two options after the worker found that the fitter refuses two penalties on the same coefficients; I had told the worker, wrongly, that it accepts them: option 1 "a weak prior on every direction that no smoothness penalty touches, plus reward and wells, with one SD", no fitter change, the sparse test cell then fits and well-sampled cells' own-history curves move by at most 0.05 of a standard error; option 2 a ridge on every coefficient, a change of the fitter's smoothness score in three modules) |
| M30 | The gate has four planted truths on the same day, run side by side: every effect, nothing planted, a response aligned to the non-local events, a response aligned to the LFP ripples: the headline comparison at real size in both directions, and its false positives | 2026-12-03 03:41: "Ok to planted truths" (to: "Shall I add those three runs to the gate, or keep the gate to the single day as planned?") |
| M31 | The real fit goes ahead, as a draft, once the remaining steps show no problem: the shakedown of every stage at real size, the weak prior (M29) merged and checked, the own history from the spikes before a stretch (M22) merged, and the gate's four planted truths (M30) on that final code. A problem at any of them comes back to the lead first. This is the consultation M13 asked for before the real data | 2026-12-03 04:17: "If we don't find any problems let's proceed to the real data fit after." (after the first real-size day whose 28 models all fitted through the run scripts, 24.5 minutes on six cards) |
| M32 | The cross-validation does not hold the regression back: the real run's fits, readings and checks go first; the cross-validation is made faster in parallel and run after. The same order for the gate's four planted truths (their fits and readings before the real fit; their cross-validation when it is fast enough) | 2026-12-03 06:08: "we can always run the regression and then work on speeding up the cross validation in parallel" (to my note that one fold of the small simulated day had run more than 1 hour 44 minutes on a card without finishing, and that I would bring the options to cut the cost) |
| M33 | The cross-validation of the real draft starts with all 36 compared models (the question whether the eight "joint without one term" models all need cross-validating is not waited for), cold starts in every fold (the same-fold parent start stays an option that is off: measured saving about 21 % within a noise of about 30 %, with more curves left flat), two workers a card. The event-window gain is reported beside the total gain (it is additive; no existing column changes) | 2026-12-03 09:17: "Go" (to: "Then the cross-validation of the real run, with two workers per card. Shall it wait for your answer on point 2, or shall I start it with all 36 models?"); 06:44: "what is recommended?" (to my offer of an event-window score; I recommended keeping visit blocks as folds and the total gain as the primary number, with the event-window gain beside it) |
| M34 | Figure 6, started on the draft run: the example panel is several example cells, each a raster of its spikes around the event starts with the SWR and the No SWR events grouped, and the model fits with it. The rest of the layout is my proposal until the lead says (data first, then the model; every cell; how alike the two kinds are; the shares; the held-out summary last, as Figures 4 and 5). The old Figure 6 script and its panels are not removed or replaced without the lead's word: the draft is a script of its own | 2026-12-03 12:12: "lets start working on the figure 6 plot"; 12:13: "One change is that I would like a raster with swr and non-swr replay grouped and the model fits. I would like more example neurons" |
| M35 | Figure 6, the lead's first round on the draft: panel a without titles; the observed rate, if shown, as a histogram (bars), not dots; no bare "(×)" label; the correlation written on panel c with plain axis labels; "Kinds differ" renamed; event length not in panel f. Open, asked of the lead: whether panel d is replaced, and whether event length leaves the joint model or only the figure | 2026-12-03 13:06: "Panel a - we don't need the titles / Panel a - for the firing rate row, what are the dots? I don't think we need them / Panel a - rate change - why does the label say (x) in parenthesis? what does that mean? / Panel c - put the correlation on the figure, what is the x? / Pane d - how do I interpret these? / Panel e - kinds differ isn't a great label, people will find that hard to understand / Panel f - I don't think we should include event length, also what about previous arm, other arms?"; 13:10: "The dots in panel a were the cell's observed firing rate in each 10 ms step - I would use a histogram (bar?) if doing this" |
| M36 | The next run of the model has the event's content on the arm of the previous well and on the arms of the other patches as "depends on" terms, beside the content on the current arm (the classes of the content series and Figure 5). It is built and tested now and NOT run until the lead says | 2026-12-03 13:10: "I want previous arm and the other arms in the next run of the model. Lets not run it yet." |
| M37 | Figure 6 is the mPFC series figure, officially: `generate_figure06.py` is the new script (the older script and its test removed; the older analysis code stays), drawn from the draft run into `paper/figures/figure06/` and said so. Pushed to `mpfc-series` at 13:28 PST without waiting for tests, as the lead said. Panel d stays; the sorted image (panel b) stays, with a histogram of the peak times of both kinds added; the own-history window stays 150 ms for now; event length: undecided, the lead leans to taking it out. The ripple-only control: size beside the count (a third curve in panel d), the resemblance to the SWR response, the held-out gain, and an example of a cell that does not respond to an SWR without a non-local event. Open: the older reported mPFC values are tagged to panels 6a to 6d of the older figure; the figure is taller than the journal limit | 2026-12-03 13:13: "I think we can keep panel D. Undecided about event length but leaning toward taking it out. 150 ms window is fine for now."; 13:15: "you can maybe plot a distribution of peak times for both event types?"; 13:16: "I want to keep the sorted image as well"; 13:18: "perhaps we should have an example of a SWR that gets no response from a mPFC cell? 1-3 also sound good"; 13:21: "lets also make this the figure 6 officially. I will need these done and pushed before 4:45 pm EST"; 13:23: "do not delay the push by tests" |
| M38 | The cross-validation batch of the real draft (`draft1cv`) is stopped once the fix for a fold killed by one very sparse unit is tested (a screen fit that reaches the step limit is continued; a response still not converged is set aside with its real status, never an exception for the whole fold), and the cross-validation is run again on the fixed code as a new run. A real run runs one commit, so the new run fits all 55 folds; the 24 folds stored by the old run are not carried over (the fix changes no fit that converges today; they are refitted so that one run has one commit). The old run folder is kept until the new run has ended, then asked about | 2026-12-03 15:07: "option A" (to: "Option A (my recommendation): stop the batch once the fix is tested, and start the remaining work on the fixed code ... Option B: let it run") |
| M39 | Decisions on the open list. Figure 6: example units are ones with a strong effect and not too low a firing rate (a stated rule: at least 2 Hz, strength = peak against its band, three increases and three decreases); the ripple-only curve leaves panel d; panel a keeps both lower rows. The next run: event length leaves the joint model (my reading: `Q-length` stays as a stand-alone model until the lead says; asked); the matched-count control for ripple-only events is added; events with no previous well are left out of the previous-arm term only (the worker's counts checked by me: they are the events of each epoch's first visit, on every day and kind); the three content classes are tested together first; the eight "joint without one term" models are removed from the comparison (the run in progress still fits them). The older reported mPFC values stay pending until the new ones replace them; `draft1cv` is deleted when `draft2cv` has finished and the gate runs are kept until the validation section is written. Open: how to treat long visits (the lead wants to discuss the options) | 2026-12-03 16:40: "1. We should discuss how to deal with the long visits. What are options? / 2. Pick some good ones that show strong effect, not too low of firing on average / 3. Take it out / 4. Keep / 5. Take it out / 6. Yes / 7. Ok double check / 8. Three together first / 9. Remove / 10. Ok / 11. Ok" |
| M40 | Event length leaves the series entirely in the next run: no stand-alone length model, no length weight, nothing in `joint`. Built on the branch `mpfc-arm-weights` with M36 and M39's next-run items (not merged into `mpfc-series` until the next run is launched, so that the draft run's stored fits stay readable by the integration branch). With the "joint without one term" models gone, `joint` is in no held-out comparison and is no longer cross-validated: the held-out tests that remain are the "alone" ones (told to the lead) | 2026-12-03 16:53: "Standalone length can go" |
| M41 | Figure 6: the SWRs without a non-local event stay in the main panels; the effects of the content on the current arm and of reward go to a row of their own for now (panels g, h), to be fleshed out with the content results of the rate and content figures (the previous arm, arms not visited recently, trunk against leaf arms). (on the next-run branch `mpfc-arm-weights`, its own row there: the trunk share and the recency of the represented arm are added to the next run) | 2026-12-04 12:34: "keep SWRs without a non-local event. lets move the current arm and reward effect to its own row for now. I do feel like we need to flesh this out. Given figure 3-5 results, we can see that SWR replay elevates rate with reward but not the no SWR ones, that both tend not to represent the previous arm and they do tend to represent arms that are least recently visited so we probably have to do something related ot this in terms of content? or trunk vs arm maybe? anyways, it is something to separate out"; 12:43: "add them all" |
| M41 (next run) | The content weights of a non-local event, on both kinds, in `Q-content` and `joint`, are exactly the content figures' classes (`content.plain_shares.arm_classes`), with the recency: `cur` (the current well's arm; "arm of the current well"), `prev` (the previous well's arm; "arm of the previous well"; NaN with no previous well, as before), `trunk_cur` (the class `trunk_current_patch`; "trunk arm, same patch"), `trunk_oth` (the class `trunk_other_patches`, summed; "trunk arms, other patches") and `rec` (over the event's rows where the content series' recency curve acts, the visited other leaf arms, C11, the sum of the share times `r - c`, `r` the content model's recency column `log_trials_since_last_visit` and `c` the day's share-weighted mean of `r` over those rows of both kinds, stored with the day; 0 for an event with no such arm; "arms not visited recently"). The reference class, with no term, is the other leaf arms: `leaf_other_patches` with the rare `other_leaf_current_patch`. The four shares and the reference sum to 1, so each share's curve is the change in the response per unit of content moved from the reference class to its class; `rec` acts within the reference class. `oth` (M36's other patches' leaf arms) and a single `trunk` share are gone as weights: on three real days `trunk` beside `cur`, `prev`, `oth` was nearly linearly dependent on them (condition number 6 to 11, a diagnostic; the class left out nearly empty). `rec`'s form and the choice of the reference class are the AUTHOR'S proposals, which the lead agreed to (13:31). Cohort format 5. Built on `mpfc-content-classes` (from `mpfc-content-weights`); not run. (This row was briefed as M37; M37 to M40 were taken.) | 2026-12-04 12:43 PST, asked whether to add the trunk share and the recency of the represented arm to the next run beside the three shares already built: "add them all"; then: "Trunk as a fourth share is nearly redundant - look at the content shares over time definition we use for the regression session figures"; 13:31, to the proposal "use exactly the content figures' classes ... the reference is the other leaf arms": "I agree on those." |
| M42 | The held-out score has no 60 s limit until the masking rule is chosen; the next run of the model waits until the masking rule, the retracking of position and the other deferred items are settled. Until then this series stands on the draft runs (`draft1`, `draft2cv`), and the next run's model stays on its branch, built and tested, not merged here (its model table is not the one the draft runs and Figure 6 were made with) | 2026-12-04 13:13: "for the 60 s, we will wait until we choose the masking rule"; 13:14: "I want to wait on the next run until we settle the masking rule, whether or not we want to retrack positions, other stuff we talked about deferring." |
| M43 | The older mPFC analysis is removed from the repository (`analysis/pfc/`, `scripts/pfc/`, the older summary builders and their 604 values, `glm_plots.py`, the three `docs/design/pfc_*.md`), including the pieces M7 kept in code (the marked family's event strength, ripple power and MUA rate; the stop context's next patch switch; the marked kernels). Its stored outputs stay on disk and the code stays in git history (`docs/history/2026-module-moves.md` names the last commit). Nothing of it is ported now; the three gaps it showed in the series (theta and the matched windows not wired into a run, the empty collinearity record, no firing-rate setting in the summary) go to the next run's list. Supersedes M7's "kept in code" | 2026-12-05 03:00: "Yes" to "Do you confirm removing the older mPFC analysis, including the code you asked to keep on 2026-12-02 (the deferred modifiers, the next patch switch, the marked kernels)?"; the regression session had relayed (02:36): "review the old code and see if there's anything worth porting for the new code but otherwise we want a paper repo that is readable by an outside scientist who won't get confused by old code" |

**The check of M2 (2026-12-02, from the loader's code; no database row was read for it):** the cortical units
come from one `CuratedSpikeSorting` restriction per NWB file (one recording day) whose sort interval is
`sleeps_runs_noPrePostTrialTimes raw data valid times` (`data_loaders/spikes.py`, `PFC_SORTING_RESTRICTION`):
MountainSort4 ran once over the day's sleep and run epochs together, so a unit is one cluster for the whole
day. Two things follow for the build: (a) the loader returns a plain list of units per day and
`filter_spike_times` drops a unit with no spike in an epoch, so a unit's place in an EPOCH's list is not its
identity (the present bundles hold 509 to 511 units in the epochs of one day): the day fit must carry the
unit's place in the DAY's list; (b) sorted together means one cluster, not a guarantee against drift over the
day: each epoch's own baseline takes a change of rate, and the goodness-of-fit stage looks at the response
by epoch.

**The author's readings (NOT the lead's words):**

- R1 (of M1; told to the lead 2026-12-02 07:57). "SWR events as detected by the LFP": every SWR of the SWR
  detector that starts inside a well visit while the animal is still, whether or not it overlaps a non-local
  event, aligned to the SWR's own start. The comparison model has the base and that kernel only (what a study
  without a decoder would fit); it is compared with the model of the two kinds on held-out data. The control
  model has that kernel and the kernels of the non-local events. In the control model the kernel of a non-local
  event with an SWR reads what the non-local event adds to (or how its timing differs from) the response to
  the SWR it overlaps, because both kernels are active near the same times; the kernel of a No SWR event reads
  its response with any nearby SWR's response taken out. The two alignments differ (a non-local event's start
  is not its SWR's start), so the two kernels are not the same column; how well they are told apart is a
  question for the simulation.
- R2 (told to the lead 2026-12-02 08:45, by the rule that the families are consistent; not objected to). The
  rows are the rate series' analyzed time at 2 ms: inside an immobility stop of the stop table, inside a well
  visit, outside excluded time (with the kernel's half-width as a margin); an instantaneous speed is not a row
  rule. `E_swr@lfp` keeps every event of `E_swr`, also one whose ripple starts before the first poke-in or
  outside a row (counted). `E_lfp` has no "not at risk" leave-out: that rule belongs to the exposure of the
  non-local event rate.
- R3 (of M11; told to the lead 2026-12-02 10:05). How a cell silent in an epoch is fitted: on the epochs
  where it fires. With a free baseline per epoch, an epoch with no spike of the cell has its baseline at minus
  infinity and its rows add nothing to the likelihood of any other coefficient, so the exact limit of the fit
  is the fit without that epoch's rows and baseline for that cell. The cell's rate in that epoch is recorded
  as zero, with the epoch's row count. The alternative not taken: a weak penalty on the epoch baselines
  (it changes the baselines of every cell, and the rate and content series have free baselines).
- The long-stay treatment (a limit at 20 s after arrival or not) follows the decision the lead makes for the
  rate and content models.

## What is kept of the older design (the table shown to the lead 2026-12-02 08:23; M7)

| Older piece | In the series |
| --- | --- |
| Matched-control null (1,000 redraws, a p per unit) | retired as the test; the matched windows stay as the model-free quantity (observed firing around events against matched windows, with counts) |
| Fraction of units called at p < 0.05 | a cell responds when its kernel's simultaneous band excludes zero; the validation measures how often that happens with nothing planted; reduced cell, day, animal |
| Best model per unit | the held-out gains of the comparisons, per cell and over the animals |
| Timing (peak, half-max onset) | peak time and sign as readings of the kernels, with intervals; the half-max onset (a declared threshold) retired |
| SWR without replay | Q-lfp-only |
| Marked family: content, duration | Q-content, Q-length |
| Stop context: reward | Q-reward |
| The batched ridge fitter (sigma 3), blocked folds, the stop cohort, the statsmodels backend | removed in the phase that replaces each; folds are the shared harness's blocks of 5 visits |
| Rate cutoff (1 Hz) | a setting of the final summary, default none |
| Marked family: event strength, ripple power, MUA rate; stop context: next patch switch | deferred (M7): kept on disk and in code, unread |
| Theta-phase modulation during running | kept and computed (M7); where it is read is the author's to propose |
| Marked kernels runner | code kept (M7) |

The lead did not object to a row of the table; "accepted" for the rows M7 does not name is the author's reading.

## Notation

One fit per cell and recording day (M2), Poisson with a log link, on the in-visit immobile bins of the day's
epochs. `n_spikes`: the cell's spikes in a bin. Smoothness of every curve by REML, chosen by each cell for
itself (M17, which replaced the pooled choice of M3); each cell has its own coefficients. A simple coefficient that is read has the weak penalty.

| Name | Meaning |
| --- | --- |
| `session` | a baseline for each epoch of the day |
| `t_arr`, `t_leave`, `rew`, `well` | the visit's covariates, as in the rate series |
| `lag` | time from an event's start, -250 to +250 ms |
| `s(lag, by = E_x)` | a kernel: the bin's term is the sum of the curve over the events of set `x` near it |
| `E_nonlocal`, `E_swr`, `E_noswr` | the rate and content events: all, with an SWR, without one (M1) |
| `E_lfp` | every SWR of the LFP detector that starts in a well visit while the animal is still, at its own start (M1, R1) |
| `E_lfp_only` | the SWRs of `E_lfp` that overlap no non-local event |
| `E_swr@lfp` | the events of `E_swr`, each at the start of its own ripple (its matched SWR) |
| `E_x:m` | the same kernel weighted by a centered property `m` of each event |
| `cur`, `len`, `rew` (as a weight) | the event's share of content on the current arm; its log duration; reward on this visit at its start |
| `own_spikes` | the cell's own spikes before the bin (lags to about 150 ms) |

## The models

```r
gam(n_spikes ~ <terms>, family = poisson)      # per cell and day
```

| Model | Layer | Parent | Adds | Question |
| --- | --- | --- | --- | --- |
| B0 | base | - | `session` | How much does the cell fire in each epoch? |
| B1 | base | B0 | `s(t_arr)` | Does its firing change over a visit? |
| B2 | base | B1 | `rew` | Is it different after a reward? |
| B3 | base | B2 | `s(t_arr, by = rew)` | Does the reward effect change with time since arrival? |
| B4 | base | B3 | `s(t_leave)` | Does it change before leaving? |
| B5 | base | B4 | `well` | Does it differ between the wells? |
| B6 | base | B5 | `s(lag, by = own_spikes)` | Does it depend on the cell's own recent spikes? (M6) |
| Q-event | question | base | `s(lag, by = E_nonlocal)` | Does activity change around a non-local event? |
| Q-kinds | question | base | `s(lag, by = E_swr) + s(lag, by = E_noswr)` | Do the two kinds differ? |
| Q-lfp | question | base | `s(lag, by = E_lfp)` | The comparison: only the SWRs the LFP detects (M1) |
| Q-control | question | Q-lfp | `s(lag, by = E_noswr)` | The control: a No SWR event with every LFP SWR in the model (M1) |
| Q-lfp-only | question | Q-kinds | `s(lag, by = E_lfp_only)` | Does an SWR with no non-local event change activity? |
| Q-lfp-start | question | base | `s(lag, by = E_swr@lfp) + s(lag, by = E_noswr)` | Is the non-local event's start a better alignment than its ripple's start? (M9; compared with Q-kinds) |
| Q-content | question | Q-kinds | `s(lag, by = E_swr:cur) + s(lag, by = E_noswr:cur)` | Does the response depend on whether the event represents the current arm? (M5) |
| Q-length | question | Q-kinds | `s(lag, by = E_swr:len) + s(lag, by = E_noswr:len)` | Does it depend on the event's length? (M5) |
| Q-reward | question | Q-kinds | `s(lag, by = E_swr:rew) + s(lag, by = E_noswr:rew)` | Does it depend on reward on this visit? (M5) |
| joint | joint | Q-kinds | `s(lag, by = E_lfp_only)` and the terms of Q-content, Q-length, Q-reward | What is each with every other term in the model? |

Every question model and the joint model are fitted on two bases (M4, M6): `session` only (B0), and the full
base (B6). Q-kinds is fitted once more on B5 (the visit terms without the own history).

Comparisons on held-out data (the shared harness, blocks of 5 visits): each base step; Q-event against its
base; Q-kinds against Q-event; the headline of M8, Q-event against Q-lfp as rivals (one kernel each); its three
sources (M9): Q-control against Q-lfp, Q-lfp-only against Q-kinds, Q-kinds against Q-lfp-start; Q-kinds
against Q-lfp as a second rival reading; each "depends on" term alone and with every other term.

No model holds two kernels on the same events: Q-control's two sets are disjoint by definition, and the joint
model's three sets are disjoint.

**Differences from the rate and content series, with their reasons (told to the lead 2026-12-02 08:10):** the
two kinds are terms of one model, since here they are covariates and the outcome is the cell's spikes; the
fit is per cell and day, with no animal fit (a cell exists on one day); a kernel covers time before the
event's start, so it describes activity around an event (the status of the time-until-leaving curve).

**The author's choices (NOT the lead's words):** 2 ms bins (the present analysis's); the kernel's range of
250 ms each side; the own-history range of about 150 ms on a log-lag axis held at zero at its far
end (the rate history's form); the weak penalty's width; the names of the two sets.

## Open

- Where the theta-phase modulation is read (M7).
- Ripple power, event strength and MUA rate as weights; the next patch switch; value and uncertainty of the
  represented arm; the place in a burst: after the content model is settled (M5, M7).
- The long-stay treatment, the turned-around beam breaks, the time away from the well and the mask for poor
  position tracking: parked by the lead (2026-12-04 11:21 PST: "lets make this a future thing to do on a
  branch and focus on the mPFC analysis and getting it merged along with the other session"). The proposed
  rules, their evidence and the open decisions are one plan on branch `visit-and-tracking-rules`
  (`.claude/docs/plans/visit-and-tracking-rules/PLAN.md`), for the planned rebuild. This series is merged
  with the present visit definition, as the rate and content series are.
- The held-out summary of the real draft (`draft2cv`, 55 folds, all stored 2026-12-04 03:13 PST, 181
  worker-hours; a draft, no reported value). The gain is summarized as in Figures 4 and 5 (the lead,
  2026-12-04: "For the held out gain, can we use what we've been doing for the other figures?" and "are we
  computing those intervals the same way as the rest of the paper?"): at the animal unit, an animal's gain is
  its units' summed nats over their summed held-out spikes over all its days (`animal_gains`), the summary is
  the mean over the animals with the plain t interval over them (`fit_by="animal"`), and the share of units
  that gain is kept beside it. What the draft showed at the earlier day unit (diagnostic): the three comparisons with the model of LFP SWRs only
  (Q-event, Q-control and Q-kinds, each against Q-lfp) are positive in 5 of 5 animals; Q-kinds against
  Q-event is not (2 of 5).
- Why some held-out scores are very poor (branch `mpfc-cv-outliers`,
  `scratch/2026-12-04-mpfc-cv-outliers/`; refits reproduce the stored scores; no defect). The own
  history is a sum of a curve over the unit's spikes in the window, so a held-out window with more spikes
  than any training window is outside what the fit saw: j16 2021-07-06 unit 23 in the fold that holds the
  1,032-s visit (training at most 5 spikes in a window, held-out 13), and single bursts in four other units.
  Second, the arrival curve between a fold's last training time and its 20 s clamp (peanut 2020-11-28 fold
  1). 36 of 91,906 unit-folds hold all of the loss. With the held-out rows after 60 s left out of the j16
  fold's score, every question comparison there is within about 50 nats of zero. The weak prior does not
  bound a prediction; it only gives the fit a finite maximum. Open for the lead, for the next run: keep the
  own-history term as it is (recommended for now) or a bounded form; hold the arrival curve flat beyond a
  fold's last training time (recommended).

- From the final review of 2026-12-04 (two independent reviewers over the code added since the review of
  2026-12-02; their defects are fixed on `mpfc-review2`, merged). Two points are left. (1) For the lead, a
  question of the model's form: the weak prior's one SD (M27) is on each curve's null-space coordinate, and
  one unit of that coordinate moves the log rate by 0.1 to 0.5 over the rows of the simulated test day, against
  1 for reward and a well, so in log rate the prior is 2 to 9 times tighter on a curve's straight-line part
  than on reward and the wells; it matters for units with few spikes. Not yet measured on a real day. (2) A
  known limit, not on the runs' path: with `--search nested` a fit that reaches the step limit is not
  continued (the interleaved search, which every run uses, continues it).

- The mPFC figure is Figure 7 since 2026-12-04 (the regression session split Figure 4 in two on
  `content-series`; told to this session 19:37 PST; the decision rows above keep the number the figure had
  when they were written). Renamed here before merging `origin/content-series` with that change: the script,
  its test, the output folder, the tags 7a to 7h.
- `content-series` went into `origin/master` on 2026-12-05 (012ef5c8f, by the regression session) and is
  merged here (a01c672dd): this branch's Figure 7 (script, test, files, caption, question list entry, tags)
  is kept, Figures 3 to 6 are the other session's, the mPFC text says "Figs. 3 to 6". After it: the older
  mPFC analysis's docstrings and design docs, which that session's rename had turned into "Figure 7", say
  "the older mPFC figure" or "the older mPFC analysis"; the mPFC builder reads the shared helpers from
  `reported/behavior/common.py` (moved there by that session's simplify pass); the mpfc summary is rebuilt
  (668 values, none changed), and survey, detection and behavior are rebuilt because each records
  `paths.py` (no value changed in any field). The release check then reports only what is expected: events
  stale until the planned table rebuild, and the pending draft values the manuscript cites (behavior, mpfc).
- In master: the lead's yes of 2026-12-05 01:42 ("Coordinate with the other session on the merge but merge");
  `origin/master` fast-forwarded 012ef5c8f -> e68b34815 (this branch's tip) after telling the regression
  session. The main checkout's local master was not touched. Work after this (the next run's branch
  `mpfc-arm-weights`, the parked `visit-and-tracking-rules`) is again outside master until a new yes.
- The older mPFC analysis is removed (M43; the worker branches `mpfc-retire-older-code` and
  `mpfc-retire-older-docs` merged 2026-12-05; in `origin/master` since 04:17 on the lead's yes, a6c2557cb). Checked by me: the five moved
  functions are code-identical (`plain_responses.py`: `reindex_by`, `THETA_FORMULA`, `build_theta_design`,
  `fit_theta_modulation`; `mpfc_rows.py`: `swr_without_non_local`, `artifact_dropped_events`); the decode
  frame's path now comes from `decoding.files.decode_paths` and is the same path on all 238 analyzed epochs;
  the mpfc summary holds the 64 series values, equal in every field except the question ids (4.2 to 4.5 are
  4.1 to 4.4); survey, detection and behavior rebuilt, every value equal; Figure 7's pixels equal. About
  51,800 lines removed. `paths.mpfc_series_run_dir()` added.
- For the next run's list, from the removal's review: wire `plain_responses.py` (the matched windows and the
  theta-phase modulation, M7) into a stage, or ask the lead whether to keep it; fill the fit record's
  `collinearity` for the content and reward terms, as rate and content do; a firing-rate setting of the
  summary (default none), which the table above promises; record the count of excluded events whose kernel
  covers fitted rows (the older `n_*_dropped_overlapping_fit`); a test that a matched window never lands on a
  dropped event. `detection.nonlocal_events.align_results_to_position` has no caller in `src` or `scripts`
  after the removal (told to the regression session, whose removal of the older shared code it belongs to). The
  regression session relayed the lead's words to it (02:36): "review the old code and see if there's
  anything worth porting for the new code but otherwise we want a paper repo that is readable by an outside
  scientist who won't get confused by old code". That would reverse M7's "kept in code, unread" for the
  deferred pieces, so it needs the lead's word in this session. Inventory (read-only, checked by me on the
  points marked *): the manuscript cites 55 mPFC values, all of the series*; 604 of the summary's 668 values
  are the older analysis's*, and the builder reads the older bundles before the series*. The series imports
  five functions of `analysis/pfc`* (`build_theta_design`, `test_theta_modulation`, `swr_without_non_local`,
  `session_data_over_time_path`, `artifact_dropped_events`; with `reindex_by` and two constants about 280
  lines to move). `reported/mpfc/{__init__,inputs,common}.py` are shared with the series and are trimmed,
  not removed. Only in the older code: the marks event strength, ripple power and MUA rate, and the next
  patch switch (M7's deferred pieces); the represented arm's recent reward and uncertainty as marks; an OFC
  option on the runners (no OFC value was ever reported; the series is mPFC only*); a matched-window null on
  real data; the collinearity of the marks; the firing-rate cutoff check; the count of excluded events whose
  kernel covers fitted rows; the paired peak lag between kinds. Gaps in the series this showed, whatever is
  decided: `plain_responses.py` (matched windows, theta-phase modulation) is tested but no stage calls it*,
  so M7's "theta is computed" is not yet true in any run; the fit record's `collinearity` is empty*; the
  summary has no firing-rate setting*, though the table above promises one.
- Figure 7 at the figures' standards (2026-12-05, after the removal): the journal's full width (saved
  17.3 cm; `fit_full_width`, `check_full_width`), the one legend with "(n = ... events)"
  (`rate_series_panels.draw_kind_legend`, which takes the entries to draw since this change, agreed with the
  regression session), the bands by `draw_band`. No draft mark: the run's 74 epochs are all among the
  register's 238 analyzed epochs. Still over the height limit (about 22.2 cm against 20 cm), deferred with
  the next run. In `origin/master` since 2026-12-05 04:35 (84802c1a3, on the lead's yes).
- Figure 7 inside the journal's height (2026-12-05, on the lead's "Fix it"): saved 17.3 by 19.8 cm (was
  22.2 cm), 19.8 cm in the CI font too. No panel moved or left out: shorter rows and gaps (raster 0.76 in,
  rows b to e 0.9, 0.66, 0.62, 0.62 in), panel b's color bar label along the bar in two lines, the
  held-out titles in one line, the group labels of e and g and panel c's y label re-wrapped. The
  `--draft-over-limit` option is gone; the size-limit test runs in both fonts, with placeholders and with
  filled held-out panels (the filled figure is the taller one now). Commits 589625018 (code) and
  2719385fe (render). In `origin/master` since 2026-12-05 11:31 (22c94ef5d, on the lead's yes, after the
  regression session's content-series e3b3cb06c: the shared runner in `src`, the panel module split).
- The family out of the scripts (2026-12-05, after the lead's word to the regression session about the
  content family): `mpfc/mpfc_series_family.py` registers `FAMILIES["mpfc"]` and holds what
  `_mpfc_run.py` held with the plan, cohort and fit stages; `mpfc/mpfc_series_stages.py` holds the read,
  summarize, held-out and checks stages; the three scripts are thin; `_mpfc_run.py` is removed and
  `scripts/replay_models/_series_families.py` only imports the three families in order (a top-level
  module of `replay_models` may not import its subpackages). It needed the events' content rows at the
  shared level first (`replay_models/content_cohort.py`, the regression session's move), because `mpfc/`
  may not import `content/`. A pure move: 60 of 62 bodies identical by syntax tree (two with a local
  renamed), a simulated run's 165 tables exactly equal, Figure 7 and its gallery pixel-identical, the
  64 values identical; the mPFC summary rebuilt. In `origin/master` since 2026-12-05 17:30 (05cbd2369,
  on the lead's "yes, and merge to master"). Left for the regression session: `stage_scripts` with one
  argument. To do after its stricter `check_placement` is merged: three label spots in Figure 7 (the
  note against "Share, same sign", "0.3x" against "1x", a data line through the note), then remove the
  `strict=False` it sets in `generate_figure07.py`.
- Coming from the regression session after the lead's review of the figure split (told 2026-12-05, not yet
  on master): a shared constant in `publication_style` for the journal's full width (17.4 cm; saved width
  17.2 to 17.4 cm) and a `--draft` option with a visible mark. Figure 7 is drawn at `WIDTH = 6.5` in and
  saves at 17.06 cm, so it takes that constant when it lands (a layout change: render and check). The
  bands of Figure 7 are drawn by `rate_series_panels.draw_band` since the merge. Figure 7 does not call
  `draw_kind_legend` (its legend has three kinds), and no mPFC code imports the rate simulation modules
  that session is retiring (`visit_rate_simulation`, `visit_rate_scenarios`). When the two branches next
  meet, `DECODE_FRAME_READERS` in `test_swr_source_consumers.py` conflicts: keep that session's
  `_covariate_stretch.py` entry, drop the two supplement-script entries, keep `_mpfc_run.py` last.
- From the second simplify pass (2026-12-04; four reviewers over the code added since the pass of
  2026-12-02; the fixes are merged from `mpfc-simplify2-figure` and `mpfc-simplify2-heldout`, with Figure 7's
  pixels, the 668 values and the stored draft scores' gain tables unchanged). Left, with the next run because
  each changes a stored table or needs a run: the kind-similarity statistic stored by the run's summary stage
  (`mpfc_series_io.summary_tables`) so the figure and the values read it instead of each computing it; the
  peak-time medians read from the stored `peak_times__over_animals`; the held-out stage's `fold_starts` as
  part of the settings folder's name instead of a module-level setting checked twice; each day read and
  prepared twice by the figure. Needs the regression session's shared files (the list was sent to it
  2026-12-04; none taken up): the mPFC held-out gain and its pooling as one call of
  `series_comparison.heldout_gains` (it needs key columns inside a session-fold and the event-window split),
  the shared runner's held-out summary piece with a family hook, `GainColumns`' rule that two reasons are
  listed together, `_why_no_gain` public, one animal mark and one completeness check. `mpfc_series_statistics.kernel_resemblance`
  had no caller outside its test: removed with its tests on 2026-12-06, on the lead's word.

## Rules that came from the other families and hold here

- Figure 6 and its supplement (relayed by the session `continuum-swr-regression`, 2026-12-02 13:55, as the
  lead's rule for Figures 4 and 5; it corrects that session's relay of 13:03, which had the rule wrong and
  which this file recorded for an hour): an observed line is NOT cut by a minimum-count display rule; it is
  drawn over every point that has a value, and where the data are thin that is said in the text. No strip of
  counts under a panel. The lead's words as relayed: "I don't really like these strips. It's not clear what
  they are, they go on longer than the lines displayed and I still think we should show the lines up until
  the arrival or leaving point like I asked before. We can just note in the text that it might be related to
  theta sequences starting and the cutoff."

- The uncertainty of the represented arm (relayed by the session `continuum-swr-regression`, 2026-12-03 02:38,
  as the lead's decision of 02:36 for the rate and content series and, by the lead's earlier word, for every
  behavior family; not said to this session by the lead): the uncertainty slope is not in the main (`joint`)
  model; it is a supplemental variant against `joint`. The reasons shown to the lead there: uncertainty is
  value (1 - value) / (evidence count + 1), value is in the models, and the evidence count is mostly recency;
  the slope beside its ingredients was unstable; the held-out test of uncertainty beyond recency read no gain.
  Here: no model of this series has an uncertainty term (M5 deferred value and uncertainty as weights), so
  nothing changes now; if the deferred item is taken up, uncertainty comes as a supplemental variant, not in
  `joint`, and that is asked of the lead first.

## Order of work

1. The rows, the cells with a day identity and the event sets (branch `mpfc-rows`); the shared fitter's entry
   point for many responses on one design with a block of each response's own, and REML pooled over the
   responses (branch `mpfc-fitter`).
2. The model table as data, the design of each model, the fit of a day, the readings (a cell's kernels with
   simultaneous bands; cell, day, animal).
2b. Efficiency (M12), before the run stages are sized: measure first (one real-size day on one card, synthetic
   counts: where the time goes), then change one thing at a time with the outputs compared before and after
   (the same coefficients and penalties within the fitter's tolerances) and the time and memory recorded.
   Engineering that changes no number is the author's (the own block built on the card and kept, the day's
   design and data moved to the card once, warm starts of the penalty search from the parent model, the rows
   out of reach of any event handled without their zero kernel columns, days and models spread over cards).
   A lever that changes what a model is goes to the lead with the measured gain (the size of the clocks'
   bases, the bin width, base-curve penalties held from the base model's fit).
2c. The check against mgcv (M14), on a few cells of a small simulated day, with the pattern of
   `scripts/checks/compare_regression_to_mgcv.py` and `.R` (`/home/edeno/miniconda3/envs/csr-mgcv/bin/Rscript`,
   data exchanged as CSV): (i) at fixed smoothness (`sp=`), one cell's coefficients, curves and standard errors
   of a model with a kernel (a summation term, `s(L, by = W)` with matrix arguments and the point constraints)
   and the own history; (ii) REML for one cell alone: the chosen smoothness, edf and band; (iii) the pooled
   choice has no mgcv counterpart in one call: it is checked as the sum of the cells' mgcv REML scores along a
   line through the chosen point. It is also the reference before and after each efficiency change.
3. The run stages in the shared runner (a new family): plan, cohort, fit, read, summarize, heldout, checks.
4. The simulated response on the real rows (spikes drawn forward in time, since the own history is in the
   base), scenarios with a truth for every reading: nothing planted, every effect planted, each term alone, a
   slow visit effect with no event response.
5. STOP (M13): the lead sizes the validation before it runs (which days, how many cells, how many data sets
   and scenarios, with the measured cost of each option). The validation, one animal first, then every animal, ten or more data sets; shown to the lead before a
   real fit is read.
6. STOP (M13): the lead is consulted before any real fit, with its measured cost. The first real fit, a draft, from a frozen worktree at one clean commit.
7. The checks of the real fit. Goodness of fit: observed against predicted by covariate cell, calibration,
   dispersion, dependence. The cross-validated comparison on the shared harness
   (`series_comparison.HeldoutFamily`; folds of blocks of 5 visits within an epoch, every bin of a visit in one
   fold; the score is the Poisson log likelihood of the held-out bins per cell; the comparisons are those
   listed under "The models"), checked on simulated data first (a term with nothing planted shows no gain; a
   planted term shows one; a term tested alone against one that resembles it). Model-free observed quantities
   with their counts.
8. Figure 6 and its supplement (with a covariate diagram), then the reported values.
9. An independent review of the branch; then the lead is asked about master.
